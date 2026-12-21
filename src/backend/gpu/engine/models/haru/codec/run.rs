use super::{BIAS_MODE, BlockWeights, Buffers, Rows, Stack, Weights, copy, matrix, vector};
use crate::backend::gpu::contracts::{RowDomain, SeqRef, Tensor, TensorMut};
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common::{CommonOpsRef, GeluMode, RmsMode, RmsOptions, flat};
use crate::backend::gpu::{CudaFunction, DevicePtr, LaunchConfig, PushKernelArg};
use crate::models::haru::{CodecModule, CodecModuleKind, conv_state_start};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaSlice, CudaStream, CudaView};
use half::bf16;
use std::sync::Arc;

/// The stream, the kernels and the shared state of the stacks' calls.
pub(super) struct CodecOps {
    pub(super) stream: Arc<CudaStream>,
    pub(super) common: CommonOpsRef,
    pub(super) depthwise: CudaFunction,
    pub(super) im2col: CudaFunction,
    pub(super) transpose: CudaFunction,
    pub(super) gated_add: CudaFunction,
    pub(super) sample: CudaFunction,
    /// The gate tables' row indices: every row takes entry 0.
    pub(super) index: CudaSlice<u32>,
    pub(super) eps: f32,
}

impl CodecOps {
    /// `x += y * gate` on `rows × channels`, the gate one vector for every row.
    fn gated_add(
        &self,
        x: u64,
        y: u64,
        gate: &CudaSlice<bf16>,
        rows: usize,
        channels: usize,
    ) -> Result<()> {
        // One row a grid row, `ceil(channels / 256)` column blocks of 256 threads.
        let launch = LaunchConfig {
            grid_dim: (
                u32::try_from(rows)?,
                u32::try_from(channels.div_ceil(256))?,
                1,
            ),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.stream
                .launch_builder(&self.gated_add)
                .arg(&x)
                .arg(&y)
                .arg(gate)
                .arg(&self.index.slice(..rows))
                .arg(&i32::try_from(rows)?)
                .arg(&i32::try_from(channels)?)
                .arg(&(channels as u64))
                .arg(&1u32)
                .launch(launch)?;
        }
        Ok(())
    }

    /// The RMS norm of `x` into `y`: the normalized rows round to BF16 before the weight.
    fn norm(
        &self,
        x: Tensor<bf16, 3>,
        weight: Tensor<bf16, 1>,
        y: &mut TensorMut<bf16, 3>,
        meta: u64,
    ) -> Result<()> {
        let domain = RowDomain {
            meta: SeqRef { ptr: meta },
            row_base: 0,
            row_capacity: x.shape[0],
        };
        self.common.norm.rms_with(
            &self.stream,
            domain,
            x,
            weight,
            y,
            RmsOptions {
                mode: RmsMode::Standard,
                eps: self.eps,
            },
        )
    }
}

/// A call's input rows of a stack: on the host, or resident on the device.
pub(super) enum Input<'a> {
    Host(&'a [bf16]),
    Device(&'a CudaView<'a, bf16>),
}

/// Runs one stack over a call: `input` holds the first module's rows. A call holds a frame, or the
/// last frame of a clip when `tail` is the clip's samples it holds: then the publisher's strided
/// convolutions pad their input with zeros, so after every module the rows that start beyond those
/// samples are zero. Returns the rows the last module wrote.
pub(super) fn run(
    ops: &CodecOps,
    blas: &mut Blas,
    stack: &mut Stack,
    input: Input<'_>,
    tail: Option<usize>,
) -> Result<Rows> {
    let stream = &ops.stream;
    let Buffers::Conv {
        input: stem, state, ..
    } = stack.buffers[0]
    else {
        anyhow::bail!("the first module of a codec stack is a convolution");
    };
    let first = &stack.modules[0];
    let channels = usize::try_from(first.channels.0)?;
    let frame = stack.rows[0];
    let mut source = Rows {
        buffer: stem,
        first: usize::try_from(first.context)? * channels,
        rows: stack.rows[0],
        channels,
    };
    let count = match &input {
        Input::Host(values) => values.len(),
        Input::Device(values) => values.len(),
    };
    ensure!(
        count == source.rows * source.channels,
        "the codec's input holds {count} values, not {} rows of {} channels",
        source.rows,
        source.channels
    );
    // The stem's state into its input's head, then the input rows after it.
    copy(&mut stack.slots, stream, state, 0, stem, 0, source.first)?;
    let mut target = stack.slots[stem].slice_mut(source.first..source.first + count);
    match input {
        Input::Host(values) => stream.memcpy_htod(values, &mut target)?,
        Input::Device(values) => stream.memcpy_dtod(values, &mut target)?,
    }
    stack.outputs.clear();
    for index in 0..stack.modules.len() {
        let module = &stack.modules[index];
        let rows = stack.rows[index];
        let (in_channels, out_channels) = (
            usize::try_from(module.channels.0)?,
            usize::try_from(module.channels.1)?,
        );
        let (kernel, stride, context) = (
            usize::try_from(module.kernel)?,
            usize::try_from(module.stride)?,
            usize::try_from(module.context)?,
        );
        source = match (&stack.buffers[index], &stack.weights[index]) {
            (
                Buffers::Conv {
                    input: buffer,
                    state,
                    columns,
                    ..
                },
                Weights::Conv { weight, bias },
            ) => {
                // The state into the input's head.
                copy(
                    &mut stack.slots,
                    stream,
                    *state,
                    0,
                    *buffer,
                    0,
                    context * in_channels,
                )?;
                let (x, a) = (
                    stack.slots[*buffer].device_ptr(stream).0,
                    stack.slots[*columns].device_ptr(stream).0,
                );
                unsafe {
                    stream
                        .launch_builder(&ops.im2col)
                        .arg(&x)
                        .arg(&a)
                        .arg(&(rows as i64))
                        .arg(&(in_channels as i32))
                        .arg(&(kernel as i32))
                        .arg(&(stride as i32))
                        .launch(flat(rows * in_channels * kernel))?;
                }
                let written = stack.writes[index].context("a convolution writes rows")?;
                blas.linear_biased(
                    matrix(weight, stream, out_channels, in_channels * kernel)?,
                    vector(bias, stream, out_channels)?,
                    Rows {
                        buffer: *columns,
                        first: 0,
                        rows,
                        channels: in_channels * kernel,
                    }
                    .matrix(stack, stream, in_channels * kernel)?,
                    &mut TensorMut(written.matrix(stack, stream, out_channels)?),
                    BIAS_MODE,
                )?;
                // The input's last `context` rows are the new state.
                let start = usize::try_from(conv_state_start(rows as u64, module.stride))?;
                copy(
                    &mut stack.slots,
                    stream,
                    *buffer,
                    start * in_channels,
                    *state,
                    0,
                    context * in_channels,
                )?;
                written
            }
            (Buffers::Transpose { state, .. }, Weights::Transpose { weight, bias }) => {
                let written =
                    stack.writes[index].context("a transposed convolution writes rows")?;
                let (x, y, held) = (
                    source.pointer(stack, stream),
                    written.pointer(stack, stream),
                    stack.slots[*state].device_ptr(stream).0,
                );
                unsafe {
                    stream
                        .launch_builder(&ops.transpose)
                        .arg(&x)
                        .arg(weight)
                        .arg(bias)
                        .arg(&held)
                        .arg(&y)
                        // The kernel takes the rows of the source and writes `stride` rows of each.
                        .arg(&(source.rows as i64))
                        .arg(&(in_channels as i32))
                        .arg(&(out_channels as i32))
                        .arg(&(stride as i32))
                        .launch(flat(rows * out_channels))?;
                }
                written
            }
            (
                Buffers::Block {
                    conv_input,
                    state,
                    mixed,
                    ffn_normed,
                    wide,
                    ffn,
                },
                Weights::Block(block),
            ) => {
                let BlockWeights {
                    norm,
                    conv_weight,
                    conv_bias,
                    gamma,
                    ffn_norm,
                    fc1_weight,
                    fc1_bias,
                    fc2_weight,
                    fc2_bias,
                    ffn_gamma,
                } = &**block;
                // The block updates its input rows in place.
                let x = Rows {
                    buffer: source.buffer,
                    first: source.first,
                    rows,
                    channels: out_channels,
                };
                let normed = Rows {
                    buffer: *conv_input,
                    first: context * out_channels,
                    rows,
                    channels: out_channels,
                };
                let ffn_normed = Rows {
                    buffer: *ffn_normed,
                    first: 0,
                    rows,
                    channels: out_channels,
                };
                let wide = Rows {
                    buffer: *wide,
                    first: 0,
                    rows,
                    channels: 4 * out_channels,
                };
                let ffn = Rows {
                    buffer: *ffn,
                    first: 0,
                    rows,
                    channels: out_channels,
                };
                let meta = stack.metas[index]
                    .as_ref()
                    .context("a block without the rows' metadata")?
                    .device_ptr(stream)
                    .0;
                copy(
                    &mut stack.slots,
                    stream,
                    *state,
                    0,
                    *conv_input,
                    0,
                    context * out_channels,
                )?;
                ops.norm(
                    x.tensor(stack, stream)?,
                    vector(norm, stream, out_channels)?,
                    &mut TensorMut(normed.tensor(stack, stream)?),
                    meta,
                )?;
                let (conv_x, mixed_y) = (
                    stack.slots[*conv_input].device_ptr(stream).0,
                    stack.slots[*mixed].device_ptr(stream).0,
                );
                unsafe {
                    stream
                        .launch_builder(&ops.depthwise)
                        .arg(&conv_x)
                        .arg(conv_weight)
                        .arg(conv_bias)
                        .arg(&mixed_y)
                        .arg(&(rows as i64))
                        .arg(&(out_channels as i32))
                        .arg(&(kernel as i32))
                        .launch(flat(rows * out_channels))?;
                }
                ops.gated_add(x.pointer(stack, stream), mixed_y, gamma, rows, out_channels)?;
                ops.norm(
                    x.tensor(stack, stream)?,
                    vector(ffn_norm, stream, out_channels)?,
                    &mut TensorMut(ffn_normed.tensor(stack, stream)?),
                    meta,
                )?;
                blas.linear_biased(
                    matrix(fc1_weight, stream, 4 * out_channels, out_channels)?,
                    vector(fc1_bias, stream, 4 * out_channels)?,
                    ffn_normed.matrix(stack, stream, out_channels)?,
                    &mut TensorMut(wide.matrix(stack, stream, 4 * out_channels)?),
                    BIAS_MODE,
                )?;
                ops.common.gate.gelu(
                    stream,
                    wide.tensor(stack, stream)?,
                    &mut TensorMut(wide.tensor(stack, stream)?),
                    GeluMode::Exact,
                )?;
                blas.linear_biased(
                    matrix(fc2_weight, stream, out_channels, 4 * out_channels)?,
                    vector(fc2_bias, stream, out_channels)?,
                    wide.matrix(stack, stream, 4 * out_channels)?,
                    &mut TensorMut(ffn.matrix(stack, stream, out_channels)?),
                    BIAS_MODE,
                )?;
                ops.gated_add(
                    x.pointer(stack, stream),
                    ffn.pointer(stack, stream),
                    ffn_gamma,
                    rows,
                    out_channels,
                )?;
                copy(
                    &mut stack.slots,
                    stream,
                    *conv_input,
                    rows * out_channels,
                    *state,
                    0,
                    context * out_channels,
                )?;
                x
            }
            _ => anyhow::bail!("module {} holds slots of another kind", module.name),
        };
        if let Some(real) = tail {
            let kept = (source.rows * real).div_ceil(frame);
            if kept < source.rows {
                let buffer = &mut stack.slots[source.buffer];
                let end = source.first + source.rows * source.channels;
                stream.memset_zeros(
                    &mut buffer.slice_mut(source.first + kept * source.channels..end),
                )?;
            }
        }
        if stack.traced {
            stack.outputs.push(source.read(stack, stream)?);
        }
    }
    Ok(source)
}

/// The rows a call leaves after each module of a stack whose first module reads `input` rows: a
/// strided convolution rounds its input rows up to its stride, as the publisher pads the tail of
/// a whole clip before each strided convolution.
pub(super) fn stack_rows(modules: &[CodecModule], input: usize) -> Vec<usize> {
    let mut rows = Vec::with_capacity(modules.len());
    let mut count = input;
    for module in modules {
        match module.kind {
            CodecModuleKind::Conv if module.stride > 1 => {
                count = count.div_ceil(module.stride as usize);
            }
            CodecModuleKind::Transpose => count *= module.stride as usize,
            _ => {}
        }
        rows.push(count);
    }
    rows
}
