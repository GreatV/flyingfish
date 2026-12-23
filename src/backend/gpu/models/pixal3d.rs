//! Shared flow, dense/sparse decoders and image-conditioned mesh refinement.
#[cfg(test)]
pub(crate) mod tests;
use crate::backend::gpu::ops::sparse::BatchGroupNorm;
use crate::backend::gpu::ops::sparse::SparseConv;
pub use crate::backend::gpu::ops::sparse::TriangleVoxels;
pub use crate::backend::gpu::ops::sparse::adaptive_mesh_support;
pub use crate::backend::gpu::ops::sparse::triangle_voxels;

use crate::backend::gpu::CudaFunction;
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::Device;
use crate::backend::gpu::DevicePtr;
use crate::backend::gpu::DeviceRepr;
use crate::backend::gpu::LaunchConfig;
use crate::backend::gpu::PushKernelArg;
use crate::backend::gpu::ValidAsZeroBits;
use crate::backend::gpu::calibrate::closure::Closure;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::attention::flash::F32Attention;
use crate::backend::gpu::ops::attention::flash::F32Mask;
use crate::backend::gpu::ops::attention::flash::Flash;
use crate::backend::gpu::ops::attention::flash::Score;
use crate::backend::gpu::ops::attention::flash::Shape;
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common::Fp16Fault;
use crate::backend::gpu::ops::common::Ops;
use crate::backend::gpu::ops::common::begin_fp16_batch;
use crate::backend::gpu::ops::common::flat;
use crate::backend::gpu::ops::common::fp16_fault;
use crate::backend::gpu::ops::common::grid;
use crate::backend::gpu::ops::common::run_fp16_fault;
use crate::backend::gpu::ops::common::run_fp16_fault_when;
use crate::backend::gpu::ops::linear::LinearBiasMode;
use crate::models::pixal3d::DecoderCheckpoint;
use crate::models::pixal3d::DecoderKind;
use crate::models::pixal3d::FlowCheckpoint;
use crate::models::pixal3d::FlowSpec;
use crate::models::pixal3d::Hi3DFlowCheckpoint;
use crate::numerics::sparse::SerializedWindows;
use crate::numerics::sparse::SparseSites;
use anyhow::{Context, Result, ensure};
use half::{bf16, f16};
use safetensors::Dtype;
use std::{collections::BTreeMap, mem::size_of, path::Path, rc::Rc};

mod decoder;
mod decoder_sparse;
mod flow;
mod generation;
mod kernels;

#[cfg(test)]
use decoder::PointWorkspace;
pub(crate) use decoder::SubdivisionGuide;
pub use decoder::{CornerDecoderOutput, PixalDecoder, SparseDecoderOutput};
use decoder::{structure_implicit_launch, validate_guide_count};
pub use flow::{Conditioning, Flow};
pub(crate) use flow::{Sampler, schedule, validate_projection_binding};
#[cfg(test)]
use flow::{
    conditioning_cache_slot, context_cache_offsets, downcast_f32_to_flow,
    validate_conditioning_origin,
};
use generation::channel_transform;
pub use generation::{
    CoordinateNoise, Hi3DGeneration, PIXAL_NOISE_STREAMS, PixalGeneration, PixalOutput,
    PixalSeededRequest, PixalView,
};
#[cfg(test)]
use generation::{decoder_pass_contract, flow_call_contract, transform_contract};
pub(crate) use kernels::Kernels;
use kernels::{CrossAttention, ProducerBias, SparseFlowIo, Work, spatial_phases};

pub(crate) type FlowWeights<T> = BTreeMap<String, CudaSlice<T>>;

fn wait_input<T>(device: &Device, input: &CudaSlice<T>) -> Result<()> {
    ensure!(
        input.context() == &device.ctx,
        "input device context differs from setup"
    );
    if device.stream.as_ref() != input.stream().as_ref() {
        let ready = input.stream().record_event(Some(
            cudarc::driver::sys::CUevent_flags::CU_EVENT_DISABLE_TIMING,
        ))?;
        device.stream.wait(&ready)?;
    }
    Ok(())
}

fn finite_copy(
    device: &Device,
    kernel: &CudaFunction,
    input: &CudaSlice<f32>,
    output: &CudaSlice<f32>,
) -> Result<()> {
    wait_input(device, input)?;
    ensure!(
        output.context() == &device.ctx && input.len() == output.len() && !input.is_empty(),
        "finite copy extent/context mismatch"
    );
    unsafe {
        device
            .stream
            .launch_builder(kernel)
            .arg(input)
            .arg(output)
            .arg(&(input.len() as u64))
            .launch(flat(input.len()))?;
    }
    Ok(())
}

pub(crate) fn ptr<T: DeviceRepr>(x: &CudaSlice<T>, d: &Device) -> u64 {
    x.device_ptr(&d.stream).0
}
fn zero_attention_tail(
    d: &Device,
    kernel: &CudaFunction,
    values: [u64; 3],
    rows: [usize; 3],
    width: usize,
) -> Result<()> {
    for (data, rows) in values.into_iter().zip(rows) {
        unsafe {
            d.stream
                .launch_builder(kernel)
                .arg(&data)
                .arg(&u32::try_from(rows * width)?)
                .arg(&96u32)
                .arg(&64u32)
                .launch(flat(rows * width))?;
        }
    }
    Ok(())
}

/// Kernels the flow and decoder launch outside their binders.
struct PixalOps {
    copy_finite_f32: CudaFunction,
    channel_affine_f32: CudaFunction,
    channel_affine_inverse_f32: CudaFunction,
    transpose_f32: CudaFunction,
    zero_head_tail_f16: CudaFunction,
    downcast_f16: CudaFunction,
    downcast_bf16: CudaFunction,
    qkv_gather_head_major_f16: CudaFunction,
    sparse_index_rows_f16: CudaFunction,
    heun_update_f32: CudaFunction,
    philox_normal_f32: CudaFunction,
    vision_fault: Fp16Fault,
}

impl PixalOps {
    fn load(d: &Device) -> Result<Self> {
        let q38 = cubin::module(&d.ctx, "q38_common")?;
        let vision = cubin::module(&d.ctx, "vision_ops")?;
        let flow = cubin::module(&d.ctx, "flow")?;
        let sample = cubin::module(&d.ctx, "sample")?;
        Ok(Self {
            copy_finite_f32: cubin::bind(&q38, "q38_common", "copy_finite_f32")?,
            channel_affine_f32: cubin::bind(&q38, "q38_common", "channel_affine_f32")?,
            channel_affine_inverse_f32: cubin::bind(
                &q38,
                "q38_common",
                "channel_affine_inverse_f32",
            )?,
            transpose_f32: cubin::bind(&q38, "q38_common", "transpose_f32")?,
            zero_head_tail_f16: cubin::bind(&vision, "vision_ops", "zero_head_tail_f16")?,
            downcast_f16: cubin::bind(&vision, "vision_ops", "vision_downcast_f32_to_f16_checked")?,
            downcast_bf16: cubin::bind(
                &vision,
                "vision_ops",
                "vision_downcast_f32_to_bf16_checked",
            )?,
            qkv_gather_head_major_f16: cubin::bind(
                &vision,
                "vision_ops",
                "qkv_gather_head_major_f16",
            )?,
            sparse_index_rows_f16: cubin::bind(&vision, "vision_ops", "sparse_index_rows_f16")?,
            heun_update_f32: cubin::bind(&flow, "flow", "heun_update_f32")?,
            philox_normal_f32: cubin::bind(&sample, "sample", "philox_normal_f32")?,
            vision_fault: fp16_fault(&d.ctx, &vision, "Pixal3D vision ops")?,
        })
    }
}
pub(crate) fn dense<T: DeviceRepr + Copy, const R: usize>(
    x: &CudaSlice<T>,
    d: &Device,
    shape: [u32; R],
) -> Result<Tensor<T, R>> {
    let (stride, _) = crate::backend::gpu::contracts::dense_layout(shape)?;
    view(x, &d.stream, 0, shape, stride)
}
pub(crate) fn matrix<T: Copy>(address: u64, rows: usize, width: usize) -> Result<Tensor<T, 2>> {
    let bytes = rows
        .checked_mul(width)
        .and_then(|n| n.checked_mul(size_of::<T>()))
        .context("flow matrix size overflow")?;
    unsafe {
        Tensor::new(
            address,
            [u32::try_from(rows)?, u32::try_from(width)?],
            [width as u64, 1],
            bytes as u64,
        )
    }
}

pub(crate) fn run_linear_f32(
    d: &Device,
    blas: &Blas,
    kernels: &Kernels,
    linear: Linear<f32>,
    rows: usize,
    buffers: [u64; 2],
    silu: bool,
) -> Result<()> {
    let [input, output] = buffers;
    blas.linear_f32(
        linear.weight,
        matrix(input, rows, linear.weight.shape[1] as usize)?,
        &mut TensorMut(matrix(output, rows, linear.weight.shape[0] as usize)?),
    )?;
    let width = linear.weight.shape[0];
    unsafe {
        let mut launch = d
            .stream
            .launch_builder(if silu { &kernels.silu } else { &kernels.bias });
        launch.arg(&output).arg(&linear.bias.ptr).arg(&output);
        launch
            .arg(
                &(if silu {
                    rows as u32 * width
                } else {
                    rows as u32
                }),
            )
            .arg(&width)
            .launch(flat(rows * width as usize))?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) struct Linear<T> {
    pub(crate) weight: Tensor<T, 2>,
    pub(crate) bias: Tensor<T, 1>,
}
impl<T: DeviceRepr + Copy> Linear<T> {
    pub(crate) fn bind(
        weights: &FlowWeights<T>,
        d: &Device,
        name: &str,
        shape: [usize; 2],
    ) -> Result<Self> {
        let weight = weights
            .get(&format!("{name}.weight"))
            .with_context(|| format!("linear weight missing: {name}"))?;
        let bias = weights
            .get(&format!("{name}.bias"))
            .with_context(|| format!("linear bias missing: {name}"))?;
        Ok(Self {
            weight: dense(weight, d, [shape[0] as u32, shape[1] as u32])?,
            bias: dense(bias, d, [shape[0] as u32])?,
        })
    }
}
pub(super) fn encode_flow_bf16_host(
    name: &str,
    values: &[f32],
    fp16_store: bool,
) -> Result<Vec<bf16>> {
    let mut out: Vec<bf16> = values.iter().map(|&v| bf16::from_f32(v)).collect();
    ensure!(out.iter().all(|v| v.is_finite()), "non-finite {name}");
    if fp16_store {
        crate::format::tensors::bf16_table_to_runtime_half(name, &mut out)?;
    }
    Ok(out)
}

pub(super) fn encode_flow_bf16_bytes(
    name: &str,
    bytes: &[u8],
    fp16_store: bool,
) -> Result<Vec<bf16>> {
    ensure!(
        bytes.len().is_multiple_of(4),
        "{name}: F32 weight is {} bytes",
        bytes.len()
    );
    let values: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    encode_flow_bf16_host(name, &values, fp16_store)
}

/// The F16 word of an F32 value: one rounding, inside the range the kernels of sm75 accept
/// (`ff_fp16_in_range`: finite and from -65504 to 65504 before the rounding).
fn f16_word(name: &str, value: f32) -> Result<f16> {
    ensure!(
        value.abs() <= 65504.0,
        "{name}: value {value} is outside the range of F16"
    );
    Ok(f16::from_f32(value))
}

pub trait FlowElement: DeviceRepr + Copy + Default + ValidAsZeroBits {
    type Parameters: DeviceRepr + Copy + ValidAsZeroBits;
    const HALF: bool;
    /// F32 values in the stored words of the flow: the BF16 word of the value where the device
    /// stores BF16, its F16 word (one rounding) where it stores F16; a value outside the range
    /// of the stored words is an error.
    fn encode_host(name: &str, values: &[f32], fp16_store: bool) -> Result<Vec<Self>>;
    fn prepare(
        blas: &mut Blas,
        rows: usize,
        weights: (Tensor<Self, 2>, Tensor<Self, 1>),
    ) -> Result<()>;
    fn linear(
        blas: &Blas,
        weights: (Tensor<Self, 2>, Tensor<Self, 1>),
        x: Tensor<Self, 2>,
        y: &mut TensorMut<Self, 2>,
        prefilled: bool,
    ) -> Result<()>;
    fn attention(
        op: &mut Flash,
        q: &CudaSlice<Self>,
        k: &CudaSlice<Self>,
        v: &CudaSlice<Self>,
        output: &mut CudaSlice<Self>,
        shape: Shape,
        offsets: [usize; 2],
    ) -> Result<()>;
}
impl FlowElement for bf16 {
    type Parameters = bf16;
    const HALF: bool = false;
    fn encode_host(name: &str, values: &[f32], fp16_store: bool) -> Result<Vec<Self>> {
        if !fp16_store {
            let words: Vec<bf16> = values.iter().map(|&v| bf16::from_f32(v)).collect();
            ensure!(words.iter().all(|v| v.is_finite()), "non-finite {name}");
            return Ok(words);
        }
        values
            .iter()
            .map(|&v| Ok(bf16::from_bits(f16_word(name, v)?.to_bits())))
            .collect()
    }
    fn prepare(
        blas: &mut Blas,
        rows: usize,
        weights: (Tensor<Self, 2>, Tensor<Self, 1>),
    ) -> Result<()> {
        blas.prepare_biased(
            rows as u32,
            weights.0.shape[0],
            weights.0.shape[1],
            weights.1,
            LinearBiasMode::BeforeOutputRound,
        )
    }
    fn linear(
        blas: &Blas,
        weights: (Tensor<Self, 2>, Tensor<Self, 1>),
        x: Tensor<Self, 2>,
        y: &mut TensorMut<Self, 2>,
        prefilled: bool,
    ) -> Result<()> {
        ensure!(!prefilled, "BF16 prefilled flow linear is unsupported");
        blas.linear_biased(
            weights.0,
            weights.1,
            x,
            y,
            LinearBiasMode::BeforeOutputRound,
        )
    }
    fn attention(
        op: &mut Flash,
        q: &CudaSlice<Self>,
        k: &CudaSlice<Self>,
        v: &CudaSlice<Self>,
        output: &mut CudaSlice<Self>,
        shape: Shape,
        offsets: [usize; 2],
    ) -> Result<()> {
        ensure!(
            offsets == [0, 0],
            "BF16 attention cache offsets are unsupported"
        );
        op.run(q, shape.q_heads * shape.head_dim, k, v, output, shape)
    }
}
impl FlowElement for f16 {
    type Parameters = f32;
    const HALF: bool = true;
    fn encode_host(name: &str, values: &[f32], _fp16_store: bool) -> Result<Vec<Self>> {
        values.iter().map(|&v| f16_word(name, v)).collect()
    }
    fn prepare(
        blas: &mut Blas,
        _rows: usize,
        _weights: (Tensor<Self, 2>, Tensor<Self, 1>),
    ) -> Result<()> {
        blas.prepare_f16_biased()
    }
    fn linear(
        blas: &Blas,
        weights: (Tensor<Self, 2>, Tensor<Self, 1>),
        x: Tensor<Self, 2>,
        y: &mut TensorMut<Self, 2>,
        prefilled: bool,
    ) -> Result<()> {
        if prefilled {
            blas.linear_f16_prefilled(weights.0, weights.1, x, y)
        } else {
            blas.linear_f16_biased(weights.0, weights.1, x, y)
        }
    }
    fn attention(
        op: &mut Flash,
        q: &CudaSlice<Self>,
        k: &CudaSlice<Self>,
        v: &CudaSlice<Self>,
        output: &mut CudaSlice<Self>,
        shape: Shape,
        offsets: [usize; 2],
    ) -> Result<()> {
        let count = shape.kv_heads * shape.capacity * shape.head_dim;
        op.run_f16(
            &q.slice(..),
            shape.q_heads * shape.head_dim,
            &k.slice(offsets[0]..offsets[0] + count),
            &v.slice(offsets[1]..offsets[1] + count),
            &mut output.slice_mut(..),
            (shape.rows, shape.capacity, shape.capacity),
        )
    }
}
impl<T: FlowElement> Linear<T> {
    pub(crate) fn prepare(self, blas: &mut Blas, rows: usize) -> Result<()> {
        T::prepare(blas, rows, (self.weight, self.bias))
    }
    pub(crate) fn run(self, blas: &Blas, rows: usize, input: u64, output: u64) -> Result<()> {
        T::linear(
            blas,
            (self.weight, self.bias),
            matrix(input, rows, self.weight.shape[1] as usize)?,
            &mut TensorMut(matrix(output, rows, self.weight.shape[0] as usize)?),
            false,
        )
    }
    fn run_prefilled(self, blas: &Blas, rows: usize, input: u64, output: u64) -> Result<()> {
        T::linear(
            blas,
            (self.weight, self.bias),
            matrix(input, rows, self.weight.shape[1] as usize)?,
            &mut TensorMut(matrix(output, rows, self.weight.shape[0] as usize)?),
            true,
        )
    }
}

pub(crate) struct Block<T: FlowElement> {
    pub(crate) qkv: Linear<T>,
    pub(crate) self_out: Linear<T>,
    pub(crate) cross_q: Linear<T>,
    pub(crate) cross_kv: Linear<T>,
    pub(crate) cross_out: Linear<T>,
    pub(crate) projection: Option<Linear<T>>,
    pub(crate) fc1: Linear<T>,
    pub(crate) fc2: Linear<T>,
    pub(crate) norm_weight: u64,
    pub(crate) norm_bias: u64,
    pub(crate) modulation: u64,
    pub(crate) gamma: [u64; 4],
}
