use crate::backend::cuda::contracts::SeqRef;
use crate::backend::cuda::contracts::Tensor;
use crate::backend::cuda::contracts::dense_layout;
use crate::backend::cuda::contracts::spans_disjoint;
use crate::backend::cuda::cubin;
use crate::backend::cuda::ops::common::{Fp16Fault, fp16_fault, run_fp16_fault};
use crate::backend::gpu::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use crate::backend::setup::DeviceArchitecture;
use anyhow::{Result, ensure};
use half::bf16;
use std::sync::Arc;

pub(crate) fn gated_residual_symbol(
    arch: &DeviceArchitecture,
    dtype: safetensors::Dtype,
) -> Result<&'static str> {
    match dtype {
        safetensors::Dtype::BF16 => Ok("normalized_gate_residual"),
        safetensors::Dtype::F16 if arch.fp16_stored_half() => Ok("normalized_gate_residual_fp16"),
        _ => {
            anyhow::bail!("unsupported gated residual activation storage {dtype:?} on this device")
        }
    }
}

#[derive(Clone, Copy)]
pub struct GatedResidualViews {
    pub input: Tensor<bf16, 3>,
    pub projection: Tensor<bf16, 2>,
    pub q_weight: Tensor<bf16, 2>,
    pub k_weight: Tensor<bf16, 2>,
    pub mask: Tensor<u8, 1>,
    pub output: Tensor<bf16, 3>,
    pub gates: Tensor<f32, 2>,
    pub sequence: SeqRef,
}

fn dense<T: Copy, const R: usize>(v: Tensor<T, R>) -> Result<(u64, u64)> {
    v.validate()?;
    ensure!(
        v.stride == dense_layout(v.shape)?.0,
        "gated residual views must be dense"
    );
    Ok((v.ptr, v.span_bytes))
}

fn geometry(v: GatedResidualViews) -> Result<([i32; 3], u32)> {
    v.sequence.validate()?;
    let spans = [
        dense(v.input)?,
        dense(v.projection)?,
        dense(v.q_weight)?,
        dense(v.k_weight)?,
        dense(v.mask)?,
        dense(v.output)?,
        dense(v.gates)?,
        (v.sequence.ptr, 32),
    ];
    let [rows, copies, width] = v.input.shape;
    let projected = (u64::from(copies) + 1) * u64::from(width);
    let blocks = u64::from(rows) * u64::from(copies);
    ensure!(
        projected <= i32::MAX as u64 && blocks <= i32::MAX as u64,
        "gated residual extent overflow"
    );
    ensure!(
        v.projection.shape == [rows, projected as u32]
            && v.q_weight.shape == [copies, width]
            && v.k_weight.shape == [copies, width]
            && v.mask.shape == [rows]
            && v.gates.shape == [rows, copies]
            && v.output.shape == v.input.shape,
        "gated residual projection/stream geometry"
    );
    for (index, &(ptr, bytes)) in spans.iter().enumerate() {
        for &(other, count) in &spans[index + 1..] {
            ensure!(
                spans_disjoint(ptr, bytes, other, count)?,
                "gated residual views overlap"
            );
        }
    }
    Ok(([rows as i32, copies as i32, width as i32], blocks as u32))
}

/// Per-stream normalization with published BF16 norm weights and an F32 gate.
pub struct GatedResidualPlan {
    kernel: CudaFunction,
    views: GatedResidualViews,
    shape: [i32; 3],
    epsilon: f32,
    clamp: f32,
    scale: f32,
    grid: LaunchConfig,
    fp16_fault: Fp16Fault,
}

impl GatedResidualPlan {
    pub fn new(
        ctx: &Arc<CudaContext>,
        views: GatedResidualViews,
        epsilon: f32,
        clamp: f32,
    ) -> Result<Self> {
        Self::with_activation_dtype(ctx, views, epsilon, clamp, safetensors::Dtype::BF16)
    }

    /// Input, projection and residual share one physical format. Both norm weights carry BF16 words.
    pub fn with_activation_dtype(
        ctx: &Arc<CudaContext>,
        views: GatedResidualViews,
        epsilon: f32,
        clamp: f32,
        dtype: safetensors::Dtype,
    ) -> Result<Self> {
        #[cfg(feature = "cuda")]
        let arch = DeviceArchitecture::Cuda(cubin::capability(ctx)?);
        #[cfg(feature = "rocm")]
        let arch = DeviceArchitecture::Hip(ctx.architecture().to_owned());
        let symbol = gated_residual_symbol(&arch, dtype)?;
        let (shape, blocks) = geometry(views)?;
        ensure!(
            epsilon.is_finite() && epsilon > 0.0 && clamp.is_finite() && clamp > 0.0,
            "gated residual requires positive finite epsilon/clamp"
        );
        let module = cubin::module(ctx, "gated_residual")?;
        let fp16_fault = if dtype == safetensors::Dtype::BF16 {
            fp16_fault(ctx, &module, "gated residual")?
        } else {
            Fp16Fault::default()
        };
        Ok(Self {
            kernel: module.load_function(symbol)?,
            views,
            shape,
            epsilon,
            clamp,
            scale: f64::from(shape[2]).sqrt().recip() as f32,
            grid: LaunchConfig {
                grid_dim: (blocks, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            },
            fp16_fault,
        })
    }

    pub fn run(&self, stream: &Arc<CudaStream>) -> Result<()> {
        let v = self.views;
        run_fp16_fault(&self.fp16_fault, stream, || unsafe {
            stream
                .launch_builder(&self.kernel)
                .arg(&v.input.ptr)
                .arg(&v.projection.ptr)
                .arg(&v.q_weight.ptr)
                .arg(&v.k_weight.ptr)
                .arg(&v.mask.ptr)
                .arg(&v.sequence.ptr)
                .arg(&v.output.ptr)
                .arg(&v.gates.ptr)
                .arg(&self.shape[0])
                .arg(&self.shape[1])
                .arg(&self.shape[2])
                .arg(&self.epsilon)
                .arg(&self.clamp)
                .arg(&self.scale)
                .launch(self.grid)?;
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests;
