//! Typed Linear views; all BF16 plans execute through the shared Blas handle.
//! Typed linear views with explicit native input and output formats.
#[cfg(feature = "cuda")]
pub(in crate::backend::gpu) mod calibrate;
#[cfg(feature = "cuda")]
mod cuda;
pub mod quantize;
#[cfg(feature = "cuda")]
pub(crate) mod skinny_fault;
#[cfg(feature = "cuda")]
use cuda as backend_ops;
#[cfg(feature = "rocm")]
mod hip;
#[cfg(feature = "rocm")]
use hip as backend_ops;

use super::common::{Fp16Fault, fp16_fault, run_fp16_fault, run_fp16_fault_when};
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::contracts::RowDomain;
use crate::backend::gpu::contracts::Scratch;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
#[cfg(feature = "cuda")]
use crate::backend::gpu::contracts::no_overlap;
use crate::backend::gpu::weights::WeightCatalog;
use crate::backend::gpu::{
    CudaContext, CudaFunction, CudaModule, CudaStream, DevicePtr, PushKernelArg,
};
use crate::format::checkpoint::manifest::glm5_next;
use crate::numerics::fp8::Fp8ScaleLayout;
use crate::plan::op_contract::ExecutionPhase;
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::sync::Arc;
pub(crate) struct ClippedLinear {
    pub(crate) weight: CudaSlice<bf16>,
    pub(crate) shape: [u32; 2],
    pub(crate) bounds: Option<[CudaSlice<bf16>; 4]>,
}

impl ClippedLinear {
    pub(crate) fn take(
        catalog: &mut WeightCatalog,
        name: &str,
        shape: [u32; 2],
        bounds: Option<&str>,
    ) -> Result<Self> {
        let weight = catalog.take_bf16(name, &[shape[0] as usize, shape[1] as usize])?;
        let bounds = bounds
            .map(|prefix| -> Result<_> {
                Ok([
                    catalog.take_bf16(&format!("{prefix}.input_min"), &[])?,
                    catalog.take_bf16(&format!("{prefix}.input_max"), &[])?,
                    catalog.take_bf16(&format!("{prefix}.output_min"), &[])?,
                    catalog.take_bf16(&format!("{prefix}.output_max"), &[])?,
                ])
            })
            .transpose()?;
        Ok(Self {
            weight,
            shape,
            bounds,
        })
    }

    pub(crate) fn prepare(&self, blas: &super::blas::Blas, rows: u32) -> Result<()> {
        blas.prepare_request_fixed(rows, self.shape[0], self.shape[1])
    }

    pub(crate) fn run(
        &self,
        stream: &Arc<CudaStream>,
        blas: &super::blas::Blas,
        clamp: &CudaFunction,
        input: Tensor<bf16, 2>,
        scratch: TensorMut<bf16, 2>,
        output: &mut TensorMut<bf16, 2>,
    ) -> Result<()> {
        let x = if let Some(bounds) = &self.bounds {
            ensure!(
                input.shape == scratch.0.shape,
                "clamp scratch extent differs"
            );
            disjoint(&input, &scratch.0)?;
            let count = u64::from(input.shape[0]) * u64::from(input.shape[1]);
            unsafe {
                stream
                    .launch_builder(clamp)
                    .arg(&input.ptr)
                    .arg(&scratch.0.ptr)
                    .arg(&count)
                    .arg(&bounds[0])
                    .arg(&bounds[1])
                    .launch(crate::backend::gpu::ops::common::flat(count as usize))?;
            }
            scratch.0
        } else {
            input
        };
        blas.linear_typed(
            crate::plan::op_contract::ExecutionPhase::Prefill,
            LinearWeightRef::Bf16(crate::backend::gpu::contracts::view(
                &self.weight,
                stream,
                0,
                self.shape,
                [u64::from(self.shape[1]), 1],
            )?),
            x,
            output,
        )?;
        if let Some(bounds) = &self.bounds {
            let count = u64::from(output.0.shape[0]) * u64::from(output.0.shape[1]);
            unsafe {
                stream
                    .launch_builder(clamp)
                    .arg(&output.0.ptr)
                    .arg(&output.0.ptr)
                    .arg(&count)
                    .arg(&bounds[2])
                    .arg(&bounds[3])
                    .launch(crate::backend::gpu::ops::common::flat(count as usize))?;
            }
        }
        Ok(())
    }
}

/// Native BF16 operands with an unrounded FP32 output on the shared skinny tile.
pub struct Bf16F32Plan {
    kernel: CudaFunction,
    input: Tensor<bf16, 2>,
    weight: Tensor<bf16, 2>,
    output: Tensor<f32, 2>,
    shape: [i32; 3],
}

fn bf16_f32_shape(
    input: Tensor<bf16, 2>,
    weight: Tensor<bf16, 2>,
    output: Tensor<f32, 2>,
) -> Result<[i32; 3]> {
    use crate::backend::gpu::contracts::dense_layout;
    use crate::backend::gpu::contracts::spans_disjoint;
    input.validate()?;
    weight.validate()?;
    output.validate()?;
    let [rows, width] = input.shape;
    let columns = weight.shape[0];
    ensure!(
        (1..=16).contains(&rows)
            && width.is_multiple_of(256)
            && width <= i32::MAX as u32
            && columns <= i32::MAX as u32,
        "BF16 to F32 skinny projection requires M1..16 and K divisible by256"
    );
    ensure!(
        input.stride == dense_layout(input.shape)?.0
            && weight.stride == dense_layout(weight.shape)?.0
            && output.stride == dense_layout(output.shape)?.0
            && weight.shape[1] == width
            && output.shape == [rows, columns],
        "BF16 to F32 projection shape/stride mismatch"
    );
    let spans = [
        (input.ptr, input.span_bytes),
        (weight.ptr, weight.span_bytes),
        (output.ptr, output.span_bytes),
    ];
    ensure!(
        input.ptr.is_multiple_of(16) && weight.ptr.is_multiple_of(16),
        "BF16 to F32 projection requires16byte input/weight alignment"
    );
    for (i, &(ptr, bytes)) in spans.iter().enumerate() {
        for &(other, count) in &spans[i + 1..] {
            ensure!(
                spans_disjoint(ptr, bytes, other, count)?,
                "BF16 to F32 projection overlap"
            );
        }
    }
    Ok([rows as i32, columns as i32, width as i32])
}

pub(in crate::backend::gpu) const fn skinny_stage_bytes(rows: usize) -> u32 {
    backend_ops::skinny_stage_bytes(rows)
}

impl Bf16F32Plan {
    pub fn new(
        ctx: &Arc<CudaContext>,
        input: Tensor<bf16, 2>,
        weight: Tensor<bf16, 2>,
        output: Tensor<f32, 2>,
    ) -> Result<Self> {
        let module = crate::backend::gpu::cubin::module(ctx, "gemm_skinny")?;
        Self::bind(
            crate::backend::gpu::cubin::bind(&module, "gemm_skinny", "gemm_skinny_bf16_f32")?,
            input,
            weight,
            output,
        )
    }

    pub(crate) fn bind(
        kernel: CudaFunction,
        input: Tensor<bf16, 2>,
        weight: Tensor<bf16, 2>,
        output: Tensor<f32, 2>,
    ) -> Result<Self> {
        let shape = bf16_f32_shape(input, weight, output)?;
        Ok(Self {
            kernel,
            input,
            weight,
            output,
            shape,
        })
    }

    pub fn run(&self, stream: &Arc<CudaStream>) -> Result<()> {
        let [rows, columns, width] = self.shape;
        let leading = i64::from(width);
        unsafe {
            stream
                .launch_builder(&self.kernel)
                .arg(&self.weight.ptr)
                .arg(&self.input.ptr)
                .arg(&self.output.ptr)
                .arg(&columns)
                .arg(&width)
                .arg(&leading)
                .arg(&rows)
                .launch(crate::backend::gpu::LaunchConfig {
                    grid_dim: ((columns as u32).div_ceil(16), 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: skinny_stage_bytes(rows as usize),
                })?;
        }
        Ok(())
    }
}

/// Explicit visible bias boundary; the caller's numerical contract selects it.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum LinearBiasMode {
    BeforeOutputRound,
    AfterOutputRound,
}
#[derive(Clone, Copy, Debug)]
pub(crate) enum Fp8ScaleRef {
    Bf16(Tensor<bf16, 2>),
    F32(Tensor<f32, 2>),
    E8m0(Tensor<u8, 2>),
}

impl Fp8ScaleRef {
    fn ptr(self) -> u64 {
        match self {
            Self::Bf16(t) => t.ptr,
            Self::F32(t) => t.ptr,
            Self::E8m0(t) => t.ptr,
        }
    }

    fn disjoint<T: Copy>(self, other: &Tensor<T, 2>) -> Result<()> {
        match self {
            Self::Bf16(t) => disjoint(&t, other),
            Self::F32(t) => disjoint(&t, other),
            Self::E8m0(t) => disjoint(&t, other),
        }
    }
    /// # Safety
    /// The native allocation matches dtype and remains live through every use of this view.
    unsafe fn new(
        ptr: u64,
        shape: [u32; 2],
        bytes: u64,
        dtype: safetensors::Dtype,
    ) -> Result<Self> {
        let stride = [u64::from(shape[1]), 1];
        Ok(match dtype {
            safetensors::Dtype::BF16 => {
                Self::Bf16(unsafe { Tensor::new(ptr, shape, stride, bytes)? })
            }
            safetensors::Dtype::F32 => {
                Self::F32(unsafe { Tensor::new(ptr, shape, stride, bytes)? })
            }
            safetensors::Dtype::F8_E8M0 => {
                Self::E8m0(unsafe { Tensor::new(ptr, shape, stride, bytes)? })
            }
            _ => anyhow::bail!("unsupported native FP8 scale dtype {dtype:?}"),
        })
    }

    pub(crate) fn validate(self, codes: &Tensor<u8, 2>, layout: Fp8ScaleLayout) -> Result<()> {
        match self {
            Self::Bf16(scale) => {
                Self::validate_tensor(codes, scale, layout, safetensors::Dtype::BF16)
            }
            Self::F32(scale) => {
                Self::validate_tensor(codes, scale, layout, safetensors::Dtype::F32)
            }
            Self::E8m0(scale) => {
                Self::validate_tensor(codes, scale, layout, safetensors::Dtype::F8_E8M0)
            }
        }
    }

    fn validate_tensor<T: Copy>(
        codes: &Tensor<u8, 2>,
        scale: Tensor<T, 2>,
        layout: Fp8ScaleLayout,
        dtype: safetensors::Dtype,
    ) -> Result<()> {
        codes.validate()?;
        scale.validate()?;
        ensure!(
            codes.shape.iter().all(|&n| n <= i32::MAX as u32)
                && codes.stride == [u64::from(codes.shape[1]), 1]
                && codes.span_bytes == u64::from(codes.shape[0]) * u64::from(codes.shape[1]),
            "invalid native FP8 code extent"
        );
        let shape = layout.scale_shape(codes.shape[0], codes.shape[1]);
        ensure!(
            dtype == layout.scale_dtype()
                && scale.shape.map(|n| n as usize) == shape
                && scale.stride == [shape[1] as u64, 1],
            "native FP8 scale dtype/grid mismatch: view={dtype:?} layout={layout:?} shape={:?} stride={:?}",
            scale.shape,
            scale.stride
        );
        let bytes = u64::from(scale.shape[0])
            .checked_mul(u64::from(scale.shape[1]))
            .and_then(|n| n.checked_mul(size_of::<T>() as u64))
            .context("native FP8 scale byte extent overflow")?;
        ensure!(
            scale.span_bytes == bytes,
            "native FP8 scale allocation extent mismatch"
        );
        crate::backend::gpu::contracts::no_overlap(codes, &scale, "FP8 codes", "FP8 scales")
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum LinearWeightRef {
    Bf16(Tensor<bf16, 2>),
    Fp8 {
        codes: Tensor<u8, 2>,
        scale: Fp8ScaleRef,
        layout: Fp8ScaleLayout,
    },
    #[cfg(feature = "cuda")]
    NvFp4 {
        codes: Tensor<u8, 2>,
        scale: Tensor<u8, 2>,
        global_scale: Tensor<f32, 1>,
    },
}

pub(crate) fn validate_nvfp4(
    codes: &Tensor<u8, 2>,
    scale: &Tensor<u8, 2>,
    global_scale: &Tensor<f32, 1>,
) -> Result<[u32; 2]> {
    codes.validate()?;
    scale.validate()?;
    global_scale.validate()?;
    let [n, packed_k] = codes.shape;
    let k = packed_k.checked_mul(2).context("NVFP4 K extent overflow")?;
    ensure!(
        n <= i32::MAX as u32
            && k <= i32::MAX as u32
            && k.is_multiple_of(16)
            && codes.stride == [u64::from(packed_k), 1]
            && codes.span_bytes == u64::from(n) * u64::from(packed_k),
        "invalid NVFP4 code extent"
    );
    let groups = k / 16;
    ensure!(
        scale.shape == [n, groups]
            && scale.stride == [u64::from(groups), 1]
            && scale.span_bytes == u64::from(n) * u64::from(groups),
        "NVFP4 scale extent mismatch"
    );
    ensure!(
        global_scale.shape == [1]
            && global_scale.stride == [1]
            && global_scale.span_bytes == size_of::<f32>() as u64,
        "NVFP4 global scale extent mismatch"
    );
    crate::backend::gpu::contracts::no_overlap(codes, scale, "NVFP4 codes", "NVFP4 scales")?;
    crate::backend::gpu::contracts::no_overlap(
        codes,
        global_scale,
        "NVFP4 codes",
        "NVFP4 global scale",
    )?;
    crate::backend::gpu::contracts::no_overlap(
        scale,
        global_scale,
        "NVFP4 scales",
        "NVFP4 global scale",
    )?;
    Ok([n, k])
}

#[cfg(feature = "cuda")]
struct SharedStripeOps {
    aligned: CudaFunction,
    residual: CudaFunction,
    tail: CudaFunction,
    swiglu: CudaFunction,
    group: CudaFunction,
}

#[cfg(feature = "cuda")]
type NvFp4Parts = (Tensor<u8, 2>, Tensor<u8, 2>, Tensor<f32, 1>, [u32; 2]);

#[cfg(feature = "cuda")]
fn nvfp4_stripe_parts(weight: LinearWeightRef) -> Result<NvFp4Parts> {
    let LinearWeightRef::NvFp4 {
        codes,
        scale,
        global_scale,
    } = weight
    else {
        anyhow::bail!("NVFP4 stripe kernel requires NVFP4 weights");
    };
    let shape = validate_nvfp4(&codes, &scale, &global_scale)?;
    Ok((codes, scale, global_scale, shape))
}

#[cfg(feature = "cuda")]
pub(crate) struct NvFp4Ops {
    hopper: Option<HopperNvFp4>,
    dequant: CudaFunction,
    small: Vec<CudaFunction>,
    shared_stripe: Option<SharedStripeOps>,
    mma_m32: Option<CudaFunction>,
    mma_m64: CudaFunction,
    mma_m128: CudaFunction,
    check_f16_io: Option<CudaFunction>,
    fp16_fault: Fp16Fault,
    plan: crate::plan::linear::NvFp4MMaxPlan,
    triple: Option<[CudaFunction; 2]>,
}

#[cfg(feature = "cuda")]
impl NvFp4Ops {
    pub fn new(device: &crate::backend::gpu::Device) -> Result<Self> {
        use cudarc::driver::sys::CUfunction_attribute as F;
        let ctx = &device.ctx;
        let rows = crate::plan::linear::MAX_SKINNY_ROWS;
        let plan = crate::plan::linear::NvFp4MMaxPlan::derive(&device.info)?;
        eprintln!("{}", serde_json::json!({"nvfp4_prefill_plan": &plan}));
        let module = crate::backend::gpu::cubin::module(ctx, "nvfp4_linear")?;
        let small = (1..=rows)
            .map(|row| {
                let name = if row == 1 {
                    "nvfp4_gemv_bf16".to_owned()
                } else {
                    format!("nvfp4_skinny_bf16_m{row}")
                };
                crate::backend::gpu::cubin::bind(&module, "nvfp4_linear", &name)
            })
            .collect::<Result<Vec<_>>>()?;
        let bind_mma = |name: &str, min_blocks: u32| -> Result<CudaFunction> {
            let function = crate::backend::gpu::cubin::bind(&module, "nvfp4_linear", name)?;
            let local = function.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
            let active = function.occupancy_max_active_blocks_per_multiprocessor(256, 0, None)?;
            ensure!(
                function.max_threads_per_block()? >= 256 && local == 0 && active >= min_blocks,
                "{name} failed 256-thread residency check: local={local} active={active} min={min_blocks}"
            );
            Ok(function)
        };
        let mma_m32 = (plan.sm == 89)
            .then(|| bind_mma("nvfp4_mma_bf16_m32", 4))
            .transpose()?;
        let mma_m64 = bind_mma("nvfp4_mma_bf16_m64", 1)?;
        let mma_m128 = bind_mma("nvfp4_mma_bf16_m128", 1)?;
        let triple = Self::three_stage(ctx, &module, [&mma_m64, &mma_m128])?;
        Ok(Self {
            hopper: HopperNvFp4::bind(device)?,
            dequant: crate::backend::gpu::cubin::bind(
                &module,
                "nvfp4_linear",
                "nvfp4_dequant_bf16",
            )?,
            check_f16_io: device
                .info
                .arch
                .fp16_stored_half()
                .then(|| {
                    crate::backend::gpu::cubin::bind(&module, "nvfp4_linear", "nvfp4_check_f16_io")
                })
                .transpose()?,
            fp16_fault: fp16_fault(ctx, &module, "NVFP4 projection")?,
            small,
            mma_m32,
            mma_m64,
            shared_stripe: Self::load_shared_stripe(ctx, &module, plan.sm)?,
            mma_m128,
            plan,
            triple,
        })
    }

    fn load_shared_stripe(
        ctx: &Arc<CudaContext>,
        module: &Arc<CudaModule>,
        sm: u32,
    ) -> Result<Option<SharedStripeOps>> {
        use cudarc::driver::sys::CUfunction_attribute as F;
        let name = match sm {
            89 => "nvfp4_linear_stripe_tail",
            80 | 120 | 121 => "nvfp4_linear_stripe",
            _ => return Ok(None),
        };
        let stripe = crate::backend::gpu::cubin::module(ctx, name)?;
        let aligned = if sm == 89 {
            crate::backend::gpu::cubin::bind(module, "nvfp4_linear", "nvfp4_gemv_ada_stripe")?
        } else {
            crate::backend::gpu::cubin::bind(&stripe, name, "nvfp4_gemv_ada_stripe")?
        };
        let residual = if sm == 89 {
            crate::backend::gpu::cubin::bind(
                module,
                "nvfp4_linear",
                "nvfp4_gemv_ada_stripe_residual",
            )?
        } else {
            crate::backend::gpu::cubin::bind(&stripe, name, "nvfp4_gemv_ada_stripe_residual")?
        };
        let swiglu = if sm == 89 {
            crate::backend::gpu::cubin::bind(
                module,
                "nvfp4_linear",
                "nvfp4_gemv_ada_stripe_swiglu",
            )?
        } else {
            crate::backend::gpu::cubin::bind(&stripe, name, "nvfp4_gemv_ada_stripe_swiglu")?
        };
        let group = if sm == 89 {
            crate::backend::gpu::cubin::bind(module, "nvfp4_linear", "nvfp4_gemv_ada_stripe_group")?
        } else {
            crate::backend::gpu::cubin::bind(&stripe, name, "nvfp4_gemv_ada_stripe_group")?
        };
        let tail = crate::backend::gpu::cubin::bind(&stripe, name, "nvfp4_gemv_stripe_tail")?;
        for (symbol, f, threads, min_blocks) in [
            ("nvfp4_gemv_ada_stripe", &aligned, 128u32, 1usize),
            ("nvfp4_gemv_ada_stripe_residual", &residual, 128, 1),
            ("nvfp4_gemv_stripe_tail", &tail, 128, 1),
            ("nvfp4_gemv_ada_stripe_swiglu", &swiglu, 256, 6),
            ("nvfp4_gemv_ada_stripe_group", &group, 256, 6),
        ] {
            let local = f.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
            let regs = f.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?;
            let resident = f.occupancy_max_active_blocks_per_multiprocessor(threads, 0, None)?;
            ensure!(
                local == 0 && regs > 0 && resident >= min_blocks as u32,
                "{symbol} failed {threads}-thread resource check: regs={regs} local={local} resident={resident} min={min_blocks}"
            );
        }
        Ok(Some(SharedStripeOps {
            aligned,
            residual,
            tail,
            swiglu,
            group,
        }))
    }

    fn small_kernel(&self, m: usize, n: u32, k: u32) -> &CudaFunction {
        if m == 1
            && let Some(stripe) = &self.shared_stripe
        {
            return if n.is_multiple_of(4) && k.is_multiple_of(1024) {
                &stripe.aligned
            } else {
                &stripe.tail
            };
        }
        &self.small[m - 1]
    }

    pub(crate) fn direct_max_rows(&self) -> usize {
        self.plan.m_max - 1
    }

    fn check_f16_io(
        &self,
        stream: &Arc<CudaStream>,
        input: Tensor<bf16, 2>,
        output: Tensor<bf16, 2>,
    ) -> Result<()> {
        if let Some(check) = &self.check_f16_io {
            let inputs = u64::from(input.shape[0]) * u64::from(input.shape[1]);
            let outputs = u64::from(output.shape[0]) * u64::from(output.shape[1]);
            // The projection views cover contiguous physical FP16 words on sm75.
            unsafe {
                stream
                    .launch_builder(check)
                    .arg(&input.ptr)
                    .arg(&inputs)
                    .arg(&output.ptr)
                    .arg(&outputs)
                    .launch(crate::backend::gpu::ops::common::grid(
                        inputs.max(outputs).div_ceil(256).min(65535) as usize,
                        256,
                    ))?;
            }
        }
        Ok(())
    }

    pub(in crate::backend::gpu) fn require_rows(&self, rows: usize) -> Result<()> {
        ensure!(
            rows > 0 && self.small.len() >= rows,
            "direct NVFP4 rows={rows} exceeds bound table={}",
            self.small.len()
        );
        Ok(())
    }

    const THREE_BYTES: [u32; 2] = [41_472, 69_120];

    fn three_stage(
        ctx: &Arc<CudaContext>,
        module: &Arc<CudaModule>,
        parents: [&CudaFunction; 2],
    ) -> Result<Option<[CudaFunction; 2]>> {
        use cudarc::driver::sys::CUfunction_attribute as F;
        if crate::backend::gpu::cubin::capability(ctx)? != 80
            || crate::backend::gpu::optin_shared_bytes(ctx)? < 2 * Self::THREE_BYTES[1] as usize
        {
            return Ok(None);
        }
        let bind = |index: usize, name: &str| -> Result<CudaFunction> {
            let f = crate::backend::gpu::cubin::bind(module, "nvfp4_linear", name)?;
            let bytes = Self::THREE_BYTES[index];
            ensure!(
                f.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)? == 0,
                "{name} has local memory"
            );
            crate::backend::gpu::set_max_dynamic_shared_bytes(&f, bytes)?;
            let active =
                f.occupancy_max_active_blocks_per_multiprocessor(256, bytes as usize, None)?;
            let parent =
                parents[index].occupancy_max_active_blocks_per_multiprocessor(256, 0, None)?;
            ensure!(
                active > 0 && active >= parent,
                "{name} residency {active} below parent {parent}"
            );
            Ok(f)
        };
        Ok(Some([
            bind(0, "nvfp4_mma_bf16_m64_three")?,
            bind(1, "nvfp4_mma_bf16_m128_three")?,
        ]))
    }

    pub fn materialize(
        &self,
        stream: &Arc<CudaStream>,
        codes: Tensor<u8, 2>,
        scale: Tensor<u8, 2>,
        global_scale: Tensor<f32, 1>,
        dst: &mut TensorMut<bf16, 2>,
    ) -> Result<()> {
        let [n, k] = validate_nvfp4(&codes, &scale, &global_scale)?;
        dst.0.validate()?;
        ensure!(
            dst.0.shape == [n, k] && dst.0.stride == [u64::from(k), 1],
            "NVFP4 dequant output mismatch"
        );
        disjoint(&codes, &dst.0)?;
        disjoint(&scale, &dst.0)?;
        crate::backend::gpu::contracts::no_overlap(
            &global_scale,
            &dst.0,
            "NVFP4 global scale",
            "output",
        )?;
        let vectors = u64::from(n) * u64::from(k / 8);
        run_fp16_fault(&self.fp16_fault, stream, || unsafe {
            stream
                .launch_builder(&self.dequant)
                .arg(&codes.ptr)
                .arg(&scale.ptr)
                .arg(&global_scale.ptr)
                .arg(&dst.0.ptr)
                .arg(&(n as i32))
                .arg(&(k as i32))
                .launch(crate::backend::gpu::ops::common::grid(
                    vectors.div_ceil(256).min(65535) as usize,
                    256,
                ))?;
            Ok(())
        })?;
        Ok(())
    }

    pub fn gemm(
        &self,
        stream: &Arc<CudaStream>,
        codes: Tensor<u8, 2>,
        scale: Tensor<u8, 2>,
        global_scale: Tensor<f32, 1>,
        x: Tensor<bf16, 2>,
        y: &mut TensorMut<bf16, 2>,
    ) -> Result<()> {
        let [n, k] = validate_nvfp4(&codes, &scale, &global_scale)?;
        validate_call([n, k], x, &y.0)?;
        disjoint(&codes, &y.0)?;
        disjoint(&scale, &y.0)?;
        crate::backend::gpu::contracts::no_overlap(
            &global_scale,
            &y.0,
            "NVFP4 global scale",
            "output",
        )?;
        let m = x.shape[0] as usize;
        if m > crate::plan::linear::MAX_SKINNY_ROWS
            && let Some(hopper) = &self.hopper
            && m <= self.direct_max_rows()
            && m.is_multiple_of(64)
            && n.is_multiple_of(128)
            && k.is_multiple_of(64)
        {
            return hopper.run(stream, codes, scale, global_scale, x, y);
        }
        run_fp16_fault(&self.fp16_fault, stream, || {
            if m <= crate::plan::linear::MAX_SKINNY_ROWS {
                self.require_rows(m)?;
                unsafe {
                    stream
                        .launch_builder(self.small_kernel(m, n, k))
                        .arg(&codes.ptr)
                        .arg(&scale.ptr)
                        .arg(&global_scale.ptr)
                        .arg(&x.ptr)
                        .arg(&y.0.ptr)
                        .arg(&(n as i32))
                        .arg(&(k as i32))
                        .launch(crate::backend::gpu::ops::common::grid(
                            n.div_ceil(4) as usize,
                            128,
                        ))?;
                }
            } else {
                ensure!(m <= i32::MAX as usize, "NVFP4 MMA M={m} exceeds i32::MAX");
                let (kernel, bm) = if m <= 32
                    && let Some(kernel) = &self.mma_m32
                {
                    (kernel, 32u32)
                } else if m <= 64 {
                    (&self.mma_m64, 64u32)
                } else {
                    (&self.mma_m128, 128u32)
                };
                let (kernel, shared_mem_bytes) = if let Some(triple) = &self.triple
                    && k.is_multiple_of(64)
                    && k >= 192
                {
                    let i = usize::from(m > 64);
                    (&triple[i], Self::THREE_BYTES[i])
                } else {
                    (kernel, 0)
                };
                let blocks = x.shape[0]
                    .div_ceil(bm)
                    .checked_mul(n.div_ceil(128))
                    .context("NVFP4 MMA grid overflow")?;
                ensure!(
                    blocks <= i32::MAX as u32,
                    "NVFP4 MMA grid={blocks} exceeds i32::MAX"
                );
                unsafe {
                    stream
                        .launch_builder(kernel)
                        .arg(&codes.ptr)
                        .arg(&scale.ptr)
                        .arg(&global_scale.ptr)
                        .arg(&x.ptr)
                        .arg(&y.0.ptr)
                        .arg(&(m as i32))
                        .arg(&(n as i32))
                        .arg(&(k as i32))
                        .launch(crate::backend::gpu::LaunchConfig {
                            grid_dim: (blocks, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes,
                        })?;
                }
            }
            self.check_f16_io(stream, x, y.0)
        })
    }

    pub(crate) fn stripe_fusions_ready(&self) -> bool {
        self.shared_stripe.is_some()
    }

    pub fn gemm_swiglu(
        &self,
        stream: &Arc<CudaStream>,
        gate: LinearWeightRef,
        up: LinearWeightRef,
        x: Tensor<bf16, 2>,
        y: &mut TensorMut<bf16, 2>,
    ) -> Result<()> {
        let stripe = self
            .shared_stripe
            .as_ref()
            .context("NVFP4 swiglu stripe kernel not bound")?;
        let (gate_codes, gate_scale, gate_global, [gn, gk]) = nvfp4_stripe_parts(gate)?;
        let (up_codes, up_scale, up_global, [un, uk]) = nvfp4_stripe_parts(up)?;
        ensure!(
            (gn, gk) == (un, uk) && gn > 0 && gn.is_multiple_of(4) && gk.is_multiple_of(1024),
            "NVFP4 swiglu shapes must match and divide block rows: gate={gn}x{gk} up={un}x{uk}"
        );
        x.validate()?;
        y.0.validate()?;
        ensure!(
            x.shape == [1, gk]
                && x.stride == [u64::from(gk), 1]
                && y.0.shape == [1, gn]
                && y.0.stride == [u64::from(gn), 1],
            "NVFP4 swiglu input/output shape or stride mismatch"
        );
        ensure!(
            (gate_codes.ptr
                | gate_scale.ptr
                | gate_global.ptr
                | up_codes.ptr
                | up_scale.ptr
                | up_global.ptr
                | x.ptr
                | y.0.ptr)
                .is_multiple_of(16),
            "NVFP4 swiglu parameter alignment"
        );
        crate::backend::gpu::contracts::no_overlap(&x, &y.0, "swiglu input", "output")?;
        for (codes, scale, global) in [
            (gate_codes, gate_scale, gate_global),
            (up_codes, up_scale, up_global),
        ] {
            no_overlap(&codes, &x, "swiglu weight", "input")?;
            no_overlap(&scale, &x, "swiglu weight", "input")?;
            no_overlap(&global, &x, "swiglu weight", "input")?;
            no_overlap(&codes, &y.0, "swiglu weight", "output")?;
            no_overlap(&scale, &y.0, "swiglu weight", "output")?;
            no_overlap(&global, &y.0, "swiglu weight", "output")?;
        }
        ensure!(
            gate_global.span_bytes == size_of::<f32>() as u64
                && up_global.span_bytes == size_of::<f32>() as u64,
            "NVFP4 swiglu global scale extent"
        );
        run_fp16_fault(&self.fp16_fault, stream, || unsafe {
            stream
                .launch_builder(&stripe.swiglu)
                .arg(&gate_codes.ptr)
                .arg(&gate_scale.ptr)
                .arg(&gate_global.ptr)
                .arg(&up_codes.ptr)
                .arg(&up_scale.ptr)
                .arg(&up_global.ptr)
                .arg(&x.ptr)
                .arg(&y.0.ptr)
                .arg(&(gn as i32))
                .arg(&(gk as i32))
                .launch(crate::backend::gpu::LaunchConfig {
                    grid_dim: (gn / 4, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            self.check_f16_io(stream, x, y.0)
        })
    }

    pub fn gemm_group(
        &self,
        stream: &Arc<CudaStream>,
        weights: &[LinearWeightRef],
        x: Tensor<bf16, 2>,
        outputs: &[TensorMut<bf16, 2>],
    ) -> Result<()> {
        let stripe = self
            .shared_stripe
            .as_ref()
            .context("NVFP4 group stripe kernel not bound")?;
        ensure!(
            weights.len() == outputs.len() && (2..=3).contains(&weights.len()),
            "NVFP4 group requires two or three matrices"
        );
        x.validate()?;
        ensure!(
            x.shape[0] == 1 && x.ptr.is_multiple_of(16),
            "NVFP4 group input must be one aligned row"
        );
        let k = x.shape[1];
        ensure!(
            k > 0 && k.is_multiple_of(1024) && x.stride == [u64::from(k), 1],
            "NVFP4 group input width/stride"
        );
        let mut parts: Vec<NvFp4Parts> = Vec::with_capacity(3);
        for (index, &weight) in weights.iter().enumerate() {
            let (codes, scale, global, [n, wk]) = nvfp4_stripe_parts(weight)
                .with_context(|| format!("NVFP4 group matrix {index}"))?;
            ensure!(
                n > 0 && n.is_multiple_of(8) && wk == k,
                "NVFP4 group matrix {index} shape {n}x{wk} incompatible with k={k}"
            );
            let out = &outputs[index].0;
            out.validate()?;
            ensure!(
                out.shape == [1, n] && out.stride == [u64::from(n), 1],
                "NVFP4 group output {index} shape/stride mismatch"
            );
            ensure!(
                (codes.ptr | scale.ptr | global.ptr | out.ptr).is_multiple_of(16),
                "NVFP4 group matrix {index} alignment"
            );
            no_overlap(&codes, &x, "group weight", "input")?;
            no_overlap(&scale, &x, "group weight", "input")?;
            no_overlap(&global, &x, "group weight", "input")?;
            no_overlap(&codes, out, "group weight", "output")?;
            no_overlap(&scale, out, "group weight", "output")?;
            no_overlap(&global, out, "group weight", "output")?;
            no_overlap(&x, out, "group input", "output")?;
            for previous in &outputs[..index] {
                no_overlap(&previous.0, out, "group output", "group output")?;
            }
            parts.push((codes, scale, global, [n, k]));
        }
        let null = 0u64;
        let (w0, s0, g0, y0, n0) = (
            parts[0].0.ptr,
            parts[0].1.ptr,
            parts[0].2.ptr,
            outputs[0].0.ptr,
            parts[0].3[0],
        );
        let (w1, s1, g1, y1, n1) = if parts.len() > 1 {
            (
                parts[1].0.ptr,
                parts[1].1.ptr,
                parts[1].2.ptr,
                outputs[1].0.ptr,
                parts[1].3[0],
            )
        } else {
            (null, null, null, null, 0)
        };
        let (w2, s2, g2, y2, n2) = if parts.len() > 2 {
            (
                parts[2].0.ptr,
                parts[2].1.ptr,
                parts[2].2.ptr,
                outputs[2].0.ptr,
                parts[2].3[0],
            )
        } else {
            (null, null, null, null, 0)
        };
        let total = u64::from(n0) + u64::from(n1) + u64::from(n2);
        run_fp16_fault(&self.fp16_fault, stream, || unsafe {
            stream
                .launch_builder(&stripe.group)
                .arg(&w0)
                .arg(&s0)
                .arg(&g0)
                .arg(&y0)
                .arg(&n0)
                .arg(&w1)
                .arg(&s1)
                .arg(&g1)
                .arg(&y1)
                .arg(&n1)
                .arg(&w2)
                .arg(&s2)
                .arg(&g2)
                .arg(&y2)
                .arg(&n2)
                .arg(&x.ptr)
                .arg(&(k as i32))
                .launch(crate::backend::gpu::LaunchConfig {
                    grid_dim: ((total / 8) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            for output in outputs {
                self.check_f16_io(stream, x, output.0)?;
            }
            Ok(())
        })
    }

    pub fn gemm_residual(
        &self,
        stream: &Arc<CudaStream>,
        weight: LinearWeightRef,
        x: Tensor<bf16, 2>,
        residual: &mut TensorMut<bf16, 2>,
    ) -> Result<()> {
        let stripe = self
            .shared_stripe
            .as_ref()
            .context("NVFP4 residual stripe kernel not bound")?;
        let (codes, scale, global, [n, k]) = nvfp4_stripe_parts(weight)?;
        ensure!(
            n > 0 && n.is_multiple_of(4) && k > 0 && k.is_multiple_of(1024),
            "NVFP4 residual matrix shape {n}x{k}"
        );
        x.validate()?;
        residual.0.validate()?;
        ensure!(
            x.shape == [1, k]
                && x.stride == [u64::from(k), 1]
                && residual.0.shape == [1, n]
                && residual.0.stride == [u64::from(n), 1],
            "NVFP4 residual input/output shape or stride mismatch"
        );
        ensure!(
            (codes.ptr | scale.ptr | global.ptr | x.ptr | residual.0.ptr).is_multiple_of(16),
            "NVFP4 residual parameter alignment"
        );
        no_overlap(&codes, &x, "residual weight", "input")?;
        no_overlap(&scale, &x, "residual weight", "input")?;
        no_overlap(&global, &x, "residual weight", "input")?;
        no_overlap(&codes, &residual.0, "residual weight", "output")?;
        no_overlap(&scale, &residual.0, "residual weight", "output")?;
        no_overlap(&global, &residual.0, "residual weight", "output")?;
        no_overlap(&x, &residual.0, "residual input", "output")?;
        run_fp16_fault(&self.fp16_fault, stream, || unsafe {
            stream
                .launch_builder(&stripe.residual)
                .arg(&codes.ptr)
                .arg(&scale.ptr)
                .arg(&global.ptr)
                .arg(&x.ptr)
                .arg(&residual.0.ptr)
                .arg(&(n as i32))
                .arg(&(k as i32))
                .launch(crate::backend::gpu::LaunchConfig {
                    grid_dim: (n / 4, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            self.check_f16_io(stream, x, residual.0)
        })
    }
}
#[cfg(feature = "cuda")]
const SM90_FP8_SMEM_BYTES: u32 = 131_200;
#[cfg(feature = "cuda")]
const SM90_FP8_SYMBOLS: [&str; 2] = [
    "fp8_sm90_block_f32_128_wgmma",
    "fp8_sm90_block_e8m0_32_wgmma",
];

#[cfg(feature = "cuda")]
use crate::backend::gpu::tma::{TensorMapArg, TensorMapElement};
#[cfg(feature = "cuda")]
use crate::backend::setup::{DeviceArchitecture, Hopper};

#[cfg(feature = "cuda")]
fn sm90_fp8_wgmma_eligible(
    hopper: Hopper,
    m: u32,
    k: u32,
    weight_ptr: u64,
    codes_ptr: u64,
) -> bool {
    hopper.fits(SM90_FP8_SMEM_BYTES as usize)
        && m > 8
        && k.is_multiple_of(16)
        && weight_ptr.is_multiple_of(16)
        && codes_ptr.is_multiple_of(16)
}

#[cfg(feature = "cuda")]
type HopperMaps = std::collections::BTreeMap<(u64, bool), ([u32; 2], TensorMapArg)>;

#[cfg(feature = "cuda")]
struct HopperNvFp4 {
    kernel: CudaFunction,
    maps: std::cell::RefCell<HopperMaps>,
}

#[cfg(feature = "cuda")]
impl HopperNvFp4 {
    const SHARED: u32 = 58_384;

    fn bind(device: &crate::backend::gpu::Device) -> Result<Option<Self>> {
        use cudarc::driver::sys::CUfunction_attribute as F;
        let ctx = &device.ctx;
        let hopper = device.info.arch.hopper(device.info.optin_shared_bytes);
        if !hopper.tma {
            return Ok(None);
        }
        let module = crate::backend::gpu::cubin::module(ctx, "nvfp4_sm90")?;
        let kernel = crate::backend::gpu::cubin::bind(&module, "nvfp4_sm90", "nvfp4_sm90_bf16")?;
        let shared =
            usize::try_from(kernel.get_attribute(F::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?)?
                + Self::SHARED as usize;
        ensure!(
            hopper.fits(shared)
                && kernel.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)? == 0,
            "Hopper NVFP4 shared/local resource limit"
        );
        crate::backend::gpu::set_max_dynamic_shared_bytes(&kernel, Self::SHARED)?;
        ensure!(
            kernel.occupancy_max_active_blocks_per_multiprocessor(
                128,
                Self::SHARED as usize,
                None
            )? > 0,
            "Hopper NVFP4 zero residency"
        );
        Ok(Some(Self {
            kernel,
            maps: Default::default(),
        }))
    }

    fn map(&self, ptr: u64, cols: u32, rows: u32, packed: bool) -> Result<TensorMapArg> {
        use cudarc::driver::sys::CUtensorMapSwizzle as S;
        let (dtype, bytes, tile, swizzle) = if packed {
            (
                TensorMapElement::U8,
                u64::from(cols),
                [32, 128],
                S::CU_TENSOR_MAP_SWIZZLE_NONE,
            )
        } else {
            (
                TensorMapElement::U16,
                2 * u64::from(cols),
                [64, 64],
                S::CU_TENSOR_MAP_SWIZZLE_128B,
            )
        };
        ensure!(
            ptr != 0 && ptr.is_multiple_of(16) && bytes.is_multiple_of(16),
            "unaligned Hopper NVFP4 tensor map"
        );
        let mut maps = self.maps.borrow_mut();
        if let Some((shape, map)) = maps.get(&(ptr, packed))
            && *shape == [cols, rows]
        {
            return Ok(*map);
        }
        let map = dtype.encode(ptr, [cols.into(), rows.into()], &[bytes], tile, swizzle)?;
        maps.insert((ptr, packed), ([cols, rows], map));
        Ok(map)
    }

    fn run(
        &self,
        stream: &Arc<CudaStream>,
        codes: Tensor<u8, 2>,
        scale: Tensor<u8, 2>,
        global: Tensor<f32, 1>,
        x: Tensor<bf16, 2>,
        y: &mut TensorMut<bf16, 2>,
    ) -> Result<()> {
        let [m, k] = x.shape;
        let n = codes.shape[0];
        let tx = self.map(x.ptr, k, m, false)?;
        let tw = self.map(codes.ptr, k / 2, n, true)?;
        unsafe {
            stream
                .launch_builder(&self.kernel)
                .arg(&tx)
                .arg(&tw)
                .arg(&scale.ptr)
                .arg(&global.ptr)
                .arg(&y.0.ptr)
                .arg(&(m as i32))
                .arg(&(n as i32))
                .arg(&(k as i32))
                .launch(crate::backend::gpu::LaunchConfig {
                    grid_dim: (n / 128, m / 64, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: Self::SHARED,
                })?;
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
fn load_sm90_fp8_block(
    ctx: &Arc<CudaContext>,
    hopper: Hopper,
) -> Result<Option<[CudaFunction; 2]>> {
    use cudarc::driver::sys::CUfunction_attribute as F;
    if !hopper.fits(SM90_FP8_SMEM_BYTES as usize) {
        return Ok(None);
    }
    let module = crate::backend::gpu::cubin::module(ctx, "fp8_sm90")?;
    let mut fns = Vec::with_capacity(2);
    for name in SM90_FP8_SYMBOLS {
        let function = crate::backend::gpu::cubin::bind(&module, "fp8_sm90", name)?;
        let regs = function.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?;
        let local = function.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
        let static_smem = function.get_attribute(F::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?;
        ensure!(
            local == 0 && (1..=255).contains(&regs),
            "{name} resource limit: regs={regs} local={local}"
        );
        ensure!(
            usize::try_from(SM90_FP8_SMEM_BYTES as i32 + static_smem)? <= hopper.optin_shared_bytes,
            "{name} shared memory exceeds opt-in limit {}",
            hopper.optin_shared_bytes
        );
        crate::backend::gpu::set_max_dynamic_shared_bytes(&function, SM90_FP8_SMEM_BYTES)?;
        let active = function.occupancy_max_active_blocks_per_multiprocessor(
            384,
            SM90_FP8_SMEM_BYTES as usize,
            None,
        )?;
        ensure!(active > 0, "{name} has zero active blocks per SM");
        fns.push(function);
    }
    let [f0, f1]: [CudaFunction; 2] = fns.try_into().ok().context("sm90 FP8 count")?;
    Ok(Some([f0, f1]))
}

#[cfg(feature = "cuda")]
const SM120_FP8_BM: u32 = 64;
#[cfg(feature = "cuda")]
const SM120_FP8_BN: u32 = 128;
#[cfg(feature = "cuda")]
const SM120_FP8_THREADS: u32 = 256;

#[cfg(feature = "cuda")]
fn sm120_fp8_eligible(m: u32, k: u32, weight_ptr: u64, act_ptr: u64) -> bool {
    m > 8
        && k > 0
        && k.is_multiple_of(16)
        && weight_ptr.is_multiple_of(16)
        && act_ptr.is_multiple_of(16)
}

#[cfg(feature = "cuda")]
fn sm120_fp8_grid_blocks(m: u32, n: u32) -> u64 {
    u64::from(m.div_ceil(SM120_FP8_BM)) * u64::from(n.div_ceil(SM120_FP8_BN))
}

#[cfg(feature = "cuda")]
fn fp8_dequant_grid_blocks(n: u32, k: u32, vectorized: bool) -> usize {
    let items = if vectorized && k.is_multiple_of(16) {
        u64::from(n) * u64::from(k / 16)
    } else {
        u64::from(n) * u64::from(k)
    };
    items.div_ceil(256).min(65535) as usize
}

pub(crate) struct Fp8Ops {
    quant_block_f32: CudaFunction,
    #[cfg(feature = "cuda")]
    dequant: [CudaFunction; 2],
    /// The per-channel GEMV of one row in four parts, in the device's stored half.
    #[cfg(feature = "cuda")]
    split: CudaFunction,
    /// The four parts of every split row, then the count of the parts of each row that arrived: the
    /// last clears it.
    #[cfg(feature = "cuda")]
    parts: (CudaSlice<f32>, CudaSlice<u32>),
    #[cfg(feature = "cuda")]
    sms: usize,
    #[cfg(all(test, feature = "cuda"))]
    split_forced: bool,
    #[cfg(feature = "cuda")]
    stored_half: bool,
    #[cfg(feature = "cuda")]
    small: [Vec<CudaFunction>; 2],
    /// The fp8_linear module instance every kernel of this operator was loaded from: the F16 store
    /// fault is latched in it.
    #[cfg(feature = "cuda")]
    module: Arc<crate::backend::gpu::CudaModule>,
    fp16_fault: Fp16Fault,
    /// The fused per-channel MMA kernels and the plan that bounds their rows: from sm_80 on for
    /// published BF16 (`!stored_half`), on sm_75 for stored F16 (`stored_half`) alone.
    #[cfg(feature = "cuda")]
    channel_mma: Option<Fp8ChannelMma>,
    #[cfg(feature = "cuda")]
    sm90_block: Option<(Hopper, [CudaFunction; 2])>,
    #[cfg(feature = "cuda")]
    sm120_block: Option<[CudaFunction; 2]>,
    #[cfg(feature = "cuda")]
    shared_prefill_half: Option<CudaFunction>,
    #[cfg(feature = "rocm")]
    channel: [CudaFunction; 2],
    #[cfg(feature = "rocm")]
    block: [CudaFunction; 2],
    #[cfg(feature = "rocm")]
    context: Arc<CudaContext>,
    fake_quant: CudaFunction,
    native_block: [[CudaFunction; 2]; 2],
    accurate_block: CudaFunction,
}

/// A fused per-channel MMA kernel: its tile of activation rows by output channels, and the dynamic
/// shared memory a block takes.
#[cfg(feature = "cuda")]
struct Fp8ChannelKernel {
    function: CudaFunction,
    rows: u32,
    columns: u32,
    shared_bytes: u32,
}

/// The fused per-channel MMA kernels by rising tile and the plan that bounds their rows.
#[cfg(feature = "cuda")]
struct Fp8ChannelMma {
    kernels: Vec<Fp8ChannelKernel>,
    plan: crate::plan::linear::Fp8ChannelMMaxPlan,
}

#[cfg(feature = "cuda")]
impl Fp8ChannelMma {
    /// The kernel of the first tile that holds `rows`, or that of the largest.
    fn kernel_for(&self, rows: usize) -> &Fp8ChannelKernel {
        self.kernels
            .iter()
            .find(|kernel| rows <= kernel.rows as usize)
            .unwrap_or(&self.kernels[self.kernels.len() - 1])
    }
}

/// The dynamic shared memory of `fp8_channel_mma_f16_m128` a block: the tables of its 64 output rows
/// (32,768 bytes) and its two stages (24,576). The kernel traps on a launch that gives it less.
#[cfg(feature = "cuda")]
const FP8_CHANNEL_MMA_F16_SHARED_BYTES: u32 = 57_344;

/// The fused per-channel MMA kernels and the plan that bounds their rows, loaded from the module
/// instance the operator's other kernels come from, where the F16 kernel's store fault latches. The plan
/// is derived here, once, from the device's SM count, clock and memory rate. From sm_80 on the BF16
/// kernels of 64 and 128 rows serve published BF16 (`!stored_half`) alone; on sm_75 the F16 kernel of
/// 128 rows serves stored F16 (`stored_half`) alone, with its dynamic shared memory set to the opt-in
/// limit the device is checked for; below sm_75 or for the mismatched half there is none.
#[cfg(feature = "cuda")]
fn load_fp8_channel_mma(
    ctx: &Arc<CudaContext>,
    module: &Arc<crate::backend::gpu::CudaModule>,
    stored_half: bool,
    memory_bytes_per_second: f64,
) -> Result<Option<Fp8ChannelMma>> {
    use cudarc::driver::sys::{CUdevice_attribute as A, CUfunction_attribute as F};
    let sm = crate::backend::gpu::cubin::capability(ctx)?;
    if sm < 75 || (sm < 80) != stored_half {
        return Ok(None);
    }
    let sms = usize::try_from(ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?)
        .context("invalid CUDA SM count")?;
    let clock_khz = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_CLOCK_RATE)?;
    let plan = crate::plan::linear::Fp8ChannelMMaxPlan::derive(
        sm,
        &ctx.name()?,
        sms,
        clock_khz,
        memory_bytes_per_second,
    )?;
    // A form: its export, its tile of activation rows by output channels, the dynamic shared memory a
    // block takes, and the active blocks an SM its tile is sized for.
    let forms: Vec<(&str, u32, u32, u32, u32)> = if sm >= 80 {
        vec![
            ("fp8_channel_mma_bf16_m64", 64, 128, 0, 3),
            ("fp8_channel_mma_bf16_m128", 128, 128, 0, 2),
        ]
    } else {
        vec![(
            "fp8_channel_mma_f16_m128",
            128,
            64,
            FP8_CHANNEL_MMA_F16_SHARED_BYTES,
            1,
        )]
    };
    let mut kernels = Vec::with_capacity(forms.len());
    for (name, rows, columns, shared_bytes, resident) in forms {
        let function = crate::backend::gpu::cubin::bind(module, "fp8_linear", name)?;
        if shared_bytes > 0 {
            let optin = crate::backend::gpu::optin_shared_bytes(ctx)?;
            ensure!(
                optin >= shared_bytes as usize,
                "{name} needs {shared_bytes} bytes of shared memory a block and the device allows {optin}"
            );
            crate::backend::gpu::set_max_dynamic_shared_bytes(&function, shared_bytes)?;
        }
        let active = function.occupancy_max_active_blocks_per_multiprocessor(
            256,
            shared_bytes as usize,
            None,
        )?;
        ensure!(
            function.max_threads_per_block()? >= 256
                && function.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)? == 0
                && active >= resident,
            "{name} failed its 256-thread zero-spill residency check: {active} active blocks a SM of {resident}"
        );
        kernels.push(Fp8ChannelKernel {
            function,
            rows,
            columns,
            shared_bytes,
        });
    }
    eprintln!("{}", serde_json::json!({"fp8_channel_prefill_plan": &plan}));
    Ok(Some(Fp8ChannelMma { kernels, plan }))
}

/// Bound native codes/scales and prepared activations; storage remains caller-owned.
pub(crate) struct Fp8BlockPlan {
    kernel: CudaFunction,
    grid: crate::backend::gpu::LaunchConfig,
    pointers: [u64; 5],
    shape: [i32; 3],
    fp16_fault: Fp16Fault,
    #[cfg(feature = "cuda")]
    sm90_tmaps: Option<[TensorMapArg; 2]>,
}

impl Fp8BlockPlan {
    pub(crate) fn run(&self, stream: &Arc<CudaStream>) -> Result<()> {
        if backend_ops::try_run_fp8_block_plan(self, stream)? {
            return Ok(());
        }
        run_fp16_fault(&self.fp16_fault, stream, || unsafe {
            stream
                .launch_builder(&self.kernel)
                .arg(&self.pointers[0])
                .arg(&self.pointers[1])
                .arg(&self.pointers[2])
                .arg(&self.pointers[3])
                .arg(&self.pointers[4])
                .arg(&self.shape[0])
                .arg(&self.shape[1])
                .arg(&self.shape[2])
                .launch(self.grid)?;
            Ok(())
        })
    }
}

struct Fp8LinearCommon {
    fake_quant: CudaFunction,
    quant_block_f32: CudaFunction,
    accurate_block: CudaFunction,
    native_block: [[CudaFunction; 2]; 2],
}

impl Fp8LinearCommon {
    fn load(
        ctx: &Arc<CudaContext>,
        fake_quant_symbol: &str,
        quant_symbol: &str,
    ) -> Result<(Arc<CudaModule>, Self)> {
        let module = crate::backend::gpu::cubin::module(ctx, "fp8_linear")?;
        let common = Self {
            fake_quant: crate::backend::gpu::cubin::bind(&module, "fp8_linear", fake_quant_symbol)?,
            quant_block_f32: crate::backend::gpu::cubin::bind(&module, "fp8_linear", quant_symbol)?,
            accurate_block: crate::backend::gpu::cubin::bind(
                &module,
                "fp8_linear",
                "fp8_block_e8m0_32_exact",
            )?,
            native_block: [
                [
                    crate::backend::gpu::cubin::bind(
                        &module,
                        "fp8_linear",
                        "fp8_block_f32_128_decode",
                    )?,
                    crate::backend::gpu::cubin::bind(
                        &module,
                        "fp8_linear",
                        "fp8_block_f32_128_mma",
                    )?,
                ],
                [
                    crate::backend::gpu::cubin::bind(
                        &module,
                        "fp8_linear",
                        "fp8_block_e8m0_32_decode",
                    )?,
                    crate::backend::gpu::cubin::bind(
                        &module,
                        "fp8_linear",
                        "fp8_block_e8m0_32_mma",
                    )?,
                ],
            ],
        };
        Ok((module, common))
    }
}

impl Fp8Ops {
    pub(crate) fn bind_block(
        &self,
        weight: LinearWeightRef,
        codes: Tensor<u8, 2>,
        scale: Fp8ScaleRef,
        output: &TensorMut<bf16, 2>,
    ) -> Result<Fp8BlockPlan> {
        self.bind_block_inner::<false>(weight, codes, scale, output, false)
    }

    pub(crate) fn bind_prefill_block(
        &self,
        weight: LinearWeightRef,
        codes: Tensor<u8, 2>,
        scale: Fp8ScaleRef,
        output: &TensorMut<bf16, 2>,
    ) -> Result<Fp8BlockPlan> {
        self.bind_block_inner::<false>(weight, codes, scale, output, true)
    }

    #[cfg(test)]
    pub(crate) fn bind_prefill_warp_mma(
        &self,
        weight: LinearWeightRef,
        codes: Tensor<u8, 2>,
        scale: Fp8ScaleRef,
        output: &TensorMut<bf16, 2>,
    ) -> Result<Fp8BlockPlan> {
        self.bind_block_inner::<true>(weight, codes, scale, output, true)
    }

    fn bind_block_inner<const WARP_MMA: bool>(
        &self,
        weight: LinearWeightRef,
        codes: Tensor<u8, 2>,
        scale: Fp8ScaleRef,
        output: &TensorMut<bf16, 2>,
        prefill: bool,
    ) -> Result<Fp8BlockPlan> {
        use crate::numerics::fp8::Fp8BlockScale;
        use safetensors::Dtype;
        let LinearWeightRef::Fp8 {
            codes: weight,
            scale: weight_scale,
            layout,
        } = weight
        else {
            anyhow::bail!("prepared FP8 linear requires native FP8 weights");
        };
        weight_scale.validate(&weight, layout)?;
        let block = layout
            .block_scale()
            .context("native FP8 block layout missing")?;
        let family = match (block.dtype(), block.block()) {
            (Dtype::F32, [128, 128]) => 0,
            (Dtype::F8_E8M0, [32, 32]) => 1,
            _ => anyhow::bail!("unsupported prepared FP8 block layout {layout:?}"),
        };
        scale.validate(
            &codes,
            Fp8ScaleLayout::Block(Fp8BlockScale::new([1, block.block()[1]], block.dtype())?),
        )?;
        output.0.validate()?;
        let [m, k] = codes.shape;
        let n = weight.shape[0];
        ensure!(
            !prefill || (family == 1 && m >= 2 && k.is_multiple_of(32)),
            "shared FP8 prefill requires multiple rows and full E8M0 K32 blocks"
        );
        ensure!(
            k == weight.shape[1]
                && output.0.shape == [m, n]
                && output.0.stride == [u64::from(n), 1],
            "native FP8 linear activation/output shape mismatch"
        );
        disjoint(&weight, &output.0)?;
        disjoint(&codes, &output.0)?;
        weight_scale.disjoint(&output.0)?;
        scale.disjoint(&output.0)?;
        if let Some(plan) = backend_ops::try_bind_accelerated_block::<WARP_MMA>(
            self,
            family,
            prefill,
            (&weight, weight_scale),
            (&codes, scale),
            output,
        )? {
            return Ok(plan);
        }
        let tiled = prefill || m > 8;
        let blocks = if tiled {
            u64::from(m.div_ceil(16)) * u64::from(n.div_ceil(32))
        } else {
            u64::from(m) * u64::from(n.div_ceil(8))
        };
        ensure!(blocks <= i32::MAX as u64, "native FP8 grid extent overflow");
        let kernel = backend_ops::select_block_kernel(
            self,
            prefill,
            &self.native_block[family][usize::from(tiled)],
        );
        let checked = family == 0 || prefill || tiled;
        Ok(backend_ops::build_fp8_block_plan(
            kernel.clone(),
            crate::backend::gpu::ops::common::grid(blocks as usize, if tiled { 128 } else { 256 }),
            [
                weight.ptr,
                weight_scale.ptr(),
                codes.ptr,
                scale.ptr(),
                output.0.ptr,
            ],
            [m as i32, n as i32, k as i32],
            if checked {
                self.fp16_fault.clone()
            } else {
                Fp16Fault::default()
            },
        ))
    }

    pub(crate) fn bind_accurate_block(
        &self,
        weight: LinearWeightRef,
        codes: Tensor<u8, 2>,
        scale: Fp8ScaleRef,
        output: &TensorMut<bf16, 2>,
    ) -> Result<Fp8BlockPlan> {
        ensure!(
            matches!(weight, LinearWeightRef::Fp8 { layout: Fp8ScaleLayout::Block(block), .. }
                if block.block() == [32, 32] && block.dtype() == safetensors::Dtype::F8_E8M0),
            "accurate FP8 projection requires block32 E8M0 scales"
        );
        ensure!(
            codes.shape[1].is_multiple_of(32),
            "exact FP8 projection requires complete 32-element groups"
        );
        let mut plan = self.bind_block(weight, codes, scale, output)?;
        let blocks = u64::from(codes.shape[0]) * u64::from(output.0.shape[1].div_ceil(8));
        ensure!(blocks <= i32::MAX as u64, "accurate FP8 grid overflow");
        plan.kernel = self.accurate_block.clone();
        plan.grid = crate::backend::gpu::ops::common::grid(blocks as usize, 256);
        plan.fp16_fault = Fp16Fault::default();
        backend_ops::clear_fp8_block_plan_accel(&mut plan);
        Ok(plan)
    }
    /// The rows a per-channel weight serves on its codes: the rows of its skinny table, and up to the
    /// fused kernel's plan where that kernel is loaded.
    #[cfg(feature = "cuda")]
    pub(in crate::backend::gpu) fn channel_direct_rows(&self) -> usize {
        self.channel_mma
            .as_ref()
            .map_or(self.small[1].len(), |mma| mma.plan.direct_rows())
    }
    #[cfg(feature = "cuda")]
    pub(in crate::backend::gpu) fn require_rows(&self, rows: usize) -> Result<()> {
        ensure!(
            rows > 0 && self.small.iter().all(|table| table.len() >= rows),
            "direct FP8 rows={rows} exceeds bound tables={:?}",
            self.small.each_ref().map(Vec::len)
        );
        Ok(())
    }
    #[cfg(feature = "cuda")]
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        Self::for_rows(
            ctx,
            crate::generate::mtp::MAX_VERIFY_ROWS,
            crate::backend::gpu::memory_bandwidth(ctx)?,
        )
    }
    #[cfg(feature = "cuda")]
    pub(in crate::backend::gpu) fn for_rows(
        ctx: &Arc<CudaContext>,
        rows: usize,
        memory_bytes_per_second: f64,
    ) -> Result<Self> {
        Self::in_half(
            ctx,
            rows,
            crate::backend::gpu::cubin::capability(ctx)? < 80,
            memory_bytes_per_second,
        )
    }
    /// `stored_half` selects the per-channel kernels of the device's stored half: F16 below sm80,
    /// where they read their activations and write their outputs as F16. The fused MMA kernel comes
    /// with them for the device's matching half: from sm80 on in published BF16 (`!stored_half`), on
    /// sm75 in stored F16 (`stored_half`) alone.
    #[cfg(feature = "cuda")]
    fn in_half(
        ctx: &Arc<CudaContext>,
        rows: usize,
        stored_half: bool,
        memory_bytes_per_second: f64,
    ) -> Result<Self> {
        let mut ops = Self::bind_cuda(ctx, rows, stored_half)?;
        ops.channel_mma =
            load_fp8_channel_mma(ctx, &ops.module, stored_half, memory_bytes_per_second)?;
        Ok(ops)
    }
    #[cfg(all(test, feature = "cuda"))]
    fn published(ctx: &Arc<CudaContext>, rows: usize) -> Result<Self> {
        Self::bind_cuda(ctx, rows, false)
    }
    #[cfg(feature = "cuda")]
    fn bind_cuda(ctx: &Arc<CudaContext>, rows: usize, stored_half: bool) -> Result<Self> {
        ensure!(
            (1..=crate::plan::linear::MAX_SKINNY_ROWS).contains(&rows),
            "FP8 skinny row bound={rows} exceeds {}",
            crate::plan::linear::MAX_SKINNY_ROWS
        );
        let sm = crate::backend::gpu::cubin::capability(ctx)?;
        let (module, common) = Fp8LinearCommon::load(
            ctx,
            if stored_half {
                "e4m3_fake_quant_f16"
            } else {
                "e4m3_fake_quant_bf16"
            },
            if sm < 80 {
                "fp8_quant_f32_128_fp16"
            } else {
                "fp8_quant_f32_128"
            },
        )?;
        use cudarc::driver::sys::CUdevice_attribute as A;
        let setup = ctx.default_stream();
        let sms = usize::try_from(ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?)
            .context("invalid CUDA SM count")?;
        let parts = (
            setup.alloc_zeros::<f32>(32 * sms)?,
            setup.alloc_zeros::<u32>(8 * sms)?,
        );
        setup.synchronize()?;
        let load = |half: &str, suffix: &str| {
            (1..=rows)
                .map(|row| {
                    let name = if row == 1 {
                        format!("fp8_gemv_{half}{suffix}")
                    } else {
                        format!("fp8_skinny_{half}_m{row}{suffix}")
                    };
                    crate::backend::gpu::cubin::bind(&module, "fp8_linear", &name)
                })
                .collect::<Result<Vec<_>>>()
        };
        let half = if stored_half { "f16" } else { "bf16" };
        let hopper =
            DeviceArchitecture::Cuda(sm).hopper(crate::backend::gpu::optin_shared_bytes(ctx)?);
        let sm90_block = load_sm90_fp8_block(ctx, hopper)?.map(|kernels| (hopper, kernels));
        let sm120_block = if DeviceArchitecture::Cuda(sm).sm12x_family() {
            let sm120 = crate::backend::gpu::cubin::module(ctx, "fp8_sm120")?;
            Some([
                crate::backend::gpu::cubin::bind(
                    &sm120,
                    "fp8_sm120",
                    "fp8_sm120_block_f32_128_mma",
                )?,
                crate::backend::gpu::cubin::bind(
                    &sm120,
                    "fp8_sm120",
                    "fp8_sm120_block_e8m0_32_mxfp8",
                )?,
            ])
        } else {
            None
        };
        Ok(Self {
            fake_quant: common.fake_quant,
            quant_block_f32: common.quant_block_f32,
            dequant: [
                crate::backend::gpu::cubin::bind(
                    &module,
                    "fp8_linear",
                    if stored_half {
                        "fp8_dequant_f16"
                    } else {
                        "fp8_dequant_bf16"
                    },
                )?,
                crate::backend::gpu::cubin::bind(
                    &module,
                    "fp8_linear",
                    if stored_half {
                        "fp8_dequant_f16_per_channel"
                    } else {
                        "fp8_dequant_bf16_per_channel"
                    },
                )?,
            ],
            small: [load(half, "")?, load(half, "_per_channel")?],
            channel_mma: None,
            sm90_block,
            sm120_block,
            shared_prefill_half: if sm == 75 {
                Some(crate::backend::gpu::cubin::bind(
                    &module,
                    "fp8_linear",
                    "fp8_block_e8m0_32_prefill_fp16",
                )?)
            } else {
                None
            },
            accurate_block: common.accurate_block,
            native_block: common.native_block,
            split: crate::backend::gpu::cubin::bind(
                &module,
                "fp8_linear",
                if stored_half {
                    "fp8_gemv_f16_per_channel_split4"
                } else {
                    "fp8_gemv_bf16_per_channel_split4"
                },
            )?,
            parts,
            sms,
            #[cfg(all(test, feature = "cuda"))]
            split_forced: false,
            fp16_fault: fp16_fault(ctx, &module, "FP8 linear")?,
            module,
            stored_half,
        })
    }
    #[cfg(feature = "rocm")]
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        ctx.require_wmma()?;
        let (module, common) =
            Fp8LinearCommon::load(ctx, "e4m3_fake_quant_bf16", "fp8_quant_f32_128")?;
        let channel = [
            crate::backend::gpu::cubin::bind(&module, "fp8_linear", "fp8_channel_bf16_simt")?,
            crate::backend::gpu::cubin::bind(&module, "fp8_linear", "fp8_channel_bf16_wmma")?,
        ];
        let block = [
            crate::backend::gpu::cubin::bind(&module, "fp8_linear", "fp8_block_bf16_simt")?,
            crate::backend::gpu::cubin::bind(&module, "fp8_linear", "fp8_block_bf16_wmma")?,
        ];
        for (idx, function) in channel.iter().chain(&block).enumerate() {
            let threads: u32 = if (idx & 1) == 1 { 256 } else { 128 };
            ensure!(
                function.max_threads_per_block()? >= threads as i32
                    && function.occupancy_max_active_blocks_per_multiprocessor(threads, 0, None)?
                        > 0,
                "HIP native FP8 requires a resident {threads}-thread block"
            );
        }
        Ok(Self {
            quant_block_f32: common.quant_block_f32,
            channel,
            block,
            context: ctx.clone(),
            fake_quant: common.fake_quant,
            accurate_block: common.accurate_block,
            native_block: common.native_block,
            fp16_fault: fp16_fault(ctx, &module, "FP8 linear")?,
        })
    }

    #[cfg(feature = "rocm")]
    pub fn bind_native(
        &self,
        weight: LinearWeightRef,
        x: Tensor<bf16, 2>,
        y: &TensorMut<bf16, 2>,
        invariant: bool,
    ) -> Result<Fp8Projection> {
        let LinearWeightRef::Fp8 {
            codes,
            scale,
            layout,
        } = weight
        else {
            anyhow::bail!("HIP native projection requires FP8 weight");
        };
        let scale = Self::check(&codes, scale, layout)?;
        validate_call(codes.shape, x, &y.0)?;
        disjoint(&codes, &y.0)?;
        disjoint(&scale, &y.0)?;
        let [rows, inner] = x.shape;
        let output = codes.shape[0];
        ensure!(
            rows <= i32::MAX as u32,
            "HIP per-channel row extent exceeds i32"
        );
        let tiled = rows > 1 && !invariant;
        let (grid, block_x) = if tiled {
            ((output.div_ceil(128), rows.div_ceil(128)), 256)
        } else {
            ((output.div_ceil(4), rows), 128)
        };
        ensure!(
            grid.1 <= self.context.properties.max_grid_y as u32,
            "HIP per-channel launch exceeds device grid limits"
        );
        Ok(Fp8Projection {
            function: if layout == Fp8ScaleLayout::PerChannel {
                &self.channel
            } else {
                &self.block
            }[usize::from(tiled)]
            .clone(),
            context: self.context.clone(),
            pointers: [codes.ptr, scale.ptr, x.ptr, y.0.ptr],
            shape: [rows as i32, output as i32, inner as i32],
            launch: crate::backend::gpu::LaunchConfig {
                grid_dim: (grid.0, grid.1, 1),
                block_dim: (block_x, 1, 1),
                shared_mem_bytes: 0,
            },
        })
    }
    fn stores_fp16(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.stored_half
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }
    pub fn fake_quant(
        &self,
        stream: &Arc<CudaStream>,
        x: &mut TensorMut<bf16, 2>,
        rows: Option<RowDomain>,
    ) -> Result<()> {
        x.0.validate()?;
        ensure!(
            x.0.shape.iter().all(|&n| n <= i32::MAX as u32)
                && x.0.stride == [u64::from(x.0.shape[1]), 1],
            "invalid E4M3 activation layout"
        );
        if let Some(rows) = rows {
            rows.validate(x.0.shape[0])?;
        }
        let (meta, row_base, row_capacity) = rows.map_or((0, 0, x.0.shape[0]), |rows| {
            (rows.meta.ptr, rows.row_base, rows.row_capacity)
        });
        run_fp16_fault_when(&self.fp16_fault, self.stores_fp16(), stream, || unsafe {
            stream
                .launch_builder(&self.fake_quant)
                .arg(&x.0.ptr)
                .arg(&(x.0.shape[0] as i32))
                .arg(&(x.0.shape[1] as i32))
                .arg(&meta)
                .arg(&row_base)
                .arg(&row_capacity)
                .launch(crate::backend::gpu::ops::common::grid(
                    row_capacity as usize,
                    256,
                ))?;
            Ok(())
        })
    }
    fn check(
        codes: &Tensor<u8, 2>,
        scale: Fp8ScaleRef,
        layout: Fp8ScaleLayout,
    ) -> Result<Tensor<bf16, 2>> {
        scale.validate(codes, layout)?;
        let Fp8ScaleRef::Bf16(scale) = scale else {
            anyhow::bail!(
                "native FP8 scale storage is valid but its execution kernel is not bound: {layout:?}"
            );
        };
        if let Some(descriptor) = layout.block_scale() {
            ensure!(
                descriptor.block() == [128, 128] && descriptor.dtype() == safetensors::Dtype::BF16,
                "CUDA FP8 block kernel does not support block={:?} dtype={:?}",
                descriptor.block(),
                descriptor.dtype()
            );
        }
        Ok(scale)
    }
    #[cfg(feature = "cuda")]
    pub fn materialize(
        &self,
        stream: &Arc<CudaStream>,
        codes: Tensor<u8, 2>,
        scale: Fp8ScaleRef,
        layout: Fp8ScaleLayout,
        dst: &mut TensorMut<bf16, 2>,
    ) -> Result<()> {
        let scale = Self::check(&codes, scale, layout)?;
        dst.0.validate()?;
        ensure!(
            dst.0.shape == codes.shape && dst.0.stride == codes.stride,
            "dequant output mismatch"
        );
        disjoint(&codes, &dst.0)?;
        disjoint(&scale, &dst.0)?;
        let vectorized = !self.stored_half;
        let blocks = fp8_dequant_grid_blocks(codes.shape[0], codes.shape[1], vectorized);
        run_fp16_fault_when(&self.fp16_fault, self.stored_half, stream, || unsafe {
            stream
                .launch_builder(match layout {
                    Fp8ScaleLayout::Block(_) => &self.dequant[0],
                    Fp8ScaleLayout::PerChannel => &self.dequant[1],
                })
                .arg(&codes.ptr)
                .arg(&scale.ptr)
                .arg(&dst.0.ptr)
                .arg(&(codes.shape[0] as i32))
                .arg(&(codes.shape[1] as i32))
                .launch(crate::backend::gpu::ops::common::grid(blocks, 256))?;
            Ok(())
        })
    }
    #[cfg(feature = "cuda")]
    pub fn small_gemm(
        &self,
        stream: &Arc<CudaStream>,
        codes: Tensor<u8, 2>,
        scale: Fp8ScaleRef,
        layout: Fp8ScaleLayout,
        x: Tensor<bf16, 2>,
        y: &mut TensorMut<bf16, 2>,
    ) -> Result<()> {
        let scale = Self::check(&codes, scale, layout)?;
        validate_call(codes.shape, x, &y.0)?;
        let (n, k) = (codes.shape[0] as usize, codes.shape[1] as usize);
        let rows = x.shape[0] as usize;
        let per_channel = matches!(layout, Fp8ScaleLayout::PerChannel);
        if per_channel {
            ensure!(
                rows <= self.channel_direct_rows(),
                "per-channel FP8 rows={rows} exceed the direct bound {} and need the materialized BF16 weight",
                self.channel_direct_rows()
            );
        } else {
            self.require_rows(rows)?;
        }
        disjoint(&codes, &y.0)?;
        disjoint(&scale, &y.0)?;
        if per_channel && rows > self.small[1].len() {
            let mma = self
                .channel_mma
                .as_ref()
                .context("the fused per-channel MMA kernels are not loaded")?;
            let kernel = mma.kernel_for(rows);
            ensure!(
                k.is_multiple_of(16),
                "per-channel FP8 MMA requires K={k} divisible by 16"
            );
            let blocks = u64::from(x.shape[0].div_ceil(kernel.rows))
                * u64::from(codes.shape[0].div_ceil(kernel.columns));
            ensure!(
                blocks <= i32::MAX as u64,
                "FP8 channel MMA grid={blocks} exceeds i32::MAX"
            );
            return run_fp16_fault_when(&self.fp16_fault, self.stored_half, stream, || unsafe {
                stream
                    .launch_builder(&kernel.function)
                    .arg(&codes.ptr)
                    .arg(&scale.ptr)
                    .arg(&x.ptr)
                    .arg(&y.0.ptr)
                    .arg(&(x.shape[0] as i32))
                    .arg(&(codes.shape[0] as i32))
                    .arg(&(codes.shape[1] as i32))
                    .launch(crate::backend::gpu::LaunchConfig {
                        grid_dim: (blocks as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: kernel.shared_bytes,
                    })?;
                Ok(())
            });
        }
        if per_channel && x.shape[0] == 1 {
            let blocks = n.div_ceil(2) as u32;
            if self.gemv_split(n, k) == 4 {
                ensure!(
                    k.is_multiple_of(4),
                    "per-channel FP8 split needs K={k} divisible by 4"
                );
                ensure!(
                    4 * n <= self.parts.0.len() && n <= self.parts.1.len(),
                    "the per-channel GEMV of {n} rows splits past its workspace"
                );
                let (partial, _partial_guard) = self.parts.0.device_ptr(stream);
                let (counts, _counts_guard) = self.parts.1.device_ptr(stream);
                return run_fp16_fault_when(
                    &self.fp16_fault,
                    self.stored_half,
                    stream,
                    || unsafe {
                        stream
                            .launch_builder(&self.split)
                            .arg(&codes.ptr)
                            .arg(&scale.ptr)
                            .arg(&x.ptr)
                            .arg(&y.0.ptr)
                            .arg(&partial)
                            .arg(&counts)
                            .arg(&(n as i32))
                            .arg(&(k as i32))
                            .launch(crate::backend::gpu::LaunchConfig {
                                grid_dim: (blocks, 4, 1),
                                block_dim: (64, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                        Ok(())
                    },
                );
            } else {
                return run_fp16_fault_when(
                    &self.fp16_fault,
                    self.stored_half,
                    stream,
                    || unsafe {
                        stream
                            .launch_builder(&self.small[1][0])
                            .arg(&codes.ptr)
                            .arg(&scale.ptr)
                            .arg(&x.ptr)
                            .arg(&y.0.ptr)
                            .arg(&(n as i32))
                            .arg(&(k as i32))
                            .launch(crate::backend::gpu::LaunchConfig {
                                grid_dim: (blocks, 1, 1),
                                block_dim: (64, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                        Ok(())
                    },
                );
            }
        }
        let kernel = &match layout {
            Fp8ScaleLayout::Block(_) => &self.small[0],
            Fp8ScaleLayout::PerChannel => &self.small[1],
        }[x.shape[0] as usize - 1];
        if let Fp8ScaleLayout::PerChannel = layout {
            // The per-channel skinny kernel sums as the GEMV does, split included.
            let splits = self.gemv_split(n, k) as i32;
            return run_fp16_fault_when(&self.fp16_fault, self.stored_half, stream, || unsafe {
                stream
                    .launch_builder(kernel)
                    .arg(&codes.ptr)
                    .arg(&scale.ptr)
                    .arg(&x.ptr)
                    .arg(&y.0.ptr)
                    .arg(&(codes.shape[0] as i32))
                    .arg(&(codes.shape[1] as i32))
                    .arg(&splits)
                    .launch(crate::backend::gpu::ops::common::grid(
                        codes.shape[0].div_ceil(4) as usize,
                        128,
                    ))?;
                Ok(())
            });
        }
        run_fp16_fault_when(&self.fp16_fault, self.stored_half, stream, || unsafe {
            stream
                .launch_builder(kernel)
                .arg(&codes.ptr)
                .arg(&scale.ptr)
                .arg(&x.ptr)
                .arg(&y.0.ptr)
                .arg(&(codes.shape[0] as i32))
                .arg(&(codes.shape[1] as i32))
                .launch(crate::backend::gpu::ops::common::grid(
                    codes.shape[0].div_ceil(4) as usize,
                    128,
                ))?;
            Ok(())
        })
    }
    /// The split of a per-channel row at this shape: the GEMV's four-way split where the row count
    /// leaves the device idle, else one; the per-channel skinny kernel takes the same one.
    #[cfg(feature = "cuda")]
    fn gemv_split(&self, n: usize, k: usize) -> usize {
        if crate::numerics::fp8::gemv_splits(n, k, self.sms) == 4 || self.split_forced() {
            4
        } else {
            1
        }
    }
    #[cfg(feature = "cuda")]
    fn split_forced(&self) -> bool {
        #[cfg(test)]
        {
            self.split_forced
        }
        #[cfg(not(test))]
        {
            false
        }
    }
}
#[cfg(feature = "rocm")]
pub(crate) struct Fp8Projection {
    function: CudaFunction,
    context: Arc<CudaContext>,
    pointers: [u64; 4],
    shape: [i32; 3],
    launch: crate::backend::gpu::LaunchConfig,
}
#[cfg(feature = "rocm")]
impl Fp8Projection {
    pub fn run(&self, stream: &Arc<CudaStream>) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&self.context, stream.context()),
            "HIP per-channel projection context mismatch"
        );
        unsafe {
            stream
                .launch_builder(&self.function)
                .arg(&self.pointers[0])
                .arg(&self.pointers[1])
                .arg(&self.pointers[2])
                .arg(&self.pointers[3])
                .arg(&self.shape[0])
                .arg(&self.shape[1])
                .arg(&self.shape[2])
                .launch(self.launch)?;
        }
        Ok(())
    }
}
pub(crate) fn disjoint<T: Copy, U: Copy, const R: usize, const S: usize>(
    a: &Tensor<T, R>,
    b: &Tensor<U, S>,
) -> Result<()> {
    a.validate()?;
    b.validate()?;
    crate::backend::gpu::contracts::no_overlap(a, b, "linear input", "linear output")
}
pub(crate) fn validate_call<T: Copy>(
    weight: [u32; 2],
    x: Tensor<T, 2>,
    y: &Tensor<T, 2>,
) -> Result<()> {
    x.validate()?;
    y.validate()?;
    ensure!(
        weight[0] > 0 && weight[1] > 0 && weight.iter().all(|&v| v <= i32::MAX as u32),
        "invalid linear dimensions"
    );
    ensure!(
        x.shape[1] == weight[1] && y.shape == [x.shape[0], weight[0]],
        "linear activation shape mismatch"
    );
    ensure!(
        x.stride == [u64::from(weight[1]), 1] && y.stride == [u64::from(weight[0]), 1],
        "linear requires row-major activations"
    );
    disjoint(&x, y)
}
enum StoredKind<'a> {
    Bf16(&'a CudaSlice<bf16>),
    Bf16Pair {
        buffer: &'a Arc<CudaSlice<bf16>>,
        offset: usize,
        len: usize,
    },
    Bytes(&'a CudaSlice<u8>),
}

impl WeightCatalog {
    fn fp8_scale_ref(&self, name: &str, stream: &Arc<CudaStream>) -> Result<Fp8ScaleRef> {
        use safetensors::Dtype;
        let entry = self
            .manifest
            .entries
            .get(name)
            .context("FP8 scale absent from manifest")?;
        ensure!(
            entry.load && entry.shape.len() == 2,
            "FP8 scale must be a loaded matrix: {name}"
        );
        let (ptr, bytes) = match backend_ops::classify_stored(
            self.tensors.get(name).context("FP8 scale not uploaded")?,
        ) {
            None => anyhow::bail!("FP8 scale cannot use a dense BF16 slot"),
            Some(StoredKind::Bf16Pair { .. }) => {
                anyhow::bail!("FP8 scale cannot use a paired BF16 projection slice")
            }
            Some(StoredKind::Bf16(buffer)) => {
                ensure!(
                    entry.dtype == Dtype::BF16,
                    "FP8 scale native storage mismatch: {name}"
                );
                (
                    buffer.device_ptr(stream).0,
                    buffer.len().checked_mul(2).context("scale byte overflow")?,
                )
            }
            Some(StoredKind::Bytes(buffer)) => {
                ensure!(
                    matches!(entry.dtype, Dtype::F32 | Dtype::F8_E8M0),
                    "FP8 scale native storage mismatch: {name}"
                );
                (buffer.device_ptr(stream).0, buffer.len())
            }
        };
        ensure!(
            bytes == entry.bytes,
            "FP8 scale upload extent mismatch: {name}"
        );
        unsafe {
            Fp8ScaleRef::new(
                ptr,
                [
                    u32::try_from(entry.shape[0])?,
                    u32::try_from(entry.shape[1])?,
                ],
                bytes as u64,
                entry.dtype,
            )
        }
    }

    pub fn linear_ref(&self, name: &str, stream: &Arc<CudaStream>) -> Result<LinearWeightRef> {
        let entry = self
            .manifest
            .entries
            .get(name)
            .context("linear tensor missing from manifest")?;
        ensure!(entry.shape.len() == 2, "linear tensor must be a matrix");
        let shape = [
            u32::try_from(entry.shape[0])?,
            u32::try_from(entry.shape[1])?,
        ];
        let stride = [u64::from(shape[1]), 1];
        let stored = self
            .tensors
            .get(name)
            .context("linear tensor not uploaded")?;
        if let Some(weight) =
            backend_ops::resolve_slot_linear(self, stored, name, entry, shape, stream)?
        {
            return Ok(weight);
        }
        match backend_ops::classify_stored(stored).context("linear tensor slot already handled")? {
            StoredKind::Bf16(w) => {
                let (p, _r) = w.device_ptr(stream);
                Ok(LinearWeightRef::Bf16(unsafe {
                    Tensor::new(p, shape, stride, entry.bytes as u64)?
                }))
            }
            StoredKind::Bf16Pair {
                buffer,
                offset,
                len,
            } => {
                ensure!(
                    entry.dtype == safetensors::Dtype::BF16 && len * 2 == entry.bytes,
                    "BF16 paired slice extent mismatch: {name}"
                );
                Ok(LinearWeightRef::Bf16(crate::backend::gpu::contracts::view(
                    buffer, stream, offset, shape, stride,
                )?))
            }
            StoredKind::Bytes(w) => match entry.dtype {
                safetensors::Dtype::F8_E4M3 => {
                    let scale_name = entry
                        .scale_name
                        .as_ref()
                        .context("FP8 scale descriptor missing")?;
                    let layout = self
                        .linear_format
                        .fp8_layout()
                        .context("FP8 tensor declared as non-FP8")?;
                    let scale = self.fp8_scale_ref(scale_name, stream)?;
                    let (wp, _rw) = w.device_ptr(stream);
                    ensure!(
                        w.len() == entry.bytes,
                        "FP8 code upload extent mismatch: {name}"
                    );
                    let codes = unsafe { Tensor::new(wp, shape, stride, entry.bytes as u64)? };
                    scale.validate(&codes, layout)?;
                    Ok(LinearWeightRef::Fp8 {
                        layout,
                        codes,
                        scale,
                    })
                }
                safetensors::Dtype::U8 => {
                    ensure!(
                        self.linear_format == crate::model_spec::LinearFormat::NvFp4,
                        "NVFP4 tensor declared as {:?}",
                        self.linear_format
                    );
                    let stem = name
                        .strip_suffix(".weight")
                        .with_context(|| format!("invalid NVFP4 weight name: {name}"))?;
                    let scale_name = entry
                        .scale_name
                        .as_ref()
                        .context("NVFP4 scale descriptor missing")?;
                    ensure!(
                        scale_name == &format!("{stem}.weight_scale"),
                        "NVFP4 scale descriptor mismatch: {name}"
                    );
                    let scale_entry = self.manifest.entries.get(scale_name).with_context(|| {
                        format!("NVFP4 scale missing from manifest: {scale_name}")
                    })?;
                    ensure!(
                        scale_entry.dtype == safetensors::Dtype::F8_E4M3
                            && scale_entry.shape.len() == 2,
                        "NVFP4 scale must be 2D E4M3: {scale_name}"
                    );
                    let scale_shape = [
                        u32::try_from(scale_entry.shape[0])?,
                        u32::try_from(scale_entry.shape[1])?,
                    ];
                    let crate::backend::gpu::weights::StoredTensor::Bytes(sw) = self
                        .tensors
                        .get(scale_name)
                        .with_context(|| format!("NVFP4 scale not uploaded: {scale_name}"))?
                    else {
                        anyhow::bail!("NVFP4 scale not uploaded as bytes: {scale_name}");
                    };
                    ensure!(
                        sw.len() == scale_entry.bytes,
                        "NVFP4 scale upload extent mismatch: {scale_name}"
                    );
                    let ws2_name = format!("{stem}.weight_scale_2");
                    let ws2_entry = self
                        .manifest
                        .entries
                        .get(&ws2_name)
                        .with_context(|| format!("NVFP4 weight_scale_2 missing: {ws2_name}"))?;
                    ensure!(
                        ws2_entry.dtype == safetensors::Dtype::F32
                            && ws2_entry.shape.iter().product::<usize>() == 1
                            && ws2_entry.bytes == size_of::<f32>(),
                        "NVFP4 weight_scale_2 must be scalar F32: {ws2_name}"
                    );
                    let crate::backend::gpu::weights::StoredTensor::Bytes(gs) =
                        self.tensors.get(&ws2_name).with_context(|| {
                            format!("NVFP4 weight_scale_2 not uploaded: {ws2_name}")
                        })?
                    else {
                        anyhow::bail!("NVFP4 weight_scale_2 not uploaded as bytes: {ws2_name}");
                    };
                    ensure!(
                        gs.len() == size_of::<f32>(),
                        "NVFP4 weight_scale_2 upload extent mismatch: {ws2_name}"
                    );
                    let in_scale_name = format!("{stem}.input_scale");
                    let in_scale_entry =
                        self.manifest.entries.get(&in_scale_name).with_context(|| {
                            format!("NVFP4 input_scale missing: {in_scale_name}")
                        })?;
                    ensure!(
                        in_scale_entry.dtype == safetensors::Dtype::F32
                            && in_scale_entry.shape.iter().product::<usize>() == 1
                            && in_scale_entry.bytes == size_of::<f32>(),
                        "NVFP4 input_scale must be scalar F32: {in_scale_name}"
                    );
                    let crate::backend::gpu::weights::StoredTensor::Bytes(in_s) =
                        self.tensors.get(&in_scale_name).with_context(|| {
                            format!("NVFP4 input_scale not uploaded: {in_scale_name}")
                        })?
                    else {
                        anyhow::bail!("NVFP4 input_scale not uploaded as bytes: {in_scale_name}");
                    };
                    ensure!(
                        in_s.len() == size_of::<f32>(),
                        "NVFP4 input_scale upload extent mismatch: {in_scale_name}"
                    );
                    ensure!(
                        w.len() == entry.bytes,
                        "NVFP4 code upload extent mismatch: {name}"
                    );
                    let (wp, _rw) = w.device_ptr(stream);
                    let (sp, _rs) = sw.device_ptr(stream);
                    let (gp, _rg) = gs.device_ptr(stream);
                    let codes = unsafe { Tensor::new(wp, shape, stride, entry.bytes as u64)? };
                    let scale = unsafe {
                        Tensor::new(
                            sp,
                            scale_shape,
                            [u64::from(scale_shape[1]), 1],
                            scale_entry.bytes as u64,
                        )?
                    };
                    let global_scale =
                        unsafe { Tensor::new(gp, [1], [1], size_of::<f32>() as u64)? };
                    validate_nvfp4(&codes, &scale, &global_scale)?;
                    backend_ops::nvfp4_weight_ref(name, codes, scale, global_scale)
                }
                other => anyhow::bail!("unsupported native linear weight dtype {other:?}: {name}"),
            },
        }
    }
}
#[cfg(feature = "cuda")]
impl crate::plan::linear::LayerDequantPlan {
    pub(crate) fn weight(&self, name: &str, arena: &Scratch) -> Result<LinearWeightRef> {
        arena.validate(self.bytes)?;
        let slot = self
            .slots
            .get(name)
            .context("missing materialized weight")?;
        Ok(LinearWeightRef::Bf16(unsafe {
            Tensor::new(
                arena.ptr + slot.offset_bytes,
                [slot.n, slot.k],
                [u64::from(slot.k), 1],
                u64::from(slot.n) * u64::from(slot.k) * 2,
            )?
        }))
    }
}

struct BoundProjection {
    resident: LinearWeightRef,
    #[cfg(feature = "cuda")]
    prefill: Option<Tensor<bf16, 2>>,
    native: std::cell::RefCell<Option<NativeProjection>>,
    #[cfg(feature = "rocm")]
    calls: std::cell::RefCell<std::collections::BTreeMap<(u32, u64, u64), Fp8Projection>>,
    invariant_rows: usize,
    /// Rows 1..=family_rows run the bound row-invariant family plan; 0 when no family is bound.
    #[cfg(feature = "cuda")]
    family_rows: u32,
}

/// Activation codes and scales of one layer's native projections, sized by its widest one.
struct NativeBuffers {
    codes: CudaSlice<u8>,
    scales: CudaSlice<f32>,
    rows: u32,
    k: u32,
}

impl NativeBuffers {
    fn new(stream: &Arc<CudaStream>, rows: u32, k: u32) -> Result<Self> {
        let elements = u64::from(rows) * u64::from(k);
        let cells = u64::from(rows) * u64::from(k.div_ceil(128));
        ensure!(
            cells.div_ceil(4) <= i32::MAX as u64,
            "FP8 quantization grid overflow"
        );
        let codes = stream.alloc_zeros(usize::try_from(elements)?)?;
        let scales = stream.alloc_zeros(usize::try_from(cells)?)?;
        Ok(Self {
            codes,
            scales,
            rows,
            k,
        })
    }

    #[cfg(feature = "cuda")]
    fn allocation_bytes(&self) -> usize {
        self.codes.len() + self.scales.len() * std::mem::size_of::<f32>()
    }
}

pub(crate) struct NativeProjection {
    weight: LinearWeightRef,
    k: u32,
    quant: CudaFunction,
    buffers: Arc<NativeBuffers>,
    codes_view: crate::backend::gpu::contracts::Tensor<u8, 2>,
    scales_view: crate::backend::gpu::contracts::Tensor<f32, 2>,
}

impl NativeProjection {
    /// The bytes of the activation buffers. The projections of a layer share one pair, so a sum over
    /// them counts the pair once per projection that owns its own.
    #[cfg(feature = "cuda")]
    pub(crate) fn allocation_bytes(&self) -> usize {
        self.buffers.allocation_bytes()
    }

    pub(crate) fn new(
        ops: &Fp8Ops,
        stream: &Arc<CudaStream>,
        weight: LinearWeightRef,
        rows: u32,
    ) -> Result<Self> {
        let k = Self::checked(weight, rows)?;
        let buffers = Arc::new(NativeBuffers::new(stream, rows, k)?);
        Self::in_buffers(ops, stream, weight, rows, buffers)
    }

    /// `buffers` serves every native projection of the layer: they run one after another on one stream.
    fn in_buffers(
        ops: &Fp8Ops,
        stream: &Arc<CudaStream>,
        weight: LinearWeightRef,
        rows: u32,
        buffers: Arc<NativeBuffers>,
    ) -> Result<Self> {
        let k = Self::checked(weight, rows)?;
        ensure!(
            rows == buffers.rows && k <= buffers.k,
            "native projection exceeds the layer's activation buffers"
        );
        let codes_view = crate::backend::gpu::contracts::view(
            &buffers.codes,
            stream,
            0,
            [rows, k],
            [u64::from(k), 1],
        )?;
        let scales_view = crate::backend::gpu::contracts::view(
            &buffers.scales,
            stream,
            0,
            [rows, k.div_ceil(128)],
            [u64::from(k.div_ceil(128)), 1],
        )?;
        Ok(Self {
            weight,
            k,
            quant: ops.quant_block_f32.clone(),
            buffers,
            codes_view,
            scales_view,
        })
    }

    /// The input width of `weight` for `rows` rows, after the layout checks of a native projection.
    fn checked(weight: LinearWeightRef, rows: u32) -> Result<u32> {
        let LinearWeightRef::Fp8 {
            codes,
            scale,
            layout,
        } = weight
        else {
            anyhow::bail!("native projection requires FP8 weights");
        };
        scale.validate(&codes, layout)?;
        ensure!(
            layout.block_scale().is_some_and(
                |block| block.dtype() == safetensors::Dtype::F32 && block.block() == [128, 128]
            ),
            "layer FP8 activation preparation requires F32 block128 scales"
        );
        ensure!(
            rows > 0 && rows <= i32::MAX as u32,
            "invalid native projection rows"
        );
        Ok(codes.shape[1])
    }

    pub(crate) fn run(
        &self,
        ops: &Fp8Ops,
        stream: &Arc<CudaStream>,
        x: Tensor<bf16, 2>,
        y: &TensorMut<bf16, 2>,
    ) -> Result<()> {
        let LinearWeightRef::Fp8 { codes: weight, .. } = self.weight else {
            unreachable!("native projection requires FP8 weights")
        };
        validate_call(weight.shape, x, &y.0)?;
        let (capacity, k) = (self.buffers.rows, self.k);
        let m = x.shape[0];
        ensure!(
            m > 0 && m <= capacity && x.shape[1] == k,
            "native FP8 projection row plan mismatch"
        );
        let codes = unsafe {
            Tensor::new(
                self.codes_view.ptr,
                [m, k],
                [u64::from(k), 1],
                u64::from(m) * u64::from(k),
            )?
        };
        let groups = k.div_ceil(128);
        let scales = unsafe {
            Tensor::new(
                self.scales_view.ptr,
                [m, groups],
                [u64::from(groups), 1],
                u64::from(m) * u64::from(groups) * 4,
            )?
        };
        disjoint(&x, &codes)?;
        disjoint(&x, &scales)?;
        unsafe {
            stream
                .launch_builder(&self.quant)
                .arg(&x.ptr)
                .arg(&codes.ptr)
                .arg(&scales.ptr)
                .arg(&(m as i32))
                .arg(&(k as i32))
                .launch(crate::backend::gpu::ops::common::grid(
                    (u64::from(m) * u64::from(groups)).div_ceil(4) as usize,
                    128,
                ))?;
        }
        ops.bind_block(self.weight, codes, Fp8ScaleRef::F32(scales), y)?
            .run(stream)
    }
}
/// Setup-bound views for a layer. Engine retains catalog/arena storage; run does
/// not construct tensor names, allocate scratch or invoke a Lt heuristic.
pub(crate) struct LayerLinearPlan {
    projections: std::collections::BTreeMap<String, BoundProjection>,
    #[cfg(feature = "cuda")]
    materialize: Vec<(LinearWeightRef, TensorMut<bf16, 2>)>,
}

#[derive(Clone, Debug)]
pub(crate) enum BoundFfn {
    Dense,
    Native {
        router: Tensor<bf16, 2>,
        shared: Box<[LinearWeightRef; 3]>,
    },
    Moe {
        router: Tensor<bf16, 2>,
        score: crate::model_spec::RouterScore,
        shared: Box<[Tensor<bf16, 2>; 3]>,
        shared_gate: Option<Tensor<bf16, 1>>,
    },
}

impl BoundFfn {
    pub fn bind(spec: &crate::model_spec::ModelSpec, linear: &mut LayerLinearPlan) -> Result<Self> {
        let Some(moe) = spec
            .moe
            .filter(|_| linear.projections.contains_key(glm5_next::GLM_MLP_GATE))
        else {
            return Ok(Self::Dense);
        };
        let h = spec.hidden;
        let i = moe.shared_intermediate;
        let router = linear.take_bf16(glm5_next::GLM_MLP_GATE, [moe.experts, h])?;
        if spec.architecture == crate::model_spec::Architecture::Glm5Next {
            let mut take = |role: &str| -> Result<LinearWeightRef> {
                let projection = linear
                    .projections
                    .remove(role)
                    .with_context(|| format!("native FFN projection not bound: {role}"))?;
                ensure!(
                    matches!(
                        projection.resident,
                        LinearWeightRef::Fp8 {
                            scale: Fp8ScaleRef::F32(_),
                            ..
                        }
                    ),
                    "native FFN requires FP32-scale FP8 weights: {role}"
                );
                Ok(projection.resident)
            };
            return Ok(Self::Native {
                router,
                shared: Box::new([
                    take(glm5_next::GLM_MLP_SHARED_GATE)?,
                    take(glm5_next::GLM_MLP_SHARED_UP)?,
                    take(glm5_next::GLM_MLP_SHARED_DOWN)?,
                ]),
            });
        }
        let shared = Box::new([
            linear.take_bf16("mlp.shared_expert.gate_proj.weight", [i, h])?,
            linear.take_bf16("mlp.shared_expert.up_proj.weight", [i, h])?,
            linear.take_bf16("mlp.shared_expert.down_proj.weight", [h, i])?,
        ]);
        let shared_gate = if moe.shared_gate {
            let gate = linear.take_bf16("mlp.shared_expert_gate.weight", [1, h])?;
            Some(unsafe { Tensor::new(gate.ptr, [h], [1], gate.span_bytes)? })
        } else {
            None
        };
        Ok(Self::Moe {
            router,
            score: moe.score,
            shared,
            shared_gate,
        })
    }

    pub fn prepare(&self, blas: &super::blas::Blas, rows: u32) -> Result<()> {
        match self {
            Self::Dense => Ok(()),
            Self::Native { .. } => Ok(()),
            Self::Moe {
                shared,
                shared_gate,
                ..
            } => {
                if let Some(gate) = shared_gate {
                    gate.validate()?;
                }
                for weight in shared.iter() {
                    blas.prepare_fixed(rows, weight.shape[0], weight.shape[1])?;
                }
                Ok(())
            }
        }
    }
}

/// The rows a prefill batch runs on a weight's codes: NVFP4's bound, a per-channel FP8 weight's
/// fused bound and otherwise the bound of the block-scaled kernels.
#[cfg(feature = "cuda")]
fn direct_rows(
    weight: LinearWeightRef,
    blas: &super::blas::Blas,
) -> Result<std::ops::RangeInclusive<usize>> {
    Ok(match weight {
        LinearWeightRef::NvFp4 { .. } => blas.direct_quant_rows(),
        LinearWeightRef::Fp8 {
            layout: Fp8ScaleLayout::PerChannel,
            ..
        } => 1..=blas.fp8_ops()?.channel_direct_rows(),
        _ => blas.direct_fp8_rows(),
    })
}

/// Rows 1..=family_rows of a family-bound projection through the row-invariant plan; `None` when the projection has
/// no family or the row count is above it.
#[cfg(feature = "cuda")]
fn run_row_family(
    blas: &super::blas::Blas,
    p: &BoundProjection,
    x: Tensor<bf16, 2>,
    y: &mut TensorMut<bf16, 2>,
) -> Option<Result<()>> {
    if p.family_rows == 0 || x.shape[0] > p.family_rows {
        return None;
    }
    let LinearWeightRef::Bf16(weight) = p.resident else {
        return Some(Err(anyhow::anyhow!(
            "row family bound on a non-BF16 projection"
        )));
    };
    Some(blas.linear_row_family(weight, x, y, 1.0, 0.0))
}

#[cfg(feature = "rocm")]
fn run_row_family(
    _blas: &super::blas::Blas,
    _p: &BoundProjection,
    _x: Tensor<bf16, 2>,
    _y: &mut TensorMut<bf16, 2>,
) -> Option<Result<()>> {
    None
}

/// Where each BF16 projection of a layer runs for rows 1..=verify_rows.
#[cfg(feature = "cuda")]
#[derive(Default)]
pub(crate) struct RowFamilyBinding {
    pub(crate) family: Vec<(
        String,
        crate::backend::setup::LinearShape,
        super::blas::RowFamilyCandidate,
    )>,
    pub(crate) skinny: Vec<(String, crate::backend::setup::LinearShape, (u32, u32, u32))>,
}

impl LayerLinearPlan {
    /// Routes every BF16 projection for rows 1..=verify_rows: the row-invariant family whose one-row plan covers
    /// every SM, or the row-invariant skinny kernel when no qualified candidate covers the SMs. A projection that
    /// neither covers is an error naming the shape.
    #[cfg(feature = "cuda")]
    pub(crate) fn bind_row_families(
        &mut self,
        blas: &super::blas::Blas,
        verify_rows: u32,
    ) -> Result<RowFamilyBinding> {
        ensure!(
            verify_rows > 1,
            "row families need at least two verify rows, got {verify_rows}"
        );
        let mut binding = RowFamilyBinding::default();
        let mut seen: std::collections::BTreeMap<
            (u32, u32),
            Result<Option<super::blas::RowFamilyCandidate>>,
        > = std::collections::BTreeMap::new();
        for (role, p) in self.projections.iter_mut() {
            if p.native.borrow().is_some() || p.invariant_rows >= verify_rows as usize {
                continue;
            }
            let LinearWeightRef::Bf16(weight) = p.resident else {
                continue;
            };
            let (output, input) = (weight.shape[0], weight.shape[1]);
            let shape = crate::backend::setup::LinearShape {
                rows: verify_rows as usize,
                output: output as usize,
                input: input as usize,
            };
            let chosen = *seen
                .entry((output, input))
                .or_insert_with(|| {
                    (|| -> Result<Option<super::blas::RowFamilyCandidate>> {
                        let Some(chosen) = blas.bind_covering_row_family(shape)? else {
                            ensure!(
                                (verify_rows as usize) <= crate::plan::linear::MAX_SKINNY_ROWS,
                                "no row-invariant family covers the SMs and the skinny kernel takes at most {} rows",
                                crate::plan::linear::MAX_SKINNY_ROWS
                            );
                            blas.prepare_skinny(shape)?;
                            return Ok(None);
                        };
                        for rows in 1..=verify_rows {
                            let plan_shape = crate::backend::setup::LinearShape {
                                rows: rows as usize,
                                ..shape
                            };
                            blas.bind_workspace(blas.fixed_workspace(plan_shape, true)?)?;
                        }
                        Ok(Some(chosen))
                    })()
                })
                .as_ref()
                .map_err(|error| {
                    anyhow::anyhow!(
                        "no row-invariant path for {role} ({output}x{input}) at verify rows {verify_rows}: {error:#}"
                    )
                })?;
            match chosen {
                Some(chosen) => {
                    p.family_rows = verify_rows;
                    binding.family.push((role.clone(), shape, chosen));
                }
                None => {
                    p.invariant_rows = verify_rows as usize;
                    let one_row = crate::backend::setup::LinearShape { rows: 1, ..shape };
                    let grid = blas.skinny_grid(one_row)?;
                    binding.skinny.push((role.clone(), shape, grid));
                }
            }
        }
        Ok(binding)
    }

    /// Whether a prefill batch of `rows` rows runs one of the layer's quantized projections on
    /// its materialized weight.
    #[cfg(feature = "cuda")]
    pub fn materializes_at(&self, blas: &super::blas::Blas, rows: usize) -> Result<bool> {
        for (weight, _) in &self.materialize {
            if !direct_rows(*weight, blas)?.contains(&rows) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    #[cfg(feature = "rocm")]
    pub fn library_shapes(
        &self,
        rows: u32,
    ) -> impl Iterator<Item = crate::backend::setup::LinearShape> + '_ {
        self.projections.values().filter_map(move |projection| {
            let LinearWeightRef::Bf16(weight) = projection.resident else {
                return None;
            };
            (rows as usize > projection.invariant_rows).then_some(
                crate::backend::setup::LinearShape {
                    rows: rows as usize,
                    output: weight.shape[0] as usize,
                    input: weight.shape[1] as usize,
                },
            )
        })
    }

    fn take_bf16(&mut self, role: &str, expected: [u32; 2]) -> Result<Tensor<bf16, 2>> {
        let projection = self
            .projections
            .remove(role)
            .with_context(|| format!("FFN projection not bound: role={role}"))?;
        let LinearWeightRef::Bf16(weight) = projection.resident else {
            anyhow::bail!(
                "FFN projection format mismatch: role={role} format=Fp8E4m3Block expected=Bf16"
            );
        };
        ensure!(
            weight.shape == expected && weight.stride == [u64::from(expected[1]), 1],
            "FFN projection layout mismatch: role={role} shape={:?} stride={:?} expected={expected:?}",
            weight.shape,
            weight.stride
        );
        Ok(weight)
    }

    pub fn bind(
        plan: &crate::plan::linear::LayerDequantPlan,
        catalog: &WeightCatalog,
        arena: Option<&Scratch>,
        stream: &Arc<CudaStream>,
    ) -> Result<Self> {
        let mut state = backend_ops::BindState::begin(plan, catalog, arena)?;
        let prefix = &plan.prefix;
        let mut projections = std::collections::BTreeMap::new();
        for (name, entry) in &catalog.manifest.entries {
            if !entry.is_linear_projection() || !name.starts_with(prefix) {
                continue;
            }
            let resident = catalog.linear_ref(name, stream)?;
            let role = &name[prefix.len()..];
            let invariant_rows = if matches!(
                role,
                "linear_attn.in_proj_a.weight" | "linear_attn.in_proj_b.weight"
            ) {
                ensure!(
                    matches!(resident, LinearWeightRef::Bf16(_)),
                    "GDN gate projection requires BF16: {role}"
                );
                crate::plan::linear::MAX_SKINNY_ROWS
            } else {
                0
            };
            let bound = state.bind_projection(plan, arena, name, resident, invariant_rows)?;
            projections.insert(role.to_owned(), bound);
        }
        state.finish(plan, projections)
    }
    pub(crate) fn fuse_pair(
        &mut self,
        plan: &crate::plan::linear::LayerDequantPlan,
        manifest: &crate::format::checkpoint::TensorManifest,
        first: &str,
        second: &str,
        fused: &str,
    ) -> Result<()> {
        let (shape, span_bytes) = plan.validate_contiguous_pair(manifest, first, second)?;
        let first_name = format!("{}{first}", plan.prefix);
        let second_name = format!("{}{second}", plan.prefix);
        let proj_a = self
            .projections
            .remove(first)
            .with_context(|| format!("layer {} projection not bound: {first_name}", plan.layer))?;
        let proj_b = self
            .projections
            .remove(second)
            .with_context(|| format!("layer {} projection not bound: {second_name}", plan.layer))?;
        ensure!(
            proj_a.invariant_rows == 0 && proj_b.invariant_rows == 0,
            "layer {} projections {first_name} and {second_name} cannot fuse invariant rows",
            plan.layer
        );
        let (LinearWeightRef::Bf16(ta), LinearWeightRef::Bf16(tb)) =
            (proj_a.resident, proj_b.resident)
        else {
            anyhow::bail!(
                "layer {} projections {first_name} and {second_name} require BF16 weights",
                plan.layer
            );
        };
        ensure!(
            ta.shape[1] == shape[1]
                && tb.shape[1] == shape[1]
                && ta.shape[0].checked_add(tb.shape[0]) == Some(shape[0])
                && ta.stride == [u64::from(shape[1]), 1]
                && tb.stride == [u64::from(shape[1]), 1]
                && ta.span_bytes.checked_add(tb.span_bytes) == Some(span_bytes)
                && ta.ptr.checked_add(ta.span_bytes) == Some(tb.ptr),
            "layer {} projections {first_name} and {second_name} are not contiguous in device memory",
            plan.layer
        );
        let weight = unsafe { Tensor::new(ta.ptr, shape, [u64::from(shape[1]), 1], span_bytes)? };
        self.projections
            .insert(fused.to_owned(), backend_ops::bound_bf16_projection(weight));
        Ok(())
    }
    pub fn prepare_native(&self, ops: &Fp8Ops, stream: &Arc<CudaStream>, rows: u32) -> Result<()> {
        let is_native = |projection: &BoundProjection| {
            matches!(
                projection.resident,
                LinearWeightRef::Fp8 {
                    scale: Fp8ScaleRef::F32(_),
                    ..
                }
            )
        };
        let widest = self
            .projections
            .values()
            .filter(|projection| is_native(projection))
            .filter_map(|projection| match projection.resident {
                LinearWeightRef::Fp8 { codes, .. } => Some(codes.shape[1]),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        if widest == 0 {
            return Ok(());
        }
        // One pair of activation buffers serves the layer's native projections.
        let buffers = Arc::new(NativeBuffers::new(stream, rows, widest)?);
        for projection in self
            .projections
            .values()
            .filter(|projection| is_native(projection))
        {
            let mut native = projection.native.borrow_mut();
            ensure!(native.is_none(), "native projection already bound");
            *native = Some(NativeProjection::in_buffers(
                ops,
                stream,
                projection.resident,
                rows,
                Arc::clone(&buffers),
            )?);
        }
        Ok(())
    }
    pub fn prepare(&self, blas: &super::blas::Blas, rows: u32) -> Result<()> {
        for p in self.projections.values() {
            let Some(weight) = backend_ops::prepare_weight(p)? else {
                continue;
            };
            if p.invariant_rows > 0 {
                blas.prepare_skinny(crate::backend::setup::LinearShape {
                    rows: (rows as usize).min(p.invariant_rows),
                    output: weight.shape[0] as usize,
                    input: weight.shape[1] as usize,
                })?;
            }
            let direct_bound = backend_ops::prepare_direct_bound(p, blas)?;
            if rows as usize > direct_bound {
                #[cfg(feature = "cuda")]
                if matches!(p.resident, LinearWeightRef::NvFp4 { .. }) {
                    blas.prepare_materialized_nvfp4(rows, weight.shape)?;
                    continue;
                }
                blas.prepare_fixed(rows, weight.shape[0], weight.shape[1])?;
            }
        }
        Ok(())
    }
    #[cfg(feature = "rocm")]
    pub fn bind_call(
        &self,
        ops: &Fp8Ops,
        role: &str,
        x: Tensor<bf16, 2>,
        y: &TensorMut<bf16, 2>,
        invariant: bool,
    ) -> Result<()> {
        let projection = self
            .projections
            .get(role)
            .with_context(|| format!("layer projection not bound: {role}"))?;
        if let LinearWeightRef::Bf16(weight) = projection.resident {
            validate_call(weight.shape, x, &y.0)?;
            return disjoint(&weight, &y.0);
        }
        let call = ops.bind_native(projection.resident, x, y, invariant)?;
        let key = (x.shape[0], x.ptr, y.0.ptr);
        let mut calls = projection.calls.borrow_mut();
        ensure!(
            !calls.contains_key(&key),
            "HIP layer projection call already bound: {role}"
        );
        calls.insert(key, call);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub fn materialize(
        &mut self,
        blas: &super::blas::Blas,
        stream: &Arc<CudaStream>,
    ) -> Result<()> {
        for (weight, dst) in &mut self.materialize {
            match *weight {
                LinearWeightRef::Fp8 {
                    codes,
                    scale,
                    layout,
                } => blas
                    .fp8_ops()?
                    .materialize(stream, codes, scale, layout, dst)?,
                LinearWeightRef::NvFp4 {
                    codes,
                    scale,
                    global_scale,
                } => blas
                    .nvfp4_ops()?
                    .materialize(stream, codes, scale, global_scale, dst)?,
                LinearWeightRef::Bf16(_) => {
                    anyhow::bail!("materialization source requires a quantized weight")
                }
            }
        }
        Ok(())
    }
    pub(crate) fn bf16_weight(&self, role: &str) -> Result<Tensor<bf16, 2>> {
        let p = self
            .projections
            .get(role)
            .with_context(|| format!("layer projection not bound: {role}"))?;
        ensure!(
            p.native.borrow().is_none(),
            "linear_gelu_mul requires a resident BF16 projection: {role}"
        );
        let LinearWeightRef::Bf16(weight) = p.resident else {
            anyhow::bail!("linear_gelu_mul requires a BF16 projection: {role}");
        };
        Ok(weight)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn bf16_resident(&self, role: &str) -> Result<Option<Tensor<bf16, 2>>> {
        let Some(p) = self.projections.get(role) else {
            return Ok(None);
        };
        if p.native.borrow().is_some() {
            return Ok(None);
        }
        #[cfg(feature = "cuda")]
        if p.family_rows != 0 {
            return Ok(None);
        }
        match p.resident {
            LinearWeightRef::Bf16(weight) => Ok(Some(weight)),
            _ => Ok(None),
        }
    }

    #[cfg(feature = "cuda")]
    fn nvfp4_resident(&self, role: &str) -> Result<Option<LinearWeightRef>> {
        Ok(self.projections.get(role).and_then(|p| {
            (p.native.borrow().is_none()
                && p.family_rows == 0
                && matches!(p.resident, LinearWeightRef::NvFp4 { .. }))
            .then_some(p.resident)
        }))
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn nvfp4_decode_swiglu_ready(
        &self,
        blas: &super::blas::Blas,
        phase: ExecutionPhase,
        x_shape: [u32; 2],
        y_shape: [u32; 2],
        roles: [&str; 2],
    ) -> Result<bool> {
        if phase != ExecutionPhase::Decode || x_shape[0] != 1 {
            return Ok(false);
        }
        let (Some(gate), Some(up)) = (
            self.nvfp4_resident(roles[0])?,
            self.nvfp4_resident(roles[1])?,
        ) else {
            return Ok(false);
        };
        let (
            LinearWeightRef::NvFp4 {
                codes: gate_codes,
                scale: gate_scale,
                global_scale: gate_global,
            },
            LinearWeightRef::NvFp4 {
                codes: up_codes,
                scale: up_scale,
                global_scale: up_global,
            },
        ) = (gate, up)
        else {
            unreachable!()
        };
        let [gn, gk] = validate_nvfp4(&gate_codes, &gate_scale, &gate_global)?;
        let [un, uk] = validate_nvfp4(&up_codes, &up_scale, &up_global)?;
        if !((gn, gk) == (un, uk)
            && gn > 0
            && gn.is_multiple_of(4)
            && gk.is_multiple_of(1024)
            && x_shape == [1, gk]
            && y_shape == [1, gn])
        {
            return Ok(false);
        }
        Ok(blas.nvfp4_ops()?.stripe_fusions_ready())
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn run_nvfp4_decode_swiglu(
        &self,
        blas: &super::blas::Blas,
        roles: [&str; 2],
        x: Tensor<bf16, 2>,
        y: &mut TensorMut<bf16, 2>,
    ) -> Result<()> {
        let gate = self
            .nvfp4_resident(roles[0])?
            .context("swiglu gate projection is not NVFP4")?;
        let up = self
            .nvfp4_resident(roles[1])?
            .context("swiglu up projection is not NVFP4")?;
        blas.nvfp4_ops()?.gemm_swiglu(blas.stream(), gate, up, x, y)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn nvfp4_decode_group_ready(
        &self,
        blas: &super::blas::Blas,
        phase: ExecutionPhase,
        x_shape: [u32; 2],
        roles: &[&str],
        y_shapes: &[[u32; 2]],
    ) -> Result<bool> {
        if phase != ExecutionPhase::Decode
            || x_shape[0] != 1
            || roles.len() != y_shapes.len()
            || !(2..=3).contains(&roles.len())
        {
            return Ok(false);
        }
        let k = x_shape[1];
        if k == 0 || !k.is_multiple_of(1024) {
            return Ok(false);
        }
        for (&role, &shape) in roles.iter().zip(y_shapes) {
            let Some(weight) = self.nvfp4_resident(role)? else {
                return Ok(false);
            };
            let LinearWeightRef::NvFp4 {
                codes,
                scale,
                global_scale,
            } = weight
            else {
                unreachable!()
            };
            let [n, wk] = validate_nvfp4(&codes, &scale, &global_scale)?;
            if n == 0 || !n.is_multiple_of(8) || wk != k || shape != [1, n] {
                return Ok(false);
            }
        }
        Ok(blas.nvfp4_ops()?.stripe_fusions_ready())
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn run_nvfp4_decode_group(
        &self,
        blas: &super::blas::Blas,
        roles: &[&str],
        x: Tensor<bf16, 2>,
        outputs: &[TensorMut<bf16, 2>],
    ) -> Result<()> {
        let weights = roles
            .iter()
            .map(|role| {
                self.nvfp4_resident(role)?
                    .with_context(|| format!("group projection {role} is not NVFP4"))
            })
            .collect::<Result<Vec<_>>>()?;
        blas.nvfp4_ops()?
            .gemm_group(blas.stream(), &weights, x, outputs)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn nvfp4_decode_residual_ready(
        &self,
        blas: &super::blas::Blas,
        phase: ExecutionPhase,
        x_shape: [u32; 2],
        y_shape: [u32; 2],
        role: &str,
    ) -> Result<bool> {
        if phase != ExecutionPhase::Decode || x_shape[0] != 1 {
            return Ok(false);
        }
        let Some(weight) = self.nvfp4_resident(role)? else {
            return Ok(false);
        };
        let LinearWeightRef::NvFp4 {
            codes,
            scale,
            global_scale,
        } = weight
        else {
            unreachable!()
        };
        let [n, k] = validate_nvfp4(&codes, &scale, &global_scale)?;
        if !(n > 0
            && n.is_multiple_of(4)
            && k > 0
            && k.is_multiple_of(1024)
            && x_shape == [1, k]
            && y_shape == [1, n])
        {
            return Ok(false);
        }
        Ok(blas.nvfp4_ops()?.stripe_fusions_ready())
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn run_nvfp4_decode_residual(
        &self,
        blas: &super::blas::Blas,
        role: &str,
        x: Tensor<bf16, 2>,
        residual: &mut TensorMut<bf16, 2>,
    ) -> Result<()> {
        let weight = self
            .nvfp4_resident(role)?
            .with_context(|| format!("residual projection {role} is not NVFP4"))?;
        blas.nvfp4_ops()?
            .gemm_residual(blas.stream(), weight, x, residual)
    }

    #[cfg(not(feature = "cuda"))]
    pub(crate) fn nvfp4_decode_swiglu_ready(
        &self,
        _blas: &super::blas::Blas,
        _phase: ExecutionPhase,
        _x_shape: [u32; 2],
        _y_shape: [u32; 2],
        _roles: [&str; 2],
    ) -> Result<bool> {
        Ok(false)
    }

    #[cfg(not(feature = "cuda"))]
    pub(crate) fn run_nvfp4_decode_swiglu(
        &self,
        _blas: &super::blas::Blas,
        _roles: [&str; 2],
        _x: Tensor<bf16, 2>,
        _y: &mut TensorMut<bf16, 2>,
    ) -> Result<()> {
        anyhow::bail!("NVFP4 decode swiglu requires CUDA")
    }

    #[cfg(not(feature = "cuda"))]
    pub(crate) fn nvfp4_decode_group_ready(
        &self,
        _blas: &super::blas::Blas,
        _phase: ExecutionPhase,
        _x_shape: [u32; 2],
        _roles: &[&str],
        _y_shapes: &[[u32; 2]],
    ) -> Result<bool> {
        Ok(false)
    }

    #[cfg(not(feature = "cuda"))]
    pub(crate) fn run_nvfp4_decode_group(
        &self,
        _blas: &super::blas::Blas,
        _roles: &[&str],
        _x: Tensor<bf16, 2>,
        _outputs: &[TensorMut<bf16, 2>],
    ) -> Result<()> {
        anyhow::bail!("NVFP4 decode group requires CUDA")
    }

    #[cfg(not(feature = "cuda"))]
    pub(crate) fn nvfp4_decode_residual_ready(
        &self,
        _blas: &super::blas::Blas,
        _phase: ExecutionPhase,
        _x_shape: [u32; 2],
        _y_shape: [u32; 2],
        _role: &str,
    ) -> Result<bool> {
        Ok(false)
    }

    #[cfg(not(feature = "cuda"))]
    pub(crate) fn run_nvfp4_decode_residual(
        &self,
        _blas: &super::blas::Blas,
        _role: &str,
        _x: Tensor<bf16, 2>,
        _residual: &mut TensorMut<bf16, 2>,
    ) -> Result<()> {
        anyhow::bail!("NVFP4 decode residual requires CUDA")
    }

    pub fn run(
        &self,
        blas: &super::blas::Blas,
        role: &str,
        phase: crate::plan::op_contract::ExecutionPhase,
        x: Tensor<bf16, 2>,
        y: &mut TensorMut<bf16, 2>,
    ) -> Result<()> {
        let p = self
            .projections
            .get(role)
            .with_context(|| format!("layer projection not bound: {role}"))?;
        if let Some(native) = p.native.borrow().as_ref() {
            return native.run(blas.fp8_ops()?, blas.stream(), x, y);
        }
        if let Some(result) = run_row_family(blas, p, x, y) {
            return result;
        }
        backend_ops::run_projection(p, blas, phase, x, y)
    }
}

/// `ceil(waves) / waves` for a positive finite wave count.
#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub(crate) fn wave_multiplier(waves: f64) -> Result<f64> {
    ensure!(
        waves.is_finite() && waves > 0.0,
        "invalid Lt wave count {waves}"
    );
    Ok(waves.ceil() / waves)
}

/// Index of the strictly lower whole-wave multiplier. Equal multipliers keep index 0.
#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub(crate) fn lower_wave_index(waves: &[f64]) -> Result<usize> {
    ensure!(!waves.is_empty(), "empty Lt wave list");
    let mut best = 0usize;
    let mut best_cost = wave_multiplier(waves[0])?;
    for (index, &count) in waves.iter().enumerate().skip(1) {
        let cost = wave_multiplier(count)?;
        if cost < best_cost {
            best = index;
            best_cost = cost;
        }
    }
    Ok(best)
}

#[cfg(test)]
pub(in crate::backend::gpu) fn q4_0_block_f32(block: &[u8], high_nibble_first: bool) -> [f32; 32] {
    let d = half::f16::from_bits(u16::from_le_bytes([block[0], block[1]])).to_f32();
    let low = |j: usize| ((block[2 + j] & 0x0f) as i32 - 8) as f32 * d;
    let high = |j: usize| ((block[2 + j] >> 4) as i32 - 8) as f32 * d;
    let mut out = [0.0f32; 32];
    for j in 0..16 {
        out[j] = if high_nibble_first { high(j) } else { low(j) };
        out[16 + j] = if high_nibble_first { low(j) } else { high(j) };
    }
    out
}

#[cfg(test)]
mod tests;
