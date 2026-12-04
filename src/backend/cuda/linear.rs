//! Typed Linear views; all BF16 plans execute through the shared Blas handle.
//! Typed linear views with explicit native input and output formats.
use super::{
    contracts::{RowDomain, Scratch, Tensor, TensorMut},
    weights::WeightCatalog,
};
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::{CudaContext, CudaFunction, CudaStream, DevicePtr, PushKernelArg};
use crate::fp8::Fp8ScaleLayout;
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
                    .launch(super::ops::flat(count as usize))?;
            }
            scratch.0
        } else {
            input
        };
        blas.linear_typed(
            crate::op_contract::ExecutionPhase::Prefill,
            LinearWeightRef::Bf16(super::contracts::view(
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
                    .launch(super::ops::flat(count as usize))?;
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
    use super::contracts::{dense_layout, spans_disjoint};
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

pub(super) const fn skinny_stage_bytes(rows: usize) -> u32 {
    if cfg!(feature = "rocm") {
        0
    } else if rows <= 8 {
        27_648
    } else {
        36_864
    }
}

impl Bf16F32Plan {
    pub fn new(
        ctx: &Arc<CudaContext>,
        input: Tensor<bf16, 2>,
        weight: Tensor<bf16, 2>,
        output: Tensor<f32, 2>,
    ) -> Result<Self> {
        Self::bind(
            super::cubin::module(ctx, "gemm_skinny")?.load_function("gemm_skinny_bf16_f32")?,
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
        super::contracts::no_overlap(codes, &scale, "FP8 codes", "FP8 scales")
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
    NvFp4 {
        #[cfg(feature = "cuda")]
        codes: Tensor<u8, 2>,
        #[cfg(feature = "cuda")]
        scale: Tensor<u8, 2>,
        #[cfg(feature = "cuda")]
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
    super::contracts::no_overlap(codes, scale, "NVFP4 codes", "NVFP4 scales")?;
    super::contracts::no_overlap(codes, global_scale, "NVFP4 codes", "NVFP4 global scale")?;
    super::contracts::no_overlap(scale, global_scale, "NVFP4 scales", "NVFP4 global scale")?;
    Ok([n, k])
}

#[cfg(feature = "cuda")]
pub(crate) struct NvFp4Ops {
    hopper: Option<HopperNvFp4>,
    dequant: CudaFunction,
    small: Vec<CudaFunction>,
    ada_stripe: Option<CudaFunction>,
    mma_m64: CudaFunction,
    mma_m128: CudaFunction,
    check_f16_io: Option<CudaFunction>,
    plan: crate::linear_plan::NvFp4MMaxPlan,
    triple: Option<[CudaFunction; 2]>,
}

#[cfg(feature = "cuda")]
impl NvFp4Ops {
    pub fn new(device: &super::Device) -> Result<Self> {
        use cudarc::driver::sys::CUfunction_attribute as F;
        let ctx = &device.ctx;
        let rows = crate::linear_plan::MAX_SKINNY_ROWS;
        let plan = crate::linear_plan::NvFp4MMaxPlan::derive(&device.info)?;
        eprintln!("{}", serde_json::json!({"nvfp4_prefill_plan": &plan}));
        let module = super::cubin::module(ctx, "nvfp4_linear")?;
        let small = (1..=rows)
            .map(|row| {
                module.load_function(&if row == 1 {
                    "nvfp4_gemv_bf16".to_owned()
                } else {
                    format!("nvfp4_skinny_bf16_m{row}")
                })
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mma_m64 = module.load_function("nvfp4_mma_bf16_m64")?;
        let mma_m128 = module.load_function("nvfp4_mma_bf16_m128")?;
        let triple = Self::three_stage(ctx, [&mma_m64, &mma_m128])?;
        for (label, function) in [
            ("nvfp4_mma_bf16_m64", &mma_m64),
            ("nvfp4_mma_bf16_m128", &mma_m128),
        ] {
            ensure!(
                function.max_threads_per_block()? >= 256
                    && function.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)? == 0
                    && function.occupancy_max_active_blocks_per_multiprocessor(256, 0, None)? > 0,
                "{label} failed 256-thread zero-spill residency check"
            );
        }
        Ok(Self {
            hopper: HopperNvFp4::bind(ctx)?,
            dequant: module.load_function("nvfp4_dequant_bf16")?,
            check_f16_io: device
                .info
                .arch
                .fp16_stored_half()
                .then(|| module.load_function("nvfp4_check_f16_io"))
                .transpose()?,
            small,
            mma_m64,
            ada_stripe: Self::load_ada_stripe(ctx)?,
            mma_m128,
            plan,
            triple,
        })
    }

    fn load_ada_stripe(ctx: &Arc<CudaContext>) -> Result<Option<CudaFunction>> {
        use cudarc::driver::sys::CUfunction_attribute as F;
        if super::cubin::capability(ctx)? != 89 {
            return Ok(None);
        }
        let f =
            super::cubin::module(ctx, "nvfp4_linear")?.load_function("nvfp4_gemv_ada_stripe")?;
        ensure!(
            f.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)? == 0
                && f.occupancy_max_active_blocks_per_multiprocessor(128, 0, None)? > 0,
            "Ada NVFP4 GEMV has invalid residency"
        );
        Ok(Some(f))
    }

    fn small_kernel<'a>(
        stripe: Option<&'a CudaFunction>,
        parent: &'a CudaFunction,
        m: usize,
        n: u32,
        k: u32,
    ) -> &'a CudaFunction {
        if m == 1
            && n.is_multiple_of(4)
            && k.is_multiple_of(1024)
            && let Some(f) = stripe
        {
            return f;
        }
        parent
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
                    .launch(super::ops::grid(
                        inputs.max(outputs).div_ceil(256).min(65535) as usize,
                        256,
                    ))?;
            }
        }
        Ok(())
    }

    pub(super) fn require_rows(&self, rows: usize) -> Result<()> {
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
        parents: [&CudaFunction; 2],
    ) -> Result<Option<[CudaFunction; 2]>> {
        use cudarc::driver::sys::CUfunction_attribute as F;
        if super::cubin::capability(ctx)? != 80
            || super::optin_shared_bytes(ctx)? < 2 * Self::THREE_BYTES[1] as usize
        {
            return Ok(None);
        }
        let module = super::cubin::module(ctx, "nvfp4_linear")?;
        let bind = |index: usize, name: &str| -> Result<CudaFunction> {
            let f = module.load_function(name)?;
            let bytes = Self::THREE_BYTES[index];
            ensure!(
                f.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)? == 0,
                "{name} has local memory"
            );
            super::set_max_dynamic_shared_bytes(&f, bytes)?;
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
        super::contracts::no_overlap(&global_scale, &dst.0, "NVFP4 global scale", "output")?;
        let vectors = u64::from(n) * u64::from(k / 8);
        unsafe {
            stream
                .launch_builder(&self.dequant)
                .arg(&codes.ptr)
                .arg(&scale.ptr)
                .arg(&global_scale.ptr)
                .arg(&dst.0.ptr)
                .arg(&(n as i32))
                .arg(&(k as i32))
                .launch(super::ops::grid(
                    vectors.div_ceil(256).min(65535) as usize,
                    256,
                ))?;
        }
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
        super::contracts::no_overlap(&global_scale, &y.0, "NVFP4 global scale", "output")?;
        let m = x.shape[0] as usize;
        if m <= crate::linear_plan::MAX_SKINNY_ROWS {
            self.require_rows(m)?;
            unsafe {
                stream
                    .launch_builder(Self::small_kernel(
                        self.ada_stripe.as_ref(),
                        &self.small[m - 1],
                        m,
                        n,
                        k,
                    ))
                    .arg(&codes.ptr)
                    .arg(&scale.ptr)
                    .arg(&global_scale.ptr)
                    .arg(&x.ptr)
                    .arg(&y.0.ptr)
                    .arg(&(n as i32))
                    .arg(&(k as i32))
                    .launch(super::ops::grid(n.div_ceil(4) as usize, 128))?;
            }
            return Ok(());
        }
        ensure!(m <= i32::MAX as usize, "NVFP4 MMA M={m} exceeds i32::MAX");
        if let Some(hopper) = &self.hopper
            && m <= self.direct_max_rows()
            && m.is_multiple_of(64)
            && n.is_multiple_of(128)
            && k.is_multiple_of(64)
        {
            return hopper.run(stream, codes, scale, global_scale, x, y);
        }
        let (kernel, bm) = if m <= 64 {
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
        self.check_f16_io(stream, x, y.0)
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
#[repr(C, align(128))]
#[derive(Clone, Copy)]
struct Fp8TensorMapArg(cudarc::driver::sys::CUtensorMap);

#[cfg(feature = "cuda")]
unsafe impl crate::backend::gpu::DeviceRepr for Fp8TensorMapArg {}

#[cfg(feature = "cuda")]
fn sm90_fp8_wgmma_eligible(
    sm: u32,
    optin_shared_bytes: usize,
    m: u32,
    k: u32,
    weight_ptr: u64,
    codes_ptr: u64,
) -> bool {
    sm == 90
        && optin_shared_bytes >= SM90_FP8_SMEM_BYTES as usize
        && m > 8
        && k.is_multiple_of(16)
        && weight_ptr.is_multiple_of(16)
        && codes_ptr.is_multiple_of(16)
}

#[cfg(feature = "cuda")]
fn sm90_fp8_tma_geometry(
    base: u64,
    cols: usize,
    rows: usize,
) -> Result<([u64; 2], [u64; 1], [u32; 2])> {
    ensure!(
        base != 0 && base.is_multiple_of(16),
        "sm90 FP8 TMA base 0x{base:x} is not 16-byte aligned"
    );
    ensure!(
        cols > 0
            && cols <= u32::MAX as usize
            && cols.is_multiple_of(16)
            && (cols as u64) < (1u64 << 40),
        "sm90 FP8 TMA cols {cols} violates 16B alignment or bounds"
    );
    ensure!(
        rows > 0 && rows <= u32::MAX as usize,
        "sm90 FP8 TMA rows {rows} out of range"
    );
    Ok(([cols as u64, rows as u64], [cols as u64], [128, 128]))
}

#[cfg(feature = "cuda")]
fn encode_fp8_tma_2d(base: u64, cols: usize, rows: usize) -> Result<Fp8TensorMapArg> {
    let (dims, strides, tile) = sm90_fp8_tma_geometry(base, cols, rows)?;
    encode_tma_2d(
        base,
        cudarc::driver::sys::CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT8,
        dims,
        strides,
        tile,
        cudarc::driver::sys::CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
    )
}

#[cfg(feature = "cuda")]
fn encode_tma_2d(
    base: u64,
    element: cudarc::driver::sys::CUtensorMapDataType,
    global_dim: [u64; 2],
    global_strides: [u64; 1],
    box_dim: [u32; 2],
    swizzle: cudarc::driver::sys::CUtensorMapSwizzle,
) -> Result<Fp8TensorMapArg> {
    use cudarc::driver::sys::{
        CUresult, CUtensorMap, CUtensorMapFloatOOBfill, CUtensorMapInterleave,
        CUtensorMapL2promotion, cuTensorMapEncodeTiled,
    };
    let element_strides = [1u32, 1];
    let mut map = CUtensorMap { opaque: [0; 16] };
    let status = unsafe {
        cuTensorMapEncodeTiled(
            &mut map,
            element,
            2,
            base as *mut std::ffi::c_void,
            global_dim.as_ptr(),
            global_strides.as_ptr(),
            box_dim.as_ptr(),
            element_strides.as_ptr(),
            CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
            swizzle,
            CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
        )
    };
    ensure!(
        status == CUresult::CUDA_SUCCESS,
        "cuTensorMapEncodeTiled failed: {status:?}"
    );
    Ok(Fp8TensorMapArg(map))
}

#[cfg(feature = "cuda")]
type HopperMaps = std::collections::BTreeMap<(u64, bool), ([u32; 2], Fp8TensorMapArg)>;

#[cfg(feature = "cuda")]
struct HopperNvFp4 {
    kernel: CudaFunction,
    maps: std::cell::RefCell<HopperMaps>,
}

#[cfg(feature = "cuda")]
impl HopperNvFp4 {
    const SHARED: u32 = 58_384;

    fn bind(ctx: &Arc<CudaContext>) -> Result<Option<Self>> {
        use cudarc::driver::sys::CUfunction_attribute as F;
        if super::cubin::capability(ctx)? != 90 {
            return Ok(None);
        }
        let kernel = super::cubin::module(ctx, "nvfp4_sm90")?.load_function("nvfp4_sm90_bf16")?;
        let shared =
            usize::try_from(kernel.get_attribute(F::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?)?
                + Self::SHARED as usize;
        ensure!(
            shared <= super::optin_shared_bytes(ctx)?
                && kernel.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)? == 0,
            "Hopper NVFP4 shared/local resource limit"
        );
        super::set_max_dynamic_shared_bytes(&kernel, Self::SHARED)?;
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

    fn map(&self, ptr: u64, cols: u32, rows: u32, packed: bool) -> Result<Fp8TensorMapArg> {
        use cudarc::driver::sys::{CUtensorMapDataType as D, CUtensorMapSwizzle as S};
        let (dtype, bytes, tile, swizzle) = if packed {
            (
                D::CU_TENSOR_MAP_DATA_TYPE_UINT8,
                u64::from(cols),
                [32, 128],
                S::CU_TENSOR_MAP_SWIZZLE_NONE,
            )
        } else {
            (
                D::CU_TENSOR_MAP_DATA_TYPE_UINT16,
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
        let map = encode_tma_2d(
            ptr,
            dtype,
            [cols.into(), rows.into()],
            [bytes],
            tile,
            swizzle,
        )?;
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
fn load_sm90_fp8_block(ctx: &Arc<CudaContext>) -> Result<Option<[CudaFunction; 2]>> {
    use cudarc::driver::sys::CUfunction_attribute as F;
    let sm = super::cubin::capability(ctx)?;
    let optin = super::optin_shared_bytes(ctx)?;
    if sm != 90 || optin < SM90_FP8_SMEM_BYTES as usize {
        return Ok(None);
    }
    let module = super::cubin::module(ctx, "fp8_sm90")?;
    let mut fns = Vec::with_capacity(2);
    for name in SM90_FP8_SYMBOLS {
        let function = module
            .load_function(name)
            .with_context(|| format!("load {name}"))?;
        let regs = function.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?;
        let local = function.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
        let static_smem = function.get_attribute(F::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?;
        ensure!(
            local == 0 && (1..=255).contains(&regs),
            "{name} resource limit: regs={regs} local={local}"
        );
        ensure!(
            usize::try_from(SM90_FP8_SMEM_BYTES as i32 + static_smem)? <= optin,
            "{name} shared memory exceeds opt-in limit {optin}"
        );
        super::set_max_dynamic_shared_bytes(&function, SM90_FP8_SMEM_BYTES)?;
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
    /// The fused per-channel MMA kernels and the plan that bounds their rows: from sm_80 on for
    /// published BF16 (`!stored_half`), on sm_75 for stored F16 (`stored_half`) alone.
    #[cfg(feature = "cuda")]
    channel_mma: Option<Fp8ChannelMma>,
    #[cfg(feature = "cuda")]
    sm90_block: Option<[CudaFunction; 2]>,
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
    plan: crate::linear_plan::Fp8ChannelMMaxPlan,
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
) -> Result<Option<Fp8ChannelMma>> {
    use cudarc::driver::sys::{CUdevice_attribute as A, CUfunction_attribute as F};
    let sm = super::cubin::capability(ctx)?;
    if sm < 75 || (sm < 80) != stored_half {
        return Ok(None);
    }
    let sms = usize::try_from(ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?)
        .context("invalid CUDA SM count")?;
    let clock_khz = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_CLOCK_RATE)?;
    let memory_clock_khz = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE)?;
    let memory_bus_bits = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH)?;
    ensure!(
        memory_clock_khz > 0 && memory_bus_bits > 0,
        "invalid CUDA memory clock={memory_clock_khz} kHz bus={memory_bus_bits} bits"
    );
    let memory_bytes_per_second =
        2.0 * (f64::from(memory_clock_khz) * 1000.0) * (f64::from(memory_bus_bits) / 8.0);
    let plan = crate::linear_plan::Fp8ChannelMMaxPlan::derive(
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
        let function = module.load_function(name)?;
        if shared_bytes > 0 {
            let optin = super::optin_shared_bytes(ctx)?;
            ensure!(
                optin >= shared_bytes as usize,
                "{name} needs {shared_bytes} bytes of shared memory a block and the device allows {optin}"
            );
            super::set_max_dynamic_shared_bytes(&function, shared_bytes)?;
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
    #[cfg(feature = "cuda")]
    sm90_tmaps: Option<[Fp8TensorMapArg; 2]>,
}

impl Fp8BlockPlan {
    pub(crate) fn run(&self, stream: &Arc<CudaStream>) -> Result<()> {
        #[cfg(feature = "cuda")]
        if let Some([tmap_x, tmap_w]) = &self.sm90_tmaps {
            unsafe {
                stream
                    .launch_builder(&self.kernel)
                    .arg(tmap_x)
                    .arg(tmap_w)
                    .arg(&self.pointers[1])
                    .arg(&self.pointers[3])
                    .arg(&self.pointers[4])
                    .arg(&self.shape[0])
                    .arg(&self.shape[1])
                    .arg(&self.shape[2])
                    .launch(self.grid)?;
            }
            return Ok(());
        }
        unsafe {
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
        }
        Ok(())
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
        use crate::fp8::Fp8BlockScale;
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
        #[cfg(feature = "cuda")]
        if let Some(sm120_kernels) = &self.sm120_block
            && !WARP_MMA
            && (!prefill || m >= SM120_FP8_BM / 2)
            && sm120_fp8_eligible(m, k, weight.ptr, codes.ptr)
        {
            let blocks = sm120_fp8_grid_blocks(m, n);
            ensure!(blocks <= i32::MAX as u64, "native FP8 grid extent overflow");
            return Ok(Fp8BlockPlan {
                kernel: sm120_kernels[family].clone(),
                grid: super::ops::grid(blocks as usize, SM120_FP8_THREADS),
                pointers: [
                    weight.ptr,
                    weight_scale.ptr(),
                    codes.ptr,
                    scale.ptr(),
                    output.0.ptr,
                ],
                shape: [m as i32, n as i32, k as i32],
                sm90_tmaps: None,
            });
        }
        let tiled = prefill || m > 8;
        #[cfg(feature = "cuda")]
        if let Some(sm90) = self.sm90_block.as_ref()
            && !WARP_MMA
            && (!prefill || m >= 64)
            && sm90_fp8_wgmma_eligible(
                90,
                SM90_FP8_SMEM_BYTES as usize,
                m,
                k,
                weight.ptr,
                codes.ptr,
            )
        {
            let tmap_x = encode_fp8_tma_2d(codes.ptr, k as usize, m as usize)?;
            let tmap_w = encode_fp8_tma_2d(weight.ptr, k as usize, n as usize)?;
            return Ok(Fp8BlockPlan {
                kernel: sm90[family].clone(),
                grid: crate::backend::gpu::LaunchConfig {
                    grid_dim: (n.div_ceil(128), m.div_ceil(128), 1),
                    block_dim: (384, 1, 1),
                    shared_mem_bytes: SM90_FP8_SMEM_BYTES,
                },
                pointers: [
                    weight.ptr,
                    weight_scale.ptr(),
                    codes.ptr,
                    scale.ptr(),
                    output.0.ptr,
                ],
                shape: [m as i32, n as i32, k as i32],
                sm90_tmaps: Some([tmap_x, tmap_w]),
            });
        }
        let blocks = if tiled {
            u64::from(m.div_ceil(16)) * u64::from(n.div_ceil(32))
        } else {
            u64::from(m) * u64::from(n.div_ceil(8))
        };
        ensure!(blocks <= i32::MAX as u64, "native FP8 grid extent overflow");
        let kernel = &self.native_block[family][usize::from(tiled)];
        #[cfg(feature = "cuda")]
        let kernel = if prefill {
            self.shared_prefill_half.as_ref().unwrap_or(kernel)
        } else {
            kernel
        };
        Ok(Fp8BlockPlan {
            kernel: kernel.clone(),
            grid: super::ops::grid(blocks as usize, if tiled { 128 } else { 256 }),
            pointers: [
                weight.ptr,
                weight_scale.ptr(),
                codes.ptr,
                scale.ptr(),
                output.0.ptr,
            ],
            shape: [m as i32, n as i32, k as i32],
            #[cfg(feature = "cuda")]
            sm90_tmaps: None,
        })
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
        plan.grid = super::ops::grid(blocks as usize, 256);
        #[cfg(feature = "cuda")]
        {
            plan.sm90_tmaps = None;
        }
        Ok(plan)
    }
    /// The rows a per-channel weight serves on its codes: the rows of its skinny table, and up to the
    /// fused kernel's plan where that kernel is loaded.
    #[cfg(feature = "cuda")]
    pub(super) fn channel_direct_rows(&self) -> usize {
        self.channel_mma
            .as_ref()
            .map_or(self.small[1].len(), |mma| mma.plan.direct_rows())
    }
    #[cfg(feature = "cuda")]
    pub(super) fn require_rows(&self, rows: usize) -> Result<()> {
        ensure!(
            rows > 0 && self.small.iter().all(|table| table.len() >= rows),
            "direct FP8 rows={rows} exceeds bound tables={:?}",
            self.small.each_ref().map(Vec::len)
        );
        Ok(())
    }
    #[cfg(feature = "cuda")]
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        Self::for_rows(ctx, crate::mtp::MAX_VERIFY_ROWS)
    }
    #[cfg(feature = "cuda")]
    pub(super) fn for_rows(ctx: &Arc<CudaContext>, rows: usize) -> Result<Self> {
        Self::in_half(ctx, rows, super::cubin::capability(ctx)? < 80)
    }
    /// `stored_half` selects the per-channel kernels of the device's stored half: F16 below sm80,
    /// where they read their activations and write their outputs as F16. The fused MMA kernel comes
    /// with them for the device's matching half: from sm80 on in published BF16 (`!stored_half`), on
    /// sm75 in stored F16 (`stored_half`) alone.
    #[cfg(feature = "cuda")]
    fn in_half(ctx: &Arc<CudaContext>, rows: usize, stored_half: bool) -> Result<Self> {
        let mut ops = Self::published(ctx, rows)?;
        ops.channel_mma = load_fp8_channel_mma(ctx, &ops.module, stored_half)?;
        if stored_half {
            ops.stored_half = true;
            let module = Arc::clone(&ops.module);
            ops.fake_quant = module.load_function("e4m3_fake_quant_f16")?;
            ops.dequant[1] = module.load_function("fp8_dequant_f16_per_channel")?;
            ops.split = module.load_function("fp8_gemv_f16_per_channel_split4")?;
            ops.small[1] = (1..=rows)
                .map(|row| {
                    module.load_function(&if row == 1 {
                        "fp8_gemv_f16_per_channel".to_owned()
                    } else {
                        format!("fp8_skinny_f16_m{row}_per_channel")
                    })
                })
                .collect::<std::result::Result<Vec<_>, _>>()?;
        }
        Ok(ops)
    }
    #[cfg(feature = "cuda")]
    fn published(ctx: &Arc<CudaContext>, rows: usize) -> Result<Self> {
        ensure!(
            (1..=crate::linear_plan::MAX_SKINNY_ROWS).contains(&rows),
            "FP8 skinny row bound={rows} exceeds {}",
            crate::linear_plan::MAX_SKINNY_ROWS
        );
        let module = super::cubin::module(ctx, "fp8_linear")?;
        use cudarc::driver::sys::CUdevice_attribute as A;
        let setup = ctx.default_stream();
        let sms = usize::try_from(ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?)
            .context("invalid CUDA SM count")?;
        let parts = (
            setup.alloc_zeros::<f32>(32 * sms)?,
            setup.alloc_zeros::<u32>(8 * sms)?,
        );
        setup.synchronize()?;
        let load = |suffix: &str| {
            (1..=rows)
                .map(|row| {
                    module.load_function(&if row == 1 {
                        format!("fp8_gemv_bf16{suffix}")
                    } else {
                        format!("fp8_skinny_bf16_m{row}{suffix}")
                    })
                })
                .collect::<std::result::Result<Vec<_>, _>>()
        };
        let sm90_block = load_sm90_fp8_block(ctx)?;
        let sm120_block = if super::cubin::capability(ctx)? == 120 {
            let sm120 = super::cubin::module(ctx, "fp8_sm120")?;
            Some([
                sm120.load_function("fp8_sm120_block_f32_128_mma")?,
                sm120.load_function("fp8_sm120_block_e8m0_32_mxfp8")?,
            ])
        } else {
            None
        };
        Ok(Self {
            fake_quant: module.load_function("e4m3_fake_quant_bf16")?,
            quant_block_f32: module.load_function(if super::cubin::capability(ctx)? < 80 {
                "fp8_quant_f32_128_fp16"
            } else {
                "fp8_quant_f32_128"
            })?,
            dequant: [
                module.load_function("fp8_dequant_bf16")?,
                module.load_function("fp8_dequant_bf16_per_channel")?,
            ],
            small: [load("")?, load("_per_channel")?],
            channel_mma: None,
            sm90_block,
            sm120_block,
            shared_prefill_half: if super::cubin::capability(ctx)? == 75 {
                Some(module.load_function("fp8_block_e8m0_32_prefill_fp16")?)
            } else {
                None
            },
            accurate_block: module.load_function("fp8_block_e8m0_32_exact")?,
            native_block: [
                [
                    module.load_function("fp8_block_f32_128_decode")?,
                    module.load_function("fp8_block_f32_128_mma")?,
                ],
                [
                    module.load_function("fp8_block_e8m0_32_decode")?,
                    module.load_function("fp8_block_e8m0_32_mma")?,
                ],
            ],
            split: module.load_function("fp8_gemv_bf16_per_channel_split4")?,
            parts,
            sms,
            #[cfg(all(test, feature = "cuda"))]
            split_forced: false,
            module,
            stored_half: false,
        })
    }
    #[cfg(feature = "rocm")]
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        ctx.require_wmma()?;
        let module = super::cubin::module(ctx, "fp8_linear")?;
        let channel = [
            module.load_function("fp8_channel_bf16_simt")?,
            module.load_function("fp8_channel_bf16_wmma")?,
        ];
        let block = [
            module.load_function("fp8_block_bf16_simt")?,
            module.load_function("fp8_block_bf16_wmma")?,
        ];
        for function in channel.iter().chain(&block) {
            ensure!(
                function.max_threads_per_block()? >= 128
                    && function.occupancy_max_active_blocks_per_multiprocessor(128, 0, None)? > 0,
                "HIP native FP8 requires a resident 128-thread block"
            );
        }
        Ok(Self {
            quant_block_f32: module.load_function("fp8_quant_f32_128")?,
            channel,
            block,
            context: ctx.clone(),
            fake_quant: module.load_function("e4m3_fake_quant_bf16")?,
            accurate_block: module.load_function("fp8_block_e8m0_32_exact")?,
            native_block: [
                [
                    module.load_function("fp8_block_f32_128_decode")?,
                    module.load_function("fp8_block_f32_128_mma")?,
                ],
                [
                    module.load_function("fp8_block_e8m0_32_decode")?,
                    module.load_function("fp8_block_e8m0_32_mma")?,
                ],
            ],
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
        let grid = if tiled {
            (output.div_ceil(64), rows.div_ceil(16))
        } else {
            (output.div_ceil(4), rows)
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
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            },
        })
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
        unsafe {
            stream
                .launch_builder(&self.fake_quant)
                .arg(&x.0.ptr)
                .arg(&(x.0.shape[0] as i32))
                .arg(&(x.0.shape[1] as i32))
                .arg(&meta)
                .arg(&row_base)
                .arg(&row_capacity)
                .launch(super::ops::grid(row_capacity as usize, 256))?;
        }
        Ok(())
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
        let vectorized = !(self.stored_half && matches!(layout, Fp8ScaleLayout::PerChannel));
        let blocks = fp8_dequant_grid_blocks(codes.shape[0], codes.shape[1], vectorized);
        unsafe {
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
                .launch(super::ops::grid(blocks, 256))?;
        }
        Ok(())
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
            unsafe {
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
            }
            return Ok(());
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
                unsafe {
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
                }
            } else {
                unsafe {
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
                }
            }
            return Ok(());
        }
        let kernel = &match layout {
            Fp8ScaleLayout::Block(_) => &self.small[0],
            Fp8ScaleLayout::PerChannel => &self.small[1],
        }[x.shape[0] as usize - 1];
        if let Fp8ScaleLayout::PerChannel = layout {
            // The per-channel skinny kernel sums as the GEMV does, split included.
            let splits = self.gemv_split(n, k) as i32;
            unsafe {
                stream
                    .launch_builder(kernel)
                    .arg(&codes.ptr)
                    .arg(&scale.ptr)
                    .arg(&x.ptr)
                    .arg(&y.0.ptr)
                    .arg(&(codes.shape[0] as i32))
                    .arg(&(codes.shape[1] as i32))
                    .arg(&splits)
                    .launch(super::ops::grid(codes.shape[0].div_ceil(4) as usize, 128))?;
            }
            return Ok(());
        }
        unsafe {
            stream
                .launch_builder(kernel)
                .arg(&codes.ptr)
                .arg(&scale.ptr)
                .arg(&x.ptr)
                .arg(&y.0.ptr)
                .arg(&(codes.shape[0] as i32))
                .arg(&(codes.shape[1] as i32))
                .launch(super::ops::grid(codes.shape[0].div_ceil(4) as usize, 128))?;
        }
        Ok(())
    }
    /// The split of a per-channel row at this shape: the GEMV's four-way split where the row count
    /// leaves the device idle, else one; the per-channel skinny kernel takes the same one.
    #[cfg(feature = "cuda")]
    fn gemv_split(&self, n: usize, k: usize) -> usize {
        if crate::fp8::gemv_splits(n, k, self.sms) == 4 || self.split_forced() {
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
    super::contracts::no_overlap(a, b, "linear input", "linear output")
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
impl WeightCatalog {
    fn fp8_scale_ref(&self, name: &str, stream: &Arc<CudaStream>) -> Result<Fp8ScaleRef> {
        use super::weights::StoredTensor;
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
        let (ptr, bytes) = match self.tensors.get(name).context("FP8 scale not uploaded")? {
            #[cfg(feature = "cuda")]
            StoredTensor::Slot { .. } => anyhow::bail!("FP8 scale cannot use a dense BF16 slot"),
            StoredTensor::Bf16Pair { .. } => {
                anyhow::bail!("FP8 scale cannot use a paired BF16 projection slice")
            }
            StoredTensor::Bf16(buffer) => {
                ensure!(
                    entry.dtype == Dtype::BF16,
                    "FP8 scale native storage mismatch: {name}"
                );
                (
                    buffer.device_ptr(stream).0,
                    buffer.len().checked_mul(2).context("scale byte overflow")?,
                )
            }
            StoredTensor::Bytes(buffer) => {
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
        match self
            .tensors
            .get(name)
            .context("linear tensor not uploaded")?
        {
            #[cfg(feature = "cuda")]
            super::weights::StoredTensor::Slot { pointer, bytes } => {
                ensure!(
                    *bytes == entry.bytes,
                    "dense slot extent {bytes} differs from {name}'s {} bytes",
                    entry.bytes
                );
                match entry.dtype {
                    safetensors::Dtype::BF16 => Ok(LinearWeightRef::Bf16(unsafe {
                        Tensor::new(*pointer, shape, stride, *bytes as u64)?
                    })),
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
                        let codes = unsafe { Tensor::new(*pointer, shape, stride, *bytes as u64)? };
                        scale.validate(&codes, layout)?;
                        Ok(LinearWeightRef::Fp8 {
                            layout,
                            codes,
                            scale,
                        })
                    }
                    other => {
                        anyhow::bail!("dense slot holds unsupported {other:?} matrix {name}")
                    }
                }
            }
            super::weights::StoredTensor::Bf16(w) => {
                let (p, _r) = w.device_ptr(stream);
                Ok(LinearWeightRef::Bf16(unsafe {
                    Tensor::new(p, shape, stride, entry.bytes as u64)?
                }))
            }
            super::weights::StoredTensor::Bf16Pair {
                buffer,
                offset,
                len,
            } => {
                ensure!(
                    entry.dtype == safetensors::Dtype::BF16 && *len * 2 == entry.bytes,
                    "BF16 paired slice extent mismatch: {name}"
                );
                Ok(LinearWeightRef::Bf16(super::contracts::view(
                    buffer, stream, *offset, shape, stride,
                )?))
            }
            super::weights::StoredTensor::Bytes(w) => match entry.dtype {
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
                    let super::weights::StoredTensor::Bytes(sw) = self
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
                    let super::weights::StoredTensor::Bytes(gs) =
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
                    let super::weights::StoredTensor::Bytes(in_s) =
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
                    ensure!(
                        cfg!(feature = "cuda"),
                        "NVFP4 native linear weights require CUDA: {name}"
                    );
                    Ok(LinearWeightRef::NvFp4 {
                        #[cfg(feature = "cuda")]
                        codes,
                        #[cfg(feature = "cuda")]
                        scale,
                        #[cfg(feature = "cuda")]
                        global_scale,
                    })
                }
                other => anyhow::bail!("unsupported native linear weight dtype {other:?}: {name}"),
            },
        }
    }
}
#[cfg(feature = "cuda")]
impl crate::linear_plan::LayerDequantPlan {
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
    codes_view: crate::backend::cuda::contracts::Tensor<u8, 2>,
    scales_view: crate::backend::cuda::contracts::Tensor<f32, 2>,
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
        let codes_view =
            super::contracts::view(&buffers.codes, stream, 0, [rows, k], [u64::from(k), 1])?;
        let scales_view = super::contracts::view(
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
                .launch(super::ops::grid(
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
        let Some(moe) = spec.moe.filter(|_| {
            linear
                .projections
                .contains_key(crate::checkpoint::GLM_MLP_GATE)
        }) else {
            return Ok(Self::Dense);
        };
        let h = spec.hidden;
        let i = moe.shared_intermediate;
        let router = linear.take_bf16(crate::checkpoint::GLM_MLP_GATE, [moe.experts, h])?;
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
                    take(crate::checkpoint::GLM_MLP_SHARED_GATE)?,
                    take(crate::checkpoint::GLM_MLP_SHARED_UP)?,
                    take(crate::checkpoint::GLM_MLP_SHARED_DOWN)?,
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

impl LayerLinearPlan {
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
        plan: &crate::linear_plan::LayerDequantPlan,
        catalog: &WeightCatalog,
        arena: Option<&Scratch>,
        stream: &Arc<CudaStream>,
    ) -> Result<Self> {
        #[cfg(feature = "cuda")]
        let needs_arena = plan.bytes > 0
            && (!matches!(
                catalog.linear_format,
                crate::model_spec::LinearFormat::NvFp4
                    | crate::model_spec::LinearFormat::Fp8E4m3Channel
            ) || arena.is_some());
        #[cfg(feature = "cuda")]
        if needs_arena {
            arena
                .context("FP8 layer has no materialization arena")?
                .validate(plan.bytes)?;
        }
        #[cfg(feature = "rocm")]
        ensure!(
            arena.is_none(),
            "HIP native FP8 layers do not use a dequantization arena"
        );
        let prefix = &plan.prefix;
        let mut projections = std::collections::BTreeMap::new();
        #[cfg(feature = "cuda")]
        let mut materialize = Vec::new();
        for (name, entry) in &catalog.manifest.entries {
            if !entry.is_linear_projection() || !name.starts_with(prefix) {
                continue;
            }
            let resident = catalog.linear_ref(name, stream)?;
            #[cfg(feature = "cuda")]
            let prefill = match &resident {
                LinearWeightRef::Bf16(w) => Some(*w),
                LinearWeightRef::Fp8 {
                    scale: Fp8ScaleRef::F32(_),
                    ..
                } => None,
                LinearWeightRef::NvFp4 { .. }
                | LinearWeightRef::Fp8 {
                    layout: Fp8ScaleLayout::PerChannel,
                    ..
                } if arena.is_none() => None,
                LinearWeightRef::Fp8 { .. } | LinearWeightRef::NvFp4 { .. } => {
                    let LinearWeightRef::Bf16(w) = plan.weight(
                        name,
                        arena.context("quantized layer has no materialization arena")?,
                    )?
                    else {
                        unreachable!()
                    };
                    materialize.push((resident, TensorMut(w)));
                    Some(w)
                }
            };
            let role = &name[prefix.len()..];
            let invariant_rows = if matches!(
                role,
                "linear_attn.in_proj_a.weight" | "linear_attn.in_proj_b.weight"
            ) {
                ensure!(
                    matches!(resident, LinearWeightRef::Bf16(_)),
                    "GDN gate projection requires BF16: {role}"
                );
                crate::linear_plan::MAX_SKINNY_ROWS
            } else {
                0
            };
            projections.insert(
                role.to_owned(),
                BoundProjection {
                    resident,
                    #[cfg(feature = "cuda")]
                    prefill,
                    native: Default::default(),
                    #[cfg(feature = "rocm")]
                    calls: std::cell::RefCell::new(std::collections::BTreeMap::new()),
                    invariant_rows,
                },
            );
        }
        #[cfg(feature = "cuda")]
        ensure!(
            if needs_arena {
                materialize.len() == plan.slots.len()
            } else {
                materialize.is_empty()
            },
            "layer linear plan does not cover materialization slots"
        );
        Ok(Self {
            projections,
            #[cfg(feature = "cuda")]
            materialize,
        })
    }
    pub(crate) fn fuse_pair(
        &mut self,
        plan: &crate::linear_plan::LayerDequantPlan,
        manifest: &crate::checkpoint::TensorManifest,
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
        self.projections.insert(
            fused.to_owned(),
            BoundProjection {
                resident: LinearWeightRef::Bf16(weight),
                #[cfg(feature = "cuda")]
                prefill: Some(weight),
                native: Default::default(),
                #[cfg(feature = "rocm")]
                calls: std::cell::RefCell::new(std::collections::BTreeMap::new()),
                invariant_rows: 0,
            },
        );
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
            #[cfg(feature = "cuda")]
            let Some(weight) = p.prefill else {
                ensure!(
                    p.native.borrow().is_some()
                        || !matches!(
                            p.resident,
                            LinearWeightRef::Fp8 {
                                scale: Fp8ScaleRef::F32(_),
                                ..
                            }
                        ),
                    "F32-scale FP8 weights need their native projection before the linear plans"
                );
                continue;
            };
            #[cfg(feature = "rocm")]
            let LinearWeightRef::Bf16(weight) = p.resident else {
                continue;
            };
            if p.invariant_rows > 0 {
                blas.prepare_skinny(crate::backend::setup::LinearShape {
                    rows: (rows as usize).min(p.invariant_rows),
                    output: weight.shape[0] as usize,
                    input: weight.shape[1] as usize,
                })?;
            }
            #[cfg(feature = "cuda")]
            let direct_bound = direct_plan_bound(
                p.resident,
                p.invariant_rows,
                *direct_rows(p.resident, blas)?.end(),
                *blas.direct_quant_rows().end(),
            );
            #[cfg(feature = "rocm")]
            let direct_bound = direct_plan_bound(
                p.resident,
                p.invariant_rows,
                0,
                crate::linear_plan::MAX_SKINNY_ROWS,
            );
            if rows as usize > direct_bound {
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
    pub fn run(
        &self,
        blas: &super::blas::Blas,
        role: &str,
        phase: crate::op_contract::ExecutionPhase,
        x: Tensor<bf16, 2>,
        y: &mut TensorMut<bf16, 2>,
    ) -> Result<()> {
        let p = self
            .projections
            .get(role)
            .with_context(|| format!("layer projection not bound: {role}"))?;
        #[cfg(feature = "cuda")]
        if let Some(native) = p.native.borrow().as_ref() {
            return native.run(blas.fp8_ops()?, blas.stream(), x, y);
        }
        #[cfg(feature = "cuda")]
        ensure!(
            !matches!(
                p.resident,
                LinearWeightRef::Fp8 {
                    scale: Fp8ScaleRef::F32(_),
                    ..
                }
            ),
            "native projection setup missing"
        );
        #[cfg(feature = "rocm")]
        if let Some(native) = p.native.borrow().as_ref() {
            return native.run(blas.fp8_ops()?, blas.stream(), x, y);
        }
        #[cfg(feature = "rocm")]
        if let LinearWeightRef::Fp8 { codes, .. } = p.resident {
            validate_call(codes.shape, x, &y.0)?;
            ensure!(
                phase != crate::op_contract::ExecutionPhase::Decode || x.shape[0] == 1,
                "Decode requires M1"
            );
            let calls = p.calls.borrow();
            let call = calls
                .get(&(x.shape[0], x.ptr, y.0.ptr))
                .context("HIP native layer projection is outside the frozen setup closure")?;
            return call.run(blas.stream());
        }
        #[cfg(feature = "rocm")]
        let weight = p.resident;
        #[cfg(feature = "cuda")]
        let direct = direct_rows(p.resident, blas)?;
        #[cfg(feature = "cuda")]
        let weight = if phase == crate::op_contract::ExecutionPhase::Prefill
            && !direct.contains(&(x.shape[0] as usize))
        {
            LinearWeightRef::Bf16(p.prefill.context(
                "quantized projection has no materialization arena for rows >= direct bound",
            )?)
        } else {
            p.resident
        };
        blas.linear_typed_bound(phase, weight, x, y, p.invariant_rows)?;
        #[cfg(feature = "cuda")]
        if matches!(
            (p.resident, weight),
            (LinearWeightRef::NvFp4 { .. }, LinearWeightRef::Bf16(_))
        ) {
            blas.nvfp4_ops()?.check_f16_io(blas.stream(), x, y.0)?;
        }
        Ok(())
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

/// The last row count a projection runs on its own kernels before its Lt plans: an NVFP4 weight
/// up to `quant_rows`, an FP8 weight up to `fp8_rows` and at least `invariant_rows`.
#[cfg(any(feature = "cuda", feature = "rocm", test))]
fn direct_plan_bound(
    resident: LinearWeightRef,
    invariant_rows: usize,
    fp8_rows: usize,
    quant_rows: usize,
) -> usize {
    match resident {
        LinearWeightRef::NvFp4 { .. } => quant_rows,
        LinearWeightRef::Fp8 { .. } => fp8_rows.max(invariant_rows),
        LinearWeightRef::Bf16(_) => invariant_rows,
    }
}

#[cfg(test)]
#[test]
fn direct_plan_bound_leaves_the_rows_of_a_formats_own_kernels_unplanned() -> Result<()> {
    let bf16 = LinearWeightRef::Bf16(unsafe { Tensor::new(4096, [8, 16], [16, 1], 256)? });
    let fp8 = LinearWeightRef::Fp8 {
        codes: unsafe { Tensor::new(8192, [8, 16], [16, 1], 128)? },
        scale: Fp8ScaleRef::F32(unsafe { Tensor::new(16_384, [8, 1], [1, 1], 32)? }),
        layout: crate::fp8::Fp8ScaleLayout::Block(crate::fp8::Fp8BlockScale::new(
            [128, 128],
            safetensors::Dtype::F32,
        )?),
    };
    assert_eq!(direct_plan_bound(bf16, 0, 5, 384), 0);
    assert_eq!(direct_plan_bound(bf16, 16, 5, 384), 16);
    assert_eq!(
        direct_plan_bound(fp8, 0, 5, 384),
        5,
        "the FP8 rows below the direct bound"
    );
    assert_eq!(direct_plan_bound(fp8, 16, 16, 384), 16);
    Ok(())
}

#[cfg(test)]
#[test]
fn lower_wave_keeps_index_zero_on_a_tie() -> Result<()> {
    let partial = 189.0 / 128.0;
    assert_eq!(wave_multiplier(partial)?, 256.0 / 189.0);
    assert_eq!(wave_multiplier(1.0)?, 1.0);
    assert!(wave_multiplier(1.0)? < wave_multiplier(partial)?);
    assert_eq!(lower_wave_index(&[partial, 1.0])?, 1);
    assert_eq!(lower_wave_index(&[1.0, partial])?, 0);
    assert_eq!(lower_wave_index(&[partial, partial])?, 0);
    assert!(wave_multiplier(0.0).is_err());
    assert!(wave_multiplier(f64::NAN).is_err());
    Ok(())
}

#[cfg(all(test, feature = "rocm"))]
#[test]
fn hip_projection_closure_excludes_native_and_invariant_calls() -> Result<()> {
    use crate::backend::setup::LinearShape;
    let weights = [
        (
            LinearWeightRef::Bf16(unsafe {
                Tensor::new(0x1000, [512, 2048], [2048, 1], 512 * 2048 * 2)?
            }),
            0,
        ),
        (
            LinearWeightRef::Bf16(unsafe {
                Tensor::new(0x1000, [32, 2048], [2048, 1], 32 * 2048 * 2)?
            }),
            8,
        ),
        (
            LinearWeightRef::Fp8 {
                codes: unsafe { Tensor::new(0x1000, [512, 2048], [2048, 1], 512 * 2048)? },
                scale: Fp8ScaleRef::Bf16(unsafe {
                    Tensor::new(0x2000, [512, 1], [1, 1], 512 * 2)?
                }),
                layout: Fp8ScaleLayout::PerChannel,
            },
            0,
        ),
    ];
    let plan = LayerLinearPlan {
        projections: weights
            .into_iter()
            .enumerate()
            .map(|(i, (resident, invariant_rows))| {
                (
                    i.to_string(),
                    BoundProjection {
                        resident,
                        invariant_rows,
                        native: Default::default(),
                        calls: Default::default(),
                    },
                )
            })
            .collect(),
    };
    for rows in [1, 3, 8, 9, 17, 32] {
        let mut expected = vec![LinearShape {
            rows: rows as usize,
            output: 512,
            input: 2048,
        }];
        if rows > 8 {
            expected.push(LinearShape {
                rows: rows as usize,
                output: 32,
                input: 2048,
            });
        }
        assert_eq!(plan.library_shapes(rows).collect::<Vec<_>>(), expected);
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn q4_0_block_f32(block: &[u8], high_nibble_first: bool) -> [f32; 32] {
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
mod tests {
    use super::*;
    use crate::backend::cuda::Device;
    #[cfg(feature = "cuda")]
    use crate::backend::cuda::{blas::Blas, closure::Closure, ops::Ops, weights::StoredTensor};
    #[cfg(feature = "cuda")]
    use crate::checkpoint::{TensorEntry, TensorManifest, TensorScope};
    #[cfg(feature = "cuda")]
    use crate::op_contract::ExecutionPhase;
    #[cfg(feature = "cuda")]
    use std::{path::PathBuf, rc::Rc};

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU window required"]
    fn nvfp4_ada_shared_stripe_gpu() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let d = Device::new(0)?;
        let stream = &d.stream;
        let parent_kernel = super::super::cubin::module(&d.ctx, "nvfp4_linear")?
            .load_function("nvfp4_gemv_bf16")?;
        let stripe = NvFp4Ops::load_ada_stripe(&d.ctx)?.context("requires Ada")?;
        let pick = |n, k| NvFp4Ops::small_kernel(Some(&stripe), &parent_kernel, 1, n, k);
        for n in [3, 4, 5] {
            for k in [1008, 1024] {
                assert_eq!(std::ptr::eq(pick(n, k), &stripe), n == 4 && k == 1024);
            }
        }
        for (n, k) in [
            (17408, 5120),
            (5120, 6144),
            (5120, 17408),
            (10240, 5120),
            (6144, 5120),
            (1024, 5120),
            (12288, 5120),
            (248320, 5120),
        ] {
            let pattern: Vec<u8> = (0..251).map(|i| (i * 73) as u8).collect();
            let codes = stream.clone_htod(
                &pattern
                    .iter()
                    .copied()
                    .cycle()
                    .take(n * k / 2)
                    .collect::<Vec<_>>(),
            )?;
            let scales =
                stream.clone_htod(&(0x30u8..0x51).cycle().take(n * k / 16).collect::<Vec<_>>())?;
            let gain = stream.clone_htod(&[0.015625f32])?;
            let mut xs: Vec<_> = (0..k)
                .map(|i| bf16::from_f32(((i * 17 % 127) as f32 - 63.) / 64.))
                .collect();
            let run = |f: &CudaFunction, xs: &[bf16]| -> Result<Vec<bf16>> {
                let x = stream.clone_htod(xs)?;
                let mut y = stream.alloc_zeros::<bf16>(n)?;
                unsafe {
                    stream
                        .launch_builder(f)
                        .arg(&codes)
                        .arg(&scales)
                        .arg(&gain)
                        .arg(&x)
                        .arg(&mut y)
                        .arg(&(n as i32))
                        .arg(&(k as i32))
                        .launch(super::super::ops::grid(n / 4, 128))?;
                }
                Ok(stream.clone_dtoh(&y)?)
            };
            let parent = run(&parent_kernel, &xs)?;
            let got = run(pick(n as u32, k as u32), &xs)?;
            ensure!(
                got.iter()
                    .zip(&parent)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "Ada stripe mismatch at {n}x{k}"
            );
            xs.rotate_left(8);
            ensure!(
                run(&parent_kernel, &xs)? != parent,
                "stripe control at {n}x{k}"
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn sm90_fp8_wgmma_tma_eligibility_and_layout() -> Result<()> {
        assert_eq!(std::mem::size_of::<Fp8TensorMapArg>(), 128);
        assert!(std::mem::align_of::<Fp8TensorMapArg>() >= 64);
        assert!(sm90_fp8_wgmma_eligible(
            90, 232_448, 17, 4096, 0x1000, 0x2000
        ));
        assert!(sm90_fp8_wgmma_eligible(90, 131_200, 9, 32, 0x1000, 0x2000));
        assert!(!sm90_fp8_wgmma_eligible(
            89, 232_448, 17, 4096, 0x1000, 0x2000
        ));
        assert!(!sm90_fp8_wgmma_eligible(
            120, 232_448, 17, 4096, 0x1000, 0x2000
        ));
        assert!(!sm90_fp8_wgmma_eligible(
            90, 101_376, 17, 4096, 0x1000, 0x2000
        ));
        assert!(!sm90_fp8_wgmma_eligible(
            90, 232_448, 8, 4096, 0x1000, 0x2000
        ));
        assert!(!sm90_fp8_wgmma_eligible(
            90, 232_448, 17, 261, 0x1000, 0x2000
        ));
        assert!(!sm90_fp8_wgmma_eligible(
            90, 232_448, 17, 69, 0x1000, 0x2000
        ));
        assert!(!sm90_fp8_wgmma_eligible(
            90, 232_448, 17, 4096, 0x1008, 0x2000
        ));
        assert!(!sm90_fp8_wgmma_eligible(
            90, 232_448, 17, 4096, 0x1000, 0x2008
        ));

        assert_eq!(
            sm90_fp8_tma_geometry(0x1000, 4096, 1536)?,
            ([4096, 1536], [4096], [128, 128])
        );
        assert_eq!(
            sm90_fp8_tma_geometry(0x2000, 32, 64)?,
            ([32, 64], [32], [128, 128])
        );
        assert!(sm90_fp8_tma_geometry(0, 4096, 1536).is_err());
        assert!(sm90_fp8_tma_geometry(0x1008, 4096, 1536).is_err());
        assert!(sm90_fp8_tma_geometry(0x1000, 261, 259).is_err());
        assert!(sm90_fp8_tma_geometry(0x1000, 0, 64).is_err());
        assert!(sm90_fp8_tma_geometry(0x1000, 64, 0).is_err());

        if super::super::cubin::arches().contains(&90) {
            let bytes = super::super::cubin::bytes("fp8_sm90", 90)
                .context("fp8_sm90 sm_90 cubin missing")?;
            assert_eq!(&bytes[..4], b"\x7fELF");
        }
        if super::super::cubin::arches().contains(&89) {
            assert!(super::super::cubin::bytes("fp8_sm90", 89).is_none());
        }
        Ok(())
    }
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU window required"]
    fn nvfp4_hopper_identity_gpu() -> Result<()> {
        use crate::backend::cuda::contracts::view;
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let d = Device::new(0)?;
        let stream = &d.stream;
        let module = super::super::cubin::module(&d.ctx, "nvfp4_linear")?;
        let hopper = HopperNvFp4::bind(&d.ctx)?;
        for (m, n, k) in [
            (64usize, 128usize, 64usize),
            (64, 256, 128),
            (128, 128, 192),
            (64, 1024, 5120),
        ] {
            let scale: Vec<u8> = (0..n * k / 16)
                .map(|i| 0x31 + ((i * 13 + i / (k / 16)) % 28) as u8)
                .collect();
            let codes: Vec<u8> = (0..n * k / 2)
                .map(|i| (i * 73 + i / 17 + 31) as u8)
                .collect();
            let gain = 0.013183594f32;
            let select = |r: usize| (r % 64 + 64 * (r % k.div_ceil(64))) % k;
            let input: Vec<_> = (0..m * k)
                .map(|i| bf16::from_f32(if i % k == select(i / k) { 1. } else { 0. }))
                .collect();
            let w = stream.clone_htod(&codes)?;
            let s = stream.clone_htod(&scale)?;
            let g = stream.clone_htod(&[gain])?;
            let x = stream.clone_htod(&input)?;
            let mut y = stream.alloc_zeros::<bf16>(m * n)?;
            let parent = module.load_function(if m <= 64 {
                "nvfp4_mma_bf16_m64"
            } else {
                "nvfp4_mma_bf16_m128"
            })?;
            let bm = if m <= 64 { 64 } else { 128 };
            let config = crate::backend::gpu::LaunchConfig {
                grid_dim: ((n.div_ceil(128) * m.div_ceil(bm)) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                stream
                    .launch_builder(&parent)
                    .arg(&w)
                    .arg(&s)
                    .arg(&g)
                    .arg(&x)
                    .arg(&mut y)
                    .arg(&(m as i32))
                    .arg(&(n as i32))
                    .arg(&(k as i32))
                    .launch(config)?;
            }
            let baseline = stream.clone_dtoh(&y)?;
            if let Some(h) = &hopper {
                let (m, n, k) = (m as u32, n as u32, k as u32);
                let dest = stream.alloc_zeros::<bf16>(m as usize * n as usize)?;
                h.run(
                    stream,
                    view(&w, stream, 0, [n, k / 2], [u64::from(k / 2), 1])?,
                    view(&s, stream, 0, [n, k / 16], [u64::from(k / 16), 1])?,
                    view(&g, stream, 0, [1], [1])?,
                    view(&x, stream, 0, [m, k], [u64::from(k), 1])?,
                    &mut TensorMut(view(&dest, stream, 0, [m, n], [u64::from(n), 1])?),
                )?;
                y = dest;
            }
            let got = stream.clone_dtoh(&y)?;
            let mut control = 0;
            for r in 0..m {
                for o in 0..n {
                    let col = select(r);
                    let nib = (codes[(o * k + col) / 2] >> (4 * (col % 2))) & 15;
                    let group = o * (k / 16) + col / 16;
                    let expected = crate::fp8::nvfp4_effective_weight(nib, scale[group], gain);
                    let wrong = crate::fp8::nvfp4_effective_weight(
                        nib,
                        scale[o * (k / 16) + (col / 16 + 1) % (k / 16)],
                        gain,
                    );
                    control += usize::from(expected != wrong);
                    let actual = got[r * n + o];
                    ensure!(
                        actual == expected && actual.to_bits() == baseline[r * n + o].to_bits(),
                        "NVFP4 tile differs at ({r},{o}) K={k} group={group}"
                    );
                }
            }
            ensure!(control > 0, "group permutation control failed");
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a GPU window"]
    fn nvfp4_materialize_vector_words_gpu() -> Result<()> {
        use crate::backend::cuda::contracts::view;
        use cudarc::driver::{DriverError, sys::CUresult};
        use std::process::Command;
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let device = Device::new(0)?;
        let s = &device.stream;
        let half = device.info.arch.fp16_stored_half();
        let ops = NvFp4Ops::new(&device)?;
        let fault = std::env::var("FF_NVFP4_DEQUANT_FAULT").ok();
        let word = |value: f32| {
            if half {
                half::f16::from_f32(value).to_bits()
            } else {
                bf16::from_f32(value).to_bits()
            }
        };
        let decode = |code: u8, scale: u8, global: f32| {
            let mag = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(code & 7)];
            let value = if code > 8 { -mag } else { mag };
            word(value * (crate::fp8::decode_e4m3(scale) * global))
        };
        let guard = bf16::from_bits(0x7fb1);
        let mut control = 0;
        let mut seen = [[false; 16]; 256];
        for (n, k) in [
            (1usize, 16usize),
            (3, 48),
            (127, 16),
            (128, 16),
            (129, 16),
            (1, 5120),
            (3, 6144),
            (3, 17408),
        ] {
            let mut codes = vec![0u8; n * k / 2];
            let mut scales = vec![0u8; n * k / 16];
            let global = match fault.as_deref() {
                Some("global") => f32::INFINITY,
                Some("range") => 65_520.0,
                _ => -0.875,
            };
            for (g, (chunk, scale)) in codes
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip(&mut scales)
                .enumerate()
            {
                let code = (g * 73 + 5) as u8;
                *scale = if code & 127 == 127 { code - 1 } else { code };
                for (j, b) in chunk.iter_mut().enumerate() {
                    let lo = ((g * 7 + j * 2) & 15) as u8;
                    let hi = (lo + 1) & 15;
                    *b = lo | (hi << 4);
                    seen[usize::from(*scale)][usize::from(lo)] = true;
                    seen[usize::from(*scale)][usize::from(hi)] = true;
                }
            }
            if fault.as_deref() == Some("range") {
                scales[0] = 0x38;
                codes[0] = 0x22;
            }
            if fault.as_deref() == Some("scale") {
                scales[0] = 0x7f;
            }
            let w = s.clone_htod(&codes)?;
            let scales_dev = s.clone_htod(&scales)?;
            let scalar = s.clone_htod(&[global])?;
            let wv = view(&w, s, 0, [n as u32, (k / 2) as u32], [(k / 2) as u64, 1])?;
            let sv = view(
                &scales_dev,
                s,
                0,
                [n as u32, (k / 16) as u32],
                [(k / 16) as u64, 1],
            )?;
            let gv = view(&scalar, s, 0, [1], [1])?;
            for single_block in [false, true] {
                let dst = s.clone_htod(&vec![guard; n * k + 16])?;
                let mut y = TensorMut(view(&dst, s, 8, [n as u32, k as u32], [k as u64, 1])?);
                let issue = if single_block {
                    // The single CTA traverses the complete extent by grid stride.
                    unsafe {
                        s.launch_builder(&ops.dequant)
                            .arg(&wv.ptr)
                            .arg(&sv.ptr)
                            .arg(&gv.ptr)
                            .arg(&y.0.ptr)
                            .arg(&(n as i32))
                            .arg(&(k as i32))
                            .launch(super::super::ops::grid(1, 256))
                            .map(|_| ())
                            .map_err(anyhow::Error::from)
                    }
                } else {
                    ops.materialize(s, wv, sv, gv, &mut y)
                };
                let result = issue.and_then(|_| Ok(s.synchronize()?));
                if let Some(arm) = &fault {
                    let error = result.expect_err("invalid NVFP4 input was accepted");
                    let code = error
                        .downcast_ref::<DriverError>()
                        .context("unexpected NVFP4 error type")?
                        .0;
                    ensure!(
                        if arm == "global" {
                            matches!(
                                code,
                                CUresult::CUDA_ERROR_LAUNCH_FAILED
                                    | CUresult::CUDA_ERROR_ILLEGAL_INSTRUCTION
                            )
                        } else {
                            code == CUresult::CUDA_ERROR_ASSERT
                        },
                        "unexpected CUDA result {code:?} for {arm}"
                    );
                    std::process::exit(42);
                }
                result?;
                let actual = s.clone_dtoh(&dst)?;
                assert!(
                    actual[..8]
                        .iter()
                        .chain(&actual[8 + n * k..])
                        .all(|v| v.to_bits() == guard.to_bits())
                );
                for (i, v) in actual[8..8 + n * k].iter().enumerate() {
                    let shift = (i % 2) * 4;
                    let packed = codes[i / 2];
                    let target = decode((packed >> shift) & 15, scales[i / 16], global);
                    assert_eq!(
                        v.to_bits(),
                        target,
                        "n={n} k={k} i={i} single_cta={single_block}"
                    );
                    control += usize::from(
                        target != decode((packed >> (4 - shift)) & 15, scales[i / 16], global),
                    );
                }
            }
        }
        for (scale, values) in seen.iter().enumerate() {
            if scale & 127 != 127 {
                assert!(
                    values.iter().all(|&v| v),
                    "missing nibble for scale {scale}"
                );
            }
        }
        assert!(control > 0);
        let path = concat!(module_path!(), "::nvfp4_materialize_vector_words_gpu");
        let name = path.split_once("::").context("test crate module")?.1;
        for arm in ["global", "range", "scale"] {
            if !half && arm != "global" {
                continue;
            }
            let status = Command::new(std::env::current_exe()?)
                .args([name, "--exact", "--include-ignored", "--test-threads=1"])
                .env("FF_NVFP4_DEQUANT_FAULT", arm)
                .status()?;
            ensure!(
                status.code() == Some(42),
                "invalid NVFP4 {arm} child returned {status}"
            );
        }
        println!(
            "NVFP4_VECTOR_WORDS_PASS shapes=8 finite_scale_codes=254 nibbles=16 swapped_differences={control} physical_fp16={half}"
        );
        Ok(())
    }

    #[test]
    fn bf16_f32_projection_bounds() -> Result<()> {
        use super::super::contracts::dense_layout;
        fn view<T: Copy>(ptr: u64, shape: [u32; 2]) -> Result<Tensor<T, 2>> {
            let (stride, n) = dense_layout(shape)?;
            unsafe { Tensor::new(ptr, shape, stride, n * size_of::<T>() as u64) }
        }
        let x = view(0x100000, [16, 5120])?;
        let w = view(0x1000000, [512, 5120])?;
        let y = view(0x2000000, [16, 512])?;
        assert_eq!(bf16_f32_shape(x, w, y)?, [16, 512, 5120]);
        assert!(
            bf16_f32_shape(view(0x100000, [17, 5120])?, w, view(0x2000000, [17, 512])?).is_err()
        );
        assert!(bf16_f32_shape(view(0x100000, [16, 5118])?, w, y).is_err());
        assert!(bf16_f32_shape(x, w, view(0x100000, [16, 512])?).is_err());
        assert!(
            view(0x100002, [16, 5120])
                .and_then(|v| bf16_f32_shape(v, w, y))
                .is_err()
        );
        assert!(bf16_f32_shape(x, w, view(0x2000000, [16, 511])?).is_err());
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn sm120_fp8_mxfp8_eligibility_and_cubin() {
        assert!(sm120_fp8_eligible(9, 16, 0x1000, 0x2000));
        assert!(sm120_fp8_eligible(1024, 4096, 0x1000, 0x2000));
        assert!(!sm120_fp8_eligible(8, 128, 0x1000, 0x2000));
        assert!(!sm120_fp8_eligible(16, 0, 0x1000, 0x2000));
        assert!(!sm120_fp8_eligible(16, 261, 0x1000, 0x2000));
        assert!(!sm120_fp8_eligible(16, 69, 0x1000, 0x2000));
        assert!(!sm120_fp8_eligible(16, 128, 0x1008, 0x2000));
        assert!(!sm120_fp8_eligible(16, 128, 0x1000, 0x2004));
        assert_eq!(sm120_fp8_grid_blocks(9, 129), 2);
        assert_eq!(sm120_fp8_grid_blocks(64, 128), 1);
        assert_eq!(sm120_fp8_grid_blocks(65, 129), 4);
        assert_eq!(sm120_fp8_grid_blocks(1024, 4096), 512);
        for &sm in super::super::cubin::arches() {
            let cubin = super::super::cubin::bytes("fp8_sm120", sm);
            if sm == 120 {
                let bytes = cubin.expect("sm_120 build must embed fp8_sm120 cubin");
                assert!(bytes.starts_with(b"\x7fELF"), "fp8_sm120 must be ELF cubin");
            } else {
                assert!(
                    cubin.is_none(),
                    "fp8_sm120 must not be embedded for sm_{sm}"
                );
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn fp8_dequant_grid_blocks_scales_vectorized_and_scalar_shapes() {
        assert_eq!(fp8_dequant_grid_blocks(1, 256, true), 1);
        assert_eq!(fp8_dequant_grid_blocks(129, 272, true), 9);
        assert_eq!(fp8_dequant_grid_blocks(129, 257, true), 130);
        assert_eq!(fp8_dequant_grid_blocks(5120, 5120, true), 6400);
        assert_eq!(fp8_dequant_grid_blocks(152_064, 5120, true), 65535);
        assert_eq!(fp8_dequant_grid_blocks(256, 256, false), 256);
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires GPU lease; vectorized and scalar FP8 BF16 dequant parity and control"]
    fn fp8_dequant_vectorized_parity_gpu() -> Result<()> {
        use super::super::contracts::view;
        use crate::fp8::effective_weight;
        let device = Device::new(0)?;
        let s = &device.stream;
        let fp8 = Fp8Ops::published(&device.ctx, 1)?;
        let scale_vals = [
            1.0078125f32,
            -0.03125,
            3.140625,
            -0.50390625,
            2.015625,
            -1.5,
            0.25,
        ];
        for layout in [
            Fp8ScaleLayout::Block(crate::fp8::Fp8BlockScale::new(
                [128, 128],
                safetensors::Dtype::BF16,
            )?),
            Fp8ScaleLayout::PerChannel,
        ] {
            for (n, k) in [(1u32, 256u32), (129, 272), (129, 257), (5120, 5120)] {
                let codes: Vec<u8> = if n == 1 && k == 256 {
                    (0..=255u8).collect()
                } else {
                    (0..(n as usize * k as usize))
                        .map(|i| ((i.wrapping_mul(19).wrapping_add(7)) % 251) as u8)
                        .collect()
                };
                let shape = layout.scale_shape(n, k).map(|v| v as u32);
                let scales: Vec<bf16> = (0..(shape[0] as usize * shape[1] as usize))
                    .map(|i| bf16::from_f32(scale_vals[i % scale_vals.len()]))
                    .collect();
                let wb = s.clone_htod(&codes)?;
                let mut sb = s.clone_htod(&scales)?;
                let y = s.alloc_zeros::<bf16>((n as usize) * (k as usize))?;
                let w = view(&wb, s, 0, [n, k], [u64::from(k), 1])?;
                let sc = view(&sb, s, 0, shape, [u64::from(shape[1]), 1])?;
                let mut out = TensorMut(view(&y, s, 0, [n, k], [u64::from(k), 1])?);
                fp8.materialize(s, w, Fp8ScaleRef::Bf16(sc), layout, &mut out)?;
                let got = s.clone_dtoh(&y)?;
                let k_blocks = k.div_ceil(128);
                for row in 0..n {
                    for col in 0..k {
                        let i = (row as usize) * (k as usize) + (col as usize);
                        let sc_idx = match layout {
                            Fp8ScaleLayout::Block(_) => {
                                ((row / 128) * k_blocks + (col / 128)) as usize
                            }
                            Fp8ScaleLayout::PerChannel => row as usize,
                        };
                        let want = effective_weight(codes[i], scales[sc_idx]);
                        ensure!(
                            if want.to_f32().is_nan() {
                                got[i].to_f32().is_nan()
                            } else {
                                got[i].to_bits() == want.to_bits()
                            },
                            "dequant mismatch at {n}x{k} ({row},{col}) layout={layout:?}"
                        );
                    }
                }
                if (n, k) == (129, 272) {
                    let mut permuted = scales.clone();
                    permuted.rotate_left(1);
                    s.memcpy_htod(&permuted, &mut sb)?;
                    fp8.materialize(s, w, Fp8ScaleRef::Bf16(sc), layout, &mut out)?;
                    let wrong = s.clone_dtoh(&y)?;
                    let differences = got
                        .iter()
                        .zip(&wrong)
                        .filter(|(a, b)| {
                            a.is_finite() && b.is_finite() && a.to_bits() != b.to_bits()
                        })
                        .count();
                    ensure!(
                        differences > 0,
                        "FP8 rotated-scale control undetected for {layout:?}"
                    );
                }
            }
        }
        println!("PASS fp8_dequant_vectorized_parity_gpu layouts=2 shapes=4 controls=2");
        Ok(())
    }

    #[test]
    #[ignore = "requires GPU lease; native BF16 weights with FP32 projection output"]
    fn bf16_f32_projection_gpu() -> Result<()> {
        use super::super::contracts::view;
        const K: usize = 5120;
        const N: usize = 512;
        let ctx = CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let inputs: Vec<i32> = (0..16 * K)
            .map(|i| ((i % K * 37 + i / K * 17) % 251 % 15) as i32 - 7)
            .collect();
        let weights: Vec<i32> = (0..N * K)
            .map(|i| ((i % K * 29 + i / K * 13) % 241 % 15) as i32 - 7)
            .collect();
        let mut oracle = Vec::with_capacity(16 * N);
        for row in 0..16 {
            for col in 0..N {
                let sum: i64 = inputs[row * K..(row + 1) * K]
                    .iter()
                    .zip(&weights[col * K..(col + 1) * K])
                    .map(|(&a, &b)| i64::from(a) * i64::from(b))
                    .sum();
                // Every product is an integer multiple of 1/256; absolute partial sum <=5120*49<2^24.
                ensure!(sum.abs() < (1 << 24), "projection exact oracle range");
                oracle.push(sum as f32 / 256.0);
            }
        }
        let x = stream.clone_htod(
            &inputs
                .iter()
                .map(|&n| bf16::from_f32(n as f32 / 16.0))
                .collect::<Vec<_>>(),
        )?;
        let w = stream.clone_htod(
            &weights
                .iter()
                .map(|&n| bf16::from_f32(n as f32 / 16.0))
                .collect::<Vec<_>>(),
        )?;
        let mut cells = 0;
        for rows in [1u32, 2, 5, 8, 16] {
            let output = stream.clone_htod(&vec![127.0f32; rows as usize * N + 16])?;
            let xv = view(&x, &stream, 0, [rows, K as u32], [K as u64, 1])?;
            let wv = view(&w, &stream, 0, [N as u32, K as u32], [K as u64, 1])?;
            let yv = view(&output, &stream, 0, [rows, N as u32], [N as u64, 1])?;
            let plan = Bf16F32Plan::new(&ctx, xv, wv, yv)?;
            plan.run(&stream)?;
            let eager = stream.clone_dtoh(&output)?;
            ensure!(
                eager[..rows as usize * N] == oracle[..rows as usize * N]
                    && eager[rows as usize * N..].iter().all(|&v| v == 127.0),
                "BF16 F32 projection exact/guard DEFECT rows={rows}"
            );
            super::super::moe::testing::capture(&stream, || plan.run(&stream))?.launch()?;
            ensure!(
                stream.clone_dtoh(&output)? == eager,
                "F32 projection graph bits DEFECT rows={rows}"
            );
            // 2026-10-29: the control rounds measured FP32 output; it does not execute BF16 WMMA.
            let rounded: Vec<_> = eager[..rows as usize * N]
                .iter()
                .map(|&value| bf16::from_f32(value))
                .collect();
            let premature = rounded
                .iter()
                .zip(&oracle)
                .filter(|(a, b)| a.to_f32() != **b)
                .count();
            ensure!(
                premature > 0,
                "premature BF16 store control escaped rows={rows}"
            );
            println!(
                "BF16_F32_PROJECTION rows={rows} weights_bf16=[512,5120] input=[{rows},5120] output=[{rows},512] fp64_bits=0 graph_bits=0 premature_round_mismatches={premature}"
            );
            cells += 1;
        }
        println!(
            "PASS BF16_F32_PROJECTION cases={cells} exact_dyadic_fp64=true shape_bits=0 graph_bits=0 guards=true premature_round_controls={cells}"
        );
        Ok(())
    }

    fn native_block_oracle(
        codes: [&[u8]; 2],
        scales: [&[f32]; 2],
        shape: [usize; 3],
        block: usize,
        wrong_scale_cell: bool,
    ) -> Vec<(f64, f64)> {
        let [m, n, k] = shape;
        let groups = k.div_ceil(block);
        (0..m * n)
            .map(|index| {
                let row = index / n;
                let col = index % n;
                let scale_row = if wrong_scale_cell {
                    (col / block + 1) % n.div_ceil(block)
                } else {
                    col / block
                };
                let mut sum = 0.0;
                let mut absolute = 0.0;
                for inner in 0..k {
                    let weight = f64::from(crate::fp8::decode_e4m3(codes[0][col * k + inner]))
                        * f64::from(scales[0][scale_row * groups + inner / block]);
                    let input = f64::from(crate::fp8::decode_e4m3(codes[1][row * k + inner]))
                        * f64::from(scales[1][row * groups + inner / block]);
                    let product = weight * input;
                    sum += product;
                    absolute += product.abs();
                }
                // FP32 reduction bound plus one BF16 rounding unit and FP64 reference roundoff.
                let epsilon = f64::from(f32::EPSILON);
                let gamma =
                    (k + 2 * groups) as f64 * epsilon / (1.0 - (k + 2 * groups) as f64 * epsilon);
                let bound = gamma * absolute + sum.abs() / 256.0 + 1.0e-30;
                (sum, bound)
            })
            .collect()
    }

    #[test]
    fn w8a8_block128_storage_word_controls() {
        let fp16_word = half::f16::ONE.to_bits();
        let wrong = bf16::from_bits(fp16_word).to_f32();
        let inv = 1.0f32 / 448.0;
        assert_eq!(inv, 128.0 * (wrong * inv));
        assert_eq!(crate::fp8::encode_e4m3(1.0 / inv), 0x7e);
        assert_eq!(half::f16::from_bits(bf16::ONE.to_bits()).to_f32(), 1.875);
        assert_eq!(
            half::f16::from_bits(bf16::from_f32(65536.0).to_bits()).to_f32(),
            7.5
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA lease"]
    fn w8a8_block128_runtime_words_gpu() -> Result<()> {
        use crate::backend::cuda::contracts::view;
        use crate::fp8::Fp8BlockScale;
        use cudarc::driver::sys::CUresult;
        use safetensors::Dtype;
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let device = Device::new(0)?;
        let fp16 = device.info.arch.fp16_stored_half();
        let control = std::env::var("FF_W8A8_RANGE_CHILD").ok();
        let cases = match control.as_deref() {
            None => vec![
                (1usize, 129usize),
                (8, 129),
                (9, 129),
                (16, 129),
                (1, 4096),
                (8, 4096),
                (9, 4096),
                (16, 4096),
            ],
            Some("decode") if fp16 => vec![(1, 129)],
            Some("mma") if fp16 => vec![(9, 129)],
            Some("quant") if fp16 => vec![(1, 129)],
            _ => anyhow::bail!("unknown W8A8 control or device"),
        };
        let s = &device.stream;
        let ops = Fp8Ops::new(&device.ctx)?;
        let store = |v: f32| {
            if fp16 {
                bf16::from_bits(half::f16::from_f32(v).to_bits())
            } else {
                bf16::from_f32(v)
            }
        };
        let layout = Fp8ScaleLayout::Block(Fp8BlockScale::new([128, 128], Dtype::F32)?);
        for (m, k) in cases {
            let n = 33usize;
            let groups = k.div_ceil(128);
            let magnitude = |row: usize, g: usize| (1u32 << ((row + g) % 3)) as f32;
            let value = |row: usize, g: usize| {
                if (row + g).is_multiple_of(2) {
                    magnitude(row, g)
                } else {
                    -magnitude(row, g)
                }
            };
            let column = |col: usize| [0, k / 2, k - 1][col % 3];
            let mut wc = vec![0u8; n * k];
            for col in 0..n {
                wc[col * k + column(col)] = 0x38;
            }
            let w = s.clone_htod(&wc)?;
            let weight_scale = if matches!(control.as_deref(), Some("decode" | "mma")) {
                65536.0f32
            } else {
                1.0
            };
            let ws = s.clone_htod(&vec![weight_scale; groups])?;
            let weight = LinearWeightRef::Fp8 {
                codes: view(&w, s, 0, [n as u32, k as u32], [k as u64, 1])?,
                scale: Fp8ScaleRef::F32(view(&ws, s, 0, [1, groups as u32], [groups as u64, 1])?),
                layout,
            };
            let sentinel = bf16::from_bits(0x55aa);
            let y = s.clone_htod(&vec![sentinel; m * n + 16])?;
            let output = TensorMut(view(&y, s, 0, [m as u32, n as u32], [n as u64, 1])?);
            let direct_codes = s.clone_htod(&vec![0x38u8; m * k])?;
            let direct_scales = s.clone_htod(&vec![1.0f32; m * groups])?;
            let epilogue = ops.bind_block(
                weight,
                view(&direct_codes, s, 0, [m as u32, k as u32], [k as u64, 1])?,
                Fp8ScaleRef::F32(view(
                    &direct_scales,
                    s,
                    0,
                    [m as u32, groups as u32],
                    [groups as u64, 1],
                )?),
                &output,
            )?;
            let input = (0..m * k)
                .map(|i| store(value(i / k, i % k / 128)))
                .collect::<Vec<_>>();
            let x = s.clone_htod(&input)?;
            if let Some(case) = control.as_deref() {
                s.synchronize()?;
                if case == "quant" {
                    let invalid = s.clone_htod(&vec![bf16::from_bits(0x7e00); m * k])?;
                    let mut codes = s.alloc_zeros::<u8>(m * k)?;
                    let mut scales = s.alloc_zeros::<f32>(m * groups)?;
                    unsafe {
                        s.launch_builder(&ops.quant_block_f32)
                            .arg(&invalid)
                            .arg(&mut codes)
                            .arg(&mut scales)
                            .arg(&(m as i32))
                            .arg(&(k as i32))
                            .launch(super::super::ops::grid((m * groups).div_ceil(4), 128))?;
                    }
                } else {
                    epilogue.run(s)?;
                }
                let error = s.synchronize().expect_err("W8A8 range control escaped");
                ensure!(
                    matches!(
                        error.0,
                        CUresult::CUDA_ERROR_ILLEGAL_INSTRUCTION
                            | CUresult::CUDA_ERROR_LAUNCH_FAILED
                    ),
                    "unrelated CUDA error {error:?}"
                );
                std::process::exit(83);
            }
            epilogue.run(s)?;
            let direct = s.clone_dtoh(&y)?;
            assert!(direct[..m * n].iter().all(|&v| v == store(1.0)));
            assert!(direct[m * n..].iter().all(|&v| v == sentinel));
            let x_view = view(&x, s, 0, [m as u32, k as u32], [k as u64, 1])?;
            let projection = NativeProjection::new(&ops, s, weight, m as u32)?;
            projection.run(&ops, s, x_view, &output)?;
            let codes = s.clone_dtoh(&projection.buffers.codes)?;
            let scales = s.clone_dtoh(&projection.buffers.scales)?;
            let result = s.clone_dtoh(&y)?;
            for row in 0..m {
                for g in 0..groups {
                    assert_eq!(
                        scales[row * groups + g].to_bits(),
                        (magnitude(row, g) * (1.0f32 / 448.0)).to_bits()
                    );
                    let code = if value(row, g) > 0.0 { 0x7e } else { 0xfe };
                    assert!(
                        codes[row * k + g * 128..row * k + ((g + 1) * 128).min(k)]
                            .iter()
                            .all(|&x| x == code)
                    );
                }
                for col in 0..n {
                    assert_eq!(
                        result[row * n + col].to_bits(),
                        store(value(row, column(col) / 128)).to_bits()
                    );
                }
            }
            assert!(result[m * n..].iter().all(|&v| v == sentinel));
        }
        if fp16 {
            for case in ["quant", "decode", "mma"] {
                let child = std::process::Command::new(std::env::current_exe()?)
                    .args([
                        "backend::cuda::linear::tests::w8a8_block128_runtime_words_gpu",
                        "--exact",
                        "--ignored",
                        "--test-threads=1",
                    ])
                    .env("FF_W8A8_RANGE_CHILD", case)
                    .status()?;
                assert_eq!(child.code(), Some(83), "W8A8 {case} control");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "GPU native FP8 block-scale linear correctness"]
    fn fp8_native_block_linear_matches_fp64() -> Result<()> {
        use crate::fp8::Fp8BlockScale;
        use safetensors::Dtype;
        let device = Device::new(0)?;
        let stream = &device.stream;
        let ops = Fp8Ops::new(&device.ctx)?;
        let mut defects = 0;
        let mut cases = 0;
        for (dtype, block, production) in [
            (Dtype::F32, 128usize, [1536usize, 4096usize]),
            (Dtype::F8_E8M0, 32usize, [1280usize, 5120usize]),
        ] {
            let layout = Fp8ScaleLayout::Block(Fp8BlockScale::new([block as u32; 2], dtype)?);
            let physical = dtype == Dtype::F32 && device.info.arch.fp16_stored_half();
            let decode = |value: bf16| {
                if physical {
                    half::f16::from_bits(value.to_bits()).to_f32()
                } else {
                    value.to_f32()
                }
            };
            for [n, k] in [[block * 2 + 3, block * 2 + 5], [block * 2, 32], production] {
                let groups = k.div_ceil(block);
                let weight: Vec<_> = (0..n * k)
                    .map(|i| ((i * 37 + 11) % 67) as u8 | (((i * 13 + 7) % 5 < 2) as u8 * 128))
                    .collect();
                let weight_scales: Vec<_> = (0..n.div_ceil(block) * groups)
                    .map(|i| {
                        let value = 2.0f32.powi(((i * 17 + 3) % 7) as i32 - 4);
                        if dtype == Dtype::F32 {
                            value * (1.0 + (i * 23 % 11) as f32 / 31.0)
                        } else {
                            value
                        }
                    })
                    .collect();
                let weight_scale_bytes: Vec<u8> = if dtype == Dtype::F32 {
                    weight_scales.iter().flat_map(|v| v.to_le_bytes()).collect()
                } else {
                    weight_scales
                        .iter()
                        .map(|v| (v.log2() as i32 + 127) as u8)
                        .collect()
                };
                let wc = stream.clone_htod(&weight)?;
                let ws = stream.clone_htod(&weight_scale_bytes)?;
                let wc_view = unsafe {
                    Tensor::new(
                        wc.device_ptr(stream).0,
                        [n as u32, k as u32],
                        [k as u64, 1],
                        (n * k) as u64,
                    )?
                };
                let ws_view = unsafe {
                    Fp8ScaleRef::new(
                        ws.device_ptr(stream).0,
                        [n.div_ceil(block) as u32, groups as u32],
                        weight_scale_bytes.len() as u64,
                        dtype,
                    )?
                };
                let rows: &[usize] = if [n, k] == production {
                    &[1, 17]
                } else if [n, k] == [block * 2, 32] {
                    &[16]
                } else {
                    &[1, 3, 8, 9, 17, 33]
                };
                for &m in rows {
                    let input: Vec<_> = (0..m * k)
                        .map(|i| ((i * 43 + 19) % 71) as u8 | (((i * 11 + 5) % 7 < 3) as u8 * 128))
                        .collect();
                    let input_scales: Vec<_> = (0..m * groups)
                        .map(|i| {
                            let value = 2.0f32.powi(((i * 19 + 2) % 5) as i32 - 5);
                            if dtype == Dtype::F32 {
                                value * (1.0 + (i * 29 % 13) as f32 / 37.0)
                            } else {
                                value
                            }
                        })
                        .collect();
                    let input_scale_bytes: Vec<u8> = if dtype == Dtype::F32 {
                        input_scales.iter().flat_map(|v| v.to_le_bytes()).collect()
                    } else {
                        input_scales
                            .iter()
                            .map(|v| (v.log2() as i32 + 127) as u8)
                            .collect()
                    };
                    let oracle = native_block_oracle(
                        [&weight, &input],
                        [&weight_scales, &input_scales],
                        [m, n, k],
                        block,
                        false,
                    );
                    let mutant = native_block_oracle(
                        [&weight, &input],
                        [&weight_scales, &input_scales],
                        [m, n, k],
                        block,
                        true,
                    );
                    let control = oracle
                        .iter()
                        .zip(&mutant)
                        .filter(|((reference, bound), (wrong, _))| {
                            (reference - wrong).abs() > *bound
                        })
                        .count();
                    ensure!(control > 0, "wrong scale-cell control not discriminating");
                    let xc = stream.clone_htod(&input)?;
                    let xs = stream.clone_htod(&input_scale_bytes)?;
                    let canary = bf16::from_bits(0x7fc1);
                    let output = stream.clone_htod(&vec![canary; m * n + 16])?;
                    let xc_view = unsafe {
                        Tensor::new(
                            xc.device_ptr(stream).0,
                            [m as u32, k as u32],
                            [k as u64, 1],
                            (m * k) as u64,
                        )?
                    };
                    let xs_view = unsafe {
                        Fp8ScaleRef::new(
                            xs.device_ptr(stream).0,
                            [m as u32, groups as u32],
                            input_scale_bytes.len() as u64,
                            dtype,
                        )?
                    };
                    let output_view = unsafe {
                        TensorMut::new(
                            output.device_ptr(stream).0,
                            [m as u32, n as u32],
                            [n as u64, 1],
                            (m * n * 2) as u64,
                        )?
                    };
                    let plan = ops.bind_block(
                        LinearWeightRef::Fp8 {
                            codes: wc_view,
                            scale: ws_view,
                            layout,
                        },
                        xc_view,
                        xs_view,
                        &output_view,
                    )?;
                    device.finish_upload()?;
                    for graph in [false, true] {
                        if graph {
                            super::super::moe::testing::capture(stream, || plan.run(stream))?
                                .launch()?;
                        } else {
                            plan.run(stream)?;
                        }
                        stream.synchronize()?;
                        let got = stream.clone_dtoh(&output)?;
                        ensure!(
                            got[..m * n].iter().all(|&v| decode(v).is_finite()),
                            "non-finite native FP8 output"
                        );
                        ensure!(
                            got[m * n..].iter().all(|v| v.to_bits() == canary.to_bits()),
                            "native FP8 output guard overwritten"
                        );
                        let bad = got
                            .iter()
                            .zip(&oracle)
                            .filter(|(value, (reference, bound))| {
                                (f64::from(decode(**value)) - reference).abs() > *bound
                            })
                            .count();
                        defects += bad;
                        cases += 1;
                        println!(
                            "FP8_NATIVE_BLOCK_CELL dtype={dtype:?} block={block} weight=[{n},{k}] input=[{m},{k}] graph={graph} defects={bad} scale_cell_control={control}"
                        );
                    }
                    if dtype == Dtype::F32 {
                        let values: Vec<_> = (0..m * k)
                            .map(|i| bf16::from_f32(((i * 19 + 3) % 251) as f32 / 32.0 - 4.0))
                            .collect();
                        let mut codes = Vec::with_capacity(m * k);
                        let mut scales = Vec::with_capacity(m * groups);
                        for row in values.chunks_exact(k) {
                            for cell in row.chunks(128) {
                                let maximum =
                                    cell.iter().map(|v| v.to_f32().abs()).fold(0.0f32, f32::max);
                                let scale = maximum * (1.0f32 / 448.0);
                                scales.push(scale);
                                codes.extend(cell.iter().map(|v| {
                                    crate::fp8::encode_e4m3(
                                        (v.to_f32() / scale.max(1e-12)).clamp(-448.0, 448.0),
                                    )
                                }));
                            }
                        }
                        let oracle = native_block_oracle(
                            [&weight, &codes],
                            [&weight_scales, &scales],
                            [m, n, k],
                            block,
                            false,
                        );
                        let mut stored = values;
                        if physical {
                            crate::tensors::bf16_table_to_runtime_half(
                                "W8A8 activation fixture",
                                &mut stored,
                            )?;
                        }
                        let x = stream.clone_htod(&stored)?;
                        let x_view = super::super::contracts::view(
                            &x,
                            stream,
                            0,
                            [m as u32, k as u32],
                            [k as u64, 1],
                        )?;
                        let native = NativeProjection::new(
                            &ops,
                            stream,
                            LinearWeightRef::Fp8 {
                                codes: wc_view,
                                scale: ws_view,
                                layout,
                            },
                            m as u32,
                        )?;
                        device.finish_upload()?;
                        for graph in [false, true] {
                            let run = || native.run(&ops, stream, x_view, &output_view);
                            if graph {
                                super::super::moe::testing::capture(stream, run)?.launch()?;
                            } else {
                                run()?;
                            }
                            let actual_codes = stream.clone_dtoh(&native.buffers.codes)?;
                            let actual_scales = stream.clone_dtoh(&native.buffers.scales)?;
                            ensure!(
                                actual_codes == codes
                                    && actual_scales
                                        .iter()
                                        .zip(&scales)
                                        .all(|(a, b)| { a.to_bits() == b.to_bits() }),
                                "native BF16-input FP8 quantization codes/scale bits DEFECT"
                            );
                            let got = stream.clone_dtoh(&output)?;
                            ensure!(
                                got[..m * n].iter().all(|&v| decode(v).is_finite())
                                    && got[m * n..].iter().all(|v| v.to_bits() == canary.to_bits()),
                                "native BF16-input FP8 output finite/guard DEFECT"
                            );
                            let bad = got
                                .iter()
                                .zip(&oracle)
                                .filter(|(value, (reference, bound))| {
                                    (f64::from(decode(**value)) - reference).abs() > *bound
                                })
                                .count();
                            defects += bad;
                            cases += 1;
                            println!(
                                "FP8_NATIVE_QUANTIZED_CELL weight=[{n},{k}] input=[{m},{k}] graph={graph} codes_equal=true scale_bits_equal=true defects={bad} oracle=f64"
                            );
                        }
                    }
                }
            }
        }
        let (m, n, k) = (5usize, 8usize, 64usize);
        let mut input = vec![0u8; m * k];
        let mut weight = vec![0u8; n * k];
        for row in input.chunks_exact_mut(k) {
            row[0] = 0x38;
            row[1] = 0x18;
            row[32] = 0x38;
        }
        for (col, row) in weight.chunks_exact_mut(k).enumerate() {
            let sign = if col % 4 >= 2 { 128 } else { 0 };
            row[0] = 0x38 | sign;
            row[1] = 0x18 | sign;
            row[32] = 0x38 | if matches!(col % 4, 1 | 2) { 128 } else { 0 };
        }
        let xc = stream.clone_htod(&input)?;
        let wc = stream.clone_htod(&weight)?;
        let xs = stream.clone_htod(&[127u8, 97].repeat(m))?;
        let ws = stream.clone_htod(&[127u8, 127])?;
        let canary = bf16::from_bits(0x7fc1);
        let output = stream.clone_htod(&vec![canary; m * n + 16])?;
        let codes =
            super::super::contracts::view(&xc, stream, 0, [m as u32, k as u32], [k as u64, 1])?;
        let weight = LinearWeightRef::Fp8 {
            codes: super::super::contracts::view(
                &wc,
                stream,
                0,
                [n as u32, k as u32],
                [k as u64, 1],
            )?,
            scale: Fp8ScaleRef::E8m0(super::super::contracts::view(
                &ws,
                stream,
                0,
                [1, 2],
                [2, 1],
            )?),
            layout: Fp8ScaleLayout::Block(Fp8BlockScale::new([32, 32], Dtype::F8_E8M0)?),
        };
        let scales = Fp8ScaleRef::E8m0(super::super::contracts::view(
            &xs,
            stream,
            0,
            [m as u32, 2],
            [2, 1],
        )?);
        let out = TensorMut(super::super::contracts::view(
            &output,
            stream,
            0,
            [m as u32, n as u32],
            [n as u64, 1],
        )?);
        let exact = ops.bind_accurate_block(weight, codes, scales, &out)?;
        let mut rounded = ops.bind_block(weight, codes, scales, &out)?;
        rounded.kernel = super::super::cubin::module(&device.ctx, "fp8_linear")?
            .load_function("fp8_block_e8m0_32_compensated")?;
        let expected: Vec<_> = (0..m * n)
            .map(|i| bf16::from_f32([1.0078125, 1.0, -1.0078125, -1.0][i % 4]))
            .collect();
        device.finish_upload()?;
        rounded.run(stream)?;
        let control = stream.clone_dtoh(&output)?[..m * n]
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        ensure!(control == 20, "FP32 midpoint control did not discriminate");
        for graph in [false, true] {
            if graph {
                super::super::moe::testing::capture(stream, || exact.run(stream))?.launch()?;
            } else {
                exact.run(stream)?;
            }
            let got = stream.clone_dtoh(&output)?;
            ensure!(
                got[..m * n] == expected
                    && got[m * n..].iter().all(|v| v.to_bits() == canary.to_bits()),
                "exact FP8 midpoint/guard defect"
            );
            cases += 1;
            println!(
                "FP8_EXACT_MIDPOINT rows=5 columns=8 input=64 graph={graph} values=40 bit_defects=0 rounded_control={control}"
            );
        }
        {
            use super::super::contracts::view;
            let (m, groups, rank, k) = (5usize, 8usize, 1024usize, 4096usize);
            let n = groups * rank;
            let mut input = vec![0u8; m * groups * k];
            for row in input.chunks_exact_mut(k) {
                for (pair, values) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let value = 0x30 + (pair % 17) as u8;
                    values.copy_from_slice(&[value, value | 128]);
                }
                row[0] = 0x38;
                row[1] = 0x18;
                row[32] = 0x38;
                row[33] = 0;
            }
            let mut weight = vec![0u8; n * k];
            for (col, row) in weight.chunks_exact_mut(k).enumerate() {
                let sign = if col % 4 >= 2 { 128 } else { 0 };
                for (pair, values) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let value = (0x30 + ((pair * 7 + col * 3) % 17) as u8) | sign;
                    values.fill(value);
                }
                row[0] = 0x38 | sign;
                row[1] = 0x18 | sign;
                row[32] = 0x38 | if matches!(col % 4, 1 | 2) { 128 } else { 0 };
            }
            let mut scales = vec![0u8; m * groups * (k / 32)];
            for (row, values) in scales.chunks_exact_mut(k / 32).enumerate() {
                let exponent = (row / groups + row % groups) as u8;
                for (block, value) in values.iter_mut().enumerate() {
                    *value = 127 + ((block * 5 + row * 3) % 7) as u8;
                }
                values[0] = 127 + exponent;
                values[1] = 97 + exponent;
            }
            let xc = stream.clone_htod(&input)?;
            let wc = stream.clone_htod(&weight)?;
            let xs = stream.clone_htod(&scales)?;
            let ws = stream.clone_htod(&vec![127u8; (n / 32) * (k / 32)])?;
            let output = stream.clone_htod(&vec![canary; m * n + 16])?;
            let codes = view(
                &xc,
                stream,
                0,
                [m as u32, groups as u32, k as u32],
                [(groups * k) as u64, k as u64, 1],
            )?;
            let scales = view(
                &xs,
                stream,
                0,
                [m as u32, groups as u32, (k / 32) as u32],
                [(groups * k / 32) as u64, (k / 32) as u64, 1],
            )?;
            let weights = view(&wc, stream, 0, [n as u32, k as u32], [k as u64, 1])?;
            let weight_scales = view(
                &ws,
                stream,
                0,
                [(n / 32) as u32, (k / 32) as u32],
                [(k / 32) as u64, 1],
            )?;
            let out = TensorMut(view(
                &output,
                stream,
                0,
                [m as u32, n as u32],
                [n as u64, 1],
            )?);
            let operation =
                super::super::latent_window_attention::LatentWindowAttention::new(&device.ctx)?;
            let expected: Vec<_> = (0..m * n)
                .map(|index| {
                    let row = index / n;
                    let col = index % n;
                    let exponent = (row + col / rank) as i32;
                    bf16::from_f32(
                        [1.0078125, 1.0, -1.0078125, -1.0][col % 4] * 2f32.powi(exponent),
                    )
                })
                .collect();
            device.finish_upload()?;
            let run = |exact| {
                if exact {
                    operation.group_project::<true>(
                        stream,
                        codes,
                        scales,
                        weights,
                        weight_scales,
                        &mut TensorMut(out.0),
                    )
                } else {
                    operation.group_project::<false>(
                        stream,
                        codes,
                        scales,
                        weights,
                        weight_scales,
                        &mut TensorMut(out.0),
                    )
                }
            };
            run(false)?;
            let control = stream.clone_dtoh(&output)?[..m * n]
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            ensure!(control == 20480, "grouped FP32 midpoint control");
            for graph in [false, true] {
                if graph {
                    super::super::moe::testing::capture(stream, || run(true))?.launch()?;
                } else {
                    run(true)?;
                }
                let actual = stream.clone_dtoh(&output)?;
                ensure!(
                    actual[..m * n] == expected
                        && actual[m * n..]
                            .iter()
                            .all(|v| v.to_bits() == canary.to_bits()),
                    "grouped exact FP8 midpoint/index/guard defect"
                );
                cases += 1;
                println!(
                    "FP8_EXACT_GROUPED input=[5,8,4096] weight=[8192,4096] graph={graph} values=40960 bit_defects=0 rounded_control={control}"
                );
            }
        }
        println!(
            "{} FP8_NATIVE_BLOCK cases={cases} defects={defects} fp64=true scale_cell_control=true graph_eager=true no_materialization=true",
            if defects == 0 { "PASS" } else { "DEFECT" }
        );
        ensure!(defects == 0, "native FP8 block linear defects={defects}");
        Ok(())
    }

    #[test]
    fn fp8_native_scale_views_check_storage_and_block_geometry() -> Result<()> {
        use crate::fp8::Fp8BlockScale;
        use safetensors::Dtype;
        let mut cases = 0;
        let mut wrong_dtype = 0;
        for (dtype, block) in [
            (Dtype::BF16, [128, 128]),
            (Dtype::F32, [128, 128]),
            (Dtype::F8_E8M0, [32, 32]),
        ] {
            let layout = Fp8ScaleLayout::Block(Fp8BlockScale::new(block, dtype)?);
            for [n, k] in [[1u32, 1u32], [129, 257], [1536, 4096], [32768, 1280]] {
                // Metadata-only views; no address is dereferenced.
                let codes = unsafe {
                    Tensor::new(
                        0x1000,
                        [n, k],
                        [u64::from(k), 1],
                        u64::from(n) * u64::from(k),
                    )?
                };
                let shape = layout.scale_shape(n, k).map(|n| n as u32);
                let bytes =
                    u64::from(shape[0]) * u64::from(shape[1]) * (dtype.bitsize() / 8) as u64;
                let ptr = 0x1_0000_0000;
                let scale = unsafe { Fp8ScaleRef::new(ptr, shape, bytes, dtype)? };
                scale.validate(&codes, layout)?;
                match (scale, dtype) {
                    (Fp8ScaleRef::Bf16(t), Dtype::BF16) => assert_eq!(t.ptr, ptr),
                    (Fp8ScaleRef::F32(t), Dtype::F32) => assert_eq!(t.ptr, ptr),
                    (Fp8ScaleRef::E8m0(t), Dtype::F8_E8M0) => assert_eq!(t.ptr, ptr),
                    _ => panic!("native scale storage type changed"),
                }
                assert_eq!(
                    Fp8Ops::check(&codes, scale, layout).is_ok(),
                    dtype == Dtype::BF16
                );
                for wrong in [Dtype::BF16, Dtype::F32, Dtype::F8_E8M0]
                    .into_iter()
                    .filter(|d| *d != dtype)
                {
                    let wrong_bytes =
                        u64::from(shape[0]) * u64::from(shape[1]) * (wrong.bitsize() / 8) as u64;
                    let view = unsafe { Fp8ScaleRef::new(ptr, shape, wrong_bytes, wrong)? };
                    assert!(view.validate(&codes, layout).is_err());
                    wrong_dtype += 1;
                }
                assert!(unsafe { Fp8ScaleRef::new(ptr, shape, bytes - 1, dtype) }.is_err());
                let oversized = unsafe { Fp8ScaleRef::new(ptr, shape, bytes + 16, dtype)? };
                assert!(oversized.validate(&codes, layout).is_err());
                let overlap = unsafe { Fp8ScaleRef::new(codes.ptr, shape, bytes, dtype)? };
                assert!(overlap.validate(&codes, layout).is_err());
                let mut padded = codes;
                padded.span_bytes += 16;
                assert!(scale.validate(&padded, layout).is_err());
                let mut strided = codes;
                strided.stride[1] = 2;
                assert!(scale.validate(&strided, layout).is_err());
                let mut too_wide = codes;
                too_wide.shape = [1, i32::MAX as u32 + 1];
                too_wide.stride = [u64::from(too_wide.shape[1]), 1];
                too_wide.span_bytes = u64::from(too_wide.shape[1]);
                assert!(scale.validate(&too_wide, layout).is_err());
                let wrong_grid = [shape[0] + 1, shape[1]];
                let wrong_bytes = u64::from(wrong_grid[0])
                    * u64::from(wrong_grid[1])
                    * (dtype.bitsize() / 8) as u64;
                let wrong = unsafe { Fp8ScaleRef::new(ptr, wrong_grid, wrong_bytes, dtype)? };
                assert!(wrong.validate(&codes, layout).is_err());
                cases += 1;
            }
        }
        let codes = unsafe { Tensor::new(0x1000, [129, 257], [257, 1], 129 * 257)? };
        let per_channel = unsafe { Fp8ScaleRef::new(0x1_0000_0000, [129, 1], 258, Dtype::BF16)? };
        per_channel.validate(&codes, Fp8ScaleLayout::PerChannel)?;
        assert!(Fp8Ops::check(&codes, per_channel, Fp8ScaleLayout::PerChannel).is_ok());
        let Fp8ScaleRef::Bf16(mut wrong_stride) = per_channel else {
            unreachable!()
        };
        wrong_stride.stride[1] = 2;
        assert!(
            Fp8ScaleRef::Bf16(wrong_stride)
                .validate(&codes, Fp8ScaleLayout::PerChannel)
                .is_err()
        );
        assert!(unsafe { Fp8ScaleRef::new(0x1001, [1, 1], 4, Dtype::F32) }.is_err());
        assert!(unsafe { Fp8ScaleRef::new(0x1000, [1, 1], 1, Dtype::F8_E4M3) }.is_err());
        assert!(unsafe { Fp8ScaleRef::new(0x1000, [0, 1], 1, Dtype::F8_E8M0) }.is_err());
        println!(
            "PASS FP8_NATIVE_SCALE_VIEWS block_cells={cases} per_channel=1 wrong_dtype_controls={wrong_dtype} bounds_controls=true execution_unbound_f32_e8m0=true no_gpu=true"
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn invariant_rows(
        device: &Device,
        blas: &Blas,
        ops: &Ops,
        weight: LinearWeightRef,
        shape: (usize, usize),
    ) -> Result<usize> {
        use crate::backend::cuda::contracts::view;
        use crate::op_contract::ExecutionPhase;
        let (n, k) = shape;
        let rows = crate::linear_plan::MAX_SKINNY_ROWS;
        let format = match weight {
            LinearWeightRef::Bf16(_) => "BF16",
            LinearWeightRef::Fp8 { layout, .. } => match layout {
                Fp8ScaleLayout::Block(_) => "FP8_BLOCK",
                Fp8ScaleLayout::PerChannel => "FP8_PER_CHANNEL",
            },
            LinearWeightRef::NvFp4 { .. } => "NVFP4",
        };
        let stream = &device.stream;
        let materialized = match weight {
            LinearWeightRef::Bf16(_) => None,
            LinearWeightRef::Fp8 { .. } | LinearWeightRef::NvFp4 { .. } => {
                Some(stream.alloc_zeros::<bf16>(n * k)?)
            }
        };
        let prefill = match weight {
            LinearWeightRef::Bf16(w) => w,
            LinearWeightRef::Fp8 {
                codes,
                scale,
                layout,
            } => {
                let mut output = TensorMut(view(
                    materialized.as_ref().context("FP8 test arena missing")?,
                    stream,
                    0,
                    [n as u32, k as u32],
                    [k as u64, 1],
                )?);
                blas.fp8_ops()?
                    .materialize(stream, codes, scale, layout, &mut output)?;
                output.read()
            }
            LinearWeightRef::NvFp4 {
                codes,
                scale,
                global_scale,
            } => {
                let mut output = TensorMut(view(
                    materialized.as_ref().context("NVFP4 test arena missing")?,
                    stream,
                    0,
                    [n as u32, k as u32],
                    [k as u64, 1],
                )?);
                blas.nvfp4_ops()?
                    .materialize(stream, codes, scale, global_scale, &mut output)?;
                output.read()
            }
        };
        let layer = LayerLinearPlan {
            projections: [(
                "projection.weight".into(),
                BoundProjection {
                    resident: weight,
                    prefill: Some(prefill),
                    native: Default::default(),
                    invariant_rows: 0,
                },
            )]
            .into(),
            materialize: Vec::new(),
        };
        layer.prepare(blas, 1)?;
        let values: Vec<_> = (0..rows * k)
            .map(|i| {
                bf16::from_f32((((i / k) * 71 + (i % k) * 13) % 509) as f32 / 256.0 - 254.0 / 256.0)
            })
            .collect();
        let input = stream.clone_htod(&values)?;
        let input_stride = k.next_multiple_of(16 / size_of::<bf16>());
        let mut serial_values = vec![bf16::ZERO; rows * input_stride];
        for row in 0..rows {
            serial_values[row * input_stride..row * input_stride + k]
                .copy_from_slice(&values[row * k..(row + 1) * k]);
        }
        let serial_input = stream.clone_htod(&serial_values)?;
        let serial_stride = n.next_multiple_of(16 / size_of::<bf16>());
        let expected = stream.alloc_zeros::<bf16>(rows * serial_stride)?;
        let canary = bf16::from_bits(0x7fc1);
        let output = stream.clone_htod(&vec![canary; (rows + 1) * n])?;
        let serial_ids = stream.alloc_zeros::<u32>(rows)?;
        let predictions = stream.clone_htod(&vec![u32::MAX; rows + 1])?;
        let mut valid = stream.clone_htod(&[0i32])?;
        let serial_ptr = serial_ids.device_ptr(stream).0;
        let predicted_ptr = predictions.device_ptr(stream).0;
        let output_ptr = output.device_ptr(stream).0;
        let valid_ptr = valid.device_ptr(stream).0;
        device.finish_upload()?;
        for row in 0..rows {
            layer.run(
                blas,
                "projection.weight",
                ExecutionPhase::Decode,
                view(
                    &serial_input,
                    stream,
                    row * input_stride,
                    [1, k as u32],
                    [k as u64, 1],
                )?,
                &mut TensorMut(view(
                    &expected,
                    stream,
                    row * serial_stride,
                    [1, n as u32],
                    [n as u64, 1],
                )?),
            )?;
            let input_ptr =
                expected.device_ptr(stream).0 + (row * serial_stride * size_of::<bf16>()) as u64;
            let token_ptr = serial_ptr + (row * size_of::<u32>()) as u64;
            // SAFETY: each M1 input covers n logits and each output covers one token.
            unsafe {
                stream
                    .launch_builder(&ops.argmax)
                    .arg(&input_ptr)
                    .arg(&token_ptr)
                    .arg(&(n as i32))
                    .launch(crate::backend::cuda::ops::grid(1, 1024))?;
            }
        }
        let expected: Vec<_> = stream
            .clone_dtoh(&expected)?
            .chunks_exact(serial_stride)
            .flat_map(|row| row[..n].iter().copied())
            .collect();
        let expected_ids = stream.clone_dtoh(&serial_ids)?;
        for (row, &id) in expected.chunks_exact(n).zip(&expected_ids) {
            let (want, _) = row.iter().enumerate().fold(
                (0usize, f32::NEG_INFINITY),
                |(index, value), (next, &logit)| {
                    if logit.to_f32() > value {
                        (next, logit.to_f32())
                    } else {
                        (index, value)
                    }
                },
            );
            ensure!(
                id as usize == want,
                "M1 argmax tie/index oracle id={id} expected={want}"
            );
        }
        let mut defects = 0;
        for m in 1..=rows as u32 {
            stream.memcpy_htod(&[m as i32], &mut valid)?;
            let x = view(&input, stream, 0, [m, k as u32], [k as u64, 1])?;
            let mut y = TensorMut(view(&output, stream, 0, [m, n as u32], [n as u64, 1])?);
            let mut execute = || -> Result<()> {
                layer.run(
                    blas,
                    "projection.weight",
                    ExecutionPhase::Prefill,
                    x,
                    &mut y,
                )?;
                // SAFETY: the logits and token slabs cover all rows; valid contains the live extent.
                unsafe {
                    stream
                        .launch_builder(&ops.argmax_rows)
                        .arg(&output_ptr)
                        .arg(&predicted_ptr)
                        .arg(&(n as i32))
                        .arg(&valid_ptr)
                        .launch(crate::backend::cuda::ops::grid(rows, 1024))?;
                }
                Ok(())
            };
            for graph in [false, true] {
                if graph {
                    use cudarc::driver::sys;
                    stream.synchronize()?;
                    stream.begin_capture(
                        sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                    )?;
                    let launched = execute();
                    let captured = stream.end_capture(sys::CUgraphInstantiate_flags(0));
                    launched?;
                    captured?
                        .context("empty invariant linear graph")?
                        .launch()?;
                } else {
                    execute()?;
                }
                let got = stream.clone_dtoh(&output)?;
                ensure!(
                    got[..m as usize * n].iter().all(|v| v.is_finite()),
                    "nonfinite invariant linear {shape:?} rows={m}"
                );
                ensure!(
                    got[m as usize * n..]
                        .iter()
                        .all(|v| v.to_bits() == canary.to_bits()),
                    "invariant linear wrote past rows={m} weight={shape:?}"
                );
                let mismatches = got[..m as usize * n]
                    .iter()
                    .zip(&expected)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let ids = stream.clone_dtoh(&predictions)?;
                ensure!(
                    ids[m as usize..].iter().all(|&id| id == u32::MAX),
                    "argmax wrote past rows={m}"
                );
                let id_mismatches = ids[..m as usize]
                    .iter()
                    .zip(&expected_ids)
                    .filter(|(a, b)| a != b)
                    .count();
                defects += usize::from(mismatches != 0 || id_mismatches != 0);
                println!(
                    "{} INVARIANT_LINEAR consumer=layer_plan format={format} weight=[{n},{k}] rows={m} graph={graph} bit_mismatches={mismatches} argmax_id_mismatches={id_mismatches}",
                    if mismatches == 0 && id_mismatches == 0 {
                        "PASS"
                    } else {
                        "DEFECT"
                    }
                );
            }
        }
        let mut wrong = values.clone();
        for row in 1..rows {
            wrong[row * k..(row + 1) * k].copy_from_slice(&values[..k]);
        }
        let wrong = stream.clone_htod(&wrong)?;
        layer.run(
            blas,
            "projection.weight",
            ExecutionPhase::Prefill,
            view(&wrong, stream, 0, [rows as u32, k as u32], [k as u64, 1])?,
            &mut TensorMut(view(
                &output,
                stream,
                0,
                [rows as u32, n as u32],
                [n as u64, 1],
            )?),
        )?;
        let got = stream.clone_dtoh(&output)?;
        let mismatches = got
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        ensure!(
            mismatches > 0,
            "row0-reuse control escaped invariant linear {shape:?}"
        );
        println!(
            "PASS INVARIANT_LINEAR_CONTROL format={format} weight=[{n},{k}] row0_reuse=true bit_mismatches={mismatches}"
        );
        Ok(defects)
    }

    #[cfg(feature = "cuda")]
    fn invariant_linears(device: &Device, root: &std::path::Path) -> Result<()> {
        use crate::backend::cuda::contracts::view;
        let stream = &device.stream;
        let ops = Ops::new(&device.ctx)?;
        let mut blas = Blas::new(
            device,
            &ops,
            root,
            Rc::new(Closure::new(false, "invariant linear gate".into())),
        )?;
        blas.enable_fp8(&device.ctx)?;
        blas.bind_invariant(&device.ctx, crate::linear_plan::MAX_SKINNY_ROWS)?;
        let mut bind_first = Blas::new(
            device,
            &ops,
            root,
            Rc::new(Closure::new(false, "invariant linear gate".into())),
        )?;
        bind_first.bind_invariant(&device.ctx, crate::linear_plan::MAX_SKINNY_ROWS)?;
        bind_first.enable_fp8(&device.ctx)?;
        bind_first
            .fp8_ops()?
            .require_rows(crate::linear_plan::MAX_SKINNY_ROWS)?;
        let mut defects = 0;
        for (n, k) in [
            (8192, 2048),
            (32, 2048),
            (2048, 4096),
            (248144, 2048),
            (512, 2048),
            (2048, 512),
            (63, 2048),
            (64, 2048),
            (65, 2048),
        ] {
            {
                let values: Vec<_> = (0..n * k)
                    .map(|i| {
                        bf16::from_f32(((i * 37 + i / k * 71) % 257) as f32 / 512.0 - 128.0 / 512.0)
                    })
                    .collect();
                let weight = stream.clone_htod(&values)?;
                let weight = LinearWeightRef::Bf16(view(
                    &weight,
                    stream,
                    0,
                    [n as u32, k as u32],
                    [k as u64, 1],
                )?);
                defects += invariant_rows(device, &blas, &ops, weight, (n, k))?;
            }
            if [63, 64, 65].contains(&n) {
                continue;
            }
            {
                let codes: Vec<_> = (0..n * k)
                    .map(|i| {
                        (0x10 + (i * 37 + i / k * 71) % 80) as u8
                            | if (i / 257) & 1 == 1 { 0x80 } else { 0 }
                    })
                    .collect();
                let codes = stream.clone_htod(&codes)?;
                for layout in [
                    Fp8ScaleLayout::Block(
                        crate::fp8::Fp8BlockScale::new([128, 128], safetensors::Dtype::BF16)
                            .expect("valid BF16 block scale"),
                    ),
                    Fp8ScaleLayout::PerChannel,
                ] {
                    let [scale_rows, scale_cols] = layout.scale_shape(n as u32, k as u32);
                    let scales: Vec<_> = (0..scale_rows * scale_cols)
                        .map(|i| bf16::from_f32(2f32.powi(-7 + (i % 3) as i32)))
                        .collect();
                    let scale = stream.clone_htod(&scales)?;
                    let weight = LinearWeightRef::Fp8 {
                        codes: view(&codes, stream, 0, [n as u32, k as u32], [k as u64, 1])?,
                        scale: Fp8ScaleRef::Bf16(view(
                            &scale,
                            stream,
                            0,
                            [scale_rows as u32, scale_cols as u32],
                            [scale_cols as u64, 1],
                        )?),
                        layout,
                    };
                    let bound = match layout {
                        Fp8ScaleLayout::Block(_) => &blas,
                        Fp8ScaleLayout::PerChannel => &bind_first,
                    };
                    defects += invariant_rows(device, bound, &ops, weight, (n, k))?;
                }
            }
        }
        println!(
            "INVARIANT_LINEAR_SUMMARY shapes=9 bf16_shapes=9 fp8_shapes=6 rows=1..16 eager_graph=true defects={defects}"
        );
        ensure!(defects == 0, "invariant linear DEFECT cells={defects}");
        for k in [128, 130] {
            let n = 32;
            let values: Vec<_> = (0..n * k)
                .map(|i| {
                    bf16::from_f32(((i * 37 + i / k * 71) % 257) as f32 / 512.0 - 128.0 / 512.0)
                })
                .collect();
            let weight = stream.clone_htod(&values)?;
            let weight = LinearWeightRef::Bf16(view(
                &weight,
                stream,
                0,
                [n as u32, k as u32],
                [k as u64, 1],
            )?);
            defects += invariant_rows(device, &blas, &ops, weight, (n, k))?;
        }
        println!(
            "INVARIANT_LINEAR_EVEN_K_SUMMARY shapes=2 rows=1..16 eager_graph=true defects={defects}"
        );
        ensure!(
            defects == 0,
            "even-K invariant linear DEFECT cells={defects}"
        );
        Ok(())
    }

    #[test]
    #[ignore = "GPU window, official FP8 model, T13 and projection reference required"]
    #[cfg(feature = "cuda")]
    fn channel_projection_gpu() -> Result<()> {
        use super::super::moe::testing::view;
        use crate::fp8::{effective_weight, gemv_reference, gemv_splits};
        use cudarc::driver::sys;
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let root = PathBuf::from(
            std::env::var_os("FF_Q38_PROBE_DIR").context("FF_Q38_PROBE_DIR missing")?,
        );
        let reference_dir = PathBuf::from(
            std::env::var_os("FF_MINICPM_REFERENCE_DIR")
                .context("FF_MINICPM_REFERENCE_DIR missing")?,
        );
        let model = PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
        let spec = crate::model_spec::ModelSpec::read(&model)?;
        ensure!(
            spec.hidden == 2048
                && spec.q_width == 4096
                && spec.linear_format == crate::model_spec::LinearFormat::Fp8E4m3Channel,
            "invalid FP8 model geometry"
        );
        let checkpoint = crate::checkpoint::MappedCheckpoint::open(&model)?;
        let mut manifest = checkpoint.manifest(&spec, crate::checkpoint::LoadPolicy::TextOnly)?;
        let views = checkpoint.views()?;
        let tap_bytes = std::fs::read(reference_dir.join("fixtures/text_32_mixer.safetensors"))?;
        let taps = safetensors::SafeTensors::deserialize(&tap_bytes)?;
        let reference_bytes = std::fs::read(root.join("projection-reference.safetensors"))?;
        let references = safetensors::SafeTensors::deserialize(&reference_bytes)?;
        let device = Device::new(0)?;
        let stream = &device.stream;
        let sms = usize::try_from(
            device
                .ctx
                .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
        )?;
        let ops = Ops::new(&device.ctx)?;
        let mut blas = Blas::new(
            &device,
            &ops,
            &root,
            Rc::new(Closure::new(false, "channel FP8 projection gate".into())),
        )?;
        blas.enable_fp8(&device.ctx)?;
        let mut defects = 0;
        let mut cases = 0;
        // Reference-only BF16 shape/FP32 floors on sm89, sm86 and cross-GPU; rows1..5,8,32.
        for (op, n, k, input_name, floors) in [
            (
                "q",
                8192u32,
                2048u32,
                "layer_03_mixer_in_norm",
                [0.03125f32; 3],
            ),
            (
                "k",
                512,
                2048,
                "layer_03_mixer_in_norm",
                [0.03125, 0.015625, 0.03125],
            ),
            ("v", 512, 2048, "layer_03_mixer_in_norm", [0.015625; 3]),
            ("o", 2048, 4096, "layer_03_o_proj_in", [0.00390625; 3]),
        ] {
            let two_arm = 2.0 * floors.into_iter().fold(0.0f32, f32::max);
            let rounded = bf16::from_f32(two_arm);
            let limit =
                bf16::from_bits(rounded.to_bits() + u16::from(rounded.to_f32() < two_arm)).to_f32();
            let role = format!("self_attn.{op}_proj.weight");
            let name = format!("model.language_model.layers.3.{role}");
            let scale_name = format!("{name}_scale");
            let entry = manifest
                .entries
                .remove(&name)
                .context("projection manifest entry missing")?;
            let scale_entry = manifest
                .entries
                .remove(&scale_name)
                .context("projection scale missing")?;
            let code = views[&entry.shard].tensor(&name)?;
            let scale = views[&scale_entry.shard].tensor(&scale_name)?;
            ensure!(
                code.dtype() == safetensors::Dtype::F8_E4M3
                    && code.shape() == [n as usize, k as usize]
                    && scale.dtype() == safetensors::Dtype::BF16
                    && scale.shape() == [n as usize, 1],
                "invalid published {op} layout"
            );
            let scales = scale
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16::from_le_bytes(*b))
                .collect::<Vec<_>>();
            let host_weight = code
                .data()
                .iter()
                .enumerate()
                .map(|(i, &c)| effective_weight(c, scales[i / k as usize]))
                .collect::<Vec<_>>();
            ensure!(
                host_weight.iter().all(|v| v.is_finite()),
                "nonfinite published {op} weight"
            );
            let input = taps.tensor(input_name)?;
            ensure!(
                input.dtype() == safetensors::Dtype::BF16 && input.shape() == [32, k as usize],
                "invalid T13 projection input"
            );
            let inputs = input
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16::from_le_bytes(*b))
                .collect::<Vec<_>>();
            let host_fake = inputs
                .chunks_exact(k as usize)
                .map(crate::fp8::fake_quant_reference)
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .flat_map(|(_, _, f)| f)
                .collect::<Vec<_>>();
            let codes = stream.clone_htod(code.data())?;
            let scales = stream.clone_htod(&scales)?;
            let dequant = stream.alloc_zeros::<u8>(host_weight.len() * 2)?;
            let bytes = entry.bytes + scale_entry.bytes;
            let entries = [(name.clone(), entry), (scale_name.clone(), scale_entry)].into();
            let small_manifest = TensorManifest {
                entries,
                resident_bytes: bytes,
            };
            let dequant_plan = crate::linear_plan::LayerDequantPlan::from_manifest(
                &small_manifest,
                3,
                spec.linear_format,
            )?;
            let catalog = WeightCatalog {
                #[cfg(feature = "cuda")]
                dense: None,
                linear_format: spec.linear_format,
                tensors: [
                    (name.clone(), StoredTensor::Bytes(codes)),
                    (scale_name.clone(), StoredTensor::Bf16(scales)),
                ]
                .into(),
                manifest: small_manifest,
                bytes,
                upload_content_sha256: None,
                upload_hashed_bytes: None,
                load_wall_ms: 0.0,
                classic: None,
            };
            use cudarc::driver::DevicePtr;
            let scratch = Scratch {
                ptr: dequant.device_ptr(stream).0,
                bytes: dequant.len() as u64,
            };
            let mut plan = LayerLinearPlan::bind(&dequant_plan, &catalog, Some(&scratch), stream)?;
            plan.materialize(&blas, stream)?;
            stream.synchronize()?;
            let materialized = stream.clone_dtoh(&dequant)?;
            let weight_bad = materialized
                .iter()
                .copied()
                .ne(host_weight.iter().flat_map(|v| v.to_le_bytes()));
            println!(
                "FP8_MATERIALIZE op={op} stored_weight=[{n},{k}] mismatches_present={weight_bad} {}",
                if weight_bad { "DEFECT" } else { "PASS" }
            );
            defects += usize::from(weight_bad);
            for m in [1u32, 2, 3, 4, 5, 8, 32] {
                plan.prepare(&blas, m)?;
                // The rows above the skinny kernels run the fused MMA kernel: their cells stand
                // against an F64 oracle of the stored half, as in the fused kernel's own gate.
                let stored = device.info.arch.fp16_stored_half();
                let oracle = (m as usize > blas.fp8_ops()?.small[1].len()).then(|| {
                    let weight: Vec<bf16> = host_weight
                        .iter()
                        .map(|&value| stored_half_word(value, stored))
                        .collect();
                    let fake: Vec<bf16> = host_fake
                        .iter()
                        .map(|&value| stored_half_word(value, stored))
                        .collect();
                    channel_mma_oracle(&weight, &fake, m as usize, k as usize, stored)
                });
                let expected = if oracle.is_some() {
                    Vec::new()
                } else {
                    // Every count the codes serve takes the GEMV's order, in the parts the SM
                    // count asks for.
                    let (n, k) = (n as usize, k as usize);
                    let splits = gemv_splits(n, k, sms);
                    (0..m as usize)
                        .map(|row| {
                            gemv_reference(
                                &host_weight,
                                &host_fake[row * k..(row + 1) * k],
                                k,
                                splits,
                            )
                        })
                        .collect::<Result<Vec<_>>>()?
                        .concat()
                };
                let torch = references.tensor(&format!("{op}_bf16_rows{m}"))?;
                ensure!(
                    torch.dtype() == safetensors::Dtype::BF16
                        && torch.shape() == [m as usize, n as usize],
                    "invalid torch projection reference"
                );
                let torch = torch
                    .data()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| bf16::from_le_bytes(*b))
                    .collect::<Vec<_>>();
                for graph in [false, true] {
                    let x = stream.clone_htod(&inputs[..m as usize * k as usize])?;
                    let y = stream.alloc_zeros::<bf16>(m as usize * n as usize)?;
                    let x_view = view(&x, stream, [m, k], [u64::from(k), 1])?;
                    let y_view = view(&y, stream, [m, n], [u64::from(n), 1])?;
                    device.finish_upload()?;
                    let execute = || -> Result<()> {
                        blas.fp8_ops()?
                            .fake_quant(stream, &mut TensorMut(x_view), None)?;
                        plan.run(
                            &blas,
                            &role,
                            if m == 1 {
                                ExecutionPhase::Decode
                            } else {
                                ExecutionPhase::Prefill
                            },
                            x_view,
                            &mut TensorMut(y_view),
                        )
                    };
                    if graph {
                        stream.begin_capture(
                            sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                        )?;
                        let run = execute();
                        let captured = stream.end_capture(sys::CUgraphInstantiate_flags(0));
                        run?;
                        captured?.context("empty FP8 projection graph")?.launch()?;
                    } else {
                        execute()?;
                    }
                    stream.synchronize()?;
                    let got = stream.clone_dtoh(&y)?;
                    let (bit_bad, cells_out_of_bound) = match &oracle {
                        Some(oracle) => {
                            let mut out_of_bound = 0usize;
                            let output_unit = stored_half_unit(stored);
                            for (r, row) in got.chunks_exact(n as usize).enumerate() {
                                for (c, &value) in row.iter().enumerate() {
                                    let (sum, abs_sum) = oracle[c * m as usize + r];
                                    out_of_bound += usize::from(fused_cell_out_of_bound(
                                        stored_half_value(value, stored),
                                        sum,
                                        abs_sum,
                                        output_unit,
                                    ));
                                }
                            }
                            (0, out_of_bound)
                        }
                        None => (
                            crate::verify::bit_mismatches(
                                &format!("fp8.{op}.bits"),
                                &got,
                                &expected,
                            )?,
                            0,
                        ),
                    };
                    let (max_abs, _) =
                        crate::verify::max_abs_rmse(&format!("fp8.{op}.torch"), &got, &torch)?;
                    let mut bad =
                        bit_bad > 0 || cells_out_of_bound > 0 || max_abs > f64::from(limit);
                    if op == "o" {
                        let tap = taps.tensor("layer_03_mixer_out")?;
                        ensure!(
                            tap.dtype() == safetensors::Dtype::BF16
                                && tap.shape() == [32, n as usize],
                            "invalid T13 o output tap"
                        );
                        let tap: Vec<bf16> = tap
                            .data()
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|b| bf16::from_le_bytes(*b))
                            .collect();
                        let (max_t13, _) =
                            crate::verify::max_abs_rmse("fp8.o.t13", &got, &tap[..got.len()])?;
                        bad |= max_t13 > f64::from(limit);
                        println!(
                            "FP8_T13_O rows={m} graph={graph} max_abs={max_t13} limit={limit}"
                        );
                    }
                    println!(
                        "FP8_PROJECTION op={op} stored_weight=[{n},{k}] scale=[{n},1] rows={m} graph={graph} bit_mismatches={bit_bad} cells_out_of_bound={cells_out_of_bound} torch_max_abs={max_abs} limit={limit} {}",
                        if bad { "DEFECT" } else { "PASS" }
                    );
                    defects += usize::from(bad);
                    cases += 1;
                }
            }
        }
        println!("FP8_PROJECTION_SUMMARY cases={cases} defects={defects}");
        ensure!(defects == 0, "FP8 projection DEFECT cases={defects}");
        Ok(())
    }

    /// Words whose bits differ from `want`.
    #[cfg(feature = "cuda")]
    fn differing_words(got: &[bf16], want: &[u32]) -> usize {
        got.iter()
            .zip(want)
            .filter(|(got, want)| u32::from(got.to_bits()) != **want)
            .count()
    }

    /// The F16 store fault of an fp8_linear module instance: its four bytes, cleared when `clear` is set.
    #[cfg(feature = "cuda")]
    fn stored_half_fault(
        stream: &Arc<CudaStream>,
        module: &Arc<crate::backend::gpu::CudaModule>,
        clear: bool,
    ) -> Result<[u8; 4]> {
        let mut symbol = module.get_global("ff_fp16_store_fault", stream)?;
        let bytes = stream.clone_dtoh(&symbol)?;
        if clear {
            stream.memcpy_htod(&[0u8; 4], &mut symbol)?;
        }
        bytes.try_into().map_err(|bytes: Vec<u8>| {
            anyhow::anyhow!("the fault symbol holds {} bytes, not 4", bytes.len())
        })
    }

    /// The bits of `value` stored as F16.
    #[cfg(feature = "cuda")]
    fn f16_bits(value: f32) -> u32 {
        u32::from(half::f16::from_f32(value).to_bits())
    }

    #[test]
    #[ignore = "GPU window required; the per-channel kernels' F16 forms against the F32 reference"]
    #[cfg(feature = "cuda")]
    fn channel_stored_half_gpu() -> Result<()> {
        use super::super::moe::testing::view;
        use crate::fp8::{effective_weight, fake_quant_reference, gemv_reference_f32, gemv_splits};
        use cudarc::driver::sys::CUdevice_attribute;
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let device = Device::new(0)?;
        unsafe {
            device.ctx.disable_event_tracking();
        }
        let stream = &device.stream;
        let sms = usize::try_from(
            device
                .ctx
                .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
        )?;
        let rows = crate::linear_plan::MAX_SKINNY_ROWS;
        let published = Fp8Ops::in_half(&device.ctx, rows, false)?;
        let stored = Fp8Ops::in_half(&device.ctx, rows, true)?;
        let mut bits = 0x243f_6a88_85a3_08d3u64;
        let mut next = move || {
            bits ^= bits << 13;
            bits ^= bits >> 7;
            bits ^= bits << 17;
            bits
        };
        let mut defects = 0usize;
        let mut controls = 0usize;
        for (op, n, k) in [
            ("q", 8192usize, 2048usize),
            ("k", 512, 2048),
            ("o", 2048, 4096),
            ("down", 2048, 512),
        ] {
            let codes: Vec<u8> = (0..n * k)
                .map(|_| (next() % 127) as u8 | ((next() & 1) as u8) << 7)
                .collect();
            // Each scale has eight significant bits, so a code times a scale does round in BF16.
            let scales: Vec<bf16> = (0..n)
                .map(|row| bf16::from_f32((128 + row % 64) as f32 * 2f32.powi(-15)))
                .collect();
            let inputs: Vec<bf16> = (0..rows * k)
                .map(|_| bf16::from_f32((next() % 2001) as f32 / 250.0 - 4.0))
                .collect();
            let halves: Vec<bf16> = inputs
                .iter()
                .map(|value| bf16::from_bits(half::f16::from_f32(value.to_f32()).to_bits()))
                .collect();
            let weight: Vec<bf16> = codes
                .chunks(k)
                .zip(&scales)
                .flat_map(|(row, scale)| {
                    row.iter().map(move |&code| effective_weight(code, *scale))
                })
                .collect();
            let codes = stream.clone_htod(&codes)?;
            let scales = stream.clone_htod(&scales)?;
            let codes_view = || view(&codes, stream, [n as u32, k as u32], [k as u64, 1]);
            let scale_view = || -> Result<Fp8ScaleRef> {
                Ok(Fp8ScaleRef::Bf16(view(
                    &scales,
                    stream,
                    [n as u32, 1],
                    [1, 1],
                )?))
            };
            let wants = [
                (
                    &published,
                    weight
                        .iter()
                        .map(|value| u32::from(value.to_bits()))
                        .collect::<Vec<_>>(),
                ),
                (
                    &stored,
                    weight
                        .iter()
                        .map(|value| f16_bits(value.to_f32()))
                        .collect(),
                ),
            ];
            for (ops, want) in wants {
                let out = stream.alloc_zeros::<bf16>(n * k)?;
                ops.materialize(
                    stream,
                    codes_view()?,
                    scale_view()?,
                    Fp8ScaleLayout::PerChannel,
                    &mut TensorMut(view(&out, stream, [n as u32, k as u32], [k as u64, 1])?),
                )?;
                let got = stream.clone_dtoh(&out)?;
                let bad = differing_words(&got, &want);
                println!("FP8_STORED_HALF op={op} form=dequant bits_bad={bad}");
                defects += bad;
            }
            let x = stream.clone_htod(&inputs)?;
            let x_halves = stream.clone_htod(&halves)?;
            let project = |ops: &Fp8Ops, x: &CudaSlice<bf16>, m: usize| -> Result<Vec<bf16>> {
                let y = stream.alloc_zeros::<bf16>(m * n)?;
                ops.small_gemm(
                    stream,
                    codes_view()?,
                    scale_view()?,
                    Fp8ScaleLayout::PerChannel,
                    view(x, stream, [m as u32, k as u32], [k as u64, 1])?,
                    &mut TensorMut(view(&y, stream, [m as u32, n as u32], [n as u64, 1])?),
                )?;
                Ok(stream.clone_dtoh(&y)?)
            };
            for m in 1..=rows {
                // Every row count takes the GEMV's order, in the parts the device's SM count asks
                // for.
                let splits = gemv_splits(n, k, sms);
                let reference = (0..m)
                    .map(|row| {
                        gemv_reference_f32(&weight, &inputs[row * k..(row + 1) * k], k, splits)
                    })
                    .collect::<Result<Vec<_>>>()?
                    .concat();
                let (want_bf16, want_f16): (Vec<u32>, Vec<u32>) = reference
                    .iter()
                    .map(|sum| (u32::from(bf16::from_f32(*sum).to_bits()), f16_bits(*sum)))
                    .unzip();
                let bad = differing_words(&project(&published, &x, m)?, &want_bf16);
                let stored_bad = differing_words(&project(&stored, &x_halves, m)?, &want_f16);
                let control = differing_words(&project(&published, &x_halves, m)?, &want_bf16);
                println!(
                    "FP8_STORED_HALF op={op} rows={m} form={} splits={splits} published_bits_bad={bad} f16_bits_bad={stored_bad} control_bits_bad={control}",
                    if m == 1 { "gemv" } else { "skinny" }
                );
                defects += bad + stored_bad;
                controls += usize::from(control == 0);
            }
            // One row in four parts on every shape whose parts are whole tiles, each form twice on
            // its own workspace of exactly the split's size: the kernel clears its own counts.
            if k.is_multiple_of(2048) {
                let reference = gemv_reference_f32(&weight, &inputs[..k], k, 4)?;
                let (want_bf16, want_f16): (Vec<u32>, Vec<u32>) = reference
                    .iter()
                    .map(|sum| (u32::from(bf16::from_f32(*sum).to_bits()), f16_bits(*sum)))
                    .unzip();
                let mut forced = [
                    Fp8Ops::in_half(&device.ctx, rows, false)?,
                    Fp8Ops::in_half(&device.ctx, rows, true)?,
                ];
                for ops in &mut forced {
                    ops.split_forced = true;
                    ops.parts = (
                        stream.alloc_zeros::<f32>(4 * n)?,
                        stream.alloc_zeros::<u32>(n)?,
                    );
                }
                let (mut bad, mut stored_bad, mut control) = (0, 0, 0);
                for _ in 0..2 {
                    bad += differing_words(&project(&forced[0], &x, 1)?, &want_bf16);
                    stored_bad += differing_words(&project(&forced[1], &x_halves, 1)?, &want_f16);
                    control = differing_words(&project(&forced[0], &x_halves, 1)?, &want_bf16);
                }
                println!(
                    "FP8_STORED_HALF op={op} rows=1 form=split4 runs=2 published_bits_bad={bad} f16_bits_bad={stored_bad} control_bits_bad={control}"
                );
                defects += bad + stored_bad;
                controls += usize::from(control == 0);
            }
            // The GEMV alone on two more shapes: three tiles a part of a split row, and a row whose
            // columns are not whole tiles.
            for (n, k) in [(128usize, 6144usize), (320, 640)] {
                let codes: Vec<u8> = (0..n * k)
                    .map(|_| (next() % 127) as u8 | ((next() & 1) as u8) << 7)
                    .collect();
                let scales: Vec<bf16> = (0..n)
                    .map(|row| bf16::from_f32((128 + row % 64) as f32 * 2f32.powi(-15)))
                    .collect();
                let inputs: Vec<bf16> = (0..k)
                    .map(|_| bf16::from_f32((next() % 2001) as f32 / 250.0 - 4.0))
                    .collect();
                let halves: Vec<bf16> = inputs
                    .iter()
                    .map(|value| bf16::from_bits(half::f16::from_f32(value.to_f32()).to_bits()))
                    .collect();
                let weight: Vec<bf16> = codes
                    .chunks(k)
                    .zip(&scales)
                    .flat_map(|(row, scale)| {
                        row.iter().map(move |&code| effective_weight(code, *scale))
                    })
                    .collect();
                let splits = gemv_splits(n, k, sms);
                let reference = gemv_reference_f32(&weight, &inputs, k, splits)?;
                let want_bf16: Vec<u32> = reference
                    .iter()
                    .map(|sum| u32::from(bf16::from_f32(*sum).to_bits()))
                    .collect();
                let want_f16: Vec<u32> = reference.iter().map(|sum| f16_bits(*sum)).collect();
                let codes = stream.clone_htod(&codes)?;
                let scales = stream.clone_htod(&scales)?;
                let x = stream.clone_htod(&inputs)?;
                let x_halves = stream.clone_htod(&halves)?;
                let project = |ops: &Fp8Ops, x: &CudaSlice<bf16>| -> Result<Vec<bf16>> {
                    let y = stream.alloc_zeros::<bf16>(n)?;
                    ops.small_gemm(
                        stream,
                        view(&codes, stream, [n as u32, k as u32], [k as u64, 1])?,
                        Fp8ScaleRef::Bf16(view(&scales, stream, [n as u32, 1], [1, 1])?),
                        Fp8ScaleLayout::PerChannel,
                        view(x, stream, [1, k as u32], [k as u64, 1])?,
                        &mut TensorMut(view(&y, stream, [1, n as u32], [n as u64, 1])?),
                    )?;
                    Ok(stream.clone_dtoh(&y)?)
                };
                let bad = differing_words(&project(&published, &x)?, &want_bf16);
                let stored_bad = differing_words(&project(&stored, &x_halves)?, &want_f16);
                let control = differing_words(&project(&published, &x_halves)?, &want_bf16);
                println!(
                    "FP8_STORED_HALF op=gemv_only n={n} k={k} splits={splits} published_bits_bad={bad} f16_bits_bad={stored_bad} control_bits_bad={control}"
                );
                defects += bad + stored_bad;
                controls += usize::from(control == 0);
            }
            // The quantized row is the BF16-rounded product, stored in the device's half.
            let mut want_bf16 = Vec::with_capacity(rows * k);
            let mut want_f16 = Vec::with_capacity(rows * k);
            for input in inputs.chunks_exact(k) {
                let fake = fake_quant_reference(input)?.2;
                want_bf16.extend(fake.iter().map(|value| u32::from(value.to_bits())));
                want_f16.extend(fake.iter().map(|value| f16_bits(value.to_f32())));
            }
            let quantize = |ops: &Fp8Ops, values: &[bf16]| -> Result<Vec<bf16>> {
                let x = stream.clone_htod(values)?;
                ops.fake_quant(
                    stream,
                    &mut TensorMut(view(&x, stream, [rows as u32, k as u32], [k as u64, 1])?),
                    None,
                )?;
                Ok(stream.clone_dtoh(&x)?)
            };
            let bad = differing_words(&quantize(&published, &inputs)?, &want_bf16);
            let stored_bad = differing_words(&quantize(&stored, &halves)?, &want_f16);
            let control = differing_words(&quantize(&published, &halves)?, &want_bf16);
            println!(
                "FP8_STORED_HALF op={op} form=fake_quant published_bits_bad={bad} f16_bits_bad={stored_bad} control_bits_bad={control}"
            );
            defects += bad + stored_bad;
            controls += usize::from(control == 0);
        }
        // A stored value outside the F16 range latches the store fault of the module instance the F16
        // kernels were loaded from; each read clears it.
        let (n, k) = (512usize, 2048usize);
        let codes = stream.clone_htod(&vec![0x38u8; n * k])?;
        let one = bf16::from_bits(half::f16::from_f32(1.0).to_bits());
        let x = stream.clone_htod(&vec![one; 2 * k])?;
        for (form, count, scale, latched) in [
            ("dequant", 0usize, 2f32.powi(20), true),
            ("gemv", 1, 2f32.powi(20), true),
            ("skinny", 2, 2f32.powi(20), true),
            ("dequant", 0, 1.0, false),
            ("gemv", 1, 1.0, false),
            ("skinny", 2, 1.0, false),
        ] {
            let mut values = vec![bf16::from_f32(1.0); n];
            values[0] = bf16::from_f32(scale);
            let scales = stream.clone_htod(&values)?;
            let codes = view(&codes, stream, [n as u32, k as u32], [k as u64, 1])?;
            let scales = Fp8ScaleRef::Bf16(view(&scales, stream, [n as u32, 1], [1, 1])?);
            if count == 0 {
                let out = stream.alloc_zeros::<bf16>(n * k)?;
                stored.materialize(
                    stream,
                    codes,
                    scales,
                    Fp8ScaleLayout::PerChannel,
                    &mut TensorMut(view(&out, stream, [n as u32, k as u32], [k as u64, 1])?),
                )?;
            } else {
                let y = stream.alloc_zeros::<bf16>(count * n)?;
                stored.small_gemm(
                    stream,
                    codes,
                    scales,
                    Fp8ScaleLayout::PerChannel,
                    view(&x, stream, [count as u32, k as u32], [k as u64, 1])?,
                    &mut TensorMut(view(&y, stream, [count as u32, n as u32], [n as u64, 1])?),
                )?;
            }
            let fault = stored_half_fault(stream, &stored.module, true)?;
            let set = fault != [0u8; 4];
            println!("FP8_STORED_HALF op=fault form={form} scale={scale} latched={set}");
            defects += usize::from(set != latched);
        }
        // A forced four-way split refuses a row whose columns are not a multiple of four.
        let (n, k) = (2usize, 6usize);
        let codes = stream.clone_htod(&vec![0x38u8; n * k])?;
        let scales = stream.clone_htod(&vec![bf16::from_f32(1.0); n])?;
        let inputs = stream.clone_htod(&vec![bf16::from_f32(0.5); k])?;
        let mut forced = Fp8Ops::in_half(&device.ctx, rows, true)?;
        forced.split_forced = true;
        let y = stream.alloc_zeros::<bf16>(n)?;
        let refused = forced
            .small_gemm(
                stream,
                view(&codes, stream, [n as u32, k as u32], [k as u64, 1])?,
                Fp8ScaleRef::Bf16(view(&scales, stream, [n as u32, 1], [1, 1])?),
                Fp8ScaleLayout::PerChannel,
                view(&inputs, stream, [1, k as u32], [k as u64, 1])?,
                &mut TensorMut(view(&y, stream, [1, n as u32], [n as u64, 1])?),
            )
            .err()
            .map(|error| error.to_string());
        println!("FP8_STORED_HALF op=split_refused n={n} k={k} refused={refused:?}");
        defects += usize::from(
            !refused
                .as_deref()
                .is_some_and(|message| message.contains("divisible by 4")),
        );
        let failed = defects > 0 || controls > 0;
        println!(
            "{} fp8_stored_half shapes=4 gemv_shapes=2 rows={rows} forms=dequant,gemv,split4,skinny,fake_quant,fault,split_refused defects={defects} controls_failed={controls}",
            if failed { "DEFECT" } else { "PASS" }
        );
        ensure!(
            defects == 0 && controls == 0,
            "DEFECT stored-half forms: {defects} words differ from the F32 reference or faults not latched, {controls} controls failed"
        );
        Ok(())
    }

    /// An engine of 16 rows loads the block list and the per-channel skinny list whole. A per-channel
    /// weight takes the GEMV for one row, a skinny kernel up to the rows of the operator's table, the
    /// fused kernel above them up to its plan's last row, and is refused by name one row past it.
    #[test]
    #[ignore = "GPU window required; the per-channel direct bound"]
    #[cfg(feature = "cuda")]
    fn per_channel_rows_stop_at_the_direct_bound() -> Result<()> {
        use super::super::moe::testing::view;
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let device = Device::new(0)?;
        unsafe {
            device.ctx.disable_event_tracking();
        }
        let stream = &device.stream;
        let ops = Fp8Ops::for_rows(&device.ctx, crate::linear_plan::MAX_SKINNY_ROWS)?;
        let (block_rows, channel_rows) = (ops.small[0].len(), ops.small[1].len());
        ops.require_rows(crate::linear_plan::MAX_SKINNY_ROWS)?;
        let direct = ops.channel_direct_rows();
        let (n, k) = (512usize, 2048usize);
        let past = direct + 1;
        let codes = stream.clone_htod(&vec![0x38u8; n * k])?;
        let scales = stream.clone_htod(&vec![bf16::from_f32(1.0); n])?;
        let inputs = stream.clone_htod(&vec![bf16::from_f32(0.5); past * k])?;
        let project = |rows: usize| -> Result<()> {
            let y = stream.alloc_zeros::<bf16>(rows * n)?;
            ops.small_gemm(
                stream,
                view(&codes, stream, [n as u32, k as u32], [k as u64, 1])?,
                Fp8ScaleRef::Bf16(view(&scales, stream, [n as u32, 1], [1, 1])?),
                Fp8ScaleLayout::PerChannel,
                view(&inputs, stream, [rows as u32, k as u32], [k as u64, 1])?,
                &mut TensorMut(view(&y, stream, [rows as u32, n as u32], [n as u64, 1])?),
            )
        };
        let one = project(1).is_ok();
        let bound = project(crate::linear_plan::MAX_SKINNY_ROWS).is_ok();
        let fused_rows_launched = (crate::linear_plan::MAX_SKINNY_ROWS + 1..=direct)
            .filter(|rows| project(*rows).is_err())
            .count();
        let refused = project(past).err().map(|error| error.to_string());
        stream.synchronize()?;
        // A layer of one per-channel projection with sixteen invariant rows bound: no row within
        // the direct bound materializes, the first row above it does.
        let cuda_ops = Ops::new(&device.ctx)?;
        let mut blas = Blas::new(
            &device,
            &cuda_ops,
            &std::env::temp_dir(),
            Rc::new(Closure::new(false, "per-channel direct bound".into())),
        )?;
        blas.enable_fp8(&device.ctx)?;
        blas.bind_invariant(&device.ctx, crate::linear_plan::MAX_SKINNY_ROWS)?;
        let arena = stream.alloc_zeros::<bf16>(n * k)?;
        let weight = LinearWeightRef::Fp8 {
            codes: view(&codes, stream, [n as u32, k as u32], [k as u64, 1])?,
            scale: Fp8ScaleRef::Bf16(view(&scales, stream, [n as u32, 1], [1, 1])?),
            layout: Fp8ScaleLayout::PerChannel,
        };
        let layer = LayerLinearPlan {
            projections: [(
                "projection.weight".to_owned(),
                BoundProjection {
                    resident: weight,
                    prefill: Some(view(&arena, stream, [n as u32, k as u32], [k as u64, 1])?),
                    native: Default::default(),
                    invariant_rows: crate::linear_plan::MAX_SKINNY_ROWS,
                },
            )]
            .into(),
            materialize: vec![(
                weight,
                TensorMut(view(&arena, stream, [n as u32, k as u32], [k as u64, 1])?),
            )],
        };
        let materialized_within = (1..=direct)
            .filter(|rows| layer.materializes_at(&blas, *rows).unwrap_or(true))
            .count();
        let materialized_above = layer.materializes_at(&blas, past)?;
        println!(
            "FP8_CHANNEL_BOUND block_rows={block_rows} channel_rows={channel_rows} direct_rows={direct} one_row_launched={one} bound_rows_launched={bound} fused_rows_failed={fused_rows_launched} refused={refused:?} materialized_within={materialized_within} materialized_above={materialized_above}"
        );
        ensure!(
            block_rows == crate::linear_plan::MAX_SKINNY_ROWS,
            "the block list holds {block_rows} rows"
        );
        ensure!(
            channel_rows == crate::linear_plan::MAX_SKINNY_ROWS,
            "the per-channel list holds {channel_rows} rows"
        );
        ensure!(
            one && bound && fused_rows_launched == 0,
            "the per-channel rows within the bound did not launch: one={one} bound={bound} fused rows failed={fused_rows_launched}"
        );
        ensure!(
            refused
                .as_deref()
                .is_some_and(|message| message.contains(&format!(
                    "per-channel FP8 rows={past} exceed the direct bound {direct}"
                ))),
            "{past} rows were not refused by name: {refused:?}"
        );
        ensure!(
            materialized_within == 0 && materialized_above,
            "rows within the direct bound that materialize: {materialized_within}; the first row above it materializes: {materialized_above}"
        );
        // A per-channel FP8 layer bound without a materialization arena serves rows up to the
        // direct bound on its codes and refuses direct + 1 by name.
        let role = "self_attn.q_proj.weight";
        let name = format!("model.layers.0.{role}");
        let scale_name = format!("model.layers.0.{role}_scale");
        let code_bytes = n * k;
        let scale_bytes = n * std::mem::size_of::<bf16>();
        let manifest = TensorManifest {
            entries: [
                (
                    name.clone(),
                    TensorEntry {
                        dtype: safetensors::Dtype::F8_E4M3,
                        shape: vec![n, k],
                        shard: "synthetic.safetensors".into(),
                        bytes: code_bytes,
                        load: true,
                        data_start: 0,
                        data_offsets: [0, code_bytes as u64],
                        scope: TensorScope::Text,
                        layer: Some(0),
                        role: role.into(),
                        scale_name: Some(scale_name.clone()),
                        quant: None,
                        swap_halves: false,
                    },
                ),
                (
                    scale_name.clone(),
                    TensorEntry {
                        dtype: safetensors::Dtype::BF16,
                        shape: vec![n, 1],
                        shard: "synthetic.safetensors".into(),
                        bytes: scale_bytes,
                        load: true,
                        data_start: 0,
                        data_offsets: [0, scale_bytes as u64],
                        scope: TensorScope::Text,
                        layer: Some(0),
                        role: format!("{role}_scale"),
                        scale_name: None,
                        quant: None,
                        swap_halves: false,
                    },
                ),
            ]
            .into(),
            resident_bytes: code_bytes + scale_bytes,
        };
        let dequant_plan = crate::linear_plan::LayerDequantPlan::from_manifest(
            &manifest,
            0,
            crate::model_spec::LinearFormat::Fp8E4m3Channel,
        )?;
        let catalog = WeightCatalog {
            #[cfg(feature = "cuda")]
            dense: None,
            linear_format: crate::model_spec::LinearFormat::Fp8E4m3Channel,
            tensors: [
                (name, StoredTensor::Bytes(codes)),
                (scale_name, StoredTensor::Bf16(scales)),
            ]
            .into(),
            manifest,
            bytes: code_bytes + scale_bytes,
            upload_content_sha256: None,
            upload_hashed_bytes: None,
            load_wall_ms: 0.0,
            classic: None,
        };
        let elided = LayerLinearPlan::bind(&dequant_plan, &catalog, None, stream)?;
        ensure!(
            elided.materialize.is_empty()
                && !elided.materializes_at(&blas, direct)?
                && !elided.materializes_at(&blas, past)?,
            "arena-elided per-channel layer must carry no materialization entries"
        );
        elided.prepare_native(blas.fp8_ops()?, stream, direct as u32)?;
        elided.prepare(&blas, direct as u32)?;
        for rows in [1usize, direct] {
            let y = stream.alloc_zeros::<bf16>(rows * n)?;
            elided.run(
                &blas,
                role,
                ExecutionPhase::Prefill,
                view(&inputs, stream, [rows as u32, k as u32], [k as u64, 1])?,
                &mut TensorMut(view(&y, stream, [rows as u32, n as u32], [n as u64, 1])?),
            )?;
        }
        let y_past = stream.alloc_zeros::<bf16>(past * n)?;
        let elided_refused = elided
            .run(
                &blas,
                role,
                ExecutionPhase::Prefill,
                view(&inputs, stream, [past as u32, k as u32], [k as u64, 1])?,
                &mut TensorMut(view(
                    &y_past,
                    stream,
                    [past as u32, n as u32],
                    [n as u64, 1],
                )?),
            )
            .err()
            .map(|error| error.to_string());
        ensure!(
            elided_refused
                .as_deref()
                .is_some_and(|message| message.contains("no materialization arena")),
            "arena-elided per-channel layer did not refuse {past} rows: {elided_refused:?}"
        );
        // Fused per-channel MMA loads only for the device's matching half: BF16 on sm_80+, F16 on sm_75.
        let sm = super::super::cubin::capability(&device.ctx)?;
        let published_ops = Fp8Ops::in_half(&device.ctx, 5, false)?;
        let stored_ops = Fp8Ops::in_half(&device.ctx, 5, true)?;
        ensure!(
            published_ops.channel_mma.is_some() == (sm >= 80)
                && stored_ops.channel_mma.is_some() == (sm == 75),
            "fused per-channel MMA mismatch on sm={sm}: published={} stored={}",
            published_ops.channel_mma.is_some(),
            stored_ops.channel_mma.is_some()
        );
        if sm >= 80 {
            ensure!(
                stored_ops.channel_direct_rows() == 5,
                "stored-half ops on sm={sm} reported direct bound {}",
                stored_ops.channel_direct_rows()
            );
        } else if sm == 75 {
            ensure!(
                published_ops.channel_direct_rows() == 5,
                "published ops on sm={sm} reported direct bound {}",
                published_ops.channel_direct_rows()
            );
        }
        Ok(())
    }

    /// The rounding of the device's stored half: 2^-11 in F16, 2^-8 in BF16.
    #[cfg(feature = "cuda")]
    fn stored_half_unit(stored: bool) -> f64 {
        if stored {
            2f64.powi(-11)
        } else {
            2f64.powi(-8)
        }
    }

    /// `value` as a word of the device's stored half: F16 below sm_80, where `stored` is set, and
    /// BF16 from sm_80 on.
    #[cfg(feature = "cuda")]
    fn stored_half_word(value: bf16, stored: bool) -> bf16 {
        if stored {
            bf16::from_bits(half::f16::from_f32(value.to_f32()).to_bits())
        } else {
            value
        }
    }

    /// `word` of the device's stored half as F64.
    #[cfg(feature = "cuda")]
    fn stored_half_value(word: bf16, stored: bool) -> f64 {
        if stored {
            f64::from(half::f16::from_bits(word.to_bits()).to_f32())
        } else {
            f64::from(word.to_f32())
        }
    }

    /// Whether a cell of the fused kernel lies outside its bound: an error beyond the absolute sum
    /// of its products times 2^-14 and the sum's magnitude times `output_unit`, the rounding of the
    /// stored half.
    #[cfg(feature = "cuda")]
    fn fused_cell_out_of_bound(value: f64, sum: f64, abs_sum: f64, output_unit: f64) -> bool {
        let error = (value - sum).abs();
        !error.is_finite() || error > abs_sum * 2f64.powi(-14) + sum.abs() * output_unit
    }

    /// F64 sums of `rows` activation rows with the weights `[n, k]`, each beside the absolute sum of
    /// its products: `[(sum, abs_sum)]` in `[n, rows]` order. Every word is a BF16, or an F16 when
    /// `stored` is set.
    #[cfg(feature = "cuda")]
    fn channel_mma_oracle(
        weight: &[bf16],
        x: &[bf16],
        rows: usize,
        k: usize,
        stored: bool,
    ) -> Vec<(f64, f64)> {
        let word = |value: bf16| -> f32 {
            if stored {
                half::f16::from_bits(value.to_bits()).to_f32()
            } else {
                value.to_f32()
            }
        };
        let lanes = std::thread::available_parallelism().map_or(1, usize::from);
        let per = (weight.len() / k).div_ceil(lanes);
        std::thread::scope(|scope| {
            let parts: Vec<_> = weight
                .chunks(per * k)
                .map(|part| {
                    scope.spawn(move || {
                        part.chunks_exact(k)
                            .flat_map(|row| {
                                (0..rows).map(move |r| {
                                    let input = &x[r * k..r * k + k];
                                    let mut sum = 0.0f64;
                                    let mut abs_sum = 0.0f64;
                                    for (column, &value) in row.iter().enumerate() {
                                        let product =
                                            f64::from(word(value)) * f64::from(word(input[column]));
                                        sum += product;
                                        abs_sum += product.abs();
                                    }
                                    (sum, abs_sum)
                                })
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            parts
                .into_iter()
                .flat_map(|part| part.join().expect("an oracle thread panicked"))
                .collect()
        })
    }

    /// The per-channel rows of `Fp8Ops::small_gemm` against an F64 oracle: one row on the GEMV, the rows
    /// of the operator's skinny table on the skinny kernels, the rows above them up to the plan's last row
    /// on the fused MMA kernel, eager and captured, and the Blas dispatcher on the first row above the
    /// table, 65 and the last row. The stored half of the device holds the
    /// activations, the weights and the output: BF16 from sm80 on, F16 below. A cell's error is bounded by
    /// `abs_sum * 2^-14 + |sum| * 2^-8`, or `2^-11` in the F16 form: at most 512 k16 steps of F32
    /// accumulation, then the rounding of the stored output. On sm75, where the fused kernel reads its
    /// weights from a table a row, a scale that overflows the unused codes of a row latches no fault,
    /// and a NaN code or an overflowing code in a weight stores NaN and latches it.
    #[test]
    #[ignore = "GPU window required; the fused per-channel MMA kernels"]
    #[cfg(feature = "cuda")]
    fn channel_mma_gpu() -> Result<()> {
        use super::super::moe::testing::view;
        use crate::fp8::effective_weight;
        use cudarc::driver::sys;
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let root = std::env::temp_dir().join(format!("ff-fp8-channel-mma-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root)?;
        let result = (|| -> Result<()> {
            let device = Device::new(0)?;
            unsafe {
                device.ctx.disable_event_tracking();
            }
            let stream = &device.stream;
            let ops = Ops::new(&device.ctx)?;
            let mut blas = Blas::new(
                &device,
                &ops,
                &root,
                Rc::new(Closure::new(false, "fused per-channel MMA gate".into())),
            )?;
            blas.enable_fp8(&device.ctx)?;
            let fp8 = blas.fp8_ops()?;
            let plan = &fp8
                .channel_mma
                .as_ref()
                .context("the fused per-channel MMA kernels are not loaded")?
                .plan;
            let direct = fp8.channel_direct_rows();
            ensure!(
                direct == plan.direct_rows() && direct > crate::linear_plan::MAX_SKINNY_ROWS,
                "the per-channel direct bound {direct} does not come from a loaded fused kernel"
            );
            // The stored half of the device holds the activations, the weights and the output: BF16 on
            // sm80 and later, F16 below. `output_unit` is its rounding.
            let stored = device.info.arch.fp16_stored_half();
            let output_unit = stored_half_unit(stored);
            let stored_half = |value: bf16| stored_half_word(value, stored);
            let output_value = |word: bf16| stored_half_value(word, stored);
            let out_of_bound = |value: f64, sum: f64, abs_sum: f64| {
                fused_cell_out_of_bound(value, sum, abs_sum, output_unit)
            };
            println!(
                "PASS FP8_CHANNEL_MMA_PLAN sm={} sms={} clock_khz={} memory_bytes_per_second={} ridge_flops_per_byte={} efficiency={} m_max={} direct_rows={}",
                plan.sm,
                plan.sms,
                plan.clock_khz,
                plan.memory_bytes_per_second,
                plan.ridge_flops_per_byte,
                plan.efficiency,
                plan.m_max,
                direct
            );
            let mut bits = 0x243f_6a88_85a3_08d3u64;
            let mut next = move || {
                bits ^= bits << 13;
                bits ^= bits >> 7;
                bits ^= bits << 17;
                bits
            };
            let mut defects = 0usize;
            let mut cells = 0usize;
            let mut worst = 0.0f64;
            // The four production projections; then a tail of N, a tail of K (16 modulo 32), and both
            // tails on the smallest extents.
            for (name, n, k) in [
                ("q", 8192usize, 2048usize),
                ("k", 512, 2048),
                ("o", 2048, 4096),
                ("down", 2048, 512),
                ("n_tail", 1000, 2048),
                ("k_tail", 512, 2064),
                ("both_tails", 100, 16),
            ] {
                let codes: Vec<u8> = (0..n * k)
                    .map(|_| (next() % 127) as u8 | ((next() & 1) as u8) << 7)
                    .collect();
                // A scale has eight significant bits, so a code times its scale does round in BF16, and
                // neighbouring rows differ by at least a third.
                let scales: Vec<bf16> = (0..n)
                    .map(|row| {
                        bf16::from_f32(
                            (128 + 56 * (row % 2) + (row % 61) % 8) as f32 * 2f32.powi(-15),
                        )
                    })
                    .collect();
                let inputs: Vec<bf16> = (0..direct * k)
                    .map(|_| stored_half(bf16::from_f32((next() % 2001) as f32 / 250.0 - 4.0)))
                    .collect();
                let weight: Vec<bf16> = codes
                    .chunks(k)
                    .zip(&scales)
                    .flat_map(|(row, scale)| {
                        row.iter()
                            .map(move |&code| stored_half(effective_weight(code, *scale)))
                    })
                    .collect();
                let oracle = channel_mma_oracle(&weight, &inputs, direct, k, stored);
                let codes = stream.clone_htod(&codes)?;
                let scales = stream.clone_htod(&scales)?;
                let inputs = stream.clone_htod(&inputs)?;
                let codes_view = || view(&codes, stream, [n as u32, k as u32], [k as u64, 1]);
                let scale_view = || -> Result<Fp8ScaleRef> {
                    Ok(Fp8ScaleRef::Bf16(view(
                        &scales,
                        stream,
                        [n as u32, 1],
                        [1, 1],
                    )?))
                };
                let mut rows_list: Vec<usize> = [
                    1,
                    3,
                    5,
                    6,
                    7,
                    15,
                    16,
                    17,
                    31,
                    32,
                    63,
                    64,
                    65,
                    66,
                    100,
                    127,
                    128,
                    129,
                    130,
                    direct - 1,
                    direct,
                ]
                .into_iter()
                .filter(|&rows| rows <= direct)
                .collect();
                rows_list.sort_unstable();
                rows_list.dedup();
                for &rows in &rows_list {
                    let kernel = if rows == 1 {
                        "gemv"
                    } else if rows <= fp8.small[1].len() {
                        "skinny"
                    } else if stored {
                        "mma_f16_m128"
                    } else if rows <= 64 {
                        "mma_m64"
                    } else {
                        "mma_m128"
                    };
                    let canary = bf16::from_bits(0x7fc1);
                    let y = stream.clone_htod(&vec![canary; rows * n])?;
                    let x_view = view(&inputs, stream, [rows as u32, k as u32], [k as u64, 1])?;
                    let y_view = || -> Result<TensorMut<bf16, 2>> {
                        Ok(TensorMut(view(
                            &y,
                            stream,
                            [rows as u32, n as u32],
                            [n as u64, 1],
                        )?))
                    };
                    let mut paths = vec![(false, false), (false, true)];
                    if [crate::linear_plan::MAX_SKINNY_ROWS + 1, 65, direct].contains(&rows) {
                        paths.push((true, false));
                    }
                    for (dispatcher, graph) in paths {
                        let execute = || -> Result<()> {
                            if dispatcher {
                                blas.linear_typed_bound(
                                    ExecutionPhase::Prefill,
                                    LinearWeightRef::Fp8 {
                                        codes: codes_view()?,
                                        scale: scale_view()?,
                                        layout: Fp8ScaleLayout::PerChannel,
                                    },
                                    x_view,
                                    &mut y_view()?,
                                    0,
                                )
                            } else {
                                fp8.small_gemm(
                                    stream,
                                    codes_view()?,
                                    scale_view()?,
                                    Fp8ScaleLayout::PerChannel,
                                    x_view,
                                    &mut y_view()?,
                                )
                            }
                        };
                        if graph {
                            stream.begin_capture(
                                sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                            )?;
                            let run = execute();
                            let captured = stream.end_capture(sys::CUgraphInstantiate_flags(0));
                            run?;
                            captured?
                                .context("empty fused per-channel MMA graph")?
                                .launch()?;
                        } else {
                            execute()?;
                        }
                        stream.synchronize()?;
                        let got = stream.clone_dtoh(&y)?;
                        let mut bad = 0usize;
                        for r in 0..rows {
                            for c in 0..n {
                                let (sum, abs_sum) = oracle[c * direct + r];
                                let value = output_value(got[r * n + c]);
                                let error = (value - sum).abs();
                                if out_of_bound(value, sum, abs_sum) {
                                    bad += 1;
                                } else if abs_sum > 0.0 {
                                    worst = worst.max(error / abs_sum);
                                }
                            }
                        }
                        println!(
                            "FP8_CHANNEL_MMA op={name} weight=[{n},{k}] scale=[{n},1] rows={rows} kernel={kernel} dispatcher={dispatcher} graph={graph} cells_out_of_bound={bad} {}",
                            if bad > 0 { "DEFECT" } else { "PASS" }
                        );
                        defects += bad;
                        cells += 1;
                    }
                }
            }
            // The row table of the sm75 kernel: an entry is the quiet NaN where its code is NaN or
            // overflows the row's scale in F16. Building the table latches no fault; such a weight
            // stores NaN in every output of its row and latches the fault there.
            if stored {
                let (n, k, rows) = (256usize, 2048usize, direct.min(64));
                // Every third row has a scale of 256, with which a code of magnitude 256 or more
                // overflows F16: those rows hold codes of magnitude below 0.06, so that their outputs
                // stay inside F16 as well.
                let scales: Vec<bf16> = (0..n)
                    .map(|row| bf16::from_f32(if row % 3 == 0 { 256.0 } else { 2f32.powi(-7) }))
                    .collect();
                let codes: Vec<u8> = (0..n * k)
                    .map(|index| {
                        let code = (next() % 127) as u8 | ((next() & 1) as u8) << 7;
                        if (index / k) % 3 == 0 {
                            code & 0x9f
                        } else {
                            code
                        }
                    })
                    .collect();
                let inputs: Vec<bf16> = (0..rows * k)
                    .map(|_| stored_half(bf16::from_f32((next() % 2001) as f32 / 250.0 - 4.0)))
                    .collect();
                let weight: Vec<bf16> = codes
                    .chunks(k)
                    .zip(&scales)
                    .flat_map(|(row, scale)| {
                        row.iter()
                            .map(move |&code| stored_half(effective_weight(code, *scale)))
                    })
                    .collect();
                let oracle = channel_mma_oracle(&weight, &inputs, rows, k, true);
                let scales = stream.clone_htod(&scales)?;
                let inputs = stream.clone_htod(&inputs)?;
                let x_view = view(&inputs, stream, [rows as u32, k as u32], [k as u64, 1])?;
                let project = |codes: &CudaSlice<u8>| -> Result<Vec<bf16>> {
                    let y = stream.alloc_zeros::<bf16>(rows * n)?;
                    fp8.small_gemm(
                        stream,
                        view(codes, stream, [n as u32, k as u32], [k as u64, 1])?,
                        Fp8ScaleRef::Bf16(view(&scales, stream, [n as u32, 1], [1, 1])?),
                        Fp8ScaleLayout::PerChannel,
                        x_view,
                        &mut TensorMut(view(&y, stream, [rows as u32, n as u32], [n as u64, 1])?),
                    )?;
                    stream.synchronize()?;
                    Ok(stream.clone_dtoh(&y)?)
                };
                stored_half_fault(stream, &fp8.module, true)?;
                let got = project(&stream.clone_htod(&codes)?)?;
                let mut bad = 0usize;
                for r in 0..rows {
                    for c in 0..n {
                        let (sum, abs_sum) = oracle[c * rows + r];
                        bad +=
                            usize::from(out_of_bound(output_value(got[r * n + c]), sum, abs_sum));
                    }
                }
                let latched = stored_half_fault(stream, &fp8.module, true)? != [0u8; 4];
                println!(
                    "FP8_CHANNEL_MMA_TABLE case=nan_and_overflow_codes_unused rows={rows} cells_out_of_bound={bad} fault_latched={latched} {}",
                    if bad == 0 && !latched {
                        "PASS"
                    } else {
                        "DEFECT"
                    }
                );
                defects += bad + usize::from(latched);
                // An F16 word that is not a number.
                let is_nan = |word: bf16| {
                    let bits = u32::from(word.to_bits());
                    (bits & 0x7c00) == 0x7c00 && (bits & 0x03ff) != 0
                };
                for (case, row, code) in [
                    ("nan_code_in_a_weight", 1usize, 0x7fu8),
                    ("overflowing_code_in_a_weight", 3, 0x7eu8),
                ] {
                    let mut poisoned = codes.clone();
                    poisoned[row * k + 7] = code;
                    let got = project(&stream.clone_htod(&poisoned)?)?;
                    let nan_outputs = (0..rows).filter(|&r| is_nan(got[r * n + row])).count();
                    let latched = stored_half_fault(stream, &fp8.module, true)? != [0u8; 4];
                    println!(
                        "FP8_CHANNEL_MMA_TABLE case={case} output_row={row} nan_outputs={nan_outputs} of {rows} fault_latched={latched} {}",
                        if nan_outputs == rows && latched {
                            "PASS"
                        } else {
                            "DEFECT"
                        }
                    );
                    defects += rows - nan_outputs + usize::from(!latched);
                }
            }
            let past = direct + 1;
            let (n, k) = (256usize, 64usize);
            let codes = stream.clone_htod(&vec![0x38u8; n * k])?;
            let scales = stream.clone_htod(&vec![bf16::from_f32(1.0); n])?;
            let inputs = stream.clone_htod(&vec![bf16::from_f32(0.5); past * k])?;
            let codes = view(&codes, stream, [n as u32, k as u32], [k as u64, 1])?;
            let scale = Fp8ScaleRef::Bf16(view(&scales, stream, [n as u32, 1], [1, 1])?);
            let inputs = view(&inputs, stream, [past as u32, k as u32], [k as u64, 1])?;
            let y = stream.alloc_zeros::<bf16>(past * n)?;
            let mut output = TensorMut(view(&y, stream, [past as u32, n as u32], [n as u64, 1])?);
            let weight = LinearWeightRef::Fp8 {
                codes,
                scale,
                layout: Fp8ScaleLayout::PerChannel,
            };
            let refused = [
                (
                    fp8.small_gemm(
                        stream,
                        codes,
                        scale,
                        Fp8ScaleLayout::PerChannel,
                        inputs,
                        &mut output,
                    )
                    .err()
                    .map(|error| error.to_string()),
                    format!("per-channel FP8 rows={past} exceed the direct bound {direct}"),
                ),
                (
                    blas.linear_typed_bound(
                        ExecutionPhase::Prefill,
                        weight,
                        inputs,
                        &mut output,
                        0,
                    )
                    .err()
                    .map(|error| error.to_string()),
                    format!("direct FP8 rows={past} exceeds the bound={direct}"),
                ),
            ];
            println!(
                "FP8_CHANNEL_MMA_REFUSED direct_rows={direct} small_gemm={:?} dispatcher={:?}",
                refused[0].0, refused[1].0
            );
            ensure!(
                refused
                    .iter()
                    .all(|(message, text)| message.as_deref().is_some_and(|m| m.contains(text))),
                "one row past the direct bound was not refused by name: {:?}",
                refused.each_ref().map(|(message, _)| message)
            );
            println!(
                "{} FP8_CHANNEL_MMA direct_rows={} cells={cells} defects={defects} worst_error_over_abs_sum={worst:e}",
                if defects == 0 { "PASS" } else { "DEFECT" },
                direct
            );
            ensure!(
                defects == 0,
                "fused per-channel MMA DEFECT cells={defects} of {cells}"
            );
            Ok(())
        })();
        let _ = std::fs::remove_dir_all(&root);
        result
    }

    #[test]
    #[ignore = "GPU window and FF_MINICPM_REFERENCE_DIR required"]
    #[cfg(feature = "cuda")]
    fn token_quantization_gpu() -> Result<()> {
        use super::super::moe::testing::view;
        use crate::fp8::fake_quant_reference;
        use cudarc::driver::sys;
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let root = PathBuf::from(
            std::env::var_os("FF_MINICPM_REFERENCE_DIR")
                .context("FF_MINICPM_REFERENCE_DIR missing")?,
        );
        let bytes = std::fs::read(root.join("fixtures/text_32_mixer.safetensors"))?;
        let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
        let mut inputs = Vec::new();
        for (name, prefix, width) in [
            ("layer_03_mixer_in_norm", "layer_03_attn_in", 2048usize),
            ("layer_03_o_proj_in", "layer_03_o_proj_in", 4096usize),
        ] {
            let input = tensors.tensor(name)?;
            let scales = tensors.tensor(&format!("{prefix}_scale"))?;
            let codes = tensors.tensor(&format!("{prefix}_fp8_q"))?;
            let fake = tensors.tensor(&format!("{prefix}_fake_quant"))?;
            ensure!(
                input.dtype() == safetensors::Dtype::BF16
                    && input.shape() == [32, width]
                    && scales.dtype() == safetensors::Dtype::BF16
                    && scales.shape() == [32, 1]
                    && codes.dtype() == safetensors::Dtype::F8_E4M3
                    && codes.shape() == input.shape()
                    && fake.dtype() == safetensors::Dtype::BF16
                    && fake.shape() == input.shape(),
                "invalid T13 activation fixture {name}"
            );
            let values = input
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| bf16::from_le_bytes([v[0], v[1]]))
                .collect::<Vec<_>>();
            for (row, x) in values.chunks_exact(width).enumerate() {
                let (s, c, f) = fake_quant_reference(x)?;
                ensure!(
                    s.to_le_bytes() == scales.data()[row * 2..row * 2 + 2]
                        && c == codes.data()[row * width..(row + 1) * width]
                        && f.iter()
                            .flat_map(|v| v.to_le_bytes())
                            .eq(fake.data()[row * width * 2..(row + 1) * width * 2]
                                .iter()
                                .copied()),
                    "T13 scalar oracle invalid source={name} row={row}"
                );
            }
            for rows in [1, 2, 3, 4, 5, 8, 32] {
                inputs.push((name, rows, width, values[..rows * width].to_vec()));
            }
        }
        let width = 257usize;
        let tiny = bf16::from_f32(bf16::EPSILON.to_f32() * 0.5);
        let values = (0..9 * width)
            .map(|i| match i / width {
                0 => bf16::ZERO,
                1 => bf16::NEG_ZERO,
                2 => {
                    if i % 17 == 0 {
                        bf16::from_f32(tiny.to_f32() / 262144.0)
                    } else if i % 2 == 0 {
                        tiny
                    } else {
                        -tiny
                    }
                }
                3 => bf16::from_bits((i % 127 + 1) as u16),
                _ => bf16::from_f32(((i * 37 % 101) as f32 - 50.0) / 32.0),
            })
            .collect::<Vec<_>>();
        let (_, _, right) = fake_quant_reference(&values[2 * width..3 * width])?;
        let mut wrong_input = values[2 * width..3 * width].to_vec();
        wrong_input.push(bf16::EPSILON);
        let (_, _, wrong) = fake_quant_reference(&wrong_input)?;
        let changed = right
            .iter()
            .zip(&wrong)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        ensure!(
            changed > 0,
            "max(amax,eps) output control is not discriminating"
        );
        println!("PASS E4M3_EPS_CONTROL fake_bit_mismatches={changed}");
        inputs.push(("zero_tiny_tail", 9, width, values));
        let device = Device::new(0)?;
        let stream = &device.stream;
        let op = Fp8Ops::new(&device.ctx)?;
        let mut defects = 0;
        let mut cases = 0;
        for (name, rows, width, values) in inputs {
            let mut want = Vec::new();
            for row in values.chunks_exact(width) {
                want.extend(fake_quant_reference(row)?.2);
            }
            for graph in [false, true] {
                let x = stream.clone_htod(&values)?;
                let x_view = view(&x, stream, [rows as u32, width as u32], [width as u64, 1])?;
                device.finish_upload()?;
                let execute = || op.fake_quant(stream, &mut TensorMut(x_view), None);
                if graph {
                    stream.begin_capture(
                        sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                    )?;
                    let run = execute();
                    let captured = stream.end_capture(sys::CUgraphInstantiate_flags(0));
                    run?;
                    captured?
                        .context("empty activation quantization graph")?
                        .launch()?;
                } else {
                    execute()?;
                }
                stream.synchronize()?;
                let got = stream.clone_dtoh(&x)?;
                ensure!(
                    got.iter().all(|v| v.is_finite()),
                    "nonfinite fake-quant output"
                );
                let bad = got
                    .iter()
                    .zip(&want)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                println!(
                    "E4M3_QUANT source={name} stored_input=[{rows},{width}] graph={graph} fake_bad={bad} {}",
                    if bad == 0 { "PASS" } else { "DEFECT" }
                );
                defects += usize::from(bad != 0);
                cases += 1;
            }
        }
        println!("E4M3_QUANT_SUMMARY cases={cases} defects={defects}");
        ensure!(
            defects == 0,
            "E4M3 activation quantization DEFECT cases={defects}"
        );
        Ok(())
    }

    #[test]
    #[ignore = "GPU window required"]
    fn token_quantization_live_rows_gpu() -> Result<()> {
        use super::super::{contracts::SeqRef, moe::testing::view};
        use crate::fp8::fake_quant_reference;
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let device = Device::new(0)?;
        let stream = &device.stream;
        let op = Fp8Ops::new(&device.ctx)?;
        let (rows, width) = (32usize, 257usize);
        let scale_sentinel = bf16::from_bits(0x7fc5);
        let mut defects = 0;
        let mut cases = 0;
        for (row_base, row_capacity) in [(0u32, 32u32), (3, 17)] {
            let values = (0..rows * width)
                .map(|i| {
                    let row = i / width;
                    if row < row_base as usize || row >= 20 {
                        scale_sentinel
                    } else {
                        bf16::from_f32((((row * 37 + (i % width) * 11) % 103) as f32 - 51.0) / 32.0)
                    }
                })
                .collect::<Vec<_>>();
            ensure!(
                values[20 * width..].iter().all(|v| v.is_nan()),
                "live-row inactive-NaN fixture invalid"
            );
            for graph in [false, true] {
                let mut x = stream.clone_htod(&values)?;
                let mut metadata = stream.clone_htod(&[3i32, 1, 4, 64, 1, 0, 0, 0])?;
                let domain = RowDomain {
                    meta: SeqRef {
                        ptr: metadata.device_ptr(stream).0,
                    },
                    row_base,
                    row_capacity,
                };
                let x_view = view(&x, stream, [rows as u32, width as u32], [width as u64, 1])?;
                device.finish_upload()?;
                let execute = || op.fake_quant(stream, &mut TensorMut(x_view), Some(domain));
                let captured = if graph {
                    Some(super::super::moe::testing::capture(stream, execute)?)
                } else {
                    None
                };
                for valid in [1i32, 17, 20, 5] {
                    stream.memcpy_htod(&values, &mut x)?;
                    stream.memcpy_htod(&[3, valid, 3 + valid, 64, 1, 0, 0, 0], &mut metadata)?;
                    if let Some(captured) = &captured {
                        captured.launch()?;
                    } else {
                        execute()?;
                    }
                    stream.synchronize()?;
                    let got = stream.clone_dtoh(&x)?;
                    let mut bad = 0;
                    for row in 0..rows {
                        let range = row * width..(row + 1) * width;
                        let active = row >= row_base as usize
                            && row < (row_base + row_capacity) as usize
                            && row < valid as usize;
                        if active {
                            let (_, _, f) = fake_quant_reference(&values[range.clone()])?;
                            ensure!(
                                got[range.clone()].iter().all(|v| v.is_finite()),
                                "nonfinite active quantization output"
                            );
                            bad += got[range]
                                .iter()
                                .zip(&f)
                                .filter(|(a, b)| a.to_bits() != b.to_bits())
                                .count();
                        } else {
                            bad += got[range.clone()]
                                .iter()
                                .zip(&values[range])
                                .filter(|(a, b)| a.to_bits() != b.to_bits())
                                .count();
                        }
                    }
                    println!(
                        "E4M3_LIVE_ROWS stored_input=[{rows},{width}] row_base={row_base} row_capacity={row_capacity} valid={valid} graph={graph} bit_mismatches={bad} {}",
                        if bad == 0 { "PASS" } else { "DEFECT" }
                    );
                    defects += usize::from(bad != 0);
                    cases += 1;
                }
            }
        }
        println!("E4M3_LIVE_ROWS_SUMMARY cases={cases} defects={defects}");
        ensure!(defects == 0, "live-row quantization DEFECT cases={defects}");
        Ok(())
    }

    #[test]
    #[cfg(feature = "cuda")]
    fn moe_ffn_binding_uses_native_router_and_shared_layouts() -> Result<()> {
        let spec = crate::model_spec::ModelSpec::minicpm(
            &serde_json::from_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/data/minicpm-config.json"
            )))?,
            &serde_json::json!({"eos_token_id": [248044, 248046]}),
        )?;
        let shapes = [
            (crate::checkpoint::GLM_MLP_GATE, [256, 2048]),
            ("mlp.shared_expert.gate_proj.weight", [512, 2048]),
            ("mlp.shared_expert.up_proj.weight", [512, 2048]),
            ("mlp.shared_expert.down_proj.weight", [2048, 512]),
            ("mlp.shared_expert_gate.weight", [1, 2048]),
        ];
        for wrong in std::iter::once(None).chain((0..shapes.len()).map(Some)) {
            let mut linear = LayerLinearPlan {
                projections: std::collections::BTreeMap::new(),
                materialize: Vec::new(),
            };
            let mut ptr = 0x1000u64;
            for (index, (role, mut shape)) in shapes.iter().copied().enumerate() {
                if wrong == Some(index) {
                    shape[1] /= 2;
                }
                let bytes = u64::from(shape[0]) * u64::from(shape[1]) * 2;
                let weight = unsafe { Tensor::new(ptr, shape, [u64::from(shape[1]), 1], bytes)? };
                linear.projections.insert(
                    role.into(),
                    BoundProjection {
                        resident: LinearWeightRef::Bf16(weight),
                        prefill: Some(weight),
                        native: Default::default(),
                        invariant_rows: 0,
                    },
                );
                ptr += bytes;
            }
            let bound = BoundFfn::bind(&spec, &mut linear);
            if let Some(index) = wrong {
                ensure!(
                    bound.is_err(),
                    "accepted wrong FFN layout: projection={index}"
                );
            } else {
                let BoundFfn::Moe {
                    router,
                    ref shared,
                    shared_gate,
                    ..
                } = bound?
                else {
                    anyhow::bail!("MoE layer selected the dense FFN plan");
                };
                let shared_gate = shared_gate.context("test FFN plan has no shared-expert gate")?;
                assert_eq!(router.shape, [256, 2048]);
                assert_eq!(
                    shared.map(|weight| weight.shape),
                    [[512, 2048], [512, 2048], [2048, 512]]
                );
                assert_eq!(shared_gate.shape, [2048]);
                assert_eq!(shared[0].ptr, router.ptr + router.span_bytes);
                assert_eq!(shared[1].ptr, shared[0].ptr + shared[0].span_bytes);
                assert_eq!(shared[2].ptr, shared[1].ptr + shared[1].span_bytes);
                assert_eq!(shared_gate.ptr, shared[2].ptr + shared[2].span_bytes);
                assert!(linear.projections.is_empty());
                assert!(linear.materialize.is_empty());
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "coordinator-granted GPU window and FF_Q38_PROBE_DIR required"]
    #[cfg(feature = "cuda")]
    fn mixer_geometry_linear_gpu() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let device = Device::new(0)?;
        let stream = &device.stream;
        let root = PathBuf::from(
            std::env::var_os("FF_Q38_PROBE_DIR").context("FF_Q38_PROBE_DIR is required")?,
        );
        invariant_linears(&device, &root)?;
        let ops = Ops::new(&device.ctx)?;
        let blas = Blas::new(
            &device,
            &ops,
            &root,
            Rc::new(Closure::new(false, "native BF16 mixer gate".into())),
        )?;
        let mut defects = 0;
        let mut cases = 0;
        for (n, k) in [(8192u32, 2048u32), (32, 2048), (129, 257)] {
            let role = "linear_attn.in_proj_qkv.weight";
            let name = format!("model.language_model.layers.0.{role}");
            let values: Vec<_> = (0..n as usize * k as usize)
                .map(|i| {
                    bf16::from_f32(
                        (((i / k as usize) * 37 + i % k as usize * 11) % 53) as f32 / 32.0
                            - 26.0 / 32.0,
                    )
                })
                .collect();
            let weight = stream.clone_htod(&values)?;
            let bytes = values.len() * 2;
            let manifest = TensorManifest {
                entries: [(
                    name.clone(),
                    TensorEntry {
                        dtype: safetensors::Dtype::BF16,
                        shape: vec![n as usize, k as usize],
                        shard: "synthetic.safetensors".into(),
                        bytes,
                        load: true,
                        data_start: 0,
                        data_offsets: [0, bytes as u64],
                        scope: TensorScope::Text,
                        layer: Some(0),
                        role: role.into(),
                        scale_name: None,
                        quant: None,
                        swap_halves: false,
                    },
                )]
                .into(),
                resident_bytes: bytes,
            };
            let catalog = WeightCatalog {
                #[cfg(feature = "cuda")]
                dense: None,
                linear_format: crate::model_spec::LinearFormat::Bf16,
                tensors: [(name.clone(), StoredTensor::Bf16(weight))].into(),
                manifest,
                bytes,
                upload_content_sha256: None,
                upload_hashed_bytes: None,
                load_wall_ms: 0.0,
                classic: None,
            };
            let dequant = crate::linear_plan::LayerDequantPlan::from_manifest(
                &catalog.manifest,
                0,
                crate::model_spec::LinearFormat::Bf16,
            )?;
            ensure!(
                dequant.bytes == 0 && dequant.slots.is_empty(),
                "native BF16 fixture allocated materialization storage"
            );
            let plan = LayerLinearPlan::bind(&dequant, &catalog, None, stream)?;
            for m in [1u32, 2, 5, 8, 4096] {
                plan.prepare(&blas, m)?;
                let mut inputs = vec![bf16::ZERO; m as usize * k as usize];
                for row in 0..m as usize {
                    inputs[row * k as usize + (row * 17 + 13) % k as usize] = bf16::ONE;
                }
                let input_store = stream.clone_htod(&inputs)?;
                let output = stream.alloc_zeros::<bf16>(m as usize * n as usize)?;
                use cudarc::driver::DevicePtr;
                let input = unsafe {
                    Tensor::new(
                        input_store.device_ptr(stream).0,
                        [m, k],
                        [u64::from(k), 1],
                        (input_store.len() * 2) as u64,
                    )?
                };
                let target = TensorMut(unsafe {
                    Tensor::new(
                        output.device_ptr(stream).0,
                        [m, n],
                        [u64::from(n), 1],
                        (output.len() * 2) as u64,
                    )?
                });
                device.finish_upload()?;
                for (phase, graph) in [
                    (ExecutionPhase::Prefill, false),
                    (ExecutionPhase::Prefill, true),
                ]
                .into_iter()
                .chain((m == 1).then_some((ExecutionPhase::Decode, false)))
                {
                    let execute =
                        || plan.run(&blas, role, phase, input, &mut TensorMut(target.read()));
                    if graph {
                        use cudarc::driver::sys;
                        stream.begin_capture(
                            sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                        )?;
                        let run = execute();
                        let captured = stream.end_capture(sys::CUgraphInstantiate_flags(0));
                        run?;
                        captured?
                            .context("empty native BF16 geometry graph")?
                            .launch()?;
                    } else {
                        execute()?;
                    }
                    stream.synchronize()?;
                    let got = stream.clone_dtoh(&output)?;
                    ensure!(
                        got.iter().all(|v| v.is_finite()),
                        "nonfinite native BF16 linear output"
                    );
                    let mismatches = got
                        .iter()
                        .enumerate()
                        .filter(|(i, v)| {
                            let row = *i / n as usize;
                            let column = (row * 17 + 13) % k as usize;
                            v.to_bits() != values[(*i % n as usize) * k as usize + column].to_bits()
                        })
                        .count();
                    println!(
                        "BF16_LINEAR stored_weight=[{n},{k}] rows={m} phase={phase:?} graph={graph} dequant_bytes=0 mismatches={mismatches} {}",
                        if mismatches == 0 { "PASS" } else { "DEFECT" }
                    );
                    defects += usize::from(mismatches != 0);
                    cases += 1;
                }
            }
        }
        println!("BF16_LINEAR_SUMMARY cases={cases} defects={defects}");
        ensure!(defects == 0, "BF16_LINEAR DEFECT cases={defects}");
        Ok(())
    }

    #[test]
    fn fuse_pair_requires_manifest_and_device_contiguity() -> Result<()> {
        use crate::checkpoint::{TensorEntry, TensorManifest, TensorScope};
        use crate::linear_plan::LayerDequantPlan;
        use crate::model_spec::LinearFormat;
        use safetensors::Dtype;
        let prefix = "model.language_model.layers.5.";
        let q_bytes = 4096 * 2560 * 2;
        let v_bytes = 1024 * 2560 * 2;
        let manifest = TensorManifest {
            entries: [
                (
                    format!("{prefix}self_attn.q_proj.weight"),
                    TensorEntry {
                        dtype: Dtype::BF16,
                        shape: vec![4096, 2560],
                        shard: "model.safetensors".into(),
                        bytes: q_bytes,
                        load: true,
                        data_start: 512,
                        data_offsets: [0, q_bytes as u64],
                        scope: TensorScope::Text,
                        layer: Some(5),
                        role: crate::checkpoint::GLM_ATTN_Q_PROJ.into(),
                        scale_name: None,
                        quant: None,
                        swap_halves: false,
                    },
                ),
                (
                    format!("{prefix}self_attn.v_proj.weight"),
                    TensorEntry {
                        dtype: Dtype::BF16,
                        shape: vec![1024, 2560],
                        shard: "model.safetensors".into(),
                        bytes: v_bytes,
                        load: true,
                        data_start: 512,
                        data_offsets: [q_bytes as u64, (q_bytes + v_bytes) as u64],
                        scope: TensorScope::Text,
                        layer: Some(5),
                        role: crate::checkpoint::GLM_ATTN_V_PROJ.into(),
                        scale_name: None,
                        quant: None,
                        swap_halves: false,
                    },
                ),
            ]
            .into(),
            resident_bytes: q_bytes + v_bytes,
        };
        let dequant = LayerDequantPlan::from_manifest(&manifest, 5, LinearFormat::Bf16)?;
        let make_plan = |v_ptr: u64| -> Result<LayerLinearPlan> {
            let tq = unsafe { Tensor::new(0x10_0000, [4096, 2560], [2560, 1], q_bytes as u64)? };
            let tv = unsafe { Tensor::new(v_ptr, [1024, 2560], [2560, 1], v_bytes as u64)? };
            Ok(LayerLinearPlan {
                projections: [
                    (
                        crate::checkpoint::GLM_ATTN_Q_PROJ.to_owned(),
                        BoundProjection {
                            resident: LinearWeightRef::Bf16(tq),
                            #[cfg(feature = "cuda")]
                            prefill: Some(tq),
                            native: Default::default(),
                            #[cfg(feature = "rocm")]
                            calls: Default::default(),
                            invariant_rows: 0,
                        },
                    ),
                    (
                        crate::checkpoint::GLM_ATTN_V_PROJ.to_owned(),
                        BoundProjection {
                            resident: LinearWeightRef::Bf16(tv),
                            #[cfg(feature = "cuda")]
                            prefill: Some(tv),
                            native: Default::default(),
                            #[cfg(feature = "rocm")]
                            calls: Default::default(),
                            invariant_rows: 0,
                        },
                    ),
                ]
                .into(),
                #[cfg(feature = "cuda")]
                materialize: Vec::new(),
            })
        };
        let mut contiguous = make_plan(0x10_0000 + q_bytes as u64)?;
        contiguous.fuse_pair(
            &dequant,
            &manifest,
            crate::checkpoint::GLM_ATTN_Q_PROJ,
            crate::checkpoint::GLM_ATTN_V_PROJ,
            crate::checkpoint::GLM_ATTN_QV_PROJ,
        )?;
        assert!(
            !contiguous
                .projections
                .contains_key(crate::checkpoint::GLM_ATTN_Q_PROJ)
        );
        assert!(
            !contiguous
                .projections
                .contains_key(crate::checkpoint::GLM_ATTN_V_PROJ)
        );
        let LinearWeightRef::Bf16(fused) =
            contiguous.projections[crate::checkpoint::GLM_ATTN_QV_PROJ].resident
        else {
            panic!("expected BF16 fused projection");
        };
        assert_eq!(fused.ptr, 0x10_0000);
        assert_eq!(fused.shape, [5120, 2560]);
        assert_eq!(fused.span_bytes, (q_bytes + v_bytes) as u64);

        let mut disjoint = make_plan(0x10_0000 + q_bytes as u64 + 4096)?;
        let err = disjoint
            .fuse_pair(
                &dequant,
                &manifest,
                crate::checkpoint::GLM_ATTN_Q_PROJ,
                crate::checkpoint::GLM_ATTN_V_PROJ,
                crate::checkpoint::GLM_ATTN_QV_PROJ,
            )
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("layer 5")
                && err.contains("model.language_model.layers.5.self_attn.q_proj.weight")
                && err.contains("model.language_model.layers.5.self_attn.v_proj.weight"),
            "{err}"
        );
        Ok(())
    }

    fn q4_0_synthetic_blocks(count: usize) -> Vec<u8> {
        const SCALES: [u16; 8] = [
            0x3c00, 0x4000, 0x3800, 0x3eaa, 0x3d55, 0x42f6, 0x392a, 0x459c,
        ];
        (0..count * 18)
            .map(|i| {
                let block = i / 18;
                let byte = i % 18;
                let salt = ((block as u32).wrapping_mul(0x9E37_79B1) >> 27) as u8;
                if byte < 2 {
                    (SCALES[usize::from(salt & 7)] >> (8 * byte)) as u8
                } else {
                    let k = (byte - 2) as u8;
                    let low = salt.wrapping_add(k.wrapping_mul(3)) & 0x0f;
                    let high = salt.wrapping_add(k.wrapping_mul(11)).wrapping_add(3) & 0x0f;
                    low | (high << 4)
                }
            })
            .collect()
    }

    fn q4_0_flat_f32(blocks: &[u8], high_nibble_first: bool) -> Vec<f32> {
        blocks
            .as_chunks::<18>()
            .0
            .iter()
            .flat_map(|block| q4_0_block_f32(block, high_nibble_first))
            .collect()
    }

    fn q4_0_swap_halves_f32(blocks: &[u8], rows: usize, cols: usize) -> Vec<f32> {
        let per_row = cols / 32;
        let half = rows / 2;
        let mut out = vec![0.0f32; rows * cols];
        for source in 0..rows {
            let dest = if source < half {
                source + half
            } else {
                source - half
            };
            for column in 0..per_row {
                let start = (source * per_row + column) * 18;
                out[dest * cols + column * 32..dest * cols + column * 32 + 32]
                    .copy_from_slice(&q4_0_block_f32(&blocks[start..start + 18], false));
            }
        }
        out
    }

    fn q4_0_qkv_f32(blocks: &[u8], inner: usize, hidden: usize) -> [Vec<f32>; 3] {
        let per_row = hidden / 32;
        let mut out = [
            vec![0.0f32; inner * hidden],
            vec![0.0f32; inner * hidden],
            vec![0.0f32; inner * hidden],
        ];
        for row in 0..3 * inner {
            let which = row / inner;
            let part = row % inner;
            for column in 0..per_row {
                let start = (row * per_row + column) * 18;
                out[which][part * hidden + column * 32..part * hidden + column * 32 + 32]
                    .copy_from_slice(&q4_0_block_f32(&blocks[start..start + 18], false));
            }
        }
        out
    }

    fn q4_0_f16_bits() -> Vec<u16> {
        (0..31u16)
            .flat_map(|exponent| {
                [0u16, 1, 0x40, 0x41, 0x7f, 0x80, 0xc0, 0x3ff]
                    .into_iter()
                    .map(move |mantissa| (exponent << 10) | mantissa)
            })
            .chain([0x0000, 0x8000, 0x7c00, 0xfc00, 0x0001, 0x03ff, 0x7bff])
            .collect()
    }

    /// The first `blocks` Q4_0 blocks of a real target tensor, read from the published file.
    #[cfg(feature = "cuda")]
    fn real_q4_0_blocks(
        file: &crate::gguf::GgufFile,
        tensor: &str,
        blocks: usize,
    ) -> Result<Vec<u8>> {
        let t = file
            .tensor(tensor)
            .with_context(|| format!("GGUF has no tensor {tensor}"))?;
        ensure!(
            t.ggml_type == crate::gguf::GgmlType::Q4_0,
            "{tensor} is {:?}, not Q4_0",
            t.ggml_type
        );
        let bytes = blocks * 18;
        ensure!(
            t.nbytes >= bytes,
            "{tensor} has {} bytes, need {bytes}",
            t.nbytes
        );
        let start = file.data_start() as usize + t.offset as usize;
        Ok(file.data()[start..start + bytes].to_vec())
    }

    #[test]
    fn q4_0_dequant_cpu_golden_discriminates_nibble_order_mutant() {
        let blocks = q4_0_synthetic_blocks(64);
        let flat = q4_0_flat_f32(&blocks, false);
        let mutant = q4_0_flat_f32(&blocks, true);
        assert_eq!(flat.len(), 64 * 32);
        assert!(
            flat.iter()
                .zip(&mutant)
                .all(|(a, b)| a.to_bits() != b.to_bits()),
            "nibble-order mutant control escaped"
        );
        let rounded: Vec<bf16> = flat.iter().map(|&value| bf16::from_f32(value)).collect();
        assert!(
            rounded
                .iter()
                .zip(&flat)
                .any(|(a, b)| a.to_f32().to_bits() != b.to_bits()),
            "bf16 rounding control escaped"
        );
        let rows = 8usize;
        let cols = 128usize;
        let swap_blocks = q4_0_synthetic_blocks(rows * cols / 32);
        let swapped = q4_0_swap_halves_f32(&swap_blocks, rows, cols);
        assert_eq!(swapped.len(), rows * cols);
        assert_ne!(
            swapped,
            q4_0_flat_f32(&swap_blocks, false),
            "half-swap control escaped"
        );
        let wide_blocks = q4_0_synthetic_blocks(2 * 5376 / 32);
        let wide = q4_0_swap_halves_f32(&wide_blocks, 2, 5376);
        assert_eq!(wide.len(), 2 * 5376);
        assert_ne!(
            wide,
            q4_0_flat_f32(&wide_blocks, false),
            "half-swap width control escaped"
        );
        let qkv_blocks = q4_0_synthetic_blocks(3 * 4 * 64 / 32);
        let qkv = q4_0_qkv_f32(&qkv_blocks, 4, 64);
        assert_eq!(qkv[0].len(), 4 * 64);
        assert_ne!(qkv[0], qkv[1], "qkv split control escaped");
        assert_ne!(qkv[1], qkv[2], "qkv split control escaped");
        let qkv_wide_blocks = q4_0_synthetic_blocks(3 * 4 * 5376 / 32);
        let qkv_wide = q4_0_qkv_f32(&qkv_wide_blocks, 4, 5376);
        assert_eq!(qkv_wide[0].len(), 4 * 5376);
        assert_ne!(qkv_wide[0], qkv_wide[2], "qkv split width control escaped");
        let f16_bits = q4_0_f16_bits();
        let cast: Vec<bf16> = f16_bits
            .iter()
            .map(|&bits| bf16::from_f32(half::f16::from_bits(bits).to_f32()))
            .collect();
        assert_eq!(cast.len(), f16_bits.len());
        assert!(
            cast.iter()
                .zip(&f16_bits)
                .any(|(value, &bits)| value.to_bits() != bits),
            "f16 to bf16 rounding control escaped"
        );
    }

    #[cfg(feature = "cuda")]
    fn q4_0_guarded_output<T: crate::backend::gpu::DeviceRepr + Copy + Eq>(
        stream: &Arc<CudaStream>,
        kernel: &CudaFunction,
        source: &crate::backend::gpu::CudaView<'_, u8>,
        dims: &[i64],
        expected: &[T],
        canary: T,
        prefix: usize,
    ) -> Result<()> {
        let end = prefix + expected.len();
        let mut output = stream.clone_htod(&vec![canary; end + 8])?;
        {
            let mut view = output.slice_mut(prefix..end);
            let mut args = stream.launch_builder(kernel);
            args.arg(source).arg(&mut view);
            for dim in dims {
                args.arg(dim);
            }
            unsafe {
                args.launch(crate::backend::cuda::ops::flat(expected.len() / 32))?;
            }
        }
        let actual = stream.clone_dtoh(&output)?;
        ensure!(
            actual[..prefix]
                .iter()
                .chain(&actual[end..])
                .all(|&v| v == canary),
            "dequant wrote past its destination"
        );
        if let Some(i) = actual[prefix..end]
            .iter()
            .zip(expected)
            .position(|(a, b)| a != b)
        {
            anyhow::bail!("dequant bit mismatch at element {i}");
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU window required; FF_H3_GGUF, FF_H3_GGUF_GOLDEN; Q4_0 dequant kernels vs CPU golden"]
    fn q4_0_dequant_kernels_match_cpu_golden() -> Result<()> {
        let device = Device::new(0)?;
        if device.info.arch.fp16_stored_half() {
            return q4_0_fp16_kernel_golden(&device);
        }
        let stream = &device.stream;
        let module = crate::backend::cuda::cubin::module(&device.ctx, "q4_0_linear")?;
        let launch = |count: i64| crate::backend::cuda::ops::flat(count as usize);
        let dequant_bf16 = module.load_function("q4_0_dequant_bf16")?;
        let dequant_f32 = module.load_function("q4_0_dequant_f32")?;
        let swap = module.load_function("q4_0_dequant_swap_halves_bf16")?;
        let tail_shapes = (1usize..=257).map(|count| {
            let rows = if count.is_multiple_of(2) { 2 } else { 1 };
            (rows, count * 32 / rows)
        });
        for (rows, cols) in tail_shapes.chain([(6, 96), (8, 128), (2, 5376), (2, 14336)]) {
            let count = rows * cols / 32;
            let blocks = q4_0_synthetic_blocks(count);
            let flat = q4_0_flat_f32(&blocks, false);
            let rounded = |v: f32| bf16::from_f32(v).to_bits();
            let bf16_words: Vec<_> = flat.iter().copied().map(rounded).collect();
            let f32_words: Vec<_> = flat.into_iter().map(f32::to_bits).collect();
            let swap_words = rows.is_multiple_of(2).then(|| {
                q4_0_swap_halves_f32(&blocks, rows, cols)
                    .into_iter()
                    .map(rounded)
                    .collect::<Vec<_>>()
            });
            for (displacement, prefix) in [(0, 4), (0, 5), (18, 4), (1, 5), (3, 5)] {
                let mut input = vec![0xd3; displacement];
                input.extend_from_slice(&blocks);
                let source = stream.clone_htod(&input)?;
                let view = source.slice(displacement..);
                let dims = [count as i64];
                let context =
                    || format!("rows={rows} cols={cols} src_byte={displacement} dst_word={prefix}");
                q4_0_guarded_output(
                    stream,
                    &dequant_bf16,
                    &view,
                    &dims,
                    &bf16_words,
                    0x7fc1,
                    prefix,
                )
                .with_context(|| format!("BF16 {}", context()))?;
                q4_0_guarded_output(
                    stream,
                    &dequant_f32,
                    &view,
                    &dims,
                    &f32_words,
                    0x7fc00001,
                    prefix,
                )
                .with_context(|| format!("F32 {}", context()))?;
                if let Some(expected) = &swap_words {
                    q4_0_guarded_output(
                        stream,
                        &swap,
                        &view,
                        &[rows as i64, cols as i64],
                        expected,
                        0x7fc1,
                        prefix,
                    )
                    .with_context(|| format!("half swap {}", context()))?;
                }
            }
        }
        println!(
            "H3_GGUF_Q4_0_BOUNDS blocks=1..257 widths=5376,14336 alignments=5 bit_mismatches=0 guard_changes=0"
        );

        let f16_bits = q4_0_f16_bits();
        let f16_device = stream.clone_htod(&f16_bits)?;
        let cast_function = module.load_function("f16_to_bf16")?;
        let mut cast = stream.alloc_zeros::<bf16>(f16_bits.len())?;
        let count = f16_bits.len() as i64;
        unsafe {
            stream
                .launch_builder(&cast_function)
                .arg(&f16_device)
                .arg(&mut cast)
                .arg(&count)
                .launch(launch(count))?;
        }
        let actual = stream.clone_dtoh(&cast)?;
        let expected: Vec<bf16> = f16_bits
            .iter()
            .map(|&bits| bf16::from_f32(half::f16::from_bits(bits).to_f32()))
            .collect();
        ensure!(
            actual.len() == expected.len()
                && actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            "f16_to_bf16 bit mismatch"
        );

        let gguf_path = std::env::var_os("FF_H3_GGUF")
            .map(std::path::PathBuf::from)
            .context("FF_H3_GGUF missing")?;
        let golden_path = std::env::var_os("FF_H3_GGUF_GOLDEN")
            .map(std::path::PathBuf::from)
            .context("FF_H3_GGUF_GOLDEN missing")?;
        let file = crate::gguf::GgufFile::open(&gguf_path)?;
        let qkv = file
            .tensor("blocks.0.attn.qkv_proj.weight")
            .context("GGUF has no blocks.0.attn.qkv_proj.weight")?;
        let row_blocks = (qkv.dims[0] / 32) as usize;
        let real = real_q4_0_blocks(&file, "blocks.0.attn.qkv_proj.weight", row_blocks)?;
        let real_flat = q4_0_flat_f32(&real, false);
        let real_device = stream.clone_htod(&real)?;
        let real_count = (real.len() / 18) as i64;
        let mut real_bf16 = stream.alloc_zeros::<bf16>(real_flat.len())?;
        unsafe {
            stream
                .launch_builder(&dequant_bf16)
                .arg(&real_device)
                .arg(&mut real_bf16)
                .arg(&real_count)
                .launch(launch(real_count))?;
        }
        let actual = stream.clone_dtoh(&real_bf16)?;
        let expected: Vec<bf16> = real_flat
            .iter()
            .map(|&value| bf16::from_f32(value))
            .collect();
        ensure!(
            actual.len() == expected.len()
                && actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            "q4_0_dequant_bf16 bit mismatch on real target blocks"
        );
        let mut real_f32_out = stream.alloc_zeros::<f32>(real_flat.len())?;
        unsafe {
            stream
                .launch_builder(&dequant_f32)
                .arg(&real_device)
                .arg(&mut real_f32_out)
                .arg(&real_count)
                .launch(launch(real_count))?;
        }
        let actual_f32 = stream.clone_dtoh(&real_f32_out)?;
        ensure!(
            actual_f32
                .iter()
                .zip(&real_flat)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "q4_0_dequant_f32 bit mismatch on real target blocks"
        );
        let golden = std::fs::read(&golden_path)?;
        let (golden, rest) = golden.as_chunks::<4>();
        ensure!(
            rest.is_empty() && golden.len() == actual_f32.len(),
            "FF_H3_GGUF_GOLDEN holds {} values, the GPU produced {}",
            golden.len(),
            actual_f32.len()
        );
        ensure!(
            actual_f32
                .iter()
                .zip(golden)
                .all(|(a, b)| a.to_bits() == u32::from_le_bytes(*b)),
            "the real target blocks differ from the gguf-py golden"
        );
        let nibble_mutant: Vec<bf16> = q4_0_flat_f32(&real, true)
            .iter()
            .map(|&value| bf16::from_f32(value))
            .collect();
        ensure!(
            actual != nibble_mutant,
            "the nibble-order mutant escaped on real target blocks"
        );

        let fc1 = file
            .tensor("blocks.0.mlp.fc1.weight")
            .context("GGUF has no blocks.0.mlp.fc1.weight")?;
        let (rows, cols) = (fc1.dims[1] as i64, fc1.dims[0] as i64);
        let fc1_blocks = real_q4_0_blocks(
            &file,
            "blocks.0.mlp.fc1.weight",
            (rows * cols / 32) as usize,
        )?;
        let fc1_device = stream.clone_htod(&fc1_blocks)?;
        let swapped = q4_0_swap_halves_f32(&fc1_blocks, rows as usize, cols as usize);
        let mut fc1_out = stream.alloc_zeros::<bf16>(swapped.len())?;
        unsafe {
            stream
                .launch_builder(&swap)
                .arg(&fc1_device)
                .arg(&mut fc1_out)
                .arg(&rows)
                .arg(&cols)
                .launch(launch(rows * cols / 32))?;
        }
        let actual = stream.clone_dtoh(&fc1_out)?;
        let expected: Vec<bf16> = swapped.iter().map(|&value| bf16::from_f32(value)).collect();
        ensure!(
            actual.len() == expected.len()
                && actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            "q4_0_dequant_swap_halves_bf16 bit mismatch on real target blocks"
        );
        let swap_mutant: Vec<bf16> = q4_0_flat_f32(&fc1_blocks, false)
            .iter()
            .map(|&value| bf16::from_f32(value))
            .collect();
        ensure!(
            actual != swap_mutant,
            "the half-swap mutant escaped on real target blocks"
        );
        println!(
            "H3_GGUF_Q4_0_REAL flat_blocks={} swap_blocks={} bit_mismatches=0 mutants=FAIL_AS_REQUIRED",
            real.len() / 18,
            fc1_blocks.len() / 18
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "GPU window required"]
    fn nvfp4_three_stage_gpu() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let d = Device::new(0)?;
        let stream = &d.stream;
        let module = super::super::cubin::module(&d.ctx, "nvfp4_linear")?;
        let m64 = module.load_function("nvfp4_mma_bf16_m64")?;
        let m128 = module.load_function("nvfp4_mma_bf16_m128")?;
        let triple = NvFp4Ops::three_stage(&d.ctx, [&m64, &m128])?;
        for (m, n, k) in [
            (17usize, 131usize, 64usize),
            (63, 128, 128),
            (64, 129, 192),
            (65, 257, 256),
            (127, 129, 80),
            (128, 1024, 5120),
        ] {
            let scale: Vec<u8> = (0..n * k / 16)
                .map(|i| 0x31 + ((i * 13 + i / (k / 16)) % 28) as u8)
                .collect();
            let codes: Vec<u8> = (0..n * k / 2)
                .map(|i| (i * 73 + i / 17 + 31) as u8)
                .collect();
            let gain = 0.013183594f32;
            let select = |r: usize| (r % 64 + 64 * (r % k.div_ceil(64))) % k;
            let input: Vec<_> = (0..m * k)
                .map(|i| bf16::from_f32(if i % k == select(i / k) { 1. } else { 0. }))
                .collect();
            let w = stream.clone_htod(&codes)?;
            let s = stream.clone_htod(&scale)?;
            let g = stream.clone_htod(&[gain])?;
            let x = stream.clone_htod(&input)?;
            let mut y = stream.alloc_zeros::<bf16>(m * n)?;
            let parent = module.load_function(if m <= 64 {
                "nvfp4_mma_bf16_m64"
            } else {
                "nvfp4_mma_bf16_m128"
            })?;
            let bm = if m <= 64 { 64 } else { 128 };
            let config = crate::backend::gpu::LaunchConfig {
                grid_dim: ((n.div_ceil(128) * m.div_ceil(bm)) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                stream
                    .launch_builder(&parent)
                    .arg(&w)
                    .arg(&s)
                    .arg(&g)
                    .arg(&x)
                    .arg(&mut y)
                    .arg(&(m as i32))
                    .arg(&(n as i32))
                    .arg(&(k as i32))
                    .launch(config)?;
            }
            let baseline = stream.clone_dtoh(&y)?;
            if let Some(fns) = &triple {
                let i = usize::from(m > 64);
                let mut candidate = stream.alloc_zeros::<bf16>(m * n)?;
                unsafe {
                    stream
                        .launch_builder(&fns[i])
                        .arg(&w)
                        .arg(&s)
                        .arg(&g)
                        .arg(&x)
                        .arg(&mut candidate)
                        .arg(&(m as i32))
                        .arg(&(n as i32))
                        .arg(&(k as i32))
                        .launch(crate::backend::gpu::LaunchConfig {
                            shared_mem_bytes: NvFp4Ops::THREE_BYTES[i],
                            ..config
                        })?;
                }
                y = candidate;
            }
            let got = stream.clone_dtoh(&y)?;
            let mut control = 0;
            for r in 0..m {
                for o in 0..n {
                    let col = select(r);
                    let nib = (codes[(o * k + col) / 2] >> (4 * (col % 2))) & 15;
                    let group = o * (k / 16) + col / 16;
                    let expected = crate::fp8::nvfp4_effective_weight(nib, scale[group], gain);
                    let wrong = crate::fp8::nvfp4_effective_weight(
                        nib,
                        scale[o * (k / 16) + (col / 16 + 1) % (k / 16)],
                        gain,
                    );
                    control += usize::from(expected != wrong);
                    let actual = got[r * n + o];
                    ensure!(
                        actual == expected && actual.to_bits() == baseline[r * n + o].to_bits(),
                        "NVFP4 tile differs at ({r},{o}) K={k} group={group}"
                    );
                }
            }
            ensure!(control > 0, "group permutation control failed");
        }
        Ok(())
    }
    #[cfg(feature = "cuda")]
    fn q4_0_fp16_kernel_golden(device: &Device) -> Result<()> {
        let s = &device.stream;
        let module = crate::backend::cuda::cubin::module(&device.ctx, "q4_0_linear")?;
        let cast = module.load_function("f16_to_bf16")?;
        let half = module.load_function("q4_0_dequant_bf16")?;
        let wide = module.load_function("q4_0_dequant_f32")?;
        let swap = module.load_function("q4_0_dequant_swap_halves_bf16")?;
        let finite: Vec<u16> = (0..=u16::MAX).filter(|w| w & 0x7c00 != 0x7c00).collect();
        let words = s.clone_htod(&finite)?;
        let mut result = s.alloc_zeros::<u16>(finite.len())?;
        unsafe {
            s.launch_builder(&cast)
                .arg(&words)
                .arg(&mut result)
                .arg(&(finite.len() as i64))
                .launch(crate::backend::cuda::ops::flat(finite.len()))?;
        }
        ensure!(
            s.clone_dtoh(&result)? == finite && finite.len() == 63488,
            "FP16 identity"
        );
        let gguf = crate::gguf::GgufFile::open(
            std::env::var_os("FF_H3_GGUF")
                .context("FF_H3_GGUF")?
                .as_ref(),
        )?;
        let real = real_q4_0_blocks(&gguf, "blocks.0.attn.qkv_proj.weight", 5376 / 32)?;
        let golden =
            std::fs::read(std::env::var_os("FF_H3_GGUF_GOLDEN").context("FF_H3_GGUF_GOLDEN")?)?;
        let f32_words = q4_0_flat_f32(&real, false);
        ensure!(
            f32_words.iter().flat_map(|v| v.to_le_bytes()).eq(golden),
            "published QKV row reference"
        );
        let configs = (1..=257usize)
            .map(|b| (if b.is_multiple_of(2) { 2 } else { 1 }, b))
            .chain([
                (2, 2 * 5376 / 32),
                (2, 2 * 14336 / 32),
                (1, real.len() / 18),
            ]);
        for (rows, blocks) in configs {
            let raw = if rows == 1 && blocks == real.len() / 18 {
                real.clone()
            } else {
                q4_0_synthetic_blocks(blocks)
            };
            let cols = blocks * 32 / rows;
            let flat = q4_0_flat_f32(&raw, false);
            let round = |v| half::f16::from_f32(v).to_bits();
            let expected: Vec<_> = flat.iter().copied().map(round).collect();
            ensure!(
                q4_0_flat_f32(&raw, true)
                    .into_iter()
                    .map(round)
                    .ne(expected.iter().copied()),
                "nibble-order control escaped"
            );
            for (offset, prefix) in [(0, 4), (1, 5), (3, 5), (18, 4)] {
                let mut padded = vec![0xc3u8; offset];
                padded.extend_from_slice(&raw);
                let packed = s.clone_htod(&padded)?;
                let src = packed.slice(offset..);
                let mut packed_half = s.clone_htod(&vec![0x7e01u16; prefix + flat.len() + 4])?;
                let mut packed_f32 = s.clone_htod(&vec![0x7fc00001u32; prefix + flat.len() + 4])?;
                let n = blocks as i64;
                let cfg = crate::backend::cuda::ops::flat(blocks);
                {
                    let mut h = packed_half.slice_mut(prefix..prefix + flat.len());
                    let mut f = packed_f32.slice_mut(prefix..prefix + flat.len());
                    unsafe {
                        s.launch_builder(&half)
                            .arg(&src)
                            .arg(&mut h)
                            .arg(&n)
                            .launch(cfg)?;
                        s.launch_builder(&wide)
                            .arg(&src)
                            .arg(&mut f)
                            .arg(&n)
                            .launch(cfg)?;
                    }
                }
                let h = s.clone_dtoh(&packed_half)?;
                let f = s.clone_dtoh(&packed_f32)?;
                let end = prefix + flat.len();
                ensure!(
                    h[prefix..end] == expected
                        && f[prefix..end]
                            .iter()
                            .copied()
                            .eq(flat.iter().map(|v| v.to_bits())),
                    "Q4_0 output at {blocks} blocks"
                );
                ensure!(
                    h[..prefix].iter().chain(&h[end..]).all(|w| *w == 0x7e01)
                        && f[..prefix]
                            .iter()
                            .chain(&f[end..])
                            .all(|w| *w == 0x7fc00001),
                    "Q4_0 overwrite"
                );
                if rows == 2 {
                    let mut h = packed_half.slice_mut(prefix..end);
                    unsafe {
                        s.launch_builder(&swap)
                            .arg(&src)
                            .arg(&mut h)
                            .arg(&(rows as i64))
                            .arg(&(cols as i64))
                            .launch(cfg)?;
                    }
                    let h = s.clone_dtoh(&packed_half)?;
                    let control = q4_0_swap_halves_f32(&raw, rows, cols);
                    ensure!(
                        h[prefix..end]
                            .iter()
                            .copied()
                            .eq(control.into_iter().map(round)),
                        "Q4_0 swapped FP16"
                    );
                    ensure!(
                        h[..prefix].iter().chain(&h[end..]).all(|w| *w == 0x7e01),
                        "Q4_0 swap overwrite"
                    );
                }
            }
        }
        println!(
            "GGUF_FP16_WORDS_PASS finite=63488 block_counts=257 widths=5376,14336 word_diffs=0 guard_diffs=0 nibble_control=detected"
        );
        Ok(())
    }

    #[test]
    #[ignore = "GPU window required"]
    #[cfg(feature = "cuda")]
    fn nvfp4_dequant_gemv_skinny_lt_and_controls_gpu() -> Result<()> {
        use crate::backend::cuda::contracts::view;
        use crate::fp8::{nvfp4_effective_weight, nvfp4_linear_reference};
        use std::io::Write;

        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let root = std::env::temp_dir().join(format!("ff-nvfp4-gate-a-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root)?;

        let result = (|| -> Result<()> {
            let mut paired_words = std::env::var_os("FF_NVFP4_GATE_BF16_OUT")
                .map(std::fs::File::create_new)
                .transpose()?;
            let mut record_words = |values: &[bf16]| -> Result<()> {
                if let Some(file) = paired_words.as_mut() {
                    file.write_all(&(values.len() as u64).to_le_bytes())?;
                    let bytes: Vec<u8> = values
                        .iter()
                        .flat_map(|v| v.to_bits().to_le_bytes())
                        .collect();
                    file.write_all(&bytes)?;
                }
                Ok(())
            };
            let device = Device::new(0)?;
            let stream = &device.stream;
            let ops = Ops::new(&device.ctx)?;
            let mut blas = Blas::new(
                &device,
                &ops,
                &root,
                Rc::new(Closure::new(false, "nvfp4 linear gate A".into())),
            )?;
            blas.enable_nvfp4(&device)?;
            blas.bind_invariant(&device.ctx, crate::linear_plan::MAX_SKINNY_ROWS)?;
            if device.info.arch.fp16_stored_half() {
                return super::nvfp4_f16_tests::projection(&blas);
            }
            let module = super::super::cubin::module(&device.ctx, "nvfp4_linear")?;
            let m128 = module.load_function("nvfp4_mma_bf16_m128")?;
            use cudarc::driver::sys::CUfunction_attribute as F;
            println!(
                "NVFP4_M128_DEVICE sm={} regs={} shared={} local={} blocks={}",
                super::super::cubin::capability(&device.ctx)?,
                m128.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?,
                m128.get_attribute(F::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?,
                m128.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?,
                m128.occupancy_max_active_blocks_per_multiprocessor(256, 0, None)?
            );
            let m_max = blas.nvfp4_ops()?.plan.m_max;
            ensure!(
                m_max > crate::linear_plan::MAX_SKINNY_ROWS
                    && *blas.direct_quant_rows().end() + 1 == m_max,
                "invalid NVFP4 m_max={m_max}"
            );
            println!(
                "PASS NVFP4_GATE_A_PLAN m_max={m_max} direct_max_rows={}",
                m_max - 1
            );

            let finite_scales: Vec<u8> = (0u16..=255)
                .map(|v| v as u8)
                .filter(|&s| (s & 0x7f) != 0x7f)
                .collect();
            let ex_n = finite_scales.len();
            let packed_row: [u8; 8] =
                std::array::from_fn(|i| ((2 * i) as u8) | (((2 * i + 1) as u8) << 4));
            let ex_codes_host: Vec<u8> = (0..ex_n).flat_map(|_| packed_row).collect();
            let ex_codes_dev = stream.clone_htod(&ex_codes_host)?;
            let ex_scales_dev = stream.clone_htod(&finite_scales)?;
            let ex_out_dev = stream.alloc_zeros::<bf16>(ex_n * 16)?;
            for ws2 in [0.002_929_687_5f32, 0.013_183_594, 0.123_456_79, 1.0] {
                let ws2_dev = stream.clone_htod(&[ws2])?;
                let mut out_view =
                    TensorMut(view(&ex_out_dev, stream, 0, [ex_n as u32, 16], [16, 1])?);
                blas.nvfp4_ops()?.materialize(
                    stream,
                    view(&ex_codes_dev, stream, 0, [ex_n as u32, 8], [8, 1])?,
                    view(&ex_scales_dev, stream, 0, [ex_n as u32, 1], [1, 1])?,
                    view(&ws2_dev, stream, 0, [1], [1])?,
                    &mut out_view,
                )?;
                let got = stream.clone_dtoh(&ex_out_dev)?;
                for (r, &s_code) in finite_scales.iter().enumerate() {
                    for c in 0..16usize {
                        let want = nvfp4_effective_weight(c as u8, s_code, ws2);
                        ensure!(
                            got[r * 16 + c].to_bits() == want.to_bits(),
                            "exhaustive nvfp4_dequant mismatch r={r} c={c} ws2={ws2}"
                        );
                    }
                }
            }

            let mut defects = 0usize;
            for (n, k) in [(67usize, 48usize), (1024, 5120), (256, 6144), (512, 17408)] {
                let codes_host: Vec<u8> = (0..n * (k / 2))
                    .map(|i| {
                        let lo = ((i * 37 + (i / (k / 2)) * 71) % 16) as u8;
                        let hi = ((i * 97 + (i / (k / 2)) * 131 + 5) % 16) as u8;
                        lo | (hi << 4)
                    })
                    .collect();
                let scales_host: Vec<u8> = (0..n * (k / 16))
                    .map(|i| {
                        let exp = 5u8 + ((i * 29 + 3) % 4) as u8;
                        let mant = ((i * 53 + 1) % 8) as u8;
                        let sign = if (i * 17) % 11 == 0 { 0x80u8 } else { 0u8 };
                        sign | (exp << 3) | mant
                    })
                    .collect();
                let ws2 = 0.003_906_25f32;
                let codes_dev = stream.clone_htod(&codes_host)?;
                let scales_dev = stream.clone_htod(&scales_host)?;
                let ws2_dev = stream.clone_htod(&[ws2])?;
                let weight = LinearWeightRef::NvFp4 {
                    codes: view(
                        &codes_dev,
                        stream,
                        0,
                        [n as u32, (k / 2) as u32],
                        [(k / 2) as u64, 1],
                    )?,
                    scale: view(
                        &scales_dev,
                        stream,
                        0,
                        [n as u32, (k / 16) as u32],
                        [(k / 16) as u64, 1],
                    )?,
                    global_scale: view(&ws2_dev, stream, 0, [1], [1])?,
                };
                defects += invariant_rows(&device, &blas, &ops, weight, (n, k))?;
            }
            ensure!(defects == 0, "nvfp4 invariant_rows defects={defects}");

            let (n, k, rows) = (256usize, 5120usize, 32usize);
            let codes_host: Vec<u8> = (0..n * (k / 2))
                .map(|i| {
                    let lo = ((i * 41 + 3) % 16) as u8;
                    let hi = ((i * 83 + 9) % 16) as u8;
                    lo | (hi << 4)
                })
                .collect();
            let scales_host: Vec<u8> = (0..n * (k / 16))
                .map(|i| {
                    let exp = 5u8 + ((i * 31) % 3) as u8;
                    let mant = ((i * 19 + 2) % 8) as u8;
                    let sign = if (i * 23) % 7 == 0 { 0x80u8 } else { 0u8 };
                    sign | (exp << 3) | mant
                })
                .collect();
            let ws2 = 0.002_929_687_5f32;
            let weight_host: Vec<bf16> = (0..n)
                .flat_map(|r| {
                    let row_codes = &codes_host[r * (k / 2)..(r + 1) * (k / 2)];
                    let row_scales = &scales_host[r * (k / 16)..(r + 1) * (k / 16)];
                    (0..k).map(move |c| {
                        let byte = row_codes[c / 2];
                        let nib = if c % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                        nvfp4_effective_weight(nib, row_scales[c / 16], ws2)
                    })
                })
                .collect();
            let x_host: Vec<bf16> = (0..rows * k)
                .map(|i| bf16::from_f32((((i * 43 + (i / k) * 67) % 251) as f32 - 125.0) / 128.0))
                .collect();
            let ref_m32 = nvfp4_linear_reference(&weight_host, &x_host, k)?;

            let name = "model.language_model.layers.0.mlp.gate_proj.weight".to_owned();
            let scale_name = "model.language_model.layers.0.mlp.gate_proj.weight_scale".to_owned();
            let ws2_name = "model.language_model.layers.0.mlp.gate_proj.weight_scale_2".to_owned();
            let in_scale_name =
                "model.language_model.layers.0.mlp.gate_proj.input_scale".to_owned();
            let mk_entry = |dtype, shape: Vec<usize>, bytes, role: &str, sname| {
                crate::checkpoint::TensorEntry {
                    dtype,
                    shape,
                    shard: "model.safetensors".into(),
                    bytes,
                    load: true,
                    data_start: 1024,
                    data_offsets: [0, bytes as u64],
                    scope: crate::checkpoint::TensorScope::Text,
                    layer: Some(0),
                    role: role.into(),
                    scale_name: sname,
                    quant: None,
                    swap_halves: false,
                }
            };
            let total_bytes = codes_host.len() + scales_host.len() + 8;
            let small_manifest = TensorManifest {
                entries: [
                    (
                        name.clone(),
                        mk_entry(
                            safetensors::Dtype::U8,
                            vec![n, k / 2],
                            codes_host.len(),
                            crate::checkpoint::GLM_MLP_GATE_PROJ,
                            Some(scale_name.clone()),
                        ),
                    ),
                    (
                        scale_name.clone(),
                        mk_entry(
                            safetensors::Dtype::F8_E4M3,
                            vec![n, k / 16],
                            scales_host.len(),
                            "mlp.gate_proj.weight_scale",
                            None,
                        ),
                    ),
                    (
                        ws2_name.clone(),
                        mk_entry(
                            safetensors::Dtype::F32,
                            vec![],
                            4,
                            "mlp.gate_proj.weight_scale_2",
                            None,
                        ),
                    ),
                    (
                        in_scale_name.clone(),
                        mk_entry(
                            safetensors::Dtype::F32,
                            vec![],
                            4,
                            "mlp.gate_proj.input_scale",
                            None,
                        ),
                    ),
                ]
                .into(),
                resident_bytes: total_bytes,
            };
            let dequant_plan = crate::linear_plan::LayerDequantPlan::from_manifest(
                &small_manifest,
                0,
                crate::model_spec::LinearFormat::NvFp4,
            )?;
            let catalog = WeightCatalog {
                #[cfg(feature = "cuda")]
                dense: None,
                linear_format: crate::model_spec::LinearFormat::NvFp4,
                tensors: [
                    (
                        name.clone(),
                        StoredTensor::Bytes(stream.clone_htod(&codes_host)?),
                    ),
                    (
                        scale_name,
                        StoredTensor::Bytes(stream.clone_htod(&scales_host)?),
                    ),
                    (
                        ws2_name,
                        StoredTensor::Bytes(stream.clone_htod(&ws2.to_le_bytes())?),
                    ),
                    (
                        in_scale_name,
                        StoredTensor::Bytes(stream.clone_htod(&1.0f32.to_le_bytes())?),
                    ),
                ]
                .into(),
                manifest: small_manifest,
                bytes: total_bytes,
                upload_content_sha256: None,
                upload_hashed_bytes: None,
                load_wall_ms: 0.0,
                classic: None,
            };
            let arena = stream.alloc_zeros::<u8>(dequant_plan.bytes as usize)?;
            let scratch = Scratch {
                ptr: arena.device_ptr(stream).0,
                bytes: arena.len() as u64,
            };
            let mut layer = LayerLinearPlan::bind(&dequant_plan, &catalog, Some(&scratch), stream)?;
            layer.prepare(&blas, rows as u32)?;
            let x_dev = stream.clone_htod(&x_host)?;
            let y_dev = stream.alloc_zeros::<bf16>(rows * n)?;
            for &m in &[1usize, 8, 12, 32] {
                if m >= m_max {
                    layer.materialize(&blas, stream)?;
                }
                let mut y_view = TensorMut(view(
                    &y_dev,
                    stream,
                    0,
                    [m as u32, n as u32],
                    [n as u64, 1],
                )?);
                layer.run(
                    &blas,
                    crate::checkpoint::GLM_MLP_GATE_PROJ,
                    if m == 1 {
                        ExecutionPhase::Decode
                    } else {
                        ExecutionPhase::Prefill
                    },
                    view(&x_dev, stream, 0, [m as u32, k as u32], [k as u64, 1])?,
                    &mut y_view,
                )?;
                let got = stream.clone_dtoh(&y_dev)?;
                let total = m * n;
                let bit_mismatches = crate::verify::bit_mismatches(
                    "nvfp4.skinny",
                    &got[..total],
                    &ref_m32[..total],
                )?;
                let (max_abs, rmse) =
                    crate::verify::max_abs_rmse("nvfp4.skinny", &got[..total], &ref_m32[..total])?;
                if m <= crate::linear_plan::MAX_SKINNY_ROWS {
                    ensure!(
                        bit_mismatches == 0,
                        "nvfp4 M={m} direct kernel bit_mismatches={bit_mismatches}/{total}"
                    );
                } else {
                    ensure!(
                        max_abs <= 0.03125 && rmse <= 0.004,
                        "nvfp4 M={m} numerical bound exceeded: max_abs={max_abs} rmse={rmse}"
                    );
                }
                println!(
                    "PASS NVFP4_GATE_A m={m} bit_mismatches={bit_mismatches}/{total} max_abs={max_abs:.6} rmse={rmse:.6}"
                );
            }

            let swapped_codes: Vec<u8> = codes_host.iter().map(|&b| b.rotate_left(4)).collect();
            let swapped_dev = stream.clone_htod(&swapped_codes)?;
            let scales_dev = stream.clone_htod(&scales_host)?;
            let ws2_dev = stream.clone_htod(&[ws2])?;
            let mut bad_y = TensorMut(view(&y_dev, stream, 0, [1, n as u32], [n as u64, 1])?);
            blas.linear_typed_bound(
                ExecutionPhase::Decode,
                LinearWeightRef::NvFp4 {
                    codes: view(
                        &swapped_dev,
                        stream,
                        0,
                        [n as u32, (k / 2) as u32],
                        [(k / 2) as u64, 1],
                    )?,
                    scale: view(
                        &scales_dev,
                        stream,
                        0,
                        [n as u32, (k / 16) as u32],
                        [(k / 16) as u64, 1],
                    )?,
                    global_scale: view(&ws2_dev, stream, 0, [1], [1])?,
                },
                view(&x_dev, stream, 0, [1, k as u32], [k as u64, 1])?,
                &mut bad_y,
                crate::linear_plan::MAX_SKINNY_ROWS,
            )?;
            let bad_got = stream.clone_dtoh(&y_dev)?;
            let swap_bit_mismatches = (0..n)
                .filter(|&i| bad_got[i].to_bits() != ref_m32[i].to_bits())
                .count();
            ensure!(
                swap_bit_mismatches >= 240,
                "nibble-swap control escaped: swap_bit_mismatches={swap_bit_mismatches}/{n}"
            );

            let bad_ws2_dev = stream.clone_htod(&[ws2 * 1.25])?;
            let codes_dev = stream.clone_htod(&codes_host)?;
            let mut bad_ws2_y = TensorMut(view(&y_dev, stream, 0, [1, n as u32], [n as u64, 1])?);
            blas.linear_typed_bound(
                ExecutionPhase::Decode,
                LinearWeightRef::NvFp4 {
                    codes: view(
                        &codes_dev,
                        stream,
                        0,
                        [n as u32, (k / 2) as u32],
                        [(k / 2) as u64, 1],
                    )?,
                    scale: view(
                        &scales_dev,
                        stream,
                        0,
                        [n as u32, (k / 16) as u32],
                        [(k / 16) as u64, 1],
                    )?,
                    global_scale: view(&bad_ws2_dev, stream, 0, [1], [1])?,
                },
                view(&x_dev, stream, 0, [1, k as u32], [k as u64, 1])?,
                &mut bad_ws2_y,
                crate::linear_plan::MAX_SKINNY_ROWS,
            )?;
            let bad_ws2_got = stream.clone_dtoh(&y_dev)?;
            let ws2_bit_mismatches = (0..n)
                .filter(|&i| bad_ws2_got[i].to_bits() != ref_m32[i].to_bits())
                .count();
            ensure!(
                ws2_bit_mismatches >= 240,
                "ws2 perturbation control escaped: ws2_bit_mismatches={ws2_bit_mismatches}/{n}"
            );
            println!(
                "PASS NVFP4_GATE_A_CONTROLS swap_bit_mismatches={swap_bit_mismatches}/{n} ws2_bit_mismatches={ws2_bit_mismatches}/{n}"
            );

            let parallel_ref = |w_host: &[bf16],
                                x_all: &[bf16],
                                rows_total: usize,
                                width: usize|
             -> Result<Vec<bf16>> {
                let out_cols = w_host.len() / width;
                let workers = std::thread::available_parallelism()
                    .map(std::num::NonZeroUsize::get)
                    .unwrap_or(4)
                    .min(16)
                    .min(rows_total.max(1));
                let chunk_rows = rows_total.div_ceil(workers);
                let mut out = vec![bf16::ZERO; rows_total * out_cols];
                std::thread::scope(|s| -> Result<()> {
                    let mut handles = Vec::new();
                    for (x_chunk, out_chunk) in x_all
                        .chunks(chunk_rows * width)
                        .zip(out.chunks_mut(chunk_rows * out_cols))
                    {
                        handles.push(s.spawn(move || -> Result<()> {
                            let part = nvfp4_linear_reference(w_host, x_chunk, width)?;
                            out_chunk.copy_from_slice(&part);
                            Ok(())
                        }));
                    }
                    for h in handles {
                        h.join().map_err(|_| {
                            anyhow::anyhow!("nvfp4_linear_reference thread panicked")
                        })??;
                    }
                    Ok(())
                })?;
                Ok(out)
            };

            let rounding_bf16 = |r: usize, c: usize, phase: usize| -> bf16 {
                let exp_idx = ((r * 31 + c * 23 + 7 + phase * 5) % 29) % 9;
                let biased_exp = (121 + exp_idx) as u16;
                let frac = (((r * 83 + c * 59 + 19 + phase * 13) % 251) & 0x7f) as u16;
                let sign = if (r * 19 + c * 3 + 5 + phase * 17) % 199 < 99 {
                    0x8000u16
                } else {
                    0u16
                };
                bf16::from_bits(sign | (biased_exp << 7) | frac)
            };
            let score_and_bits = |cand: &[bf16], want: &[bf16]| -> Result<(usize, f64, f64)> {
                let bits = crate::verify::bit_mismatches("nvfp4", cand, want)?;
                let (max_abs, rmse) = crate::verify::max_abs_rmse("nvfp4", cand, want)?;
                Ok((bits, max_abs, rmse))
            };

            let canary = bf16::from_bits(0x7fc1);
            let mut mma_defects = 0usize;
            for (set_name, is_rounding) in [("exact", false), ("rounding", true)] {
                let mut set_lt_bits = 0usize;
                let mut set_fp64_bits = 0usize;
                for (n_s, k_s) in [
                    (67usize, 48usize),
                    (1024, 5120),
                    (256, 6144),
                    (512, 17408),
                    (256, 5120),
                    (127, 48),
                    (129, 80),
                    (129, 5120),
                    (128, 6144),
                    (127, 17408),
                ] {
                    let s_codes: Vec<u8> = (0..n_s * (k_s / 2))
                        .map(|i| {
                            let r = i / (k_s / 2);
                            let lo = ((i * 37 + r * 71 + 3) % 16) as u8;
                            let hi = ((i * 97 + r * 131 + 11) % 16) as u8;
                            lo | (hi << 4)
                        })
                        .collect();
                    let s_scales: Vec<u8> = (0..n_s * (k_s / 16))
                        .map(|i| {
                            let r = i / (k_s / 16);
                            let g = i % (k_s / 16);
                            let (exp, sign) = if is_rounding {
                                (
                                    2u8 + (((r * 13 + g * 7 + 1) % 19) % 9) as u8,
                                    if (i * 17 + g) % 103 < 51 { 0x80u8 } else { 0u8 },
                                )
                            } else {
                                (
                                    5u8 + ((r * 13 + g * 3 + 1) % 4) as u8,
                                    if (i * 17 + g) % 11 == 0 { 0x80u8 } else { 0u8 },
                                )
                            };
                            let mant = ((r * 29 + g * 5 + 2) % 8) as u8;
                            sign | (exp << 3) | mant
                        })
                        .collect();
                    let s_ws2 = if is_rounding {
                        1.0f32 / 2903.0f32
                    } else {
                        0.003_906_25f32
                    };
                    let s_weight_host: Vec<bf16> = (0..n_s)
                        .flat_map(|r| {
                            let rc = &s_codes[r * (k_s / 2)..(r + 1) * (k_s / 2)];
                            let rs = &s_scales[r * (k_s / 16)..(r + 1) * (k_s / 16)];
                            (0..k_s).map(move |c| {
                                let byte = rc[c / 2];
                                let nib = if c % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                                nvfp4_effective_weight(nib, rs[c / 16], s_ws2)
                            })
                        })
                        .collect();
                    let panel_boundary = (127..=129).contains(&n_s);
                    let rows: &[usize] = if panel_boundary {
                        &[64, 65, 127, 128, 129]
                    } else {
                        &[17, 32, 64, 256, 3543]
                    };
                    let max_m = *rows.last().unwrap();
                    let s_x_host: Vec<bf16> = (0..max_m * k_s)
                        .map(|i| {
                            let r = i / k_s;
                            let c = i % k_s;
                            if is_rounding {
                                rounding_bf16(r, c, 0)
                            } else {
                                bf16::from_f32(
                                    (((r * 67 + c * 43 + 19) % 251) as f32 - 125.0) / 128.0,
                                )
                            }
                        })
                        .collect();
                    if is_rounding {
                        let mut exp_mask = 0u16;
                        let mut frac_seen = [0u64; 2];
                        for &v in &s_x_host {
                            let b = v.to_bits();
                            let e = (b >> 7) & 0xff;
                            ensure!(
                                (121..=129).contains(&e),
                                "rounding set exponent {e} outside 2^-6..2^2"
                            );
                            exp_mask |= 1u16 << (e - 121);
                            let f = (b & 0x7f) as usize;
                            frac_seen[f >> 6] |= 1u64 << (f & 63);
                        }
                        ensure!(
                            exp_mask == 0x1ff && frac_seen == [u64::MAX, u64::MAX],
                            "rounding set incomplete BF16 coverage [{n_s},{k_s}]: exp_mask={exp_mask:#x}"
                        );
                    }
                    let s_ref_fp64 = parallel_ref(&s_weight_host, &s_x_host, max_m, k_s)?;
                    let s_codes_dev = stream.clone_htod(&s_codes)?;
                    let s_scales_dev = stream.clone_htod(&s_scales)?;
                    let s_ws2_dev = stream.clone_htod(&[s_ws2])?;
                    let s_x_dev = stream.clone_htod(&s_x_host)?;
                    let s_mat_dev = stream.alloc_zeros::<bf16>(n_s * k_s)?;
                    let codes_v = view(
                        &s_codes_dev,
                        stream,
                        0,
                        [n_s as u32, (k_s / 2) as u32],
                        [(k_s / 2) as u64, 1],
                    )?;
                    let scales_v = view(
                        &s_scales_dev,
                        stream,
                        0,
                        [n_s as u32, (k_s / 16) as u32],
                        [(k_s / 16) as u64, 1],
                    )?;
                    let ws2_v = view(&s_ws2_dev, stream, 0, [1], [1])?;
                    let mat_v = view(
                        &s_mat_dev,
                        stream,
                        0,
                        [n_s as u32, k_s as u32],
                        [k_s as u64, 1],
                    )?;
                    blas.nvfp4_ops()?.materialize(
                        stream,
                        codes_v,
                        scales_v,
                        ws2_v,
                        &mut TensorMut(mat_v),
                    )?;

                    let mut m64_reference = Vec::new();
                    if panel_boundary {
                        // Three 43-row calls cover the 129 rows with the M64 kernel.
                        let block = 43;
                        let reference = stream.alloc_zeros::<bf16>(block * n_s)?;
                        for row in (0..max_m).step_by(block) {
                            blas.nvfp4_ops()?.gemm(
                                stream,
                                codes_v,
                                scales_v,
                                ws2_v,
                                view(
                                    &s_x_dev,
                                    stream,
                                    row * k_s,
                                    [block as u32, k_s as u32],
                                    [k_s as u64, 1],
                                )?,
                                &mut TensorMut(view(
                                    &reference,
                                    stream,
                                    0,
                                    [block as u32, n_s as u32],
                                    [n_s as u64, 1],
                                )?),
                            )?;
                            m64_reference.extend(stream.clone_dtoh(&reference)?);
                        }
                    }
                    for &m_s in rows {
                        blas.prepare_fixed(m_s as u32, n_s as u32, k_s as u32)?;
                        let x_v = view(
                            &s_x_dev,
                            stream,
                            0,
                            [m_s as u32, k_s as u32],
                            [k_s as u64, 1],
                        )?;
                        let lt_dev = stream.alloc_zeros::<bf16>(m_s * n_s)?;
                        blas.linear_typed(
                            ExecutionPhase::Prefill,
                            LinearWeightRef::Bf16(mat_v),
                            x_v,
                            &mut TensorMut(view(
                                &lt_dev,
                                stream,
                                0,
                                [m_s as u32, n_s as u32],
                                [n_s as u64, 1],
                            )?),
                        )?;
                        let got_lt = stream.clone_dtoh(&lt_dev)?;

                        let prefix = 8;
                        let guarded = vec![canary; prefix + (m_s + 1) * n_s];
                        let eager_dev = stream.clone_htod(&guarded)?;
                        let graph_dev = stream.clone_htod(&guarded)?;
                        let eager_v = view(
                            &eager_dev,
                            stream,
                            prefix,
                            [m_s as u32, n_s as u32],
                            [n_s as u64, 1],
                        )?;
                        let graph_v = view(
                            &graph_dev,
                            stream,
                            prefix,
                            [m_s as u32, n_s as u32],
                            [n_s as u64, 1],
                        )?;
                        device.finish_upload()?;
                        blas.nvfp4_ops()?.gemm(
                            stream,
                            codes_v,
                            scales_v,
                            ws2_v,
                            x_v,
                            &mut TensorMut(eager_v),
                        )?;
                        {
                            use cudarc::driver::sys;
                            stream.synchronize()?;
                            stream.begin_capture(
                                sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                            )?;
                            let launched = blas.nvfp4_ops()?.gemm(
                                stream,
                                codes_v,
                                scales_v,
                                ws2_v,
                                x_v,
                                &mut TensorMut(graph_v),
                            );
                            let captured = stream.end_capture(sys::CUgraphInstantiate_flags(0));
                            launched?;
                            captured?.context("empty NVFP4 MMA graph")?.launch()?;
                        }
                        stream.synchronize()?;
                        let got_eager = stream.clone_dtoh(&eager_dev)?;
                        let got_graph = stream.clone_dtoh(&graph_dev)?;
                        let (eager_guard, got_eager) = got_eager.split_at(prefix);
                        let (graph_guard, got_graph) = got_graph.split_at(prefix);
                        let count = m_s * n_s;
                        ensure!(
                            got_eager[..count].iter().all(|v| v.is_finite())
                                && got_graph[..count].iter().all(|v| v.is_finite()),
                            "nonfinite NVFP4 MMA output set={set_name} [{n_s},{k_s}] m={m_s}"
                        );
                        ensure!(
                            eager_guard
                                .iter()
                                .chain(graph_guard)
                                .chain(&got_eager[count..])
                                .chain(&got_graph[count..])
                                .all(|v| v.to_bits() == canary.to_bits()),
                            "NVFP4 MMA overwrote a canary set={set_name} [{n_s},{k_s}] m={m_s}"
                        );
                        if panel_boundary {
                            let mismatches = crate::verify::bit_mismatches(
                                "nvfp4.m64",
                                &got_eager[..count],
                                &m64_reference[..count],
                            )?;
                            mma_defects += usize::from(mismatches != 0);
                            println!(
                                "NVFP4_PANEL set={set_name} m={m_s} n={n_s} k={k_s} words={count} m64_diffs={mismatches} guard_changes=0"
                            );
                            record_words(&got_eager[..count])?;
                        }
                        if !is_rounding && (m_s, n_s, k_s) == (129, 129, 5120) {
                            let swapped: Vec<_> =
                                s_codes.iter().map(|b| b.rotate_left(4)).collect();
                            let swapped = stream.clone_htod(&swapped)?;
                            blas.nvfp4_ops()?.gemm(
                                stream,
                                view(&swapped, stream, 0, codes_v.shape, codes_v.stride)?,
                                scales_v,
                                ws2_v,
                                x_v,
                                &mut TensorMut(eager_v),
                            )?;
                            let mutant = stream.clone_dtoh(&eager_dev)?;
                            let bits = crate::verify::bit_mismatches(
                                "nvfp4.m128.swapped",
                                &mutant[prefix..prefix + count],
                                &got_eager[..count],
                            )?;
                            ensure!(bits > 0, "NVFP4 M128 nibble-swap control escaped");
                            println!("PASS NVFP4_M128_NIBBLE_CONTROL changed={bits}/{count}");
                        }
                        let graph_bits = crate::verify::bit_mismatches(
                            "nvfp4.graph",
                            &got_eager[..count],
                            &got_graph[..count],
                        )?;
                        let (lt_bits, max_lt, rmse_lt) =
                            score_and_bits(&got_eager[..count], &got_lt)?;
                        let (fp64_bits, max_fp64, rmse_fp64) =
                            score_and_bits(&got_eager[..count], &s_ref_fp64[..count])?;
                        set_lt_bits += lt_bits;
                        set_fp64_bits += fp64_bits;
                        let bad = graph_bits != 0
                            || max_lt > 0.03125
                            || rmse_lt > 0.004
                            || max_fp64 > 0.03125
                            || rmse_fp64 > 0.004;
                        mma_defects += usize::from(bad);
                        println!(
                            "{} NVFP4_MMA set={set_name} shape=[{n_s},{k_s}] m={m_s} graph_bits={graph_bits} lt_bits={lt_bits}/{count} lt_max_abs={max_lt:.6} lt_rmse={rmse_lt:.6} fp64_bits={fp64_bits}/{count} fp64_max_abs={max_fp64:.6} fp64_rmse={rmse_fp64:.6}",
                            if bad { "DEFECT" } else { "PASS" }
                        );
                    }

                    if (n_s, k_s) == (512, 17408) {
                        let groups = k_s / 16;
                        let mut rot_scales = s_scales.clone();
                        for r in 0..n_s {
                            let row = &mut rot_scales[r * groups..(r + 1) * groups];
                            for q in row.as_chunks_mut::<4>().0 {
                                q.rotate_left(1);
                            }
                        }
                        let rot_dev = stream.clone_htod(&rot_scales)?;
                        let rot_v = view(
                            &rot_dev,
                            stream,
                            0,
                            [n_s as u32, groups as u32],
                            [groups as u64, 1],
                        )?;
                        for m_ctrl in [64usize, 256] {
                            let ctrl_out = stream.alloc_zeros::<bf16>(m_ctrl * n_s)?;
                            blas.nvfp4_ops()?.gemm(
                                stream,
                                codes_v,
                                rot_v,
                                ws2_v,
                                view(
                                    &s_x_dev,
                                    stream,
                                    0,
                                    [m_ctrl as u32, k_s as u32],
                                    [k_s as u64, 1],
                                )?,
                                &mut TensorMut(view(
                                    &ctrl_out,
                                    stream,
                                    0,
                                    [m_ctrl as u32, n_s as u32],
                                    [n_s as u64, 1],
                                )?),
                            )?;
                            let got_ctrl = stream.clone_dtoh(&ctrl_out)?;
                            let (_, max_abs, rmse) =
                                score_and_bits(&got_ctrl, &s_ref_fp64[..m_ctrl * n_s])?;
                            ensure!(
                                max_abs >= 0.3125 && rmse >= 0.040,
                                "NVFP4 MMA scale-quartet control escaped set={set_name} m={m_ctrl}: max_abs={max_abs} rmse={rmse}"
                            );
                            println!(
                                "PASS NVFP4_MMA_SCALE_QUARTET_CONTROL set={set_name} m={m_ctrl} max_abs={max_abs:.6} rmse={rmse:.6}"
                            );
                        }
                    }
                }
                if is_rounding {
                    ensure!(
                        set_lt_bits > 0 && set_fp64_bits > 0,
                        "rounding set failed to exercise accumulation order: lt_bits={set_lt_bits} fp64_bits={set_fp64_bits}"
                    );
                }

                for (n_inv, k_inv) in [(67usize, 48usize), (256, 5120)] {
                    let b_codes: Vec<u8> = (0..n_inv * (k_inv / 2))
                        .map(|i| {
                            let lo = ((i * 53 + 7) % 16) as u8;
                            let hi = ((i * 89 + 13) % 16) as u8;
                            lo | (hi << 4)
                        })
                        .collect();
                    let b_scales: Vec<u8> = (0..n_inv * (k_inv / 16))
                        .map(|i| {
                            let (exp, sign) = if is_rounding {
                                (
                                    2u8 + (((i * 23 + 2) % 19) % 9) as u8,
                                    if (i * 19) % 103 < 51 { 0x80u8 } else { 0u8 },
                                )
                            } else {
                                (
                                    5u8 + ((i * 23 + 2) % 4) as u8,
                                    if (i * 19) % 9 == 0 { 0x80u8 } else { 0u8 },
                                )
                            };
                            let mant = ((i * 41 + 3) % 8) as u8;
                            sign | (exp << 3) | mant
                        })
                        .collect();
                    let b_ws2 = if is_rounding {
                        1.0f32 / 2903.0f32
                    } else {
                        0.003_906_25f32
                    };
                    let b_weight_host: Vec<bf16> = (0..n_inv)
                        .flat_map(|r| {
                            let rc = &b_codes[r * (k_inv / 2)..(r + 1) * (k_inv / 2)];
                            let rs = &b_scales[r * (k_inv / 16)..(r + 1) * (k_inv / 16)];
                            (0..k_inv).map(move |c| {
                                let byte = rc[c / 2];
                                let nib = if c % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                                nvfp4_effective_weight(nib, rs[c / 16], b_ws2)
                            })
                        })
                        .collect();
                    let b_codes_dev = stream.clone_htod(&b_codes)?;
                    let b_scales_dev = stream.clone_htod(&b_scales)?;
                    let b_ws2_dev = stream.clone_htod(&[b_ws2])?;
                    let codes_v = view(
                        &b_codes_dev,
                        stream,
                        0,
                        [n_inv as u32, (k_inv / 2) as u32],
                        [(k_inv / 2) as u64, 1],
                    )?;
                    let scales_v = view(
                        &b_scales_dev,
                        stream,
                        0,
                        [n_inv as u32, (k_inv / 16) as u32],
                        [(k_inv / 16) as u64, 1],
                    )?;
                    let ws2_v = view(&b_ws2_dev, stream, 0, [1], [1])?;
                    let x_probe: Vec<bf16> = (0..k_inv)
                        .map(|c| {
                            if is_rounding {
                                rounding_bf16(0, c, 1)
                            } else {
                                bf16::from_f32((((c * 73 + 29) % 251) as f32 - 125.0) / 128.0)
                            }
                        })
                        .collect();
                    let x_bg: Vec<bf16> = (0..256 * k_inv)
                        .map(|i| {
                            let q = i / k_inv;
                            let c = i % k_inv;
                            if is_rounding {
                                rounding_bf16(q + 1, c, 2)
                            } else {
                                bf16::from_f32(
                                    (((q * 131 + c * 59 + 11) % 241) as f32 - 120.0) / 128.0,
                                )
                            }
                        })
                        .collect();
                    let mut x_batch_dev = stream.alloc_zeros::<bf16>(256 * k_inv)?;
                    let y_batch_dev = stream.alloc_zeros::<bf16>(256 * n_inv)?;
                    let mut x_init = x_bg[..17 * k_inv].to_vec();
                    x_init[..k_inv].copy_from_slice(&x_probe);
                    stream.memcpy_htod(&x_init, &mut x_batch_dev.slice_mut(..17 * k_inv))?;
                    blas.nvfp4_ops()?.gemm(
                        stream,
                        codes_v,
                        scales_v,
                        ws2_v,
                        view(
                            &x_batch_dev,
                            stream,
                            0,
                            [17, k_inv as u32],
                            [k_inv as u64, 1],
                        )?,
                        &mut TensorMut(view(
                            &y_batch_dev,
                            stream,
                            0,
                            [17, n_inv as u32],
                            [n_inv as u64, 1],
                        )?),
                    )?;
                    let ref_row = stream.clone_dtoh(&y_batch_dev.slice(..n_inv))?;
                    let b_mat_dev = stream.alloc_zeros::<bf16>(n_inv * k_inv)?;
                    let b_mat_v = view(
                        &b_mat_dev,
                        stream,
                        0,
                        [n_inv as u32, k_inv as u32],
                        [k_inv as u64, 1],
                    )?;
                    blas.nvfp4_ops()?.materialize(
                        stream,
                        codes_v,
                        scales_v,
                        ws2_v,
                        &mut TensorMut(b_mat_v),
                    )?;
                    blas.prepare_fixed(17, n_inv as u32, k_inv as u32)?;
                    let lt_probe_dev = stream.alloc_zeros::<bf16>(17 * n_inv)?;
                    blas.linear_typed(
                        ExecutionPhase::Prefill,
                        LinearWeightRef::Bf16(b_mat_v),
                        view(
                            &x_batch_dev,
                            stream,
                            0,
                            [17, k_inv as u32],
                            [k_inv as u64, 1],
                        )?,
                        &mut TensorMut(view(
                            &lt_probe_dev,
                            stream,
                            0,
                            [17, n_inv as u32],
                            [n_inv as u64, 1],
                        )?),
                    )?;
                    let got_lt_probe = stream.clone_dtoh(&lt_probe_dev.slice(..n_inv))?;
                    let (probe_lt_bits, _, _) = score_and_bits(&ref_row, &got_lt_probe)?;
                    let probe_fp64 = nvfp4_linear_reference(&b_weight_host, &x_probe, k_inv)?;
                    let (probe_fp64_bits, _, _) = score_and_bits(&ref_row, &probe_fp64)?;
                    let mut placements = 0usize;
                    let mut diff_bits = 0usize;
                    for m_b in [17usize, 63, 64, 65, 127, 128, 129, 256] {
                        let mut x_buf = x_bg[..m_b * k_inv].to_vec();
                        for r in 0..m_b {
                            x_buf[r * k_inv..(r + 1) * k_inv].copy_from_slice(&x_probe);
                            if r > 0 {
                                x_buf[(r - 1) * k_inv..r * k_inv]
                                    .copy_from_slice(&x_bg[(r - 1) * k_inv..r * k_inv]);
                            }
                            stream
                                .memcpy_htod(&x_buf, &mut x_batch_dev.slice_mut(..m_b * k_inv))?;
                            blas.nvfp4_ops()?.gemm(
                                stream,
                                codes_v,
                                scales_v,
                                ws2_v,
                                view(
                                    &x_batch_dev,
                                    stream,
                                    0,
                                    [m_b as u32, k_inv as u32],
                                    [k_inv as u64, 1],
                                )?,
                                &mut TensorMut(view(
                                    &y_batch_dev,
                                    stream,
                                    0,
                                    [m_b as u32, n_inv as u32],
                                    [n_inv as u64, 1],
                                )?),
                            )?;
                            let got = stream.clone_dtoh(&y_batch_dev.slice(..m_b * n_inv))?;
                            let row_got = &got[r * n_inv..(r + 1) * n_inv];
                            let other_got =
                                &got[((r + 1) % m_b) * n_inv..((r + 1) % m_b + 1) * n_inv];
                            ensure!(
                                row_got
                                    .iter()
                                    .zip(other_got)
                                    .any(|(a, b)| a.to_bits() != b.to_bits()),
                                "batch-invariance background row aliased probe row set={set_name} [{n_inv},{k_inv}] m={m_b} r={r}"
                            );
                            diff_bits += row_got
                                .iter()
                                .zip(&ref_row)
                                .filter(|(a, b)| a.to_bits() != b.to_bits())
                                .count();
                            placements += 1;
                        }
                    }
                    ensure!(
                        placements == 849 && diff_bits == 0,
                        "NVFP4 MMA batch invariance failed set={set_name} [{n_inv},{k_inv}]: placements={placements} diff_bits={diff_bits}"
                    );
                    println!(
                        "PASS NVFP4_MMA_BATCH_INVARIANCE set={set_name} shape=[{n_inv},{k_inv}] placements={placements} diff_bits={diff_bits} probe_lt_bits={probe_lt_bits}/{n_inv} probe_fp64_bits={probe_fp64_bits}/{n_inv}"
                    );
                }
            }
            ensure!(mma_defects == 0, "NVFP4 MMA sweep defects={mma_defects}");

            {
                let m_below = m_max - 1;
                let m_at = m_max;
                let x_bound_host: Vec<bf16> = (0..m_at * k)
                    .map(|i| {
                        bf16::from_f32((((i * 47 + (i / k) * 61) % 251) as f32 - 125.0) / 128.0)
                    })
                    .collect();
                let ref_bound = parallel_ref(&weight_host, &x_bound_host, m_at, k)?;
                let x_bound_dev = stream.clone_htod(&x_bound_host)?;
                let y_bound_dev = stream.alloc_zeros::<bf16>(m_at * n)?;

                let layer_no_arena = LayerLinearPlan::bind(&dequant_plan, &catalog, None, stream)?;
                layer_no_arena.prepare(&blas, m_below as u32)?;
                layer_no_arena.run(
                    &blas,
                    crate::checkpoint::GLM_MLP_GATE_PROJ,
                    ExecutionPhase::Prefill,
                    view(
                        &x_bound_dev,
                        stream,
                        0,
                        [m_below as u32, k as u32],
                        [k as u64, 1],
                    )?,
                    &mut TensorMut(view(
                        &y_bound_dev,
                        stream,
                        0,
                        [m_below as u32, n as u32],
                        [n as u64, 1],
                    )?),
                )?;
                let got_no_arena = stream.clone_dtoh(&y_bound_dev.slice(..m_below * n))?;
                let mut max_no_arena = 0.0f32;
                let mut sq_no_arena = 0.0f64;
                for (&a, &b) in got_no_arena.iter().zip(&ref_bound[..m_below * n]) {
                    let d = (a.to_f32() - b.to_f32()).abs();
                    max_no_arena = max_no_arena.max(d);
                    sq_no_arena += f64::from(d) * f64::from(d);
                }
                let rmse_no_arena = (sq_no_arena / (m_below * n) as f64).sqrt() as f32;
                ensure!(
                    max_no_arena <= 0.03125 && rmse_no_arena <= 0.004,
                    "arena=None m_max-1={m_below} out of bounds: max_abs={max_no_arena} rmse={rmse_no_arena}"
                );
                ensure!(
                    layer_no_arena
                        .run(
                            &blas,
                            crate::checkpoint::GLM_MLP_GATE_PROJ,
                            ExecutionPhase::Prefill,
                            view(
                                &x_bound_dev,
                                stream,
                                0,
                                [m_at as u32, k as u32],
                                [k as u64, 1],
                            )?,
                            &mut TensorMut(view(
                                &y_bound_dev,
                                stream,
                                0,
                                [m_at as u32, n as u32],
                                [n as u64, 1],
                            )?),
                        )
                        .is_err(),
                    "arena=None accepted m_max={m_at} without materialization arena"
                );
                ensure!(
                    blas.linear_typed_bound(
                        ExecutionPhase::Prefill,
                        LinearWeightRef::NvFp4 {
                            codes: view(
                                &codes_dev,
                                stream,
                                0,
                                [n as u32, (k / 2) as u32],
                                [(k / 2) as u64, 1],
                            )?,
                            scale: view(
                                &scales_dev,
                                stream,
                                0,
                                [n as u32, (k / 16) as u32],
                                [(k / 16) as u64, 1],
                            )?,
                            global_scale: view(&ws2_dev, stream, 0, [1], [1])?,
                        },
                        view(
                            &x_bound_dev,
                            stream,
                            0,
                            [m_at as u32, k as u32],
                            [k as u64, 1],
                        )?,
                        &mut TensorMut(view(
                            &y_bound_dev,
                            stream,
                            0,
                            [m_at as u32, n as u32],
                            [n as u64, 1],
                        )?),
                        0,
                    )
                    .is_err(),
                    "Blas::linear_typed_bound accepted direct NVFP4 at m_max={m_at}"
                );

                let arena_zero = stream.alloc_zeros::<u8>(dequant_plan.bytes as usize)?;
                let scratch_zero = Scratch {
                    ptr: arena_zero.device_ptr(stream).0,
                    bytes: arena_zero.len() as u64,
                };
                let mut layer_zero =
                    LayerLinearPlan::bind(&dequant_plan, &catalog, Some(&scratch_zero), stream)?;
                layer_zero.prepare(&blas, m_below as u32)?;
                layer_zero.prepare(&blas, m_at as u32)?;
                layer_zero.run(
                    &blas,
                    crate::checkpoint::GLM_MLP_GATE_PROJ,
                    ExecutionPhase::Prefill,
                    view(
                        &x_bound_dev,
                        stream,
                        0,
                        [m_below as u32, k as u32],
                        [k as u64, 1],
                    )?,
                    &mut TensorMut(view(
                        &y_bound_dev,
                        stream,
                        0,
                        [m_below as u32, n as u32],
                        [n as u64, 1],
                    )?),
                )?;
                let arena_bytes_after_below = stream.clone_dtoh(&arena_zero)?;
                ensure!(
                    arena_bytes_after_below.iter().all(|&b| b == 0),
                    "m_max-1={m_below} modified materialization arena"
                );
                let got_below = stream.clone_dtoh(&y_bound_dev.slice(..m_below * n))?;
                ensure!(
                    got_below
                        .iter()
                        .zip(&got_no_arena)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "arena=Some(zero) m_max-1={m_below} differed from arena=None"
                );

                layer_zero.run(
                    &blas,
                    crate::checkpoint::GLM_MLP_GATE_PROJ,
                    ExecutionPhase::Prefill,
                    view(
                        &x_bound_dev,
                        stream,
                        0,
                        [m_at as u32, k as u32],
                        [k as u64, 1],
                    )?,
                    &mut TensorMut(view(
                        &y_bound_dev,
                        stream,
                        0,
                        [m_at as u32, n as u32],
                        [n as u64, 1],
                    )?),
                )?;
                let got_unmat_at = stream.clone_dtoh(&y_bound_dev)?;
                ensure!(
                    got_unmat_at.iter().all(|v| v.to_f32() == 0.0),
                    "m_max={m_at} did not dispatch cuBLASLt on materialization arena"
                );

                layer_zero.materialize(&blas, stream)?;
                layer_zero.run(
                    &blas,
                    crate::checkpoint::GLM_MLP_GATE_PROJ,
                    ExecutionPhase::Prefill,
                    view(
                        &x_bound_dev,
                        stream,
                        0,
                        [m_at as u32, k as u32],
                        [k as u64, 1],
                    )?,
                    &mut TensorMut(view(
                        &y_bound_dev,
                        stream,
                        0,
                        [m_at as u32, n as u32],
                        [n as u64, 1],
                    )?),
                )?;
                let got_mat_at = stream.clone_dtoh(&y_bound_dev)?;
                record_words(&got_below)?;
                record_words(&got_mat_at)?;
                let mut max_at = 0.0f32;
                let mut sq_at = 0.0f64;
                for (&a, &b) in got_mat_at.iter().zip(&ref_bound) {
                    let d = (a.to_f32() - b.to_f32()).abs();
                    max_at = max_at.max(d);
                    sq_at += f64::from(d) * f64::from(d);
                }
                let rmse_at = (sq_at / (m_at * n) as f64).sqrt() as f32;
                ensure!(
                    max_at <= 0.03125 && rmse_at <= 0.004,
                    "m_max={m_at} materialized cuBLASLt out of bounds: max_abs={max_at} rmse={rmse_at}"
                );
                println!(
                    "PASS NVFP4_M_MAX_DISPATCH m_below={m_below} m_at={m_at} below_max_abs={max_no_arena:.6} below_rmse={rmse_no_arena:.6} at_max_abs={max_at:.6} at_rmse={rmse_at:.6}"
                );
            }

            if let Ok(golden_path) = std::env::var("FF_H3_IMAGE_PE_ORACLE_GOLDEN") {
                let bytes = std::fs::read(&golden_path)?;
                let st = safetensors::SafeTensors::deserialize(&bytes)?;
                for key in [
                    "lm_head",
                    "model__language_model__layers__0__linear_attn__in_proj_qkv",
                    "model__language_model__layers__3__mlp__down_proj",
                    "model__language_model__layers__3__self_attn__q_proj",
                ] {
                    let w_t = st.tensor(&format!("{key}__weight"))?;
                    let ws_t = st.tensor(&format!("{key}__weight_scale"))?;
                    let ws2_t = st.tensor(&format!("{key}__weight_scale_2"))?;
                    let ref_t = st.tensor(&format!("{key}__modelopt_bf16"))?;
                    let r_rows = ref_t.shape()[0];
                    let r_k = ref_t.shape()[1];
                    let w_dev = stream.clone_htod(w_t.data())?;
                    let ws_dev = stream.clone_htod(ws_t.data())?;
                    let ws2_val = f32::from_le_bytes(ws2_t.data()[..4].try_into()?);
                    let ws2_d = stream.clone_htod(&[ws2_val])?;
                    let out_d = stream.alloc_zeros::<bf16>(r_rows * r_k)?;
                    let mut out_v = TensorMut(view(
                        &out_d,
                        stream,
                        0,
                        [r_rows as u32, r_k as u32],
                        [r_k as u64, 1],
                    )?);
                    blas.nvfp4_ops()?.materialize(
                        stream,
                        view(
                            &w_dev,
                            stream,
                            0,
                            [r_rows as u32, (r_k / 2) as u32],
                            [(r_k / 2) as u64, 1],
                        )?,
                        view(
                            &ws_dev,
                            stream,
                            0,
                            [r_rows as u32, (r_k / 16) as u32],
                            [(r_k / 16) as u64, 1],
                        )?,
                        view(&ws2_d, stream, 0, [1], [1])?,
                        &mut out_v,
                    )?;
                    let got_bf16 = stream.clone_dtoh(&out_d)?;
                    let want_bf16: Vec<bf16> = ref_t
                        .data()
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|b| bf16::from_bits(u16::from_le_bytes(*b)))
                        .collect();
                    let diff_bits = got_bf16
                        .iter()
                        .zip(&want_bf16)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    ensure!(
                        diff_bits == 0,
                        "real-row CUDA dequant vs ModelOpt mismatch on {key}: diff_bits={diff_bits}"
                    );
                }
                println!("PASS NVFP4_GATE_A_REAL_ORACLE_ROWS diff_bits=0");
            }
            Ok(())
        })();
        let _ = std::fs::remove_dir_all(&root);
        result
    }
}

#[cfg(all(test, feature = "cuda"))]
#[path = "nvfp4_f16_tests.rs"]
mod nvfp4_f16_tests;
