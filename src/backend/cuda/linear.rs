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
#[path = "linear_tests.rs"]
mod tests;

#[cfg(all(test, feature = "cuda"))]
#[path = "nvfp4_f16_tests.rs"]
mod nvfp4_f16_tests;
