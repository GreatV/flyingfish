use super::super::super::engine::contracts::SeqRef;
use super::super::super::engine::contracts::Tensor;
use super::super::super::engine::contracts::TensorMut;
use super::super::super::engine::contracts::dense_layout;
use super::super::super::engine::contracts::spans_disjoint;
use super::super::super::engine::cubin;
use super::super::super::ops::linear::Fp8BlockPlan;
use super::super::super::ops::linear::Fp8Ops;
use super::super::super::ops::linear::Fp8ScaleRef;
use super::super::super::ops::linear::LinearWeightRef;
use crate::backend::gpu::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use crate::backend::setup::DeviceArchitecture;
use anyhow::{Result, ensure};
use half::bf16;
use safetensors::Dtype;
use std::sync::Arc;

pub(crate) fn fp8_lookup_vector_eligible(arch: &DeviceArchitecture) -> bool {
    match arch {
        DeviceArchitecture::Cuda(75 | 80 | 86 | 90 | 120 | 121) => true,
        DeviceArchitecture::Hip(gfx) => gfx == "gfx1100",
        _ => false,
    }
}

pub(crate) fn fp4_pack_default_bf16_supported(arch: &DeviceArchitecture) -> bool {
    !arch.fp16_stored_half()
}

pub(crate) fn fp4_pack_symbol(
    arch: &DeviceArchitecture,
    storage: Dtype,
    block: u32,
) -> Result<&'static str> {
    match (storage, block) {
        (Dtype::BF16, 16) => Ok("fp4_pack_e4m3_16"),
        (Dtype::BF16, 32) => Ok("fp4_pack_e8m0_32"),
        (Dtype::F16, 16) if arch.is_sm75() => Ok("fp4_pack_e4m3_16_f16"),
        (Dtype::F16, 32) if arch.is_sm75() => Ok("fp4_pack_e8m0_32_f16"),
        _ => anyhow::bail!(
            "unsupported FP4 block {block} and input storage {storage:?} on this device"
        ),
    }
}

#[derive(Clone, Copy)]
pub struct Fp4PackViews {
    pub input: Tensor<bf16, 2>,
    pub codes: Tensor<u8, 2>,
    pub scales: Tensor<u8, 2>,
    pub sequence: SeqRef,
}

#[derive(Clone, Copy)]
pub struct Fp8LookupViews {
    pub records: Tensor<u8, 3>,
    pub codes: Tensor<u8, 2>,
    pub scales: Tensor<u8, 2>,
    pub sequence: SeqRef,
}

/// Native lookup preparation followed by the shared block-scaled projection.
pub struct Fp8LookupProjection {
    prepare: Fp8LookupPlan,
    project: Fp8BlockPlan,
}

impl Fp8LookupProjection {
    pub fn new(
        ctx: &Arc<CudaContext>,
        lookup: Fp8LookupViews,
        weight: Tensor<u8, 2>,
        weight_scales: Tensor<u8, 2>,
        output: Tensor<bf16, 2>,
    ) -> Result<Self> {
        use crate::numerics::fp8::Fp8BlockScale;
        use crate::numerics::fp8::Fp8ScaleLayout;
        lookup_geometry(lookup)?;
        let spans = [
            (lookup.records.ptr, lookup.records.span_bytes),
            (lookup.codes.ptr, lookup.codes.span_bytes),
            (lookup.scales.ptr, lookup.scales.span_bytes),
            (lookup.sequence.ptr, 32),
            (weight.ptr, weight.span_bytes),
            (weight_scales.ptr, weight_scales.span_bytes),
            (output.ptr, output.span_bytes),
        ];
        for (i, &(p, n)) in spans.iter().enumerate() {
            for &(q, m) in &spans[i + 1..] {
                ensure!(
                    spans_disjoint(p, n, q, m)?,
                    "lookup projection views overlap"
                );
            }
        }
        let layout =
            Fp8ScaleLayout::Block(Fp8BlockScale::new([32, 32], safetensors::Dtype::F8_E8M0)?);
        let project = Fp8Ops::new(ctx)?.bind_block(
            LinearWeightRef::Fp8 {
                codes: weight,
                scale: Fp8ScaleRef::E8m0(weight_scales),
                layout,
            },
            lookup.codes,
            Fp8ScaleRef::E8m0(lookup.scales),
            &TensorMut(output),
        )?;
        Ok(Self {
            prepare: Fp8LookupPlan::new(ctx, lookup)?,
            project,
        })
    }

    pub fn run(&self, stream: &Arc<CudaStream>) -> Result<()> {
        self.prepare.run(stream)?;
        self.project.run(stream)
    }
}

fn lookup_geometry(v: Fp8LookupViews) -> Result<(i32, i32, i32, u32)> {
    v.records.validate()?;
    v.codes.validate()?;
    v.scales.validate()?;
    v.sequence.validate()?;
    let [rows, lookups, record_bytes] = v.records.shape;
    ensure!(
        record_bytes.is_multiple_of(33),
        "native lookup record extent"
    );
    let width = record_bytes / 33 * 32;
    let columns = u64::from(lookups) * u64::from(width);
    ensure!(
        rows <= i32::MAX as u32
            && lookups <= i32::MAX as u32
            && record_bytes <= i32::MAX as u32
            && columns <= u64::from(u32::MAX),
        "native lookup kernel extent"
    );
    ensure!(
        v.records.stride == dense_layout(v.records.shape)?.0,
        "native lookup records must be dense"
    );
    ensure!(
        v.codes.shape == [rows, columns as u32] && v.codes.stride == [columns, 1],
        "native lookup code extent"
    );
    ensure!(
        v.scales.shape == [rows, (columns / 32) as u32] && v.scales.stride == [columns / 32, 1],
        "native lookup scale extent"
    );
    let spans = [
        (v.records.ptr, v.records.span_bytes),
        (v.codes.ptr, v.codes.span_bytes),
        (v.scales.ptr, v.scales.span_bytes),
        (v.sequence.ptr, 32),
    ];
    for (index, &(ptr, bytes)) in spans.iter().enumerate() {
        for &(other, count) in &spans[index + 1..] {
            ensure!(
                spans_disjoint(ptr, bytes, other, count)?,
                "native lookup views overlap"
            );
        }
    }
    let grid = (u64::from(rows) * columns).div_ceil(256);
    ensure!(grid <= i32::MAX as u64, "native lookup launch extent");
    Ok((rows as i32, lookups as i32, width as i32, grid as u32))
}

/// Native lookup records decode in registers before shared activation preparation.
pub struct Fp8LookupPlan {
    kernel: CudaFunction,
    views: Fp8LookupViews,
    shape: [i32; 3],
    grid: LaunchConfig,
}

impl Fp8LookupPlan {
    pub fn new(ctx: &Arc<CudaContext>, views: Fp8LookupViews) -> Result<Self> {
        #[cfg(feature = "cuda")]
        let arch = DeviceArchitecture::Cuda(cubin::capability(ctx)?);
        #[cfg(feature = "rocm")]
        let arch = DeviceArchitecture::Hip(ctx.architecture().to_owned());
        Self::bind(ctx, views, fp8_lookup_vector_eligible(&arch))
    }

    fn bind(ctx: &Arc<CudaContext>, views: Fp8LookupViews, vector: bool) -> Result<Self> {
        let (rows, lookups, width, blocks) = lookup_geometry(views)?;
        let bases = views.records.ptr | views.codes.ptr | views.scales.ptr;
        let (symbol, threads) = if vector && width == 256 && bases.is_multiple_of(32) {
            ("fp8_lookup_prepare_vec8", 32)
        } else {
            ("fp8_lookup_prepare", 256)
        };
        Ok(Self {
            kernel: cubin::module(ctx, "quantize")?.load_function(symbol)?,
            views,
            shape: [rows, lookups, width],
            grid: LaunchConfig {
                grid_dim: (blocks, 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            },
        })
    }

    pub fn run(&self, stream: &Arc<CudaStream>) -> Result<()> {
        unsafe {
            stream
                .launch_builder(&self.kernel)
                .arg(&self.views.records.ptr)
                .arg(&self.views.codes.ptr)
                .arg(&self.views.scales.ptr)
                .arg(&self.views.sequence.ptr)
                .arg(&self.shape[0])
                .arg(&self.shape[1])
                .arg(&self.shape[2])
                .launch(self.grid)?;
        }
        Ok(())
    }
}

fn geometry(v: Fp4PackViews, block: u32, group_rows: u32) -> Result<(i32, i32, u32)> {
    ensure!(matches!(block, 16 | 32), "FP4 scale block must be 16 or 32");
    ensure!(
        matches!(group_rows, 1 | 2),
        "FP4 input groups must be one or two rows"
    );
    v.input.validate()?;
    v.codes.validate()?;
    v.scales.validate()?;
    v.sequence.validate()?;
    let [rows, width] = v.input.shape;
    ensure!(
        rows <= i32::MAX as u32 && width <= i32::MAX as u32 && width.is_multiple_of(32),
        "FP4 input extent"
    );
    ensure!(
        v.input.stride == dense_layout(v.input.shape)?.0,
        "FP4 input must be dense"
    );
    ensure!(
        v.codes.shape == [rows, width / 2] && v.codes.stride == [u64::from(width / 2), 1],
        "FP4 code extent"
    );
    ensure!(
        v.scales.shape == [rows, width / block] && v.scales.stride == [u64::from(width / block), 1],
        "FP4 scale extent"
    );
    let spans = [
        (v.input.ptr, v.input.span_bytes),
        (v.codes.ptr, v.codes.span_bytes),
        (v.scales.ptr, v.scales.span_bytes),
        (v.sequence.ptr, 32),
    ];
    for (index, &(ptr, bytes)) in spans.iter().enumerate() {
        for &(other, count) in &spans[index + 1..] {
            ensure!(
                spans_disjoint(ptr, bytes, other, count)?,
                "FP4 views overlap"
            );
        }
    }
    let grid = (u64::from(rows) * u64::from(width)).div_ceil(512);
    ensure!(grid <= i32::MAX as u64, "FP4 launch extent");
    Ok((rows as i32, width as i32, grid as u32))
}

/// Block16 uses E4M3 scales; block32 uses E8M0 scales. Views bind at setup.
pub struct Fp4PackPlan {
    kernel: CudaFunction,
    views: Fp4PackViews,
    rows: i32,
    width: i32,
    group_rows: i32,
    grid: LaunchConfig,
}

impl Fp4PackPlan {
    pub fn new(
        ctx: &Arc<CudaContext>,
        views: Fp4PackViews,
        block: u32,
        group_rows: u32,
    ) -> Result<Self> {
        #[cfg(feature = "cuda")]
        let arch = DeviceArchitecture::Cuda(cubin::capability(ctx)?);
        #[cfg(feature = "rocm")]
        let arch = DeviceArchitecture::Hip(ctx.architecture().to_owned());
        ensure!(
            fp4_pack_default_bf16_supported(&arch),
            "DSA FP4 input requires verified FP16 projection, norm and rotary storage on sm_75"
        );
        Self::with_input_storage(ctx, views, block, group_rows, Dtype::BF16)
    }

    /// The producer declares the physical words in the input view.
    pub fn with_input_storage(
        ctx: &Arc<CudaContext>,
        views: Fp4PackViews,
        block: u32,
        group_rows: u32,
        storage: Dtype,
    ) -> Result<Self> {
        let (rows, width, blocks) = geometry(views, block, group_rows)?;
        #[cfg(feature = "cuda")]
        let arch = DeviceArchitecture::Cuda(cubin::capability(ctx)?);
        #[cfg(feature = "rocm")]
        let arch = DeviceArchitecture::Hip(ctx.architecture().to_owned());
        let symbol = fp4_pack_symbol(&arch, storage, block)?;
        Ok(Self {
            kernel: cubin::module(ctx, "quantize")?.load_function(symbol)?,
            views,
            rows,
            width,
            group_rows: group_rows as i32,
            grid: LaunchConfig {
                grid_dim: (blocks, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            },
        })
    }

    pub fn run(&self, stream: &Arc<CudaStream>) -> Result<()> {
        unsafe {
            stream
                .launch_builder(&self.kernel)
                .arg(&self.views.input.ptr)
                .arg(&self.views.codes.ptr)
                .arg(&self.views.scales.ptr)
                .arg(&self.views.sequence.ptr)
                .arg(&self.rows)
                .arg(&self.width)
                .arg(&self.group_rows)
                .launch(self.grid)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
