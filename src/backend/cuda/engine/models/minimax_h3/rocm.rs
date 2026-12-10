use super::{H3Budget, launch::BlockContext, storage::BlockLinear};
use crate::backend::cuda::Device;
use crate::backend::cuda::engine::closure::Closure;
use crate::backend::cuda::engine::contracts::Tensor;
use crate::backend::cuda::ops::blas::Blas;
use crate::backend::cuda::ops::common as ops;
use crate::backend::gpu::CudaModule;
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::CudaStream;
use crate::models::minimax_h3::H3Spec;
use anyhow::{Result, bail, ensure};
use half::bf16;
use std::{path::Path, rc::Rc, sync::Arc};

pub(in crate::backend::cuda::engine) fn capture_graph(
    stream: &Arc<CudaStream>,
    auto_free: bool,
    launch: impl FnOnce() -> Result<()>,
) -> Result<crate::backend::gpu::CudaGraph> {
    let _ = auto_free;
    let capture = stream.begin_capture()?;
    let launched = launch();
    let captured = capture.finish();
    launched?;
    captured
}

pub(in crate::backend::cuda::engine) fn open_blas(
    device: &Device,
    ops: &ops::Ops,
    runtime: &Path,
    closure: Rc<Closure>,
) -> Result<Blas> {
    let _ = (ops, closure);
    let mut blas = Blas::new(Arc::clone(&device.stream))?;
    blas.set_runtime(runtime);
    Ok(blas)
}

pub(super) fn allocation_granularity(d: &Device) -> Result<usize> {
    d.ctx.allocation_granularity()
}

pub(super) fn charge_low_precision_attention(
    budget: &mut H3Budget,
    arch: &crate::backend::setup::DeviceArchitecture,
    rows: usize,
    heads: usize,
    enabled: bool,
) -> Result<()> {
    if !enabled {
        return Ok(());
    }
    let _ = (budget, arch, rows, heads);
    bail!("low-precision attention is CUDA-only")
}

pub(in crate::backend::cuda::engine) struct Fp16StoreBatch(());

impl Fp16StoreBatch {
    pub(in crate::backend::cuda::engine) fn begin(
        enabled: bool,
        _: &Arc<CudaStream>,
        _: &'static str,
    ) -> Result<Self> {
        ensure!(!enabled, "FP16 store check requires CUDA");
        Ok(Self(()))
    }

    pub(in crate::backend::cuda::engine) fn arm(
        &self,
        _: &Arc<CudaStream>,
        _: &[(&Arc<CudaModule>, &'static str)],
    ) -> Result<()> {
        Ok(())
    }

    pub(in crate::backend::cuda::engine) fn finish(self, _: &Arc<CudaStream>) -> Result<()> {
        Ok(())
    }
}

pub(in crate::backend::cuda::engine) fn prepare_fp16_store_at(
    enabled: bool,
    _: &Arc<CudaStream>,
    _: &Arc<CudaModule>,
    _: &'static str,
) -> Result<()> {
    ensure!(!enabled, "FP16 store check requires CUDA");
    Ok(())
}

pub(in crate::backend::cuda::engine) fn finish_fp16_store_at(
    enabled: bool,
    _: &Arc<CudaStream>,
    _: &Arc<CudaModule>,
    _: &str,
) -> Result<()> {
    ensure!(!enabled, "FP16 store check requires CUDA");
    Ok(())
}

pub(super) fn bind_base_ffn_family(_: &Blas, _: usize, _: usize) -> Result<bool> {
    Ok(false)
}

pub(super) fn bf16_row_family(_: &Blas) -> bool {
    false
}

pub(super) fn wide_dense(
    c: &BlockContext<'_>,
    weight: Tensor<bf16, 2>,
    x: Tensor<bf16, 2>,
    y: Tensor<f32, 2>,
    device_scale: Option<(u64, u64)>,
) -> Result<()> {
    let _ = (c, weight, x, y, device_scale);
    bail!("sm75 F32 residual is CUDA-only");
}

pub(super) fn dense_row_projection(
    _: &BlockContext<'_>,
    _: &BlockLinear,
    _: bool,
    _: Tensor<bf16, 2>,
    _: Tensor<bf16, 2>,
) -> Option<Result<()>> {
    None
}

pub(super) fn check_hyperflow_storage(_: bool, _: &H3Spec) -> Result<()> {
    Ok(())
}

pub(super) struct ImageWide {
    pub(super) x: CudaSlice<f32>,
}

impl ImageWide {
    pub(super) fn new(s: &Arc<CudaStream>, elements: usize, _: usize) -> Result<Self> {
        Ok(Self {
            x: s.alloc_zeros::<f32>(elements)?,
        })
    }

    pub(super) fn device_bytes(&self) -> usize {
        self.x.len() * 4
    }
}

impl super::launch::BlockWork {
    pub(super) fn prepare_wide(&self, _: &Blas, _: &H3Spec) -> Result<()> {
        Ok(())
    }
}

impl super::runtime::ImageDit {
    pub(super) fn step_wide(
        &mut self,
        _: &BlockContext<'_>,
        _: &super::AdalnTable,
        _: (u32, u32),
        _: usize,
        _: &super::runtime::ImageStepInputs<'_>,
    ) -> Result<()> {
        bail!("sm75 F32 residual is CUDA-only")
    }
}

pub(super) fn prepare_image_wide(
    _: &Blas,
    _: &H3Spec,
    _: usize,
    _: &Arc<CudaStream>,
    _: &CudaSlice<bf16>,
    _: &super::launch::BlockWork,
) -> Result<()> {
    Ok(())
}

pub(super) fn bind_vae_group(
    _: &mut Blas,
    _: (usize, usize),
    _: (usize, usize),
    _: [u32; 2],
    _: Tensor<bf16, 1>,
) -> Option<Result<()>> {
    None
}
