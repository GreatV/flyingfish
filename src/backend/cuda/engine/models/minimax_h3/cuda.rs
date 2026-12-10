use super::{H3Budget, launch::BlockContext, storage::BlockLinear};
use super::{
    launch::{Fp16StoreTracker, check_fp16_fault_words},
    storage::FFN_CHUNK_ROWS,
};
use crate::backend::cuda::Device;
use crate::backend::cuda::engine::closure::Closure;
use crate::backend::cuda::engine::contracts::Tensor;
use crate::backend::cuda::engine::contracts::TensorMut;
use crate::backend::cuda::engine::cubin;
use crate::backend::cuda::ops::blas::Blas;
use crate::backend::cuda::ops::common as ops;
use crate::backend::gpu::CudaModule;
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::CudaStream;
use crate::models::minimax_h3::H3Spec;
use anyhow::Context;
use anyhow::{Result, bail, ensure};
use half::bf16;
use std::{path::Path, rc::Rc, sync::Arc};

pub(in crate::backend::cuda::engine) fn capture_graph(
    stream: &Arc<CudaStream>,
    auto_free: bool,
    launch: impl FnOnce() -> Result<()>,
) -> Result<crate::backend::gpu::CudaGraph> {
    use cudarc::driver::sys::{CUgraphInstantiate_flags as F, CUstreamCaptureMode as M};
    stream.begin_capture(M::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    let launched = launch();
    let flags = if auto_free {
        F::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH
    } else {
        F(0)
    };
    let captured =
        crate::backend::cuda::ops::linear::skinny_fault::end_capture(stream.clone(), flags);
    launched?;
    captured?.context("stream capture produced no graph")
}

pub(in crate::backend::cuda::engine) fn open_blas(
    device: &Device,
    ops: &ops::Ops,
    runtime: &Path,
    closure: Rc<Closure>,
) -> Result<Blas> {
    Blas::new(device, ops, runtime, closure)
}

pub(super) fn allocation_granularity(d: &Device) -> Result<usize> {
    use cudarc::driver::sys::{self, CUmemAllocationGranularity_flags as G};
    #[repr(C)]
    struct DeviceLocation {
        type_: sys::CUmemLocationType,
        id: std::ffi::c_int,
    }
    const _: () =
        assert!(std::mem::size_of::<DeviceLocation>() == std::mem::size_of::<sys::CUmemLocation>());
    const _: () = assert!(
        std::mem::align_of::<DeviceLocation>() == std::mem::align_of::<sys::CUmemLocation>()
    );
    let mut properties: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
    properties.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
    properties.location = unsafe {
        std::mem::transmute::<DeviceLocation, sys::CUmemLocation>(DeviceLocation {
            type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
            id: d.ctx.cu_device(),
        })
    };
    let mut granularity = 0;
    unsafe {
        sys::cuMemGetAllocationGranularity(
            &mut granularity,
            &properties,
            G::CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
        )
        .result()?;
    }
    Ok(granularity)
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
    if !crate::backend::cuda::ops::attention::lowp::lowp_attention_supported(arch) {
        bail!("low-precision attention is not implemented for capability {arch}");
    }
    let bytes = crate::backend::cuda::ops::attention::lowp::buffer_bytes(
        rows,
        heads,
        crate::backend::cuda::ops::attention::lowp::lowp_pv_e4m3(arch),
    )?;
    budget.charge_device("low_precision_attention", bytes)?;
    Ok(())
}

#[derive(Default)]
struct Fp16StoreBatchState {
    tracker: Fp16StoreTracker,
    modules: Vec<Arc<CudaModule>>,
}

thread_local! {
    static FP16_STORE_BATCH: std::cell::RefCell<Fp16StoreBatchState> =
        std::cell::RefCell::new(Fp16StoreBatchState::default());
}

fn reset_fp16_fault_latch(s: &Arc<CudaStream>, module: &Arc<CudaModule>) -> Result<()> {
    cubin::prepare_fp16_store_at(true, s, module)
}

fn read_and_reset_fp16_fault_latch(
    s: &Arc<CudaStream>,
    module: &Arc<CudaModule>,
) -> Result<[u8; 4]> {
    cubin::read_and_reset_fp16_store_fault(s, module)
}

/// Scoped sm75 sticky-fault batch: clears each module's `ff_fp16_store_fault` once and reads once at finish.
pub(in crate::backend::cuda::engine) struct Fp16StoreBatch {
    active: bool,
    stage: &'static str,
}

impl Fp16StoreBatch {
    pub(in crate::backend::cuda::engine) fn begin(
        enabled: bool,
        s: &Arc<CudaStream>,
        stage: &'static str,
    ) -> Result<Self> {
        if !enabled {
            return Ok(Self {
                active: false,
                stage,
            });
        }
        let sid = s.cu_stream() as usize;
        FP16_STORE_BATCH.with(|cell| cell.borrow_mut().tracker.begin(sid))?;
        Ok(Self {
            active: true,
            stage,
        })
    }

    pub(in crate::backend::cuda::engine) fn arm(
        &self,
        s: &Arc<CudaStream>,
        modules: &[(&Arc<CudaModule>, &'static str)],
    ) -> Result<()> {
        if !self.active {
            return Ok(());
        }
        let sid = s.cu_stream() as usize;
        for &(module, label) in modules {
            let key = Arc::as_ptr(module) as usize;
            let already_armed = FP16_STORE_BATCH.with(|cell| -> Result<bool> {
                let state = cell.borrow();
                state.tracker.check_stream(sid)?;
                Ok(state.tracker.is_armed(key))
            })?;
            if already_armed {
                continue;
            }
            reset_fp16_fault_latch(s, module)?;
            FP16_STORE_BATCH.with(|cell| {
                let mut state = cell.borrow_mut();
                if state.tracker.arm_key(key, label) {
                    state.modules.push(Arc::clone(module));
                }
            });
        }
        Ok(())
    }

    pub(in crate::backend::cuda::engine) fn finish(mut self, s: &Arc<CudaStream>) -> Result<()> {
        if !self.active {
            return Ok(());
        }
        let sid = s.cu_stream() as usize;
        let drained = FP16_STORE_BATCH.with(|cell| -> Result<Option<_>> {
            let mut state = cell.borrow_mut();
            let Some(keys) = state.tracker.finish_keys(sid)? else {
                return Ok(None);
            };
            let modules = std::mem::take(&mut state.modules);
            Ok(Some((keys, modules)))
        })?;
        self.active = false;
        let Some((keys, modules)) = drained else {
            return Ok(());
        };
        let mut results = Vec::with_capacity(keys.len());
        let mut read_error = None;
        for ((_, label), module) in keys.into_iter().zip(modules) {
            match read_and_reset_fp16_fault_latch(s, &module) {
                Ok(word) => results.push((label, word)),
                Err(err) if read_error.is_none() => read_error = Some(err),
                Err(_) => {}
            }
        }
        if let Some(err) = read_error {
            return Err(err);
        }
        check_fp16_fault_words(self.stage, &results)
    }
}

impl Drop for Fp16StoreBatch {
    fn drop(&mut self) {
        if self.active {
            FP16_STORE_BATCH.with(|cell| {
                let mut state = cell.borrow_mut();
                state.tracker.unwind();
                if !state.tracker.is_active() {
                    state.modules.clear();
                }
            });
        }
    }
}

pub(in crate::backend::cuda::engine) fn prepare_fp16_store_at(
    fp16_store: bool,
    s: &Arc<CudaStream>,
    module: &Arc<CudaModule>,
    label: &'static str,
) -> Result<()> {
    if !fp16_store {
        return Ok(());
    }
    let key = Arc::as_ptr(module) as usize;
    let sid = s.cu_stream() as usize;
    let (batched, already_armed) = FP16_STORE_BATCH.with(|cell| -> Result<(bool, bool)> {
        let state = cell.borrow();
        if !state.tracker.is_active() {
            return Ok((false, false));
        }
        state.tracker.check_stream(sid)?;
        Ok((true, state.tracker.is_armed(key)))
    })?;
    if already_armed {
        return Ok(());
    }
    reset_fp16_fault_latch(s, module)?;
    if batched {
        FP16_STORE_BATCH.with(|cell| {
            let mut state = cell.borrow_mut();
            if state.tracker.is_active() && state.tracker.arm_key(key, label) {
                state.modules.push(Arc::clone(module));
            }
        });
    }
    Ok(())
}

pub(in crate::backend::cuda::engine) fn finish_fp16_store_at(
    fp16_store: bool,
    s: &Arc<CudaStream>,
    module: &Arc<CudaModule>,
    tensor: &str,
) -> Result<()> {
    if !fp16_store {
        return Ok(());
    }
    let sid = s.cu_stream() as usize;
    let batched = FP16_STORE_BATCH.with(|cell| -> Result<bool> {
        let state = cell.borrow();
        if !state.tracker.is_active() {
            return Ok(false);
        }
        state.tracker.check_stream(sid)?;
        ensure!(
            state.tracker.is_armed(Arc::as_ptr(module) as usize),
            "FP16 store finished for unarmed module {tensor}"
        );
        Ok(true)
    })?;
    if batched {
        return Ok(());
    }
    let word = read_and_reset_fp16_fault_latch(s, module)?;
    ensure!(
        word == [0u8; 4],
        "FP16 store of {tensor} is non-finite or above 65504"
    );
    Ok(())
}

pub(super) fn bind_base_ffn_family(blas: &Blas, h: usize, f: usize) -> Result<bool> {
    let base_family = blas.bf16_row_family();
    if base_family {
        blas.bind_base_ffn_family(
            crate::backend::setup::LinearShape {
                rows: FFN_CHUNK_ROWS,
                output: 2 * f,
                input: h,
            },
            false,
        )?;
        blas.bind_base_ffn_family(
            crate::backend::setup::LinearShape {
                rows: FFN_CHUNK_ROWS,
                output: h,
                input: f,
            },
            true,
        )?;
    }
    Ok(base_family)
}

pub(super) fn bf16_row_family(blas: &Blas) -> bool {
    blas.bf16_row_family()
}

pub(super) fn wide_dense(
    c: &BlockContext<'_>,
    weight: Tensor<bf16, 2>,
    x: Tensor<bf16, 2>,
    y: Tensor<f32, 2>,
    device_scale: Option<(u64, u64)>,
) -> Result<()> {
    match device_scale {
        None => c.blas.linear_wide_f32(weight, x, &mut TensorMut(y)),
        Some((alpha, beta)) => {
            c.blas
                .linear_wide_f32_device(weight, x, &mut TensorMut(y), alpha, beta)
        }
    }
}

pub(super) fn dense_row_projection(
    c: &BlockContext<'_>,
    linear: &BlockLinear,
    narrow: bool,
    x: Tensor<bf16, 2>,
    y: Tensor<bf16, 2>,
) -> Option<Result<()>> {
    if let BlockLinear::Dense { weight, .. } = linear
        && narrow
        && c.blas.bf16_row_family()
    {
        return Some(
            c.blas
                .linear_row_family(*weight, x, &mut TensorMut(y), 1.0, 0.0),
        );
    }
    None
}

pub(super) fn check_hyperflow_storage(hyperflow: bool, spec: &H3Spec) -> Result<()> {
    ensure!(
        !hyperflow || spec.int8_convrot.is_some(),
        "CUDA HyperFlow requires fl2va_int8_convrot"
    );
    Ok(())
}

pub(super) struct ImageWide {
    pub(super) x: CudaSlice<f32>,
    pub(super) text: CudaSlice<f32>,
    pub(super) scale: CudaSlice<f32>,
}

impl ImageWide {
    pub(super) fn new(s: &Arc<CudaStream>, elements: usize, text_elements: usize) -> Result<Self> {
        Ok(Self {
            x: s.alloc_zeros::<f32>(elements)?,
            text: s.alloc_zeros::<f32>(text_elements)?,
            scale: s.alloc_zeros::<f32>(3)?,
        })
    }
    pub(super) fn device_bytes(&self) -> usize {
        (self.x.len() + self.text.len() + self.scale.len()) * 4
    }
}

pub(super) fn prepare_image_wide(
    blas: &Blas,
    spec: &H3Spec,
    text_rows: usize,
    s: &Arc<CudaStream>,
    bias: &CudaSlice<bf16>,
    text_work: &super::launch::BlockWork,
) -> Result<()> {
    blas.prepare_biased_f32(
        u32::try_from(text_rows)?,
        u32::try_from(spec.hidden)?,
        u32::try_from(spec.text_dim)?,
        super::storage::vector(bias, s)?,
    )?;
    text_work.prepare_wide(blas, spec)?;
    Ok(())
}

pub(super) fn bind_vae_group(
    blas: &mut Blas,
    (batch, cap): (usize, usize),
    (active, stride): (usize, usize),
    shape: [u32; 2],
    bias: Tensor<bf16, 1>,
) -> Option<Result<()>> {
    (batch != cap).then(|| blas.prepare_biased_group((active * stride, cap * stride), shape, bias))
}
