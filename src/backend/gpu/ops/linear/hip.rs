use super::{
    BoundProjection, Fp8BlockPlan, Fp8Ops, Fp8ScaleRef, LayerLinearPlan, LinearWeightRef,
    StoredKind, validate_call,
};
use crate::backend::gpu::contracts::Scratch;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common::Fp16Fault;
use crate::backend::gpu::weights::StoredTensor;
use crate::backend::gpu::weights::WeightCatalog;
use crate::backend::gpu::{CudaFunction, CudaStream, LaunchConfig};
use crate::format::checkpoint::TensorEntry;
use crate::plan::linear::LayerDequantPlan;
use crate::plan::op_contract::ExecutionPhase;
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use std::{cell::RefCell, collections::BTreeMap, sync::Arc};

pub(super) const fn skinny_stage_bytes(_rows: usize) -> u32 {
    0
}

pub(super) fn try_run_fp8_block_plan(
    _plan: &Fp8BlockPlan,
    _stream: &Arc<CudaStream>,
) -> Result<bool> {
    Ok(false)
}

pub(super) fn try_bind_accelerated_block<const WARP_MMA: bool>(
    _ops: &Fp8Ops,
    _family: usize,
    _prefill: bool,
    _weight: (&Tensor<u8, 2>, Fp8ScaleRef),
    _input: (&Tensor<u8, 2>, Fp8ScaleRef),
    _output: &TensorMut<bf16, 2>,
) -> Result<Option<Fp8BlockPlan>> {
    Ok(None)
}

pub(super) fn select_block_kernel<'a>(
    _ops: &'a Fp8Ops,
    _prefill: bool,
    fallback: &'a CudaFunction,
) -> &'a CudaFunction {
    fallback
}

pub(super) fn build_fp8_block_plan(
    kernel: CudaFunction,
    grid: LaunchConfig,
    pointers: [u64; 5],
    shape: [i32; 3],
    fp16_fault: Fp16Fault,
) -> Fp8BlockPlan {
    Fp8BlockPlan {
        kernel,
        grid,
        pointers,
        shape,
        fp16_fault,
    }
}

pub(super) fn clear_fp8_block_plan_accel(_plan: &mut Fp8BlockPlan) {}

pub(super) fn classify_stored(stored: &StoredTensor) -> Option<StoredKind<'_>> {
    match stored {
        StoredTensor::Bf16(buffer) => Some(StoredKind::Bf16(buffer)),
        StoredTensor::Bf16Pair {
            buffer,
            offset,
            len,
        } => Some(StoredKind::Bf16Pair {
            buffer,
            offset: *offset,
            len: *len,
        }),
        StoredTensor::Bytes(buffer) => Some(StoredKind::Bytes(buffer)),
        StoredTensor::Slot { .. } => None,
    }
}

pub(super) fn resolve_slot_linear(
    catalog: &WeightCatalog,
    stored: &StoredTensor,
    name: &str,
    entry: &TensorEntry,
    shape: [u32; 2],
    stream: &Arc<CudaStream>,
) -> Result<Option<LinearWeightRef>> {
    let StoredTensor::Slot { pointer, bytes } = stored else {
        return Ok(None);
    };
    let stride = [u64::from(shape[1]), 1];
    ensure!(
        *bytes == entry.bytes,
        "dense slot extent {bytes} differs from {name}'s {} bytes",
        entry.bytes
    );
    let weight = match entry.dtype {
        safetensors::Dtype::BF16 => {
            LinearWeightRef::Bf16(unsafe { Tensor::new(*pointer, shape, stride, *bytes as u64)? })
        }
        safetensors::Dtype::F8_E4M3 => {
            let scale_name = entry
                .scale_name
                .as_ref()
                .context("FP8 scale descriptor missing")?;
            let layout = catalog
                .linear_format
                .fp8_layout()
                .context("FP8 tensor declared as non-FP8")?;
            let scale = catalog.fp8_scale_ref(scale_name, stream)?;
            let codes = unsafe { Tensor::new(*pointer, shape, stride, *bytes as u64)? };
            scale.validate(&codes, layout)?;
            LinearWeightRef::Fp8 {
                layout,
                codes,
                scale,
            }
        }
        other => anyhow::bail!("dense slot holds unsupported {other:?} matrix {name}"),
    };
    Ok(Some(weight))
}

pub(super) fn nvfp4_weight_ref(
    name: &str,
    _codes: Tensor<u8, 2>,
    _scale: Tensor<u8, 2>,
    _global_scale: Tensor<f32, 1>,
) -> Result<LinearWeightRef> {
    bail!("NVFP4 native linear weights require CUDA: {name}");
}

pub(super) struct BindState;

impl BindState {
    pub(super) fn begin(
        _plan: &LayerDequantPlan,
        _catalog: &WeightCatalog,
        arena: Option<&Scratch>,
    ) -> Result<Self> {
        ensure!(
            arena.is_none(),
            "HIP native FP8 layers do not use a dequantization arena"
        );
        Ok(Self)
    }

    pub(super) fn bind_projection(
        &mut self,
        _plan: &LayerDequantPlan,
        _arena: Option<&Scratch>,
        _name: &str,
        resident: LinearWeightRef,
        invariant_rows: usize,
    ) -> Result<BoundProjection> {
        Ok(BoundProjection {
            resident,
            native: Default::default(),
            calls: RefCell::new(BTreeMap::new()),
            invariant_rows,
        })
    }

    pub(super) fn finish(
        self,
        _plan: &LayerDequantPlan,
        projections: BTreeMap<String, BoundProjection>,
    ) -> Result<LayerLinearPlan> {
        Ok(LayerLinearPlan { projections })
    }
}

pub(super) fn bound_bf16_projection(weight: Tensor<bf16, 2>) -> BoundProjection {
    BoundProjection {
        resident: LinearWeightRef::Bf16(weight),
        native: Default::default(),
        calls: RefCell::new(BTreeMap::new()),
        invariant_rows: 0,
    }
}

pub(super) fn prepare_weight(p: &BoundProjection) -> Result<Option<Tensor<bf16, 2>>> {
    let LinearWeightRef::Bf16(weight) = p.resident else {
        return Ok(None);
    };
    Ok(Some(weight))
}

pub(super) fn direct_plan_bound(
    resident: LinearWeightRef,
    invariant_rows: usize,
    fp8_rows: usize,
    _quant_rows: usize,
) -> usize {
    match resident {
        LinearWeightRef::Fp8 { .. } => fp8_rows.max(invariant_rows),
        LinearWeightRef::Bf16(_) => invariant_rows,
    }
}

pub(super) fn prepare_direct_bound(p: &BoundProjection, _blas: &Blas) -> Result<usize> {
    Ok(direct_plan_bound(
        p.resident,
        p.invariant_rows,
        0,
        crate::plan::linear::MAX_SKINNY_ROWS,
    ))
}

pub(super) fn run_projection(
    p: &BoundProjection,
    blas: &Blas,
    phase: ExecutionPhase,
    x: Tensor<bf16, 2>,
    y: &mut TensorMut<bf16, 2>,
) -> Result<()> {
    if let LinearWeightRef::Fp8 { codes, .. } = p.resident {
        validate_call(codes.shape, x, &y.0)?;
        ensure!(
            phase != ExecutionPhase::Decode || x.shape[0] == 1,
            "Decode requires M1"
        );
        let calls = p.calls.borrow();
        let call = calls
            .get(&(x.shape[0], x.ptr, y.0.ptr))
            .context("HIP native layer projection is outside the frozen setup closure")?;
        return call.run(blas.stream());
    }
    blas.linear_typed_bound(phase, p.resident, x, y, p.invariant_rows)
}
