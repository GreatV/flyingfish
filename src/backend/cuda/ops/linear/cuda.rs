use super::{
    BoundProjection, Fp8BlockPlan, Fp8Ops, Fp8ScaleRef, LayerLinearPlan, LinearWeightRef,
    SM90_FP8_SMEM_BYTES, SM120_FP8_BM, SM120_FP8_THREADS, StoredKind, direct_rows,
    sm90_fp8_wgmma_eligible, sm120_fp8_eligible, sm120_fp8_grid_blocks,
};
use crate::backend::cuda::contracts::Scratch;
use crate::backend::cuda::contracts::Tensor;
use crate::backend::cuda::contracts::TensorMut;
use crate::backend::cuda::ops::blas::Blas;
use crate::backend::cuda::ops::common as ops;
use crate::backend::cuda::tma::encode_u8_matrix;
use crate::backend::cuda::weights::StoredTensor;
use crate::backend::cuda::weights::WeightCatalog;
use crate::backend::gpu::{CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use crate::format::checkpoint::TensorEntry;
use crate::model_spec::LinearFormat;
use crate::numerics::fp8::Fp8ScaleLayout;
use crate::plan::linear::LayerDequantPlan;
use crate::plan::op_contract::ExecutionPhase;
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use std::{collections::BTreeMap, sync::Arc};

pub(super) const fn skinny_stage_bytes(rows: usize) -> u32 {
    if rows <= 8 { 27_648 } else { 36_864 }
}

pub(super) fn try_run_fp8_block_plan(
    plan: &Fp8BlockPlan,
    stream: &Arc<CudaStream>,
) -> Result<bool> {
    let Some([tmap_x, tmap_w]) = &plan.sm90_tmaps else {
        return Ok(false);
    };
    unsafe {
        stream
            .launch_builder(&plan.kernel)
            .arg(tmap_x)
            .arg(tmap_w)
            .arg(&plan.pointers[1])
            .arg(&plan.pointers[3])
            .arg(&plan.pointers[4])
            .arg(&plan.shape[0])
            .arg(&plan.shape[1])
            .arg(&plan.shape[2])
            .launch(plan.grid)?;
    }
    Ok(true)
}

pub(super) fn try_bind_accelerated_block<const WARP_MMA: bool>(
    ops: &Fp8Ops,
    family: usize,
    prefill: bool,
    (weight, weight_scale): (&Tensor<u8, 2>, Fp8ScaleRef),
    (codes, scale): (&Tensor<u8, 2>, Fp8ScaleRef),
    output: &TensorMut<bf16, 2>,
) -> Result<Option<Fp8BlockPlan>> {
    let [m, k] = codes.shape;
    let n = weight.shape[0];
    if let Some(sm120_kernels) = &ops.sm120_block
        && !WARP_MMA
        && (!prefill || m >= SM120_FP8_BM / 2)
        && sm120_fp8_eligible(m, k, weight.ptr, codes.ptr)
    {
        let blocks = sm120_fp8_grid_blocks(m, n);
        ensure!(blocks <= i32::MAX as u64, "native FP8 grid extent overflow");
        return Ok(Some(Fp8BlockPlan {
            kernel: sm120_kernels[family].clone(),
            grid: ops::grid(blocks as usize, SM120_FP8_THREADS),
            pointers: [
                weight.ptr,
                weight_scale.ptr(),
                codes.ptr,
                scale.ptr(),
                output.0.ptr,
            ],
            shape: [m as i32, n as i32, k as i32],
            fp16_fault: ops.fp16_fault.clone(),
            sm90_tmaps: None,
        }));
    }
    if let Some((hopper, sm90)) = ops.sm90_block.as_ref()
        && !WARP_MMA
        && (!prefill || m >= 64)
        && sm90_fp8_wgmma_eligible(*hopper, m, k, weight.ptr, codes.ptr)
    {
        let tmap_x = encode_u8_matrix(codes.ptr, k as usize, m as usize, 128)?;
        let tmap_w = encode_u8_matrix(weight.ptr, k as usize, n as usize, 128)?;
        return Ok(Some(Fp8BlockPlan {
            kernel: sm90[family].clone(),
            grid: LaunchConfig {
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
            fp16_fault: ops.fp16_fault.clone(),
            sm90_tmaps: Some([tmap_x, tmap_w]),
        }));
    }
    Ok(None)
}

pub(super) fn select_block_kernel<'a>(
    ops: &'a Fp8Ops,
    prefill: bool,
    fallback: &'a CudaFunction,
) -> &'a CudaFunction {
    if prefill {
        ops.shared_prefill_half.as_ref().unwrap_or(fallback)
    } else {
        fallback
    }
}

pub(super) fn build_fp8_block_plan(
    kernel: CudaFunction,
    grid: LaunchConfig,
    pointers: [u64; 5],
    shape: [i32; 3],
    fp16_fault: ops::Fp16Fault,
) -> Fp8BlockPlan {
    Fp8BlockPlan {
        kernel,
        grid,
        pointers,
        shape,
        fp16_fault,
        sm90_tmaps: None,
    }
}

pub(super) fn clear_fp8_block_plan_accel(plan: &mut Fp8BlockPlan) {
    plan.sm90_tmaps = None;
}

pub(super) fn classify_stored(stored: &StoredTensor) -> Option<StoredKind<'_>> {
    match stored {
        StoredTensor::Slot { .. } => None,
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
        other => bail!("dense slot holds unsupported {other:?} matrix {name}"),
    };
    Ok(Some(weight))
}

pub(super) fn nvfp4_weight_ref(
    _name: &str,
    codes: Tensor<u8, 2>,
    scale: Tensor<u8, 2>,
    global_scale: Tensor<f32, 1>,
) -> Result<LinearWeightRef> {
    Ok(LinearWeightRef::NvFp4 {
        codes,
        scale,
        global_scale,
    })
}

pub(super) struct BindState {
    needs_arena: bool,
    materialize: Vec<(LinearWeightRef, TensorMut<bf16, 2>)>,
}

impl BindState {
    pub(super) fn begin(
        plan: &LayerDequantPlan,
        catalog: &WeightCatalog,
        arena: Option<&Scratch>,
    ) -> Result<Self> {
        let needs_arena = plan.bytes > 0
            && (!matches!(
                catalog.linear_format,
                LinearFormat::NvFp4 | LinearFormat::Fp8E4m3Channel
            ) || arena.is_some());
        if needs_arena {
            arena
                .context("FP8 layer has no materialization arena")?
                .validate(plan.bytes)?;
        }
        Ok(Self {
            needs_arena,
            materialize: Vec::new(),
        })
    }

    pub(super) fn bind_projection(
        &mut self,
        plan: &LayerDequantPlan,
        arena: Option<&Scratch>,
        name: &str,
        resident: LinearWeightRef,
        invariant_rows: usize,
    ) -> Result<BoundProjection> {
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
                self.materialize.push((resident, TensorMut(w)));
                Some(w)
            }
        };
        Ok(BoundProjection {
            resident,
            prefill,
            native: Default::default(),
            invariant_rows,
            family_rows: 0,
        })
    }

    pub(super) fn finish(
        self,
        plan: &LayerDequantPlan,
        projections: BTreeMap<String, BoundProjection>,
    ) -> Result<LayerLinearPlan> {
        ensure!(
            if self.needs_arena {
                self.materialize.len() == plan.slots.len()
            } else {
                self.materialize.is_empty()
            },
            "layer linear plan does not cover materialization slots"
        );
        Ok(LayerLinearPlan {
            projections,
            materialize: self.materialize,
        })
    }
}

pub(super) fn bound_bf16_projection(weight: Tensor<bf16, 2>) -> BoundProjection {
    BoundProjection {
        resident: LinearWeightRef::Bf16(weight),
        prefill: Some(weight),
        native: Default::default(),
        invariant_rows: 0,
        family_rows: 0,
    }
}

pub(super) fn prepare_weight(p: &BoundProjection) -> Result<Option<Tensor<bf16, 2>>> {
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
        return Ok(None);
    };
    Ok(Some(weight))
}

pub(super) fn direct_plan_bound(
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

pub(super) fn prepare_direct_bound(p: &BoundProjection, blas: &Blas) -> Result<usize> {
    Ok(direct_plan_bound(
        p.resident,
        p.invariant_rows,
        *direct_rows(p.resident, blas)?.end(),
        *blas.direct_quant_rows().end(),
    ))
}

pub(super) fn run_projection(
    p: &BoundProjection,
    blas: &Blas,
    phase: ExecutionPhase,
    x: Tensor<bf16, 2>,
    y: &mut TensorMut<bf16, 2>,
) -> Result<()> {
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
    let direct = direct_rows(p.resident, blas)?;
    let weight = if phase == ExecutionPhase::Prefill && !direct.contains(&(x.shape[0] as usize)) {
        LinearWeightRef::Bf16(p.prefill.context(
            "quantized projection has no materialization arena for rows >= direct bound",
        )?)
    } else {
        p.resident
    };
    blas.linear_typed_bound(phase, weight, x, y, p.invariant_rows)?;
    if matches!(
        (p.resident, weight),
        (LinearWeightRef::NvFp4 { .. }, LinearWeightRef::Bf16(_))
    ) {
        blas.nvfp4_ops()?.check_f16_io(blas.stream(), x, y.0)?;
    }
    Ok(())
}
