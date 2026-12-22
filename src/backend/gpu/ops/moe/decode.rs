//! Decode expert FFN contribute stage: top-k routed experts behind device
//! slot tables plus the shared expert, rows 1..8, writing per-(row, choice)
//! BF16 contributions, the ungated shared row and the per-assignment done
//! bits consumed by the shared combine op.
#[cfg(test)]
mod tests;
use crate::backend::gpu::contracts::Scratch;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::spans_disjoint;
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::common::{Fp16Fault, fp16_fault, run_fp16_fault};
#[cfg(test)]
use crate::backend::gpu::ops::moe::combine::CombineOps;
#[cfg(test)]
use crate::backend::gpu::ops::moe::combine::MoeCombine;
#[cfg(test)]
use crate::backend::gpu::ops::moe::combine::MoeCombineResidual;
use crate::backend::gpu::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use crate::backend::setup::DeviceArchitecture;
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::sync::Arc;

#[cfg(any(test, feature = "cuda"))]
pub(crate) fn decode_checked_half(arch: &DeviceArchitecture) -> bool {
    arch.is_sm75()
}

pub(crate) fn decode_skinny_shared_eligible(arch: &DeviceArchitecture) -> bool {
    !arch.fp16_stored_half()
}

pub(crate) fn native_moe_bf16_supported(arch: &DeviceArchitecture) -> bool {
    !arch.fp16_stored_half()
}

pub(crate) fn native_fp8_quant_symbol(arch: &DeviceArchitecture) -> &'static str {
    if arch.fp16_stored_half() {
        "fp8_quant_f32_128_fp16"
    } else {
        "fp8_quant_f32_128"
    }
}

pub(crate) struct DecodeOps {
    gate_up: CudaFunction,
    down: CudaFunction,
    invariant: Option<(CudaFunction, CudaFunction)>,
    skinny_shared_eligible: bool,
    #[cfg(feature = "cuda")]
    skinny_fault: Option<Arc<crate::backend::gpu::ops::linear::skinny_fault::StoreFault>>,
    #[cfg(feature = "cuda")]
    shared_act_fault: Option<Arc<crate::backend::gpu::ops::linear::skinny_fault::StoreFault>>,
    gate_up_w8a16: CudaFunction,
    down_w8a16: CudaFunction,
    ffn_fault: Fp16Fault,
    swiglu_rounding: crate::model_spec::SwigluRounding,
    routed_weight: crate::model_spec::RoutedWeightBoundary,
    #[cfg(test)]
    combine: CombineOps,
}

pub(crate) struct MoeDecode<'a> {
    pub x: Tensor<bf16, 2>,
    pub ids: Tensor<i32, 2>,
    pub active: Tensor<u32, 2>,
    pub weights: Tensor<bf16, 2>,
    pub slots_gate_up: Tensor<u64, 1>,
    pub slots_down: Tensor<u64, 1>,
    pub slot_valid: Tensor<u32, 1>,
    pub slot_generation: Tensor<u64, 1>,
    pub assignment_gen: Tensor<u64, 2>,
    pub shared_gate: Tensor<bf16, 2>,
    pub shared_up: Tensor<bf16, 2>,
    pub shared_down: Tensor<bf16, 2>,
    pub shared_expert_gate: Option<Tensor<bf16, 1>>,
    /// `[rows, top_k, hidden]` weighted BF16 contributions (dense).
    pub contributions: Tensor<bf16, 3>,
    pub shared_out: &'a mut TensorMut<bf16, 2>,
    pub done: &'a mut TensorMut<u32, 2>,
}

/// h `[rows*top_k, expert_inter]` bf16 + h_shared `[rows, shared_inter]` bf16,
/// then the `[rows]` bf16 scale of moe_shared_scale.
pub(crate) fn decode_scratch_bytes(rows: usize, k: usize, inter: usize) -> u64 {
    decode_scratch_bytes_mixed(rows, k, inter, inter)
}

pub(crate) fn decode_scratch_bytes_mixed(
    rows: usize,
    k: usize,
    inter: usize,
    shared_inter: usize,
) -> u64 {
    (rows as u64 * (k as u64 * inter as u64 + shared_inter as u64) + rows as u64) * 2
}

mod native;
mod validate;
pub(crate) use validate::validate_invariant_widths;
pub(super) use validate::{DecodeDims, LaunchMode, validate, validate_w8a16};

impl DecodeOps {
    #[cfg(test)]
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        Self::new_for_decode(ctx, false)
    }

    #[cfg(test)]
    pub fn new_for_decode(ctx: &Arc<CudaContext>, physical_half: bool) -> Result<Self> {
        let mut ops = Self::new_with_boundaries(
            ctx,
            crate::model_spec::SwigluRounding::Twice,
            crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
        )?;
        ops.combine = CombineOps::for_decode(ctx, physical_half)?;
        Ok(ops)
    }

    pub fn new_with_boundaries(
        ctx: &Arc<CudaContext>,
        swiglu_rounding: crate::model_spec::SwigluRounding,
        routed_weight: crate::model_spec::RoutedWeightBoundary,
    ) -> Result<Self> {
        let module = cubin::module(ctx, "moe_ffn")?;
        Ok(Self {
            gate_up: cubin::bind(&module, "moe_ffn", "moe_ffn_gate_up")?,
            down: cubin::bind(&module, "moe_ffn", "moe_ffn_down")?,
            invariant: None,
            skinny_shared_eligible: false,
            #[cfg(feature = "cuda")]
            skinny_fault: None,
            #[cfg(feature = "cuda")]
            shared_act_fault: None,
            gate_up_w8a16: cubin::bind(&module, "moe_ffn", "moe_ffn_gate_up_w8a16")?,
            down_w8a16: cubin::bind(&module, "moe_ffn", "moe_ffn_down_w8a16")?,
            ffn_fault: fp16_fault(ctx, &module, "MoE FFN")?,
            swiglu_rounding,
            routed_weight,
            #[cfg(test)]
            combine: CombineOps::new(ctx)?,
        })
    }

    pub(crate) fn new_invariant_with_boundaries(
        ctx: &Arc<CudaContext>,
        swiglu_rounding: crate::model_spec::SwigluRounding,
        routed_weight: crate::model_spec::RoutedWeightBoundary,
    ) -> Result<Self> {
        #[cfg(feature = "rocm")]
        ctx.require_wmma()?;
        #[cfg(feature = "cuda")]
        let arch = DeviceArchitecture::Cuda(cubin::capability(ctx)?);
        #[cfg(not(feature = "cuda"))]
        let arch = DeviceArchitecture::Hip(ctx.architecture().to_owned());
        Self::invariant_with_modules(
            ctx,
            swiglu_rounding,
            routed_weight,
            (
                cubin::module(ctx, "gemm_skinny")?,
                cubin::module(ctx, "act")?,
            ),
            #[cfg(feature = "cuda")]
            decode_checked_half(&arch),
            decode_skinny_shared_eligible(&arch),
        )
    }

    fn invariant_with_modules(
        ctx: &Arc<CudaContext>,
        swiglu_rounding: crate::model_spec::SwigluRounding,
        routed_weight: crate::model_spec::RoutedWeightBoundary,
        (skinny_module, act_module): (
            Arc<crate::backend::gpu::CudaModule>,
            Arc<crate::backend::gpu::CudaModule>,
        ),
        #[cfg(feature = "cuda")] checked_half: bool,
        skinny_shared_eligible: bool,
    ) -> Result<Self> {
        let module = cubin::module(ctx, "moe_ffn")?;
        #[cfg(feature = "cuda")]
        let (skinny_fault, shared_act_fault) = if checked_half {
            use crate::backend::gpu::ops::linear::skinny_fault::StoreFault;
            let binding = ctx.default_stream();
            (
                Some(StoreFault::new(skinny_module.clone(), &binding)?),
                Some(StoreFault::for_operation(
                    act_module.clone(),
                    &binding,
                    "invariant shared SwiGLU",
                )?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            gate_up: cubin::bind(&module, "moe_ffn", "moe_ffn_gate_up_lane16")?,
            down: cubin::bind(&module, "moe_ffn", "moe_ffn_down_lane16")?,
            gate_up_w8a16: cubin::bind(&module, "moe_ffn", "moe_ffn_gate_up_w8a16_lane16")?,
            down_w8a16: cubin::bind(&module, "moe_ffn", "moe_ffn_down_w8a16_lane16")?,
            ffn_fault: fp16_fault(ctx, &module, "MoE FFN")?,
            swiglu_rounding,
            routed_weight,
            #[cfg(feature = "cuda")]
            skinny_fault,
            #[cfg(feature = "cuda")]
            shared_act_fault,
            invariant: Some((
                cubin::bind(&skinny_module, "gemm_skinny", "gemm_skinny_bf16")?,
                cubin::bind(&act_module, "act", "silu_mul_split")?,
            )),
            skinny_shared_eligible,
            #[cfg(test)]
            combine: CombineOps::new(ctx)?,
        })
    }

    /// Contributes one cohort; inputs and slot tables stay immutable until the stream completes.
    pub fn contribute(
        &self,
        stream: &Arc<CudaStream>,
        input: &MoeDecode<'_>,
        scratch: &Scratch,
        expert_inter: u32,
    ) -> Result<()> {
        let dims = validate(input, scratch, expert_inter, LaunchMode::All)?;
        self.launch(stream, input, scratch, dims, false, LaunchMode::All)
    }

    pub fn contribute_routed(
        &self,
        stream: &Arc<CudaStream>,
        input: &MoeDecode<'_>,
        scratch: &Scratch,
        expert_inter: u32,
    ) -> Result<()> {
        let dims = validate(input, scratch, expert_inter, LaunchMode::Routed)?;
        self.launch(stream, input, scratch, dims, false, LaunchMode::Routed)
    }

    pub fn contribute_shared(
        &self,
        stream: &Arc<CudaStream>,
        input: &MoeDecode<'_>,
        scratch: &Scratch,
        expert_inter: u32,
        w8a16: bool,
    ) -> Result<()> {
        let dims = validate(input, scratch, expert_inter, LaunchMode::Shared)?;
        self.launch(stream, input, scratch, dims, w8a16, LaunchMode::Shared)
    }

    fn launch(
        &self,
        stream: &Arc<CudaStream>,
        input: &MoeDecode<'_>,
        scratch: &Scratch,
        dims: DecodeDims,
        w8a16: bool,
        mode: LaunchMode,
    ) -> Result<()> {
        let DecodeDims {
            rows,
            experts,
            top_k,
            hidden,
            inter,
            shared_inter,
        } = dims;
        ensure!(
            self.invariant.is_some() || rows <= 8,
            "legacy decode row bound=8, requested={rows}"
        );
        if self.invariant.is_some() {
            validate_invariant_widths(
                hidden,
                inter,
                (mode != LaunchMode::Routed).then_some(shared_inter),
            )?;
        }
        let invariant = u32::from(self.invariant.is_some());
        let functions = if w8a16 {
            (&self.gate_up_w8a16, &self.down_w8a16)
        } else {
            (&self.gate_up, &self.down)
        };
        let skinny_shared = self.invariant.is_some() && self.skinny_shared_eligible;
        let gate_inter = if skinny_shared {
            inter
        } else {
            inter.max(shared_inter)
        };
        let h_bytes = u64::from(rows) * u64::from(top_k) * u64::from(inter) * 2;
        let h_ptr = scratch.ptr;
        let hs_ptr = scratch.ptr + h_bytes;
        if mode != LaunchMode::Shared || !skinny_shared {
            let (top_k_arg, grid_z, mode_gate_inter) = match mode {
                LaunchMode::All => (
                    top_k as i32,
                    top_k + 1 - u32::from(skinny_shared),
                    gate_inter,
                ),
                LaunchMode::Routed => (top_k as i32, top_k, inter),
                LaunchMode::Shared => (0i32, 1, shared_inter),
            };
            let launch_routed = || unsafe {
                stream
                    .launch_builder(functions.0)
                    .arg(&input.x.ptr)
                    .arg(&input.ids.ptr)
                    .arg(&input.active.ptr)
                    .arg(&input.slots_gate_up.ptr)
                    .arg(&input.slot_valid.ptr)
                    .arg(&input.slot_generation.ptr)
                    .arg(&input.assignment_gen.ptr)
                    .arg(&input.shared_gate.ptr)
                    .arg(&input.shared_up.ptr)
                    .arg(&h_ptr)
                    .arg(&hs_ptr)
                    .arg(&(rows as i32))
                    .arg(&(experts as i32))
                    .arg(&top_k_arg)
                    .arg(&(hidden as i32))
                    .arg(&(inter as i32))
                    .arg(&(shared_inter as i32))
                    .arg(&(self.swiglu_rounding as i32))
                    .launch(LaunchConfig {
                        grid_dim: (mode_gate_inter.div_ceil(32 >> invariant), rows, grid_z),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: hidden * 2,
                    })?;
                stream
                    .launch_builder(functions.1)
                    .arg(&h_ptr)
                    .arg(&hs_ptr)
                    .arg(&input.ids.ptr)
                    .arg(&input.active.ptr)
                    .arg(&input.weights.ptr)
                    .arg(&input.slots_down.ptr)
                    .arg(&input.slot_valid.ptr)
                    .arg(&input.slot_generation.ptr)
                    .arg(&input.assignment_gen.ptr)
                    .arg(&input.shared_down.ptr)
                    .arg(&input.contributions.ptr)
                    .arg(&input.shared_out.read().ptr)
                    .arg(&input.done.read().ptr)
                    .arg(&(rows as i32))
                    .arg(&(experts as i32))
                    .arg(&top_k_arg)
                    .arg(&(hidden as i32))
                    .arg(&(inter as i32))
                    .arg(&(shared_inter as i32))
                    .arg(&(self.routed_weight as i32))
                    .launch(LaunchConfig {
                        grid_dim: (hidden.div_ceil(16 >> invariant), rows, grid_z),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
                Ok(())
            };
            if w8a16 {
                run_fp16_fault(&self.ffn_fault, stream, launch_routed)?;
            } else {
                launch_routed()?;
            }
        }
        if skinny_shared
            && mode != LaunchMode::Routed
            && let Some((skinny, silu)) = &self.invariant
        {
            let shared = input.shared_out.read().ptr;
            let up = shared + u64::from(rows) * u64::from(shared_inter) * 2;
            let gemm = |weight: u64, x: u64, y: u64, columns: u32, inner: u32| -> Result<()> {
                // SAFETY: validated dense regions cover every complete weight and activation tile.
                #[cfg(feature = "cuda")]
                {
                    let launch = || -> Result<()> {
                        unsafe {
                            stream
                                .launch_builder(skinny)
                                .arg(&weight)
                                .arg(&x)
                                .arg(&y)
                                .arg(&(columns as i32))
                                .arg(&(inner as i32))
                                .arg(&i64::from(inner))
                                .arg(&(rows as i32))
                                .arg(&0i32)
                                .launch(crate::backend::gpu::ops::blas::Blas::skinny_launch(
                                    crate::backend::setup::LinearShape {
                                        rows: rows as usize,
                                        output: columns as usize,
                                        input: inner as usize,
                                    },
                                    false,
                                )?)?;
                        }
                        Ok(())
                    };
                    if let Some(fault) = &self.skinny_fault {
                        fault.run(stream, launch)?;
                    } else {
                        launch()?;
                    }
                }
                #[cfg(feature = "rocm")]
                unsafe {
                    stream
                        .launch_builder(skinny)
                        .arg(&weight)
                        .arg(&x)
                        .arg(&y)
                        .arg(&0u64)
                        .arg(&(columns as i32))
                        .arg(&(inner as i32))
                        .arg(&u64::from(inner))
                        .arg(&(rows as i32))
                        .launch(crate::backend::gpu::ops::common::grid(
                            columns.div_ceil(16) as usize,
                            128,
                        ))?;
                }
                Ok(())
            };
            gemm(
                input.shared_gate.ptr,
                input.x.ptr,
                shared,
                shared_inter,
                hidden,
            )?;
            gemm(input.shared_up.ptr, input.x.ptr, up, shared_inter, hidden)?;
            let elems = (rows * shared_inter) as usize;
            let cfg =
                crate::backend::gpu::ops::common::silu_mul_split_grid(elems, shared, up, hs_ptr)?;
            let activate = || -> Result<()> {
                // The shared output holds both input planes and the activation writes disjoint scratch.
                unsafe {
                    stream
                        .launch_builder(silu)
                        .arg(&shared)
                        .arg(&up)
                        .arg(&hs_ptr)
                        .arg(&(elems as i32))
                        .arg(&(self.swiglu_rounding as i32))
                        .launch(cfg)?;
                }
                Ok(())
            };
            #[cfg(feature = "cuda")]
            match &self.shared_act_fault {
                Some(fault) => fault.run(stream, activate)?,
                None => activate()?,
            }
            #[cfg(feature = "rocm")]
            activate()?;
            gemm(input.shared_down.ptr, hs_ptr, shared, hidden, shared_inter)?;
        }
        Ok(())
    }

    /// Native expert contributions and the shared expert use one deterministic combine.
    #[cfg(test)]
    pub fn decode(
        &self,
        stream: &Arc<CudaStream>,
        input: &MoeDecode<'_>,
        y: &mut TensorMut<bf16, 2>,
        scratch: &Scratch,
        layout: Option<&crate::experts::catalogue::Fp8Slot>,
        expert_inter: u32,
    ) -> Result<()> {
        if let Some(slot) = layout {
            self.contribute_w8a16(stream, input, slot, scratch, expert_inter)?;
        } else {
            self.contribute(stream, input, scratch, expert_inter)?;
        }
        if self.combine.is_physical_half() {
            return self.combine.combine_residual(
                stream,
                &MoeCombineResidual {
                    ids: input.ids,
                    final_active: input.active,
                    done: input.done.read(),
                    contributions: input.contributions,
                    shared_out: input.shared_out.read(),
                    x: input.x,
                    shared_expert_gate: input.shared_expert_gate,
                    residual: None,
                    y_out: Some(TensorMut(y.read())),
                },
                input.x.shape[1].div_ceil(256),
            );
        }
        let rows = input.x.shape[0];
        let top_k = input.ids.shape[1];
        let scale_ptr = scratch.ptr
            + (u64::from(rows) * u64::from(top_k) * u64::from(expert_inter)
                + u64::from(rows) * u64::from(input.shared_gate.shape[0]))
                * 2;
        // The contiguous shared scale has shape [rows,1] and strides [1,1].
        let mut gate = None;
        let mut scale = None;
        if let Some(shared_gate) = input.shared_expert_gate {
            let mut written = unsafe {
                TensorMut::<bf16, 2>::new(scale_ptr, [rows, 1], [1, 1], u64::from(rows) * 2)?
            };
            self.combine
                .shared_scale(stream, input.x, shared_gate, &mut written)?;
            gate = Some(shared_gate);
            scale = Some(written);
        }
        let combine_input = MoeCombine {
            ids: input.ids,
            final_active: input.active,
            done: input.done.read(),
            contributions: input.contributions,
            shared_out: input.shared_out.read(),
            x: input.x,
            shared_expert_gate: gate,
            scale,
            y: TensorMut(y.read()),
        };
        self.combine.combine(stream, &combine_input)
    }

    pub fn contribute_w8a16(
        &self,
        stream: &Arc<CudaStream>,
        input: &MoeDecode<'_>,
        slot: &crate::experts::catalogue::Fp8Slot,
        scratch: &Scratch,
        expert_inter: u32,
    ) -> Result<()> {
        let dims = validate_w8a16(input, slot, scratch, expert_inter, LaunchMode::All)?;
        self.launch(stream, input, scratch, dims, true, LaunchMode::All)
    }

    pub fn contribute_routed_w8a16(
        &self,
        stream: &Arc<CudaStream>,
        input: &MoeDecode<'_>,
        slot: &crate::experts::catalogue::Fp8Slot,
        scratch: &Scratch,
        expert_inter: u32,
    ) -> Result<()> {
        let dims = validate_w8a16(input, slot, scratch, expert_inter, LaunchMode::Routed)?;
        self.launch(stream, input, scratch, dims, true, LaunchMode::Routed)
    }
}

pub(crate) use native::{NativeMoe, NativeMoeGeometry, NativeMoeWeights};
