//! Decode expert FFN contribute stage: top-k routed experts behind device
//! slot tables plus the shared expert, rows 1..8, writing per-(row, choice)
//! BF16 contributions, the ungated shared row and the per-assignment done
//! bits consumed by the shared combine op.
use crate::backend::cuda::contracts::{Scratch, Tensor, TensorMut, spans_disjoint};
use crate::backend::cuda::cubin;
#[cfg(test)]
use crate::backend::cuda::moe::combine::{CombineOps, MoeCombine};
use crate::backend::gpu::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use crate::backend::setup::DeviceArchitecture;
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::sync::Arc;

#[cfg(any(test, feature = "cuda"))]
pub(crate) fn decode_checked_half(arch: &DeviceArchitecture) -> bool {
    arch.is_sm75()
}

pub(crate) fn decode_shared_w8a16_lane16(arch: &DeviceArchitecture) -> bool {
    arch.is_sm75()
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
    shared_w8a16_in_lane16: bool,
    #[cfg(feature = "cuda")]
    skinny_fault: Option<Arc<crate::backend::cuda::skinny_fault::StoreFault>>,
    #[cfg(feature = "cuda")]
    shared_act_fault: Option<Arc<crate::backend::cuda::skinny_fault::StoreFault>>,
    gate_up_w8a16: CudaFunction,
    down_w8a16: CudaFunction,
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

pub(super) struct DecodeDims {
    rows: u32,
    experts: u32,
    top_k: u32,
    hidden: u32,
    inter: u32,
    shared_inter: u32,
}

fn validate_decode_spans(
    input: &MoeDecode<'_>,
    scratch: &Scratch,
    expert_inter: u32,
    mode: LaunchMode,
) -> Result<()> {
    fn live<T: Copy, const N: usize>(t: Tensor<T, N>) -> (u64, u64) {
        (
            t.ptr,
            t.shape.iter().map(|&n| u64::from(n)).product::<u64>() * size_of::<T>() as u64,
        )
    }
    let routed = mode != LaunchMode::Shared;
    let shared = mode != LaunchMode::Routed;
    let rows = u64::from(input.x.shape[0]);
    let rb = rows * u64::from(input.ids.shape[1]) * u64::from(expert_inter) * 2;
    let sb = rows * u64::from(input.shared_gate.shape[0]) * 2;
    let skip = if routed { 0 } else { rb };
    let bytes = if shared {
        rb + sb
            + if input.shared_expert_gate.is_some() {
                rows * 2
            } else {
                0
            }
    } else {
        rb
    };
    let outputs = [
        (true, "scratch", (scratch.ptr + skip, bytes - skip)),
        (routed, "contributions", live(input.contributions)),
        (routed, "done", live(input.done.read())),
        (shared, "shared_out", live(input.shared_out.read())),
    ];
    let inputs = [
        (true, "x", live(input.x)),
        (routed, "ids", live(input.ids)),
        (routed, "active", live(input.active)),
        (routed, "weights", live(input.weights)),
        (routed, "slots_gate_up", live(input.slots_gate_up)),
        (routed, "slots_down", live(input.slots_down)),
        (routed, "slot_valid", live(input.slot_valid)),
        (routed, "slot_generation", live(input.slot_generation)),
        (routed, "assignment_gen", live(input.assignment_gen)),
        (shared, "shared_gate", live(input.shared_gate)),
        (shared, "shared_up", live(input.shared_up)),
        (shared, "shared_down", live(input.shared_down)),
        (
            shared && input.shared_expert_gate.is_some(),
            "shared_expert_gate",
            input.shared_expert_gate.map(live).unwrap_or((0, 0)),
        ),
    ];
    for (index, &(active, name, (ptr, len))) in outputs.iter().enumerate() {
        if active {
            for &(used, other, (p, n)) in outputs[..index].iter().chain(&inputs) {
                ensure!(
                    !used || spans_disjoint(ptr, len, p, n)?,
                    "decode {name} overlaps {other}"
                );
            }
        }
    }
    Ok(())
}

pub(super) fn validate(
    input: &MoeDecode<'_>,
    scratch: &Scratch,
    expert_inter: u32,
    mode: LaunchMode,
) -> Result<DecodeDims> {
    input.x.validate()?;
    let (rows, hidden) = (input.x.shape[0], input.x.shape[1]);
    ensure!(
        (1..=crate::linear_plan::MAX_SKINNY_ROWS as u32).contains(&rows),
        "decode rows {rows} exceeds skinny bound={} (x shape {:?})",
        crate::linear_plan::MAX_SKINNY_ROWS,
        input.x.shape
    );
    ensure!(
        input.x.stride == [u64::from(hidden), 1],
        "decode x must be row-contiguous [rows, hidden] (shape {:?}, stride {:?})",
        input.x.shape,
        input.x.stride
    );
    input.ids.validate()?;
    let top_k = input.ids.shape[1];
    ensure!(
        input.ids.shape == [rows, top_k] && input.ids.stride == [u64::from(top_k), 1],
        "decode ids must be row-contiguous [rows, top_k] (shape {:?}, stride {:?})",
        input.ids.shape,
        input.ids.stride
    );
    input.assignment_gen.validate()?;
    ensure!(
        input.assignment_gen.shape == [rows, top_k]
            && input.assignment_gen.stride == [u64::from(top_k), 1],
        "decode assignment_gen must be row-contiguous [rows, top_k] (shape {:?}, stride {:?})",
        input.assignment_gen.shape,
        input.assignment_gen.stride
    );
    input.active.validate()?;
    ensure!(
        input.active.shape == [rows, top_k] && input.active.stride == [u64::from(top_k), 1],
        "decode active must be row-contiguous [rows, top_k] (shape {:?}, stride {:?})",
        input.active.shape,
        input.active.stride
    );
    input.weights.validate()?;
    ensure!(
        input.weights.shape == [rows, top_k] && input.weights.stride == [u64::from(top_k), 1],
        "decode weights must be row-contiguous [rows, top_k] (shape {:?}, stride {:?})",
        input.weights.shape,
        input.weights.stride
    );
    input.contributions.validate()?;
    ensure!(
        input.contributions.shape == [rows, top_k, hidden]
            && input.contributions.stride
                == [u64::from(top_k) * u64::from(hidden), u64::from(hidden), 1],
        "decode contributions must be dense [rows, top_k, hidden] (shape {:?}, stride {:?}, hidden {hidden})",
        input.contributions.shape,
        input.contributions.stride
    );
    let shared_out = input.shared_out.read();
    shared_out.validate()?;
    ensure!(
        shared_out.shape == [rows, hidden] && shared_out.stride == [u64::from(hidden), 1],
        "decode shared_out must be row-contiguous [rows, hidden] (shape {:?}, stride {:?})",
        shared_out.shape,
        shared_out.stride
    );
    let done = input.done.read();
    done.validate()?;
    ensure!(
        done.shape == [rows, top_k] && done.stride == [u64::from(top_k), 1],
        "decode done must be row-contiguous [rows, top_k] (shape {:?}, stride {:?})",
        done.shape,
        done.stride
    );
    input.slots_gate_up.validate()?;
    let experts = input.slots_gate_up.shape[0];
    input.slots_down.validate()?;
    input.slot_valid.validate()?;
    input.slot_generation.validate()?;
    ensure!(
        input.slots_gate_up.stride == [1]
            && input.slots_down.stride == [1]
            && input.slot_valid.stride == [1]
            && input.slot_generation.stride == [1]
            && input.slots_down.shape == [experts]
            && input.slot_valid.shape == [experts]
            && input.slot_generation.shape == [experts],
        "decode slot tables must be contiguous [experts] (gate_up {}, down {}, valid {}, generation {}, experts {experts})",
        input.slots_gate_up.shape[0],
        input.slots_down.shape[0],
        input.slot_valid.shape[0],
        input.slot_generation.shape[0]
    );
    input.shared_gate.validate().context("decode shared_gate")?;
    input.shared_up.validate().context("decode shared_up")?;
    let shared_inter = input.shared_gate.shape[0];
    for t in [&input.shared_gate, &input.shared_up] {
        ensure!(
            t.shape == [shared_inter, hidden] && t.stride == [u64::from(hidden), 1],
            "decode shared gate/up must be row-contiguous [shared_inter, hidden] (shape {:?}, stride {:?}, shared_inter {shared_inter}, hidden {hidden})",
            t.shape,
            t.stride
        );
    }
    input.shared_down.validate().context("decode shared_down")?;
    ensure!(
        input.shared_down.shape == [hidden, shared_inter]
            && input.shared_down.stride == [u64::from(shared_inter), 1],
        "decode shared_down must be row-contiguous [hidden, shared_inter] (shape {:?}, stride {:?}, hidden {hidden}, shared_inter {shared_inter})",
        input.shared_down.shape,
        input.shared_down.stride
    );
    if let Some(gate) = &input.shared_expert_gate {
        gate.validate().context("decode shared_expert_gate")?;
        ensure!(
            gate.shape == [hidden] && gate.stride == [1],
            "decode shared expert gate must be a contiguous [hidden] vector (shape {:?}, stride {:?}, hidden {hidden})",
            gate.shape,
            gate.stride
        );
    }
    ensure!(
        (1..=32).contains(&top_k),
        "decode top_k {top_k} outside [1,32] (ids shape {:?})",
        input.ids.shape
    );
    ensure!(
        hidden.is_multiple_of(8),
        "decode hidden {hidden} must be a multiple of 8"
    );
    ensure!(
        expert_inter > 0 && expert_inter.is_multiple_of(8),
        "decode expert inter {expert_inter} must be a multiple of 8"
    );
    ensure!(
        shared_inter.is_multiple_of(8),
        "decode shared inter {shared_inter} must be a multiple of 8"
    );
    ensure!(
        u64::from(hidden) * 2 <= 48 * 1024,
        "decode x row of {hidden} exceeds the gate_up kernel shared bytes"
    );
    ensure!(
        i32::try_from(experts).is_ok()
            && i32::try_from(expert_inter).is_ok()
            && i32::try_from(u64::from(rows) * u64::from(shared_inter)).is_ok(),
        "decode dimensions exceed signed kernel arguments: experts={experts} inter={expert_inter} shared_inter={shared_inter} rows={rows}"
    );
    scratch
        .validate(decode_scratch_bytes_mixed(
            rows as usize,
            top_k as usize,
            expert_inter as usize,
            shared_inter as usize,
        ))
        .with_context(|| {
            format!(
                "decode scratch rows={rows} top_k={top_k} expert_inter={expert_inter} shared_inter={shared_inter}"
            )
        })?;
    validate_decode_spans(input, scratch, expert_inter, mode)?;
    Ok(DecodeDims {
        rows,
        experts,
        top_k,
        hidden,
        inter: expert_inter,
        shared_inter,
    })
}

pub(super) fn validate_w8a16(
    input: &MoeDecode<'_>,
    slot: &crate::experts::catalogue::Fp8Slot,
    scratch: &Scratch,
    expert_inter: u32,
    mode: LaunchMode,
) -> Result<DecodeDims> {
    use crate::{
        experts::catalogue::{ExpertGeometry, ExpertLayout},
        model_spec::ExpertFormat,
    };
    let dims = validate(input, scratch, expert_inter, mode)?;
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 1,
        experts: dims.experts,
        hidden: dims.hidden,
        intermediate: dims.inter,
        top_k: dims.top_k,
    };
    ensure!(
        ExpertLayout::new(ExpertFormat::Fp8W8a16, &geometry)?.fp8_slot() == Some(slot),
        "W8A16 decode slot differs from geometry"
    );
    Ok(dims)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum LaunchMode {
    All,
    Routed,
    Shared,
}

pub(crate) fn validate_invariant_widths(
    hidden: u32,
    inter: u32,
    shared: Option<u32>,
) -> Result<()> {
    ensure!(
        hidden > 0 && inter > 0 && hidden.is_multiple_of(256) && inter.is_multiple_of(256),
        "invariant decode requires positive 256-aligned hidden={hidden} expert_inter={inter}"
    );
    if let Some(shared) = shared {
        ensure!(
            shared > 0 && shared.is_multiple_of(256) && shared <= hidden / 2,
            "invariant shared projections require positive 256-aligned shared_inter={shared} and two planes within hidden={hidden}"
        );
    }
    Ok(())
}

impl DecodeOps {
    #[cfg(test)]
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        Self::new_with_boundaries(
            ctx,
            crate::model_spec::SwigluRounding::Twice,
            crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
        )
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
            shared_w8a16_in_lane16: false,
            #[cfg(feature = "cuda")]
            skinny_fault: None,
            #[cfg(feature = "cuda")]
            shared_act_fault: None,
            gate_up_w8a16: cubin::bind(&module, "moe_ffn", "moe_ffn_gate_up_w8a16")?,
            down_w8a16: cubin::bind(&module, "moe_ffn", "moe_ffn_down_w8a16")?,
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
        Self::invariant_with_modules(
            ctx,
            swiglu_rounding,
            routed_weight,
            cubin::module(ctx, "gemm_skinny")?,
            cubin::module(ctx, "act")?,
            #[cfg(feature = "cuda")]
            {
                decode_checked_half(&DeviceArchitecture::Cuda(cubin::capability(ctx)?))
            },
        )
    }

    fn invariant_with_modules(
        ctx: &Arc<CudaContext>,
        swiglu_rounding: crate::model_spec::SwigluRounding,
        routed_weight: crate::model_spec::RoutedWeightBoundary,
        skinny_module: Arc<crate::backend::gpu::CudaModule>,
        act_module: Arc<crate::backend::gpu::CudaModule>,
        #[cfg(feature = "cuda")] checked_half: bool,
    ) -> Result<Self> {
        let module = cubin::module(ctx, "moe_ffn")?;
        #[cfg(feature = "cuda")]
        let (skinny_fault, shared_act_fault) = if checked_half {
            use crate::backend::cuda::skinny_fault::StoreFault;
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
            #[cfg(feature = "cuda")]
            shared_w8a16_in_lane16: decode_shared_w8a16_lane16(&DeviceArchitecture::Cuda(
                cubin::capability(ctx)?,
            )),
            #[cfg(not(feature = "cuda"))]
            shared_w8a16_in_lane16: decode_shared_w8a16_lane16(&DeviceArchitecture::Hip(
                ctx.architecture().to_owned(),
            )),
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
        let skinny_shared = self.invariant.is_some() && !(w8a16 && self.shared_w8a16_in_lane16);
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
            unsafe {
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
                                .launch(crate::backend::cuda::blas::Blas::skinny_launch(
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
                        .launch(crate::backend::cuda::ops::grid(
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
            let cfg = crate::backend::cuda::ops::silu_mul_split_grid(elems, shared, up, hs_ptr)?;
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

#[cfg(test)]
#[test]
fn shared_activation_half_boundary() {
    let product = 65.25f32 * 1004.0;
    assert_eq!(product, 65511.0);
    assert_eq!(half::f16::from_f32(product).to_f32(), 65504.0);
}

#[cfg(all(test, feature = "cuda"))]
fn shared_activation_gate(half: bool) -> Result<()> {
    use super::testing;
    use crate::backend::{cuda::Device, gpu::DevicePtr};
    use crate::model_spec::{RoutedWeightBoundary, SwigluRounding};
    ensure!(std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"));
    let device = Device::new(0)?;
    let s = &device.stream;
    let arch = &device.info.arch;
    let (h, i) = (512u32, 256u32);
    ensure!(
        half || !arch.fp16_stored_half(),
        "native BF16 control requires sm80 or newer"
    );
    let ops = if half && !arch.is_sm75() {
        let file =
            std::env::var_os("FF_MOE_SM75_ACT_PTX").context("missing compute_75 activation PTX")?;
        let act =
            device
                .ctx
                .load_module(cudarc::nvrtc::Ptx::from_file(std::path::PathBuf::from(
                    file,
                )))?;
        DecodeOps::invariant_with_modules(
            &device.ctx,
            SwigluRounding::Once,
            RoutedWeightBoundary::AfterDownBf16,
            cubin::module(&device.ctx, "gemm_skinny_fp16")?,
            act,
            true,
        )?
    } else {
        DecodeOps::new_invariant_with_boundaries(
            &device.ctx,
            SwigluRounding::Once,
            RoutedWeightBoundary::AfterDownBf16,
        )?
    };
    ensure!(ops.shared_act_fault.is_some() == half);
    let word = |v| {
        if half {
            bf16::from_bits(half::f16::from_f32(v).to_bits())
        } else {
            bf16::from_f32(v)
        }
    };
    let mut host = vec![bf16::ZERO; (h * i) as usize];
    host[0] = word(65.25);
    let gate = s.clone_htod(&host)?;
    host[0] = word(1004.0);
    let up = s.clone_htod(&host)?;
    let down = s.alloc_zeros::<bf16>((h * i) as usize)?;
    let mut x = s.alloc_zeros::<bf16>(h as usize)?;
    let ids = s.alloc_zeros::<i32>(1)?;
    let active = s.alloc_zeros::<u32>(1)?;
    let routed = s.alloc_zeros::<bf16>(1)?;
    let slots = s.alloc_zeros::<u64>(1)?;
    let shared = s.alloc_zeros::<bf16>(h as usize)?;
    let contrib = s.alloc_zeros::<bf16>(h as usize)?;
    let done = s.alloc_zeros::<u32>(1)?;
    let temp = s.alloc_zeros::<u8>(decode_scratch_bytes(1, 1, i as usize) as usize)?;
    let scratch = Scratch {
        ptr: temp.device_ptr(s).0,
        bytes: temp.len() as u64,
    };
    let mut shared_out = testing::dense_mut(&shared, s, 1, h)?;
    let mut done = testing::dense_mut(&done, s, 1, 1)?;
    let input = MoeDecode {
        x: testing::dense(&x, s, 1, h)?,
        ids: testing::dense(&ids, s, 1, 1)?,
        active: testing::dense(&active, s, 1, 1)?,
        weights: testing::dense(&routed, s, 1, 1)?,
        slots_gate_up: testing::view(&slots, s, [1], [1])?,
        slots_down: testing::view(&slots, s, [1], [1])?,
        slot_valid: testing::view(&active, s, [1], [1])?,
        slot_generation: testing::view(&slots, s, [1], [1])?,
        assignment_gen: testing::dense(&slots, s, 1, 1)?,
        shared_gate: testing::dense(&gate, s, i, h)?,
        shared_up: testing::dense(&up, s, i, h)?,
        shared_down: testing::dense(&down, s, h, i)?,
        shared_expert_gate: None,
        contributions: testing::view(&contrib, s, [1, 1, h], [h.into(), h.into(), 1])?,
        shared_out: &mut shared_out,
        done: &mut done,
    };
    let run = || ops.contribute_shared(s, &input, &scratch, i, false);
    run()?;
    let graph = testing::capture(s, run)?;
    for replay in [false, true] {
        for signal in [1.0, 0.0] {
            s.memcpy_htod(&[word(signal)], &mut x.slice_mut(..1))?;
            let result = if replay { graph.launch() } else { run() };
            if half && signal == 1.0 {
                let err = result.expect_err("hidden shared SwiGLU overflow accepted");
                ensure!(
                    format!("{err:#}").contains("invariant shared SwiGLU"),
                    "{err:#}"
                );
            } else {
                result?;
                ensure!(s.clone_dtoh(&shared)?.iter().all(|v| v.to_bits() == 0));
            }
        }
    }
    println!("SHARED_ACT_FAULT_PASS sm={arch} physical_half={half} eager=1 replay=1 recovery=1");
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
#[test]
#[ignore = "requires native BF16 hardware"]
fn shared_activation_native_gpu() -> Result<()> {
    shared_activation_gate(false)
}

#[cfg(all(test, feature = "cuda"))]
#[test]
#[ignore = "requires a GPU window; newer GPUs use compute_75 activation PTX"]
fn shared_activation_fault_gpu() -> Result<()> {
    shared_activation_gate(true)
}

mod native {
    use super::super::{combine, route};
    use super::*;
    pub(crate) struct NativeMoeGeometry {
        pub hidden: u32,
        pub intermediate: u32,
        pub experts: u32,
        pub top_k: u32,
        pub scaling: f32,
        pub limit: f32,
    }

    pub(crate) struct NativeMoeWeights {
        pub router: Tensor<bf16, 2>,
        pub bias: Tensor<f32, 2>,
        pub slots: Tensor<u64, 2>,
        pub valid: Tensor<u32, 1>,
        pub shared: [super::super::super::linear::LinearWeightRef; 3],
    }

    pub(crate) struct NativeMoe {
        geometry: NativeMoeGeometry,
        weights: NativeMoeWeights,
        rows: u32,
        route: route::RouteOps,
        fp8: super::super::super::linear::Fp8Ops,
        shared_gate_up: [super::super::super::linear::Fp8BlockPlan; 2],
        shared_down: super::super::super::linear::NativeProjection,
        common: super::super::super::ops::CommonOpsRef,
        combine: combine::CombineOps,
        dispatch: CudaFunction,
        quant: CudaFunction,
        _buffers: NativeMoeBuffers,
        views: NativeMoeViews,
    }

    struct RouteReadback {
        words: crate::backend::gpu::CudaSlice<u32>,
        shape: [u32; 2],
    }

    impl RouteReadback {
        fn new(stream: &Arc<CudaStream>, rows: u32, k: u32) -> Result<Self> {
            let assignments = rows as usize * k as usize;
            Ok(Self {
                words: stream.alloc_zeros(assignments.next_multiple_of(4) + assignments)?,
                shape: [rows, k],
            })
        }

        fn planes(&self, stream: &Arc<CudaStream>) -> Result<(Tensor<i32, 2>, Tensor<f32, 2>)> {
            use crate::backend::gpu::DevicePtr;
            let [rows, k] = self.shape;
            let n = u64::from(rows) * u64::from(k);
            let stride = [u64::from(k), 1];
            let (ptr, _guard) = self.words.device_ptr(stream);
            // Both dense 32-bit planes are 16-byte aligned and share the owned allocation lifetime.
            unsafe {
                Ok((
                    Tensor::new(ptr, self.shape, stride, n * 4)?,
                    Tensor::new(ptr + n.next_multiple_of(4) * 4, self.shape, stride, n * 4)?,
                ))
            }
        }

        fn read(&self, stream: &Arc<CudaStream>) -> Result<(Vec<i32>, Vec<f32>)> {
            let words = stream.clone_dtoh(&self.words)?;
            let n = self.shape[0] as usize * self.shape[1] as usize;
            Ok(Self::unpack(&words, n))
        }

        fn unpack(words: &[u32], n: usize) -> (Vec<i32>, Vec<f32>) {
            (
                words[..n].iter().map(|&w| w as i32).collect(),
                words[n.next_multiple_of(4)..]
                    .iter()
                    .map(|&w| f32::from_bits(w))
                    .collect(),
            )
        }
    }

    /// Allocation keepalive for the setup-bound `NativeMoeViews`.
    struct NativeMoeBuffers {
        _logits: crate::backend::gpu::CudaSlice<f32>,
        route_ids_and_weights: RouteReadback,
        _codes: crate::backend::gpu::CudaSlice<u8>,
        _scales: crate::backend::gpu::CudaSlice<f32>,
        _gate: crate::backend::gpu::CudaSlice<bf16>,
        _up: crate::backend::gpu::CudaSlice<bf16>,
        _activation: crate::backend::gpu::CudaSlice<bf16>,
        _down_codes: crate::backend::gpu::CudaSlice<u8>,
        _down_scales: crate::backend::gpu::CudaSlice<f32>,
        _contributions: crate::backend::gpu::CudaSlice<bf16>,
        _shared_gate: crate::backend::gpu::CudaSlice<bf16>,
        _shared_up: crate::backend::gpu::CudaSlice<bf16>,
        _shared_activation: crate::backend::gpu::CudaSlice<bf16>,
        _shared_out: crate::backend::gpu::CudaSlice<bf16>,
        _done: crate::backend::gpu::CudaSlice<u32>,
        _active: crate::backend::gpu::CudaSlice<u32>,
        _routed_meta: crate::backend::gpu::CudaSlice<i32>,
        _shared_meta: crate::backend::gpu::CudaSlice<i32>,
    }

    /// Setup-bound views of the internal buffers; the raw pointers of every
    /// `alloc_zeros` slice carry a pending-write event, so per-call views would
    /// make captured graphs wait on uncaptured work.
    struct NativeMoeViews {
        ids_ptr: u64,
        codes_ptr: u64,
        scales_ptr: u64,
        gate_ptr: u64,
        up_ptr: u64,
        logits: Tensor<f32, 2>,
        ids: Tensor<i32, 2>,
        route_weights: Tensor<f32, 2>,
        gate: Tensor<bf16, 3>,
        up: Tensor<bf16, 3>,
        activation3: Tensor<bf16, 3>,
        activation2: Tensor<bf16, 2>,
        down_codes_ptr: u64,
        down_scales_ptr: u64,
        done: Tensor<u32, 2>,
        contributions: Tensor<bf16, 3>,
        active: Tensor<u32, 2>,
        routed_meta_ptr: u64,
        shared_gate: Tensor<bf16, 2>,
        shared_up: Tensor<bf16, 2>,
        shared_activation2: Tensor<bf16, 2>,
        shared_out: Tensor<bf16, 2>,
        shared_meta_ptr: u64,
    }

    #[cfg(test)]
    #[test]
    fn route_plane_padding() {
        let words = [
            u32::MAX,
            0,
            7,
            0xdeadc0de,
            0x80000000,
            0x3f800000,
            0x7fc00017,
        ];
        let (ids, weights) = RouteReadback::unpack(&words, 3);
        assert_eq!(ids, [-1, 0, 7]);
        assert_eq!(
            weights.iter().map(|w| w.to_bits()).collect::<Vec<_>>(),
            words[4..]
        );
        for n in 1usize..=512 {
            let split = n.next_multiple_of(4);
            assert!(split >= n && split - n <= 3 && (split * 4).is_multiple_of(16));
        }
    }

    #[cfg(test)]
    #[test]
    #[ignore = "requires a GPU window"]
    fn packed_route_readback_gpu() -> Result<()> {
        use crate::backend::cuda::{Device, moe::testing};
        ensure!(std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"));
        let device = Device::new(0)?;
        let s = &device.stream;
        for (r, k) in [(1, 8), (16, 8), (1, 3), (16, 3)] {
            let n = (r * k) as usize;
            let mut buf = RouteReadback::new(s, r, k)?;
            let mut seeded = vec![0xdeadc0de; buf.words.len()];
            for a in 0..n {
                seeded[a] = (-(a as i32) - 1) as u32;
                seeded[n.next_multiple_of(4) + a] = 0x80000000 + a as u32;
            }
            s.memcpy_htod(&seeded, &mut buf.words)?;
            let (signed, bits) = buf.read(s)?;
            ensure!(
                signed
                    .iter()
                    .enumerate()
                    .all(|(a, &v)| v == -(a as i32) - 1)
                    && bits
                        .iter()
                        .enumerate()
                        .all(|(a, v)| v.to_bits() == 0x80000000 + a as u32)
            );
            let (ids, weights) = buf.planes(s)?;
            let zeros = s.alloc_zeros::<f32>(r as usize * 32)?;
            let bias_buf = s.alloc_zeros::<f32>(r as usize * 32)?;
            let logits = testing::dense(&zeros, s, r, 32)?;
            let bias = testing::dense(&bias_buf, s, r, 32)?;
            let ops = route::RouteOps::new(&device.ctx, s, 32, r as usize)?;
            let run = || {
                ops.topk_noaux_f32::<_, false>(
                    logits,
                    Some(bias),
                    &mut TensorMut(ids),
                    &mut TensorMut(weights),
                    crate::model_spec::RouterScore::Sigmoid,
                    1.0,
                )
            };
            run()?;
            let graph = testing::capture(s, run)?;
            let layers = if (r, k) == (1, 8) { 42 } else { 1 };
            for captured in [false, true] {
                for _ in 0..layers {
                    if captured {
                        graph.launch()?;
                    } else {
                        run()?;
                    }
                    let (got, values) = buf.read(s)?;
                    ensure!(
                        got.iter()
                            .enumerate()
                            .all(|(a, &id)| id == (a % k as usize) as i32)
                            && values
                                .iter()
                                .all(|v| v.to_bits() == (1.0 / k as f32).to_bits())
                    );
                }
            }
        }
        Ok(())
    }

    impl NativeMoe {
        pub(crate) fn new(
            ctx: &Arc<CudaContext>,
            stream: &Arc<CudaStream>,
            geometry: NativeMoeGeometry,
            weights: NativeMoeWeights,
            rows: u32,
        ) -> Result<Self> {
            use super::super::super::linear::{Fp8Ops, NativeProjection};
            #[cfg(feature = "cuda")]
            let arch = DeviceArchitecture::Cuda(cubin::capability(ctx)?);
            #[cfg(feature = "rocm")]
            let arch = DeviceArchitecture::Hip(ctx.architecture().to_owned());
            ensure!(
                super::native_moe_bf16_supported(&arch),
                "native block-scaled MoE requires BF16 tensor cores"
            );
            let g = &geometry;
            ensure!(
                rows > 0
                    && rows <= 16
                    && g.top_k > 0
                    && g.top_k <= 32
                    && g.experts >= g.top_k
                    && g.experts <= 1024
                    && g.hidden > 0
                    && g.intermediate > 0
                    && g.hidden.is_multiple_of(128)
                    && g.intermediate.is_multiple_of(128),
                "native MoE geometry is outside admitted extents"
            );
            ensure!(
                g.scaling.is_finite() && g.scaling > 0.0 && g.limit.is_finite() && g.limit > 0.0,
                "native MoE scaling and clamp must be positive and finite"
            );
            for (shape, stride, expected) in [
                (
                    weights.router.shape,
                    weights.router.stride,
                    [g.experts, g.hidden],
                ),
                (weights.bias.shape, weights.bias.stride, [rows, g.experts]),
                (weights.slots.shape, weights.slots.stride, [g.experts, 6]),
            ] {
                ensure!(
                    shape == expected && stride == [u64::from(expected[1]), 1],
                    "native MoE weight/table layout mismatch"
                );
            }
            weights.router.validate()?;
            weights.bias.validate()?;
            weights.slots.validate()?;
            weights.valid.validate()?;
            ensure!(
                weights.valid.shape == [g.experts] && weights.valid.stride == [1],
                "native MoE residency layout mismatch"
            );
            for (index, weight) in weights.shared.iter().enumerate() {
                let super::super::super::linear::LinearWeightRef::Fp8 { codes, .. } = weight else {
                    anyhow::bail!("native shared expert requires FP8 weights");
                };
                let expected = if index == 2 {
                    [g.hidden, g.intermediate]
                } else {
                    [g.intermediate, g.hidden]
                };
                ensure!(
                    codes.shape == expected,
                    "native shared projection extent mismatch"
                );
            }
            let fp8 = Fp8Ops::new(ctx)?;
            let shared_down = NativeProjection::new(&fp8, stream, weights.shared[2], rows)?;
            let m = rows as usize;
            let assignments = m * g.top_k as usize;
            let h = g.hidden as usize;
            let i = g.intermediate as usize;
            let module = cubin::module(ctx, "moe_ffn")
                .map_err(|e| e.context("NativeMoe::new: loading moe_ffn cubin"))?;
            let logits_buf = stream.alloc_zeros(m * g.experts as usize)?;
            let route_buffer = RouteReadback::new(stream, rows, g.top_k)?;
            let codes_buf = stream.alloc_zeros(m * h)?;
            let scales_buf = stream.alloc_zeros(m * h / 128)?;
            let gate_buf = stream.alloc_zeros(assignments * i)?;
            let up_buf = stream.alloc_zeros(assignments * i)?;
            let activation_buf = stream.alloc_zeros(assignments * i)?;
            let down_codes_buf = stream.alloc_zeros(assignments * i)?;
            let down_scales_buf = stream.alloc_zeros(assignments * i / 128)?;
            let contributions_buf = stream.alloc_zeros(assignments * h)?;
            let shared_gate_buf = stream.alloc_zeros(m * i)?;
            let shared_up_buf = stream.alloc_zeros(m * i)?;
            let shared_activation_buf = stream.alloc_zeros(m * i)?;
            let shared_out_buf = stream.alloc_zeros(m * h)?;
            let done_buf = stream.alloc_zeros(assignments)?;
            let active_buf = stream.clone_htod(&vec![1u32; assignments])?;
            let routed_meta_buf = stream.clone_htod(&[
                0,
                assignments as i32,
                assignments as i32,
                assignments as i32,
                1,
                0,
                0,
                0,
            ])?;
            let shared_meta_buf =
                stream.clone_htod(&[0, rows as i32, rows as i32, rows as i32, 1, 0, 0, 0])?;
            let views = {
                use super::super::super::contracts::{dense_layout, view};
                use crate::backend::gpu::DevicePtr;
                let (ids_stride, _) = dense_layout([rows, g.top_k])?;
                let logits_view = view(
                    &logits_buf,
                    stream,
                    0,
                    [rows, g.experts],
                    [u64::from(g.experts), 1],
                )?;
                let (ids_view, route_weights_view) = route_buffer.planes(stream)?;
                let gate_view = view(
                    &gate_buf,
                    stream,
                    0,
                    [rows * g.top_k, 1, g.intermediate],
                    [u64::from(g.intermediate), u64::from(g.intermediate), 1],
                )?;
                let up_view = view(
                    &up_buf,
                    stream,
                    0,
                    [rows * g.top_k, 1, g.intermediate],
                    [u64::from(g.intermediate), u64::from(g.intermediate), 1],
                )?;
                let activation3_view = view(
                    &activation_buf,
                    stream,
                    0,
                    [rows * g.top_k, 1, g.intermediate],
                    [u64::from(g.intermediate), u64::from(g.intermediate), 1],
                )?;
                let activation2_view = view(
                    &activation_buf,
                    stream,
                    0,
                    [rows * g.top_k, g.intermediate],
                    [u64::from(g.intermediate), 1],
                )?;
                let done_view = view(&done_buf, stream, 0, [rows, g.top_k], ids_stride)?;
                let contributions_view = view(
                    &contributions_buf,
                    stream,
                    0,
                    [rows, g.top_k, g.hidden],
                    [
                        u64::from(g.top_k) * u64::from(g.hidden),
                        u64::from(g.hidden),
                        1,
                    ],
                )?;
                let active_view = view(&active_buf, stream, 0, [rows, g.top_k], ids_stride)?;
                let shared_gate_view = view(
                    &shared_gate_buf,
                    stream,
                    0,
                    [rows, g.intermediate],
                    [u64::from(g.intermediate), 1],
                )?;
                let shared_up_view = view(
                    &shared_up_buf,
                    stream,
                    0,
                    [rows, g.intermediate],
                    [u64::from(g.intermediate), 1],
                )?;
                let shared_activation2_view = view(
                    &shared_activation_buf,
                    stream,
                    0,
                    [rows, g.intermediate],
                    [u64::from(g.intermediate), 1],
                )?;
                let shared_out_view = view(
                    &shared_out_buf,
                    stream,
                    0,
                    [rows, g.hidden],
                    [u64::from(g.hidden), 1],
                )?;
                let (codes_ptr, scales_ptr, gate_ptr, up_ptr, ids_ptr) = (
                    codes_buf.device_ptr(stream).0,
                    scales_buf.device_ptr(stream).0,
                    gate_buf.device_ptr(stream).0,
                    up_buf.device_ptr(stream).0,
                    ids_view.ptr,
                );
                NativeMoeViews {
                    ids_ptr,
                    codes_ptr,
                    scales_ptr,
                    gate_ptr,
                    up_ptr,
                    logits: logits_view,
                    ids: ids_view,
                    route_weights: route_weights_view,
                    gate: gate_view,
                    up: up_view,
                    activation3: activation3_view,
                    activation2: activation2_view,
                    down_codes_ptr: down_codes_buf.device_ptr(stream).0,
                    down_scales_ptr: down_scales_buf.device_ptr(stream).0,
                    done: done_view,
                    contributions: contributions_view,
                    active: active_view,
                    routed_meta_ptr: routed_meta_buf.device_ptr(stream).0,
                    shared_gate: shared_gate_view,
                    shared_up: shared_up_view,
                    shared_activation2: shared_activation2_view,
                    shared_out: shared_out_view,
                    shared_meta_ptr: shared_meta_buf.device_ptr(stream).0,
                }
            };
            let codes = super::super::super::contracts::view(
                &codes_buf,
                stream,
                0,
                [rows, g.hidden],
                [u64::from(g.hidden), 1],
            )?;
            let groups = g.hidden / 128;
            let scales = super::super::super::linear::Fp8ScaleRef::F32(
                super::super::super::contracts::view(
                    &scales_buf,
                    stream,
                    0,
                    [rows, groups],
                    [u64::from(groups), 1],
                )?,
            );
            let shared_gate_up = [
                fp8.bind_block(
                    weights.shared[0],
                    codes,
                    scales,
                    &TensorMut(views.shared_gate),
                )?,
                fp8.bind_block(
                    weights.shared[1],
                    codes,
                    scales,
                    &TensorMut(views.shared_up),
                )?,
            ];
            let quant_kernel = super::native_fp8_quant_symbol(&arch);
            let route = route::RouteOps::new(ctx, stream, g.experts, m)?;
            #[cfg(feature = "cuda")]
            let route = {
                let mut route = route;
                route.prepare_logits_f32(rows, g.hidden)?;
                route
            };
            Ok(Self {
                rows,
                route,
                fp8,
                shared_gate_up,
                shared_down,
                common: super::super::super::ops::CommonOpsRef::new_with_swiglu_rounding(
                    ctx,
                    crate::model_spec::SwigluRounding::ClampedTwice,
                    g.limit,
                )?,
                combine: combine::CombineOps::new(ctx)?,
                dispatch: cubin::bind(&module, "moe_ffn", "moe_ffn_dispatch_e4m3_f32_128")?,
                quant: cubin::bind(
                    &cubin::module(ctx, "fp8_linear")?,
                    "fp8_linear",
                    quant_kernel,
                )?,
                _buffers: NativeMoeBuffers {
                    _logits: logits_buf,
                    route_ids_and_weights: route_buffer,
                    _codes: codes_buf,
                    _scales: scales_buf,
                    _gate: gate_buf,
                    _up: up_buf,
                    _activation: activation_buf,
                    _down_codes: down_codes_buf,
                    _down_scales: down_scales_buf,
                    _contributions: contributions_buf,
                    _shared_gate: shared_gate_buf,
                    _shared_up: shared_up_buf,
                    _shared_activation: shared_activation_buf,
                    _shared_out: shared_out_buf,
                    _done: done_buf,
                    _active: active_buf,
                    _routed_meta: routed_meta_buf,
                    _shared_meta: shared_meta_buf,
                },
                views,
                geometry,
                weights,
            })
        }

        #[cfg(feature = "cuda")]
        pub(crate) fn allocation_bytes(&self) -> usize {
            let b = &self._buffers;
            self.route.allocation_bytes()
                + self.shared_down.allocation_bytes()
                + (b._logits.len()
                    + b.route_ids_and_weights.words.len()
                    + b._scales.len()
                    + b._down_scales.len())
                    * std::mem::size_of::<f32>()
                + (b._routed_meta.len() + b._shared_meta.len()) * std::mem::size_of::<i32>()
                + (b._done.len() + b._active.len()) * std::mem::size_of::<u32>()
                + b._codes.len()
                + b._down_codes.len()
                + (b._gate.len()
                    + b._up.len()
                    + b._activation.len()
                    + b._contributions.len()
                    + b._shared_gate.len()
                    + b._shared_up.len()
                    + b._shared_activation.len()
                    + b._shared_out.len())
                    * std::mem::size_of::<bf16>()
        }

        fn project(&self, stream: &Arc<CudaStream>, projection: i32) -> Result<()> {
            let g = &self.geometry;
            let (n, k) = if projection == 2 {
                (g.hidden, g.intermediate)
            } else {
                (g.intermediate, g.hidden)
            };
            unsafe {
                stream
                    .launch_builder(&self.dispatch)
                    .arg(&if projection == 2 {
                        self.views.down_codes_ptr
                    } else {
                        self.views.codes_ptr
                    })
                    .arg(&if projection == 2 {
                        self.views.down_scales_ptr
                    } else {
                        self.views.scales_ptr
                    })
                    .arg(&self.weights.slots.ptr)
                    .arg(&self.weights.valid.ptr)
                    .arg(&self.views.ids_ptr)
                    .arg(&if projection == 2 {
                        self.views.contributions.ptr
                    } else if projection == 0 {
                        self.views.gate_ptr
                    } else {
                        self.views.up_ptr
                    })
                    .arg(&self.rows)
                    .arg(&g.top_k)
                    .arg(&g.experts)
                    .arg(&n)
                    .arg(&k)
                    .arg(&projection)
                    .arg(&self.views.route_weights.ptr)
                    .arg(&self.views.done.ptr)
                    .launch(LaunchConfig {
                        grid_dim: (n.div_ceil(8), self.rows, g.top_k),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            Ok(())
        }

        fn quantize(
            &self,
            stream: &Arc<CudaStream>,
            input: Tensor<bf16, 2>,
            codes: u64,
            scales: u64,
        ) -> Result<()> {
            let [m, k] = input.shape;
            unsafe {
                stream
                    .launch_builder(&self.quant)
                    .arg(&input.ptr)
                    .arg(&codes)
                    .arg(&scales)
                    .arg(&m)
                    .arg(&k)
                    .launch(super::super::super::ops::grid(
                        (m * (k / 128)).div_ceil(4) as usize,
                        128,
                    ))?;
            }
            Ok(())
        }

        pub(crate) fn enqueue_route(
            &self,
            stream: &Arc<CudaStream>,
            x: Tensor<bf16, 2>,
        ) -> Result<()> {
            let g = &self.geometry;
            let logits = self.views.logits;
            let ids = self.views.ids;
            let weights = self.views.route_weights;
            #[cfg(feature = "cuda")]
            self.route
                .logits_f32_lt(stream, x, self.weights.router, &mut TensorMut(logits))?;
            #[cfg(feature = "rocm")]
            self.route
                .logits_f32(stream, x, self.weights.router, &mut TensorMut(logits))?;
            self.route.topk_noaux_f32::<_, false>(
                logits,
                Some(self.weights.bias),
                &mut TensorMut(ids),
                &mut TensorMut(weights),
                crate::model_spec::RouterScore::Sigmoid,
                g.scaling,
            )
        }

        pub(crate) fn read_route(&self, stream: &Arc<CudaStream>) -> Result<(Vec<i32>, Vec<f32>)> {
            self._buffers.route_ids_and_weights.read(stream)
        }

        #[cfg(all(test, feature = "cuda"))]
        pub(crate) fn read_contributions(&self, stream: &Arc<CudaStream>) -> Result<Vec<bf16>> {
            Ok(stream.clone_dtoh(&self._buffers._contributions)?)
        }

        #[cfg(all(test, feature = "cuda"))]
        pub(crate) fn read_logits(&self, stream: &Arc<CudaStream>) -> Result<Vec<f32>> {
            Ok(stream.clone_dtoh(&self._buffers._logits)?)
        }

        pub(crate) fn run(
            &self,
            stream: &Arc<CudaStream>,
            x: Tensor<bf16, 2>,
            output: &TensorMut<bf16, 2>,
        ) -> Result<()> {
            use super::super::super::contracts::{RowDomain, SeqRef, no_overlap};
            let g = &self.geometry;
            let (m, h, k) = (self.rows, g.hidden, g.top_k);
            x.validate()?;
            output.0.validate()?;
            ensure!(
                x.shape == [m, h]
                    && output.0.shape == [m, h]
                    && x.stride == [u64::from(h), 1]
                    && output.0.stride == x.stride,
                "native MoE input/output layout mismatch"
            );
            no_overlap(&x, &output.0, "native MoE input", "output")?;
            no_overlap(&self.weights.router, &output.0, "router", "output")?;
            no_overlap(&self.weights.bias, &output.0, "bias", "output")?;
            no_overlap(&self.weights.slots, &output.0, "slots", "output")?;
            no_overlap(&self.weights.valid, &output.0, "valid", "output")?;
            for weight in &self.weights.shared {
                let super::super::super::linear::LinearWeightRef::Fp8 { codes, scale, .. } = weight
                else {
                    unreachable!()
                };
                no_overlap(codes, &output.0, "shared codes", "output")?;
                let super::super::super::linear::Fp8ScaleRef::F32(scale) = scale else {
                    unreachable!()
                };
                no_overlap(scale, &output.0, "shared scales", "output")?;
            }

            let ids = self.views.ids;
            self.quantize(stream, x, self.views.codes_ptr, self.views.scales_ptr)?;
            self.project(stream, 0)?;
            self.project(stream, 1)?;
            let routed = RowDomain {
                meta: SeqRef {
                    ptr: self.views.routed_meta_ptr,
                },
                row_base: 0,
                row_capacity: m * k,
            };
            self.common.gate.swiglu(
                stream,
                routed,
                self.views.gate,
                self.views.up,
                &mut TensorMut(self.views.activation3),
            )?;
            self.quantize(
                stream,
                self.views.activation2,
                self.views.down_codes_ptr,
                self.views.down_scales_ptr,
            )?;
            self.project(stream, 2)?;
            for projection in &self.shared_gate_up {
                projection.run(stream)?;
            }
            super::super::w8a8::MoeSharedW8A8::run_block(
                stream,
                super::super::w8a8::W8A8BlockCall {
                    down: &self.shared_down,
                    fp8: &self.fp8,
                    common: &self.common,
                    rows: RowDomain {
                        meta: SeqRef {
                            ptr: self.views.shared_meta_ptr,
                        },
                        row_base: 0,
                        row_capacity: m,
                    },
                    gate: self.views.shared_gate,
                    up: self.views.shared_up,
                    activation: self.views.shared_activation2,
                    out: self.views.shared_out,
                },
            )?;
            self.combine.combine_bf16(
                stream,
                &combine::MoeCombine {
                    ids,
                    final_active: self.views.active,
                    done: self.views.done,
                    contributions: self.views.contributions,
                    shared_out: self.views.shared_out,
                    x,
                    shared_expert_gate: None,
                    scale: None,
                    y: TensorMut(output.0),
                },
            )
        }
    }
    #[cfg(all(test, feature = "cuda"))]
    mod tests {
        use super::*;
        use crate::backend::cuda::{
            Device,
            contracts::view,
            linear::{Fp8ScaleRef, LinearWeightRef},
            moe::testing,
        };
        use crate::backend::gpu::{CudaSlice, DevicePtr};
        use crate::fp8::{Fp8BlockScale, Fp8ScaleLayout};
        use half::f16;

        const H: usize = 4096;
        const I: usize = 2048;
        const E: usize = 288;
        const K: usize = 8;

        fn word(value: f32, half: bool) -> bf16 {
            if half {
                bf16::from_bits(f16::from_f32(value).to_bits())
            } else {
                bf16::from_f32(value)
            }
        }

        fn widen(value: bf16, half: bool) -> f32 {
            if half {
                f16::from_bits(value.to_bits()).to_f32()
            } else {
                value.to_f32()
            }
        }

        fn coefficient(group: usize, seed: usize) -> f32 {
            let magnitude = if seed == 2 {
                [0.61, 1.13, 1.79][group % 3]
            } else {
                [0.5, 1.0, 2.0][(group + seed) % 3]
            };
            if (group + seed).is_multiple_of(2) {
                magnitude
            } else {
                -magnitude
            }
        }

        struct Matrix {
            codes: CudaSlice<u8>,
            scales: CudaSlice<f32>,
            weight: LinearWeightRef,
        }

        impl Matrix {
            fn new(
                s: &Arc<CudaStream>,
                n: usize,
                k: usize,
                seed: usize,
                extreme: Option<f32>,
            ) -> Result<Self> {
                let mut codes = vec![0; n * k];
                let mut scales = vec![1.0f32; (n / 128) * (k / 128)];
                for r in 0..n {
                    let v = extreme.unwrap_or_else(|| coefficient(r / 128, seed));
                    codes[r * k + r % k] = if v.is_sign_negative() { 0xb8 } else { 0x38 };
                    scales[(r / 128) * (k / 128) + (r % k) / 128] = v.abs();
                }
                let codes = s.clone_htod(&codes)?;
                let scales = s.clone_htod(&scales)?;
                let weight = LinearWeightRef::Fp8 {
                    codes: view(&codes, s, 0, [n as u32, k as u32], [k as u64, 1])?,
                    scale: Fp8ScaleRef::F32(view(
                        &scales,
                        s,
                        0,
                        [(n / 128) as u32, (k / 128) as u32],
                        [(k / 128) as u64, 1],
                    )?),
                    layout: Fp8ScaleLayout::Block(Fp8BlockScale::new(
                        [128, 128],
                        safetensors::Dtype::F32,
                    )?),
                };
                Ok(Self {
                    codes,
                    scales,
                    weight,
                })
            }
            fn pointers(&self, s: &Arc<CudaStream>) -> [u64; 2] {
                [self.codes.device_ptr(s).0, self.scales.device_ptr(s).0]
            }
        }

        fn projected(v: f32, w: f32) -> f32 {
            (448.0 * v.signum() * w.signum()) * ((v.abs() * (1.0 / 448.0)) * w.abs())
        }

        fn hidden(x: f32, coeff: [f32; 2], half: bool) -> [f32; 3] {
            let round = |v| widen(word(v, half), half);
            let g = round(projected(x, coeff[0]));
            let u = round(projected(x, coeff[1]));
            let bounded = g.min(7.0);
            let sigmoid = if bounded >= 0.0 {
                1.0 / (1.0 + (-bounded).exp())
            } else {
                let e = bounded.exp();
                e / (1.0 + e)
            };
            let act = round(round(bounded * sigmoid) * u.clamp(-7.0, 7.0));
            [g, u, act]
        }

        #[test]
        fn routed_block128_physical_word_control() {
            assert_eq!(widen(word(1.0, true), false), 1.0 / 128.0);
            assert_eq!(widen(word(1.0, false), true), 1.875);
            assert_eq!(word(65_504.0, true).to_bits(), 0x7bff);
            assert!(!widen(word(65_536.0, true), true).is_finite());
        }

        #[test]
        #[ignore = "requires a GPU window"]
        fn routed_block128_storage_gpu() -> Result<()> {
            crate::test_support::gpu_window("GPU window not acknowledged")?;
            let device = Device::new(0)?;
            let s = &device.stream;
            let half = device.info.arch.fp16_stored_half();
            let child = std::env::var("FF_MOE_CHILD").ok();
            let mode = child.as_deref().map(|m| m.trim_end_matches("-graph"));
            let extreme = match mode {
                None | Some("nan") => None,
                Some("positive") => Some(65536.0),
                Some("negative") => Some(-65536.0),
                Some("max") => Some(65504.0),
                Some("min") => Some(-65504.0),
                Some(mode) => anyhow::bail!("unexpected quantization case {mode}"),
            };
            let w = [
                Matrix::new(s, I, H, 0, extreme)?,
                Matrix::new(s, I, H, 1, None)?,
                Matrix::new(s, H, I, 2, None)?,
            ];
            let sh = [
                Matrix::new(s, I, H, 3, None)?,
                Matrix::new(s, I, H, 4, None)?,
                Matrix::new(s, H, I, 5, None)?,
            ];
            let shared = sh.each_ref().map(|m| m.weight);
            let mut table = vec![0u64; E * 6];
            for (e, entry) in table.as_chunks_mut::<6>().0.iter_mut().enumerate() {
                for (pair, m) in
                    entry
                        .as_chunks_mut::<2>()
                        .0
                        .iter_mut()
                        .zip([&w[e % 2], &w[1 - e % 2], &w[2]])
                {
                    pair.copy_from_slice(&m.pointers(s));
                }
            }
            let slots = s.clone_htod(&table)?;
            let valid = s.clone_htod(&[1u32; E])?;
            let router = s.alloc_zeros::<bf16>(E * H)?;
            let residual = cubin::module(&device.ctx, "norm")?.load_function("residual")?;
            for m in [1usize, 8, 9, 16] {
                let shape = [m as u32, H as u32];
                let mut host_x = (0..m * H)
                    .map(|j| {
                        let v = if extreme.is_some() {
                            1.0
                        } else {
                            coefficient(j / H + j % H / 128, 0)
                        };
                        word(v, half)
                    })
                    .collect::<Vec<_>>();
                let route_x = s.clone_htod(&host_x)?;
                if mode == Some("nan") {
                    host_x[17] = bf16::from_bits(0x7e00);
                }
                let x = s.clone_htod(&host_x)?;
                let output = s.alloc_zeros::<bf16>(m * H)?;
                let delta = s.clone_htod(&vec![word(0.25, half); m * H])?;
                let input = view(&x, s, 0, shape, [H as u64, 1])?;
                let route_input = view(&route_x, s, 0, shape, [H as u64, 1])?;
                let out = TensorMut(view(&output, s, 0, shape, [H as u64, 1])?);
                let bias = s.clone_htod(
                    &(0..m * E)
                        .map(|j| (j % E) as f32 / 16.0)
                        .collect::<Vec<_>>(),
                )?;
                let plan = NativeMoe::new(
                    &device.ctx,
                    s,
                    NativeMoeGeometry {
                        hidden: H as u32,
                        intermediate: I as u32,
                        experts: E as u32,
                        top_k: K as u32,
                        scaling: 3.0,
                        limit: 7.0,
                    },
                    NativeMoeWeights {
                        router: view(&router, s, 0, [E as u32, H as u32], [H as u64, 1])?,
                        bias: view(&bias, s, 0, [m as u32, E as u32], [E as u64, 1])?,
                        slots: view(&slots, s, 0, [E as u32, 6], [6, 1])?,
                        valid: view(&valid, s, 0, [E as u32], [1])?,
                        shared,
                    },
                    m as u32,
                )?;
                device.finish_upload()?;
                let execute = || -> Result<()> {
                    plan.enqueue_route(s, route_input)?;
                    plan.run(s, input, &out)?;
                    unsafe {
                        s.launch_builder(&residual)
                            .arg(&out.0.ptr)
                            .arg(&delta)
                            .arg(&((m * H) as i32))
                            .launch(LaunchConfig {
                                grid_dim: (m as u32, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                    }
                    Ok(())
                };
                for graph in [false, true] {
                    if !graph && child.as_deref().is_some_and(|m| m.ends_with("-graph")) {
                        continue;
                    }
                    let result = (|| -> Result<()> {
                        if graph {
                            testing::capture(s, execute)?.launch()?;
                        } else {
                            execute()?;
                        }
                        s.synchronize()?;
                        Ok(())
                    })();
                    if matches!(mode, Some("positive" | "negative" | "nan")) {
                        use cudarc::driver::{DriverError, sys::CUresult};
                        let err = result.expect_err("invalid activation accepted");
                        ensure!(
                            err.downcast_ref::<DriverError>().is_some_and(|e| matches!(
                                e.0,
                                CUresult::CUDA_ERROR_ASSERT
                                    | CUresult::CUDA_ERROR_ILLEGAL_INSTRUCTION
                                    | CUresult::CUDA_ERROR_LAUNCH_FAILED
                            )),
                            "unexpected numerical error {err:?}"
                        );
                        std::process::exit(3);
                    }
                    result?;
                    let b = &plan._buffers;
                    let gates = s.clone_dtoh(&b._gate)?;
                    if let Some(v) = extreme {
                        let ups = s.clone_dtoh(&b._up)?;
                        ensure!(
                            gates.iter().chain(&ups).any(|a| *a == word(v, half)),
                            "endpoint missing"
                        );
                        continue;
                    }
                    let ups = s.clone_dtoh(&b._up)?;
                    let acts = s.clone_dtoh(&b._activation)?;
                    let input_q = s.clone_dtoh(&b._codes)?;
                    let input_s = s.clone_dtoh(&b._scales)?;
                    let down_q = s.clone_dtoh(&b._down_codes)?;
                    let down_s = s.clone_dtoh(&b._down_scales)?;
                    let parts = s.clone_dtoh(&b._contributions)?;
                    let shared_out = s.clone_dtoh(&b._shared_out)?;
                    let actual = s.clone_dtoh(&output)?;
                    let (ids, weights) = plan.read_route(s)?;
                    assert!(s.clone_dtoh(&b._done)?.iter().all(|&d| d == 1));
                    let mut rounded_witnesses = 0usize;
                    for r in 0..m {
                        for h in 0..H {
                            let j = r * H + h;
                            let x = widen(host_x[j], half);
                            assert_eq!(input_q[j], if x < 0.0 { 0xfe } else { 0x7e });
                            assert_eq!(
                                input_s[j / 128].to_bits(),
                                (x.abs() * (1.0f32 / 448.0)).to_bits()
                            );
                            let i = h % I;
                            let g = i / 128;
                            let source = widen(host_x[r * H + i], half);
                            let mut sum = 0.0f32;
                            for slot in (0..K).rev() {
                                let a = r * K + slot;
                                assert_eq!(ids[a], (E - 1 - slot) as i32);
                                assert_eq!(weights[a], 0.375);
                                let seed = ids[a] as usize % 2;
                                let [gate, up, act] = hidden(
                                    source,
                                    [coefficient(g, seed), coefficient(g, 1 - seed)],
                                    half,
                                );
                                let t = a * I + i;
                                assert_eq!(
                                    [gates[t], ups[t], acts[t]],
                                    [word(gate, half), word(up, half), word(act, half)]
                                );
                                assert_eq!(
                                    down_s[t / 128].to_bits(),
                                    (act.abs() * (1.0f32 / 448.0)).to_bits()
                                );
                                assert_eq!(down_q[t], if act < 0.0 { 0xfe } else { 0x7e });
                                let unrounded = projected(act, coefficient(h / 128, 2));
                                let down = word(unrounded, half);
                                let part = word(widen(down, half) * weights[a], half);
                                rounded_witnesses +=
                                    usize::from(part != word(unrounded * weights[a], half));
                                assert_eq!(parts[a * H + h], part);
                                sum = widen(word(sum + widen(part, half), half), half);
                            }
                            let act =
                                hidden(source, [coefficient(g, 3), coefficient(g, 4)], half)[2];
                            let want_shared = word(projected(act, coefficient(h / 128, 5)), half);
                            assert_eq!(shared_out[j], want_shared);
                            let joined = widen(word(sum + widen(want_shared, half), half), half);
                            assert_eq!(actual[j], word(joined + 0.25, half));
                        }
                    }
                    assert!(
                        rounded_witnesses > 0,
                        "unrounded route multiplication control"
                    );
                }
                if child.is_some() {
                    break;
                }
            }
            if half && child.is_none() {
                for (mode, want) in [
                    ("max", 0),
                    ("min", 0),
                    ("positive", 3),
                    ("negative", 3),
                    ("nan", 3),
                    ("positive-graph", 3),
                    ("negative-graph", 3),
                    ("nan-graph", 3),
                ] {
                    let status = std::process::Command::new(std::env::current_exe()?)
                        .args([
                            "routed_block128_storage_gpu",
                            "--ignored",
                            "--test-threads=1",
                        ])
                        .env("FF_MOE_CHILD", mode)
                        .status()?;
                    ensure!(
                        status.code() == Some(want),
                        "activation gate {mode}: {status}"
                    );
                }
            }
            Ok(())
        }
    }
}
pub(crate) use native::{NativeMoe, NativeMoeGeometry, NativeMoeWeights};
