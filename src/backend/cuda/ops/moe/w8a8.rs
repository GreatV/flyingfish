//! Shared-expert W8A8 decode: E4M3 weights with one E8M0 scale per 32x32
//! weight block against an E4M3-quantized activation (kernels/moe/moe_ffn.cu).
//! Semantics per the DeepSeek-V4.1-Flash model definition (publisher
//! inference/kernel.py fp8_gemm and act_quant, model.py Expert.forward and
//! MoE.forward):
//!   - the weight scale grid is [ceil(rows/32), ceil(k/32)] and the scale of
//!     the block (row/32, k/32) multiplies the 32-element dot of that block;
//!   - the activation is quantized dynamically: the amax over 32 elements is
//!     floored at 1e-4, the E8M0 scale is 2^ceil(log2(amax/448)) and the
//!     codes are E4M3 round-to-nearest-even;
//!   - the gate branch is clamped from above, the up branch on both sides, the
//!     SiLU stays in FP32 and multiplies the up branch in FP32, one BF16 cast;
//!   - the down input is the BF16 hidden state and the output is BF16;
//!   - the shared expert contributes additively with weight 1 (model
//!     definition MoE.forward: y += self.shared_experts(x)).
use crate::backend::cuda::contracts::Tensor;
use crate::backend::cuda::contracts::TensorMut;
use crate::backend::cuda::contracts::dense_layout;
use crate::backend::cuda::contracts::no_overlap;
use crate::backend::cuda::contracts::view;
use crate::backend::cuda::cubin;
use crate::backend::cuda::ops::common::{Fp16Fault, fp16_fault, run_fp16_fault};
use crate::backend::cuda::ops::linear::Fp8BlockPlan;
use crate::backend::cuda::ops::linear::Fp8Ops;
use crate::backend::cuda::ops::linear::Fp8ScaleRef;
use crate::backend::cuda::ops::linear::LinearWeightRef;
use crate::backend::gpu::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::sync::Arc;

/// Elements per E8M0 activation scale along K and rows per weight scale block.
pub const W8A8_SCALE_BLOCK: u32 = 32;
/// Threads per W8A8 block; one warp owns one output row.
const W8A8_THREADS: u32 = 256;
/// Output rows per W8A8 block.
const W8A8_ROWS: u32 = 8;
/// Dynamic shared bytes one W8A8 block may request below the 48 KB limit.
const W8A8_SHARED_LIMIT: u64 = 48 * 1024 - 1024;

/// The shared expert's W8A8 weights: E4M3 codes with one E8M0 scale per
/// 32x32 block of each weight matrix.
#[derive(Clone, Copy)]
pub struct W8A8SharedWeights {
    /// `[intermediate, hidden]` E4M3 gate codes.
    pub gate_codes: Tensor<u8, 2>,
    /// `[ceil(intermediate/32), hidden/32]` E8M0 gate block scales.
    pub gate_scales: Tensor<u8, 2>,
    /// `[intermediate, hidden]` E4M3 up codes.
    pub up_codes: Tensor<u8, 2>,
    /// `[ceil(intermediate/32), hidden/32]` E8M0 up block scales.
    pub up_scales: Tensor<u8, 2>,
    /// `[hidden, intermediate]` E4M3 down codes.
    pub down_codes: Tensor<u8, 2>,
    /// `[ceil(hidden/32), intermediate/32]` E8M0 down block scales.
    pub down_scales: Tensor<u8, 2>,
}

/// Inputs of the shared expert's W8A8 decode contribution.
#[derive(Clone, Copy)]
pub struct W8A8Inputs<'a> {
    /// `[hidden]` BF16 token activation.
    pub x: Tensor<bf16, 1>,
    /// The shared expert's weights.
    pub weights: &'a W8A8SharedWeights,
    pub(crate) routed: Option<&'a crate::backend::cuda::ops::moe::w4a8::RoutedActivation<'a>>,
    /// The SwiGLU clamp limit.
    pub swiglu_limit: f32,
    #[cfg(test)]
    pub projection_capture: Option<Tensor<bf16, 2>>,
}

/// Derived extents of one call.
#[derive(Clone, Copy, Debug)]
struct W8A8Dims {
    hidden: u32,
    intermediate: u32,
}

fn align16(bytes: u64) -> u64 {
    bytes.div_ceil(16) * 16
}

/// Byte offsets of the scratch regions and the total size: the activation
/// codes, the activation scales, the BF16 hidden state, the down-input codes
/// and the down-input scales.
fn scratch_layout(hidden: u32, intermediate: u32) -> ([u64; 5], u64) {
    let codes = 0u64;
    let scales = align16(u64::from(hidden));
    let state = scales + align16(u64::from(hidden / W8A8_SCALE_BLOCK));
    let down_codes = state + align16(2 * u64::from(intermediate));
    let down_scales = down_codes + align16(u64::from(intermediate));
    let total = down_scales + align16(u64::from(intermediate / W8A8_SCALE_BLOCK));
    ([codes, scales, state, down_codes, down_scales], total)
}

/// Scratch bytes of one W8A8 call: the activation codes and scales, the BF16
/// hidden state and the down-input codes and scales.
pub fn scratch_bytes(hidden: u32, intermediate: u32) -> u64 {
    scratch_layout(hidden, intermediate).1
}

fn require_dense<T: Copy, const R: usize>(
    tensor: &Tensor<T, R>,
    name: &str,
    shape: [u32; R],
) -> Result<()> {
    tensor.validate()?;
    let (stride, _) = dense_layout(shape)?;
    ensure!(
        tensor.shape == shape && tensor.stride == stride,
        "w8a8 shared expert {name} shape {:?} stride {:?} does not match the expected dense {:?}",
        tensor.shape,
        tensor.stride,
        shape
    );
    Ok(())
}

/// Validate the call extents against each other.
fn validate(
    input: W8A8Inputs<'_>,
    scratch: &Tensor<u8, 1>,
    out: &Tensor<bf16, 1>,
) -> Result<W8A8Dims> {
    input.x.validate()?;
    let hidden = input.x.shape[0];
    ensure!(
        input.x.stride == [1],
        "w8a8 shared expert x must be contiguous [hidden] (shape {:?}, stride {:?})",
        input.x.shape,
        input.x.stride
    );
    ensure!(
        hidden >= W8A8_SCALE_BLOCK && hidden.is_multiple_of(W8A8_SCALE_BLOCK),
        "w8a8 shared expert hidden {hidden} must be a positive multiple of {W8A8_SCALE_BLOCK}"
    );
    let intermediate = input.weights.gate_codes.shape[0];
    ensure!(
        intermediate >= W8A8_SCALE_BLOCK && intermediate.is_multiple_of(W8A8_SCALE_BLOCK),
        "w8a8 shared expert intermediate {intermediate} must be a positive multiple of {W8A8_SCALE_BLOCK}"
    );
    let weights = input.weights;
    require_dense(&weights.gate_codes, "gate_codes", [intermediate, hidden])?;
    require_dense(
        &weights.gate_scales,
        "gate_scales",
        [
            intermediate.div_ceil(W8A8_SCALE_BLOCK),
            hidden / W8A8_SCALE_BLOCK,
        ],
    )?;
    require_dense(&weights.up_codes, "up_codes", [intermediate, hidden])?;
    require_dense(
        &weights.up_scales,
        "up_scales",
        [
            intermediate.div_ceil(W8A8_SCALE_BLOCK),
            hidden / W8A8_SCALE_BLOCK,
        ],
    )?;
    require_dense(&weights.down_codes, "down_codes", [hidden, intermediate])?;
    require_dense(
        &weights.down_scales,
        "down_scales",
        [
            hidden.div_ceil(W8A8_SCALE_BLOCK),
            intermediate / W8A8_SCALE_BLOCK,
        ],
    )?;
    ensure!(
        input.swiglu_limit.is_finite() && input.swiglu_limit > 0.0,
        "w8a8 shared expert swiglu limit {} must be positive and finite",
        input.swiglu_limit
    );
    out.validate()?;
    ensure!(
        out.shape == [hidden] && out.stride == [1],
        "w8a8 shared expert out must be contiguous [hidden] (shape {:?}, stride {:?})",
        out.shape,
        out.stride
    );
    scratch.validate()?;
    ensure!(
        scratch.stride == [1] && u64::from(scratch.shape[0]) >= scratch_bytes(hidden, intermediate),
        "w8a8 shared expert scratch must be contiguous and large enough"
    );
    no_overlap(&input.x, out, "x", "out")?;
    no_overlap(&input.x, scratch, "x", "scratch")?;
    no_overlap(scratch, out, "scratch", "out")?;
    for (weights, name) in [
        (&weights.gate_codes, "gate_codes"),
        (&weights.gate_scales, "gate_scales"),
        (&weights.up_codes, "up_codes"),
        (&weights.up_scales, "up_scales"),
        (&weights.down_codes, "down_codes"),
        (&weights.down_scales, "down_scales"),
    ] {
        no_overlap(weights, out, name, "out")?;
        no_overlap(weights, scratch, name, "scratch")?;
    }
    let shared_gate_up = u64::from(hidden) + u64::from(hidden / W8A8_SCALE_BLOCK);
    let shared_down = u64::from(intermediate) + u64::from(intermediate / W8A8_SCALE_BLOCK);
    ensure!(
        shared_gate_up <= W8A8_SHARED_LIMIT && shared_down <= W8A8_SHARED_LIMIT,
        "w8a8 shared expert shared staging {shared_gate_up}/{shared_down} B exceeds the {W8A8_SHARED_LIMIT} B limit (hidden {hidden}, intermediate {intermediate})"
    );
    Ok(W8A8Dims {
        hidden,
        intermediate,
    })
}

/// The shared expert's W8A8 decode contribution.
pub struct MoeSharedW8A8 {
    quant_rows: CudaFunction,
    fused: CudaFunction,
    #[cfg(test)]
    swiglu_quant_rows: CudaFunction,
    act_quant: CudaFunction,
    gate_up: [CudaFunction; 2],
    down: [CudaFunction; 2],
    fused_fp16_fault: Fp16Fault,
    #[cfg(test)]
    ffn_fault: Fp16Fault,
}

pub(crate) struct W8A8BlockCall<'a> {
    pub down: &'a crate::backend::cuda::ops::linear::NativeProjection,
    pub fp8: &'a crate::backend::cuda::ops::linear::Fp8Ops,
    pub common: &'a crate::backend::cuda::ops::common::CommonOpsRef,
    pub rows: crate::backend::cuda::contracts::RowDomain,
    pub gate: Tensor<bf16, 2>,
    pub up: Tensor<bf16, 2>,
    pub activation: Tensor<bf16, 2>,
    pub out: Tensor<bf16, 2>,
}

impl MoeSharedW8A8 {
    pub(crate) fn run_block(stream: &Arc<CudaStream>, call: W8A8BlockCall<'_>) -> Result<()> {
        let W8A8BlockCall {
            down,
            fp8,
            common,
            rows,
            gate,
            up,
            activation,
            out,
        } = call;
        let tensor3 = |tensor: Tensor<bf16, 2>| -> Result<Tensor<bf16, 3>> {
            tensor.validate()?;
            let [m, n] = tensor.shape;
            ensure!(
                tensor.stride == [u64::from(n), 1],
                "W8A8 block activation must be dense"
            );
            unsafe {
                Tensor::new(
                    tensor.ptr,
                    [m, 1, n],
                    [u64::from(n), u64::from(n), 1],
                    tensor.span_bytes,
                )
            }
        };
        common.gate.swiglu(
            stream,
            rows,
            tensor3(gate)?,
            tensor3(up)?,
            &mut TensorMut(tensor3(activation)?),
        )?;
        down.run(fp8, stream, activation, &TensorMut(out))
    }

    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        let module = cubin::module(ctx, "moe_ffn")?;
        let fp8 = cubin::module(ctx, "fp8_linear")?;
        Ok(Self {
            quant_rows: module.load_function("moe_act_quant_e4m0_rows")?,
            fused: fp8.load_function("fp8_block_gate_up_quant32")?,
            fused_fp16_fault: fp16_fault(ctx, &fp8, "W8A8 shared gate/up")?,
            #[cfg(test)]
            ffn_fault: fp16_fault(ctx, &module, "MoE W8A8 FFN")?,
            #[cfg(test)]
            swiglu_quant_rows: module.load_function("moe_swiglu_quant_e4m0_rows")?,
            act_quant: module.load_function("moe_act_quant_e4m0")?,
            gate_up: [
                module.load_function("moe_ffn_gate_up_e4m3_block32")?,
                module.load_function("moe_ffn_gate_up_e4m3_block32_exact")?,
            ],
            down: [
                module.load_function("moe_ffn_down_e4m3_block32")?,
                module.load_function("moe_ffn_down_e4m3_block32_exact")?,
            ],
        })
    }

    /// The contribution of the shared expert to one token.
    ///
    /// `scratch` holds the activation codes and scales, the BF16 hidden state
    /// and the down-input codes and scales; `scratch_bytes` sizes it.
    pub(crate) fn run<const ACCURATE: bool>(
        &self,
        stream: &Arc<CudaStream>,
        input: W8A8Inputs<'_>,
        scratch: &Tensor<u8, 1>,
        out: &mut TensorMut<bf16, 1>,
    ) -> Result<()> {
        let dims = validate(input, scratch, &out.0)?;
        let hidden = dims.hidden;
        let intermediate = dims.intermediate;
        let (hidden_i32, intermediate_i32) = (hidden as i32, intermediate as i32);
        let (offsets, _) = scratch_layout(hidden, intermediate);
        let (codes, scales) = match input.routed {
            Some(activation) => activation.bind(stream, &input.x, scratch, &out.0)?,
            None => (scratch.ptr + offsets[0], scratch.ptr + offsets[1]),
        };
        let state = scratch.ptr + offsets[2];
        let down_codes = scratch.ptr + offsets[3];
        let down_scales = scratch.ptr + offsets[4];
        let groups = hidden / W8A8_SCALE_BLOCK;
        let shared_gate_up = u64::from(hidden) + u64::from(groups);
        let shared_down = u64::from(intermediate) + u64::from(intermediate / W8A8_SCALE_BLOCK);
        let projected = 0u64;
        #[cfg(test)]
        let projected = if let Some(capture) = input.projection_capture {
            capture.validate()?;
            ensure!(
                capture.shape == [3, intermediate]
                    && capture.stride == [u64::from(intermediate), 1],
                "W8A8 projection capture extent"
            );
            no_overlap(&capture, scratch, "capture", "scratch")?;
            no_overlap(&capture, &input.x, "capture", "x")?;
            no_overlap(&capture, &out.0, "capture", "out")?;
            if let Some(routed) = input.routed {
                no_overlap(&capture, routed.storage, "capture", "routed activation")?;
            }
            capture.ptr
        } else {
            projected
        };
        unsafe {
            if input.routed.is_none() {
                stream
                    .launch_builder(&self.act_quant)
                    .arg(&input.x.ptr)
                    .arg(&codes)
                    .arg(&scales)
                    .arg(&(hidden as i32))
                    .launch(LaunchConfig {
                        grid_dim: (groups.div_ceil(W8A8_ROWS), 1, 1),
                        block_dim: (W8A8_THREADS, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            let mut gate = stream.launch_builder(&self.gate_up[usize::from(ACCURATE)]);
            gate.arg(&codes)
                .arg(&scales)
                .arg(&input.weights.gate_codes.ptr)
                .arg(&input.weights.gate_scales.ptr)
                .arg(&input.weights.up_codes.ptr)
                .arg(&input.weights.up_scales.ptr)
                .arg(&state)
                .arg(&hidden_i32)
                .arg(&intermediate_i32)
                .arg(&input.swiglu_limit);
            if ACCURATE {
                gate.arg(&projected);
            }
            gate.launch(LaunchConfig {
                grid_dim: (intermediate.div_ceil(W8A8_ROWS), 1, 1),
                block_dim: (W8A8_THREADS, 1, 1),
                shared_mem_bytes: shared_gate_up as u32,
            })?;
            stream
                .launch_builder(&self.act_quant)
                .arg(&state)
                .arg(&down_codes)
                .arg(&down_scales)
                .arg(&(intermediate as i32))
                .launch(LaunchConfig {
                    grid_dim: ((intermediate / W8A8_SCALE_BLOCK).div_ceil(W8A8_ROWS), 1, 1),
                    block_dim: (W8A8_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&self.down[usize::from(ACCURATE)])
                .arg(&down_codes)
                .arg(&down_scales)
                .arg(&input.weights.down_codes.ptr)
                .arg(&input.weights.down_scales.ptr)
                .arg(&out.0.ptr)
                .arg(&(hidden as i32))
                .arg(&(intermediate as i32))
                .launch(LaunchConfig {
                    grid_dim: (hidden.div_ceil(W8A8_ROWS), 1, 1),
                    block_dim: (W8A8_THREADS, 1, 1),
                    shared_mem_bytes: shared_down as u32,
                })?;
        }
        Ok(())
    }
}

/// Gate/up reads the input planes while writing the quantized hidden planes.
pub(crate) struct SharedPrefillWorkspace {
    codes: CudaSlice<u8>,
    scales: CudaSlice<u8>,
    hidden_codes: CudaSlice<u8>,
    hidden_scales: CudaSlice<u8>,
    #[cfg(test)]
    gate: CudaSlice<bf16>,
    #[cfg(test)]
    up: CudaSlice<bf16>,
}

pub(crate) struct SharedPrefillPlan {
    down: Fp8BlockPlan,
    weights: W8A8SharedWeights,
    grid: LaunchConfig,
    shape: [i32; 3],
    #[cfg(test)]
    projections: [Fp8BlockPlan; 2],
    packed: [Tensor<u8, 2>; 2],
    scales: [Tensor<u8, 2>; 2],
    #[cfg(test)]
    gate: Tensor<bf16, 2>,
    #[cfg(test)]
    up: Tensor<bf16, 2>,
    output: Tensor<bf16, 2>,
    input_quant_grid: LaunchConfig,
    #[cfg(test)]
    hidden_quant_grid: LaunchConfig,
}

impl SharedPrefillWorkspace {
    pub(crate) fn bytes(rows: usize, hidden: usize, intermediate: usize) -> Result<usize> {
        ensure!(
            rows > 0
                && hidden > 0
                && intermediate > 0
                && hidden.is_multiple_of(32)
                && intermediate.is_multiple_of(32),
            "shared prefill workspace requires complete K32 rows"
        );
        if rows == 1 {
            return Ok(0);
        }
        hidden
            .checked_add(intermediate)
            .and_then(|both| both.checked_add(both / 32))
            .and_then(|per_row| per_row.checked_mul(rows))
            .context("shared prefill workspace byte extent overflow")
    }

    pub(crate) fn new(
        s: &Arc<CudaStream>,
        rows: usize,
        hidden: usize,
        intermediate: usize,
    ) -> Result<Self> {
        ensure!(
            Self::bytes(rows, hidden, intermediate)? > 0,
            "shared prefill requires multiple rows"
        );

        Ok(Self {
            codes: s.alloc_zeros(rows * hidden)?,
            scales: s.alloc_zeros(rows * (hidden / 32))?,
            hidden_codes: s.alloc_zeros(rows * intermediate)?,
            hidden_scales: s.alloc_zeros(rows * (intermediate / 32))?,
            #[cfg(test)]
            gate: s.alloc_zeros(rows * intermediate)?,
            #[cfg(test)]
            up: s.alloc_zeros(rows * intermediate)?,
        })
    }

    pub(crate) fn bind(
        &self,
        s: &Arc<CudaStream>,
        fp8: &Fp8Ops,
        weights: W8A8SharedWeights,
        output: Tensor<bf16, 2>,
    ) -> Result<SharedPrefillPlan> {
        use crate::numerics::fp8::Fp8BlockScale;
        use crate::numerics::fp8::Fp8ScaleLayout;
        let [rows, hidden] = output.shape;
        let intermediate = weights.gate_codes.shape[0];
        ensure!(
            rows >= 2 && hidden.is_multiple_of(32) && intermediate.is_multiple_of(32),
            "invalid shared prefill projection dimensions"
        );
        let quantized = |width: u32, codes: &CudaSlice<u8>, scales: &CudaSlice<u8>| -> Result<_> {
            let groups = width / W8A8_SCALE_BLOCK;
            Ok((
                view(codes, s, 0, [rows, width], [u64::from(width), 1])?,
                view(scales, s, 0, [rows, groups], [u64::from(groups), 1])?,
            ))
        };
        let quant_grid = |groups: u32| -> Result<LaunchConfig> {
            let blocks = (u64::from(rows) * u64::from(groups)).div_ceil(8);
            ensure!(
                blocks <= i32::MAX as u64,
                "shared prefill quantization grid overflow"
            );
            Ok(LaunchConfig {
                grid_dim: (blocks as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        };
        let (input, input_scales) = quantized(hidden, &self.codes, &self.scales)?;
        let (state, state_scales) =
            quantized(intermediate, &self.hidden_codes, &self.hidden_scales)?;
        #[cfg(test)]
        let gate = view(
            &self.gate,
            s,
            0,
            [rows, intermediate],
            [u64::from(intermediate), 1],
        )?;
        #[cfg(test)]
        let up = view(&self.up, s, 0, gate.shape, gate.stride)?;
        let layout =
            Fp8ScaleLayout::Block(Fp8BlockScale::new([32, 32], safetensors::Dtype::F8_E8M0)?);
        let weight = |codes, ws| LinearWeightRef::Fp8 {
            codes,
            scale: Fp8ScaleRef::E8m0(ws),
            layout,
        };
        #[cfg(test)]
        let projection = |codes, ws, out| {
            fp8.bind_prefill_warp_mma(
                weight(codes, ws),
                input,
                Fp8ScaleRef::E8m0(input_scales),
                &TensorMut(out),
            )
        };
        for (w, scale) in [
            (weights.gate_codes, weights.gate_scales),
            (weights.up_codes, weights.up_scales),
        ] {
            require_dense(&w, "gate/up codes", [intermediate, hidden])?;
            require_dense(&scale, "gate/up scales", [intermediate / 32, hidden / 32])?;
            no_overlap(&w, &output, "gate/up codes", "output")?;
            no_overlap(&scale, &output, "gate/up scales", "output")?;
        }
        let blocks = u64::from(rows.div_ceil(16)) * u64::from(intermediate / 32);
        ensure!(
            blocks <= i32::MAX as u64,
            "shared gate/up grid extent overflow"
        );
        Ok(SharedPrefillPlan {
            shape: [
                rows.try_into()?,
                intermediate.try_into()?,
                hidden.try_into()?,
            ],
            weights,
            grid: LaunchConfig {
                grid_dim: (blocks as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            },
            down: fp8.bind_prefill_block(
                weight(weights.down_codes, weights.down_scales),
                state,
                Fp8ScaleRef::E8m0(state_scales),
                &TensorMut(output),
            )?,
            #[cfg(test)]
            projections: [
                projection(weights.gate_codes, weights.gate_scales, gate)?,
                projection(weights.up_codes, weights.up_scales, up)?,
            ],
            packed: [input, state],
            scales: [input_scales, state_scales],
            #[cfg(test)]
            gate,
            #[cfg(test)]
            up,
            output,
            input_quant_grid: quant_grid(input_scales.shape[1])?,
            #[cfg(test)]
            hidden_quant_grid: quant_grid(state_scales.shape[1])?,
        })
    }
}

impl SharedPrefillPlan {
    fn quant_input(
        &self,
        ops: &MoeSharedW8A8,
        s: &Arc<CudaStream>,
        x: Tensor<bf16, 2>,
    ) -> Result<()> {
        require_dense(&x, "prefill input", self.packed[0].shape)?;
        no_overlap(&x, &self.packed[0], "input", "codes")?;
        no_overlap(&x, &self.scales[0], "input", "scales")?;
        no_overlap(&x, &self.output, "input", "shared output")?;
        let [rows, k_blocks] = self.scales[0].shape;
        unsafe {
            s.launch_builder(&ops.quant_rows)
                .arg(&x.ptr)
                .arg(&self.packed[0].ptr)
                .arg(&self.scales[0].ptr)
                .arg(&(u64::from(rows) * u64::from(k_blocks)))
                .launch(self.input_quant_grid)?;
        }
        Ok(())
    }

    #[cfg(test)]
    fn quant_hidden(&self, ops: &MoeSharedW8A8, s: &Arc<CudaStream>, limit: f32) -> Result<()> {
        ensure!(
            limit.is_finite() && limit > 0.0,
            "invalid shared prefill SwiGLU limit"
        );
        let [rows, k_blocks] = self.scales[1].shape;
        run_fp16_fault(&ops.ffn_fault, s, || unsafe {
            s.launch_builder(&ops.swiglu_quant_rows)
                .arg(&self.gate.ptr)
                .arg(&self.up.ptr)
                .arg(&self.packed[1].ptr)
                .arg(&self.scales[1].ptr)
                .arg(&(u64::from(rows) * u64::from(k_blocks)))
                .arg(&limit)
                .launch(self.hidden_quant_grid)?;
            Ok(())
        })
    }

    pub(crate) fn run(
        &self,
        ops: &MoeSharedW8A8,
        s: &Arc<CudaStream>,
        x: Tensor<bf16, 2>,
        limit: f32,
    ) -> Result<()> {
        self.quant_input(ops, s, x)?;
        ensure!(
            limit.is_finite() && limit > 0.0,
            "invalid shared SwiGLU limit"
        );
        run_fp16_fault(&ops.fused_fp16_fault, s, || unsafe {
            s.launch_builder(&ops.fused)
                .arg(&self.packed[0].ptr)
                .arg(&self.scales[0].ptr)
                .arg(&self.weights.gate_codes.ptr)
                .arg(&self.weights.gate_scales.ptr)
                .arg(&self.weights.up_codes.ptr)
                .arg(&self.weights.up_scales.ptr)
                .arg(&self.packed[1].ptr)
                .arg(&self.scales[1].ptr)
                .arg(&self.shape[0])
                .arg(&self.shape[1])
                .arg(&self.shape[2])
                .arg(&limit)
                .launch(self.grid)?;
            Ok(())
        })?;
        self.down.run(s)
    }
}

#[cfg(test)]
mod tests;
