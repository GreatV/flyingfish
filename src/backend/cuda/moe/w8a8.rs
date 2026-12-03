//! Shared-expert W8A8 decode: E4M3 weights with one E8M0 scale per 32x32
//! weight block against an E4M3-quantized activation (kernels/moe_ffn.cu).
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
use crate::backend::cuda::contracts::{Tensor, TensorMut, dense_layout, no_overlap, view};
use crate::backend::cuda::cubin;
use crate::backend::cuda::linear::{Fp8BlockPlan, Fp8Ops, Fp8ScaleRef, LinearWeightRef};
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
    pub(crate) routed: Option<&'a super::w4a8::RoutedActivation<'a>>,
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
}

pub(crate) struct W8A8BlockCall<'a> {
    pub down: &'a super::super::linear::NativeProjection,
    pub fp8: &'a super::super::linear::Fp8Ops,
    pub common: &'a super::super::ops::CommonOpsRef,
    pub rows: super::super::contracts::RowDomain,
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
        Ok(Self {
            quant_rows: module.load_function("moe_act_quant_e4m0_rows")?,
            fused: cubin::module(ctx, "fp8_linear")?.load_function("fp8_block_gate_up_quant32")?,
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
        use crate::fp8::{Fp8BlockScale, Fp8ScaleLayout};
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
        unsafe {
            s.launch_builder(&ops.swiglu_quant_rows)
                .arg(&self.gate.ptr)
                .arg(&self.up.ptr)
                .arg(&self.packed[1].ptr)
                .arg(&self.scales[1].ptr)
                .arg(&(u64::from(rows) * u64::from(k_blocks)))
                .arg(&limit)
                .launch(self.hidden_quant_grid)?;
        }
        Ok(())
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
        unsafe {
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
        }
        self.down.run(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cuda::Device;
    use crate::backend::cuda::moe::testing;
    use crate::fp8::{decode_e4m3, encode_e4m3};
    use anyhow::{Result, ensure};
    use std::mem::size_of;

    /// DeepSeek-V4.1-Flash layer-0 shapes: 5120 hidden, 2304 shared
    /// intermediate.
    const HIDDEN: usize = 5120;
    const INTERMEDIATE: usize = 2304;
    /// The DeepSeek-V4.1-Flash SwiGLU clamp limit.
    const LIMIT: f32 = 10.0;
    /// Fixtures of the shared expert.
    const FIXTURES: usize = 3;

    /// BF16 ULP distance of two outputs; 1 is the accepted BF16 rounding step.
    const OUTPUT_ULP_TOL: u32 = 1;
    /// Absolute tolerance of the outputs whose BF16 ULP distance exceeds one:
    /// the host simulation of the device loop measures the FP32 accumulation
    /// against the FP64 oracle at 3.9e-3 and one forced BF16 rounding flip
    /// of the silu at 8.0, over the output scale 0..1.3e3; 16.0 covers both.
    const OUTPUT_ABS_TOL: f64 = 16.0;

    /// E4M3 magnitudes of the fixture weights.
    const MAGNITUDES: [u8; 3] = [0x20, 0x28, 0x30];

    /// SplitMix64 finalizer.
    fn hash64(value: u64) -> u64 {
        let mut x = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    /// Hash of one weight element.
    fn element_hash(row: usize, k: usize, salt: u64) -> u64 {
        hash64(
            (row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (k as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
                ^ salt,
        )
    }

    /// Hash of one weight scale block.
    fn scale_hash(row_block: usize, k_block: usize, salt: u64) -> u64 {
        hash64(
            (row_block as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)
                ^ (k_block as u64).wrapping_mul(0xA076_1D64_78BD_642F)
                ^ salt,
        )
    }

    /// The token activation: a scrambled pattern of exact BF16 values.
    fn activation() -> Vec<bf16> {
        (0..HIDDEN)
            .map(|i| {
                let t = ((hash64(i as u64) >> 40) & 0xFF) as f32;
                bf16::from_f32((t - 128.0) / 128.0)
            })
            .collect()
    }

    /// The E4M3 code of one weight element: a scrambled magnitude and sign.
    fn weight_code(row: usize, k: usize, salt: u64) -> u8 {
        let hash = element_hash(row, k, salt);
        MAGNITUDES[((hash >> 33) % 3) as usize] | (((hash >> 5) & 1) as u8) << 7
    }

    /// The E8M0 scale code of one weight scale block.
    fn scale_code(row_block: usize, k_block: usize, salt: u64) -> u8 {
        125 + (scale_hash(row_block, k_block, salt) % 3) as u8
    }

    /// One shared expert's fixture.
    struct Fixture {
        x: Vec<bf16>,
        gate_codes: Vec<u8>,
        gate_scales: Vec<u8>,
        up_codes: Vec<u8>,
        up_scales: Vec<u8>,
        down_codes: Vec<u8>,
        down_scales: Vec<u8>,
    }

    /// The fixture of one shared expert.
    fn fixture(index: usize) -> Fixture {
        let salt = (index as u64) * 0x1_0000;
        let gate_codes = (0..INTERMEDIATE)
            .flat_map(|row| (0..HIDDEN).map(move |k| weight_code(row, k, 0x1111 + salt)))
            .collect();
        let up_codes = (0..INTERMEDIATE)
            .flat_map(|row| (0..HIDDEN).map(move |k| weight_code(row, k, 0x2222 + salt)))
            .collect();
        let down_codes = (0..HIDDEN)
            .flat_map(|row| (0..INTERMEDIATE).map(move |k| weight_code(row, k, 0x3333 + salt)))
            .collect();
        let gate_rows = INTERMEDIATE.div_ceil(32);
        let gate_blocks = HIDDEN / 32;
        let down_rows = HIDDEN.div_ceil(32);
        let down_blocks = INTERMEDIATE / 32;
        let gate_scales = (0..gate_rows)
            .flat_map(|row| {
                (0..gate_blocks).map(move |block| scale_code(row, block, 0x4444 + salt))
            })
            .collect();
        let up_scales = (0..gate_rows)
            .flat_map(|row| {
                (0..gate_blocks).map(move |block| scale_code(row, block, 0x5555 + salt))
            })
            .collect();
        let down_scales = (0..down_rows)
            .flat_map(|row| {
                (0..down_blocks).map(move |block| scale_code(row, block, 0x6666 + salt))
            })
            .collect();
        Fixture {
            x: activation(),
            gate_codes,
            gate_scales,
            up_codes,
            up_scales,
            down_codes,
            down_scales,
        }
    }

    /// The weight scale grid read with the two extents swapped: the
    /// published grid is `[rows/32, k/32]` and the transposed read uses the
    /// row count as the row stride.
    fn transposed_scales(grid: &[u8], rows: usize, cols: usize) -> Vec<u8> {
        let mut out = vec![0u8; grid.len()];
        for row in 0..rows {
            for col in 0..cols {
                out[row * cols + col] = grid[col * rows + row];
            }
        }
        out
    }

    /// E8M0 scale value 2^(code - 127); 0xff is NaN.
    fn e8m0_value(code: u8) -> f64 {
        if code == 0xff {
            return f64::NAN;
        }
        let exponent = i64::from(code) - 127;
        f64::from_bits(((exponent + 1023) as u64) << 52)
    }

    /// ceil(log2(v)) of a positive normal float, from its bit pattern.
    fn log2_ceil(value: f32) -> i32 {
        let bits = value.to_bits();
        let exponent = ((bits >> 23) & 0xFF) as i32 - 127;
        exponent + i32::from((bits & 0x7FFFFF) != 0)
    }

    /// Activation quantization of one row: per `block` elements the amax is
    /// floored at 1e-4, the E8M0 scale is 2^ceil(log2(amax/448)) and the
    /// codes are E4M3.
    fn quantize(values: &[f32], block: usize) -> (Vec<u8>, Vec<u8>) {
        let mut codes = Vec::with_capacity(values.len());
        let mut scales = Vec::with_capacity(values.len() / block);
        for group in 0..values.len() / block {
            let chunk = &values[group * block..group * block + block];
            let mut amax = 0.0f32;
            for value in chunk {
                amax = amax.max(value.abs());
            }
            let amax = amax.max(1e-4);
            let exponent = log2_ceil(amax * (1.0f32 / 448.0f32));
            let scale = f32::from_bits(((exponent + 127) as u32) << 23);
            for value in chunk {
                codes.push(encode_e4m3((*value / scale).clamp(-448.0, 448.0)));
            }
            scales.push((exponent + 127) as u8);
        }
        (codes, scales)
    }

    /// FP64 reference of the shared expert path.
    struct Oracle {
        hidden: usize,
        intermediate: usize,
        limit: f64,
        clamp: bool,
        /// Elements per activation scale.
        quant_block: usize,
        /// Read the weight scale grids with the two extents swapped.
        transposed_scales: bool,
    }

    impl Oracle {
        fn new(hidden: usize, intermediate: usize, limit: f64) -> Self {
            Self {
                hidden,
                intermediate,
                limit,
                clamp: true,
                quant_block: 32,
                transposed_scales: false,
            }
        }

        /// The weight scale of the block (row/32, k/32) in the grid
        /// `[ceil(rows/32), ceil(k/32)]`.
        fn weight_scale(
            &self,
            grid: &[u8],
            rows: usize,
            cols: usize,
            row: usize,
            block: usize,
        ) -> f64 {
            let row_block = row / 32;
            let index = if self.transposed_scales {
                block * rows + row_block
            } else {
                row_block * cols + block
            };
            e8m0_value(grid[index])
        }

        /// The gate and up dots before the clamp. The activation scale of a
        /// block multiplies that block's dot once and the weight block scale
        /// of the grid cell (row/32, block) multiplies the 32-element dot.
        fn gate_up(&self, fx: &Fixture) -> (Vec<f64>, Vec<f64>) {
            let x: Vec<f32> = fx.x.iter().map(|value| value.to_f32()).collect();
            let (x_codes, x_scales) = quantize(&x, self.quant_block);
            let blocks = self.hidden / 32;
            let grid_rows = self.intermediate.div_ceil(32);
            let grid_cols = self.hidden / 32;
            let mut gates = vec![0.0f64; self.intermediate];
            let mut ups = vec![0.0f64; self.intermediate];
            for j in 0..self.intermediate {
                let mut gate_sum = 0.0f64;
                let mut up_sum = 0.0f64;
                for block in 0..blocks {
                    let first = (block * 32) / self.quant_block;
                    let last = ((block + 1) * 32) / self.quant_block;
                    let mut gate_block = 0.0f64;
                    let mut up_block = 0.0f64;
                    for (sub, sub_scale) in x_scales[first..last].iter().enumerate() {
                        let sub = first + sub;
                        let mut gate_sub = 0.0f64;
                        let mut up_sub = 0.0f64;
                        for k in (sub * self.quant_block)..((sub + 1) * self.quant_block) {
                            let index = block * 32 + (k - sub * self.quant_block);
                            let a = f64::from(decode_e4m3(x_codes[index]));
                            gate_sub +=
                                f64::from(decode_e4m3(fx.gate_codes[j * self.hidden + index])) * a;
                            up_sub +=
                                f64::from(decode_e4m3(fx.up_codes[j * self.hidden + index])) * a;
                        }
                        let act_scale = e8m0_value(*sub_scale);
                        gate_block += gate_sub * act_scale;
                        up_block += up_sub * act_scale;
                    }
                    let gate_scale =
                        self.weight_scale(&fx.gate_scales, grid_rows, grid_cols, j, block);
                    let up_scale = self.weight_scale(&fx.up_scales, grid_rows, grid_cols, j, block);
                    gate_sum += gate_block * gate_scale;
                    up_sum += up_block * up_scale;
                }
                gates[j] = gate_sum;
                ups[j] = up_sum;
            }
            (gates, ups)
        }

        /// The BF16 down-input row after the clamped SwiGLU: FP32 silu times
        /// the up branch in FP32 and one BF16 cast (model definition
        /// Expert.forward).
        fn hidden_state(&self, fx: &Fixture) -> Vec<f64> {
            let (gates, ups) = self.gate_up(fx);
            gates
                .iter()
                .zip(ups.iter())
                .map(|(gate, up)| {
                    let g = f64::from(bf16::from_f32(*gate as f32).to_f32());
                    let u = f64::from(bf16::from_f32(*up as f32).to_f32());
                    let (g, u) = if self.clamp {
                        (g.min(self.limit), u.clamp(-self.limit, self.limit))
                    } else {
                        (g, u)
                    };
                    let silu = g / (1.0 + (-g).exp());
                    let product = silu as f32 * u as f32;
                    f64::from(bf16::from_f32(product).to_f32())
                })
                .collect()
        }

        /// The shared expert contribution of one token.
        fn forward(&self, fx: &Fixture) -> Vec<f64> {
            let state = self.hidden_state(fx);
            let scaled: Vec<f32> = state.iter().map(|value| *value as f32).collect();
            let (codes, scales) = quantize(&scaled, self.quant_block);
            let blocks = self.intermediate / 32;
            let grid_rows = self.hidden.div_ceil(32);
            let grid_cols = self.intermediate / 32;
            let mut out = vec![0.0f64; self.hidden];
            for (d, slot) in out.iter_mut().enumerate() {
                let mut acc = 0.0f64;
                for block in 0..blocks {
                    let first = (block * 32) / self.quant_block;
                    let last = ((block + 1) * 32) / self.quant_block;
                    let mut sum = 0.0f64;
                    for (sub, sub_scale) in scales[first..last].iter().enumerate() {
                        let sub = first + sub;
                        let mut sub_sum = 0.0f64;
                        for k in (sub * self.quant_block)..((sub + 1) * self.quant_block) {
                            let index = block * 32 + (k - sub * self.quant_block);
                            let a = f64::from(decode_e4m3(codes[index]));
                            sub_sum += f64::from(decode_e4m3(
                                fx.down_codes[d * self.intermediate + index],
                            )) * a;
                        }
                        sum += sub_sum * e8m0_value(*sub_scale);
                    }
                    let weight_scale =
                        self.weight_scale(&fx.down_scales, grid_rows, grid_cols, d, block);
                    acc += sum * weight_scale;
                }
                *slot = f64::from(bf16::from_f32(acc as f32).to_f32());
            }
            out
        }
    }

    /// Tensor view over host-side storage, for the validation test.
    fn fake<T: Copy, const R: usize>(shape: [u32; R], ptr: u64) -> Tensor<T, R> {
        let (stride, count) = dense_layout(shape).expect("dense layout");
        unsafe {
            Tensor::new(ptr, shape, stride, count * size_of::<T>() as u64).expect("fake tensor")
        }
    }

    fn fake_mut<T: Copy, const R: usize>(shape: [u32; R], ptr: u64) -> TensorMut<T, R> {
        let (stride, count) = dense_layout(shape).expect("dense layout");
        unsafe {
            TensorMut::new(ptr, shape, stride, count * size_of::<T>() as u64).expect("fake tensor")
        }
    }

    #[test]
    fn shared_prefill_workspace_bounds() -> Result<()> {
        assert_eq!(SharedPrefillWorkspace::bytes(1, HIDDEN, INTERMEDIATE)?, 0);
        assert_eq!(
            SharedPrefillWorkspace::bytes(16, HIDDEN, INTERMEDIATE)?,
            122_496
        );
        assert_eq!(SharedPrefillWorkspace::bytes(2, 32, 64)?, 2 * (32 + 64 + 3));
        assert!(SharedPrefillWorkspace::bytes(usize::MAX, HIDDEN, INTERMEDIATE).is_err());
        assert!(SharedPrefillWorkspace::bytes(8, 33, INTERMEDIATE).is_err());
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires an admitted Turing GPU"]
    fn shared_prefill_turing_physical_words_and_join() -> Result<()> {
        use crate::backend::cuda::moe::combine::{Accumulator, CombineOps, MoeCombineAccum};
        use half::f16;
        use safetensors::Dtype;
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        if std::env::var("FF_MOE_CHILD").as_deref() != Ok("shared-prefill-half") {
            let child = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "backend::cuda::moe::w8a8::tests::shared_prefill_turing_physical_words_and_join", "--include-ignored", "--test-threads=1", "--nocapture"])
                .env("FF_MOE_CHILD", "shared-prefill-half")
                .output()?;
            ensure!(
                child.status.code() == Some(73),
                "Turing shared word or overflow control failed: {} {}",
                String::from_utf8_lossy(&child.stdout),
                String::from_utf8_lossy(&child.stderr)
            );
            return Ok(());
        }
        let d = Device::new(0)?;
        ensure!(
            cubin::capability(&d.ctx)? == 75,
            "Turing shared prefill control requires sm75"
        );
        let s = &d.stream;
        let half = |v: f32| bf16::from_bits(f16::from_f32(v).to_bits());
        let rows = 2;
        let dim = 32;
        let identity: Vec<u8> = (0..dim * dim)
            .map(|i| if i / dim == i % dim { 0x38 } else { 0 })
            .collect();
        let matrix = testing::upload_device(&d, identity)?;
        let scales = testing::upload_device(&d, vec![127_u8])?;
        let w = view(&matrix, s, 0, [32, 32], [32, 1])?;
        let scale = view(&scales, s, 0, [1, 1], [1, 1])?;
        let weights = W8A8SharedWeights {
            gate_codes: w,
            gate_scales: scale,
            up_codes: w,
            up_scales: scale,
            down_codes: w,
            down_scales: scale,
        };
        let values = [1.0, -2.0];
        let x = testing::upload_device(
            &d,
            values
                .into_iter()
                .flat_map(|v| vec![half(v); dim])
                .collect(),
        )?;
        let output = testing::zeros::<bf16>(s, rows * dim)?;
        let joined = testing::zeros::<bf16>(s, rows * dim)?;
        let words = |a: &CudaSlice<bf16>| view(a, s, 0, [2, 32], [32, 1]);
        let shared = MoeSharedW8A8::new(&d.ctx)?;
        let workspace = SharedPrefillWorkspace::new(s, rows, dim, dim)?;
        let plan = workspace.bind(s, &Fp8Ops::new(&d.ctx)?, weights, words(&output)?)?;
        d.finish_upload()?;
        plan.run(&shared, s, words(&x)?, LIMIT)?;
        let stored = s.clone_dtoh(&output)?;
        let expected: Vec<_> = values
            .into_iter()
            .flat_map(|v| {
                let h = f16::from_f32(v / (1.0 + (-v).exp()) * v).to_f32();
                let (q, scale) = quantize(&vec![h; dim], 32);
                q.into_iter().map(move |byte| {
                    half(decode_e4m3(byte) * 2.0_f32.powi(i32::from(scale[0]) - 127))
                })
            })
            .collect();
        ensure!(
            stored == expected,
            "Turing identity projections or physical activation differ"
        );
        let combine = CombineOps::new(&d.ctx)?;
        for (format, one) in [(Dtype::BF16, bf16::from_f32(1.0)), (Dtype::F16, half(1.0))] {
            let routed = testing::upload_device(&d, vec![one; rows * dim])?;
            d.finish_upload()?;
            combine.combine_accum(
                s,
                &MoeCombineAccum {
                    accumulator: Accumulator::SharedPrefill(format),
                    contributions: view(&routed, s, 0, [2, 1, 32], [32, 32, 1])?,
                    shared_out: words(&output)?,
                    y: TensorMut(words(&joined)?),
                },
            )?;
            for (actual, shared) in s.clone_dtoh(&joined)?.iter().zip(&expected) {
                ensure!(
                    actual.to_bits()
                        == half(1.0 + f16::from_bits(shared.to_bits()).to_f32()).to_bits(),
                    "mixed-word join differs for {format:?}"
                );
            }
        }
        ensure!(
            half(1.0).to_bits() == 0x3c00 && bf16::from_f32(1.0).to_bits() == 0x3f80,
            "physical word control"
        );
        let largest = testing::upload_device(&d, vec![half(65504.0); rows * dim])?;
        d.finish_upload()?;
        combine.combine_accum(
            s,
            &MoeCombineAccum {
                accumulator: Accumulator::SharedPrefill(Dtype::F16),
                contributions: view(&largest, s, 0, [2, 1, 32], [32, 32, 1])?,
                shared_out: words(&largest)?,
                y: TensorMut(words(&joined)?),
            },
        )?;
        use cudarc::driver::sys::CUresult;
        let trap = s
            .synchronize()
            .expect_err("overflowing FP16 join completed");
        ensure!(
            matches!(
                trap.0,
                CUresult::CUDA_ERROR_ILLEGAL_INSTRUCTION | CUresult::CUDA_ERROR_LAUNCH_FAILED
            ),
            "unrelated CUDA error at checked FP16 join: {trap:?}"
        );
        std::process::exit(73)
    }

    fn prefill_scores(values: &[bf16], reference: &[bf16]) -> Result<[f64; 3]> {
        ensure!(
            values.len() == reference.len() && !values.is_empty(),
            "prefill reference extent"
        );
        let ordered = |word: bf16| {
            let bits = i32::from(word.to_bits());
            if bits & 0x8000 == 0 {
                bits
            } else {
                -(bits & 0x7fff)
            }
        };
        let mut maxima = [0.0_f64; 3];
        for (&a, &b) in values.iter().zip(reference) {
            ensure!(
                a.is_finite() && b.is_finite(),
                "nonfinite shared prefill result"
            );
            let delta = (f64::from(a.to_f32()) - f64::from(b.to_f32())).abs();
            maxima[0] = maxima[0].max(f64::from(ordered(a).abs_diff(ordered(b))));
            maxima[1] = maxima[1].max(delta);
            maxima[2] = maxima[2].max(delta / f64::from(b.to_f32()).abs().max(1.0));
        }
        Ok(maxima)
    }

    #[test]
    #[ignore = "requires an admitted GPU and a frozen shared-expert publisher fixture"]
    fn shared_prefill_matches_frozen_publisher() -> Result<()> {
        use safetensors::{Dtype, SafeTensors};
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let path = std::env::var_os("FF_DEEPSEEK_SHARED_PREFILL_REFERENCE")
            .context("missing shared prefill publisher fixture")?;
        let file = std::fs::read(path)?;
        let packet = SafeTensors::deserialize(&file)?;
        const ROWS: usize = 64;
        let blob = |name: &str, dtype: Dtype, shape: &[usize]| -> Result<&[u8]> {
            let v = packet.tensor(name)?;
            ensure!(
                v.dtype() == dtype && v.shape() == shape,
                "shared prefill fixture {name} dtype or shape differs"
            );
            Ok(v.data())
        };
        let words = |name: &str, width| -> Result<Vec<bf16>> {
            Ok(blob(name, Dtype::BF16, &[ROWS, width])?
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| bf16::from_bits(u16::from_le_bytes(*v)))
                .collect())
        };
        let floor: Vec<_> = blob("floor", Dtype::F64, &[4, 3])?
            .as_chunks::<8>()
            .0
            .iter()
            .map(|v| f64::from_le_bytes(*v))
            .collect();
        ensure!(
            floor.iter().all(|v| v.is_finite() && *v >= 0.0),
            "invalid prefill reference floor"
        );
        let d = Device::new(0)?;
        let s = &d.stream;
        let weight = |n: usize, k: usize, name: &str| -> Result<_> {
            let data = testing::upload_device(&d, blob(name, Dtype::U8, &[n, k])?.to_vec())?;
            let v = view(&data, s, 0, [n as u32, k as u32], [k as u64, 1])?;
            Ok((data, v))
        };
        let (_g, g) = weight(INTERMEDIATE, HIDDEN, "w1")?;
        let (_u, u) = weight(INTERMEDIATE, HIDDEN, "w3")?;
        let (_d, w) = weight(HIDDEN, INTERMEDIATE, "w2")?;
        let (_gs, gs) = weight(INTERMEDIATE / 32, HIDDEN / 32, "w1s")?;
        let (_us, us) = weight(INTERMEDIATE / 32, HIDDEN / 32, "w3s")?;
        let (_ds, ds) = weight(HIDDEN / 32, INTERMEDIATE / 32, "w2s")?;
        let weights = W8A8SharedWeights {
            gate_codes: g,
            gate_scales: gs,
            up_codes: u,
            up_scales: us,
            down_codes: w,
            down_scales: ds,
        };
        let x = testing::upload_device(&d, words("x", HIDDEN)?)?;
        let routed_words = blob("routed", Dtype::BF16, &[ROWS, 2, HIDDEN])?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| bf16::from_bits(u16::from_le_bytes(*v)))
            .collect();
        let routed = testing::upload_device(&d, routed_words)?;
        let joined = testing::zeros::<bf16>(s, ROWS * HIDDEN)?;
        let combine = crate::backend::cuda::moe::combine::CombineOps::new(&d.ctx)?;
        let guard = bf16::from_bits(0x7fc1);
        let out = testing::upload_device(&d, vec![guard; (ROWS + 1) * HIDDEN])?;
        d.finish_upload()?;
        let mut work = SharedPrefillWorkspace::new(s, ROWS, HIDDEN, INTERMEDIATE)?;
        let ops = MoeSharedW8A8::new(&d.ctx)?;
        let fp = Fp8Ops::new(&d.ctx)?;
        let matrix = |buffer: &CudaSlice<bf16>, first: usize, rows: usize, width: usize| {
            view(
                buffer,
                s,
                first * width,
                [rows as u32, width as u32],
                [width as u64, 1],
            )
        };
        let all = work.bind(s, &fp, weights, matrix(&out, 0, ROWS, HIDDEN)?)?;
        all.quant_input(&ops, s, matrix(&x, 0, ROWS, HIDDEN)?)?;
        ensure!(
            s.clone_dtoh(&work.codes)? == blob("input_codes", Dtype::U8, &[ROWS, HIDDEN])?
                && s.clone_dtoh(&work.scales)?
                    == blob("input_scales", Dtype::U8, &[ROWS, HIDDEN / 32])?,
            "input quantization differs from publisher"
        );
        s.memcpy_htod(&words("published_gate", INTERMEDIATE)?, &mut work.gate)?;
        s.memcpy_htod(&words("published_up", INTERMEDIATE)?, &mut work.up)?;
        all.quant_hidden(&ops, s, LIMIT)?;
        let encoded = s.clone_dtoh(&work.hidden_codes.slice(..ROWS * INTERMEDIATE))?;
        let scales = s.clone_dtoh(&work.hidden_scales.slice(..ROWS * INTERMEDIATE / 32))?;
        ensure!(
            encoded == blob("hidden_codes", Dtype::U8, &[ROWS, INTERMEDIATE])?
                && scales == blob("hidden_scales", Dtype::U8, &[ROWS, INTERMEDIATE / 32])?,
            "single-round activation quantization differs from publisher"
        );
        let gold = [
            words("oracle_gate", INTERMEDIATE)?,
            words("oracle_up", INTERMEDIATE)?,
            words("oracle_down", HIDDEN)?,
            words("oracle_join", HIDDEN)?,
        ];
        let mut defects = 0;
        let mut evaluate = |r, first| -> Result<()> {
            let plan = work.bind(s, &fp, weights, matrix(&out, 0, r, HIDDEN)?)?;
            let codes = s.clone_dtoh(&work.hidden_codes.slice(..r * INTERMEDIATE))?;
            let scales = s.clone_dtoh(&work.hidden_scales.slice(..r * INTERMEDIATE / 32))?;
            plan.quant_input(&ops, s, matrix(&x, first, r, HIDDEN)?)?;
            plan.projections[0].run(s)?;
            plan.projections[1].run(s)?;
            plan.quant_hidden(&ops, s, LIMIT)?;
            ensure!(
                codes == s.clone_dtoh(&work.hidden_codes.slice(..r * INTERMEDIATE))?
                    && scales
                        == s.clone_dtoh(&work.hidden_scales.slice(..r * INTERMEDIATE / 32))?,
                "fused hidden codes/scales differ from separate projections"
            );
            use crate::backend::cuda::moe::combine::{Accumulator, MoeCombineAccum};
            combine.combine_accum(
                s,
                &MoeCombineAccum {
                    accumulator: Accumulator::SharedPrefill(Dtype::BF16),
                    contributions: view(
                        &routed,
                        s,
                        first * 2 * HIDDEN,
                        [r as u32, 2, HIDDEN as u32],
                        [(2 * HIDDEN) as u64, HIDDEN as u64, 1],
                    )?,
                    shared_out: matrix(&out, 0, r, HIDDEN)?,
                    y: TensorMut(matrix(&joined, 0, r, HIDDEN)?),
                },
            )?;
            let actual = [
                s.clone_dtoh(&work.gate.slice(..r * INTERMEDIATE))?,
                s.clone_dtoh(&work.up.slice(..r * INTERMEDIATE))?,
                s.clone_dtoh(&out.slice(..r * HIDDEN))?,
                s.clone_dtoh(&joined.slice(..r * HIDDEN))?,
            ];
            ensure!(
                actual[2]
                    .as_chunks::<HIDDEN>()
                    .0
                    .iter()
                    .enumerate()
                    .all(|(i, row)| {
                        actual[2][..i * HIDDEN]
                            .as_chunks::<HIDDEN>()
                            .0
                            .iter()
                            .all(|other| row != other)
                    }),
                "shared prefill produced duplicate output rows"
            );
            for (stage, width) in [INTERMEDIATE, INTERMEDIATE, HIDDEN, HIDDEN]
                .into_iter()
                .enumerate()
            {
                let m = prefill_scores(
                    &actual[stage],
                    &gold[stage][first * width..(first + r) * width],
                )?;
                defects += usize::from(
                    m.iter()
                        .zip(&floor[stage * 3..stage * 3 + 3])
                        .any(|(v, f)| v > f),
                );
                println!(
                    "SHARED_PREFILL_SCORE rows={r} first={first} stage={stage} errors={m:?} frozen={:?}",
                    &floor[stage * 3..stage * 3 + 3]
                );
            }
            Ok(())
        };
        for r in [2, 8, 9, 15, 16, 17, 32, 63, 64] {
            let p = work.bind(s, &fp, weights, matrix(&out, 0, r, HIDDEN)?)?;
            let v = matrix(&x, 0, r, HIDDEN)?;
            {
                #[cfg(feature = "cuda")]
                let _range =
                    crate::backend::cuda::profile::Range::new(true, c"shared_prefill_three");
                p.run(&ops, s, v, LIMIT)?;
            }
            evaluate(r, 0)?;
            ensure!(
                s.clone_dtoh(&out.slice(r * HIDDEN..(r + 1) * HIDDEN))?
                    .iter()
                    .all(|v| v.to_bits() == guard.to_bits()),
                "shared prefill overwrote row {r} beyond the admitted chunk"
            );
            if r == 16 {
                let graph = testing::capture(s, || p.run(&ops, s, v, LIMIT))?;
                graph.launch()?;
                evaluate(r, 0)?;
                for chunk in 0..256 {
                    let start = chunk % 4 * r;
                    p.run(&ops, s, matrix(&x, start, r, HIDDEN)?, LIMIT)?;
                    if chunk >= 252 {
                        evaluate(r, start)?;
                    }
                }
            }
        }
        for first in (0..ROWS).step_by(17) {
            let r = 17.min(ROWS - first);
            let plan = work.bind(s, &fp, weights, matrix(&out, 0, r, HIDDEN)?)?;
            plan.run(&ops, s, matrix(&x, first, r, HIDDEN)?, LIMIT)?;
            evaluate(r, first)?;
        }
        let scalar_bytes = usize::try_from(scratch_bytes(HIDDEN as u32, INTERMEDIATE as u32))?;
        let scalar = testing::zeros::<u8>(s, scalar_bytes)?;
        ops.run::<false>(
            s,
            W8A8Inputs {
                x: view(&x, s, (ROWS - 1) * HIDDEN, [HIDDEN as u32], [1])?,
                weights: &weights,
                routed: None,
                swiglu_limit: LIMIT,
                projection_capture: None,
            },
            &view(&scalar, s, 0, [u32::try_from(scalar_bytes)?], [1])?,
            &mut TensorMut(view(&out, s, 0, [HIDDEN as u32], [1])?),
        )?;
        let last = prefill_scores(
            &s.clone_dtoh(&out.slice(..HIDDEN))?,
            &gold[2][(ROWS - 1) * HIDDEN..],
        )?;
        println!(
            "SHARED_PREFILL_SINGLETON row=63 errors={last:?} frozen={:?}",
            &floor[6..9]
        );
        defects += usize::from(last.iter().zip(&floor[6..9]).any(|(v, f)| v > f));
        ensure!(
            s.clone_dtoh(&out.slice(ROWS * HIDDEN..))?
                .iter()
                .all(|w| w.to_bits() == guard.to_bits()),
            "shared prefill overwrote output guard"
        );
        all.quant_input(&ops, s, matrix(&x, 0, ROWS, HIDDEN)?)?;
        let stride = HIDDEN / 32;
        let input_scales = s.clone_dtoh(&work.scales)?;
        let broadcast = input_scales[..stride].repeat(ROWS);
        ensure!(broadcast != input_scales, "row-scale control lacks signal");
        s.memcpy_htod(&broadcast, &mut work.scales)?;
        all.projections[0].run(s)?;
        let mutant = prefill_scores(&s.clone_dtoh(&work.gate)?, &gold[0])?;
        ensure!(
            mutant.iter().zip(&floor).any(|(m, f)| m > f),
            "row-zero scale broadcast passed"
        );
        println!(
            "SHARED_PREFILL_CONTROL wrong_scale={mutant:?} chunks=256 tokens=4096 guard=ok defects={defects}"
        );
        ensure!(
            defects == 0,
            "shared prefill exceeded frozen publisher floor in {defects} cells"
        );
        Ok(())
    }

    #[test]
    fn w8a8_block_scale_grid_matches_the_published_layout() {
        // The published grid of a [rows, k] weight is [ceil(rows/32),
        // ceil(k/32)] and the scale of the block (row/32, k/32) multiplies
        // that 32x32 block.
        let fx = fixture(0);
        assert_eq!(fx.gate_codes.len(), INTERMEDIATE * HIDDEN);
        assert_eq!(fx.gate_scales.len(), 72 * 160);
        assert_eq!(fx.up_scales.len(), 72 * 160);
        assert_eq!(fx.down_scales.len(), 160 * 72);
        let grid_rows = INTERMEDIATE.div_ceil(32);
        let grid_cols = HIDDEN / 32;
        for row in [0usize, 31, 32, 71, 72, INTERMEDIATE - 1] {
            for block in [0usize, 1, 159] {
                assert_eq!(
                    fx.gate_scales[row / 32 * grid_cols + block],
                    scale_code(row / 32, block, 0x4444),
                    "w8a8 gate scale of the block ({row}, {block}) is misplaced"
                );
            }
        }
        // The transposed read of the same grid lands on other blocks.
        let transposed = transposed_scales(&fx.gate_scales, grid_rows, grid_cols);
        assert_ne!(transposed, fx.gate_scales, "w8a8 scale grid is symmetric");
        let down_rows = HIDDEN.div_ceil(32);
        let down_cols = INTERMEDIATE / 32;
        let transposed_down = transposed_scales(&fx.down_scales, down_rows, down_cols);
        assert_ne!(
            transposed_down, fx.down_scales,
            "w8a8 down scale grid is symmetric"
        );
    }

    #[test]
    fn w8a8_validation_names_every_failed_extent() {
        let hidden = 256u32;
        let intermediate = 128u32;
        // The synthetic buffers are spaced so that no two of them overlap.
        let weights = W8A8SharedWeights {
            gate_codes: fake::<u8, 2>([intermediate, hidden], 0x1_0000),
            gate_scales: fake::<u8, 2>([intermediate / 32, hidden / 32], 0x1_9000),
            up_codes: fake::<u8, 2>([intermediate, hidden], 0x1_A000),
            up_scales: fake::<u8, 2>([intermediate / 32, hidden / 32], 0x2_3000),
            down_codes: fake::<u8, 2>([hidden, intermediate], 0x2_4000),
            down_scales: fake::<u8, 2>([hidden / 32, intermediate / 32], 0x2_D000),
        };
        let x = fake::<bf16, 1>([hidden], 0x3_0000);
        let out = fake_mut::<bf16, 1>([hidden], 0x3_1000);
        let scratch = fake_mut::<u8, 1>([scratch_bytes(hidden, intermediate) as u32], 0x3_2000);
        let input = W8A8Inputs {
            x,
            routed: None,
            weights: &weights,
            swiglu_limit: LIMIT,
            projection_capture: None,
        };
        validate(input, &scratch.0, &out.0).expect("valid w8a8 extents");
        for ptr in [scratch.0.ptr + 16, out.0.ptr + 16] {
            let aliased = W8A8SharedWeights {
                up_scales: fake(weights.up_scales.shape, ptr),
                ..weights
            };
            assert!(
                validate(
                    W8A8Inputs {
                        weights: &aliased,
                        ..input
                    },
                    &scratch.0,
                    &out.0
                )
                .is_err()
            );
        }
        let check = |error: Result<W8A8Dims>, expected: &str| {
            let error = error
                .expect_err("w8a8 validation accepted a bad extent")
                .to_string();
            assert!(
                error.contains(expected),
                "w8a8 validation error {error:?} does not name {expected}"
            );
        };
        let mut bad = input;
        bad.x = fake::<bf16, 1>([hidden - 1], 0x3_0000);
        check(validate(bad, &scratch.0, &out.0), "hidden");
        let short_gate = W8A8SharedWeights {
            gate_codes: fake::<u8, 2>([intermediate, hidden / 2], 0x1_0000),
            ..weights
        };
        let mut bad = input;
        bad.weights = &short_gate;
        check(validate(bad, &scratch.0, &out.0), "gate_codes");
        let wide_scales = W8A8SharedWeights {
            gate_scales: fake::<u8, 2>([intermediate / 32 + 1, hidden / 32], 0x1_9000),
            ..weights
        };
        let mut bad = input;
        bad.weights = &wide_scales;
        check(validate(bad, &scratch.0, &out.0), "gate_scales");
        let long_down = W8A8SharedWeights {
            down_codes: fake::<u8, 2>([hidden, intermediate + 8], 0x2_4000),
            ..weights
        };
        let mut bad = input;
        bad.weights = &long_down;
        check(validate(bad, &scratch.0, &out.0), "down_codes");
        let mut bad = input;
        bad.swiglu_limit = 0.0;
        check(validate(bad, &scratch.0, &out.0), "swiglu limit");
        let short = fake_mut::<u8, 1>([16], 0x3_2000);
        check(validate(input, &short.0, &out.0), "scratch");
        let bad_out = fake_mut::<bf16, 1>([hidden + 32], 0x3_1000);
        check(validate(input, &scratch.0, &bad_out.0), "out");
    }

    #[test]
    fn w8a8_block_scale_transpose_changes_the_contribution() {
        let fx = fixture(0);
        let oracle = Oracle::new(HIDDEN, INTERMEDIATE, LIMIT as f64);
        let straight = oracle.forward(&fx);
        let mut transposed = oracle;
        transposed.transposed_scales = true;
        let swapped = transposed.forward(&fx);
        assert_ne!(
            straight, swapped,
            "w8a8 block-scale transpose control escaped"
        );
    }

    #[test]
    fn w8a8_unclamped_swiglu_changes_the_contribution() {
        let fx = fixture(0);
        let clamped = Oracle::new(HIDDEN, INTERMEDIATE, LIMIT as f64);
        let mut unclamped = Oracle::new(HIDDEN, INTERMEDIATE, LIMIT as f64);
        unclamped.clamp = false;
        // The fixture must straddle the clamp: the gate branch above the
        // limit, the gate branch below it and the up branch on both sides.
        let (gates, ups) = clamped.gate_up(&fx);
        let limit = LIMIT as f64;
        assert!(
            gates.iter().any(|gate| *gate > limit),
            "w8a8 fixture gate never exceeds the clamp limit"
        );
        assert!(
            gates.iter().any(|gate| *gate < -limit),
            "w8a8 fixture gate never falls below the clamp limit"
        );
        assert!(
            ups.iter().any(|up| up.abs() > limit),
            "w8a8 fixture up never exceeds the clamp limit"
        );
        assert_ne!(
            clamped.forward(&fx),
            unclamped.forward(&fx),
            "w8a8 clamped-swiglu control escaped"
        );
    }

    #[test]
    fn w8a8_activation_granularity_changes_the_contribution() {
        let fx = fixture(1);
        let oracle = Oracle::new(HIDDEN, INTERMEDIATE, LIMIT as f64);
        let straight = oracle.forward(&fx);
        let mut coarse = oracle;
        coarse.quant_block = 16;
        let halved = coarse.forward(&fx);
        assert_ne!(
            straight, halved,
            "w8a8 activation granularity control escaped"
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a GPU window"]
    fn w8a8_rejects_nonfinite_activations() -> Result<()> {
        testing::check_expert_quant_nonfinite("w8a8_rejects_nonfinite_activations", |ctx| {
            Ok(MoeSharedW8A8::new(ctx)?.act_quant)
        })
    }

    #[test]
    #[ignore = "requires coordinator-granted GPU window; FF_Q38_GPU_WINDOW=granted"]
    fn w8a8_shared_expert_matches_oracle() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let device = Device::new(0)?;
        let s = &device.stream;
        let ops = MoeSharedW8A8::new(&device.ctx)?;
        let oracle = Oracle::new(HIDDEN, INTERMEDIATE, LIMIT as f64);
        let bytes = scratch_bytes(HIDDEN as u32, INTERMEDIATE as u32) as usize;
        for index in 0..FIXTURES {
            let fx = fixture(index);
            let expected = oracle.forward(&fx);
            let xb = testing::upload_device(&device, fx.x.clone())?;
            let gb = testing::upload_device(&device, fx.gate_codes.clone())?;
            let gs = testing::upload_device(&device, fx.gate_scales.clone())?;
            let ub = testing::upload_device(&device, fx.up_codes.clone())?;
            let us = testing::upload_device(&device, fx.up_scales.clone())?;
            let db = testing::upload_device(&device, fx.down_codes.clone())?;
            let ds = testing::upload_device(&device, fx.down_scales.clone())?;
            let swapped =
                transposed_scales(&fx.gate_scales, INTERMEDIATE.div_ceil(32), HIDDEN / 32);
            let sb = testing::upload_device(&device, swapped)?;
            device.finish_upload()?;
            let out = testing::zeros::<bf16>(s, HIDDEN)?;
            let wrong_out = testing::zeros::<bf16>(s, HIDDEN)?;
            let scratch = testing::zeros::<u8>(s, bytes)?;
            let x = testing::view(&xb, s, [HIDDEN as u32], [1])?;
            let gate_codes = testing::view(
                &gb,
                s,
                [INTERMEDIATE as u32, HIDDEN as u32],
                [HIDDEN as u64, 1],
            )?;
            let gate_scales = testing::view(&gs, s, [72, 160], [160, 1])?;
            let up_codes = testing::view(
                &ub,
                s,
                [INTERMEDIATE as u32, HIDDEN as u32],
                [HIDDEN as u64, 1],
            )?;
            let up_scales = testing::view(&us, s, [72, 160], [160, 1])?;
            let down_codes = testing::view(
                &db,
                s,
                [HIDDEN as u32, INTERMEDIATE as u32],
                [INTERMEDIATE as u64, 1],
            )?;
            let down_scales = testing::view(&ds, s, [160, 72], [72, 1])?;
            let wrong_scales = testing::view(&sb, s, [72, 160], [160, 1])?;
            let mut out_view = testing::mut_view(&out, s, [HIDDEN as u32], [1])?;
            let mut wrong_view = testing::mut_view(&wrong_out, s, [HIDDEN as u32], [1])?;
            let scratch_view = testing::mut_view(&scratch, s, [bytes as u32], [1])?;
            let weights = W8A8SharedWeights {
                gate_codes,
                gate_scales,
                up_codes,
                up_scales,
                down_codes,
                down_scales,
            };
            let input = W8A8Inputs {
                x,
                routed: None,
                weights: &weights,
                swiglu_limit: LIMIT,
                projection_capture: None,
            };
            ops.run::<false>(s, input, &scratch_view.0, &mut out_view)?;
            let mut wrong_weights = weights;
            wrong_weights.gate_scales = wrong_scales;
            let wrong_input = W8A8Inputs {
                weights: &wrong_weights,
                ..input
            };
            ops.run::<false>(s, wrong_input, &scratch_view.0, &mut wrong_view)?;
            s.synchronize()?;
            let host = s.clone_dtoh(&out)?;
            let wrong_host = s.clone_dtoh(&wrong_out)?;
            for d in 0..HIDDEN {
                let got = host[d];
                let want = bf16::from_f32(expected[d] as f32);
                let (distance, _, _) = crate::verify::bf16_ulp_max(
                    &format!("w8a8.shared{index}.d{d}"),
                    &[got],
                    &[want],
                    None,
                )?;
                let abs = (f64::from(got.to_f32()) - expected[d]).abs();
                ensure!(
                    u32::from(distance) <= OUTPUT_ULP_TOL || abs <= OUTPUT_ABS_TOL,
                    "w8a8 shared expert {index} dim {d} bf16 ulp distance {distance} abs {abs}"
                );
            }
            let mut caught = 0usize;
            for d in 0..HIDDEN {
                let got = host[d];
                let wrong = wrong_host[d];
                let (distance, _, _) = crate::verify::bf16_ulp_max(
                    &format!("w8a8.shared{index}.ctrl.d{d}"),
                    &[got],
                    &[wrong],
                    None,
                )?;
                let abs = (f64::from(got.to_f32()) - f64::from(wrong.to_f32())).abs();
                if u32::from(distance) > OUTPUT_ULP_TOL && abs > OUTPUT_ABS_TOL {
                    caught += 1;
                }
            }
            ensure!(
                caught > 0,
                "w8a8 shared expert {index} planted transposed scale grid was not caught"
            );
        }
        Ok(())
    }

    fn routed_shared_outputs<const ACCURATE: bool>(d: &Device, rows: u32) -> Result<()> {
        use super::super::w4a8::{self, MoeExpertW4A8, W4A8Dispatch};
        use crate::backend::cuda::contracts::view;
        use crate::backend::gpu::DevicePtr;
        let s = &d.stream;
        let (h, i) = (HIDDEN as u32, INTERMEDIATE as u32);
        let n = HIDDEN * INTERMEDIATE;
        let values: Vec<_> = (0..rows)
            .flat_map(|r| std::iter::repeat_n(bf16::from_f32((r + 1) as f32 / 2.0), HIDDEN))
            .collect();
        let x = s.clone_htod(&values)?;
        let ids = s.alloc_zeros::<i32>(rows as usize)?;
        let route = s.clone_htod(&vec![1f32; rows as usize])?;
        let valid = s.clone_htod(&[1u32])?;
        let four = s.clone_htod(&vec![0x22u8; n / 2])?;
        let four_scales = s.clone_htod(&vec![117u8; n / 32])?;
        let slots = s.clone_htod(&[four.device_ptr(s).0, four_scales.device_ptr(s).0].repeat(3))?;
        let eight = s.clone_htod(&vec![0x38u8; n])?;
        let eight_scales = s.clone_htod(&vec![117u8; n / (32 * 32)])?;
        let weights = W8A8SharedWeights {
            gate_codes: testing::dense(&eight, s, i, h)?,
            gate_scales: testing::dense(&eight_scales, s, i / 32, h / 32)?,
            up_codes: testing::dense(&eight, s, i, h)?,
            up_scales: testing::dense(&eight_scales, s, i / 32, h / 32)?,
            down_codes: testing::dense(&eight, s, h, i)?,
            down_scales: testing::dense(&eight_scales, s, h / 32, i / 32)?,
        };
        let routed = MoeExpertW4A8::new(&d.ctx)?;
        let shared = MoeSharedW8A8::new(&d.ctx)?;
        let mut arms = Vec::new();
        for reuse in [false, true] {
            let route_len = u32::try_from(w4a8::scratch_bytes(h, i))?;
            let shared_len = u32::try_from(scratch_bytes(h, i))?;
            let route_bytes = (route_len as usize).max(6 * INTERMEDIATE);
            let route_storage = s.clone_htod(&vec![0xA5; route_bytes])?;
            let shared_storage = s.clone_htod(&vec![0x5A; shared_len as usize])?;
            let route_tmp = view(&route_storage, s, 0, [route_len], [1])?;
            let shared_tmp = view(&shared_storage, s, 0, [shared_len], [1])?;
            let contributions = s.alloc_zeros::<bf16>(rows as usize * HIDDEN)?;
            let delta = s.alloc_zeros::<bf16>(rows as usize * HIDDEN)?;
            let mut out = testing::mut_view(
                &contributions,
                s,
                [rows, 1, h],
                [u64::from(h), u64::from(h), 1],
            )?;
            let activation = routed.run_dispatch::<ACCURATE>(
                s,
                W4A8Dispatch {
                    x: testing::dense(&x, s, rows, h)?,
                    ids: testing::dense(&ids, s, rows, 1)?,
                    route_weights: testing::dense(&route, s, rows, 1)?,
                    slots: testing::dense(&slots, s, 1, 6)?,
                    slot_valid: view(&valid, s, 0, [1], [1])?,
                    intermediate: i,
                    swiglu_limit: LIMIT,
                    contributions: &mut out,
                    projection_capture: None,
                },
                &route_tmp,
            )?;
            assert_eq!(activation.is_some(), rows == 1);
            for row in 0..rows {
                let offset = row as usize * HIDDEN;
                let input = W8A8Inputs {
                    x: view(&x, s, offset, [h], [1])?,
                    routed: if reuse { activation.as_ref() } else { None },
                    weights: &weights,
                    swiglu_limit: LIMIT,
                    projection_capture: None,
                };
                let mut output = TensorMut(view(&delta, s, offset, [h], [1])?);
                if let Some(act) = activation.as_ref() {
                    assert!(
                        act.bind(&d.upload, &input.x, &shared_tmp, &output.0)
                            .is_err()
                    );
                    if ACCURATE && reuse {
                        // SAFETY: route_storage holds at least three BF16 projection rows.
                        let capture = unsafe {
                            Tensor::new(route_tmp.ptr, [3, i], [u64::from(i), 1], 6 * u64::from(i))?
                        };
                        let aliased = W8A8Inputs {
                            projection_capture: Some(capture),
                            ..input
                        };
                        assert!(
                            shared
                                .run::<ACCURATE>(s, aliased, &shared_tmp, &mut output)
                                .is_err()
                        );
                    }
                    let wrong = W8A8Inputs {
                        x: view(&contributions, s, 0, [h], [1])?,
                        routed: Some(act),
                        ..input
                    };
                    assert!(
                        shared
                            .run::<ACCURATE>(s, wrong, &shared_tmp, &mut output)
                            .is_err()
                    );
                }
                shared.run::<ACCURATE>(s, input, &shared_tmp, &mut output)?;
            }
            let a = s.clone_dtoh(&contributions)?;
            let b = s.clone_dtoh(&delta)?;
            let positive = |v: &bf16| v.is_finite() && v.to_f32() > 0.0;
            assert!(a.iter().chain(&b).all(positive));
            if rows > 1 {
                assert_ne!(b[0].to_bits(), b[HIDDEN].to_bits());
            }
            arms.push((a, b));
        }
        assert_eq!(arms[0], arms[1]);
        Ok(())
    }

    #[test]
    #[ignore = "requires admitted GPU"]
    fn single_row_shared_activation_gpu() -> Result<()> {
        let device = Device::new(0)?;
        routed_shared_outputs::<false>(&device, 1)?;
        routed_shared_outputs::<true>(&device, 1)
    }

    #[test]
    #[ignore = "requires admitted GPU"]
    fn batched_shared_activation_gpu() -> Result<()> {
        let device = Device::new(0)?;
        routed_shared_outputs::<false>(&device, 2)?;
        routed_shared_outputs::<true>(&device, 2)
    }
}
