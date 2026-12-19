//! Gated delta network with per-head or key-channel decay.
//!
//! Geometry is bound from [`GdnSpec`] before launch: 16/32, 16/48 or 64/64 key/value heads,
//! dk = dv = 128, conv width 4, history width 3, chunk 32, FP32 tiles. Kernels are in `kernels/gdn/`.
//!
//! `run` issues the whole mixer between the `qkv`/`a`/`b` projections and the ungated
//! `core_out` on one stream; Q/K normalization uses FP32 before expansion.
//!
//! `hist_update` runs after conv; one-row decode commits history in `gdn_conv_decode_commit`.
//!
//! Ordinary `run` selects the core by phase. `run_verify` keeps Prefill preparation and uses the
//! ordered h32 R1..16 and h48 R1..5 cores with resource-checked native bindings.
//! Plans bind before Ready.
//!
//! Rows are local: `qkv` and `core_out` are this call's `[M, ...]`; prefix rows are reachable only
//! through `history[]`. `GdnMeta.prefix` is validated, never used as an index.

/// Test-only record of which core each `run()` selected.
#[cfg(test)]
pub(crate) static PHASE_LOG: std::sync::Mutex<Vec<&'static str>> =
    std::sync::Mutex::new(Vec::new());

#[cfg(test)]
pub(crate) fn record_phase(which: &'static str) {
    PHASE_LOG.lock().unwrap().push(which);
}

#[cfg(test)]
pub(crate) fn take_phase_log() -> Vec<&'static str> {
    std::mem::take(&mut *PHASE_LOG.lock().unwrap())
}

use crate::backend::gpu::contracts::RowDomain;
use crate::backend::gpu::contracts::Scratch;
use crate::backend::gpu::contracts::SeqRef;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::common::GatedRmsInput;
#[cfg(feature = "cuda")]
use crate::backend::gpu::ops::common::GatedRmsMode;
use crate::backend::gpu::ops::common::GdnGateBindings;
use crate::backend::gpu::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use crate::format::checkpoint::manifest::glm5_next;
use crate::plan::gdn::CW_F32_A_SMEM;
use crate::plan::gdn::CW_F32_CHUNK;
use crate::plan::gdn::CW_F32_H_SMEM;
use crate::plan::gdn::CW_P2_CHUNK;
use crate::plan::gdn::CW_P2_VALUE_BLOCK;
use crate::plan::gdn::GdnPolicy;
use crate::plan::gdn::GdnWorkspace;
use crate::plan::gdn::P2Layout;
use crate::plan::gdn::Region;
use crate::plan::gdn::add;
use crate::plan::gdn::cw_p2;
use crate::plan::gdn::mul;
use crate::plan::op_contract::ExecutionPhase;
use crate::plan::op_contract::GdnGateMode;
use crate::plan::op_contract::GdnSpec;
use crate::plan::op_contract::WorkspaceReq;
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::mem::size_of;
use std::sync::Arc;

pub(crate) const DK: u32 = 128;
pub(crate) const DV: u32 = 128;
/// Conv thread block / channel tile, from `kernels/gdn/gdn_conv.cu`.
const CONV_CHAN: u32 = 256;
/// Rows per conv block.
const CONV_ROWS: u32 = 32;
/// Core thread block.
const CORE_THREADS: u32 = 512;
/// Prep thread block.
const PREP_THREADS: u32 = 128;
/// Dynamic shared memory the recurrent and chunked cores request; static shared memory is 0.
const RECURRENT_SMEM: u32 = 4096;
const CHUNKED_SMEM: u32 = 62_336;
/// Chunkwise-P2 thread block; both stages use one arena sized by `gdn_cw_p2_layout.h`.
const P2_THREADS: u32 = 256;

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub struct GdnBlockBindings {
    pub qkv: Tensor<bf16, 2>,
    pub a: Tensor<bf16, 2>,
    pub conv_weight: Tensor<bf16, 2>,
    /// A_log, dt_bias, both published BF16 [hv].
    pub decay: [Tensor<bf16, 1>; 2],
    pub valid: Tensor<i32, 1>,
    pub output: TensorMut<bf16, 3>,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub enum GdnBlockMode {
    Preview {
        state: Tensor<f32, 3>,
        history: Tensor<f32, 2>,
        right: Tensor<bf16, 2>,
        /// Logit scale, history bias, history log-count coefficient.
        softmax: [Tensor<bf16, 1>; 3],
    },
    Commit {
        state: TensorMut<f32, 3>,
        history: TensorMut<f32, 2>,
        b: Tensor<bf16, 2>,
    },
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub struct GdnBlockPlan {
    spec: GdnSpec,
    half_norm: Option<CudaFunction>,
    conv_fault: crate::backend::gpu::ops::common::Fp16Fault,
    norm_fault: crate::backend::gpu::ops::common::Fp16Fault,
    core_fault: crate::backend::gpu::ops::common::Fp16Fault,
    bindings: GdnBlockBindings,
    mode: GdnBlockMode,
    workspace: GdnWorkspace,
    scratch: Scratch,
    kernels: [CudaFunction; 3],
    configs: [LaunchConfig; 3],
    rows: i32,
}

fn block_tensor<T: Copy, const R: usize>(
    tensor: &Tensor<T, R>,
    shape: [u32; R],
) -> Result<(u64, u64)> {
    tensor.validate()?;
    let (stride, _) = crate::backend::gpu::contracts::dense_layout(shape)?;
    ensure!(
        tensor.shape == shape && tensor.stride == stride,
        "GDN block tensor layout mismatch"
    );
    Ok((tensor.ptr, tensor.span_bytes))
}

fn launch_half_gated_norm(
    kernel: &CudaFunction,
    stream: &Arc<CudaStream>,
    domain: RowDomain,
    input: &GatedRmsInput,
    output: &TensorMut<bf16, 3>,
    eps: f32,
) -> Result<()> {
    let [rows, heads, _] = input.x.shape;
    let shape = [rows, heads, DV];
    domain.validate(rows)?;
    block_tensor(&input.x, shape)?;
    block_tensor(&input.gate, shape)?;
    block_tensor(&input.weight, [DV])?;
    block_tensor(&output.0, shape)?;
    let mode = match input.mode {
        crate::backend::gpu::ops::common::GatedRmsMode::SiluBf16 => 0i32,
        crate::backend::gpu::ops::common::GatedRmsMode::SiluF32 => 1,
        crate::backend::gpu::ops::common::GatedRmsMode::SigmoidF32 => 2,
    };
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(&input.x.ptr)
            .arg(&input.weight.ptr)
            .arg(&input.gate.ptr)
            .arg(&output.0.ptr)
            .arg(&domain.meta.ptr)
            .arg(&domain.row_base)
            .arg(&mode)
            .arg(&eps)
            .launch(LaunchConfig {
                grid_dim: (heads, domain.row_capacity, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl GdnBlockPlan {
    pub fn prepare(
        ctx: &Arc<CudaContext>,
        spec: GdnSpec,
        bindings: GdnBlockBindings,
        mode: GdnBlockMode,
        scratch: Scratch,
    ) -> Result<Self> {
        spec.validate()?;
        ensure!(
            spec.gate_mode == GdnGateMode::PerHead,
            "GDN block requires per-head decay"
        );
        let rows = bindings.qkv.shape[0];
        ensure!((1..=32).contains(&rows), "GDN block rows must be 1..32");
        let channels = spec.conv_dim()?;
        let heads = spec.hv;
        let workspace = GdnWorkspace::new(&spec, rows, false)?;
        scratch.validate(workspace.bytes)?;
        let mut read = vec![
            block_tensor(&bindings.qkv, [rows, channels])?,
            block_tensor(&bindings.a, [rows, heads])?,
            block_tensor(&bindings.conv_weight, [channels, 4])?,
            block_tensor(&bindings.decay[0], [heads])?,
            block_tensor(&bindings.decay[1], [heads])?,
            block_tensor(&bindings.valid, [rows])?,
        ];
        let mut write = vec![
            block_tensor(&bindings.output.0, [rows, heads, 128])?,
            (scratch.ptr, scratch.bytes),
        ];
        let preview = match &mode {
            GdnBlockMode::Preview {
                state,
                history,
                right,
                softmax,
            } => {
                read.push(block_tensor(state, [heads, 128, 128])?);
                read.push(block_tensor(history, [channels, 3])?);
                read.push(block_tensor(right, [channels, 3])?);
                for scalar in softmax {
                    read.push(block_tensor(scalar, [heads])?);
                }
                true
            }
            GdnBlockMode::Commit { state, history, b } => {
                write.push(block_tensor(&state.0, [heads, 128, 128])?);
                write.push(block_tensor(&history.0, [channels, 3])?);
                read.push(block_tensor(b, [rows, heads])?);
                false
            }
        };
        for (i, &(ptr, bytes)) in write.iter().enumerate() {
            for &(other, extent) in read.iter().chain(&write[..i]) {
                ensure!(
                    crate::backend::gpu::contracts::spans_disjoint(ptr, bytes, other, extent)?,
                    "overlapping GDN block bindings"
                );
            }
        }
        let suffix = spec.kernel_suffix()?;
        let conv_module = cubin::module(ctx, &format!("gdn/gdn_conv{suffix}"))?;
        let conv_fault =
            crate::backend::gpu::ops::common::fp16_fault(ctx, &conv_module, "GDN block conv")?;
        let conv = conv_module.load_function(if preview {
            "gdn_conv_right_preview"
        } else {
            "gdn_conv_bf16_products_commit"
        })?;
        let prep_module = cubin::module(ctx, &format!("gdn/gdn_prep{suffix}"))?;
        let norm_fault = crate::backend::gpu::ops::common::fp16_fault(
            ctx,
            &prep_module,
            "GDN block gated norm",
        )?;
        let prep = prep_module.load_function("gdn_block_l2_gates")?;
        #[cfg(feature = "cuda")]
        let half_norm = (cubin::capability(ctx)? < 80)
            .then(|| prep_module.load_function("gdn_half_gated_norm"))
            .transpose()?;
        #[cfg(feature = "rocm")]
        let half_norm = None;
        let core_module = cubin::module(ctx, &format!("gdn/gdn_recurrent{suffix}"))?;
        let core_fault =
            crate::backend::gpu::ops::common::fp16_fault(ctx, &core_module, "GDN block core")?;
        let core = core_module.load_function(if preview {
            "gdn_block_softmax_history_preview"
        } else {
            "gdn_recurrent_masked_commit"
        })?;
        let configs = [
            LaunchConfig {
                grid_dim: (channels / 256, if preview { rows } else { 1 }, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            },
            LaunchConfig {
                grid_dim: (1, spec.hk, rows),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            },
            LaunchConfig {
                grid_dim: (if preview { rows.div_ceil(4) } else { 2 }, heads, 1),
                block_dim: (if preview { 128 } else { 512 }, 1, 1),
                shared_mem_bytes: if preview { 0 } else { RECURRENT_SMEM },
            },
        ];
        let kernels = [conv, prep, core];
        for (kernel, config) in kernels.iter().zip(&configs) {
            ensure!(
                kernel.occupancy_max_active_blocks_per_multiprocessor(
                    config.block_dim.0,
                    config.shared_mem_bytes as usize,
                    None
                )? > 0,
                "GDN block kernel has zero occupancy"
            );
        }
        Ok(Self {
            spec,
            half_norm,
            conv_fault,
            norm_fault,
            core_fault,
            bindings,
            mode,
            workspace,
            scratch,
            kernels,
            configs,
            rows: rows as i32,
        })
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(in crate::backend::gpu) fn rms_gated(
        &self,
        norm: &crate::backend::gpu::ops::common::NormOps,
        stream: &Arc<CudaStream>,
        domain: RowDomain,
        input: GatedRmsInput,
        y: &mut TensorMut<bf16, 3>,
        eps: f32,
    ) -> Result<()> {
        if let Some(kernel) = &self.half_norm {
            ensure!(
                input.x.ptr == self.bindings.output.0.ptr
                    && input.x.shape == self.bindings.output.0.shape,
                "GDN gated norm must read the prepared block output"
            );
            return crate::backend::gpu::ops::common::run_fp16_fault(
                &self.norm_fault,
                stream,
                || launch_half_gated_norm(kernel, stream, domain, &input, y, eps),
            );
        }
        norm.rms_gated(stream, domain, input, y, eps)
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn causal_rows(&self, ctx: &Arc<CudaContext>, rows: u32) -> Result<Self> {
        ensure!(
            rows > 0 && rows <= self.bindings.qkv.shape[0],
            "GDN causal row extent"
        );
        let GdnBlockMode::Commit { state, history, b } = &self.mode else {
            anyhow::bail!("GDN row binding requires a causal plan");
        };
        let mut qkv = self.bindings.qkv;
        let mut a = self.bindings.a;
        let mut valid = self.bindings.valid;
        let mut output = self.bindings.output.0;
        let mut b = *b;
        qkv.shape[0] = rows;
        a.shape[0] = rows;
        valid.shape[0] = rows;
        output.shape[0] = rows;
        b.shape[0] = rows;
        Self::prepare(
            ctx,
            self.spec,
            GdnBlockBindings {
                qkv,
                a,
                valid,
                conv_weight: self.bindings.conv_weight,
                decay: self.bindings.decay,
                output: TensorMut(output),
            },
            GdnBlockMode::Commit {
                state: TensorMut(state.0),
                history: TensorMut(history.0),
                b,
            },
            Scratch {
                ptr: self.scratch.ptr,
                bytes: self.scratch.bytes,
            },
        )
    }

    pub fn run(&self, stream: &Arc<CudaStream>) -> Result<()> {
        let b = &self.bindings;
        let base = self.scratch.ptr;
        let conv = base + self.workspace.conv_out.offset;
        let q = base + self.workspace.q_fp32.offset;
        let k = base + self.workspace.k_fp32.offset;
        let v = base + self.workspace.v_fp32.offset;
        let g = base + self.workspace.g.offset;
        let beta = base + self.workspace.beta_fp32.offset;
        let (preview, b_ptr) = match &self.mode {
            GdnBlockMode::Preview { .. } => (1i32, 0u64),
            GdnBlockMode::Commit { b, .. } => (0, b.ptr),
        };
        let batch = crate::backend::gpu::ops::common::begin_fp16_batch(
            crate::backend::gpu::ops::common::fp16_fault_enabled(&self.conv_fault),
            stream,
        )?;
        crate::backend::gpu::ops::common::run_fp16_fault(&self.conv_fault, stream, || unsafe {
            let mut launch = stream.launch_builder(&self.kernels[0]);
            launch.arg(&b.qkv.ptr).arg(&b.conv_weight.ptr);
            match &self.mode {
                GdnBlockMode::Preview { history, right, .. } => {
                    launch.arg(&right.ptr).arg(&history.ptr);
                }
                GdnBlockMode::Commit { history, .. } => {
                    launch.arg(&history.0.ptr);
                }
            }
            launch
                .arg(&b.valid.ptr)
                .arg(&conv)
                .arg(&self.rows)
                .launch(self.configs[0])?;
            Ok(())
        })?;
        // gdn_block_l2_gates writes FP32 only; gdn_prep's ff_fp16_store_fault belongs to half_norm.
        unsafe {
            stream
                .launch_builder(&self.kernels[1])
                .arg(&conv)
                .arg(&b.a.ptr)
                .arg(&b_ptr)
                .arg(&b.decay[0].ptr)
                .arg(&b.decay[1].ptr)
                .arg(&q)
                .arg(&k)
                .arg(&v)
                .arg(&g)
                .arg(&beta)
                .arg(&self.rows)
                .arg(&preview)
                .launch(self.configs[1])?;
        }
        crate::backend::gpu::ops::common::run_fp16_fault(&self.core_fault, stream, || unsafe {
            let mut launch = stream.launch_builder(&self.kernels[2]);
            launch.arg(&q).arg(&k).arg(&v);
            match &self.mode {
                GdnBlockMode::Preview { state, softmax, .. } => {
                    launch
                        .arg(&g)
                        .arg(&state.ptr)
                        .arg(&softmax[0].ptr)
                        .arg(&softmax[1].ptr)
                        .arg(&softmax[2].ptr)
                        .arg(&b.valid.ptr)
                        .arg(&b.output.0.ptr)
                        .arg(&self.rows);
                }
                GdnBlockMode::Commit { state, .. } => {
                    launch
                        .arg(&beta)
                        .arg(&g)
                        .arg(&state.0.ptr)
                        .arg(&b.output.0.ptr)
                        .arg(&b.valid.ptr)
                        .arg(&self.rows);
                }
            }
            launch.launch(self.configs[2])?;
            Ok(())
        })?;
        batch.finish()?;
        Ok(())
    }
}

/// The ABI §6 views; `prepare` validates every stride and span against the registered layout.
/// `conv_dim` comes from [`GdnSpec::conv_dim`], not from these bindings.
#[derive(Clone, Copy, Debug)]
pub(crate) enum GdnGateInput {
    PerHead(Tensor<bf16, 2>),
    PerChannel(Tensor<bf16, 3>),
}

impl GdnGateInput {
    fn prefix_rows(&self, rows: u32) -> Result<Self> {
        match self {
            Self::PerHead(value) => Ok(Self::PerHead(value.prefix_rows(rows)?)),
            Self::PerChannel(value) => Ok(Self::PerChannel(value.prefix_rows(rows)?)),
        }
    }
}

#[derive(Debug)]
pub(crate) enum GdnGateOutput {
    PerHead(TensorMut<f32, 2>),
    PerChannel(TensorMut<f32, 3>),
}

impl GdnGateOutput {
    fn ptr(&self) -> u64 {
        match self {
            Self::PerHead(value) => value.0.ptr,
            Self::PerChannel(value) => value.0.ptr,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum GdnDecayWeights {
    Bf16 {
        a_log: Tensor<bf16, 1>,
        dt_bias: Tensor<bf16, 1>,
    },
    F32 {
        a_log: Tensor<f32, 1>,
        dt_bias: Tensor<f32, 1>,
    },
}

impl GdnDecayWeights {
    pub fn bind(
        catalog: &crate::backend::gpu::weights::WeightCatalog,
        stream: &Arc<CudaStream>,
        prefix: &str,
        spec: GdnSpec,
    ) -> Result<Self> {
        use crate::backend::gpu::DevicePtr;
        use safetensors::Dtype;
        spec.validate()?;
        let name_a = format!("{prefix}{}", glm5_next::GLM_ATTN_A_LOG);
        let name_dt = format!("{prefix}{}", glm5_next::GLM_ATTN_DT_BIAS);
        match spec.gate_mode {
            GdnGateMode::PerHead => Ok(Self::Bf16 {
                a_log: crate::backend::gpu::contracts::view(
                    catalog.bf16(&name_a)?,
                    stream,
                    0,
                    [spec.hv],
                    [1],
                )?,
                dt_bias: crate::backend::gpu::contracts::view(
                    catalog.bf16(&name_dt)?,
                    stream,
                    0,
                    [spec.hv],
                    [1],
                )?,
            }),
            GdnGateMode::PerChannel { .. } => {
                let bind = |name: &str, count: u32| -> Result<Tensor<f32, 1>> {
                    let entry = catalog
                        .manifest
                        .entries
                        .get(name)
                        .with_context(|| format!("missing decay manifest entry {name}"))?;
                    ensure!(
                        entry.dtype == Dtype::F32 && entry.shape == [count as usize],
                        "native decay dtype/shape mismatch: {name}"
                    );
                    let Some(crate::backend::gpu::weights::StoredTensor::Bytes(bytes)) =
                        catalog.tensors.get(name)
                    else {
                        anyhow::bail!("missing native F32 decay tensor {name}");
                    };
                    ensure!(
                        bytes.len() == count as usize * size_of::<f32>(),
                        "native decay byte extent mismatch: {name}"
                    );
                    let (ptr, _read) = bytes.device_ptr(stream);
                    unsafe { Tensor::new(ptr, [count], [1], bytes.len() as u64) }
                };
                Ok(Self::F32 {
                    a_log: bind(&name_a, spec.hv)?,
                    dt_bias: bind(&name_dt, spec.hv * spec.dk)?,
                })
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum GdnConvWeights {
    Fused(Tensor<bf16, 2>),
    Separate([Tensor<bf16, 2>; 3]),
}

impl GdnConvWeights {
    pub fn bind(
        catalog: &crate::backend::gpu::weights::WeightCatalog,
        stream: &Arc<CudaStream>,
        prefix: &str,
        spec: GdnSpec,
    ) -> Result<Self> {
        let bind = |role: &str, channels| {
            crate::backend::gpu::contracts::view(
                catalog.bf16(&format!("{prefix}{role}.weight"))?,
                stream,
                0,
                [channels, 4],
                [4, 1],
            )
        };
        match spec.gate_mode {
            GdnGateMode::PerHead => Ok(Self::Fused(bind("conv1d", spec.conv_dim()?)?)),
            GdnGateMode::PerChannel { .. } => Ok(Self::Separate([
                bind(glm5_next::GLM_ATTN_Q_CONV, spec.hk * DK)?,
                bind(glm5_next::GLM_ATTN_K_CONV, spec.hk * DK)?,
                bind(glm5_next::GLM_ATTN_V_CONV, spec.hv * DV)?,
            ])),
        }
    }
}

#[derive(Debug)]
pub(crate) struct GdnBindings {
    /// Pre-conv projection `[M, conv_dim]`: Q at offset 0 width `HK*DK`, K next
    /// width `HK*DK`, V next width `HV*DV`.
    pub qkv: Tensor<bf16, 2>,
    /// Gate inputs `[M, hv]` or `[M, hv, 128]`.
    pub a: GdnGateInput,
    pub b: Tensor<bf16, 2>,
    /// Depthwise conv weights `[conv_dim, 4]`, a zero-copy reshape of the
    /// manifest's `[conv_dim, 1, 4]`.
    pub conv_weight: GdnConvWeights,
    /// A_log is `[hv]`; dt_bias is `[hv]` for per-head gates and `[hv*128]` for per-channel gates.
    pub decay: GdnDecayWeights,
    /// Ungated core output `[M, hv, 128]`. The caller applies `rms_gated`.
    pub core_out: TensorMut<bf16, 3>,
    /// Recurrent state `[hv, 128, 128]`, axes (value_head, key_dim, value_dim).
    /// Persistent across calls; owned by the Engine's StateStore.
    pub s: TensorMut<f32, 3>,
    /// Conv history `[conv_dim, 3]`, oldest -> newest, an EXACT widening of the
    /// raw pre-conv BF16 input (NOT of the conv or SiLU result). Persistent.
    pub history: TensorMut<f32, 2>,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct GdnGateProjection {
    pub x: Tensor<bf16, 2>,
    pub weight_a: Tensor<bf16, 2>,
    pub weight_b: Tensor<bf16, 2>,
}

#[derive(Default)]
pub(crate) struct GdnStepFusions<'a> {
    pub gated: Option<&'a GatedRmsInput>,
    pub gate_projection: Option<GdnGateProjection>,
}

struct Kernels {
    half_norm: Option<CudaFunction>,
    step: Option<CudaFunction>,
    step_fault: crate::backend::gpu::ops::common::Fp16Fault,
    gate: CudaFunction,
    gate_fault: crate::backend::gpu::ops::common::Fp16Fault,
    #[cfg(feature = "cuda")]
    gate_project: Option<CudaFunction>,
    conv: CudaFunction,
    conv_decode: CudaFunction,
    conv_fault: crate::backend::gpu::ops::common::Fp16Fault,
    conv_l2: Option<[CudaFunction; 2]>,
    hist_update: CudaFunction,
    prep: CudaFunction,
    prep_fault: crate::backend::gpu::ops::common::Fp16Fault,
    beta_widen: CudaFunction,
    chunked: CudaFunction,
    chunked_fault: crate::backend::gpu::ops::common::Fp16Fault,
    recurrent: CudaFunction,
    recurrent_fault: crate::backend::gpu::ops::common::Fp16Fault,
    #[cfg(feature = "cuda")]
    recurrent_norm: Option<CudaFunction>,
    rstep: Option<CudaFunction>,
    rstep_fault: crate::backend::gpu::ops::common::Fp16Fault,
    hist_snapshot: CudaFunction,
    core_snapshot: CudaFunction,
    core_snapshot_fault: crate::backend::gpu::ops::common::Fp16Fault,
    /// Bound only when the plan was prepared for the chunkwise-P2 split.
    p2: Option<ChunkwiseP2>,
}

fn fused_step_geometry(spec: &GdnSpec) -> bool {
    matches!(spec.gate_mode, GdnGateMode::PerHead)
        && (spec.hk, spec.dk, spec.dv, spec.hv) == (16, 128, 128, 32)
}

/// The two chunkwise-P2 stages, launched A then H on one stream with nothing between:
/// A fills the workspace slot, H walks the chunks in order.
struct ChunkwiseP2 {
    a: CudaFunction,
    h: CudaFunction,
    fault: crate::backend::gpu::ops::common::Fp16Fault,
}

fn bind_conv(
    kernels: &Kernels,
    spec: &GdnSpec,
    rows: u32,
    sms: u32,
    compact: bool,
) -> Result<(CudaFunction, u32)> {
    let qk_blocks = 2 * spec.hk * spec.dk / CONV_CHAN;
    let narrow = compact
        && qk_blocks * rows.div_ceil(CONV_ROWS) < sms
        && rows.div_ceil(8) > rows.div_ceil(CONV_ROWS);
    let function = if compact {
        &kernels
            .conv_l2
            .as_ref()
            .context("compact GDN convolution not bound")?[usize::from(narrow)]
    } else {
        &kernels.conv
    };
    Ok((function.clone(), if narrow { 8 } else { CONV_ROWS }))
}

/// Stage A uses (chunk, head) CTAs; stage H uses 32-wide value strips in both gate modes.
const F32_A_THREADS: u32 = 256;
const F32_H_THREADS: u32 = 128;

fn cw_stage_grids(rows: u32, hv: u32, cw_f32: bool) -> (LaunchConfig, LaunchConfig) {
    if cw_f32 {
        let per_chunk = LaunchConfig {
            grid_dim: (hv, rows.div_ceil(CW_F32_CHUNK), 1),
            block_dim: (F32_A_THREADS, 1, 1),
            shared_mem_bytes: CW_F32_A_SMEM as u32,
        };
        let per_value_block = LaunchConfig {
            grid_dim: (DV / CW_P2_VALUE_BLOCK, hv, 1),
            block_dim: (F32_H_THREADS, 1, 1),
            shared_mem_bytes: CW_F32_H_SMEM as u32,
        };
        (per_chunk, per_value_block)
    } else {
        let per_chunk = LaunchConfig {
            grid_dim: (rows.div_ceil(CW_P2_CHUNK), hv, 1),
            block_dim: (P2_THREADS, 1, 1),
            shared_mem_bytes: cw_p2::SMEM_BYTES as u32,
        };
        let per_value_block = LaunchConfig {
            grid_dim: (DV / CW_P2_VALUE_BLOCK, hv, 1),
            block_dim: (P2_THREADS, 1, 1),
            shared_mem_bytes: cw_p2::SMEM_BYTES as u32,
        };
        (per_chunk, per_value_block)
    }
}

#[cfg(test)]
fn cw_p2_grids(rows: u32, hv: u32) -> (LaunchConfig, LaunchConfig) {
    cw_stage_grids(rows, hv, false)
}

fn cw_stage_groups(
    ws: &GdnWorkspace,
    rows: u32,
    hv: u32,
    cw_f32: bool,
) -> Result<Vec<(i32, i32, LaunchConfig)>> {
    let mut groups = Vec::new();
    if ws.p2_group_rows == 0 {
        return Ok(groups);
    }
    for base in (0..rows).step_by(ws.p2_group_rows as usize) {
        let count = ws.p2_group_rows.min(rows - base);
        groups.push((
            base as i32,
            count as i32,
            cw_stage_grids(count, hv, cw_f32).0,
        ));
    }
    Ok(groups)
}

#[cfg(all(test, feature = "cuda"))]
fn cw_p2_groups(ws: &GdnWorkspace, rows: u32, hv: u32) -> Result<Vec<(i32, i32, LaunchConfig)>> {
    cw_stage_groups(ws, rows, hv, false)
}

/// CUDA caps gridDim.y and gridDim.z at 65535; prep puts rows on gridDim.z and beta on gridDim.y.
pub(crate) const CUDA_GRID_YZ_MAX: u32 = 65_535;

/// Prep grids for `rows`; `prepare` and `for_rows` both derive them here.
fn prep_grids(
    prep_cfg: LaunchConfig,
    beta_cfg: LaunchConfig,
    conv_cfg: LaunchConfig,
    rows: u32,
    conv_rows: u32,
) -> Result<(LaunchConfig, LaunchConfig, LaunchConfig)> {
    ensure!(
        rows <= CUDA_GRID_YZ_MAX,
        "GDN prep rows {rows} exceed the CUDA gridDim.y/z limit {CUDA_GRID_YZ_MAX}"
    );
    let mut prep_cfg = prep_cfg;
    prep_cfg.grid_dim.2 = rows;
    let mut beta_cfg = beta_cfg;
    beta_cfg.grid_dim.1 = rows;
    let mut conv_cfg = conv_cfg;
    conv_cfg.grid_dim.1 = rows.div_ceil(conv_rows);
    Ok((prep_cfg, beta_cfg, conv_cfg))
}

fn fused_gate_projection_geometry(spec: &GdnSpec) -> bool {
    matches!(spec.gate_mode, GdnGateMode::PerHead)
        && (spec.hk, spec.dk, spec.dv, spec.hv) == (16, 128, 128, 48)
}

#[cfg(feature = "cuda")]
struct GdnDecodeNormState {
    counters: crate::backend::gpu::CudaSlice<u32>,
}

pub(crate) struct GdnPlan {
    spec: GdnSpec,
    snapshots: Option<(Tensor<f32, 4>, Tensor<f32, 3>)>,
    kernels: Arc<Kernels>,
    conv: CudaFunction,
    sms: u32,
    bindings: GdnBindings,
    ws: GdnWorkspace,
    /// The single derivation of `conv_dim`, asserted against the kernel constant.
    conv_dim: u32,
    /// `GdnSpec::l2_eps`, used by FP32 Q/K normalization.
    l2_eps: f32,
    max_rows: u32,
    prep_cfg: LaunchConfig,
    beta_cfg: LaunchConfig,
    conv_cfg: LaunchConfig,
    hist_cfg: LaunchConfig,
    chunked_cfg: LaunchConfig,
    recurrent_cfg: LaunchConfig,
    /// Whether this plan carries the BF16 chunkwise-P2 split.
    cw_p2: bool,
    /// Whether this plan carries the HIP FP32 2-stage chunkwise split.
    cw_f32: bool,
    /// Prebound row base, group extent and stage-A grid, in chunk order.
    p2_groups: Vec<(i32, i32, LaunchConfig)>,
    p2_h_cfg: LaunchConfig,
    #[cfg(feature = "cuda")]
    decode_norm: Option<GdnDecodeNormState>,
}

/// Q/K are expanded FP32; V is the BF16 conv_out column window at v_row_stride.
#[derive(Copy, Clone)]
pub(crate) struct P2Sources {
    pub q: u64,
    pub k: u64,
    pub v: u64,
    pub v_row_stride: u32,
}

impl GdnPlan {
    /// Setup-only prefix view; reuses loaded modules and physical addresses.
    pub(crate) fn for_rows(
        &self,
        rows: u32,
        snapshots: Option<(Tensor<f32, 4>, Tensor<f32, 3>)>,
    ) -> Result<Self> {
        self.bind_rows(rows, None, snapshots, snapshots.is_none())
    }

    pub(crate) fn for_verify(
        &self,
        rows: u32,
        inputs: Option<(Tensor<bf16, 2>, GdnGateInput, Tensor<bf16, 2>)>,
    ) -> Result<Self> {
        self.bind_rows(rows, inputs, None, false)
    }

    fn bind_rows(
        &self,
        rows: u32,
        inputs: Option<(Tensor<bf16, 2>, GdnGateInput, Tensor<bf16, 2>)>,
        snapshots: Option<(Tensor<f32, 4>, Tensor<f32, 3>)>,
        allow_cw_p2: bool,
    ) -> Result<Self> {
        ensure!(
            rows > 0 && rows <= self.max_rows,
            "GDN rows outside binding"
        );
        if !allow_cw_p2 {
            let limit = self.spec.snapshot_limit()?;
            ensure!(
                (1..=limit).contains(&rows),
                "GDN hv={} snapshot rows={rows} exceeds bound={limit}",
                self.spec.hv
            );
        }
        if let Some((state, history)) = snapshots {
            let limit = self.spec.snapshot_limit()?;
            state.validate()?;
            let slots = state.shape[0];
            ensure!(
                slots < limit
                    && slots >= rows - 1
                    && state.shape == [slots, self.spec.hv, DK, DV]
                    && state.stride
                        == [
                            u64::from(self.spec.hv * DK * DV),
                            u64::from(DK * DV),
                            u64::from(DV),
                            1
                        ],
                "invalid state snapshot layout"
            );
            history.validate()?;
            ensure!(
                history.shape == [slots, self.conv_dim, 3]
                    && history.stride == [u64::from(self.conv_dim * 3), 3, 1],
                "invalid history snapshot layout"
            );
        }
        let b = &self.bindings;
        let (qkv, a, b_in) = match inputs {
            Some((qkv, a, b_in)) => (
                qkv.prefix_rows(rows)?,
                a.prefix_rows(rows)?,
                b_in.prefix_rows(rows)?,
            ),
            None => (
                b.qkv.prefix_rows(rows)?,
                b.a.prefix_rows(rows)?,
                b.b.prefix_rows(rows)?,
            ),
        };
        let bindings = GdnBindings {
            qkv,
            a,
            b: b_in,
            conv_weight: b.conv_weight,
            decay: b.decay,
            core_out: TensorMut(b.core_out.read().prefix_rows(rows)?),
            s: TensorMut(b.s.read()),
            history: TensorMut(b.history.read()),
        };
        check_bindings(&bindings, rows, self.conv_dim, self.spec.hv)?;
        let cw_p2 = allow_cw_p2 && self.cw_p2 && rows > crate::plan::gdn::MIN_VERIFY_ROWS;
        let cw_f32 = allow_cw_p2
            && !cw_p2
            && self.cw_f32
            && matches!(self.spec.gate_mode, GdnGateMode::PerHead)
            && rows > crate::plan::gdn::MIN_VERIFY_ROWS;
        let layout = match (cw_p2, cw_f32) {
            (true, _) => P2Layout::Bf16,
            (false, true) => P2Layout::F32,
            (false, false) => P2Layout::None,
        };
        let ws = GdnWorkspace::new_with_layout(&self.spec, rows, layout)?;
        let (conv, conv_rows) = bind_conv(
            &self.kernels,
            &self.spec,
            rows,
            self.sms,
            ws.q_bf16.bytes > 0,
        )?;
        let (prep_cfg, beta_cfg, conv_cfg) =
            prep_grids(self.prep_cfg, self.beta_cfg, self.conv_cfg, rows, conv_rows)?;
        Ok(Self {
            spec: self.spec,
            snapshots,
            kernels: self.kernels.clone(),
            conv,
            sms: self.sms,
            bindings,
            ws,
            conv_dim: self.conv_dim,
            l2_eps: self.l2_eps,
            max_rows: rows,
            prep_cfg,
            beta_cfg,
            conv_cfg,
            hist_cfg: self.hist_cfg,
            chunked_cfg: self.chunked_cfg,
            recurrent_cfg: self.recurrent_cfg,
            p2_groups: cw_stage_groups(&ws, rows, self.spec.hv, cw_f32)?,
            p2_h_cfg: cw_stage_grids(rows, self.spec.hv, cw_f32).1,
            cw_p2,
            cw_f32,
            #[cfg(feature = "cuda")]
            decode_norm: None,
        })
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn enable_decode_fusions(&mut self, stream: &Arc<CudaStream>) -> Result<()> {
        ensure!(
            self.max_rows == 1,
            "GDN decode fusion state requires a one-row plan"
        );
        self.decode_norm = if fused_gate_projection_geometry(&self.spec)
            && self.kernels.gate_project.is_some()
            && self.kernels.recurrent_norm.is_some()
            && self.kernels.half_norm.is_none()
        {
            let counters = stream.alloc_zeros::<u32>(self.spec.hv as usize * 4)?;
            Some(GdnDecodeNormState { counters })
        } else {
            None
        };
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn decode_gate_projection_ready(
        &self,
        phase: ExecutionPhase,
        x: Tensor<bf16, 2>,
        weight_a: Tensor<bf16, 2>,
        weight_b: Tensor<bf16, 2>,
    ) -> bool {
        phase == ExecutionPhase::Decode
            && self.max_rows == 1
            && self.kernels.gate_project.is_some()
            && self.kernels.half_norm.is_none()
            && fused_gate_projection_geometry(&self.spec)
            && matches!(&self.bindings.decay, GdnDecayWeights::Bf16 { .. })
            && x.shape == [1, 5120]
            && x.stride == [5120, 1]
            && weight_a.shape == [48, 5120]
            && weight_a.stride == [5120, 1]
            && weight_b.shape == [48, 5120]
            && weight_b.stride == [5120, 1]
            && ((x.ptr | weight_a.ptr | weight_b.ptr) & 3) == 0
    }

    #[cfg(feature = "cuda")]
    fn decode_norm_fused_ready(
        &self,
        phase: ExecutionPhase,
        verify: bool,
        gated: Option<&GatedRmsInput>,
    ) -> bool {
        if verify
            || phase != ExecutionPhase::Decode
            || self.max_rows != 1
            || self.snapshots.is_some()
            || self.kernels.half_norm.is_some()
            || self.kernels.recurrent_norm.is_none()
            || self.decode_norm.is_none()
            || !fused_gate_projection_geometry(&self.spec)
        {
            return false;
        }
        let Some(input) = gated else {
            return false;
        };
        input.mode == GatedRmsMode::SiluBf16
            && input.x.ptr == self.bindings.core_out.0.ptr
            && input.x.shape == self.bindings.core_out.0.shape
            && input.x.stride == self.bindings.core_out.0.stride
            && input.gate.shape == input.x.shape
            && input.gate.stride == input.x.stride
            && input.weight.shape == [DV]
            && input.weight.stride == [1]
            && ((input.x.ptr | input.gate.ptr | input.weight.ptr) & 7) == 0
    }

    #[cfg(not(feature = "cuda"))]
    fn decode_norm_fused_ready(
        &self,
        _phase: ExecutionPhase,
        _verify: bool,
        _gated: Option<&GatedRmsInput>,
    ) -> bool {
        false
    }

    /// Chunkwise-P2 prefill core: stage A then stage H on the caller's stream with no
    /// synchronisation between them; row counts resolve on the device.
    pub(crate) fn gdn_cw_p2_step(
        &self,
        stream: &Arc<CudaStream>,
        meta: SeqRef,
        scratch: Scratch,
        src: P2Sources,
    ) -> Result<()> {
        meta.validate()?;
        scratch.validate(self.ws.bytes)?;
        ensure!(
            (self.cw_p2 || self.cw_f32) && !self.p2_groups.is_empty(),
            "chunkwise P2 slot groups were not bound"
        );
        let p2 = self
            .kernels
            .p2
            .as_ref()
            .context("chunkwise P2 stages were not bound by prepare")?;
        let rows = self.max_rows;
        let ws = scratch.ptr;
        let (q, k, v) = (src.q, src.k, src.v);
        let beta = ws_f32(self.ws.beta_fp32, ws, rows, self.spec.hv)?.0.ptr;
        let g = match self.spec.gate_mode {
            crate::plan::op_contract::GdnGateMode::PerHead => {
                ws_f32(self.ws.g, ws, rows, self.spec.hv)?.0.ptr
            }
            crate::plan::op_contract::GdnGateMode::PerChannel { .. } => {
                ws_f32_3(self.ws.g, ws, rows, self.spec.hv, DV)?.0.ptr
            }
        };
        let slot = add(ws, self.ws.p2.offset)?;
        let compact = self.ws.q_bf16.bytes > 0;
        let a_query = if compact {
            ws + self.ws.q_bf16.offset
        } else {
            q
        };
        let a_key = ws + self.ws.k_bf16.offset;
        crate::backend::gpu::ops::common::run_fp16_fault(&p2.fault, stream, || {
            for &(row_base, group_rows, a_cfg) in &self.p2_groups {
                let stage = crate::plan::gdn::P2StageArgs {
                    q,
                    k,
                    v,
                    beta,
                    g,
                    ws: slot,
                    meta: meta.ptr,
                    max_rows: rows as i32,
                    row_base,
                    group_rows,
                    v_row_stride: src.v_row_stride,
                };
                unsafe {
                    let mut a = stream.launch_builder(&p2.a);
                    a.arg(&a_query)
                        .arg(&stage.k)
                        .arg(&stage.v)
                        .arg(&stage.beta)
                        .arg(&stage.g)
                        .arg(&stage.ws)
                        .arg(&stage.meta)
                        .arg(&stage.max_rows)
                        .arg(&stage.row_base)
                        .arg(&stage.group_rows)
                        .arg(&stage.v_row_stride);
                    if compact {
                        a.arg(&a_key);
                    }
                    a.launch(a_cfg)?;
                    stream
                        .launch_builder(&p2.h)
                        .arg(&stage.q)
                        .arg(&stage.k)
                        .arg(&stage.v)
                        .arg(&stage.beta)
                        .arg(&stage.g)
                        .arg(&self.bindings.s.0.ptr)
                        .arg(&self.bindings.core_out.0.ptr)
                        .arg(&slot)
                        .arg(&stage.meta)
                        .arg(&stage.max_rows)
                        .arg(&stage.row_base)
                        .arg(&stage.group_rows)
                        .launch(self.p2_h_cfg)?;
                }
            }
            Ok(())
        })
    }
}

pub(crate) struct GdnOps;

impl GdnOps {
    /// CPU-only checked sizing; the only source of the Engine's GDN byte accounting.
    pub(crate) fn workspace(
        spec: &GdnSpec,
        max_rows: u32,
        policy: GdnPolicy,
    ) -> Result<WorkspaceReq> {
        policy.workspace(spec, max_rows)
    }

    /// Setup binder: loads its own kernels, validates the registered layout, opts
    /// in the chunked dynamic shared memory, and binds stable addresses.
    pub(crate) fn prepare_policy(
        ctx: &Arc<CudaContext>,
        spec: &GdnSpec,
        max_rows: u32,
        bindings: GdnBindings,
        policy: GdnPolicy,
    ) -> Result<GdnPlan> {
        #[cfg(feature = "cuda")]
        let half = cubin::capability(ctx)? < 80;
        #[cfg(feature = "rocm")]
        let half = false;
        Self::prepare_policy_modules(ctx, spec, max_rows, bindings, policy, half, |name| {
            cubin::module(ctx, name)
        })
    }

    #[cfg(test)]
    pub(crate) fn prepare(
        ctx: &Arc<CudaContext>,
        spec: &GdnSpec,
        max_rows: u32,
        bindings: GdnBindings,
        cw_p2: bool,
    ) -> Result<GdnPlan> {
        Self::prepare_policy(
            ctx,
            spec,
            max_rows,
            bindings,
            if cw_p2 {
                GdnPolicy::P2
            } else {
                GdnPolicy::NONE
            },
        )
    }

    #[cfg(all(test, feature = "cuda"))]
    fn prepare_modules(
        ctx: &Arc<CudaContext>,
        spec: &GdnSpec,
        max_rows: u32,
        bindings: GdnBindings,
        cw_p2: bool,
        half: bool,
        load: impl Fn(&str) -> Result<Arc<crate::backend::gpu::CudaModule>>,
    ) -> Result<GdnPlan> {
        Self::prepare_policy_modules(
            ctx,
            spec,
            max_rows,
            bindings,
            if cw_p2 {
                GdnPolicy::P2
            } else {
                GdnPolicy::NONE
            },
            half,
            load,
        )
    }

    fn prepare_policy_modules(
        ctx: &Arc<CudaContext>,
        spec: &GdnSpec,
        max_rows: u32,
        bindings: GdnBindings,
        policy: GdnPolicy,
        half: bool,
        load: impl Fn(&str) -> Result<Arc<crate::backend::gpu::CudaModule>>,
    ) -> Result<GdnPlan> {
        spec.validate()?;
        let cw_p2 = policy.cw_p2_for_step(max_rows);
        let cw_f32 = !cw_p2 && policy.cw_f32_for_step(spec, max_rows);
        let ws = GdnWorkspace::for_policy(spec, max_rows, policy)?;
        let compact = ws.q_bf16.bytes > 0;
        let conv_dim = spec.conv_dim()?;
        let suffix = spec.kernel_suffix()?;
        let compiled_width = match suffix {
            "" => 10240,
            "_h32" => 8192,
            "_per_channel" => 24576,
            _ => anyhow::bail!("unsupported GDN kernel suffix={suffix}"),
        };
        ensure!(
            conv_dim == compiled_width,
            "GDN conv_dim={conv_dim} differs from compiled width={compiled_width} for hv={}",
            spec.hv
        );
        check_bindings(&bindings, max_rows, conv_dim, spec.hv)?;
        #[cfg(feature = "rocm")]
        ensure!(
            matches!(spec.hv, 32 | 48 | 64) && !cw_p2,
            "HIP GDN requires hv32/hv48/hv64 and the FP32 chunked/f32/recurrent policy"
        );
        // The chunkwise stages use mma.m16n8k16 from sm80 and two mma.m16n8k8.f16 steps on sm75.
        #[cfg(feature = "cuda")]
        ensure!(
            !cw_p2 || cubin::capability(ctx)? >= 75,
            "GDN chunkwise P2 requires an sm75 or later CUDA device"
        );
        #[cfg(feature = "cuda")]
        ensure!(!cw_f32, "HIP FP32 2-stage GDN requires ROCm");

        #[cfg(feature = "cuda")]
        use cudarc::driver::sys::CUdevice_attribute as Attribute;
        #[cfg(feature = "cuda")]
        let sms =
            u32::try_from(ctx.attribute(Attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?)?;
        #[cfg(feature = "rocm")]
        let sms = u32::try_from(ctx.properties.compute_units)?;
        ensure!(sms > 0, "GDN device has no multiprocessors");
        let optin = crate::backend::gpu::optin_shared_bytes(ctx)? as u64;
        for (name, bytes) in [
            ("recurrent", u64::from(RECURRENT_SMEM)),
            ("chunked", u64::from(CHUNKED_SMEM)),
            ("chunkwise P2 stages", cw_p2::SMEM_BYTES),
        ] {
            ensure!(
                bytes <= optin,
                "{name} dynamic shared memory {bytes} B exceeds the device opt-in limit {optin} B"
            );
        }

        let module = |name| load(&format!("gdn/{name}{suffix}"));
        let conv_name = format!("gdn/gdn_conv{suffix}");
        let conv = load(&conv_name)?;
        let chunked_mod = module("gdn_chunked")?;
        let prep_mod = module("gdn_prep")?;
        let recurrent_mod = module("gdn_recurrent")?;
        let f_conv = conv.load_function(if matches!(spec.gate_mode, GdnGateMode::PerHead) {
            "gdn_conv"
        } else {
            "gdn_conv_separate"
        })?;
        let f_hist = conv.load_function("gdn_conv_hist_update")?;
        let f_conv_decode = conv.load_function("gdn_conv_decode_commit")?;
        let f_prep = prep_mod.load_function("gdn_prep_l2_fp32")?;
        let f_beta = prep_mod.load_function("gdn_beta_widen")?;
        let per_channel = matches!(
            spec.gate_mode,
            crate::plan::op_contract::GdnGateMode::PerChannel { .. }
        );
        let f_chunked = chunked_mod.load_function(if per_channel {
            "gdn_chunked_core_per_channel_v1"
        } else {
            "gdn_chunked_core_v1"
        })?;
        let f_recurrent = recurrent_mod.load_function(if per_channel {
            "gdn_recurrent_core_per_channel_v2"
        } else {
            "gdn_recurrent_core_v2"
        })?;

        // The dynamic shared memory opt-in is applied to every core at setup; a launch without it
        // fails with `invalid argument`.
        #[cfg(feature = "cuda")]
        for (function, bytes) in [(&f_recurrent, RECURRENT_SMEM), (&f_chunked, CHUNKED_SMEM)] {
            if bytes > 48 * 1024 {
                crate::backend::gpu::set_max_dynamic_shared_bytes(function, bytes)?;
            }
        }

        let rstep_name = format!("gdn/gdn_rstep{suffix}");
        let rstep_module = load(&rstep_name)?;
        let conv_fault = crate::backend::gpu::ops::common::fp16_fault(ctx, &conv, "GDN conv")?;
        let prep_fault = crate::backend::gpu::ops::common::fp16_fault(ctx, &prep_mod, "GDN prep")?;
        let chunked_fault =
            crate::backend::gpu::ops::common::fp16_fault(ctx, &chunked_mod, "GDN chunked")?;
        let recurrent_fault =
            crate::backend::gpu::ops::common::fp16_fault(ctx, &recurrent_mod, "GDN recurrent")?;
        let rstep_fault =
            crate::backend::gpu::ops::common::fp16_fault(ctx, &rstep_module, "GDN rstep")?;
        let bind_again =
            |owner: &Arc<_>,
             owner_fault: &crate::backend::gpu::ops::common::Fp16Fault,
             name: &str,
             symbol: &str,
             label: &'static str|
             -> Result<(CudaFunction, crate::backend::gpu::ops::common::Fp16Fault)> {
                if half {
                    let m = load(name)?;
                    let fault = crate::backend::gpu::ops::common::fp16_fault(ctx, &m, label)?;
                    Ok((cubin::bind(&m, name, symbol)?, fault))
                } else {
                    Ok((cubin::bind(owner, name, symbol)?, owner_fault.clone()))
                }
            };
        let rstep = Some(cubin::bind(
            &rstep_module,
            &rstep_name,
            if per_channel {
                "gdn_rstep_core_per_channel_v1"
            } else {
                "gdn_rstep_core_v1"
            },
        )?);
        let hist_snapshot = conv.load_function("gdn_conv_hist_snapshot")?;
        let (core_snapshot, core_snapshot_fault) = bind_again(
            &rstep_module,
            &rstep_fault,
            &rstep_name,
            if per_channel {
                "gdn_rstep_core_per_channel_snapshot"
            } else {
                "gdn_rstep_core_snapshot"
            },
            "GDN core snapshot",
        )?;
        // All three arenas are under the 48 KiB no-opt-in cap.
        let p2 = if cw_p2 {
            let p2_mod = module(if compact {
                "gdn_cw_p2_compact"
            } else {
                "gdn_cw_p2"
            })?;
            Some(ChunkwiseP2 {
                a: p2_mod.load_function(if per_channel {
                    "gdn_cw_p2_stage_a_per_channel"
                } else {
                    "gdn_cw_p2_stage_a"
                })?,
                h: p2_mod.load_function(if per_channel {
                    "gdn_cw_p2_stage_h_per_channel"
                } else {
                    "gdn_cw_p2_stage_h"
                })?,
                fault: crate::backend::gpu::ops::common::fp16_fault(
                    ctx,
                    &p2_mod,
                    "GDN chunkwise P2",
                )?,
            })
        } else if cw_f32 {
            Some(ChunkwiseP2 {
                a: chunked_mod.load_function("gdn_chunked_f32_stage_a")?,
                h: chunked_mod.load_function("gdn_chunked_f32_stage_h")?,
                fault: crate::backend::gpu::ops::common::fp16_fault(
                    ctx,
                    &chunked_mod,
                    "GDN chunkwise F32",
                )?,
            })
        } else {
            None
        };
        let (step, step_fault) = if fused_step_geometry(spec) {
            let (f, fault) = bind_again(
                &rstep_module,
                &rstep_fault,
                &rstep_name,
                "gdn_step_fused",
                "GDN step fused",
            )?;
            (Some(f), fault)
        } else {
            (None, Default::default())
        };
        let q38_common = load("q38_common")?;
        #[cfg(feature = "cuda")]
        let gate_project = if fused_gate_projection_geometry(spec) && !half {
            Some(prep_mod.load_function("gdn_gate_project_head48")?)
        } else {
            None
        };
        #[cfg(feature = "cuda")]
        let recurrent_norm = if fused_gate_projection_geometry(spec) && !half {
            Some(recurrent_mod.load_function("gdn_recurrent_core_norm_v2")?)
        } else {
            None
        };
        let kernels = Kernels {
            half_norm: half
                .then(|| prep_mod.load_function("gdn_half_gated_norm"))
                .transpose()?,
            step,
            step_fault,
            gate: q38_common.load_function(spec.gate_kernel()?)?,
            gate_fault: crate::backend::gpu::ops::common::fp16_fault(
                ctx,
                &q38_common,
                "q38_common",
            )?,
            #[cfg(feature = "cuda")]
            gate_project,
            hist_snapshot,
            core_snapshot,
            core_snapshot_fault,
            rstep,
            rstep_fault,
            conv: f_conv,
            conv_decode: f_conv_decode,
            conv_fault,
            conv_l2: if compact {
                Some([
                    conv.load_function("gdn_conv_l2_compact")?,
                    conv.load_function("gdn_conv_l2_compact_rows8")?,
                ])
            } else {
                None
            },
            hist_update: f_hist,
            prep: f_prep,
            prep_fault,
            beta_widen: f_beta,
            chunked: f_chunked,
            chunked_fault,
            recurrent: f_recurrent,
            recurrent_fault,
            #[cfg(feature = "cuda")]
            recurrent_norm,
            p2,
        };
        #[cfg(feature = "cuda")]
        let max_threads =
            u32::try_from(ctx.attribute(Attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?)?;
        #[cfg(feature = "rocm")]
        let max_threads = u32::try_from(ctx.properties.max_threads)?;
        #[cfg(feature = "cuda")]
        ensure!(
            ctx.attribute(Attribute::CU_DEVICE_ATTRIBUTE_WARP_SIZE)? == 32,
            "GDN requires 32-thread warps"
        );
        let core_functions = [
            (
                "recurrent",
                &kernels.recurrent,
                CORE_THREADS,
                RECURRENT_SMEM,
            ),
            ("chunked", &kernels.chunked, CORE_THREADS, CHUNKED_SMEM),
            (
                "rstep snapshot",
                &kernels.core_snapshot,
                CORE_THREADS,
                RECURRENT_SMEM,
            ),
        ];
        let rstep_function = kernels
            .rstep
            .as_ref()
            .map(|f| ("rstep", f, CORE_THREADS, RECURRENT_SMEM));
        let p2_functions = kernels.p2.iter().flat_map(|p2| {
            let (a_threads, a_smem, h_threads, h_smem) = if cw_f32 {
                (
                    F32_A_THREADS,
                    CW_F32_A_SMEM as u32,
                    F32_H_THREADS,
                    CW_F32_H_SMEM as u32,
                )
            } else {
                (
                    P2_THREADS,
                    cw_p2::SMEM_BYTES as u32,
                    P2_THREADS,
                    cw_p2::SMEM_BYTES as u32,
                )
            };
            [
                ("P2 stage A", &p2.a, a_threads, a_smem),
                ("P2 stage H", &p2.h, h_threads, h_smem),
            ]
        });
        for (name, function, threads, shared) in core_functions
            .into_iter()
            .chain(rstep_function)
            .chain(p2_functions)
            .chain(
                kernels
                    .step
                    .iter()
                    .map(|f| ("fused step", f, CORE_THREADS, 0)),
            )
        {
            ensure!(
                threads <= max_threads && u64::from(shared) <= optin,
                "GDN {name} launch exceeds device limits: threads={threads}/{max_threads} shared={shared}/{optin}"
            );
            let resident = function
                .occupancy_max_active_blocks_per_multiprocessor(threads, shared as usize, None)
                .with_context(|| {
                    format!("GDN {name} occupancy threads={threads} shared={shared}")
                })?;
            ensure!(
                resident > 0,
                "GDN {name} has zero resident blocks: threads={threads} shared={shared}"
            );
        }
        let (conv, conv_rows) = bind_conv(&kernels, spec, max_rows, sms, compact)?;
        // Grids derive from the bound rows, never from device valid_rows.
        let (prep_cfg, beta_cfg, conv_cfg) = prep_grids(
            LaunchConfig {
                grid_dim: (DV.div_ceil(PREP_THREADS), spec.hk, 1),
                block_dim: (PREP_THREADS, 1, 1),
                shared_mem_bytes: 0,
            },
            LaunchConfig {
                grid_dim: (spec.hv.div_ceil(PREP_THREADS), 1, 1),
                block_dim: (PREP_THREADS, 1, 1),
                shared_mem_bytes: 0,
            },
            LaunchConfig {
                grid_dim: (conv_dim / CONV_CHAN, 1, 1),
                block_dim: (CONV_CHAN, 1, 1),
                shared_mem_bytes: 0,
            },
            max_rows,
            conv_rows,
        )?;
        Ok(GdnPlan {
            spec: *spec,
            snapshots: None,
            kernels: Arc::new(kernels),
            conv,
            sms,
            bindings,
            ws,
            conv_dim,
            l2_eps: spec.l2_eps,
            max_rows,
            prep_cfg,
            conv_cfg,
            hist_cfg: LaunchConfig {
                grid_dim: (conv_dim / CONV_CHAN, 1, 1),
                block_dim: (CONV_CHAN, 1, 1),
                shared_mem_bytes: 0,
            },
            beta_cfg,
            chunked_cfg: LaunchConfig {
                grid_dim: (1, spec.hv, 1),
                block_dim: (CORE_THREADS, 1, 1),
                shared_mem_bytes: CHUNKED_SMEM,
            },
            recurrent_cfg: LaunchConfig {
                grid_dim: (2, spec.hv, 1),
                block_dim: (CORE_THREADS, 1, 1),
                shared_mem_bytes: RECURRENT_SMEM,
            },
            p2_groups: cw_stage_groups(&ws, max_rows, spec.hv, cw_f32)?,
            p2_h_cfg: cw_stage_grids(max_rows, spec.hv, cw_f32).1,
            cw_p2,
            cw_f32,
            #[cfg(feature = "cuda")]
            decode_norm: None,
        })
    }

    pub(crate) fn run_step(
        plan: &GdnPlan,
        stream: &Arc<CudaStream>,
        meta: SeqRef,
        phase: ExecutionPhase,
        scratch: Scratch,
        verify: bool,
        fusions: GdnStepFusions<'_>,
    ) -> Result<bool> {
        if plan.spec.hv != 32
            || plan.snapshots.is_some()
            || (phase != ExecutionPhase::Decode && !verify)
        {
            if verify {
                ensure!(
                    fusions.gate_projection.is_none(),
                    "GDN gate projection fusion is decode-only"
                );
                Self::run_verify(plan, stream, meta, scratch)?;
            } else if Self::run_core(plan, stream, meta, phase, scratch, false, &fusions)? {
                return Ok(true);
            }
            if let (Some(kernel), Some(input)) = (&plan.kernels.half_norm, fusions.gated) {
                let output = &plan.bindings.core_out;
                ensure!(
                    input.x.ptr == output.0.ptr && input.x.shape == output.0.shape,
                    "GDN gated norm must read the prepared core output"
                );
                crate::backend::gpu::ops::common::run_fp16_fault(
                    &plan.kernels.prep_fault,
                    stream,
                    || {
                        launch_half_gated_norm(
                            kernel,
                            stream,
                            RowDomain {
                                meta,
                                row_base: 0,
                                row_capacity: plan.max_rows,
                            },
                            input,
                            output,
                            plan.spec.rms_eps,
                        )
                    },
                )?;
                return Ok(true);
            }
            return Ok(false);
        }
        meta.validate()?;
        scratch.validate(plan.ws.bytes)?;
        ensure!(
            !(plan.cw_p2 || plan.cw_f32) && (1..=16).contains(&plan.max_rows),
            "fused GDN step requires recurrent rows 1..16"
        );
        ensure!(
            phase != ExecutionPhase::Decode || plan.max_rows == 1,
            "fused GDN decode requires one row"
        );
        ensure!(
            fusions.gate_projection.is_none(),
            "GDN gate projection fusion requires the hv=48 decode path"
        );
        let b = &plan.bindings;
        let GdnGateInput::PerHead(a) = &b.a else {
            anyhow::bail!("fused GDN step requires per-head gate input");
        };
        let GdnDecayWeights::Bf16 { a_log, dt_bias } = b.decay else {
            anyhow::bail!("fused GDN step requires BF16 decay parameters");
        };
        let (norm, gate) = if let Some(input) = fusions.gated {
            input.x.validate()?;
            input.weight.validate()?;
            input.gate.validate()?;
            ensure!(
                input.mode == crate::backend::gpu::ops::common::GatedRmsMode::SiluBf16
                    && input.x.ptr == b.core_out.0.ptr
                    && input.x.shape == b.core_out.0.shape
                    && input.x.stride == b.core_out.0.stride
                    && input.gate.shape == input.x.shape
                    && input.gate.stride == input.x.stride
                    && input.weight.shape == [DV]
                    && input.weight.stride == [1],
                "fused GDN gated norm layout mismatch"
            );
            (input.weight.ptr, input.gate.ptr)
        } else {
            (0, 0)
        };
        let conv = scratch.ptr + plan.ws.conv_out.offset;
        let kernel = plan
            .kernels
            .step
            .as_ref()
            .context("fused GDN step not bound")?;
        let GdnConvWeights::Fused(conv_weight) = b.conv_weight else {
            anyhow::bail!("fused GDN requires fused convolution weights");
        };
        let batch = crate::backend::gpu::ops::common::begin_fp16_batch(
            crate::backend::gpu::ops::common::fp16_fault_enabled(&plan.kernels.conv_fault),
            stream,
        )?;
        crate::backend::gpu::ops::common::run_fp16_fault(&plan.kernels.conv_fault, stream, || {
            unsafe {
                stream
                    .launch_builder(&plan.conv)
                    .arg(&b.qkv.ptr)
                    .arg(&conv_weight.ptr)
                    .arg(&b.history.0.ptr)
                    .arg(&conv)
                    .arg(&meta.ptr)
                    .arg(&(plan.conv_dim as i32))
                    .launch(plan.conv_cfg)?;
            }
            Ok(())
        })?;
        unsafe {
            stream
                .launch_builder(&plan.kernels.hist_update)
                .arg(&b.qkv.ptr)
                .arg(&b.history.0.ptr)
                .arg(&meta.ptr)
                .arg(&(plan.conv_dim as i32))
                .launch(plan.hist_cfg)?;
        }
        crate::backend::gpu::ops::common::run_fp16_fault(&plan.kernels.step_fault, stream, || {
            unsafe {
                stream
                    .launch_builder(kernel)
                    .arg(&conv)
                    .arg(&a.ptr)
                    .arg(&b.b.ptr)
                    .arg(&a_log.ptr)
                    .arg(&dt_bias.ptr)
                    .arg(&b.s.0.ptr)
                    .arg(&b.core_out.0.ptr)
                    .arg(&norm)
                    .arg(&gate)
                    .arg(&meta.ptr)
                    .arg(&(plan.max_rows as i32))
                    .arg(&a.stride[0])
                    .arg(&b.b.stride[0])
                    .arg(&plan.spec.l2_eps)
                    .arg(&plan.spec.rms_eps)
                    .launch(LaunchConfig {
                        grid_dim: (1, plan.spec.hv, 1),
                        block_dim: (CORE_THREADS, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            Ok(())
        })?;
        batch.finish()?;
        Ok(fusions.gated.is_some())
    }

    /// Issues the whole mixer on ONE stream, in the ABI §6 order.
    #[cfg(test)]
    pub(crate) fn run(
        plan: &GdnPlan,
        stream: &Arc<CudaStream>,
        meta: SeqRef,
        phase: ExecutionPhase,
        scratch: Scratch,
    ) -> Result<()> {
        let fusions = GdnStepFusions::default();
        Self::run_core(plan, stream, meta, phase, scratch, false, &fusions).map(|_| ())
    }

    /// Batched target verification/replay, identified by the Engine's device-prefix
    /// transaction. Phase stays Prefill; only the prepared core is substituted.
    pub(crate) fn run_verify(
        plan: &GdnPlan,
        stream: &Arc<CudaStream>,
        meta: SeqRef,
        scratch: Scratch,
    ) -> Result<()> {
        ensure!(
            (1..=plan.spec.snapshot_limit()?).contains(&plan.max_rows),
            "GDN hv={} verify rows={} exceeds snapshot bound={}",
            plan.spec.hv,
            plan.max_rows,
            plan.spec.snapshot_limit()?
        );
        ensure!(
            plan.spec.hv != 32 || plan.kernels.rstep.is_some(),
            "GDN hv=32 verify requires the ordered recurrent core"
        );
        ensure!(
            plan.snapshots.is_some() || plan.kernels.rstep.is_some(),
            "verify requires snapshot bindings or the ordered recurrent core"
        );
        let fusions = GdnStepFusions::default();
        Self::run_core(
            plan,
            stream,
            meta,
            ExecutionPhase::Prefill,
            scratch,
            true,
            &fusions,
        )
        .map(|_| ())
    }

    fn run_core(
        plan: &GdnPlan,
        stream: &Arc<CudaStream>,
        meta: SeqRef,
        phase: ExecutionPhase,
        scratch: Scratch,
        verify: bool,
        fusions: &GdnStepFusions<'_>,
    ) -> Result<bool> {
        let snapshots = if verify {
            plan.snapshots.as_ref()
        } else {
            None
        };
        let rstep = if verify {
            plan.kernels.rstep.as_ref()
        } else {
            None
        };
        meta.validate()?;
        // Decode uses the separate one-row plan.
        ensure!(
            !(plan.cw_p2 || plan.cw_f32) || phase != ExecutionPhase::Decode,
            "chunkwise-P2 prefill plan cannot run phase={phase:?}; decode requires the one-row plan"
        );
        ensure!(
            !verify || !(plan.cw_p2 || plan.cw_f32),
            "chunkwise plan cannot verify; verify keeps the recurrent core"
        );
        scratch.validate(plan.ws.bytes)?;
        let b = &plan.bindings;
        let cd = plan.conv_dim;
        let rows = plan.max_rows;
        let el_bf = size_of::<bf16>() as u64;
        let ws_ptr = scratch.ptr;

        let span = mul(mul(u64::from(cd), el_bf)?, u64::from(rows))?;
        // Packed Q/K each have hk * dk channels; V has hv * dv channels.
        let q_off = 0u64;
        let k_off = u64::from(plan.spec.hk * plan.spec.dk) * el_bf;
        let v_off = add(k_off, u64::from(plan.spec.hk * plan.spec.dk) * el_bf)?;

        let conv_out = ws_bf16(plan.ws.conv_out, ws_ptr, rows, cd)?;
        let mut beta = ws_bf16(plan.ws.beta, ws_ptr, rows, plan.spec.hv)?;
        let mut beta_fp32 = ws_f32(plan.ws.beta_fp32, ws_ptr, rows, plan.spec.hv)?;
        let per_channel = matches!(
            plan.spec.gate_mode,
            crate::plan::op_contract::GdnGateMode::PerChannel { .. }
        );
        let mut g = if per_channel {
            GdnGateOutput::PerChannel(ws_f32_3(
                plan.ws.g,
                ws_ptr,
                rows,
                plan.spec.hv,
                plan.spec.dv,
            )?)
        } else {
            GdnGateOutput::PerHead(ws_f32(plan.ws.g, ws_ptr, rows, plan.spec.hv)?)
        };
        let q_fp32 = ws_f32_3(plan.ws.q_fp32, ws_ptr, rows, plan.ws.qk_heads, plan.spec.dk)?;
        let k_fp32 = ws_f32_3(plan.ws.k_fp32, ws_ptr, rows, plan.ws.qk_heads, plan.spec.dk)?;
        let v_fp32 = ws_f32_3(plan.ws.v_fp32, ws_ptr, rows, plan.spec.hv, plan.spec.dv)?;

        let dom = RowDomain {
            meta,
            row_base: 0,
            row_capacity: rows,
        };
        let l2_eps = plan.l2_eps;
        let conv_ptr = conv_out.0.ptr;
        let compact = plan.ws.q_bf16.bytes > 0;
        let decode_conv_fused = !verify
            && snapshots.is_none()
            && phase == ExecutionPhase::Decode
            && rows == 1
            && !compact
            && !(plan.cw_p2 || plan.cw_f32)
            && matches!(&b.conv_weight, GdnConvWeights::Fused(_));

        let batch = crate::backend::gpu::ops::common::begin_fp16_batch(
            crate::backend::gpu::ops::common::fp16_fault_enabled(&plan.kernels.conv_fault),
            stream,
        )?;
        // conv: qkv -> conv_out with the exact SiLU; the conv output is cast to BF16 and back
        // before silu() (ABI §5).
        crate::backend::gpu::ops::common::run_fp16_fault(&plan.kernels.conv_fault, stream, || {
            unsafe {
                let q_bf16 = ws_ptr + plan.ws.q_bf16.offset;
                let k_bf16 = ws_ptr + plan.ws.k_bf16.offset;
                if compact {
                    ws_region(plan.ws.q_bf16, rows, plan.ws.qk_heads * DK, 2)?;
                    ws_region(plan.ws.k_bf16, rows, plan.ws.qk_heads * DK, 2)?;
                }
                let cd_i32 = cd as i32;
                let conv_kernel = if decode_conv_fused {
                    &plan.kernels.conv_decode
                } else {
                    &plan.conv
                };
                let mut conv = stream.launch_builder(conv_kernel);
                conv.arg(&b.qkv.ptr);
                match &b.conv_weight {
                    GdnConvWeights::Fused(weight) => {
                        conv.arg(&weight.ptr);
                    }
                    GdnConvWeights::Separate(weights) => {
                        for weight in weights {
                            conv.arg(&weight.ptr);
                        }
                    }
                }
                conv.arg(&b.history.0.ptr)
                    .arg(&conv_ptr)
                    .arg(&meta.ptr)
                    .arg(&cd_i32);
                if decode_conv_fused {
                    conv.arg(&q_fp32.0.ptr)
                        .arg(&k_fp32.0.ptr)
                        .arg(&v_fp32.0.ptr)
                        .arg(&l2_eps);
                } else if compact {
                    conv.arg(&q_fp32.0.ptr)
                        .arg(&k_fp32.0.ptr)
                        .arg(&q_bf16)
                        .arg(&k_bf16)
                        .arg(&l2_eps);
                }
                conv.launch(plan.conv_cfg)?;
            }
            Ok(())
        })?;
        // hist_update / hist_snapshot: after conv, no FP16 conversion.
        if !decode_conv_fused {
            if let Some((_, history)) = snapshots {
                unsafe {
                    stream
                        .launch_builder(&plan.kernels.hist_snapshot)
                        .arg(&b.qkv.ptr)
                        .arg(&b.history.0.ptr)
                        .arg(&meta.ptr)
                        .arg(&(cd as i32))
                        .arg(&history.ptr)
                        .launch(plan.hist_cfg)?;
                }
            } else {
                unsafe {
                    stream
                        .launch_builder(&plan.kernels.hist_update)
                        .arg(&b.qkv.ptr)
                        .arg(&b.history.0.ptr)
                        .arg(&meta.ptr)
                        .arg(&(cd as i32))
                        .launch(plan.hist_cfg)?;
                }
            }
        }
        if let Some(gp) = fusions.gate_projection {
            ensure!(
                !verify
                    && phase == ExecutionPhase::Decode
                    && rows == 1
                    && fused_gate_projection_geometry(&plan.spec)
                    && plan.kernels.half_norm.is_none(),
                "GDN gate projection fusion requires hv=48 one-row decode"
            );
            gp.x.validate()?;
            gp.weight_a.validate()?;
            gp.weight_b.validate()?;
            ensure!(
                gp.x.shape == [1, 5120]
                    && gp.x.stride == [5120, 1]
                    && gp.weight_a.shape == [48, 5120]
                    && gp.weight_a.stride == [5120, 1]
                    && gp.weight_b.shape == [48, 5120]
                    && gp.weight_b.stride == [5120, 1]
                    && ((gp.x.ptr | gp.weight_a.ptr | gp.weight_b.ptr) & 3) == 0,
                "GDN gate projection layout mismatch"
            );
            #[cfg(not(feature = "cuda"))]
            anyhow::bail!("GDN gate projection fusion requires CUDA");
        }
        // common gdn_gates: beta BF16 and exact widened FP32, g FP32.
        let mut beta_widened = false;
        match (&b.a, b.decay, &mut g) {
            (
                GdnGateInput::PerHead(a),
                GdnDecayWeights::Bf16 { a_log, dt_bias },
                GdnGateOutput::PerHead(g_out),
            ) => {
                if let Some(gp) = fusions.gate_projection {
                    #[cfg(feature = "cuda")]
                    {
                        let kernel = plan
                            .kernels
                            .gate_project
                            .as_ref()
                            .context("GDN gate projection kernel not bound")?;
                        ensure!(
                            a.shape == [rows, plan.spec.hv]
                                && b.b.shape == [rows, plan.spec.hv]
                                && beta.0.shape == [rows, plan.spec.hv]
                                && beta_fp32.0.shape == [rows, plan.spec.hv]
                                && g_out.0.shape == [rows, plan.spec.hv],
                            "GDN gate projection workspace layout mismatch"
                        );
                        unsafe {
                            stream
                                .launch_builder(kernel)
                                .arg(&gp.x.ptr)
                                .arg(&gp.weight_a.ptr)
                                .arg(&gp.weight_b.ptr)
                                .arg(&a_log.ptr)
                                .arg(&dt_bias.ptr)
                                .arg(&beta.0.ptr)
                                .arg(&beta_fp32.0.ptr)
                                .arg(&g_out.0.ptr)
                                .arg(&meta.ptr)
                                .launch(LaunchConfig {
                                    grid_dim: (plan.spec.hv, 1, 1),
                                    block_dim: (128, 1, 1),
                                    shared_mem_bytes: 0,
                                })?;
                        }
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        let _ = gp;
                    }
                    beta_widened = true;
                } else {
                    crate::backend::gpu::ops::common::run_fp16_fault(
                        &plan.kernels.gate_fault,
                        stream,
                        || {
                            crate::backend::gpu::ops::common::GateOps::gdn_gates_with(
                                &plan.kernels.gate,
                                stream,
                                dom,
                                GdnGateBindings {
                                    a: *a,
                                    b: b.b,
                                    a_log,
                                    dt_bias,
                                    beta: &mut beta,
                                    beta_fp32: &mut beta_fp32,
                                    g: g_out,
                                },
                            )
                        },
                    )?;
                    beta_widened = true;
                }
            }
            (
                GdnGateInput::PerChannel(a),
                GdnDecayWeights::F32 { a_log, dt_bias },
                GdnGateOutput::PerChannel(g_out),
            ) => {
                let lower_bound = match plan.spec.gate_mode {
                    crate::plan::op_contract::GdnGateMode::PerChannel { lower_bound } => {
                        lower_bound
                    }
                    crate::plan::op_contract::GdnGateMode::PerHead => unreachable!(),
                };
                crate::backend::gpu::ops::common::run_fp16_fault(
                    &plan.kernels.gate_fault,
                    stream,
                    || {
                        crate::backend::gpu::ops::common::GateOps::gdn_channel_gates_with(
                            &plan.kernels.gate,
                            stream,
                            dom,
                            crate::backend::gpu::ops::common::GdnChannelGateBindings {
                                a: *a,
                                b: b.b,
                                a_log,
                                dt_bias,
                                beta: &mut beta,
                                g: g_out,
                                lower_bound,
                            },
                        )
                    },
                )?;
            }
            _ => anyhow::bail!("GDN gate mode and binding layout differ"),
        }
        // V is read in place from its conv_out columns through the validated window helper.
        let v_bf16 = as3(conv_ptr, rows, plan.spec.hv, cd, span, v_off)?;
        let q = conv_ptr + q_off;
        let k = conv_ptr + k_off;
        // beta_widen and prep write FP32 only; gdn_prep's ff_fp16_store_fault belongs to half_norm.
        unsafe {
            if !beta_widened {
                stream
                    .launch_builder(&plan.kernels.beta_widen)
                    .arg(&beta.0.ptr)
                    .arg(&beta_fp32.0.ptr)
                    .arg(&meta.ptr)
                    .launch(plan.beta_cfg)?;
            }
            // Q/K expand to value heads; Q is scaled by 1/sqrt(dk).
            let v = if plan.cw_p2 || plan.cw_f32 {
                0
            } else {
                v_fp32.0.ptr
            };
            if !compact && !decode_conv_fused {
                stream
                    .launch_builder(&plan.kernels.prep)
                    .arg(&q)
                    .arg(&k)
                    .arg(&v_bf16.ptr)
                    .arg(&q_fp32.0.ptr)
                    .arg(&k_fp32.0.ptr)
                    .arg(&v)
                    .arg(&cd)
                    .arg(&meta.ptr)
                    .arg(&l2_eps)
                    .launch(plan.prep_cfg)?;
            }
        }

        // The core is selected by phase, never by a host valid_rows. The launch builder must be one
        // expression: it borrows the stream.
        #[cfg(test)]
        record_phase(match phase {
            ExecutionPhase::Prefill if plan.cw_p2 => "chunkwise_p2",
            ExecutionPhase::Prefill if plan.cw_f32 => "chunkwise_f32",
            ExecutionPhase::Prefill if rstep.is_some() => "rstep",
            ExecutionPhase::Prefill => "chunked",
            ExecutionPhase::Decode => "recurrent",
        });
        #[cfg(feature = "cuda")]
        let mut norm_written = false;
        #[cfg(not(feature = "cuda"))]
        let norm_written = false;
        match phase {
            ExecutionPhase::Prefill if plan.cw_p2 || plan.cw_f32 => {
                plan.gdn_cw_p2_step(
                    stream,
                    meta,
                    scratch,
                    P2Sources {
                        q: q_fp32.0.ptr,
                        k: k_fp32.0.ptr,
                        v: v_bf16.ptr,
                        v_row_stride: cd,
                    },
                )?;
            }
            ExecutionPhase::Prefill if snapshots.is_some() => {
                let (state, _) = snapshots.context("missing snapshot bindings")?;
                let (bound, config) = if rstep.is_some() {
                    (rows as i32, plan.recurrent_cfg)
                } else {
                    (0, plan.chunked_cfg)
                };
                crate::backend::gpu::ops::common::run_fp16_fault(
                    &plan.kernels.core_snapshot_fault,
                    stream,
                    || unsafe {
                        stream
                            .launch_builder(&plan.kernels.core_snapshot)
                            .arg(&q_fp32.0.ptr)
                            .arg(&k_fp32.0.ptr)
                            .arg(&v_fp32.0.ptr)
                            .arg(&beta_fp32.0.ptr)
                            .arg(&g.ptr())
                            .arg(&b.s.0.ptr)
                            .arg(&b.core_out.0.ptr)
                            .arg(&meta.ptr)
                            .arg(&bound)
                            .arg(&state.ptr)
                            .launch(config)?;
                        Ok(())
                    },
                )?;
            }
            ExecutionPhase::Prefill if rstep.is_some() => {
                let core = rstep.context("missing prepared rstep core")?;
                crate::backend::gpu::ops::common::run_fp16_fault(
                    &plan.kernels.rstep_fault,
                    stream,
                    || unsafe {
                        stream
                            .launch_builder(core)
                            .arg(&q_fp32.0.ptr)
                            .arg(&k_fp32.0.ptr)
                            .arg(&v_fp32.0.ptr)
                            .arg(&beta_fp32.0.ptr)
                            .arg(&g.ptr())
                            .arg(&b.s.0.ptr)
                            .arg(&b.core_out.0.ptr)
                            .arg(&meta.ptr)
                            .arg(&(rows as i32))
                            .launch(plan.recurrent_cfg)?;
                        Ok(())
                    },
                )?;
            }
            ExecutionPhase::Prefill => {
                crate::backend::gpu::ops::common::run_fp16_fault(
                    &plan.kernels.chunked_fault,
                    stream,
                    || unsafe {
                        stream
                            .launch_builder(&plan.kernels.chunked)
                            .arg(&q_fp32.0.ptr)
                            .arg(&k_fp32.0.ptr)
                            .arg(&v_fp32.0.ptr)
                            .arg(&beta_fp32.0.ptr)
                            .arg(&g.ptr())
                            .arg(&b.s.0.ptr)
                            .arg(&b.core_out.0.ptr)
                            .arg(&meta.ptr)
                            // The trailing `valid_rows_in` must be 0 so the kernel reads valid_rows from `meta` on
                            // every replay.
                            .arg(&0i32)
                            .launch(plan.chunked_cfg)?;
                        Ok(())
                    },
                )?;
            }
            ExecutionPhase::Decode => {
                let fused_norm = plan.decode_norm_fused_ready(phase, verify, fusions.gated);
                if fused_norm {
                    #[cfg(feature = "cuda")]
                    {
                        let input = fusions
                            .gated
                            .context("GDN fused decode norm input missing")?;
                        input.x.validate()?;
                        input.weight.validate()?;
                        input.gate.validate()?;
                        let kernel = plan
                            .kernels
                            .recurrent_norm
                            .as_ref()
                            .context("GDN fused decode norm kernel not bound")?;
                        let state = plan
                            .decode_norm
                            .as_ref()
                            .context("GDN decode norm counters not bound")?;
                        use crate::backend::gpu::DevicePtr;
                        let (counter_ptr, _counter_guard) = state.counters.device_ptr(stream);
                        crate::backend::gpu::ops::common::run_fp16_fault(
                            &plan.kernels.recurrent_fault,
                            stream,
                            || unsafe {
                                stream
                                    .launch_builder(kernel)
                                    .arg(&q_fp32.0.ptr)
                                    .arg(&k_fp32.0.ptr)
                                    .arg(&v_fp32.0.ptr)
                                    .arg(&beta_fp32.0.ptr)
                                    .arg(&g.ptr())
                                    .arg(&b.s.0.ptr)
                                    .arg(&b.core_out.0.ptr)
                                    .arg(&meta.ptr)
                                    .arg(&input.gate.ptr)
                                    .arg(&input.weight.ptr)
                                    .arg(&plan.spec.rms_eps)
                                    .arg(&counter_ptr)
                                    .launch(plan.recurrent_cfg)
                                    .map(|_| ())?;
                                Ok(())
                            },
                        )?;
                        norm_written = true;
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        anyhow::bail!("fused GDN decode norm requires CUDA");
                    }
                } else {
                    crate::backend::gpu::ops::common::run_fp16_fault(
                        &plan.kernels.recurrent_fault,
                        stream,
                        || unsafe {
                            stream
                                .launch_builder(&plan.kernels.recurrent)
                                .arg(&q_fp32.0.ptr)
                                .arg(&k_fp32.0.ptr)
                                .arg(&v_fp32.0.ptr)
                                .arg(&beta_fp32.0.ptr)
                                .arg(&g.ptr())
                                .arg(&b.s.0.ptr)
                                .arg(&b.core_out.0.ptr)
                                .arg(&meta.ptr)
                                .launch(plan.recurrent_cfg)
                                .map(|_| ())?;
                            Ok(())
                        },
                    )?;
                }
            }
        }
        batch.finish()?;
        Ok(norm_written)
    }
}

/// A `[rows, heads, DV]` column window of conv_out with row stride cd at `base + offset`;
/// its capacity is `span - offset` so extent validation rejects a window past the buffer end.
fn as3(
    base: u64,
    rows: u32,
    heads: u32,
    cd: u32,
    span: u64,
    offset: u64,
) -> Result<Tensor<bf16, 3>> {
    ensure!(cd.is_multiple_of(DV), "conv_dim must be a multiple of DV");
    let cap = span
        .checked_sub(offset)
        .context("GDN column window starts past the end of the buffer")?;
    let ptr = base
        .checked_add(offset)
        .context("GDN column window address overflow")?;
    unsafe {
        Tensor::new(
            ptr,
            [rows, heads, DV],
            [u64::from(cd), u64::from(DV), 1],
            cap,
        )
    }
}

fn ws_region(r: Region, rows: u32, cols: u32, elem: u64) -> Result<()> {
    let need = mul(u64::from(rows), mul(u64::from(cols), elem)?)?;
    ensure!(
        need <= r.bytes,
        "GDN workspace region too small: needs {need} B, has {}",
        r.bytes
    );
    ensure!(
        r.offset.is_multiple_of(256),
        "GDN workspace region not 256 B aligned"
    );
    Ok(())
}
fn ws_bf16(r: Region, ptr: u64, rows: u32, cols: u32) -> Result<TensorMut<bf16, 2>> {
    ws_region(r, rows, cols, size_of::<bf16>() as u64)?;
    unsafe { TensorMut::new(ptr + r.offset, [rows, cols], [u64::from(cols), 1], r.bytes) }
}
fn ws_f32(r: Region, ptr: u64, rows: u32, cols: u32) -> Result<TensorMut<f32, 2>> {
    ws_region(r, rows, cols, size_of::<f32>() as u64)?;
    unsafe { TensorMut::new(ptr + r.offset, [rows, cols], [u64::from(cols), 1], r.bytes) }
}
fn ws_f32_3(r: Region, ptr: u64, rows: u32, h: u32, d: u32) -> Result<TensorMut<f32, 3>> {
    ws_region(r, rows, h * d, size_of::<f32>() as u64)?;
    unsafe {
        TensorMut::new(
            ptr + r.offset,
            [rows, h, d],
            [u64::from(h * d), u64::from(d), 1],
            r.bytes,
        )
    }
}

/// Validate the registered layout against the ABI §6 binding table; every stride is checked.
fn check_bindings(b: &GdnBindings, rows: u32, conv_dim: u32, hv: u32) -> Result<()> {
    b.qkv.validate()?;
    ensure!(
        b.qkv.shape[1] == conv_dim && b.qkv.stride == [u64::from(conv_dim), 1],
        "GDN qkv must be [max_rows, conv_dim] with stride [conv_dim, 1]"
    );
    ensure!(
        b.qkv.shape[0] == rows,
        "GDN qkv rows ({}) must equal the plan's max_rows ({rows})",
        b.qkv.shape[0]
    );
    b.b.validate()?;
    ensure!(
        b.b.shape[0] == rows
            && b.b.shape[1] == hv
            && b.b.stride[1] == 1
            && b.b.stride[0] >= u64::from(hv),
        "GDN b must be [max_rows, {hv}] with stride [{hv}, 1]"
    );
    let dt_bias_width = match &b.a {
        GdnGateInput::PerHead(a) => {
            a.validate()?;
            ensure!(
                a.shape[0] == rows
                    && a.shape[1] == hv
                    && a.stride[1] == 1
                    && a.stride[0] >= u64::from(hv),
                "GDN a must be [max_rows, {hv}] with stride [{hv}, 1]"
            );
            hv
        }
        GdnGateInput::PerChannel(a) => {
            a.validate()?;
            ensure!(
                a.shape == [rows, hv, 128] && a.stride == [u64::from(hv * 128), 128, 1],
                "GDN a must be [max_rows, {hv}, 128] with strides [hv*128, 128, 1]"
            );
            hv * 128
        }
    };
    let (a_shape, a_stride, dt_shape, dt_stride) = match (&b.a, b.decay) {
        (GdnGateInput::PerHead(_), GdnDecayWeights::Bf16 { a_log, dt_bias }) => {
            a_log.validate()?;
            dt_bias.validate()?;
            (a_log.shape, a_log.stride, dt_bias.shape, dt_bias.stride)
        }
        (GdnGateInput::PerChannel(_), GdnDecayWeights::F32 { a_log, dt_bias }) => {
            a_log.validate()?;
            dt_bias.validate()?;
            (a_log.shape, a_log.stride, dt_bias.shape, dt_bias.stride)
        }
        _ => anyhow::bail!("GDN gate mode and native decay dtype differ"),
    };
    ensure!(
        a_shape == [hv] && a_stride == [1],
        "GDN A_log must be [{hv}] with stride [1]"
    );
    ensure!(
        dt_shape == [dt_bias_width] && dt_stride == [1],
        "GDN dt_bias must be [{dt_bias_width}] with stride [1]"
    );
    let validate_conv = |weight: Tensor<bf16, 2>, channels| -> Result<()> {
        weight.validate()?;
        ensure!(
            weight.shape == [channels, 4] && weight.stride == [4, 1],
            "GDN conv weight must be [channels,4] with stride [4,1]"
        );
        Ok(())
    };
    match (&b.a, b.conv_weight) {
        (GdnGateInput::PerHead(_), GdnConvWeights::Fused(weight)) => {
            validate_conv(weight, conv_dim)?
        }
        (GdnGateInput::PerChannel(_), GdnConvWeights::Separate(weights)) => {
            let channels = [(conv_dim - hv * DV) / 2, (conv_dim - hv * DV) / 2, hv * DV];
            for (weight, channels) in weights.into_iter().zip(channels) {
                validate_conv(weight, channels)?;
            }
        }
        _ => anyhow::bail!("GDN gate mode and native convolution binding differ"),
    }
    b.core_out.0.validate()?;
    ensure!(
        b.core_out.0.shape[0] == rows
            && b.core_out.0.shape[1] == hv
            && b.core_out.0.shape[2] == DV
            && b.core_out.0.stride == [u64::from(hv * DV), u64::from(DV), 1],
        "GDN core_out must be [max_rows, {hv}, 128] with strides [hv*128, 128, 1]"
    );
    b.s.0.validate()?;
    ensure!(
        b.s.0.shape == [hv, DK, DV] && b.s.0.stride == [u64::from(DK * DV), u64::from(DV), 1],
        "GDN S must be [{hv}, 128, 128] on (value_head, key_dim, value_dim) with strides [16384, 128, 1]"
    );
    b.history.0.validate()?;
    ensure!(
        b.history.0.shape == [conv_dim, 3] && b.history.0.stride == [3, 1],
        "GDN history must be [conv_dim, 3] oldest->newest with stride [3, 1]"
    );
    Ok(())
}

#[cfg(test)]
mod tests;
