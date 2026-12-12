//! Single deterministic MoE combine over per-(row, choice) contributions.
use crate::backend::cuda::contracts::Tensor;
use crate::backend::cuda::contracts::TensorMut;
use crate::backend::cuda::contracts::no_overlap;
use crate::backend::cuda::cubin;
use crate::backend::gpu::{CudaContext, CudaFunction, CudaStream, PushKernelArg};
use crate::backend::setup::DeviceArchitecture;
use anyhow::{Result, ensure};
use half::bf16;
use std::sync::Arc;

use crate::backend::cuda::ops::common::{Fp16Fault, fp16_fault, grid, run_fp16_fault};

pub(crate) fn combine_prefill_half_symbol(arch: &DeviceArchitecture) -> Option<&'static str> {
    arch.is_sm75().then_some("moe_combine_prefill_fp16")
}

pub struct CombineOps {
    physical_half: bool,
    fp16_fault: Fp16Fault,
    shared_scale: CudaFunction,
    combine: CudaFunction,
    combine_ungated: CudaFunction,
    combine_accum: CudaFunction,
    prefill_half: Option<CudaFunction>,
    combine_bf16: CudaFunction,
    combine_routed: CudaFunction,
    combine_routed_vector: CudaFunction,
    join_routed: CudaFunction,
    combine_residual: CudaFunction,
    combine_residual_scalar: CudaFunction,
    join_routed_residual: CudaFunction,
    join_routed_residual_scalar: CudaFunction,
}

pub struct MoeCombineRouted {
    pub ids: Tensor<i32, 2>,
    pub final_active: Tensor<u32, 2>,
    pub done: Tensor<u32, 2>,
    pub contributions: Tensor<bf16, 3>,
    pub routed_out: TensorMut<bf16, 2>,
}

pub struct MoeJoinRouted {
    pub routed_in: Tensor<bf16, 2>,
    pub shared_out: Tensor<bf16, 2>,
    pub scale: Option<Tensor<bf16, 2>>,
    pub y: TensorMut<bf16, 2>,
}

pub struct MoeCombine {
    /// `[rows, top_k]` router expert ids (dense).
    pub ids: Tensor<i32, 2>,
    /// `[rows, top_k]` the final active set this combine completes (dense).
    pub final_active: Tensor<u32, 2>,
    /// `[rows, top_k]` written by the contribute stages (dense).
    pub done: Tensor<u32, 2>,
    /// `[rows, top_k, hidden]` weighted BF16 contributions (dense).
    pub contributions: Tensor<bf16, 3>,
    /// `[rows, hidden]` shared-expert output (dense).
    pub shared_out: Tensor<bf16, 2>,
    /// `[rows, hidden]` token rows (dense).
    pub x: Tensor<bf16, 2>,
    /// `[hidden]` shared-expert sigmoid gate vector.
    pub shared_expert_gate: Option<Tensor<bf16, 1>>,
    /// `[rows]` sigmoid scales (written by shared_scale).
    pub scale: Option<TensorMut<bf16, 2>>,
    /// `[rows, hidden]` output.
    pub y: TensorMut<bf16, 2>,
}

/// The fused combine: the routed sum, the shared-expert sigmoid gate and one
/// output boundary in one launch.
pub struct MoeCombineResidual {
    /// `[rows, top_k]` router expert ids (dense).
    pub ids: Tensor<i32, 2>,
    /// `[rows, top_k]` the final active set this combine completes (dense).
    pub final_active: Tensor<u32, 2>,
    /// `[rows, top_k]` written by the contribute stages (dense).
    pub done: Tensor<u32, 2>,
    /// `[rows, top_k, hidden]` weighted BF16 contributions (dense).
    pub contributions: Tensor<bf16, 3>,
    /// `[rows, hidden]` shared-expert output (dense).
    pub shared_out: Tensor<bf16, 2>,
    /// `[rows, hidden]` rows the sigmoid gate dot product reads (dense).
    pub x: Tensor<bf16, 2>,
    /// `[hidden]` shared-expert sigmoid gate vector; absent is the ungated form.
    pub shared_expert_gate: Option<Tensor<bf16, 1>>,
    /// `[rows, hidden]` residual stream, updated in place.
    pub residual: Option<TensorMut<bf16, 2>>,
    /// `[rows, hidden]` FFN delta output.
    pub y_out: Option<TensorMut<bf16, 2>>,
}

/// The FP32-accumulated combine of the DeepSeek-V4.1 MoE: per-choice BF16
/// contributions plus one weight-1 shared row, one BF16 round at the output.
pub enum Accumulator {
    /// FP32 sum with the routed producer's declared row encoding.
    SharedPrefill(safetensors::Dtype),
    /// The routed sum rounds to BF16 before the shared join (the family
    /// gated/ungated boundary).
    #[cfg(test)]
    Bf16,
    /// FP32 accumulation of the contributions and the weight-1 shared row,
    // one BF16 round at the output (model.py MoE.forward).
    Fp32,
}

pub struct MoeCombineAccum {
    /// `[rows, top_k, hidden]` weighted BF16 contributions (dense).
    pub contributions: Tensor<bf16, 3>,
    /// `[rows, hidden]` shared-expert output (dense).
    pub shared_out: Tensor<bf16, 2>,
    /// `[rows, hidden]` output.
    pub y: TensorMut<bf16, 2>,
    // Selected once at the binding; both boundaries are the same launch.
    pub accumulator: Accumulator,
}

fn routed_index_extent(rows: u32, top_k: u32) -> Result<()> {
    ensure!(
        i32::try_from(rows).is_ok() && u64::from(rows) * u64::from(top_k) <= i32::MAX as u64 + 1,
        "MoE routing index exceeds signed 32-bit range"
    );
    Ok(())
}

impl MoeCombineAccum {
    fn validate(&self) -> Result<(u32, u32, u32)> {
        let (rows, top_k) = (self.contributions.shape[0], self.contributions.shape[1]);
        let hidden = self.contributions.shape[2];
        self.contributions.validate()?;
        ensure!(
            self.contributions.shape == [rows, top_k, hidden]
                && self.contributions.stride[2] == 1
                && self.contributions.stride[1] == u64::from(hidden)
                && self.contributions.stride[0] == u64::from(top_k) * u64::from(hidden),
            "moe combine f32 contributions must be dense [rows, top_k, hidden]"
        );
        self.shared_out.validate()?;
        ensure!(
            self.shared_out.shape == [rows, hidden]
                && self.shared_out.stride == [u64::from(hidden), 1],
            "moe combine f32 shared_out must be dense [rows, hidden]"
        );
        self.y.read().validate()?;
        ensure!(
            self.y.read().shape == [rows, hidden] && self.y.read().stride == [u64::from(hidden), 1],
            "moe combine f32 y must be dense [rows, hidden]"
        );
        ensure!(
            rows >= 1 && (1..=32).contains(&top_k) && hidden >= 1 && hidden.is_multiple_of(8),
            "moe combine f32 extents rows={rows} top_k={top_k} hidden={hidden} (hidden must be a multiple of 8)"
        );
        no_overlap(&self.contributions, &self.y.0, "contributions", "y")?;
        no_overlap(&self.shared_out, &self.y.0, "shared_out", "y")?;
        routed_index_extent(rows, top_k)?;
        Ok((rows, top_k, hidden))
    }
}

/// The fused peer join: the routed sum comes from the peer GPU, the
/// shared-expert sigmoid gate and the residual add are local. The residual is
/// read and written in place.
pub struct MoeJoinRoutedResidual {
    /// `[rows, hidden]` routed sum produced by the peer (dense).
    pub routed_in: Tensor<bf16, 2>,
    /// `[rows, hidden]` shared-expert output (dense).
    pub shared_out: Tensor<bf16, 2>,
    /// `[rows, hidden]` rows the sigmoid gate dot product reads (dense).
    pub x: Tensor<bf16, 2>,
    /// `[hidden]` shared-expert sigmoid gate vector; absent is the ungated form.
    pub shared_expert_gate: Option<Tensor<bf16, 1>>,
    /// `[rows, hidden]` residual stream, updated in place.
    pub residual: Option<TensorMut<bf16, 2>>,
    /// `[rows, hidden]` FFN delta output.
    pub y_out: Option<TensorMut<bf16, 2>>,
}

impl MoeCombine {
    fn validate(&self) -> Result<(u32, u32, u32)> {
        let (rows, top_k) = (self.ids.shape[0], self.ids.shape[1]);
        self.ids.validate()?;
        ensure!(
            self.ids.shape == [rows, top_k] && self.ids.stride == [u64::from(top_k), 1],
            "moe combine ids must be dense [rows, top_k] (got {}x{})",
            self.ids.shape[0],
            self.ids.shape[1]
        );
        for t in [&self.final_active, &self.done] {
            t.validate()?;
            ensure!(
                t.shape == [rows, top_k] && t.stride == [u64::from(top_k), 1],
                "moe combine final_active/done must be dense [rows, top_k] (got {}x{})",
                t.shape[0],
                t.shape[1]
            );
        }
        let hidden = self.y.read().shape[1];
        self.y.read().validate()?;
        ensure!(
            self.y.read().shape == [rows, hidden] && self.y.read().stride == [u64::from(hidden), 1],
            "moe combine y must be dense [rows, hidden] (got {}x{})",
            self.y.read().shape[0],
            self.y.read().shape[1]
        );
        self.contributions.validate()?;
        ensure!(
            self.contributions.shape == [rows, top_k, hidden]
                && self.contributions.stride[2] == 1
                && self.contributions.stride[1] == u64::from(hidden)
                && self.contributions.stride[0] == u64::from(top_k) * u64::from(hidden),
            "moe combine contributions must be dense [rows, top_k, hidden]"
        );
        for (t, name) in [(&self.shared_out, "shared_out"), (&self.x, "x")] {
            t.validate()?;
            ensure!(
                t.shape == [rows, hidden] && t.stride == [u64::from(hidden), 1],
                "moe combine {name} must be dense [rows, hidden]"
            );
        }
        match (&self.shared_expert_gate, &self.scale) {
            (Some(gate), Some(scale)) => {
                scale.read().validate()?;
                ensure!(
                    scale.read().shape == [rows, 1] && scale.read().stride == [1, 1],
                    "moe combine scale must be a dense [rows, 1] buffer"
                );
                gate.validate()?;
                ensure!(
                    gate.shape == [hidden] && gate.stride == [1],
                    "moe combine shared gate must be dense [hidden]"
                );
                no_overlap(&self.y.0, &scale.0, "y", "scale")?;
            }
            (None, None) => {}
            (Some(_), None) | (None, Some(_)) => {
                anyhow::bail!("moe combine has partial shared gate/scale inputs")
            }
        }
        ensure!(
            (1..=32).contains(&top_k),
            "moe combine top_k {top_k} outside [1,32]"
        );
        no_overlap(&self.y.0, &self.ids, "y", "ids")?;
        no_overlap(&self.y.0, &self.final_active, "y", "final active")?;
        no_overlap(&self.y.0, &self.done, "y", "done")?;
        no_overlap(&self.y.0, &self.contributions, "y", "contributions")?;
        no_overlap(&self.y.0, &self.shared_out, "y", "shared_out")?;
        routed_index_extent(rows, top_k)?;
        Ok((rows, top_k, hidden))
    }
}

impl MoeCombineResidual {
    fn validate(&self) -> Result<(u32, u32, u32)> {
        let (rows, top_k) = (self.ids.shape[0], self.ids.shape[1]);
        self.ids.validate()?;
        ensure!(
            self.ids.shape == [rows, top_k] && self.ids.stride == [u64::from(top_k), 1],
            "moe combine_residual ids must be dense [rows, top_k] (got {}x{})",
            self.ids.shape[0],
            self.ids.shape[1]
        );
        for t in [&self.final_active, &self.done] {
            t.validate()?;
            ensure!(
                t.shape == [rows, top_k] && t.stride == [u64::from(top_k), 1],
                "moe combine_residual final_active/done must be dense [rows, top_k] (got {}x{})",
                t.shape[0],
                t.shape[1]
            );
        }
        ensure!(
            self.residual.is_some() != self.y_out.is_some(),
            "moe combine_residual requires exactly one residual or y_out output"
        );
        let Some(output) = self.residual.as_ref().or(self.y_out.as_ref()) else {
            anyhow::bail!("moe combine_residual requires one residual or y_out output");
        };
        let hidden = output.read().shape[1];
        for (output, name) in [(&self.residual, "residual"), (&self.y_out, "y_out")] {
            if let Some(output) = output {
                output.read().validate()?;
                ensure!(
                    output.read().shape == [rows, hidden]
                        && output.read().stride == [u64::from(hidden), 1],
                    "moe combine_residual {name} must be dense [rows, hidden] (got {}x{})",
                    output.read().shape[0],
                    output.read().shape[1]
                );
            }
        }
        self.contributions.validate()?;
        ensure!(
            self.contributions.shape == [rows, top_k, hidden]
                && self.contributions.stride[2] == 1
                && self.contributions.stride[1] == u64::from(hidden)
                && self.contributions.stride[0] == u64::from(top_k) * u64::from(hidden),
            "moe combine_residual contributions must be dense [rows, top_k, hidden]"
        );
        for (t, name) in [(&self.shared_out, "shared_out"), (&self.x, "x")] {
            t.validate()?;
            ensure!(
                t.shape == [rows, hidden] && t.stride == [u64::from(hidden), 1],
                "moe combine_residual {name} must be dense [rows, hidden]"
            );
        }
        if let Some(gate) = &self.shared_expert_gate {
            gate.validate()?;
            ensure!(
                gate.shape == [hidden] && gate.stride == [1],
                "moe combine_residual shared gate must be dense [hidden]"
            );
        }
        ensure!(
            (1..=32).contains(&top_k),
            "moe combine_residual top_k {top_k} outside [1,32]"
        );
        let output = output.read();
        if let Some(gate) = &self.shared_expert_gate {
            no_overlap(gate, &output, "gate", "output")?;
        }
        no_overlap(&output, &self.ids, "output", "ids")?;
        no_overlap(&output, &self.done, "output", "done")?;
        no_overlap(&output, &self.final_active, "output", "final active")?;
        no_overlap(&output, &self.contributions, "output", "contributions")?;
        no_overlap(&output, &self.shared_out, "output", "shared_out")?;
        no_overlap(&output, &self.x, "output", "x")?;
        routed_index_extent(rows, top_k)?;
        Ok((rows, top_k, hidden))
    }
}

impl MoeJoinRoutedResidual {
    fn validate(&self) -> Result<(u32, u32)> {
        ensure!(
            self.residual.is_some() != self.y_out.is_some(),
            "moe join_routed_residual requires exactly one residual or y_out output"
        );
        let Some(output) = self.residual.as_ref().or(self.y_out.as_ref()) else {
            anyhow::bail!("moe join_routed_residual requires one residual or y_out output");
        };
        let (rows, hidden) = (output.read().shape[0], output.read().shape[1]);
        for (output, name) in [(&self.residual, "residual"), (&self.y_out, "y_out")] {
            if let Some(output) = output {
                output.read().validate()?;
                ensure!(
                    output.read().shape == [rows, hidden]
                        && output.read().stride == [u64::from(hidden), 1],
                    "moe join_routed_residual {name} must be dense [rows, hidden] (got {}x{})",
                    output.read().shape[0],
                    output.read().shape[1]
                );
            }
        }
        for (t, name) in [
            (&self.routed_in, "routed_in"),
            (&self.shared_out, "shared_out"),
            (&self.x, "x"),
        ] {
            t.validate()?;
            ensure!(
                t.shape == [rows, hidden] && t.stride == [u64::from(hidden), 1],
                "moe join_routed_residual {name} must be dense [rows, hidden] (got {}x{})",
                t.shape[0],
                t.shape[1]
            );
        }
        if let Some(gate) = &self.shared_expert_gate {
            gate.validate()?;
            ensure!(
                gate.shape == [hidden] && gate.stride == [1],
                "moe join_routed_residual shared gate must be dense [hidden]"
            );
        }
        let output = output.read();
        if let Some(gate) = &self.shared_expert_gate {
            no_overlap(gate, &output, "gate", "output")?;
        }
        no_overlap(&output, &self.routed_in, "output", "routed_in")?;
        no_overlap(&output, &self.shared_out, "output", "shared_out")?;
        no_overlap(&output, &self.x, "output", "x")?;
        i32::try_from(rows)?;
        Ok((rows, hidden))
    }
}

impl MoeCombineRouted {
    fn validate(&self) -> Result<(u32, u32, u32)> {
        let (rows, top_k) = (self.ids.shape[0], self.ids.shape[1]);
        self.ids.validate()?;
        ensure!(
            self.ids.shape == [rows, top_k] && self.ids.stride == [u64::from(top_k), 1],
            "moe combine_routed ids must be dense [rows, top_k] (got {}x{})",
            self.ids.shape[0],
            self.ids.shape[1]
        );
        for t in [&self.final_active, &self.done] {
            t.validate()?;
            ensure!(
                t.shape == [rows, top_k] && t.stride == [u64::from(top_k), 1],
                "moe combine_routed final_active/done must be dense [rows, top_k] (got {}x{})",
                t.shape[0],
                t.shape[1]
            );
        }
        let hidden = self.routed_out.read().shape[1];
        self.routed_out.read().validate()?;
        ensure!(
            self.routed_out.read().shape == [rows, hidden]
                && self.routed_out.read().stride == [u64::from(hidden), 1],
            "moe combine_routed routed_out must be dense [rows, hidden] (got {}x{})",
            self.routed_out.read().shape[0],
            self.routed_out.read().shape[1]
        );
        self.contributions.validate()?;
        ensure!(
            self.contributions.shape == [rows, top_k, hidden]
                && self.contributions.stride[2] == 1
                && self.contributions.stride[1] == u64::from(hidden)
                && self.contributions.stride[0] == u64::from(top_k) * u64::from(hidden),
            "moe combine_routed contributions must be dense [rows, top_k, hidden]"
        );
        ensure!(
            (1..=32).contains(&top_k),
            "moe combine_routed top_k {top_k} outside [1,32]"
        );
        let out = &self.routed_out.0;
        no_overlap(&self.ids, out, "ids", "routed output")?;
        no_overlap(&self.final_active, out, "final active", "routed output")?;
        no_overlap(&self.done, out, "done", "routed output")?;
        no_overlap(&self.contributions, out, "contributions", "routed output")?;
        routed_index_extent(rows, top_k)?;
        Ok((rows, top_k, hidden))
    }
}

impl MoeJoinRouted {
    fn validate(&self) -> Result<(u32, u32)> {
        let (rows, hidden) = (self.routed_in.shape[0], self.routed_in.shape[1]);
        for (t, name) in [
            (&self.routed_in, "routed_in"),
            (&self.shared_out, "shared_out"),
            (&self.y.read(), "y"),
        ] {
            t.validate()?;
            ensure!(
                t.shape == [rows, hidden] && t.stride == [u64::from(hidden), 1],
                "moe join_routed {name} must be dense [rows, hidden] (got {}x{})",
                t.shape[0],
                t.shape[1]
            );
        }
        if let Some(scale) = &self.scale {
            scale.validate()?;
            ensure!(
                scale.shape == [rows, 1] && scale.stride == [1, 1],
                "moe join_routed scale must be a dense [rows, 1] buffer"
            );
            no_overlap(scale, &self.y.0, "scale", "join output")?;
        }
        no_overlap(&self.routed_in, &self.y.0, "routed input", "join output")?;
        no_overlap(&self.shared_out, &self.y.0, "shared output", "join output")?;
        i32::try_from(rows)?;
        Ok((rows, hidden))
    }
}

impl CombineOps {
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        Self::for_decode(ctx, false)
    }

    #[cfg(test)]
    pub(crate) fn is_physical_half(&self) -> bool {
        self.physical_half
    }

    pub(crate) fn for_decode(ctx: &Arc<CudaContext>, physical_half: bool) -> Result<Self> {
        let module = cubin::module(ctx, "moe_combine")?;
        #[cfg(feature = "cuda")]
        let arch = DeviceArchitecture::Cuda(cubin::capability(ctx)?);
        #[cfg(feature = "rocm")]
        let arch = DeviceArchitecture::Hip(ctx.architecture().to_owned());
        let prefill_half = combine_prefill_half_symbol(&arch)
            .map(|symbol| module.load_function(symbol))
            .transpose()?;
        let decode = |name: &str| {
            if physical_half {
                module.load_function(&format!("{name}_fp16"))
            } else {
                module.load_function(name)
            }
        };
        Ok(Self {
            physical_half,
            fp16_fault: fp16_fault(ctx, &module, "MoE combine")?,
            prefill_half,
            shared_scale: decode("moe_shared_scale")?,
            combine: module.load_function("moe_combine")?,
            combine_ungated: module.load_function("moe_combine_ungated")?,
            combine_accum: module.load_function("moe_combine_accum")?,
            combine_bf16: module.load_function("moe_combine_bf16")?,
            combine_routed: decode("moe_combine_routed")?,
            combine_routed_vector: decode("moe_combine_routed_vector")?,
            join_routed: module.load_function("moe_join_routed")?,
            combine_residual: decode("moe_combine_residual")?,
            combine_residual_scalar: decode("moe_combine_residual_scalar")?,
            join_routed_residual: decode("moe_join_routed_residual")?,
            join_routed_residual_scalar: decode("moe_join_routed_residual_scalar")?,
        })
    }

    pub fn shared_scale(
        &self,
        stream: &Arc<CudaStream>,
        x: Tensor<bf16, 2>,
        shared_expert_gate: Tensor<bf16, 1>,
        scale: &mut TensorMut<bf16, 2>,
    ) -> Result<()> {
        let rows = x.shape[0];
        let hidden = x.shape[1];
        x.validate()?;
        shared_expert_gate.validate()?;
        scale.read().validate()?;
        ensure!(
            x.stride[1] == 1
                && shared_expert_gate.shape == [hidden]
                && shared_expert_gate.stride == [1]
                && scale.read().shape == [rows, 1]
                && scale.read().stride == [1, 1],
            "moe combine shared_scale layout mismatch (rows {rows}, hidden {hidden})"
        );
        i32::try_from(rows)?;
        i64::try_from(x.stride[0])?;
        no_overlap(&x, &scale.0, "x", "scale")?;
        no_overlap(&shared_expert_gate, &scale.0, "gate", "scale")?;
        // SAFETY: the validated row, gate and scale views cover every launched row and hidden value.
        self.maybe_fp16_fault(self.physical_half, stream, || unsafe {
            stream
                .launch_builder(&self.shared_scale)
                .arg(&x.ptr)
                .arg(&shared_expert_gate.ptr)
                .arg(&scale.0.ptr)
                .arg(&(rows as i32))
                .arg(&(hidden as i64))
                .arg(&(x.stride[0] as i64))
                .launch(grid(rows as usize, 256))?;
            Ok(())
        })
    }

    fn maybe_fp16_fault(
        &self,
        checked: bool,
        stream: &Arc<CudaStream>,
        f: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        if checked {
            run_fp16_fault(&self.fp16_fault, stream, f)
        } else {
            f()
        }
    }

    pub fn combine_bf16(&self, stream: &Arc<CudaStream>, input: &MoeCombine) -> Result<()> {
        ensure!(
            !self.physical_half,
            "combine_bf16 requires BF16 activation words"
        );
        let (rows, top_k, hidden) = input.validate()?;
        ensure!(
            input.shared_expert_gate.is_none() && input.scale.is_none(),
            "BF16 combine requires an ungated shared expert"
        );
        run_fp16_fault(&self.fp16_fault, stream, || unsafe {
            stream
                .launch_builder(&self.combine_bf16)
                .arg(&input.contributions.ptr)
                .arg(&input.shared_out.ptr)
                .arg(&input.ids.ptr)
                .arg(&input.done.ptr)
                .arg(&input.final_active.ptr)
                .arg(&input.y.0.ptr)
                .arg(&(rows as i32))
                .arg(&(top_k as i32))
                .arg(&(hidden as i64))
                .launch(grid(rows as usize, 256))?;
            Ok(())
        })
    }

    pub fn combine(&self, stream: &Arc<CudaStream>, input: &MoeCombine) -> Result<()> {
        ensure!(
            !self.physical_half,
            "combine requires BF16 activation words"
        );
        let (rows, top_k, hidden) = input.validate()?;
        // SAFETY: all validated views cover rows*top_k choices and rows*hidden output values.
        if let (Some(_), Some(scale)) = (&input.shared_expert_gate, &input.scale) {
            unsafe {
                stream
                    .launch_builder(&self.combine)
                    .arg(&input.contributions.ptr)
                    .arg(&input.shared_out.ptr)
                    .arg(&scale.read().ptr)
                    .arg(&input.ids.ptr)
                    .arg(&input.done.ptr)
                    .arg(&input.final_active.ptr)
                    .arg(&input.y.0.ptr)
                    .arg(&(rows as i32))
                    .arg(&(top_k as i32))
                    .arg(&(hidden as i64))
                    .launch(grid(rows as usize, 256))?;
            }
        } else {
            ensure!(
                input.shared_expert_gate.is_none() && input.scale.is_none(),
                "moe ungated combine has partial gate/scale inputs"
            );
            unsafe {
                stream
                    .launch_builder(&self.combine_ungated)
                    .arg(&input.contributions.ptr)
                    .arg(&input.shared_out.ptr)
                    .arg(&input.ids.ptr)
                    .arg(&input.done.ptr)
                    .arg(&input.final_active.ptr)
                    .arg(&input.y.0.ptr)
                    .arg(&(rows as i32))
                    .arg(&(top_k as i32))
                    .arg(&(hidden as i64))
                    .launch(grid(rows as usize, 256))?;
            }
        }
        Ok(())
    }

    /// The FP32-accumulated combine: per-choice BF16 contributions plus one
    /// weight-1 shared row, one BF16 round at the output (the DeepSeek-V4.1
    /// model definition MoE.forward accumulator).
    pub fn combine_accum(&self, stream: &Arc<CudaStream>, input: &MoeCombineAccum) -> Result<()> {
        ensure!(
            !self.physical_half,
            "combine_accum requires BF16 activation words"
        );
        let (rows, top_k, hidden) = input.validate()?;
        let (kernel, mode, checked) = match input.accumulator {
            Accumulator::Fp32 => (&self.combine_accum, 1i32, false),
            Accumulator::SharedPrefill(dtype) => match (&self.prefill_half, dtype) {
                (Some(kernel), safetensors::Dtype::BF16) => (kernel, 0, true),
                (Some(kernel), safetensors::Dtype::F16) => (kernel, 1, true),
                (None, safetensors::Dtype::BF16) => (&self.combine_accum, 1, false),
                _ => anyhow::bail!("unsupported routed prefill contribution dtype {dtype:?}"),
            },
            #[cfg(test)]
            Accumulator::Bf16 => (&self.combine_accum, 0i32, false),
        };
        // SAFETY: validated views cover rows*top_k contributions and rows*hidden outputs.
        self.maybe_fp16_fault(checked, stream, || unsafe {
            stream
                .launch_builder(kernel)
                .arg(&input.contributions.ptr)
                .arg(&input.shared_out.ptr)
                .arg(&input.y.0.ptr)
                .arg(&(rows as i32))
                .arg(&(top_k as i32))
                .arg(&(hidden as i64))
                .arg(&mode)
                .launch(grid(rows as usize, 256))?;
            Ok(())
        })
    }

    pub fn combine_routed(&self, stream: &Arc<CudaStream>, input: &MoeCombineRouted) -> Result<()> {
        self.launch_combine_routed(stream, input, &self.combine_routed)
    }

    pub fn combine_routed_prefill(
        &self,
        stream: &Arc<CudaStream>,
        input: &MoeCombineRouted,
    ) -> Result<()> {
        let kernel = if input.routed_out.read().shape[1].is_multiple_of(8) {
            &self.combine_routed_vector
        } else {
            &self.combine_routed
        };
        self.launch_combine_routed(stream, input, kernel)
    }

    fn launch_combine_routed(
        &self,
        stream: &Arc<CudaStream>,
        input: &MoeCombineRouted,
        kernel: &CudaFunction,
    ) -> Result<()> {
        let (rows, top_k, hidden) = input.validate()?;
        // SAFETY: all validated views cover rows*top_k choices and rows*hidden output values.
        self.maybe_fp16_fault(self.physical_half, stream, || unsafe {
            stream
                .launch_builder(kernel)
                .arg(&input.contributions.ptr)
                .arg(&input.ids.ptr)
                .arg(&input.done.ptr)
                .arg(&input.final_active.ptr)
                .arg(&input.routed_out.0.ptr)
                .arg(&(rows as i32))
                .arg(&(top_k as i32))
                .arg(&(hidden as i64))
                .launch(grid(rows as usize, 256))?;
            Ok(())
        })
    }

    /// The fused combine: the routed sum, the shared-expert sigmoid gate and
    /// one output boundary in one launch.
    pub fn combine_residual(
        &self,
        stream: &Arc<CudaStream>,
        input: &MoeCombineResidual,
        hidden_blocks: u32,
    ) -> Result<()> {
        let (rows, top_k, hidden) = input.validate()?;
        let max_blocks = hidden.div_ceil(256);
        ensure!(
            hidden_blocks > 0
                && hidden_blocks <= max_blocks
                && u64::from(rows) * u64::from(hidden_blocks) <= i32::MAX as u64,
            "moe combine_residual grid requires 1..={max_blocks} hidden blocks and rows * hidden blocks <= i32::MAX (rows={rows}, hidden_blocks={hidden_blocks})"
        );
        // The 16-byte group path needs hidden % 8 == 0, one hidden block and
        // the in-place residual output; every other form uses the scalar entry.
        let vectorized = hidden_blocks == 1 && hidden % 8 == 0 && input.y_out.is_none();
        let seg = input
            .shared_expert_gate
            .as_ref()
            .map_or(0u64, |gate| gate.ptr);
        let x_stride = input.x.stride[0];
        let residual_ptr = input
            .residual
            .as_ref()
            .map_or(0u64, |residual| residual.0.ptr);
        let y_out_ptr = input.y_out.as_ref().map_or(0u64, |y| y.0.ptr);
        // SAFETY: the validated views cover rows*top_k choices, rows*hidden
        // shared/output values and the hidden gate vector.
        if vectorized {
            // SAFETY: the validated views cover rows*top_k choices and
            // rows*hidden shared/residual values.
            self.maybe_fp16_fault(self.physical_half, stream, || unsafe {
                stream
                    .launch_builder(&self.combine_residual)
                    .arg(&input.contributions.ptr)
                    .arg(&input.shared_out.ptr)
                    .arg(&seg)
                    .arg(&input.x.ptr)
                    .arg(&(x_stride as i64))
                    .arg(&input.ids.ptr)
                    .arg(&input.done.ptr)
                    .arg(&input.final_active.ptr)
                    .arg(&residual_ptr)
                    .arg(&(rows as i32))
                    .arg(&(top_k as i32))
                    .arg(&(hidden as i64))
                    .launch(grid(rows as usize, 256))?;
                Ok(())
            })
        } else {
            // SAFETY: the validated views cover rows*top_k choices and
            // rows*hidden shared/output values.
            self.maybe_fp16_fault(self.physical_half, stream, || unsafe {
                stream
                    .launch_builder(&self.combine_residual_scalar)
                    .arg(&input.contributions.ptr)
                    .arg(&input.shared_out.ptr)
                    .arg(&seg)
                    .arg(&input.x.ptr)
                    .arg(&(x_stride as i64))
                    .arg(&input.ids.ptr)
                    .arg(&input.done.ptr)
                    .arg(&input.final_active.ptr)
                    .arg(&residual_ptr)
                    .arg(&y_out_ptr)
                    .arg(&(rows as i32))
                    .arg(&(top_k as i32))
                    .arg(&(hidden as i64))
                    .arg(&(hidden_blocks as i32))
                    .launch(grid(rows as usize * hidden_blocks as usize, 256))?;
                Ok(())
            })
        }
    }

    /// The fused peer join: the routed sum comes from the peer GPU; the
    /// shared-expert sigmoid gate and one output boundary are local.
    pub fn join_routed_residual(
        &self,
        stream: &Arc<CudaStream>,
        input: &MoeJoinRoutedResidual,
        hidden_blocks: u32,
    ) -> Result<()> {
        let (rows, hidden) = input.validate()?;
        let max_blocks = hidden.div_ceil(256);
        ensure!(
            hidden_blocks > 0
                && hidden_blocks <= max_blocks
                && u64::from(rows) * u64::from(hidden_blocks) <= i32::MAX as u64,
            "moe join_routed_residual grid requires 1..={max_blocks} hidden blocks and rows * hidden blocks <= i32::MAX (rows={rows}, hidden_blocks={hidden_blocks})"
        );
        // The 16-byte group path needs hidden % 8 == 0, one hidden block and
        // the in-place residual output; every other form uses the scalar entry.
        let vectorized = hidden_blocks == 1 && hidden % 8 == 0 && input.y_out.is_none();
        let seg = input
            .shared_expert_gate
            .as_ref()
            .map_or(0u64, |gate| gate.ptr);
        let x_stride = input.x.stride[0];
        let residual_ptr = input
            .residual
            .as_ref()
            .map_or(0u64, |residual| residual.0.ptr);
        let y_out_ptr = input.y_out.as_ref().map_or(0u64, |y| y.0.ptr);
        // SAFETY: the validated views cover rows*hidden routed, shared/output
        // values and the hidden gate vector.
        if vectorized {
            // SAFETY: the validated views cover rows*hidden routed, shared
            // and residual values.
            self.maybe_fp16_fault(self.physical_half, stream, || unsafe {
                stream
                    .launch_builder(&self.join_routed_residual)
                    .arg(&input.routed_in.ptr)
                    .arg(&input.shared_out.ptr)
                    .arg(&seg)
                    .arg(&input.x.ptr)
                    .arg(&(x_stride as i64))
                    .arg(&residual_ptr)
                    .arg(&(rows as i32))
                    .arg(&(hidden as i64))
                    .launch(grid(rows as usize, 256))?;
                Ok(())
            })
        } else {
            // SAFETY: the validated views cover rows*hidden routed, shared
            // and output values.
            self.maybe_fp16_fault(self.physical_half, stream, || unsafe {
                stream
                    .launch_builder(&self.join_routed_residual_scalar)
                    .arg(&input.routed_in.ptr)
                    .arg(&input.shared_out.ptr)
                    .arg(&seg)
                    .arg(&input.x.ptr)
                    .arg(&(x_stride as i64))
                    .arg(&residual_ptr)
                    .arg(&y_out_ptr)
                    .arg(&(rows as i32))
                    .arg(&(hidden as i64))
                    .arg(&(hidden_blocks as i32))
                    .launch(grid(rows as usize * hidden_blocks as usize, 256))?;
                Ok(())
            })
        }
    }

    pub fn join_routed(&self, stream: &Arc<CudaStream>, input: &MoeJoinRouted) -> Result<()> {
        ensure!(
            !self.physical_half,
            "join_routed requires BF16 activation words"
        );
        let (rows, hidden) = input.validate()?;
        let scale_ptr = input.scale.as_ref().map_or(0u64, |s| s.ptr);
        // SAFETY: all validated views cover rows*hidden values and optional rows scale values.
        unsafe {
            stream
                .launch_builder(&self.join_routed)
                .arg(&input.routed_in.ptr)
                .arg(&input.shared_out.ptr)
                .arg(&scale_ptr)
                .arg(&input.y.0.ptr)
                .arg(&(rows as i32))
                .arg(&(hidden as i64))
                .launch(grid(rows as usize, 256))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
