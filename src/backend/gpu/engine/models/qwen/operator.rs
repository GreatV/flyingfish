use super::{all_layers, debug_name, norm_mode};
use crate::backend::gpu::DevicePtr;
use crate::backend::gpu::LaunchConfig;
use crate::backend::gpu::contracts::RowDomain;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::ops::common::ResidualRmsCapture;
use crate::backend::gpu::ops::common::ResidualRmsInput;
use crate::backend::gpu::ops::common::RmsMode;
use crate::backend::gpu::ops::common::RmsOptions;
use crate::backend::gpu::ops::linear::BoundFfn;
use crate::backend::gpu::ops::linear::LinearWeightRef;
use crate::format::checkpoint::manifest::glm5_next;
use crate::plan::op_contract::ExecutionPhase;

use super::*;

pub(super) fn should_launch_embed(preloaded_embed: bool, has_table: bool) -> Result<bool> {
    if preloaded_embed {
        return Ok(false);
    }
    ensure!(has_table, "embedding table is empty");
    Ok(true)
}

impl Engine {
    pub(in crate::backend::gpu::engine) fn qwen_operator(
        &mut self,
        op: crate::backend::Operator,
        i: usize,
        step: crate::backend::Step<'_>,
        trace: &mut Option<Target<'_>>,
    ) -> Result<()> {
        use crate::backend::Operator as O;
        if matches!(op, O::Head)
            && self.model_spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2
        {
            if let Some(t) = trace.as_mut() {
                self.snapshot(
                    t.trace,
                    format!("{}.norm", t.prefix),
                    &self.work.n,
                    t.skip,
                    step.rows,
                    self.config.hidden_size,
                )?;
            }
            self.finish_embedding(step.rows, step.head != crate::backend::Head::None)?;
            if let Some(t) = trace.as_mut() {
                self.snapshot(
                    t.trace,
                    format!("{}.projected", t.prefix),
                    &self.work.gu,
                    t.skip,
                    step.rows,
                    768,
                )?;
            }
            return Ok(());
        }
        match op {
            O::Embed => self.op_embed(step, trace)?,
            O::Norm => self.op_norm(i, step, trace)?,
            O::PostNorm | O::NextNorm => self.op_post_norm(op, i, step, trace)?,
            O::GateUp => self.op_gate_up(i, step, trace)?,
            O::Activate => self.op_activate(i, step, trace)?,
            O::Down => self.op_down(i, step, trace)?,
            O::Head => self.op_head(step, trace)?,
            _ => anyhow::bail!("operator {op:?} is not a Q38 common stage"),
        }
        Ok(())
    }

    fn op_embed(
        &mut self,
        step: crate::backend::Step<'_>,
        trace: &mut Option<Target<'_>>,
    ) -> Result<()> {
        let q = self.qwen.as_mut().context("Q38 runtime missing")?;
        let gemma = matches!(
            self.model_spec.architecture,
            crate::model_spec::Architecture::Gemma4
                | crate::model_spec::Architecture::EmbeddingGemma2
        );
        let s = &self.device.stream;
        let w = &mut self.work;
        let rows = step.rows;
        let h = self.model_spec.hidden as usize;
        let phase = if step.input == crate::backend::Input::Token {
            ExecutionPhase::Decode
        } else {
            ExecutionPhase::Prefill
        };
        let linear_rows = q.linear_rows(rows as u32, phase)? as usize;
        let domain = RowDomain {
            meta: self.state.seq_ref(s)?,
            row_base: 0,
            row_capacity: rows as u32,
        };
        q.select_positions(s, domain.meta, self.workspace_rows)?;
        let ids = if step.input == crate::backend::Input::Token {
            &w.token
        } else {
            &w.ids
        };
        #[cfg(feature = "cuda")]
        let preloaded_embed = q.embed_source.is_some() && step.input == crate::backend::Input::Ids;
        #[cfg(not(feature = "cuda"))]
        let preloaded_embed = false;
        if should_launch_embed(preloaded_embed, !self.weights.embedding().is_empty())? {
            unsafe {
                if gemma {
                    let scale = bf16::from_f32((h as f32).sqrt()).to_f32();
                    let null = 0u64;
                    s.launch_builder(
                        &q.gemma
                            .as_ref()
                            .context("Gemma 4 operations missing")?
                            .scaled_embed,
                    )
                    .arg(self.weights.embedding())
                    .arg(ids)
                    .arg(&null)
                    .arg(&mut w.x)
                    .arg(&null)
                    .arg(&(rows as i32))
                    .arg(&(h as i32))
                    .arg(&scale)
                    .arg(self.weights.embedding())
                    .arg(&0i32)
                    .arg(&0i32)
                    .launch(flat(rows * h))?;
                } else {
                    s.launch_builder(&self.ops.embed)
                        .arg(self.weights.embedding())
                        .arg(ids)
                        .arg(&mut w.x)
                        .arg(&(rows as i32))
                        .arg(&(h as i32))
                        .launch(flat(rows * h))?;
                }
            }
        }
        // Haru's two audio streams meet the token embeddings before another operator
        // reads the rows.
        #[cfg(feature = "cuda")]
        if let Some(haru) = q.haru.as_mut() {
            let mut x = w.x.slice_mut(..rows * h);
            haru.add_streams(
                &self.ops.residual,
                &mut x,
                rows,
                step.input == crate::backend::Input::Token,
            )?;
        }
        if step.input == crate::backend::Input::Ids
            && let Some(images) = &self.images
        {
            images.splice(
                s,
                self.position,
                &mut TensorMut(matrix(&w.x, s, 0, rows, h)?),
            )?;
        }
        trace_value(trace, s, "embed", &w.x, rows, h)?;
        if gemma && let Some(width) = self.model_spec.per_layer_input {
            let ops = q.gemma.as_mut().context("Gemma 4 operations missing")?;
            let ple = ops
                .ple
                .as_mut()
                .context("per-layer input bindings missing")?;
            let depth = self.model_spec.layers.len();
            let width = width as usize;
            self.blas.linear_typed(
                phase,
                LinearWeightRef::Bf16(ple.projection),
                matrix(&w.x, s, 0, linear_rows, h)?,
                &mut TensorMut(matrix(&w.gu, s, 0, linear_rows, depth * width)?),
            )?;
            let identity_scale = bf16::from_f32((width as f32).sqrt()).to_f32();
            let context_scale = bf16::from_f32(1.0 / (h as f32).sqrt()).to_f32();
            let combine_scale = bf16::from_f32(std::f32::consts::FRAC_1_SQRT_2).to_f32();
            let table_ptr = ple.table.as_ref().map_or(0, |table| table.ptr);
            unsafe {
                if self.model_spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2
                {
                    s.launch_builder(&ple.combine)
                        .arg(&w.gu)
                        .arg(&ple.norm.ptr)
                        .arg(&mut ple.inputs)
                        .arg(&(linear_rows as i32))
                        .arg(&(depth as i32))
                        .arg(&(width as i32))
                        .arg(&context_scale)
                        .arg(&self.model_spec.rms_eps)
                        .launch(LaunchConfig {
                            grid_dim: ((linear_rows * depth) as u32, 1, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                } else {
                    s.launch_builder(&ple.combine)
                        .arg(ids)
                        .arg(&table_ptr)
                        .arg(&w.gu)
                        .arg(&ple.norm.ptr)
                        .arg(&mut ple.inputs)
                        .arg(&(linear_rows as i32))
                        .arg(&(depth as i32))
                        .arg(&(width as i32))
                        .arg(&identity_scale)
                        .arg(&context_scale)
                        .arg(&combine_scale)
                        .arg(&self.model_spec.rms_eps)
                        .launch(LaunchConfig {
                            grid_dim: ((linear_rows * depth) as u32, 1, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
            }
        }
        Ok(())
    }

    fn fuse_next_norm(&self, step: crate::backend::Step<'_>, trace: &Option<Target<'_>>) -> bool {
        step.rows > 16
            && self.qwen.as_ref().is_some_and(|q| q.split_nvfp4)
            && self.model_spec.hidden == 5120
            && matches!(norm_mode(&self.model_spec), RmsMode::ZeroCentered)
            && step.input == crate::backend::Input::Ids
            && step.head == Head::Last
            && matches!(step.mask, crate::backend::Mask::Causal)
            && trace.is_none()
            && self.images.is_none()
            && self.hidden_capture.is_none()
            && self.spec.is_none()
    }

    fn op_norm(
        &mut self,
        i: usize,
        step: crate::backend::Step<'_>,
        trace: &mut Option<Target<'_>>,
    ) -> Result<()> {
        if i > 0 && self.fuse_next_norm(step, trace) {
            return Ok(());
        }
        let q = self.qwen.as_mut().context("Q38 runtime missing")?;
        let flint = self.model_spec.architecture == crate::model_spec::Architecture::Flint;
        let layer = &q.layers[i];
        let s = &self.device.stream;
        let w = &mut self.work;
        let rows = step.rows;
        let h = self.model_spec.hidden as usize;
        let domain = RowDomain {
            meta: self.state.seq_ref(s)?,
            row_base: 0,
            row_capacity: rows as u32,
        };
        if self.model_spec.architecture == crate::model_spec::Architecture::Glm5Next {
            q.common.norm.rms_with(
                s,
                domain,
                heads(&w.x, s, 0, rows, 1, h as u32)?,
                layer.input_norm,
                &mut TensorMut(heads(&w.n, s, 0, rows, 1, h as u32)?),
                RmsOptions {
                    mode: RmsMode::Standard,
                    eps: self.model_spec.rms_eps,
                },
            )?;
            if all_layers(trace) || i == self.trace_layer {
                let name = debug_name(trace, i, "norm1");
                trace_value(trace, s, &name, &w.n, rows, h)?;
            }
            return Ok(());
        }
        if i == 0
            || (!q.layers[i - 1].produces_next_norm
                && !flint
                && ((self.model_spec.moe.is_some()
                    && !self.qwen_device_prefix
                    && step.input == crate::backend::Input::Ids)
                    || !self
                        .hidden_capture
                        .as_ref()
                        .is_some_and(|capture| capture.layer_slots[i - 1].is_some())))
        {
            q.common.norm.rms_with(
                s,
                domain,
                heads(&w.x, s, 0, rows, 1, h as u32)?,
                layer.input_norm,
                &mut TensorMut(heads(&w.n, s, 0, rows, 1, h as u32)?),
                RmsOptions {
                    mode: norm_mode(&self.model_spec),
                    eps: self.model_spec.rms_eps,
                },
            )?;
        }
        if all_layers(trace) || i == self.trace_layer {
            let name = debug_name(trace, i, "norm1");
            trace_value(trace, s, &name, &w.n, rows, h)?;
        }
        Ok(())
    }

    fn op_post_norm(
        &mut self,
        op: crate::backend::Operator,
        i: usize,
        step: crate::backend::Step<'_>,
        trace: &mut Option<Target<'_>>,
    ) -> Result<()> {
        use crate::backend::Operator as O;
        let fuse_next = matches!(op, O::NextNorm) && self.fuse_next_norm(step, trace);
        let q = self.qwen.as_mut().context("Q38 runtime missing")?;
        let gemma = matches!(
            self.model_spec.architecture,
            crate::model_spec::Architecture::Gemma4
                | crate::model_spec::Architecture::EmbeddingGemma2
        );
        let layer = &q.layers[i];
        let s = &self.device.stream;
        let w = &mut self.work;
        let rows = step.rows;
        let h = self.model_spec.hidden as usize;
        let domain = RowDomain {
            meta: self.state.seq_ref(s)?,
            row_base: 0,
            row_capacity: rows as u32,
        };
        if self.model_spec.architecture == crate::model_spec::Architecture::Glm5Next {
            if matches!(op, O::PostNorm) {
                q.common.norm.rms_with(
                    s,
                    domain,
                    heads(&w.x, s, 0, rows, 1, h as u32)?,
                    layer.post_norm,
                    &mut TensorMut(heads(&w.n, s, 0, rows, 1, h as u32)?),
                    RmsOptions {
                        mode: RmsMode::Standard,
                        eps: self.model_spec.rms_eps,
                    },
                )?;
                if all_layers(trace) || i == self.trace_layer {
                    let name = debug_name(trace, i, "norm2");
                    trace_value(trace, s, &name, &w.n, rows, h)?;
                }
            }
            return Ok(());
        }
        if gemma && matches!(op, O::NextNorm) {
            if self.model_spec.per_layer_input.is_none() {
                let next_norm = if let Some(next) = q.layers.get(i + 1) {
                    next.input_norm
                } else {
                    vector(self.weights.norm.as_ref().context("final norm missing")?, s)?
                };
                let layer = &q.layers[i];
                let ops = q.gemma.as_ref().context("Gemma operations missing")?;
                super::gemma_branch_add_launch(
                    s,
                    ops,
                    super::GemmaBranchAddArgs {
                        x: &mut w.x,
                        b: &w.out,
                        wb: layer.post_ffn_norm.context("post-FFN norm missing")?.ptr,
                        scalar: layer.layer_scalar.context("layer scalar missing")?.ptr,
                        wn: next_norm.ptr,
                        n: &mut w.n,
                        rows,
                        width: h,
                        eps: self.model_spec.rms_eps,
                    },
                )?;
            }
            if trace.is_some() {
                let name = if all_layers(trace) {
                    i.to_string()
                } else {
                    format!("layer.{i}")
                };
                trace_value(trace, s, &name, &w.x, rows, h)?;
            }
            return Ok(());
        }
        let weight = if matches!(op, O::PostNorm) {
            Some(layer.post_norm)
        } else if fuse_next {
            q.layers.get(i + 1).map(|next| next.input_norm)
        } else {
            None
        };
        if let Some(weight) = weight {
            if gemma {
                let ops = q.gemma.as_ref().context("Gemma 4 operations missing")?;
                let null = 0u64;
                super::gemma_branch_add_launch(
                    s,
                    ops,
                    super::GemmaBranchAddArgs {
                        x: &mut w.x,
                        b: &w.out,
                        wb: layer.post_norm.ptr,
                        scalar: null,
                        wn: layer.pre_ffn_norm.context("pre-FFN norm missing")?.ptr,
                        n: &mut w.n,
                        rows,
                        width: h,
                        eps: self.model_spec.rms_eps,
                    },
                )?;
            } else {
                let mode = norm_mode(&self.model_spec);
                if matches!(mode, RmsMode::Standard) {
                    self.ops.rms_add_fp32_with(
                        s,
                        domain,
                        ResidualRmsInput {
                            x: &mut TensorMut(heads(&w.x, s, 0, rows, 1, h as u32)?),
                            residual: heads(&w.out, s, 0, rows, 1, h as u32)?,
                            weight,
                        },
                        &mut TensorMut(heads(&w.n, s, 0, rows, 1, h as u32)?),
                        self.model_spec.rms_eps,
                    )?;
                } else {
                    q.common.norm.rms_add_with(
                        s,
                        domain,
                        ResidualRmsInput {
                            x: &mut TensorMut(heads(&w.x, s, 0, rows, 1, h as u32)?),
                            residual: heads(&w.out, s, 0, rows, 1, h as u32)?,
                            weight,
                        },
                        &mut TensorMut(heads(&w.n, s, 0, rows, 1, h as u32)?),
                        RmsOptions {
                            mode,
                            eps: self.model_spec.rms_eps,
                        },
                    )?;
                }
            }
            if trace.is_some() && (all_layers(trace) || i == self.trace_layer) {
                let name = debug_name(trace, i, "post_attention");
                trace_value(trace, s, &name, &w.x, rows, h)?;
                let name = debug_name(trace, i, "norm2");
                trace_value(trace, s, &name, &w.n, rows, h)?;
            }
        } else {
            let fused_moe_residual = matches!(layer.ffn, BoundFfn::Moe { .. })
                && matches!(norm_mode(&self.model_spec), RmsMode::ZeroCentered);
            if let Some(capture) = &mut self.hidden_capture
                && let Some(slot) = capture.layer_slots[i]
            {
                let weight = if let Some(next) = q.layers.get(i + 1) {
                    next.input_norm
                } else {
                    vector(
                        self.weights
                            .norm
                            .as_ref()
                            .context("weighted final norm missing")?,
                        s,
                    )?
                };
                if fused_moe_residual {
                    q.common.norm.rms_with(
                        s,
                        domain,
                        heads(&w.x, s, 0, rows, 1, h as u32)?,
                        weight,
                        &mut TensorMut(heads(&w.n, s, 0, rows, 1, h as u32)?),
                        RmsOptions {
                            mode: norm_mode(&self.model_spec),
                            eps: self.model_spec.rms_eps,
                        },
                    )?;
                    let rect = crate::backend::gpu::copy::Rect {
                        rows,
                        width: h,
                        src_pitch: h,
                        src_col: 0,
                        dst_pitch: capture.width,
                        dst_col: slot as usize * h,
                    };
                    crate::backend::gpu::copy::columns(
                        s,
                        &w.x,
                        &mut capture.values.slice_mut(..),
                        rect,
                    )?;
                } else {
                    self.ops.add_rmsnorm_capture(
                        s,
                        Some(domain),
                        ResidualRmsCapture {
                            input: ResidualRmsInput {
                                x: &mut TensorMut(heads(&w.x, s, 0, rows, 1, h as u32)?),
                                residual: heads(&w.out, s, 0, rows, 1, h as u32)?,
                                weight,
                            },
                            capture: &mut TensorMut(view(
                                &capture.values,
                                s,
                                0,
                                [rows as u32, capture.taps as u32, h as u32],
                                [capture.width as u64, h as u64, 1],
                            )?),
                            slot,
                        },
                        &mut TensorMut(heads(&w.n, s, 0, rows, 1, h as u32)?),
                        RmsOptions {
                            mode: norm_mode(&self.model_spec),
                            eps: self.model_spec.rms_eps,
                        },
                    )?;
                }
            } else {
                let down_residual_fused = !gemma
                    && !fused_moe_residual
                    && trace.is_none()
                    && self.hidden_capture.is_none()
                    && matches!(norm_mode(&self.model_spec), RmsMode::ZeroCentered)
                    && {
                        let phase = if step.input == crate::backend::Input::Token {
                            ExecutionPhase::Decode
                        } else {
                            ExecutionPhase::Prefill
                        };
                        let linear_rows = q.linear_rows(rows as u32, phase)? as usize;
                        #[cfg(feature = "cuda")]
                        let quant_rows = crate::generate::prefill::quant_linear_rows(
                            &self.model_spec.linear_format,
                            rows,
                            linear_rows,
                            self.blas.direct_quant_rows(),
                            || Ok(self.blas.fp8_ops()?.channel_direct_rows()),
                        )?;
                        #[cfg(feature = "rocm")]
                        let quant_rows = linear_rows;
                        let f = self.model_spec.intermediate as usize;
                        layer.linear.nvfp4_decode_residual_ready(
                            &self.blas,
                            phase,
                            [quant_rows as u32, f as u32],
                            [quant_rows as u32, h as u32],
                            glm5_next::GLM_MLP_DOWN_PROJ,
                        )?
                    };
                if !fused_moe_residual && !down_residual_fused {
                    if matches!(norm_mode(&self.model_spec), RmsMode::Standard) {
                        let weight = if let Some(next) = q.layers.get(i + 1) {
                            next.input_norm
                        } else {
                            vector(
                                self.weights
                                    .norm
                                    .as_ref()
                                    .context("weighted final norm missing")?,
                                s,
                            )?
                        };
                        self.ops.rms_add_fp32_with(
                            s,
                            domain,
                            ResidualRmsInput {
                                x: &mut TensorMut(heads(&w.x, s, 0, rows, 1, h as u32)?),
                                residual: heads(&w.out, s, 0, rows, 1, h as u32)?,
                                weight,
                            },
                            &mut TensorMut(heads(&w.n, s, 0, rows, 1, h as u32)?),
                            self.model_spec.rms_eps,
                        )?;
                    } else {
                        crate::backend::gpu::ops::common::run_fp16_fault(
                            self.ops.norm_fault(),
                            s,
                            || unsafe {
                                s.launch_builder(&self.ops.residual)
                                    .arg(&mut w.x)
                                    .arg(&w.out)
                                    .arg(&((rows * h) as i32))
                                    .launch(flat(rows * h))?;
                                Ok(())
                            },
                        )?;
                    }
                }
            }
            if trace.is_some() {
                let name = if all_layers(trace) {
                    i.to_string()
                } else {
                    format!("layer.{i}")
                };
                trace_value(trace, s, &name, &w.x, rows, h)?;
            }
        }
        Ok(())
    }

    fn op_gate_up(
        &mut self,
        i: usize,
        step: crate::backend::Step<'_>,
        trace: &mut Option<Target<'_>>,
    ) -> Result<()> {
        let q = self.qwen.as_mut().context("Q38 runtime missing")?;
        let gemma = matches!(
            self.model_spec.architecture,
            crate::model_spec::Architecture::Gemma4
                | crate::model_spec::Architecture::EmbeddingGemma2
        );
        let layer = &q.layers[i];
        let s = &self.device.stream;
        let w = &mut self.work;
        let rows = step.rows;
        let h = self.model_spec.hidden as usize;
        let f = if gemma {
            self.model_spec.layers[i]
                .geometry
                .context("Gemma 4 FFN geometry missing")?
                .intermediate as usize
        } else {
            self.model_spec.intermediate as usize
        };
        let phase = if step.input == crate::backend::Input::Token {
            ExecutionPhase::Decode
        } else {
            ExecutionPhase::Prefill
        };
        let linear_rows = q.linear_rows(rows as u32, phase)? as usize;
        #[cfg(feature = "cuda")]
        let quant_rows = crate::generate::prefill::quant_linear_rows(
            &self.model_spec.linear_format,
            rows,
            linear_rows,
            self.blas.direct_quant_rows(),
            || Ok(self.blas.fp8_ops()?.channel_direct_rows()),
        )?;
        #[cfg(feature = "rocm")]
        let quant_rows = linear_rows;
        if gemma {
            layer.linear.run(
                &self.blas,
                glm5_next::GLM_MLP_GATE_UP_PROJ,
                phase,
                matrix(&w.n, s, 0, linear_rows, h)?,
                &mut TensorMut(matrix(&w.gu, s, 0, linear_rows, 2 * f)?),
            )?;
        } else {
            let x = matrix(&w.n, s, 0, quant_rows, h)?;
            let roles = [glm5_next::GLM_MLP_GATE_PROJ, glm5_next::GLM_MLP_UP_PROJ];
            let fused = trace.is_none()
                && matches!(
                    self.model_spec.swiglu_rounding(),
                    crate::model_spec::SwigluRounding::Twice
                )
                && layer.linear.nvfp4_decode_swiglu_ready(
                    &self.blas,
                    phase,
                    x.shape,
                    [quant_rows as u32, f as u32],
                    roles,
                )?;
            if fused {
                let mut activated = TensorMut(matrix(&w.act, s, 0, quant_rows, f)?);
                layer
                    .linear
                    .run_nvfp4_decode_swiglu(&self.blas, roles, x, &mut activated)?;
            } else {
                for (role, offset) in [
                    (glm5_next::GLM_MLP_GATE_PROJ, 0),
                    (glm5_next::GLM_MLP_UP_PROJ, self.workspace_rows * f),
                ] {
                    layer.linear.run(
                        &self.blas,
                        role,
                        phase,
                        matrix(&w.n, s, 0, quant_rows, h)?,
                        &mut TensorMut(matrix(&w.gu, s, offset, quant_rows, f)?),
                    )?;
                }
            }
        }
        if gemma && (all_layers(trace) || i == self.trace_layer) {
            let gate_name = debug_name(trace, i, "mlp_gate");
            let up_name = debug_name(trace, i, "mlp_up");
            if let Some(target) = trace.as_mut() {
                ensure!(target.skip < rows, "trace selection is empty");
                let values = s.clone_dtoh(&w.gu.slice(target.skip * 2 * f..rows * 2 * f))?;
                let mut gate = Vec::with_capacity((rows - target.skip) * f);
                let mut up = Vec::with_capacity((rows - target.skip) * f);
                for row in values.chunks_exact(2 * f) {
                    gate.extend(row[..f].iter().copied().map(bf16::to_f32));
                    up.extend(row[f..].iter().copied().map(bf16::to_f32));
                }
                target.trace.add(
                    format!("{}.{gate_name}", target.prefix),
                    vec![1, rows - target.skip, f],
                    gate,
                )?;
                target.trace.add(
                    format!("{}.{up_name}", target.prefix),
                    vec![1, rows - target.skip, f],
                    up,
                )?;
            }
        }
        Ok(())
    }

    fn op_activate(
        &mut self,
        i: usize,
        step: crate::backend::Step<'_>,
        trace: &mut Option<Target<'_>>,
    ) -> Result<()> {
        let q = self.qwen.as_mut().context("Q38 runtime missing")?;
        let gemma = matches!(
            self.model_spec.architecture,
            crate::model_spec::Architecture::Gemma4
                | crate::model_spec::Architecture::EmbeddingGemma2
        );
        let s = &self.device.stream;
        let w = &mut self.work;
        let rows = step.rows;
        let h = self.model_spec.hidden as usize;
        let f = if gemma {
            self.model_spec.layers[i]
                .geometry
                .context("Gemma 4 FFN geometry missing")?
                .intermediate as usize
        } else {
            self.model_spec.intermediate as usize
        };
        let phase = if step.input == crate::backend::Input::Token {
            ExecutionPhase::Decode
        } else {
            ExecutionPhase::Prefill
        };
        let linear_rows = q.linear_rows(rows as u32, phase)? as usize;
        #[cfg(feature = "cuda")]
        let quant_rows = crate::generate::prefill::quant_linear_rows(
            &self.model_spec.linear_format,
            rows,
            linear_rows,
            self.blas.direct_quant_rows(),
            || Ok(self.blas.fp8_ops()?.channel_direct_rows()),
        )?;
        #[cfg(feature = "rocm")]
        let quant_rows = linear_rows;
        let fused_swiglu = if gemma {
            false
        } else {
            let x = matrix(&w.n, s, 0, quant_rows, h)?;
            trace.is_none()
                && matches!(
                    self.model_spec.swiglu_rounding(),
                    crate::model_spec::SwigluRounding::Twice
                )
                && q.layers[i].linear.nvfp4_decode_swiglu_ready(
                    &self.blas,
                    phase,
                    x.shape,
                    [quant_rows as u32, f as u32],
                    [glm5_next::GLM_MLP_GATE_PROJ, glm5_next::GLM_MLP_UP_PROJ],
                )?
        };
        let domain = RowDomain {
            meta: self.state.seq_ref(s)?,
            row_base: 0,
            row_capacity: rows as u32,
        };
        if gemma {
            let ops = q.gemma.as_ref().context("Gemma 4 operations missing")?;
            ops.gated_activation.launch(
                s,
                w.gu.device_ptr(s).0,
                w.act.device_ptr(s).0,
                rows,
                f,
                2,
            )?;
        } else if !fused_swiglu {
            let gate = heads(&w.gu, s, 0, rows, 1, f as u32)?;
            let up = heads(&w.gu, s, self.workspace_rows * f, rows, 1, f as u32)?;
            let mut activated = TensorMut(heads(&w.act, s, 0, rows, 1, f as u32)?);
            q.common.gate.swiglu(s, domain, gate, up, &mut activated)?;
        }
        #[cfg(test)]
        if trace.is_some() && gemma && (all_layers(trace) || i == self.trace_layer) {
            let ops = q.gemma.as_mut().context("Gemma 4 operations missing")?;
            ensure!(
                ops.mlp_activation.len() >= rows * f,
                "Gemma MLP diagnostic workspace exceeds setup extent"
            );
            let mut gate_ones = s.clone_dtoh(&w.gu.slice(..rows * 2 * f))?;
            for row in gate_ones.chunks_exact_mut(2 * f) {
                row[f..].fill(bf16::ONE);
            }
            let gate_ones = s.clone_htod(&gate_ones)?;
            ops.gated_activation.launch(
                s,
                gate_ones.device_ptr(s).0,
                ops.mlp_activation.device_ptr(s).0,
                rows,
                f,
                2,
            )?;
            let activation = &mut ops.mlp_activation;
            trace_value(
                trace,
                s,
                &debug_name(trace, i, "mlp_activation"),
                activation,
                rows,
                f,
            )?;
        }
        if gemma && (all_layers(trace) || i == self.trace_layer) {
            trace_value(
                trace,
                s,
                &debug_name(trace, i, "mlp_product"),
                &w.act,
                rows,
                f,
            )?;
        }
        Ok(())
    }

    fn op_down(
        &mut self,
        i: usize,
        step: crate::backend::Step<'_>,
        trace: &mut Option<Target<'_>>,
    ) -> Result<()> {
        let q = self.qwen.as_mut().context("Q38 runtime missing")?;
        let gemma = matches!(
            self.model_spec.architecture,
            crate::model_spec::Architecture::Gemma4
                | crate::model_spec::Architecture::EmbeddingGemma2
        );
        let layer = &q.layers[i];
        let s = &self.device.stream;
        let w = &mut self.work;
        let rows = step.rows;
        let h = self.model_spec.hidden as usize;
        let f = if gemma {
            self.model_spec.layers[i]
                .geometry
                .context("Gemma 4 FFN geometry missing")?
                .intermediate as usize
        } else {
            self.model_spec.intermediate as usize
        };
        let phase = if step.input == crate::backend::Input::Token {
            ExecutionPhase::Decode
        } else {
            ExecutionPhase::Prefill
        };
        let linear_rows = q.linear_rows(rows as u32, phase)? as usize;
        #[cfg(feature = "cuda")]
        let quant_rows = crate::generate::prefill::quant_linear_rows(
            &self.model_spec.linear_format,
            rows,
            linear_rows,
            self.blas.direct_quant_rows(),
            || Ok(self.blas.fp8_ops()?.channel_direct_rows()),
        )?;
        #[cfg(feature = "rocm")]
        let quant_rows = linear_rows;
        let x = matrix(&w.act, s, 0, quant_rows, f)?;
        let residual_fused = trace.is_none()
            && self.hidden_capture.is_none()
            && !matches!(layer.ffn, BoundFfn::Moe { .. })
            && matches!(norm_mode(&self.model_spec), RmsMode::ZeroCentered)
            && layer.linear.nvfp4_decode_residual_ready(
                &self.blas,
                phase,
                x.shape,
                [quant_rows as u32, h as u32],
                glm5_next::GLM_MLP_DOWN_PROJ,
            )?;
        if residual_fused {
            let mut residual = TensorMut(matrix(&w.x, s, 0, quant_rows, h)?);
            layer.linear.run_nvfp4_decode_residual(
                &self.blas,
                glm5_next::GLM_MLP_DOWN_PROJ,
                x,
                &mut residual,
            )?;
        } else {
            layer.linear.run(
                &self.blas,
                glm5_next::GLM_MLP_DOWN_PROJ,
                phase,
                x,
                &mut TensorMut(matrix(&w.out, s, 0, quant_rows, h)?),
            )?;
        }
        if let Some(target) = trace
            .as_mut()
            .filter(|target| target.trace.all_layers || i == self.trace_layer)
        {
            let name = if target.trace.all_layers {
                format!("{i}.ffn")
            } else {
                "ffn".to_owned()
            };
            trace_value(trace, s, &name, &w.out, rows, h)?;
        }
        Ok(())
    }

    fn op_head(
        &mut self,
        step: crate::backend::Step<'_>,
        trace: &mut Option<Target<'_>>,
    ) -> Result<()> {
        let q = self.qwen.as_mut().context("Q38 runtime missing")?;
        let flint = self.model_spec.architecture == crate::model_spec::Architecture::Flint;
        let gemma = matches!(
            self.model_spec.architecture,
            crate::model_spec::Architecture::Gemma4
                | crate::model_spec::Architecture::EmbeddingGemma2
        );
        let s = &self.device.stream;
        let w = &mut self.work;
        let rows = step.rows;
        let h = self.model_spec.hidden as usize;
        let phase = if step.input == crate::backend::Input::Token {
            ExecutionPhase::Decode
        } else {
            ExecutionPhase::Prefill
        };
        #[cfg(test)]
        let linear_rows = q.linear_rows(rows as u32, phase)? as usize;
        let domain = RowDomain {
            meta: self.state.seq_ref(s)?,
            row_base: 0,
            row_capacity: rows as u32,
        };
        if step.head == Head::None {
            return Ok(());
        }
        if self.model_spec.architecture == crate::model_spec::Architecture::Glm5Next {
            self.hc
                .as_mut()
                .context("GLM-5.3 mHC runtime is not bound")?
                .collapse_final(s, rows, &mut w.x)?;
        }
        if !q.layers[self.model_spec.layers.len() - 1].produces_next_norm
            && !flint
            && ((self.model_spec.moe.is_some()
                && !self.qwen_device_prefix
                && step.input == crate::backend::Input::Ids)
                || !self.hidden_capture.as_ref().is_some_and(|capture| {
                    capture.layer_slots[self.model_spec.layers.len() - 1].is_some()
                }))
        {
            q.common.norm.rms_with(
                s,
                domain,
                heads(&w.x, s, 0, rows, 1, h as u32)?,
                vector(
                    self.weights
                        .norm
                        .as_ref()
                        .context("weighted final norm missing")?,
                    s,
                )?,
                &mut TensorMut(heads(&w.n, s, 0, rows, 1, h as u32)?),
                RmsOptions {
                    mode: norm_mode(&self.model_spec),
                    eps: self.model_spec.rms_eps,
                },
            )?;
        }
        trace_value(trace, s, "norm", &w.n, rows, h)?;
        #[cfg(feature = "cuda")]
        if let Some(haru) = q.haru.as_mut() {
            haru.take_norm_row(&w.n.slice((rows - 1) * h..rows * h))?;
        }
        if step.head == Head::All {
            if gemma {
                #[cfg(test)]
                {
                    let ops = q.gemma.as_mut().context("Gemma 4 operations missing")?;
                    let vocab = self.model_spec.vocab as usize;
                    self.blas.linear_typed(
                        phase,
                        LinearWeightRef::Bf16(matrix(&self.weights.head, s, 0, vocab, h)?),
                        matrix(&w.n, s, 0, linear_rows, h)?,
                        &mut TensorMut(matrix(&ops.logits, s, 0, linear_rows, vocab)?),
                    )?;
                    trace_value(trace, s, "head_raw", &ops.logits, linear_rows, vocab)?;
                    unsafe {
                        s.launch_builder(&ops.softcap)
                            .arg(&mut ops.logits)
                            .arg(&((linear_rows * vocab) as i64))
                            .arg(&self.model_spec.logit_softcap.context("softcap missing")?)
                            .launch(flat(linear_rows * vocab))?;
                    }
                    return Ok(());
                }
                #[cfg(not(test))]
                anyhow::bail!("Gemma 4 all-row head is only bound in model gates");
            }
            let spec = self
                .spec
                .as_mut()
                .context("MoE all-row head requires draft state")?;
            ensure!(
                self.model_spec.moe.is_some() && (1..=spec.max_verify_rows).contains(&rows),
                "all-row head rows={rows} outside the loaded MoE verification extent"
            );
            self.blas.linear_typed(
                phase,
                LinearWeightRef::Bf16(matrix(
                    &self.weights.head,
                    s,
                    0,
                    self.model_spec.vocab as usize,
                    h,
                )?),
                matrix(&w.n, s, 0, rows, h)?,
                &mut TensorMut(matrix(
                    &spec.logits,
                    s,
                    0,
                    rows,
                    self.model_spec.vocab as usize,
                )?),
            )?;
            // SAFETY: the bound logits and predictions cover every complete vocabulary row.
            unsafe {
                s.launch_builder(&self.ops.argmax_rows)
                    .arg(&spec.logits)
                    .arg(&mut spec.predictions)
                    .arg(&(self.model_spec.vocab as i32))
                    .arg(&spec.row_counts.slice(rows - 1..rows))
                    .launch(grid(rows, 1024))?;
            }
            spec.active_rows = rows;
            return Ok(());
        }
        if flint {
            let logits = self
                .logits_f32
                .as_mut()
                .context("Flint FP32 logits are not bound")?;
            let input = &w.n.slice((rows - 1) * h..rows * h);
            self.ops.lm_head_f32(s, input, &self.weights.head, logits)?;
            self.ops.argmax_f32(s, logits, &mut w.token)?;
            if let Some(t) = trace.as_mut() {
                let values = s.clone_dtoh(logits)?;
                t.trace.add(
                    format!("{}.logits", t.prefix),
                    vec![1, 1, self.model_spec.vocab as usize],
                    values,
                )?;
            }
            return Ok(());
        }
        let head = match q.head {
            Some(head) => head,
            None => LinearWeightRef::Bf16(matrix(
                &self.weights.head,
                s,
                0,
                self.model_spec.vocab as usize,
                h,
            )?),
        };
        self.blas.linear_typed(
            phase,
            head,
            matrix(&w.n, s, (rows - 1) * h, 1, h)?,
            &mut TensorMut(matrix(&w.logits, s, 0, 1, self.model_spec.vocab as usize)?),
        )?;
        #[cfg(test)]
        if let Some(calls) = &q.glm_calls {
            calls.borrow_mut()[0][9] += 1;
        }
        if gemma {
            let ops = q.gemma.as_ref().context("Gemma 4 operations missing")?;
            unsafe {
                s.launch_builder(&ops.softcap_argmax)
                    .arg(&w.logits)
                    .arg(&mut w.token)
                    .arg(&(self.model_spec.vocab as i32))
                    .arg(&self.model_spec.logit_softcap.context("softcap missing")?)
                    .launch(grid(1, 1024))?;
            }
        } else {
            unsafe {
                s.launch_builder(&self.ops.argmax)
                    .arg(&w.logits)
                    .arg(&mut w.token)
                    .arg(&(self.model_spec.vocab as i32))
                    .launch(grid(1, 1024))?;
            }
        }
        if let Some(t) = trace.as_mut() {
            let values = self.read_decode_logits_f32()?;
            t.trace.add(
                format!("{}.logits", t.prefix),
                vec![1, 1, self.model_spec.vocab as usize],
                values,
            )?;
        }
        Ok(())
    }
}
