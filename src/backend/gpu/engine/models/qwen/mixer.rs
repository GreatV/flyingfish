use super::{all_layers, debug_name};
use crate::backend::gpu::LaunchConfig;
use crate::backend::gpu::contracts::RowDomain;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::ops::attention::d256::FullAttentionOps;
use crate::backend::gpu::ops::attention::d256::FullAttentionPlan;
use crate::backend::gpu::ops::attention::decode::CausalDecodeD512Input;
use crate::backend::gpu::ops::attention::decode::GqaDecodeInput;
use crate::backend::gpu::ops::attention::decode::RingDecodeInput;
use crate::backend::gpu::ops::attention::decode::SlidingWindow;
use crate::backend::gpu::ops::attention::dsa::DsaAppendInput;
use crate::backend::gpu::ops::attention::dsa::DsaAttentionInput;
use crate::backend::gpu::ops::attention::dsa::DsaIndexInput;
use crate::backend::gpu::ops::attention::dsa::DsaIndexOutput;
use crate::backend::gpu::ops::attention::dsa::DsaPlan;
use crate::backend::gpu::ops::attention::flash::Query;
use crate::backend::gpu::ops::common::GatedRmsInput;
use crate::backend::gpu::ops::common::RmsMode;
use crate::backend::gpu::ops::common::RmsOptions;
use crate::backend::gpu::ops::gdn::GdnGateProjection;
use crate::backend::gpu::ops::gdn::GdnOps;
use crate::backend::gpu::ops::gdn::GdnPlan;
use crate::backend::gpu::ops::gdn::GdnStepFusions;
use crate::backend::gpu::ops::linear::LayerLinearPlan;
use crate::format::checkpoint::manifest::glm5_next;
use crate::model_spec::Mixer;
use crate::plan::op_contract::ExecutionPhase;
use crate::plan::op_contract::GdnSpec;
use crate::plan::work_layout::DsaRowLayout;

use super::*;

pub(super) struct FlintQkNormArgs<'a> {
    pub(super) qkv: &'a mut CudaSlice<bf16>,
    pub(super) k: &'a mut CudaSlice<bf16>,
    pub(super) v: &'a mut CudaSlice<bf16>,
    pub(super) position: &'a CudaSlice<i32>,
    pub(super) use_rope: bool,
    pub(super) dims: [i32; 7],
    pub(super) theta_eps: [f32; 2],
    pub(super) strides: [u64; 4],
}

impl BoundMixer {
    pub(super) fn launch_flint_qknorm(
        &self,
        s: &Arc<CudaStream>,
        args: FlintQkNormArgs<'_>,
    ) -> Result<()> {
        let BoundMixer::Flint {
            q_norm,
            k_norm,
            rope,
            nope,
            rope_fault,
            ..
        } = self
        else {
            anyhow::bail!("Flint QK-norm launch requires BoundMixer::Flint");
        };
        let function = if args.use_rope { rope } else { nope };
        let [
            slot_base,
            rows,
            q_heads,
            kv_heads,
            head_dim,
            kv_capacity,
            ring_mod,
        ] = args.dims;
        let [rope_theta, rms_eps] = args.theta_eps;
        let [
            q_source_stride,
            k_source_offset,
            kv_source_stride,
            v_source_offset,
        ] = args.strides;
        crate::backend::gpu::ops::common::run_fp16_fault(rope_fault, s, || unsafe {
            s.launch_builder(function)
                .arg(args.qkv)
                .arg(args.k)
                .arg(args.v)
                .arg(&q_norm.ptr)
                .arg(&k_norm.ptr)
                .arg(args.position)
                .arg(&slot_base)
                .arg(&rows)
                .arg(&q_heads)
                .arg(&kv_heads)
                .arg(&head_dim)
                .arg(&kv_capacity)
                .arg(&ring_mod)
                .arg(&rope_theta)
                .arg(&rms_eps)
                .arg(&q_source_stride)
                .arg(&k_source_offset)
                .arg(&kv_source_stride)
                .arg(&v_source_offset)
                .arg(&kv_source_stride)
                .launch(LaunchConfig {
                    grid_dim: ((rows * (q_heads + 2 * kv_heads)) as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            Ok(())
        })
    }
}

pub(super) fn project_kda(
    linear: &LayerLinearPlan,
    blas: &crate::backend::gpu::ops::blas::Blas,
    s: &Arc<CudaStream>,
    phase: ExecutionPhase,
    w: &mut Work,
    spec: GdnSpec,
    shape: [usize; 3],
) -> Result<()> {
    let [linear_rows, capacity, hidden] = shape;
    ensure!(
        matches!(
            spec.gate_mode,
            crate::plan::op_contract::GdnGateMode::PerChannel { .. }
        ),
        "native KDA projection requires per-channel geometry"
    );
    spec.validate()?;
    let value = (spec.hv * spec.dv) as usize;
    let conv = spec.conv_dim()? as usize;
    let hv = spec.hv as usize;
    let a_width = spec.ab_width()? as usize - hv;
    let mw = w.mixer.as_ref().context("KDA mixer workspace missing")?;
    let input = matrix(&w.n, s, 0, linear_rows, hidden)?;
    for (part, role) in [
        glm5_next::GLM_ATTN_Q_PROJ,
        glm5_next::GLM_ATTN_K_PROJ,
        glm5_next::GLM_ATTN_V_PROJ,
    ]
    .into_iter()
    .enumerate()
    {
        linear.run(
            blas,
            role,
            phase,
            input,
            &mut TensorMut(matrix(&w.gu, s, 0, linear_rows, value)?),
        )?;
        crate::backend::gpu::copy::columns(
            s,
            &w.gu,
            &mut w.qkv,
            crate::backend::gpu::copy::Rect {
                rows: linear_rows,
                width: value,
                src_pitch: value,
                src_col: 0,
                dst_pitch: conv,
                dst_col: part * value,
            },
        )?;
    }
    for (low_role, expand_role, output) in [
        (
            glm5_next::GLM_ATTN_F_A_PROJ,
            glm5_next::GLM_ATTN_F_B_PROJ,
            &mw.ab,
        ),
        (
            glm5_next::GLM_ATTN_G_A_PROJ,
            glm5_next::GLM_ATTN_G_B_PROJ,
            &mw.gate,
        ),
    ] {
        linear.run(
            blas,
            low_role,
            phase,
            input,
            &mut TensorMut(matrix(&w.act, s, 0, linear_rows, spec.dk as usize)?),
        )?;
        linear.run(
            blas,
            expand_role,
            phase,
            matrix(&w.act, s, 0, linear_rows, spec.dk as usize)?,
            &mut TensorMut(matrix(output, s, 0, linear_rows, value)?),
        )?;
    }
    linear.run(
        blas,
        glm5_next::GLM_ATTN_B_PROJ,
        phase,
        input,
        &mut TensorMut(matrix(&mw.ab, s, capacity * a_width, linear_rows, hv)?),
    )?;
    Ok(())
}

fn mixer_dsa_escaped() -> Result<()> {
    anyhow::bail!("GLM DSA mixer escaped its production dispatch")
}

impl Engine {
    pub(in crate::backend::gpu::engine) fn glm_dsa_mixer(
        &mut self,
        i: usize,
        step: crate::backend::Step<'_>,
    ) -> Result<()> {
        use crate::plan::op_contract::ExecutionPhase;
        let rows = step.rows;
        let phase = if step.input == crate::backend::Input::Token {
            ExecutionPhase::Decode
        } else {
            ExecutionPhase::Prefill
        };
        let layout = DsaRowLayout::new(&self.model_spec, self.workspace_rows)?;
        let hidden = self.model_spec.hidden as usize;
        let s = &self.device.stream;
        let q = self.qwen.as_mut().context("GLM runtime missing")?;
        let linear_rows = q.linear_rows(rows as u32, phase)? as usize;
        let layer = &q.layers[i];
        let w = &mut self.work;
        let input = matrix(&w.n, s, 0, linear_rows, hidden)?;
        layer.linear.run(
            &self.blas,
            glm5_next::GLM_DSA_Q_A_PROJ,
            phase,
            input,
            &mut TensorMut(matrix(
                &w.qkv,
                s,
                layout.query_residual.start,
                linear_rows,
                1536,
            )?),
        )?;
        layer.linear.run(
            &self.blas,
            glm5_next::GLM_DSA_KV_A_PROJ,
            phase,
            input,
            &mut TensorMut(matrix(&w.qkv, s, layout.latent.start, linear_rows, 512)?),
        )?;
        let domain = RowDomain {
            meta: self.state.seq_ref(s)?,
            row_base: 0,
            row_capacity: rows as u32,
        };
        let residual = heads(&w.qkv, s, layout.query_residual.start, rows, 1, 1536)?;
        let mut residual_mut = TensorMut(heads(
            &w.qkv,
            s,
            layout.query_residual.start,
            rows,
            1,
            1536,
        )?);
        q.common.norm.rms_with(
            s,
            domain,
            residual,
            match &layer.mixer {
                BoundMixer::Dsa { q_norm, .. } => *q_norm,
                _ => anyhow::bail!("GLM DSA layer has no q_a_layernorm"),
            },
            &mut residual_mut,
            RmsOptions {
                mode: RmsMode::Standard,
                eps: self.model_spec.rms_eps,
            },
        )?;
        let latent = heads(&w.qkv, s, layout.latent.start, rows, 1, 512)?;
        let mut latent_mut = TensorMut(heads(&w.qkv, s, layout.latent.start, rows, 1, 512)?);
        q.common.norm.rms_with(
            s,
            domain,
            latent,
            match &layer.mixer {
                BoundMixer::Dsa { kv_norm, .. } => *kv_norm,
                _ => anyhow::bail!("GLM DSA layer has no kv_a_layernorm"),
            },
            &mut latent_mut,
            RmsOptions {
                mode: RmsMode::Standard,
                eps: self.model_spec.rms_eps,
            },
        )?;
        layer.linear.run(
            &self.blas,
            glm5_next::GLM_DSA_Q_B_PROJ,
            phase,
            matrix(&w.qkv, s, layout.query_residual.start, linear_rows, 1536)?,
            &mut TensorMut(matrix(&w.qkv, s, layout.query.start, linear_rows, 16_384)?),
        )?;
        layer.linear.run(
            &self.blas,
            glm5_next::GLM_DSA_INDEX_WQ_B,
            phase,
            matrix(&w.qkv, s, layout.query_residual.start, linear_rows, 1536)?,
            &mut TensorMut(matrix(
                &w.qkv,
                s,
                layout.index_query.start,
                linear_rows,
                4096,
            )?),
        )?;
        layer.linear.run(
            &self.blas,
            glm5_next::GLM_DSA_INDEX_WK,
            phase,
            input,
            &mut TensorMut(matrix(&w.qkv, s, layout.packed.start, linear_rows, 128)?),
        )?;
        layer.linear.run(
            &self.blas,
            glm5_next::GLM_DSA_INDEX_GATE,
            phase,
            input,
            &mut TensorMut(matrix(
                &w.qkv,
                s,
                layout.packed.start + self.workspace_rows * 128,
                linear_rows,
                128,
            )?),
        )?;
        layer.linear.run(
            &self.blas,
            glm5_next::GLM_DSA_INDEX_WEIGHTS_PROJ,
            phase,
            input,
            &mut TensorMut(matrix(
                &w.qkv,
                s,
                layout.index_weights.start,
                linear_rows,
                32,
            )?),
        )?;
        let packed = heads(&w.qkv, s, layout.packed.start, rows, 1, 128)?;
        let mut packed_mut = TensorMut(heads(&w.qkv, s, layout.packed.start, rows, 1, 128)?);
        q.common.norm.layer_norm(
            s,
            packed,
            match &layer.mixer {
                BoundMixer::Dsa { k_norm, .. } => *k_norm,
                _ => anyhow::bail!("GLM DSA layer has no indexer k_norm weight"),
            },
            match &layer.mixer {
                BoundMixer::Dsa { k_bias, .. } => *k_bias,
                _ => anyhow::bail!("GLM DSA layer has no indexer k_norm bias"),
            },
            &mut packed_mut,
            1e-6,
        )?;
        let narrowed = if step.input == crate::backend::Input::Token {
            None
        } else {
            Some(match &layer.mixer {
                BoundMixer::Dsa { prefill, .. } => prefill.select(rows, &DsaPlan::for_rows)?,
                _ => anyhow::bail!("GLM DSA layer has no prefill plan"),
            })
        };
        let (plan, state_index, kv_b, ape) = match (&narrowed, &layer.mixer) {
            (
                None,
                BoundMixer::Dsa {
                    decode, kv_b, ape, ..
                },
            ) => (
                decode.as_ref(),
                self.model_spec.layers[i].state_index as usize,
                *kv_b,
                *ape,
            ),
            (Some(narrowed), BoundMixer::Dsa { kv_b, ape, .. }) => (
                &**narrowed,
                self.model_spec.layers[i].state_index as usize,
                *kv_b,
                *ape,
            ),
            _ => anyhow::bail!("GLM DSA layer has no bound DSA plan"),
        };
        let state = self.state.dsa_state_mut(state_index)?;
        let outputs = self
            .glm_dsa
            .as_mut()
            .context("GLM DSA output buffers are not bound")?;
        outputs.pack_index(
            s,
            &w.qkv,
            [
                layout.packed.start,
                layout.packed.start + self.workspace_rows * 128,
            ],
            rows,
        )?;
        let append = DsaAppendInput {
            latent: matrix(&w.qkv, s, layout.latent.start, rows, 512)?,
            packed: matrix(&outputs.packed, s, 0, rows, 257)?,
        };
        plan.append(state, &append, s)?;
        let index = DsaIndexInput {
            q: heads(&w.qkv, s, layout.index_query.start, rows, 32, 128)?,
            weights: matrix(&w.qkv, s, layout.index_weights.start, rows, 32)?,
            ape,
        };
        plan.pool(state, &index, s)?;
        plan.index(
            state,
            &index,
            &DsaIndexOutput {
                selected: TensorMut(view(&outputs.selected, s, 0, [rows as u32, 512], [512, 1])?),
                scores: TensorMut(view(&outputs.scores, s, 0, [rows as u32, 512], [512, 1])?),
                margins: TensorMut(view(&outputs.margins, s, 0, [rows as u32], [1])?),
                indices: TensorMut(view(
                    &outputs.indices,
                    s,
                    0,
                    [rows as u32, 2051],
                    [2051, 1],
                )?),
            },
            s,
        )?;
        let indices_view = view(&outputs.indices, s, 0, [rows as u32, 2051], [2051, 1])?;
        let mut attention_output = TensorMut(heads(&w.attn, s, 0, rows, 64, 256)?);
        plan.attention(
            state,
            &DsaAttentionInput {
                q: heads(&w.qkv, s, layout.query.start, rows, 64, 256)?,
                kv_b: Some(kv_b),
                indices: indices_view,
                sinks: None,
                out: &mut attention_output,
            },
            s,
        )?;
        layer.linear.run(
            &self.blas,
            glm5_next::GLM_ATTN_O_PROJ,
            phase,
            matrix(&w.attn, s, 0, linear_rows, 16_384)?,
            &mut TensorMut(matrix(&w.out, s, 0, linear_rows, hidden)?),
        )
    }

    pub(in crate::backend::gpu::engine) fn qwen_mixer(
        &mut self,
        i: usize,
        step: crate::backend::Step<'_>,
        trace: &mut Option<Target<'_>>,
    ) -> Result<()> {
        let q = self.qwen.as_mut().context("Q38 runtime missing")?;
        let layer = &q.layers[i];
        let flint_layer = matches!(layer.mixer, BoundMixer::Flint { .. });
        let gemma_layer = matches!(layer.mixer, BoundMixer::Gemma { .. });
        let glm = self.model_spec.architecture == crate::model_spec::Architecture::Glm5Next;
        let attention = if flint_layer || gemma_layer || glm {
            None
        } else {
            Some(q.attention.context("Q38 attention specification missing")?)
        };
        let gdn = if flint_layer || gemma_layer {
            None
        } else {
            Some(q.gdn.context("Q38 GDN specification missing")?)
        };
        let q_width = self.model_spec.q_width;
        let kv_width = self.model_spec.kv_heads * self.model_spec.head_dim;
        let conv_width = gdn.map_or(0, |g| 2 * g.hk * g.dk + g.hv * g.dv);
        let value_width = gdn.map_or(0, |g| g.hv * g.dv);
        let hidden = self.model_spec.hidden as usize;
        let s = &self.device.stream;
        let rows = step.rows;
        let phase = if step.input == crate::backend::Input::Token {
            ExecutionPhase::Decode
        } else {
            ExecutionPhase::Prefill
        };
        let linear_rows = q.linear_rows(rows as u32, phase)? as usize;
        #[cfg(feature = "cuda")]
        let quant_rows = crate::generate::prefill::quant_linear_rows(
            &layer.mixer_format,
            rows,
            linear_rows,
            self.blas.direct_quant_rows(),
            || Ok(self.blas.fp8_ops()?.channel_direct_rows()),
        )?;
        #[cfg(feature = "rocm")]
        let quant_rows = linear_rows;
        if self.model_spec.architecture == crate::model_spec::Architecture::Glm5Next
            && self.model_spec.layers[i].mixer == Mixer::FullAttention
        {
            return self.glm_dsa_mixer(i, step);
        }
        let layer = &mut q.layers[i];
        let w = &mut self.work;
        let mw = if gemma_layer {
            None
        } else {
            Some(w.mixer.as_ref().context("Q38 mixer work missing")?)
        };
        let meta = self.state.seq_ref(s)?;
        let domain = RowDomain {
            meta,
            row_base: 0,
            row_capacity: rows as u32,
        };
        match &mut layer.mixer {
            BoundMixer::Dsa { .. } => mixer_dsa_escaped()?,
            flint_mixer @ BoundMixer::Flint { .. } => (|| -> Result<()> {
                let BoundMixer::Flint { sinks, .. } = &*flint_mixer else {
                    unreachable!()
                };
                for (role, width, offset) in [
                    (glm5_next::GLM_ATTN_Q_PROJ, q_width as usize, 0),
                    (
                        glm5_next::GLM_ATTN_K_PROJ,
                        kv_width as usize,
                        linear_rows * q_width as usize,
                    ),
                    (
                        glm5_next::GLM_ATTN_V_PROJ,
                        kv_width as usize,
                        linear_rows * (q_width as usize + kv_width as usize),
                    ),
                ] {
                    layer.linear.run(
                        &self.blas,
                        role,
                        phase,
                        matrix(&w.n, s, 0, linear_rows, hidden)?,
                        &mut TensorMut(matrix(&w.qkv, s, offset, linear_rows, width)?),
                    )?;
                }
                let state_index = self.model_spec.layers[i].state_index as usize;
                let ring = self.state.kv_ring(state_index)?;
                let kv = &mut self.state.kv[state_index];
                let sliding = self.model_spec.layers[i].sliding_window.is_some();
                let use_rope = self.model_spec.layers[i].rope;
                let q_source_stride = u64::from(q_width);
                let kv_source_stride = u64::from(kv_width);
                let k_source_offset = u64::from(linear_rows as u32) * u64::from(q_width);
                let v_source_offset = u64::from(linear_rows as u32) * u64::from(q_width + kv_width);
                let overflow_sliding =
                    sliding && phase == ExecutionPhase::Prefill && self.position + rows > ring;
                if !overflow_sliding {
                    flint_mixer.launch_flint_qknorm(
                        s,
                        FlintQkNormArgs {
                            qkv: &mut w.qkv,
                            k: &mut kv.k,
                            v: &mut kv.v,
                            position: &w.position,
                            use_rope,
                            dims: [
                                -1,
                                rows as i32,
                                self.model_spec.q_heads as i32,
                                self.model_spec.kv_heads as i32,
                                self.model_spec.head_dim as i32,
                                ring as i32,
                                if sliding { ring as i32 } else { 0 },
                            ],
                            theta_eps: [self.model_spec.rope_theta, self.model_spec.rms_eps],
                            strides: [
                                q_source_stride,
                                k_source_offset,
                                kv_source_stride,
                                v_source_offset,
                            ],
                        },
                    )?;
                }
                match phase {
                    ExecutionPhase::Prefill => {
                        let shape = Shape {
                            rows,
                            start: if overflow_sliding {
                                self.position.min(512)
                            } else {
                                self.position
                            },
                            q_heads: self.model_spec.q_heads as usize,
                            kv_heads: self.model_spec.kv_heads as usize,
                            capacity: if overflow_sliding {
                                512 + self.workspace_rows
                            } else {
                                ring
                            },
                            head_dim: self.model_spec.head_dim as usize,
                            causal: true,
                            window_left: sliding.then_some(
                                self.model_spec.layers[i].sliding_window.unwrap_or(513) as usize
                                    - 1,
                            ),
                        };
                        if overflow_sliding {
                            let history = self.position.min(512);
                            let capacity = 512 + self.workspace_rows;
                            let (stage_k, stage_v) = q
                                .kv_scratch
                                .as_mut()
                                .context("Flint KV staging is not bound")?;
                            ensure!(
                                stage_k.len() == capacity * kv_width as usize
                                    && stage_v.len() == stage_k.len(),
                                "Flint KV staging extent differs from the setup plan"
                            );
                            if history > 0 {
                                for (source, target) in
                                    [(&kv.k, &mut *stage_k), (&kv.v, &mut *stage_v)]
                                {
                                    crate::backend::gpu::copy::RingCopy {
                                        stream: s,
                                        source,
                                        target,
                                        source_capacity: ring,
                                        target_capacity: capacity,
                                        heads: self.model_spec.kv_heads as usize,
                                        head_dim: self.model_spec.head_dim as usize,
                                    }
                                    .run(
                                        (self.position - history) % ring,
                                        0,
                                        history,
                                        true,
                                        false,
                                    )?;
                                }
                            }
                            flint_mixer.launch_flint_qknorm(
                                s,
                                FlintQkNormArgs {
                                    qkv: &mut w.qkv,
                                    k: &mut *stage_k,
                                    v: &mut *stage_v,
                                    position: &w.position,
                                    use_rope,
                                    dims: [
                                        history as i32,
                                        rows as i32,
                                        self.model_spec.q_heads as i32,
                                        self.model_spec.kv_heads as i32,
                                        self.model_spec.head_dim as i32,
                                        capacity as i32,
                                        0,
                                    ],
                                    theta_eps: [
                                        self.model_spec.rope_theta,
                                        self.model_spec.rms_eps,
                                    ],
                                    strides: [
                                        q_source_stride,
                                        k_source_offset,
                                        kv_source_stride,
                                        v_source_offset,
                                    ],
                                },
                            )?;
                            #[cfg(test)]
                            if self.flint_legacy_overflow_prefill {
                                let last = history + rows - 1;
                                for (source, target) in
                                    [(&kv.k, &mut *stage_k), (&kv.v, &mut *stage_v)]
                                {
                                    crate::backend::gpu::copy::RingCopy {
                                        stream: s,
                                        source,
                                        target,
                                        source_capacity: ring,
                                        target_capacity: capacity,
                                        heads: self.model_spec.kv_heads as usize,
                                        head_dim: self.model_spec.head_dim as usize,
                                    }
                                    .run(
                                        last % ring,
                                        0,
                                        1,
                                        false,
                                        false,
                                    )?;
                                }
                            }
                            self.flash
                                .as_mut()
                                .context("Flint prefill attention is not bound")?
                                .run(
                                    &w.qkv,
                                    q_width as usize,
                                    &*stage_k,
                                    &*stage_v,
                                    &mut w.attn,
                                    shape,
                                )?;
                            self.flash
                                .as_mut()
                                .context("Flint prefill attention is not bound")?
                                .apply_sinks(
                                    sinks,
                                    &mut w.attn,
                                    rows,
                                    self.model_spec.q_heads as usize,
                                )?;
                            let end = self.position + rows;
                            let keep = end.min(ring);
                            let source_start = history + rows - keep;
                            let absolute_start = end - keep;
                            for (source, target) in
                                [(&mut *stage_k, &mut kv.k), (&mut *stage_v, &mut kv.v)]
                            {
                                crate::backend::gpu::copy::RingCopy {
                                    stream: s,
                                    source,
                                    target,
                                    source_capacity: capacity,
                                    target_capacity: ring,
                                    heads: self.model_spec.kv_heads as usize,
                                    head_dim: self.model_spec.head_dim as usize,
                                }
                                .run(
                                    source_start,
                                    absolute_start % ring,
                                    keep,
                                    false,
                                    true,
                                )?;
                            }
                        } else {
                            self.flash
                                .as_mut()
                                .context("Flint prefill attention is not bound")?
                                .run(&w.qkv, q_width as usize, &kv.k, &kv.v, &mut w.attn, shape)?;
                            self.flash
                                .as_mut()
                                .context("Flint prefill attention is not bound")?
                                .apply_sinks(
                                    sinks,
                                    &mut w.attn,
                                    rows,
                                    self.model_spec.q_heads as usize,
                                )?;
                        }
                    }
                    ExecutionPhase::Decode => {
                        if !self.flint_frozen_decode_length {
                            self.ops
                                .flint_decode_length(s, &w.position, &mut w.length, ring)?;
                        }
                        let decode = self
                            .decode
                            .as_mut()
                            .context("Flint decode attention is not bound")?;
                        if self.flint_frozen_decode_length {
                            let tokens = (self.position + 1).min(ring);
                            decode.set_length(s, tokens as i32, &mut w.length)?;
                        }
                        decode.run_with(
                            s,
                            GqaDecodeInput {
                                q: &w.qkv,
                                q_offset: 0,
                                k: &kv.k,
                                v: &kv.v,
                                output: &mut w.attn,
                                output_offset: 0,
                                length: &w.length,
                                sinks: Some(sinks),
                                window: sliding.then_some(SlidingWindow {
                                    position: &w.position,
                                    head_stride: (ring * self.model_spec.head_dim as usize) as i32,
                                }),
                            },
                        )?;
                    }
                }
                layer.linear.run(
                    &self.blas,
                    glm5_next::GLM_ATTN_O_PROJ,
                    phase,
                    matrix(&w.attn, s, 0, linear_rows, q_width as usize)?,
                    &mut TensorMut(matrix(&w.out, s, 0, linear_rows, hidden)?),
                )?;
                Ok(())
            })()?,
            BoundMixer::Gemma {
                flash,
                q_norm,
                k_norm,
                full,
            } => (|| -> Result<()> {
                let ops = q.gemma.as_ref().context("Gemma 4 operations missing")?;
                let layout = &self.model_spec.layers[i];
                let geometry = layout
                    .geometry
                    .context("Gemma 4 attention geometry missing")?;
                let d = geometry.head_dim as usize;
                let hq = self.model_spec.q_heads as usize;
                let hkv = geometry.kv_heads.unwrap_or(self.model_spec.kv_heads) as usize;
                let q_width = hq * d;
                let kv_width = hkv * d;
                let reader = geometry.kv_reader;
                let shared_projection = *full && self.model_spec.per_layer_input.is_none();
                let q_stride = if reader || shared_projection {
                    q_width
                } else {
                    q_width + kv_width
                };
                if reader {
                    layer.linear.run(
                        &self.blas,
                        glm5_next::GLM_ATTN_Q_PROJ,
                        phase,
                        matrix(&w.n, s, 0, linear_rows, hidden)?,
                        &mut TensorMut(matrix(&w.qkv, s, 0, linear_rows, q_width)?),
                    )?;
                } else if shared_projection {
                    for (role, width, offset) in [
                        (glm5_next::GLM_ATTN_Q_PROJ, q_width, 0),
                        (glm5_next::GLM_ATTN_K_PROJ, kv_width, linear_rows * q_width),
                    ] {
                        layer.linear.run(
                            &self.blas,
                            role,
                            phase,
                            matrix(&w.n, s, 0, linear_rows, hidden)?,
                            &mut TensorMut(matrix(&w.qkv, s, offset, linear_rows, width)?),
                        )?;
                    }
                } else {
                    for (role, width, offset) in [
                        (glm5_next::GLM_ATTN_QV_PROJ, q_width + kv_width, 0),
                        (
                            glm5_next::GLM_ATTN_K_PROJ,
                            kv_width,
                            linear_rows * (q_width + kv_width),
                        ),
                    ] {
                        layer.linear.run(
                            &self.blas,
                            role,
                            phase,
                            matrix(&w.n, s, 0, linear_rows, hidden)?,
                            &mut TensorMut(matrix(&w.qkv, s, offset, linear_rows, width)?),
                        )?;
                    }
                }
                let state_index = layout.state_index as usize;
                let ring = self.state.kv_ring(state_index)?;
                let sliding = layout.sliding_window.is_some();
                let decode = phase == ExecutionPhase::Decode;
                let embedding = self.model_spec.architecture
                    == crate::model_spec::Architecture::EmbeddingGemma2;
                let overflow = !embedding && sliding && !decode && self.position + rows > ring;
                let history = if overflow { self.position.min(ring) } else { 0 };
                let cache_capacity = if embedding {
                    self.capacity
                } else if overflow {
                    ring + self.workspace_rows
                } else {
                    ring
                };
                {
                    let kv = &mut self.state.kv[state_index];
                    let (stage_k, stage_v) = if overflow || embedding {
                        let (stage_k, stage_v) = q
                            .kv_scratch
                            .as_mut()
                            .context("attention KV staging is not bound")?;
                        if embedding {
                            ensure!(
                                stage_k.len() >= self.capacity * kv_width
                                    && stage_v.len() == stage_k.len(),
                                "bidirectional KV staging extent differs from the setup plan"
                            );
                        }
                        if !reader && history > 0 {
                            for (source, target) in [(&kv.k, &mut *stage_k), (&kv.v, &mut *stage_v)]
                            {
                                let copy = crate::backend::gpu::copy::RingCopy {
                                    stream: s,
                                    source,
                                    target,
                                    source_capacity: ring,
                                    target_capacity: cache_capacity,
                                    heads: hkv,
                                    head_dim: d,
                                };
                                copy.run(
                                    (self.position - history) % ring,
                                    0,
                                    history,
                                    true,
                                    false,
                                )?;
                            }
                        }
                        (stage_k, stage_v)
                    } else {
                        (&mut kv.k, &mut kv.v)
                    };
                    let prep_heads = if reader { 0 } else { hkv };
                    let cache_start = if overflow { history as i32 } else { -1 };
                    let ring_tokens = if sliding && decode { ring as i32 } else { 0 };
                    if trace.is_some() && (all_layers(trace) || i == self.trace_layer) {
                        if self.graph.is_none() {
                            s.synchronize()?;
                        }
                        trace_value(
                            trace,
                            s,
                            &debug_name(trace, i, "qkv_projected"),
                            &w.qkv,
                            1,
                            linear_rows
                                * if reader {
                                    q_width
                                } else if shared_projection {
                                    q_width + kv_width
                                } else {
                                    q_width + 2 * kv_width
                                },
                        )?;
                    }
                    unsafe {
                        s.launch_builder(if shared_projection {
                            &ops.shared_rope
                        } else {
                            &ops.rope
                        })
                        .arg(&mut w.qkv)
                        .arg(&*stage_k)
                        .arg(&*stage_v)
                        .arg(&q_norm.ptr)
                        .arg(&k_norm.as_ref().unwrap_or(q_norm).ptr)
                        .arg(&ops.rope_tables[usize::from(*full)])
                        .arg(&w.position)
                        .arg(&cache_start)
                        .arg(&(rows as i32))
                        .arg(&(hq as i32))
                        .arg(&(prep_heads as i32))
                        .arg(&(d as i32))
                        .arg(&(cache_capacity as i32))
                        .arg(&ring_tokens)
                        .arg(&self.model_spec.rms_eps)
                        .arg(&(q_stride as u64))
                        .arg(&((linear_rows * q_stride) as u64))
                        .arg(&(kv_width as u64))
                        .arg(&(q_width as u64))
                        .arg(&(q_stride as u64))
                        .launch(LaunchConfig {
                            grid_dim: (
                                (rows
                                    * (hq
                                        + if shared_projection {
                                            prep_heads
                                        } else {
                                            2 * prep_heads
                                        })) as u32,
                                1,
                                1,
                            ),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                    }
                    if trace.is_some() && (all_layers(trace) || i == self.trace_layer) {
                        if self.graph.is_none() {
                            s.synchronize()?;
                        }
                        let prepared_name = debug_name(trace, i, "qkv_prepared");
                        if let Some(target) = trace.as_mut() {
                            ensure!(target.skip < rows, "trace selection is empty");
                            let data = s.clone_dtoh(
                                &w.qkv.slice(target.skip * q_stride..rows * q_stride),
                            )?;
                            let mut q_prepared = Vec::with_capacity((rows - target.skip) * q_width);
                            for row in data.chunks_exact(q_stride) {
                                q_prepared.extend(row[..q_width].iter().copied().map(bf16::to_f32));
                            }
                            target.trace.add(
                                format!("{}.{prepared_name}", target.prefix),
                                vec![1, rows - target.skip, q_width],
                                q_prepared,
                            )?;
                        }
                        if hkv == 1 && d == 512 {
                            trace_value(
                                trace,
                                s,
                                &debug_name(trace, i, "k_prepared"),
                                stage_k,
                                rows,
                                d,
                            )?;
                            trace_value(
                                trace,
                                s,
                                &debug_name(trace, i, "v_prepared"),
                                stage_v,
                                rows,
                                d,
                            )?;
                        }
                    }
                    if sliding && decode {
                        ops.ring_decode.run(
                            s,
                            RingDecodeInput {
                                q: heads(&w.qkv, s, 0, rows, hq as u32, d as u32)?,
                                k: heads(stage_k, s, 0, hkv, ring as u32, d as u32)?,
                                v: heads(stage_v, s, 0, hkv, ring as u32, d as u32)?,
                                position: view(&w.position, s, 0, [1], [1])?,
                                out: &mut TensorMut(heads(
                                    &w.attn, s, 0, rows, hq as u32, d as u32,
                                )?),
                                lse: &mut TensorMut(view(&flash.lse, s, 0, [hq as u32], [1])?),
                                scratch: scratch(&q.scratch, s),
                            },
                        )?;
                    } else if decode {
                        ops.causal_decode_d512.run(
                            s,
                            CausalDecodeD512Input {
                                q: heads(&w.qkv, s, 0, rows, hq as u32, d as u32)?,
                                k: heads(stage_k, s, 0, hkv, cache_capacity as u32, d as u32)?,
                                v: heads(stage_v, s, 0, hkv, cache_capacity as u32, d as u32)?,
                                position: view(&w.position, s, 0, [1], [1])?,
                                out: &mut TensorMut(heads(
                                    &w.attn, s, 0, rows, hq as u32, d as u32,
                                )?),
                                lse: &mut TensorMut(view(&flash.lse, s, 0, [hq as u32], [1])?),
                                scratch: scratch(&q.scratch, s),
                            },
                        )?;
                    } else {
                        let shape = Shape {
                            rows,
                            start: if overflow { history } else { self.position },
                            q_heads: hq,
                            kv_heads: hkv,
                            capacity: cache_capacity,
                            head_dim: d,
                            causal: self.model_spec.architecture
                                != crate::model_spec::Architecture::EmbeddingGemma2,
                            window_left: if self.model_spec.architecture
                                == crate::model_spec::Architecture::EmbeddingGemma2
                            {
                                layout.sliding_window.map(|window| window as usize)
                            } else {
                                layout.sliding_window.map(|window| window as usize - 1)
                            },
                        };
                        if !decode
                            && layout.sliding_window.is_some()
                            && let Some(blocks) = &q.image_blocks
                        {
                            flash.run_masked(Query {
                                q: &w.qkv,
                                q_row_stride: q_stride,
                                k: stage_k,
                                v: stage_v,
                                out: &mut w.attn,
                                shape,
                                keys: shape.start + rows,
                                prefix: None,
                                image_blocks: Some((blocks, self.position - shape.start)),
                            })?;
                        } else {
                            flash.run(&w.qkv, q_stride, stage_k, stage_v, &mut w.attn, shape)?;
                        }
                    }
                }
                if overflow && !reader {
                    let kv = &mut self.state.kv[state_index];
                    let (stage_k, stage_v) = q
                        .kv_scratch
                        .as_ref()
                        .context("sliding KV staging is not bound")?;
                    let end = history + rows;
                    let keep = end.min(ring);
                    let source_start = end - keep;
                    let absolute_start = self.position + rows - keep;
                    for (source, target) in [(stage_k, &mut kv.k), (stage_v, &mut kv.v)] {
                        let copy = crate::backend::gpu::copy::RingCopy {
                            stream: s,
                            source,
                            target,
                            source_capacity: cache_capacity,
                            target_capacity: ring,
                            heads: hkv,
                            head_dim: d,
                        };
                        copy.run(source_start, absolute_start % ring, keep, false, true)?;
                    }
                }
                layer.linear.run(
                    &self.blas,
                    glm5_next::GLM_ATTN_O_PROJ,
                    phase,
                    matrix(&w.attn, s, 0, linear_rows, q_width)?,
                    &mut TensorMut(matrix(&w.out, s, 0, linear_rows, hidden)?),
                )?;
                Ok(())
            })()?,
            BoundMixer::Attention {
                image_prefill,
                text_prefill,
                decode,
                #[cfg(feature = "cuda")]
                compact_small,
            } => (|| -> Result<()> {
                let mw = mw.context("Q38 mixer work missing")?;
                let attention = *attention
                    .as_ref()
                    .context("full-attention mixer has no specification")?;
                if self.model_spec.linear_format == crate::model_spec::LinearFormat::Fp8E4m3Channel
                {
                    self.blas.fp8_ops()?.fake_quant(
                        s,
                        &mut TensorMut(matrix(&w.n, s, 0, quant_rows, hidden)?),
                        Some(domain),
                    )?;
                }
                let x = matrix(&w.n, s, 0, quant_rows, hidden)?;
                let roles = [
                    glm5_next::GLM_ATTN_Q_PROJ,
                    glm5_next::GLM_ATTN_K_PROJ,
                    glm5_next::GLM_ATTN_V_PROJ,
                ];
                let shapes = [
                    [quant_rows as u32, 2 * q_width],
                    [quant_rows as u32, kv_width],
                    [quant_rows as u32, kv_width],
                ];
                if trace.is_none()
                    && layer
                        .linear
                        .nvfp4_decode_group_ready(&self.blas, phase, x.shape, &roles, &shapes)?
                {
                    let q_out = TensorMut(matrix(&w.qkv, s, 0, quant_rows, 2 * q_width as usize)?);
                    let k_out = TensorMut(matrix(
                        &w.qkv,
                        s,
                        self.workspace_rows * 2 * q_width as usize,
                        quant_rows,
                        kv_width as usize,
                    )?);
                    let v_out = TensorMut(matrix(
                        &w.qkv,
                        s,
                        self.workspace_rows * (2 * q_width as usize + kv_width as usize),
                        quant_rows,
                        kv_width as usize,
                    )?);
                    layer.linear.run_nvfp4_decode_group(
                        &self.blas,
                        &roles,
                        x,
                        &[q_out, k_out, v_out],
                    )?;
                } else {
                    for (role, width, offset) in [
                        (glm5_next::GLM_ATTN_Q_PROJ, 2 * q_width as usize, 0),
                        (
                            glm5_next::GLM_ATTN_K_PROJ,
                            kv_width as usize,
                            self.workspace_rows * 2 * q_width as usize,
                        ),
                        (
                            glm5_next::GLM_ATTN_V_PROJ,
                            kv_width as usize,
                            self.workspace_rows * (2 * q_width as usize + kv_width as usize),
                        ),
                    ] {
                        layer.linear.run(
                            &self.blas,
                            role,
                            phase,
                            matrix(&w.n, s, 0, quant_rows, hidden)?,
                            &mut TensorMut(matrix(&w.qkv, s, offset, quant_rows, width)?),
                        )?;
                    }
                }
                match phase {
                    ExecutionPhase::Prefill => {
                        #[cfg(feature = "rocm")]
                        {
                            ensure!(
                                self.state.kv[self.model_spec.layers[i].state_index as usize]
                                    .compact
                                    .is_none(),
                                "HIP HD256 prefill requires BF16 KV"
                            );
                            let plans = if self.images.is_some() {
                                image_prefill
                            } else {
                                text_prefill
                            };
                            let plan = plans.select(rows, &FullAttentionPlan::for_rows)?;
                            if self.qwen_device_prefix {
                                FullAttentionOps::run(&plan, s, meta, scratch(&q.scratch, s))?;
                            } else {
                                FullAttentionOps::preprocess(
                                    &plan,
                                    s,
                                    meta,
                                    scratch(&q.scratch, s),
                                )?;
                                let kv =
                                    &self.state.kv[self.model_spec.layers[i].state_index as usize];
                                self.flash
                                    .as_mut()
                                    .context("HIP prefill attention is not bound")?
                                    .run(
                                        &mw.q,
                                        q_width as usize,
                                        &kv.k,
                                        &kv.v,
                                        &mut w.attn,
                                        Shape {
                                            rows,
                                            start: self.position,
                                            q_heads: attention.hq as usize,
                                            kv_heads: attention.hkv as usize,
                                            capacity: self.capacity,
                                            head_dim: 256,
                                            causal: true,
                                            window_left: None,
                                        },
                                    )?;
                            }
                        }
                        #[cfg(feature = "cuda")]
                        {
                            if nested_verify_tcmqa(self.qwen_device_prefix, rows, q.verify_rows)? {
                                let kv =
                                    &self.state.kv[self.model_spec.layers[i].state_index as usize];
                                let plans = if kv.compact.is_some() {
                                    compact_small
                                        .as_ref()
                                        .context("compact verify plan missing")?
                                } else if self.model_spec.moe.is_some() {
                                    image_prefill
                                } else {
                                    text_prefill
                                };
                                let narrowed = plans.select(rows, &FullAttentionPlan::for_rows)?;
                                FullAttentionOps::run(&narrowed, s, meta, scratch(&q.scratch, s))?;
                            } else {
                                let kv =
                                    &self.state.kv[self.model_spec.layers[i].state_index as usize];
                                if let Some(c) = &kv.compact {
                                    let (k, v) = q
                                        .kv_scratch
                                        .as_ref()
                                        .context("compact KV prefill scratch missing")?;
                                    ensure!(
                                        self.images.is_none(),
                                        "8-bit KV is qualified for text only"
                                    );
                                    c.dequant_prefix(
                                        c.view(&kv.k, &kv.v, s),
                                        meta,
                                        k,
                                        v,
                                        self.position,
                                        s,
                                    )?;
                                }
                                let plans = if self.images.is_some() {
                                    image_prefill
                                } else {
                                    text_prefill
                                };
                                let narrowed = plans.select(rows, &FullAttentionPlan::for_rows)?;
                                let prefill: &FullAttentionPlan = &narrowed;
                                FullAttentionOps::preprocess(
                                    prefill,
                                    s,
                                    meta,
                                    scratch(&q.scratch, s),
                                )?;
                                let kv =
                                    &self.state.kv[self.model_spec.layers[i].state_index as usize];
                                let (k_cache, v_cache) = if kv.compact.is_some() {
                                    let (k, v) = q
                                        .kv_scratch
                                        .as_ref()
                                        .context("compact KV prefill scratch missing")?;
                                    (k, v)
                                } else {
                                    (&kv.k, &kv.v)
                                };
                                let shape = Shape {
                                    rows,
                                    start: self.position,
                                    q_heads: attention.hq as usize,
                                    kv_heads: attention.hkv as usize,
                                    capacity: self.capacity,
                                    head_dim: 256,
                                    causal: true,
                                    window_left: None,
                                };
                                self.flash
                                    .as_mut()
                                    .context("Q38 prefill attention is not bound")?
                                    .run(
                                        &mw.q,
                                        q_width as usize,
                                        k_cache,
                                        v_cache,
                                        &mut w.attn,
                                        shape,
                                    )?;
                                if let Some(c) = &kv.compact {
                                    let (k, v) = q
                                        .kv_scratch
                                        .as_ref()
                                        .context("compact KV prefill scratch missing")?;
                                    c.finish(
                                        c.view(&kv.k, &kv.v, s),
                                        meta,
                                        Some((k, v, rows)),
                                        true,
                                        s,
                                    )?;
                                }
                            }
                        }
                    }
                    ExecutionPhase::Decode => {
                        FullAttentionOps::run(decode, s, meta, scratch(&q.scratch, s))?;
                    }
                }
                if !(phase == ExecutionPhase::Decode && decode.fused_decode_gated()) {
                    q.common.gate.sigmoid_mul(
                        s,
                        domain,
                        heads(&w.attn, s, 0, rows, attention.hq, 256)?,
                        heads(&mw.gate, s, 0, rows, attention.hq, 256)?,
                        &mut TensorMut(heads(&w.attn, s, 0, rows, attention.hq, 256)?),
                    )?;
                }
                if self.model_spec.linear_format == crate::model_spec::LinearFormat::Fp8E4m3Channel
                {
                    self.blas.fp8_ops()?.fake_quant(
                        s,
                        &mut TensorMut(matrix(&w.attn, s, 0, quant_rows, q_width as usize)?),
                        Some(domain),
                    )?;
                }
                layer.linear.run(
                    &self.blas,
                    glm5_next::GLM_ATTN_O_PROJ,
                    phase,
                    matrix(&w.attn, s, 0, quant_rows, q_width as usize)?,
                    &mut TensorMut(matrix(&w.out, s, 0, quant_rows, hidden)?),
                )?;
                Ok(())
            })()?,
            BoundMixer::Gdn {
                norm,
                prefill,
                verify,
                decode,
                ..
            } => {
                let mw = mw.context("Q38 mixer work missing")?;
                let spec = gdn.context("GDN mixer has no GDN specification")?;
                let conv = conv_width as usize;
                let value = value_width as usize;
                let hv = spec.hv as usize;
                let a_width = spec.ab_width()? as usize - hv;
                #[cfg(feature = "cuda")]
                let mut gate_projection: Option<GdnGateProjection> = None;
                #[cfg(not(feature = "cuda"))]
                let gate_projection: Option<GdnGateProjection> = None;
                if matches!(
                    spec.gate_mode,
                    crate::plan::op_contract::GdnGateMode::PerChannel { .. }
                ) {
                    project_kda(
                        &layer.linear,
                        &self.blas,
                        s,
                        phase,
                        w,
                        spec,
                        [linear_rows, self.workspace_rows, hidden],
                    )?;
                } else {
                    #[cfg(feature = "cuda")]
                    if trace.is_none()
                        && phase == ExecutionPhase::Decode
                        && rows == 1
                        && let (Some(weight_a), Some(weight_b)) = (
                            layer.linear.bf16_resident("linear_attn.in_proj_a.weight")?,
                            layer.linear.bf16_resident("linear_attn.in_proj_b.weight")?,
                        )
                        && weight_a.shape == [48, 5120]
                        && weight_b.shape == [48, 5120]
                        && self.blas.skinny_grid(crate::backend::setup::LinearShape {
                            rows: 1,
                            output: 48,
                            input: 5120,
                        })? == (48, 1, 1)
                    {
                        let x = matrix(&w.n, s, 0, quant_rows, hidden)?;
                        if decode.decode_gate_projection_ready(phase, x, weight_a, weight_b) {
                            gate_projection = Some(GdnGateProjection {
                                x,
                                weight_a,
                                weight_b,
                            });
                        }
                    }
                    (|| -> Result<()> {
                        let x = matrix(&w.n, s, 0, quant_rows, hidden)?;
                        let roles = [
                            "linear_attn.in_proj_qkv.weight",
                            "linear_attn.in_proj_z.weight",
                        ];
                        let shapes = [
                            [quant_rows as u32, conv as u32],
                            [quant_rows as u32, value as u32],
                        ];
                        if trace.is_none()
                            && layer.linear.nvfp4_decode_group_ready(
                                &self.blas, phase, x.shape, &roles, &shapes,
                            )?
                        {
                            let qkv_out = TensorMut(matrix(&w.qkv, s, 0, quant_rows, conv)?);
                            let z_out = TensorMut(matrix(&mw.gate, s, 0, quant_rows, value)?);
                            layer.linear.run_nvfp4_decode_group(
                                &self.blas,
                                &roles,
                                x,
                                &[qkv_out, z_out],
                            )?;
                            if gate_projection.is_none() {
                                for (role, output, offset, width, proj_rows) in [
                                    (
                                        "linear_attn.in_proj_a.weight",
                                        &mw.ab,
                                        0,
                                        a_width,
                                        linear_rows,
                                    ),
                                    (
                                        "linear_attn.in_proj_b.weight",
                                        &mw.ab,
                                        self.workspace_rows * a_width,
                                        hv,
                                        linear_rows,
                                    ),
                                ] {
                                    layer.linear.run(
                                        &self.blas,
                                        role,
                                        phase,
                                        matrix(&w.n, s, 0, proj_rows, hidden)?,
                                        &mut TensorMut(matrix(
                                            output, s, offset, proj_rows, width,
                                        )?),
                                    )?;
                                }
                            }
                        } else {
                            // BF16 GDN gates retain 2048 rows for both smaller NVFP4 bounds.
                            let ab_rows = if q.nvfp4_buckets != Nvfp4Buckets::None
                                && phase == ExecutionPhase::Prefill
                                && matches!(linear_rows, 1280 | 1536)
                                && self.workspace_rows >= 2048
                            {
                                2048
                            } else {
                                linear_rows
                            };
                            for (role, output, offset, width, proj_rows) in [
                                (
                                    "linear_attn.in_proj_qkv.weight",
                                    &w.qkv,
                                    0,
                                    conv,
                                    quant_rows,
                                ),
                                (
                                    "linear_attn.in_proj_z.weight",
                                    &mw.gate,
                                    0,
                                    value,
                                    quant_rows,
                                ),
                                ("linear_attn.in_proj_a.weight", &mw.ab, 0, a_width, ab_rows),
                                (
                                    "linear_attn.in_proj_b.weight",
                                    &mw.ab,
                                    self.workspace_rows * a_width,
                                    hv,
                                    ab_rows,
                                ),
                            ] {
                                if gate_projection.is_some()
                                    && matches!(
                                        role,
                                        "linear_attn.in_proj_a.weight"
                                            | "linear_attn.in_proj_b.weight"
                                    )
                                {
                                    continue;
                                }
                                layer.linear.run(
                                    &self.blas,
                                    role,
                                    phase,
                                    matrix(&w.n, s, 0, proj_rows, hidden)?,
                                    &mut TensorMut(matrix(output, s, offset, proj_rows, width)?),
                                )?;
                            }
                        }
                        Ok(())
                    })()?
                }
                let mw = w.mixer.as_ref().context("KDA mixer workspace missing")?;
                if self.qwen_device_prefix
                    && let Some(spec_state) = self.spec.as_mut()
                {
                    let gdn_idx = self.model_spec.layers[i].state_index as usize;
                    let input = spec_state
                        .gdn_inputs
                        .get_mut(gdn_idx)
                        .context("GDN verify input slot missing")?;
                    let slots = input.qkv.len() / conv;
                    let capture_rows = rows.min(slots);
                    if capture_rows > 0 {
                        s.memcpy_dtod(
                            &w.qkv.slice(..capture_rows * conv),
                            &mut input.qkv.slice_mut(..capture_rows * conv),
                        )?;
                        s.memcpy_dtod(
                            &mw.ab.slice(..capture_rows * a_width),
                            &mut input.ab.slice_mut(..capture_rows * a_width),
                        )?;
                        s.memcpy_dtod(
                            &mw.ab.slice(
                                self.workspace_rows * a_width
                                    ..(self.workspace_rows + capture_rows) * a_width,
                            ),
                            &mut input
                                .ab
                                .slice_mut(slots * a_width..(slots + capture_rows) * a_width),
                        )?;
                    }
                }
                let narrowed;
                let plan: &GdnPlan = if self.qwen_device_prefix {
                    ensure!(
                        phase == ExecutionPhase::Prefill,
                        "MTP verify must remain Prefill"
                    );
                    verify
                        .get(rows.checked_sub(1).context("MTP verify requires rows")?)
                        .context("MTP verify GDN plan missing")?
                } else {
                    match phase {
                        ExecutionPhase::Prefill => {
                            narrowed =
                                prefill.select(rows, &|plan, rows| plan.for_rows(rows, None))?;
                            &narrowed
                        }
                        ExecutionPhase::Decode => decode.as_ref(),
                    }
                };
                let gated = GatedRmsInput {
                    mode: if matches!(
                        spec.gate_mode,
                        crate::plan::op_contract::GdnGateMode::PerHead
                    ) {
                        crate::backend::gpu::ops::common::GatedRmsMode::SiluBf16
                    } else {
                        crate::backend::gpu::ops::common::GatedRmsMode::SigmoidF32
                    },
                    x: heads(&w.attn, s, 0, rows, spec.hv, spec.dv)?,
                    weight: *norm,
                    gate: heads(&mw.gate, s, 0, rows, spec.hv, spec.dv)?,
                };
                if !GdnOps::run_step(
                    plan,
                    s,
                    meta,
                    phase,
                    scratch(&q.scratch, s),
                    self.qwen_device_prefix,
                    GdnStepFusions {
                        gated: Some(&gated),
                        gate_projection,
                    },
                )? {
                    q.common.norm.rms_gated(
                        s,
                        domain,
                        gated,
                        &mut TensorMut(heads(&w.attn, s, 0, rows, spec.hv, spec.dv)?),
                        spec.rms_eps,
                    )?;
                }
                layer.linear.run(
                    &self.blas,
                    if matches!(
                        spec.gate_mode,
                        crate::plan::op_contract::GdnGateMode::PerChannel { .. }
                    ) {
                        glm5_next::GLM_ATTN_O_PROJ
                    } else {
                        "linear_attn.out_proj.weight"
                    },
                    phase,
                    matrix(&w.attn, s, 0, quant_rows, value)?,
                    &mut TensorMut(matrix(&w.out, s, 0, quant_rows, hidden)?),
                )?;
            }
        }
        let all = all_layers(trace);
        if all || i == self.trace_layer {
            let name = debug_name(trace, i, "mixer_out");
            let mixer_width = match &layer.mixer {
                BoundMixer::Flint { .. } => q_width,
                BoundMixer::Gemma { full, .. } => {
                    self.model_spec.q_heads * if *full { 512 } else { 256 }
                }
                BoundMixer::Attention { .. } => q_width,
                BoundMixer::Gdn { .. } => value_width,
                BoundMixer::Dsa { .. } => q_width,
            };
            trace_value(trace, s, &name, &w.attn, rows, mixer_width as usize)?;
            let name = debug_name(trace, i, "o_proj");
            trace_value(trace, s, &name, &w.out, rows, hidden)?;
            if matches!(self.model_spec.layers[i].mixer, Mixer::Gdn)
                && (!all || i == 0)
                && let Some(t) = trace.as_mut()
            {
                let gdn = gdn.as_ref().context("GDN trace has no GDN specification")?;
                let state = &self.state.gdn[self.model_spec.layers[i].state_index as usize];
                let prefix = if all {
                    format!("{}.{i}", t.prefix)
                } else {
                    t.prefix.to_owned()
                };
                let suffix = if all { ".e2e" } else { "" };
                t.trace.add(
                    format!("{prefix}.debug.gdn_s{suffix}"),
                    vec![gdn.hv as usize, gdn.dk as usize, gdn.dv as usize],
                    s.clone_dtoh(&state.s)?,
                )?;
                t.trace.add(
                    format!("{prefix}.debug.gdn_history{suffix}"),
                    vec![conv_width as usize, gdn.history_width as usize],
                    s.clone_dtoh(&state.history)?,
                )?;
            }
        }
        Ok(())
    }
}
