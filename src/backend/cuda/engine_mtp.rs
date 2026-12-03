//! Single-Engine MTP component shared by generation and numerical probes.
use super::{
    Work, bucketed_prefill_rows,
    qwen::{heads, limits, matrix, scratch, vector},
};
#[cfg(test)]
use crate::backend::cuda::closure::Closure;
use crate::backend::cuda::contracts::{spans_disjoint, view};
#[cfg(test)]
use crate::model_spec::{LayerPlan, Mixer};
use crate::{
    backend::cuda::{
        Device,
        attention_d256::{
            AttentionBindings, FullAttentionOps, FullAttentionPlan, PositionBindings,
        },
        blas::Blas,
        contracts::{RowDomain, Tensor, TensorMut},
        cubin,
        flash::{Flash, Shape},
        linear::LayerLinearPlan,
        ops::{CommonOpsRef, Ops, ResidualRmsInput, RmsMode, RmsOptions, flat},
        state::StateStore,
        weights::WeightCatalog,
    },
    checkpoint::LoadPolicy,
    linear_plan::LayerDequantPlan,
    model_spec::ModelSpec,
    mtp::{HIDDEN, MtpHiddenTap, MtpPlan, MtpRecurrentTap, VOCAB},
    op_contract::ExecutionPhase,
};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, PushKernelArg};
use half::bf16;
#[cfg(test)]
use std::path::Path;
#[cfg(test)]
use std::rc::Rc;
use std::{collections::BTreeMap, sync::Arc};

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
enum Control {
    #[default]
    None,
    SwapConcat,
    ShiftNewPosition,
    StandardNorm,
}

pub(crate) struct MtpRuntime {
    plan: MtpPlan,
    fp16: bool,
    work: Work,
    embedding: CudaSlice<bf16>,
    hidden: CudaSlice<bf16>,
    concat: CudaSlice<bf16>,
    logits: CudaSlice<bf16>,
    positions: CudaSlice<i32>,
    prediction: CudaSlice<u32>,
    arena: CudaSlice<u8>,
    scratch: CudaSlice<u8>,
    mask: CudaSlice<u64>,
    linear: LayerLinearPlan,
    attention: BTreeMap<usize, FullAttentionPlan>,
    max_position: usize,
    head_rows: usize,
    copy_finite: CudaFunction,
    stage_inputs: CudaFunction,
    #[cfg(test)]
    head_runs: usize,
    common: CommonOpsRef,
    flash: Flash,
    kv_ptrs: [u64; 2],
}

struct Execution<'a> {
    device: &'a Device,
    ops: &'a Ops,
    blas: &'a Blas,
    catalog: &'a WeightCatalog,
    embedding: &'a CudaSlice<bf16>,
    head: &'a CudaSlice<bf16>,
}

impl MtpRuntime {
    fn allocation_bytes(&self) -> usize {
        let w = &self.work;
        let bf16_elements = [
            &w.x,
            &w.n,
            &w.qkv,
            &w.attn,
            &w.out,
            &w.gu,
            &w.act,
            &w.logits,
            &self.embedding,
            &self.hidden,
            &self.concat,
            &self.logits,
        ]
        .into_iter()
        .map(CudaSlice::len)
        .sum::<usize>()
            + w.mixer
                .as_ref()
                .map_or(0, |m| m.q.len() + m.gate.len() + m.ab.len());
        bf16_elements * 2
            + (w.ids.len()
                + w.position.len()
                + w.length.len()
                + w.token.len()
                + self.positions.len()
                + self.prediction.len())
                * 4
            + self.mask.len() * 8
            + self.arena.len()
            + self.scratch.len()
            + self.plan.max_rows * 24 * size_of::<f32>() // Flash's setup-bound LSE.
    }
    #[cfg(test)]
    fn new(
        device: &Device,
        spec: &ModelSpec,
        catalog: &WeightCatalog,
        state: &StateStore,
        blas: &Blas,
        plan: MtpPlan,
    ) -> Result<Self> {
        Self::allocate(device, spec, catalog, state, blas, plan, plan.max_rows)
    }
    fn allocate(
        device: &Device,
        spec: &ModelSpec,
        catalog: &WeightCatalog,
        state: &StateStore,
        blas: &Blas,
        plan: MtpPlan,
        head_rows: usize,
    ) -> Result<Self> {
        plan.validate(spec)?;
        let scratch_bytes = plan.memory_with_head_rows(spec, head_rows)?.scratch;
        let dequant = LayerDequantPlan::mtp(&catalog.manifest)?;
        ensure!(
            dequant.bytes as usize == crate::mtp::ARENA_BYTES && dequant.slots.len() == 7,
            "unexpected MTP materialization layout"
        );
        let s = &device.stream;
        let kv_ptrs = check_kv_binding(state, s, plan.capacity, None)?;
        let rows = plan.max_rows;
        let logits_elems = head_rows
            .checked_mul(VOCAB)
            .context("MTP logits extent overflow")?;
        let (copy_finite, stage_inputs) = load_mtp_common_fns(&device.ctx)?;
        let work = Work::new(s, spec, rows)?;
        let embedding = s.alloc_zeros(rows * HIDDEN)?;
        let hidden = s.alloc_zeros(rows * HIDDEN)?;
        let concat = s.alloc_zeros(rows * HIDDEN * 2)?;
        let logits = s.alloc_zeros(logits_elems)?;
        let positions = s.alloc_zeros(rows * 3)?;
        let arena = s.alloc_zeros(dequant.bytes as usize)?;
        let scratch_buffer = s.alloc_zeros(scratch_bytes)?;
        let mask = s.clone_htod(
            &(0..64)
                .map(|i| {
                    if i == 63 {
                        u64::MAX
                    } else {
                        (1u64 << (i + 1)) - 1
                    }
                })
                .collect::<Vec<_>>(),
        )?;
        let mut linear = LayerLinearPlan::bind(&dequant, catalog, Some(&scratch(&arena, s)), s)?;
        linear.materialize(blas, s)?;
        let common = CommonOpsRef::new(&device.ctx)?;
        let mut runtime = Self {
            plan,
            fp16: device.info.arch.fp16_stored_half(),
            work,
            embedding,
            hidden,
            concat,
            logits,
            positions,
            prediction: s.alloc_zeros(2)?,
            arena,
            scratch: scratch_buffer,
            mask,
            linear,
            attention: BTreeMap::new(),
            max_position: spec.max_position as usize,
            head_rows,
            copy_finite,
            stage_inputs,
            #[cfg(test)]
            head_runs: 0,
            common,
            flash: Flash::new(s.clone(), rows, 24, 4, 256)?,
            kv_ptrs,
        };
        runtime.prepare_rows(device, catalog, state, blas, rows)?;
        Ok(runtime)
    }
    fn prepare_rows(
        &mut self,
        device: &Device,
        catalog: &WeightCatalog,
        state: &StateStore,
        blas: &Blas,
        rows: usize,
    ) -> Result<()> {
        ensure!(
            rows > 0 && rows <= self.plan.max_rows,
            "MTP binding exceeds workspace"
        );
        let s = &device.stream;
        check_kv_binding(state, s, self.plan.capacity, Some(self.kv_ptrs))?;
        let linear_rows = mtp_attention_key(ExecutionPhase::Prefill, rows, self.plan.max_rows)?;
        if rows <= self.head_rows {
            blas.prepare_fixed(rows as u32, VOCAB as u32, HIDDEN as u32)?;
        }
        if self.attention.contains_key(&linear_rows) {
            return Ok(());
        }
        self.linear.prepare(blas, linear_rows as u32)?;
        blas.prepare_fixed(1, HIDDEN as u32, (2 * HIDDEN) as u32)?;
        blas.prepare_fixed(linear_rows as u32, HIDDEN as u32, (2 * HIDDEN) as u32)?;
        let attention = if let Some(base) = self.attention.get(&self.plan.max_rows) {
            base.for_rows(linear_rows as u32)?
        } else {
            let mixer = self
                .work
                .mixer
                .as_ref()
                .context("MTP Q/gate buffers missing")?;
            let kv = state.kv.first().context("MTP KV state missing")?;
            FullAttentionOps::prepare_reusing(
                &device.ctx,
                &crate::op_contract::FullAttentionSpec::q38(),
                limits(linear_rows, self.plan.capacity)?,
                AttentionBindings {
                    compact: None,
                    q_gate: heads(&self.work.qkv, s, 0, linear_rows, 24, 512)?,
                    k: heads(
                        &self.work.qkv,
                        s,
                        self.plan.max_rows * 12288,
                        linear_rows,
                        4,
                        256,
                    )?,
                    v: heads(
                        &self.work.qkv,
                        s,
                        self.plan.max_rows * (12288 + 1024),
                        linear_rows,
                        4,
                        256,
                    )?,
                    q: TensorMut(heads(&mixer.q, s, 0, linear_rows, 24, 256)?),
                    gate: Some(TensorMut(heads(&mixer.gate, s, 0, linear_rows, 24, 256)?)),
                    norm_mode: crate::backend::cuda::ops::RmsMode::ZeroCentered,
                    k_cache: TensorMut(view(
                        &kv.k,
                        s,
                        0,
                        [4, self.plan.capacity as u32, 256],
                        [(self.plan.capacity * 256) as u64, 256, 1],
                    )?),
                    v_cache: TensorMut(view(
                        &kv.v,
                        s,
                        0,
                        [4, self.plan.capacity as u32, 256],
                        [(self.plan.capacity * 256) as u64, 256, 1],
                    )?),
                    core_out: TensorMut(heads(&self.work.attn, s, 0, linear_rows, 24, 256)?),
                    q_norm: vector(catalog.bf16("mtp.layers.0.self_attn.q_norm.weight")?, s)?,
                    k_norm: vector(catalog.bf16("mtp.layers.0.self_attn.k_norm.weight")?, s)?,
                    causal_mask: view(&self.mask, s, 0, [64], [1])?,
                    positions: PositionBindings::Axes(view(
                        &self.positions,
                        s,
                        0,
                        [linear_rows as u32, 3],
                        [3, 1],
                    )?),
                },
                self.common.clone(),
                self.attention.values().next(),
            )?
        };
        self.attention.insert(linear_rows, attention);
        Ok(())
    }

    #[cfg(test)]
    fn run(
        &mut self,
        execution: Execution<'_>,
        state: &mut StateStore,
        input: RunInput<'_>,
    ) -> Result<Dump> {
        self.run_inner(
            execution,
            state,
            input,
            None,
            self.plan.phase,
            OutputMode::Predict,
        )
    }
    #[cfg(test)]
    fn run_decode(
        &mut self,
        execution: Execution<'_>,
        state: &mut StateStore,
        input: RunInput<'_>,
        output: OutputMode,
    ) -> Result<Dump> {
        let output = if output == OutputMode::Predict && !input.detailed {
            OutputMode::PredictDevice
        } else {
            output
        };
        self.run_inner(
            execution,
            state,
            input,
            None,
            ExecutionPhase::Decode,
            output,
        )
    }
    fn run_prefill(
        &mut self,
        execution: Execution<'_>,
        state: &mut StateStore,
        prefix: usize,
        ids: &[u32],
        hidden: Tensor<bf16, 2>,
    ) -> Result<()> {
        self.run_inner(
            execution,
            state,
            RunInput {
                prefix,
                ids,
                device_ids: None,
                hidden: &[],
                detailed: false,
                #[cfg(test)]
                control: Control::None,
            },
            Some(hidden),
            ExecutionPhase::Prefill,
            OutputMode::StateOnly,
        )?;
        Ok(())
    }
    fn run_device(
        &mut self,
        execution: Execution<'_>,
        state: &mut StateStore,
        prefix: usize,
        input: ((Tensor<u32, 1>, usize), Tensor<bf16, 2>, Tensor<u32, 1>),
        phase: ExecutionPhase,
        output: OutputMode,
    ) -> Result<()> {
        self.run_inner(
            execution,
            state,
            RunInput {
                prefix,
                ids: &[],
                device_ids: Some((input.0.0, input.0.1, input.2)),
                hidden: &[],
                detailed: false,
                #[cfg(test)]
                control: Control::None,
            },
            Some(input.1),
            phase,
            output,
        )?;
        Ok(())
    }
    fn run_inner(
        &mut self,
        execution: Execution<'_>,
        state: &mut StateStore,
        input: RunInput<'_>,
        device_hidden: Option<Tensor<bf16, 2>>,
        phase: ExecutionPhase,
        output: OutputMode,
    ) -> Result<Dump> {
        let Execution {
            device,
            ops,
            blas,
            catalog,
            embedding,
            head,
        } = execution;
        let RunInput {
            prefix,
            ids,
            device_ids,
            hidden,
            #[cfg(test)]
            control,
            detailed,
        } = input;
        #[cfg(test)]
        let (shift_position, standard_norm, swap_concat) = (
            matches!(control, Control::ShiftNewPosition),
            matches!(control, Control::StandardNorm),
            matches!(control, Control::SwapConcat),
        );
        #[cfg(not(test))]
        let (shift_position, standard_norm, swap_concat) = (false, false, false);
        let (rows, device_source) = if let Some((source, offset, _)) = device_ids {
            let pointer = source.element_ptr(offset)?;
            (source.shape[0] as usize - offset, Some(pointer))
        } else {
            (ids.len(), None)
        };
        self.plan
            .check_absolute_rows(prefix, rows, self.max_position)?;
        validate_run_contract(
            rows,
            phase,
            output,
            self.head_rows,
            device_ids.is_some(),
            embedding.len(),
        )?;
        check_kv_binding(
            state,
            &device.stream,
            self.plan.capacity,
            Some(self.kv_ptrs),
        )?;
        let linear_rows = mtp_attention_key(phase, rows, self.plan.max_rows)?;
        let attention = self
            .attention
            .get(&linear_rows)
            .context("MTP rows were not bound before Ready")?;
        ensure!(
            device_hidden.is_some() || hidden.len() == rows * HIDDEN,
            "MTP call does not match bound rows/hidden"
        );
        ensure!(
            ids.iter().all(|&t| (t as usize) < VOCAB),
            "invalid MTP token"
        );
        let hidden = mtp_hidden_words(hidden, self.fp16)?;
        let s = &device.stream;
        if let Some((source, _, flag)) = device_ids {
            source.validate()?;
            flag.validate()?;
            ensure!(
                source.stride == [1] && flag.stride == [1] && !detailed,
                "invalid device MTP IDs"
            );
            let destination = view(&self.work.ids, s, 0, [rows as u32], [1])?;
            let source_ptr = device_source.context("device MTP source missing")?;
            let flag_ptr = flag.element_ptr(flag.shape[0] as usize - 1)?;
            let seq = state.sequence.as_mut().context("MTP sequence missing")?;
            ensure!(seq.len() >= 8, "MTP sequence buffer too small");
            let pos_ptr = self.positions.device_ptr(s).0;
            let seq_ptr = seq.device_ptr(s).0;
            check_stage_input_spans(
                source_ptr,
                destination.ptr,
                flag_ptr,
                pos_ptr,
                seq_ptr,
                rows,
            )?;
            unsafe {
                s.launch_builder(&self.stage_inputs)
                    .arg(&source_ptr)
                    .arg(&destination.ptr)
                    .arg(&self.positions)
                    .arg(seq)
                    .arg(&(rows as u32))
                    .arg(&(prefix as i32))
                    .arg(&(self.plan.capacity as i32))
                    .arg(&(VOCAB as u32))
                    .arg(&flag_ptr)
                    .launch(flat(rows))?;
            }
        } else {
            state.set_sequence(s, prefix as u32, rows as u32, self.plan.max_rows as u32)?;
            s.memcpy_htod(ids, &mut self.work.ids.slice_mut(..rows))?;
        }
        if let Some(source) = device_hidden {
            source.validate()?;
            ensure!(
                source.shape == [rows as u32, HIDDEN as u32]
                    && source.stride == [HIDDEN as u64, 1]
                    && !detailed,
                "invalid device MTP hidden view"
            );
            let destination = matrix(&self.hidden, s, 0, rows, HIDDEN)?;
            unsafe {
                if output == OutputMode::Queued {
                    let bytes = rows * HIDDEN * size_of::<bf16>();
                    if source.ptr != destination.ptr {
                        ensure!(
                            spans_disjoint(
                                source.ptr,
                                bytes as u64,
                                destination.ptr,
                                bytes as u64,
                            )?,
                            "device MTP hidden overlaps workspace"
                        );
                        cudarc::driver::result::memcpy_dtod_async(
                            destination.ptr,
                            source.ptr,
                            bytes,
                            s.cu_stream(),
                        )?;
                    }
                } else if output != OutputMode::Repair {
                    s.launch_builder(&self.copy_finite)
                        .arg(&source.ptr)
                        .arg(&destination.ptr)
                        .arg(&((rows * HIDDEN) as u64))
                        .launch(flat(rows * HIDDEN))?;
                }
            }
        } else {
            s.memcpy_htod(hidden.as_ref(), &mut self.hidden.slice_mut(..rows * HIDDEN))?;
        }
        let axes: Vec<i32> = (0..if device_ids.is_none() { rows } else { 0 })
            .flat_map(|r| {
                let pos = (prefix + r + 1) as i32 + i32::from(shift_position);
                [pos; 3]
            })
            .collect();
        if device_ids.is_none() {
            s.memcpy_htod(&axes, &mut self.positions.slice_mut(..rows * 3))?;
        }
        let domain = RowDomain {
            meta: state.seq_ref(s)?,
            row_base: 0,
            row_capacity: rows as u32,
        };
        let options = RmsOptions {
            mode: if standard_norm {
                RmsMode::Standard
            } else {
                RmsMode::ZeroCentered
            },
            eps: 1e-6,
        };
        let mut dump = Dump {
            fp16: self.fp16,
            ..Dump::default()
        };
        let dumping = detailed || output == OutputMode::Predict;
        if dumping {
            dump.i32("positions", vec![rows, 3], &axes)?;
            dump.u32("input_ids", vec![rows], ids)?;
        }
        if detailed {
            dump.bf16("hidden_input", vec![rows, HIDDEN], hidden.to_vec())?;
        }
        unsafe {
            s.launch_builder(&ops.embed)
                .arg(embedding)
                .arg(&self.work.ids)
                .arg(&mut self.embedding)
                .arg(&(rows as i32))
                .arg(&(HIDDEN as i32))
                .launch(flat(rows * HIDDEN))?;
        }
        if detailed {
            dump.device("embedding", s, &self.embedding, 0, rows, HIDDEN)?;
        }
        let repair_hidden = direct_repair_hidden(output, device_hidden);
        for (is_hidden, weight_name, buffer) in [
            (false, "mtp.pre_fc_norm_embedding.weight", &self.embedding),
            (true, "mtp.pre_fc_norm_hidden.weight", &self.hidden),
        ] {
            let half = usize::from(is_hidden ^ swap_concat);
            let input_view = if is_hidden && let Some(source) = repair_hidden {
                unsafe {
                    Tensor::new(
                        source.ptr,
                        [rows as u32, 1, HIDDEN as u32],
                        [HIDDEN as u64, HIDDEN as u64, 1],
                        source.span_bytes,
                    )?
                }
            } else {
                heads(buffer, s, 0, rows, 1, HIDDEN as u32)?
            };
            let output = view(
                &self.concat,
                s,
                half * HIDDEN,
                [rows as u32, 1, HIDDEN as u32],
                [(2 * HIDDEN) as u64, HIDDEN as u64, 1],
            )?;
            self.common.norm.rms_with(
                s,
                domain,
                input_view,
                vector(catalog.bf16(weight_name)?, s)?,
                &mut TensorMut(output),
                options,
            )?;
        }
        if detailed {
            let cat = s.clone_dtoh(&self.concat.slice(..rows * 2 * HIDDEN))?;
            for (name, half) in [("pre_fc_norm_embedding", 0), ("pre_fc_norm_hidden", 1)] {
                let half = half ^ usize::from(swap_concat);
                dump.bf16(
                    name,
                    vec![rows, HIDDEN],
                    cat.as_chunks::<{ 2 * HIDDEN }>()
                        .0
                        .iter()
                        .flat_map(|row| row[half * HIDDEN..(half + 1) * HIDDEN].iter().copied())
                        .collect(),
                )?;
            }
            dump.bf16("concat", vec![rows, 2 * HIDDEN], cat)?;
        }
        let fc_weight = catalog.linear_ref("mtp.fc.weight", s)?;
        output.for_each_fc(linear_rows, |row, count| {
            blas.linear_typed(
                phase,
                fc_weight,
                matrix(&self.concat, s, row * 2 * HIDDEN, count, 2 * HIDDEN)?,
                &mut TensorMut(matrix(&self.work.x, s, row * HIDDEN, count, HIDDEN)?),
            )
        })?;
        if detailed {
            dump.device("fc", s, &self.work.x, 0, rows, HIDDEN)?;
        }
        let norm = |x: &CudaSlice<bf16>, y: &CudaSlice<bf16>, name: &str| {
            self.common.norm.rms_with(
                s,
                domain,
                heads(x, s, 0, rows, 1, HIDDEN as u32)?,
                vector(catalog.bf16(name)?, s)?,
                &mut TensorMut(heads(y, s, 0, rows, 1, HIDDEN as u32)?),
                RmsOptions {
                    mode: RmsMode::ZeroCentered,
                    eps: 1e-6,
                },
            )
        };
        norm(
            &self.work.x,
            &self.work.n,
            "mtp.layers.0.input_layernorm.weight",
        )?;
        if detailed {
            dump.device("norm1", s, &self.work.n, 0, rows, HIDDEN)?;
        }
        for (role, width, offset) in [
            ("self_attn.q_proj.weight", 12288, 0),
            ("self_attn.k_proj.weight", 1024, self.plan.max_rows * 12288),
            (
                "self_attn.v_proj.weight",
                1024,
                self.plan.max_rows * (12288 + 1024),
            ),
        ] {
            self.linear.run(
                blas,
                role,
                phase,
                matrix(&self.work.n, s, 0, linear_rows, HIDDEN)?,
                &mut TensorMut(matrix(&self.work.qkv, s, offset, linear_rows, width)?),
            )?;
            if detailed {
                dump.device(role, s, &self.work.qkv, offset, rows, width)?;
            }
        }
        let mixer = self.work.mixer.as_ref().context("MTP mixer work missing")?;
        if detailed {
            self.common.norm.rms_with(
                s,
                domain,
                view(
                    &self.work.qkv,
                    s,
                    0,
                    [rows as u32, 24, 256],
                    [12288, 512, 1],
                )?,
                vector(catalog.bf16("mtp.layers.0.self_attn.q_norm.weight")?, s)?,
                &mut TensorMut(heads(&mixer.q, s, 0, rows, 24, 256)?),
                RmsOptions {
                    mode: RmsMode::ZeroCentered,
                    eps: 1e-6,
                },
            )?;
            dump.device("q_norm", s, &mixer.q, 0, rows, 6144)?;
            self.common.norm.rms_with(
                s,
                domain,
                heads(&self.work.qkv, s, self.plan.max_rows * 12288, rows, 4, 256)?,
                vector(catalog.bf16("mtp.layers.0.self_attn.k_norm.weight")?, s)?,
                &mut TensorMut(heads(&self.work.n, s, 0, rows, 4, 256)?),
                RmsOptions {
                    mode: RmsMode::ZeroCentered,
                    eps: 1e-6,
                },
            )?;
            dump.device("k_norm", s, &self.work.n, 0, rows, 1024)?;
        }
        let kv = state.kv.first().context("MTP KV state missing")?;
        match output.attention_phase(phase) {
            ExecutionPhase::Prefill => {
                FullAttentionOps::preprocess(attention, s, domain.meta, scratch(&self.scratch, s))?;
                self.flash.run(
                    &mixer.q,
                    6144,
                    &kv.k,
                    &kv.v,
                    &mut self.work.attn,
                    Shape {
                        rows,
                        start: prefix,
                        q_heads: 24,
                        kv_heads: 4,
                        capacity: self.plan.capacity,
                        head_dim: 256,
                        causal: true,
                        window_left: None,
                    },
                )?;
            }
            ExecutionPhase::Decode => {
                FullAttentionOps::run(attention, s, domain.meta, scratch(&self.scratch, s))?
            }
        }
        if detailed {
            dump.device("q_rope", s, &mixer.q, 0, rows, 6144)?;
            dump.device("attention_gate", s, &mixer.gate, 0, rows, 6144)?;
            dump.device("attention_core", s, &self.work.attn, 0, rows, 6144)?;
            for (name, buf) in [("k_cache", &kv.k), ("v_cache", &kv.v)] {
                dump.bf16(name, vec![4, self.plan.capacity, 256], s.clone_dtoh(buf)?)?;
            }
        }
        self.common.gate.sigmoid_mul(
            s,
            domain,
            heads(&self.work.attn, s, 0, rows, 24, 256)?,
            heads(&mixer.gate, s, 0, rows, 24, 256)?,
            &mut TensorMut(heads(&self.work.attn, s, 0, rows, 24, 256)?),
        )?;
        if detailed {
            dump.device("attention_gated", s, &self.work.attn, 0, rows, 6144)?;
        }
        self.linear.run(
            blas,
            "self_attn.o_proj.weight",
            phase,
            matrix(&self.work.attn, s, 0, linear_rows, 6144)?,
            &mut TensorMut(matrix(&self.work.out, s, 0, linear_rows, HIDDEN)?),
        )?;
        if detailed {
            dump.device("o_proj", s, &self.work.out, 0, rows, HIDDEN)?;
        }
        let add_norm =
            |x: &CudaSlice<bf16>, r: &CudaSlice<bf16>, y: &CudaSlice<bf16>, name: &str| {
                self.common.norm.rms_add_with(
                    s,
                    domain,
                    ResidualRmsInput {
                        x: &mut TensorMut(heads(x, s, 0, rows, 1, HIDDEN as u32)?),
                        residual: heads(r, s, 0, rows, 1, HIDDEN as u32)?,
                        weight: vector(catalog.bf16(name)?, s)?,
                    },
                    &mut TensorMut(heads(y, s, 0, rows, 1, HIDDEN as u32)?),
                    RmsOptions {
                        mode: RmsMode::ZeroCentered,
                        eps: 1e-6,
                    },
                )
            };
        add_norm(
            &self.work.x,
            &self.work.out,
            &self.work.n,
            "mtp.layers.0.post_attention_layernorm.weight",
        )?;
        if detailed {
            dump.device("residual1", s, &self.work.x, 0, rows, HIDDEN)?;
            dump.device("norm2", s, &self.work.n, 0, rows, HIDDEN)?;
        }
        for (role, offset) in [
            ("mlp.gate_proj.weight", 0),
            ("mlp.up_proj.weight", self.plan.max_rows * 17408),
        ] {
            self.linear.run(
                blas,
                role,
                phase,
                matrix(&self.work.n, s, 0, linear_rows, HIDDEN)?,
                &mut TensorMut(matrix(&self.work.gu, s, offset, linear_rows, 17408)?),
            )?;
            if detailed {
                dump.device(role, s, &self.work.gu, offset, rows, 17408)?;
            }
        }
        let gate = heads(&self.work.gu, s, 0, rows, 1, 17408)?;
        let up = heads(&self.work.gu, s, self.plan.max_rows * 17408, rows, 1, 17408)?;
        let mut activated = TensorMut(heads(&self.work.act, s, 0, rows, 1, 17408)?);
        self.common
            .gate
            .swiglu(s, domain, gate, up, &mut activated)?;
        if detailed {
            dump.device("mlp_activation", s, &self.work.act, 0, rows, 17408)?;
        }
        self.linear.run(
            blas,
            "mlp.down_proj.weight",
            phase,
            matrix(&self.work.act, s, 0, linear_rows, 17408)?,
            &mut TensorMut(matrix(&self.work.out, s, 0, linear_rows, HIDDEN)?),
        )?;
        if detailed {
            dump.device("mlp_down", s, &self.work.out, 0, rows, HIDDEN)?;
        }
        add_norm(
            &self.work.x,
            &self.work.out,
            &self.work.n,
            "mtp.norm.weight",
        )?;
        if detailed {
            dump.device("pre_mtp_norm", s, &self.work.x, 0, rows, HIDDEN)?;
            dump.device("post_mtp_norm", s, &self.work.n, 0, rows, HIDDEN)?;
        }
        if output == OutputMode::Repair {
            return Ok(dump);
        }
        if output == OutputMode::StateOnly {
            if phase == ExecutionPhase::Decode {
                // Host check, not a GPU trap: repair failures stay recoverable by the transaction restore.
                ensure!(
                    s.clone_dtoh(&self.work.n.slice(..rows * HIDDEN))?
                        .iter()
                        .all(|&h| stored_half_finite(h, self.fp16)),
                    "nonfinite MTP normalized hidden"
                );
            } else {
                let source = matrix(&self.work.n, s, 0, rows, HIDDEN)?;
                let destination = matrix(&self.hidden, s, 0, rows, HIDDEN)?;
                unsafe {
                    s.launch_builder(&self.copy_finite)
                        .arg(&source.ptr)
                        .arg(&destination.ptr)
                        .arg(&((rows * HIDDEN) as u64))
                        .launch(flat(rows * HIDDEN))?;
                }
            }
            return Ok(dump);
        }
        #[cfg(test)]
        {
            self.head_runs += 1;
        }
        blas.linear_typed(
            phase,
            crate::backend::cuda::linear::LinearWeightRef::Bf16(matrix(head, s, 0, VOCAB, HIDDEN)?),
            matrix(&self.work.n, s, 0, rows, HIDDEN)?,
            &mut TensorMut(matrix(&self.logits, s, 0, rows, VOCAB)?),
        )?;
        if matches!(output, OutputMode::PredictDevice | OutputMode::Queued) {
            ensure!(rows == 1, "device draft head requires one row");
            if output == OutputMode::PredictDevice {
                s.memset_zeros(&mut self.prediction)?;
            }
            unsafe {
                s.launch_builder(&ops.argmax)
                    .arg(&self.logits)
                    .arg(&mut self.prediction.slice_mut(..1))
                    .arg(&(VOCAB as i32))
                    .launch(crate::backend::cuda::ops::grid(1, 1024))?;
            }
            if output == OutputMode::PredictDevice {
                unsafe {
                    s.launch_builder(&ops.finite_bf16)
                        .arg(&self.logits)
                        .arg(&mut self.prediction.slice_mut(1..2))
                        .arg(&(VOCAB as u64))
                        .launch(flat(VOCAB))?;
                }
                let result = s.clone_dtoh(&self.prediction)?;
                ensure!(result[1] == 0, "nonfinite MTP dump logits");
                ensure!((result[0] as usize) < VOCAB, "invalid MTP argmax ID");
                dump.prediction = Some(result[0]);
            }
        } else {
            dump.device("logits", s, &self.logits, 0, rows, VOCAB)?;
        }
        Ok(dump)
    }
}

fn load_mtp_common_fns(ctx: &Arc<CudaContext>) -> Result<(CudaFunction, CudaFunction)> {
    let module = cubin::module(ctx, "q38_common")?;
    Ok((
        module.load_function("q38_copy_finite_bf16")?,
        module.load_function("q38_stage_inputs")?,
    ))
}

fn mtp_attention_key(phase: ExecutionPhase, rows: usize, max_rows: usize) -> Result<usize> {
    let rows_u32 = u32::try_from(rows).context("MTP rows exceed u32")?;
    let max_u32 = u32::try_from(max_rows).context("MTP max_rows exceeds u32")?;
    if phase == ExecutionPhase::Prefill {
        Ok(bucketed_prefill_rows(rows_u32, max_u32)? as usize)
    } else {
        ensure!(
            rows > 0 && rows <= max_rows,
            "MTP rows {rows} outside workspace {max_rows}"
        );
        Ok(rows)
    }
}

fn validate_run_contract(
    rows: usize,
    phase: ExecutionPhase,
    output: OutputMode,
    head_rows: usize,
    device_ids: bool,
    embedding_len: usize,
) -> Result<()> {
    ensure!(
        rows > 0 && rows <= usize::from(u16::MAX),
        "MTP rows {rows} outside kernel grid limit 1..={}",
        u16::MAX
    );
    ensure!(
        phase != ExecutionPhase::Decode || rows == 1,
        "MTP decode requires one row"
    );
    ensure!(
        output != OutputMode::Repair || rows <= 4,
        "canonical MTP repair requires one to four rows"
    );
    ensure!(
        !matches!(output, OutputMode::PredictDevice | OutputMode::Queued) || rows == 1,
        "device draft head requires one row"
    );
    ensure!(
        matches!(output, OutputMode::StateOnly | OutputMode::Repair) || rows <= head_rows,
        "MTP head rows exceed binding"
    );
    ensure!(
        !device_ids || !matches!(output, OutputMode::Predict | OutputMode::PredictDevice),
        "device MTP IDs are incompatible with host Predict/PredictDevice modes"
    );
    let expected_embed = VOCAB
        .checked_mul(HIDDEN)
        .context("MTP embedding extent overflow")?;
    ensure!(
        embedding_len == expected_embed,
        "MTP embedding length {embedding_len} differs from expected {expected_embed}"
    );
    Ok(())
}

fn direct_repair_hidden(
    output: OutputMode,
    device_hidden: Option<Tensor<bf16, 2>>,
) -> Option<Tensor<bf16, 2>> {
    if output == OutputMode::Repair {
        device_hidden
    } else {
        None
    }
}

fn check_stage_input_spans(
    source_ptr: u64,
    dst_ptr: u64,
    flag_ptr: u64,
    pos_ptr: u64,
    seq_ptr: u64,
    rows: usize,
) -> Result<()> {
    let id_bytes = (rows as u64)
        .checked_mul(4)
        .context("MTP stage IDs byte extent overflow")?;
    let pos_bytes = (rows as u64)
        .checked_mul(12)
        .context("MTP stage positions byte extent overflow")?;
    ensure!(
        source_ptr == dst_ptr || spans_disjoint(source_ptr, id_bytes, dst_ptr, id_bytes)?,
        "device MTP IDs partially overlap workspace"
    );
    for (name, ptr, bytes) in [
        ("ids", dst_ptr, id_bytes),
        ("positions", pos_ptr, pos_bytes),
        ("sequence", seq_ptr, 32u64),
    ] {
        ensure!(
            spans_disjoint(flag_ptr, 4, ptr, bytes)?,
            "device MTP flag overlaps {name}"
        );
    }
    Ok(())
}

fn check_kv_binding(
    state: &StateStore,
    s: &Arc<CudaStream>,
    capacity: usize,
    expected: Option<[u64; 2]>,
) -> Result<[u64; 2]> {
    let kv = state.kv.first().context("MTP KV state missing")?;
    ensure!(kv.compact.is_none(), "MTP requires dense BF16 KV cache");
    let required = capacity
        .checked_mul(4 * 256)
        .context("MTP KV extent overflow")?;
    ensure!(
        kv.k.len() >= required && kv.v.len() >= required,
        "MTP KV cache too small for capacity {capacity}"
    );
    let ptrs = [kv.k.device_ptr(s).0, kv.v.device_ptr(s).0];
    if let Some(bound) = expected {
        ensure!(
            ptrs == bound,
            "MTP state KV pointers do not match bound runtime"
        );
    }
    Ok(ptrs)
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn mtp_attention_key_matches_prefill_bucket_and_decode_exact() -> Result<()> {
        assert_eq!(mtp_attention_key(ExecutionPhase::Prefill, 20, 64)?, 32);
        assert_eq!(mtp_attention_key(ExecutionPhase::Prefill, 16, 64)?, 16);
        assert_eq!(mtp_attention_key(ExecutionPhase::Prefill, 64, 64)?, 64);
        assert_eq!(mtp_attention_key(ExecutionPhase::Decode, 1, 64)?, 1);
        assert!(mtp_attention_key(ExecutionPhase::Prefill, 0, 64).is_err());
        assert!(mtp_attention_key(ExecutionPhase::Prefill, 65, 64).is_err());
        Ok(())
    }

    #[test]
    fn run_contract_rejects_invalid_output_device_and_overlap_mutants() -> Result<()> {
        let embed_len = VOCAB * HIDDEN;
        validate_run_contract(
            1,
            ExecutionPhase::Decode,
            OutputMode::Queued,
            1,
            true,
            embed_len,
        )?;
        validate_run_contract(
            4,
            ExecutionPhase::Prefill,
            OutputMode::Repair,
            1,
            true,
            embed_len,
        )?;
        assert!(
            validate_run_contract(
                2,
                ExecutionPhase::Prefill,
                OutputMode::PredictDevice,
                4,
                false,
                embed_len
            )
            .is_err()
        );
        assert!(
            validate_run_contract(
                2,
                ExecutionPhase::Prefill,
                OutputMode::Queued,
                4,
                true,
                embed_len
            )
            .is_err()
        );
        assert!(
            validate_run_contract(
                1,
                ExecutionPhase::Decode,
                OutputMode::PredictDevice,
                1,
                true,
                embed_len
            )
            .is_err()
        );
        assert!(
            validate_run_contract(
                1,
                ExecutionPhase::Decode,
                OutputMode::Predict,
                1,
                true,
                embed_len
            )
            .is_err()
        );
        assert!(
            validate_run_contract(
                usize::from(u16::MAX) + 1,
                ExecutionPhase::Prefill,
                OutputMode::StateOnly,
                1,
                false,
                embed_len
            )
            .is_err()
        );
        assert!(
            validate_run_contract(
                1,
                ExecutionPhase::Decode,
                OutputMode::Queued,
                1,
                true,
                embed_len - 1
            )
            .is_err()
        );

        check_stage_input_spans(0x1000, 0x1000, 0x2000, 0x3000, 0x4000, 4)?;
        check_stage_input_spans(0x1000, 0x1100, 0x2000, 0x3000, 0x4000, 4)?;
        assert!(check_stage_input_spans(0x1000, 0x1004, 0x2000, 0x3000, 0x4000, 4).is_err());
        assert!(check_stage_input_spans(0x1000, 0x1100, 0x1104, 0x3000, 0x4000, 4).is_err());
        assert!(check_stage_input_spans(0x1000, 0x1100, 0x3008, 0x3000, 0x4000, 4).is_err());
        assert!(check_stage_input_spans(0x1000, 0x1100, 0x4010, 0x3000, 0x4000, 4).is_err());
        Ok(())
    }

    #[test]
    fn direct_repair_hidden_only_bypasses_copy_for_repair_mode() -> Result<()> {
        let src = unsafe {
            Tensor::<bf16, 2>::new(
                0x10000,
                [4, HIDDEN as u32],
                [HIDDEN as u64, 1],
                (4 * HIDDEN * 2) as u64,
            )?
        };
        assert!(direct_repair_hidden(OutputMode::Repair, Some(src)).is_some());
        assert!(direct_repair_hidden(OutputMode::Queued, Some(src)).is_none());
        assert!(direct_repair_hidden(OutputMode::StateOnly, Some(src)).is_none());
        assert!(direct_repair_hidden(OutputMode::Repair, None).is_none());
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputMode {
    Predict,
    PredictDevice,
    StateOnly,
    Queued,
    Repair,
}

impl OutputMode {
    fn for_each_fc(
        self,
        rows: usize,
        mut run: impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<()> {
        if self == Self::Repair {
            for row in 0..rows {
                run(row, 1)?;
            }
            Ok(())
        } else {
            run(0, rows)
        }
    }
    fn attention_phase(self, phase: ExecutionPhase) -> ExecutionPhase {
        if self == Self::Repair {
            ExecutionPhase::Decode
        } else {
            phase
        }
    }
}

struct RunInput<'a> {
    prefix: usize,
    ids: &'a [u32],
    device_ids: Option<(Tensor<u32, 1>, usize, Tensor<u32, 1>)>,
    hidden: &'a [bf16],
    #[cfg(test)]
    control: Control,
    detailed: bool,
}

#[cfg(test)]
#[test]
#[ignore = "requires CUDA and compute_75 PTX for a cross-device FP16 control"]
fn mtp_physical_half_copy_and_sampler_gpu() -> Result<()> {
    use std::process::Command;
    let device = Device::new(0)?;
    let s = &device.stream;
    let virtual_75 = !device.info.arch.fp16_stored_half();
    let module = |name: &str, key: &str| -> Result<_> {
        if virtual_75 {
            let ptx = std::fs::read_to_string(std::env::var(key)?)?;
            Ok(device.ctx.load_module(cudarc::nvrtc::Ptx::from_src(ptx))?)
        } else {
            cubin::module(&device.ctx, name)
        }
    };
    let copy =
        module("q38_common", "FF_MTP_COPY_SM75_PTX")?.load_function("q38_copy_finite_bf16")?;
    let sample = module("sample", "FF_MTP_SAMPLE_SM75_PTX")?;
    let finite = sample.load_function("finite_bf16")?;
    let argmax = sample.load_function("argmax")?;
    let argmax_rows = sample.load_function("argmax_rows_bf16")?;
    let head = sample.load_function("lm_head_f32")?;
    let head_input = s.clone_htod(&[bf16::from_bits(0x4000)])?;
    let head_weight = s.clone_htod(&[bf16::ONE])?;
    let mut head_logit = s.alloc_zeros::<f32>(1)?;
    unsafe {
        s.launch_builder(&head)
            .arg(&head_input)
            .arg(&head_weight)
            .arg(&mut head_logit)
            .arg(&1i32)
            .arg(&1i32)
            .launch(crate::backend::cuda::ops::grid(1, 256))?;
    }
    assert_eq!(s.clone_dtoh(&head_logit)?, [2.0]);
    let vocab = 248320usize;
    let mut words = vec![bf16::from_bits(0x3800); vocab];
    words[7] = bf16::from_bits(0x3c00);
    words[1025] = words[7];
    let bad_copy = std::env::var_os("FF_MTP_FP16_COPY_CONTROL").is_some();
    if bad_copy {
        words[vocab - 1] = bf16::from_bits(0x7e00);
    }
    let mut input = s.clone_htod(&words)?;
    let mut output = s.alloc_zeros::<bf16>(vocab)?;
    let mut id = s.alloc_zeros::<u32>(1)?;
    let mut flag = s.alloc_zeros::<u32>(1)?;
    device.finish_upload()?;
    let copied = unsafe {
        s.launch_builder(&copy)
            .arg(&input)
            .arg(&mut output)
            .arg(&(vocab as u64))
            .launch(flat(vocab))
    };
    if bad_copy {
        let status = copied.and_then(|_| s.synchronize());
        use cudarc::driver::sys::CUresult::{
            CUDA_ERROR_ILLEGAL_INSTRUCTION, CUDA_ERROR_LAUNCH_FAILED,
        };
        ensure!(
            matches!(
                status,
                Err(cudarc::driver::DriverError(
                    CUDA_ERROR_ILLEGAL_INSTRUCTION | CUDA_ERROR_LAUNCH_FAILED
                ))
            ),
            "FP16 nonfinite copy control returned {status:?}"
        );
        println!("MTP_FP16_COPY_CONTROL rejected {status:?}");
        std::io::Write::flush(&mut std::io::stdout())?;
        std::process::exit(0);
    }
    copied?;
    ensure!(
        s.clone_dtoh(&output)? == words,
        "finite FP16 copy changed bits"
    );
    for (width, last_word, expected_flag, expected_id) in [
        (vocab, 0x3800, 0, 7),
        (vocab, 0x7c00, 1, (vocab - 1) as u32),
        (vocab, 0x7e00, 1, 7),
        (vocab, 0xfc00, 1, 7),
        (vocab, 0x3800, 0, 7),
        (vocab - 1, 0x7e00, 1, 7),
    ] {
        s.memcpy_htod(
            &[bf16::from_bits(last_word)],
            &mut input.slice_mut(width - 1..width),
        )?;
        s.memset_zeros(&mut flag)?;
        unsafe {
            s.launch_builder(&finite)
                .arg(&input)
                .arg(&mut flag)
                .arg(&(width as u64))
                .launch(flat(width))?;
            s.launch_builder(&argmax)
                .arg(&input)
                .arg(&mut id)
                .arg(&(width as i32))
                .launch(crate::backend::cuda::ops::grid(1, 1024))?;
        }
        assert_eq!(s.clone_dtoh(&flag)?, [expected_flag]);
        assert_eq!(
            s.clone_dtoh(&id)?,
            [expected_id],
            "argmax {width} {last_word:#06x}"
        );
    }
    let valid_rows = s.clone_htod(&[2i32])?;
    for width in [32, 31] {
        let mut rows = vec![bf16::from_bits(0xfe00); 3 * width];
        rows[..width].fill(bf16::from_bits(0x3800));
        rows[7] = bf16::from_bits(0x3c00);
        rows[23] = rows[7];
        rows[width - 1] = bf16::from_bits(0x7e00);
        let logits = s.clone_htod(&rows)?;
        let mut ids = s.clone_htod(&[13u32; 3])?;
        unsafe {
            s.launch_builder(&argmax_rows)
                .arg(&logits)
                .arg(&mut ids)
                .arg(&(width as i32))
                .arg(&valid_rows)
                .launch(crate::backend::cuda::ops::grid(3, 1024))?;
        }
        assert_eq!(
            s.clone_dtoh(&ids)?,
            [7, u32::MAX, 13],
            "batched argmax {width}"
        );
    }
    let result = Command::new(std::env::current_exe()?)
        .args([
            "backend::cuda::engine::mtp::mtp_physical_half_copy_and_sampler_gpu",
            "--exact",
            "--include-ignored",
            "--test-threads=1",
            "--nocapture",
        ])
        .env("FF_MTP_FP16_COPY_CONTROL", "1")
        .output()?;
    ensure!(
        result.status.success()
            && String::from_utf8_lossy(&result.stdout).contains("MTP_FP16_COPY_CONTROL rejected"),
        "FP16 copy child control failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    Ok(())
}

fn mtp_hidden_words(hidden: &[bf16], fp16: bool) -> Result<std::borrow::Cow<'_, [bf16]>> {
    let mut words = std::borrow::Cow::Borrowed(hidden);
    if fp16 && !words.is_empty() {
        crate::tensors::bf16_table_to_runtime_half("MTP input hidden", words.to_mut())?;
    } else {
        ensure!(
            words.iter().all(|h| h.is_finite()),
            "nonfinite MTP input hidden"
        );
    }
    Ok(words)
}

fn stored_half_finite(word: bf16, fp16: bool) -> bool {
    if fp16 {
        half::f16::from_bits(word.to_bits()).is_finite()
    } else {
        word.is_finite()
    }
}

#[cfg(test)]
#[test]
fn mtp_checks_physical_half_words_and_preserves_dump_format() -> Result<()> {
    let published = [bf16::from_f32(1.0), bf16::from_f32(0.5)];
    ensure!(
        mtp_hidden_words(&published, true)?
            .as_ref()
            .iter()
            .map(|v| v.to_bits())
            .eq([0x3c00, 0x3800]),
        "physical MTP hidden conversion"
    );
    ensure!(
        matches!(
            mtp_hidden_words(&published, false)?,
            std::borrow::Cow::Borrowed(_)
        ),
        "BF16 MTP input copy"
    );
    let overflow = mtp_hidden_words(&[bf16::from_f32(65536.0)], true)
        .expect_err("MTP FP16 input overflow accepted");
    ensure!(
        overflow.to_string().contains("MTP input hidden"),
        "MTP FP16 input error lacks tensor name"
    );
    for bits in [0x7c00, 0xfc00, 0x7e00, 0xfe00] {
        let word = bf16::from_bits(bits);
        ensure!(
            !stored_half_finite(word, true) && stored_half_finite(word, false),
            "incorrect FP16 exponent check"
        );
        let mut dump = Dump {
            fp16: true,
            ..Dump::default()
        };
        ensure!(
            dump.bf16("hidden", vec![1], vec![word]).is_err(),
            "nonfinite physical MTP dump accepted"
        );
    }
    let mut half = Dump {
        fp16: true,
        ..Dump::default()
    };
    half.bf16(
        "hidden",
        vec![3],
        vec![
            bf16::from_bits(0x3c00),
            bf16::from_bits(0x3800),
            bf16::from_bits(0x8000),
        ],
    )?;
    let (dtype, _, bytes) = &half.tensors["hidden"];
    ensure!(
        *dtype == safetensors::Dtype::BF16 && bytes.as_slice() == [0x80, 0x3f, 0, 0x3f, 0, 0x80],
        "physical MTP values changed in the BF16 reference dump"
    );
    Ok(())
}

#[derive(Default)]
struct Dump {
    fp16: bool,
    prediction: Option<u32>,
    tensors: BTreeMap<String, (safetensors::Dtype, Vec<usize>, Vec<u8>)>,
}
impl Dump {
    fn insert(
        &mut self,
        name: &str,
        dtype: safetensors::Dtype,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    ) -> Result<()> {
        ensure!(
            self.tensors
                .insert(name.into(), (dtype, shape, bytes))
                .is_none(),
            "duplicate MTP dump {name}"
        );
        Ok(())
    }
    fn bf16(&mut self, name: &str, shape: Vec<usize>, mut data: Vec<bf16>) -> Result<()> {
        ensure!(
            data.iter().all(|&x| stored_half_finite(x, self.fp16)),
            "nonfinite MTP dump {name}"
        );
        if self.fp16 {
            for word in &mut data {
                *word = bf16::from_f32(half::f16::from_bits(word.to_bits()).to_f32());
            }
        }
        self.insert(
            name,
            safetensors::Dtype::BF16,
            shape,
            data.into_iter()
                .flat_map(|x| x.to_bits().to_le_bytes())
                .collect(),
        )
    }
    fn i32(&mut self, name: &str, shape: Vec<usize>, data: &[i32]) -> Result<()> {
        self.insert(
            name,
            safetensors::Dtype::I32,
            shape,
            data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        )
    }
    fn u32(&mut self, name: &str, shape: Vec<usize>, data: &[u32]) -> Result<()> {
        self.insert(
            name,
            safetensors::Dtype::U32,
            shape,
            data.iter().flat_map(|x| x.to_le_bytes()).collect(),
        )
    }
    fn device(
        &mut self,
        name: &str,
        s: &Arc<CudaStream>,
        buffer: &CudaSlice<bf16>,
        offset: usize,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        self.bf16(
            name,
            vec![rows, width],
            s.clone_dtoh(&buffer.slice(offset..offset + rows * width))?,
        )
    }
    #[cfg(test)]
    fn save(&self, path: &Path, metadata: std::collections::HashMap<String, String>) -> Result<()> {
        let tensors = self
            .tensors
            .iter()
            .map(|(n, (dtype, shape, data))| {
                Ok((
                    n.as_str(),
                    safetensors::tensor::TensorView::new(*dtype, shape.clone(), data)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        safetensors::serialize_to_file(tensors, Some(metadata), path)?;
        Ok(())
    }
}

#[cfg(test)]
#[path = "engine_mtp_tests.rs"]
mod tests;

#[path = "engine_mtp_glm.rs"]
mod glm;
pub(super) use glm::{GlmMtpRuntime, GlmMtpShared};

#[path = "engine_mtp_chain.rs"]
mod chain;
pub(super) use chain::Chain;
#[cfg(test)]
pub(super) use chain::glm_mtp_draft_step_config;
