//! Both stores belong to the same Engine; the controller uses its ordinary target decode and graph.
use super::super::Engine;
use super::*;
use crate::{
    backend::cuda::state::StateCheckpoint,
    backend::gpu::DevicePtr,
    model_spec::Architecture,
    mtp::{
        MtpOptions,
        transaction::{Backend, Round},
    },
};

#[cfg(test)]
use crate::mtp::transaction::{self, Fault};

#[derive(Debug)]
pub(crate) struct GlmMtpRoundOutput {
    pub(crate) round: Round,
    #[cfg(test)]
    pub(crate) verify_row0_logits: Vec<f32>,
    #[cfg(test)]
    pub(crate) verify_row1_logits: Vec<f32>,
    #[cfg(test)]
    pub(crate) replay_row0_logits: Option<Vec<f32>>,
    #[cfg(test)]
    pub(crate) start_pos: usize,
    #[cfg(test)]
    pub(crate) expert_union_count: usize,
    #[cfg(test)]
    pub(crate) draft_staged_experts: usize,
    #[cfg(test)]
    pub(crate) v0_margin: f32,
    #[cfg(test)]
    pub(crate) v1_margin: f32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct GlmMtpDraftStepConfig {
    pub(crate) draft_pos: usize,
    pub(crate) committed_row: usize,
    pub(crate) hidden_tap: MtpHiddenTap,
    pub(crate) retain_committed_on_reject: bool,
}

pub(crate) fn glm_mtp_draft_step_config(
    start_pos: usize,
    last_input_kind: Option<crate::prefix_state::PrefixLastInputKind>,
    resident_ids_len: usize,
) -> Result<GlmMtpDraftStepConfig> {
    // 0-based MTP cache index p = start_pos - 1 (model definition).
    ensure!(start_pos >= 1, "GLM MTP round requires committed prefix");
    // Final-norm output of last committed row (model definition).
    let committed_row = match last_input_kind {
        Some(crate::prefix_state::PrefixLastInputKind::PrefillChunk) => {
            resident_ids_len.saturating_sub(1)
        }
        _ => 0,
    };
    Ok(GlmMtpDraftStepConfig {
        draft_pos: start_pos - 1,
        committed_row,
        hidden_tap: MtpHiddenTap::PostFinalNorm,
        // Validated (anchor_token, h_post(p)) remains in mtp_state on 1-layer reject (model definition).
        retain_committed_on_reject: true,
    })
}

pub(crate) struct Chain {
    pub(crate) options: MtpOptions,
    pub(crate) runtime: Option<MtpRuntime>,
    pub(crate) glm_runtime: Option<GlmMtpRuntime>,
    pub(crate) glm_common: Option<CommonOpsRef>,
    pub(crate) catalog: Option<WeightCatalog>,
    pub(crate) target_checkpoint: StateCheckpoint,
    pub(crate) mtp_checkpoint: StateCheckpoint,
    pub(crate) gdn_snapshots: Option<Vec<crate::backend::cuda::state::GdnState>>,
    pub(crate) saved: Saved,
    pub(crate) last_target: CudaSlice<bf16>,
    pub(crate) recurrent: CudaSlice<bf16>,
    pub(crate) pending: u32,
    pub(crate) cursor: usize,
    pub(crate) committed_position: usize,
    pub(crate) epoch: u64,
    #[cfg(test)]
    pub(crate) force_proposals: Option<Vec<u32>>,
    pub(crate) batch: Option<batched::Batch>,
    pub(crate) bootstrap: Option<Bootstrap>,
    pub(crate) verify_logits: Option<CudaSlice<f32>>,
}

impl Chain {
    #[cfg(test)]
    pub(crate) fn qwen_runtime(&self) -> &MtpRuntime {
        self.runtime.as_ref().expect("Qwen MTP runtime missing")
    }
}

pub(crate) struct Bootstrap {
    target: CudaSlice<bf16>,
    pairs: CudaSlice<bf16>,
    carry: CudaSlice<bf16>,
    last_rows: usize,
}
impl Bootstrap {
    fn new(stream: &Arc<CudaStream>, rows: usize) -> Result<Self> {
        Ok(Self {
            target: stream.alloc_zeros(rows * HIDDEN)?,
            pairs: stream.alloc_zeros(rows * HIDDEN)?,
            carry: stream.alloc_zeros(HIDDEN)?,
            last_rows: 0,
        })
    }
    fn bytes(&self) -> usize {
        (self.target.len() + self.pairs.len() + self.carry.len()) * size_of::<bf16>()
    }
}
impl Chain {
    pub(in crate::backend::cuda::engine) fn invalidate_verify(&mut self) {
        if let Some(batch) = self.batch.as_mut() {
            batch.invalidate_frame();
        }
    }
    fn bootstrap_chunk(&mut self, e: &mut Engine, ids: &[u32]) -> Result<()> {
        let rows = ids.len();
        let s = &e.device.stream;
        let b = self.bootstrap.as_mut().context("MTP bootstrap missing")?;
        let runtime = self.runtime.as_mut().context("MTP runtime missing")?;
        let catalog = self.catalog.as_ref().context("MTP catalog missing")?;
        match self.options.hidden_tap {
            MtpHiddenTap::PreFinalNorm => s.memcpy_dtod(
                &e.work.x.slice(..rows * HIDDEN),
                &mut b.target.slice_mut(..rows * HIDDEN),
            )?,
            MtpHiddenTap::PostFinalNorm => runtime.common.norm.rms_with(
                s,
                RowDomain {
                    meta: e.state.seq_ref(s)?,
                    row_base: 0,
                    row_capacity: rows as u32,
                },
                heads(&e.work.x, s, 0, rows, 1, HIDDEN as u32)?,
                vector(
                    e.weights
                        .norm
                        .as_ref()
                        .context("weighted final norm missing")?,
                    s,
                )?,
                &mut TensorMut(heads(&b.target, s, 0, rows, 1, HIDDEN as u32)?),
                RmsOptions {
                    mode: RmsMode::ZeroCentered,
                    eps: 1e-6,
                },
            )?,
        }
        let first = e.position == 0;
        let inputs = if first { &ids[1..] } else { ids };
        let paired = inputs.len();
        if paired > 0 {
            let offset = usize::from(!first) * HIDDEN;
            if !first {
                s.memcpy_dtod(&b.carry, &mut b.pairs.slice_mut(..HIDDEN))?;
            }
            if rows > 1 {
                s.memcpy_dtod(
                    &b.target.slice(..(rows - 1) * HIDDEN),
                    &mut b.pairs.slice_mut(offset..offset + (rows - 1) * HIDDEN),
                )?;
            }
            let state = e.mtp_state.as_mut().context("MTP state missing")?;
            runtime.run_prefill(
                Execution {
                    device: &e.device,
                    ops: &e.ops,
                    blas: &e.blas,
                    catalog,
                    embedding: e.weights.embedding(),
                    head: &e.weights.head,
                },
                state,
                self.cursor,
                inputs,
                matrix(&b.pairs, s, 0, paired, HIDDEN)?,
            )?;
            self.cursor += paired;
            state.set_sequence(s, self.cursor as u32, 1, 1)?;
            b.last_rows = paired;
        }
        s.memcpy_dtod(
            &b.target.slice((rows - 1) * HIDDEN..rows * HIDDEN),
            &mut b.carry,
        )?;
        Ok(())
    }
}

pub(crate) struct Saved {
    position: Option<usize>,
    work_position: CudaSlice<i32>,
    work_length: CudaSlice<i32>,
    logits: CudaSlice<bf16>,
    last_target: CudaSlice<bf16>,
    recurrent: CudaSlice<bf16>,
    pending: u32,
    cursor: usize,
    pending_token: Option<u32>,
    resident_ids_len: usize,
    last_input_kind: Option<crate::prefix_state::PrefixLastInputKind>,
}

struct Bound<'a> {
    engine: &'a mut Engine,
    chain: &'a mut Chain,
}

impl Bound<'_> {
    fn row(
        &mut self,
        input: u32,
        hidden: Tensor<bf16, 2>,
        mode: OutputMode,
    ) -> Result<Option<u32>> {
        let e = &mut self.engine;
        let c = &mut self.chain;
        let state = e.mtp_state.as_mut().context("MTP state missing")?;
        let s = &e.device.stream;
        let runtime = c.runtime.as_mut().context("MTP runtime missing")?;
        let catalog = c.catalog.as_ref().context("MTP catalog missing")?;
        s.memcpy_htod(&[input], &mut runtime.work.ids.slice_mut(..1))?;
        let ids = view(&runtime.work.ids, s, 0, [1], [1])?;
        s.memset_zeros(&mut runtime.prediction)?;
        let flag = view(&runtime.prediction, s, 0, [2], [1])?;
        runtime.run_device(
            Execution {
                device: &e.device,
                ops: &e.ops,
                blas: &e.blas,
                catalog,
                embedding: e.weights.embedding(),
                head: &e.weights.head,
            },
            state,
            c.cursor,
            ((ids, 0), hidden, flag),
            ExecutionPhase::Decode,
            if mode == OutputMode::StateOnly {
                OutputMode::Repair
            } else {
                OutputMode::Queued
            },
        )?;
        let output = match c.options.recurrent_tap {
            MtpRecurrentTap::PreMtpNorm => &runtime.work.x,
            MtpRecurrentTap::PostMtpNorm => &runtime.work.n,
        };
        let flag = view(&runtime.prediction, s, 0, [2], [1])?;
        e.ops
            .finite(s, matrix(&runtime.work.n, s, 0, 1, HIDDEN)?, flag)?;
        if recurrent_tap_needs_extra_finite(c.options.recurrent_tap) {
            e.ops.finite(s, matrix(output, s, 0, 1, HIDDEN)?, flag)?;
        }
        if mode != OutputMode::StateOnly {
            e.ops
                .finite(s, matrix(&runtime.logits, s, 0, 1, VOCAB)?, flag)?;
        }
        s.memcpy_dtod(&output.slice(..HIDDEN), &mut c.recurrent)?;
        let status = s.clone_dtoh(&runtime.prediction)?;
        ensure!(status[1] == 0, "nonfinite MTP recurrent hidden or logits");
        c.cursor += 1;
        state.set_sequence(&e.device.stream, c.cursor as u32, 1, 1)?;
        if mode == OutputMode::StateOnly {
            return Ok(None);
        }
        ensure!((status[0] as usize) < VOCAB, "invalid MTP argmax ID");
        Ok(Some(status[0]))
    }
}

impl Backend for Bound<'_> {
    fn position(&self) -> usize {
        self.engine.position
    }
    fn capacity(&self) -> usize {
        // Decode advances the next-row metadata too. Retain that final slot.
        self.engine.capacity - 1
    }
    fn pending(&self) -> Result<u32> {
        Ok(self.chain.pending)
    }
    fn save(&mut self, rows: usize) -> Result<()> {
        let e = &self.engine;
        let c = &mut self.chain;
        let s = &e.device.stream;
        ensure!(
            (1..=crate::mtp::MAX_VERIFY_ROWS).contains(&rows),
            "MTP checkpoint rows {rows} exceed journal capacity {}",
            crate::mtp::MAX_VERIFY_ROWS
        );
        ensure!(
            e.position > 0 && c.cursor == e.position - 1,
            "MTP checkpoint cursor mismatch"
        );
        c.saved.position = None;
        let validation = if let Some(batch) = c.batch.as_mut().filter(|_| rows > 1) {
            s.memset_zeros(&mut batch.status)?;
            Some((&batch.sequence_check, view(&batch.status, s, 0, [10], [1])?))
        } else {
            None
        };
        let mtp_token = c.runtime.as_ref().map_or(&e.work.token, |r| &r.work.token);
        c.target_checkpoint
            .save(&e.state, &e.work.token, e.position, s, validation)?;
        c.mtp_checkpoint.save(
            e.mtp_state.as_ref().context("MTP state missing")?,
            mtp_token,
            c.cursor,
            s,
            validation,
        )?;
        let saved = &mut c.saved;
        s.memcpy_dtod(&e.work.position, &mut saved.work_position)?;
        s.memcpy_dtod(&e.work.length, &mut saved.work_length)?;
        s.memcpy_dtod(&e.work.logits, &mut saved.logits)?;
        s.memcpy_dtod(&c.last_target, &mut saved.last_target)?;
        s.memcpy_dtod(&c.recurrent, &mut saved.recurrent)?;
        saved.pending = c.pending;
        saved.cursor = c.cursor;
        saved.pending_token = e.pending_token;
        saved.resident_ids_len = e.resident_ids_len;
        saved.last_input_kind = e.last_input_kind;
        saved.position = Some(e.position);
        Ok(())
    }
    fn restore(&mut self, replay: bool) -> Result<()> {
        let e = &mut self.engine;
        let c = &mut self.chain;
        let s = &e.device.stream;
        let saved = &c.saved;
        let position = saved.position.context("MTP checkpoint not valid")?;
        let mut dummy;
        let mtp_token = if let Some(r) = c.runtime.as_mut() {
            &mut r.work.token
        } else {
            dummy = s.alloc_zeros(1)?;
            &mut dummy
        };
        c.target_checkpoint
            .restore(&mut e.state, &mut e.work.token, s)?;
        c.mtp_checkpoint.restore(
            e.mtp_state.as_mut().context("MTP state missing")?,
            mtp_token,
            s,
        )?;
        s.memcpy_dtod(&saved.work_position, &mut e.work.position)?;
        s.memcpy_dtod(&saved.work_length, &mut e.work.length)?;
        s.memcpy_dtod(&saved.logits, &mut e.work.logits)?;
        s.memcpy_dtod(&saved.last_target, &mut c.last_target)?;
        s.memcpy_dtod(&saved.recurrent, &mut c.recurrent)?;
        if replay {
            e.state.compact_defer(s)?;
        }
        s.synchronize()?;
        restore_saved_prefix_meta(
            &mut e.position,
            &mut e.committed_prefix_ids,
            &mut e.pending_token,
            &mut e.resident_ids_len,
            &mut e.last_input_kind,
            SavedPrefixMeta {
                position,
                pending_token: saved.pending_token,
                resident_ids_len: saved.resident_ids_len,
                last_input_kind: saved.last_input_kind,
            },
        );
        e.logits_cache.mark_valid();
        e.poisoned = false;
        c.pending = saved.pending;
        c.cursor = saved.cursor;
        c.committed_position = position;
        if let Some(batch) = c.batch.as_mut() {
            batch.target_restores += 1;
            batch.invalidate_frame();
        }
        Ok(())
    }
    fn poison(&mut self) {
        self.engine.poisoned = true;
    }
    fn draft(&mut self, input: u32, depth: usize) -> Result<u32> {
        let hidden = if depth == 0 {
            matrix(
                &self.chain.last_target,
                &self.engine.device.stream,
                0,
                1,
                HIDDEN,
            )?
        } else {
            matrix(
                &self.chain.recurrent,
                &self.engine.device.stream,
                0,
                1,
                HIDDEN,
            )?
        };
        let token = self
            .row(input, hidden, OutputMode::Predict)?
            .context("MTP prediction missing")?;
        #[cfg(test)]
        let token = self
            .chain
            .force_proposals
            .as_ref()
            .and_then(|v| v.get(depth))
            .copied()
            .unwrap_or(token);
        Ok(token)
    }
    fn target_decode(&mut self, input: u32) -> Result<u32> {
        self.engine.set_token(input)?;
        let token = self.engine.decode(self.chain.options.graph, None)?;
        let hidden = match self.chain.options.hidden_tap {
            MtpHiddenTap::PreFinalNorm => &self.engine.work.x,
            MtpHiddenTap::PostFinalNorm => &self.engine.work.n,
        };
        self.engine
            .device
            .stream
            .memcpy_dtod(&hidden.slice(..HIDDEN), &mut self.chain.last_target)?;
        self.chain.pending = token;
        Ok(token)
    }
    fn canonical_row(&mut self, input: u32) -> Result<()> {
        ensure!(
            self.chain.cursor + 1 == self.engine.position,
            "MTP canonical position mismatch"
        );
        let hidden = matrix(
            &self.chain.last_target,
            &self.engine.device.stream,
            0,
            1,
            HIDDEN,
        )?;
        self.row(input, hidden, OutputMode::StateOnly)?;
        Ok(())
    }
}

/// The MTP row sizes bound before Ready: repair and head rows (1..=16) plus every bucketed tail-chunk size.
fn mtp_bound_rows(chunk: usize) -> std::collections::BTreeSet<usize> {
    let mut rows: std::collections::BTreeSet<usize> = (1..=chunk.min(16)).collect();
    let mut bucket = 32usize;
    while chunk > 16 && bucket < chunk {
        rows.insert(bucket);
        bucket *= 2;
    }
    rows.insert(chunk);
    rows
}

impl Engine {
    #[cfg(test)]
    pub(crate) fn mtp_enable(&mut self, options: MtpOptions) -> Result<()> {
        self.mtp_enable_bound(options, false)
    }
    pub fn mtp_graph_mode(&self) -> bool {
        if let Some(native) = self.spec.as_ref().and_then(|s| s.staged.as_ref()) {
            return native.options.graph;
        }
        self.mtp.as_ref().map(|m| m.options.graph).unwrap_or(false)
    }
    pub(in crate::backend::cuda::engine) fn check_mtp_mode(&self, graph: bool) -> Result<()> {
        ensure!(
            self.mtp.is_some() || self.spec.as_ref().is_some_and(|s| s.staged.is_some()),
            "MTP not configured"
        );
        ensure!(
            self.mtp_graph_mode() == graph,
            "MTP graph mode differs from setup"
        );
        Ok(())
    }
    pub(crate) fn reset_mtp(&mut self) -> Result<()> {
        if self.spec.as_ref().is_some_and(|s| s.staged.is_some()) {
            self.reset()?;
            let spec = self.spec.as_mut().context("staged attachment missing")?;
            spec.draft.reset_setup()?;
            return Ok(());
        }
        let mut chain = self.mtp.take().context("MTP not configured")?;
        let result = (|| -> Result<()> {
            self.reset()?;
            self.mtp_state
                .as_mut()
                .context("MTP state missing")?
                .reset(&self.device.stream)?;
            chain.cursor = 0;
            chain.committed_position = 0;
            chain.epoch = self.mtp_epoch;
            chain.saved.position = None;
            self.device.stream.memset_zeros(&mut chain.last_target)?;
            self.device.stream.memset_zeros(&mut chain.recurrent)?;
            chain.pending = 0;
            if let Some(b) = chain.bootstrap.as_mut() {
                b.last_rows = 0;
                self.device.stream.memset_zeros(&mut b.carry)?;
            }
            if let Some(batch) = chain.batch.as_mut() {
                batch.invalidate_frame();
            }
            self.device.stream.synchronize()?;
            Ok(())
        })();
        self.mtp = Some(chain);
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }
    pub(crate) fn mtp_enable_resident(&mut self, options: MtpOptions) -> Result<()> {
        self.mtp_enable_bound(options, true)
    }
    fn mtp_enable_bound(&mut self, options: MtpOptions, bind_fixed: bool) -> Result<()> {
        options.validate()?;
        validate_mtp_enable(self.model_spec.architecture, options.depth)?;
        ensure!(
            self.qwen.is_some()
                && self.position == 0
                && self.images.is_none()
                && self.mtp.is_none(),
            "MTP setup requires an empty Qwen or GLM text Engine"
        );
        if bind_fixed {
            self.closure.bind_fixed()?;
        }
        if self.model_spec.architecture == Architecture::Glm5Next {
            let verify_rows = options.verify_rows(Some(self.chunk))?;
            let base_needed = GlmMtpRuntime::attachment_bytes(
                &self.device,
                &self.model_spec,
                self.capacity,
                verify_rows,
            )?;
            let handle_bytes = crate::backend::cuda::moe::route::blas_handle_bytes(
                &self.device.ctx,
                &self.device.stream,
            )?;
            let without_rows = base_needed
                .checked_add(handle_bytes)
                .context("GLM MTP handle reservation overflow")?;
            let (free, total) = self.device.ctx.mem_get_info()?;
            let spare = free
                .checked_sub(total / 16)
                .and_then(|n| n.checked_sub(without_rows));
            ensure!(
                spare.is_some(),
                "GLM MTP attachment exceeds memory budget: required={without_rows} free={free}"
            );
            let (prefill_rows, budget_needed) = crate::mtp::glm_prefill_budget(
                self.chunk,
                self.capacity,
                spare.unwrap_or_default(),
                base_needed,
                crate::mtp::GLM_PREFILL_ROW_BYTES,
            )?;
            let dir = self
                .qwen
                .as_ref()
                .context("GLM runtime missing")?
                .checkpoint_path();
            let glm_runtime = GlmMtpRuntime::load(
                dir,
                &self.device,
                &self.blas,
                false,
                self.capacity,
                &self.model_spec,
                prefill_rows,
            )?;
            let spec = crate::mtp::component_spec(&self.model_spec)?;
            let state = StateStore::new(&spec, self.capacity, &self.device.stream)?;
            let target_checkpoint = StateCheckpoint::new(
                &self.state,
                &self.model_spec,
                verify_rows,
                &self.device.stream,
            )?;
            let mtp_checkpoint =
                StateCheckpoint::new(&state, &spec, verify_rows, &self.device.stream)?;
            let slots = verify_rows - 1;
            let gdn_snapshots = self
                .state
                .gdn
                .iter()
                .map(|live| {
                    Ok(crate::backend::cuda::state::GdnState {
                        s: self.device.stream.alloc_zeros(slots * live.s.len())?,
                        history: self.device.stream.alloc_zeros(slots * live.history.len())?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let snapshot_bytes = gdn_snapshots
                .iter()
                .map(|v| (v.s.len() + v.history.len()) * size_of::<f32>())
                .sum::<usize>();
            ensure!(
                snapshot_bytes
                    == crate::mtp::snapshot_bytes_for_rows(&self.model_spec, verify_rows)?,
                "GLM MTP GDN snapshot byte mismatch"
            );
            let vocab = self.model_spec.vocab as usize;
            let verify_logits = self.device.stream.alloc_zeros(verify_rows * vocab)?;
            let glm_common = CommonOpsRef::new(&self.device.ctx)?;
            let saved = Saved {
                position: None,
                cursor: 0,
                pending: 0,
                pending_token: None,
                resident_ids_len: 0,
                last_input_kind: None,
                work_position: self.device.stream.alloc_zeros(1)?,
                work_length: self.device.stream.alloc_zeros(1)?,
                logits: self.device.stream.alloc_zeros(vocab)?,
                last_target: self.device.stream.alloc_zeros(HIDDEN)?,
                recurrent: self.device.stream.alloc_zeros(HIDDEN)?,
            };
            let last_target = self.device.stream.alloc_zeros(HIDDEN)?;
            let recurrent = self.device.stream.alloc_zeros(HIDDEN)?;
            let journal = target_checkpoint.bytes() + mtp_checkpoint.bytes();
            let allocated = glm_runtime.allocation_bytes()
                + state.bytes()
                + journal
                + snapshot_bytes
                + verify_logits.len() * size_of::<f32>()
                + (4 * HIDDEN + vocab) * size_of::<bf16>()
                + 8;
            ensure!(
                allocated == budget_needed,
                "GLM MTP attachment allocation/budget mismatch: allocated={allocated} budget={budget_needed} prefill_rows={prefill_rows}"
            );
            self.device.stream.synchronize()?;
            if let Err(err) = self.bind_gdn_snapshots(&gdn_snapshots, verify_rows) {
                self.poisoned = true;
                return Err(err);
            }
            self.mtp_state = Some(state);
            self.mtp = Some(Chain {
                options,
                runtime: None,
                glm_runtime: Some(glm_runtime),
                glm_common: Some(glm_common),
                catalog: None,
                target_checkpoint,
                mtp_checkpoint,
                gdn_snapshots: Some(gdn_snapshots),
                saved,
                last_target,
                recurrent,
                pending: 0,
                cursor: 0,
                committed_position: 0,
                epoch: self.mtp_epoch,
                #[cfg(test)]
                force_proposals: None,
                batch: None,
                bootstrap: None,
                verify_logits: Some(verify_logits),
            });
            let total_needed = budget_needed
                .checked_add(handle_bytes)
                .context("GLM MTP handle reservation overflow")?;
            eprintln!(
                "GLM_MTP_MEMORY additional_device_bytes={total_needed} snapshot_bytes={snapshot_bytes} checkpoint_bytes={journal} prefill_rows={prefill_rows}"
            );
            return Ok(());
        }
        let plan = MtpPlan {
            hidden_tap: options.hidden_tap,
            recurrent_tap: options.recurrent_tap,
            max_rows: self.chunk,
            capacity: self.capacity,
            phase: ExecutionPhase::Prefill,
        };
        let needed =
            crate::mtp::attachment_bytes(&self.model_spec, self.capacity, self.chunk, false)?;
        let (free, total) = self.device.ctx.mem_get_info()?;
        ensure!(
            free.checked_sub(total / 16).is_some_and(|n| needed <= n),
            "MTP attachment exceeds memory budget: required={needed} free={free}"
        );
        let dir = self
            .qwen
            .as_ref()
            .context("Qwen runtime missing")?
            .checkpoint_path();
        let catalog = WeightCatalog::load_with_policy(
            dir,
            &self.model_spec,
            &self.device,
            LoadPolicy::MtpOnly,
        )?;
        ensure!(
            catalog.bytes == crate::mtp::WEIGHT_BYTES && catalog.tensors.len() == 22,
            "MTP-only ledger mismatch"
        );
        let spec = crate::mtp::component_spec(&self.model_spec)?;
        let state = StateStore::new(&spec, self.capacity, &self.device.stream)?;
        let mut runtime = MtpRuntime::allocate(
            &self.device,
            &self.model_spec,
            &catalog,
            &state,
            &self.blas,
            plan,
            1,
        )?;
        for rows in mtp_bound_rows(self.chunk) {
            runtime.prepare_rows(&self.device, &catalog, &state, &self.blas, rows)?;
        }
        let bootstrap = Bootstrap::new(&self.device.stream, self.chunk)?;
        let target_checkpoint =
            StateCheckpoint::new(&self.state, &self.model_spec, 5, &self.device.stream)?;
        let mtp_checkpoint = StateCheckpoint::new(&state, &spec, 5, &self.device.stream)?;
        let journal = target_checkpoint.bytes() + mtp_checkpoint.bytes();
        ensure!(
            runtime.allocation_bytes()
                + state.bytes()
                + catalog.bytes
                + journal
                + bootstrap.bytes()
                + (4 * HIDDEN + VOCAB) * size_of::<bf16>()
                + 8
                == needed,
            "MTP attachment allocation/budget mismatch"
        );
        let saved = Saved {
            position: None,
            cursor: 0,
            pending: 0,
            pending_token: None,
            resident_ids_len: 0,
            last_input_kind: None,
            work_position: self.device.stream.alloc_zeros(1)?,
            work_length: self.device.stream.alloc_zeros(1)?,
            logits: self.device.stream.alloc_zeros(VOCAB)?,
            last_target: self.device.stream.alloc_zeros(HIDDEN)?,
            recurrent: self.device.stream.alloc_zeros(HIDDEN)?,
        };
        let last_target = self.device.stream.alloc_zeros(HIDDEN)?;
        let recurrent = self.device.stream.alloc_zeros(HIDDEN)?;
        self.device.stream.synchronize()?;
        self.mtp_state = Some(state);
        self.mtp = Some(Chain {
            options,
            runtime: Some(runtime),
            glm_runtime: None,
            glm_common: None,
            catalog: Some(catalog),
            target_checkpoint,
            mtp_checkpoint,
            gdn_snapshots: None,
            saved,
            last_target,
            recurrent,
            pending: 0,
            cursor: 0,
            committed_position: 0,
            epoch: self.mtp_epoch,
            #[cfg(test)]
            force_proposals: None,
            batch: None,
            bootstrap: Some(bootstrap),
            verify_logits: None,
        });
        eprintln!(
            "MTP_M2A_MEMORY additional_device_bytes={needed} checkpoint_bytes={journal} shared_weights_duplicated=0"
        );
        Ok(())
    }

    pub(in crate::backend::cuda::engine) fn mtp_prefill(&mut self, ids: &[u32]) -> Result<u32> {
        ensure!(
            !ids.is_empty() && ids.len() < self.capacity,
            "MTP prefill needs room for decode"
        );
        if self.spec.as_ref().is_some_and(|s| s.staged.is_some()) {
            return self.staged_prefill(ids);
        }
        let mut chain = self.mtp.take().context("MTP not enabled")?;
        let result = (|| -> Result<u32> {
            self.reset()?;
            if let Some(mtp_state) = self.mtp_state.as_mut() {
                mtp_state.reset(&self.device.stream)?;
                if self.model_spec.architecture != Architecture::Glm5Next {
                    mtp_state.clear_dsa(&self.device.stream)?;
                }
            }
            chain.cursor = 0;
            chain.committed_position = 0;
            chain.saved.position = None;
            #[cfg(test)]
            {
                chain.force_proposals = None;
            }
            if self.model_spec.architecture == Architecture::Glm5Next {
                let glm_runtime = chain
                    .glm_runtime
                    .as_mut()
                    .context("GLM MTP runtime missing")?;
                let glm_common = chain
                    .glm_common
                    .as_ref()
                    .context("GLM MTP common ops missing")?;
                let total_ids = ids.len();
                // Bootstrap 0-based MTP cache slots 0..total_ids-1 from (ids[pos+1], h_post(pos)) (model definition).
                let token = self.prefill_chunks(ids, None, total_ids, |engine, chunk| {
                    let chunk_start = engine.position;
                    let stream = engine.device.stream.clone();
                    if chunk_start + chunk.len() < total_ids {
                        if let Some(hc) = engine.hc.as_mut() {
                            hc.collapse_final(&stream, chunk.len(), &mut engine.work.x)?;
                        }
                        let norm_w = engine
                            .weights
                            .norm
                            .as_ref()
                            .context("final norm weights missing")?;
                        glm_final_rms_norm(
                            &stream,
                            glm_common,
                            &engine.state,
                            &mut engine.work,
                            norm_w,
                            chunk.len(),
                            &engine.model_spec,
                        )?;
                    }
                    let mtp_state = engine.mtp_state.as_mut().context("MTP state missing")?;
                    let dsa_state = mtp_state.dsa.get_mut(0).context("MTP DSA state missing")?;
                    let shared = GlmMtpShared {
                        blas: &engine.blas,
                        embedding: engine.weights.embedding(),
                        head: &engine.weights.head,
                    };
                    let commits = total_ids.saturating_sub(chunk_start + 1).min(chunk.len());
                    let mut done = 0;
                    while done < commits {
                        let rows = glm_runtime.prefill_rows().min(commits - done);
                        let pos = chunk_start + done;
                        glm_runtime.write_kv_rows(
                            dsa_state,
                            pos,
                            &ids[pos + 1..pos + 1 + rows],
                            &engine.work.n.slice(done * 4096..(done + rows) * 4096),
                            shared,
                        )?;
                        done += rows;
                    }
                    Ok(())
                })?;
                self.pending_token = Some(token);
                chain.cursor = total_ids - 1;
                chain.committed_position = self.position;
                chain.epoch = self.mtp_epoch;
                chain.pending = token;
                return Ok(token);
            }
            self.device.stream.memset_zeros(&mut chain.last_target)?;
            self.device.stream.memset_zeros(&mut chain.recurrent)?;
            chain
                .bootstrap
                .as_mut()
                .context("MTP bootstrap missing")?
                .last_rows = 0;
            if let Some(batch) = chain.batch.as_mut() {
                batch.invalidate_frame();
            }
            let token = self.prefill_chunks(ids, None, ids.len(), |engine, chunk| {
                chain.bootstrap_chunk(engine, chunk)
            })?;
            let carry_last_rows = {
                let b = chain.bootstrap.as_ref().context("MTP bootstrap missing")?;
                self.device
                    .stream
                    .memcpy_dtod(&b.carry, &mut chain.last_target)?;
                b.last_rows
            };
            let runtime = chain.runtime.as_mut().context("MTP runtime missing")?;
            if carry_last_rows > 0 {
                let row = carry_last_rows - 1;
                let hidden = match chain.options.recurrent_tap {
                    MtpRecurrentTap::PreMtpNorm => &runtime.work.x,
                    MtpRecurrentTap::PostMtpNorm => &runtime.work.n,
                };
                self.device.stream.memcpy_dtod(
                    &hidden.slice(row * HIDDEN..(row + 1) * HIDDEN),
                    &mut chain.recurrent,
                )?;
            }
            let s = &self.device.stream;
            s.memset_zeros(&mut runtime.prediction)?;
            let flag = view(&runtime.prediction, s, 0, [2], [1])?;
            for buffer in [&chain.last_target, &chain.recurrent] {
                self.ops.finite(s, matrix(buffer, s, 0, 1, HIDDEN)?, flag)?;
            }
            ensure!(
                s.clone_dtoh(&runtime.prediction)?[1] == 0,
                "nonfinite MTP bootstrap boundary"
            );
            chain.pending = token;
            ensure!(
                chain.cursor + 1 == self.position,
                "MTP bootstrap prefix mismatch"
            );
            chain.committed_position = self.position;
            chain.epoch = self.mtp_epoch;
            Ok(token)
        })();
        if result.is_err() {
            self.poisoned = true;
        }
        self.mtp = Some(chain);
        result
    }

    pub(crate) fn glm_mtp_round(&mut self, diagnostic: bool) -> Result<GlmMtpRoundOutput> {
        ensure!(
            self.model_spec.architecture == Architecture::Glm5Next,
            "GLM MTP round requires GLM architecture"
        );
        ensure!(!self.poisoned, "GLM MTP state requires reset");
        let start_pos = self.position;
        ensure!(
            self.capacity.saturating_sub(start_pos) >= 2,
            "GLM MTP 2-row verify exceeds KV capacity"
        );
        let step_cfg =
            glm_mtp_draft_step_config(start_pos, self.last_input_kind, self.resident_ids_len)?;
        let anchor_token = match self.pending_token {
            Some(t) => t,
            None => self.token()?,
        };
        let mut chain = self.mtp.take().context("MTP not configured")?;
        let result = self.glm_mtp_round_inner(&mut chain, step_cfg, anchor_token, diagnostic);
        if result.is_err() {
            self.logits_cache.invalidate();
            self.poisoned = true;
        }
        self.mtp = Some(chain);
        result
    }

    fn glm_mtp_round_inner(
        &mut self,
        chain: &mut Chain,
        step_cfg: GlmMtpDraftStepConfig,
        anchor_token: u32,
        _diagnostic: bool,
    ) -> Result<GlmMtpRoundOutput> {
        let stream = self.device.stream.clone();
        let vocab = self.model_spec.vocab as usize;
        let start_pos = self.position;

        chain.target_checkpoint.save_rows(
            &self.state,
            &self.work.token,
            start_pos,
            2,
            &stream,
            None,
        )?;

        let glm_runtime = chain
            .glm_runtime
            .as_mut()
            .context("GLM MTP runtime missing")?;
        let draft_hidden = match step_cfg.hidden_tap {
            MtpHiddenTap::PostFinalNorm => &self.work.n,
            MtpHiddenTap::PreFinalNorm => &self.work.x,
        };
        let shared = GlmMtpShared {
            blas: &self.blas,
            embedding: self.weights.embedding(),
            head: &self.weights.head,
        };
        let mtp_state = self.mtp_state.as_mut().context("MTP state missing")?;
        if !step_cfg.retain_committed_on_reject {
            chain.mtp_checkpoint.save_rows(
                mtp_state,
                &self.work.token,
                start_pos,
                2,
                &stream,
                None,
            )?;
        }
        let dsa_state = mtp_state.dsa.get_mut(0).context("MTP DSA state missing")?;

        let (draft_token, draft_staged_experts) = glm_runtime.step_draft_device(
            anchor_token,
            draft_hidden,
            step_cfg.committed_row,
            shared,
            dsa_state,
            step_cfg.draft_pos,
        )?;
        #[cfg(not(test))]
        let _ = draft_staged_experts;

        #[cfg(test)]
        let draft_token = if let Some(forces) = &chain.force_proposals {
            forces.first().copied().unwrap_or(draft_token)
        } else {
            draft_token
        };

        stream.memcpy_htod(
            &[anchor_token, draft_token],
            &mut self.work.ids.slice_mut(..2),
        )?;
        self.state
            .set_sequence(&stream, start_pos as u32, 2, self.workspace_rows as u32)?;
        let prev_device_prefix = self.qwen_device_prefix;
        self.qwen_device_prefix = true;
        let step_res = self.run_step(
            crate::backend::Step {
                rows: 2,
                input: crate::backend::Input::Ids,
                head: crate::backend::Head::None,
                mask: crate::backend::Mask::Causal,
            },
            None,
        );
        self.qwen_device_prefix = prev_device_prefix;
        step_res?;

        if let Some(hc) = self.hc.as_mut() {
            hc.collapse_final(&stream, 2, &mut self.work.x)?;
        }
        let norm_w = self
            .weights
            .norm
            .as_ref()
            .context("final norm weights missing")?;
        let glm_runtime = chain
            .glm_runtime
            .as_mut()
            .context("GLM MTP runtime missing")?;
        let glm_common = chain
            .glm_common
            .as_ref()
            .context("GLM MTP common ops missing")?;
        glm_final_rms_norm(
            &stream,
            glm_common,
            &self.state,
            &mut self.work,
            norm_w,
            2,
            &self.model_spec,
        )?;

        let verify_logits_buf = chain
            .verify_logits
            .as_mut()
            .context("verify logits buffer missing")?;
        super::glm::run_linear_bf16_to_f32(
            &stream,
            &self.blas,
            &self.weights.head,
            &self.work.n,
            verify_logits_buf,
            (2, vocab, self.model_spec.hidden as usize),
        )?;

        let (plan, [v0, v1], _margins) = glm_runtime.decisions.verify_and_cache(
            &stream,
            verify_logits_buf,
            &mut self.work.logits.slice_mut(..vocab),
            start_pos,
            draft_token,
            &self.model_spec.eos,
        )?;

        #[cfg(test)]
        let (row0_logits, row1_logits) =
            glm_runtime
                .decisions
                .diagnostic_rows(&stream, verify_logits_buf, _diagnostic)?;
        #[cfg(test)]
        let expert_union_count = if _diagnostic {
            self.qwen
                .as_ref()
                .context("GLM runtime missing")?
                .count_expert_unions_for_rows2(&stream)?
        } else {
            0
        };

        debug_assert_eq!(plan.replay_target_passes, 0);
        if let Some(prefix_rows) = plan.select_prefix_rows {
            let snapshots = chain
                .gdn_snapshots
                .as_ref()
                .context("GLM MTP GDN snapshots missing")?;
            chain.target_checkpoint.select_prefix(
                &mut self.state,
                snapshots,
                prefix_rows,
                &stream,
            )?;
            if glm_reject_needs_mtp_restore(step_cfg.retain_committed_on_reject) {
                chain.mtp_checkpoint.select_prefix(
                    self.mtp_state.as_mut().context("MTP state missing")?,
                    &[],
                    0,
                    &stream,
                )?;
            }
            self.committed_prefix_ids.push(anchor_token);
        } else {
            if plan.commit_mtp_row0 {
                // Commit verify row 0 (v0, h_post(start_pos)) at pos = start_pos alongside pos = start_pos - 1 (model definition).
                let shared = GlmMtpShared {
                    blas: &self.blas,
                    embedding: self.weights.embedding(),
                    head: &self.weights.head,
                };
                let mtp_state = self.mtp_state.as_mut().context("MTP state missing")?;
                let dsa_state = mtp_state.dsa.get_mut(0).context("MTP DSA state missing")?;
                glm_runtime.commit_kv_device(v0, &self.work.n, 0, shared, dsa_state, start_pos)?;
            }
            self.committed_prefix_ids.push(anchor_token);
            self.committed_prefix_ids.push(v0);
            if plan.carry_verify_row1_hidden {
                // Carry both pre-norm (work.x) and final-norm (work.n) verify row 1 into row 0 for next round (model definition).
                let hidden = self.model_spec.hidden as usize;
                let required = hidden
                    .checked_mul(2)
                    .context("GLM verify hidden row count overflow")?;
                ensure!(
                    self.work.x.len() >= required && self.work.n.len() >= required,
                    "GLM verify hidden workspace too small"
                );
                let row_bytes = hidden
                    .checked_mul(size_of::<bf16>())
                    .context("GLM verify row byte size overflow")?;
                let (x_ptr, _x_guard) = self.work.x.device_ptr(&stream);
                let (n_ptr, _n_guard) = self.work.n.device_ptr(&stream);
                unsafe {
                    super::super::copy::dtod_raw(
                        x_ptr,
                        x_ptr + row_bytes as u64,
                        row_bytes,
                        &stream,
                    )?;
                    super::super::copy::dtod_raw(
                        n_ptr,
                        n_ptr + row_bytes as u64,
                        row_bytes,
                        &stream,
                    )?;
                }
            }
        }
        self.position = plan.next_position;
        self.set_token(plan.next_pending_token)?;
        stream.memcpy_htod(&[plan.next_position as i32], &mut self.work.position)?;
        stream.memcpy_htod(&[(plan.next_position + 1) as i32], &mut self.work.length)?;
        chain.committed_position = self.position;
        chain.cursor = self.position.saturating_sub(1);
        chain.pending = plan.next_pending_token;
        if self.position < self.capacity {
            self.state.set_sequence(
                &stream,
                self.position as u32,
                1,
                self.workspace_rows as u32,
            )?;
        }
        self.resident_ids_len = 1;
        self.last_input_kind = Some(crate::prefix_state::PrefixLastInputKind::DecodeToken);
        self.logits_cache.mark_valid();
        let tokens = if plan.accepted > 0 {
            vec![v0, v1]
        } else {
            vec![v0]
        };
        let round = Round {
            tokens,
            proposals: vec![draft_token],
            matched: plan.accepted,
            accepted: plan.accepted,
            consumed: plan.consumed,
        };

        Ok(GlmMtpRoundOutput {
            round,
            #[cfg(test)]
            verify_row0_logits: row0_logits,
            #[cfg(test)]
            verify_row1_logits: row1_logits,
            #[cfg(test)]
            replay_row0_logits: None,
            #[cfg(test)]
            start_pos,
            #[cfg(test)]
            expert_union_count,
            #[cfg(test)]
            draft_staged_experts,
            #[cfg(test)]
            v0_margin: _margins[0],
            #[cfg(test)]
            v1_margin: _margins[1],
        })
    }

    #[cfg(test)]
    pub(in crate::backend::cuda::engine) fn mtp_round(
        &mut self,
        remaining: usize,
        #[cfg(test)] fault: Option<Fault>,
    ) -> Result<Round> {
        ensure!(!self.poisoned, "MTP requires healthy Engine");
        let mut chain = self.mtp.take().context("MTP not enabled")?;
        let result = (|| -> Result<Round> {
            ensure!(
                chain.committed_position == self.position
                    && self.position > 0
                    && chain.epoch == self.mtp_epoch,
                "MTP prefix changed outside its controller"
            );
            let eos = self.model_spec.eos.clone();
            let options = chain.options;
            let round = transaction::run(
                &mut Bound {
                    engine: self,
                    chain: &mut chain,
                },
                options,
                remaining,
                &eos,
                #[cfg(test)]
                fault,
            )?;
            self.state.compact_commit(&self.device.stream, true)?;
            chain.committed_position = self.position;
            Ok(round)
        })();
        self.mtp = Some(chain);
        result
    }
}

#[cfg(test)]
#[path = "engine_mtp_chain_tests.rs"]
pub(super) mod tests;

#[cfg(test)]
#[path = "engine_mtp_chain_bound_rows_tests.rs"]
mod bound_rows_tests;

#[path = "engine_mtp_batched.rs"]
mod batched;

fn validate_mtp_enable(arch: Architecture, depth: usize) -> Result<()> {
    ensure!(
        matches!(arch, Architecture::Qwen35Text | Architecture::Glm5Next),
        "MTP setup requires Qwen35Text or Glm5Next architecture"
    );
    ensure!(
        arch != Architecture::Glm5Next || depth == 1,
        "GLM MTP supports depth=1 only, got depth={depth}"
    );
    Ok(())
}

fn glm_final_rms_mode() -> RmsMode {
    RmsMode::Standard
}

fn glm_final_rms_norm(
    stream: &Arc<CudaStream>,
    common: &CommonOpsRef,
    state: &StateStore,
    work: &mut Work,
    norm_w: &CudaSlice<bf16>,
    rows: usize,
    spec: &ModelSpec,
) -> Result<()> {
    let hidden = spec.hidden;
    common.norm.rms_with(
        stream,
        RowDomain {
            meta: state.seq_ref(stream)?,
            row_base: 0,
            row_capacity: u32::try_from(rows)?,
        },
        heads(&work.x, stream, 0, rows, 1, hidden)?,
        vector(norm_w, stream)?,
        &mut TensorMut(heads(&work.n, stream, 0, rows, 1, hidden)?),
        RmsOptions {
            mode: glm_final_rms_mode(),
            eps: spec.rms_eps,
        },
    )
}

fn glm_reject_needs_mtp_restore(retain_committed_on_reject: bool) -> bool {
    !retain_committed_on_reject
}

fn recurrent_tap_needs_extra_finite(tap: MtpRecurrentTap) -> bool {
    tap == MtpRecurrentTap::PreMtpNorm
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SavedPrefixMeta {
    position: usize,
    pending_token: Option<u32>,
    resident_ids_len: usize,
    last_input_kind: Option<crate::prefix_state::PrefixLastInputKind>,
}

fn restore_saved_prefix_meta(
    position: &mut usize,
    committed_prefix_ids: &mut Vec<u32>,
    pending_token: &mut Option<u32>,
    resident_ids_len: &mut usize,
    last_input_kind: &mut Option<crate::prefix_state::PrefixLastInputKind>,
    saved: SavedPrefixMeta,
) {
    *position = saved.position;
    committed_prefix_ids.truncate(saved.position);
    *pending_token = saved.pending_token;
    *resident_ids_len = saved.resident_ids_len;
    *last_input_kind = saved.last_input_kind;
}

#[cfg(test)]
#[path = "engine_mtp_chain_unit_tests.rs"]
mod unit_tests;
