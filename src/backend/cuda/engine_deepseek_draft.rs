use super::*;
use crate::backend::cuda::ops::attention::latent_window::BlockWindow;
use crate::backend::cuda::ops::draft::Compute;
use crate::backend::cuda::ops::linear::Bf16F32Plan;
use crate::backend::cuda::weights::Loader;
use crate::backend::gpu::CudaFunction;
use crate::generate::model::HcPreSource;
use crate::generate::model::HcSublayer;
use crate::models::dspark::DraftConfig;

#[cfg(feature = "cuda")]
pub(crate) struct TargetState {
    pub(in crate::backend::cuda::engine) options: crate::generate::mtp::MtpOptions,
    origin: CudaSlice<i32>,
    length: CudaSlice<i32>,
    logits: StagedLogits,
    verified: Vec<u32>,
    #[cfg(test)]
    census_last: Option<CudaSlice<f32>>,
    finite_top_two: CudaFunction,
    selection: CudaSlice<u32>,
    saved_logits: CudaSlice<f32>,
    hc: crate::backend::cuda::ops::mhc::hc::HcCheckpoint,
    history: crate::models::engram::HistoryCheckpoint,
    position: Option<usize>,
    pending: Option<u32>,
    rows: usize,
    kept: Option<usize>,
    prefix_len: usize,
    ids_len: usize,
    input_kind: Option<PrefixLastInputKind>,
}

#[cfg(feature = "cuda")]
struct StagedLogits {
    earlier: [CudaSlice<f32>; 3],
}

#[cfg(feature = "cuda")]
impl StagedLogits {
    fn new(s: &Arc<CudaStream>, vocab: usize) -> Result<Self> {
        Ok(Self {
            earlier: [
                s.alloc_zeros(vocab)?,
                s.alloc_zeros(vocab)?,
                s.alloc_zeros(vocab)?,
            ],
        })
    }

    fn output<'a>(
        &'a mut self,
        canonical: &'a mut CudaSlice<f32>,
        row: usize,
        rows: usize,
    ) -> &'a mut CudaSlice<f32> {
        if row + 1 == rows {
            canonical
        } else {
            &mut self.earlier[row]
        }
    }

    fn select(
        &self,
        s: &Arc<CudaStream>,
        canonical: &mut CudaSlice<f32>,
        kept: usize,
        rows: usize,
    ) -> Result<()> {
        ensure!(
            (1..=4).contains(&rows) && (1..=rows).contains(&kept),
            "staged logit prefix extent"
        );
        if kept != rows {
            s.memcpy_dtod(&self.earlier[kept - 1], canonical)?;
        }
        Ok(())
    }

    #[cfg(test)]
    fn read(&self, s: &Arc<CudaStream>, last: &CudaSlice<f32>, rows: usize) -> Result<Vec<f32>> {
        let mut values = Vec::with_capacity(rows * last.len());
        for buffer in self.earlier[..rows - 1].iter().chain(std::iter::once(last)) {
            values.extend(s.clone_dtoh(buffer)?);
        }
        Ok(values)
    }
}

#[cfg(feature = "cuda")]
impl TargetState {
    fn new(engine: &Engine) -> Result<Self> {
        let s = &engine.device.stream;
        let rows = 4;
        let state = Self {
            options: crate::generate::mtp::MtpOptions {
                depth: 3,
                hidden_tap: crate::generate::mtp::MtpHiddenTap::PreFinalNorm,
                recurrent_tap: crate::generate::mtp::MtpRecurrentTap::PreMtpNorm,
                graph: engine.spec_graph,
            },
            origin: s.alloc_zeros(1)?,
            length: s.alloc_zeros(1)?,
            logits: StagedLogits::new(s, engine.config.vocab_size)?,
            verified: Vec::with_capacity(rows),
            #[cfg(test)]
            census_last: None,
            finite_top_two: crate::backend::cuda::engine::cubin::module(
                &engine.device.ctx,
                "topk",
            )?
            .load_function("finite_top_two_f32")?,
            selection: s.alloc_zeros(3)?,
            saved_logits: s.alloc_zeros(engine.config.vocab_size)?,
            hc: engine
                .hc
                .as_ref()
                .context("staged target mHC missing")?
                .checkpoint(rows, s)?,
            history: crate::models::engram::HistoryCheckpoint::new(rows)?,
            position: None,
            pending: None,
            rows: 0,
            kept: None,
            prefix_len: 0,
            ids_len: 0,
            input_kind: None,
        };
        eprintln!(
            "STAGED_TARGET_STATE device_bytes={} cpu_history_entries=4",
            (state.origin.len()
                + state.length.len()
                + state
                    .logits
                    .earlier
                    .iter()
                    .map(|row| row.len())
                    .sum::<usize>()
                + state.selection.len()
                + state.saved_logits.len())
                * 4
                + state.hc.bytes()
        );
        Ok(state)
    }
}

#[cfg(feature = "cuda")]
fn staged_prediction(
    s: &Arc<CudaStream>,
    kernel: &CudaFunction,
    logits: &CudaSlice<f32>,
    record: &mut CudaSlice<u32>,
) -> Result<()> {
    let classes = i32::try_from(logits.len())?;
    ensure!(
        classes >= 2 && record.len() == 3,
        "staged prediction extent"
    );
    unsafe {
        s.launch_builder(kernel)
            .arg(logits)
            .arg(record)
            .arg(&classes)
            .launch(crate::backend::cuda::ops::common::grid(1, 256))?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn validate_staged_predictions(ids: &[u32], vocab: usize) -> Result<()> {
    for (row, &id) in ids.iter().enumerate() {
        ensure!(
            id >> 31 == 0,
            "nonfinite staged logit at row {row} index {}",
            id & 0x7fff_ffff
        );
        ensure!(
            (id as usize) < vocab,
            "staged token {id} outside vocabulary at row {row}"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
impl Engine {
    pub(in crate::backend::cuda::engine) fn staged_prefill(&mut self, ids: &[u32]) -> Result<u32> {
        self.reset()?;
        let spec = self.spec.as_mut().context("staged attachment missing")?;
        spec.draft.reset_setup()?;
        let state = spec
            .staged
            .as_mut()
            .context("staged target state missing")?;
        state.position = None;
        state.rows = 0;
        state.verified.clear();
        state.kept = None;
        let first = self.prefill(ids, None)?;
        self.state.set_sequence(
            &self.device.stream,
            self.position as u32,
            1,
            self.workspace_rows as u32,
        )?;
        Ok(first)
    }

    pub(in crate::backend::cuda::engine) fn staged_round(
        &mut self,
        remaining: usize,
        #[cfg(test)] fault: Option<crate::generate::mtp::batched::Fault>,
    ) -> Result<crate::generate::mtp::batched::BatchRound> {
        self.closure.assert_ready()?;
        ensure!(!self.poisoned, "staged round requires healthy state");
        let options = self
            .spec
            .as_ref()
            .and_then(|s| s.staged.as_ref())
            .context("staged target state missing")?
            .options;
        let eos = self.model_spec.eos.clone();
        crate::generate::mtp::batched::run(
            self,
            options,
            remaining,
            &eos,
            #[cfg(test)]
            fault,
        )
    }

    fn staged_verify(&mut self, inputs: &[u32], graph: bool) -> Result<Vec<u32>> {
        ensure!(
            (1..=4).contains(&inputs.len())
                && self
                    .position
                    .checked_add(inputs.len())
                    .is_some_and(|end| end < self.capacity),
            "staged verify capacity"
        );
        let rows = inputs.len();
        let start = self.position;
        let spec = self.spec.as_mut().context("staged attachment missing")?;
        spec.staged
            .as_mut()
            .context("staged target state missing")?
            .verified
            .clear();
        spec.active_rows = rows;
        self.prepare_deepseek_engram(inputs, None)?;
        let s = self.device.stream.clone();
        s.memcpy_htod(inputs, &mut self.work.ids.slice_mut(..rows))?;
        s.memcpy_htod(&inputs[..1], &mut self.work.token)?;
        s.memcpy_htod(&[i32::try_from(start)?], &mut self.work.position)?;
        s.memcpy_htod(&[i32::try_from(start + rows)?], &mut self.work.length)?;
        if graph {
            self.run_deepseek_graph_rows(rows)?;
        } else {
            self.run_step(
                crate::backend::Step {
                    rows,
                    input: crate::backend::Input::Ids,
                    mask: crate::backend::Mask::Causal,
                    head: Head::All,
                },
                None,
            )?;
        }
        let spec = self.spec.as_mut().context("staged attachment missing")?;
        let predictions = s.clone_dtoh(&spec.predictions.slice(..rows))?;
        validate_staged_predictions(&predictions, self.config.vocab_size)?;
        spec.staged
            .as_mut()
            .context("staged target state missing")?
            .verified
            .extend_from_slice(&predictions);
        self.position = start + rows;
        self.pending_token = predictions.last().copied();
        self.logits_cache.mark_valid();
        Ok(predictions)
    }

    fn staged_select(&mut self, rows: usize) -> Result<()> {
        let s = &self.device.stream;
        let spec = self.spec.as_mut().context("staged attachment missing")?;
        let target = spec
            .staged
            .as_mut()
            .context("staged target state missing")?;
        let origin = target.position.context("staged checkpoint is invalid")?;
        ensure!(
            rows > 0
                && rows <= target.rows
                && target.verified.len() == target.rows
                && self.position == origin + target.rows,
            "stale staged verify prefix"
        );
        spec.checkpoint
            .as_ref()
            .context("staged target checkpoint missing")?
            .select_prefix(&mut self.state, &[], rows, s)?;
        self.hc
            .as_mut()
            .context("staged target mHC missing")?
            .select_checkpoint(&target.hc, rows, s)?;
        let engram = self
            .deepseek_engram
            .as_mut()
            .context("staged target Engram missing")?;
        engram.service.select_history(&mut target.history, rows)?;
        engram.prepared = None;
        let canonical = self
            .logits_f32
            .as_mut()
            .context("staged target FP32 logits missing")?;
        #[cfg(test)]
        if let Some(last) = target.census_last.as_mut() {
            s.memcpy_dtod(&*canonical, last)?;
        }
        target.logits.select(s, canonical, rows, target.rows)?;
        s.memcpy_dtod(
            &spec.predictions.slice(rows - 1..rows),
            &mut self.work.token,
        )?;
        self.position = origin + rows;
        self.pending_token = Some(target.verified[rows - 1]);
        s.memcpy_htod(&[i32::try_from(self.position)?], &mut self.work.position)?;
        s.memcpy_htod(&[i32::try_from(self.position + 1)?], &mut self.work.length)?;
        self.state
            .set_sequence(s, self.position as u32, 1, self.workspace_rows as u32)?;
        target.kept = Some(rows);
        Ok(())
    }
}

#[cfg(feature = "cuda")]
impl crate::generate::mtp::transaction::Backend for Engine {
    fn position(&self) -> usize {
        self.position
    }
    fn capacity(&self) -> usize {
        self.capacity - 1
    }
    fn pending(&self) -> Result<u32> {
        self.pending_token.context("staged pending token missing")
    }
    fn poison(&mut self) {
        self.poisoned = true;
    }

    fn save(&mut self, rows: usize) -> Result<()> {
        let s = &self.device.stream;
        let spec = self.spec.as_mut().context("staged attachment missing")?;
        let target = spec
            .staged
            .as_mut()
            .context("staged target state missing")?;
        ensure!(
            (1..=4).contains(&rows) && self.position + rows < self.capacity,
            "staged checkpoint capacity"
        );
        target.position = None;
        spec.checkpoint
            .as_mut()
            .context("staged target checkpoint missing")?
            .save_rows(&self.state, &self.work.token, self.position, rows, s, None)?;
        self.hc
            .as_ref()
            .context("staged target mHC missing")?
            .save_checkpoint(&mut target.hc, s)?;
        self.deepseek_engram
            .as_ref()
            .context("staged target Engram missing")?
            .service
            .save_history(&mut target.history, self.position, rows)?;
        spec.draft.checkpoint_kv(self.position)?;
        s.memcpy_dtod(&self.work.position, &mut target.origin)?;
        s.memcpy_dtod(&self.work.length, &mut target.length)?;
        s.memcpy_dtod(
            self.logits_f32
                .as_ref()
                .context("staged target FP32 logits missing")?,
            &mut target.saved_logits,
        )?;
        target.pending = self.pending_token;
        target.prefix_len = self.committed_prefix_ids.len();
        target.ids_len = self.resident_ids_len;
        target.input_kind = self.last_input_kind;
        target.rows = rows;
        target.verified.clear();
        target.kept = None;
        target.position = Some(self.position);
        Ok(())
    }

    fn restore(&mut self, _replay: bool) -> Result<()> {
        let s = &self.device.stream;
        let spec = self.spec.as_mut().context("staged attachment missing")?;
        let target = spec
            .staged
            .as_mut()
            .context("staged target state missing")?;
        let origin = target.position.context("staged checkpoint is invalid")?;
        spec.checkpoint
            .as_ref()
            .context("staged target checkpoint missing")?
            .restore(&mut self.state, &mut self.work.token, s)?;
        self.hc
            .as_mut()
            .context("staged target mHC missing")?
            .select_checkpoint(&target.hc, 0, s)?;
        let engram = self
            .deepseek_engram
            .as_mut()
            .context("staged target Engram missing")?;
        engram.service.select_history(&mut target.history, 0)?;
        engram.prepared = None;
        spec.draft.restore_kv(origin, 0)?;
        s.memcpy_dtod(&target.origin, &mut self.work.position)?;
        s.memcpy_dtod(&target.length, &mut self.work.length)?;
        s.memcpy_dtod(
            &target.saved_logits,
            self.logits_f32
                .as_mut()
                .context("staged target FP32 logits missing")?,
        )?;
        self.position = origin;
        self.pending_token = target.pending;
        self.committed_prefix_ids.truncate(target.prefix_len);
        self.resident_ids_len = target.ids_len;
        self.last_input_kind = target.input_kind;
        target.verified.clear();
        target.kept = None;
        Ok(())
    }

    fn draft(&mut self, _input: u32, _depth: usize) -> Result<u32> {
        anyhow::bail!("staged DSpark requires block verification")
    }

    fn target_decode(&mut self, input: u32) -> Result<u32> {
        let graph = self
            .spec
            .as_ref()
            .and_then(|s| s.staged.as_ref())
            .context("staged target state missing")?
            .options
            .graph;
        let prediction = self.staged_verify(&[input], graph)?[0];
        self.staged_select(1)?;
        <Self as crate::generate::mtp::batched::BatchedBackend>::repair_mtp(self, &[input])?;
        Ok(prediction)
    }

    fn canonical_row(&mut self, _input: u32) -> Result<()> {
        ensure!(
            self.position < self.capacity - 1,
            "staged canonical row capacity"
        );
        Ok(())
    }
}

#[cfg(feature = "cuda")]
impl crate::generate::mtp::batched::BatchedBackend for Engine {
    fn draft_verify(
        &mut self,
        anchor: u32,
        depth: usize,
        #[cfg(test)] fault: Option<crate::generate::mtp::batched::Fault>,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        ensure!(
            (1..=3).contains(&depth),
            "staged DSpark depth must be 1..=3"
        );
        let spec = self.spec.as_mut().context("staged attachment missing")?;
        let target = spec
            .staged
            .as_ref()
            .context("staged target state missing")?;
        ensure!(
            target.position == Some(self.position) && target.rows == depth + 1,
            "staged draft checkpoint mismatch"
        );
        let graph = target.options.graph;
        let execution = (graph, Some(target.options.depth));
        let mut proposals = spec.draft.propose_joint(
            self.moe_slots
                .as_mut()
                .context("staged target pool missing")?,
            anchor,
            self.position,
            (self.weights.embedding(), &self.weights.head),
            super::super::super::ops::draft::Compute {
                ops: &self.ops,
                blas: &mut self.blas,
            },
            execution,
        )?;
        ensure!(proposals.len() >= depth, "staged proposal prefix is short");
        proposals.truncate(depth);
        #[cfg(test)]
        {
            if let Some(forced) = &spec.forced_proposals {
                ensure!(forced.len() >= depth, "staged forced proposal extent");
                proposals.copy_from_slice(&forced[..depth]);
            }
            for i in 0..depth {
                crate::generate::mtp::batched::inject(
                    fault,
                    crate::generate::mtp::batched::Fault::AfterDraft(i),
                )?;
            }
        }
        let inputs: Vec<_> = std::iter::once(anchor)
            .chain(proposals.iter().copied())
            .collect();
        let verify = self.staged_verify(&inputs, graph)?;
        Ok((proposals, verify))
    }

    fn select_prefix(&mut self, rows: usize) -> Result<()> {
        self.staged_select(rows)
    }

    fn restore_mtp(&mut self) -> Result<()> {
        let target = self
            .spec
            .as_ref()
            .and_then(|s| s.staged.as_ref())
            .context("staged target state missing")?;
        if target.kept.is_none() {
            self.staged_select(target.rows)?;
        }
        Ok(())
    }

    fn repair_mtp(&mut self, inputs: &[u32]) -> Result<()> {
        let spec = self.spec.as_mut().context("staged attachment missing")?;
        let target = spec
            .staged
            .as_ref()
            .context("staged target state missing")?;
        let origin = target.position.context("staged checkpoint is invalid")?;
        ensure!(
            target.kept == Some(inputs.len()) && self.position == origin + inputs.len(),
            "staged repair prefix mismatch"
        );
        if target.options.graph {
            spec.inject_graphs
                .get(inputs.len() - 1)
                .and_then(Option::as_ref)
                .context("staged injection graph shape missing")?
                .launch()?;
        } else {
            spec.draft.inject_device(
                &self
                    .hidden_capture
                    .as_ref()
                    .context("staged taps missing")?
                    .values,
                inputs.len(),
                origin,
                &target.origin,
                super::super::super::ops::draft::Compute {
                    ops: &self.ops,
                    blas: &mut self.blas,
                },
            )?;
        }
        self.committed_prefix_ids.extend_from_slice(inputs);
        self.resident_ids_len = inputs.len();
        self.last_input_kind = Some(PrefixLastInputKind::PrefillChunk);
        Ok(())
    }
}

#[cfg(feature = "cuda")]
impl Engine {
    pub(super) fn attach_staged(&mut self, path: &Path, depth: usize) -> Result<()> {
        ensure!(
            self.spec.is_none() && self.position == 0 && !self.spec_budget.is_tree(),
            "staged attachment requires an empty chain engine"
        );
        let draft = super::super::super::ops::draft::Draft::new(
            path,
            &self.device,
            &self.config,
            self.capacity,
            self.workspace_rows,
            &mut self.blas,
            super::super::super::ops::markov::ScoreRounding::F32,
        )?;
        self.hidden_capture = Some(HiddenCapture::new(
            &draft.config.target_layer_ids,
            &self.config,
            self.workspace_rows,
            &self.device.stream,
        )?);
        let mut spec = Spec::new(draft, self)?;
        let mut target = TargetState::new(self)?;
        target.options.depth = depth;
        spec.staged = Some(target);
        self.spec = Some(spec);
        Ok(())
    }

    pub(super) fn capture_staged(&mut self) -> Result<()> {
        let mut spec = self.spec.take().context("staged attachment missing")?;
        let result = (|| {
            self.device.finish_upload()?;
            for _ in 0..(6 + usize::from(cfg!(test))) {
                self.closure.capture()?;
            }
            let depth = spec
                .staged
                .as_ref()
                .context("staged target state missing")?
                .options
                .depth;
            spec.draft.capture_staged(
                depth,
                (self.weights.embedding(), &self.weights.head),
                super::super::super::ops::draft::Compute {
                    ops: &self.ops,
                    blas: &mut self.blas,
                },
            )?;
            let state = spec
                .staged
                .as_ref()
                .context("staged target state missing")?;
            let stream = self.device.stream.clone();
            let before = self.device.ctx.mem_get_info()?.0;
            for rows in 1..=4 {
                self.closure.capture()?;
                let graph = super::super::moe::graphs::record_stream(&stream, || {
                    spec.draft.inject_device(
                        &self
                            .hidden_capture
                            .as_ref()
                            .context("staged taps missing")?
                            .values,
                        rows,
                        1,
                        &state.origin,
                        super::super::super::ops::draft::Compute {
                            ops: &self.ops,
                            blas: &mut self.blas,
                        },
                    )
                })?;
                graph.upload()?;
                stream.synchronize()?;
                spec.inject_graphs[rows - 1] = Some(graph);
            }
            let after = self.device.ctx.mem_get_info()?.0;
            eprintln!(
                "{}",
                serde_json::json!({"staged_inject_graph_binding": {
                    "segments": 4, "free_before_bytes": before, "free_after_bytes": after,
                    "allocation_bytes": before.saturating_sub(after)
                }})
            );
            Ok(())
        })();
        self.spec = Some(spec);
        result
    }

    pub(super) fn staged_head(&mut self, rows: usize) -> Result<()> {
        let spec = self.spec.as_mut().context("staged verifier missing")?;
        let state = spec
            .staged
            .as_mut()
            .context("staged verifier state missing")?;
        let s = &self.device.stream;
        let h = self.config.hidden_size;
        ensure!((1..=4).contains(&rows), "staged verification row extent");
        let canonical = self
            .logits_f32
            .as_mut()
            .context("staged target FP32 logits missing")?;
        for row in 0..rows {
            let logits = state.logits.output(canonical, row, rows);
            self.ops.lm_head_f32(
                s,
                &self.work.n.slice(row * h..(row + 1) * h),
                &self.weights.head,
                logits,
            )?;
            staged_prediction(s, &state.finite_top_two, logits, &mut state.selection)?;
            s.memcpy_dtod(
                &state.selection.slice(..1),
                &mut spec.predictions.slice_mut(row..row + 1),
            )?;
        }
        s.memcpy_dtod(&state.selection.slice(..1), &mut self.work.token)?;
        Ok(())
    }
}

#[path = "engine_deepseek_draft_body.rs"]
mod body;
#[path = "engine_deepseek_draft_load.rs"]
mod load;
#[path = "engine_deepseek_draft_propose.rs"]
mod propose;

#[cfg(feature = "cuda")]
use body::MarkovRows;
use body::{StagedHalfHead, check_shared_head_words};
#[cfg(all(test, feature = "cuda"))]
use body::{bf_trace, fp_trace};
pub(crate) use load::StagedDraft;
use load::copy_ring_rows;
pub(super) use load::{load_layer, routed};

#[cfg(all(test, feature = "cuda"))]
#[path = "engine_deepseek_draft_tests.rs"]
mod tests;
