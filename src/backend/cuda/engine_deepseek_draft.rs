use super::*;
use crate::backend::cuda::{
    draft::Compute, latent_window_attention::BlockWindow, linear::Bf16F32Plan, weights::Loader,
};
use crate::backend::gpu::CudaFunction;
use crate::dspark::DraftConfig;
use crate::model::{HcPreSource, HcSublayer};

#[cfg(feature = "cuda")]
pub(crate) struct TargetState {
    pub(in crate::backend::cuda::engine) options: crate::mtp::MtpOptions,
    origin: CudaSlice<i32>,
    length: CudaSlice<i32>,
    logits: StagedLogits,
    verified: Vec<u32>,
    #[cfg(test)]
    census_last: Option<CudaSlice<f32>>,
    finite_top_two: CudaFunction,
    selection: CudaSlice<u32>,
    saved_logits: CudaSlice<f32>,
    hc: crate::backend::cuda::hc::HcCheckpoint,
    history: crate::engram::HistoryCheckpoint,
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
            options: crate::mtp::MtpOptions {
                depth: 3,
                hidden_tap: crate::mtp::MtpHiddenTap::PreFinalNorm,
                recurrent_tap: crate::mtp::MtpRecurrentTap::PreMtpNorm,
                graph: engine.spec_graph,
            },
            origin: s.alloc_zeros(1)?,
            length: s.alloc_zeros(1)?,
            logits: StagedLogits::new(s, engine.config.vocab_size)?,
            verified: Vec::with_capacity(rows),
            #[cfg(test)]
            census_last: None,
            finite_top_two: crate::backend::cuda::cubin::module(&engine.device.ctx, "topk")?
                .load_function("finite_top_two_f32")?,
            selection: s.alloc_zeros(3)?,
            saved_logits: s.alloc_zeros(engine.config.vocab_size)?,
            hc: engine
                .hc
                .as_ref()
                .context("staged target mHC missing")?
                .checkpoint(rows, s)?,
            history: crate::engram::HistoryCheckpoint::new(rows)?,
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
            .launch(crate::backend::cuda::ops::grid(1, 256))?;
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
        #[cfg(test)] fault: Option<crate::mtp::batched::Fault>,
    ) -> Result<crate::mtp::batched::BatchRound> {
        self.closure.assert_ready()?;
        ensure!(!self.poisoned, "staged round requires healthy state");
        let options = self
            .spec
            .as_ref()
            .and_then(|s| s.staged.as_ref())
            .context("staged target state missing")?
            .options;
        let eos = self.model_spec.eos.clone();
        crate::mtp::batched::run(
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
impl crate::mtp::transaction::Backend for Engine {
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
        <Self as crate::mtp::batched::BatchedBackend>::repair_mtp(self, &[input])?;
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
impl crate::mtp::batched::BatchedBackend for Engine {
    fn draft_verify(
        &mut self,
        anchor: u32,
        depth: usize,
        #[cfg(test)] fault: Option<crate::mtp::batched::Fault>,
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
            super::super::super::draft::Compute {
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
                crate::mtp::batched::inject(fault, crate::mtp::batched::Fault::AfterDraft(i))?;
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
                super::super::super::draft::Compute {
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
        let draft = super::super::super::draft::Draft::new(
            path,
            &self.device,
            &self.config,
            self.capacity,
            self.workspace_rows,
            &mut self.blas,
            super::super::super::markov::ScoreRounding::F32,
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
                super::super::super::draft::Compute {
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
                        super::super::super::draft::Compute {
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

fn projection(loader: &mut Loader<'_>, name: &str, n: usize, k: usize) -> Result<Fp8Projection> {
    Ok(Fp8Projection {
        codes: loader.load_bytes(
            &format!("{name}.weight"),
            &[n, k],
            safetensors::Dtype::F8_E4M3,
        )?,
        scale: loader.load_bytes(
            &format!("{name}.scale"),
            &[n.div_ceil(32), k.div_ceil(32)],
            safetensors::Dtype::F8_E8M0,
        )?,
    })
}

pub(super) fn load_layer(
    loader: &mut Loader<'_>,
    p: &str,
    mix: &MixerGeometry,
    ffn: &FfnGeometry,
    binding: HcBinding,
) -> Result<(
    HcSublayerWeights,
    HcSublayerWeights,
    MixerWeights,
    FfnWeights,
)> {
    let h = mix.hidden;
    let i = ffn.shared_intermediate;
    let hc = |loader: &mut Loader<'_>, role: &str| -> Result<HcSublayerWeights> {
        let basis = usize::try_from(super::super::super::mhc::mix_rows(binding.params.mult))?;
        Ok(HcSublayerWeights {
            fn_w: loader.load_bytes(
                &format!("{p}.hc_{role}_fn"),
                &[basis, binding.params.mult as usize * h],
                safetensors::Dtype::F32,
            )?,
            base: loader.load_bytes(
                &format!("{p}.hc_{role}_base"),
                &[basis],
                safetensors::Dtype::F32,
            )?,
            scale: loader.load_bytes(
                &format!("{p}.hc_{role}_scale"),
                &[3],
                safetensors::Dtype::F32,
            )?,
        })
    };
    let attn_hc = hc(loader, "attn")?;
    let ffn_hc = hc(loader, "ffn")?;
    let mut bytes = |name: &str, shape: &[usize], dtype| {
        loader.load_bytes(&format!("{p}.{name}"), shape, dtype)
    };
    let q_norm = bytes(
        "attn.q_norm.weight",
        &[mix.q_lora],
        safetensors::Dtype::BF16,
    )?;
    let kv_norm = bytes(
        "attn.kv_norm.weight",
        &[mix.head_dim],
        safetensors::Dtype::BF16,
    )?;
    let attn_sink = bytes("attn.attn_sink", &[mix.heads], safetensors::Dtype::F32)?;
    let o_width = mix.o_groups * mix.o_rank;
    let wo_a = bytes(
        "attn.wo_a.weight",
        &[o_width, mix.o_in],
        safetensors::Dtype::F8_E4M3,
    )?;
    let wo_a_scale = bytes(
        "attn.wo_a.scale",
        &[o_width / 32, mix.o_in / 32],
        safetensors::Dtype::F8_E8M0,
    )?;
    let norm = bytes("attn_norm.weight", &[h], safetensors::Dtype::BF16)?;
    let post_norm = bytes("ffn_norm.weight", &[h], safetensors::Dtype::BF16)?;
    let gate_weight = bytes(
        "ffn.gate.weight",
        &[ffn.experts, h],
        safetensors::Dtype::BF16,
    )?;
    let gate_bias = bytes("ffn.gate.bias", &[ffn.experts], safetensors::Dtype::F32)?;
    let shared_gate_codes = bytes(
        "ffn.shared_experts.w1.weight",
        &[i, h],
        safetensors::Dtype::F8_E4M3,
    )?;
    let shared_gate_scales = bytes(
        "ffn.shared_experts.w1.scale",
        &[i.div_ceil(32), h / 32],
        safetensors::Dtype::F8_E8M0,
    )?;
    let shared_up_codes = bytes(
        "ffn.shared_experts.w3.weight",
        &[i, h],
        safetensors::Dtype::F8_E4M3,
    )?;
    let shared_up_scales = bytes(
        "ffn.shared_experts.w3.scale",
        &[i.div_ceil(32), h / 32],
        safetensors::Dtype::F8_E8M0,
    )?;
    let shared_down_codes = bytes(
        "ffn.shared_experts.w2.weight",
        &[h, i],
        safetensors::Dtype::F8_E4M3,
    )?;
    let shared_down_scales = bytes(
        "ffn.shared_experts.w2.scale",
        &[h.div_ceil(32), i / 32],
        safetensors::Dtype::F8_E8M0,
    )?;
    Ok((
        attn_hc,
        ffn_hc,
        MixerWeights {
            wq_a: projection(loader, &format!("{p}.attn.wq_a"), mix.q_lora, h)?,
            q_norm,
            wq_b: projection(
                loader,
                &format!("{p}.attn.wq_b"),
                mix.heads * mix.head_dim,
                mix.q_lora,
            )?,
            wkv: projection(loader, &format!("{p}.attn.wkv"), mix.head_dim, h)?,
            kv_norm,
            attn_sink,
            wo_a,
            wo_a_scale,
            wo_b: projection(loader, &format!("{p}.attn.wo_b"), h, o_width)?,
        },
        FfnWeights {
            gate_weight,
            gate_bias,
            norm,
            post_norm,
            shared_gate_codes,
            shared_gate_scales,
            shared_up_codes,
            shared_up_scales,
            shared_down_codes,
            shared_down_scales,
        },
    ))
}

pub(super) fn routed(
    loader: &mut Loader<'_>,
    p: &str,
    h: usize,
    i: usize,
) -> Result<RoutedExpertWeights> {
    Ok(RoutedExpertWeights {
        gate_codes: loader.load_bytes(
            &format!("{p}.w1.weight"),
            &[i, h / 2],
            safetensors::Dtype::I8,
        )?,
        gate_scales: loader.load_bytes(
            &format!("{p}.w1.scale"),
            &[i, h / 32],
            safetensors::Dtype::F8_E8M0,
        )?,
        up_codes: loader.load_bytes(
            &format!("{p}.w3.weight"),
            &[i, h / 2],
            safetensors::Dtype::I8,
        )?,
        up_scales: loader.load_bytes(
            &format!("{p}.w3.scale"),
            &[i, h / 32],
            safetensors::Dtype::F8_E8M0,
        )?,
        down_codes: loader.load_bytes(
            &format!("{p}.w2.weight"),
            &[h, i / 2],
            safetensors::Dtype::I8,
        )?,
        down_scales: loader.load_bytes(
            &format!("{p}.w2.scale"),
            &[h, i / 32],
            safetensors::Dtype::F8_E8M0,
        )?,
    })
}

fn copy_ring_rows(
    stream: &Arc<CudaStream>,
    source: &LatentRing,
    destination: &mut LatentRing,
    (mut src, mut dst): (usize, usize),
    mut count: usize,
    width: usize,
) -> Result<()> {
    ensure!(
        width > 0 && width.is_multiple_of(32),
        "invalid latent ring width"
    );
    let src_rows = source.codes.len() / width;
    let dst_rows = destination.codes.len() / width;
    ensure!(
        src_rows > 0
            && dst_rows > 0
            && source.codes.len().is_multiple_of(width)
            && destination.codes.len().is_multiple_of(width)
            && source.scales.len() == source.codes.len() / 32
            && destination.scales.len() == destination.codes.len() / 32,
        "invalid latent ring storage"
    );
    while count != 0 {
        src %= src_rows;
        dst %= dst_rows;
        let n = count.min(src_rows - src).min(dst_rows - dst);
        for (from, to, stride) in [
            (&source.codes, &mut destination.codes, width),
            (&source.scales, &mut destination.scales, width / 32),
        ] {
            stream.memcpy_dtod(
                &from.slice(src * stride..(src + n) * stride),
                &mut to.slice_mut(dst * stride..(dst + n) * stride),
            )?;
        }
        count -= n;
        src += n;
        dst += n;
    }
    Ok(())
}

pub(crate) struct StagedDraft {
    pub config: DraftConfig,
    stream: Arc<CudaStream>,
    capacity: usize,
    rows: usize,
    hc: HcRuntime,
    mixer: DeepseekMixer,
    ffn: DeepseekFfn,
    router_weights: Vec<CudaSlice<f32>>,
    router_input: CudaSlice<f32>,
    router_cast: CudaFunction,
    slots: Option<super::super::moe::Slots>,
    main_projection: Fp8Projection,
    main_norm: CudaSlice<bf16>,
    final_norm: CudaSlice<bf16>,
    markov_embed: CudaSlice<bf16>,
    markov_head: CudaSlice<bf16>,
    confidence: CudaSlice<bf16>,
    rings: Vec<LatentRing>,
    checkpoint: Vec<LatentRing>,
    block: BlockWindow,
    sequence: CudaSlice<i32>,
    position: CudaSlice<i32>,
    positions: CudaSlice<i32>,
    prepare: CudaFunction,
    ids: CudaSlice<u32>,
    tokens: CudaSlice<u32>,
    main: CudaSlice<bf16>,
    main_codes: CudaSlice<u8>,
    main_scales: CudaSlice<u8>,
    kv: CudaSlice<bf16>,
    x: CudaSlice<bf16>,
    n: CudaSlice<bf16>,
    qkv: CudaSlice<bf16>,
    out: CudaSlice<bf16>,
    base: CudaSlice<f32>,
    bias: CudaSlice<f32>,
    scores: CudaSlice<f32>,
    parent: CudaSlice<bf16>,
    confidences: CudaSlice<f32>,
    host_confidence: Vec<f32>,
    proposal_fault: CudaSlice<u32>,
    validate_anchor: CudaFunction,
    parent_embedding: CudaFunction,
    sum: CudaFunction,
    confidence_dot: CudaFunction,
    head_projection: CudaFunction,
    half_head: Option<StagedHalfHead>,
    #[cfg(feature = "cuda")]
    graphs: Vec<(CudaGraph, CudaGraph)>,
    #[cfg(feature = "cuda")]
    captured_depth: usize,
    #[cfg(all(test, feature = "cuda"))]
    diagnostic_suffix: Option<CudaGraph>,
}

impl StagedDraft {
    #[cfg(all(test, feature = "cuda"))]
    pub(in crate::backend::cuda) fn test_bits(&self) -> Result<Vec<u8>> {
        let mut output = Vec::new();
        for values in [&self.x, &self.n, &self.hc.stream] {
            super::super::super::copy::bits(&self.stream, values, &mut output)?;
        }
        for values in [
            &self.base,
            &self.scores,
            &self.confidences,
            &self.hc.mix_pre,
            &self.hc.mix_post,
            &self.hc.mix_comb,
        ] {
            for value in self.stream.clone_dtoh(values)? {
                output.extend_from_slice(&value.to_bits().to_le_bytes());
            }
        }
        for token in self.stream.clone_dtoh(&self.tokens)? {
            output.extend_from_slice(&token.to_le_bytes());
        }
        self.state_bits(0, 128, &mut output)?;
        Ok(output)
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn resident(
        path: &Path,
        d: &Device,
        config: DraftConfig,
        capacity: usize,
        rows: usize,
        blas: &mut Blas,
    ) -> Result<Self> {
        blas.enable_fp8(&d.ctx)?;
        Self::new(path, d, config, capacity, rows, (false, blas))
    }

    pub(crate) fn load(
        path: &Path,
        d: &Device,
        config: DraftConfig,
        capacity: usize,
        rows: usize,
        blas: &Blas,
    ) -> Result<Self> {
        Self::new(path, d, config, capacity, rows, (true, blas))
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn capture(
        &mut self,
        depth: usize,
        target: (&CudaSlice<bf16>, &CudaSlice<bf16>),
        mut compute: Compute<'_>,
    ) -> Result<()> {
        ensure!(
            self.ffn.tiered && self.graphs.is_empty(),
            "staged graph binding is not empty/tiered"
        );
        let stream = self.stream.clone();
        let before = stream.context().mem_get_info()?.0;
        MarkovRows::Prefix(depth).count(self.config.block_size)?;
        let mut graphs = Vec::with_capacity(self.config.num_hidden_layers);
        for stage in 0..self.config.num_hidden_layers {
            let prefix = super::super::moe::graphs::record_stream(&stream, || {
                self.prefix(stage, 1, target.0, &mut compute, None)
            })?;
            let suffix = self.capture_suffix(stage, target.1, MarkovRows::Prefix(depth))?;
            #[cfg(test)]
            if stage + 1 == self.config.num_hidden_layers {
                let full = self.capture_suffix(stage, target.1, MarkovRows::Full(None))?;
                full.upload()?;
                self.diagnostic_suffix = Some(full);
            }
            prefix.upload()?;
            suffix.upload()?;
            stream.synchronize()?;
            graphs.push((prefix, suffix));
        }
        let after = stream.context().mem_get_info()?.0;
        eprintln!(
            "{}",
            serde_json::json!({"staged_graph_binding": {
                "segments": graphs.len() * 2 + usize::from(cfg!(test)), "free_before_bytes": before, "free_after_bytes": after,
                "allocation_bytes": before.saturating_sub(after)
            }})
        );
        self.graphs = graphs;
        self.captured_depth = depth;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn capture_suffix(
        &mut self,
        stage: usize,
        head: &CudaSlice<bf16>,
        selection: MarkovRows<'_>,
    ) -> Result<CudaGraph> {
        let stream = self.stream.clone();
        super::super::moe::graphs::record_stream(&stream, || {
            self.ffn.contribute::<true, false>(
                &stream,
                self.config.block_size,
                (&self.n, &mut self.out),
                stage,
                Accumulator::Fp32,
                None,
            )?;
            self.suffix(stage, None)?;
            if stage + 1 == self.config.num_hidden_layers {
                self.heads(head, None, selection)?;
            }
            Ok(())
        })
    }

    #[cfg(feature = "cuda")]
    pub(in crate::backend::cuda) fn bind_slots(
        &mut self,
        slots: super::super::moe::Slots,
    ) -> Result<()> {
        ensure!(
            self.ffn.tiered && self.slots.is_none(),
            "staged expert service already bound or resident"
        );
        self.slots = Some(slots);
        Ok(())
    }

    fn new(
        path: &Path,
        d: &Device,
        config: DraftConfig,
        capacity: usize,
        rows: usize,
        execution: (bool, &Blas),
    ) -> Result<Self> {
        let (tiered, blas) = execution;
        let spec = ModelSpec::read(path)?;
        let staged = config
            .staged
            .as_ref()
            .context("staged draft config missing")?;
        let geometry = staged.catalogue.geometry();
        ensure!(
            rows >= config.block_size && capacity >= rows,
            "staged draft capacity"
        );
        let target_capacity = capacity;
        let capacity = target_capacity
            .checked_add(config.block_size)
            .filter(|&extent| i32::try_from(extent).is_ok())
            .context("staged draft scratch position extent exceeds i32")?;
        let mut binding = deepseek_hc_binding(&spec)?;
        binding.rounding = HcRounding::Fp32ResidualSum;
        let mix = MixerGeometry::new(&spec)?;
        let mut fg = FfnGeometry::new(&spec)?;
        fg.experts = geometry.experts as usize;
        fg.top_k = geometry.top_k as usize;
        let (h, b, rank, stages, window, width) = (
            config.hidden_size,
            config.block_size,
            config.markov_rank,
            config.num_hidden_layers,
            mix.window,
            mix.head_dim,
        );
        let s = &d.stream;
        let mut hc = HcRuntime::new(&d.ctx, s, binding, stages, b)?;
        let mut mixer = DeepseekMixer::new_range(
            &d.ctx,
            s,
            &spec,
            spec.layers.len()..spec.layers.len() + stages,
            rows,
        )?;
        let rotary =
            super::super::super::cubin::module(&d.ctx, "rope")?.load_function("rope_inv_freq")?;
        for inverse in &mut mixer.inv_freq {
            unsafe {
                s.launch_builder(&rotary)
                    .arg(inverse)
                    .arg(&spec.rope_theta)
                    .arg(&(mix.rotary as i32))
                    .launch(super::super::super::ops::flat(mix.rotary / 2))?;
            }
        }
        let mut ffn = DeepseekFfn::new_scoped(&d.ctx, s, &spec, geometry, rows)?;
        let mapped = crate::checkpoint::MappedCheckpoint::open(path)?;
        let mut manifest = mapped.manifest(&spec, crate::checkpoint::LoadPolicy::TextOnly)?;
        for (name, entry) in &mut manifest.entries {
            entry.load = entry.scope == crate::checkpoint::TensorScope::Mtp
                && !name.ends_with(".ffn.gate.bias_vl")
                && (!tiered || !name.contains(".ffn.experts."));
        }
        let active_nonexpert = manifest
            .entries
            .iter()
            .filter(|(name, entry)| entry.load && !name.contains(".ffn.experts."))
            .count();
        let text_vl_deferred = manifest
            .entries
            .iter()
            .filter(|(name, entry)| {
                entry.scope == crate::checkpoint::TensorScope::Mtp
                    && name.ends_with(".ffn.gate.bias_vl")
                    && !entry.load
            })
            .count();
        ensure!(
            active_nonexpert == 94 && text_vl_deferred == 3,
            "staged text manifest tensor counts differ"
        );
        let expected = staged.resident_weight_bytes
            + if tiered {
                0
            } else {
                staged.catalogue.slot_bytes()
                    * u64::from(geometry.layers)
                    * u64::from(geometry.experts)
            };
        let mut weights = super::super::super::weights::checkpoint_mapped(
            &mapped,
            d,
            Some(&manifest),
            false,
            |l| {
                let mut ffns = Vec::new();
                let mut routed_layers = Vec::new();
                for stage in 0..stages {
                    let p = format!("mtp.{stage}");
                    let (a, f, m, w) = load_layer(l, &p, &mix, &fg, binding)?;
                    hc.bind_layer(stage, a, f)?;
                    mixer.bind_layer(stage, m)?;
                    ffns.push(w);
                    let mut experts = Vec::new();
                    if !tiered {
                        for expert in 0..fg.experts {
                            experts.push(routed(
                                l,
                                &format!("{p}.ffn.experts.{expert}"),
                                h,
                                fg.expert_intermediate,
                            )?);
                        }
                    }
                    routed_layers.push(experts);
                }
                let main = projection(l, "mtp.0.main_proj", h, config.capture_width())?;
                let mut bf = |name: &str, shape: Vec<usize>| l.load(&[(name.into(), shape)]);
                Ok((
                    ffns,
                    main,
                    bf("mtp.0.main_norm.weight", vec![h])?,
                    bf("mtp.2.norm.weight", vec![h])?,
                    bf(
                        "mtp.2.markov_head.embed.weight",
                        vec![config.vocab_size, rank],
                    )?,
                    bf(
                        "mtp.2.markov_head.head.weight",
                        vec![config.vocab_size, rank],
                    )?,
                    bf("mtp.2.confidence_head.proj.weight", vec![1, h + rank])?,
                    routed_layers,
                    l.bytes,
                ))
            },
        )?
        .0;
        ensure!(
            weights.8 as u64 == expected,
            "staged upload bytes={} expected={expected}",
            weights.8
        );
        let half_head = if d.info.arch.fp16_stored_half() {
            let shared = mapped.tensor("head.weight")?;
            ensure!(
                shared.dtype() == safetensors::Dtype::BF16
                    && shared.shape() == [config.vocab_size, h],
                "invalid head.weight for staged projection"
            );
            check_shared_head_words(shared.data())?;
            let mut half = StagedHalfHead {
                cast: super::super::super::cubin::module(&d.ctx, "q38_common")?
                    .load_function("checked_bf16_to_f16_words")?,
                shared_projection: super::super::super::cubin::module(&d.ctx, "gemm_skinny")?
                    .load_function("gemm_skinny_bf16_weight_f16_input_f32")?,
                input: s.alloc_zeros(b * h)?,
                fault: s.alloc_zeros(1)?,
            };
            half.weight(s, "mtp.2.markov_head.embed.weight", &mut weights.4)?;
            half.weight(s, "mtp.2.markov_head.head.weight", &mut weights.5)?;
            half.weight(s, "mtp.2.confidence_head.proj.weight", &mut weights.6)?;
            Some(half)
        } else {
            None
        };
        eprintln!(
            "PASS STAGED_NATIVE_BIND stages={stages} expert_catalogue={} active_nonexpert={active_nonexpert} text_vl_deferred={text_vl_deferred} uploaded_bytes={} tiered={tiered} target_capacity={target_capacity} draft_capacity={capacity} missing=0 unexpected=0 initialized=0",
            geometry.layers * geometry.experts,
            weights.8
        );
        let router_cast = super::super::super::cubin::module(&d.ctx, "vision_ops")?
            .load_function("bf16_words_to_f32")?;
        let mut router_weights = Vec::with_capacity(stages);
        for (stage, w) in weights.0.into_iter().enumerate() {
            let count = fg.experts * h;
            ensure!(
                w.gate_weight.len() == count * 2,
                "staged router storage extent"
            );
            let mut promoted = s.alloc_zeros::<f32>(count)?;
            unsafe {
                s.launch_builder(&router_cast)
                    .arg(&w.gate_weight)
                    .arg(&mut promoted)
                    .arg(&u32::try_from(count)?)
                    .launch(super::super::super::ops::flat(count))?;
            }
            router_weights.push(promoted);
            ffn.bind_layer(s, stage, w)?;
        }
        for (stage, experts) in weights.7.into_iter().enumerate() {
            for (expert, weight) in experts.into_iter().enumerate() {
                ffn.bind_routed(stage, expert, weight)?;
            }
        }
        if tiered {
            ffn.bind_tier(s)?;
        } else {
            ffn.finish_routed(s)?;
        }
        d.finish_upload()?;
        hc.prepare_f32_blas(s, blas)?;
        let rings = (0..stages)
            .map(|_| {
                Ok(LatentRing {
                    codes: s.alloc_zeros(window * width)?,
                    scales: s.alloc_zeros(window * width / 32)?,
                })
            })
            .collect::<Result<_>>()?;
        let checkpoint = (0..stages)
            .map(|_| {
                Ok(LatentRing {
                    codes: s.alloc_zeros(4 * width)?,
                    scales: s.alloc_zeros(4 * width / 32)?,
                })
            })
            .collect::<Result<_>>()?;
        let module = super::super::super::cubin::module(&d.ctx, "markov")?;
        let capture = config.capture_width();
        let noise = config.mask_token_id;
        Ok(Self {
            config,
            stream: s.clone(),
            capacity,
            rows,
            hc,
            mixer,
            ffn,
            router_weights,
            router_input: s.alloc_zeros(b * h)?,
            router_cast,
            slots: None,
            main_projection: weights.1,
            main_norm: weights.2,
            final_norm: weights.3,
            markov_embed: weights.4,
            markov_head: weights.5,
            confidence: weights.6,
            rings,
            checkpoint,
            block: BlockWindow::new(s, window, width, b)?,
            sequence: s.alloc_zeros(8)?,
            position: s.alloc_zeros(1)?,
            positions: s.alloc_zeros(rows * 3)?,
            prepare: super::super::super::cubin::module(&d.ctx, "rope")?
                .load_function("sequence_positions_causal")?,
            ids: s.clone_htod(&vec![noise; b])?,
            tokens: s.alloc_zeros(b + 1)?,
            main: s.alloc_zeros(rows * h)?,
            main_codes: s.alloc_zeros(rows * capture)?,
            main_scales: s.alloc_zeros(rows * capture / 32)?,
            kv: s.alloc_zeros(rows * width)?,
            x: s.alloc_zeros(b * h)?,
            n: s.alloc_zeros(b * h)?,
            qkv: s.alloc_zeros(b * (mix.heads * width + width))?,
            out: s.alloc_zeros(b * h)?,
            base: s.alloc_zeros(b * spec.vocab as usize)?,
            bias: s.alloc_zeros(spec.vocab as usize)?,
            scores: s.alloc_zeros(b * spec.vocab as usize)?,
            parent: s.alloc_zeros(rank)?,
            confidences: s.alloc_zeros(b)?,
            host_confidence: vec![0.0; b],
            proposal_fault: s.alloc_zeros(1)?,
            validate_anchor: module.load_function("validate_draft_anchor")?,
            parent_embedding: module.load_function("guarded_parent_embedding")?,
            sum: module.load_function("sum_argmax_f32")?,
            confidence_dot: module.load_function("concat_dot")?,
            half_head,
            head_projection: super::super::super::cubin::module(&d.ctx, "gemm_skinny")?
                .load_function("gemm_skinny_bf16_f32")?,
            #[cfg(feature = "cuda")]
            graphs: Vec::new(),
            #[cfg(feature = "cuda")]
            captured_depth: 0,
            #[cfg(all(test, feature = "cuda"))]
            diagnostic_suffix: None,
        })
    }
}

fn bf_trace(
    s: &Arc<CudaStream>,
    trace: &mut Option<&mut crate::trace::Trace>,
    name: &str,
    shape: Vec<usize>,
    data: &CudaSlice<bf16>,
) -> Result<()> {
    if let Some(t) = trace.as_deref_mut() {
        let count = shape.iter().product::<usize>();
        t.add(
            name.into(),
            shape,
            s.clone_dtoh(&data.slice(..count))?
                .into_iter()
                .map(bf16::to_f32)
                .collect(),
        )?;
    }
    Ok(())
}

struct StagedHalfHead {
    cast: CudaFunction,
    shared_projection: CudaFunction,
    input: CudaSlice<bf16>,
    fault: CudaSlice<u32>,
}

impl StagedHalfHead {
    fn convert(
        s: &Arc<CudaStream>,
        cast: &CudaFunction,
        fault: &mut CudaSlice<u32>,
        src: u64,
        dst: u64,
        count: usize,
    ) -> Result<()> {
        unsafe {
            s.launch_builder(cast)
                .arg(&src)
                .arg(&dst)
                .arg(&(count as u64))
                .arg(&0u32)
                .arg(fault)
                .launch(super::super::super::ops::grid(
                    count.div_ceil(256).min(65535),
                    256,
                ))?;
        }
        Ok(())
    }
    fn weight(
        &mut self,
        s: &Arc<CudaStream>,
        name: &str,
        data: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        use crate::backend::gpu::DevicePtrMut;
        let count = data.len();
        {
            let (ptr, _access) = data.device_ptr_mut(s);
            Self::convert(s, &self.cast, &mut self.fault, ptr, ptr, count)?;
        }
        ensure!(
            s.clone_dtoh(&self.fault)?[0] == 0,
            "{name} exceeds finite FP16 range"
        );
        Ok(())
    }
    fn activation(
        &mut self,
        s: &Arc<CudaStream>,
        data: &CudaSlice<bf16>,
        count: usize,
    ) -> Result<()> {
        use crate::backend::gpu::DevicePtrMut;
        ensure!(
            count > 0 && count <= data.len() && count <= self.input.len(),
            "staged half activation extent"
        );
        let (src, _read) = data.device_ptr(s);
        let (dst, _write) = self.input.device_ptr_mut(s);
        Self::convert(s, &self.cast, &mut self.fault, src, dst, count)?;
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum MarkovRows<'a> {
    Full(Option<&'a [u32]>),
    #[cfg(feature = "cuda")]
    Prefix(usize),
}
impl MarkovRows<'_> {
    fn steps(
        self,
        block: usize,
        vocab: usize,
    ) -> Result<impl ExactSizeIterator<Item = (usize, Option<std::ops::Range<usize>>)>> {
        let full = matches!(self, Self::Full(_));
        Ok((0..self.count(block)?)
            .map(move |row| (row, full.then_some(row * vocab..(row + 1) * vocab))))
    }

    fn count(self, block: usize) -> Result<usize> {
        match self {
            Self::Full(_) => Ok(block),
            #[cfg(feature = "cuda")]
            Self::Prefix(rows) => {
                ensure!(
                    (1..=3).contains(&rows) && rows <= block,
                    "invalid staged proposal depth {rows}"
                );
                Ok(rows)
            }
        }
    }
}

fn check_shared_head_words(data: &[u8]) -> Result<()> {
    let (words, tail) = data.as_chunks::<2>();
    ensure!(
        tail.is_empty()
            && words
                .iter()
                .all(|w| u16::from_le_bytes(*w) & 0x7fff < 0x4780),
        "head.weight exceeds finite FP16 range"
    );
    Ok(())
}

fn fp_trace(
    s: &Arc<CudaStream>,
    trace: &mut Option<&mut crate::trace::Trace>,
    name: &str,
    shape: Vec<usize>,
    data: &CudaSlice<f32>,
) -> Result<()> {
    if let Some(t) = trace.as_deref_mut() {
        let count = shape.iter().product::<usize>();
        t.add(name.into(), shape, s.clone_dtoh(&data.slice(..count))?)?;
    }
    Ok(())
}

impl StagedDraft {
    fn sequence(&self, rows: usize) -> Result<SeqRef> {
        ensure!(
            rows > 0 && rows <= self.rows && rows <= 64,
            "staged sequence row extent"
        );
        unsafe {
            self.stream
                .launch_builder(&self.prepare)
                .arg(&self.position)
                .arg(&self.sequence)
                .arg(&self.positions)
                .arg(&(rows as i32))
                .arg(&(self.capacity as i32))
                .arg(&0i32)
                .launch(super::super::super::ops::grid(1, 256))?;
        }
        Ok(SeqRef {
            ptr: self.sequence.device_ptr(&self.stream).0,
        })
    }

    pub(crate) fn inject(
        &mut self,
        input: &CudaSlice<bf16>,
        rows: usize,
        start: usize,
        position: Option<&CudaSlice<i32>>,
        compute: Compute<'_>,
        mut trace: Option<&mut crate::trace::Trace>,
    ) -> Result<()> {
        ensure!(
            rows > 0
                && rows <= self.rows
                && start
                    .checked_add(rows)
                    .is_some_and(|end| end <= self.capacity),
            "staged injection capacity"
        );
        let s = &self.stream;
        if let Some(position) = position {
            s.memcpy_dtod(position, &mut self.position)?;
        } else {
            s.memcpy_htod(&[start as i32], &mut self.position)?;
        }
        let seq = self.sequence(rows)?;
        let (h, capture) = (self.config.hidden_size, self.config.capture_width());
        ensure!(input.len() >= rows * capture, "staged tap extent");
        bf_trace(
            s,
            &mut trace,
            "input.main_hidden.0",
            vec![1, rows, capture],
            input,
        )?;
        self.mixer.ops.act_quant(
            s,
            view(
                input,
                s,
                0,
                [rows as u32, capture as u32],
                [capture as u64, 1],
            )?,
            &mut TensorMut(view(
                &self.main_codes,
                s,
                0,
                [rows as u32, capture as u32],
                [capture as u64, 1],
            )?),
            &mut TensorMut(view(
                &self.main_scales,
                s,
                0,
                [rows as u32, (capture / 32) as u32],
                [(capture / 32) as u64, 1],
            )?),
        )?;
        self.mixer.project::<true>(
            s,
            compute.blas,
            &self.main_projection,
            (
                view(
                    &self.main_codes,
                    s,
                    0,
                    [rows as u32, capture as u32],
                    [capture as u64, 1],
                )?,
                view(
                    &self.main_scales,
                    s,
                    0,
                    [rows as u32, (capture / 32) as u32],
                    [(capture / 32) as u64, 1],
                )?,
            ),
            TensorMut(view(
                &self.main,
                s,
                0,
                [rows as u32, h as u32],
                [h as u64, 1],
            )?),
        )?;
        bf_trace(s, &mut trace, "main_proj.0", vec![1, rows, h], &self.main)?;
        let main = view(
            &self.main,
            s,
            0,
            [rows as u32, 1, h as u32],
            [h as u64, h as u64, 1],
        )?;
        self.mixer.common.norm.rms_with(
            s,
            RowDomain {
                meta: seq,
                row_base: 0,
                row_capacity: rows as u32,
            },
            main,
            view(&self.main_norm, s, 0, [h as u32], [1])?,
            &mut TensorMut(main),
            RmsOptions {
                mode: RmsMode::Unrounded,
                eps: self.config.rms_norm_eps,
            },
        )?;
        bf_trace(s, &mut trace, "main_norm.0", vec![1, rows, h], &self.main)?;
        let codes = view(
            &self.mixer.act_hidden_codes,
            s,
            0,
            [rows as u32, h as u32],
            [h as u64, 1],
        )?;
        let groups = h / 32;
        let scales = view(
            &self.mixer.act_hidden_scales,
            s,
            0,
            [rows as u32, groups as u32],
            [groups as u64, 1],
        )?;
        self.mixer.ops.act_quant(
            s,
            view(&self.main, s, 0, [rows as u32, h as u32], [h as u64, 1])?,
            &mut TensorMut(codes),
            &mut TensorMut(scales),
        )?;
        for (stage, ring) in self.rings.iter().enumerate() {
            self.mixer.seed(
                s,
                &compute,
                (stage, ring),
                (codes, scales),
                &mut self.kv,
                seq,
            )?;
        }
        Ok(())
    }

    pub(crate) fn body(
        &mut self,
        start: usize,
        target: (&CudaSlice<bf16>, &CudaSlice<bf16>),
        compute: Compute<'_>,
        trace: Option<&mut crate::trace::Trace>,
        forced: Option<&[u32]>,
    ) -> Result<()> {
        let mut slots = self.slots.take();
        let result = self.body_tier(
            start,
            target,
            compute,
            trace,
            MarkovRows::Full(forced),
            slots.as_mut(),
        );
        self.slots = slots;
        result
    }

    fn body_tier(
        &mut self,
        start: usize,
        target: (&CudaSlice<bf16>, &CudaSlice<bf16>),
        mut compute: Compute<'_>,
        mut trace: Option<&mut crate::trace::Trace>,
        selection: MarkovRows<'_>,
        mut tier: Option<&mut super::super::moe::Slots>,
    ) -> Result<()> {
        let (b, h, v) = (
            self.config.block_size,
            self.config.hidden_size,
            self.config.vocab_size,
        );
        ensure!(
            start > 0 && start.checked_add(b).is_some_and(|end| end <= self.capacity),
            "staged proposal position"
        );
        ensure!(
            target.0.len() == v * h && target.1.len() == v * h,
            "staged shared embedding/head extent"
        );
        if let MarkovRows::Full(Some(ids)) = selection {
            ensure!(
                ids.len() == b && ids.iter().all(|id| (*id as usize) < v),
                "staged forced ids"
            );
        }
        ensure!(
            !self.ffn.tiered || tier.is_some(),
            "staged expert service is unbound"
        );
        for stage in 0..self.config.num_hidden_layers {
            self.prefix(stage, start, target.0, &mut compute, trace.as_deref_mut())?;
            if let Some(tier) = tier.as_deref_mut() {
                self.ffn.service_tier(&self.stream, b, stage, tier)?;
            }
            self.ffn.contribute::<true, false>(
                &self.stream,
                b,
                (&self.n, &mut self.out),
                stage,
                Accumulator::Fp32,
                tier.as_deref_mut(),
            )?;
            self.suffix(stage, trace.as_deref_mut())?;
        }
        self.heads(target.1, trace, selection)
    }

    fn prefix(
        &mut self,
        stage: usize,
        start: usize,
        embedding: &CudaSlice<bf16>,
        compute: &mut Compute<'_>,
        mut trace: Option<&mut crate::trace::Trace>,
    ) -> Result<()> {
        let (b, h) = (self.config.block_size, self.config.hidden_size);
        let s = &self.stream;
        let seq = if stage == 0 {
            let seq = self.sequence(b)?;
            unsafe {
                s.launch_builder(&self.validate_anchor)
                    .arg(&mut self.ids)
                    .arg(&mut self.tokens)
                    .arg(&mut self.proposal_fault)
                    .arg(&(self.config.vocab_size as u32))
                    .launch(super::super::super::ops::grid(1, 1))?;
            }
            self.hc.begin_forward(s, b, &self.ids, embedding)?;
            if let Some(t) = trace.as_deref_mut() {
                t.add(
                    "input.anchor.0".into(),
                    vec![1],
                    s.clone_dtoh(&self.ids.slice(..1))?
                        .into_iter()
                        .map(|x| x as f32)
                        .collect(),
                )?;
            }
            seq
        } else {
            SeqRef {
                ptr: self.sequence.device_ptr(s).0,
            }
        };
        self.hc.hc_pre_blas(
            s,
            compute.blas,
            (stage, HcSublayer::Attention, HcPreSource::Carried),
            b,
            &mut self.x,
        )?;
        self.mix_trace(&mut trace, stage, "attn")?;
        bf_trace(
            s,
            &mut trace,
            &format!("stage{stage}.collapse.0"),
            vec![1, b, h],
            &self.x,
        )?;
        self.ffn.norm(
            s,
            NormStep {
                seq,
                rows: b,
                x: &self.x,
                n: &mut self.n,
                layer: stage,
                post: false,
            },
        )?;
        bf_trace(
            s,
            &mut trace,
            &format!("stage{stage}.attn_norm.0"),
            vec![1, b, h],
            &self.n,
        )?;
        #[cfg(test)]
        let query_capture = trace.is_some();
        #[cfg(test)]
        if query_capture {
            self.mixer
                .query_stores
                .borrow_mut()
                .insert("staged".into(), Vec::new());
        }
        self.mixer.run::<true>(
            s,
            compute.blas,
            compute.ops,
            &self.rings[stage],
            MixerStep {
                position: start,
                rows: b,
                x: &self.n,
                qkv: &mut self.qkv,
                out: &mut self.out,
                seq,
                block: Some(&mut self.block),
            },
            stage,
        )?;
        #[cfg(test)]
        if query_capture {
            let g = &self.mixer.geometry;
            let q = b * g.heads * g.head_dim;
            let mut stores = self.mixer.query_stores.borrow_mut();
            stores.remove("staged");
            stores.insert("q_rotary".into(), s.clone_dtoh(&self.qkv.slice(..q))?);
            stores.insert(
                "kv_rotary".into(),
                s.clone_dtoh(&self.qkv.slice(q..q + b * g.head_dim))?,
            );
            stores.insert("o_inverse".into(), s.clone_dtoh(&self.mixer.o.slice(..q))?);
            stores.insert(
                "wo_a".into(),
                s.clone_dtoh(&self.mixer.groups.slice(..b * g.o_groups * g.o_rank))?,
            );
            for name in [
                "q_a",
                "q_norm",
                "q_b",
                "kv_a",
                "kv_norm",
                "q_rotary",
                "kv_rotary",
                "o_inverse",
                "wo_a",
            ] {
                let values = stores
                    .remove(name)
                    .with_context(|| format!("staged attention primitive {name} missing"))?;
                stores.insert(format!("stage{stage}.{name}"), values);
            }
        }
        bf_trace(
            s,
            &mut trace,
            &format!("stage{stage}.attn.0"),
            vec![1, b, h],
            &self.out,
        )?;
        self.hc
            .hc_post(s, stage, HcSublayer::Attention, b, &self.out)?;
        self.hc.hc_pre_blas(
            s,
            compute.blas,
            (stage, HcSublayer::Ffn, HcPreSource::AttentionOwn),
            b,
            &mut self.x,
        )?;
        self.mix_trace(&mut trace, stage, "ffn")?;
        bf_trace(
            s,
            &mut trace,
            &format!("stage{stage}.collapse.1"),
            vec![1, b, h],
            &self.x,
        )?;
        self.ffn.norm(
            s,
            NormStep {
                seq,
                rows: b,
                x: &self.x,
                n: &mut self.n,
                layer: stage,
                post: true,
            },
        )?;
        bf_trace(
            s,
            &mut trace,
            &format!("stage{stage}.ffn_norm.0"),
            vec![1, b, h],
            &self.n,
        )?;
        let count = u32::try_from(b * h)?;
        unsafe {
            s.launch_builder(&self.router_cast)
                .arg(&self.n)
                .arg(&mut self.router_input)
                .arg(&count)
                .launch(super::super::super::ops::flat(b * h))?;
        }
        let experts = self.ffn.geometry.experts;
        compute.blas.linear_f32(
            view(
                &self.router_weights[stage],
                s,
                0,
                [experts as u32, h as u32],
                [h as u64, 1],
            )?,
            view(
                &self.router_input,
                s,
                0,
                [b as u32, h as u32],
                [h as u64, 1],
            )?,
            &mut TensorMut(view(
                &self.ffn.logits,
                s,
                0,
                [b as u32, experts as u32],
                [experts as u64, 1],
            )?),
        )?;
        self.ffn.select_only::<true>(s, b, stage)?;
        #[cfg(test)]
        self.ffn.set_projection_capture(s, trace.is_some())?;
        fp_trace(
            s,
            &mut trace,
            &format!("stage{stage}.route.0.0"),
            vec![b, self.ffn.geometry.top_k],
            &self.ffn.route_weights,
        )?;
        #[cfg(test)]
        fp_trace(
            s,
            &mut trace,
            &format!("stage{stage}.route_logits"),
            vec![b, self.ffn.geometry.experts],
            &self.ffn.logits,
        )?;
        if let Some(t) = trace {
            let ids = s.clone_dtoh(&self.ffn.ids.slice(..b * self.ffn.geometry.top_k))?;
            t.add(
                format!("stage{stage}.route.0.1"),
                vec![b, self.ffn.geometry.top_k],
                ids.into_iter().map(|v| v as f32).collect(),
            )?;
        }
        Ok(())
    }

    fn suffix(&mut self, stage: usize, mut trace: Option<&mut crate::trace::Trace>) -> Result<()> {
        let (b, h) = (self.config.block_size, self.config.hidden_size);
        let s = &self.stream;
        #[cfg(test)]
        if let Some(t) = trace.as_deref_mut() {
            let g = &self.ffn.geometry;
            let routed = self
                .ffn
                .projected_routed
                .as_ref()
                .context("routed projection capture missing")?;
            let shared = self
                .ffn
                .projected_shared
                .as_ref()
                .context("shared projection capture missing")?;
            for (role, shape, data) in [
                ("routed", vec![b, g.top_k, 3, g.expert_intermediate], routed),
                ("shared", vec![b, 3, g.shared_intermediate], shared),
                (
                    "contributions",
                    vec![b, g.top_k, h],
                    &self.ffn.contributions,
                ),
                ("shared_out", vec![b, h], &self.ffn.shared_out),
            ] {
                let count = shape.iter().product::<usize>();
                t.add(
                    format!("stage{stage}.ffn_projections.{role}"),
                    shape,
                    s.clone_dtoh(&data.slice(..count))?
                        .into_iter()
                        .map(bf16::to_f32)
                        .collect(),
                )?;
            }
        }
        bf_trace(
            s,
            &mut trace,
            &format!("stage{stage}.ffn.0"),
            vec![1, b, h],
            &self.out,
        )?;
        self.hc.hc_post(s, stage, HcSublayer::Ffn, b, &self.out)?;
        bf_trace(
            s,
            &mut trace,
            &format!("stage{stage}.block.0.0"),
            vec![1, b, self.hc.binding.params.mult as usize, h],
            &self.hc.stream,
        )?;
        fp_trace(
            s,
            &mut trace,
            &format!("stage{stage}.block.0.1"),
            vec![1, b, self.hc.binding.params.mult as usize],
            &self.hc.mix_pre,
        )?;
        Ok(())
    }

    fn heads(
        &mut self,
        head: &CudaSlice<bf16>,
        mut trace: Option<&mut crate::trace::Trace>,
        selection: MarkovRows<'_>,
    ) -> Result<()> {
        let (b, h, v, rank) = (
            self.config.block_size,
            self.config.hidden_size,
            self.config.vocab_size,
            self.config.markov_rank,
        );
        use crate::backend::gpu::DevicePtrMut;
        let steps = selection.steps(b, v)?;
        let count = steps.len();
        let s = &self.stream;
        let seq = SeqRef {
            ptr: self.sequence.device_ptr(s).0,
        };
        self.hc.collapse_final(s, b, &mut self.x)?;
        bf_trace(s, &mut trace, "stage2.collapse.2", vec![1, b, h], &self.x)?;
        self.ffn
            .final_norm(s, seq, b, &self.x, &self.final_norm, &mut self.n)?;
        bf_trace(s, &mut trace, "final_norm.0", vec![1, b, h], &self.n)?;
        let (input, projection) = if let Some(half) = &mut self.half_head {
            s.memset_zeros(&mut half.fault)?;
            half.activation(s, &self.n, b * h)?;
            (&half.input, &half.shared_projection)
        } else {
            (&self.n, &self.head_projection)
        };
        Bf16F32Plan::bind(
            projection.clone(),
            view(input, s, 0, [b as u32, h as u32], [h as u64, 1])?,
            view(head, s, 0, [v as u32, h as u32], [h as u64, 1])?,
            view(&self.base, s, 0, [b as u32, v as u32], [v as u64, 1])?,
        )?
        .run(s)?;
        fp_trace(s, &mut trace, "base_head.0", vec![1, b, v], &self.base)?;
        for (row, score_span) in steps {
            unsafe {
                s.launch_builder(&self.parent_embedding)
                    .arg(&self.markov_embed)
                    .arg(&self.tokens.slice(row..row + 1))
                    .arg(&self.proposal_fault)
                    .arg(&mut self.parent)
                    .arg(&(rank as i32))
                    .launch(super::super::super::ops::flat(rank))?;
            }
            Bf16F32Plan::bind(
                self.head_projection.clone(),
                view(&self.parent, s, 0, [1, rank as u32], [rank as u64, 1])?,
                view(
                    &self.markov_head,
                    s,
                    0,
                    [v as u32, rank as u32],
                    [rank as u64, 1],
                )?,
                view(&self.bias, s, 0, [1, v as u32], [v as u64, 1])?,
            )?
            .run(s)?;
            fp_trace(
                s,
                &mut trace,
                &format!("markov.{row}.0"),
                vec![1, v],
                &self.bias,
            )?;
            if let Some(t) = trace.as_deref_mut() {
                let half = self.half_head.is_some();
                let values = s
                    .clone_dtoh(&self.parent)?
                    .into_iter()
                    .map(|v| {
                        if half {
                            half::f16::from_bits(v.to_bits()).to_f32()
                        } else {
                            v.to_f32()
                        }
                    })
                    .collect();
                t.add(format!("markov.{row}.1"), vec![1, rank], values)?;
            }
            let mut score_row = score_span.map(|span| self.scores.slice_mut(span));
            let score_ptr = score_row.as_mut().map(|dst| dst.device_ptr_mut(s));
            let scores = score_ptr.as_ref().map_or(0, |(ptr, _)| *ptr);
            unsafe {
                s.launch_builder(&self.sum)
                    .arg(&self.base.slice(row * v..(row + 1) * v))
                    .arg(&self.bias)
                    .arg(&scores)
                    .arg(&mut self.tokens.slice_mut(row + 1..row + 2))
                    .arg(&(v as i32))
                    .arg(&mut self.proposal_fault)
                    .arg(&(row as u32))
                    .launch(super::super::super::ops::grid(1, 1024))?;
            }
            if let MarkovRows::Full(Some(ids)) = selection {
                s.memcpy_htod(
                    &ids[row..row + 1],
                    &mut self.tokens.slice_mut(row + 1..row + 2),
                )?;
            }
        }
        let hidden = if let Some(half) = &mut self.half_head {
            half.activation(s, &self.x, count * h)?;
            &half.input
        } else {
            &self.x
        };
        unsafe {
            s.launch_builder(&self.confidence_dot)
                .arg(hidden)
                .arg(&self.markov_embed)
                .arg(&self.tokens.slice(..1))
                .arg(&self.tokens.slice(1..))
                .arg(&self.confidence)
                .arg(&mut self.confidences)
                .arg(&(count as i32))
                .arg(&(h as i32))
                .arg(&(rank as i32))
                .arg(&(v as i32))
                .arg(&self.proposal_fault)
                .launch(super::super::super::ops::grid(count, 256))?;
        }
        fp_trace(s, &mut trace, "confidence.0", vec![1, b], &self.confidences)?;
        fp_trace(s, &mut trace, "output.0.1", vec![1, b, v], &self.scores)?;
        fp_trace(s, &mut trace, "output.0.2", vec![1, b], &self.confidences)?;
        if let Some(t) = trace.as_deref_mut() {
            t.add(
                "output.0.0".into(),
                vec![1, b + 1],
                s.clone_dtoh(&self.tokens)?
                    .into_iter()
                    .map(|x| x as f32)
                    .collect(),
            )?;
        }
        self.cache_trace(&mut trace, "cache_after")?;
        Ok(())
    }

    fn mix_trace(
        &self,
        trace: &mut Option<&mut crate::trace::Trace>,
        stage: usize,
        role: &str,
    ) -> Result<()> {
        let (b, m) = (self.config.block_size, self.hc.binding.params.mult as usize);
        fp_trace(
            &self.stream,
            trace,
            &format!("stage{stage}.mix.{role}.0.0"),
            vec![1, b, m],
            &self.hc.mix_pre,
        )?;
        fp_trace(
            &self.stream,
            trace,
            &format!("stage{stage}.mix.{role}.0.1"),
            vec![1, b, m],
            &self.hc.mix_post,
        )?;
        fp_trace(
            &self.stream,
            trace,
            &format!("stage{stage}.mix.{role}.0.2"),
            vec![1, b, m, m],
            &self.hc.mix_comb,
        )
    }

    pub(crate) fn cache_trace(
        &self,
        trace: &mut Option<&mut crate::trace::Trace>,
        tag: &str,
    ) -> Result<()> {
        if let Some(t) = trace.as_deref_mut() {
            let g = &self.mixer.geometry;
            for (stage, ring) in self.rings.iter().enumerate() {
                let codes = self.stream.clone_dtoh(&ring.codes)?;
                let scales = self.stream.clone_dtoh(&ring.scales)?;
                ensure!(
                    scales.iter().all(|s| *s != 255),
                    "nonfinite canonical KV scale"
                );
                let values = codes
                    .iter()
                    .enumerate()
                    .map(|(i, code)| {
                        crate::fp8::decode_e4m3(*code) * 2f32.powi(i32::from(scales[i / 32]) - 127)
                    })
                    .collect();
                t.add(
                    format!("stage{stage}.{tag}.0"),
                    vec![1, g.window, g.head_dim],
                    values,
                )?;
            }
        }
        Ok(())
    }

    pub(crate) fn propose(
        &mut self,
        anchor: u32,
        start: usize,
        target: (&CudaSlice<bf16>, &CudaSlice<bf16>),
        compute: Compute<'_>,
        trace: Option<&mut crate::trace::Trace>,
        forced: Option<&[u32]>,
    ) -> Result<Vec<u32>> {
        ensure!(
            (anchor as usize) < self.config.vocab_size,
            "staged anchor outside vocabulary"
        );
        let mut ids = vec![self.config.mask_token_id; self.config.block_size];
        ids[0] = anchor;
        self.stream.memcpy_htod(&ids, &mut self.ids)?;
        self.stream
            .memcpy_htod(&[i32::try_from(start)?], &mut self.position)?;
        self.body(start, target, compute, trace, forced)?;
        self.proposals()
    }

    #[cfg(feature = "cuda")]
    pub(in crate::backend::cuda) fn propose_joint(
        &mut self,
        owner: &mut super::super::moe::Slots,
        anchor: u32,
        start: usize,
        target: (&CudaSlice<bf16>, &CudaSlice<bf16>),
        compute: Compute<'_>,
        (graph, depth): (bool, Option<usize>),
    ) -> Result<Vec<u32>> {
        #[cfg(test)]
        let depth = if SUPPLY_CENSUS.with(|records| records.borrow().is_some()) {
            None
        } else {
            depth
        };
        let selection = depth.map_or(MarkovRows::Full(None), MarkovRows::Prefix);
        let count = selection.count(self.config.block_size)?;
        ensure!(
            (anchor as usize) < self.config.vocab_size,
            "staged anchor outside vocabulary"
        );
        let mut ids = vec![self.config.mask_token_id; self.config.block_size];
        ids[0] = anchor;
        self.stream.memcpy_htod(&ids, &mut self.ids)?;
        self.stream
            .memcpy_htod(&[i32::try_from(start)?], &mut self.position)?;
        let mut slots = self
            .slots
            .take()
            .context("staged joint expert service missing")?;
        let result = (|| {
            if !slots.request_open {
                slots.begin_staging_request()?;
            }
            slots.begin_token()?;
            let executed = slots.with_shared_pool(owner, |tier| {
                #[cfg(feature = "cuda")]
                if graph {
                    ensure!(
                        self.graphs.len() == self.config.num_hidden_layers
                            && depth.is_none_or(|d| d == self.captured_depth),
                        "staged graph inventory missing"
                    );
                    for (stage, (prefix, suffix)) in self.graphs.iter().enumerate() {
                        prefix.launch()?;
                        self.ffn
                            .service_tier(&self.stream, self.config.block_size, stage, tier)?;
                        #[cfg(test)]
                        let suffix = if depth.is_none() && stage + 1 == self.graphs.len() {
                            self.diagnostic_suffix
                                .as_ref()
                                .context("missing full staged suffix")?
                        } else {
                            suffix
                        };
                        #[cfg(not(test))]
                        ensure!(
                            depth.is_some(),
                            "production joint graph requires a bound depth"
                        );
                        suffix.launch()?;
                        tier.record_all_readers(&self.stream)?;
                    }
                    return Ok(());
                }
                #[cfg(feature = "rocm")]
                ensure!(!graph, "staged segmented graphs require CUDA");
                self.body_tier(start, target, compute, None, selection, Some(tier))
            });
            let completed = slots.finish_token();
            executed?;
            completed
        })();
        self.slots = Some(slots);
        result?;
        let proposals = self.read_proposals(count)?;
        #[cfg(test)]
        if SUPPLY_CENSUS.with(|records| records.borrow().is_some()) {
            census_record(serde_json::json!({
                "kind": "draft_block", "position": start, "anchor": anchor,
                "tokens": self.stream.clone_dtoh(&self.tokens)?,
                "confidence": self.stream.clone_dtoh(&self.confidences)?,
            }));
        }
        Ok(proposals)
    }

    pub(crate) fn propose_device(
        &mut self,
        anchor: &CudaSlice<u32>,
        position: &CudaSlice<i32>,
        start: usize,
        target: (&CudaSlice<bf16>, &CudaSlice<bf16>),
        compute: Compute<'_>,
    ) -> Result<()> {
        self.stream
            .memcpy_dtod(&anchor.slice(..1), &mut self.ids.slice_mut(..1))?;
        self.stream.memcpy_dtod(position, &mut self.position)?;
        self.body(start, target, compute, None, None)
    }

    pub(crate) fn proposals(&mut self) -> Result<Vec<u32>> {
        self.read_proposals(self.config.block_size)
    }

    fn read_proposals(&mut self, rows: usize) -> Result<Vec<u32>> {
        if let Some(half) = &self.half_head {
            ensure!(
                self.stream.clone_dtoh(&half.fault)?[0] == 0,
                "staged head activation exceeds finite FP16 range"
            );
        }
        self.host_confidence.resize(rows, 0.0);
        self.stream
            .memcpy_dtoh(&self.confidences.slice(..rows), &mut self.host_confidence)?;
        if self.host_confidence.iter().any(|v| !v.is_finite()) {
            let fault = self.stream.clone_dtoh(&self.proposal_fault)?[0];
            ensure!(fault != 1, "staged device anchor outside vocabulary");
            if let Some(row) = fault.checked_sub(2) {
                anyhow::bail!("nonfinite staged proposal score at row {row}");
            }
            anyhow::bail!("staged confidence is nonfinite");
        }
        let values = self.stream.clone_dtoh(&self.tokens.slice(1..1 + rows))?;
        Ok(values)
    }

    pub(crate) fn confidences(&self) -> Vec<f32> {
        self.host_confidence.clone()
    }

    pub(crate) fn copy_proposals(
        &self,
        ids: &mut crate::backend::gpu::CudaViewMut<'_, u32>,
    ) -> Result<()> {
        self.stream.memcpy_dtod(&self.tokens.slice(1..), ids)?;
        Ok(())
    }

    pub(crate) fn reset_setup(&mut self) -> Result<()> {
        if let Some(slots) = &mut self.slots
            && slots.request_open
        {
            slots.end_request()?;
        }
        for ring in &mut self.rings {
            self.stream.memset_zeros(&mut ring.codes)?;
            self.stream.memset_zeros(&mut ring.scales)?;
        }
        self.stream.memcpy_htod(
            &vec![self.config.mask_token_id; self.config.block_size],
            &mut self.ids,
        )?;
        self.stream.memset_zeros(&mut self.position)?;
        Ok(())
    }

    pub(crate) fn grow(&mut self, rows: usize) -> Result<()> {
        ensure!(
            rows >= self.rows && rows <= self.capacity,
            "staged workspace growth bound"
        );
        if rows == self.rows {
            return Ok(());
        }
        let (h, width, capture) = (
            self.config.hidden_size,
            self.mixer.geometry.head_dim,
            self.config.capture_width(),
        );
        self.mixer.grow(&self.stream, rows)?;
        self.ffn.grow(&self.stream, rows, None)?;
        self.main = self.stream.alloc_zeros(rows * h)?;
        self.main_codes = self.stream.alloc_zeros(rows * capture)?;
        self.main_scales = self.stream.alloc_zeros(rows * capture / 32)?;
        self.kv = self.stream.alloc_zeros(rows * width)?;
        self.positions = self.stream.alloc_zeros(rows * 3)?;
        self.rows = rows;
        Ok(())
    }

    pub(crate) fn checkpoint_kv(&mut self, start: usize) -> Result<()> {
        let g = &self.mixer.geometry;
        ensure!(start < self.capacity, "staged checkpoint position");
        for (ring, saved) in self.rings.iter().zip(&mut self.checkpoint) {
            copy_ring_rows(
                &self.stream,
                ring,
                saved,
                (start, 0),
                4.min(self.capacity - start),
                g.head_dim,
            )?;
        }
        Ok(())
    }

    pub(crate) fn restore_kv(&mut self, start: usize, accepted: usize) -> Result<()> {
        let g = &self.mixer.geometry;
        ensure!(
            accepted <= 4 && start < self.capacity,
            "staged restore prefix"
        );
        for (ring, saved) in self.rings.iter_mut().zip(&self.checkpoint) {
            copy_ring_rows(
                &self.stream,
                saved,
                ring,
                (accepted, start + accepted),
                4.min(self.capacity - start).saturating_sub(accepted),
                g.head_dim,
            )?;
        }
        Ok(())
    }

    pub(crate) fn state_bits(&self, start: usize, rows: usize, output: &mut Vec<u8>) -> Result<()> {
        ensure!(
            rows > 0
                && start
                    .checked_add(rows)
                    .is_some_and(|end| end <= self.capacity),
            "staged state range"
        );
        let g = &self.mixer.geometry;
        for ring in &self.rings {
            for row in start..start + rows {
                let slot = row % g.window;
                output.extend(
                    self.stream.clone_dtoh(
                        &ring.codes.slice(slot * g.head_dim..(slot + 1) * g.head_dim),
                    )?,
                );
                let d = g.head_dim / 32;
                output.extend(
                    self.stream
                        .clone_dtoh(&ring.scales.slice(slot * d..(slot + 1) * d))?,
                );
            }
        }
        Ok(())
    }
}

impl DeepseekMixer {
    fn seed(
        &self,
        s: &Arc<CudaStream>,
        compute: &Compute<'_>,
        (layer, ring): (usize, &LatentRing),
        quantized: (Tensor<u8, 2>, Tensor<u8, 2>),
        qkv: &mut CudaSlice<bf16>,
        seq: SeqRef,
    ) -> Result<()> {
        let g = &self.geometry;
        let rows = quantized.0.shape[0] as usize;
        ensure!(
            rows > 0 && rows <= self.rows && rows <= g.window && qkv.len() >= rows * g.head_dim,
            "canonical KV seed extent"
        );
        ensure!(
            ring.codes.len() == g.window * g.head_dim
                && ring.scales.len() == g.window * g.head_dim / 32,
            "canonical KV ring extent"
        );
        let w = self
            .weights
            .get(layer)
            .and_then(Option::as_ref)
            .context("canonical KV weights missing")?;
        self.project::<true>(
            s,
            compute.blas,
            &w.wkv,
            quantized,
            TensorMut(view(
                qkv,
                s,
                0,
                [rows as u32, g.head_dim as u32],
                [g.head_dim as u64, 1],
            )?),
        )?;
        let kv = view(
            qkv,
            s,
            0,
            [rows as u32, 1, g.head_dim as u32],
            [g.head_dim as u64, g.head_dim as u64, 1],
        )?;
        self.common.norm.rms_with(
            s,
            RowDomain {
                meta: seq,
                row_base: 0,
                row_capacity: rows as u32,
            },
            kv,
            weight_view::<bf16, 1>(&w.kv_norm, s, [g.head_dim as u32], "canonical KV norm")?,
            &mut TensorMut(kv),
            RmsOptions {
                mode: RmsMode::Unrounded,
                eps: self.eps,
            },
        )?;
        let mut fwd = TensorMut(view(
            &self.rotary_fwd,
            s,
            0,
            [rows as u32, g.rotary as u32],
            [g.rotary as u64, 1],
        )?);
        let mut inv = TensorMut(view(
            &self.rotary_inv,
            s,
            0,
            [rows as u32, g.rotary as u32],
            [g.rotary as u64, 1],
        )?);
        compute.ops.rope_pair_rows(
            s,
            view(&self.inv_freq[layer], s, 0, [(g.rotary / 2) as u32], [1])?,
            Position::Sequence { meta: seq, row: 0 },
            rows,
            &mut fwd,
            &mut inv,
        )?;
        compute.ops.rope_pair_tail(s, &mut TensorMut(kv), fwd.0)?;
        self.ops.ring_write(
            s,
            view(
                qkv,
                s,
                0,
                [rows as u32, g.head_dim as u32],
                [g.head_dim as u64, 1],
            )?,
            Position::Sequence { meta: seq, row: 0 },
            &mut TensorMut(view(
                &ring.codes,
                s,
                0,
                [g.window as u32, g.head_dim as u32],
                [g.head_dim as u64, 1],
            )?),
            &mut TensorMut(view(
                &ring.scales,
                s,
                0,
                [g.window as u32, (g.head_dim / 32) as u32],
                [(g.head_dim / 32) as u64, 1],
            )?),
        )?;
        Ok(())
    }
}

#[cfg(all(test, feature = "cuda"))]
#[path = "engine_deepseek_draft_tests.rs"]
mod tests;
