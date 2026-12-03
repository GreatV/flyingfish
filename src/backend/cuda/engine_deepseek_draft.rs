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
mod tests {
    use super::*;
    use crate::backend::cuda::moe::testing::capture;
    use crate::mtp::{batched::BatchedBackend, transaction::Backend};
    use crate::trace::Trace;

    #[test]
    #[ignore = "requires an admitted CUDA device"]
    fn staged_prediction_rejects_nonfinite_rows() -> Result<()> {
        let device = Device::new(0)?;
        let s = &device.stream;
        let kernel = crate::backend::cuda::cubin::module(&device.ctx, "topk")?
            .load_function("finite_top_two_f32")?;
        let vocab = 129280usize;
        let mut scores = vec![0.0; vocab];
        let mut logits = s.alloc_zeros::<f32>(vocab)?;
        let mut record = s.alloc_zeros::<u32>(3)?;
        device.finish_upload()?;
        s.begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )?;
        let launched = staged_prediction(s, &kernel, &logits, &mut record);
        let captured = s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
        launched?;
        let graph = captured?.context("empty staged prediction graph")?;
        graph.upload()?;
        for replay in [false, true] {
            for fault in [
                None,
                Some(f32::NAN),
                Some(f32::INFINITY),
                Some(f32::NEG_INFINITY),
                Some(f32::NAN),
                None,
            ] {
                scores.fill(0.0);
                scores[7] = 2.0;
                scores[257] = 2.0;
                if let Some(v) = fault {
                    scores[vocab - 1] = v;
                }
                s.memcpy_htod(&scores, &mut logits)?;
                if replay {
                    graph.launch()?;
                } else {
                    staged_prediction(s, &kernel, &logits, &mut record)?;
                }
                let id = s.clone_dtoh(&record.slice(..1))?[0];
                if fault.is_some() {
                    ensure!(
                        id == (0x8000_0000 | (vocab - 1) as u32)
                            && validate_staged_predictions(&[7, id], vocab).is_err(),
                        "staged nonfinite control accepted"
                    );
                } else {
                    validate_staged_predictions(&[id], vocab)?;
                    ensure!(id == 7, "staged tie or recovery mismatch");
                }
            }
        }
        scores.fill(f32::NAN);
        s.memcpy_htod(&scores, &mut logits)?;
        graph.launch()?;
        let id = s.clone_dtoh(&record.slice(..1))?[0];
        ensure!(
            id == 0x8000_0000 && validate_staged_predictions(&[id], vocab).is_err(),
            "all-NaN staged row accepted"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires an admitted CUDA device"]
    fn staged_direct_logit_rows_preserve_selected_prefix() -> Result<()> {
        let device = Device::new(0)?;
        let s = &device.stream;
        let vocab = 129280;
        let mut bank = StagedLogits::new(s, vocab)?;
        let mut canonical = s.alloc_zeros(vocab)?;
        let kernel = crate::backend::cuda::cubin::module(&device.ctx, "topk")?
            .load_function("finite_top_two_f32")?;
        let mut record = s.alloc_zeros(3)?;
        device.finish_upload()?;
        for rows in 1..=4 {
            let mut gold = Vec::new();
            let mut source = Vec::new();
            for row in 0..rows {
                let mut values: Vec<_> = (0..vocab)
                    .map(|i| ((i * 13 + 29 * row) % 1009) as f32)
                    .collect();
                values[31 + row * 103] = 9000.0;
                source.push(s.clone_htod(&values)?);
                gold.push(values);
            }
            s.synchronize()?;
            s.begin_capture(
                cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )?;
            for (row, input) in source.iter().enumerate() {
                let output = bank.output(&mut canonical, row, rows);
                s.memcpy_dtod(input, output)?;
                staged_prediction(s, &kernel, output, &mut record)?;
            }
            let graph = s
                .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
                .context("empty direct logit graph")?;
            for kept in 1..=rows {
                graph.launch()?;
                ensure!(
                    s.clone_dtoh(&record.slice(..1))?[0] == (31 + (rows - 1) * 103) as u32,
                    "last prediction mismatch"
                );
                ensure!(
                    bank.read(s, &canonical, rows)? == gold.concat(),
                    "verification bank mismatch"
                );
                bank.select(s, &mut canonical, kept, rows)?;
                ensure!(
                    s.clone_dtoh(&canonical)? == gold[kept - 1],
                    "selected canonical row mismatch"
                );
            }
            let mut saved = s.alloc_zeros(vocab)?;
            s.memcpy_dtod(&canonical, &mut saved)?;
            let origin = s.clone_dtoh(&canonical)?;
            s.memcpy_htod(&[f32::NAN], &mut source[rows - 1].slice_mut(vocab - 1..))?;
            graph.launch()?;
            let rejected = s.clone_dtoh(&record.slice(..1))?;
            ensure!(
                validate_staged_predictions(&rejected, vocab).is_err(),
                "invalid verified row accepted"
            );
            s.memcpy_dtod(&saved, &mut canonical)?;
            ensure!(
                s.clone_dtoh(&canonical)? == origin,
                "canonical rollback differs"
            );
            s.memcpy_htod(
                &gold[rows - 1][vocab - 1..],
                &mut source[rows - 1].slice_mut(vocab - 1..),
            )?;
            graph.launch()?;
            let accepted = s.clone_dtoh(&record.slice(..1))?;
            validate_staged_predictions(&accepted, vocab)?;
            ensure!(
                s.clone_dtoh(&canonical)? == gold[rows - 1],
                "clean graph replay after rollback differs"
            );
        }
        Ok(())
    }

    fn canonical(engine: &Engine) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        super::super::tests::composition_state(engine, engine.position, 1, &mut bytes)?;
        let s = &engine.device.stream;
        let state = engine
            .state
            .compressed
            .as_ref()
            .context("compressed state missing")?;
        for value in s.clone_dtoh(&state.generation)? {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for kv in &state.kv {
            for values in [&kv.codes, &kv.scales, &kv.index_codes, &kv.index_scales] {
                bytes.extend(s.clone_dtoh(values)?);
            }
        }
        for index in &state.index {
            for value in s.clone_dtoh(&index.positions)? {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        for value in s.clone_dtoh(&state.candidates)? {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let hc = engine.hc.as_ref().context("mHC missing")?;
        super::super::super::super::copy::bits(s, &hc.stream, &mut bytes)?;
        for values in [&hc.carry, &hc.attn_pre].into_iter().flatten().chain([
            &hc.mix_pre,
            &hc.mix_post,
            &hc.mix_comb,
        ]) {
            for value in s.clone_dtoh(values)? {
                bytes.extend_from_slice(&value.to_bits().to_le_bytes());
            }
        }
        engine
            .spec
            .as_ref()
            .context("staged attachment missing")?
            .draft
            .state_bits(0, 128, &mut bytes)?;
        Ok(bytes)
    }

    fn byte_defects(label: &str, actual: &[u8], expected: &[u8]) -> Result<usize> {
        ensure!(actual.len() == expected.len(), "{label} comparison extent");
        let differences = actual
            .iter()
            .zip(expected)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .collect::<Vec<_>>();
        println!(
            "DSPARK_STATE_COMPARE boundary={label} bytes={} byte_defects={} first={:?}",
            actual.len(),
            differences.len(),
            differences.first()
        );
        Ok(differences.len())
    }

    fn sequential_row(engine: &mut Engine, input: u32) -> Result<Vec<f32>> {
        let start = engine.position;
        engine.staged_verify(&[input], false)?;
        engine.inject_capture(1, start, None)?;
        engine.committed_prefix_ids.push(input);
        let s = &engine.device.stream;
        s.memcpy_htod(&[engine.position as i32], &mut engine.work.position)?;
        s.memcpy_htod(&[(engine.position + 1) as i32], &mut engine.work.length)?;
        engine
            .state
            .set_sequence(s, engine.position as u32, 1, engine.workspace_rows as u32)?;
        engine.decode_logits()
    }

    fn shared_weights(
        path: &Path,
        device: &Device,
        spec: &ModelSpec,
    ) -> Result<(CudaSlice<bf16>, CudaSlice<bf16>)> {
        let mapped = crate::checkpoint::MappedCheckpoint::open(path)?;
        let mut manifest = mapped.manifest(spec, crate::checkpoint::LoadPolicy::TextOnly)?;
        for (name, entry) in &mut manifest.entries {
            entry.load = name == "embed.weight" || name == "head.weight";
        }
        Ok(super::super::super::super::weights::checkpoint_mapped(
            &mapped,
            device,
            Some(&manifest),
            false,
            |l| {
                Ok((
                    l.load(&[("embed.weight".into(), vec![129280, 5120])])?,
                    l.load(&[("head.weight".into(), vec![129280, 5120])])?,
                ))
            },
        )?
        .0)
    }

    fn rejected_payload(engine: &Engine) -> Result<[Vec<u8>; 3]> {
        let s = &engine.device.stream;
        let mut payload: [Vec<u8>; 3] = std::array::from_fn(|_| Vec::new());
        for kv in &engine
            .state
            .compressed
            .as_ref()
            .context("compressed state missing")?
            .kv
        {
            if kv.ratio == 2 {
                for values in [&kv.codes, &kv.scales, &kv.index_codes, &kv.index_scales] {
                    payload[0].extend(s.clone_dtoh(values)?);
                }
                for values in [&kv.tail_values, &kv.tail_scores] {
                    for value in s.clone_dtoh(values)? {
                        payload[0].extend(value.to_bits().to_le_bytes());
                    }
                }
            }
        }
        engine
            .deepseek_engram
            .as_ref()
            .context("Engram missing")?
            .service
            .write_history(&mut payload[1])?;
        let hc = engine.hc.as_ref().context("mHC missing")?;
        super::super::super::super::copy::bits(s, &hc.stream, &mut payload[2])?;
        Ok(payload)
    }

    #[test]
    #[ignore = "GPU lease; FF_DS41_MODEL, D1_CENSUS_DOMAIN2, FLYINGFISH_RUNTIME_DIR"]
    fn staged_target_prefix_gpu() -> Result<()> {
        ensure!(
            std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let path = PathBuf::from(std::env::var("FF_DS41_MODEL")?);
        let tokens: Vec<u32> =
            serde_json::from_slice(&std::fs::read(std::env::var("D1_CENSUS_DOMAIN2")?)?)?;
        ensure!(tokens.len() == 600, "frozen target gate token extent");
        let options = crate::spec::Options {
            device: 0,
            capacity: 640,
            chunk: None,
            count: 64,
            ignore_eos: true,
            backend: Settings {
                tree_builder: crate::backend::TreeBuilder::Waves,
                spec_budget: SpecBudget::Chain,
                spec_graph: true,
                draft_model: None,
                prefix_cache: false,
                kv_format: crate::kv::KvFormat::Bf16,
                device_budget_gib: None,
                runtime_dir: Some(PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?)),
            },
        };
        let mut engine = Engine::load_mtp(&path, &options, 3, true)?;
        let mut defects = 0usize;
        let mut control = 0usize;
        let s = engine.device.stream.clone();
        for position in [127, 537] {
            engine.staged_prefill(&tokens[..position])?;
            engine.set_token(tokens[position])?;
            let inputs = &tokens[position..position + 4];
            if position == 127 {
                <Engine as Backend>::save(&mut engine, 2)?;
                let word = engine.weights.head.len() - 1;
                let original = s.clone_dtoh(&engine.weights.head.slice(word..))?;
                let pending = engine.pending_token;
                for graph in [false, true] {
                    s.memcpy_htod(&[bf16::NAN], &mut engine.weights.head.slice_mut(word..))?;
                    let result = engine.staged_verify(&inputs[..2], graph);
                    s.memcpy_htod(&original, &mut engine.weights.head.slice_mut(word..))?;
                    ensure!(
                        result.is_err_and(|e| e.to_string().contains("nonfinite staged logit"))
                            && engine.position == position
                            && engine.pending_token == pending,
                        "invalid staged logits changed the published cursor/token"
                    );
                    <Engine as Backend>::restore(&mut engine, false)?;
                    engine.staged_verify(&inputs[..2], graph)?;
                    <Engine as Backend>::restore(&mut engine, false)?;
                }
            }
            for rows in 2..=4 {
                <Engine as Backend>::save(&mut engine, rows)?;
                let mut states = Vec::new();
                let mut logits = Vec::new();
                let mut taps = Vec::new();
                for &input in &inputs[..rows] {
                    logits.extend(sequential_row(&mut engine, input)?);
                    taps.extend(
                        s.clone_dtoh(
                            &engine
                                .hidden_capture
                                .as_ref()
                                .context("taps missing")?
                                .values
                                .slice(..15360),
                        )?
                        .into_iter()
                        .flat_map(|value| value.to_bits().to_le_bytes()),
                    );
                    states.push(canonical(&engine)?);
                }
                <Engine as Backend>::restore(&mut engine, false)?;
                engine.staged_verify(&inputs[..rows], false)?;
                let eager = super::super::tests::composition_native_state(&engine)?;
                let spec = engine.spec.as_ref().context("staged attachment missing")?;
                let target = spec.staged.as_ref().context("target state missing")?;
                let actual = target.logits.read(
                    &s,
                    engine
                        .logits_f32
                        .as_ref()
                        .context("canonical logits missing")?,
                    rows,
                )?;
                let actual: Vec<_> = actual
                    .iter()
                    .flat_map(|v| v.to_bits().to_le_bytes())
                    .collect();
                let expected: Vec<_> = logits
                    .iter()
                    .flat_map(|v| v.to_bits().to_le_bytes())
                    .collect();
                defects += byte_defects(
                    &format!("p{position}.rows{rows}.logits"),
                    &actual,
                    &expected,
                )?;
                let actual_taps: Vec<_> = s
                    .clone_dtoh(
                        &engine
                            .hidden_capture
                            .as_ref()
                            .context("taps missing")?
                            .values
                            .slice(..rows * 15360),
                    )?
                    .into_iter()
                    .flat_map(|v| v.to_bits().to_le_bytes())
                    .collect();
                defects += byte_defects(
                    &format!("p{position}.rows{rows}.input_taps"),
                    &actual_taps,
                    &taps,
                )?;
                <Engine as Backend>::restore(&mut engine, false)?;
                for kept in 1..=rows {
                    engine.staged_verify(&inputs[..rows], true)?;
                    defects += byte_defects(
                        &format!("p{position}.rows{rows}.eager_graph"),
                        &super::super::tests::composition_native_state(&engine)?,
                        &eager,
                    )?;
                    let wrong = if position == 127 && rows == 4 && kept == 2 {
                        Some(rejected_payload(&engine)?)
                    } else {
                        None
                    };
                    engine.staged_select(kept)?;
                    <Engine as BatchedBackend>::repair_mtp(&mut engine, &inputs[..kept])?;
                    let actual = canonical(&engine)?;
                    defects += byte_defects(
                        &format!("p{position}.rows{rows}.kept{kept}"),
                        &actual,
                        &states[kept - 1],
                    )?;
                    if let Some(wrong) = wrong {
                        let actual = rejected_payload(&engine)?;
                        for ((wrong, actual), component) in
                            wrong
                                .iter()
                                .zip(&actual)
                                .zip(["ratio2", "Engram_history", "mHC"])
                        {
                            let differences =
                                byte_defects(&format!("wrong_prefix_{component}"), wrong, actual)?;
                            ensure!(
                                differences > 0,
                                "wrong-prefix {component} control is not discriminating"
                            );
                            control += differences;
                        }
                    }
                    if kept < rows {
                        let next = sequential_row(&mut engine, inputs[kept])?;
                        let next: Vec<_> = next
                            .iter()
                            .flat_map(|v| v.to_bits().to_le_bytes())
                            .collect();
                        defects += byte_defects(
                            &format!("p{position}.rows{rows}.kept{kept}.continuation_logits"),
                            &next,
                            &expected[kept * 129280 * 4..(kept + 1) * 129280 * 4],
                        )?;
                        defects += byte_defects(
                            &format!("p{position}.rows{rows}.kept{kept}.continuation_state"),
                            &canonical(&engine)?,
                            &states[kept],
                        )?;
                    }
                    <Engine as Backend>::restore(&mut engine, false)?;
                }
            }
        }
        let anchor = engine.token()?;
        let position = engine.position;
        let target = engine.spec.as_mut().context("staged attachment missing")?;
        let config = target.draft.config.clone();
        let mut cache = Vec::new();
        target.draft.state_bits(0, 128, &mut cache)?;
        let full = target.draft.propose_joint(
            engine.moe_slots.as_mut().context("target pool missing")?,
            anchor,
            engine.position,
            (engine.weights.embedding(), &engine.weights.head),
            Compute {
                ops: &engine.ops,
                blas: &mut engine.blas,
            },
            (false, None),
        )?;
        let eager = target.draft.staged_bits()?;
        target.draft.propose_joint(
            engine.moe_slots.as_mut().context("target pool missing")?,
            anchor,
            engine.position,
            (engine.weights.embedding(), &engine.weights.head),
            Compute {
                ops: &engine.ops,
                blas: &mut engine.blas,
            },
            (true, None),
        )?;
        defects += byte_defects(
            "streamed_staged_eager_graph",
            &target.draft.staged_bits()?,
            &eager,
        )?;
        for graph in [false, true] {
            let prefix = target.draft.propose_joint(
                engine.moe_slots.as_mut().context("target pool missing")?,
                anchor,
                engine.position,
                (engine.weights.embedding(), &engine.weights.head),
                Compute {
                    ops: &engine.ops,
                    blas: &mut engine.blas,
                },
                (graph, Some(3)),
            )?;
            ensure!(
                prefix == full[..3],
                "bounded staged head changed the full proposal prefix"
            );
        }
        drop(engine);
        s.synchronize()?;
        let spec = ModelSpec::read(&path)?;
        let device = Device::new(0)?;
        let ops = Ops::new(&device.ctx)?;
        let closure = Rc::new(super::super::super::super::closure::Closure::new(
            false,
            "native DSpark residency identity".into(),
        ));
        let mut blas = Blas::new(
            &device,
            &ops,
            &PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?),
            closure.clone(),
        )?;
        let mut resident = StagedDraft::resident(&path, &device, config, 640, 8, &mut blas)?;
        let (embedding, head) = shared_weights(&path, &device, &spec)?;
        ensure!(
            cache.len() == 3 * 128 * 528,
            "staged canonical cache extent"
        );
        for (ring, bytes) in resident
            .rings
            .iter_mut()
            .zip(cache.as_chunks::<{ 128 * 528 }>().0)
        {
            let mut codes = Vec::with_capacity(128 * 512);
            let mut scales = Vec::with_capacity(128 * 16);
            for row in bytes.as_chunks::<528>().0 {
                codes.extend_from_slice(&row[..512]);
                scales.extend_from_slice(&row[512..]);
            }
            device.stream.memcpy_htod(&codes, &mut ring.codes)?;
            device.stream.memcpy_htod(&scales, &mut ring.scales)?;
        }
        device.finish_upload()?;
        closure.freeze_fixed()?;
        resident.propose(
            anchor,
            position,
            (&embedding, &head),
            Compute {
                ops: &ops,
                blas: &mut blas,
            },
            None,
            None,
        )?;
        let resident_defects =
            byte_defects("staged_resident_streamed", &resident.test_bits()?, &eager)?;
        defects += resident_defects;
        println!(
            "DSPARK_TARGET_PREFIX positions=127,537 widths=3 prefixes=18 numerical_byte_defects={defects} wrong_prefix_control_bytes={control} streamed_staged_graph=true resident_streamed_byte_defects={resident_defects}"
        );
        ensure!(control > 0, "wrong-prefix control is not discriminating");
        if defects != 0 {
            println!("DEFECT DSPARK_TARGET_PREFIX byte_defects={defects}");
        }
        ensure!(defects == 0, "staged target prefix numerical DEFECT");
        println!(
            "PASS DSPARK_TARGET_PREFIX positions=127,537 widths=3 prefixes=18 eager_graph_bits=0 state_bits=0 wrong_prefix_detected=true"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU window"]
    fn staged_ring_copy_spans_gpu() -> Result<()> {
        ensure!(std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"));
        let d = Device::new(0)?;
        let s = &d.stream;
        let width = 512;
        let window = 128;
        let make = |rows| -> Result<LatentRing> {
            Ok(LatentRing {
                codes: s.alloc_zeros(rows * width)?,
                scales: s.alloc_zeros(rows * width / 32)?,
            })
        };
        let codes: Vec<_> = (0..window * width)
            .map(|i| ((i * 43 + 7) % 251) as u8)
            .collect();
        let scales: Vec<_> = (0..window * width / 32)
            .map(|i| ((i * 7 + 1) % 127) as u8)
            .collect();
        let mut ring = make(window)?;
        let mut saved = make(4)?;
        let fill = 0xfdu8;
        for (start, count) in [(0, 4), (124, 4), (125, 4), (127, 4), (128, 3), (129, 1)] {
            s.memcpy_htod(&codes, &mut ring.codes)?;
            s.memcpy_htod(&scales, &mut ring.scales)?;
            s.memcpy_htod(&vec![fill; 4 * width], &mut saved.codes)?;
            s.memcpy_htod(&vec![fill; 4 * width / 32], &mut saved.scales)?;
            copy_ring_rows(s, &ring, &mut saved, (start, 0), count, width)?;
            for (original, actual, stride) in [
                (&codes, s.clone_dtoh(&saved.codes)?, width),
                (&scales, s.clone_dtoh(&saved.scales)?, width / 32),
            ] {
                for r in 0..4 {
                    let slot = (start + r) % window;
                    let row = &actual[r * stride..(r + 1) * stride];
                    if r < count {
                        ensure!(row == &original[slot * stride..(slot + 1) * stride]);
                    } else {
                        ensure!(row.iter().all(|&b| b == fill));
                    }
                }
            }
            for accepted in 0..=count {
                s.memcpy_htod(&vec![fill; codes.len()], &mut ring.codes)?;
                s.memcpy_htod(&vec![fill; scales.len()], &mut ring.scales)?;
                copy_ring_rows(
                    s,
                    &saved,
                    &mut ring,
                    (accepted, start + accepted),
                    count - accepted,
                    width,
                )?;
                for (original, actual, stride) in [
                    (&codes, s.clone_dtoh(&ring.codes)?, width),
                    (&scales, s.clone_dtoh(&ring.scales)?, width / 32),
                ] {
                    for (slot, row) in actual.chunks_exact(stride).enumerate() {
                        if (accepted..count).any(|r| (start + r) % window == slot) {
                            ensure!(row == &original[slot * stride..(slot + 1) * stride]);
                        } else {
                            ensure!(row.iter().all(|&b| b == fill));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "GPU lease; FF_DS41_MODEL, D1_CENSUS_DOMAIN2, FLYINGFISH_RUNTIME_DIR"]
    fn staged_capacity_boundary_gpu() -> Result<()> {
        ensure!(
            std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let path = PathBuf::from(std::env::var("FF_DS41_MODEL")?);
        let tokens: Vec<u32> =
            serde_json::from_slice(&std::fs::read(std::env::var("D1_CENSUS_DOMAIN2")?)?)?;
        let capacity = 132;
        let prompt = tokens
            .get(..capacity - 4)
            .context("boundary prompt missing")?;
        crate::mtp::check_request(prompt.len(), 3, capacity)?;
        for graph in [false, true] {
            let options = crate::spec::Options {
                device: 0,
                capacity,
                chunk: None,
                count: 3,
                ignore_eos: true,
                backend: Settings {
                    tree_builder: crate::backend::TreeBuilder::Waves,
                    spec_budget: SpecBudget::Chain,
                    spec_graph: graph,
                    draft_model: None,
                    prefix_cache: false,
                    kv_format: crate::kv::KvFormat::Bf16,
                    device_budget_gib: None,
                    runtime_dir: Some(PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?)),
                },
            };
            let mut engine = Engine::load_mtp(&path, &options, 3, graph)?;
            ensure!(engine.capacity == capacity, "target capacity changed");
            engine.reset()?;
            let mut plain = vec![engine.prefill(prompt, None)?];
            let mut margin = f64::INFINITY;
            for row in 0..3 {
                if row != 0 {
                    plain.push(engine.decode(false, None)?);
                }
                let (id, gap) =
                    crate::verify::top_two("staged.capacity.plain", &engine.decode_logits()?)?;
                ensure!(Some(&id) == plain.last(), "plain prediction differs");
                margin = margin.min(gap);
            }
            let output = engine.generate_mtp_prepared(
                prompt,
                3,
                true,
                crate::mtp::VerifyPolicy::Batched,
                graph,
                &mut |_, _| true,
            )?;
            ensure!(output.ids == plain, "boundary speculative tokens differ");
            ensure!(
                engine.position == prompt.len() + 2,
                "boundary target position"
            );
            ensure!(margin > 0.0, "boundary prediction has no margin");
            println!(
                "PASS DSPARK_CAPACITY_BOUNDARY graph={graph} capacity={capacity} prompt={} count=3 depth=3 ids={plain:?} plain_min_margin={margin:e}",
                prompt.len()
            );
        }
        Ok(())
    }

    fn census_begin() -> Result<()> {
        SUPPLY_CENSUS.with(|records| -> Result<()> {
            ensure!(records.borrow().is_none(), "supply census already active");
            *records.borrow_mut() = Some(Vec::new());
            Ok(())
        })?;
        crate::experts::disk::READ_CENSUS.with(|records| -> Result<()> {
            ensure!(records.borrow().is_none(), "file census already active");
            *records.borrow_mut() = Some(Vec::new());
            Ok(())
        })
    }

    fn census_take() -> Result<serde_json::Value> {
        let supply = SUPPLY_CENSUS
            .with(|records| records.borrow_mut().take())
            .context("supply census inactive")?;
        let reads = crate::experts::disk::READ_CENSUS
            .with(|records| records.borrow_mut().take())
            .context("file census inactive")?;
        Ok(serde_json::json!({
            "supply": supply, "file_reads": reads, "file_scope": "calling_thread_and_joined_native_disk_workers",
        }))
    }

    fn census_margin(logits: &[f32]) -> Result<serde_json::Value> {
        ensure!(logits.len() == 129280, "census full vocabulary extent");
        ensure!(
            logits.iter().all(|v| v.is_finite()),
            "census nonfinite logits"
        );
        let mut order: Vec<_> = (0..logits.len()).collect();
        order.select_nth_unstable_by(1, |&a, &b| {
            logits[b].partial_cmp(&logits[a]).unwrap().then(a.cmp(&b))
        });
        let (first, second) = (order[0], order[1]);
        Ok(serde_json::json!({
            "first_id": first, "second_id": second, "first": logits[first],
            "second": logits[second], "margin": logits[first] - logits[second],
        }))
    }

    #[test]
    #[ignore = "requires a GPU window"]
    fn staged_seed_rows_gpu() -> Result<()> {
        ensure!(std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"));
        let d = Device::new(0)?;
        d.finish_upload()?;
        let s = &d.stream;
        let ops = LatentWindowAttention::new(&d.ctx)?;
        let (w, h) = (128usize, 512usize);
        for rows in [1usize, 4, 64] {
            let mut x = s.alloc_zeros::<bf16>(rows * h)?;
            let hidden = 5120usize;
            let mut normalized = s.alloc_zeros::<bf16>(rows * hidden)?;
            let quant_buffers = || -> Result<LatentRing> {
                Ok(LatentRing {
                    codes: s.alloc_zeros(rows * hidden)?,
                    scales: s.alloc_zeros(rows * hidden / 32)?,
                })
            };
            let shared = quant_buffers()?;
            let separate = [quant_buffers()?, quant_buffers()?, quant_buffers()?];
            let quantize = |dst: &LatentRing| {
                ops.act_quant(
                    s,
                    view(
                        &normalized,
                        s,
                        0,
                        [rows as u32, hidden as u32],
                        [hidden as u64, 1],
                    )?,
                    &mut TensorMut(view(
                        &dst.codes,
                        s,
                        0,
                        [rows as u32, hidden as u32],
                        [hidden as u64, 1],
                    )?),
                    &mut TensorMut(view(
                        &dst.scales,
                        s,
                        0,
                        [rows as u32, (hidden / 32) as u32],
                        [(hidden / 32) as u64, 1],
                    )?),
                )
            };
            let mut meta = s.alloc_zeros::<i32>(8)?;
            let sequence = SeqRef {
                ptr: meta.device_ptr(s).0,
            };
            let make = || -> Result<LatentRing> {
                Ok(LatentRing {
                    codes: s.alloc_zeros(w * h)?,
                    scales: s.alloc_zeros(w * h / 32)?,
                })
            };
            let a = [make()?, make()?, make()?];
            let b = [make()?, make()?, make()?];
            let write = |dst: &LatentRing, offset, n, pos| {
                ops.ring_write(
                    s,
                    view(&x, s, offset * h, [n as u32, h as u32], [h as u64, 1])?,
                    pos,
                    &mut TensorMut(view(&dst.codes, s, 0, [w as u32, h as u32], [h as u64, 1])?),
                    &mut TensorMut(view(
                        &dst.scales,
                        s,
                        0,
                        [w as u32, (h / 32) as u32],
                        [(h / 32) as u64, 1],
                    )?),
                )
            };
            let graph = capture(s, || {
                quantize(&shared)?;
                for stage in &separate {
                    quantize(stage)?;
                }
                for (one, many) in a.iter().zip(&b) {
                    for r in 0..rows {
                        write(
                            one,
                            r,
                            1,
                            Position::Sequence {
                                meta: sequence,
                                row: r as u32,
                            },
                        )?;
                    }
                    write(
                        many,
                        0,
                        rows,
                        Position::Sequence {
                            meta: sequence,
                            row: 0,
                        },
                    )?;
                }
                Ok(())
            })?;
            for start in [127usize, 128, 129] {
                let values: Vec<_> = (0..rows * h)
                    .map(|i| bf16::from_f32(((i * 17 + start) % 251) as f32 - 125.0))
                    .collect();
                s.memcpy_htod(&values, &mut x)?;
                let input: Vec<_> = (0..rows * hidden)
                    .map(|i| {
                        bf16::from_f32(
                            (((i * 31 + start) % 257) as f32 - 128.0)
                                * 2.0f32.powi(((i / 32 + start) % 8) as i32),
                        )
                    })
                    .collect();
                s.memcpy_htod(&input, &mut normalized)?;
                s.memcpy_htod(
                    &[
                        start as i32,
                        rows as i32,
                        (start + rows) as i32,
                        640,
                        1,
                        0,
                        0,
                        0,
                    ],
                    &mut meta,
                )?;
                graph.launch()?;
                let shared_codes = s.clone_dtoh(&shared.codes)?;
                let shared_scales = s.clone_dtoh(&shared.scales)?;
                ensure!(
                    shared_codes.iter().any(|&value| value != 0)
                        && shared_scales.windows(2).any(|pair| pair[0] != pair[1])
                );
                for original in &separate {
                    ensure!(
                        s.clone_dtoh(&original.codes)? == shared_codes
                            && s.clone_dtoh(&original.scales)? == shared_scales
                    );
                }
                for (one, many) in a.iter().zip(&b) {
                    let codes = s.clone_dtoh(&many.codes)?;
                    ensure!(
                        codes == s.clone_dtoh(&one.codes)?
                            && s.clone_dtoh(&many.scales)? == s.clone_dtoh(&one.scales)?
                    );
                    let slot = start % w;
                    let other = (slot + 1) % w;
                    ensure!(codes[slot * h..(slot + 1) * h] != codes[other * h..(other + 1) * h]);
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "GPU lease; FF_DS41_MODEL, FF_DS41_CASE, FF_DS41_OUTPUT, FLYINGFISH_RUNTIME_DIR"]
    fn staged_acceptance_census_gpu() -> Result<()> {
        use std::io::Write;
        ensure!(
            std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let case: serde_json::Value =
            serde_json::from_slice(&std::fs::read(std::env::var("FF_DS41_CASE")?)?)?;
        let depth = case["depth"].as_u64().context("census depth missing")? as usize;
        let mode = case["mode"].as_str().context("census mode missing")?;
        ensure!((1..=3).contains(&depth), "census depth outside1..3");
        ensure!(matches!(mode, "candidate" | "ordinary"), "census mode");
        ensure!(
            case["prefix"] == 536
                && case["count"] == 64
                && case["capacity"] == 640
                && case["graph"] == true,
            "frozen census shape differs"
        );
        let tokens: Vec<u32> = serde_json::from_slice(&std::fs::read(
            case["tokens"]
                .as_str()
                .context("census token path missing")?,
        )?)?;
        ensure!(tokens.len() == 600, "census frozen600ID extent");
        let output = PathBuf::from(std::env::var("FF_DS41_OUTPUT")?);
        std::fs::create_dir(&output)?;
        let mut journal = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(output.join("rounds.jsonl"))?;
        let settings = Settings {
            tree_builder: crate::backend::TreeBuilder::Waves,
            spec_budget: SpecBudget::Chain,
            spec_graph: true,
            draft_model: None,
            prefix_cache: false,
            kv_format: crate::kv::KvFormat::Bf16,
            device_budget_gib: None,
            runtime_dir: Some(PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?)),
        };
        let options = crate::spec::Options {
            device: 0,
            capacity: 640,
            chunk: None,
            count: 64,
            ignore_eos: false,
            backend: settings.clone(),
        };
        let path = PathBuf::from(std::env::var("FF_DS41_MODEL")?);
        let mut engine = if mode == "candidate" {
            Engine::load_mtp(&path, &options, depth, true)?
        } else {
            Engine::load(&path, 0, 640, None, settings)?
        };
        census_begin()?;
        let seed = if mode == "candidate" {
            engine.staged_prefill(&tokens[..536])?
        } else {
            engine.prefill(&tokens[..536], None)?
        };
        let prefill = census_take()?;
        let mut output_ids = vec![seed];
        let mut consumed_ids = Vec::new();
        let mut records = Vec::new();
        let mut defects = 0usize;
        if mode == "candidate" {
            let target = engine
                .spec
                .as_mut()
                .and_then(|s| s.staged.as_mut())
                .context("census target missing")?;
            target.census_last = Some(engine.device.stream.alloc_zeros(engine.config.vocab_size)?);
            engine.set_token(seed)?;
            while output_ids.len() < 64 && !engine.model_spec.eos.contains(&engine.token()?) {
                let position = engine.position;
                let anchor = engine.token()?;
                let remaining = 64 - output_ids.len();
                census_begin()?;
                let result = engine.staged_round(remaining, None)?;
                let supply = census_take()?;
                let r = &result.round;
                ensure!(!r.tokens.is_empty(), "census round made no progress");
                ensure!(
                    r.consumed == r.accepted + 1,
                    "census consumed prefix extent"
                );
                ensure!(r.tokens.len() == r.consumed, "census publication extent");
                let inputs: Vec<_> = std::iter::once(anchor)
                    .chain(r.proposals.iter().copied())
                    .take(r.consumed)
                    .collect();
                consumed_ids.extend(inputs);
                output_ids.extend_from_slice(&r.tokens);
                let verify_rows = r.proposals.len() + 1;
                let logits = if result.verify_predictions.is_empty() {
                    engine.decode_logits()?
                } else {
                    let target = engine
                        .spec
                        .as_ref()
                        .and_then(|s| s.staged.as_ref())
                        .context("census target missing")?;
                    target.logits.read(
                        &engine.device.stream,
                        target
                            .census_last
                            .as_ref()
                            .context("census last row missing")?,
                        verify_rows,
                    )?
                };
                ensure!(
                    logits.len() == verify_rows * 129280,
                    "census verify logit extent"
                );
                let margins = logits
                    .as_chunks::<129280>()
                    .0
                    .iter()
                    .map(|row| census_margin(row))
                    .collect::<Result<Vec<_>>>()?;
                let predictions = if result.verify_predictions.is_empty() {
                    vec![engine.token()?]
                } else {
                    result.verify_predictions.clone()
                };
                for (prediction, margin) in predictions.iter().zip(&margins) {
                    defects += usize::from(margin["first_id"] != *prediction);
                }
                let record = serde_json::json!({
                    "position": position, "anchor": anchor, "remaining": remaining,
                    "proposals": r.proposals, "verify_predictions": predictions,
                    "verify_margins": margins, "matched": r.matched, "accepted": r.accepted,
                    "consumed": r.consumed, "emitted": r.tokens,
                    "kept_verify_state": result.kept_verify_state, "traffic": supply,
                });
                writeln!(journal, "{record}")?;
                journal.flush()?;
                println!(
                    "DSPARK_ACCEPTANCE_ROUND depth={depth} position={position} accepted={} consumed={} emitted={}",
                    r.accepted,
                    r.consumed,
                    output_ids.len()
                );
                records.push(record);
            }
        } else {
            let candidate: serde_json::Value = serde_json::from_slice(&std::fs::read(
                case["candidate"]
                    .as_str()
                    .context("matched candidate path missing")?,
            )?)?;
            let expected: Vec<u32> = serde_json::from_value(candidate["output_ids"].clone())?;
            let consumed: Vec<u32> = serde_json::from_value(candidate["consumed_ids"].clone())?;
            ensure!(
                expected.len() == consumed.len() + 1 && expected.len() <= 64,
                "matched ordinary continuation extent"
            );
            ensure!(
                candidate["case"]["depth"] == depth
                    && candidate["case"]["tokens"] == case["tokens"],
                "matched ordinary case differs"
            );
            defects += usize::from(seed != expected[0]);
            for (index, &input) in consumed.iter().enumerate() {
                let position = engine.position;
                engine.set_token(input)?;
                census_begin()?;
                let prediction = engine.decode(true, None)?;
                let supply = census_take()?;
                let margin = census_margin(&engine.decode_logits()?)?;
                defects += usize::from(prediction != expected[index + 1]);
                let record = serde_json::json!({
                    "position": position, "input": input, "prediction": prediction,
                    "expected": expected[index + 1], "margin": margin, "traffic": supply,
                });
                writeln!(journal, "{record}")?;
                journal.flush()?;
                records.push(record);
                output_ids.push(prediction);
                consumed_ids.push(input);
            }
        }
        let stopped_on_eos = engine.model_spec.eos.contains(&engine.token()?);
        let result = serde_json::json!({
            "case": case, "seed": seed, "prefill": prefill, "output_ids": output_ids,
            "consumed_ids": consumed_ids, "rounds": records, "defects": defects,
            "stopped_on_eos": stopped_on_eos, "timing": false,
        });
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(output.join("result.json"))?;
        serde_json::to_writer(&mut file, &result)?;
        file.write_all(b"\n")?;
        println!(
            "DSPARK_ACCEPTANCE_CASE mode={mode} depth={depth} output_ids={} rounds={} defects={defects} eos={stopped_on_eos}",
            output_ids.len(),
            records.len()
        );
        if defects != 0 {
            println!("DEFECT DSPARK_ACCEPTANCE_CASE mode={mode} depth={depth} defects={defects}");
        }
        ensure!(defects == 0, "census numerical DEFECT");
        println!(
            "PASS DSPARK_ACCEPTANCE_CASE mode={mode} depth={depth} counts_saved=true timing=false"
        );
        Ok(())
    }

    fn taps(start: usize, rows: usize) -> Vec<bf16> {
        (start..start + rows)
            .flat_map(|row| {
                (0..15360).map(move |column| {
                    bf16::from_f32(
                        ((row * 17 + column * 13 + (column / 5120) * 19) % 257) as f32 / 128.0
                            - 1.0,
                    )
                })
            })
            .collect()
    }

    #[test]
    #[ignore = "requires a GPU window"]
    fn staged_depth_parent_chain_gpu() -> Result<()> {
        use crate::backend::cuda::{
            cubin,
            ops::{flat, grid},
        };
        use crate::backend::gpu::DevicePtrMut;
        ensure!(std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"));
        let d = Device::new(0)?;
        d.finish_upload()?;
        let s = &d.stream;
        let m = cubin::module(&d.ctx, "markov")?;
        let gather = m.load_function("guarded_parent_embedding")?;
        let sum = m.load_function("sum_argmax_f32")?;
        let project =
            cubin::module(&d.ctx, "gemm_skinny")?.load_function("gemm_skinny_bf16_f32")?;
        let (v, k) = (4099usize, 256usize);
        let chain = [7usize, 13, 19, 37, 63, 127, 131];
        let mut e = vec![bf16::ZERO; v * k];
        let mut w = e.clone();
        let one = if d.info.arch.fp16_stored_half() {
            bf16::from_bits(0x3c00)
        } else {
            bf16::ONE
        };
        for (idx, pair) in chain.windows(2).enumerate() {
            e[pair[0] * k + idx] = one;
            w[pair[1] * k + idx] = one;
        }
        let table = s.clone_htod(&e)?;
        let weights = s.clone_htod(&w)?;
        let mut parent = s.alloc_zeros::<bf16>(k)?;
        let base = s.alloc_zeros::<f32>(v)?;
        let bias = s.alloc_zeros::<f32>(v)?;
        let mut fault = s.alloc_zeros::<u32>(1)?;
        for mode in [
            MarkovRows::Full(None),
            MarkovRows::Prefix(1),
            MarkovRows::Prefix(2),
            MarkovRows::Prefix(3),
        ] {
            let count = mode.count(5)?;
            let mut ids = s.clone_htod(&[7u32, 999, 999, 999, 999, 999, 999])?;
            let mut scores = s.clone_htod(&vec![-777.0f32; 5 * v + 1])?;
            let mut run = || -> Result<()> {
                for (row, span) in mode.steps(5, v)? {
                    unsafe {
                        s.launch_builder(&gather)
                            .arg(&table)
                            .arg(&ids.slice(row..row + 1))
                            .arg(&fault)
                            .arg(&mut parent)
                            .arg(&(k as i32))
                            .launch(flat(k))?;
                    }
                    Bf16F32Plan::bind(
                        project.clone(),
                        view(&parent, s, 0, [1, k as u32], [k as u64, 1])?,
                        view(&weights, s, 0, [v as u32, k as u32], [k as u64, 1])?,
                        view(&bias, s, 0, [1, v as u32], [v as u64, 1])?,
                    )?
                    .run(s)?;
                    let mut plane = span.map(|span| scores.slice_mut(span));
                    let output = plane.as_mut().map(|part| part.device_ptr_mut(s));
                    let ptr = output.as_ref().map_or(0, |(ptr, _)| *ptr);
                    unsafe {
                        s.launch_builder(&sum)
                            .arg(&base)
                            .arg(&bias)
                            .arg(&ptr)
                            .arg(&mut ids.slice_mut(row + 1..row + 2))
                            .arg(&(v as i32))
                            .arg(&mut fault)
                            .arg(&(row as u32))
                            .launch(grid(1, 1024))?;
                    }
                }
                Ok(())
            };
            run()?;
            let graph = capture(s, run)?;
            for offset in [0usize, 1] {
                if offset == 1 {
                    s.memcpy_htod(&[chain[1] as u32], &mut ids.slice_mut(..1))?;
                    graph.launch()?;
                }
                let actual = s.clone_dtoh(&ids)?;
                ensure!(
                    actual[1..=count]
                        .iter()
                        .copied()
                        .eq(chain[1 + offset..=count + offset]
                            .iter()
                            .map(|&id| id as u32))
                );
                ensure!(actual[1 + count..].iter().all(|&id| id == 999));
                let stored = s.clone_dtoh(&scores)?;
                ensure!(stored[5 * v] == -777.0);
                if matches!(mode, MarkovRows::Full(_)) {
                    for r in 0..5 {
                        ensure!(stored[r * v + chain[r + 1 + offset]] == 1.0);
                    }
                } else {
                    ensure!(stored.iter().all(|&x| x == -777.0));
                }
            }
        }
        ensure!(MarkovRows::Prefix(0).count(5).is_err() && MarkovRows::Prefix(4).count(5).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU window and the Turing operator images"]
    fn staged_head_physical_operands_gpu() -> Result<()> {
        use crate::backend::cuda::cubin;
        ensure!(std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"));
        let d = Device::new(0)?;
        let s = &d.stream;
        let sm = cubin::capability(&d.ctx)?;
        let image = |name: &str| -> Result<_> {
            if sm == 75 {
                return cubin::module(&d.ctx, name);
            }
            let dir = std::path::PathBuf::from(
                std::env::var_os("FF_STAGED_SM75_PTX").context("Turing PTX directory")?,
            );
            Ok(d.ctx.load_module(cudarc::nvrtc::Ptx::from_file(
                dir.join(format!("{name}.ptx")),
            ))?)
        };
        let module = image("gemm_skinny")?;
        let mut half = StagedHalfHead {
            cast: cubin::module(&d.ctx, "q38_common")?
                .load_function("checked_bf16_to_f16_words")?,
            shared_projection: module.load_function("gemm_skinny_bf16_weight_f16_input_f32")?,
            fault: s.alloc_zeros(1)?,
            input: s.alloc_zeros(5 * 5120)?,
        };
        let physical_projection = module.load_function("gemm_skinny_bf16_f32")?;
        ensure!(check_shared_head_words(&0x477fu16.to_le_bytes()).is_ok());
        for word in [0x4780u16, 0xc780, 0x7f80, 0xffc0] {
            ensure!(check_shared_head_words(&word.to_le_bytes()).is_err());
        }
        for (rows, n, k) in [(5usize, 33usize, 5120usize), (1, 129280, 256)] {
            let mut w = vec![bf16::ZERO; n * k];
            let mut x = vec![bf16::ZERO; rows * k];
            for (r, row) in x.chunks_exact_mut(k).enumerate() {
                row[13] = bf16::from_f32((r + 1) as f32);
            }
            for (col, row) in w.chunks_exact_mut(k).enumerate() {
                row[13] = bf16::from_f32((col % 29) as f32 - 14.0);
            }
            let xb = s.clone_htod(&x)?;
            let mut wb = s.clone_htod(&w)?;
            let y = s.clone_htod(&vec![999.0f32; rows * n + 1])?;
            half.activation(s, &xb, rows * k)?;
            ensure!(s.clone_dtoh(&half.fault)? == [0]);
            for convert in [false, true] {
                let entry = if convert {
                    half.weight(s, "markov.weight", &mut wb)?;
                    &physical_projection
                } else {
                    &half.shared_projection
                };
                Bf16F32Plan::bind(
                    entry.clone(),
                    view(&half.input, s, 0, [rows as u32, k as u32], [k as u64, 1])?,
                    view(&wb, s, 0, [n as u32, k as u32], [k as u64, 1])?,
                    view(&y, s, 0, [rows as u32, n as u32], [n as u64, 1])?,
                )?
                .run(s)?;
                let actual = s.clone_dtoh(&y)?;
                for (r, row) in actual[..rows * n].chunks_exact(n).enumerate() {
                    ensure!(
                        row.iter()
                            .enumerate()
                            .all(|(col, &a)| a == (r + 1) as f32 * ((col % 29) as f32 - 14.0))
                    );
                }
                ensure!(actual[rows * n] == 999.0);
            }
        }
        let confidence = image("markov")?.load_function("concat_dot")?;
        let (rows, width, rank, vocab) = (5usize, 5120usize, 256usize, 17usize);
        let word = |value: f32| half::f16::from_f32(value).to_bits();
        let mut hidden = vec![0u16; rows * width];
        for (r, row) in hidden.chunks_exact_mut(width).enumerate() {
            row[3] = word((r + 1) as f32);
        }
        let mut embeddings = vec![0u16; vocab * rank];
        for (v, row) in embeddings.chunks_exact_mut(rank).enumerate() {
            row[7] = word(2.0 * v as f32 - 8.0);
        }
        let mut weights = vec![0u16; width + rank];
        weights[3] = word(-2.0);
        weights[width + 7] = word(1.0);
        let hidden = s.clone_htod(&hidden)?;
        let embeddings = s.clone_htod(&embeddings)?;
        let weights = s.clone_htod(&weights)?;
        let anchor = s.clone_htod(&[1u32])?;
        let parents = s.clone_htod(&[2u32, 3, 4, 5, 6])?;
        let mut logits = s.clone_htod(&[999.0f32; 6])?;
        for fault in [0u32, 1] {
            s.memcpy_htod(&[fault], &mut half.fault)?;
            unsafe {
                s.launch_builder(&confidence)
                    .arg(&hidden)
                    .arg(&embeddings)
                    .arg(&anchor)
                    .arg(&parents)
                    .arg(&weights)
                    .arg(&mut logits)
                    .arg(&(rows as i32))
                    .arg(&(width as i32))
                    .arg(&(rank as i32))
                    .arg(&(vocab as i32))
                    .arg(&half.fault)
                    .launch(crate::backend::cuda::ops::grid(rows + 1, 256))?;
            }
            let result = s.clone_dtoh(&logits)?;
            ensure!(result[rows] == 999.0);
            if fault == 0 {
                ensure!(result[..rows] == [-8.0; 5]);
            } else {
                ensure!(result[..rows].iter().all(|x| x.is_nan()));
            }
        }
        s.memset_zeros(&mut half.fault)?;
        let subnormals = s.clone_htod(&[
            bf16::from_bits(0x3300),
            bf16::from_bits(0x3301),
            bf16::from_bits(0xb301),
        ])?;
        half.activation(s, &subnormals, 3)?;
        let rounded = s.clone_dtoh(&half.input.slice(..3))?;
        ensure!(rounded.iter().map(|x| x.to_bits()).eq([0, 1, 0x8001]));
        let unit = s.clone_htod(&[bf16::ONE])?;
        half.activation(s, &unit, 1)?;
        ensure!(s.clone_dtoh(&half.input.slice(..1))?[0].to_bits() == 0x3c00);
        let mut bad = s.clone_htod(&[bf16::from_f32(-65536.0)])?;
        ensure!(
            half.weight(s, "mtp.2.markov_head.head.weight", &mut bad)
                .is_err()
        );
        s.memset_zeros(&mut half.fault)?;
        let live = s.clone_htod(&[bf16::from_f32(65536.0)])?;
        half.activation(s, &live, 1)?;
        ensure!(s.clone_dtoh(&half.fault)? == [1]);
        Ok(())
    }

    fn outputs(draft: &StagedDraft) -> Result<Trace> {
        let (b, h, v) = (
            draft.config.block_size,
            draft.config.hidden_size,
            draft.config.vocab_size,
        );
        let mut trace = Trace::default();
        let mut t = Some(&mut trace);
        bf_trace(
            &draft.stream,
            &mut t,
            "final_norm.0",
            vec![1, b, h],
            &draft.n,
        )?;
        fp_trace(
            &draft.stream,
            &mut t,
            "base_head.0",
            vec![1, b, v],
            &draft.base,
        )?;
        fp_trace(
            &draft.stream,
            &mut t,
            "output.0.1",
            vec![1, b, v],
            &draft.scores,
        )?;
        fp_trace(
            &draft.stream,
            &mut t,
            "output.0.2",
            vec![1, b],
            &draft.confidences,
        )?;
        trace.add(
            "output.0.0".into(),
            vec![1, b + 1],
            draft
                .stream
                .clone_dtoh(&draft.tokens)?
                .into_iter()
                .map(|id| id as f32)
                .collect(),
        )?;
        Ok(trace)
    }

    #[test]
    #[ignore = "GPU lease; FF_DS41_MODEL, FF_MARKOV_FIXTURES, FF_DS41_OUTPUT and FLYINGFISH_RUNTIME_DIR"]
    fn staged_native_body_gpu() -> Result<()> {
        ensure!(
            std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let path = PathBuf::from(std::env::var("FF_DS41_MODEL")?);
        let fixtures = PathBuf::from(std::env::var("FF_MARKOV_FIXTURES")?);
        let output = PathBuf::from(std::env::var("FF_DS41_OUTPUT")?);
        std::fs::create_dir(&output)?;
        let frozen: serde_json::Value = serde_json::from_slice(&std::fs::read(
            fixtures.join("reference-tolerances-r2.json"),
        )?)?;
        ensure!(
            frozen["factor"] == 2
                && frozen["tolerances_frozen"] == true
                && frozen["candidate_seen"] == false,
            "native body requires frozen r2"
        );
        let projection: serde_json::Value = serde_json::from_slice(&std::fs::read(
            fixtures.join("main-projection-contract-r2.json"),
        )?)?;
        ensure!(
            projection["factor"] == 2 && projection["other_predicates_changed"] == false,
            "native projection certificate contract"
        );
        let spec = ModelSpec::read(&path)?;
        let config = DraftConfig::read(&path, &spec.config())?;
        ensure!(
            config.staged.is_some() && config.block_size == 5 && config.num_hidden_layers == 3,
            "native three-stage geometry"
        );
        let device = Device::new(0)?;
        let ops = Ops::new(&device.ctx)?;
        let closure = Rc::new(super::super::super::super::closure::Closure::new(
            false,
            "native DSpark fixed plans".into(),
        ));
        let runtime = PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?);
        let mut blas = Blas::new(&device, &ops, &runtime, closure.clone())?;
        let mut draft = StagedDraft::resident(&path, &device, config, 640, 8, &mut blas)?;
        let (embedding, head) = shared_weights(&path, &device, &spec)?;
        device.finish_upload()?;
        let frequency: serde_json::Value = serde_json::from_slice(&std::fs::read(
            fixtures.join("rotary-frequency-reference-r1.json"),
        )?)?;
        ensure!(
            frequency["theta"].as_f64() == Some(f64::from(spec.rope_theta))
                && frequency["rotary_dim"].as_u64() == Some(u64::from(spec.rotary_dim)),
            "rotary frequency fixture geometry"
        );
        let expected: Vec<u32> = frequency["expected_bits"]
            .as_array()
            .context("rotary frequency fixture values")?
            .iter()
            .map(|value| {
                u32::try_from(value.as_u64().context("rotary frequency bits")?)
                    .context("rotary frequency bit extent")
            })
            .collect::<Result<_>>()?;
        ensure!(expected.len() == 32, "rotary frequency fixture width");
        let old = rotary_inv_freq(
            &spec,
            spec.deepseek_v41.as_ref().context("rotary geometry")?,
            0,
        )?;
        let control = old
            .iter()
            .zip(&expected)
            .filter(|(value, bits)| value.to_bits() != **bits)
            .count();
        ensure!(control == 2, "CPU frequency control did not discriminate");
        for inverse in &draft.mixer.inv_freq {
            let actual = device.stream.clone_dtoh(inverse)?;
            ensure!(
                actual.len() == expected.len()
                    && actual.iter().zip(&expected).all(|(a, b)| a.to_bits() == *b),
                "native rotary frequency bit defect"
            );
        }
        println!(
            "PASS DSPARK_BODY_ROTARY_FREQUENCIES stages=3 values=32 bit_defects=0 old_control={control}"
        );
        closure.freeze_fixed()?;
        let s = &device.stream;
        let mut graph_defects = 0usize;
        let mut projection_defects = 0usize;
        let mut hc_defects = 0usize;
        let mut controls = 0usize;
        for p in [1usize, 127, 128, 129, 537] {
            draft.reset_setup()?;
            for start in (0..p).step_by(8) {
                let rows = 8.min(p - start);
                let input = s.clone_htod(&taps(start, rows))?;
                draft.inject(
                    &input,
                    rows,
                    start,
                    None,
                    Compute {
                        ops: &ops,
                        blas: &mut blas,
                    },
                    None,
                )?;
            }
            let mut trace = Trace::default();
            trace.set_device(&device.info.name)?;
            draft.cache_trace(&mut Some(&mut trace), "cache_before")?;
            let input = s.clone_htod(&taps(p, 1))?;
            draft.inject(
                &input,
                1,
                p,
                None,
                Compute {
                    ops: &ops,
                    blas: &mut blas,
                },
                Some(&mut trace),
            )?;
            let reference: serde_json::Value = serde_json::from_slice(&std::fs::read(
                fixtures.join(format!("fixtures-r1/data/p{p}-repeat0/manifest.json")),
            )?)?;
            let anchor_info = &reference["input.anchor.0"];
            let bytes = std::fs::read(
                fixtures
                    .join(format!("fixtures-r1/data/p{p}-repeat0"))
                    .join(
                        anchor_info["file"]
                            .as_str()
                            .context("anchor fixture path")?,
                    ),
            )?;
            let anchor = u32::try_from(i64::from_le_bytes(
                bytes
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("anchor fixture extent"))?,
            ))?;
            let proposals = draft.propose(
                anchor,
                p + 1,
                (&embedding, &head),
                Compute {
                    ops: &ops,
                    blas: &mut blas,
                },
                Some(&mut trace),
                None,
            )?;
            ensure!(
                trace.names().len() == 90,
                "native boundary inventory {}",
                trace.names().len()
            );
            let mut router = Trace::default();
            router.set_device(&device.info.name)?;
            let mut ffn = Trace::default();
            ffn.set_device(&device.info.name)?;
            let mut boundaries = Trace::default();
            boundaries.set_device(&device.info.name)?;
            for name in trace.names() {
                let destination = if name.contains(".ffn_projections.") {
                    &mut ffn
                } else if name.ends_with(".route_logits") {
                    &mut router
                } else {
                    &mut boundaries
                };
                destination.add(
                    name.to_owned(),
                    trace.shape(name)?.to_vec(),
                    trace.values(name)?,
                )?;
            }
            ensure!(router.names().len() == 3, "native router inventory");
            ensure!(ffn.names().len() == 12, "native FFN projection inventory");
            ffn.save(&output.join(format!("p{p}-ffn.safetensors")))?;
            router.save(&output.join(format!("p{p}-router.safetensors")))?;
            trace = boundaries;
            ensure!(
                trace.names().len() == 75,
                "native frozen boundary inventory"
            );
            let limits = frozen["positions"]
                .as_array()
                .context("body numerical positions")?
                .iter()
                .find(|entry| entry["position"].as_u64() == Some(p as u64))
                .context("body numerical position missing")?;
            for component in 0..3 {
                let name = format!("stage0.mix.attn.0.{component}");
                let boundary = &reference[&name];
                let bytes = std::fs::read(
                    fixtures
                        .join(format!("fixtures-r1/data/p{p}-repeat0"))
                        .join(boundary["file"].as_str().context("mHC reference payload")?),
                )?;
                ensure!(bytes.len().is_multiple_of(4), "mHC reference F32 extent");
                let expected: Vec<_> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|value| f32::from_le_bytes(*value))
                    .collect();
                let actual = trace.values(&name)?;
                ensure!(
                    !actual.is_empty()
                        && actual.len() == expected.len()
                        && actual
                            .iter()
                            .chain(&expected)
                            .all(|value| value.is_finite()),
                    "mHC finite/shape gate"
                );
                let maximum = actual
                    .iter()
                    .zip(&expected)
                    .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
                    .fold(0.0f64, f64::max);
                let rms = (actual
                    .iter()
                    .zip(&expected)
                    .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                    .sum::<f64>()
                    / actual.len() as f64)
                    .sqrt();
                let unequal = actual
                    .iter()
                    .zip(&expected)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let band = &limits["boundaries"][&name];
                let max_limit = band["max_abs"].as_f64().context("mHC maximum band")?;
                let rms_limit = band["rmse"].as_f64().context("mHC RMS band")?;
                let bitwise = band["zero_spread_requires_bitwise_equal"]
                    .as_bool()
                    .context("mHC zero-spread predicate")?;
                let passed = maximum <= max_limit && rms <= rms_limit && (!bitwise || unequal == 0);
                hc_defects += usize::from(!passed);
                println!(
                    "DSPARK_BODY_MHC_CERTIFICATE position={p} component={component} max_abs={maximum} max_limit={max_limit} rmse={rms} rmse_limit={rms_limit} unequal_values={unequal} pass={passed}"
                );
            }
            let expected = projection["positions"]
                .as_array()
                .context("projection certificate positions")?
                .iter()
                .find(|entry| entry["position"].as_u64() == Some(p as u64))
                .context("projection certificate position missing")?["expected"]
                .as_array()
                .context("projection certificate values")?;
            let actual = trace.values("main_proj.0")?;
            ensure!(
                actual.len() == 5120 && expected.len() == actual.len(),
                "projection certificate extent"
            );
            let mut unequal = 0;
            for (actual, expected) in actual.iter().zip(expected) {
                let expected = expected.as_f64().context("projection certificate scalar")? as f32;
                unequal += usize::from(actual.to_bits() != expected.to_bits());
            }
            projection_defects += unequal;
            println!(
                "DSPARK_BODY_MAIN_CERTIFICATE position={p} values=5120 unequal_values={unequal}"
            );
            trace.save(&output.join(format!("p{p}-eager.safetensors")))?;
            let mut primitives = Trace::default();
            primitives.set_device(&device.info.name)?;
            let captured = std::mem::take(&mut *draft.mixer.query_stores.borrow_mut());
            ensure!(captured.len() == 27, "staged attention primitive inventory");
            for (name, values) in captured {
                ensure!(
                    values.len().is_multiple_of(5),
                    "staged primitive row extent"
                );
                primitives.add(
                    name,
                    vec![1, 5, values.len() / 5],
                    values.into_iter().map(bf16::to_f32).collect(),
                )?;
            }
            primitives.save(&output.join(format!("p{p}-attention.safetensors")))?;
            let mut before = Vec::new();
            draft.state_bits(0, 128, &mut before)?;
            let anchor_device = s.clone_htod(&[anchor])?;
            let position = s.clone_htod(&[(p + 1) as i32])?;
            let graph = capture(s, || {
                draft.propose_device(
                    &anchor_device,
                    &position,
                    p + 1,
                    (&embedding, &head),
                    Compute {
                        ops: &ops,
                        blas: &mut blas,
                    },
                )
            })?;
            for buffer in [
                &mut draft.x,
                &mut draft.n,
                &mut draft.qkv,
                &mut draft.out,
                &mut draft.parent,
            ] {
                s.memcpy_htod(&vec![bf16::NAN; buffer.len()], buffer)?;
            }
            for buffer in [
                &mut draft.base,
                &mut draft.bias,
                &mut draft.scores,
                &mut draft.confidences,
            ] {
                s.memcpy_htod(&vec![f32::NAN; buffer.len()], buffer)?;
            }
            s.memcpy_htod(&vec![u32::MAX; draft.tokens.len()], &mut draft.tokens)?;
            graph.launch()?;
            let mut replay = outputs(&draft)?;
            replay.set_device(&device.info.name)?;
            for name in replay.names() {
                let expected = trace.values(name)?;
                let actual = replay.values(name)?;
                let defects = expected
                    .iter()
                    .zip(&actual)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                graph_defects += defects;
                println!(
                    "DSPARK_BODY_GRAPH position={p} boundary={name} words={} bit_defects={defects}",
                    expected.len()
                );
            }
            replay.save(&output.join(format!("p{p}-graph.safetensors")))?;
            let mut after = Vec::new();
            draft.state_bits(0, 128, &mut after)?;
            graph_defects += before.iter().zip(&after).filter(|(a, b)| a != b).count();
            ensure!(
                before.len() == after.len(),
                "canonical state extent changed"
            );
            if p == 128 {
                let wrong = s.clone_htod(&taps(p - 1, 1))?;
                draft.inject(
                    &wrong,
                    1,
                    p,
                    None,
                    Compute {
                        ops: &ops,
                        blas: &mut blas,
                    },
                    None,
                )?;
                let mut perturbed = Vec::new();
                draft.state_bits(0, 128, &mut perturbed)?;
                let per_stage = before.len() / 3;
                for stage in 0..3 {
                    let lo = stage * per_stage;
                    let differing = before[lo..lo + per_stage]
                        .iter()
                        .zip(&perturbed[lo..lo + per_stage])
                        .filter(|(a, b)| a != b)
                        .count();
                    controls += usize::from(differing > 0);
                    println!("DSPARK_BODY_WRONG_SOURCE stage={stage} differing_bytes={differing}");
                }
            }
            println!(
                "DSPARK_BODY_CASE position={p} proposals={proposals:?} graph_defects={graph_defects}"
            );
        }
        println!(
            "DSPARK_BODY_EXPORTED cases=5 graph_cases=5 graph_bit_defects={graph_defects} controls={controls} body_numerics=external_frozen_validator"
        );
        ensure!(
            graph_defects == 0 && controls == 3,
            "native body graph/control defect"
        );
        println!("PASS DSPARK_BODY_GRAPH cases=5 graph_cases=5 wrong_source_stages=3");
        ensure!(
            projection_defects == 0,
            "native main projection numerical DEFECT"
        );
        println!("PASS DSPARK_BODY_MAIN_CERTIFICATES positions=5 unequal_values=0");
        ensure!(hc_defects == 0, "native mHC original-r2 numerical DEFECT");
        println!("PASS DSPARK_BODY_MHC_CERTIFICATES positions=5 components=3 original_r2=true");
        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU window"]
    fn staged_router_storage_gpu() -> Result<()> {
        use crate::backend::cuda::{blas::linear_f32_on, cubin, ops::flat};
        use cudarc::cublas::CudaBlas;
        ensure!(std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"));
        let d = Device::new(0)?;
        let s = &d.stream;
        let module = cubin::module(&d.ctx, "vision_ops")?;
        let cast = module.load_function("bf16_words_to_f32")?;
        let half = module.load_function("vision_upcast_f16_to_f32")?;
        let blas = CudaBlas::new(s.clone())?;
        let (h, rows, experts) = (5120usize, 5usize, 128usize);
        let route = RouteOps::new(&d.ctx, s, experts as u32, rows)?;
        let route_ids = s.alloc_zeros::<i32>(rows * 3)?;
        let route_weights = s.alloc_zeros::<f32>(rows * 3)?;
        let bias = s.alloc_zeros::<f32>(rows * experts)?;
        let input: Vec<_> = (0..rows * h)
            .map(|i| bf16::from_f32(((i / h + i % h) % 13) as f32 - 6.0))
            .collect();
        let x = s.clone_htod(&input)?;
        let mut xf = s.alloc_zeros::<f32>(x.len())?;
        let mut wf = s.alloc_zeros::<f32>(experts * h)?;
        let out = s.alloc_zeros::<f32>(rows * experts)?;
        unsafe {
            s.launch_builder(&cast)
                .arg(&x)
                .arg(&mut xf)
                .arg(&(x.len() as u32))
                .launch(flat(x.len()))?;
        }
        ensure!(
            s.clone_dtoh(&xf)?
                .iter()
                .zip(&input)
                .all(|(a, b)| *a == b.to_f32())
        );
        let unit = s.clone_htod(&[bf16::ONE])?;
        let mut negative = s.alloc_zeros::<f32>(1)?;
        unsafe {
            s.launch_builder(&half)
                .arg(&unit)
                .arg(&mut negative)
                .arg(&1u32)
                .launch(flat(1))?;
        }
        ensure!(s.clone_dtoh(&negative)? == [1.875]);
        for stage in 0..3 {
            let col = |e: usize| (e * 29 + stage * 37) % h;
            let mut weights = vec![bf16::ZERO; experts * h];
            for e in 0..experts {
                weights[e * h + col(e)] = bf16::from_f32(e as f32 + 1.0);
            }
            let w = s.clone_htod(&weights)?;
            unsafe {
                s.launch_builder(&cast)
                    .arg(&w)
                    .arg(&mut wf)
                    .arg(&(w.len() as u32))
                    .launch(flat(w.len()))?;
            }
            linear_f32_on(
                &blas,
                view(&wf, s, 0, [experts as u32, h as u32], [h as u64, 1])?,
                view(&xf, s, 0, [rows as u32, h as u32], [h as u64, 1])?,
                &mut TensorMut(view(
                    &out,
                    s,
                    0,
                    [rows as u32, experts as u32],
                    [experts as u64, 1],
                )?),
            )?;
            route.topk_noaux_f32::<_, true>(
                view(
                    &out,
                    s,
                    0,
                    [rows as u32, experts as u32],
                    [experts as u64, 1],
                )?,
                Some(view(
                    &bias,
                    s,
                    0,
                    [rows as u32, experts as u32],
                    [experts as u64, 1],
                )?),
                &mut TensorMut(view(&route_ids, s, 0, [rows as u32, 3], [3, 1])?),
                &mut TensorMut(view(&route_weights, s, 0, [rows as u32, 3], [3, 1])?),
                RouterScore::SqrtSoftplus,
                1.5,
            )?;
            let chosen = s.clone_dtoh(&route_ids)?;
            let actual = s.clone_dtoh(&out)?;
            for row in 0..rows {
                let expected: Vec<_> = (0..experts)
                    .map(|e| input[row * h + col(e)].to_f32() * (e + 1) as f32)
                    .collect();
                ensure!(actual[row * experts..(row + 1) * experts] == expected);
                let mut ids: Vec<_> = (0..experts).collect();
                ids.sort_by(|&a, &b| expected[b].total_cmp(&expected[a]));
                ensure!(expected[ids[2]] > expected[ids[3]]);
                let mut picked = chosen[3 * row..3 * row + 3].to_vec();
                picked.sort_unstable();
                let mut top = ids[..3].to_vec();
                top.sort_unstable();
                ensure!(picked.iter().map(|&id| id as usize).eq(top));
            }
        }
        Ok(())
    }
}
