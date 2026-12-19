use super::Engine;
use super::dispatch::spec_workspace_rows;
#[cfg(feature = "cuda")]
use super::models::deepseek;
use super::models::qwen;
use crate::backend::gpu::CudaGraph;
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::CudaStream;
use crate::backend::gpu::Device;
use crate::backend::gpu::DevicePtrMut;
use crate::backend::gpu::PushKernelArg;
use crate::backend::gpu::engine::mixer_state::Kv;
use crate::backend::gpu::ops::attention::flash::Flash;
use crate::backend::gpu::ops::common::Ops;
use crate::backend::gpu::ops::common::grid;
use crate::backend::gpu::ops::common::run_fp16_fault;
use crate::backend::gpu::weights::WeightCatalog;
use crate::backend::gpu::weights::Weights;
use crate::model_spec::config::Config;
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::sync::Arc;

pub(crate) struct Work {
    pub(crate) ids: CudaSlice<u32>,
    pub(crate) position: CudaSlice<i32>,
    pub(crate) length: CudaSlice<i32>,
    pub(crate) x: CudaSlice<bf16>,
    pub(crate) n: CudaSlice<bf16>,
    pub(crate) qkv: CudaSlice<bf16>,
    pub(crate) attn: CudaSlice<bf16>,
    pub(crate) out: CudaSlice<bf16>,
    pub(crate) gu: CudaSlice<bf16>,
    pub(crate) act: CudaSlice<bf16>,
    pub(crate) logits: CudaSlice<bf16>,
    pub(crate) token: CudaSlice<u32>,
    pub(crate) embedding_mask: Option<CudaSlice<bool>>,
    pub(crate) embedding: Option<CudaSlice<f32>>,
    pub(crate) mixer: Option<MixerWork>,
    #[cfg(feature = "cuda")]
    pub(in crate::backend::gpu) peer_tail_elems: usize,
}

pub(crate) struct MixerWork {
    pub(crate) q: CudaSlice<bf16>,
    pub(crate) gate: CudaSlice<bf16>,
    pub(crate) ab: CudaSlice<bf16>,
}

impl MixerWork {
    fn new(
        stream: &Arc<CudaStream>,
        shape: &crate::plan::work_layout::RowWorkSpec,
        rows: usize,
    ) -> Result<Option<Self>> {
        use crate::plan::work_layout::RowWorkSpec as W;
        if !shape.extra_mixer {
            return Ok(None);
        }
        Ok(Some(Self {
            q: stream.alloc_zeros(W::elements(rows, shape.mixer)?)?,
            gate: stream.alloc_zeros(W::elements(rows, shape.mixer)?)?,
            ab: stream.alloc_zeros(W::elements(rows, shape.ab)?)?,
        }))
    }
}

impl Work {
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(super) fn bytes(&self) -> usize {
        2 * [
            &self.x,
            &self.n,
            &self.qkv,
            &self.attn,
            &self.out,
            &self.gu,
            &self.act,
            &self.logits,
        ]
        .into_iter()
        .map(|v| v.len())
        .sum::<usize>()
            + 4 * [
                self.ids.len(),
                self.position.len(),
                self.length.len(),
                self.token.len(),
            ]
            .into_iter()
            .sum::<usize>()
            + self
                .mixer
                .as_ref()
                .map_or(0, |m| 2 * (m.q.len() + m.gate.len() + m.ab.len()))
    }

    pub(super) fn new(
        stream: &Arc<CudaStream>,
        spec: &crate::model_spec::ModelSpec,
        rows: usize,
    ) -> Result<Self> {
        Self::new_with_peer_tail(stream, spec, rows, 0)
    }

    pub(in crate::backend::gpu) fn new_with_peer_tail(
        stream: &Arc<CudaStream>,
        spec: &crate::model_spec::ModelSpec,
        rows: usize,
        peer_tail_elems: usize,
    ) -> Result<Self> {
        use crate::plan::work_layout::RowWorkSpec as W;
        let shape = W::new(spec)?;
        let n_elems = W::elements(rows, shape.hidden)?
            .checked_add(peer_tail_elems)
            .context("peer send workspace overflow")?;
        Ok(Self {
            ids: stream.alloc_zeros(rows)?,
            position: stream.alloc_zeros(1)?,
            length: stream.alloc_zeros(1)?,
            x: stream.alloc_zeros(W::elements(rows, shape.hidden)?)?,
            n: stream.alloc_zeros(n_elems)?,
            qkv: stream.alloc_zeros(W::elements(rows, shape.projection)?)?,
            attn: stream.alloc_zeros(W::elements(rows, shape.mixer)?)?,
            out: stream.alloc_zeros(W::elements(rows, shape.hidden)?)?,
            gu: stream.alloc_zeros(W::elements(
                rows,
                shape
                    .intermediate
                    .checked_mul(2)
                    .context("MLP width overflow")?,
            )?)?,
            act: stream.alloc_zeros(W::elements(rows, shape.intermediate)?)?,
            logits: stream.alloc_zeros(
                if spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
                    0
                } else {
                    spec.vocab as usize
                },
            )?,
            token: stream.alloc_zeros(1)?,
            embedding_mask: (spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2)
                .then(|| stream.alloc_zeros(rows))
                .transpose()?,
            embedding: (spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2)
                .then(|| stream.alloc_zeros(768))
                .transpose()?,
            mixer: MixerWork::new(stream, &shape, rows)?,
            #[cfg(feature = "cuda")]
            peer_tail_elems,
        })
    }
    fn grow(
        &mut self,
        stream: &Arc<CudaStream>,
        spec: &crate::model_spec::ModelSpec,
        rows: usize,
    ) -> Result<()> {
        use crate::plan::work_layout::RowWorkSpec as W;
        ensure!(rows >= self.ids.len(), "workspace rows cannot shrink");
        let shape = W::new(spec)?;
        let ids = stream.alloc_zeros(rows)?;
        let x = stream.alloc_zeros(W::elements(rows, shape.hidden)?)?;
        let peer_tail = self.peer_tail_elements();
        let n_elems = W::elements(rows, shape.hidden)?
            .checked_add(peer_tail)
            .context("peer send workspace overflow")?;
        let n = stream.alloc_zeros(n_elems)?;
        let qkv = stream.alloc_zeros(W::elements(rows, shape.projection)?)?;
        let attn = stream.alloc_zeros(W::elements(rows, shape.mixer)?)?;
        let out = stream.alloc_zeros(W::elements(rows, shape.hidden)?)?;
        let gu = stream.alloc_zeros(W::elements(
            rows,
            shape
                .intermediate
                .checked_mul(2)
                .context("MLP width overflow")?,
        )?)?;
        let act = stream.alloc_zeros(W::elements(rows, shape.intermediate)?)?;
        let mixer = MixerWork::new(stream, &shape, rows)?;
        self.ids = ids;
        self.x = x;
        self.n = n;
        self.qkv = qkv;
        self.attn = attn;
        self.out = out;
        self.gu = gu;
        self.act = act;
        if spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
            self.embedding_mask = Some(stream.alloc_zeros(rows)?);
            self.embedding = Some(stream.alloc_zeros(768)?);
        }
        self.mixer = mixer;
        Ok(())
    }

    pub(super) fn add_norm(
        &mut self,
        ops: &Ops,
        stream: &Arc<CudaStream>,
        weight: &crate::backend::gpu::contracts::Tensor<bf16, 1>,
        rows: usize,
        c: &Config,
    ) -> Result<()> {
        let (res, _res) = self.x.device_ptr_mut(stream);
        run_fp16_fault(ops.norm_fault(), stream, || unsafe {
            stream
                .launch_builder(&ops.add_norm)
                .arg(&self.out)
                .arg(&res)
                .arg(&weight.ptr)
                .arg(&mut self.n)
                .arg(&res)
                .arg(&(rows as i32))
                .arg(&(c.hidden_size as i32))
                .arg(&c.rms_norm_eps)
                .launch(grid(rows, 256))?;
            Ok(())
        })
    }

    pub(super) fn advance(&mut self, ops: &Ops, stream: &Arc<CudaStream>) -> Result<()> {
        unsafe {
            stream
                .launch_builder(&ops.advance)
                .arg(&mut self.position)
                .launch(grid(1, 1))?;
            stream
                .launch_builder(&ops.advance)
                .arg(&mut self.length)
                .launch(grid(1, 1))?;
        }
        Ok(())
    }
}

pub(crate) struct Views<'a> {
    pub device: &'a Device,
    pub config: &'a Config,
    pub weights: &'a Weights,
    pub catalog: Option<&'a WeightCatalog>,
    pub kv: &'a mut [Kv],
    pub work: &'a mut Work,
    pub capacity: usize,
    pub head_stride: usize,
    pub pos_stride: usize,
}

impl Views<'_> {
    pub(super) fn check(&self, rows: usize) -> Result<()> {
        let c = self.config;
        ensure!(
            self.device.info.warp == 32,
            "CUDA workspace requires warp32"
        );
        ensure!(
            self.head_stride == self.capacity * c.head_dim && self.pos_stride == c.head_dim,
            "KV view strides do not match capacity/head dimension"
        );
        let layers = self
            .catalog
            .map_or(self.weights.layers.len(), WeightCatalog::classic_layers);
        ensure!(
            layers == c.num_hidden_layers
                && self.weights.head.len() == c.vocab_size * c.hidden_size,
            "weight view does not match configured layers/head"
        );
        ensure!(
            self.kv.len() == c.num_hidden_layers
                && self
                    .kv
                    .iter()
                    .all(|kv| kv.k.len() == self.capacity * c.kv_dim()
                        && kv.v.len() == self.capacity * c.kv_dim()),
            "KV view does not match configured layers/capacity"
        );
        ensure!(
            rows > 0
                && self.work.ids.len() >= rows
                && self.work.x.len() >= rows * c.hidden_size
                && self.work.n.len() >= rows * c.hidden_size
                && self.work.qkv.len() >= rows * c.qkv_dim()
                && self.work.attn.len() >= rows * c.hidden_size
                && self.work.out.len() >= rows * c.hidden_size
                && self.work.gu.len() >= rows * 2 * c.intermediate_size
                && self.work.act.len() >= rows * c.intermediate_size,
            "workspace views cannot hold {rows} rows"
        );
        Ok(())
    }
}

pub(super) struct HiddenCapture {
    pub(super) values: CudaSlice<bf16>,
    pub(super) layer_slots: Vec<Option<u32>>,
    pub(super) taps: usize,
    pub(super) width: usize,
}

impl HiddenCapture {
    pub(super) fn new(
        ids: &[usize],
        config: &Config,
        rows: usize,
        stream: &Arc<CudaStream>,
    ) -> Result<Self> {
        let mut layer_slots = vec![None; config.num_hidden_layers];
        for (slot, &layer) in ids.iter().enumerate() {
            // Slots store decoder-layer outputs, hidden_states[layer + 1].
            let entry = layer_slots
                .get_mut(layer)
                .context("capture layer outside target")?;
            ensure!(entry.is_none(), "duplicate capture layer {layer}");
            *entry = Some(u32::try_from(slot)?);
        }
        let width = ids
            .len()
            .checked_mul(config.hidden_size)
            .filter(|&width| width > 0 && width <= i32::MAX as usize)
            .context("capture row width overflow")?;
        let elements = rows
            .checked_mul(width)
            .and_then(|n| n.checked_mul(size_of::<bf16>()))
            .context("capture allocation size overflow")?
            / size_of::<bf16>();
        Ok(Self {
            values: stream.alloc_zeros(elements)?,
            layer_slots,
            taps: ids.len(),
            width,
        })
    }

    fn grow(&mut self, rows: usize, stream: &Arc<CudaStream>) -> Result<()> {
        let elements = rows
            .checked_mul(self.width)
            .and_then(|n| n.checked_mul(size_of::<bf16>()))
            .context("capture allocation size overflow")?
            / size_of::<bf16>();
        self.values = stream.alloc_zeros(elements)?;
        Ok(())
    }
}

pub(super) struct Spec {
    #[cfg(feature = "cuda")]
    pub(super) staged: Option<deepseek::staged::TargetState>,
    #[cfg(test)]
    pub(super) forced_proposals: Option<Vec<u32>>,
    pub(super) eos: Vec<u32>,
    pub(super) tree_verify_graph: Option<CudaGraph>,
    pub(super) tree_commit_graph: Option<CudaGraph>,
    pub(super) tree_draft_graph: Option<CudaGraph>,
    pub(super) draft_graph: Option<CudaGraph>,
    pub(super) verify_graph: Option<CudaGraph>,
    pub(super) moe_verify_graphs: std::collections::BTreeMap<usize, CudaGraph>,
    pub(super) inject_graphs: Vec<Option<CudaGraph>>,
    pub(super) tree: Option<crate::backend::gpu::ops::tree::State>,
    pub(super) tree_attention:
        Option<crate::backend::gpu::ops::attention::verification::Verification>,
    pub(super) max_verify_rows: usize,
    pub(super) non_expert_decode_bytes: u64,
    pub(super) verify_schedule: crate::models::dspark::VerifyCostSchedule,
    pub(super) cold_verify_schedule: crate::models::dspark::VerifyCostSchedule,
    pub(super) active_rows: usize,
    pub(super) graph: bool,
    pub(super) verification:
        Option<crate::backend::gpu::ops::attention::verification::Verification>,
    pub(super) draft: crate::backend::gpu::engine::models::mtp::draft::Draft,
    pub(super) logits: CudaSlice<bf16>,
    pub(super) predictions: CudaSlice<u32>,
    pub(super) row_counts: CudaSlice<i32>,
    pub(super) checkpoint: Option<crate::backend::gpu::engine::mixer_state::StateCheckpoint>,
    pub(super) gdn_inputs: Vec<crate::backend::gpu::engine::mixer_state::GdnVerifyInput>,
}

#[derive(Clone, Copy)]
pub(super) enum SpecPhase {
    Draft,
    Verify(usize),
    Inject(usize),
}

impl SpecPhase {
    pub(super) fn rows(self, spec: &Spec) -> Result<usize> {
        match self {
            Self::Draft => Ok(spec.draft.config.block_size),
            Self::Verify(rows) | Self::Inject(rows) => Ok(rows),
        }
    }
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Draft => "draft",
            Self::Verify(_) => "verify",
            Self::Inject(_) => "inject",
        }
    }
}

impl Spec {
    pub(super) fn new(
        draft: crate::backend::gpu::engine::models::mtp::draft::Draft,
        engine: &Engine,
    ) -> Result<Self> {
        let max_verify_rows = if engine.model_spec.moe.is_some() {
            draft.config.target_rows(&engine.model_spec)?
        } else {
            draft.config.verify_rows()?
        };
        ensure!(
            max_verify_rows <= engine.work.ids.len(),
            "DSpark verify rows={max_verify_rows} exceed ids workspace length={}",
            engine.work.ids.len()
        );
        let rows = if engine.spec_budget.is_tree() {
            engine.spec_budget.rows()
        } else {
            max_verify_rows
        };
        ensure!(
            rows <= engine.workspace_rows && rows <= engine.capacity,
            "DSpark allocated rows={rows} workspace={} capacity={}",
            engine.workspace_rows,
            engine.capacity
        );
        let stream = &engine.device.stream;
        let counts: Vec<_> = (1..=rows).map(|row| row as i32).collect();
        let row_counts = stream.clone_htod(&counts)?;
        stream.synchronize()?;
        let checkpoint = engine
            .model_spec
            .moe
            .as_ref()
            .map(|_| {
                crate::backend::gpu::engine::mixer_state::StateCheckpoint::new(
                    &engine.state,
                    &engine.model_spec,
                    rows,
                    stream,
                )
            })
            .transpose()?;
        let gdn_inputs = if checkpoint.is_some() && !engine.state.gdn.is_empty() {
            let gdn_spec = crate::plan::op_contract::GdnSpec::from_model(&engine.model_spec)?;
            engine
                .state
                .gdn
                .iter()
                .map(|_| {
                    crate::backend::gpu::engine::mixer_state::GdnVerifyInput::new(
                        &gdn_spec,
                        rows - 1,
                        stream,
                    )
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let spec = Self {
            #[cfg(feature = "cuda")]
            staged: None,
            #[cfg(test)]
            forced_proposals: None,
            eos: Vec::new(),
            tree_verify_graph: None,
            tree_commit_graph: None,
            tree_draft_graph: None,
            tree: if engine.spec_budget.is_tree() {
                Some(crate::backend::gpu::ops::tree::State::new(
                    &engine.device,
                    &engine.config,
                    &engine.state.kv,
                    engine.capacity,
                    rows,
                )?)
            } else {
                None
            },
            tree_attention: None,
            max_verify_rows,
            non_expert_decode_bytes: 0,
            verify_schedule: crate::models::dspark::VerifyCostSchedule::UNCONSTRAINED,
            cold_verify_schedule: crate::models::dspark::VerifyCostSchedule::UNCONSTRAINED,
            active_rows: 0,
            graph: engine.spec_graph,
            draft_graph: None,
            verify_graph: None,
            moe_verify_graphs: std::collections::BTreeMap::new(),
            inject_graphs: (0..max_verify_rows).map(|_| None).collect(),
            verification: None,
            draft,
            logits: stream.alloc_zeros(rows * engine.config.vocab_size)?,
            predictions: stream.alloc_zeros(rows)?,
            row_counts,
            checkpoint,
            gdn_inputs,
        };
        if let Some(checkpoint) = &spec.checkpoint {
            let actual = checkpoint.bytes()
                + spec
                    .gdn_inputs
                    .iter()
                    .map(crate::backend::gpu::engine::mixer_state::GdnVerifyInput::bytes)
                    .sum::<usize>();
            let planned = spec.draft.config.target_state_bytes(&engine.model_spec)?;
            ensure!(
                actual == planned,
                "DSpark state allocation={actual} differs from planned={planned} rows={rows}"
            );
        }
        Ok(spec)
    }
    pub(super) fn graph_slot(&mut self, phase: SpecPhase) -> Result<&mut Option<CudaGraph>> {
        Ok(match phase {
            SpecPhase::Draft => &mut self.draft_graph,
            SpecPhase::Verify(_) => &mut self.verify_graph,
            SpecPhase::Inject(rows) => {
                let index = rows.checked_sub(1).context("inject Graph rows=0")?;
                let bound = self.inject_graphs.len();
                self.inject_graphs
                    .get_mut(index)
                    .with_context(|| format!("inject Graph rows={rows} exceeds bound={bound}"))?
            }
        })
    }
}

impl Engine {
    fn grow_rows(&mut self, rows: usize, chunk: usize) -> Result<()> {
        let old_rows = self.workspace_rows;
        let old_chunk = self.chunk;
        ensure!(rows >= old_rows, "workspace cannot shrink during load");
        ensure!(
            self.deepseek_engram.is_none() || rows == old_rows,
            "Engram workspace is fixed at setup"
        );
        if rows != old_rows {
            self.work
                .grow(&self.device.stream, &self.model_spec, rows)?;
            if let Some(hc) = &mut self.hc {
                hc.grow(&self.device.stream, rows)?;
            }
            if let Some(mixer) = &mut self.deepseek_mixer {
                mixer.grow(&self.device.stream, rows)?;
            }
            if let Some(ffn) = &mut self.deepseek_ffn {
                ffn.grow(&self.device.stream, rows, Some(self.blas.fp8_ops()?))?;
            }
            if let Some(spec) = &mut self.spec {
                spec.draft.grow(rows)?;
            }
            if let Some(capture) = &mut self.hidden_capture {
                capture.grow(rows, &self.device.stream)?;
            }
        }
        if rows != old_rows || chunk != old_chunk || self.flash.is_none() {
            self.flash = Some(Flash::new(
                self.device.stream.clone(),
                rows,
                self.config.num_attention_heads,
                self.config.num_key_value_heads,
                self.config.head_dim,
            )?);
        }
        self.workspace_rows = rows;
        self.chunk = chunk;
        Ok(())
    }

    pub(super) fn size_workspace(&mut self, requested_chunk: Option<usize>) -> Result<()> {
        self.device.finish_upload()?;
        self.device.stream.synchronize()?;
        let (free, total, _) = self.device.pool_memory()?;
        let draft_row_bytes = self
            .hidden_capture
            .as_ref()
            .map_or(0, |capture| capture.width * 2)
            + self
                .spec
                .as_ref()
                .map(|spec| spec.draft.config.workspace_row_bytes())
                .transpose()?
                .unwrap_or(0);
        let plan =
            crate::generate::prefill::Plan::new(crate::generate::prefill::WorkspaceRequest {
                capacity: self.capacity,
                requested: requested_chunk,
                free_after_resident: free,
                total,
                alignment: Flash::tile(self.config.head_dim)?,
                row_bytes: crate::generate::prefill::Plan::classic_row_bytes(
                    &self.config,
                    draft_row_bytes,
                ),
                fixed_transient_bytes: 0,
            })?;
        let rows = spec_workspace_rows(
            plan.chunk,
            self.workspace_spec_budget(),
            self.spec
                .as_ref()
                .map(|spec| spec.draft.config.verify_rows())
                .transpose()?
                .unwrap_or(1),
        );
        let required = rows
            .checked_mul(plan.row_bytes)
            .context("workspace byte count overflow")?;
        let available = free.saturating_sub(plan.reserve_bytes);
        ensure!(
            rows <= plan.row_limit,
            "workspace {rows} rows exceeds row budget {}: required={required} available={available}",
            plan.row_limit
        );
        eprintln!(
            "{}",
            serde_json::json!({"prefill_memory_plan":plan,"draft_allocated":self.spec.is_some()})
        );
        self.poisoned = true;
        self.grow_rows(rows, plan.chunk).with_context(|| {
            format!("allocate prefill workspace: required={required} available={available}")
        })?;
        self.prepare_workspace_prefill()?;
        self.poisoned = false;
        Ok(())
    }

    pub(crate) fn views(&mut self) -> Views<'_> {
        Views {
            device: &self.device,
            config: &self.config,
            weights: &self.weights,
            catalog: self.catalog.as_ref(),
            kv: &mut self.state.kv,
            work: &mut self.work,
            capacity: self.capacity,
            head_stride: self.capacity * self.config.head_dim,
            pos_stride: self.config.head_dim,
        }
    }

    pub fn device_info(&self) -> &crate::backend::setup::DeviceInfo {
        &self.device.info
    }

    pub fn reset(&mut self) -> Result<()> {
        self.check_moe_reset()?;
        self.invalidate_tree_verification();
        self.poisoned = true;
        {
            if let Some(slots) = self.moe_slots.as_mut()
                && slots.request_open
            {
                slots.end_request()?;
            }
            self.reset_mtp_epoch()?;
            self.device.stream.synchronize()?;
            if let Some(decode) = self.moe.as_mut() {
                decode.reset()?;
            }
            self.images = None;
            if let Some(recurrent) = self.recurrent.as_mut() {
                recurrent.reset(&self.device.stream, self.capacity)?;
            }
            self.reset_diffusion()?;
            self.reset_qwen_positions()?;
        }
        self.state.reset(&self.device.stream)?;
        self.reset_glm_mtp_state()?;
        if self.deepseek_ffn.is_some()
            && let Some(slots) = self.moe_slots.as_mut()
        {
            slots.begin_staging_request()?;
        }
        if let Some(engram) = &mut self.deepseek_engram {
            engram.reset();
        }
        #[cfg(test)]
        if let Some(calls) = self.qwen.as_ref().and_then(|q| q.glm_calls.as_ref()) {
            calls.borrow_mut().fill([0; 10]);
        }
        if let Some(spec) = self.spec.as_mut() {
            spec.active_rows = 0;
            spec.verify_schedule = spec.cold_verify_schedule;
        }
        self.position = 0;
        self.logits_cache.invalidate();
        self.committed_prefix_ids.clear();
        self.pending_token = None;
        self.resident_ids_len = 0;
        self.last_input_kind = None;
        self.device
            .stream
            .memcpy_htod(&[0i32], &mut self.work.position)?;
        self.device
            .stream
            .memcpy_htod(&[1i32], &mut self.work.length)?;
        self.poisoned = false;
        Ok(())
    }

    pub fn rewind(&mut self, position: usize, token: u32) -> Result<()> {
        let moved = position != self.position;
        self.rewind_cursor(position, token)?;
        if moved {
            self.logits_cache.invalidate();
        }
        Ok(())
    }

    pub(super) fn rewind_cursor(&mut self, position: usize, token: u32) -> Result<()> {
        ensure!(!self.poisoned, "cannot rewind a poisoned engine");
        ensure!(
            matches!(
                self.model_spec.architecture,
                crate::model_spec::Architecture::Llama | crate::model_spec::Architecture::Qwen3
            ) && self.recurrent.is_none()
                && self.qwen.is_none(),
            "scalar rewind requires a dense causal KV cache"
        );
        ensure!(
            position <= self.position,
            "rewind position exceeds current cache length"
        );
        ensure!(
            (token as usize) < self.config.vocab_size,
            "rewind token outside vocabulary"
        );
        let cursor = i32::try_from(position)?;
        let length = cursor.checked_add(1).context("rewind length overflow")?;
        self.invalidate_tree_verification();
        self.poisoned = true;
        let stream = &self.device.stream;
        stream.synchronize()?;
        stream.memcpy_htod(&[cursor], &mut self.work.position)?;
        stream.memcpy_htod(&[length], &mut self.work.length)?;
        stream.memcpy_htod(&[token], &mut self.work.token)?;
        stream.synchronize()?;
        self.committed_prefix_ids.truncate(position);
        self.pending_token = Some(token);
        self.position = position;
        self.poisoned = false;
        Ok(())
    }

    pub fn weight_bytes(&self) -> usize {
        let extra = self.qwen.as_ref().map_or(0, qwen::Runtime::vision_bytes);
        if let Some(bytes) = self.dense_checkpoint_bytes() {
            return bytes + extra;
        }
        self.weights.bytes + extra
    }

    pub fn decode_weight_bytes(&self) -> usize {
        if let Some(bytes) = self.dense_checkpoint_bytes() {
            return bytes
                - self
                    .weights
                    .embed
                    .as_ref()
                    .map_or(0, |embed| embed.len() * size_of::<bf16>());
        }
        if self.recurrent.is_some() {
            return self
                .weights
                .layers
                .iter()
                .map(|l| (l.qkv.len() + l.o.len() + l.gu.len() + l.down.len()) * 2)
                .sum::<usize>()
                * 4
                + (self.weights.head.len() + 2 * self.config.hidden_size) * 2;
        }
        self.weights.bytes - self.weights.embedding().len() * size_of::<bf16>()
            + self.config.hidden_size * size_of::<bf16>()
    }

    #[cfg(feature = "cuda")]
    pub fn kv_read_bytes(&self, tokens: usize) -> usize {
        self.state
            .kv
            .iter()
            .map(|kv| {
                let Some(_) = &kv.compact else {
                    return tokens * self.config.kv_dim() * 4;
                };
                let sealed = crate::generate::kv::sealed_until(tokens);
                let coded = sealed.saturating_sub(crate::generate::kv::SINK_TOKENS);
                let stats = sealed / crate::generate::kv::GROUP_TOKENS * 4 * 256 * 2 * 4
                    + coded * 4 * 2 * 4;
                coded * 4 * 256 * 2 + (tokens - coded) * 4 * 256 * 4 + stats + 16
            })
            .sum()
    }

    pub fn token(&self) -> Result<u32> {
        Ok(self.device.stream.clone_dtoh(&self.work.token)?[0])
    }

    pub fn set_token(&mut self, token: u32) -> Result<()> {
        ensure!(
            (token as usize) < self.config.vocab_size,
            "token outside vocabulary"
        );
        self.invalidate_tree_verification();
        self.device
            .stream
            .memcpy_htod(&[token], &mut self.work.token)?;
        self.pending_token = Some(token);
        Ok(())
    }

    pub fn decode_logits(&self) -> Result<Vec<f32>> {
        if let Some(values) = self.diffusion_logit_values() {
            return values;
        }
        self.logits_cache.read()?;
        if let Some(logits) = &self.logits_f32 {
            return self
                .device
                .stream
                .clone_dtoh(logits)
                .context("read FP32 logits");
        }
        if self.qwen.is_some() {
            return self.read_decode_logits_f32();
        }
        let words = self
            .device
            .stream
            .clone_dtoh(&self.work.logits.slice(..self.config.vocab_size))?;
        Ok(super::dispatch::media_feature_values(
            &words,
            self.device.info.arch.fp16_stored_half(),
        ))
    }
}

pub(super) fn finite_sample_words(words: &[bf16], fp16: bool) -> Result<usize> {
    let finite = if fp16 {
        words
            .iter()
            .all(|word| half::f16::from_bits(word.to_bits()).is_finite())
    } else {
        words.iter().all(|word| word.is_finite())
    };
    ensure!(finite, "nonfinite logits in benchmark samples");
    Ok(words.len())
}

impl Drop for Engine {
    fn drop(&mut self) {
        if let Err(error) = self.device.stream.synchronize() {
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr().lock(),
                "model stream synchronization failed during drop: {error}"
            );
        }
    }
}

impl Engine {
    pub fn position(&self) -> usize {
        self.position
    }
}

impl Engine {
    pub fn kv_snapshot(&self, start: usize, rows: usize) -> Result<Vec<f32>> {
        let end = start
            .checked_add(rows)
            .context("KV snapshot range overflow")?;
        snapshot_attention_kv(
            &self.device.stream,
            &self.state,
            &self.model_spec,
            self.position,
            start..end,
            self.device.info.arch.fp16_stored_half(),
        )
    }
}

pub(super) fn snapshot_attention_kv(
    stream: &Arc<CudaStream>,
    state: &crate::backend::gpu::engine::mixer_state::StateStore,
    spec: &crate::model_spec::ModelSpec,
    position: usize,
    span: std::ops::Range<usize>,
    fp16: bool,
) -> Result<Vec<f32>> {
    ensure!(
        span.start <= span.end && span.end <= position,
        "KV snapshot exceeds valid prefix"
    );
    if span.is_empty() {
        return Ok(Vec::new());
    }
    let mut publishers = Vec::new();
    for plan in &spec.layers {
        if plan.mixer != crate::model_spec::Mixer::FullAttention
            || plan.geometry.as_ref().is_some_and(|g| g.kv_reader)
        {
            continue;
        }
        let index = plan.state_index as usize;
        let kv = state
            .kv
            .get(index)
            .context("layer has no dense attention KV publisher")?;
        let ring = state.kv_ring(index)?;
        let dim = plan.geometry.as_ref().map_or(spec.head_dim, |g| g.head_dim) as usize;
        let heads = plan
            .geometry
            .as_ref()
            .and_then(|g| g.kv_heads)
            .unwrap_or(spec.kv_heads) as usize;
        let elements = heads
            .checked_mul(ring)
            .and_then(|n| n.checked_mul(dim))
            .context("KV snapshot storage extent overflow")?;
        ensure!(
            ring > 0 && kv.k.len() == elements && kv.v.len() == elements,
            "KV publisher storage extent mismatch"
        );
        ensure!(
            kv.compact.is_some() || span.start >= position.saturating_sub(ring),
            "requested KV rows were evicted"
        );
        publishers.push((kv, ring, heads, dim));
    }
    ensure!(
        !publishers.is_empty(),
        "model has no dense attention KV publishers"
    );
    let widen = |word: bf16| {
        if fp16 {
            half::f16::from_bits(word.to_bits()).to_f32()
        } else {
            word.to_f32()
        }
    };
    let mut output = Vec::new();
    for (layer, ring, heads, dim) in publishers {
        if let Some(compact) = &layer.compact {
            let cursor = stream.clone_dtoh(&compact.cursor)?;
            let sealed = crate::generate::kv::sealed_until(position);
            ensure!(
                cursor == [i32::try_from(position)?, i32::try_from(sealed)?, 0, 0],
                "KV snapshot requires a committed compact cache"
            );
            let capacity = compact.layout.capacity;
            for (buffer, codes, stats, is_k) in [
                (&layer.k, &compact.k_code, &compact.k_stats, true),
                (&layer.v, &compact.v_code, &compact.v_stats, false),
            ] {
                for head in 0..heads {
                    for pos in span.clone() {
                        if pos < crate::generate::kv::SINK_TOKENS || pos >= sealed {
                            let lo =
                                (head * ring + crate::generate::kv::ring_slot(pos, ring)?) * dim;
                            output.extend(
                                stream
                                    .clone_dtoh(&buffer.slice(lo..lo + dim))?
                                    .into_iter()
                                    .map(widen),
                            );
                        } else {
                            let lo = (head * capacity + pos) * dim;
                            let code = stream.clone_dtoh(&codes.slice(lo..lo + dim))?;
                            let (lo, count) = if is_k {
                                (
                                    (head * capacity.div_ceil(crate::generate::kv::GROUP_TOKENS)
                                        + pos / crate::generate::kv::GROUP_TOKENS)
                                        * dim
                                        * 2,
                                    dim * 2,
                                )
                            } else {
                                ((head * capacity + pos) * 2, 2)
                            };
                            let statistic = stream.clone_dtoh(&stats.slice(lo..lo + count))?;
                            for (d, byte) in code.into_iter().enumerate() {
                                let i = if is_k { 2 * d } else { 0 };
                                let value = f32::from(byte) * statistic[i + 1] + statistic[i];
                                output.push(if fp16 {
                                    half::f16::from_f32(value).to_f32()
                                } else {
                                    bf16::from_f32(value).to_f32()
                                });
                            }
                        }
                    }
                }
            }
        } else {
            for buffer in [&layer.k, &layer.v] {
                for head in 0..heads {
                    let mut pos = span.start;
                    while pos < span.end {
                        let slot = pos % ring;
                        let take = (span.end - pos).min(ring - slot);
                        let lo = (head * ring + slot) * dim;
                        output.extend(
                            stream
                                .clone_dtoh(&buffer.slice(lo..lo + take * dim))?
                                .into_iter()
                                .map(widen),
                        );
                        pos += take;
                    }
                }
            }
        }
    }
    Ok(output)
}
