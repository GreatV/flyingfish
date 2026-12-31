use super::Engine;
use super::capture::Graph;
#[cfg(all(test, feature = "cuda"))]
use super::models::deepseek;
use super::models::qwen;
use super::state::SpecPhase;
use super::state::finite_sample_words;
use crate::backend::Event;
use crate::backend::Head;
use crate::backend::Logits;
use crate::backend::Settings;
use crate::backend::SpecBudget;
use crate::backend::Target;
use crate::backend::TreeBuilder;
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::CudaStream;
#[cfg(feature = "cuda")]
use crate::backend::gpu::Device;
use crate::backend::gpu::DevicePtr;
use crate::backend::gpu::PushKernelArg;
use crate::backend::gpu::ops::attention::decode::Attention;
use crate::backend::gpu::ops::attention::verification::Shape;
use crate::backend::gpu::ops::common::flat;
use crate::backend::gpu::ops::common::grid;
use crate::format::trace::Trace;
use crate::generate::prefix_state::PrefixLastInputKind;
use crate::model_spec::config::Config;
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::{path::Path, sync::Arc, time::Instant};

#[cfg(test)]
mod gemma_probes;
mod generation;
mod tree;

pub(in crate::backend::gpu) use generation::bucketed_prefill_rows;

#[derive(Clone, Copy)]
pub(super) enum ClassicProjection {
    Qkv,
    Output,
    GateUp,
    Down,
}

pub(super) enum ClassicNorm {
    Input,
    Post,
    NextInput,
}

pub(super) fn media_feature_values(words: &[bf16], fp16: bool) -> Vec<f32> {
    if fp16 {
        words
            .iter()
            .map(|word| half::f16::from_bits(word.to_bits()).to_f32())
            .collect()
    } else {
        words.iter().copied().map(bf16::to_f32).collect()
    }
}

pub(super) fn trace_value_words(
    target: &mut Target<'_>,
    name: &str,
    words: &[bf16],
    (rows, width): (usize, usize),
    physical_half: bool,
) -> Result<()> {
    ensure!(target.skip < rows, "trace selection is empty");
    let expected = (rows - target.skip)
        .checked_mul(width)
        .context("trace selection overflow")?;
    ensure!(
        words.len() == expected,
        "trace word count {} differs from selected {}x{}",
        words.len(),
        rows - target.skip,
        width
    );
    target.trace.add(
        format!("{}.{name}", target.prefix),
        vec![1, rows - target.skip, width],
        media_feature_values(words, physical_half),
    )
}

pub(super) fn trace_value_half(
    trace: &mut Option<Target<'_>>,
    stream: &Arc<CudaStream>,
    name: &str,
    data: &CudaSlice<bf16>,
    (rows, width): (usize, usize),
    physical_half: bool,
) -> Result<()> {
    if let Some(t) = trace.as_mut() {
        ensure!(t.skip < rows, "trace selection is empty");
        let words = stream.clone_dtoh(&data.slice(t.skip * width..rows * width))?;
        trace_value_words(t, name, &words, (rows, width), physical_half)?;
    }
    Ok(())
}

pub(super) fn trace_value(
    trace: &mut Option<Target<'_>>,
    stream: &Arc<CudaStream>,
    name: &str,
    data: &CudaSlice<bf16>,
    rows: usize,
    width: usize,
) -> Result<()> {
    trace_value_half(trace, stream, name, data, (rows, width), false)
}

pub(in crate::backend::gpu) fn spec_workspace_rows(
    chunk: usize,
    budget: Option<SpecBudget>,
    verify_rows: usize,
) -> usize {
    budget
        .map_or(chunk, |budget| budget.workspace_rows(chunk))
        .max(verify_rows)
}

#[derive(Clone, Copy)]
pub(super) enum SetupMode {
    Ready,
    Media {
        // Indexed by the device's fp16_stored_half() result.
        reserved_bytes: [usize; 2],
    },
    Prepare,
    #[cfg(feature = "cuda")]
    Mtp {
        verify_rows: usize,
    },
    /// The conversation of a Haru checkpoint beside its backbone.
    #[cfg(feature = "cuda")]
    Haru,
    /// Layer-exit encoding stopping after `last`: `visits == 1` streams all active layers from disk.
    #[cfg(feature = "cuda")]
    LayerExit {
        last: usize,
        visits: usize,
        media_reserved: Option<[usize; 2]>,
    },
}

impl SetupMode {
    pub(super) fn writes(self) -> bool {
        match self {
            Self::Ready | Self::Media { .. } => false,
            Self::Prepare => true,
            #[cfg(feature = "cuda")]
            Self::Mtp { .. } => true,
            #[cfg(feature = "cuda")]
            Self::Haru | Self::LayerExit { .. } => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LoadDispatch {
    Qwen,
    Llama,
    Recurrent,
    Deepseek,
    Canvas,
}

pub(super) fn load_dispatch(architecture: crate::model_spec::Architecture) -> Result<LoadDispatch> {
    use crate::model_spec::Architecture;
    Ok(match architecture {
        Architecture::Qwen3 => anyhow::bail!("Qwen3 AR execution is not bound"),
        Architecture::Qwen3Vl => anyhow::bail!("Qwen3-VL runs only as the MiniMax-H3 conditioner"),
        Architecture::Clover => LoadDispatch::Canvas,
        Architecture::Qwen35Text => LoadDispatch::Qwen,
        Architecture::Llama => LoadDispatch::Llama,
        Architecture::MiniCpmV47 => LoadDispatch::Qwen,
        Architecture::Flint => LoadDispatch::Qwen,
        Architecture::LoopVl => LoadDispatch::Recurrent,
        Architecture::DeepseekV41 => LoadDispatch::Deepseek,
        Architecture::Glm5Next => LoadDispatch::Qwen,
        Architecture::Gemma4 => LoadDispatch::Qwen,
        Architecture::EmbeddingGemma2 => LoadDispatch::Qwen,
        Architecture::DiffusionGemma => LoadDispatch::Canvas,
    })
}

impl Engine {
    pub fn load_multimodal(
        dir: &Path,
        ordinal: usize,
        capacity: usize,
        requested_chunk: Option<usize>,
        settings: Settings,
        input: &crate::media::vision_input::MultimodalInput<'_>,
    ) -> Result<Self> {
        let spec = crate::model_spec::ModelSpec::read(dir)?;
        ensure!(
            matches!(load_dispatch(spec.architecture)?, LoadDispatch::Qwen)
                && spec.moe.is_none()
                && spec.linear_format == crate::model_spec::LinearFormat::Bf16,
            "media-aware dense placement requires a BF16 dense Qwen-family runtime"
        );
        Self::check_media_architecture(spec.architecture)?;
        let plan = input.validate(&spec, capacity)?;
        if let Some(chunk) = requested_chunk
            && spec.architecture == crate::model_spec::Architecture::Gemma4
            && spec.per_layer_input.is_none()
        {
            ensure!(
                plan.slots().iter().all(|s| s.tokens.len() <= chunk),
                "requested prefill chunk cannot fit a complete image block"
            );
        }
        let (audio, vision, request) =
            Self::multimodal_request_bytes(&spec, input, &plan, capacity, true)?;
        let checkpoint = crate::format::checkpoint::MappedCheckpoint::open(dir)?;
        let mut reserved_bytes = request;
        for (present, policy) in [
            (audio != 0, crate::format::checkpoint::LoadPolicy::AudioOnly),
            (
                vision != 0,
                crate::format::checkpoint::LoadPolicy::VisionOnly,
            ),
        ] {
            if present {
                let weights = checkpoint.manifest(&spec, policy)?.resident_bytes;
                for bytes in &mut reserved_bytes {
                    *bytes = bytes
                        .checked_add(weights)
                        .and_then(|n| n.checked_add(1024 * 1024))
                        .context("media setup reservation overflow")?;
                }
            }
        }
        Self::load_kind_for(
            dir,
            ordinal,
            capacity,
            requested_chunk,
            settings,
            SetupMode::Media { reserved_bytes },
        )
    }

    #[cfg(feature = "cuda")]
    pub fn load_layer_exit(
        dir: &Path,
        ordinal: usize,
        capacity: usize,
        (last, calls): (usize, usize),
        settings: Settings,
        input: Option<&crate::media::vision_input::MultimodalInput<'_>>,
    ) -> Result<Self> {
        let spec = crate::model_spec::ModelSpec::read(dir)?;
        ensure!(
            matches!(load_dispatch(spec.architecture)?, LoadDispatch::Qwen)
                && spec.moe.is_none()
                && spec.linear_format == crate::model_spec::LinearFormat::Bf16,
            "layer-exit dense placement requires a BF16 dense Qwen-family runtime"
        );
        ensure!(
            capacity > 0 && last < spec.layers.len() && calls > 0,
            "invalid layer exit ({last}, calls={calls}, capacity={capacity}) for {} layers",
            spec.layers.len()
        );
        let chunk = capacity.min(1024);
        let visits = calls
            .checked_mul(capacity.div_ceil(chunk))
            .context("layer-exit visit overflow")?;
        let media_reserved = if let Some(input) = input
            && !input.grids.is_empty()
        {
            Self::check_media_architecture(spec.architecture)?;
            let req = crate::backend::gpu::models::vision::LayerNormTower::per_image_request_bytes(
                &spec, input, capacity,
            )?;
            let weights = crate::format::checkpoint::MappedCheckpoint::open(dir)?
                .manifest(&spec, crate::format::checkpoint::LoadPolicy::VisionOnly)?
                .resident_bytes;
            let reserved = req
                .checked_add(weights)
                .and_then(|n| n.checked_add(1024 * 1024))
                .context("per-image media setup reservation overflow")?;
            Some([reserved, reserved])
        } else {
            None
        };
        Self::load_kind_for(
            dir,
            ordinal,
            capacity,
            Some(chunk),
            settings,
            SetupMode::LayerExit {
                last,
                visits,
                media_reserved,
            },
        )
    }

    pub fn load(
        dir: &Path,
        ordinal: usize,
        capacity: usize,
        requested_chunk: Option<usize>,
        settings: Settings,
    ) -> Result<Self> {
        Self::load_kind(dir, ordinal, capacity, requested_chunk, settings, false)
    }

    /// The engine of a Haru checkpoint with its conversation bound: the codec, the projectors
    /// and the head beside the backbone. Their plans bind inside the load, before the choices
    /// freeze, and the decode step's segments capture with the audio streams.
    #[cfg(feature = "cuda")]
    pub fn load_haru(
        dir: &Path,
        ordinal: usize,
        capacity: usize,
        requested_chunk: Option<usize>,
        settings: Settings,
    ) -> Result<Self> {
        Self::load_kind_for(
            dir,
            ordinal,
            capacity,
            requested_chunk,
            settings,
            SetupMode::Haru,
        )
    }

    #[cfg(feature = "cuda")]
    pub fn calibrate(
        dir: &Path,
        ordinal: usize,
        capacity: usize,
        chunk: Option<usize>,
        settings: Settings,
    ) -> Result<Option<Self>> {
        let started = Instant::now();
        let spec = crate::model_spec::ModelSpec::read(dir)?;
        if spec.moe.is_some() && settings.draft_model.is_none() {
            let geometry = crate::experts::catalogue::ExpertGeometry::from_model(&spec)?;
            let runtime = crate::backend::gpu::calibrate::runtime_dir(
                settings
                    .runtime_dir
                    .as_deref()
                    .context("expert calibration requires a runtime directory")?,
                dir,
                true,
            )?;
            let closure = crate::backend::gpu::calibrate::closure::Closure::new(
                true,
                format!(
                    "{:?} --model {dir:?} --device {ordinal} --runtime-dir {runtime:?} calibrate",
                    std::env::current_exe()?,
                ),
            );
            let device = Device::new(ordinal)?;
            let measured = crate::backend::gpu::calibrate::load_experts(
                &device,
                &runtime,
                geometry,
                spec.expert_format.context("MoE expert_format missing")?,
                crate::backend::cpu::expert_ffn::Form::Lane8,
                &closure,
            )?;
            let budget = crate::experts::plan::admission_budget(
                &geometry,
                &measured.service,
                measured.h2d_bytes_per_second,
                measured.d2h_bytes_per_second,
                measured.copy_engines,
            )?;
            eprintln!(
                "{}",
                serde_json::json!({"expert_setup_calibrated":{"budget_bytes_per_token":budget,"hard_step_cap":crate::experts::plan::Admission { budget_bytes_per_token: budget }.hard_cap(crate::experts::catalogue::ExpertLayout::new(spec.expert_format.context("MoE expert_format missing")?, &geometry)?.slot_bytes())?}})
            );
            if spec.architecture != crate::model_spec::Architecture::Flint {
                return Ok(None);
            }
        }
        let mut engine = Self::load_kind(dir, ordinal, capacity, chunk, settings, true)?;
        if spec.architecture != crate::model_spec::Architecture::Flint {
            return Ok(None);
        }
        engine.finish_flint_calibration(dir, started)?;
        Ok(Some(engine))
    }

    pub(super) fn finish_flint_calibration(&mut self, dir: &Path, started: Instant) -> Result<()> {
        self.finish_flint_profile(dir)?;
        self.reset()?;
        self.prepare_graphs()?;
        self.closure.expect_captures(self.graphs.len())?;
        self.check_graphs()?;
        self.reset()?;
        self.closure.ready(started)
    }

    pub(super) fn load_kind(
        dir: &Path,
        ordinal: usize,
        capacity: usize,
        requested_chunk: Option<usize>,
        settings: Settings,
        write: bool,
    ) -> Result<Self> {
        Self::load_kind_for(
            dir,
            ordinal,
            capacity,
            requested_chunk,
            settings,
            if write {
                SetupMode::Prepare
            } else {
                SetupMode::Ready
            },
        )
    }

    pub(super) fn prepare_prefill_plans(&mut self) -> Result<()> {
        let Some(qwen) = &self.qwen else {
            return self.prepare(self.chunk);
        };
        let buckets = qwen.nvfp4_buckets;
        let workspace = u32::try_from(self.workspace_rows)?;
        let mut bound = 0;
        while bound < workspace {
            bound = qwen::prefill_bound(bound + 1, workspace, buckets)?;
            self.prepare(bound as usize)?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(super) fn ensure_decode(&mut self) -> Result<()> {
        if self.model_spec.architecture == crate::model_spec::Architecture::DeepseekV41 {
            return self
                .deepseek_mixer
                .as_ref()
                .context("DeepSeek-V4.1 decode native mixer is not bound")?
                .check_decode_ready();
        }
        if self.qwen.is_some()
            && self.model_spec.architecture != crate::model_spec::Architecture::Flint
        {
            return Ok(());
        }
        if self.decode.is_some() {
            return Ok(());
        }
        let calibrated = crate::backend::gpu::calibrate::load(
            &self.device,
            &self.ops,
            &self.config,
            &self.runtime,
            self.capacity,
            &self.closure,
        )
        .context("attention setup calibration")?;
        let setup = crate::backend::setup::Setup::select(
            self.device.info.clone(),
            &self.config,
            self.capacity,
            |_info, capacity| calibrated.choose(capacity),
        )?;
        eprintln!(
            "{}",
            serde_json::json!({"backend_setup":{"rows":1,"device":setup.device,"selection":setup.selection,"attention":setup.attention,"calibration":calibrated}})
        );
        let decode = Attention::new(
            &self.device.ctx,
            &self.device.stream,
            &self.config,
            self.capacity,
            setup.attention,
        )?;
        self.decode = Some(decode);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(super) fn bind_recorded_decode(&mut self) -> Result<()> {
        if self.decode.is_some() {
            return Ok(());
        }
        let calibrated = crate::backend::gpu::calibrate::load_recorded(
            &self.device,
            &self.runtime,
            self.capacity,
            crate::backend::gpu::calibrate::head_geometry(&self.config),
        )?;
        let setup = crate::backend::setup::Setup::select(
            self.device.info.clone(),
            &self.config,
            self.capacity,
            |_info, capacity| calibrated.choose(capacity),
        )?;
        self.decode = Some(Attention::new(
            &self.device.ctx,
            &self.device.stream,
            &self.config,
            self.capacity,
            setup.attention,
        )?);
        Ok(())
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    #[cfg(feature = "cuda")]
    pub(super) fn prepare(&mut self, rows: usize) -> Result<()> {
        if self.deepseek_ffn.is_some() {
            ensure!(
                (1..=self.workspace_rows).contains(&rows),
                "native prepare row extent"
            );
            return self.ensure_decode();
        }
        if self.qwen.is_some() {
            return self.prepare_qwen(rows);
        }
        let c = &self.config;
        for (o, i) in [
            (c.qkv_dim(), c.hidden_size),
            (c.hidden_size, c.hidden_size),
            (2 * c.intermediate_size, c.hidden_size),
            (c.hidden_size, c.intermediate_size),
        ] {
            self.blas.prepare(rows, o, i)?;
        }
        Ok(())
    }

    pub(super) fn snapshot(
        &self,
        trace: &mut Trace,
        name: String,
        data: &CudaSlice<bf16>,
        skip: usize,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        let values = self
            .device
            .stream
            .clone_dtoh(&data.slice(skip * width..rows * width))?;
        trace.add(
            name,
            vec![1, rows - skip, width],
            media_feature_values(&values, self.device.info.arch.fp16_stored_half()),
        )
    }

    pub(super) fn forward(
        &mut self,
        rows: usize,
        use_token: bool,
        head: bool,
        trace: Option<Target<'_>>,
    ) -> Result<()> {
        let step = crate::backend::Step {
            rows,
            input: if use_token {
                crate::backend::Input::Token
            } else {
                crate::backend::Input::Ids
            },
            head: if head { Head::Last } else { Head::None },
            mask: crate::backend::Mask::Causal,
        };
        self.run_step(step, trace)
    }

    pub(super) fn check_step(&self, step: crate::backend::Step<'_>) -> Result<()> {
        ensure!(
            self.recurrent.is_none(),
            "recurrent execution requires the prefix/decode program"
        );
        if self.qwen.is_some() {
            ensure!(
                matches!(step.mask, crate::backend::Mask::Causal)
                    && (step.head == Head::None || self.weights.norm.is_some())
                    && (step.head != Head::All
                        || self.model_spec.moe.is_some()
                        || self.model_spec.architecture == crate::model_spec::Architecture::Gemma4),
                "hybrid forward requires causal mask and a bound MoE chain for head={:?}",
                step.head
            );
        }
        let linear_rows = if matches!(step.mask, crate::backend::Mask::Tree { .. }) {
            self.spec_budget.rows()
        } else {
            step.rows
        };
        let available_rows = self
            .workspace_rows
            .min(self.capacity.saturating_sub(self.position));
        step.check(available_rows, linear_rows, &self.forward_rows)?;
        ensure!(
            !self.poisoned,
            "tree transaction failed; reset/reload is required"
        );
        ensure!(
            !(self.spec_budget.is_tree()
                && step.head == Head::All
                && matches!(step.mask, crate::backend::Mask::Causal)),
            "causal all-row verification requires a chain spec budget"
        );
        if step.input == crate::backend::Input::Ids
            && step.head == Head::All
            && matches!(step.mask, crate::backend::Mask::Causal)
            && self.model_spec.architecture != crate::model_spec::Architecture::Gemma4
        {
            let spec = self
                .spec
                .as_ref()
                .context("causal verification requires draft geometry")?;
            let valid = if spec.draft.config.staged.is_some() {
                (1..=spec.max_verify_rows).contains(&step.rows)
            } else if self.model_spec.moe.is_some() {
                (crate::models::dspark::MIN_MOE_VERIFY_ROWS..=spec.max_verify_rows)
                    .contains(&step.rows)
            } else {
                step.rows == spec.max_verify_rows
            };
            ensure!(
                valid,
                "causal all-row verification rows={} differs from the loaded chain geometry",
                step.rows
            );
        }
        Ok(())
    }

    pub(super) fn prepare_step(&mut self, step: crate::backend::Step<'_>) -> Result<()> {
        self.check_step(step)?;
        let rows = if matches!(step.mask, crate::backend::Mask::Tree { .. }) {
            self.spec_budget.rows()
        } else {
            step.rows
        };
        if step.input == crate::backend::Input::Ids {
            self.prepare_prefill_rows(rows)?;
        } else {
            self.prepare(rows)?;
        }
        // HIP Gemma prefill heads execute at the bucket bound by prepare_prefill_rows.
        if step.head == Head::All
            && self.deepseek_ffn.is_none()
            && !self.uses_bucketed_prefill_head(step.input)
        {
            self.blas
                .prepare(rows, self.config.vocab_size, self.config.hidden_size)?;
        }
        Ok(())
    }

    pub fn run_step(
        &mut self,
        step: crate::backend::Step<'_>,
        trace: Option<Target<'_>>,
    ) -> Result<()> {
        self.invalidate_tree_verification();
        let previous = self.qwen_device_prefix;
        if self.qwen.is_some()
            && step.head == Head::All
            && self.model_spec.architecture != crate::model_spec::Architecture::Gemma4
        {
            self.qwen_device_prefix = true;
        }
        let result = self.run_step_inner(step, trace);
        self.qwen_device_prefix = previous;
        if result.is_err() && self.poison_on_step_error() {
            self.poisoned = true;
        }
        result
    }

    fn run_step_inner(
        &mut self,
        step: crate::backend::Step<'_>,
        mut trace: Option<Target<'_>>,
    ) -> Result<()> {
        self.prepare_step(step)?;
        if matches!(step.mask, crate::backend::Mask::Tree { .. }) {
            self.prepare_tree(step)?;
        }
        if step.input == crate::backend::Input::Token {
            self.ensure_decode()?;
        } else if step.head == Head::All && matches!(step.mask, crate::backend::Mask::Causal) {
            {
                if self.model_spec.architecture != crate::model_spec::Architecture::Gemma4 {
                    ensure!(
                        step.rows <= crate::plan::linear::MAX_SKINNY_ROWS,
                        "chain verification rows={} exceeds skinny bound={}",
                        step.rows,
                        crate::plan::linear::MAX_SKINNY_ROWS
                    );
                    self.ensure_verification()?;
                }
                if self.qwen.is_some() {
                    self.state.set_sequence(
                        &self.device.stream,
                        self.position as u32,
                        step.rows as u32,
                        self.workspace_rows as u32,
                    )?;
                }
            }
        }
        if let Some(slots) = self.moe_slots.as_mut() {
            if self.model_spec.architecture == crate::model_spec::Architecture::Glm5Next
                && !slots.request_open
            {
                slots.begin_staging_request()?;
            }
            slots.begin_token()?;
        }
        let batch = crate::backend::gpu::ops::common::begin_fp16_batch(
            self.device.info.arch.fp16_stored_half(),
            &self.device.stream,
        )?;
        let executed = (|| {
            self.run_operator(crate::backend::Operator::Embed, 0, step, &mut trace)?;
            if self.model_spec.architecture == crate::model_spec::Architecture::Glm5Next {
                self.hc
                    .as_mut()
                    .context("GLM-5.3 mHC runtime is not bound")?
                    .begin_embedded(&self.device.stream, step.rows, &self.work.x)?;
            }
            for i in 0..self.config.num_hidden_layers {
                self.run_layer(i, step, &mut trace)?;
            }
            self.run_operator(crate::backend::Operator::Head, 0, step, &mut trace)?;
            batch.finish()
        })();
        let completed = if let Some(slots) = self.moe_slots.as_mut() {
            slots.finish_token()
        } else {
            Ok(())
        };
        executed?;
        completed?;
        if step.head == Head::None {
            self.logits_cache.invalidate();
        } else {
            self.logits_cache.mark_valid();
        }
        Ok(())
    }

    /// Host-side validation for the tree step; the Embed operator writes the tree metadata.
    fn prepare_tree(&mut self, step: crate::backend::Step<'_>) -> Result<()> {
        self.spec_budget
            .check_tree(step, self.position, self.capacity)?;
        let spec = self
            .spec
            .as_ref()
            .context("tree verification requires enabled draft state")?;
        ensure!(
            spec.predictions.len() >= step.rows,
            "tree predictions exceed allocated workspace"
        );
        let tree = spec.tree.as_ref().context("tree State is not enabled")?;
        ensure!(
            tree.rows() == step.rows && tree.budget() == self.spec_budget.rows(),
            "tree metadata rows/budget do not match forward"
        );
        self.views().check(step.rows)?;
        self.ensure_tree_attention()?;
        Ok(())
    }

    fn run_attention(&mut self, layer: usize, step: crate::backend::Step<'_>) -> Result<()> {
        if matches!(step.mask, crate::backend::Mask::Tree { .. }) {
            let spec = self
                .spec
                .as_mut()
                .context("tree attention requires draft State")?;
            let tree = spec.tree.as_ref().context("tree State is not enabled")?;
            let kv = &self.state.kv[layer];
            return spec
                .tree_attention
                .as_mut()
                .context("tree attention is not calibrated")?
                .run_tree(
                    crate::backend::gpu::ops::attention::verification::Query {
                        qkv: &self.work.qkv,
                        k: &kv.k,
                        v: &kv.v,
                        out: &mut self.work.attn,
                        prefix: tree.prefix(),
                        shape: Shape {
                            rows: tree.budget(),
                            start: self.position,
                            q_heads: self.config.num_attention_heads,
                            kv_heads: self.config.num_key_value_heads,
                            capacity: self.capacity,
                            head_dim: self.config.head_dim,
                            causal: false,
                            window_left: None,
                        },
                    },
                    tree.ancestors(),
                );
        }
        if step.input == crate::backend::Input::Token {
            self.ensure_decode()?;
        }
        let w = &mut self.work;
        let kv = &self.state.kv[layer];
        let c = &self.config;
        if step.input == crate::backend::Input::Token {
            self.decode
                .as_mut()
                .context("decode attention has not been initialized")?
                .run(
                    &self.device.stream,
                    &w.qkv,
                    &kv.k,
                    &kv.v,
                    &mut w.attn,
                    &w.length,
                )
        } else {
            let shape = Shape {
                rows: step.rows,
                start: self.position,
                q_heads: c.num_attention_heads,
                kv_heads: c.num_key_value_heads,
                capacity: self.capacity,
                head_dim: c.head_dim,
                causal: true,
                window_left: None,
            };
            if step.head == Head::All {
                return self
                    .spec
                    .as_mut()
                    .context("verification attention requires draft state")?
                    .verification
                    .as_mut()
                    .context("verification attention has not been initialized")?
                    .run(&w.qkv, &kv.k, &kv.v, &mut w.attn, &w.position, shape);
            }
            self.flash
                .as_mut()
                .context("dense prefill attention is not bound")?
                .run(
                    &w.qkv,
                    (c.num_attention_heads + 2 * c.num_key_value_heads) * c.head_dim,
                    &kv.k,
                    &kv.v,
                    &mut w.attn,
                    shape,
                )
        }
    }

    pub fn verification_impl(&self) -> &'static str {
        if self.spec_budget.is_tree() {
            return self
                .spec
                .as_ref()
                .and_then(|s| s.tree_attention.as_ref())
                .map(|s| s.implementation())
                .unwrap_or("tree attention has not been initialized");
        }
        self.spec
            .as_ref()
            .and_then(|s| s.verification.as_ref())
            .map(|s| s.implementation())
            .unwrap_or("verification has not been initialized")
    }

    #[cfg(feature = "cuda")]
    pub fn profile_rounds(&mut self, enabled: bool) {
        self.profile_rounds = enabled;
    }

    pub fn verification_logits(&self, row: usize) -> Result<Vec<f32>> {
        let spec = self.spec.as_ref().context("draft state is not enabled")?;
        ensure!(
            row < spec.active_rows,
            "verification logit row {row} exceeds active rows {}",
            spec.active_rows
        );
        let n = self.config.vocab_size;
        let words = self
            .device
            .stream
            .clone_dtoh(&spec.logits.slice(row * n..(row + 1) * n))?;
        Ok(media_feature_values(
            &words,
            self.device.info.arch.fp16_stored_half(),
        ))
    }

    pub fn run_layer(
        &mut self,
        layer: usize,
        step: crate::backend::Step<'_>,
        trace: &mut Option<Target<'_>>,
    ) -> Result<()> {
        self.prepare_step(step)?;
        ensure!(
            layer < self.config.num_hidden_layers,
            "backend layer {layer} is outside model"
        );
        if self.qwen.is_some() || self.dense_streaming() {
            self.qwen_layer_begin(layer, step)?;
        }
        self.run_layer_program(layer, step, trace)?;
        self.dense_layer_end(layer)
    }

    pub(super) fn run_layer_program(
        &mut self,
        layer: usize,
        step: crate::backend::Step<'_>,
        trace: &mut Option<Target<'_>>,
    ) -> Result<()> {
        if self.deepseek_engram.is_some() {
            self.capture_deepseek_input(layer, step.rows)?;
        }
        if let Some(engram) = &self.deepseek_engram {
            engram.run(
                &self.device.stream,
                layer,
                step.rows,
                self.hc.as_mut().context("Engram mHC stream missing")?,
            )?;
        }
        let program = crate::generate::model::layer_program(&self.model_spec, layer)?;
        let stages: &[crate::generate::model::LayerStage] = match &program {
            crate::generate::model::LayerProgram::Standard(stages) => &stages[..],
            crate::generate::model::LayerProgram::Hc(stages) => &stages[..],
            crate::generate::model::LayerProgram::PerLayerInput(stages) => &stages[..],
        };
        let pair =
            matches!(program, crate::generate::model::LayerProgram::Hc(_)) && trace.is_none();
        if pair {
            self.hc
                .as_mut()
                .context("mHC runtime is not bound")?
                .begin_stream_pair()?;
        }
        let result = stages
            .iter()
            .enumerate()
            .try_for_each(|(position, &stage)| {
                self.run_layer_stage(position, stage, layer, step, trace)
            });
        if pair {
            let restore = self
                .hc
                .as_mut()
                .context("mHC runtime is not bound")?
                .finish_stream_pair(&self.device.stream, result.is_ok());
            if let Err(error) = restore {
                return match result {
                    Err(stage) => {
                        Err(stage.context(format!("mHC stream restoration failed: {error:#}")))
                    }
                    Ok(()) => Err(error),
                };
            }
        }
        result?;
        #[cfg(test)]
        self.check_capture_layer(layer)?;
        Ok(())
    }

    pub(super) fn run_layer_stage(
        &mut self,
        position: usize,
        stage: crate::generate::model::LayerStage,
        layer: usize,
        step: crate::backend::Step<'_>,
        trace: &mut Option<Target<'_>>,
    ) -> Result<()> {
        #[cfg(all(test, feature = "cuda"))]
        let _d1_range = deepseek::census_range(
            self.deepseek_mixer.is_some(),
            self.position,
            &format!("layer={layer} stage={position}:{stage:?}"),
        );
        match stage {
            crate::generate::model::LayerStage::Common(op) => {
                self.run_operator(op, layer, step, trace)?
            }
            crate::generate::model::LayerStage::Mixer(mixer) => {
                self.run_mixer(mixer, layer, step, trace)?
            }
            crate::generate::model::LayerStage::Ffn => self.run_ffn(layer, step, trace)?,
            crate::generate::model::LayerStage::Hc(kind) => {
                self.run_hc_stage(position, kind, layer, step)?
            }
            crate::generate::model::LayerStage::PerLayerInput => {
                self.qwen_per_layer_input(layer, step, trace)?
            }
        }
        #[cfg(test)]
        if let Some(calls) = self.qwen.as_ref().and_then(|q| q.glm_calls.as_ref()) {
            calls.borrow_mut()[layer][position] += step.rows;
        }
        Ok(())
    }

    pub(super) fn run_hc_stage(
        &mut self,
        stage: usize,
        kind: crate::generate::model::HcStage,
        layer: usize,
        step: crate::backend::Step<'_>,
    ) -> Result<()> {
        let rows = if matches!(step.mask, crate::backend::Mask::Tree { .. }) {
            self.spec_budget.rows()
        } else {
            step.rows
        };
        let runtime = self.hc.as_mut().context("mHC runtime is not bound")?;
        let plan = crate::generate::model::hc_stage_plan(stage, kind, runtime.binding.policy)?;
        match plan {
            crate::generate::model::HcStagePlan::Pre { sublayer, source } => runtime.hc_pre(
                &self.device.stream,
                layer,
                sublayer,
                source,
                rows,
                &mut self.work.x,
            ),
            crate::generate::model::HcStagePlan::Post { sublayer } => {
                runtime.hc_post(&self.device.stream, layer, sublayer, rows, &self.work.out)
            }
        }
    }

    pub(super) fn run_mixer(
        &mut self,
        mixer: crate::model_spec::Mixer,
        layer: usize,
        step: crate::backend::Step<'_>,
        trace: &mut Option<Target<'_>>,
    ) -> Result<()> {
        use crate::model_spec::{Architecture, Mixer};
        match (self.model_spec.architecture, mixer) {
            (
                Architecture::Qwen35Text
                | Architecture::MiniCpmV47
                | Architecture::Flint
                | Architecture::Glm5Next
                | Architecture::Gemma4
                | Architecture::EmbeddingGemma2,
                _,
            ) => self.qwen_mixer(layer, step, trace),
            (Architecture::Llama, Mixer::FullAttention) => {
                for op in crate::generate::model::LLAMA_MIXER {
                    self.run_operator(op, layer, step, trace)?;
                }
                Ok(())
            }
            (Architecture::DeepseekV41, _) => self.deepseek_mixer_stage(layer, step),
            _ => anyhow::bail!(
                "mixer {mixer:?} has no bound layer runtime; Q38 setup is not complete"
            ),
        }
    }

    pub fn run_decode_step(&mut self, trace: Option<Target<'_>>) -> Result<()> {
        if self.recurrent.is_some() {
            self.run_recurrent(1, true, trace)?;
            return self.work.advance(&self.ops, &self.device.stream);
        }
        self.ensure_decode()?;
        self.forward(1, true, true, trace)?;
        if self.qwen.is_some() {
            return self.qwen_advance();
        }
        self.work.advance(&self.ops, &self.device.stream)
    }

    pub fn run_operator(
        &mut self,
        op: crate::backend::Operator,
        i: usize,
        step: crate::backend::Step<'_>,
        trace: &mut Option<Target<'_>>,
    ) -> Result<()> {
        self.invalidate_tree_verification();
        self.prepare_step(step)?;
        ensure!(
            i < self.config.num_hidden_layers,
            "backend operator layer {i} is outside model"
        );
        if self.qwen.is_some() {
            return self.qwen_operator(op, i, step, trace);
        }
        if self.model_spec.architecture == crate::model_spec::Architecture::DeepseekV41 {
            ensure!(
                trace.is_none(),
                "DeepSeek-V4.1 operators record no trace tensors; --dump and --trace-layer are unsupported"
            );
            return self.deepseek_operator(op, i, step);
        }
        let is_tree = matches!(step.mask, crate::backend::Mask::Tree { .. });
        if is_tree && matches!(op, crate::backend::Operator::RopeKv) {
            let tree = self
                .spec
                .as_ref()
                .context("tree operator requires draft State")?
                .tree
                .as_ref()
                .context("tree State is not enabled")?;
            let kv = &mut self.state.kv[i];
            return tree.rope_kv(&mut self.work.qkv, &mut kv.k, &mut kv.v);
        }
        let rows = if is_tree {
            self.spec_budget.rows()
        } else {
            step.rows
        };
        let linear_rows = self.classic_linear_rows(rows)?;
        let trace_rows = step.rows;
        let use_token = matches!(step.input, crate::backend::Input::Token);
        let head = step.head == Head::Last;
        let c = &self.config;
        let w = &mut self.work;
        let s = &self.device.stream;
        let h = c.hidden_size;
        let f = c.intermediate_size;
        let nr = rows as i32;
        let hd = h as i32;
        let qh = c.num_attention_heads as i32;
        let kh = c.num_key_value_heads as i32;
        let dim = c.head_dim as i32;
        let cap = self.capacity as i32;
        let resident = self.weights.layers.get(i);
        match op {
            crate::backend::Operator::Embed => {
                let input_norm = match super::platform::classic_norm(
                    self.catalog.as_ref(),
                    i,
                    ClassicNorm::Input,
                )? {
                    Some(norm) => Some(norm),
                    None => resident
                        .and_then(|layer| layer.input_norm.as_ref())
                        .map(|weight| {
                            crate::backend::gpu::contracts::view(weight, s, 0, [h as u32], [1])
                        })
                        .transpose()?,
                };
                let input_norm = input_norm.context("weighted input norm missing")?;
                // Fused gather + layer-0 RMSNorm; Embed immediately precedes layer 0's Norm.
                if is_tree {
                    {
                        let tree = self
                            .spec
                            .as_ref()
                            .context("tree embed requires draft State")?
                            .tree
                            .as_ref()
                            .context("tree State is not enabled")?;
                        tree.prepare_embed_norm(
                            &w.position,
                            self.weights.embedding(),
                            &input_norm,
                            crate::backend::gpu::ops::tree::EmbedOut {
                                ids: &mut w.ids,
                                x: &mut w.x,
                                y: &mut w.n,
                            },
                            c,
                        )?;
                    }
                } else {
                    let ids = if use_token { &w.token } else { &w.ids };
                    crate::backend::gpu::ops::common::run_fp16_fault(
                        self.ops.embed_rmsnorm_fault(),
                        s,
                        || unsafe {
                            s.launch_builder(&self.ops.embed_rmsnorm)
                                .arg(self.weights.embedding())
                                .arg(ids)
                                .arg(&mut w.x)
                                .arg(&input_norm.ptr)
                                .arg(&mut w.n)
                                .arg(&nr)
                                .arg(&hd)
                                .arg(&c.rms_norm_eps)
                                .launch(grid(rows, 256))?;
                            Ok(())
                        },
                    )?;
                }
                trace_value(trace, s, "embed", &w.x, trace_rows, h)?;
            }
            crate::backend::Operator::Norm => {
                // The layer-0 norm runs in Embed; Norm has no work on other layers.
            }
            crate::backend::Operator::Qkv => {
                let weight = super::platform::classic_weight(
                    (self.catalog.as_ref(), i, ClassicProjection::Qkv),
                    resident.map(|layer| &layer.qkv),
                )?;
                super::platform::classic_linear(
                    &self.blas,
                    s,
                    weight,
                    &w.n.slice(..linear_rows * h),
                    &mut w.qkv.slice_mut(..linear_rows * c.qkv_dim()),
                    crate::backend::setup::LinearShape {
                        rows: linear_rows,
                        output: c.qkv_dim(),
                        input: h,
                    },
                )
                .with_context(|| format!("layer {i} qkv"))?;
                if i == self.trace_layer {
                    trace_value(trace, s, "debug.norm1", &w.n, trace_rows, h)?;
                    trace_value(trace, s, "debug.qkv", &w.qkv, trace_rows, c.qkv_dim())?;
                }
            }
            crate::backend::Operator::RopeKv => {
                let kv = &mut self.state.kv[i];
                crate::backend::gpu::ops::common::run_fp16_fault(
                    self.ops.rope_kv_fault(),
                    s,
                    || unsafe {
                        // Fused rotation + KV write over rows x heads x (head_dim/2) element pairs.
                        s.launch_builder(&self.ops.rope_kv)
                            .arg(&mut w.qkv)
                            .arg(&mut kv.k)
                            .arg(&mut kv.v)
                            .arg(&w.position)
                            .arg(&nr)
                            .arg(&qh)
                            .arg(&kh)
                            .arg(&dim)
                            .arg(&c.rope_theta)
                            .arg(&cap)
                            .launch(flat(
                                rows * (c.num_attention_heads + 2 * c.num_key_value_heads)
                                    * (c.head_dim / 2),
                            ))?;
                        Ok(())
                    },
                )?;
            }
            crate::backend::Operator::Attention => {
                self.run_attention(i, step)?;
            }
            crate::backend::Operator::Output => {
                let weight = super::platform::classic_weight(
                    (self.catalog.as_ref(), i, ClassicProjection::Output),
                    resident.map(|layer| &layer.o),
                )?;
                super::platform::classic_linear(
                    &self.blas,
                    s,
                    weight,
                    &w.attn.slice(..linear_rows * h),
                    &mut w.out.slice_mut(..linear_rows * h),
                    crate::backend::setup::LinearShape {
                        rows: linear_rows,
                        output: h,
                        input: h,
                    },
                )
                .with_context(|| format!("layer {i} output projection"))?;
                if i == self.trace_layer {
                    trace_value(trace, s, "debug.rope", &w.qkv, trace_rows, c.qkv_dim())?;
                    trace_value(trace, s, "debug.attention", &w.attn, trace_rows, h)?;
                    trace_value(trace, s, "debug.o", &w.out, trace_rows, h)?;
                }
            }
            crate::backend::Operator::PostNorm => {
                let post_norm = match super::platform::classic_norm(
                    self.catalog.as_ref(),
                    i,
                    ClassicNorm::Post,
                )? {
                    Some(norm) => Some(norm),
                    None => resident
                        .and_then(|layer| layer.post_norm.as_ref())
                        .map(|weight| {
                            crate::backend::gpu::contracts::view(weight, s, 0, [h as u32], [1])
                        })
                        .transpose()?,
                };
                let post_norm = post_norm.context("weighted post norm missing")?;
                w.add_norm(&self.ops, s, &post_norm, rows, c)?;
            }
            crate::backend::Operator::GateUp => {
                let weight = super::platform::classic_weight(
                    (self.catalog.as_ref(), i, ClassicProjection::GateUp),
                    resident.map(|layer| &layer.gu),
                )?;
                super::platform::classic_linear(
                    &self.blas,
                    s,
                    weight,
                    &w.n.slice(..linear_rows * h),
                    &mut w.gu.slice_mut(..linear_rows * 2 * f),
                    crate::backend::setup::LinearShape {
                        rows: linear_rows,
                        output: 2 * f,
                        input: h,
                    },
                )
                .with_context(|| format!("layer {i} gate/up"))?;
                if i == self.trace_layer {
                    trace_value(trace, s, "debug.norm2", &w.n, trace_rows, h)?;
                    trace_value(trace, s, "debug.gu", &w.gu, trace_rows, 2 * f)?;
                }
            }
            crate::backend::Operator::Activate => {
                self.ops.silu_mul(
                    s,
                    w.gu.device_ptr(s).0,
                    w.act.device_ptr(s).0,
                    rows,
                    f,
                    self.ops.swiglu_rounding() as i32,
                )?;
            }
            crate::backend::Operator::Down => {
                let weight = super::platform::classic_weight(
                    (self.catalog.as_ref(), i, ClassicProjection::Down),
                    resident.map(|layer| &layer.down),
                )?;
                super::platform::classic_linear(
                    &self.blas,
                    s,
                    weight,
                    &w.act.slice(..linear_rows * f),
                    &mut w.out.slice_mut(..linear_rows * h),
                    crate::backend::setup::LinearShape {
                        rows: linear_rows,
                        output: h,
                        input: f,
                    },
                )
                .with_context(|| format!("layer {i} down"))?;
                if i == self.trace_layer {
                    trace_value(trace, s, "debug.act", &w.act, trace_rows, f)?;
                    trace_value(trace, s, "debug.down", &w.out, trace_rows, h)?;
                }
            }
            crate::backend::Operator::NextNorm => {
                let next_norm = match super::platform::classic_norm(
                    self.catalog.as_ref(),
                    i + 1,
                    ClassicNorm::NextInput,
                )? {
                    Some(norm) => Some(norm),
                    None => self
                        .weights
                        .layers
                        .get(i + 1)
                        .and_then(|layer| layer.input_norm.as_ref())
                        .map(|weight| {
                            crate::backend::gpu::contracts::view(weight, s, 0, [h as u32], [1])
                        })
                        .transpose()?,
                };
                let weight = match next_norm {
                    Some(weight) => weight,
                    None => crate::backend::gpu::contracts::view(
                        self.weights
                            .norm
                            .as_ref()
                            .context("weighted final norm missing")?,
                        s,
                        0,
                        [h as u32],
                        [1],
                    )?,
                };
                {
                    if let Some(binding) = self.hidden_capture.as_mut()
                        && let Some(slot) = binding.layer_slots[i]
                    {
                        use crate::backend::gpu::contracts::TensorMut;
                        use crate::backend::gpu::ops::common::ResidualRmsCapture;
                        use crate::backend::gpu::ops::common::ResidualRmsInput;
                        use crate::backend::gpu::ops::common::RmsMode;
                        use crate::backend::gpu::ops::common::RmsOptions;
                        let taps = binding.taps;
                        let mut x = TensorMut(crate::backend::gpu::contracts::view(
                            &w.x,
                            s,
                            0,
                            [rows as u32, 1, h as u32],
                            [h as u64, h as u64, 1],
                        )?);
                        let mut y = TensorMut(crate::backend::gpu::contracts::view(
                            &w.n,
                            s,
                            0,
                            [rows as u32, 1, h as u32],
                            [h as u64, h as u64, 1],
                        )?);
                        let mut capture = TensorMut(crate::backend::gpu::contracts::view(
                            &binding.values,
                            s,
                            0,
                            [rows as u32, taps as u32, h as u32],
                            [(taps * h) as u64, h as u64, 1],
                        )?);
                        self.ops.add_rmsnorm_capture(
                            s,
                            None,
                            ResidualRmsCapture {
                                input: ResidualRmsInput {
                                    x: &mut x,
                                    residual: crate::backend::gpu::contracts::view(
                                        &w.out,
                                        s,
                                        0,
                                        [rows as u32, 1, h as u32],
                                        [h as u64, h as u64, 1],
                                    )?,
                                    weight,
                                },
                                capture: &mut capture,
                                slot,
                            },
                            &mut y,
                            RmsOptions {
                                mode: RmsMode::Standard,
                                eps: c.rms_norm_eps,
                            },
                        )?;
                    } else {
                        w.add_norm(&self.ops, s, &weight, rows, c)?;
                    }
                }
                trace_value(trace, s, &format!("layer.{i}"), &w.x, trace_rows, h)?;
            }
            crate::backend::Operator::Head => {
                if step.head == Head::All {
                    let spec = self
                        .spec
                        .as_mut()
                        .context("all-row logits require enabled DSpark state")?;
                    ensure!(
                        rows <= spec.predictions.len(),
                        "verification rows exceed allocated predictions"
                    );
                    self.blas.linear(
                        &self.weights.head,
                        &w.n.slice(..rows * h),
                        &mut spec.logits.slice_mut(..rows * c.vocab_size),
                        rows,
                        c.vocab_size,
                        h,
                    )?;
                    let valid_rows = if is_tree {
                        spec.tree
                            .as_ref()
                            .context("tree State is not enabled")?
                            .valid_rows()
                            .slice(..1)
                    } else {
                        spec.row_counts.slice(rows - 1..rows)
                    };
                    unsafe {
                        s.launch_builder(&self.ops.argmax_rows)
                            .arg(&spec.logits)
                            .arg(&mut spec.predictions)
                            .arg(&(c.vocab_size as i32))
                            .arg(&valid_rows)
                            .launch(grid(rows, 1024))?;
                    }
                    spec.active_rows = step.rows;
                    return Ok(());
                }
                if self.model_spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2
                {
                    if let Some(t) = trace.as_mut() {
                        self.snapshot(
                            t.trace,
                            format!("{}.norm", t.prefix),
                            &self.work.n,
                            t.skip,
                            rows,
                            h,
                        )?;
                    }
                    self.finish_embedding(rows, head)?;
                    if let Some(t) = trace.as_mut() {
                        self.snapshot(
                            t.trace,
                            format!("{}.projected", t.prefix),
                            &self.work.gu,
                            t.skip,
                            rows,
                            768,
                        )?;
                    }
                    return Ok(());
                }
                if !head && trace.is_none() {
                    return Ok(());
                }
                if let Some(t) = trace.as_mut() {
                    self.snapshot(
                        t.trace,
                        format!("{}.norm", t.prefix),
                        &self.work.n,
                        t.skip,
                        rows,
                        h,
                    )?;
                }
                if !head {
                    return Ok(());
                }
                let w = &mut self.work;
                let input = w.n.slice((rows - 1) * h..rows * h);
                self.blas
                    .linear(
                        &self.weights.head,
                        &input,
                        &mut w.logits.slice_mut(..c.vocab_size),
                        1,
                        c.vocab_size,
                        h,
                    )
                    .context("lm_head")?;
                let logits = w.logits.slice(..c.vocab_size);
                let vocab = c.vocab_size as i32;
                unsafe {
                    s.launch_builder(&self.ops.argmax)
                        .arg(&logits)
                        .arg(&mut w.token)
                        .arg(&vocab)
                        .launch(grid(1, 1024))?;
                }
                if let Some(t) = trace.as_mut() {
                    self.snapshot(
                        t.trace,
                        format!("{}.logits", t.prefix),
                        &self.work.logits,
                        0,
                        1,
                        c.vocab_size,
                    )?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn finish_embedding(&mut self, rows: usize, finalize: bool) -> Result<()> {
        let (weight, pool, normalize) = self.embedding_projection()?;
        let linear_rows = self
            .qwen
            .as_ref()
            .context("Gemma runtime missing")?
            .linear_rows(
                rows as u32,
                crate::plan::op_contract::ExecutionPhase::Prefill,
            )? as usize;
        let w = &mut self.work;
        self.blas.linear_typed(
            crate::plan::op_contract::ExecutionPhase::Prefill,
            crate::backend::gpu::ops::linear::LinearWeightRef::Bf16(weight),
            qwen::matrix(
                &w.n,
                &self.device.stream,
                0,
                linear_rows,
                self.config.hidden_size,
            )?,
            &mut crate::backend::gpu::contracts::TensorMut(qwen::matrix(
                &w.gu,
                &self.device.stream,
                0,
                linear_rows,
                768,
            )?),
        )?;
        unsafe {
            self.device
                .stream
                .launch_builder(&pool)
                .arg(&w.gu)
                .arg(
                    w.embedding_mask
                        .as_ref()
                        .context("embedding mask missing")?,
                )
                .arg(w.embedding.as_mut().context("embedding output missing")?)
                .arg(&(rows as i32))
                .arg(&768i32)
                .arg(&true)
                .launch(crate::backend::gpu::ops::common::grid(1, 128))?;
            if finalize {
                self.device
                    .stream
                    .launch_builder(&normalize)
                    .arg(w.embedding.as_mut().context("embedding output missing")?)
                    .arg(&768i32)
                    .launch(crate::backend::gpu::ops::common::grid(1, 128))?;
            }
        }
        Ok(())
    }
}

impl Engine {
    pub(super) fn run_spec_device(&mut self, phase: SpecPhase, start: usize) -> Result<()> {
        let rows = phase.rows(self.spec.as_ref().context("draft is not enabled")?)?;
        match phase {
            SpecPhase::Draft => {
                self.spec
                    .as_mut()
                    .context("draft is not enabled")?
                    .draft
                    .propose_device(
                        &self.work.token,
                        &self.work.position,
                        start,
                        (self.weights.embedding(), &self.weights.head),
                        crate::backend::gpu::engine::models::mtp::draft::Compute {
                            ops: &self.ops,
                            blas: &mut self.blas,
                        },
                    )?;
                if self.model_spec.moe.is_some() {
                    let spec = self.spec.as_ref().context("MoE draft missing")?;
                    let range = spec.draft.config.proposal_range(spec.max_verify_rows)?;
                    spec.draft
                        .copy_proposals(&mut self.work.ids.slice_mut(range))?;
                    self.device
                        .stream
                        .memcpy_dtod(&self.work.token, &mut self.work.ids.slice_mut(..1))?;
                }
                Ok(())
            }
            SpecPhase::Verify(_) => {
                let spec = self.spec.as_ref().context("draft is not enabled")?;
                let range = spec.draft.config.proposal_range(rows)?;
                spec.draft
                    .copy_proposals(&mut self.work.ids.slice_mut(range))?;
                self.device
                    .stream
                    .memcpy_dtod(&self.work.token, &mut self.work.ids.slice_mut(..1))?;
                self.run_step(
                    crate::backend::Step {
                        rows,
                        input: crate::backend::Input::Ids,
                        head: Head::All,
                        mask: crate::backend::Mask::Causal,
                    },
                    None,
                )
            }
            SpecPhase::Inject(rows) => {
                let spec = self.spec.as_mut().context("draft is not enabled")?;
                spec.draft.inject_device(
                    &self
                        .hidden_capture
                        .as_ref()
                        .context("target capture missing")?
                        .values,
                    rows,
                    start,
                    &self.work.position,
                    crate::backend::gpu::engine::models::mtp::draft::Compute {
                        ops: &self.ops,
                        blas: &mut self.blas,
                    },
                )
            }
        }
    }

    pub fn draft_config(&self) -> Result<&crate::models::dspark::DraftConfig> {
        Ok(&self
            .spec
            .as_ref()
            .context("draft is not enabled")?
            .draft
            .config)
    }

    pub fn spec_round(
        &mut self,
        limit: usize,
        mut trace: Option<&mut Trace>,
        prefix: &str,
    ) -> Result<crate::models::dspark::Round> {
        self.check_dspark_verification()?;
        let transaction = self.model_spec.moe.is_some();
        let origin = self.position;
        let pending = self.pending_token;
        let resident = self.resident_ids_len;
        let last_input = self.last_input_kind;
        if transaction {
            self.closure.assert_ready()?;
            ensure!(
                !self.poisoned,
                "DSpark transaction requires reset after an error"
            );
            let spec = self
                .spec
                .as_mut()
                .context("MoE chain requires a loaded draft")?;
            let rows = spec.max_verify_rows;
            ensure!(
                limit > 0
                    && !self.spec_budget.is_tree()
                    && origin
                        .checked_add(rows)
                        .is_some_and(|end| end <= self.capacity),
                "MoE chain limit={limit} prefix={origin} rows={rows} capacity={} budget={:?}",
                self.capacity,
                self.spec_budget
            );
            spec.checkpoint
                .as_mut()
                .context("MoE chain checkpoint missing")?
                .save_rows(
                    &self.state,
                    &self.work.token,
                    origin,
                    rows,
                    &self.device.stream,
                    None,
                )?;
            spec.draft.checkpoint_kv(origin)?;
        }
        let result = (|| {
            self.closure.assert_ready()?;
            if self.spec_budget.is_tree() {
                return self.tree_round(limit, trace, prefix);
            }
            self.ensure_verification()?;
            self.spec
                .as_mut()
                .context("draft state is not enabled")?
                .draft
                .setup_attention(
                    &self.device,
                    &self.ops,
                    &self.config,
                    &self.runtime,
                    &self.closure,
                )?;
            let _round_range =
                crate::backend::gpu::profile::Range::new(self.profile_rounds, c"dspark_round");
            let max_rows = self
                .spec
                .as_ref()
                .context("draft is not enabled")?
                .max_verify_rows;
            ensure!(limit > 0, "spec round output limit must be positive");
            ensure!(
                self.position
                    .checked_add(max_rows)
                    .is_some_and(|end| end <= self.capacity),
                "spec verification position={} rows={max_rows} exceeds capacity={}",
                self.position,
                self.capacity
            );
            let graph = self.spec.as_ref().context("draft is not enabled")?.graph;
            ensure!(
                !graph || trace.is_none(),
                "spec Graph tracing requires --spec-graph false"
            );
            let start = self.position;
            if graph {
                if transaction {
                    ensure!(
                        self.has_graph(Graph::Draft) && self.spec_verify_graph_ready(),
                        "MoE draft/verify graphs were not bound before Ready"
                    );
                } else {
                    self.ensure_spec_graph(SpecPhase::Draft, start)?;
                    self.ensure_spec_graph(SpecPhase::Verify(max_rows), start)?;
                }
            }
            let anchor = if graph && !transaction {
                None
            } else {
                Some(self.token()?)
            };
            let draft_range =
                crate::backend::gpu::profile::Range::new(self.profile_rounds, c"draft");
            let draft_start = std::time::Instant::now();
            let proposals = if graph {
                self.launch_spec_graph(SpecPhase::Draft)?;
                self.spec
                    .as_mut()
                    .context("draft is not enabled")?
                    .draft
                    .proposals()?
            } else {
                let anchor = anchor.context("eager draft anchor missing")?;
                let spec = self.spec.as_mut().context("draft is not enabled")?;
                spec.draft.propose(
                    anchor,
                    start,
                    (self.weights.embedding(), &self.weights.head),
                    crate::backend::gpu::engine::models::mtp::draft::Compute {
                        ops: &self.ops,
                        blas: &mut self.blas,
                    },
                    trace.as_deref_mut().map(|t| (t, prefix)),
                    None,
                )?
            };
            self.device.stream.synchronize()?;
            let draft_ms = draft_start.elapsed().as_secs_f64() * 1000.0;
            drop(draft_range);
            let base_rows = if transaction {
                let spec = self.spec.as_ref().context("draft is not enabled")?;
                let confidences = spec.draft.confidences()?;
                crate::models::dspark::select_verify_rows(
                    &confidences,
                    crate::models::dspark::MIN_MOE_VERIFY_ROWS,
                    &spec.verify_schedule,
                )?
            } else {
                max_rows
            };
            #[cfg(test)]
            let mut forced_applied = false;
            #[cfg(test)]
            let (rows, proposals) = if let Some(forced) = self
                .spec
                .as_mut()
                .context("chain missing")?
                .forced_proposals
                .take()
            {
                let forced_rows = forced.len() + 1;
                ensure!(
                    if transaction {
                        (crate::models::dspark::MIN_MOE_VERIFY_ROWS..=max_rows)
                            .contains(&forced_rows)
                    } else {
                        forced_rows == max_rows
                    } && forced
                        .iter()
                        .all(|&id| (id as usize) < self.config.vocab_size),
                    "forced chain proposals exceed the loaded geometry"
                );
                forced_applied = true;
                (forced_rows, forced)
            } else {
                (base_rows, proposals[..base_rows - 1].to_vec())
            };
            #[cfg(not(test))]
            let (rows, proposals) = (base_rows, proposals[..base_rows - 1].to_vec());
            #[cfg(test)]
            if graph && transaction && forced_applied {
                let ids: Vec<_> = std::iter::once(anchor.context("forced graph anchor missing")?)
                    .chain(proposals.iter().copied())
                    .collect();
                self.device
                    .stream
                    .memcpy_htod(&ids, &mut self.work.ids.slice_mut(..rows))?;
            }
            if !graph {
                let mut ids = vec![anchor.context("eager verify anchor missing")?];
                ids.extend(&proposals);
                self.device
                    .stream
                    .memcpy_htod(&ids, &mut self.work.ids.slice_mut(..rows))?;
                self.device
                    .stream
                    .memcpy_htod(&[start as i32], &mut self.work.position)?;
            }
            let verify_start = std::time::Instant::now();
            let verify_range =
                crate::backend::gpu::profile::Range::new(self.profile_rounds, c"verify");
            if graph {
                self.launch_spec_graph(SpecPhase::Verify(rows))?;
            } else {
                self.run_step(
                    crate::backend::Step {
                        rows,
                        input: crate::backend::Input::Ids,
                        head: Head::All,
                        mask: crate::backend::Mask::Causal,
                    },
                    trace.as_deref_mut().map(|trace| Target {
                        trace,
                        prefix,
                        skip: 0,
                    }),
                )?;
            }
            let predictions = self.device.stream.clone_dtoh(
                &self
                    .spec
                    .as_ref()
                    .context("draft is not enabled")?
                    .predictions
                    .slice(..rows),
            )?;
            let verify_ms = verify_start.elapsed().as_secs_f64() * 1000.0;
            drop(verify_range);
            self.position += rows;
            let accepted = crate::models::dspark::accept(&proposals, &predictions)?;
            let mut output = proposals[..accepted.proposals].to_vec();
            output.push(accepted.bonus);
            output.truncate(limit);
            let eos = &self.spec.as_ref().context("draft is not enabled")?.eos;
            if let Some(index) = output.iter().position(|token| eos.contains(token)) {
                output.truncate(index + 1);
            }
            let committed = output.len();
            let accepted_proposals = accepted.proposals.min(committed - 1);
            let bonus = *output.last().context("spec round emitted no token")?;
            if graph {
                if transaction {
                    ensure!(
                        self.has_graph(Graph::Inject(committed)),
                        "MoE commit graph rows={committed} missing before Ready"
                    );
                } else {
                    self.ensure_spec_graph(SpecPhase::Inject(committed), start)?;
                }
            }
            let inject_start = std::time::Instant::now();
            let _inject_range =
                crate::backend::gpu::profile::Range::new(self.profile_rounds, c"inject");
            if graph {
                self.launch_spec_graph(SpecPhase::Inject(committed))?;
            } else {
                self.inject_capture(committed, start, trace.as_deref_mut().map(|t| (t, prefix)))?;
            }
            let s = &self.device.stream;
            let spec = self.spec.as_ref().context("draft is not enabled")?;
            s.memcpy_dtod(
                &spec.logits.slice(
                    (committed - 1) * self.config.vocab_size..committed * self.config.vocab_size,
                ),
                &mut self.work.logits,
            )?;
            self.logits_cache.mark_valid();
            if transaction {
                {
                    let spec = self.spec.as_mut().context("MoE chain missing")?;
                    spec.checkpoint
                        .as_ref()
                        .context("MoE chain checkpoint missing")?
                        .restore_for_replay(&mut self.state, committed, rows, s)?;
                    spec.draft.restore_kv(start, committed)?;
                    if committed < rows {
                        self.replay_gdn_prefix(start, committed)?;
                    }
                    let s = &self.device.stream;
                    self.state.set_sequence(
                        s,
                        (start + committed - 1) as u32,
                        1,
                        self.workspace_rows as u32,
                    )?;
                    s.memcpy_htod(&[(start + committed - 1) as i32], &mut self.work.position)?;
                    s.memcpy_htod(&[(start + committed) as i32], &mut self.work.length)?;
                    self.qwen_advance()?;
                    self.committed_prefix_ids
                        .push(anchor.context("MoE committed anchor missing")?);
                    self.committed_prefix_ids
                        .extend_from_slice(&output[..committed - 1]);
                    self.resident_ids_len = committed;
                    self.last_input_kind = Some(PrefixLastInputKind::DecodeToken);
                    self.position = start + committed;
                    self.set_token(bonus)?;
                    self.device.stream.synchronize()?;
                }
            } else {
                self.rewind_cursor(start + committed, bonus)?;
            }
            if let Some(t) = trace {
                t.add(
                    format!("{prefix}.target_argmax"),
                    vec![rows],
                    predictions.iter().map(|&v| v as f32).collect(),
                )?;
                t.add(
                    format!("{prefix}.m"),
                    vec![1],
                    vec![accepted_proposals as f32],
                )?;
                t.add(
                    format!("{prefix}.bonus"),
                    vec![1],
                    vec![accepted.bonus as f32],
                )?;
            }
            Ok(crate::models::dspark::Round {
                logits_rows: (0..committed).collect(),
                proposals,
                predictions,
                accepted: accepted_proposals,
                committed,
                output,
                position: self.position,
                draft_ms,
                verify_ms,
                inject_ms: inject_start.elapsed().as_secs_f64() * 1000.0,
                tree: None,
            })
        })();
        if transaction && result.is_err() {
            self.poisoned = true;
            let spec = self
                .spec
                .as_mut()
                .context("failed MoE chain lost its draft")?;
            spec.checkpoint
                .as_ref()
                .context("failed MoE chain lost its checkpoint")?
                .restore(&mut self.state, &mut self.work.token, &self.device.stream)
                .context("restore target after MoE chain failure")?;
            spec.draft
                .restore_kv(origin, 0)
                .context("restore draft after MoE chain failure")?;
            self.device
                .stream
                .memcpy_htod(&[origin as i32], &mut self.work.position)?;
            self.device
                .stream
                .memcpy_htod(&[origin as i32 + 1], &mut self.work.length)?;
            self.committed_prefix_ids.truncate(origin);
            if last_input == Some(PrefixLastInputKind::PrefillChunk) {
                self.device.stream.memcpy_htod(
                    &self.committed_prefix_ids[origin - resident..origin],
                    &mut self.work.ids.slice_mut(..resident),
                )?;
            }
            self.position = origin;
            self.pending_token = pending;
            self.resident_ids_len = resident;
            self.last_input_kind = last_input;
            self.logits_cache.invalidate();
            self.device.stream.synchronize()?;
        }
        result
    }

    pub fn set_spec_graph(&mut self, graph: bool) -> Result<()> {
        self.device.stream.synchronize()?;
        ensure!(
            !graph || !self.graphs.is_empty(),
            "spec Graphs were not prepared; load with --spec-graph true"
        );
        self.spec.as_mut().context("draft is not enabled")?.graph = graph;
        eprintln!("{}", serde_json::json!({"spec_execution":{"graph":graph}}));
        Ok(())
    }

    pub fn set_spec_eos(&mut self, eos: &[u32]) -> Result<()> {
        ensure!(
            eos.iter().all(|&v| (v as usize) < self.config.vocab_size),
            "spec EOS token is outside vocabulary"
        );
        self.spec
            .as_mut()
            .context("draft State is not enabled")?
            .eos = eos.to_vec();
        Ok(())
    }

    fn tree_round(
        &mut self,
        limit: usize,
        trace: Option<&mut Trace>,
        prefix: &str,
    ) -> Result<crate::models::dspark::Round> {
        ensure!(
            !self.poisoned,
            "tree transaction failed; reset/reload is required"
        );
        ensure!(limit > 0, "tree round output limit must be positive");
        let start = self.position;
        ensure!(
            start
                .checked_add(self.spec_budget.rows())
                .is_some_and(|end| end <= self.capacity),
            "tree scratch exceeds KV capacity"
        );
        let anchor = self.token()?;
        let draft_start = std::time::Instant::now();
        let graph = self
            .spec
            .as_ref()
            .context("tree round requires enabled draft State")?
            .graph;
        let spec = self
            .spec
            .as_mut()
            .context("tree round requires enabled draft State")?;
        spec.draft.setup_attention(
            &self.device,
            &self.ops,
            &self.config,
            &self.runtime,
            &self.closure,
        )?;
        spec.draft
            .setup_markov(&self.device, &self.ops, &self.runtime, &self.closure)?;
        if graph {
            self.ensure_tree_draft_graph(start)?;
            self.spec
                .as_mut()
                .context("tree round requires enabled draft State")?
                .tree_draft_graph
                .as_ref()
                .context("tree draft Graph is not captured")?
                .launch()?;
        } else {
            let spec = self
                .spec
                .as_mut()
                .context("tree round requires enabled draft State")?;
            spec.draft.forward_base(
                anchor,
                start,
                (self.weights.embedding(), &self.weights.head),
                crate::backend::gpu::engine::models::mtp::draft::Compute {
                    ops: &self.ops,
                    blas: &mut self.blas,
                },
            )?;
        }
        self.device.stream.synchronize()?;
        let base_ms = draft_start.elapsed().as_secs_f64() * 1000.0;
        let build_start = std::time::Instant::now();
        let (tree, stats) = self.build_tree(self.tree_builder, anchor, start)?;
        let build_ms = build_start.elapsed().as_secs_f64() * 1000.0;
        if self.compare_builders {
            let other = match self.tree_builder {
                TreeBuilder::Serial => TreeBuilder::Waves,
                TreeBuilder::Waves => TreeBuilder::Serial,
            };
            let (reference, _) = self.build_tree(other, anchor, start)?;
            ensure!(
                tree.nodes().len() == reference.nodes().len(),
                "tree builders return different node counts"
            );
            for (row, (actual, expected)) in tree.nodes().iter().zip(reference.nodes()).enumerate()
            {
                ensure!(
                    actual == expected && actual.logp.to_bits() == expected.logp.to_bits(),
                    "tree builders differ at node {row}: actual={actual:?}, expected={expected:?}"
                );
            }
        }
        let draft_ms = draft_start.elapsed().as_secs_f64() * 1000.0;
        let verify_start = std::time::Instant::now();
        let predictions = {
            #[cfg(all(test, feature = "cuda"))]
            let _range = crate::backend::gpu::profile::Range::new(true, c"tree_round_verify");
            self.verify_tree(
                &tree,
                trace.map(|trace| Target {
                    trace,
                    prefix,
                    skip: 0,
                }),
            )?
        };
        let verify_ms = verify_start.elapsed().as_secs_f64() * 1000.0;
        let eos = self
            .spec
            .as_ref()
            .context("draft State is not enabled")?
            .eos
            .clone();
        let plan = tree.select(&predictions, limit, &eos)?;
        let commit_start = std::time::Instant::now();
        {
            #[cfg(all(test, feature = "cuda"))]
            let _range = crate::backend::gpu::profile::Range::new(true, c"tree_round_commit");
            self.commit_tree_checked(&tree, &plan, &eos, &predictions)?;
        }
        let commit_ms = commit_start.elapsed().as_secs_f64() * 1000.0;
        Ok(crate::models::dspark::Round {
            logits_rows: plan.rows.clone(),
            proposals: tree.nodes()[1..].iter().map(|n| n.token).collect(),
            predictions,
            accepted: plan.matched,
            committed: plan.output.len(),
            output: plan.output,
            position: plan.position,
            draft_ms,
            verify_ms,
            inject_ms: commit_ms,
            tree: Some(crate::models::dspark::TreeTiming {
                builder: self.tree_builder,
                base_ms,
                build_ms,
                waves: stats.waves,
                requests: stats.requests,
                used_requests: stats.used_requests,
                batch_sizes: stats.batch_sizes,
                compared_serial: self.compare_builders,
            }),
        })
    }

    fn build_tree(
        &mut self,
        builder: TreeBuilder,
        anchor: u32,
        prefix: usize,
    ) -> Result<(
        crate::generate::tree::Tree,
        crate::generate::tree::WaveStats,
    )> {
        let spec = self
            .spec
            .as_mut()
            .context("tree building requires draft state")?;
        match builder {
            TreeBuilder::Waves => crate::generate::tree::Tree::best_first_waves(
                anchor,
                prefix,
                self.capacity,
                self.spec_budget.rows(),
                7,
                |requests| {
                    spec.draft
                        .distributions_batch(requests)?
                        .iter()
                        .map(crate::backend::Top4::distribution)
                        .collect()
                },
            ),
            TreeBuilder::Serial => {
                let mut cache = std::collections::HashMap::new();
                let mut count = 0;
                let tree = crate::generate::tree::Tree::best_first(
                    anchor,
                    prefix,
                    self.capacity,
                    self.spec_budget.rows(),
                    7,
                    |row, token| {
                        if let Some(value) = cache.get(&(row, token)) {
                            return Ok(crate::generate::tree::Distribution::clone(value));
                        }
                        let value = spec
                            .draft
                            .distributions_batch(&[(row, token)])?
                            .into_iter()
                            .next()
                            .context("empty serial Markov result")?
                            .distribution()?;
                        count += 1;
                        cache.insert((row, token), value.clone());
                        Ok(value)
                    },
                )?;
                Ok((
                    tree,
                    crate::generate::tree::WaveStats {
                        waves: count,
                        requests: count,
                        batch_sizes: vec![1; count],
                        used_requests: count,
                    },
                ))
            }
        }
    }

    pub fn compare_tree_builders(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            !enabled || self.spec_budget.is_tree(),
            "builder comparison requires a tree budget"
        );
        self.compare_builders = enabled;
        Ok(())
    }

    pub fn distributions_batch(
        &mut self,
        requests: &[(u8, u32)],
    ) -> Result<Vec<crate::backend::Top4>> {
        ensure!(
            self.spec_budget.is_tree(),
            "distributions_batch requires a tree spec budget"
        );
        self.closure.assert_ready()?;
        self.spec
            .as_mut()
            .context("draft state is not enabled")?
            .draft
            .distributions_batch(requests)
    }

    pub fn spec_state_bits(&self, start: usize, rows: usize) -> Result<Vec<u8>> {
        ensure!(
            rows > 0 && start + rows == self.position,
            "spec bit comparison must cover newly committed prefix"
        );
        let s = &self.device.stream;
        let mut out = Vec::new();
        crate::backend::gpu::copy::bits(s, &self.work.logits, &mut out)?;
        let spec = self.spec.as_ref().context("draft is not enabled")?;
        crate::backend::gpu::copy::bits(s, &spec.logits, &mut out)?;
        spec.draft.state_bits(start, rows, &mut out)?;
        let d = self.config.head_dim;
        for kv in &self.state.kv {
            for head in 0..self.config.num_key_value_heads {
                let lo = (head * self.capacity + start) * d;
                let hi = lo + rows * d;
                crate::backend::gpu::copy::bits(s, &kv.k.slice(lo..hi), &mut out)?;
                crate::backend::gpu::copy::bits(s, &kv.v.slice(lo..hi), &mut out)?;
            }
        }
        for x in s
            .clone_dtoh(&self.work.position)?
            .into_iter()
            .chain(s.clone_dtoh(&self.work.length)?)
        {
            out.extend_from_slice(&x.to_le_bytes());
        }
        for x in s.clone_dtoh(&self.work.token)? {
            out.extend_from_slice(&x.to_le_bytes());
        }
        Ok(out)
    }

    pub fn inject_hidden(&mut self, hidden: &[f32], start: usize, rows: usize) -> Result<()> {
        let limit = crate::backend::gpu::calibrate::closure::injection_limit(
            crate::backend::gpu::calibrate::closure::small_rows(self.chunk, self.capacity),
            self.spec
                .as_ref()
                .context("draft geometry missing")?
                .draft
                .config
                .verify_rows()?,
        );
        ensure!(
            rows > 0 && (rows > 16 || rows <= limit),
            "injection rows {rows} exceed declared small-row limit {limit}"
        );
        ensure!(self.spec.is_some(), "draft is not enabled");
        let capture = self
            .hidden_capture
            .as_mut()
            .context("target capture missing")?;
        ensure!(
            rows.checked_mul(capture.width) == Some(hidden.len()),
            "injected hidden shape mismatch"
        );
        ensure!(rows <= self.workspace_rows, "injection exceeds workspace");
        let values: Vec<bf16> = hidden.iter().copied().map(bf16::from_f32).collect();
        self.device
            .stream
            .memcpy_htod(&values, &mut capture.values.slice_mut(..values.len()))?;
        self.inject_capture(rows, start, None)
    }

    pub fn draft_proposals(
        &mut self,
        anchor: u32,
        position: usize,
        trace: &mut Trace,
        prefix: &str,
        forced: Option<&[u32]>,
    ) -> Result<Vec<u32>> {
        self.check_dspark_proposal()?;
        let spec = self.spec.as_mut().context("draft is not enabled")?;
        spec.draft.setup_attention(
            &self.device,
            &self.ops,
            &self.config,
            &self.runtime,
            &self.closure,
        )?;
        spec.draft.propose(
            anchor,
            position,
            (self.weights.embedding(), &self.weights.head),
            crate::backend::gpu::engine::models::mtp::draft::Compute {
                ops: &self.ops,
                blas: &mut self.blas,
            },
            Some((trace, prefix)),
            forced,
        )
    }

    pub fn draft_kv(&self, trace: &mut Trace, start: usize, rows: usize) -> Result<()> {
        self.spec
            .as_ref()
            .context("draft is not enabled")?
            .draft
            .snapshot_kv(trace, start, rows)
    }
}

impl Engine {
    pub(super) fn run_ffn(
        &mut self,
        layer: usize,
        step: crate::backend::Step<'_>,
        trace: &mut Option<Target<'_>>,
    ) -> Result<()> {
        if self.run_moe_if_bound(layer, step, trace)? {
            return Ok(());
        }
        for op in [
            crate::backend::Operator::GateUp,
            crate::backend::Operator::Activate,
            crate::backend::Operator::Down,
        ] {
            self.run_operator(op, layer, step, trace)
                .with_context(|| format!("dense FFN operator {op:?} layer={layer}"))?;
        }
        Ok(())
    }
}
