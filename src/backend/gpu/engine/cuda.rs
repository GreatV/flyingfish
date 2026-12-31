use super::Engine;
use super::Work;
use super::dispatch::LoadDispatch;
use super::dispatch::SetupMode;
use super::dispatch::load_dispatch;
use super::dispatch::spec_workspace_rows;
use super::state::HiddenCapture;
use super::state::Spec;
use super::state::SpecPhase;
use crate::backend::Settings;
use crate::backend::SpecBudget;
use crate::backend::gpu::Device;
use crate::backend::gpu::ops::attention::flash::Flash;
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common::Ops;
use crate::backend::gpu::weights::WeightCatalog;
use crate::backend::{
    Event,
    gpu::{CudaGraph, CudaStream},
};
use crate::generate::prefix_state::PrefixLogitsCache;
use crate::model_spec::config::Config;
use anyhow::{Context, Result, ensure};
use cudarc::driver::sys;
use half::bf16;
use std::sync::Arc;
use std::{path::Path, rc::Rc, time::Instant};

pub(super) fn begin_capture(
    stream: &Arc<CudaStream>,
) -> Result<impl FnOnce() -> Result<Option<CudaGraph>> + '_> {
    stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    Ok(|| {
        crate::backend::gpu::ops::linear::skinny_fault::end_capture(
            stream.clone(),
            sys::CUgraphInstantiate_flags(0),
        )
    })
}

impl Work {
    pub(super) fn peer_tail_elements(&self) -> usize {
        self.peer_tail_elems
    }
}

impl Engine {
    pub(super) fn peer_tail_graph_ready(&self, start: usize) -> bool {
        self.moe_peer_tail_start() == Some(start) && self.has_moe_peer_tail()
    }

    /// Graph capability of the bound execution path.
    pub fn graph_decode(&self) -> bool {
        if self.model_spec.architecture == crate::model_spec::Architecture::Glm5Next {
            return self.moe_slots.is_some() && self.glm_graph_count() > 0;
        }
        if matches!(
            self.model_spec.architecture,
            crate::model_spec::Architecture::Clover
                | crate::model_spec::Architecture::DiffusionGemma
        ) {
            return false;
        }
        if let Some(ffn) = &self.deepseek_ffn {
            return self.moe_slots.is_some() && ffn.graphs.len() == self.config.num_hidden_layers;
        }
        self.qwen.is_none() || self.weights.norm.is_some()
    }

    pub(super) fn capture_model_graph(&mut self) -> Option<Result<()>> {
        if self.model_spec.architecture == crate::model_spec::Architecture::Glm5Next {
            Some(self.capture_glm())
        } else if self.deepseek_mixer.is_some() {
            Some(self.capture_deepseek())
        } else {
            None
        }
    }

    pub(super) fn invalidate_mtp_verify(&mut self) {
        if let Some(chain) = self.mtp.as_mut() {
            chain.invalidate_verify();
        }
    }

    pub fn event(&self) -> Result<Event> {
        Ok(Event(
            self.device
                .ctx
                .new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?,
        ))
    }

    pub(super) fn logit_view(
        &self,
        width: usize,
    ) -> Result<crate::backend::gpu::CudaView<'_, half::bf16>> {
        if self.diffusion.is_some() {
            self.canvas_logits()
        } else {
            Ok(self.work.logits.slice(..width))
        }
    }

    pub(super) fn classic_linear_rows(&self, rows: usize) -> Result<usize> {
        Ok(rows)
    }

    pub(super) fn reset_mtp_epoch(&mut self) -> Result<()> {
        self.invalidate_mtp_verify();
        self.mtp_epoch = self
            .mtp_epoch
            .checked_add(1)
            .context("MTP state epoch exhausted")?;
        Ok(())
    }

    pub(super) fn reset_diffusion(&mut self) -> Result<()> {
        if let Some(diffusion) = self.diffusion.as_mut() {
            diffusion.reset(&self.device)?;
        }
        Ok(())
    }

    pub(super) fn reset_glm_mtp_state(&mut self) -> Result<()> {
        if self.model_spec.architecture == crate::model_spec::Architecture::Glm5Next
            && let Some(state) = self.mtp_state.as_mut()
        {
            state.reset(&self.device.stream)?;
            state.clear_dsa(&self.device.stream)?;
        }
        Ok(())
    }
}

impl Engine {
    pub(super) fn load_kind_for(
        dir: &Path,
        ordinal: usize,
        capacity: usize,
        requested_chunk: Option<usize>,
        settings: Settings,
        mode: SetupMode,
    ) -> Result<Self> {
        let write = mode.writes();
        let started = Instant::now();
        let model_spec = crate::model_spec::ModelSpec::read(dir)?;
        match load_dispatch(model_spec.architecture)? {
            LoadDispatch::Canvas => {
                return Self::load_diffusion(
                    dir,
                    ordinal,
                    capacity,
                    requested_chunk,
                    settings,
                    model_spec,
                );
            }
            LoadDispatch::Recurrent => {
                return Self::load_recurrent(
                    dir,
                    ordinal,
                    capacity,
                    requested_chunk,
                    settings,
                    model_spec,
                );
            }
            LoadDispatch::Deepseek => {
                return Self::load_deepseek(
                    dir,
                    ordinal,
                    capacity,
                    requested_chunk,
                    settings,
                    model_spec,
                    mode,
                );
            }
            LoadDispatch::Qwen => {
                return Self::load_qwen(
                    dir,
                    ordinal,
                    capacity,
                    requested_chunk,
                    settings,
                    mode,
                    model_spec,
                );
            }
            LoadDispatch::Llama => {}
        }
        ensure!(
            settings.kv_format == crate::generate::kv::KvFormat::Bf16,
            "8-bit KV requires the Qwen3.8 text runtime"
        );
        let draft_path = settings.draft_model.clone();
        let quote = |p: &Path| format!("'{}'", p.display().to_string().replace('\'', "'\"'\"'"));
        let runtime_arg = settings
            .runtime_dir
            .as_deref()
            .context("CUDA setup requires --runtime-dir or FLYINGFISH_RUNTIME_DIR")?;
        let mut command = format!(
            "{} --model {} --device {ordinal} --capacity {capacity} --runtime-dir {}",
            quote(&std::env::current_exe()?),
            quote(dir),
            quote(runtime_arg)
        );
        if let Some(path) = &draft_path {
            command.push_str(&format!(
                " --draft-model {} --spec-budget {}",
                quote(path),
                match settings.spec_budget {
                    SpecBudget::Chain => "chain",
                    SpecBudget::Tree16 => "tree16",
                    SpecBudget::Tree32 => "tree32",
                    SpecBudget::Tree64 => "tree64",
                }
            ));
        }
        if let Some(chunk) = requested_chunk {
            command.push_str(&format!(" --chunk {chunk}"));
        }
        command.push_str(" calibrate");
        let closure = Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
            write, command,
        ));
        let config = Config::read(dir)?;
        let draft_config = draft_path
            .as_deref()
            .map(|path| crate::models::dspark::DraftConfig::read(path, &config))
            .transpose()?;
        if let Some(draft) = &draft_config {
            ensure!(
                draft.block_size == 7,
                "unsupported Llama DSpark block_size={}; requires block_size=7",
                draft.block_size
            );
            let rows = draft.verify_rows()?;
            ensure!(
                rows <= crate::plan::linear::MAX_SKINNY_ROWS,
                "DSpark block_size={} verify_rows={rows} exceeds skinny bound={}",
                draft.block_size,
                crate::plan::linear::MAX_SKINNY_ROWS
            );
            ensure!(
                !settings.spec_budget.is_tree() || rows == SpecBudget::Chain.rows(),
                "tree draft block_size={} requires the declared chain rows={}",
                draft.block_size,
                SpecBudget::Chain.rows()
            );
            ensure!(
                rows < capacity,
                "DSpark block_size={} verify_rows={rows} exceeds capacity={capacity}",
                draft.block_size
            );
        }
        let model_spec = crate::model_spec::ModelSpec::from_llama(&config)?;
        ensure!(
            capacity > 0
                && capacity <= config.max_position_embeddings
                && capacity < i32::MAX as usize,
            "invalid KV capacity {capacity}"
        );
        ensure!(
            !settings.spec_budget.is_tree() || capacity >= settings.spec_budget.rows(),
            "tree budget {} exceeds KV capacity {capacity}",
            settings.spec_budget.rows()
        );
        let runtime = crate::backend::gpu::calibrate::runtime_dir(
            settings.runtime_dir.as_deref().context(
                "CUDA attention calibration requires --runtime-dir or FLYINGFISH_RUNTIME_DIR",
            )?,
            dir,
            write,
        )?;
        let device = Device::new(ordinal)?;
        let (free, total, _) = device.pool_memory()?;
        let kv_bytes = capacity
            .checked_mul(config.num_hidden_layers * config.kv_dim() * 4)
            .context("classic dense KV reservation overflow")?;
        let checkpoint = crate::format::checkpoint::MappedCheckpoint::open(dir)?;
        let manifest =
            checkpoint.manifest(&model_spec, crate::format::checkpoint::LoadPolicy::TextOnly)?;
        let fixed_weight_bytes = WeightCatalog::dense_fixed_bytes(&manifest)?;
        let fixed_transient_bytes = fixed_weight_bytes
            .checked_add(kv_bytes)
            .context("classic dense fixed reservation overflow")?;
        let draft_row_bytes = draft_config
            .as_ref()
            .map(|draft| draft.workspace_row_bytes())
            .transpose()?
            .unwrap_or(0);
        let plan =
            crate::generate::prefill::Plan::new(crate::generate::prefill::WorkspaceRequest {
                capacity,
                requested: requested_chunk,
                free_after_resident: free,
                total,
                alignment: Flash::tile(config.head_dim)?,
                row_bytes: crate::generate::prefill::Plan::classic_row_bytes(
                    &config,
                    draft_row_bytes,
                ),
                fixed_transient_bytes,
            })?;
        let verify_rows = draft_config
            .as_ref()
            .map(|draft| draft.verify_rows())
            .transpose()?
            .unwrap_or(1);
        let rows = spec_workspace_rows(plan.chunk, Some(settings.spec_budget), verify_rows);
        let transient_bytes = plan
            .row_bytes
            .checked_mul(rows)
            .and_then(|n| n.checked_add(kv_bytes))
            .context("classic dense transient reservation overflow")?;
        let mut catalog = WeightCatalog::load_dense(
            (dir, &runtime),
            &model_spec,
            &device,
            transient_bytes,
            0,
            settings.prefix_cache,
            0,
        )
        .context("load streamed target weights")?;
        ensure!(
            !(catalog.dense.is_some() && draft_path.is_some()),
            "streamed dense decode graphs are not bound for draft-enabled engines"
        );
        let weights = catalog.take_globals()?;
        let s = &device.stream;
        let state =
            crate::backend::gpu::engine::mixer_state::StateStore::new(&model_spec, capacity, s)?;
        let capture_checkpoint = Some(
            crate::backend::gpu::engine::mixer_state::StateCheckpoint::new(
                &state,
                &model_spec,
                1,
                s,
            )?,
        );
        let ops = Ops::new_with_swiglu_rounding(&device.ctx, model_spec.swiglu_rounding())
            .context("load CUDA operator modules")?;
        eprintln!("{}", serde_json::json!({"backend_device":device.info}));
        let blas = Blas::new(&device, &ops, &runtime, closure.clone())?;
        let workspace_rows = if let Some(draft) = &draft_config {
            if settings.spec_budget.is_tree() {
                settings.spec_budget.rows()
            } else {
                draft.verify_rows()?
            }
        } else {
            settings.spec_budget.rows().min(capacity)
        };
        let chunk = workspace_rows;
        let mut work = Work::new(s, &model_spec, workspace_rows)?;
        s.memcpy_htod(&[1i32], &mut work.length)?;
        let flash = if model_spec.architecture == crate::model_spec::Architecture::Gemma4 {
            None
        } else {
            Some(Flash::new(
                s.clone(),
                workspace_rows,
                config.num_attention_heads,
                config.num_key_value_heads,
                config.head_dim,
            )?)
        };
        s.synchronize()?;
        let mut engine = Self {
            #[cfg(test)]
            capture_fail_after_layer: None,
            #[cfg(test)]
            capture_fail_stage: None,
            qwen: None,
            deepseek_mixer: None,
            deepseek_ffn: None,
            deepseek_engram: None,
            recurrent: None,
            diffusion: None,
            hc: None,
            glm_dsa: None,
            moe: None,
            moe_slots: None,
            moe_prefill: None,
            native_route: None,
            #[cfg(test)]
            moe_test_ffn: None,
            #[cfg(test)]
            flint_legacy_overflow_prefill: false,
            flint_frozen_decode_length: false,
            mtp: None,
            mtp_state: None,
            mtp_epoch: 0,
            images: None,
            qwen_device_prefix: false,
            forward_rows: std::collections::BTreeSet::new(),
            graphs: Vec::new(),
            closure,
            poisoned: false,
            spec_budget: settings.spec_budget,
            spec_graph: settings.spec_graph,
            tree_builder: settings.tree_builder,
            compare_builders: false,
            profile_rounds: false,
            runtime,
            spec: None,
            hidden_capture: None,
            graph: None,
            weights,
            catalog: Some(catalog),
            dense_graphs: Vec::new(),
            state,
            capture_checkpoint,
            work,
            ops,
            blas,
            flash,
            decode: None,
            logits_f32: None,
            device,
            config,
            model_spec,
            capacity,
            chunk,
            workspace_rows,
            trace_layer: 0,
            position: 0,
            prefix_identity: None,
            prefix_identity_load_ms: 0.0,
            logits_cache: PrefixLogitsCache::default(),
            committed_prefix_ids: Vec::new(),
            pending_token: None,
            resident_ids_len: 0,
            last_input_kind: None,
            #[cfg(test)]
            diffusion_single_step: false,
            #[cfg(test)]
            diffusion_forced_draws: None,
        };
        if let Some(path) = settings.draft_model {
            let path = path.canonicalize()?;
            let draft = crate::backend::gpu::engine::models::mtp::draft::Draft::new(
                &path,
                &engine.device,
                &engine.config,
                engine.capacity,
                engine.workspace_rows,
                &mut engine.blas,
                crate::backend::gpu::ops::markov::ScoreRounding::Bf16,
            )?;
            engine.hidden_capture = Some(HiddenCapture::new(
                &draft.config.target_layer_ids,
                &engine.config,
                engine.workspace_rows,
                &engine.device.stream,
            )?);
            let verify_rows = draft.config.verify_rows()?;
            engine.prepare(verify_rows)?;
            engine.blas.prepare(
                verify_rows,
                engine.config.vocab_size,
                engine.config.hidden_size,
            )?;
            let rows = if engine.spec_budget.is_tree() {
                engine.spec_budget.rows()
            } else {
                verify_rows
            };
            if engine.spec_budget.is_tree() {
                engine.prepare(rows)?;
                engine
                    .blas
                    .prepare(rows, engine.config.vocab_size, engine.config.hidden_size)?;
            }
            engine.spec = Some(Spec::new(draft, &engine)?);
        }
        engine.size_workspace(requested_chunk)?;
        engine.declare_graphs()?;
        if let Some(spec) = &engine.spec {
            eprintln!(
                "{}",
                serde_json::json!({"spec_execution":{"graph":engine.spec_graph,"budget":engine.spec_budget,"draft_rows":spec.draft.config.block_size,"verify_rows":spec.draft.config.verify_rows()?,"workspace_rows":engine.workspace_rows,"inject_rows":spec.inject_graphs.len(),"acceptance":"host greedy prefix"}})
            );
        }
        engine.device.stream.synchronize()?;
        let (free, total, _) = engine.device.pool_memory()?;
        let kv_bytes: usize = engine
            .state
            .kv
            .iter()
            .map(|kv| (kv.k.len() + kv.v.len()) * size_of::<bf16>())
            .sum();
        eprintln!(
            "weights_bytes={} kv_bytes={} device_used_bytes={} device_total_bytes={}",
            engine.weights.bytes,
            kv_bytes,
            total - free,
            total
        );
        engine.initialize(dir, draft_path.as_deref(), write, started)?;
        Ok(engine)
    }
}

impl Engine {
    fn initialize(
        &mut self,
        model: &Path,
        draft: Option<&Path>,
        write: bool,
        started: Instant,
    ) -> Result<()> {
        let timer = Instant::now();
        let budget = self.spec.as_ref().map(|_| self.spec_budget);
        self.forward_rows = crate::backend::gpu::calibrate::closure::forward_rows(
            crate::backend::gpu::calibrate::closure::small_rows(self.chunk, self.capacity),
            budget,
            self.spec.as_ref().map(|spec| &spec.draft.config),
        )?;
        let profile = crate::backend::gpu::calibrate::closure::Profile::new(
            &self.config,
            self.capacity,
            self.chunk,
            budget,
            model,
            draft,
            self.spec.as_ref().map(|s| &s.draft.config),
        )?;
        self.blas.declare(self.workspace_rows, &profile.pairs);
        let key = self.device.key.clone();
        let bucket = crate::backend::setup::attention_bucket(self.capacity)?;
        let mut paths: Vec<_> = profile
            .linear
            .iter()
            .map(|&shape| self.blas.choice_path(shape))
            .collect();
        use crate::backend::gpu::calibrate::closure::Attention as Kind;
        for &kind in &profile.attention {
            paths.push(match kind {
                Kind::Decode => crate::backend::gpu::calibrate::cache_path(
                    &self.runtime,
                    &key,
                    bucket,
                    self.capacity,
                    crate::backend::gpu::calibrate::head_geometry(&self.config),
                ),
                Kind::Draft | Kind::Verify | Kind::Tree => {
                    let spec = self
                        .spec
                        .as_ref()
                        .context("attention calibration requires draft geometry")?;
                    let rows = match kind {
                        Kind::Draft => SpecPhase::Draft.rows(spec)?,
                        Kind::Verify => spec.max_verify_rows,
                        Kind::Tree => self.spec_budget.rows(),
                        Kind::Decode => anyhow::bail!("decode attention has no multirow cache"),
                    };
                    let draft = &spec.draft.config;
                    let heads = if kind == Kind::Draft {
                        [
                            draft.num_attention_heads,
                            draft.num_key_value_heads,
                            draft.kv_dim(),
                        ]
                    } else {
                        crate::backend::gpu::calibrate::head_geometry(&self.config)
                    };
                    crate::backend::gpu::calibrate::multi::cache_path(
                        &self.runtime,
                        &key,
                        bucket,
                        crate::backend::setup::MultiShape {
                            rows,
                            causal: kind == Kind::Verify,
                            capacity: self.capacity,
                        },
                        kind == Kind::Tree,
                        heads,
                    )
                }
            });
        }
        if budget.is_some_and(SpecBudget::is_tree) {
            paths.push(crate::backend::gpu::ops::markov::calibrate::cache_path(
                &self.runtime,
                &key,
                self.spec
                    .as_ref()
                    .context("tree draft missing")?
                    .draft
                    .markov_shape(),
            ));
        }
        paths.push(profile.path(&self.runtime, &key)?);
        self.closure.preflight(&paths)?;
        if write {
            let mut scratch = None;
            let c = &self.config;
            if let Some(dense) = self
                .catalog
                .as_mut()
                .and_then(|catalog| catalog.dense.as_mut())
            {
                dense.begin(0, &self.device.stream)?;
            }
            let refs = self
                .catalog
                .as_ref()
                .filter(|catalog| catalog.classic_layers() > 0)
                .map(|catalog| catalog.classic_layer(0))
                .transpose()?;
            let fp16 = self.device.info.arch.fp16_stored_half();
            for &shape in &profile.linear {
                let values = crate::backend::gpu::ops::linear::calibrate::stimulus(
                    shape.rows * shape.input,
                    1,
                    fp16,
                );
                let input = self.device.stream.clone_htod(&values)?;
                if shape.output == c.vocab_size && shape.input == c.hidden_size {
                    self.blas.calibrate_shape(
                        &self.weights.head,
                        &input.slice(..),
                        shape,
                        &mut scratch,
                    )?;
                    continue;
                }
                if let Some(refs) = &refs {
                    let found = [
                        (refs.qkv, c.qkv_dim(), c.hidden_size),
                        (refs.o, c.hidden_size, c.hidden_size),
                        (refs.gu, 2 * c.intermediate_size, c.hidden_size),
                        (refs.down, c.hidden_size, c.intermediate_size),
                    ]
                    .into_iter()
                    .find(|(_, o, i)| *o == shape.output && *i == shape.input);
                    if let Some((weight, _, _)) = found {
                        let weight = crate::backend::gpu::weights::SlotWeight::new(
                            weight,
                            &self.device.stream,
                        )?;
                        self.blas.calibrate_shape(
                            &weight,
                            &input.slice(..),
                            shape,
                            &mut scratch,
                        )?;
                    } else {
                        self.spec
                            .as_ref()
                            .context("draft shape without draft")?
                            .draft
                            .calibrate_shape(
                                &mut self.blas,
                                &input.slice(..),
                                shape,
                                &mut scratch,
                            )?;
                    }
                    continue;
                }
                let layer = self
                    .weights
                    .layers
                    .first()
                    .context("classic layer weights missing")?;
                let weight = [
                    (&layer.qkv, c.qkv_dim(), c.hidden_size),
                    (&layer.o, c.hidden_size, c.hidden_size),
                    (&layer.gu, 2 * c.intermediate_size, c.hidden_size),
                    (&layer.down, c.hidden_size, c.intermediate_size),
                ]
                .into_iter()
                .find(|(_, o, i)| *o == shape.output && *i == shape.input)
                .map(|(w, _, _)| w);
                if let Some(weight) = weight {
                    self.blas
                        .calibrate_shape(weight, &input.slice(..), shape, &mut scratch)?;
                } else {
                    self.spec
                        .as_ref()
                        .context("draft shape without draft")?
                        .draft
                        .calibrate_shape(&mut self.blas, &input.slice(..), shape, &mut scratch)?;
                }
            }
        } else {
            self.blas.load_choices(&profile.linear)?;
        }
        for &kind in &profile.attention {
            match kind {
                Kind::Decode => self.ensure_decode()?,
                Kind::Draft => self
                    .spec
                    .as_mut()
                    .context("draft state missing")?
                    .draft
                    .setup_attention(
                        &self.device,
                        &self.ops,
                        &self.config,
                        &self.runtime,
                        &self.closure,
                    )?,
                Kind::Verify => self.ensure_verification()?,
                Kind::Tree => self.ensure_tree_attention()?,
            }
        }
        if budget.is_some_and(SpecBudget::is_tree) {
            self.spec
                .as_mut()
                .context("draft state missing")?
                .draft
                .setup_markov(&self.device, &self.ops, &self.runtime, &self.closure)?;
        }
        self.device.stream.synchronize()?;
        self.closure.finish(profile, &self.runtime, key)?;
        let choices_ms = timer.elapsed().as_secs_f64() * 1000.0;
        if write {
            return Ok(());
        }
        let capture = Instant::now();
        self.prepare_graphs()?;
        self.closure.expect_captures(self.graphs.len())?;
        self.check_graphs()?;
        self.capture_haru_frames()?;
        let capture_ms = capture.elapsed().as_secs_f64() * 1000.0;
        let restore = Instant::now();
        self.restore_setup()?;
        eprintln!(
            "{}",
            serde_json::json!({"backend_setup_times":{"choices_ms":choices_ms,"graphs_ms":capture_ms,"restore_ms":restore.elapsed().as_secs_f64()*1000.0}})
        );
        self.closure.ready(started)
    }
}

use super::dispatch::ClassicProjection;
use crate::backend::gpu::CudaSlice;
pub(super) enum ProjectionWeight<'a> {
    Streamed(crate::backend::gpu::ops::linear::LinearWeightRef),
    Resident(Option<&'a CudaSlice<bf16>>),
}
pub(super) fn classic_weight<'a>(
    binding: (Option<&WeightCatalog>, usize, ClassicProjection),
    resident: Option<&'a CudaSlice<bf16>>,
) -> Result<ProjectionWeight<'a>> {
    let (catalog, layer, projection) = binding;
    let weight = catalog
        .filter(|catalog| catalog.classic_layers() > 0)
        .map(|catalog| catalog.classic_layer(layer))
        .transpose()?
        .map(|weights| match projection {
            ClassicProjection::Qkv => weights.qkv,
            ClassicProjection::Output => weights.o,
            ClassicProjection::GateUp => weights.gu,
            ClassicProjection::Down => weights.down,
        });
    Ok(match weight {
        Some(w) => ProjectionWeight::Streamed(w),
        None => ProjectionWeight::Resident(resident),
    })
}

pub(super) fn classic_linear(
    blas: &Blas,
    stream: &Arc<CudaStream>,
    weight: ProjectionWeight<'_>,
    x: &crate::backend::gpu::CudaView<'_, bf16>,
    y: &mut crate::backend::gpu::CudaViewMut<'_, bf16>,
    shape: crate::backend::setup::LinearShape,
) -> Result<()> {
    let crate::backend::setup::LinearShape {
        rows,
        output,
        input,
    } = shape;
    match weight {
        ProjectionWeight::Streamed(weight) => {
            let weight = crate::backend::gpu::weights::SlotWeight::new(weight, stream)?;
            blas.linear(&weight, x, y, rows, output, input)
        }
        ProjectionWeight::Resident(weight) => blas.linear(
            weight.context("classic layer weight missing")?,
            x,
            y,
            rows,
            output,
            input,
        ),
    }
}

pub(super) fn classic_norm(
    catalog: Option<&WeightCatalog>,
    i: usize,
    which: super::dispatch::ClassicNorm,
) -> Result<Option<crate::backend::gpu::contracts::Tensor<bf16, 1>>> {
    use super::dispatch::ClassicNorm;
    let Some(catalog) = catalog.filter(|cat| match which {
        ClassicNorm::NextInput => i < cat.classic_layers(),
        _ => cat.classic_layers() > 0,
    }) else {
        return Ok(None);
    };
    let layer = catalog.classic_layer(i)?;
    Ok(Some(match which {
        ClassicNorm::Post => layer.post_norm,
        _ => layer.input_norm,
    }))
}

impl Engine {
    pub(super) fn bind_chain_attention(
        &self,
        rows: usize,
    ) -> Result<crate::backend::gpu::ops::attention::verification::Verification> {
        let calibrated = crate::backend::gpu::calibrate::multi::load(
            &self.device,
            &self.ops,
            &self.config,
            &self.runtime,
            crate::backend::setup::MultiShape {
                rows,
                causal: true,
                capacity: self.capacity,
            },
            &self.closure,
        )
        .context("MQ verification setup calibration")?;
        let (attention, selection) = calibrated.choose(self.capacity)?;
        eprintln!(
            "{}",
            serde_json::json!({"backend_setup":{
                "rows":rows,"attention":attention,"selection":selection,"calibration":calibrated,
                "length":"device position counts prefix KV before the query block"
            }})
        );
        crate::backend::gpu::ops::attention::verification::Verification::with_plan(
            &self.device.ctx,
            &self.device.stream,
            &self.config,
            crate::backend::setup::MultiShape {
                capacity: self.capacity,
                rows,
                causal: true,
            },
            attention,
        )
    }
}

impl Engine {
    pub(super) fn bind_tree_attention(
        &self,
        rows: usize,
    ) -> Result<crate::backend::gpu::ops::attention::verification::Verification> {
        let measured = crate::backend::gpu::calibrate::multi::load_tree(
            &self.device,
            &self.ops,
            &self.config,
            &self.runtime,
            rows,
            self.capacity,
            &self.closure,
        )?;
        let (plan, selection) = measured.choose(self.capacity)?;
        let attention = crate::backend::gpu::ops::attention::verification::Verification::with_plan(
            &self.device.ctx,
            &self.device.stream,
            &self.config,
            crate::backend::setup::MultiShape {
                capacity: self.capacity,
                rows,
                causal: false,
            },
            plan,
        )?;
        eprintln!(
            "{}",
            serde_json::json!({"backend_setup":{"role":"tree","rows":rows,"attention":plan,"selection":selection,"calibration":measured}})
        );
        Ok(attention)
    }
}

impl Engine {
    pub(super) fn finish_flint_profile(&self, dir: &Path) -> Result<()> {
        let profile = crate::backend::gpu::calibrate::closure::Profile::new(
            &self.config,
            self.capacity,
            self.chunk,
            None,
            dir,
            None,
            None,
        )?;
        let bucket = crate::backend::setup::attention_bucket(self.capacity)?;
        let path = crate::backend::gpu::calibrate::cache_path(
            &self.runtime,
            &self.device.key,
            bucket,
            self.capacity,
            crate::backend::gpu::calibrate::head_geometry(&self.config),
        );
        self.closure.preflight(&[path])?;
        self.closure
            .finish(profile, &self.runtime, self.device.key.clone())?;
        Ok(())
    }

    pub(super) fn check_media_architecture(arch: crate::model_spec::Architecture) -> Result<()> {
        let _ = arch;
        Ok(())
    }

    pub(super) fn uses_bucketed_prefill_head(&self, input: crate::backend::Input) -> bool {
        let _ = input;
        false
    }

    pub(super) fn poison_on_step_error(&self) -> bool {
        self.qwen.is_some()
    }

    pub(super) fn workspace_spec_budget(&self) -> Option<crate::backend::SpecBudget> {
        Some(self.spec_budget)
    }

    pub(super) fn prepare_workspace_prefill(&mut self) -> Result<()> {
        self.prepare_prefill_plans()
    }

    pub(super) fn diffusion_logits_ready(&self) -> Option<Result<()>> {
        self.diffusion.as_ref().map(|_| self.canvas_logits_ready())
    }

    pub(super) fn diffusion_logit_values(&self) -> Option<Result<Vec<f32>>> {
        self.diffusion.as_ref().map(|_| self.canvas_logits_f32())
    }

    pub(super) fn diffusion_prefill(
        &mut self,
        ids: &[u32],
        trace: Option<&mut crate::format::trace::Trace>,
        keep: usize,
    ) -> Result<Option<u32>> {
        if self.diffusion.is_none() {
            return Ok(None);
        }
        ensure!(keep == ids.len(), "Clover trace tail is not bound");
        Ok(Some(self.prefill_diffusion(ids, trace)?))
    }

    pub(super) fn dense_chunk_prefill(
        &mut self,
        ids: &[u32],
        trace: Option<&mut crate::format::trace::Trace>,
        keep: usize,
        after_chunk: &mut impl FnMut(&mut Self, &[u32]) -> Result<()>,
    ) -> Result<Option<u32>> {
        if ids.len() > self.chunk
            && self.images.is_none()
            && self.qwen.as_ref().is_some_and(|q| q.prompt.is_some())
        {
            return self
                .prefill_dense_layers(ids, trace, keep, after_chunk)
                .map(Some);
        }
        Ok(None)
    }

    pub(super) fn diffusion_decode(&mut self, graph: bool, traced: bool) -> Result<Option<u32>> {
        if self.diffusion.is_none() {
            return Ok(None);
        }
        ensure!(!traced, "Clover decode trace is not bound");
        self.decode_diffusion(graph).map(Some)
    }

    pub(super) fn check_draft_decode_graph(&self, graph: bool) -> Result<()> {
        ensure!(
            !graph || self.spec.is_none(),
            "graph decode is not declared for draft-enabled engines"
        );
        Ok(())
    }

    pub(super) fn check_tree_rope(spec: &super::state::Spec) -> Result<()> {
        spec.tree
            .as_ref()
            .context("tree state missing")?
            .check_rope()?;
        Ok(())
    }

    pub(super) fn check_dspark_verification(&self) -> Result<()> {
        ensure!(
            self.qwen.is_none() || self.model_spec.moe.is_some(),
            "DSpark verification is not bound for {:?}",
            self.model_spec.architecture
        );
        Ok(())
    }

    pub(super) fn check_dspark_proposal(&self) -> Result<()> {
        ensure!(
            self.qwen.is_none(),
            "Qwen DSpark proposal execution is not bound"
        );
        Ok(())
    }
}
