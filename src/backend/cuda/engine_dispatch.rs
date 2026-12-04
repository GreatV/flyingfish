#[cfg(test)]
use super::deepseek;
#[cfg(feature = "cuda")]
use super::{
    super::flash::Flash,
    engine_state::{HiddenCapture, Spec, Work},
};
use super::{
    Engine,
    capture::Graph,
    engine_state::{SpecPhase, finite_sample_words},
    qwen,
};
#[cfg(feature = "cuda")]
use crate::{
    backend::cuda::{Device, blas::Blas, ops::Ops, weights::WeightCatalog},
    prefix_state::PrefixLogitsCache,
};
use crate::{
    backend::{
        Event, Head, Logits, Settings, SpecBudget, Target, TreeBuilder,
        cuda::{
            decode::Attention,
            ops::{flat, grid},
            verification::Shape,
        },
        gpu::{CudaSlice, CudaStream, DevicePtr, PushKernelArg},
    },
    config::Config,
    prefix_state::PrefixLastInputKind,
    trace::Trace,
};
use anyhow::{Context, Result, ensure};
#[cfg(feature = "cuda")]
use cudarc::driver::sys;
use half::bf16;
#[cfg(feature = "cuda")]
use std::rc::Rc;
use std::{path::Path, sync::Arc, time::Instant};

#[cfg(feature = "cuda")]
fn classic_linear(
    blas: &Blas,
    stream: &Arc<CudaStream>,
    resident: Option<&CudaSlice<bf16>>,
    streamed: Option<super::super::linear::LinearWeightRef>,
    x: &crate::backend::gpu::CudaView<'_, bf16>,
    y: &mut crate::backend::gpu::CudaViewMut<'_, bf16>,
    shape: crate::backend::setup::LinearShape,
) -> Result<()> {
    let crate::backend::setup::LinearShape {
        rows,
        output,
        input,
    } = shape;
    if let Some(weight) = streamed {
        let weight = super::super::weights::SlotWeight::new(weight, stream)?;
        blas.linear(&weight, x, y, rows, output, input)
    } else {
        let weight = resident.context("classic layer weight missing")?;
        blas.linear(weight, x, y, rows, output, input)
    }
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

pub(super) fn trace_value(
    trace: &mut Option<Target<'_>>,
    stream: &Arc<CudaStream>,
    name: &str,
    data: &CudaSlice<bf16>,
    rows: usize,
    width: usize,
) -> Result<()> {
    if let Some(t) = trace.as_mut() {
        ensure!(t.skip < rows, "trace selection is empty");
        let data = stream.clone_dtoh(&data.slice(t.skip * width..rows * width))?;
        t.trace.add(
            format!("{}.{name}", t.prefix),
            vec![1, rows - t.skip, width],
            data.into_iter().map(bf16::to_f32).collect(),
        )?;
    }
    Ok(())
}

pub(in super::super) fn bucketed_prefill_rows(rows: u32, workspace_rows: u32) -> Result<u32> {
    ensure!(
        rows > 0 && rows <= workspace_rows,
        "prefill rows {rows} outside workspace {workspace_rows}"
    );
    if rows <= 16 {
        return Ok(rows);
    }
    Ok(rows.next_power_of_two().min(workspace_rows))
}

pub(in super::super) fn spec_workspace_rows(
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
}

impl SetupMode {
    pub(super) fn writes(self) -> bool {
        match self {
            Self::Ready | Self::Media { .. } => false,
            Self::Prepare => true,
            #[cfg(feature = "cuda")]
            Self::Mtp { .. } => true,
            #[cfg(feature = "cuda")]
            Self::Haru => false,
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
        input: &crate::vision_input::MultimodalInput<'_>,
    ) -> Result<Self> {
        let spec = crate::model_spec::ModelSpec::read(dir)?;
        ensure!(
            matches!(load_dispatch(spec.architecture)?, LoadDispatch::Qwen)
                && spec.moe.is_none()
                && spec.linear_format == crate::model_spec::LinearFormat::Bf16,
            "media-aware dense placement requires a BF16 dense Qwen-family runtime"
        );
        #[cfg(feature = "rocm")]
        ensure!(
            spec.architecture != crate::model_spec::Architecture::Gemma4,
            "Gemma 4 media attention kernels are not built for HIP"
        );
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
        let checkpoint = crate::checkpoint::MappedCheckpoint::open(dir)?;
        let mut reserved_bytes = request;
        for (present, policy) in [
            (audio != 0, crate::checkpoint::LoadPolicy::AudioOnly),
            (vision != 0, crate::checkpoint::LoadPolicy::VisionOnly),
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
            let runtime = super::super::calibrate::runtime_dir(
                settings
                    .runtime_dir
                    .as_deref()
                    .context("expert calibration requires a runtime directory")?,
                dir,
                true,
            )?;
            let closure = super::super::closure::Closure::new(
                true,
                format!(
                    "{:?} --model {dir:?} --device {ordinal} --runtime-dir {runtime:?} calibrate",
                    std::env::current_exe()?,
                ),
            );
            let device = Device::new(ordinal)?;
            let measured = super::super::calibrate::load_experts(
                &device,
                &runtime,
                geometry,
                spec.expert_format.context("MoE expert_format missing")?,
                crate::cpu::expert_ffn::Form::Lane8,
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

    pub(super) fn finish_flint_calibration(&mut self, _dir: &Path, started: Instant) -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            let profile = super::super::closure::Profile::new(
                &self.config,
                self.capacity,
                self.chunk,
                None,
                _dir,
                None,
                None,
            )?;
            let bucket = crate::backend::setup::attention_bucket(self.capacity)?;
            let path = super::super::calibrate::cache_path(
                &self.runtime,
                &self.device.key,
                bucket,
                self.capacity,
                super::super::calibrate::head_geometry(&self.config),
            );
            self.closure.preflight(&[path])?;
            self.closure
                .finish(profile, &self.runtime, self.device.key.clone())?;
        }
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

    #[cfg(feature = "cuda")]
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
                #[cfg(feature = "cuda")]
                return Self::load_diffusion(
                    dir,
                    ordinal,
                    capacity,
                    requested_chunk,
                    settings,
                    model_spec,
                );
                #[cfg(feature = "rocm")]
                {
                    let _ = (
                        dir,
                        ordinal,
                        capacity,
                        requested_chunk,
                        settings,
                        model_spec,
                    );
                    anyhow::bail!("canvas diffusion requires CUDA backend");
                }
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
                #[cfg(not(feature = "cuda"))]
                anyhow::bail!("DeepSeek native operators require CUDA");
                #[cfg(feature = "cuda")]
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
            settings.kv_format == crate::kv::KvFormat::Bf16,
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
        let closure = Rc::new(super::super::closure::Closure::new(write, command));
        let config = Config::read(dir)?;
        let draft_config = draft_path
            .as_deref()
            .map(|path| crate::dspark::DraftConfig::read(path, &config))
            .transpose()?;
        if let Some(draft) = &draft_config {
            ensure!(
                draft.block_size == 7,
                "unsupported Llama DSpark block_size={}; requires block_size=7",
                draft.block_size
            );
            let rows = draft.verify_rows()?;
            ensure!(
                rows <= crate::linear_plan::MAX_SKINNY_ROWS,
                "DSpark block_size={} verify_rows={rows} exceeds skinny bound={}",
                draft.block_size,
                crate::linear_plan::MAX_SKINNY_ROWS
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
        let runtime = super::super::calibrate::runtime_dir(
            settings.runtime_dir.as_deref().context(
                "CUDA attention calibration requires --runtime-dir or FLYINGFISH_RUNTIME_DIR",
            )?,
            dir,
            write,
        )?;
        let device = Device::new(ordinal)?;
        let (free, total) = device.ctx.mem_get_info()?;
        let kv_bytes = capacity
            .checked_mul(config.num_hidden_layers * config.kv_dim() * 4)
            .context("classic dense KV reservation overflow")?;
        let checkpoint = crate::checkpoint::MappedCheckpoint::open(dir)?;
        let manifest = checkpoint.manifest(&model_spec, crate::checkpoint::LoadPolicy::TextOnly)?;
        let fixed_weight_bytes = WeightCatalog::dense_fixed_bytes(&manifest)?;
        let fixed_transient_bytes = fixed_weight_bytes
            .checked_add(kv_bytes)
            .context("classic dense fixed reservation overflow")?;
        let draft_row_bytes = draft_config
            .as_ref()
            .map(|draft| draft.workspace_row_bytes())
            .transpose()?
            .unwrap_or(0);
        let plan = crate::prefill::Plan::new(crate::prefill::WorkspaceRequest {
            capacity,
            requested: requested_chunk,
            free_after_resident: free,
            total,
            alignment: Flash::tile(config.head_dim)?,
            row_bytes: crate::prefill::Plan::classic_row_bytes(&config, draft_row_bytes),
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
        let state = super::super::state::StateStore::new(&model_spec, capacity, s)?;
        let capture_checkpoint = Some(super::super::state::StateCheckpoint::new(
            &state,
            &model_spec,
            1,
            s,
        )?);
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
            #[cfg(feature = "cuda")]
            capture_fail_after_layer: None,
            #[cfg(test)]
            #[cfg(feature = "cuda")]
            capture_fail_stage: None,
            #[cfg(test)]
            flint_window_capture: None,
            qwen: None,
            deepseek_mixer: None,
            deepseek_ffn: None,
            deepseek_engram: None,
            recurrent: None,
            #[cfg(feature = "cuda")]
            diffusion: None,
            hc: None,
            glm_dsa: None,
            moe: None,
            moe_slots: None,
            moe_prefill: None,
            #[cfg(test)]
            moe_test_ffn: None,
            #[cfg(test)]
            flint_legacy_overflow_prefill: false,
            flint_frozen_decode_length: false,
            #[cfg(feature = "cuda")]
            mtp: None,
            #[cfg(feature = "cuda")]
            mtp_state: None,
            #[cfg(feature = "cuda")]
            mtp_epoch: 0,
            images: None,
            qwen_device_prefix: false,
            forward_rows: std::collections::BTreeSet::new(),
            #[cfg(feature = "cuda")]
            graphs: Vec::new(),
            closure,
            poisoned: false,
            spec_budget: settings.spec_budget,
            #[cfg(feature = "cuda")]
            spec_graph: settings.spec_graph,
            #[cfg(feature = "cuda")]
            tree_builder: settings.tree_builder,
            #[cfg(feature = "cuda")]
            compare_builders: false,
            #[cfg(feature = "cuda")]
            profile_rounds: false,
            runtime,
            #[cfg(feature = "cuda")]
            spec: None,
            #[cfg(feature = "cuda")]
            hidden_capture: None,
            #[cfg(feature = "cuda")]
            graph: None,
            weights,
            catalog: Some(catalog),
            #[cfg(feature = "cuda")]
            dense_graphs: Vec::new(),
            state,
            #[cfg(feature = "cuda")]
            capture_checkpoint,
            work,
            ops,
            blas,
            #[cfg(feature = "cuda")]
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
            #[cfg(feature = "cuda")]
            prefix_identity: None,
            #[cfg(feature = "cuda")]
            prefix_identity_load_ms: 0.0,
            logits_cache: PrefixLogitsCache::default(),
            committed_prefix_ids: Vec::new(),
            pending_token: None,
            resident_ids_len: 0,
            last_input_kind: None,
            #[cfg(all(test, feature = "cuda"))]
            diffusion_single_step: false,
            #[cfg(all(test, feature = "cuda"))]
            diffusion_forced_draws: None,
        };
        if let Some(path) = settings.draft_model {
            let path = path.canonicalize()?;
            let draft = super::super::draft::Draft::new(
                &path,
                &engine.device,
                &engine.config,
                engine.capacity,
                engine.workspace_rows,
                &mut engine.blas,
                super::super::markov::ScoreRounding::Bf16,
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
        let (free, total) = engine.device.ctx.mem_get_info()?;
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

    pub(super) fn prepare_prefill_plans(&mut self) -> Result<()> {
        if self.qwen.is_none() {
            self.prepare(self.chunk)?;
            return Ok(());
        }
        let workspace = self.workspace_rows;
        let mut rows: std::collections::BTreeSet<usize> = (1..=workspace.min(16)).collect();
        let mut bucket = 32usize;
        while workspace > 16 && bucket < workspace {
            rows.insert(bucket);
            bucket *= 2;
        }
        rows.insert(workspace);
        for row in rows {
            self.prepare(row)?;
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
        let calibrated = super::super::calibrate::load(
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
        #[cfg(feature = "cuda")]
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
        let calibrated = super::super::calibrate::load_recorded(
            &self.device,
            &self.runtime,
            self.capacity,
            super::super::calibrate::head_geometry(&self.config),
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
            values.into_iter().map(bf16::to_f32).collect(),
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
                (crate::dspark::MIN_MOE_VERIFY_ROWS..=spec.max_verify_rows).contains(&step.rows)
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
            && !(cfg!(feature = "rocm")
                && step.input == crate::backend::Input::Ids
                && self.model_spec.architecture == crate::model_spec::Architecture::Gemma4)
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
        if (cfg!(feature = "rocm") || self.qwen.is_some()) && result.is_err() {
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
                        step.rows <= crate::linear_plan::MAX_SKINNY_ROWS,
                        "chain verification rows={} exceeds skinny bound={}",
                        step.rows,
                        crate::linear_plan::MAX_SKINNY_ROWS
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
            self.run_operator(crate::backend::Operator::Head, 0, step, &mut trace)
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
                    super::super::verification::Query {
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

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_prefill_all(&mut self, ids: &[u32]) -> Result<()> {
        ensure!(!ids.is_empty(), "Gemma 4 prefill requires token IDs");
        self.device.stream.memcpy_htod(ids, &mut self.work.ids)?;
        self.run_step(
            crate::backend::Step {
                rows: ids.len(),
                input: crate::backend::Input::Ids,
                head: Head::All,
                mask: crate::backend::Mask::Causal,
            },
            None,
        )?;
        self.position += ids.len();
        self.device
            .stream
            .memcpy_htod(&[self.position as i32], &mut self.work.position)?;
        self.device
            .stream
            .memcpy_htod(&[(self.position + 1) as i32], &mut self.work.length)?;
        if self.qwen.is_some() && self.position < self.capacity {
            self.state.set_sequence(
                &self.device.stream,
                self.position as u32,
                1,
                self.workspace_rows as u32,
            )?;
        }
        Ok(())
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_prefill_trace(
        &mut self,
        ids: &[u32],
        trace: &mut crate::trace::Trace,
    ) -> Result<()> {
        ensure!(!ids.is_empty(), "Gemma 4 prefill requires token IDs");
        self.device.stream.memcpy_htod(ids, &mut self.work.ids)?;
        self.run_step(
            crate::backend::Step {
                rows: ids.len(),
                input: crate::backend::Input::Ids,
                head: Head::All,
                mask: crate::backend::Mask::Causal,
            },
            Some(Target {
                trace,
                prefix: "",
                skip: 0,
            }),
        )?;
        self.position += ids.len();
        self.device
            .stream
            .memcpy_htod(&[self.position as i32], &mut self.work.position)?;
        self.device
            .stream
            .memcpy_htod(&[(self.position + 1) as i32], &mut self.work.length)?;
        if self.qwen.is_some() && self.position < self.capacity {
            self.state.set_sequence(
                &self.device.stream,
                self.position as u32,
                1,
                self.workspace_rows as u32,
            )?;
        }
        Ok(())
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_vision_trace(
        &mut self,
        input: &crate::vision_input::MultimodalInput<'_>,
        identities: &[u32],
        trace: &mut crate::trace::Trace,
        features_only: bool,
    ) -> Result<()> {
        trace.set_device(&self.device.info.name)?;
        if features_only {
            self.gemma_media_features_trace(input, trace)?;
            self.gemma_prefill_all(identities)?;
        } else {
            self.prepare_multimodal(input, Some(trace))?;
            self.gemma_prefill_trace(identities, trace)?;
        }
        let q = self.qwen.as_ref().context("Gemma runtime missing")?;
        ensure!(
            q.vision_encode_calls == usize::from(!input.grids.is_empty())
                && q.audio_encode_calls
                    == if matches!(
                        self.model_spec.audio,
                        Some(crate::model_spec::AudioConfig::Raw(_))
                    ) {
                        usize::from(!input.audio.is_empty())
                    } else {
                        input.audio.len()
                    },
            "media encoder call counts differ from the requested modalities"
        );
        Ok(())
    }

    #[cfg(all(test, feature = "cuda"))]
    fn gemma_media_features_trace(
        &mut self,
        input: &crate::vision_input::MultimodalInput<'_>,
        trace: &mut crate::trace::Trace,
    ) -> Result<()> {
        self.prepare_multimodal(input, None)?;
        let images = self.images.as_ref().context("media features missing")?;
        let values = self.device.stream.clone_dtoh(&images.features)?;
        let width = self.model_spec.hidden as usize;
        trace.add(
            "media_features".into(),
            vec![values.len() / width, width],
            media_feature_values(&values, self.device.info.arch.fp16_stored_half()),
        )
    }

    #[cfg(test)]
    pub(crate) fn gemma_encoder_calls(&self) -> Result<(usize, usize)> {
        let q = self.qwen.as_ref().context("Gemma runtime missing")?;
        Ok((q.vision_encode_calls, q.audio_encode_calls))
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_decode_trace(
        &mut self,
        token: u32,
        trace: &mut crate::trace::Trace,
    ) -> Result<()> {
        self.set_token(token)?;
        self.run_decode_step(Some(Target {
            trace,
            prefix: "",
            skip: 0,
        }))?;
        self.position += 1;
        self.pending_token = Some(self.token()?);
        Ok(())
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_rope_table(&self, full: bool, positions: &[usize]) -> Result<Vec<bf16>> {
        self.qwen
            .as_ref()
            .context("Gemma 4 runtime missing")?
            .gemma_rope_table(&self.device.stream, full, positions, self.capacity)
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_position(&self) -> Result<(usize, i32)> {
        Ok((
            self.position,
            self.device.stream.clone_dtoh(&self.work.position)?[0],
        ))
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_hidden_state(&self) -> Result<(Vec<bf16>, Vec<bf16>)> {
        let h = self.model_spec.hidden as usize;
        Ok((
            self.device.stream.clone_dtoh(&self.work.x.slice(..h))?,
            self.device.stream.clone_dtoh(&self.work.n.slice(..h))?,
        ))
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_exit_probe(
        &mut self,
        x: &[bf16],
        branch: &[bf16],
    ) -> Result<(Vec<bf16>, Vec<bf16>)> {
        let hidden = self.model_spec.hidden as usize;
        ensure!(
            self.model_spec.per_layer_input.is_none()
                && !x.is_empty()
                && x.len() == branch.len()
                && x.len().is_multiple_of(hidden),
            "invalid no-PLE layer-exit probe"
        );
        let rows = x.len() / hidden;
        self.device
            .stream
            .memcpy_htod(x, &mut self.work.x.slice_mut(..x.len()))?;
        self.device
            .stream
            .memcpy_htod(branch, &mut self.work.out.slice_mut(..branch.len()))?;
        self.run_operator(
            crate::backend::Operator::NextNorm,
            0,
            crate::backend::Step {
                rows,
                input: crate::backend::Input::Ids,
                head: Head::None,
                mask: crate::backend::Mask::Causal,
            },
            &mut None,
        )?;
        Ok((
            self.device
                .stream
                .clone_dtoh(&self.work.x.slice(..x.len()))?,
            self.device
                .stream
                .clone_dtoh(&self.work.n.slice(..x.len()))?,
        ))
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_all_logits(&self, row: usize) -> Result<Vec<bf16>> {
        self.qwen
            .as_ref()
            .context("Gemma 4 runtime missing")?
            .gemma_logits(&self.device.stream, row, self.model_spec.vocab as usize)
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_linear_plan_receipt(&self) -> Result<serde_json::Value> {
        self.blas.bound_plan_receipt()
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_workspace(&self, rows: usize, capacity: usize) -> Result<usize> {
        qwen::Runtime::workspace(
            &self.model_spec,
            rows,
            capacity,
            crate::gdn_plan::GdnPolicy::P2,
            1,
            Some(&self.device.stream),
        )
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_scratch_len(&self) -> usize {
        self.qwen
            .as_ref()
            .map_or(0, |runtime| runtime.scratch.len())
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_layers_probe(
        &mut self,
        ids: &[u32],
        input: &[bf16],
        layers: usize,
        trace: &mut crate::trace::Trace,
    ) -> Result<()> {
        let width = self.model_spec.hidden as usize;
        ensure!(
            !ids.is_empty()
                && input.len() == ids.len() * width
                && layers > 0
                && layers <= self.config.num_hidden_layers
                && self.position + ids.len() <= self.capacity,
            "Gemma layer probe extent"
        );
        let token = self.position != 0;
        if token {
            ensure!(ids.len() == 1, "cached layer probe requires one token");
            self.set_token(ids[0])?;
            self.ensure_decode()?;
        } else {
            self.device
                .stream
                .memcpy_htod(ids, &mut self.work.ids.slice_mut(..ids.len()))?;
        }
        self.device
            .stream
            .memcpy_htod(&[self.position as i32], &mut self.work.position)?;
        self.device
            .stream
            .memcpy_htod(&[(self.position + 1) as i32], &mut self.work.length)?;
        self.state.set_sequence(
            &self.device.stream,
            self.position as u32,
            u32::try_from(ids.len())?,
            self.workspace_rows as u32,
        )?;
        let step = crate::backend::Step {
            rows: ids.len(),
            input: if token {
                crate::backend::Input::Token
            } else {
                crate::backend::Input::Ids
            },
            head: Head::None,
            mask: crate::backend::Mask::Causal,
        };
        let prefix = if trace.all_layers { "" } else { "layer_rule_a" };
        let boundaries_only = trace.all_layers;
        let mut target = Some(Target {
            trace,
            prefix,
            skip: 0,
        });
        if boundaries_only {
            self.run_operator(crate::backend::Operator::Embed, 0, step, &mut None)?;
            trace_value(
                &mut target,
                &self.device.stream,
                "embed",
                &self.work.x,
                ids.len(),
                width,
            )?;
        } else {
            self.run_operator(crate::backend::Operator::Embed, 0, step, &mut target)?;
        }
        self.device
            .stream
            .memcpy_htod(input, &mut self.work.x.slice_mut(..input.len()))?;
        for layer in 0..layers {
            if boundaries_only {
                self.run_layer(layer, step, &mut None)?;
                trace_value(
                    &mut target,
                    &self.device.stream,
                    &layer.to_string(),
                    &self.work.x,
                    ids.len(),
                    width,
                )?;
            } else {
                self.run_layer(layer, step, &mut target)?;
            }
        }
        self.position += ids.len();
        self.device
            .stream
            .memcpy_htod(&[self.position as i32], &mut self.work.position)?;
        self.device
            .stream
            .memcpy_htod(&[(self.position + 1) as i32], &mut self.work.length)?;
        if self.position < self.capacity {
            self.state.set_sequence(
                &self.device.stream,
                self.position as u32,
                1,
                self.workspace_rows as u32,
            )?;
        }
        Ok(())
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_media_prefix_probe(
        &mut self,
        input: &crate::vision_input::MultimodalInput<'_>,
        fixed: &[bf16],
        trace: &mut crate::trace::Trace,
    ) -> Result<()> {
        ensure!(
            self.config.num_hidden_layers == 6,
            "media prefix depth differs"
        );
        trace.set_device(&self.device.info.name)?;
        self.gemma_media_features_trace(input, trace)?;
        let identities: Vec<_> = input
            .input_ids
            .iter()
            .zip(input.modality_ids)
            .map(|(id, modality)| if matches!(modality, 1 | 3) { 0 } else { *id })
            .collect();
        self.gemma_layers_probe(&identities, fixed, 6, trace)?;
        ensure!(
            self.gemma_encoder_calls()? == (1, 0),
            "prefix media call count differs"
        );
        Ok(())
    }

    pub fn verification_logits(&self, row: usize) -> Result<Vec<f32>> {
        let spec = self.spec.as_ref().context("draft state is not enabled")?;
        ensure!(
            row < spec.active_rows,
            "verification logit row {row} exceeds active rows {}",
            spec.active_rows
        );
        let n = self.config.vocab_size;
        Ok(self
            .device
            .stream
            .clone_dtoh(&spec.logits.slice(row * n..(row + 1) * n))?
            .into_iter()
            .map(bf16::to_f32)
            .collect())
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
        let program = crate::model::layer_program(&self.model_spec, layer)?;
        let stages: &[crate::model::LayerStage] = match &program {
            crate::model::LayerProgram::Standard(stages) => &stages[..],
            crate::model::LayerProgram::Hc(stages) => &stages[..],
            crate::model::LayerProgram::PerLayerInput(stages) => &stages[..],
        };
        let pair = matches!(program, crate::model::LayerProgram::Hc(_)) && trace.is_none();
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
        stage: crate::model::LayerStage,
        layer: usize,
        step: crate::backend::Step<'_>,
        trace: &mut Option<Target<'_>>,
    ) -> Result<()> {
        #[cfg(test)]
        let _d1_range = deepseek::census_range(
            self.deepseek_mixer.is_some(),
            self.position,
            &format!("layer={layer} stage={position}:{stage:?}"),
        );
        match stage {
            crate::model::LayerStage::Common(op) => self.run_operator(op, layer, step, trace)?,
            crate::model::LayerStage::Mixer(mixer) => self.run_mixer(mixer, layer, step, trace)?,
            crate::model::LayerStage::Ffn => self.run_ffn(layer, step, trace)?,
            crate::model::LayerStage::Hc(kind) => self.run_hc_stage(position, kind, layer, step)?,
            crate::model::LayerStage::PerLayerInput => {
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
        kind: crate::model::HcStage,
        layer: usize,
        step: crate::backend::Step<'_>,
    ) -> Result<()> {
        let rows = if matches!(step.mask, crate::backend::Mask::Tree { .. }) {
            self.spec_budget.rows()
        } else {
            step.rows
        };
        let runtime = self.hc.as_mut().context("mHC runtime is not bound")?;
        let plan = crate::model::hc_stage_plan(stage, kind, runtime.binding.policy)?;
        match plan {
            crate::model::HcStagePlan::Pre { sublayer, source } => runtime.hc_pre(
                &self.device.stream,
                layer,
                sublayer,
                source,
                rows,
                &mut self.work.x,
            ),
            crate::model::HcStagePlan::Post { sublayer } => {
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
                for op in crate::model::LLAMA_MIXER {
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
        #[cfg(feature = "cuda")]
        let linear_rows = rows;
        #[cfg(feature = "rocm")]
        let linear_rows = bucketed_prefill_rows(rows as u32, self.workspace_rows as u32)? as usize;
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
        let fd = f as i32;
        let qh = c.num_attention_heads as i32;
        let kh = c.num_key_value_heads as i32;
        let dim = c.head_dim as i32;
        let cap = self.capacity as i32;
        let resident = self.weights.layers.get(i);
        match op {
            crate::backend::Operator::Embed => {
                #[cfg(feature = "cuda")]
                let refs = match self.catalog.as_ref() {
                    Some(catalog) if catalog.classic_layers() > 0 => {
                        Some(catalog.classic_layer(i)?)
                    }
                    _ => None,
                };
                #[cfg(feature = "cuda")]
                let input_norm = match &refs {
                    Some(refs) => Some(refs.input_norm),
                    None => resident
                        .and_then(|layer| layer.input_norm.as_ref())
                        .map(|weight| super::super::contracts::view(weight, s, 0, [h as u32], [1]))
                        .transpose()?,
                };
                #[cfg(not(feature = "cuda"))]
                let input_norm = resident
                    .and_then(|layer| layer.input_norm.as_ref())
                    .map(|weight| super::super::contracts::view(weight, s, 0, [h as u32], [1]))
                    .transpose()?;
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
                            super::super::tree::EmbedOut {
                                ids: &mut w.ids,
                                x: &mut w.x,
                                y: &mut w.n,
                            },
                            c,
                        )?;
                    }
                } else {
                    let ids = if use_token { &w.token } else { &w.ids };
                    unsafe {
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
                    }
                }
                trace_value(trace, s, "embed", &w.x, trace_rows, h)?;
            }
            crate::backend::Operator::Norm => {
                // The layer-0 norm runs in Embed; Norm has no work on other layers.
            }
            crate::backend::Operator::Qkv => {
                #[cfg(feature = "cuda")]
                let refs = match self.catalog.as_ref() {
                    Some(catalog) if catalog.classic_layers() > 0 => {
                        Some(catalog.classic_layer(i)?)
                    }
                    _ => None,
                };
                #[cfg(feature = "cuda")]
                classic_linear(
                    &self.blas,
                    s,
                    resident.map(|layer| &layer.qkv),
                    refs.as_ref().map(|refs| refs.qkv),
                    &w.n.slice(..linear_rows * h),
                    &mut w.qkv.slice_mut(..linear_rows * c.qkv_dim()),
                    crate::backend::setup::LinearShape {
                        rows: linear_rows,
                        output: c.qkv_dim(),
                        input: h,
                    },
                )
                .with_context(|| format!("layer {i} qkv"))?;
                #[cfg(not(feature = "cuda"))]
                self.blas
                    .linear(
                        &resident.context("classic layer weight missing")?.qkv,
                        &w.n.slice(..linear_rows * h),
                        &mut w.qkv.slice_mut(..linear_rows * c.qkv_dim()),
                        linear_rows,
                        c.qkv_dim(),
                        h,
                    )
                    .with_context(|| format!("layer {i} qkv"))?;
                if i == self.trace_layer {
                    trace_value(trace, s, "debug.norm1", &w.n, trace_rows, h)?;
                    trace_value(trace, s, "debug.qkv", &w.qkv, trace_rows, c.qkv_dim())?;
                }
            }
            crate::backend::Operator::RopeKv => {
                unsafe {
                    // Fused rotation + KV write over rows x heads x (head_dim/2) element pairs.
                    let kv = &mut self.state.kv[i];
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
                }
            }
            crate::backend::Operator::Attention => {
                self.run_attention(i, step)?;
            }
            crate::backend::Operator::Output => {
                #[cfg(feature = "cuda")]
                let refs = match self.catalog.as_ref() {
                    Some(catalog) if catalog.classic_layers() > 0 => {
                        Some(catalog.classic_layer(i)?)
                    }
                    _ => None,
                };
                #[cfg(feature = "cuda")]
                classic_linear(
                    &self.blas,
                    s,
                    resident.map(|layer| &layer.o),
                    refs.as_ref().map(|refs| refs.o),
                    &w.attn.slice(..linear_rows * h),
                    &mut w.out.slice_mut(..linear_rows * h),
                    crate::backend::setup::LinearShape {
                        rows: linear_rows,
                        output: h,
                        input: h,
                    },
                )
                .with_context(|| format!("layer {i} output projection"))?;
                #[cfg(not(feature = "cuda"))]
                self.blas
                    .linear(
                        &resident.context("classic layer weight missing")?.o,
                        &w.attn.slice(..linear_rows * h),
                        &mut w.out.slice_mut(..linear_rows * h),
                        linear_rows,
                        h,
                        h,
                    )
                    .with_context(|| format!("layer {i} output projection"))?;
                if i == self.trace_layer {
                    trace_value(trace, s, "debug.rope", &w.qkv, trace_rows, c.qkv_dim())?;
                    trace_value(trace, s, "debug.attention", &w.attn, trace_rows, h)?;
                    trace_value(trace, s, "debug.o", &w.out, trace_rows, h)?;
                }
            }
            crate::backend::Operator::PostNorm => {
                #[cfg(feature = "cuda")]
                let refs = match self.catalog.as_ref() {
                    Some(catalog) if catalog.classic_layers() > 0 => {
                        Some(catalog.classic_layer(i)?)
                    }
                    _ => None,
                };
                #[cfg(feature = "cuda")]
                let post_norm = match &refs {
                    Some(refs) => Some(refs.post_norm),
                    None => resident
                        .and_then(|layer| layer.post_norm.as_ref())
                        .map(|weight| super::super::contracts::view(weight, s, 0, [h as u32], [1]))
                        .transpose()?,
                };
                #[cfg(not(feature = "cuda"))]
                let post_norm = resident
                    .and_then(|layer| layer.post_norm.as_ref())
                    .map(|weight| super::super::contracts::view(weight, s, 0, [h as u32], [1]))
                    .transpose()?;
                let post_norm = post_norm.context("weighted post norm missing")?;
                w.add_norm(&self.ops, s, &post_norm, rows, c)?;
            }
            crate::backend::Operator::GateUp => {
                #[cfg(feature = "cuda")]
                let refs = match self.catalog.as_ref() {
                    Some(catalog) if catalog.classic_layers() > 0 => {
                        Some(catalog.classic_layer(i)?)
                    }
                    _ => None,
                };
                #[cfg(feature = "cuda")]
                classic_linear(
                    &self.blas,
                    s,
                    resident.map(|layer| &layer.gu),
                    refs.as_ref().map(|refs| refs.gu),
                    &w.n.slice(..linear_rows * h),
                    &mut w.gu.slice_mut(..linear_rows * 2 * f),
                    crate::backend::setup::LinearShape {
                        rows: linear_rows,
                        output: 2 * f,
                        input: h,
                    },
                )
                .with_context(|| format!("layer {i} gate/up"))?;
                #[cfg(not(feature = "cuda"))]
                self.blas
                    .linear(
                        &resident.context("classic layer weight missing")?.gu,
                        &w.n.slice(..linear_rows * h),
                        &mut w.gu.slice_mut(..linear_rows * 2 * f),
                        linear_rows,
                        2 * f,
                        h,
                    )
                    .with_context(|| format!("layer {i} gate/up"))?;
                if i == self.trace_layer {
                    trace_value(trace, s, "debug.norm2", &w.n, trace_rows, h)?;
                    trace_value(trace, s, "debug.gu", &w.gu, trace_rows, 2 * f)?;
                }
            }
            crate::backend::Operator::Activate => {
                let cfg = super::super::ops::silu_mul_grid(
                    rows,
                    f,
                    w.gu.device_ptr(s).0,
                    w.act.device_ptr(s).0,
                )?;
                unsafe {
                    s.launch_builder(&self.ops.act)
                        .arg(&w.gu)
                        .arg(&mut w.act)
                        .arg(&nr)
                        .arg(&fd)
                        .arg(&(self.ops.swiglu_rounding() as i32))
                        .launch(cfg)?;
                }
            }
            crate::backend::Operator::Down => {
                #[cfg(feature = "cuda")]
                let refs = match self.catalog.as_ref() {
                    Some(catalog) if catalog.classic_layers() > 0 => {
                        Some(catalog.classic_layer(i)?)
                    }
                    _ => None,
                };
                #[cfg(feature = "cuda")]
                classic_linear(
                    &self.blas,
                    s,
                    resident.map(|layer| &layer.down),
                    refs.as_ref().map(|refs| refs.down),
                    &w.act.slice(..linear_rows * f),
                    &mut w.out.slice_mut(..linear_rows * h),
                    crate::backend::setup::LinearShape {
                        rows: linear_rows,
                        output: h,
                        input: f,
                    },
                )
                .with_context(|| format!("layer {i} down"))?;
                #[cfg(not(feature = "cuda"))]
                self.blas
                    .linear(
                        &resident.context("classic layer weight missing")?.down,
                        &w.act.slice(..linear_rows * f),
                        &mut w.out.slice_mut(..linear_rows * h),
                        linear_rows,
                        h,
                        f,
                    )
                    .with_context(|| format!("layer {i} down"))?;
                if i == self.trace_layer {
                    trace_value(trace, s, "debug.act", &w.act, trace_rows, f)?;
                    trace_value(trace, s, "debug.down", &w.out, trace_rows, h)?;
                }
            }
            crate::backend::Operator::NextNorm => {
                #[cfg(feature = "cuda")]
                let next_norm = match self.catalog.as_ref() {
                    Some(catalog) if i + 1 < catalog.classic_layers() => {
                        Some(catalog.classic_layer(i + 1)?.input_norm)
                    }
                    _ => self
                        .weights
                        .layers
                        .get(i + 1)
                        .and_then(|layer| layer.input_norm.as_ref())
                        .map(|weight| super::super::contracts::view(weight, s, 0, [h as u32], [1]))
                        .transpose()?,
                };
                #[cfg(not(feature = "cuda"))]
                let next_norm = self
                    .weights
                    .layers
                    .get(i + 1)
                    .and_then(|layer| layer.input_norm.as_ref())
                    .map(|weight| super::super::contracts::view(weight, s, 0, [h as u32], [1]))
                    .transpose()?;
                let weight = match next_norm {
                    Some(weight) => weight,
                    None => super::super::contracts::view(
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
                        use super::super::contracts::TensorMut;
                        use super::super::ops::{
                            ResidualRmsCapture, ResidualRmsInput, RmsMode, RmsOptions,
                        };
                        let taps = binding.taps;
                        let mut x = TensorMut(super::super::contracts::view(
                            &w.x,
                            s,
                            0,
                            [rows as u32, 1, h as u32],
                            [h as u64, h as u64, 1],
                        )?);
                        let mut y = TensorMut(super::super::contracts::view(
                            &w.n,
                            s,
                            0,
                            [rows as u32, 1, h as u32],
                            [h as u64, h as u64, 1],
                        )?);
                        let mut capture = TensorMut(super::super::contracts::view(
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
                                    residual: super::super::contracts::view(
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
            .linear_rows(rows as u32, crate::op_contract::ExecutionPhase::Prefill)?
            as usize;
        let w = &mut self.work;
        self.blas.linear_typed(
            crate::op_contract::ExecutionPhase::Prefill,
            super::super::linear::LinearWeightRef::Bf16(weight),
            qwen::matrix(
                &w.n,
                &self.device.stream,
                0,
                linear_rows,
                self.config.hidden_size,
            )?,
            &mut super::super::contracts::TensorMut(qwen::matrix(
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
                .launch(super::super::ops::grid(1, 128))?;
            if finalize {
                self.device
                    .stream
                    .launch_builder(&normalize)
                    .arg(w.embedding.as_mut().context("embedding output missing")?)
                    .arg(&768i32)
                    .launch(super::super::ops::grid(1, 128))?;
            }
        }
        Ok(())
    }

    pub fn embed(
        &mut self,
        input: &crate::vision_input::MultimodalInput<'_>,
        mask: &[bool],
        trace: Option<&mut Trace>,
    ) -> Result<Vec<f32>> {
        let ids = input.input_ids;
        ensure!(
            ids.len() == mask.len(),
            "embedding mask length differs from input"
        );
        ensure!(
            mask.iter().any(|&valid| valid),
            "embedding mask has no valid tokens"
        );
        let valid = mask.iter().position(|&valid| !valid).unwrap_or(mask.len());
        ensure!(
            mask[valid..].iter().all(|&valid| !valid),
            "embedding requires right-padded inputs"
        );
        ensure!(
            !self.poisoned && self.position == 0 && self.images.is_none(),
            "embedding requires a healthy, reset sequence"
        );
        ensure!(
            input.modality_ids.len() == ids.len(),
            "embedding modality length differs from input"
        );
        let ids = &ids[..valid];
        let mask = &mask[..valid];
        let packed = crate::vision_input::MultimodalInput {
            input_ids: ids,
            modality_ids: &input.modality_ids[..valid],
            pixel_values: input.pixel_values,
            grids: input.grids,
            audio: input.audio,
        };
        let media = !packed.pixel_values.is_empty()
            || !packed.grids.is_empty()
            || !packed.audio.is_empty()
            || packed.modality_ids.iter().any(|&modality| modality != 0);
        ensure!(
            ids.len() <= self.chunk,
            "bidirectional embedding input exceeds the whole-input prefill workspace"
        );
        self.device.stream.memcpy_htod(
            mask,
            self.work
                .embedding_mask
                .as_mut()
                .context("embedding mask missing")?,
        )?;
        self.device.stream.memset_zeros(
            self.work
                .embedding
                .as_mut()
                .context("embedding output missing")?,
        )?;
        if media {
            self.prefill_multimodal(&packed, trace)?;
        } else {
            self.prefill_inner(ids, trace, ids.len())?;
        }
        let output = self.device.stream.clone_dtoh(
            self.work
                .embedding
                .as_ref()
                .context("embedding output missing")?,
        )?;
        #[cfg(test)]
        let encoder_calls = self.gemma_encoder_calls()?;
        self.reset()?;
        #[cfg(test)]
        {
            let q = self.qwen.as_mut().context("Gemma runtime missing")?;
            q.vision_encode_calls = encoder_calls.0;
            q.audio_encode_calls = encoder_calls.1;
        }
        Ok(output)
    }

    pub fn prefill(&mut self, ids: &[u32], trace: Option<&mut Trace>) -> Result<u32> {
        ensure!(
            self.model_spec.architecture != crate::model_spec::Architecture::EmbeddingGemma2,
            "EmbeddingGemma-2 requires the embedding entry point"
        );
        self.prefill_inner(ids, trace, ids.len())
    }

    pub fn prefill_tail(&mut self, ids: &[u32], trace: &mut Trace, keep: usize) -> Result<u32> {
        ensure!(
            keep > 0 && keep <= ids.len(),
            "invalid hidden trace tail length {keep}"
        );
        self.prefill_inner(ids, Some(trace), keep)
    }

    pub(super) fn prefill_inner(
        &mut self,
        ids: &[u32],
        trace: Option<&mut Trace>,
        keep: usize,
    ) -> Result<u32> {
        if self.recurrent.is_some() {
            return self.prefill_recurrent(ids, ids.len(), trace, keep);
        }
        #[cfg(feature = "cuda")]
        if self.diffusion.is_some() {
            ensure!(keep == ids.len(), "Clover trace tail is not bound");
            return self.prefill_diffusion(ids, trace);
        }
        self.prefill_chunks(ids, trace, keep, |_, _| Ok(()))
    }

    pub(super) fn prefill_chunks(
        &mut self,
        ids: &[u32],
        mut trace: Option<&mut Trace>,
        keep: usize,
        mut after_chunk: impl FnMut(&mut Self, &[u32]) -> Result<()>,
    ) -> Result<u32> {
        self.closure.assert_ready()?;
        ensure!(
            !self.poisoned,
            "tree transaction failed; reset/reload is required"
        );
        ensure!(!ids.is_empty(), "empty input token ids");
        let all_layers = trace.as_ref().is_some_and(|t| t.all_layers);
        ensure!(
            !all_layers
                || (self.qwen.is_some()
                    && self.position == 0
                    && ids.len() <= self.chunk
                    && keep == ids.len()),
            "all-layer trace requires one complete Qwen prefill from position zero"
        );
        ensure!(
            self.position + ids.len() <= self.capacity,
            "prefill exceeds KV capacity"
        );
        ensure!(
            ids.iter().all(|&x| (x as usize) < self.config.vocab_size),
            "input token id outside vocabulary"
        );
        if self.model_spec.moe.is_some()
            && !matches!(
                self.model_spec.architecture,
                crate::model_spec::Architecture::DeepseekV41
                    | crate::model_spec::Architecture::Glm5Next
            )
        {
            return self.prefill_moe_chunks(ids, trace, keep, &mut after_chunk);
        }
        #[cfg(feature = "cuda")]
        if ids.len() > self.chunk
            && self.images.is_none()
            && self.qwen.as_ref().is_some_and(|q| q.prompt.is_some())
        {
            return self.prefill_dense_layers(ids, trace, keep, &mut after_chunk);
        }
        let trace_start = self.position + ids.len() - keep;
        let end = self.position + ids.len();
        if matches!(
            self.model_spec.architecture,
            crate::model_spec::Architecture::DeepseekV41
                | crate::model_spec::Architecture::Glm5Next
        ) && let Some(slots) = self.moe_slots.as_mut()
        {
            slots.accumulate_prefill();
        }
        let mut part = 0usize;
        let mut consumed = 0;
        while consumed < ids.len() {
            let rows = self.chunk.min(ids.len() - consumed);
            let count = if self.model_spec.architecture == crate::model_spec::Architecture::Gemma4
                && self.model_spec.per_layer_input.is_none()
                && let Some(images) = &self.images
            {
                images.positions.chunk_end(self.position, rows, end)? - self.position
            } else {
                rows
            };
            let chunk = &ids[consumed..consumed + count];
            self.prepare_deepseek_engram(chunk, None)?;
            let skip = trace_start.saturating_sub(self.position).min(chunk.len());
            let selected = trace.is_some() && skip < chunk.len();
            self.prepare_prefill_rows(chunk.len())?;
            if self.qwen.is_some() {
                self.state.set_sequence(
                    &self.device.stream,
                    self.position as u32,
                    chunk.len() as u32,
                    self.workspace_rows as u32,
                )?;
            }
            self.device
                .stream
                .memcpy_htod(chunk, &mut self.work.ids.slice_mut(..chunk.len()))?;
            self.resident_ids_len = chunk.len();
            self.last_input_kind = Some(PrefixLastInputKind::PrefillChunk);
            self.device
                .stream
                .memcpy_htod(&[self.position as i32], &mut self.work.position)?;
            let prefix = if all_layers {
                "layer".to_owned()
            } else {
                format!("prefill.{part}")
            };
            self.forward(
                chunk.len(),
                false,
                self.position + chunk.len() == end,
                if selected {
                    trace.as_deref_mut().map(|t| Target {
                        trace: t,
                        prefix: prefix.as_str(),
                        skip,
                    })
                } else {
                    None
                },
            )?;
            after_chunk(self, chunk)?;
            if selected {
                part += 1;
            }
            if self.spec.is_some() {
                self.inject_capture(chunk.len(), self.position, None)?;
            }
            self.committed_prefix_ids.extend_from_slice(chunk);
            self.position += chunk.len();
            consumed += count;
        }
        self.device
            .stream
            .memcpy_htod(&[self.position as i32], &mut self.work.position)?;
        self.device
            .stream
            .memcpy_htod(&[(self.position + 1) as i32], &mut self.work.length)?;
        if self.qwen.is_some() && self.position < self.capacity {
            self.state.set_sequence(
                &self.device.stream,
                self.position as u32,
                1,
                self.workspace_rows as u32,
            )?;
        }
        if self.model_spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
            return Ok(0);
        }
        if matches!(
            self.model_spec.architecture,
            crate::model_spec::Architecture::DeepseekV41
                | crate::model_spec::Architecture::Glm5Next
        ) && let Some(slots) = self.moe_slots.as_mut()
        {
            slots.freeze_prefill_rank()?;
        }
        let pending_next_token = self.token()?;
        self.pending_token = Some(pending_next_token);
        Ok(pending_next_token)
    }

    pub(super) fn advance(&mut self, graph: bool, trace: Option<(&mut Trace, &str)>) -> Result<()> {
        #[cfg(feature = "cuda")]
        ensure!(
            !graph || self.spec.is_none(),
            "graph decode is not declared for draft-enabled engines"
        );

        self.closure.assert_ready()?;
        ensure!(
            !self.poisoned,
            "tree transaction failed; reset/reload is required"
        );
        ensure!(self.position < self.capacity, "decode exceeds KV capacity");
        ensure!(
            !graph || trace.is_none(),
            "graph tracing is unsupported; use eager tracing"
        );
        let committed_token = if self.model_spec.architecture
            == crate::model_spec::Architecture::Llama
            && self.spec.is_none()
            && self.deepseek_engram.is_none()
        {
            None
        } else {
            let token = match self.pending_token {
                Some(token) => token,
                None => self.token()?,
            };
            self.prepare_deepseek_engram(&[token], None)?;
            Some(token)
        };
        if graph {
            {
                let result = if self.model_spec.architecture
                    == crate::model_spec::Architecture::Glm5Next
                {
                    #[cfg(feature = "cuda")]
                    let launched = self.run_glm_graph();
                    #[cfg(feature = "rocm")]
                    let launched = Err(anyhow::anyhow!("GLM HIP graph decode is not bound"));
                    launched
                } else if self.deepseek_mixer.is_some() {
                    #[cfg(feature = "cuda")]
                    let launched = self.run_deepseek_graph();
                    #[cfg(feature = "rocm")]
                    let launched = Err(anyhow::anyhow!("DeepSeek HIP graph decode is not bound"));
                    launched
                } else if self.moe.is_some() {
                    self.run_moe_graph(1)
                } else if let Some(graph) = &self.graph {
                    graph.launch()
                } else if self.dense_streaming() {
                    self.run_dense_graph()
                } else {
                    anyhow::bail!("decode graph is not captured");
                };
                if let Err(error) = result {
                    self.poisoned = true;
                    return Err(error);
                }
                self.logits_cache.mark_valid();
            }
        } else {
            self.run_decode_step(trace.map(|(trace, prefix)| Target {
                trace,
                prefix,
                skip: 0,
            }))?;
        }
        if let Some(token) = committed_token {
            self.committed_prefix_ids.push(token);
        }
        self.pending_token = None;
        self.last_input_kind = Some(PrefixLastInputKind::DecodeToken);
        self.position += 1;
        Ok(())
    }

    pub fn decode(&mut self, graph: bool, trace: Option<(&mut Trace, &str)>) -> Result<u32> {
        #[cfg(feature = "cuda")]
        if self.diffusion.is_some() {
            ensure!(trace.is_none(), "Clover decode trace is not bound");
            return self.decode_diffusion(graph);
        }
        self.advance(graph, trace)?;
        let pending_next_token = self.token()?;
        self.pending_token = Some(pending_next_token);
        Ok(pending_next_token)
    }

    pub fn step(&mut self, graph: bool) -> Result<()> {
        self.advance(graph, None)
    }

    /// cfg(test) control: the in-memory conv-weight mutant of the gate
    /// module (no file is written).
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn control_readback(&self, layer: usize, needle: &str) -> Result<(usize, f32)> {
        let qwen = self.qwen.as_ref().context("qwen runtime missing")?;
        qwen.plant_readback(&self.device.stream, layer, needle)
    }

    /// cfg(test) decode gates: the GDN recurrent state and conv history
    /// of the layer under test after the decode steps.
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn decode_gdn_state(&self, layer: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let index = self.model_spec.layers[layer].state_index as usize;
        let state = &self.state.gdn[index];
        let s = self.device.stream.clone_dtoh(&state.s)?;
        let history = self.device.stream.clone_dtoh(&state.history)?;
        Ok((s, history))
    }

    #[cfg(feature = "rocm")]
    pub fn mtp_graph_mode(&self) -> bool {
        false
    }

    #[cfg(feature = "rocm")]
    pub(crate) fn generation_request(&mut self, _: usize, _: bool, _: bool) -> Result<()> {
        Ok(())
    }

    pub fn event(&self) -> Result<Event> {
        #[cfg(feature = "cuda")]
        let flags = Some(sys::CUevent_flags::CU_EVENT_DEFAULT);
        #[cfg(feature = "rocm")]
        let flags = Some(0);
        Ok(Event(self.device.ctx.new_event(flags)?))
    }

    pub fn record(&self, event: &Event) -> Result<()> {
        event
            .0
            .record(&self.device.stream)
            .context("record engine event")
    }

    pub fn synchronize(&self) -> Result<()> {
        self.device
            .stream
            .synchronize()
            .context("synchronize engine stream")
    }

    pub fn sample_buffer(&self, count: usize) -> Result<Logits> {
        Ok(Logits(
            self.device
                .stream
                .alloc_zeros(count * self.config.vocab_size)?,
        ))
    }

    pub fn copy_logits(&self, dst: &mut Logits, step: usize) -> Result<()> {
        self.logits_cache.read()?;
        let width = self.config.vocab_size;
        ensure!(
            (step + 1)
                .checked_mul(width)
                .is_some_and(|n| n <= dst.0.len()),
            "logit sample destination size mismatch"
        );
        #[cfg(feature = "cuda")]
        let source = if self.diffusion.is_some() {
            self.canvas_logits()?
        } else {
            self.work.logits.slice(..width)
        };
        #[cfg(feature = "rocm")]
        let source = self.work.logits.slice(..width);
        self.device.stream.memcpy_dtod(
            &source,
            &mut dst.0.slice_mut(step * width..(step + 1) * width),
        )?;
        Ok(())
    }

    pub fn check_samples(&self, src: &Logits) -> Result<usize> {
        let values = self.device.stream.clone_dtoh(&src.0)?;
        finite_sample_words(&values, self.device.info.arch.fp16_stored_half())
    }

    #[cfg(feature = "cuda")]
    pub fn profiler_start(&self) -> Result<()> {
        Ok(cudarc::driver::profiler_start()?)
    }

    #[cfg(feature = "cuda")]
    pub fn profiler_stop(&self) -> Result<()> {
        Ok(cudarc::driver::profiler_stop()?)
    }

    pub fn check_logits(&self) -> Result<()> {
        let values = self.decode_logits()?;
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "nonfinite model logits"
        );
        Ok(())
    }

    pub fn trace_layer(&mut self, layer: usize) -> Result<()> {
        ensure!(
            layer < self.config.num_hidden_layers,
            "trace layer {layer} is outside model"
        );
        self.trace_layer = layer;
        Ok(())
    }

    pub fn decode_linear(&self) -> &'static str {
        if self.recurrent.is_some() {
            return "BF16 skinny decode, FP32 accumulation; fixed BF16 Lt prefill";
        }
        if self.qwen.is_some() {
            if self.model_spec.linear_format == crate::model_spec::LinearFormat::NvFp4 {
                return "nvfp4-storage-gemv/fp32-accum; fixed-bf16-lt";
            }
            return "fp8-storage-gemv/fp32-accum; fixed-bf16-lt";
        }
        self.blas.decode_impl()
    }

    pub fn chunk(&self) -> usize {
        self.chunk
    }

    /// Device bytes in use right now; the runner reads it while the prefill allocation is live.
    pub fn live_device_bytes(&self) -> Result<u64> {
        let (free, total) = self.device.ctx.mem_get_info()?;
        Ok(u64::try_from(total - free)?)
    }

    pub fn attention_chunk(&self) -> Option<usize> {
        self.decode.as_ref().map(Attention::chunk)
    }

    pub fn attention_plan(&self) -> Option<crate::backend::setup::AttentionPlan> {
        self.decode.as_ref().map(Attention::plan)
    }
}

impl Engine {
    pub(super) fn ensure_verification(&mut self) -> Result<()> {
        let spec = self.spec.as_mut().context("draft state is not enabled")?;
        if self.deepseek_ffn.is_some() {
            ensure!(
                spec.draft.config.staged.is_some() && spec.checkpoint.is_some(),
                "native verification lacks staged transaction state"
            );
            return Ok(());
        }
        if self.qwen.is_some() {
            ensure!(
                spec.checkpoint.is_some() && spec.gdn_inputs.len() == self.state.gdn.len(),
                "MoE verification lacks transaction state or recurrent replay inputs"
            );
            return Ok(());
        }
        ensure!(
            !self.device.info.arch.fp16_stored_half(),
            "Turing target-chain verification requires matching physical FP16 QKV projection and RoPE KV cache writes"
        );
        if spec.verification.is_some() {
            return Ok(());
        }
        let rows = spec.draft.config.verify_rows()?;
        #[cfg(feature = "cuda")]
        let calibrated = super::super::multi_calibrate::load(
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
        #[cfg(feature = "cuda")]
        let (attention, selection) = calibrated.choose(self.capacity)?;
        #[cfg(feature = "rocm")]
        let attention = {
            self.closure.bind_fixed()?;
            super::super::verification::hip_tcmqa_plan(&self.device.ctx, self.capacity, rows)?
        };
        #[cfg(feature = "cuda")]
        eprintln!(
            "{}",
            serde_json::json!({"backend_setup":{
                "rows":rows,"attention":attention,"selection":selection,"calibration":calibrated,
                "length":"device position counts prefix KV before the query block"
            }})
        );
        spec.verification = Some(super::super::verification::Verification::with_plan(
            &self.device.ctx,
            &self.device.stream,
            &self.config,
            crate::backend::setup::MultiShape {
                capacity: self.capacity,
                rows,
                causal: true,
            },
            attention,
        )?);
        Ok(())
    }

    pub(super) fn ensure_tree_attention(&mut self) -> Result<()> {
        ensure!(
            !self.device.info.arch.fp16_stored_half(),
            "Turing target-tree verification requires matching physical FP16 QKV projection and tree RoPE KV cache writes"
        );
        if self
            .spec
            .as_ref()
            .context("tree requires draft State")?
            .tree_attention
            .is_some()
        {
            return Ok(());
        }
        let rows = self.spec_budget.rows();
        #[cfg(feature = "cuda")]
        let measured = super::super::multi_calibrate::load_tree(
            &self.device,
            &self.ops,
            &self.config,
            &self.runtime,
            rows,
            self.capacity,
            &self.closure,
        )?;
        #[cfg(feature = "cuda")]
        let (plan, selection) = measured.choose(self.capacity)?;
        #[cfg(feature = "rocm")]
        let plan = {
            self.closure.bind_fixed()?;
            super::super::verification::hip_tcmqa_plan(&self.device.ctx, self.capacity, rows)?
        };
        let attention = super::super::verification::Verification::with_plan(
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
        #[cfg(feature = "cuda")]
        eprintln!(
            "{}",
            serde_json::json!({"backend_setup":{"role":"tree","rows":rows,"attention":plan,"selection":selection,"calibration":measured}})
        );
        let spec = self.spec.as_mut().context("tree requires draft State")?;
        spec.tree_attention = Some(attention);
        Ok(())
    }

    pub(super) fn invalidate_tree_verification(&mut self) {
        if let Some(state) = self.spec.as_mut().and_then(|spec| spec.tree.as_mut()) {
            state.verified = false;
        }
    }

    pub fn verify_tree(
        &mut self,
        tree: &crate::tree::Tree,
        trace: Option<Target<'_>>,
    ) -> Result<Vec<u32>> {
        self.invalidate_tree_verification();
        ensure!(
            !self.poisoned,
            "tree transaction failed; reset/reload is required"
        );
        ensure!(
            tree.prefix() == self.position,
            "tree prefix does not match committed KV"
        );
        self.spec
            .as_mut()
            .context("tree verification requires draft State")?
            .tree
            .as_mut()
            .context("tree verification requires --spec-budget tree16/tree32/tree64")?
            .load(tree)?;
        let parents: Vec<_> = tree.nodes().iter().map(|n| n.parent).collect();
        let positions: Vec<_> = tree.nodes().iter().map(|n| n.position).collect();
        let step = crate::backend::Step {
            rows: tree.nodes().len(),
            input: crate::backend::Input::Ids,
            head: Head::All,
            mask: crate::backend::Mask::Tree {
                parents: &parents,
                positions: &positions,
            },
        };
        let graph = self
            .spec
            .as_ref()
            .context("draft State is not enabled")?
            .graph;
        ensure!(
            !graph || trace.is_none(),
            "tree Graph tracing requires --spec-graph false"
        );
        if graph {
            self.ensure_tree_verify_graph(step)?;
            let spec = self.spec.as_mut().context("draft State is not enabled")?;
            spec.tree_verify_graph
                .as_ref()
                .context("tree verify Graph is not captured")?
                .launch()?;
            spec.active_rows = tree.nodes().len();
        } else {
            self.run_step(step, trace)?;
        }
        let spec = self.spec.as_ref().context("draft State is not enabled")?;
        #[cfg(feature = "cuda")]
        spec.tree
            .as_ref()
            .context("tree state missing")?
            .check_rope()?;
        let values = self
            .device
            .stream
            .clone_dtoh(&spec.predictions.slice(..tree.nodes().len()))?;
        self.spec
            .as_mut()
            .and_then(|spec| spec.tree.as_mut())
            .context("tree state missing")?
            .verified = true;
        Ok(values)
    }

    pub fn tree_metadata(&self) -> Result<crate::backend::TreeMetadata> {
        let tree = self
            .spec
            .as_ref()
            .context("draft State is not enabled")?
            .tree
            .as_ref()
            .context("tree State is not enabled")?;
        let s = &self.device.stream;
        let n = tree.rows();
        Ok(crate::backend::TreeMetadata {
            ids: s.clone_dtoh(&tree.ids().slice(..n))?,
            ancestors: s.clone_dtoh(&tree.ancestors().slice(..n))?,
            positions: s.clone_dtoh(&tree.positions().slice(..n))?,
            slots: s.clone_dtoh(&tree.slots().slice(..n))?,
            valid_rows: s.clone_dtoh(tree.valid_rows())?[0],
            prefix: s.clone_dtoh(tree.prefix())?[0],
        })
    }

    pub fn tree_hidden(&self) -> Result<Vec<f32>> {
        let spec = self.spec.as_ref().context("draft State is not enabled")?;
        let rows = spec
            .tree
            .as_ref()
            .context("tree State is not enabled")?
            .rows();
        let capture = self
            .hidden_capture
            .as_ref()
            .context("target capture missing")?;
        Ok(self
            .device
            .stream
            .clone_dtoh(&capture.values.slice(..rows * capture.width))?
            .into_iter()
            .map(bf16::to_f32)
            .collect())
    }

    pub fn poison_tree_padding(&mut self, tree: &crate::tree::Tree) -> Result<()> {
        let n = tree.nodes().len();
        let budget = self.spec_budget.rows();
        ensure!(
            self.spec_budget.is_tree() && n < budget && tree.prefix() + budget <= self.capacity,
            "padding negative control requires actual N<tree budget within capacity"
        );
        let d = self.config.head_dim;
        let values = vec![bf16::NAN; (budget - n) * d];
        for kv in &mut self.state.kv {
            for head in 0..self.config.num_key_value_heads {
                let lo = (head * self.capacity + tree.prefix() + n) * d;
                self.device
                    .stream
                    .memcpy_htod(&values, &mut kv.k.slice_mut(lo..lo + values.len()))?;
                self.device
                    .stream
                    .memcpy_htod(&values, &mut kv.v.slice_mut(lo..lo + values.len()))?;
            }
        }
        self.device.stream.synchronize()?;
        Ok(())
    }

    pub fn commit_tree(
        &mut self,
        tree: &crate::tree::Tree,
        plan: &crate::tree::Commit,
        eos: &[u32],
    ) -> Result<()> {
        let spec = self.spec.as_ref().context("draft State is not enabled")?;
        ensure!(
            tree.nodes().len() <= spec.predictions.len(),
            "tree prediction extent exceeds workspace"
        );
        let predictions = self
            .device
            .stream
            .clone_dtoh(&spec.predictions.slice(..tree.nodes().len()))?;
        self.commit_tree_checked(tree, plan, eos, &predictions)
    }

    pub fn commit_tree_fixture(
        &mut self,
        tree: &crate::tree::Tree,
        plan: &crate::tree::Commit,
        eos: &[u32],
        reference_predictions: &[u32],
    ) -> Result<()> {
        ensure!(
            reference_predictions.len() == tree.nodes().len()
                && reference_predictions
                    .iter()
                    .all(|&v| (v as usize) < self.config.vocab_size),
            "teacher-forced reference predictions have invalid extent/token"
        );
        self.commit_tree_checked(tree, plan, eos, reference_predictions)
    }

    fn commit_tree_checked(
        &mut self,
        tree: &crate::tree::Tree,
        plan: &crate::tree::Commit,
        eos: &[u32],
        predictions: &[u32],
    ) -> Result<()> {
        ensure!(
            !self.poisoned,
            "tree transaction failed; reset/reload is required"
        );
        ensure!(
            self.spec
                .as_ref()
                .and_then(|spec| spec.tree.as_ref())
                .is_some_and(|state| state.verified_for(tree)),
            "commit requires the last successfully verified tree"
        );
        let mut cursor = crate::tree::Cursor {
            position: self.position,
            token: self.token()?,
        };
        tree.check_commit(plan, predictions, eos, &cursor)?;
        self.invalidate_tree_verification();
        let result = (|| -> Result<()> {
            let spec = self.spec.as_mut().context("draft State is not enabled")?;
            spec.tree
                .as_mut()
                .context("tree State is not enabled")?
                .load_commit(plan)?;
            let graph = spec.graph;
            self.device.stream.synchronize()?;
            let s = self.device.stream.clone();
            let cached = graph
                && self
                    .spec
                    .as_ref()
                    .context("draft State is not enabled")?
                    .tree_commit_graph
                    .is_some();
            if cached {
                self.spec
                    .as_ref()
                    .context("draft State is not enabled")?
                    .tree_commit_graph
                    .as_ref()
                    .context("tree commit Graph missing")?
                    .launch()?;
            } else {
                self.tree_gather_scatter()?;
            }
            s.synchronize()?;
            if graph && !cached {
                self.capture_tree_commit()?;
            }
            if graph {
                self.capture_tree_inject(self.position, plan.rows.len())?;
            }
            if graph {
                self.spec
                    .as_ref()
                    .context("draft State is not enabled")?
                    .inject_graphs[plan.rows.len() - 1]
                    .as_ref()
                    .context("tree inject Graph missing")?
                    .launch()?;
            } else {
                self.tree_inject(self.position)?;
            }
            s.synchronize()?;
            let spec = self.spec.as_ref().context("draft State is not enabled")?;
            spec.tree
                .as_ref()
                .context("tree State is not enabled")?
                .select_logits(&spec.logits, &mut self.work.logits)?;
            s.memcpy_htod(&[plan.position as i32], &mut self.work.position)?;
            s.memcpy_htod(&[(plan.position + 1) as i32], &mut self.work.length)?;
            s.memcpy_htod(&[plan.next], &mut self.work.token)?;
            s.synchronize()?;
            self.logits_cache.mark_valid();
            tree.finish(plan, predictions, eos, &mut cursor)?;
            self.position = cursor.position;
            Ok(())
        })();
        if result.is_err() {
            self.poisoned = true;
        }
        result.context("tree commit failed; reset/reload required")
    }

    pub fn tree_kv_path(&self, path: &[usize]) -> Result<Vec<f32>> {
        let state = self
            .spec
            .as_ref()
            .context("draft State is not enabled")?
            .tree
            .as_ref()
            .context("tree State is not enabled")?;
        ensure!(
            !path.is_empty()
                && path[0] == 0
                && path.iter().all(|&i| i < state.rows())
                && path.windows(2).all(|r| r[0] < r[1]),
            "tree KV path is invalid"
        );
        let prefix = self.device.stream.clone_dtoh(state.prefix())?[0];
        ensure!(
            prefix >= 0 && prefix as usize == self.position,
            "tree KV path must be read before commit"
        );
        let mut result = Vec::new();
        let d = self.config.head_dim;
        for layer in &self.state.kv {
            for data in [&layer.k, &layer.v] {
                for head in 0..self.config.num_key_value_heads {
                    for &row in path {
                        let lo = (head * self.capacity + self.position + row) * d;
                        result.extend(
                            self.device
                                .stream
                                .clone_dtoh(&data.slice(lo..lo + d))?
                                .into_iter()
                                .map(bf16::to_f32),
                        );
                    }
                }
            }
        }
        Ok(result)
    }

    pub fn tree_injected_hidden(&self) -> Result<Vec<f32>> {
        let state = self
            .spec
            .as_ref()
            .context("draft State is not enabled")?
            .tree
            .as_ref()
            .context("tree State is not enabled")?;
        ensure!(
            state.keep() > 0,
            "tree injected hidden requires a committed path"
        );
        Ok(self
            .device
            .stream
            .clone_dtoh(
                &state
                    .compact_hidden()
                    .slice(..state.keep() * 5 * self.config.hidden_size),
            )?
            .into_iter()
            .map(bf16::to_f32)
            .collect())
    }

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
                        super::super::draft::Compute {
                            ops: &self.ops,
                            blas: &mut self.blas,
                        },
                    )?;
                if self.model_spec.moe.is_some() {
                    self.spec
                        .as_ref()
                        .context("MoE draft missing")?
                        .draft
                        .copy_proposals(&mut self.work.ids.slice_mut(1..rows + 1))?;
                    self.device
                        .stream
                        .memcpy_dtod(&self.work.token, &mut self.work.ids.slice_mut(..1))?;
                }
                Ok(())
            }
            SpecPhase::Verify(_) => {
                self.spec
                    .as_ref()
                    .context("draft is not enabled")?
                    .draft
                    .copy_proposals(&mut self.work.ids.slice_mut(1..rows))?;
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
                    super::super::draft::Compute {
                        ops: &self.ops,
                        blas: &mut self.blas,
                    },
                )
            }
        }
    }

    pub fn draft_config(&self) -> Result<&crate::dspark::DraftConfig> {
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
    ) -> Result<crate::dspark::Round> {
        #[cfg(feature = "cuda")]
        ensure!(
            self.qwen.is_none() || self.model_spec.moe.is_some(),
            "DSpark verification is not bound for {:?}",
            self.model_spec.architecture
        );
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
                super::super::profile::Range::new(self.profile_rounds, c"dspark_round");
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
            let draft_range = super::super::profile::Range::new(self.profile_rounds, c"draft");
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
                    super::super::draft::Compute {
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
                crate::dspark::select_verify_rows(
                    &confidences,
                    crate::dspark::MIN_MOE_VERIFY_ROWS,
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
                        (crate::dspark::MIN_MOE_VERIFY_ROWS..=max_rows).contains(&forced_rows)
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
            let verify_range = super::super::profile::Range::new(self.profile_rounds, c"verify");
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
            let accepted = crate::dspark::accept(&proposals, &predictions)?;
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
            let _inject_range = super::super::profile::Range::new(self.profile_rounds, c"inject");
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
            Ok(crate::dspark::Round {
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
    ) -> Result<crate::dspark::Round> {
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
                super::super::draft::Compute {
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
            let _range = super::super::profile::Range::new(true, c"tree_round_verify");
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
            let _range = super::super::profile::Range::new(true, c"tree_round_commit");
            self.commit_tree_checked(&tree, &plan, &eos, &predictions)?;
        }
        let commit_ms = commit_start.elapsed().as_secs_f64() * 1000.0;
        Ok(crate::dspark::Round {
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
            tree: Some(crate::dspark::TreeTiming {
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
    ) -> Result<(crate::tree::Tree, crate::tree::WaveStats)> {
        let spec = self
            .spec
            .as_mut()
            .context("tree building requires draft state")?;
        match builder {
            TreeBuilder::Waves => crate::tree::Tree::best_first_waves(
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
                let tree = crate::tree::Tree::best_first(
                    anchor,
                    prefix,
                    self.capacity,
                    self.spec_budget.rows(),
                    7,
                    |row, token| {
                        if let Some(value) = cache.get(&(row, token)) {
                            return Ok(crate::tree::Distribution::clone(value));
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
                    crate::tree::WaveStats {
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
        super::super::copy::bits(s, &self.work.logits, &mut out)?;
        let spec = self.spec.as_ref().context("draft is not enabled")?;
        super::super::copy::bits(s, &spec.logits, &mut out)?;
        spec.draft.state_bits(start, rows, &mut out)?;
        let d = self.config.head_dim;
        for kv in &self.state.kv {
            for head in 0..self.config.num_key_value_heads {
                let lo = (head * self.capacity + start) * d;
                let hi = lo + rows * d;
                super::super::copy::bits(s, &kv.k.slice(lo..hi), &mut out)?;
                super::super::copy::bits(s, &kv.v.slice(lo..hi), &mut out)?;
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
        let limit = super::super::closure::injection_limit(
            super::super::closure::small_rows(self.chunk, self.capacity),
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
        #[cfg(feature = "cuda")]
        ensure!(
            self.qwen.is_none(),
            "Qwen DSpark proposal execution is not bound"
        );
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
            super::super::draft::Compute {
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
    #[cfg(feature = "cuda")]
    fn initialize(
        &mut self,
        model: &Path,
        draft: Option<&Path>,
        write: bool,
        started: Instant,
    ) -> Result<()> {
        let timer = Instant::now();
        let budget = self.spec.as_ref().map(|_| self.spec_budget);
        self.forward_rows = super::super::closure::forward_rows(
            super::super::closure::small_rows(self.chunk, self.capacity),
            budget,
            self.spec.as_ref().map(|spec| &spec.draft.config),
        )?;
        let profile = super::super::closure::Profile::new(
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
        use super::super::closure::Attention as Kind;
        for &kind in &profile.attention {
            paths.push(match kind {
                Kind::Decode => super::super::calibrate::cache_path(
                    &self.runtime,
                    &key,
                    bucket,
                    self.capacity,
                    super::super::calibrate::head_geometry(&self.config),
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
                        super::super::calibrate::head_geometry(&self.config)
                    };
                    super::super::multi_calibrate::cache_path(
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
            paths.push(super::super::markov_calibrate::cache_path(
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
                let values =
                    super::super::linear_calibrate::stimulus(shape.rows * shape.input, 1, fp16);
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
                        let weight =
                            super::super::weights::SlotWeight::new(weight, &self.device.stream)?;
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
