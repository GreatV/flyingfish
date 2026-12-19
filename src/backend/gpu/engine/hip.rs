use super::Engine;
use super::dispatch::LoadDispatch;
use super::dispatch::SetupMode;
use super::dispatch::bucketed_prefill_rows;
use super::dispatch::load_dispatch;
use super::dispatch::spec_workspace_rows;
use super::state::HiddenCapture;
use super::state::Spec;
use super::state::Work;
use crate::backend::Settings;
use crate::backend::gpu::Device;
use crate::backend::gpu::ops::attention::decode::Attention;
use crate::backend::gpu::ops::attention::flash::Flash;
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common::Ops;
use crate::backend::gpu::weights::Weights;
use crate::generate::prefix_state::PrefixLogitsCache;
use crate::model_spec::config::Config;
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::{path::Path, rc::Rc, time::Instant};

impl Engine {
    pub(crate) fn load_mtp(
        _: &std::path::Path,
        _: &crate::generate::speculative::Options,
        _: usize,
        _: bool,
    ) -> Result<Self> {
        anyhow::bail!("HIP load_mtp is unsupported")
    }

    pub(crate) fn generate_mtp_prepared(
        &mut self,
        _: &[u32],
        _: usize,
        _: bool,
        _: crate::generate::mtp::VerifyPolicy,
        _: bool,
        _: &mut dyn FnMut(&[u32], usize) -> bool,
    ) -> Result<crate::generate::mtp::Output> {
        anyhow::bail!("HIP generate_mtp_prepared is unsupported")
    }

    pub(crate) fn reset_mtp(&mut self) -> Result<()> {
        anyhow::bail!("HIP reset_mtp is unsupported")
    }

    pub(crate) fn generate_mtp(
        _dir: &Path,
        _ids: &[u32],
        _options: &crate::generate::speculative::Options,
        _depth: usize,
        _policy: crate::generate::mtp::VerifyPolicy,
        _graph: bool,
    ) -> Result<crate::generate::mtp::Output> {
        anyhow::bail!("HIP generate_mtp is unsupported")
    }

    pub fn profiler_start(&self) -> Result<()> {
        anyhow::bail!("HIP profiler_start is unsupported")
    }

    pub fn profiler_stop(&self) -> Result<()> {
        anyhow::bail!("HIP profiler_stop is unsupported")
    }

    pub fn profile_rounds(&mut self, enabled: bool) {
        assert!(!enabled, "HIP speculative round profiling is unsupported");
    }

    pub fn kv_read_bytes(&self, tokens: usize) -> usize {
        self.state.kv.len() * tokens * self.config.kv_dim() * 4
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct HipSetup {
    identity: crate::backend::gpu::ops::blas::Identity,
    profile: crate::backend::gpu::calibrate::closure::Profile,
    linear: Vec<crate::backend::gpu::ops::blas::Choice>,
    decode: crate::backend::setup::AttentionPlan,
    prefill: usize,
}

impl Engine {
    pub fn calibrate(
        dir: &Path,
        ordinal: usize,
        capacity: usize,
        chunk: Option<usize>,
        settings: Settings,
    ) -> Result<Option<Self>> {
        let started = Instant::now();
        let mut engine = Self::load_kind(dir, ordinal, capacity, chunk, settings, true)?;
        if engine.model_spec.architecture == crate::model_spec::Architecture::Flint {
            engine.finish_flint_calibration(dir, started)?;
        }
        Ok(Some(engine))
    }

    pub(super) fn load_kind_for(
        dir: &Path,
        ordinal: usize,
        capacity: usize,
        requested_chunk: Option<usize>,
        settings: Settings,
        mode: SetupMode,
    ) -> Result<Self> {
        let started = Instant::now();
        let write = mode.writes();
        let model_spec = crate::model_spec::ModelSpec::read(dir)?;
        match load_dispatch(model_spec.architecture)? {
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
            !settings.prefix_cache && settings.kv_format == crate::generate::kv::KvFormat::Bf16,
            "HIP dense setup requires BF16 KV without persistent prefix cache"
        );
        let config = Config::read(dir)?;
        ensure!(
            config.num_attention_heads == 16
                && config.num_key_value_heads == 2
                && config.head_dim == 128,
            "HIP dense attention requires Q16/KV2/d128"
        );
        ensure!(
            capacity > 0
                && capacity <= config.max_position_embeddings
                && capacity <= i32::MAX as usize / 128,
            "HIP KV capacity exceeds model/kernel bounds"
        );
        let runtime = crate::backend::gpu::calibrate::closure::runtime_dir(
            settings
                .runtime_dir
                .as_deref()
                .context("HIP setup requires a runtime directory")?,
            dir,
            write,
        )?;
        let command = format!(
            "flyingfish --model {} --capacity {capacity} --runtime-dir {} calibrate",
            dir.display(),
            runtime.display()
        );
        let closure = Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
            write, command,
        ));
        let device = Device::new(ordinal)?;
        let weights = Weights::load(dir, &config, &device).context("HIP load dense weights")?;
        let s = &device.stream;
        let state =
            crate::backend::gpu::engine::mixer_state::StateStore::new(&model_spec, capacity, s)?;
        let ops = Ops::new_with_swiglu_rounding(&device.ctx, model_spec.swiglu_rounding())?;
        let blas = Blas::new(s.clone())?;
        let draft_config = settings
            .draft_model
            .as_deref()
            .map(|path| crate::models::dspark::DraftConfig::read(path, &config))
            .transpose()?;
        if draft_config.is_some() {
            device.ctx.require_wmma()?;
        }
        let workspace_rows = draft_config
            .as_ref()
            .map(|draft| {
                Ok::<_, anyhow::Error>(spec_workspace_rows(
                    1,
                    Some(settings.spec_budget),
                    draft.verify_rows()?,
                ))
            })
            .transpose()?
            .unwrap_or(1);
        ensure!(
            workspace_rows <= capacity,
            "HIP DSpark workspace exceeds KV capacity"
        );
        let work = Work::new(s, &model_spec, workspace_rows)?;
        let capture_checkpoint = Some(
            crate::backend::gpu::engine::mixer_state::StateCheckpoint::new(
                &state,
                &model_spec,
                1,
                s,
            )?,
        );
        let mut engine = Self {
            prefix_identity: None,
            prefix_identity_load_ms: 0.0,
            diffusion: None,
            #[cfg(test)]
            diffusion_single_step: false,
            #[cfg(test)]
            diffusion_forced_draws: None,
            images: None,
            qwen_device_prefix: false,
            deepseek_mixer: None,
            deepseek_ffn: None,
            deepseek_engram: None,
            qwen: None,
            recurrent: None,
            hc: None,
            glm_dsa: None,
            moe: None,
            moe_slots: None,
            moe_prefill: None,
            native_route: None,
            #[cfg(test)]
            flint_legacy_overflow_prefill: false,
            flint_frozen_decode_length: false,
            logits_f32: None,
            #[cfg(test)]
            moe_test_ffn: None,
            graphs: Vec::new(),
            spec: None,
            hidden_capture: None,
            spec_graph: settings.spec_graph,
            tree_builder: settings.tree_builder,
            compare_builders: false,
            profile_rounds: false,
            graph: None,
            capture_checkpoint,
            #[cfg(test)]
            capture_fail_after_layer: None,
            #[cfg(test)]
            capture_fail_stage: None,
            forward_rows: (1..=workspace_rows.min(16)).collect(),
            closure,
            poisoned: false,
            spec_budget: settings.spec_budget,
            runtime,
            weights,
            catalog: None,
            state,
            work,
            ops,
            blas,
            decode: None,
            device,
            config,
            model_spec,
            capacity,
            chunk: workspace_rows,
            workspace_rows,
            trace_layer: 0,
            position: 0,
            logits_cache: PrefixLogitsCache::default(),
            committed_prefix_ids: Vec::new(),
            pending_token: None,
            resident_ids_len: 0,
            last_input_kind: None,
            flash: None,
        };
        if let Some(path) = &settings.draft_model {
            let draft = crate::backend::gpu::engine::models::mtp::draft::Draft::new(
                path,
                &engine.device,
                &engine.config,
                capacity,
                workspace_rows,
                &mut engine.blas,
                crate::backend::gpu::ops::markov::ScoreRounding::Bf16,
            )?;
            engine.hidden_capture = Some(HiddenCapture::new(
                &draft.config.target_layer_ids,
                &engine.config,
                workspace_rows,
                &engine.device.stream,
            )?);
            engine.spec = Some(Spec::new(draft, &engine)?);
        }
        engine.size_workspace(requested_chunk)?;
        engine.declare_graphs()?;
        engine.initialize_hip(dir, settings.draft_model.as_deref())?;
        engine.prepare_prefill_plans()?;
        if let Some(spec) = &mut engine.spec {
            spec.draft.setup_attention(
                &engine.device,
                &engine.ops,
                &engine.config,
                &engine.runtime,
                &engine.closure,
            )?;
            spec.draft.setup_markov(
                &engine.device,
                &engine.ops,
                &engine.runtime,
                &engine.closure,
            )?;
        }
        if engine.spec.is_some() {
            if engine.spec_budget.is_tree() {
                engine.ensure_tree_attention()?;
            } else {
                engine.ensure_verification()?;
            }
        }
        engine.reset()?;
        engine.prepare_graphs()?;
        engine.restore_setup()?;
        engine.closure.expect_captures(engine.graphs.len())?;
        engine.check_graphs()?;
        engine.closure.ready(started)?;
        Ok(engine)
    }

    pub(super) fn initialize_hip(&mut self, model: &Path, draft_path: Option<&Path>) -> Result<()> {
        use crate::backend::gpu::calibrate::closure::Profile;
        use crate::backend::gpu::calibrate::closure::hash;
        use crate::backend::gpu::calibrate::closure::write_cache;
        let budget = self.spec.as_ref().map(|_| self.spec_budget);
        self.forward_rows = crate::backend::gpu::calibrate::closure::forward_rows(
            crate::backend::gpu::calibrate::closure::small_rows(self.chunk, self.capacity),
            budget,
            self.spec.as_ref().map(|s| &s.draft.config),
        )?;
        let profile = Profile::hip(
            &self.config,
            self.capacity,
            self.chunk,
            model,
            budget,
            draft_path,
        )?;
        let identity = self.blas.identity().clone();
        let tag = hash(&serde_json::to_vec(&(&identity, &profile))?);
        let path = self.runtime.join(format!("hip-dense-{tag}.json"));
        let manifest = self.runtime.join(format!("hip-closure-{tag}.json"));
        self.closure.preflight(&[path.clone(), manifest.clone()])?;
        let cached = self.closure.access(&path)?;
        let decode = crate::backend::gpu::ops::attention::verification::hip_plan(
            &self.device.ctx,
            self.capacity,
            1,
            false,
            self.config.num_attention_heads,
        )?;
        let prefill = Flash::tile(self.config.head_dim)?;
        let setup = if cached {
            let setup: HipSetup = serde_json::from_slice(&std::fs::read(&path)?)?;
            ensure!(
                setup.identity == identity
                    && setup.profile == profile
                    && setup.decode == decode
                    && setup.prefill == prefill,
                "HIP setup identity/profile/capability plan mismatch"
            );
            ensure!(
                setup
                    .linear
                    .iter()
                    .map(|c| c.shape)
                    .collect::<std::collections::BTreeSet<_>>()
                    == profile.linear
                    && setup.linear.len() == profile.linear.len(),
                "HIP setup linear closure is incomplete or duplicated"
            );
            for choice in &setup.linear {
                ensure!(
                    !self.blas.wmma_candidate(choice.shape) || choice.setup_median_ms.is_some(),
                    "HIP linear closure lacks WMMA/library setup selection"
                );
                self.blas.prepare_choice(choice.shape, None, Some(choice))?;
            }
            setup
        } else {
            let mut linear = Vec::with_capacity(profile.linear.len());
            for &shape in &profile.linear {
                if self.blas.wmma_candidate(shape) {
                    self.closure.measurement()?;
                    let values: Vec<_> = (0..shape.rows * shape.input)
                        .map(|i| bf16::from_f32(((i * 17 + 31) % 257) as f32 / 256.0 - 0.5))
                        .collect();
                    let input = self.device.stream.clone_htod(&values)?;
                    let c = &self.config;
                    let layer = &self.weights.layers[0];
                    let weight = [
                        (&self.weights.head, c.vocab_size, c.hidden_size),
                        (&layer.qkv, c.qkv_dim(), c.hidden_size),
                        (&layer.o, c.hidden_size, c.hidden_size),
                        (&layer.gu, 2 * c.intermediate_size, c.hidden_size),
                        (&layer.down, c.hidden_size, c.intermediate_size),
                    ]
                    .into_iter()
                    .find(|(_, output, input)| *output == shape.output && *input == shape.input)
                    .map(|(weight, _, _)| weight);
                    let choice = if let Some(weight) = weight {
                        self.blas.calibrate_shape(shape, weight, &input)?
                    } else {
                        let draft = &self
                            .spec
                            .as_ref()
                            .context("HIP calibration shape has no model/draft binding")?
                            .draft;
                        self.blas.calibrate_shape(
                            shape,
                            &draft.calibration_weight(shape)?,
                            &input,
                        )?
                    };
                    linear.push(choice);
                } else {
                    linear.push(self.blas.prepare_choice(shape, None, None)?);
                }
            }
            let setup = HipSetup {
                identity: identity.clone(),
                profile,
                linear,
                decode,
                prefill,
            };
            write_cache(&path, &setup)?;
            setup
        };
        self.decode = Some(Attention::new(
            &self.device.ctx,
            &self.device.stream,
            &self.config,
            self.capacity,
            setup.decode,
        )?);
        self.closure
            .finish_with_key(setup.profile, manifest, identity)?;
        eprintln!(
            "{}",
            serde_json::json!({"hip_setup": {"cached": cached, "measurements": if cached { 0 } else { setup.linear.iter().filter(|c| c.setup_median_ms.is_some()).count() }, "decode": decode, "prefill": prefill, "prefill_tile_rows": prefill, "gemm_rows": self.chunk, "calibration": "untuned correctness-only"}})
        );
        Ok(())
    }

    pub(super) fn prepare(&mut self, rows: usize) -> Result<()> {
        if self.deepseek_ffn.is_some() {
            ensure!(
                (1..=self.workspace_rows).contains(&rows),
                "DeepSeek-V4.1 prepare rows {rows} exceed the native workspace {}",
                self.workspace_rows
            );
            return self.ensure_decode();
        }
        if self.qwen.is_some() {
            return self.prepare_qwen(rows);
        }
        // A DeepSeek-V4.1 engine without its FFN has no layer projections to prepare.
        if self.model_spec.architecture == crate::model_spec::Architecture::DeepseekV41 {
            return Ok(());
        }
        let rows = bucketed_prefill_rows(rows as u32, self.workspace_rows as u32)? as usize;
        let c = &self.config;
        for (output, input) in [
            (c.qkv_dim(), c.hidden_size),
            (c.hidden_size, c.hidden_size),
            (2 * c.intermediate_size, c.hidden_size),
            (c.hidden_size, c.intermediate_size),
        ] {
            self.blas.prepare(rows, output, input)?;
        }
        Ok(())
    }

    pub(super) fn ensure_decode(&self) -> Result<()> {
        if self.model_spec.architecture == crate::model_spec::Architecture::DeepseekV41 {
            return self
                .deepseek_mixer
                .as_ref()
                .context("DeepSeek-V4.1 decode native mixer is not bound")?
                .check_decode_ready();
        }
        if self.qwen.is_some() {
            return Ok(());
        }
        ensure!(
            self.decode.is_some(),
            "HIP decode was not bound during setup"
        );
        Ok(())
    }
}

pub(super) fn begin_capture(
    stream: &std::sync::Arc<crate::backend::gpu::CudaStream>,
) -> Result<impl FnOnce() -> Result<Option<crate::backend::gpu::CudaGraph>>> {
    let capture = stream.begin_capture()?;
    Ok(move || capture.finish().map(Some))
}

impl Work {
    pub(super) fn peer_tail_elements(&self) -> usize {
        0
    }
}

impl Engine {
    pub(super) fn peer_tail_graph_ready(&self, _: usize) -> bool {
        false
    }

    pub fn graph_decode(&self) -> bool {
        !matches!(
            self.model_spec.architecture,
            crate::model_spec::Architecture::Glm5Next
                | crate::model_spec::Architecture::Clover
                | crate::model_spec::Architecture::DiffusionGemma
        ) && self.deepseek_ffn.is_none()
    }

    pub(super) fn capture_model_graph(&mut self) -> Option<Result<()>> {
        (self.model_spec.architecture == crate::model_spec::Architecture::Glm5Next).then(|| {
            Err(anyhow::anyhow!(
                "GLM storage-only expert graph segments are not bound"
            ))
        })
    }

    pub(super) fn invalidate_mtp_verify(&mut self) {}

    pub fn event(&self) -> Result<crate::backend::Event> {
        Ok(crate::backend::Event(self.device.ctx.new_event(Some(0))?))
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

    pub(super) fn run_glm_graph(&mut self) -> Result<()> {
        anyhow::bail!("GLM HIP graph decode is not bound")
    }

    pub(super) fn run_deepseek_graph(&mut self) -> Result<()> {
        anyhow::bail!("DeepSeek HIP graph decode is not bound")
    }

    pub(super) fn classic_linear_rows(&self, rows: usize) -> Result<usize> {
        Ok(bucketed_prefill_rows(rows as u32, self.workspace_rows as u32)? as usize)
    }

    pub(super) fn reset_mtp_epoch(&mut self) -> Result<()> {
        Ok(())
    }

    pub(super) fn reset_diffusion(&mut self) -> Result<()> {
        if let Some(diffusion) = self.diffusion.as_mut() {
            diffusion.reset(&self.device)?;
        }
        Ok(())
    }

    pub(super) fn reset_glm_mtp_state(&mut self) -> Result<()> {
        Ok(())
    }
}

use super::dispatch::ClassicProjection;
use crate::backend::gpu::weights::WeightCatalog;
use crate::backend::gpu::{CudaSlice, CudaStream};
use std::sync::Arc;
pub(super) fn classic_linear(
    blas: &Blas,
    _: &Arc<CudaStream>,
    resident: &CudaSlice<bf16>,
    x: &crate::backend::gpu::CudaView<'_, bf16>,
    y: &mut crate::backend::gpu::CudaViewMut<'_, bf16>,
    shape: crate::backend::setup::LinearShape,
) -> Result<()> {
    blas.linear(resident, x, y, shape.rows, shape.output, shape.input)
}

pub(super) fn classic_weight<'a>(
    _: (Option<&WeightCatalog>, usize, ClassicProjection),
    resident: Option<&'a CudaSlice<bf16>>,
) -> Result<&'a CudaSlice<bf16>> {
    resident.context("classic layer weight missing")
}

pub(super) fn classic_norm(
    _: Option<&WeightCatalog>,
    _: usize,
    _: super::dispatch::ClassicNorm,
) -> Result<Option<crate::backend::gpu::contracts::Tensor<bf16, 1>>> {
    Ok(None)
}

impl Engine {
    pub(super) fn bind_chain_attention(
        &self,
        rows: usize,
    ) -> Result<crate::backend::gpu::ops::attention::verification::Verification> {
        let attention = {
            self.closure.bind_fixed()?;
            crate::backend::gpu::ops::attention::verification::hip_tcmqa_plan(
                &self.device.ctx,
                self.capacity,
                rows,
            )?
        };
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
        let plan = {
            self.closure.bind_fixed()?;
            crate::backend::gpu::ops::attention::verification::hip_tcmqa_plan(
                &self.device.ctx,
                self.capacity,
                rows,
            )?
        };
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
        Ok(attention)
    }
}

impl Engine {
    pub(super) fn finish_flint_profile(&self, _dir: &Path) -> Result<()> {
        Ok(())
    }

    pub(super) fn check_media_architecture(arch: crate::model_spec::Architecture) -> Result<()> {
        ensure!(
            arch != crate::model_spec::Architecture::Gemma4,
            "Gemma 4 media attention kernels are not built for HIP"
        );
        Ok(())
    }

    pub(super) fn uses_bucketed_prefill_head(&self, input: crate::backend::Input) -> bool {
        input == crate::backend::Input::Ids
            && self.model_spec.architecture == crate::model_spec::Architecture::Gemma4
    }

    pub(super) fn poison_on_step_error(&self) -> bool {
        true
    }

    pub(super) fn workspace_spec_budget(&self) -> Option<crate::backend::SpecBudget> {
        self.spec.as_ref().map(|_| self.spec_budget)
    }

    pub(super) fn prepare_workspace_prefill(&mut self) -> Result<()> {
        if self.qwen.is_some() {
            self.prepare_prefill_plans()?;
        }
        Ok(())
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

    pub(super) fn check_draft_decode_graph(&self, _graph: bool) -> Result<()> {
        Ok(())
    }

    pub(super) fn check_tree_rope(_spec: &super::state::Spec) -> Result<()> {
        Ok(())
    }

    pub(super) fn check_dspark_verification(&self) -> Result<()> {
        Ok(())
    }

    pub(super) fn check_dspark_proposal(&self) -> Result<()> {
        Ok(())
    }
}
