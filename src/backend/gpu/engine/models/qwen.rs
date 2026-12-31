//! Qwen bindings and operators of the shared Engine.
use super::super::*;
#[cfg(feature = "cuda")]
use crate::backend::gpu::contracts::RowDomain;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
#[cfg(any(feature = "cuda", test))]
use crate::backend::gpu::contracts::view;
#[cfg(test)]
use crate::backend::gpu::ops::attention::d256::FullAttentionOps;
use crate::backend::gpu::ops::common::RmsMode;
#[cfg(all(test, feature = "cuda"))]
use crate::backend::gpu::ops::common::RmsOptions;
use crate::backend::gpu::ops::gdn::CUDA_GRID_YZ_MAX;
use crate::backend::gpu::ops::gdn::GdnGateInput;
use crate::backend::gpu::ops::gdn::GdnOps;
use crate::backend::gpu::ops::linear::BoundFfn;
#[cfg(all(test, feature = "cuda"))]
use crate::backend::gpu::ops::linear::LayerLinearPlan;
use crate::backend::gpu::weights::WeightCatalog;
/// The workspace alignment the default-chunk cap must preserve; the same value the budget call passes.
const CHUNK_ALIGNMENT: usize = 32;
/// The smallest capacity this binding admits.
pub(crate) const MIN_CAPACITY: usize = 32;
/// The default chunk is bounded by the largest alignment multiple at or under the CUDA gridDim.y/z limit the GDN prep pair launches rows on.
pub(in crate::backend::gpu::engine) fn default_chunk(admitted: usize) -> usize {
    admitted.min(CUDA_GRID_YZ_MAX as usize / CHUNK_ALIGNMENT * CHUNK_ALIGNMENT)
}

#[cfg(all(test, feature = "cuda"))]
use crate::backend::HcRuntime;
use crate::backend::gpu::CudaFunction;
#[cfg(feature = "cuda")]
use crate::backend::gpu::DevicePtr;
#[cfg(all(test, feature = "cuda"))]
use crate::backend::gpu::cubin;
#[cfg(all(test, feature = "cuda"))]
use crate::backend::gpu::ops::attention::dsa::DsaAppendInput;
#[cfg(all(test, feature = "cuda"))]
use crate::backend::gpu::ops::attention::dsa::DsaPlan;
use crate::model_spec::Mixer;
#[cfg(test)]
use crate::plan::gdn::GdnPolicy;
#[cfg(all(test, feature = "cuda"))]
use crate::plan::linear::LayerDequantPlan;
use crate::plan::op_contract::ExecutionPhase;
#[cfg(test)]
use crate::plan::op_contract::FullAttentionSpec;
#[cfg(test)]
use crate::plan::op_contract::GdnSpec;
#[cfg(feature = "rocm")]
use std::collections::BTreeSet;

mod geometry;
mod load;
mod mixer;
mod operator;
mod runtime;

use geometry::{
    require_flint_geometry, require_gemma_geometry, require_glm_geometry, require_qwen35_geometry,
};
pub(in crate::backend::gpu::engine) use load::GlmDsaOutputs;
#[cfg(all(test, feature = "cuda"))]
use mixer::project_kda;
#[cfg(test)]
use runtime::Narrowed;
#[cfg(feature = "cuda")]
use runtime::nested_verify_tcmqa;
use runtime::{BoundMixer, PrefillPlans};
pub(in crate::backend::gpu::engine) use runtime::{
    Runtime, heads, limits, matrix, scratch, vector,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::backend::gpu::engine) enum Nvfp4Buckets {
    None,
    Through6912,
    Full,
}

impl Nvfp4Buckets {
    fn for_arch(arch: &crate::backend::setup::DeviceArchitecture) -> Self {
        use crate::backend::setup::DeviceArchitecture;
        match arch {
            DeviceArchitecture::Cuda(89) => Self::Through6912,
            DeviceArchitecture::Cuda(121) => Self::Full,
            _ => Self::None,
        }
    }

    fn gdn_prefill_rows(self, linear_rows: usize, workspace: usize) -> usize {
        match self {
            Self::Through6912 if linear_rows > 16 => linear_rows.next_power_of_two().min(workspace),
            Self::Full if matches!(linear_rows, 1280 | 1536) && workspace >= 2048 => 2048,
            _ => linear_rows,
        }
    }
}

pub(in crate::backend::gpu::engine) fn prefill_bound(
    rows: u32,
    workspace: u32,
    buckets: Nvfp4Buckets,
) -> Result<u32> {
    let bound = bucketed_prefill_rows(rows, workspace)?;
    let split_nvfp4 = match buckets {
        Nvfp4Buckets::None => false,
        Nvfp4Buckets::Through6912 => rows <= 6912,
        Nvfp4Buckets::Full => true,
    };
    if split_nvfp4 && rows > 16 {
        if bound == 2048 && rows <= 1536 {
            return Ok(rows.next_multiple_of(256));
        }
        let lower = rows.next_power_of_two() / 2;
        let step = lower / 8;
        if step >= 256 && rows <= lower + step {
            return Ok(bound.min(lower + step));
        }
        if lower == 4096 && rows <= 4864 {
            return Ok(bound.min(4864));
        }
        if matches!(lower, 2048 | 4096) && rows <= lower + lower / 2 {
            return Ok(bound.min(lower + lower / 2));
        }
        if lower == 2048 && rows <= 3328 {
            return Ok(bound.min(3328));
        }
        if lower == 4096 && rows <= 6912 {
            return Ok(bound.min(rows.next_multiple_of(256)));
        }
    }
    Ok(bound)
}

fn all_layers(trace: &Option<Target<'_>>) -> bool {
    trace.as_ref().is_some_and(|t| t.trace.all_layers)
}

fn debug_name(trace: &Option<Target<'_>>, layer: usize, point: &str) -> String {
    if all_layers(trace) {
        format!("{layer}.debug.{point}")
    } else {
        format!("debug.{point}")
    }
}

fn norm_mode(spec: &crate::model_spec::ModelSpec) -> RmsMode {
    match spec.architecture {
        crate::model_spec::Architecture::Gemma4
        | crate::model_spec::Architecture::EmbeddingGemma2 => RmsMode::Unrounded,
        crate::model_spec::Architecture::Flint | crate::model_spec::Architecture::Glm5Next => {
            RmsMode::Standard
        }
        _ => RmsMode::ZeroCentered,
    }
}

pub(super) struct GemmaBranchAddArgs<'a> {
    pub(super) x: &'a mut crate::backend::gpu::CudaSlice<bf16>,
    pub(super) b: &'a crate::backend::gpu::CudaSlice<bf16>,
    pub(super) wb: u64,
    pub(super) scalar: u64,
    pub(super) wn: u64,
    pub(super) n: &'a mut crate::backend::gpu::CudaSlice<bf16>,
    pub(super) rows: usize,
    pub(super) width: usize,
    pub(super) eps: f32,
}

pub(super) fn gemma_branch_add_launch(
    s: &std::sync::Arc<crate::backend::gpu::CudaStream>,
    ops: &runtime::GemmaOps,
    args: GemmaBranchAddArgs<'_>,
) -> Result<()> {
    use crate::backend::gpu::DevicePtr;
    let GemmaBranchAddArgs {
        x,
        b,
        wb,
        scalar,
        wn,
        n,
        rows,
        width,
        eps,
    } = args;
    if ops.branch_add_vec_decode && rows == 1 {
        let xp = x.device_ptr(s).0;
        let bp = b.device_ptr(s).0;
        let np = n.device_ptr(s).0;
        ensure!(
            (xp | bp | wb | scalar | wn | np) & 15 == 0,
            "rms_branch_add_vec operands require 16-byte alignment: x={xp:#x} b={bp:#x} wb={wb:#x} scalar={scalar:#x} wn={wn:#x} n={np:#x}"
        );
        unsafe {
            s.launch_builder(&ops.branch_add_vec)
                .arg(&mut *x)
                .arg(b)
                .arg(&wb)
                .arg(&scalar)
                .arg(&wn)
                .arg(&mut *n)
                .arg(&(width as u32))
                .arg(&eps)
                .launch(grid(rows, 256))?;
        }
    } else {
        unsafe {
            s.launch_builder(&ops.branch_add)
                .arg(&mut *x)
                .arg(b)
                .arg(&wb)
                .arg(&scalar)
                .arg(&wn)
                .arg(&mut *n)
                .arg(&(width as u32))
                .arg(&eps)
                .launch(grid(rows, 256))?;
        }
    }
    Ok(())
}

impl Engine {
    #[cfg(feature = "cuda")]
    pub(in crate::backend::gpu::engine) fn glm_graph_count(&self) -> usize {
        self.qwen.as_ref().map_or(0, |runtime| {
            runtime
                .layers
                .iter()
                .filter_map(|layer| layer.native.as_ref())
                .filter(|native| native.graphs.is_some())
                .count()
                * 2
        })
    }

    #[cfg(feature = "cuda")]
    pub(in crate::backend::gpu::engine) fn capture_glm(&mut self) -> Result<()> {
        ensure!(!self.poisoned, "GLM capture requires healthy state");
        ensure!(
            self.position < self.capacity,
            "GLM capture exceeds capacity"
        );
        ensure!(self.spec.is_none(), "GLM graph draft is not bound");
        self.ensure_decode()?;
        self.prepare(1)?;
        let runtime = self.qwen.as_ref().context("GLM graph runtime missing")?;
        let first = runtime
            .layers
            .iter()
            .position(|layer| layer.native.is_some())
            .context("GLM graph native FFN missing")?;
        ensure!(
            runtime.layers[first..]
                .iter()
                .all(|layer| layer.native.is_some()),
            "GLM graph routed layers must form a contiguous suffix"
        );
        let count = runtime.layers.len() - first;
        if self.glm_graph_count() == count * 2 {
            return Ok(());
        }
        ensure!(self.glm_graph_count() == 0, "partial GLM graph publication");
        self.device.finish_upload()?;
        let before = self.device.ctx.mem_get_info()?.0;
        let mut graphs = Vec::with_capacity(count);
        let result = (|| -> Result<()> {
            for layer in first..self.config.num_hidden_layers {
                let prefix = crate::backend::gpu::engine::moe::graphs::record(self, |engine| {
                    engine.glm_graph_segment(layer, first, false)
                })?;
                let suffix = crate::backend::gpu::engine::moe::graphs::record(self, |engine| {
                    engine.glm_graph_segment(layer, first, true)
                })?;
                graphs.push((prefix, suffix));
            }
            Ok(())
        })();
        if let Err(error) = result {
            self.poisoned = true;
            return Err(error.context("GLM graph capture transaction"));
        }
        let after = self.device.ctx.mem_get_info()?.0;
        eprintln!(
            "{}",
            serde_json::json!({"glm_graph_binding": {
                "segments": graphs.len() * 2,
                "allocation_bytes": before.saturating_sub(after),
                "capacity_basis": "free memory after graph allocation"
            }})
        );
        let runtime = self.qwen.as_mut().context("GLM graph runtime missing")?;
        for (native, pair) in runtime.layers[first..]
            .iter_mut()
            .filter_map(|layer| layer.native.as_mut())
            .zip(graphs)
        {
            native.graphs = Some(pair);
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn glm_graph_segment(&mut self, layer: usize, first: usize, suffix: bool) -> Result<()> {
        use crate::generate::model::LayerProgram;
        use crate::generate::model::LayerStage;
        let step = crate::backend::Step {
            rows: 1,
            input: crate::backend::Input::Token,
            mask: crate::backend::Mask::Causal,
            head: Head::Last,
        };
        let LayerProgram::Hc(stages) =
            crate::generate::model::layer_program(&self.model_spec, layer)?
        else {
            anyhow::bail!("GLM graph requires mHC layer program");
        };
        let split = stages
            .iter()
            .position(|stage| matches!(stage, LayerStage::Ffn))
            .context("GLM graph layer program has no FFN")?;
        if !suffix && layer == first {
            self.run_operator(crate::backend::Operator::Embed, 0, step, &mut None)?;
            self.hc
                .as_mut()
                .context("GLM graph mHC missing")?
                .begin_embedded(&self.device.stream, 1, &self.work.x)?;
            for dense in 0..first {
                self.run_layer(dense, step, &mut None)?;
            }
        }
        if suffix {
            let stream = &self.device.stream;
            let native = self
                .qwen
                .as_ref()
                .and_then(|runtime| runtime.layers[layer].native.as_ref())
                .context("GLM graph native FFN missing")?;
            let hidden = self.model_spec.hidden as usize;
            native.plans[0].run(
                stream,
                matrix(&self.work.n, stream, 0, 1, hidden)?,
                &TensorMut(matrix(&self.work.out, stream, 0, 1, hidden)?),
            )?;
            #[cfg(test)]
            if let Some(calls) = self.qwen.as_ref().and_then(|q| q.glm_calls.as_ref()) {
                calls.borrow_mut()[layer][split] += 1;
            }
        }
        for (index, stage) in stages.into_iter().enumerate() {
            if (suffix && index <= split) || (!suffix && index >= split) {
                continue;
            }
            self.run_layer_stage(index, stage, layer, step, &mut None)?;
        }
        #[cfg(test)]
        if suffix {
            self.check_capture_layer(layer)?;
        }
        if !suffix {
            self.qwen
                .as_ref()
                .and_then(|runtime| runtime.layers[layer].native.as_ref())
                .context("GLM graph native FFN missing")?
                .plans[0]
                .enqueue_route(
                    &self.device.stream,
                    matrix(
                        &self.work.n,
                        &self.device.stream,
                        0,
                        1,
                        self.model_spec.hidden as usize,
                    )?,
                )?;
        } else if layer + 1 == self.config.num_hidden_layers {
            self.run_operator(crate::backend::Operator::Head, 0, step, &mut None)?;
            self.qwen_advance()?;
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(in crate::backend::gpu::engine) fn run_glm_graph(&mut self) -> Result<()> {
        let runtime = self.qwen.as_mut().context("GLM graph runtime missing")?;
        let slots = self
            .moe_slots
            .as_mut()
            .context("GLM graph tier slots missing")?;
        if !slots.request_open {
            slots.begin_staging_request()?;
        }
        slots.begin_token()?;
        let executed = (|| -> Result<()> {
            for native in runtime
                .layers
                .iter_mut()
                .filter_map(|layer| layer.native.as_mut())
            {
                native
                    .graphs
                    .as_ref()
                    .context("GLM decode graphs are not captured")?
                    .0
                    .launch()?;
                native.service_tier(&self.device.stream, 1, slots)?;
                native
                    .graphs
                    .as_ref()
                    .context("GLM decode graphs are not captured")?
                    .1
                    .launch()?;
                slots.record_all_readers(&self.device.stream)?;
            }
            Ok(())
        })();
        let completed = slots.finish_token();
        executed?;
        completed
    }

    #[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
    pub(in crate::backend::gpu::engine) fn inject_moe_test_positions(
        &mut self,
        axes: [&[i32]; 3],
    ) -> Result<()> {
        let rows = axes[0].len();
        let first = *axes[0]
            .first()
            .context("layer injection positions are empty")?;
        ensure!(
            first >= 0
                && axes.iter().all(|a| a.len() == rows
                    && a.iter()
                        .all(|&v| v >= 0 && (v as u32) < self.model_spec.max_position)),
            "invalid layer injection position axes"
        );
        if let Some(runtime) = self.qwen.as_mut() {
            let packed = (0..rows)
                .flat_map(|row| axes.map(|a| a[row]))
                .collect::<Vec<_>>();
            self.device
                .stream
                .memcpy_htod(&packed, &mut runtime.active_positions.slice_mut(..rows * 3))?;
            self.state.set_sequence(
                &self.device.stream,
                first as u32,
                rows as u32,
                self.workspace_rows as u32,
            )?;
        } else {
            ensure!(
                axes.iter()
                    .all(|axis| axis.iter().enumerate().all(|(r, &v)| v == first + r as i32)),
                "legacy layer injection requires contiguous equal position axes"
            );
        }
        self.position = first as usize;
        self.device
            .stream
            .memcpy_htod(&[first], &mut self.work.position)?;
        Ok(())
    }

    #[cfg(any(feature = "cuda", test))]
    pub(in crate::backend::gpu::engine) fn bind_gdn_snapshots(
        &mut self,
        snapshots: &[crate::backend::gpu::engine::mixer_state::GdnState],
        verify_rows: usize,
    ) -> Result<()> {
        let q = self.qwen.as_mut().context("Q38 runtime missing")?;
        let stream = &self.device.stream;
        let g = *q
            .gdn
            .as_ref()
            .context("GDN snapshots have no GDN specification")?;
        let cd = g.conv_dim()?;
        ensure!(
            (1..=g.snapshot_limit()? as usize).contains(&verify_rows),
            "GDN hv={} verify_rows={verify_rows} exceeds snapshot bound={}",
            g.hv,
            g.snapshot_limit()?
        );
        let mut states = snapshots.iter();
        for layer in &mut q.layers {
            if let BoundMixer::Gdn {
                prefill, verify, ..
            } = &mut layer.mixer
            {
                let state = states.next().context("missing GDN snapshot allocation")?;
                let state_width = (g.hv * g.dk * g.dv) as usize;
                let history_width = (cd * g.history_width) as usize;
                let slots = state.s.len() / state_width;
                ensure!(
                    slots > 0
                        && slots < g.snapshot_limit()? as usize
                        && slots >= verify_rows - 1
                        && state.s.len() == slots * state_width
                        && state.history.len() == slots * history_width,
                    "GDN snapshot storage hv={} rows={verify_rows} slots={slots} state_words={} history_words={}",
                    g.hv,
                    state.s.len(),
                    state.history.len()
                );
                let s = view(
                    &state.s,
                    stream,
                    0,
                    [slots as u32, g.hv, g.dk, g.dv],
                    [
                        u64::from(g.hv * g.dk * g.dv),
                        u64::from(g.dk * g.dv),
                        u64::from(g.dv),
                        1,
                    ],
                )?;
                let h = view(
                    &state.history,
                    stream,
                    0,
                    [slots as u32, cd, g.history_width],
                    [
                        u64::from(cd * g.history_width),
                        u64::from(g.history_width),
                        1,
                    ],
                )?;
                *verify = (1..=verify_rows)
                    .map(|rows| prefill.full.for_rows(rows as u32, Some((s, h))))
                    .collect::<Result<_>>()?;
            }
        }
        ensure!(states.next().is_none(), "extra GDN snapshot allocation");
        Ok(())
    }

    pub(in crate::backend::gpu::engine) fn bind_gdn_verify_inputs(
        &mut self,
        verify_rows: usize,
    ) -> Result<()> {
        let q = self.qwen.as_mut().context("Q38 runtime missing")?;
        let inputs = &self.spec.as_ref().context("MoE chain missing")?.gdn_inputs;
        let stream = &self.device.stream;
        let g = q.gdn.as_ref().context("GDN verify runtime missing")?;
        let cd = g.conv_dim()? as usize;
        let hv = g.hv as usize;
        let a_width = g.ab_width()? as usize - hv;
        ensure!(
            (2..=g.snapshot_limit()? as usize).contains(&verify_rows),
            "GDN hv={} verify_rows={verify_rows} exceeds snapshot bound={}",
            g.hv,
            g.snapshot_limit()?
        );
        let slots = verify_rows - 1;
        let mut items = inputs.iter();
        for layer in &mut q.layers {
            if let BoundMixer::Gdn {
                prefill,
                verify,
                replay,
                ..
            } = &mut layer.mixer
            {
                let input = items
                    .next()
                    .context("missing GDN verify input allocation")?;
                ensure!(
                    input.qkv.len() == slots * cd && input.ab.len() == slots * (a_width + hv),
                    "GDN verify input storage hv={} rows={verify_rows} slots={slots} qkv={} ab={}",
                    g.hv,
                    input.qkv.len(),
                    input.ab.len()
                );
                let qkv = matrix(&input.qkv, stream, 0, slots, cd)?;
                let a = match g.gate_mode {
                    crate::plan::op_contract::GdnGateMode::PerHead => {
                        GdnGateInput::PerHead(matrix(&input.ab, stream, 0, slots, hv)?)
                    }
                    crate::plan::op_contract::GdnGateMode::PerChannel { .. } => {
                        GdnGateInput::PerChannel(heads(&input.ab, stream, 0, slots, g.hv, g.dv)?)
                    }
                };
                let b = matrix(&input.ab, stream, slots * a_width, slots, hv)?;
                *verify = (1..=verify_rows)
                    .map(|rows| prefill.full.for_verify(rows as u32, None))
                    .collect::<Result<_>>()?;
                *replay = (1..=slots)
                    .map(|rows| prefill.full.for_verify(rows as u32, Some((qkv, a, b))))
                    .collect::<Result<_>>()?;
            }
        }
        ensure!(items.next().is_none(), "extra GDN verify input allocation");
        Ok(())
    }

    pub(in crate::backend::gpu::engine) fn replay_gdn_prefix(
        &mut self,
        start: usize,
        committed: usize,
    ) -> Result<()> {
        ensure!(committed > 0, "GDN replay requires committed > 0");
        let s = &self.device.stream;
        self.state.set_sequence(
            s,
            start as u32,
            committed as u32,
            self.workspace_rows as u32,
        )?;
        let meta = self.state.seq_ref(s)?;
        let q = self.qwen.as_ref().context("Q38 runtime missing")?;
        for layer in &q.layers {
            if let BoundMixer::Gdn { replay, .. } = &layer.mixer {
                let plan = replay
                    .get(committed - 1)
                    .context("GDN replay plan missing")?;
                GdnOps::run_step(
                    plan,
                    s,
                    meta,
                    ExecutionPhase::Prefill,
                    scratch(&q.scratch, s),
                    true,
                    crate::backend::gpu::ops::gdn::GdnStepFusions::default(),
                )?;
            }
        }
        Ok(())
    }

    pub(in crate::backend::gpu::engine) fn reset_qwen_positions(&mut self) -> Result<()> {
        if let Some(q) = self.qwen.as_mut() {
            q.image_blocks = None;
            #[cfg(test)]
            {
                q.vision_encode_calls = 0;
                q.audio_encode_calls = 0;
            }
            let positions =
                crate::media::vision_input::PositionPlan::text(1, self.capacity)?.packed_axes()?;
            self.device
                .stream
                .memcpy_htod(&positions, &mut q.positions)?;
        }
        Ok(())
    }

    pub fn prefill_multimodal(
        &mut self,
        input: &crate::media::vision_input::MultimodalInput<'_>,
        mut trace: Option<&mut Trace>,
    ) -> Result<u32> {
        self.closure.assert_ready()?;
        if self.recurrent.is_some() {
            return self.prefill_recurrent_media(input, trace);
        }
        ensure!(
            !trace.as_ref().is_some_and(|t| t.all_layers) || input.input_ids.len() <= self.chunk,
            "all-layer multimodal trace requires one complete prompt chunk"
        );
        self.prepare_multimodal(input, trace.as_deref_mut())?;
        let identities;
        let ids = if matches!(
            self.model_spec.architecture,
            crate::model_spec::Architecture::Gemma4
                | crate::model_spec::Architecture::EmbeddingGemma2
        ) {
            let image = self
                .model_spec
                .vision
                .as_ref()
                .context("vision configuration missing")?
                .image_token;
            identities = input
                .input_ids
                .iter()
                .map(|&id| {
                    if id == image
                        || self
                            .model_spec
                            .audio
                            .as_ref()
                            .is_some_and(|a| id == a.tokens()[0])
                    {
                        0
                    } else {
                        id
                    }
                })
                .collect::<Vec<_>>();
            &identities
        } else {
            input.input_ids
        };
        let result = self.prefill_inner(ids, trace, ids.len());
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    pub(in crate::backend::gpu::engine) fn embedding_projection(
        &self,
    ) -> Result<(Tensor<bf16, 2>, CudaFunction, CudaFunction)> {
        let (weight, pool) = self
            .qwen
            .as_ref()
            .context("Gemma runtime missing")?
            .gemma
            .as_ref()
            .context("Gemma operations missing")?
            .embedding_projection
            .as_ref()
            .context("embedding projection missing")?;
        let normalize = self
            .qwen
            .as_ref()
            .context("Gemma runtime missing")?
            .gemma
            .as_ref()
            .context("Gemma operations missing")?
            .embedding_normalize
            .as_ref()
            .context("embedding normalize missing")?;
        Ok((*weight, pool.clone(), normalize.clone()))
    }

    pub(in crate::backend::gpu::engine) fn multimodal_request_bytes(
        model: &crate::model_spec::ModelSpec,
        input: &crate::media::vision_input::MultimodalInput<'_>,
        plan: &crate::media::vision_input::PositionPlan,
        capacity: usize,
        trace: bool,
    ) -> Result<(usize, usize, [usize; 2])> {
        let audio_bytes = if input.audio.is_empty() {
            [0; 2]
        } else {
            crate::backend::gpu::models::audio::AudioRuntime::request_bytes(
                model, input, plan, capacity,
            )?
        };
        let vision_bytes = if plan.slots().is_empty() {
            0
        } else {
            crate::backend::gpu::models::vision::VisionRuntime::request_bytes(
                model, input, capacity, trace,
            )?
        };
        let feature_bytes = plan
            .feature_rows()
            .checked_mul(model.hidden as usize)
            .and_then(|n| n.checked_mul(2))
            .context("media feature bytes overflow")?;
        let block_bytes = if model.per_layer_input.is_none()
            && model.architecture == crate::model_spec::Architecture::Gemma4
            && !plan.slots().is_empty()
        {
            capacity
                .checked_mul(8)
                .context("image block bytes overflow")?
        } else {
            0
        };
        let mut request = audio_bytes;
        for bytes in &mut request {
            if *bytes != 0 {
                *bytes = bytes
                    .checked_add(feature_bytes)
                    .context("audio request bytes overflow")?;
            }
            *bytes = vision_bytes
                .max(*bytes)
                .checked_add(block_bytes)
                .context("media request bytes overflow")?;
        }
        Ok((audio_bytes[0], vision_bytes, request))
    }

    pub(in crate::backend::gpu::engine) fn prepare_multimodal(
        &mut self,
        input: &crate::media::vision_input::MultimodalInput<'_>,
        mut trace: Option<&mut Trace>,
    ) -> Result<()> {
        #[cfg(feature = "rocm")]
        ensure!(
            self.model_spec.architecture != crate::model_spec::Architecture::Gemma4,
            "Gemma 4 media attention kernels are not built for HIP"
        );
        ensure!(self.qwen.is_some(), "packed images require Qwen");
        ensure!(
            self.state.kv.iter().all(|kv| kv.compact.is_none()),
            "8-bit KV is qualified for text only"
        );
        ensure!(
            !self.poisoned && self.position == 0 && self.images.is_none(),
            "multimodal prefill requires a healthy, reset sequence"
        );
        let plan = input.validate(&self.model_spec, self.capacity)?;
        let positions = plan.packed_axes()?;
        let (audio_bytes, vision_bytes, request) = Self::multimodal_request_bytes(
            &self.model_spec,
            input,
            &plan,
            self.capacity,
            trace.is_some(),
        )?;
        let request_bytes = request[usize::from(self.device.info.arch.fp16_stored_half())];
        self.qwen
            .as_ref()
            .context("media runtime missing")?
            .check_media_reservation(audio_bytes != 0, vision_bytes != 0, request_bytes)?;
        if audio_bytes != 0 {
            self.prepare_audio_weights(request_bytes)?;
        }
        if vision_bytes != 0 {
            self.prepare_vision_weights(request_bytes)?;
        }
        let q = self.qwen.as_mut().context("Q38 runtime missing")?;
        let (free, total, _) = self.device.pool_memory()?;
        let reserve = if q.media_reserved_bytes == 0 {
            total / 16
        } else {
            0
        };
        ensure!(
            free.checked_sub(reserve)
                .is_some_and(|n| request_bytes <= n),
            "vision request exceeds memory budget: required={request_bytes} free={free}"
        );
        self.poisoned = true;
        let images = if vision_bytes != 0 {
            let vision = q.vision.as_ref().context("vision runtime missing")?;
            let request = vision.prepare(
                &self.device,
                &mut self.blas,
                input,
                plan.clone(),
                reserve,
                trace.is_some(),
            )?;
            let images = vision.encode(
                &self.device.stream,
                &self.blas,
                request,
                trace.as_deref_mut(),
            )?;
            #[cfg(test)]
            {
                q.vision_encode_calls += 1;
            }
            images
        } else {
            q.audio
                .as_ref()
                .context("audio runtime missing")?
                .empty_features(&self.device, plan.clone())?
        };
        if audio_bytes != 0 {
            let audio = q.audio.as_ref().context("audio runtime missing")?;
            let request = audio.prepare(&self.device, &mut self.blas, input, &plan)?;
            audio.encode(
                &self.device.stream,
                &self.blas,
                request,
                &images.features,
                trace.as_deref_mut(),
            )?;
            #[cfg(test)]
            {
                q.audio_encode_calls += if matches!(
                    self.model_spec.audio,
                    Some(crate::model_spec::AudioConfig::Raw(_))
                ) {
                    1
                } else {
                    input.audio.len()
                };
            }
        }
        if self.model_spec.architecture == crate::model_spec::Architecture::Gemma4
            && self.model_spec.per_layer_input.is_none()
            && !plan.slots().is_empty()
        {
            ensure!(
                plan.slots()
                    .iter()
                    .all(|slot| slot.tokens.len() <= self.chunk),
                "prefill workspace cannot fit a complete image block"
            );
            q.image_blocks = Some(self.device.stream.clone_htod(&plan.image_blocks()?)?);
        }
        if let Some(trace) = trace.as_mut() {
            let values = self.device.stream.clone_dtoh(&images.features)?;
            trace.add(
                "media_features".into(),
                vec![plan.feature_rows(), self.model_spec.hidden as usize],
                media_feature_values(&values, self.device.info.arch.fp16_stored_half()),
            )?;
        }
        self.device
            .stream
            .memcpy_htod(&positions, &mut q.positions)?;
        self.device.stream.synchronize()?;
        self.images = Some(images);
        self.poisoned = false;
        Ok(())
    }

    pub fn prepare_resident_vision(&mut self) -> Result<()> {
        if self.model_spec.vision.is_some() {
            self.prepare_vision_weights(0)?;
        }
        Ok(())
    }

    pub(crate) fn check_resident_vision_budget(
        dir: &Path,
        options: &crate::generate::speculative::Options,
    ) -> Result<()> {
        let spec = crate::model_spec::ModelSpec::read(dir)?;
        if spec.vision.is_none() {
            return Ok(());
        }
        let checkpoint = crate::format::checkpoint::MappedCheckpoint::open(dir)?;
        let main_bytes = checkpoint
            .manifest(&spec, crate::format::checkpoint::LoadPolicy::TextOnly)?
            .resident_bytes;
        let vision_bytes = checkpoint
            .manifest(&spec, crate::format::checkpoint::LoadPolicy::VisionOnly)?
            .resident_bytes;
        let kv_bytes = spec
            .layers
            .iter()
            .filter(|layer| layer.mixer == Mixer::FullAttention)
            .count()
            .checked_mul(options.capacity)
            .and_then(|n| n.checked_mul(spec.kv_heads as usize))
            .and_then(|n| n.checked_mul(spec.head_dim as usize))
            .and_then(|n| n.checked_mul(4))
            .context("resident KV byte count overflow")?;
        let mtp_bytes = crate::generate::mtp::attachment_bytes(&spec, options.capacity, 1, true)?;
        let minimum = [main_bytes, vision_bytes, kv_bytes, mtp_bytes]
            .into_iter()
            .try_fold(0usize, |sum, n| {
                sum.checked_add(n).context("resident byte count overflow")
            })?;
        let device = Device::new(options.device)?;
        let (free, total, _) = device.pool_memory()?;
        ensure!(
            free.checked_sub(total / 16).is_some_and(|n| minimum <= n),
            "co-resident MTP/vision/KV minimum exceeds memory budget: main_weights_bytes={main_bytes} mtp_minimum_bytes={mtp_bytes} vision_bytes={vision_bytes} kv_bytes={kv_bytes} minimum_required_bytes={minimum} free_bytes={free} reserve_bytes={}",
            total / 16
        );
        Ok(())
    }

    fn prepare_audio_weights(&mut self, request_bytes: usize) -> Result<()> {
        ensure!(
            !(matches!(
                self.model_spec.audio,
                Some(crate::model_spec::AudioConfig::Encoder(_))
            ) && self.device.info.arch.fp16_stored_half()),
            "Gemma4 audio encoder requires native BF16 support; device architecture {} uses FP16 stored half",
            self.device.info.arch
        );
        let q = self.qwen.as_mut().context("audio text runtime missing")?;
        q.check_media_reservation(true, false, request_bytes)?;
        if q.audio.is_some() {
            return Ok(());
        }
        let manifest = crate::format::checkpoint::MappedCheckpoint::open(&q.checkpoint_dir)?
            .manifest(
                &self.model_spec,
                crate::format::checkpoint::LoadPolicy::AudioOnly,
            )?;
        let needed = manifest
            .resident_bytes
            .checked_add(request_bytes)
            .and_then(|n| n.checked_add(1024 * 1024))
            .context("audio resident budget overflow")?;
        let (free, total, _) = self.device.pool_memory()?;
        let reserve = if q.media_reserved_bytes == 0 {
            total / 16
        } else {
            0
        };
        ensure!(
            free.checked_sub(reserve).is_some_and(|n| needed <= n),
            "audio weights/workspace exceed memory budget: additional_required_bytes={needed} free_bytes={free} reserve_bytes={}",
            reserve
        );
        self.poisoned = true;
        let mut catalog = WeightCatalog::load_with_policy(
            &q.checkpoint_dir,
            &self.model_spec,
            &self.device,
            crate::format::checkpoint::LoadPolicy::AudioOnly,
        )?;
        q.audio = Some(
            crate::backend::gpu::models::audio::AudioRuntime::from_catalog(
                &self.model_spec,
                &mut catalog,
                &self.device,
                &mut self.blas,
                q.common.clone(),
            )?,
        );
        ensure!(catalog.tensors.is_empty(), "audio weights left unbound");
        self.device.finish_upload()?;
        self.poisoned = false;
        Ok(())
    }

    fn prepare_vision_weights(&mut self, request_bytes: usize) -> Result<()> {
        let kv_bytes = self
            .state
            .kv
            .iter()
            .map(|v| (v.k.len() + v.v.len()) * size_of::<bf16>())
            .sum::<usize>();
        #[cfg(feature = "cuda")]
        let mtp_bytes = if self.mtp.is_some() {
            crate::generate::mtp::attachment_bytes(
                &self.model_spec,
                self.capacity,
                self.chunk,
                true,
            )?
        } else {
            0
        };
        #[cfg(feature = "rocm")]
        let mtp_bytes = 0usize;
        let q = self.qwen.as_mut().context("Q38 runtime missing")?;
        q.check_media_reservation(false, true, request_bytes)?;
        if q.vision.is_none() {
            let manifest = crate::format::checkpoint::MappedCheckpoint::open(&q.checkpoint_dir)?
                .manifest(
                    &self.model_spec,
                    crate::format::checkpoint::LoadPolicy::VisionOnly,
                )?;
            let needed = manifest
                .resident_bytes
                .checked_add(request_bytes)
                .context("vision resident/workspace overflow")?;
            let (free, total, _) = self.device.pool_memory()?;
            let reserve = if q.media_reserved_bytes == 0 {
                total / 16
            } else {
                0
            };
            eprintln!(
                "{}",
                serde_json::json!({"serve_resident_budget": {
                    "main_weights_bytes": self.weights.bytes, "mtp_attachment_bytes": mtp_bytes,
                    "vision_weights_bytes": manifest.resident_bytes, "kv_bytes": kv_bytes,
                    "request_bytes": request_bytes, "free_bytes": free, "reserve_bytes": reserve,
                    "additional_required_bytes": needed, "chunk": self.chunk,
                }})
            );
            ensure!(
                free.checked_sub(reserve).is_some_and(|n| needed <= n),
                "co-resident MTP/vision/KV exceeds memory budget: mtp_bytes={mtp_bytes} vision_bytes={} kv_bytes={kv_bytes} request_bytes={request_bytes} additional_required_bytes={needed} free_bytes={free} reserve_bytes={}",
                manifest.resident_bytes,
                reserve
            );
            self.poisoned = true;
            let mut catalog = WeightCatalog::load_with_policy(
                &q.checkpoint_dir,
                &self.model_spec,
                &self.device,
                crate::format::checkpoint::LoadPolicy::VisionOnly,
            )?;
            q.vision = Some(
                crate::backend::gpu::models::vision::VisionRuntime::from_catalog(
                    &self.model_spec,
                    &mut catalog,
                    &self.device,
                    q.common.clone(),
                )?,
            );
            ensure!(catalog.tensors.is_empty(), "vision weights left unbound");
            q.vision_bytes = catalog.bytes;
            self.device.finish_upload()?;
            self.poisoned = false;
        }
        Ok(())
    }
    #[cfg(all(test, feature = "rocm"))]
    pub(in crate::backend::gpu::engine) fn prepare_hip_fixture(&self) -> Result<()> {
        let q = self
            .qwen
            .as_ref()
            .context("fixture hybrid runtime missing")?;
        for rows in 1..=self.workspace_rows as u32 {
            for layer in &q.layers {
                for shape in layer.linear.library_shapes(rows) {
                    self.blas
                        .prepare_fixed(rows, shape.output as u32, shape.input as u32)?;
                }
                if let BoundFfn::Moe { shared, .. } = &layer.ffn {
                    for weight in shared {
                        self.blas
                            .prepare_fixed(rows, weight.shape[0], weight.shape[1])?;
                    }
                }
            }
            self.blas
                .prepare_fixed(rows, self.model_spec.vocab, self.model_spec.hidden)?;
        }
        Ok(())
    }
    #[cfg(feature = "rocm")]
    fn initialize_hip_hybrid(
        &mut self,
        model: &Path,
        draft_path: Option<&Path>,
        context_rows: usize,
    ) -> Result<()> {
        use crate::backend::gpu::calibrate::closure::Profile;
        use crate::backend::gpu::calibrate::closure::hash;
        use crate::backend::gpu::calibrate::closure::write_cache;
        use crate::backend::{gpu::ops::blas::Choice, setup::LinearShape};
        let runtime = self.qwen.as_ref().context("HIP hybrid runtime missing")?;
        let buckets = (1..=runtime.workspace_rows)
            .map(|rows| bucketed_prefill_rows(rows, runtime.workspace_rows))
            .collect::<Result<BTreeSet<_>>>()?;
        let mut linear = BTreeSet::from([LinearShape {
            rows: 1,
            output: self.config.vocab_size,
            input: self.config.hidden_size,
        }]);
        for rows in buckets {
            if let Some(ple) = runtime.gemma.as_ref().and_then(|ops| ops.ple.as_ref()) {
                linear.insert(LinearShape {
                    rows: rows as usize,
                    output: ple.projection.shape[0] as usize,
                    input: ple.projection.shape[1] as usize,
                });
                linear.insert(LinearShape {
                    rows: rows as usize,
                    output: self.config.vocab_size,
                    input: self.config.hidden_size,
                });
            }
            for layer in &runtime.layers {
                linear.extend(layer.linear.library_shapes(rows));
                if let BoundFfn::Moe { shared, .. } = &layer.ffn {
                    linear.extend(shared.iter().map(|weight| LinearShape {
                        rows: rows as usize,
                        output: weight.shape[0] as usize,
                        input: weight.shape[1] as usize,
                    }));
                }
            }
        }
        let draft = self
            .spec
            .as_ref()
            .map(|spec| -> Result<_> {
                Ok((
                    &spec.draft.config,
                    draft_path.context("HIP hybrid draft path missing")?,
                    context_rows,
                ))
            })
            .transpose()?;
        let profile =
            Profile::hip_hybrid(linear, self.capacity, self.workspace_rows, model, draft)?;
        let identity = self.blas.identity().clone();
        let tag = hash(&serde_json::to_vec(&(&identity, &profile))?);
        let path = self.runtime.join(format!("hip-hybrid-{tag}.json"));
        let manifest = self.runtime.join(format!("hip-closure-{tag}.json"));
        self.closure.preflight(&[path.clone(), manifest.clone()])?;
        let cached = self.closure.access(&path)?;
        let choices: Vec<Choice> = if cached {
            let choices: Vec<Choice> = serde_json::from_slice(&std::fs::read(&path)?)?;
            ensure!(
                choices
                    .iter()
                    .map(|choice| choice.shape)
                    .collect::<BTreeSet<_>>()
                    == profile.linear
                    && choices.len() == profile.linear.len(),
                "HIP hybrid linear closure is incomplete or duplicated"
            );
            for choice in &choices {
                ensure!(
                    !self.blas.wmma_candidate(choice.shape) || choice.setup_median_ms.is_some(),
                    "HIP hybrid closure lacks WMMA/library setup selection"
                );
                self.blas.prepare_choice(choice.shape, None, Some(choice))?;
            }
            choices
        } else {
            let mut choices = Vec::with_capacity(profile.linear.len());
            for &shape in &profile.linear {
                if !self.blas.wmma_candidate(shape) {
                    choices.push(self.blas.prepare_choice(shape, None, None)?);
                    continue;
                }
                self.closure.measurement()?;
                let values: Vec<_> = (0..shape.rows * shape.input)
                    .map(|i| bf16::from_f32(((i * 17 + 31) % 257) as f32 / 256.0 - 0.5))
                    .collect();
                let input = self.device.stream.clone_htod(&values)?;
                let weight = if shape.output == self.config.vocab_size
                    && shape.input == self.config.hidden_size
                {
                    Some(&self.weights.head)
                } else {
                    runtime
                        .catalog
                        .manifest
                        .entries
                        .iter()
                        .find_map(|(name, entry)| {
                            if entry.shape != [shape.output, shape.input]
                                || !name.ends_with(".weight")
                            {
                                return None;
                            }
                            match runtime.catalog.tensors.get(name) {
                                Some(crate::backend::gpu::weights::StoredTensor::Bf16(weight)) => {
                                    Some(weight)
                                }
                                _ => None,
                            }
                        })
                };
                let choice = if let Some(weight) = weight {
                    self.blas.calibrate_shape(shape, weight, &input)?
                } else {
                    let draft = &self
                        .spec
                        .as_ref()
                        .context("HIP hybrid calibration shape lacks target/draft weight")?
                        .draft;
                    self.blas
                        .calibrate_shape(shape, &draft.calibration_weight(shape)?, &input)?
                };
                choices.push(choice);
            }
            write_cache(&path, &choices)?;
            choices
        };
        let decode = if self.model_spec.architecture == crate::model_spec::Architecture::Flint {
            let plan = crate::backend::gpu::ops::attention::verification::hip_plan(
                &self.device.ctx,
                self.capacity,
                1,
                false,
                self.config.num_attention_heads,
            )?;
            self.decode = Some(Attention::new(
                &self.device.ctx,
                &self.device.stream,
                &self.config,
                self.capacity,
                plan,
            )?);
            Some(plan)
        } else {
            None
        };
        self.closure.finish_with_key(profile, manifest, identity)?;
        eprintln!(
            "{}",
            serde_json::json!({"hip_hybrid_setup":{
                "cached":cached,
                "measurements":if cached {0} else {choices.iter().filter(|c|c.setup_median_ms.is_some()).count()}, "decode":decode, "calibration":"untuned correctness-only"
            }})
        );
        Ok(())
    }
    pub(in crate::backend::gpu::engine) fn prepare_qwen(&mut self, rows: usize) -> Result<()> {
        self.qwen.as_mut().context("Q38 runtime missing")?.prepare(
            &self.blas,
            u32::try_from(rows)?,
            &self.model_spec,
        )
    }
    pub(in crate::backend::gpu::engine) fn prepare_prefill_rows(
        &mut self,
        rows: usize,
    ) -> Result<()> {
        if self.qwen.is_some() {
            let vocab = self.model_spec.vocab;
            let hidden = self.model_spec.hidden;
            let q = self.qwen.as_mut().context("Q38 runtime missing")?;
            return q.prepare_prefill_rows(&self.blas, u32::try_from(rows)?, vocab, hidden);
        }
        self.prepare(rows)
    }
    pub(in crate::backend::gpu::engine) fn qwen_advance(&mut self) -> Result<()> {
        let q = self.qwen.as_ref().context("Q38 runtime missing")?;
        self.state.advance_sequence(
            &self.device.stream,
            &q.advance,
            Some(&mut self.work.position),
            Some(&mut self.work.length),
        )?;
        self.state.compact_commit(&self.device.stream, false)
    }

    pub(in crate::backend::gpu::engine) fn prefill_dense_layers(
        &mut self,
        ids: &[u32],
        mut trace: Option<&mut Trace>,
        keep: usize,
        after_chunk: &mut impl FnMut(&mut Self, &[u32]) -> Result<()>,
    ) -> Result<u32> {
        let prefix = self.position;
        let trace_offset = ids
            .len()
            .checked_sub(keep)
            .context("dense prefill trace extent")?;
        let mut prompt = self
            .qwen
            .as_mut()
            .context("Qwen runtime missing")?
            .prompt
            .take()
            .context("dense prefill prompt buffers missing")?;
        let result = (|| {
            ensure!(
                self.model_spec.moe.is_none() && self.images.is_none(),
                "layer-major prefill requires dense text"
            );
            let elements = self
                .capacity
                .checked_mul(self.model_spec.hidden as usize)
                .and_then(|n| n.checked_mul(2))
                .context("dense prefill prompt extent overflow")?;
            ensure!(
                prompt.len() == elements,
                "dense prefill prompt allocation differs from its plan"
            );
            let batch = crate::backend::gpu::ops::common::begin_fp16_batch(
                self.device.info.arch.fp16_stored_half(),
                &self.device.stream,
            )?;
            self.dense_prefill_embed(ids, prefix, trace_offset, trace.as_deref_mut(), &mut prompt)?;
            for layer in 0..self.model_spec.layers.len() {
                self.dense_prefill_layer(
                    layer,
                    ids,
                    prefix,
                    trace_offset,
                    trace.as_deref_mut(),
                    &mut prompt,
                )?;
            }
            self.dense_prefill_finish(ids, prefix, trace_offset, trace, &prompt, after_chunk)?;
            batch.finish()?;
            let stream = &self.device.stream;
            stream.memcpy_htod(&[self.position as i32], &mut self.work.position)?;
            stream.memcpy_htod(&[(self.position + 1) as i32], &mut self.work.length)?;
            if self.position < self.capacity {
                self.state.set_sequence(
                    stream,
                    self.position as u32,
                    1,
                    self.workspace_rows as u32,
                )?;
            }
            let token = self.token()?;
            self.pending_token = Some(token);
            Ok(token)
        })();
        self.qwen.as_mut().context("Qwen runtime missing")?.prompt = Some(prompt);
        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    /// Residual rows `[ids, hidden]` after decoder layer `last` of one causal prompt from position zero: the
    /// output of layer `last` before any later layer or the final norm. The sequence is reset afterwards.
    /// Rows are BF16 values; on devices that store FP16 halves the stored FP16 rows are converted.
    #[cfg(feature = "cuda")]
    pub fn hidden_after_layer(&mut self, ids: &[u32], last: usize) -> Result<Vec<bf16>> {
        ensure!(
            self.qwen.is_some()
                && self.model_spec.moe.is_none()
                && self.images.is_none()
                && !self.poisoned
                && self.position == 0,
            "layer exit requires a healthy, reset dense Qwen sequence"
        );
        self.run_hidden_after_layer(ids, last)
    }

    /// Multimodal layer exit: encodes images one grid at a time, installs 3D mRoPE positions,
    /// and returns `[ids, hidden]` after layer `last`.
    #[cfg(feature = "cuda")]
    pub fn hidden_after_layer_multimodal(
        &mut self,
        input: &crate::media::vision_input::MultimodalInput<'_>,
        last: usize,
    ) -> Result<Vec<bf16>> {
        if input.grids.is_empty() {
            ensure!(
                input.audio.is_empty()
                    && input.pixel_values.is_empty()
                    && input.modality_ids.len() == input.input_ids.len()
                    && input.modality_ids.iter().all(|&m| m == 0),
                "media or invalid text modalities without a vision grid"
            );
            return self.hidden_after_layer(input.input_ids, last);
        }
        ensure!(
            self.qwen.is_some()
                && self.model_spec.moe.is_none()
                && self.images.is_none()
                && !self.poisoned
                && self.position == 0
                && input.audio.is_empty(),
            "multimodal layer exit requires a healthy, reset dense Qwen sequence with images only"
        );
        use crate::backend::gpu::models::vision::LayerNormTower;
        let plan = input.validate(&self.model_spec, self.capacity)?;
        let positions = plan.packed_axes()?;
        let req = LayerNormTower::per_image_request_bytes(&self.model_spec, input, self.capacity)?;
        self.prepare_vision_weights(req)?;
        let q = self.qwen.as_mut().context("Q38 runtime missing")?;
        let (free, total, _) = self.device.pool_memory()?;
        let reserve = if q.media_reserved_bytes == 0 {
            total / 16
        } else {
            0
        };
        ensure!(
            free.checked_sub(reserve).is_some_and(|n| req <= n),
            "vision request exceeds memory budget: required={req} free={free}"
        );
        self.poisoned = true;
        let vision = q.vision.as_ref().context("vision runtime missing")?;
        let images =
            vision.encode_per_image((&self.device, &mut self.blas), input, plan, reserve)?;
        self.device
            .stream
            .memcpy_htod(&positions, &mut q.positions)?;
        self.device.stream.synchronize()?;
        (self.images, self.poisoned) = (Some(images), false);
        self.run_hidden_after_layer(input.input_ids, last)
    }

    #[cfg(feature = "cuda")]
    fn run_hidden_after_layer(&mut self, ids: &[u32], last: usize) -> Result<Vec<bf16>> {
        ensure!(
            !ids.is_empty() && ids.len() <= self.capacity,
            "layer exit prompt of {} tokens outside capacity {}",
            ids.len(),
            self.capacity
        );
        let active_layers = self
            .qwen
            .as_ref()
            .and_then(|q| q.layer_exit)
            .map_or(self.config.num_hidden_layers, |limit| limit + 1);
        ensure!(
            last < active_layers,
            "layer exit {last} outside {active_layers} loaded layers"
        );
        let hidden = self.model_spec.hidden as usize;
        let result = (|| -> Result<Vec<bf16>> {
            let stream = self.device.stream.clone();
            let mut out = Vec::with_capacity(ids.len() * hidden);
            for start in (0..ids.len()).step_by(self.chunk) {
                let rows = self.chunk.min(ids.len() - start);
                self.prepare_prefill_rows(rows)?;
                self.state.set_sequence(
                    &stream,
                    self.position as u32,
                    rows as u32,
                    self.workspace_rows as u32,
                )?;
                stream.memcpy_htod(
                    &ids[start..start + rows],
                    &mut self.work.ids.slice_mut(..rows),
                )?;
                stream.memcpy_htod(&[self.position as i32], &mut self.work.position)?;
                let step = crate::backend::Step {
                    rows,
                    input: crate::backend::Input::Ids,
                    head: Head::None,
                    mask: crate::backend::Mask::Causal,
                };
                self.prepare_step(step)?;
                if let Some(src) = self.qwen.as_ref().and_then(|q| q.embed_source.as_ref()) {
                    let gathered = crate::backend::gpu::weights::WeightCatalog::gather_embed_rows(
                        src,
                        &ids[start..start + rows],
                        self.device.info.arch.fp16_stored_half(),
                    )?;
                    stream.memcpy_htod(&gathered, &mut self.work.x.slice_mut(..rows * hidden))?;
                }
                let mut trace: Option<Target<'_>> = None;
                self.run_operator(crate::backend::Operator::Embed, 0, step, &mut trace)?;
                for layer in 0..=last {
                    self.run_layer(layer, step, &mut trace)?;
                }
                out.extend(stream.clone_dtoh(&self.work.x.slice(..rows * hidden))?);
                self.position += rows;
            }
            if self.device.info.arch.fp16_stored_half() {
                stored_half_rows_as_bf16(&mut out);
            }
            Ok(out)
        })();
        match result {
            Ok(out) => {
                self.reset()?;
                Ok(out)
            }
            Err(error) => {
                self.poisoned = true;
                Err(error)
            }
        }
    }

    pub(in crate::backend::gpu::engine) fn dense_prefill_chunk(
        &mut self,
        ids: &[u32],
        prefix: usize,
        start: usize,
        expected: usize,
    ) -> Result<usize> {
        let rows = ids
            .len()
            .checked_sub(start)
            .context("dense prefill chunk start")?
            .min(self.chunk);
        let end = crate::generate::prefill::chunk_end(start, expected, rows, ids.len())?;
        let position = prefix
            .checked_add(start)
            .context("dense prefill position overflow")?;
        ensure!(
            position
                .checked_add(rows)
                .is_some_and(|end| end <= self.capacity),
            "dense prefill exceeds capacity"
        );
        let stream = &self.device.stream;
        self.state.set_sequence(
            stream,
            position as u32,
            rows as u32,
            self.workspace_rows as u32,
        )?;
        stream.memcpy_htod(&[position as i32], &mut self.work.position)?;
        stream.memcpy_htod(&ids[start..end], &mut self.work.ids.slice_mut(..rows))?;
        self.position = position;
        self.resident_ids_len = rows;
        self.last_input_kind = Some(PrefixLastInputKind::PrefillChunk);
        self.prepare_step(crate::backend::Step {
            rows,
            input: crate::backend::Input::Ids,
            head: Head::None,
            mask: crate::backend::Mask::Causal,
        })?;
        Ok(end)
    }

    fn dense_prefill_embed(
        &mut self,
        ids: &[u32],
        prefix: usize,
        trace_offset: usize,
        mut trace: Option<&mut Trace>,
        prompt: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        let stream = self.device.stream.clone();
        let hidden = self.model_spec.hidden as usize;
        let mut next = 0;
        for start in (0..ids.len()).step_by(self.chunk) {
            next = self.dense_prefill_chunk(ids, prefix, start, next)?;
            let rows = next - start;
            let skip = trace_offset.saturating_sub(start).min(rows);
            let name = format!(
                "prefill.{}",
                (start / self.chunk).saturating_sub(trace_offset / self.chunk)
            );
            let mut target = trace
                .as_deref_mut()
                .filter(|_| skip < rows)
                .map(|trace| Target {
                    trace,
                    prefix: &name,
                    skip,
                });
            self.run_operator(
                crate::backend::Operator::Embed,
                0,
                crate::backend::Step {
                    rows,
                    input: crate::backend::Input::Ids,
                    head: Head::None,
                    mask: crate::backend::Mask::Causal,
                },
                &mut target,
            )?;
            stream.memcpy_dtod(
                &self.work.x.slice(..rows * hidden),
                &mut prompt.slice_mut(start * hidden..next * hidden),
            )?;
        }
        Ok(())
    }

    fn dense_prefill_layer(
        &mut self,
        layer: usize,
        ids: &[u32],
        prefix: usize,
        trace_offset: usize,
        mut trace: Option<&mut Trace>,
        prompt: &mut CudaSlice<bf16>,
    ) -> Result<()> {
        let stream = self.device.stream.clone();
        let hidden = self.model_spec.hidden as usize;
        let normalized = self.capacity * hidden;
        self.qwen_layer_begin(
            layer,
            crate::backend::Step {
                rows: self.chunk,
                input: crate::backend::Input::Ids,
                head: Head::None,
                mask: crate::backend::Mask::Causal,
            },
        )?;
        let mut next = 0;
        for start in (0..ids.len()).step_by(self.chunk) {
            next = self.dense_prefill_chunk(ids, prefix, start, next)?;
            let rows = next - start;
            self.qwen
                .as_ref()
                .context("Qwen runtime missing")?
                .select_positions(&stream, self.state.seq_ref(&stream)?, self.workspace_rows)?;
            stream.memcpy_dtod(
                &prompt.slice(start * hidden..next * hidden),
                &mut self.work.x.slice_mut(..rows * hidden),
            )?;
            stream.memcpy_dtod(
                &prompt.slice(normalized + start * hidden..normalized + next * hidden),
                &mut self.work.n.slice_mut(..rows * hidden),
            )?;
            let skip = trace_offset.saturating_sub(start).min(rows);
            let name = format!(
                "prefill.{}",
                (start / self.chunk).saturating_sub(trace_offset / self.chunk)
            );
            let mut target = trace
                .as_deref_mut()
                .filter(|_| skip < rows)
                .map(|trace| Target {
                    trace,
                    prefix: &name,
                    skip,
                });
            self.run_layer_program(
                layer,
                crate::backend::Step {
                    rows,
                    input: crate::backend::Input::Ids,
                    head: Head::None,
                    mask: crate::backend::Mask::Causal,
                },
                &mut target,
            )?;
            stream.memcpy_dtod(
                &self.work.x.slice(..rows * hidden),
                &mut prompt.slice_mut(start * hidden..next * hidden),
            )?;
            stream.memcpy_dtod(
                &self.work.n.slice(..rows * hidden),
                &mut prompt.slice_mut(normalized + start * hidden..normalized + next * hidden),
            )?;
        }
        self.dense_layer_end(layer)
    }

    fn dense_prefill_finish(
        &mut self,
        ids: &[u32],
        prefix: usize,
        trace_offset: usize,
        mut trace: Option<&mut Trace>,
        prompt: &CudaSlice<bf16>,
        after_chunk: &mut impl FnMut(&mut Self, &[u32]) -> Result<()>,
    ) -> Result<()> {
        let stream = self.device.stream.clone();
        let hidden = self.model_spec.hidden as usize;
        let normalized = self.capacity * hidden;
        let mut next = 0;
        for start in (0..ids.len()).step_by(self.chunk) {
            next = self.dense_prefill_chunk(ids, prefix, start, next)?;
            let rows = next - start;
            stream.memcpy_dtod(
                &prompt.slice(start * hidden..next * hidden),
                &mut self.work.x.slice_mut(..rows * hidden),
            )?;
            stream.memcpy_dtod(
                &prompt.slice(normalized + start * hidden..normalized + next * hidden),
                &mut self.work.n.slice_mut(..rows * hidden),
            )?;
            let skip = trace_offset.saturating_sub(start).min(rows);
            let name = format!(
                "prefill.{}",
                (start / self.chunk).saturating_sub(trace_offset / self.chunk)
            );
            let mut target = trace
                .as_deref_mut()
                .filter(|_| skip < rows)
                .map(|trace| Target {
                    trace,
                    prefix: &name,
                    skip,
                });
            self.run_operator(
                crate::backend::Operator::Head,
                0,
                crate::backend::Step {
                    rows,
                    input: crate::backend::Input::Ids,
                    head: if next == ids.len() {
                        Head::Last
                    } else {
                        Head::None
                    },
                    mask: crate::backend::Mask::Causal,
                },
                &mut target,
            )?;
            if next == ids.len() {
                self.logits_cache.mark_valid();
            } else {
                self.logits_cache.invalidate();
            }
            after_chunk(self, &ids[start..next])?;
            self.committed_prefix_ids
                .extend_from_slice(&ids[start..next]);
            self.position = prefix + next;
        }
        Ok(())
    }

    pub(in crate::backend::gpu::engine) fn qwen_layer_begin(
        &mut self,
        i: usize,
        step: crate::backend::Step<'_>,
    ) -> Result<()> {
        if let Some(dense) = self.qwen.as_mut().and_then(|q| q.catalog.dense.as_mut()) {
            dense.begin(i, &self.device.stream)?;
        }
        if let Some(dense) = self.catalog.as_mut().and_then(|c| c.dense.as_mut()) {
            dense.begin(i, &self.device.stream)?;
        }
        #[cfg(feature = "rocm")]
        ensure!(
            i < self.model_spec.layers.len() && step.rows > 0,
            "HIP layer begin has invalid layer/rows"
        );
        #[cfg(feature = "cuda")]
        if let Some(qwen) = self
            .qwen
            .as_mut()
            .filter(|_| step.input == crate::backend::Input::Ids)
            && qwen.layers[i]
                .linear
                .materializes_at(&self.blas, step.rows)?
        {
            qwen.layers[i]
                .linear
                .materialize(&self.blas, &self.device.stream)?;
        }
        Ok(())
    }

    pub(in crate::backend::gpu::engine) fn dense_streaming(&self) -> bool {
        self.qwen
            .as_ref()
            .is_some_and(|q| q.catalog.dense.is_some())
            || self
                .catalog
                .as_ref()
                .is_some_and(|catalog| catalog.dense.is_some())
    }

    pub(in crate::backend::gpu::engine) fn dense_checkpoint_bytes(&self) -> Option<usize> {
        if let Some(q) = &self.qwen {
            return q
                .catalog
                .dense
                .as_ref()
                .map(|_| q.catalog.manifest.resident_bytes);
        }
        self.catalog.as_ref().and_then(|catalog| {
            catalog
                .dense
                .as_ref()
                .map(|_| catalog.manifest.resident_bytes)
        })
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn dense_placement(&self) -> Option<&crate::generate::prefill::DensePlacement> {
        self.qwen
            .as_ref()
            .and_then(|q| q.catalog.dense.as_ref().map(|dense| &dense.plan))
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn dense_ring_counts(&mut self) -> Result<(u64, u64)> {
        self.qwen
            .as_mut()
            .and_then(|q| q.catalog.dense.as_mut())
            .context("dense streaming runtime missing")?
            .flush_ring_counts()
    }

    pub(in crate::backend::gpu::engine) fn dense_graph_ready(&self) -> bool {
        let qwen_ready = self.qwen.as_ref().is_some_and(|q| {
            q.catalog.dense.is_some() && q.dense_graphs.len() == self.model_spec.layers.len() + 2
        });
        #[cfg(feature = "cuda")]
        {
            qwen_ready
                || (self
                    .catalog
                    .as_ref()
                    .is_some_and(|catalog| catalog.dense.is_some())
                    && self.dense_graphs.len() == self.model_spec.layers.len() + 2)
        }
        #[cfg(feature = "rocm")]
        {
            qwen_ready
        }
    }

    pub(in crate::backend::gpu::engine) fn dense_layer_end(&mut self, layer: usize) -> Result<()> {
        if let Some(dense) = self.qwen.as_mut().and_then(|q| q.catalog.dense.as_mut()) {
            dense.end(layer, &self.device.stream)?;
        }
        if let Some(dense) = self.catalog.as_mut().and_then(|c| c.dense.as_mut()) {
            dense.end(layer, &self.device.stream)?;
        }
        Ok(())
    }

    pub(in crate::backend::gpu::engine) fn run_dense_graph(&mut self) -> Result<()> {
        ensure!(
            self.dense_graph_ready(),
            "dense decode segments are not captured"
        );
        let step = crate::backend::Step {
            rows: 1,
            input: crate::backend::Input::Token,
            head: Head::Last,
            mask: crate::backend::Mask::Causal,
        };
        #[cfg(feature = "cuda")]
        if self.qwen.is_none() {
            self.dense_graphs[0].launch()?;
            for layer in 0..self.model_spec.layers.len() {
                self.qwen_layer_begin(layer, step)?;
                self.dense_graphs[layer + 1].launch()?;
                self.dense_layer_end(layer)?;
            }
            self.dense_graphs
                .last()
                .context("dense head graph missing")?
                .launch()?;
            return Ok(());
        }
        self.qwen
            .as_ref()
            .context("dense runtime missing")?
            .dense_graphs[0]
            .launch()?;
        for layer in 0..self.model_spec.layers.len() {
            self.qwen_layer_begin(layer, step)?;
            self.qwen
                .as_ref()
                .context("dense runtime missing")?
                .dense_graphs[layer + 1]
                .launch()?;
            self.dense_layer_end(layer)?;
        }
        self.qwen
            .as_ref()
            .context("dense runtime missing")?
            .dense_graphs
            .last()
            .context("dense head graph missing")?
            .launch()?;
        Ok(())
    }

    pub(in crate::backend::gpu::engine) fn capture_dense_graph(&mut self) -> Result<()> {
        if self.dense_graph_ready() {
            return Ok(());
        }
        ensure!(
            self.spec.is_none() && !self.poisoned && self.position < self.capacity,
            "invalid dense capture state"
        );
        self.closure.capture()?;
        self.ensure_decode()?;
        let stream = self.device.stream.clone();
        let position = stream.clone_dtoh(&self.work.position)?;
        let length = stream.clone_dtoh(&self.work.length)?;
        let mut checkpoint = self
            .capture_checkpoint
            .take()
            .context("dense capture checkpoint missing")?;
        let result = (|| -> Result<Vec<CudaGraph>> {
            checkpoint.save(&self.state, &self.work.token, self.position, &stream, None)?;
            self.run_decode_step(None)?;
            stream.synchronize()?;
            checkpoint.restore(&mut self.state, &mut self.work.token, &stream)?;
            stream.memcpy_htod(&position, &mut self.work.position)?;
            stream.memcpy_htod(&length, &mut self.work.length)?;
            let count = self.model_spec.layers.len();
            let mut graphs = Vec::with_capacity(count + 2);
            let step = crate::backend::Step {
                rows: 1,
                input: crate::backend::Input::Token,
                head: Head::Last,
                mask: crate::backend::Mask::Causal,
            };
            for segment in 0..count + 2 {
                if (1..=count).contains(&segment) {
                    self.qwen_layer_begin(segment - 1, step)?;
                }
                stream.synchronize()?;
                #[cfg(feature = "cuda")]
                stream
                    .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                #[cfg(feature = "rocm")]
                let capture = stream.begin_capture()?;
                let launched = if segment == 0 {
                    self.run_operator(crate::backend::Operator::Embed, 0, step, &mut None)
                } else if segment == count + 1 {
                    let head =
                        self.run_operator(crate::backend::Operator::Head, 0, step, &mut None);
                    if self.qwen.is_some() {
                        head.and_then(|()| self.qwen_advance())
                    } else {
                        head.and_then(|()| self.work.advance(&self.ops, &self.device.stream))
                    }
                } else {
                    self.run_layer_program(segment - 1, step, &mut None)
                };
                #[cfg(feature = "cuda")]
                let captured = crate::backend::gpu::ops::linear::skinny_fault::end_capture(
                    stream.clone(),
                    sys::CUgraphInstantiate_flags(0),
                );
                #[cfg(feature = "rocm")]
                let captured = capture.finish().map(Some);
                launched?;
                let graph = captured?.context("empty dense graph segment")?;
                graph.upload()?;
                graphs.push(graph);
            }
            stream.synchronize()?;
            Ok(graphs)
        })();
        let restored = (|| -> Result<()> {
            checkpoint.restore(&mut self.state, &mut self.work.token, &stream)?;
            stream.memcpy_htod(&position, &mut self.work.position)?;
            stream.memcpy_htod(&length, &mut self.work.length)?;
            stream.synchronize()?;
            Ok(())
        })();
        self.capture_checkpoint = Some(checkpoint);
        if let Err(error) = restored {
            self.poisoned = true;
            return Err(error.context("dense capture restore failed"));
        }
        match result {
            Ok(graphs) => {
                if let Some(q) = self.qwen.as_mut() {
                    q.dense_graphs = graphs;
                } else {
                    #[cfg(feature = "cuda")]
                    {
                        self.dense_graphs = graphs;
                    }
                }
            }
            Err(error) => {
                self.poisoned = true;
                return Err(error.context("dense graph capture failed"));
            }
        }
        Ok(())
    }
    pub(in crate::backend::gpu::engine) fn run_moe_if_bound(
        &mut self,
        layer: usize,
        step: crate::backend::Step<'_>,
        trace: &mut Option<Target<'_>>,
    ) -> Result<bool> {
        if self.model_spec.architecture == crate::model_spec::Architecture::DeepseekV41 {
            self.deepseek_ffn_stage(layer, step)?;
            return Ok(true);
        }
        if self
            .qwen
            .as_ref()
            .is_some_and(|runtime| runtime.layers[layer].native.is_some())
        {
            let s = &self.device.stream;
            let runtime = self.qwen.as_mut().context("native MoE runtime missing")?;
            let native = runtime.layers[layer]
                .native
                .as_mut()
                .context("native MoE binding missing")?;
            let plan = native
                .plans
                .get(step.rows.checked_sub(1).context("empty native MoE step")?)
                .context("native MoE rows outside setup closure")?;
            let h = self.model_spec.hidden as usize;
            let x = matrix(&self.work.n, s, 0, step.rows, h)?;
            let y = TensorMut(matrix(&self.work.out, s, 0, step.rows, h)?);
            plan.enqueue_route(s, x)?;
            let slots = self
                .moe_slots
                .as_mut()
                .context("native expert tier service missing")?;
            native.service_tier(s, step.rows, slots)?;
            native.plans[step.rows - 1].run(s, x, &y)?;
            slots.record_all_readers(&self.device.stream)?;
            if all_layers(trace) || layer == self.trace_layer {
                trace_value(
                    trace,
                    s,
                    &format!("{layer}.ffn"),
                    &self.work.out,
                    step.rows,
                    h,
                )?;
            }
            return Ok(true);
        }
        let ffn = self
            .qwen
            .as_ref()
            .map(|runtime| runtime.layers[layer].ffn.clone());
        #[cfg(test)]
        let ffn = ffn.or_else(|| self.moe_test_ffn.clone());
        if let Some(ffn @ BoundFfn::Moe { .. }) = ffn {
            self.run_moe_ffn(layer, step.rows, ffn, trace)?;
            return Ok(true);
        }
        Ok(false)
    }

    pub(in crate::backend::gpu::engine) fn moe_ffn_binding(
        &self,
        layer: usize,
    ) -> Result<BoundFfn> {
        let ffn = self
            .qwen
            .as_ref()
            .context("MoE hybrid runtime missing")?
            .layers
            .get(layer)
            .with_context(|| format!("MoE hybrid layer={layer} is outside runtime"))?
            .ffn
            .clone();
        ensure!(
            matches!(ffn, BoundFfn::Moe { .. }),
            "MoE hybrid layer={layer} has a dense FFN binding"
        );
        Ok(ffn)
    }

    pub(in crate::backend::gpu::engine) fn select_qwen_positions(&self) -> Result<()> {
        let q = self.qwen.as_ref().context("Q38 position runtime missing")?;
        q.select_positions(
            &self.device.stream,
            self.state.seq_ref(&self.device.stream)?,
            self.workspace_rows,
        )
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_media_prefix_scope(
        &mut self,
        input: &crate::media::vision_input::MultimodalInput<'_>,
    ) -> Result<()> {
        ensure!(
            self.model_spec.architecture == crate::model_spec::Architecture::Gemma4
                && self.model_spec.hidden == 5376
                && self.model_spec.per_layer_input.is_none()
                && self.config.num_hidden_layers == 60
                && self.position == 0
                && self.graph.is_none(),
            "invalid 31B six-layer control scope"
        );
        let plan = input.validate(&self.model_spec, self.capacity)?;
        let (_, vision, request) =
            Self::multimodal_request_bytes(&self.model_spec, input, &plan, self.capacity, false)?;
        ensure!(vision != 0, "prefix scope requires image input");
        self.prepare_vision_weights(
            request[usize::from(self.device.info.arch.fp16_stored_half())],
        )?;
        let runtime = self.qwen.as_mut().context("prefix runtime missing")?;
        ensure!(
            runtime.dense_graphs.len() == runtime.layers.len() + 2,
            "prefix control requires the full streamed capture"
        );
        let head = runtime
            .dense_graphs
            .pop()
            .context("prefix head graph missing")?;
        runtime.dense_graphs.truncate(7);
        runtime.dense_graphs.push(head);
        runtime.layers.truncate(6);
        self.model_spec.layers.truncate(6);
        self.config.num_hidden_layers = 6;
        self.reset()
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_graph_layers_probe(
        &mut self,
        token: u32,
        input: &[bf16],
        trace: &mut crate::format::trace::Trace,
    ) -> Result<()> {
        let width = self.model_spec.hidden as usize;
        ensure!(
            self.config.num_hidden_layers == 6
                && input.len() == width
                && self.position < self.capacity
                && self.dense_graph_ready(),
            "invalid captured prefix probe"
        );
        self.set_token(token)?;
        self.qwen
            .as_ref()
            .context("prefix graph runtime missing")?
            .dense_graphs[0]
            .launch()?;
        self.device
            .stream
            .memcpy_htod(input, &mut self.work.x.slice_mut(..width))?;
        let step = crate::backend::Step {
            rows: 1,
            input: crate::backend::Input::Token,
            head: Head::Last,
            mask: crate::backend::Mask::Causal,
        };
        for layer in 0..6 {
            self.qwen_layer_begin(layer, step)?;
            self.qwen
                .as_ref()
                .context("prefix graph runtime missing")?
                .dense_graphs[layer + 1]
                .launch()?;
            let values = self.device.stream.clone_dtoh(&self.work.x.slice(..width))?;
            trace.add(
                format!(".{layer}"),
                vec![1, width],
                values.into_iter().map(bf16::to_f32).collect(),
            )?;
            self.dense_layer_end(layer)?;
        }
        self.qwen
            .as_ref()
            .context("prefix graph runtime missing")?
            .dense_graphs[7]
            .launch()?;
        self.position += 1;
        self.pending_token = Some(self.token()?);
        Ok(())
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_final_probe(
        &mut self,
        input: &[bf16],
        trace: Option<&mut crate::format::trace::Trace>,
    ) -> Result<Vec<bf16>> {
        let width = self.model_spec.hidden as usize;
        ensure!(
            !input.is_empty() && input.len().is_multiple_of(width),
            "Gemma final probe input extent"
        );
        let rows = input.len() / width;
        let stream = &self.device.stream;
        stream.memcpy_htod(input, &mut self.work.x.slice_mut(..input.len()))?;
        stream.memset_zeros(&mut self.work.n.slice_mut(..input.len()))?;
        self.state
            .set_sequence(stream, 0, u32::try_from(rows)?, self.workspace_rows as u32)?;
        self.qwen
            .as_ref()
            .context("head probe runtime missing")?
            .common
            .norm
            .rms_with(
                stream,
                RowDomain {
                    meta: self.state.seq_ref(stream)?,
                    row_base: 0,
                    row_capacity: rows as u32,
                },
                heads(&self.work.x, stream, 0, rows, 1, width as u32)?,
                vector(
                    self.weights
                        .norm
                        .as_ref()
                        .context("head probe norm missing")?,
                    stream,
                )?,
                &mut TensorMut(heads(&self.work.n, stream, 0, rows, 1, width as u32)?),
                RmsOptions {
                    mode: norm_mode(&self.model_spec),
                    eps: self.model_spec.rms_eps,
                },
            )?;
        self.run_operator(
            crate::backend::Operator::Head,
            0,
            crate::backend::Step {
                rows,
                input: crate::backend::Input::Ids,
                head: Head::All,
                mask: crate::backend::Mask::Causal,
            },
            &mut None,
        )?;
        trace_value(
            &mut trace.map(|trace| Target {
                trace,
                prefix: "",
                skip: 0,
            }),
            &self.device.stream,
            "norm",
            &self.work.n,
            rows,
            width,
        )?;
        let mut output = Vec::with_capacity(rows * self.model_spec.vocab as usize);
        for row in 0..rows {
            output.extend(self.gemma_all_logits(row)?);
        }
        Ok(output)
    }

    #[cfg(all(test, feature = "cuda"))]
    /// Probe rows are packed as [rows, kv_heads, head_dim].
    pub(crate) fn gemma_kv_rows(
        &self,
        layer: usize,
        rows: usize,
    ) -> Result<(Vec<bf16>, Vec<bf16>)> {
        let layout = &self.model_spec.layers[layer];
        let geometry = layout
            .geometry
            .context("Gemma 4 attention geometry missing")?;
        let d = geometry.head_dim as usize;
        let hkv = geometry.kv_heads.unwrap_or(self.model_spec.kv_heads) as usize;
        let kv = &self.state.kv[layout.state_index as usize];
        let ring = self.state.kv_ring(layout.state_index as usize)?;
        ensure!(rows <= ring, "KV probe rows exceed the cache ring");
        let s = &self.device.stream;
        let mut k_major = Vec::with_capacity(hkv * rows * d);
        let mut v_major = Vec::with_capacity(hkv * rows * d);
        for head in 0..hkv {
            let base = head * ring * d;
            k_major.extend(s.clone_dtoh(&kv.k.slice(base..base + rows * d))?);
            v_major.extend(s.clone_dtoh(&kv.v.slice(base..base + rows * d))?);
        }
        let mut k = Vec::with_capacity(k_major.len());
        let mut v = Vec::with_capacity(v_major.len());
        for row in 0..rows {
            for head in 0..hkv {
                let base = (head * rows + row) * d;
                k.extend_from_slice(&k_major[base..base + d]);
                v.extend_from_slice(&v_major[base..base + d]);
            }
        }
        Ok((k, v))
    }

    pub(in crate::backend::gpu::engine) fn qwen_per_layer_input(
        &mut self,
        i: usize,
        step: crate::backend::Step<'_>,
        trace: &mut Option<Target<'_>>,
    ) -> Result<()> {
        let q = self.qwen.as_mut().context("Q38 runtime missing")?;
        let s = &self.device.stream;
        let w = &mut self.work;
        let rows = step.rows;
        let h = self.model_spec.hidden as usize;
        let width = self
            .model_spec
            .per_layer_input
            .context("PLE width missing")? as usize;
        let phase = if step.input == crate::backend::Input::Token {
            ExecutionPhase::Decode
        } else {
            ExecutionPhase::Prefill
        };
        let linear_rows = q.linear_rows(rows as u32, phase)? as usize;
        let next_norm = if let Some(next) = q.layers.get(i + 1) {
            next.input_norm
        } else {
            vector(
                self.weights
                    .norm
                    .as_ref()
                    .context("weighted final norm missing")?,
                s,
            )?
        };
        let layer = &mut q.layers[i];
        let ops = q.gemma.as_ref().context("Gemma 4 operations missing")?;
        let ple = ops
            .ple
            .as_ref()
            .context("per-layer input bindings missing")?;
        let null = 0u64;
        gemma_branch_add_launch(
            s,
            ops,
            GemmaBranchAddArgs {
                x: &mut w.x,
                b: &w.out,
                wb: layer.post_ffn_norm.context("post-FFN norm missing")?.ptr,
                scalar: null,
                wn: null,
                n: &mut w.n,
                rows,
                width: h,
                eps: self.model_spec.rms_eps,
            },
        )?;
        let ple_module =
            if self.model_spec.architecture == crate::model_spec::Architecture::EmbeddingGemma2 {
                "ple_block."
            } else {
                ""
            };
        let gate_role = format!("{ple_module}per_layer_input_gate.weight");
        if rows == 1 && ple.gate_decode_fused && trace.is_none() {
            let weight = layer.linear.bf16_weight(&gate_role)?;
            let gate_input = matrix(&ple.inputs, s, i * linear_rows * width, 1, width)?;
            let act = matrix(&w.act, s, 0, 1, width)?;
            q.common.gate.linear_gelu_mul(
                s,
                matrix(&w.x, s, 0, 1, h)?,
                weight,
                gate_input,
                &mut TensorMut(act),
                ple.gate_rows_per_block,
            )?;
        } else {
            layer.linear.run(
                &self.blas,
                &gate_role,
                phase,
                matrix(&w.x, s, 0, linear_rows, h)?,
                &mut TensorMut(matrix(&w.gu, s, 0, linear_rows, width)?),
            )?;
            if all_layers(trace) || i == self.trace_layer {
                trace_value(
                    trace,
                    s,
                    &debug_name(trace, i, "ple_gate"),
                    &w.gu,
                    rows,
                    width,
                )?;
            }
            q.common.gate.gelu_tanh_mul(
                s,
                heads(&w.gu, s, 0, rows, 1, width as u32)?,
                heads(
                    &ple.inputs,
                    s,
                    i * linear_rows * width,
                    rows,
                    1,
                    width as u32,
                )?,
                &mut TensorMut(heads(&w.act, s, 0, rows, 1, width as u32)?),
            )?;
        }
        if trace.is_some() && (all_layers(trace) || i == self.trace_layer) {
            q.common.gate.gelu(
                s,
                heads(&w.gu, s, 0, rows, 1, width as u32)?,
                &mut TensorMut(heads(&w.gu, s, 0, rows, 1, width as u32)?),
                crate::backend::gpu::ops::common::GeluMode::Tanh,
            )?;
            trace_value(
                trace,
                s,
                &debug_name(trace, i, "ple_act"),
                &w.gu,
                rows,
                width,
            )?;
            trace_value(
                trace,
                s,
                &debug_name(trace, i, "ple_identity"),
                &ple.inputs,
                linear_rows * self.model_spec.layers.len(),
                width,
            )?;
        }
        if all_layers(trace) || i == self.trace_layer {
            trace_value(
                trace,
                s,
                &debug_name(trace, i, "ple_product"),
                &w.act,
                rows,
                width,
            )?;
        }
        layer.linear.run(
            &self.blas,
            &format!("{ple_module}per_layer_projection.weight"),
            phase,
            matrix(&w.act, s, 0, linear_rows, width)?,
            &mut TensorMut(matrix(&w.out, s, 0, linear_rows, h)?),
        )?;
        gemma_branch_add_launch(
            s,
            ops,
            GemmaBranchAddArgs {
                x: &mut w.x,
                b: &w.out,
                wb: layer.post_ple_norm.context("post-PLE norm missing")?.ptr,
                scalar: layer.layer_scalar.context("layer scalar missing")?.ptr,
                wn: next_norm.ptr,
                n: &mut w.n,
                rows,
                width: h,
                eps: self.model_spec.rms_eps,
            },
        )?;
        if all_layers(trace) || i == self.trace_layer {
            trace_value(
                trace,
                s,
                &debug_name(trace, i, "per_layer_input"),
                &w.out,
                rows,
                h,
            )?;
            trace_value(trace, s, &debug_name(trace, i, "layer_out"), &w.x, rows, h)?;
        }
        Ok(())
    }

    pub(in crate::backend::gpu::engine) fn read_cached_logits(
        stream: &Arc<CudaStream>,
        words: &crate::backend::gpu::CudaView<'_, bf16>,
        arch: &crate::backend::setup::DeviceArchitecture,
        softcap: Option<(&CudaFunction, f32)>,
    ) -> Result<Vec<f32>> {
        let words = if let Some((kernel, cap)) = softcap {
            let mut staged = stream.clone_dtod(words)?;
            let count = words.len();
            unsafe {
                stream
                    .launch_builder(kernel)
                    .arg(&mut staged)
                    .arg(&(count as i64))
                    .arg(&cap)
                    .launch(flat(count))?;
            }
            stream.clone_dtoh(&staged)?
        } else {
            stream.clone_dtoh(words)?
        };
        Ok(if arch.fp16_stored_half() {
            words
                .into_iter()
                .map(|word| half::f16::from_bits(word.to_bits()).to_f32())
                .collect()
        } else {
            words.into_iter().map(bf16::to_f32).collect()
        })
    }

    pub(in crate::backend::gpu::engine) fn read_decode_logits_f32(&self) -> Result<Vec<f32>> {
        let softcap = if let Some(ops) = self.qwen.as_ref().and_then(|q| q.gemma.as_ref()) {
            Some((
                &ops.softcap,
                self.model_spec.logit_softcap.context("softcap missing")?,
            ))
        } else {
            None
        };
        Self::read_cached_logits(
            &self.device.stream,
            &self.work.logits.slice(..self.model_spec.vocab as usize),
            &self.device.info.arch,
            softcap,
        )
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn gemma_raw_and_softcapped_work_logits(&self) -> Result<(Vec<bf16>, Vec<bf16>)> {
        let s = &self.device.stream;
        let vocab = self.model_spec.vocab as usize;
        let raw = s.clone_dtoh(&self.work.logits.slice(..vocab))?;
        let ops = self
            .qwen
            .as_ref()
            .and_then(|q| q.gemma.as_ref())
            .context("Gemma 4 operations missing")?;
        let cap = self.model_spec.logit_softcap.context("softcap missing")?;
        let mut staged = s.clone_htod(&raw)?;
        unsafe {
            s.launch_builder(&ops.softcap)
                .arg(&mut staged)
                .arg(&(vocab as i64))
                .arg(&cap)
                .launch(flat(vocab))?;
        }
        Ok((raw, s.clone_dtoh(&staged)?))
    }
}

#[cfg(feature = "cuda")]
impl Engine {
    /// Binds the joint schema head plan for one scored-record fixture.
    pub fn joint_plan(
        &self,
        fixture: &crate::backend::gpu::engine::models::clef_flash::joint_schema::JointFixture,
    ) -> Result<crate::backend::gpu::engine::models::clef_flash::joint_schema::JointPlan> {
        ensure!(
            self.qwen.as_ref().is_some_and(|q| q.joint.is_some()),
            "joint head weights not loaded"
        );
        let gather_rows: usize = fixture
            .questions
            .iter()
            .flat_map(|q| q.option_spans.iter())
            .map(|s| (s[1] - s[0]) as usize)
            .sum();
        crate::backend::gpu::engine::models::clef_flash::joint_schema::JointPlan::bind(
            &self.device.stream,
            fixture.ids.len(),
            fixture.questions.len(),
            fixture.total_options(),
            gather_rows,
        )
    }

    /// One complete prefill of the fixture ids, capturing the post-backbone
    /// hidden rows (the hidden_norm input) into the plan.
    pub fn joint_capture(
        &mut self,
        plan: &mut crate::backend::gpu::engine::models::clef_flash::joint_schema::JointPlan,
        fixture: &crate::backend::gpu::engine::models::clef_flash::joint_schema::JointFixture,
    ) -> Result<()> {
        let hidden = self.model_spec.hidden as usize;
        let ids = &fixture.ids;
        ensure!(
            plan.hidden_src.len() == ids.len() * hidden,
            "joint capture extent: plan={} ids={} hidden={hidden}",
            plan.hidden_src.len(),
            ids.len()
        );
        let mut offset = 0usize;
        let dst = &mut plan.hidden_src;
        self.prefill_chunks(ids, None, ids.len(), |engine, chunk| {
            let rows = chunk.len();
            let stream = &engine.device.stream;
            // The Head stage returns early on non-final chunks, so only the
            // final chunk's rows carry the backbone final norm in work.n.
            // Norm every chunk's work.x rows with the final norm directly.
            let runtime = engine.qwen.as_ref().context("qwen runtime missing")?;
            let norm = engine
                .weights
                .norm
                .as_ref()
                .context("weighted final norm missing")?;
            let domain = RowDomain {
                meta: engine.state.seq_ref(stream)?,
                row_base: 0,
                row_capacity: rows as u32,
            };
            let x = heads(&engine.work.x, stream, 0, rows, 1, hidden as u32)?;
            let weight = vector(norm, stream)?;
            let (ptr, _dst_ptr) = dst.device_ptr(stream);
            let y = unsafe {
                crate::backend::gpu::contracts::Tensor::new(
                    ptr + (offset * 2) as u64,
                    [rows as u32, 1, hidden as u32],
                    [hidden as u64, hidden as u64, 1],
                    (rows * hidden * 2) as u64,
                )?
            };
            runtime.common.norm.rms_with(
                stream,
                domain,
                x,
                weight,
                &mut crate::backend::gpu::contracts::TensorMut(y),
                crate::backend::gpu::ops::common::RmsOptions {
                    mode: norm_mode(&engine.model_spec),
                    eps: engine.model_spec.rms_eps,
                },
            )?;
            offset += rows * hidden;
            Ok(())
        })?;
        Ok(())
    }

    /// The captured post-backbone hidden rows (multi-chunk test reads them).
    #[cfg(test)]
    pub fn joint_hidden_rows(
        &self,
        plan: &crate::backend::gpu::engine::models::clef_flash::joint_schema::JointPlan,
    ) -> Result<Vec<bf16>> {
        Ok(self.device.stream.clone_dtoh(&plan.hidden_src)?)
    }

    /// Forces the prefill chunk size (test hook for multi-chunk capture).
    #[cfg(test)]
    pub fn force_prefill_chunk(&mut self, chunk: usize) -> Result<()> {
        ensure!(
            chunk > 0 && chunk <= self.workspace_rows,
            "forced prefill chunk {chunk} outside the bound workspace rows"
        );
        self.chunk = chunk;
        Ok(())
    }

    /// The staged joint head forward from the captured hidden rows.
    pub fn joint_forward(
        &self,
        plan: &mut crate::backend::gpu::engine::models::clef_flash::joint_schema::JointPlan,
        fixture: &crate::backend::gpu::engine::models::clef_flash::joint_schema::JointFixture,
    ) -> Result<crate::backend::gpu::engine::models::clef_flash::joint_schema::JointStages> {
        let q = self.qwen.as_ref().context("qwen runtime missing")?;
        let weights = q.joint.as_ref().context("joint head weights not loaded")?;
        let ops = crate::backend::gpu::engine::models::clef_flash::joint_schema::JointOps::new(
            &self.device.ctx,
        )?;
        let run = crate::backend::gpu::engine::models::clef_flash::joint_schema::JointRun::new(
            &self.device.stream,
            &self.blas,
            &q.common,
            &ops,
            weights,
        );
        run.forward(
            plan,
            fixture,
            &self.weights.head,
            self.model_spec.vocab as usize,
        )
    }

    /// The hidden_norm stage on caller rows (forced common-input cell).
    pub fn joint_hidden_norm(
        &self,
        plan: &mut crate::backend::gpu::engine::models::clef_flash::joint_schema::JointPlan,
        rows: &[bf16],
    ) -> Result<Vec<f32>> {
        let q = self.qwen.as_ref().context("qwen runtime missing")?;
        let weights = q.joint.as_ref().context("joint head weights not loaded")?;
        let ops = crate::backend::gpu::engine::models::clef_flash::joint_schema::JointOps::new(
            &self.device.ctx,
        )?;
        let run = crate::backend::gpu::engine::models::clef_flash::joint_schema::JointRun::new(
            &self.device.stream,
            &self.blas,
            &q.common,
            &ops,
            weights,
        );
        run.hidden_norm(plan, rows)
    }

    /// The routing pair on caller rows (forced common-input cell).
    pub fn joint_forced_routing(
        &self,
        plan: &mut crate::backend::gpu::engine::models::clef_flash::joint_schema::JointPlan,
        queries: &[bf16],
        memory: &[bf16],
    ) -> Result<[Vec<f32>; 2]> {
        let q = self.qwen.as_ref().context("qwen runtime missing")?;
        let weights = q.joint.as_ref().context("joint head weights not loaded")?;
        let ops = crate::backend::gpu::engine::models::clef_flash::joint_schema::JointOps::new(
            &self.device.ctx,
        )?;
        let run = crate::backend::gpu::engine::models::clef_flash::joint_schema::JointRun::new(
            &self.device.stream,
            &self.blas,
            &q.common,
            &ops,
            weights,
        );
        run.forced_routing(plan, queries, memory)
    }

    /// One decoder layer on caller rows (forced common-input cell).
    pub fn joint_forced_decoder(
        &self,
        plan: &mut crate::backend::gpu::engine::models::clef_flash::joint_schema::JointPlan,
        layer: usize,
        fields: &[bf16],
        memory: &[bf16],
    ) -> Result<Vec<f32>> {
        let q = self.qwen.as_ref().context("qwen runtime missing")?;
        let weights = q.joint.as_ref().context("joint head weights not loaded")?;
        let ops = crate::backend::gpu::engine::models::clef_flash::joint_schema::JointOps::new(
            &self.device.ctx,
        )?;
        let run = crate::backend::gpu::engine::models::clef_flash::joint_schema::JointRun::new(
            &self.device.stream,
            &self.blas,
            &q.common,
            &ops,
            weights,
        );
        run.forced_decoder(plan, layer, fields, memory)
    }

    /// The scoring epilogue on caller rows (forced common-input cell).
    pub fn joint_forced_logits(
        &self,
        plan: &mut crate::backend::gpu::engine::models::clef_flash::joint_schema::JointPlan,
        fixture: &crate::backend::gpu::engine::models::clef_flash::joint_schema::JointFixture,
        rows: crate::backend::gpu::engine::models::clef_flash::joint_schema::ForcedLogits<'_>,
    ) -> Result<Vec<Vec<f32>>> {
        let q = self.qwen.as_ref().context("qwen runtime missing")?;
        let weights = q.joint.as_ref().context("joint head weights not loaded")?;
        let ops = crate::backend::gpu::engine::models::clef_flash::joint_schema::JointOps::new(
            &self.device.ctx,
        )?;
        let run = crate::backend::gpu::engine::models::clef_flash::joint_schema::JointRun::new(
            &self.device.stream,
            &self.blas,
            &q.common,
            &ops,
            weights,
        );
        run.forced_logits(plan, fixture, rows)
    }

    /// The joint weights for test plants.
    #[cfg(test)]
    pub fn joint_plant_handles(
        &mut self,
    ) -> Result<&mut crate::backend::gpu::engine::models::clef_flash::joint_schema::JointWeights>
    {
        let q = self.qwen.as_mut().context("qwen runtime missing")?;
        q.joint.as_mut().context("joint head weights not loaded")
    }

    /// The backbone final norm rows (test plants).
    #[cfg(test)]
    pub fn joint_backbone_norm_rows(&self) -> Result<Vec<bf16>> {
        let norm = self
            .weights
            .norm
            .as_ref()
            .context("backbone final norm missing")?;
        Ok(self.device.stream.clone_dtoh(norm)?)
    }

    /// Uploads BF16 rows as one owned device tensor (test plants).
    #[cfg(test)]
    pub fn joint_upload_bf16(&self, host: &[bf16]) -> Result<std::sync::Arc<CudaSlice<bf16>>> {
        let stream = &self.device.stream;
        let mut dev = stream.alloc_zeros::<bf16>(host.len())?;
        stream.memcpy_htod(host, &mut dev)?;
        Ok(std::sync::Arc::new(dev))
    }
}

/// Rewrites rows holding FP16 bits as the BF16 values those FP16 bits encode.
#[cfg(feature = "cuda")]
pub(in crate::backend::gpu::engine) fn stored_half_rows_as_bf16(rows: &mut [bf16]) {
    for value in rows.iter_mut() {
        *value = bf16::from_f32(half::f16::from_bits(value.to_bits()).to_f32());
    }
}

#[cfg(test)]
mod tests;
