//! Clover and DiffusionGemma canvas execution.
use super::super::*;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::view;
use crate::backend::gpu::ops::common::CommonOpsRef;
use crate::backend::gpu::ops::moe::PrefillOps;
use crate::backend::gpu::ops::moe::RouteOps;
use crate::backend::gpu::weights::DiffusionWeights;
use crate::backend::gpu::{CudaEvent, CudaStream};
use anyhow::{Context, Result};
use half::bf16;
use std::collections::VecDeque;
use std::sync::Arc;

mod block;
mod forward;
mod load;
mod tiered;

#[cfg(test)]
pub(crate) use self::tiered::{TieredCall, canvas_window, commit_window, contribute_tiered};
#[cfg(test)]
use self::tiered::{layer_needs_route_ids, staged_expert_ids};

/// Tier-table marks: values below HOST_MARK are GPU slot indices.
pub(crate) const HOST_MARK: u32 = 1 << 30;
/// Values at or above DISK_MARK index the disk-source records.
pub(crate) const DISK_MARK: u32 = 1 << 31;

/// Host-tier staging slots: experts of one staged wave live here between
/// the H2D copies and the wave's grouped GEMMs (16 x 11.9 MB = 190 MB).
pub(crate) const STAGING_SLOTS: usize = 16;
/// Device copies of the route ids and weights of layer calls, each with its layer.
#[cfg(test)]
type RouteTaps = Vec<(usize, CudaSlice<i32>, CudaSlice<f32>)>;
/// Canvas-step state machine: the prompt pass, then canvases of `canvas`
/// committed tokens each.
pub(crate) struct Runtime {
    program: Program,
    prefix: usize,
    pending: VecDeque<u32>,
    canvas: usize,
    limit: Option<usize>,
    produced: usize,
    terminal: bool,
    /// Device bytes the plan counts at the end of the load: those sensed before it and those it assigned after.
    #[cfg(all(test, feature = "cuda"))]
    plan_device_bytes: u64,
    /// Device bytes free right after the plan's last allocation.
    #[cfg(all(test, feature = "cuda"))]
    free_after_plan: u64,
    /// Sizes of the device allocations the plan makes after its sensing, in their order.
    #[cfg(all(test, feature = "cuda"))]
    plan_allocation_bytes: Vec<u64>,
    /// Host bytes the plan's step registers or pins for the device.
    #[cfg(all(test, feature = "cuda"))]
    pinned_host_bytes: u64,
    /// The memory pool's counters at the sensing and right after the plan's last allocation.
    #[cfg(all(test, feature = "cuda"))]
    pool_at_sensing: self::load::PoolBytes,
    #[cfg(all(test, feature = "cuda"))]
    pool_after_plan: self::load::PoolBytes,
}

struct WaveEvents {
    ready: CudaEvent,
    consumed: CudaEvent,
}

pub(crate) struct ExpertPrefetch {
    upload: Arc<CudaStream>,
    banks: [WaveEvents; 2],
    // None marks an incomplete exchange. Reset cannot restore overwritten weights.
    #[cfg(feature = "cuda")]
    next_layer: Option<usize>,
    #[cfg(feature = "cuda")]
    history: Vec<(u32, u32)>,
    #[cfg(feature = "cuda")]
    pass_mask: u32,
    #[cfg(feature = "cuda")]
    minimum: usize,
}

#[cfg(feature = "cuda")]
impl ExpertPrefetch {
    fn new(device: &Device) -> Result<Self> {
        let flags = Some(crate::backend::gpu::EVENT_DISABLE_TIMING);
        let bank = || -> Result<WaveEvents> {
            Ok(WaveEvents {
                ready: device.ctx.new_event(flags)?,
                consumed: device.stream.record_event(flags)?,
            })
        };
        Ok(Self {
            upload: device.upload.clone(),
            banks: [bank()?, bank()?],
            next_layer: Some(0),
            history: Vec::new(),
            pass_mask: 0,
            minimum: 1,
        })
    }
}

pub(crate) enum ExpertHost {
    Pageable(Vec<Vec<bf16>>),
    #[cfg(feature = "cuda")]
    Pinned {
        arena: crate::backend::gpu::PinnedHostSlice<bf16>,
        compute: Arc<CudaStream>,
        prefetch: Option<ExpertPrefetch>,
    },
}

#[cfg(feature = "cuda")]
impl Drop for ExpertHost {
    fn drop(&mut self) {
        if let Self::Pinned {
            compute, prefetch, ..
        } = self
        {
            if let Some(copy) = prefetch {
                drop(cudarc::driver::SyncOnDrop::sync_stream(&copy.upload));
            }
            drop(cudarc::driver::SyncOnDrop::sync_stream(compute));
        }
    }
}

enum Program {
    Gemma(Box<GemmaState>),
    Clover(Box<CloverState>),
}

struct CloverState {
    forward: crate::backend::gpu::engine::models::diffusion::block::BlockForward,
    sampler: crate::backend::gpu::ops::sample::BlockSampler,
    logits: CudaSlice<f32>,
    upcast: crate::backend::gpu::CudaFunction,
    #[cfg(test)]
    capture: Option<CloverCapture>,
    #[cfg(test)]
    policy: Option<VecDeque<CloverPolicyStep>>,
}

#[cfg(test)]
struct CloverPolicyStep {
    picks: Vec<i32>,
    confidence: Vec<f32>,
    block: Vec<i32>,
    pending: Vec<u8>,
}

#[cfg(test)]
struct CloverCapture {
    root: std::path::PathBuf,
    request: usize,
    calls: Vec<serde_json::Value>,
    committed: Vec<std::collections::BTreeMap<String, Vec<u32>>>,
    control: bool,
    control_attempted: bool,
    defects: Vec<String>,
}

#[cfg(test)]
impl CloverCapture {
    fn directory(&self) -> std::path::PathBuf {
        self.root.join(format!("request{}", self.request - 1))
    }

    fn save<'a>(
        &self,
        name: &str,
        tensors: impl IntoIterator<Item = (&'a str, Vec<usize>, Vec<u8>, safetensors::Dtype)>,
    ) -> Result<()> {
        use safetensors::tensor::TensorView;
        let values: Vec<_> = tensors.into_iter().collect();
        let views = values
            .iter()
            .map(|(key, shape, bytes, dtype)| {
                Ok((*key, TensorView::new(*dtype, shape.clone(), bytes)?))
            })
            .collect::<Result<Vec<_>>>()?;
        safetensors::serialize_to_file(views, None, &self.directory().join(name))?;
        Ok(())
    }

    fn metadata(&self) -> Result<()> {
        std::fs::write(
            self.directory().join("capture.json"),
            serde_json::to_vec_pretty(
                &serde_json::json!({"keys":813,"calls":self.calls,"preview_commit_control":self.control,"defects":self.defects}),
            )?,
        )?;
        Ok(())
    }
}

pub(crate) struct GemmaState {
    // Both streams drain before staging and compute storage drop.
    expert_host: ExpertHost,
    weights: DiffusionWeights,
    rope_tables: [CudaSlice<bf16>; 2],
    flash_sliding_canvas: Flash,
    flash_sliding_commit: Flash,
    flash_full: Flash,
    route: RouteOps,
    moe: PrefillOps,
    rope_sliding: crate::backend::gpu::CudaFunction,
    rope_shared: crate::backend::gpu::CudaFunction,
    softcap_f32: crate::backend::gpu::CudaFunction,
    residual_scale: crate::backend::gpu::CudaFunction,
    #[cfg(test)]
    softmax: crate::backend::gpu::CudaFunction,
    accept_scatter: crate::backend::gpu::CudaFunction,
    scaled_embed: crate::backend::gpu::CudaFunction,
    #[cfg(test)]
    temperature: crate::backend::gpu::CudaFunction,
    #[cfg(test)]
    entropy: crate::backend::gpu::CudaFunction,
    accept: crate::backend::gpu::CudaFunction,
    philox: crate::backend::gpu::CudaFunction,
    stop: crate::backend::gpu::CudaFunction,
    #[cfg(test)]
    argmax: crate::backend::gpu::CudaFunction,
    fused_head_stats: crate::backend::gpu::CudaFunction,
    fused_head_soft_sample: crate::backend::gpu::CudaFunction,
    common: CommonOpsRef,
    unit: CudaSlice<bf16>,
    ones: CudaSlice<u8>,
    meta: CudaSlice<i32>,
    // 256-row canvas workspace.
    x: CudaSlice<bf16>,
    x2: CudaSlice<bf16>,
    n: CudaSlice<bf16>,
    qkv: CudaSlice<bf16>,
    attn: CudaSlice<bf16>,
    o: CudaSlice<bf16>,
    norm_sum: CudaSlice<bf16>,
    dense_gu: CudaSlice<bf16>,
    dense_act: CudaSlice<bf16>,
    dense_out: CudaSlice<bf16>,
    x_dense: CudaSlice<bf16>,
    x_experts: CudaSlice<bf16>,
    dense_normed: CudaSlice<bf16>,
    routed_normed: CudaSlice<bf16>,
    summed: CudaSlice<bf16>,
    prescale_out: CudaSlice<bf16>,
    route_logits: CudaSlice<bf16>,
    route_ids: CudaSlice<i32>,
    route_weights: CudaSlice<f32>,
    routed: CudaSlice<bf16>,
    cohort_scratch: CudaSlice<u8>,
    /// Disk-tier source mapping, owned for the Runtime's lifetime. Declared
    /// before every field that holds pointers into its mappings.
    mapped: Option<crate::format::checkpoint::MappedCheckpoint>,
    expert_gpu_slots: CudaSlice<bf16>,
    expert_disk: Vec<(*const u8, usize, *const u8, usize)>,
    expert_tier: Vec<u32>,
    slot_generation: CudaSlice<u64>,
    route_active: CudaSlice<u32>,
    route_gen: CudaSlice<u64>,
    staging_gu: CudaSlice<bf16>,
    staging_dn: CudaSlice<bf16>,
    wave_slots_gu: CudaSlice<u64>,
    wave_slots_dn: CudaSlice<u64>,
    wave_valid: CudaSlice<u32>,
    wave_active: CudaSlice<u32>,
    shared_dummy_gate: CudaSlice<bf16>,
    shared_dummy_down: CudaSlice<bf16>,
    contributions: CudaSlice<bf16>,
    route_done: CudaSlice<u32>,
    head_bf16: CudaSlice<bf16>,
    head_bf16_valid: bool,
    row_max: CudaSlice<f32>,
    row_z: CudaSlice<f32>,
    #[cfg(test)]
    pub(crate) logits: CudaSlice<f32>,
    #[cfg(test)]
    processed: CudaSlice<f32>,
    #[cfg(test)]
    probs: CudaSlice<f32>,
    categorical_counter: CudaSlice<u64>,
    pub(crate) soft: CudaSlice<bf16>,
    sc_pre: CudaSlice<bf16>,
    sc_emb: CudaSlice<bf16>,
    sc_act: CudaSlice<bf16>,
    sc_down: CudaSlice<bf16>,
    sc_summed: CudaSlice<bf16>,
    sc_post: CudaSlice<bf16>,
    embed_x: CudaSlice<bf16>,
    pub(crate) entropies: CudaSlice<f32>,
    pub(crate) accept_mask: CudaSlice<u8>,
    pub(crate) argmax_cur: CudaSlice<i32>,
    argmax_prev: CudaSlice<i32>,
    picks: CudaSlice<i32>,
    renoise: CudaSlice<i32>,
    canvas_ids: CudaSlice<u32>,
    commit_ids: CudaSlice<u32>,
    stop_flag: CudaSlice<u8>,
    stage_k: CudaSlice<bf16>,
    stage_v: CudaSlice<bf16>,
    zero: CudaSlice<bf16>,
    position: CudaSlice<i32>,
    decoder_scalars_host: Vec<f32>,
    encoder_scalars_host: Vec<f32>,
    denoise_steps: u32,
    t_min: f32,
    t_max: f32,
    entropy_bound: f32,
    confidence: f32,
    pad: u32,
    /// When false the emitted canvas pads after the first EOS; when true
    /// (generation requested ignore_eos) post-EOS tokens are kept.
    ignore_eos: bool,
    /// Tokens requested by generation_request; prefill validates the full
    /// multi-canvas extent against capacity.
    requested: usize,
    #[cfg(test)]
    pub(crate) tap_capture: Option<Vec<CudaSlice<bf16>>>,
    /// Route taps of the layer calls made while a test holds this as `Some`; the trajectory gate
    /// sets it for one canvas pass.
    #[cfg(test)]
    pub(crate) route_taps: Option<RouteTaps>,
    seed: u64,
    draws: u64,
}

fn matrix(
    b: &CudaSlice<bf16>,
    s: &Arc<CudaStream>,
    offset: usize,
    rows: usize,
    width: usize,
) -> Result<Tensor<bf16, 2>> {
    view(b, s, offset, [rows as u32, width as u32], [width as u64, 1])
}

impl Runtime {
    fn gemma(&self) -> Result<&GemmaState> {
        match &self.program {
            Program::Gemma(state) => Ok(state),
            Program::Clover(_) => {
                anyhow::bail!("DiffusionGemma operation requires its canvas payload")
            }
        }
    }

    fn gemma_mut(&mut self) -> Result<&mut GemmaState> {
        match &mut self.program {
            Program::Gemma(state) => Ok(state),
            Program::Clover(_) => {
                anyhow::bail!("DiffusionGemma operation requires its canvas payload")
            }
        }
    }

    pub(in crate::backend::gpu::engine) fn reset(&mut self, device: &Device) -> Result<()> {
        device.stream.synchronize()?;
        self.prefix = 0;
        self.pending.clear();
        self.limit = None;
        self.produced = 0;
        self.terminal = false;
        match &mut self.program {
            Program::Gemma(state) => {
                let _ = &state.mapped;
                #[cfg(feature = "cuda")]
                state.expert_host.reset_placement()?;
                state.draws = 0;
                state.head_bf16_valid = false;
            }
            Program::Clover(state) => {
                state.forward.reset(device)?;
                state.sampler.reset()?;
                #[cfg(test)]
                {
                    state.policy = None;
                }
            }
        }
        Ok(())
    }
}

impl GemmaState {
    fn workspace_bytes(&self) -> Result<u64> {
        let buffers = [
            2u64 * [
                self.unit.len() as u64,
                self.x.len() as u64,
                self.x2.len() as u64,
                self.n.len() as u64,
                self.qkv.len() as u64,
                self.attn.len() as u64,
                self.o.len() as u64,
                self.norm_sum.len() as u64,
                self.dense_gu.len() as u64,
                self.dense_act.len() as u64,
                self.dense_out.len() as u64,
                self.x_dense.len() as u64,
                self.x_experts.len() as u64,
                self.dense_normed.len() as u64,
                self.routed_normed.len() as u64,
                self.summed.len() as u64,
                self.prescale_out.len() as u64,
                self.route_logits.len() as u64,
                self.routed.len() as u64,
                self.shared_dummy_gate.len() as u64,
                self.shared_dummy_down.len() as u64,
                self.contributions.len() as u64,
                self.head_bf16.len() as u64,
                self.soft.len() as u64,
                self.sc_pre.len() as u64,
                self.sc_emb.len() as u64,
                self.sc_act.len() as u64,
                self.sc_down.len() as u64,
                self.sc_summed.len() as u64,
                self.sc_post.len() as u64,
                self.embed_x.len() as u64,
                self.stage_k.len() as u64,
                self.stage_v.len() as u64,
                self.zero.len() as u64,
            ]
            .into_iter()
            .sum::<u64>(),
            4u64 * [
                self.route_weights.len() as u64,
                self.row_max.len() as u64,
                self.row_z.len() as u64,
                self.entropies.len() as u64,
            ]
            .into_iter()
            .sum::<u64>(),
            4u64 * [
                self.meta.len() as u64,
                self.route_ids.len() as u64,
                self.argmax_cur.len() as u64,
                self.argmax_prev.len() as u64,
                self.picks.len() as u64,
                self.renoise.len() as u64,
                self.position.len() as u64,
            ]
            .into_iter()
            .sum::<u64>(),
            4u64 * [
                self.route_active.len() as u64,
                self.wave_valid.len() as u64,
                self.wave_active.len() as u64,
                self.route_done.len() as u64,
                self.canvas_ids.len() as u64,
                self.commit_ids.len() as u64,
            ]
            .into_iter()
            .sum::<u64>(),
            8u64 * [
                self.slot_generation.len() as u64,
                self.route_gen.len() as u64,
                self.wave_slots_gu.len() as u64,
                self.wave_slots_dn.len() as u64,
            ]
            .into_iter()
            .sum::<u64>(),
            [
                self.ones.len() as u64,
                self.cohort_scratch.len() as u64,
                self.accept_mask.len() as u64,
                self.stop_flag.len() as u64,
            ]
            .into_iter()
            .sum::<u64>(),
        ]
        .into_iter()
        .try_fold(0u64, |sum, bytes| {
            sum.checked_add(bytes)
                .context("canvas buffer bytes overflow")
        })?;
        #[cfg(test)]
        let buffers = {
            let floats = self.logits.len() + self.processed.len() + self.probs.len();
            buffers
                .checked_add(4 * floats as u64)
                .context("canvas reference buffer bytes overflow")?
        };
        [
            self.route.workspace_bytes() as u64,
            self.rope_tables.iter().map(|v| v.len() as u64 * 2).sum(),
            self.flash_sliding_canvas.allocated_bytes() as u64,
            self.flash_sliding_commit.allocated_bytes() as u64,
            self.flash_full.allocated_bytes() as u64,
            ((crate::backend::gpu::ops::moe::prefill::GEMM1_PTR_WORDS
                + crate::backend::gpu::ops::moe::prefill::GEMM2_PTR_WORDS)
                * 8) as u64,
        ]
        .into_iter()
        .try_fold(buffers, |sum, bytes| {
            sum.checked_add(bytes)
                .context("canvas operation workspace bytes overflow")
        })
    }
}

#[cfg(test)]
mod tests;
