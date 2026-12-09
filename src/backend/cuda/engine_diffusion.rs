//! Clover and DiffusionGemma canvas execution.
use super::*;
use crate::backend::cuda::{
    contracts::{Tensor, view},
    moe::{PrefillOps, RouteOps},
    ops::CommonOpsRef,
    weights::DiffusionWeights,
};
use crate::backend::gpu::CudaStream;
use anyhow::{Context, Result};
use cudarc::cublas::CudaBlas;
use half::bf16;
use std::collections::VecDeque;
use std::sync::Arc;

#[path = "engine_diffusion_forward.rs"]
mod forward;
#[path = "engine_diffusion_load.rs"]
mod load;
#[path = "engine_diffusion_tiered.rs"]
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
}

enum Program {
    Gemma(Box<GemmaState>),
    Clover(Box<CloverState>),
}

struct CloverState {
    forward: crate::backend::cuda::block::BlockForward,
    sampler: crate::backend::cuda::sample::BlockSampler,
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
    weights: DiffusionWeights,
    rope_tables: [CudaSlice<bf16>; 2],
    flash_sliding_canvas: Flash,
    flash_sliding_commit: Flash,
    flash_full: Flash,
    gemm: CudaBlas,
    route: RouteOps,
    moe: PrefillOps,
    rope_sliding: cudarc::driver::CudaFunction,
    rope_shared: cudarc::driver::CudaFunction,
    softcap_f32: cudarc::driver::CudaFunction,
    residual_scale: cudarc::driver::CudaFunction,
    softmax: cudarc::driver::CudaFunction,
    accept_scatter: cudarc::driver::CudaFunction,
    scaled_embed: cudarc::driver::CudaFunction,
    temperature: cudarc::driver::CudaFunction,
    entropy: cudarc::driver::CudaFunction,
    accept: cudarc::driver::CudaFunction,
    philox: cudarc::driver::CudaFunction,
    categorical: cudarc::driver::CudaFunction,
    stop: cudarc::driver::CudaFunction,
    argmax: cudarc::driver::CudaFunction,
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
    mapped: Option<crate::checkpoint::MappedCheckpoint>,
    expert_gpu_slots: CudaSlice<bf16>,
    expert_host: Vec<Vec<bf16>>,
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
    pub(crate) logits: CudaSlice<f32>,
    processed: CudaSlice<f32>,
    probs: CudaSlice<f32>,
    categorical_counter: CudaSlice<u64>,
    categorical_history: CudaSlice<i32>,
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
    #[cfg(test)]
    pub(crate) route_taps: Vec<(usize, CudaSlice<i32>, CudaSlice<f32>)>,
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

    pub(super) fn reset(&mut self, device: &Device) -> Result<()> {
        device.stream.synchronize()?;
        self.prefix = 0;
        self.pending.clear();
        self.limit = None;
        self.produced = 0;
        self.terminal = false;
        match &mut self.program {
            Program::Gemma(state) => {
                let _ = &state.mapped;
                state.draws = 0;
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
                self.logits.len() as u64,
                self.processed.len() as u64,
                self.probs.len() as u64,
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
        [
            self.route.workspace_bytes() as u64,
            self.rope_tables.iter().map(|v| v.len() as u64 * 2).sum(),
            self.flash_sliding_canvas.allocated_bytes() as u64,
            self.flash_sliding_commit.allocated_bytes() as u64,
            self.flash_full.allocated_bytes() as u64,
            ((super::super::moe::prefill::GEMM1_PTR_WORDS
                + super::super::moe::prefill::GEMM2_PTR_WORDS)
                * 8) as u64,
        ]
        .into_iter()
        .try_fold(buffers, |sum, bytes| {
            sum.checked_add(bytes)
                .context("canvas operation workspace bytes overflow")
        })
    }
}

#[cfg(all(test, feature = "cuda"))]
#[test]
#[ignore = "GPU window and published Clover checkpoint"]
fn clover_canvas_logits_readback_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;

    fn state(runtime: &Runtime) -> &CloverState {
        match &runtime.program {
            Program::Clover(state) => state,
            Program::Gemma(_) => panic!("expected Clover"),
        }
    }
    fn state_mut(runtime: &mut Runtime) -> &mut CloverState {
        match &mut runtime.program {
            Program::Clover(state) => state,
            Program::Gemma(_) => panic!("expected Clover"),
        }
    }
    let directory =
        std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let settings = Settings {
        tree_builder: crate::backend::TreeBuilder::Waves,
        spec_budget: crate::backend::SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        prefix_cache: false,
        kv_format: crate::kv::KvFormat::Bf16,
        device_budget_gib: Some(14),
        runtime_dir: Some(std::path::PathBuf::from(
            std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
        )),
    };
    let mut engine = Engine::load(&directory, 0, 97, None, settings)?;
    ensure!(engine.check_logits().is_err(), "reset logits accepted");
    engine.generation_request(64, false, false)?;
    engine.diffusion_encoder_chunk(&[17; 32])?;
    ensure!(engine.check_logits().is_err(), "state-only logits accepted");
    let s = engine.device.stream.clone();
    let width = engine.model_spec.vocab as usize;
    s.memcpy_htod(
        &vec![bf16::from_f32(f32::NAN); width],
        &mut engine.work.logits,
    )?;
    state_mut(engine.diffusion.as_mut().unwrap())
        .sampler
        .begin_block()?;
    engine.canvas_forward()?;
    engine.check_logits()?;
    let raw = &mut state_mut(engine.diffusion.as_mut().unwrap()).forward.logits;
    s.memcpy_htod(&[bf16::from_f32(-42.0)], &mut raw.slice_mut(17..18))?;
    s.memcpy_htod(
        &[bf16::from_f32(42.0)],
        &mut raw.slice_mut(31 * width + 17..31 * width + 18),
    )?;
    let expected = s.clone_dtoh(
        &state(engine.diffusion.as_ref().unwrap())
            .forward
            .logits
            .slice(31 * width..32 * width),
    )?;
    let actual = engine.decode_logits()?;
    ensure!(
        actual.len() == width
            && actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_f32().to_bits()),
        "canvas readback differs from raw final preview row"
    );
    let mut sample = engine.sample_buffer(1)?;
    engine.copy_logits(&mut sample, 0)?;
    ensure!(s.clone_dtoh(&sample.0)? == expected, "canvas copy differs");
    let runtime = state_mut(engine.diffusion.as_mut().unwrap());
    runtime.sampler.apply_history(&mut runtime.logits)?;
    let mask = 31 * width + 151669;
    ensure!(
        s.clone_dtoh(&runtime.logits.slice(mask..mask + 1))?[0] == f32::NEG_INFINITY,
        "mask infinity control absent"
    );
    engine.check_logits()?;
    engine.diffusion_encoder_chunk(&[17; 32])?;
    engine.check_logits()?;
    let runtime = engine.diffusion.as_mut().unwrap();
    runtime.pending.extend([17, 19]);
    runtime.terminal = true;
    ensure!(engine.decode(false, None)? == 17, "first queued token");
    ensure!(engine.decode(false, None)? == 19, "last queued token");
    engine.check_logits()?;
    s.memcpy_htod(
        &[bf16::from_f32(f32::NAN)],
        &mut state_mut(engine.diffusion.as_mut().unwrap())
            .forward
            .logits
            .slice_mut(31 * width + 17..31 * width + 18),
    )?;
    ensure!(engine.check_logits().is_err(), "raw NaN control accepted");
    engine.reset()?;
    ensure!(
        engine.decode_logits().is_err() && engine.copy_logits(&mut sample, 0).is_err(),
        "reset preserved stale canvas logits"
    );
    println!(
        "CLOVER_SERVING_LOGITS PASS raw_row_bits_exact=true copy_bits_exact=true stale_work_ignored=true masked_fp32_ignored=true state_only_and_queue_preserved=true raw_nan_rejected=true reset_invalid=true"
    );
    Ok(())
}

#[cfg(test)]
#[test]
fn diffusion_resident_cohort_skips_route_ids() -> Result<()> {
    ensure!(!layer_needs_route_ids(&[0, 3, 7]));
    ensure!(layer_needs_route_ids(&[0, HOST_MARK]));
    ensure!(layer_needs_route_ids(&[DISK_MARK]));
    let tiers = [0u32, HOST_MARK, DISK_MARK | 1, HOST_MARK | 4];
    let selected = staged_expert_ids(&tiers, &[2, 1, 9])?;
    ensure!(selected == [1_usize, 2]);
    let host_only = staged_expert_ids(&tiers, &[3])?;
    ensure!(host_only == [3_usize]);
    let resident_only = staged_expert_ids(&tiers, &[0])?;
    ensure!(resident_only.is_empty());
    let err = staged_expert_ids(&tiers, &[-1])
        .err()
        .context("negative id accepted")?;
    ensure!(format!("{err:#}").contains("tiered route id negative"));
    Ok(())
}
