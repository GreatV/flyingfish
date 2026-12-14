pub mod mixer_state;
pub mod models;
use super::ops::attention::flash::Flash;
use crate::backend::Head;
#[cfg(all(test, feature = "cuda"))]
use crate::backend::Logits;
use crate::backend::Settings;
use crate::backend::SpecBudget;
use crate::backend::Target;
use crate::backend::TreeBuilder;
use crate::backend::gpu::CudaContext;
use crate::backend::gpu::CudaGraph;
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::CudaStream;
use crate::backend::gpu::Device;
use crate::backend::gpu::DevicePtrMut;
use crate::backend::gpu::PinnedHostSlice;
use crate::backend::gpu::PushKernelArg;
use crate::backend::gpu::ops::attention::decode::Attention;
use crate::backend::gpu::ops::attention::verification::Shape;
use crate::backend::gpu::ops::blas::Blas;
use crate::backend::gpu::ops::common::Ops;
use crate::backend::gpu::ops::common::flat;
use crate::backend::gpu::ops::common::grid;
use crate::backend::gpu::weights::WeightCatalog;
use crate::backend::gpu::weights::Weights;
use crate::format::trace::Trace;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::generate::prefix_state::PrefixIdentity;
use crate::generate::prefix_state::PrefixLastInputKind;
use crate::generate::prefix_state::PrefixLogitsCache;
use crate::model_spec::config::Config;
use anyhow::{Context, Result, ensure};
#[cfg(feature = "cuda")]
use cudarc::driver::sys;
use half::bf16;
use std::{
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
    time::Instant,
};

mod capture;
#[cfg(feature = "cuda")]
mod cuda;
mod dispatch;
mod state;
#[cfg(feature = "cuda")]
use cuda as platform;
#[cfg(feature = "rocm")]
mod hip;
#[cfg(feature = "rocm")]
use hip as platform;
mod prefix_cache;

#[cfg(test)]
use capture::CaptureFault;
use capture::Graph;
pub(super) use dispatch::bucketed_prefill_rows;
#[cfg(feature = "rocm")]
pub(super) use dispatch::spec_workspace_rows;
use dispatch::{SetupMode, media_feature_values, trace_value};
#[cfg(feature = "cuda")]
pub use prefix_cache::TextPrefixSaveOutput;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use prefix_cache::text_rope_context_sha256;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use prefix_cache::{TextPrefixRestoreIntent, TextPrefixSaveRequest};
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(super) use prefix_cache::{dtoh_pinned_chunks, htod_pinned_chunks};
use state::HiddenCapture;
use state::Spec;
#[cfg(all(test, feature = "cuda"))]
use state::SpecPhase;
pub(crate) use state::Work;
#[cfg(all(test, feature = "cuda"))]
use state::finite_sample_words;
#[cfg(all(test, feature = "cuda"))]
use state::snapshot_attention_kv;

#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) use self::models::diffusion::DISK_MARK;
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) use self::models::diffusion::HOST_MARK;
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) use self::models::diffusion::TieredCall;
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) use self::models::diffusion::canvas_window as diffusion_canvas_window;
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) use self::models::diffusion::commit_window as diffusion_commit_window;
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) use self::models::diffusion::contribute_tiered;

pub(super) mod moe;

#[cfg(feature = "cuda")]
pub(crate) use models::qwen::MIN_CAPACITY;

#[cfg(all(test, feature = "cuda"))]
pub(crate) use super::engine::mixer_state::Kv;

pub struct Engine {
    qwen_device_prefix: bool,
    #[cfg(test)]
    capture_fail_after_layer: Option<(usize, usize)>,
    #[cfg(test)]
    capture_fail_stage: Option<CaptureFault>,
    forward_rows: std::collections::BTreeSet<usize>,
    graphs: Vec<Graph>,
    closure: Rc<crate::backend::gpu::calibrate::closure::Closure>,
    graph: Option<CudaGraph>,
    poisoned: bool,
    spec_budget: SpecBudget,
    spec_graph: bool,
    tree_builder: TreeBuilder,
    compare_builders: bool,
    profile_rounds: bool,
    runtime: PathBuf,
    spec: Option<Spec>,
    hidden_capture: Option<HiddenCapture>,
    qwen: Option<models::qwen::Runtime>,
    recurrent: Option<models::loopvl::Runtime>,
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    diffusion: Option<models::diffusion::Runtime>,
    deepseek_mixer: Option<models::deepseek::DeepseekMixer>,
    deepseek_ffn: Option<models::deepseek::DeepseekFfn>,
    deepseek_engram: Option<models::deepseek::DeepseekEngram>,
    hc: Option<super::ops::mhc::hc::HcRuntime>,
    glm_dsa: Option<models::qwen::GlmDsaOutputs>,
    moe: Option<moe::Decode>,
    moe_slots: Option<moe::Slots>,
    moe_prefill: Option<moe::Prefill>,
    /// The route handles of the native MoE plans, made by the load before the reading of its plan.
    native_route: Option<super::ops::moe::route::RouteHandles>,
    #[cfg(test)]
    moe_test_ffn: Option<super::ops::linear::BoundFfn>,
    #[cfg(test)]
    flint_legacy_overflow_prefill: bool,
    flint_frozen_decode_length: bool,
    #[cfg(feature = "cuda")]
    mtp: Option<models::mtp::Chain>,
    #[cfg(feature = "cuda")]
    mtp_state: Option<super::engine::mixer_state::StateStore>,
    #[cfg(feature = "cuda")]
    mtp_epoch: u64,
    images: Option<super::models::vision::EncodedImages>,
    weights: Weights,
    catalog: Option<WeightCatalog>,
    #[cfg(feature = "cuda")]
    dense_graphs: Vec<CudaGraph>,
    state: super::engine::mixer_state::StateStore,
    capture_checkpoint: Option<super::engine::mixer_state::StateCheckpoint>,
    work: Work,
    ops: Ops,
    blas: Blas,
    flash: Option<Flash>,
    decode: Option<Attention>,
    logits_f32: Option<CudaSlice<f32>>,
    device: Device,
    config: Config,
    model_spec: crate::model_spec::ModelSpec,
    capacity: usize,
    chunk: usize,
    workspace_rows: usize,
    pub(crate) trace_layer: usize,
    position: usize,
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    prefix_identity: Option<PrefixIdentity>,
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    prefix_identity_load_ms: f64,
    logits_cache: PrefixLogitsCache,
    committed_prefix_ids: Vec<u32>,
    pending_token: Option<u32>,
    resident_ids_len: usize,
    last_input_kind: Option<PrefixLastInputKind>,
    #[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
    pub(crate) diffusion_single_step: bool,
    #[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
    pub(crate) diffusion_forced_draws: Option<(&'static [i32], &'static [i32])>,
}

#[cfg(test)]
mod tests;
