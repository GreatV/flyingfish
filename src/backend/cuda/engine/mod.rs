pub mod calibrate;
pub(in crate::backend::cuda) mod closure;
pub mod contracts;
pub mod copy;
pub mod cubin;
pub mod mixer_state;
pub mod profile;
use super::ops::attention::flash::Flash;
use crate::backend::Head;
#[cfg(all(test, feature = "cuda"))]
use crate::backend::Logits;
use crate::backend::Settings;
use crate::backend::SpecBudget;
use crate::backend::Target;
use crate::backend::TreeBuilder;
use crate::backend::cuda::Device;
use crate::backend::cuda::ops::attention::decode::Attention;
use crate::backend::cuda::ops::blas::Blas;
use crate::backend::cuda::ops::common::Ops;
use crate::backend::cuda::ops::common::flat;
use crate::backend::cuda::ops::common::grid;
use crate::backend::cuda::ops::verification::Shape;
use crate::backend::cuda::weights::WeightCatalog;
use crate::backend::cuda::weights::Weights;
use crate::backend::gpu::CudaContext;
use crate::backend::gpu::CudaGraph;
use crate::backend::gpu::CudaSlice;
use crate::backend::gpu::CudaStream;
use crate::backend::gpu::DevicePtrMut;
use crate::backend::gpu::PinnedHostSlice;
use crate::backend::gpu::PushKernelArg;
#[cfg(feature = "cuda")]
use crate::generate::prefix_state::PrefixIdentity;
use crate::generate::prefix_state::PrefixLastInputKind;
use crate::generate::prefix_state::PrefixLogitsCache;
use crate::model_spec::config::Config;
use crate::tools::trace::Trace;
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
use prefix_cache::text_rope_context_sha256;
#[cfg(feature = "cuda")]
pub use prefix_cache::{TextPrefixRestoreIntent, TextPrefixSaveOutput, TextPrefixSaveRequest};
#[cfg(feature = "cuda")]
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

#[path = "../engine_audio.rs"]
pub(super) mod audio_runtime;

#[path = "../engine_deepseek.rs"]
pub(crate) mod deepseek;

#[cfg(feature = "cuda")]
#[path = "../engine_diffusion.rs"]
mod diffusion;

#[cfg(all(test, feature = "cuda"))]
pub(crate) use self::diffusion::{
    DISK_MARK, HOST_MARK, TieredCall, canvas_window as diffusion_canvas_window,
    commit_window as diffusion_commit_window, contribute_tiered,
};

#[cfg(feature = "cuda")]
#[path = "../engine_haru.rs"]
pub mod haru;

#[path = "../engine_minimax_h3.rs"]
pub mod minimax_h3;

#[path = "../engine_moe.rs"]
pub(super) mod moe;

#[cfg(feature = "cuda")]
#[path = "../engine_mtp.rs"]
mod mtp;

#[cfg(feature = "cuda")]
#[path = "../engine_mtp_generate.rs"]
mod mtp_generate;

#[cfg(test)]
#[cfg(feature = "cuda")]
#[path = "../engine_mtp_launch_tests.rs"]
mod mtp_launch_tests;

#[path = "../engine_qwen.rs"]
mod qwen;

#[cfg(feature = "cuda")]
pub(crate) use qwen::MIN_CAPACITY;

mod recurrent;

#[path = "../engine_vision.rs"]
pub mod vision_runtime;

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
    closure: Rc<super::engine::closure::Closure>,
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
    qwen: Option<qwen::Runtime>,
    recurrent: Option<recurrent::Runtime>,
    #[cfg(feature = "cuda")]
    diffusion: Option<diffusion::Runtime>,
    deepseek_mixer: Option<deepseek::DeepseekMixer>,
    deepseek_ffn: Option<deepseek::DeepseekFfn>,
    deepseek_engram: Option<deepseek::DeepseekEngram>,
    hc: Option<super::ops::mhc::hc::HcRuntime>,
    glm_dsa: Option<qwen::GlmDsaOutputs>,
    moe: Option<moe::Decode>,
    moe_slots: Option<moe::Slots>,
    moe_prefill: Option<moe::Prefill>,
    #[cfg(test)]
    moe_test_ffn: Option<super::ops::linear::BoundFfn>,
    #[cfg(test)]
    flint_legacy_overflow_prefill: bool,
    flint_frozen_decode_length: bool,
    #[cfg(feature = "cuda")]
    mtp: Option<mtp::Chain>,
    #[cfg(feature = "cuda")]
    mtp_state: Option<super::engine::mixer_state::StateStore>,
    #[cfg(feature = "cuda")]
    mtp_epoch: u64,
    images: Option<vision_runtime::EncodedImages>,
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
    #[cfg(feature = "cuda")]
    prefix_identity: Option<PrefixIdentity>,
    #[cfg(feature = "cuda")]
    prefix_identity_load_ms: f64,
    logits_cache: PrefixLogitsCache,
    committed_prefix_ids: Vec<u32>,
    pending_token: Option<u32>,
    resident_ids_len: usize,
    last_input_kind: Option<PrefixLastInputKind>,
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) diffusion_single_step: bool,
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) diffusion_forced_draws: Option<(&'static [i32], &'static [i32])>,
}

#[cfg(test)]
mod tests;
