//! Model requests use `crate::RunOptions` or family request/options types.
//! Stage construction uses `BackendDevice`; callers own stage runtimes and workspaces.
//! `Backend` has separate autoregressive and eager canvas execution domains.

pub mod cpu;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use anyhow::Context;
use anyhow::Result;
use serde::Serialize;
pub mod setup;

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub mod gpu;
#[cfg(feature = "rocm")]
pub mod hip;
#[cfg(feature = "tpu")]
pub mod tpu;
#[cfg(feature = "tpu")]
pub use tpu::TpuDevice as BackendDevice;

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) mod cuda;
/// GPU identity, context, execution stream and upload stream for stage construction.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::Device as BackendDevice;
#[cfg(feature = "cuda")]
pub use cuda::cubin::bytes as kernel_cubin;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::engine::Engine as Backend;
#[cfg(feature = "cuda")]
pub use cuda::engine::TextPrefixSaveOutput;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::breeze::Breeze;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::breeze::Positions;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::breeze::TextPlant;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::breeze::tok::Tokenizer as BreezeTokenizer;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::music3::syn::Music3Syn;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::pixal3d::Conditioning as FlowConditioning;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::pixal3d::Flow;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::trellis2::TRELLIS_NOISE_STREAMS;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::trellis2::TrellisMesh;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::trellis2::TrellisSsFlow;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::trellis2::TrellisTo3d;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::engine::models::vision::DinoV3Encoder;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::engine::models::vision::DinoV3Output;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::engine::models::vision::DinoV3Workspace;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::engine::models::vision::Flux2VaeEncoder;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::engine::models::vision::Flux2VaeOutput;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::engine::models::vision::Flux2VaeWorkspace;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::vision::TrellisConditioningStages;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::vision::TrellisImageConditioner;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::engine::models::vision::VisionEncoderConfig;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::vision::binder_sm90::VISION_ATTN_SM90_KERNEL;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::vision::binder_sm90::VISION_ATTN_SM90_SMEM_BYTES;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::vision::binder_sm90::VisionAttnSm90;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::vision::binder_sm90::VisionAttnSm90Dispatch;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::vision::binder_sm90::vision_attn_sm90_eligible;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::engine::models::vision::flux2_vae::Flux2VaeConfig;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::vision::hi3d::Hi3DImageConditioner;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::vision::idol::IdolCamera;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::vision::idol::IdolConfig;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::vision::idol::IdolDenoiser;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::vision::idol::IdolDenoiserWorkspace;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::vision::idol::IdolFlowTrajectory;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::vision::idol::IdolGaussianDecoder;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::vision::idol::IdolGaussianSplat;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::vision::idol::IdolGaussianWorkspace;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::vision::idol::IdolOctreeDecoder;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::vision::idol::IdolOctreeWorkspace;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::vision::idol::IdolPipelineRuntime;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::vision::idol::IdolVisionEncoderRuntime;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::vision::pixal3d_conditioning::PixalConditioningRuntime;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::vision::pixal3d_conditioning::PixalConditioningShape;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::vision::pixal3d_conditioning::ProjectedConditioning;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::vision::pixal3d_conditioning::ProjectionCamera;
#[cfg(feature = "cuda")]
pub use cuda::engine::{TextPrefixRestoreIntent, TextPrefixSaveRequest};
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::attention::dsa::DsaAppendInput;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::attention::dsa::DsaAttentionInput;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::attention::dsa::DsaCheckpoint;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::attention::dsa::DsaIndexInput;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::attention::dsa::DsaIndexOutput;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::attention::dsa::DsaPlan;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::attention::dsa::DsaState;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::attention::dsa::DsaStateView;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::attention::dsa::DsaTopKInput;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::attention::dsa::DsaTopKOutput;
#[cfg(feature = "cuda")]
pub use cuda::ops::attention::tcmqa_sm90::TCMQA_SM90_D128_PHASE1;
#[cfg(feature = "cuda")]
pub use cuda::ops::attention::tcmqa_sm90::TCMQA_SM90_D128_SMEM_BYTES;
#[cfg(feature = "cuda")]
pub use cuda::ops::attention::tcmqa_sm90::TCMQA_SM90_D256_PHASE1;
#[cfg(feature = "cuda")]
pub use cuda::ops::attention::tcmqa_sm90::TCMQA_SM90_D256_SMEM_BYTES;
#[cfg(feature = "cuda")]
pub use cuda::ops::attention::tcmqa_sm90::TCMQA_SM90_PHASE2_MERGE;
#[cfg(feature = "cuda")]
pub use cuda::ops::attention::tcmqa_sm90::TcmqaSm90;
#[cfg(feature = "cuda")]
pub use cuda::ops::attention::tcmqa_sm90::TcmqaSm90Dispatch;
#[cfg(feature = "cuda")]
pub use cuda::ops::attention::tcmqa_sm90::tcmqa_sm90_eligible;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::mhc::HcCombOrientation;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::mhc::HcFnDtype;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::mhc::HcFnW;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::mhc::HcMixes;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::mhc::HcParams;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::mhc::HcRounding;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::mhc::HcUpdate;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::mhc::HcWeights;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::mhc::MhcOps;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::mhc::hc::HcBinding;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::mhc::hc::HcLayerWeights;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::mhc::hc::HcRuntime;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::mhc::hc::HcSublayerWeights;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::mhc::mix_rows;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::ops::mhc::validate_params;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm89::MOE_W4A8_SM89_ACT_QUANT;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm89::MOE_W4A8_SM89_COUNT_SCAN;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm89::MOE_W4A8_SM89_DOWN_M32;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm89::MOE_W4A8_SM89_DOWN_M64;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm89::MOE_W4A8_SM89_GATE_UP_M32;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm89::MOE_W4A8_SM89_GATE_UP_M64;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm89::MOE_W4A8_SM89_PERMUTE;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm89::MoePrefillW4A8Mma;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm89::MoePrefillW4A8MmaDispatch;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm89::moe_prefill_w4a8_sm89_eligible;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm89::moe_prefill_w4a8_sm89_max_m_tiles;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm89::moe_prefill_w4a8_sm89_scratch_bytes;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm89::validate_ue8m0_scales_sm89;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm90::MOE_W4A8_SM90_ACT_QUANT;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm90::MOE_W4A8_SM90_COUNT_SCAN;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm90::MOE_W4A8_SM90_DOWN_M64;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm90::MOE_W4A8_SM90_GATE_UP_M64;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm90::MOE_W4A8_SM90_PERMUTE;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm90::MoePrefillW4A8Sm90;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm90::MoePrefillW4A8Sm90Dispatch;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm90::moe_prefill_w4a8_sm90_eligible;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm90::moe_prefill_w4a8_sm90_max_m_tiles;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm90::moe_prefill_w4a8_sm90_scratch_bytes;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm90::validate_ue8m0_scales_sm90;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm120::MOE_W4A8_SM120_ACT_QUANT;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm120::MOE_W4A8_SM120_COUNT_SCAN;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm120::MOE_W4A8_SM120_DOWN_M32;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm120::MOE_W4A8_SM120_DOWN_M64;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm120::MOE_W4A8_SM120_GATE_UP_M32;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm120::MOE_W4A8_SM120_GATE_UP_M64;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm120::MOE_W4A8_SM120_PERMUTE;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm120::MoePrefillW4A8Dispatch;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm120::MoePrefillW4A8Sm120;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm120::moe_prefill_w4a8_max_m_tiles;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm120::moe_prefill_w4a8_sm120_eligible;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm120::moe_prefill_w4a8_sm120_scratch_bytes;
#[cfg(feature = "cuda")]
pub use cuda::ops::moe::prefill::w4a8_sm120::validate_ue8m0_scales;
#[cfg(not(any(feature = "cuda", feature = "rocm")))]
mod no_gpu;
#[cfg(not(any(feature = "cuda", feature = "rocm")))]
pub use no_gpu::Backend;

#[derive(Clone, Debug)]
pub struct Top4 {
    pub tokens: [u32; 4],
    pub logp: [f32; 4],
    pub lse: f32,
    pub vocab: usize,
}

impl Top4 {
    pub fn distribution(&self) -> Result<crate::generate::tree::Distribution> {
        anyhow::ensure!(self.lse.is_finite(), "nonfinite Markov logsumexp");
        crate::generate::tree::Distribution::top(
            self.tokens
                .iter()
                .zip(self.logp)
                .map(|(&token, logp)| crate::generate::tree::Choice {
                    token,
                    logp: f64::from(logp),
                })
                .collect(),
            self.vocab,
        )
    }

    pub fn bits_equal(&self, other: &Self) -> bool {
        self.tokens == other.tokens
            && self.logp.map(f32::to_bits) == other.logp.map(f32::to_bits)
            && self.lse.to_bits() == other.lse.to_bits()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SpecBudget {
    Chain,
    #[default]
    Tree16,
    Tree32,
    Tree64,
}

impl SpecBudget {
    pub const fn rows(self) -> usize {
        match self {
            Self::Chain => 8,
            Self::Tree16 => 16,
            Self::Tree32 => 32,
            Self::Tree64 => 64,
        }
    }

    pub const fn is_tree(self) -> bool {
        !matches!(self, Self::Chain)
    }

    pub fn workspace_rows(self, chunk: usize) -> usize {
        chunk.max(self.rows())
    }

    pub fn check_tree(self, step: Step<'_>, prefix: usize, capacity: usize) -> Result<()> {
        anyhow::ensure!(
            self.is_tree(),
            "tree forward requires --spec-budget tree16, tree32 or tree64"
        );
        step.check(
            self.rows(),
            self.rows(),
            &std::collections::BTreeSet::from([self.rows()]),
        )?;
        anyhow::ensure!(
            step.input == Input::Ids && step.head == Head::All,
            "tree verification requires token IDs and all-row logits"
        );
        anyhow::ensure!(
            prefix
                .checked_add(step.rows)
                .is_some_and(|end| end <= capacity),
            "tree temporary slots exceed KV capacity"
        );
        let Mask::Tree { parents, positions } = step.mask else {
            anyhow::bail!("tree preparation requires tree metadata");
        };
        anyhow::ensure!(
            parents[0] == -1 && positions[0] == prefix,
            "tree root must have parent -1 and position equal to committed prefix"
        );
        for row in 1..step.rows {
            anyhow::ensure!(parents[row] >= 0, "tree row {row} has an extra root");
            anyhow::ensure!(
                positions[row]
                    .checked_sub(prefix)
                    .is_some_and(|depth| depth <= 7),
                "tree row {row} exceeds draft depth7"
            );
        }
        Ok(())
    }
}

#[cfg(any(feature = "cuda", feature = "rocm", feature = "tpu"))]
thread_local! {
    static VERBOSE: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

#[cfg(any(feature = "cuda", feature = "rocm", feature = "tpu"))]
struct VerboseGuard(bool);

#[cfg(any(feature = "cuda", feature = "rocm", feature = "tpu"))]
impl Drop for VerboseGuard {
    fn drop(&mut self) {
        VERBOSE.with(|verbose| verbose.set(self.0));
    }
}

#[cfg(any(feature = "cuda", feature = "rocm", feature = "tpu"))]
pub fn with_verbose<T>(verbose: bool, run: impl FnOnce() -> T) -> T {
    let guard = VerboseGuard(VERBOSE.with(|current| current.replace(verbose)));
    let result = run();
    drop(guard);
    result
}

#[cfg(any(feature = "cuda", feature = "rocm", feature = "tpu"))]
pub(crate) fn diagnostics_enabled() -> bool {
    VERBOSE.with(|verbose| verbose.get())
}

#[derive(Clone, Debug, clap::Args, Serialize)]
pub struct Settings {
    #[arg(long, global = true, value_enum, default_value_t = TreeBuilder::Waves)]
    pub tree_builder: TreeBuilder,
    #[arg(long, global = true, value_enum, default_value_t = SpecBudget::default())]
    pub spec_budget: SpecBudget,
    #[arg(long, global = true, default_value_t = true, action = clap::ArgAction::Set)]
    pub spec_graph: bool,
    #[arg(skip)]
    pub draft_model: Option<std::path::PathBuf>,
    #[arg(long, global = true, default_value_t = false, action = clap::ArgAction::Set)]
    pub prefix_cache: bool,
    #[arg(long, global = true, value_enum, default_value_t = crate::generate::kv::KvFormat::Bf16)]
    pub kv_format: crate::generate::kv::KvFormat,
    #[arg(long, global = true, env = "FLYINGFISH_RUNTIME_DIR")]
    pub runtime_dir: Option<std::path::PathBuf>,
    /// Declared device budget (GiB) for the expert-tier derivation; unset
    /// senses the free device memory at setup.
    #[arg(long, global = true)]
    pub device_budget_gib: Option<u64>,
}

impl Settings {
    pub fn with_draft(&self, path: &std::path::Path) -> Self {
        let mut settings = self.clone();
        settings.draft_model = Some(path.to_owned());
        settings
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum TreeBuilder {
    Serial,
    Waves,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub struct Event(gpu::CudaEvent);
#[cfg(not(any(feature = "cuda", feature = "rocm")))]
pub enum Event {}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub struct Logits(gpu::CudaSlice<half::bf16>);
#[cfg(not(any(feature = "cuda", feature = "rocm")))]
pub enum Logits {}

impl Event {
    pub fn synchronize(&self) -> Result<()> {
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        return self.0.synchronize().context("synchronize backend event");
        #[cfg(not(any(feature = "cuda", feature = "rocm")))]
        match *self {}
    }
    pub fn elapsed_ms(&self, end: &Self) -> Result<f32> {
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        return self
            .0
            .elapsed_ms(&end.0)
            .context("query backend event elapsed time");
        #[cfg(not(any(feature = "cuda", feature = "rocm")))]
        {
            let _ = end;
            match *self {}
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Input {
    Ids,
    Token,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Head {
    None,
    Last,
    All,
}

#[derive(Clone, Copy, Debug)]
pub enum Mask<'a> {
    Causal,
    Tree {
        parents: &'a [i32],
        positions: &'a [usize],
    },
}

#[derive(Clone, Copy, Debug)]
pub struct Step<'a> {
    pub rows: usize,
    pub input: Input,
    pub head: Head,
    pub mask: Mask<'a>,
}

impl Step<'_> {
    pub fn check(
        &self,
        available_rows: usize,
        linear_rows: usize,
        declared_rows: &std::collections::BTreeSet<usize>,
    ) -> Result<()> {
        anyhow::ensure!(
            self.rows > 0 && self.rows <= available_rows,
            "forward rows {} exceed workspace {}",
            self.rows,
            available_rows
        );
        anyhow::ensure!(
            self.input != Input::Token || self.rows == 1,
            "device token input requires exactly one row"
        );
        anyhow::ensure!(
            linear_rows >= self.rows
                && linear_rows <= available_rows
                && (matches!(self.mask, Mask::Tree { .. }) || linear_rows == self.rows),
            "physical linear rows do not match the forward layout"
        );
        anyhow::ensure!(
            linear_rows > 16 || declared_rows.contains(&linear_rows),
            "linear forward rows {linear_rows} are outside the declared profile {declared_rows:?}"
        );
        if let Mask::Tree { parents, positions } = self.mask {
            anyhow::ensure!(
                self.rows <= 128 && parents.len() == self.rows && positions.len() == self.rows,
                "tree verification requires 1..=128 rows with matching parent and position arrays"
            );
            for (row, &parent) in parents.iter().enumerate() {
                anyhow::ensure!(
                    parent >= -1 && parent < row as i32,
                    "invalid tree parent {parent} at row {row}"
                );
                if parent >= 0 {
                    anyhow::ensure!(
                        positions[parent as usize].checked_add(1) == Some(positions[row]),
                        "tree position does not follow parent at row {row}"
                    );
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Operator {
    Embed,
    Norm,
    Qkv,
    RopeKv,
    Attention,
    Output,
    PostNorm,
    GateUp,
    Activate,
    Down,
    NextNorm,
    Head,
}

pub struct Target<'a> {
    pub trace: &'a mut crate::format::trace::Trace,
    pub prefix: &'a str,
    pub skip: usize,
}

#[derive(Debug, Serialize)]
pub struct TreeMetadata {
    pub ids: Vec<u32>,
    pub ancestors: Vec<u64>,
    pub positions: Vec<i32>,
    pub slots: Vec<i32>,
    pub valid_rows: i32,
    pub prefix: i32,
}

#[cfg(feature = "cuda")]
pub use cuda::engine::models::pixal3d::CoordinateNoise;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::pixal3d::CornerDecoderOutput;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::pixal3d::Hi3DGeneration;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::pixal3d::PIXAL_NOISE_STREAMS;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::pixal3d::PixalDecoder;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::pixal3d::PixalGeneration;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::pixal3d::PixalOutput;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::pixal3d::PixalSeededRequest;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::pixal3d::PixalView;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::pixal3d::SparseDecoderOutput;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::pixal3d::TriangleVoxels;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::pixal3d::adaptive_mesh_support;
#[cfg(feature = "cuda")]
pub use cuda::engine::models::pixal3d::triangle_voxels;

#[cfg(test)]
mod tests;
