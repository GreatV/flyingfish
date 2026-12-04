//! Model requests use `crate::RunOptions` or family request/options types.
//! Stage construction uses `BackendDevice`; callers own stage runtimes and workspaces.
//! `Backend` has separate autoregressive and eager canvas execution domains.

#[cfg(any(feature = "cuda", feature = "rocm"))]
use anyhow::Context;
use anyhow::Result;
use serde::Serialize;
pub mod setup;
#[cfg(any(feature = "cuda", test))]
#[path = "cuda/tma.rs"]
pub(crate) mod tma;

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
pub use cuda::dsa::{
    DsaAppendInput, DsaAttentionInput, DsaCheckpoint, DsaIndexInput, DsaIndexOutput, DsaPlan,
    DsaState, DsaStateView, DsaTopKInput, DsaTopKOutput,
};
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::engine::Engine as Backend;
#[cfg(feature = "cuda")]
pub use cuda::engine::TextPrefixSaveOutput;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::engine::vision_runtime::flux2_vae::Flux2VaeConfig;
#[cfg(feature = "cuda")]
pub use cuda::engine::vision_runtime::hi3d::Hi3DImageConditioner;
#[cfg(feature = "cuda")]
pub use cuda::engine::vision_runtime::idol::{
    IdolCamera, IdolConfig, IdolDenoiser, IdolDenoiserWorkspace, IdolFlowTrajectory,
    IdolGaussianDecoder, IdolGaussianSplat, IdolGaussianWorkspace, IdolOctreeDecoder,
    IdolOctreeWorkspace, IdolPipelineRuntime, IdolVisionEncoderRuntime,
};
#[cfg(feature = "cuda")]
pub use cuda::engine::vision_runtime::pixal3d_conditioning::{
    PixalConditioningRuntime, PixalConditioningShape, ProjectedConditioning, ProjectionCamera,
};
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::engine::vision_runtime::{
    DinoV3Encoder, DinoV3Output, DinoV3Workspace, Flux2VaeEncoder, Flux2VaeOutput,
    Flux2VaeWorkspace, VisionEncoderConfig,
};
#[cfg(feature = "cuda")]
pub use cuda::engine::vision_runtime::{TrellisConditioningStages, TrellisImageConditioner};
#[cfg(feature = "cuda")]
pub use cuda::engine::{TextPrefixRestoreIntent, TextPrefixSaveRequest};
#[cfg(feature = "cuda")]
pub use cuda::engine_breeze::{Breeze, Positions, TextPlant};
#[cfg(feature = "cuda")]
pub use cuda::engine_breeze_tok::Tokenizer as BreezeTokenizer;
#[cfg(feature = "cuda")]
pub use cuda::engine_music3_syn::Music3Syn;
#[cfg(feature = "cuda")]
pub use cuda::engine_trellis2::{TRELLIS_NOISE_STREAMS, TrellisMesh, TrellisSsFlow, TrellisTo3d};
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::hc::{HcBinding, HcLayerWeights, HcRuntime, HcSublayerWeights};
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use cuda::mhc::{
    HcCombOrientation, HcFnDtype, HcFnW, HcMixes, HcParams, HcRounding, HcUpdate, HcWeights,
    MhcOps, mix_rows, validate_params,
};
#[cfg(feature = "cuda")]
pub use cuda::moe::prefill_w4a8_mma::{
    MOE_W4A8_SM89_ACT_QUANT, MOE_W4A8_SM89_COUNT_SCAN, MOE_W4A8_SM89_DOWN_M32,
    MOE_W4A8_SM89_DOWN_M64, MOE_W4A8_SM89_GATE_UP_M32, MOE_W4A8_SM89_GATE_UP_M64,
    MOE_W4A8_SM89_PERMUTE, MoePrefillW4A8Mma, MoePrefillW4A8MmaDispatch,
    moe_prefill_w4a8_sm89_eligible, moe_prefill_w4a8_sm89_max_m_tiles,
    moe_prefill_w4a8_sm89_scratch_bytes, validate_ue8m0_scales_sm89,
};
#[cfg(feature = "cuda")]
pub use cuda::moe::prefill_w4a8_sm90::{
    MOE_W4A8_SM90_ACT_QUANT, MOE_W4A8_SM90_COUNT_SCAN, MOE_W4A8_SM90_DOWN_M64,
    MOE_W4A8_SM90_GATE_UP_M64, MOE_W4A8_SM90_PERMUTE, MoePrefillW4A8Sm90,
    MoePrefillW4A8Sm90Dispatch, moe_prefill_w4a8_sm90_eligible, moe_prefill_w4a8_sm90_max_m_tiles,
    moe_prefill_w4a8_sm90_scratch_bytes, validate_ue8m0_scales_sm90,
};
#[cfg(feature = "cuda")]
pub use cuda::moe::prefill_w4a8_sm120::{
    MOE_W4A8_SM120_ACT_QUANT, MOE_W4A8_SM120_COUNT_SCAN, MOE_W4A8_SM120_DOWN_M32,
    MOE_W4A8_SM120_DOWN_M64, MOE_W4A8_SM120_GATE_UP_M32, MOE_W4A8_SM120_GATE_UP_M64,
    MOE_W4A8_SM120_PERMUTE, MoePrefillW4A8Dispatch, MoePrefillW4A8Sm120,
    moe_prefill_w4a8_max_m_tiles, moe_prefill_w4a8_sm120_eligible,
    moe_prefill_w4a8_sm120_scratch_bytes, validate_ue8m0_scales,
};
#[cfg(feature = "cuda")]
pub use cuda::pixal3d::{Conditioning as FlowConditioning, Flow};
#[cfg(feature = "cuda")]
pub use cuda::tcmqa_sm90::{
    TCMQA_SM90_D128_PHASE1, TCMQA_SM90_D128_SMEM_BYTES, TCMQA_SM90_D256_PHASE1,
    TCMQA_SM90_D256_SMEM_BYTES, TCMQA_SM90_PHASE2_MERGE, TcmqaSm90, TcmqaSm90Dispatch,
    tcmqa_sm90_eligible,
};
#[cfg(feature = "cuda")]
pub use cuda::vision_sm90::{
    VISION_ATTN_SM90_KERNEL, VISION_ATTN_SM90_SMEM_BYTES, VisionAttnSm90, VisionAttnSm90Dispatch,
    vision_attn_sm90_eligible,
};
#[cfg(not(any(feature = "cuda", feature = "rocm")))]
mod missing;
#[cfg(not(any(feature = "cuda", feature = "rocm")))]
pub use missing::Backend;

#[derive(Clone, Debug)]
pub struct Top4 {
    pub tokens: [u32; 4],
    pub logp: [f32; 4],
    pub lse: f32,
    pub vocab: usize,
}

impl Top4 {
    pub fn distribution(&self) -> Result<crate::tree::Distribution> {
        anyhow::ensure!(self.lse.is_finite(), "nonfinite Markov logsumexp");
        crate::tree::Distribution::top(
            self.tokens
                .iter()
                .zip(self.logp)
                .map(|(&token, logp)| crate::tree::Choice {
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
    #[arg(long, global = true, value_enum, default_value_t = crate::kv::KvFormat::Bf16)]
    pub kv_format: crate::kv::KvFormat,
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
    pub trace: &'a mut crate::trace::Trace,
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
pub use cuda::pixal3d::{
    CoordinateNoise, CornerDecoderOutput, Hi3DGeneration, PIXAL_NOISE_STREAMS, PixalDecoder,
    PixalGeneration, PixalOutput, PixalSeededRequest, PixalView, SparseDecoderOutput,
    TriangleVoxels, adaptive_mesh_support, triangle_voxels,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(feature = "cuda", feature = "rocm", feature = "tpu"))]
    #[test]
    fn quiet_media_scope_restores_library_diagnostics() {
        assert!(diagnostics_enabled());
        with_verbose(false, || assert!(!diagnostics_enabled()));
        assert!(diagnostics_enabled());
        with_verbose(true, || assert!(diagnostics_enabled()));
        assert!(diagnostics_enabled());
        for _command in ["transcribe", "diarize", "embed", "speak"] {
            with_verbose(false, || assert!(!diagnostics_enabled()));
            assert!(diagnostics_enabled());
        }
    }
    #[test]
    fn tree_budget_limits_rows_depth_roots_and_physical_slots() {
        let parents = [-1, 0, 0, 1];
        let positions = [100, 101, 101, 102];
        let step = Step {
            rows: 4,
            input: Input::Ids,
            head: Head::All,
            mask: Mask::Tree {
                parents: &parents,
                positions: &positions,
            },
        };
        assert!(SpecBudget::Tree16.check_tree(step, 100, 104).is_ok());
        assert!(SpecBudget::Chain.check_tree(step, 100, 104).is_err());
        assert!(SpecBudget::Tree16.check_tree(step, 100, 103).is_err());
        let roots = [-1, 0, -1, 1];
        assert!(
            SpecBudget::Tree16
                .check_tree(
                    Step {
                        mask: Mask::Tree {
                            parents: &roots,
                            positions: &positions
                        },
                        ..step
                    },
                    100,
                    104
                )
                .is_err()
        );
        let chain: Vec<_> = (0..9).map(|i| i - 1).collect();
        let deep: Vec<_> = (100..109).collect();
        assert!(
            SpecBudget::Tree16
                .check_tree(
                    Step {
                        rows: 9,
                        mask: Mask::Tree {
                            parents: &chain,
                            positions: &deep
                        },
                        ..step
                    },
                    100,
                    128
                )
                .is_err()
        );
        assert_eq!(SpecBudget::Tree64.workspace_rows(8), 64);
        assert_eq!(SpecBudget::Tree64.workspace_rows(256), 256);
        assert_eq!(SpecBudget::Chain.workspace_rows(8), 8);
    }

    #[test]
    fn workspace_holds_validation_rows_for_small_prefill_chunks() {
        for budget in [
            SpecBudget::Chain,
            SpecBudget::Tree16,
            SpecBudget::Tree32,
            SpecBudget::Tree64,
        ] {
            for chunk in 1..budget.rows() {
                assert_eq!(budget.workspace_rows(chunk), budget.rows());
            }
            assert_eq!(budget.workspace_rows(256), 256);
        }
    }
    #[test]
    fn verification_accepts_128_rows_and_rejects_cycles() {
        let parents: Vec<i32> = (0..128).map(|i| i - 1).collect();
        let positions: Vec<usize> = (0..128).collect();
        let step = Step {
            rows: 128,
            input: Input::Ids,
            head: Head::All,
            mask: Mask::Tree {
                parents: &parents,
                positions: &positions,
            },
        };
        let declared = std::collections::BTreeSet::from([128]);
        assert!(step.check(128, 128, &declared).is_ok());
        assert!(step.check(127, 128, &declared).is_err());
        let mut invalid = parents.clone();
        invalid[64] = 64;
        assert!(
            Step {
                mask: Mask::Tree {
                    parents: &invalid,
                    positions: &positions
                },
                ..step
            }
            .check(128, 128, &declared)
            .is_err()
        );
    }
}
