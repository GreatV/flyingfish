//! BF16 HIP library plans are bound by library algorithm index, not heuristic order.
use crate::backend::gpu::ops::linear::LinearBiasMode;
use crate::backend::gpu::{
    CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg,
};
use crate::backend::{gpu::hip::drop_result, setup::LinearShape};
use anyhow::{Context, Result, ensure};
use half::bf16;
use serde::{Deserialize, Serialize};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    ffi::{CStr, c_char, c_void},
    sync::Arc,
};

type Handle = *mut c_void;
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Algorithm {
    data: [u8; 16],
    max_workspace_bytes: usize,
}
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Heuristic {
    algorithm: Algorithm,
    workspace: usize,
    status: i32,
    waves: f32,
    reserved: [i32; 4],
}
const _: () = assert!(size_of::<Algorithm>() == 24 && align_of::<Algorithm>() == 8);
const _: () = assert!(size_of::<Heuristic>() == 56 && align_of::<Heuristic>() == 8);

unsafe extern "C" {
    fn hipblasCreate(handle: *mut Handle) -> i32;
    fn hipblasDestroy(handle: Handle) -> i32;
    fn hipblasSetStream(handle: Handle, stream: Handle) -> i32;
    fn hipblasGemmEx(
        handle: Handle,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const c_void,
        a: *const c_void,
        at: i32,
        lda: i32,
        b: *const c_void,
        bt: i32,
        ldb: i32,
        beta: *const c_void,
        c: Handle,
        ct: i32,
        ldc: i32,
        compute: i32,
        algo: i32,
    ) -> i32;
    fn hipblasGemmBatchedEx(
        handle: Handle,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const c_void,
        a: *const *const c_void,
        at: i32,
        lda: i32,
        b: *const *const c_void,
        bt: i32,
        ldb: i32,
        beta: *const c_void,
        c: *mut Handle,
        ct: i32,
        ldc: i32,
        batch: i32,
        compute: i32,
        algo: i32,
    ) -> i32;
    fn hipblasGemmStridedBatchedEx(
        handle: Handle,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const c_void,
        a: *const c_void,
        at: i32,
        lda: i32,
        stride_a: i64,
        b: *const c_void,
        bt: i32,
        ldb: i32,
        stride_b: i64,
        beta: *const c_void,
        c: Handle,
        ct: i32,
        ldc: i32,
        stride_c: i64,
        batch: i32,
        compute: i32,
        algo: i32,
    ) -> i32;
    fn hipblasLtCreate(handle: *mut Handle) -> i32;
    fn hipblasLtDestroy(handle: Handle) -> i32;
    fn hipblasLtGetVersion(handle: Handle, version: *mut i32) -> i32;
    fn hipblasLtGetGitRevision(handle: Handle, revision: *mut c_char) -> i32;
    fn hipblasLtMatmulDescCreate(desc: *mut Handle, compute: i32, scale: i32) -> i32;
    fn hipblasLtMatmulDescDestroy(desc: Handle) -> i32;
    fn hipblasLtMatmulDescSetAttribute(
        desc: Handle,
        attr: i32,
        value: *const c_void,
        bytes: usize,
    ) -> i32;
    fn hipblasLtMatrixLayoutCreate(
        layout: *mut Handle,
        dtype: i32,
        rows: u64,
        columns: u64,
        ld: i64,
    ) -> i32;
    fn hipblasLtMatrixLayoutDestroy(layout: Handle) -> i32;
    fn hipblasLtMatmulPreferenceCreate(preference: *mut Handle) -> i32;
    fn hipblasLtMatmulPreferenceDestroy(preference: Handle) -> i32;
    fn hipblasLtMatmulPreferenceSetAttribute(
        pref: Handle,
        attr: i32,
        value: *const c_void,
        bytes: usize,
    ) -> i32;
    fn hipblasLtMatmulAlgoGetHeuristic(
        handle: Handle,
        desc: Handle,
        a: Handle,
        b: Handle,
        c: Handle,
        d: Handle,
        pref: Handle,
        count: i32,
        output: *mut Heuristic,
        returned: *mut i32,
    ) -> i32;
    fn hipblasLtMatmul(
        handle: Handle,
        desc: Handle,
        alpha: *const c_void,
        a: *const c_void,
        alayout: Handle,
        b: *const c_void,
        blayout: Handle,
        beta: *const c_void,
        c: *const c_void,
        clayout: Handle,
        d: Handle,
        dlayout: Handle,
        algorithm: *const Algorithm,
        workspace: Handle,
        workspace_bytes: usize,
        stream: Handle,
    ) -> i32;
    fn ff_hip_lt_index(algorithm: *mut Algorithm) -> i32;
    fn ff_hip_lt_supported(
        handle: Handle,
        desc: Handle,
        a: Handle,
        b: Handle,
        c: Handle,
        beta: f32,
        algorithm: *mut Algorithm,
        workspace: *mut usize,
    ) -> i32;
    fn ff_hip_lt_algo_names(
        handle: Handle,
        algorithm: *mut Algorithm,
        solution: *mut c_char,
        solution_len: usize,
        kernel: *mut c_char,
        kernel_len: usize,
    ) -> i32;
}
pub(crate) use crate::backend::gpu::ops::linear::lower_wave_index;
pub(crate) use crate::backend::gpu::ops::linear::wave_multiplier;

const HIPBLAS_STATUS_NOT_SUPPORTED: i32 = 7;

#[derive(Debug)]
struct HipBlasStatus {
    status: i32,
    op: String,
}

impl std::fmt::Display for HipBlasStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} failed: hipBLAS status {}", self.op, self.status)
    }
}

impl std::error::Error for HipBlasStatus {}

fn check(status: i32, name: &str) -> Result<()> {
    if status != 0 {
        return Err(anyhow::Error::new(HipBlasStatus {
            status,
            op: name.to_owned(),
        }));
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Identity {
    pub backend: String,
    pub architecture: String,
    pub device_uuid: String,
    pub driver: i32,
    pub runtime: i32,
    pub library: i32,
    pub revision: String,
    pub binary: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Implementation {
    Library,
    Wmma,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Choice {
    pub identity: Identity,
    pub shape: LinearShape,
    pub bias: bool,
    pub algorithm: Option<i32>,
    pub workspace: usize,
    pub implementation: Implementation,
    pub setup_median_ms: Option<[f64; 2]>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct DenseDescriptor {
    identity: Identity,
    shape: LinearShape,
    workspace: usize,
    row_invariant: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum DenseBackend {
    Lt(i32),
    GemmEx,
    RowInvariant,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct DenseSelection {
    descriptor: DenseDescriptor,
    winner: DenseBackend,
    incumbent_ms: f64,
    winner_ms: f64,
    margin: Option<f64>,
    trials: Vec<(String, f64)>,
}

struct Plan {
    context: Arc<crate::backend::gpu::hip::Context>,
    desc: Handle,
    a: Handle,
    b: Handle,
    c: Handle,
    preference: Handle,
    algorithm: Algorithm,
    waves: f32,
    algo_count: usize,
    choice: Choice,
    _bias_owner: Option<Arc<CudaSlice<bf16>>>,
    bias_binding: Option<u64>,
    output_f32: bool,
    row_invariant: bool,
}
// Published descriptors are immutable; mutation requires exclusive Arc ownership.
unsafe impl Send for Plan {}
unsafe impl Sync for Plan {}
impl Drop for Plan {
    fn drop(&mut self) {
        drop_result(self.context.bind_to_thread());
        unsafe {
            for layout in [self.a, self.b, self.c] {
                if !layout.is_null() {
                    drop_result(check(
                        hipblasLtMatrixLayoutDestroy(layout),
                        "hipblasLtMatrixLayoutDestroy",
                    ));
                }
            }
            if !self.desc.is_null() {
                drop_result(check(
                    hipblasLtMatmulDescDestroy(self.desc),
                    "hipblasLtMatmulDescDestroy",
                ));
            }
            if !self.preference.is_null() {
                drop_result(check(
                    hipblasLtMatmulPreferenceDestroy(self.preference),
                    "hipblasLtMatmulPreferenceDestroy",
                ));
            }
        }
    }
}

struct Handles {
    handle: Handle,
    lt: Handle,
    stream: Arc<CudaStream>,
}
// Blas alone submits library calls; graph references retain ownership for destruction.
unsafe impl Send for Handles {}
unsafe impl Sync for Handles {}
impl Drop for Handles {
    fn drop(&mut self) {
        drop_result(self.stream.synchronize());
        unsafe {
            if !self.lt.is_null() {
                drop_result(check(hipblasLtDestroy(self.lt), "hipblasLtDestroy"));
            }
            if !self.handle.is_null() {
                drop_result(check(hipblasDestroy(self.handle), "hipblasDestroy"));
            }
        }
    }
}

fn row_family_gemm_ex_eligible(arch: &str, padded: bool) -> bool {
    arch == "gfx1151" && !padded
}

fn row_family_gemm_ex_dispatch(gemm_ex: bool, padded: bool, alpha: f32, beta: f32) -> bool {
    gemm_ex && !padded && alpha == 1.0 && beta == 0.0
}

#[derive(Clone, Copy)]
enum RowFamily {
    Library { algorithm: Algorithm, index: i32 },
    Wmma,
}

#[derive(Clone, Copy)]
struct SolutionMetrics {
    waves: f64,
    reduction: usize,
    stagger_u: usize,
}

fn positive_compute_units(raw: i32) -> Result<usize> {
    usize::try_from(raw)
        .ok()
        .filter(|&n| n > 0)
        .context("HIP device compute_units must be positive")
}

fn parse_stagger_u(sol: &str) -> usize {
    sol.split('_')
        .find_map(|tok| tok.strip_prefix("SU").and_then(|v| v.parse().ok()))
        .unwrap_or(0)
}

type Binding = (LinearShape, Option<u64>, LinearBiasMode);
type PitchedBinding = (usize, usize, usize, usize);
type InvariantFamilyKey = (usize, usize, usize, Option<LinearBiasMode>);

fn checked_dims(rows: usize, output: usize, input: usize) -> Result<()> {
    ensure!(
        rows > 0
            && output > 0
            && input > 0
            && [rows, output, input]
                .iter()
                .all(|&n| n <= i32::MAX as usize),
        "HIP linear dimensions out of i32 range: [{rows}, {output}, {input}]"
    );
    Ok(())
}

/// Prepared projections for one geometry. The handle, stream and physical workspace stay in Blas.
#[derive(Default)]
pub(crate) struct ProjectionPlans {
    plans: RefCell<BTreeMap<Binding, Arc<Plan>>>,
    row_families: RefCell<BTreeMap<(usize, usize), RowFamily>>,
    family_plans: RefCell<BTreeMap<LinearShape, Option<Arc<Plan>>>>,
    limit: std::cell::Cell<usize>,
}

impl Blas {
    pub(crate) fn exchange_projections(&self, plans: &ProjectionPlans) {
        self.plans.swap(&plans.plans);
        self.row_families.swap(&plans.row_families);
        self.family_plans.swap(&plans.family_plans);
        self.workspace_limit.swap(&plans.limit);
    }

    pub(crate) fn empty_projections(limit: usize) -> ProjectionPlans {
        ProjectionPlans {
            limit: std::cell::Cell::new(limit),
            ..Default::default()
        }
    }
}

pub struct Blas {
    workspace_limit: std::cell::Cell<usize>,
    stream: Arc<CudaStream>,
    handles: Arc<Handles>,
    identity: Identity,
    workspace: RefCell<CudaSlice<u8>>,
    skinny: Option<CudaFunction>,
    row_invariant: Option<CudaFunction>,
    row_invariant_128: Option<CudaFunction>,
    row_invariant_64_bk64: Option<CudaFunction>,
    row_invariant_64x128_bk64_pad: Option<CudaFunction>,
    row_invariant_128x64_bk64_pad: Option<CudaFunction>,
    row_invariant_pitched: Option<CudaFunction>,
    row_repeat_bit_equal: Option<CudaFunction>,
    bias_add: Option<CudaFunction>,
    rounded_output: RefCell<Option<CudaSlice<f32>>>,
    fp8: Option<crate::backend::gpu::ops::linear::Fp8Ops>,
    invariant_rows: usize,
    plans: RefCell<BTreeMap<Binding, Arc<Plan>>>,
    pitched_b: RefCell<BTreeMap<PitchedBinding, Arc<Plan>>>,
    row_families: RefCell<BTreeMap<(usize, usize), RowFamily>>,
    family_plans: RefCell<BTreeMap<LinearShape, Option<Arc<Plan>>>>,
    row_family_gemm_ex: RefCell<BTreeMap<LinearShape, bool>>,
    invariant_families: RefCell<BTreeMap<InvariantFamilyKey, RowFamily>>,
    runtime: Option<std::path::PathBuf>,
}
impl Blas {
    pub(crate) fn is_not_supported(error: &anyhow::Error) -> bool {
        error
            .downcast_ref::<HipBlasStatus>()
            .is_some_and(|e| e.status == HIPBLAS_STATUS_NOT_SUPPORTED)
    }

    /// Names the runtime directory this `Blas` keeps its records under.
    pub fn set_runtime(&mut self, runtime: &std::path::Path) {
        self.runtime = Some(runtime.to_path_buf());
    }

    /// The runtime directory this `Blas` keeps its records under, when one was named.
    pub(crate) fn runtime(&self) -> Option<&std::path::Path> {
        self.runtime.as_deref()
    }

    pub fn new(stream: Arc<CudaStream>) -> Result<Self> {
        stream.context().bind_to_thread()?;
        let p = &stream.context().properties;
        let identity = Identity {
            backend: "hip".into(),
            architecture: stream.context().architecture().into(),
            device_uuid: p.uuid.iter().map(|b| format!("{b:02x}")).collect(),
            driver: p.driver_version,
            runtime: p.runtime_version,
            library: 0,
            revision: String::new(),
            binary: crate::backend::gpu::calibrate::binary_key()?.to_owned(),
        };
        let workspace = stream.alloc_zeros(4 * 1024 * 1024)?;
        let (
            skinny,
            row_invariant,
            row_invariant_128,
            row_invariant_64_bk64,
            row_invariant_64x128_bk64_pad,
            row_invariant_128x64_bk64_pad,
            row_invariant_pitched,
            row_repeat_bit_equal,
        ) = if stream.context().supports_wmma() {
            let module = crate::backend::gpu::cubin::module(stream.context(), "gemm_skinny")?;
            let function = module.load_function("gemm_skinny_bf16")?;
            ensure!(
                function.max_threads_per_block()? >= 128
                    && p.shared_bytes >= 8192
                    && function.occupancy_max_active_blocks_per_multiprocessor(128, 0, None)? > 0,
                "HIP BF16 WMMA requires 128 threads and 8192 bytes resident LDS"
            );
            let invariant = module.load_function("gemm_bf16_row_invariant")?;
            ensure!(
                invariant.max_threads_per_block()? >= 128
                    && invariant.local_size_bytes()? == 0
                    && invariant.shared_size_bytes()? <= p.shared_bytes
                    && invariant.occupancy_max_active_blocks_per_multiprocessor(128, 0, None)? > 0,
                "HIP row-invariant BF16 WMMA requires 128 threads, zero local spills and resident LDS"
            );
            let qualify_tile = |name: &str, threads: u32| -> Result<Option<CudaFunction>> {
                let f = module.load_function(name)?;
                let ok = f.max_threads_per_block()? >= i32::try_from(threads)?
                    && f.local_size_bytes()? == 0
                    && f.shared_size_bytes()? <= p.shared_bytes
                    && f.occupancy_max_active_blocks_per_multiprocessor(threads, 0, None)? > 0;
                Ok(ok.then_some(f))
            };
            (
                Some(function),
                Some(invariant),
                qualify_tile("gemm_bf16_row_invariant_128", 256)?,
                qualify_tile("gemm_bf16_row_invariant_64_bk64", 128)?,
                qualify_tile("gemm_bf16_row_invariant_64x128_bk64_pad", 128)?,
                qualify_tile("gemm_bf16_row_invariant_128x64_bk64_pad", 256)?,
                (identity.architecture == "gfx1151")
                    .then(|| {
                        qualify_tile("gemm_bf16_row_invariant_pitched", 256)?
                            .context("pitched WMMA resource qualification")
                    })
                    .transpose()?,
                (identity.architecture == "gfx1151")
                    .then(|| qualify_tile("row_repeat_bit_equal_bf16", 256)?.context("comparator"))
                    .transpose()?,
            )
        } else {
            (None, None, None, None, None, None, None, None)
        };
        let mut result = Self {
            handles: Arc::new(Handles {
                stream: stream.clone(),
                handle: std::ptr::null_mut(),
                lt: std::ptr::null_mut(),
            }),
            stream,
            identity,
            workspace_limit: std::cell::Cell::new(workspace.len()),
            workspace: RefCell::new(workspace),
            skinny,
            row_invariant,
            row_invariant_128,
            row_invariant_64_bk64,
            row_invariant_64x128_bk64_pad,
            row_invariant_128x64_bk64_pad,
            row_invariant_pitched,
            row_repeat_bit_equal,
            bias_add: None,
            rounded_output: RefCell::new(None),
            fp8: None,
            invariant_rows: 0,
            plans: RefCell::new(BTreeMap::new()),
            pitched_b: RefCell::new(BTreeMap::new()),
            row_families: RefCell::new(BTreeMap::new()),
            family_plans: RefCell::new(BTreeMap::new()),
            row_family_gemm_ex: RefCell::new(BTreeMap::new()),
            invariant_families: RefCell::new(BTreeMap::new()),
            runtime: None,
        };
        let handles =
            Arc::get_mut(&mut result.handles).context("HIP library handles already shared")?;
        unsafe {
            check(hipblasCreate(&mut handles.handle), "hipblasCreate")?;
            check(
                hipblasSetStream(handles.handle, result.stream.raw()),
                "hipblasSetStream",
            )?;
            check(hipblasLtCreate(&mut handles.lt), "hipblasLtCreate")?;
            check(
                hipblasLtGetVersion(handles.lt, &mut result.identity.library),
                "hipblasLtGetVersion",
            )?;
            let mut revision = [0i8; 128];
            check(
                hipblasLtGetGitRevision(handles.lt, revision.as_mut_ptr()),
                "hipblasLtGetGitRevision",
            )?;
            result.identity.revision = CStr::from_ptr(revision.as_ptr()).to_str()?.into();
        }
        ensure!(result.identity.library > 0, "hipBLASLt version is invalid");
        result.stream.register(&result.handles);
        Ok(result)
    }

    pub fn identity(&self) -> &Identity {
        &self.identity
    }

    pub(crate) fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    pub(crate) fn enable_fp8(
        &mut self,
        context: &Arc<crate::backend::gpu::CudaContext>,
    ) -> Result<()> {
        ensure!(self.fp8.is_none(), "FP8 operators already bound");
        ensure!(
            Arc::ptr_eq(context, self.stream.context()),
            "FP8 context differs from HIP BLAS"
        );
        self.fp8 = Some(crate::backend::gpu::ops::linear::Fp8Ops::new(context)?);
        Ok(())
    }

    pub(crate) fn fp8_ops(&self) -> Result<&crate::backend::gpu::ops::linear::Fp8Ops> {
        self.fp8.as_ref().context("FP8 operators not bound")
    }

    pub fn prepare_choice(
        &self,
        shape: LinearShape,
        bias: Option<Arc<CudaSlice<bf16>>>,
        frozen: Option<&Choice>,
    ) -> Result<Choice> {
        if let Some(bias) = &bias {
            bias.check_stream(&self.stream)?;
            ensure!(bias.len() == shape.output, "HIP BF16 bias width mismatch");
        }
        let pointer = bias.as_ref().map(|b| b.device_ptr(&self.stream).0);
        self.prepare_binding(
            shape,
            pointer,
            bias,
            LinearBiasMode::BeforeOutputRound,
            frozen,
        )
    }

    fn prepare_binding(
        &self,
        shape: LinearShape,
        bias: Option<u64>,
        owner: Option<Arc<CudaSlice<bf16>>>,
        rounding: LinearBiasMode,
        frozen: Option<&Choice>,
    ) -> Result<Choice> {
        self.stream.require_eager("library plan preparation")?;
        self.stream.context().bind_to_thread()?;
        checked_dims(shape.rows, shape.output, shape.input)?;
        if let Some(frozen) = frozen {
            ensure!(
                frozen.identity == self.identity
                    && frozen.shape == shape
                    && frozen.bias == bias.is_some(),
                "HIP frozen algorithm identity/shape/epilogue mismatch"
            );
            self.validate_choice(frozen)?;
        }
        let key = (shape, bias, rounding);
        if let Some(plan) = self.plans.borrow().get(&key) {
            if let Some(frozen) = frozen {
                ensure!(
                    &plan.choice == frozen,
                    "HIP frozen choice differs from prepared plan"
                );
            }
            return Ok(plan.choice.clone());
        }
        let mut plan = self.empty_lt_plan(shape);
        plan.choice.bias = bias.is_some();
        plan.choice.implementation = frozen.map_or(Implementation::Library, |c| c.implementation);
        plan.choice.setup_median_ms = frozen.and_then(|c| c.setup_median_ms);
        plan._bias_owner = owner;
        plan.bias_binding = bias.filter(|_| rounding == LinearBiasMode::BeforeOutputRound);
        plan.output_f32 = bias.is_some() && rounding == LinearBiasMode::AfterOutputRound;
        let frozen_library_gemm_ex = frozen.is_some_and(|c| {
            !c.bias && c.implementation == Implementation::Library && c.algorithm.is_none()
        });
        if !plan.output_f32 && (shape.rows > 1 || bias.is_some()) && !frozen_library_gemm_ex {
            self.prepare_lt(&mut plan, frozen)?;
        }
        if let Some(frozen) = frozen {
            ensure!(
                &plan.choice == frozen,
                "HIP rebound algorithm/workspace differs from frozen choice"
            );
        }
        let choice = plan.choice.clone();
        self.plans.borrow_mut().insert(key, Arc::new(plan));
        Ok(choice)
    }

    fn prepare_lt(&self, plan: &mut Plan, frozen: Option<&Choice>) -> Result<()> {
        self.prepare_lt_plan(plan, plan.choice.shape.input, 0, &[0.0], frozen)
    }

    fn prepare_lt_plan(
        &self,
        plan: &mut Plan,
        b_ld: usize,
        candidate_rank: usize,
        check_betas: &[f32],
        frozen: Option<&Choice>,
    ) -> Result<()> {
        let s = plan.choice.shape;
        ensure!(
            b_ld >= s.input && b_ld <= i32::MAX as usize && !check_betas.is_empty(),
            "HIP BLAS Lt invalid b_ld={b_ld} for input={}",
            s.input
        );
        let current_workspace = self.workspace_bytes();
        self.init_lt_descriptors(plan, b_ld, current_workspace)?;
        unsafe {
            let mut candidates = [Heuristic::default(); 64];
            let mut count = 0;
            check(
                hipblasLtMatmulAlgoGetHeuristic(
                    self.handles.lt,
                    plan.desc,
                    plan.a,
                    plan.b,
                    plan.c,
                    plan.c,
                    plan.preference,
                    candidates.len() as i32,
                    candidates.as_mut_ptr(),
                    &mut count,
                ),
                "hipblasLtMatmulAlgoGetHeuristic",
            )?;
            ensure!(
                (1..=candidates.len() as i32).contains(&count),
                "hipBLASLt heuristic returned invalid candidate count {count}"
            );
            let mut choices = Vec::new();
            for candidate in &mut candidates[..count as usize] {
                if candidate.status != 0 {
                    continue;
                }
                let index = ff_hip_lt_index(&mut candidate.algorithm);
                ensure!(
                    index >= 0,
                    "hipBLASLt heuristic algorithm has no stable index"
                );
                choices.push((index, *candidate));
            }
            plan.algo_count = choices.len();
            let (index, selected) = if let Some(frozen) = frozen {
                let index = frozen
                    .algorithm
                    .context("HIP multirow frozen choice lacks algorithm index")?;
                let matches: Vec<_> = choices.iter().filter(|(id, _)| *id == index).collect();
                ensure!(
                    matches.len() == 1,
                    "HIP frozen algorithm index {index} has {} heuristic matches",
                    matches.len()
                );
                *matches[0]
            } else {
                *choices.get(candidate_rank).with_context(|| {
                    format!(
                        "hipBLASLt heuristic rank {candidate_rank} missing from {} candidates",
                        choices.len()
                    )
                })?
            };
            plan.waves = if selected.waves > 0.0 {
                selected.waves
            } else {
                self.solution_metrics(s, &selected.algorithm)?.waves as f32
            };
            let mut algorithm = selected.algorithm;
            let mut required = 0usize;
            for &beta in check_betas {
                let mut one = 0usize;
                check(
                    ff_hip_lt_supported(
                        self.handles.lt,
                        plan.desc,
                        plan.a,
                        plan.b,
                        plan.c,
                        beta,
                        &mut algorithm,
                        &mut one,
                    ),
                    "hipBLASLt algorithm support query",
                )?;
                required = required.max(one);
            }
            ensure!(
                required <= current_workspace,
                "HIP algorithm {index} workspace {required} exceeds allocation {current_workspace}"
            );
            plan.algorithm = algorithm;
            plan.choice.algorithm = Some(index);
            plan.choice.workspace = required;
        }
        Ok(())
    }

    pub fn linear_with_bias(
        &self,
        shape: LinearShape,
        bias: Option<&CudaSlice<bf16>>,
        weight: &impl DevicePtr<bf16>,
        input: &impl DevicePtr<bf16>,
        output: &mut impl DevicePtrMut<bf16>,
    ) -> Result<()> {
        if let Some(bias) = bias {
            bias.check_stream(&self.stream)?;
        }
        let binding = LinearShape {
            rows: if bias.is_none() && (1..=self.invariant_rows).contains(&shape.rows) {
                1
            } else {
                shape.rows
            },
            ..shape
        };
        let key = (
            binding,
            bias.map(|b| b.device_ptr(&self.stream).0),
            LinearBiasMode::BeforeOutputRound,
        );
        let plans = self.plans.borrow();
        let plan = plans
            .get(&key)
            .context("HIP linear shape/bias binding not prepared")?;
        if plan.choice.implementation == Implementation::Wmma {
            return self.wmma((shape, shape.input), bias, weight, input, output);
        }
        ensure!(
            weight.len()
                == shape
                    .output
                    .checked_mul(shape.input)
                    .context("HIP weight extent overflow")?
                && input.len()
                    == shape
                        .rows
                        .checked_mul(shape.input)
                        .context("HIP input extent overflow")?
                && output.len()
                    == shape
                        .rows
                        .checked_mul(shape.output)
                        .context("HIP output extent overflow")?,
            "HIP linear storage shape mismatch"
        );
        self.stream.context().bind_to_thread()?;
        weight.check_stream(&self.stream)?;
        input.check_stream(&self.stream)?;
        output.check_stream(&self.stream)?;
        let (a, _a) = weight.device_ptr(&self.stream);
        let (b, _b) = input.device_ptr(&self.stream);
        let (c, _c) = output.device_ptr_mut(&self.stream);
        self.library_raw(plan, shape, [a, b, c])
    }

    fn library_raw(&self, plan: &Arc<Plan>, shape: LinearShape, pointers: [u64; 3]) -> Result<()> {
        if plan.desc.is_null()
            && !plan.choice.bias
            && !plan.output_f32
            && (2..=self.invariant_rows).contains(&shape.rows)
        {
            for row in 0..shape.rows {
                self.library_raw(
                    plan,
                    LinearShape { rows: 1, ..shape },
                    [
                        pointers[0],
                        pointers[1] + (row * shape.input * size_of::<bf16>()) as u64,
                        pointers[2] + (row * shape.output * size_of::<bf16>()) as u64,
                    ],
                )?;
            }
            return Ok(());
        }
        self.stream.context().bind_to_thread()?;
        self.stream.retain(plan);
        let [a, b, c] = pointers;
        let (alpha, beta) = (1f32, 0f32);
        unsafe {
            if plan.desc.is_null() {
                self.bf16_gemm(
                    shape,
                    [a, b, c],
                    [shape.input, shape.input, shape.output],
                    None,
                    plan.output_f32,
                )?;
            } else {
                let workspace_owner = self.workspace.borrow();
                ensure!(
                    plan.choice.workspace <= workspace_owner.len(),
                    "HIP Lt workspace not bound: need={} have={}",
                    plan.choice.workspace,
                    workspace_owner.len()
                );
                let (workspace, _work) = workspace_owner.device_ptr(&self.stream);
                check(
                    hipblasLtMatmul(
                        self.handles.lt,
                        plan.desc,
                        (&alpha as *const f32).cast(),
                        a as *const c_void,
                        plan.a,
                        b as *const c_void,
                        plan.b,
                        (&beta as *const f32).cast(),
                        c as *const c_void,
                        plan.c,
                        c as Handle,
                        plan.c,
                        &plan.algorithm,
                        workspace as Handle,
                        self.workspace_bytes(),
                        self.stream.raw(),
                    ),
                    "hipblasLtMatmul",
                )?;
            }
        }
        Ok(())
    }

    pub(crate) fn linear_f32(
        &self,
        weight: crate::backend::gpu::contracts::Tensor<f32, 2>,
        x: crate::backend::gpu::contracts::Tensor<f32, 2>,
        y: &mut crate::backend::gpu::contracts::TensorMut<f32, 2>,
    ) -> Result<()> {
        use crate::backend::gpu::contracts::no_overlap;
        weight.validate()?;
        x.validate()?;
        y.0.validate()?;
        let [rows, input] = x.shape;
        let output = weight.shape[0];
        ensure!(
            [rows, input, output]
                .into_iter()
                .all(|n| n > 0 && n <= i32::MAX as u32)
                && weight.shape == [output, input]
                && weight.stride == [u64::from(input), 1]
                && x.stride == [u64::from(input), 1]
                && y.0.shape == [rows, output]
                && y.0.stride == [u64::from(output), 1],
            "HIP FP32 linear requires dense [output,input] x [rows,input] -> [rows,output]"
        );
        no_overlap(&weight, &y.0, "weight", "output")?;
        no_overlap(&x, &y.0, "input", "output")?;
        self.stream.context().bind_to_thread()?;
        self.stream.retain(&self.handles);
        let (alpha, beta) = (1f32, 0f32);
        unsafe {
            check(
                hipblasGemmEx(
                    self.handles.handle,
                    112,
                    111,
                    output as i32,
                    rows as i32,
                    input as i32,
                    (&alpha as *const f32).cast(),
                    weight.ptr as *const c_void,
                    0,
                    input as i32,
                    x.ptr as *const c_void,
                    0,
                    input as i32,
                    (&beta as *const f32).cast(),
                    y.0.ptr as Handle,
                    0,
                    output as i32,
                    2,
                    160,
                ),
                "hipblasGemmEx FP32 linear",
            )?;
        }
        Ok(())
    }

    /// `y = x weight^T + beta y` over `batches` of `pixels` rows. The activation batch stride
    /// may exceed `pixels * input` (the stride-1 pad gap is `2 * input`).
    /// # Safety
    /// Pointers cover the strided matrices.
    /// Their allocations and ordering remain valid until the stream completes.
    pub(crate) unsafe fn linear_f32_strided_batch(
        &self,
        weight: crate::backend::gpu::contracts::Tensor<f32, 2>,
        (x, x_stride): (u64, i64),
        (y, y_stride): (u64, i64),
        (batches, pixels): (u32, u32),
        beta: f32,
    ) -> Result<()> {
        weight.validate()?;
        let output = weight.shape[0];
        let input = weight.shape[1];
        ensure!(
            batches > 0
                && pixels > 0
                && output > 0
                && input > 0
                && batches <= i32::MAX as u32
                && pixels <= i32::MAX as u32
                && output <= i32::MAX as u32
                && input <= i32::MAX as u32
                && weight.stride == [u64::from(input), 1]
                && x != 0
                && y != 0
                && x % 4 == 0
                && y % 4 == 0
                && x_stride > 0
                && y_stride > 0
                && beta.is_finite(),
            "strided F32 linear layout"
        );
        let dense_x = i64::from(pixels) * i64::from(input);
        let dense_y = i64::from(pixels) * i64::from(output);
        ensure!(
            x_stride >= dense_x && y_stride == dense_y,
            "strided F32 linear batch pitch"
        );
        let dense_x_elems = u64::try_from(dense_x)?;
        let x_bytes = u64::from(batches - 1)
            .checked_mul(u64::try_from(x_stride)?)
            .and_then(|lead| lead.checked_add(dense_x_elems))
            .and_then(|elems| elems.checked_mul(size_of::<f32>() as u64))
            .context("strided F32 activation span overflow")?;
        let y_bytes = u64::from(batches)
            .checked_mul(u64::try_from(y_stride)?)
            .and_then(|elems| elems.checked_mul(size_of::<f32>() as u64))
            .context("strided F32 output span overflow")?;
        ensure!(
            crate::backend::gpu::contracts::spans_disjoint(
                weight.ptr,
                weight.span_bytes,
                y,
                y_bytes
            )?,
            "strided F32 weight overlaps output"
        );
        ensure!(
            crate::backend::gpu::contracts::spans_disjoint(x, x_bytes, y, y_bytes)?,
            "strided F32 activation overlaps output"
        );
        self.stream.context().bind_to_thread()?;
        self.stream.retain(&self.handles);
        let alpha = 1f32;
        unsafe {
            check(
                hipblasGemmStridedBatchedEx(
                    self.handles.handle,
                    112,
                    111,
                    output as i32,
                    pixels as i32,
                    input as i32,
                    (&alpha as *const f32).cast(),
                    weight.ptr as *const c_void,
                    0,
                    input as i32,
                    0,
                    x as *const c_void,
                    0,
                    input as i32,
                    x_stride,
                    (&beta as *const f32).cast(),
                    y as Handle,
                    0,
                    output as i32,
                    y_stride,
                    batches as i32,
                    2,
                    160,
                ),
                "hipblasGemmStridedBatchedEx FP32 linear",
            )?;
        }
        Ok(())
    }

    /// BF16 operands, BF16 or F32 output, FP32 accumulation, W transpose, alpha=1 and beta=0.
    /// # Safety
    /// Pointers cover the strided matrices, or `batch` device pointer arrays.
    /// Their allocations and ordering remain valid until the stream completes.
    pub(crate) unsafe fn bf16_gemm(
        &self,
        shape: LinearShape,
        pointers: [u64; 3],
        strides: [usize; 3],
        batch: Option<usize>,
        output_f32: bool,
    ) -> Result<()> {
        unsafe { self.bf16_gemm_scaled(shape, pointers, strides, [1.0, 0.0], batch, output_f32) }
    }

    unsafe fn bf16_gemm_scaled(
        &self,
        shape: LinearShape,
        pointers: [u64; 3],
        strides: [usize; 3],
        scale: [f32; 2],
        batch: Option<usize>,
        output_f32: bool,
    ) -> Result<()> {
        ensure!(
            [shape.rows, shape.output, shape.input]
                .into_iter()
                .chain(strides)
                .all(|n| n > 0 && n <= i32::MAX as usize)
                && strides[0] >= shape.input
                && strides[1] >= shape.input
                && strides[2] >= shape.output
                && pointers
                    .iter()
                    .all(|p| *p != 0 && p.is_multiple_of(if batch.is_some() { 8 } else { 2 }))
                && batch.is_none_or(|n| n > 0 && n <= i32::MAX as usize)
                && scale[0].is_finite()
                && scale[1].is_finite(),
            "HIP BF16 GEMM shape, stride, scale, pointer or batch extent is invalid"
        );
        ensure!(
            !output_f32 || pointers[2].is_multiple_of(4),
            "HIP F32 GEMM output alignment is invalid"
        );
        self.stream.context().bind_to_thread()?;
        self.stream.retain(&self.handles);
        let [alpha, beta] = scale;
        let [a, b, c] = pointers;
        let [lda, ldb, ldc] = strides.map(|n| n as i32);
        unsafe {
            if let Some(batch) = batch {
                check(
                    hipblasGemmBatchedEx(
                        self.handles.handle,
                        112,
                        111,
                        shape.output as i32,
                        shape.rows as i32,
                        shape.input as i32,
                        (&alpha as *const f32).cast(),
                        a as *const *const c_void,
                        14,
                        lda,
                        b as *const *const c_void,
                        14,
                        ldb,
                        (&beta as *const f32).cast(),
                        c as *mut Handle,
                        if output_f32 { 0 } else { 14 },
                        ldc,
                        batch as i32,
                        2,
                        160,
                    ),
                    "hipblasGemmBatchedEx",
                )?;
            } else {
                check(
                    hipblasGemmEx(
                        self.handles.handle,
                        112,
                        111,
                        shape.output as i32,
                        shape.rows as i32,
                        shape.input as i32,
                        (&alpha as *const f32).cast(),
                        a as *const c_void,
                        14,
                        lda,
                        b as *const c_void,
                        14,
                        ldb,
                        (&beta as *const f32).cast(),
                        c as Handle,
                        if output_f32 { 0 } else { 14 },
                        ldc,
                        2,
                        160,
                    ),
                    "hipblasGemmEx",
                )?;
            }
        }
        Ok(())
    }

    fn validate_choice(&self, choice: &Choice) -> Result<()> {
        if choice.implementation == Implementation::Wmma {
            self.stream.context().require_wmma()?;
            ensure!(
                self.wmma_candidate(choice.shape) && choice.setup_median_ms.is_some(),
                "HIP WMMA choice lacks supported shape or setup trials"
            );
        }
        if let Some(times) = choice.setup_median_ms {
            ensure!(
                self.wmma_candidate(choice.shape)
                    && times.iter().all(|t| t.is_finite() && *t > 0.0)
                    && choice.implementation
                        == if times[1] < times[0] {
                            Implementation::Wmma
                        } else {
                            Implementation::Library
                        },
                "HIP linear setup candidate times/winner mismatch"
            );
        }
        Ok(())
    }

    pub fn wmma_candidate(&self, shape: LinearShape) -> bool {
        self.skinny.is_some()
            && (1..=16).contains(&shape.rows)
            && shape.input > 0
            && shape.output > 0
            && shape.input <= i32::MAX as usize - 127
            && shape.output <= i32::MAX as usize - 15
    }

    pub fn wmma(
        &self,
        layout: (LinearShape, usize),
        bias: Option<&CudaSlice<bf16>>,
        weight: &impl DevicePtr<bf16>,
        input: &impl DevicePtr<bf16>,
        output: &mut impl DevicePtrMut<bf16>,
    ) -> Result<()> {
        self.stream.context().require_wmma()?;
        let (shape, stride) = layout;
        ensure!(
            self.wmma_candidate(shape) && stride >= shape.input,
            "HIP WMMA shape/stride unsupported"
        );
        let required = (shape.output - 1)
            .checked_mul(stride)
            .and_then(|n| n.checked_add(shape.input))
            .context("HIP WMMA weight extent overflow")?;
        ensure!(
            weight.len() >= required
                && input.len() == shape.rows * shape.input
                && output.len() == shape.rows * shape.output,
            "HIP WMMA storage extent mismatch"
        );
        weight.check_stream(&self.stream)?;
        input.check_stream(&self.stream)?;
        output.check_stream(&self.stream)?;
        let bias_ptr = if let Some(bias) = bias {
            bias.check_stream(&self.stream)?;
            ensure!(bias.len() == shape.output, "HIP WMMA bias width mismatch");
            bias.device_ptr(&self.stream).0
        } else {
            0
        };
        let (w, _w) = weight.device_ptr(&self.stream);
        let (x, _x) = input.device_ptr(&self.stream);
        let (y, _y) = output.device_ptr_mut(&self.stream);
        self.wmma_raw(shape, stride, [w, x, y, bias_ptr])
    }

    fn wmma_raw(&self, shape: LinearShape, stride: usize, pointers: [u64; 4]) -> Result<()> {
        let function = self
            .skinny
            .as_ref()
            .context("HIP WMMA function not bound")?;
        let [w, x, y, bias_ptr] = pointers;
        unsafe {
            self.stream
                .launch_builder(function)
                .arg(&w)
                .arg(&x)
                .arg(&y)
                .arg(&bias_ptr)
                .arg(&(shape.output as i32))
                .arg(&(shape.input as i32))
                .arg(&(stride as u64))
                .arg(&(shape.rows as i32))
                .launch(crate::backend::gpu::ops::common::grid(
                    shape.output.div_ceil(16),
                    128,
                ))?;
        }
        Ok(())
    }

    pub(crate) fn prepare_fixed(&self, rows: u32, output: u32, input: u32) -> Result<()> {
        let canonical = LinearShape {
            rows: if (1..=self.invariant_rows).contains(&(rows as usize)) {
                1
            } else {
                rows as usize
            },
            output: output as usize,
            input: input as usize,
        };
        if let Some(runtime) = self.runtime.as_deref()
            && Self::dense_shape_eligible(canonical)
        {
            return self.prepare_fixed_dense(canonical, runtime);
        }
        self.prepare_choice(canonical, None, None)?;
        Ok(())
    }

    pub(crate) fn prepare_request_fixed(&self, rows: u32, output: u32, input: u32) -> Result<()> {
        self.prepare_fixed(rows, output, input)
    }

    const fn dense_shape_eligible(shape: LinearShape) -> bool {
        shape.rows >= 256 && shape.output >= 1024 && shape.input >= 1024
    }

    fn dense_row_invariant_eligible(&self, shape: LinearShape) -> Result<bool> {
        if self.row_invariant_64_bk64.is_none()
            || shape.rows < 64
            || shape.output < 256
            || shape.input < 2048
        {
            return Ok(false);
        }
        let [max_gx, max_gy, _] = crate::backend::gpu::max_grid_dim(self.stream.context())?;
        Ok(shape.output.div_ceil(64) <= max_gx as usize
            && shape.rows.div_ceil(64) <= max_gy as usize)
    }

    fn build_lt_algo_plan(
        &self,
        shape: LinearShape,
        workspace: usize,
        mut algorithm: Algorithm,
        index: i32,
    ) -> Result<Plan> {
        let mut plan = self.configure_lt_plan(shape, None, false);
        self.init_lt_descriptors(&mut plan, shape.input, workspace)?;
        let mut required = 0usize;
        unsafe {
            check(
                ff_hip_lt_supported(
                    self.handles.lt,
                    plan.desc,
                    plan.a,
                    plan.b,
                    plan.c,
                    0.0,
                    &mut algorithm,
                    &mut required,
                ),
                "hipBLASLt fixed algorithm support query",
            )?;
        }
        ensure!(
            required <= workspace,
            "HIP algorithm {index} workspace {required} exceeds allocation {workspace}"
        );
        plan.waves = self.solution_metrics(shape, &algorithm)?.waves as f32;
        plan.algorithm = algorithm;
        plan.choice.algorithm = Some(index);
        plan.choice.workspace = required;
        Ok(plan)
    }

    fn fill_tiled_bf16_ptr(&self, seed_dev: &CudaSlice<bf16>, dst: u64, len: usize) -> Result<()> {
        ensure!(!seed_dev.is_empty() || len == 0, "empty HIP tile seed");
        let (src, _gs) = seed_dev.device_ptr(&self.stream);
        let mut copied = seed_dev.len().min(len);
        unsafe {
            self.stream
                .copy_raw(dst, src, copied * size_of::<bf16>(), 3)?;
            while copied < len {
                let n = copied.min(len - copied);
                self.stream.copy_raw(
                    dst + (copied * size_of::<bf16>()) as u64,
                    dst,
                    n * size_of::<bf16>(),
                    3,
                )?;
                copied += n;
            }
        }
        Ok(())
    }

    fn fill_tiled_bf16(&self, seed_dev: &CudaSlice<bf16>, len: usize) -> Result<CudaSlice<bf16>> {
        let mut out = unsafe { self.stream.alloc::<bf16>(len)? };
        let (dst, _gd) = out.device_ptr_mut(&self.stream);
        self.fill_tiled_bf16_ptr(seed_dev, dst, len)?;
        Ok(out)
    }

    fn launch_dense_candidate(
        &self,
        shape: LinearShape,
        backend: DenseBackend,
        lt_plan: Option<&Arc<Plan>>,
        ptrs: [u64; 3],
    ) -> Result<()> {
        match backend {
            DenseBackend::Lt(_) => {
                let plan = lt_plan.context("HIP Lt trial plan missing")?;
                self.launch_lt_plan(plan, ptrs, 1.0, 0.0)
            }
            DenseBackend::GemmEx => unsafe {
                self.bf16_gemm(
                    shape,
                    ptrs,
                    [shape.input, shape.input, shape.output],
                    None,
                    false,
                )
            },
            DenseBackend::RowInvariant => {
                self.launch_row_invariant_wmma([shape, shape], ptrs, [1.0, 0.0], 0, 0, None)
            }
        }
    }

    fn verify_dense_output(
        shape: LinearShape,
        ref_host: &[bf16],
        got_host: &[bf16],
        samples: &[(usize, usize, f64, f64)],
        label: &str,
    ) -> Result<()> {
        ensure!(
            got_host.len() == ref_host.len() && !got_host.is_empty(),
            "HIP dense setup {label} extent mismatch"
        );
        let bound = crate::backend::gpu::bf16_chain_bound(1, &[shape.input]);
        for &(r, o, exact, l1) in samples {
            let got = got_host[r * shape.output + o].to_f32();
            ensure!(got.is_finite(), "HIP dense setup {label} nonfinite sample");
            let bits = bf16::from_f32(got).to_bits();
            let below = f64::from(bf16::from_bits(bits.saturating_sub(1)).to_f32());
            let above = f64::from(bf16::from_bits(bits.saturating_add(1)).to_f32());
            let half_step = 0.5 * (above - below).max(0.0);
            let dist = ((exact - f64::from(got)).abs() - half_step).max(0.0);
            ensure!(
                dist <= bound * l1 + 1e-6,
                "HIP dense setup {label} ({r},{o}) dist={dist} exceeds bound={} (got={got} exact={exact})",
                bound * l1
            );
        }
        let global_slop = 4.0 * bound * (shape.input as f64).sqrt() + 0.05;
        for (idx, (&g, &rf)) in got_host.iter().zip(ref_host).enumerate() {
            let (gf, rff) = (f64::from(g.to_f32()), f64::from(rf.to_f32()));
            ensure!(gf.is_finite(), "HIP dense setup {label} nonfinite at {idx}");
            let limit = 4.0 * bound * rff.abs() + global_slop;
            ensure!(
                (gf - rff).abs() <= limit,
                "HIP dense setup {label} diverged at {idx}: got={gf} ref={rff} limit={limit}"
            );
        }
        Ok(())
    }

    fn measure_dense_selection(&self, desc: &DenseDescriptor) -> Result<DenseSelection> {
        let shape = desc.shape;
        checked_dims(shape.rows, shape.output, shape.input)?;
        let heuristics = self.lt_heuristics(shape, desc.workspace, None, false)?;
        let mut lt_cands: Vec<(DenseBackend, String, Arc<Plan>)> = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for &(index, cand) in &heuristics {
            if cand.workspace > desc.workspace || !seen.insert(index) {
                continue;
            }
            if let Ok(plan) = self.build_lt_algo_plan(shape, desc.workspace, cand.algorithm, index)
            {
                let label = format!("lt:{index}");
                lt_cands.push((DenseBackend::Lt(index), label, Arc::new(plan)));
                if lt_cands.len() == 4 {
                    break;
                }
            }
        }
        ensure!(
            !lt_cands.is_empty(),
            "no fitting hipBLASLt candidate found for fixed shape {shape:?}"
        );

        let tile_len = 65536usize;
        let tile: Vec<bf16> = (0..tile_len)
            .map(|i| bf16::from_f32(((i * 13 % 113) as f32 - 56.0) / 128.0))
            .collect();
        let seed_dev = self.stream.clone_htod(&tile)?;
        let w_slots = [
            self.fill_tiled_bf16(&seed_dev, shape.output * shape.input)?,
            self.fill_tiled_bf16(&seed_dev, shape.output * shape.input)?,
        ];
        let x_slots = [
            self.fill_tiled_bf16(&seed_dev, shape.rows * shape.input)?,
            self.fill_tiled_bf16(&seed_dev, shape.rows * shape.input)?,
        ];
        let mut y_ref = self.stream.alloc_zeros::<bf16>(shape.rows * shape.output)?;
        let mut y_tmp = self.stream.alloc_zeros::<bf16>(shape.rows * shape.output)?;

        let mut exact_samples = Vec::with_capacity(9);
        for r in [0, shape.rows / 2, shape.rows - 1] {
            for o in [0, shape.output / 2, shape.output - 1] {
                let mut exact = 0.0f64;
                let mut l1 = 0.0f64;
                for k in 0..shape.input {
                    let wv = f64::from(tile[(o * shape.input + k) % tile_len].to_f32());
                    let xv = f64::from(tile[(r * shape.input + k) % tile_len].to_f32());
                    let p = wv * xv;
                    exact += p;
                    l1 += p.abs();
                }
                exact_samples.push((r, o, exact, l1));
            }
        }

        let (w0_ptr, _gw0) = w_slots[0].device_ptr(&self.stream);
        let (x0_ptr, _gx0) = x_slots[0].device_ptr(&self.stream);
        let (w1_ptr, _gw1) = w_slots[1].device_ptr(&self.stream);
        let (x1_ptr, _gx1) = x_slots[1].device_ptr(&self.stream);
        let (yref_ptr, _gyr) = y_ref.device_ptr_mut(&self.stream);
        let (ytmp_ptr, _gyt) = y_tmp.device_ptr_mut(&self.stream);
        let ref_ptrs = [w0_ptr, x0_ptr, yref_ptr];
        let cmp_ptrs = [[w0_ptr, x0_ptr, ytmp_ptr], [w1_ptr, x1_ptr, ytmp_ptr]];

        self.launch_dense_candidate(shape, lt_cands[0].0, Some(&lt_cands[0].2), ref_ptrs)?;
        let ref_host = self.stream.clone_dtoh(&y_ref)?;

        let mut cands: Vec<(DenseBackend, String, Option<Arc<Plan>>)> = lt_cands
            .into_iter()
            .map(|(b, l, p)| (b, l, Some(p)))
            .collect();
        // Below 512 rows at K >= 4096, omit hipblasGemmEx when row-invariant WMMA is eligible.
        if !(shape.rows < 512 && desc.row_invariant && shape.input >= 4096) {
            cands.push((DenseBackend::GemmEx, "hipblasGemmEx".to_owned(), None));
        }
        if desc.row_invariant {
            cands.push((
                DenseBackend::RowInvariant,
                "gemm_bf16_row_invariant".to_owned(),
                None,
            ));
        }

        for (i, (backend, label, plan)) in cands.iter().enumerate() {
            let check_host = if i == 0 {
                &ref_host
            } else {
                self.launch_dense_candidate(shape, *backend, plan.as_ref(), cmp_ptrs[0])?;
                &self.stream.clone_dtoh(&y_tmp)?
            };
            Self::verify_dense_output(shape, &ref_host, check_host, &exact_samples, label)?;
        }

        const WARMUP: usize = 2;
        const SAMPLES: usize = 5;
        let begin = self.stream.context().new_event(None)?;
        let end = self.stream.context().new_event(None)?;
        let mut samples = vec![Vec::with_capacity(SAMPLES); cands.len()];
        for round in 0..WARMUP + SAMPLES {
            for step in 0..cands.len() {
                let idx = if round % 2 == 0 {
                    step
                } else {
                    cands.len() - 1 - step
                };
                let slot = (round + idx) % 2;
                let (backend, _, plan) = &cands[idx];
                if round >= WARMUP {
                    begin.record(&self.stream)?;
                }
                self.launch_dense_candidate(shape, *backend, plan.as_ref(), cmp_ptrs[slot])?;
                if round >= WARMUP {
                    end.record(&self.stream)?;
                    end.synchronize()?;
                    samples[idx].push(f64::from(begin.elapsed_ms(&end)?));
                }
            }
        }

        let mut trials = Vec::with_capacity(cands.len());
        for ((_, label, _), mut times) in cands.iter().zip(samples) {
            ensure!(
                times.len() == SAMPLES && times.iter().all(|t| t.is_finite() && *t > 0.0),
                "HIP dense setup timing produced invalid samples for {label}"
            );
            times.sort_by(f64::total_cmp);
            trials.push((label.clone(), times[SAMPLES / 2]));
        }

        let incumbent_ms = trials[0].1;
        let (best_idx, (_, best_ms)) = trials
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.1.total_cmp(&b.1.1))
            .context("HIP dense trials empty")?;
        let improvement = (incumbent_ms - *best_ms) / incumbent_ms;
        let min_improvement = if shape.rows < 512 { 0.20 } else { 0.03 };
        let (winner, winner_ms) = if improvement >= min_improvement {
            (cands[best_idx].0, *best_ms)
        } else {
            (cands[0].0, incumbent_ms)
        };
        Ok(DenseSelection {
            descriptor: desc.clone(),
            winner,
            incumbent_ms,
            winner_ms,
            margin: Some(improvement),
            trials,
        })
    }

    fn bind_dense_winner(
        &self,
        shape: LinearShape,
        workspace: usize,
        winner: DenseBackend,
    ) -> Result<()> {
        let key = (shape, None, LinearBiasMode::BeforeOutputRound);
        let plan = match winner {
            DenseBackend::Lt(index) => {
                let cands = self.lt_heuristics(shape, workspace, None, false)?;
                let alg = cands
                    .iter()
                    .find(|(id, _)| *id == index)
                    .map(|(_, c)| c.algorithm)
                    .with_context(|| {
                        format!("cached hipBLASLt index {index} missing for {shape:?}")
                    })?;
                let mut plan = self.build_lt_algo_plan(shape, workspace, alg, index)?;
                plan.algo_count = cands.len();
                plan
            }
            DenseBackend::GemmEx => self.empty_lt_plan(shape),
            DenseBackend::RowInvariant => {
                ensure!(
                    self.dense_row_invariant_eligible(shape)?,
                    "HIP row-invariant winner invalid for {shape:?}"
                );
                let mut plan = self.empty_lt_plan(shape);
                plan.waves = self.row_family_waves(shape)? as f32;
                plan.row_invariant = true;
                plan
            }
        };
        self.plans.borrow_mut().insert(key, Arc::new(plan));
        Ok(())
    }

    fn prepare_fixed_dense(&self, shape: LinearShape, runtime: &std::path::Path) -> Result<()> {
        self.stream.require_eager("library plan preparation")?;
        self.stream.context().bind_to_thread()?;
        checked_dims(shape.rows, shape.output, shape.input)?;
        let key = (shape, None, LinearBiasMode::BeforeOutputRound);
        if self.plans.borrow().contains_key(&key) {
            return Ok(());
        }
        let desc = DenseDescriptor {
            identity: self.identity.clone(),
            shape,
            workspace: self.workspace_bytes(),
            row_invariant: self.dense_row_invariant_eligible(shape)?,
        };
        let path = Self::dense_cache_path(runtime, &desc)?;
        let validate = |entry: &DenseSelection| -> Result<()> {
            ensure!(
                entry.descriptor == desc,
                "HIP dense cache descriptor mismatch"
            );
            ensure!(
                entry.incumbent_ms.is_finite()
                    && entry.incumbent_ms > 0.0
                    && entry.winner_ms.is_finite()
                    && entry.winner_ms > 0.0
                    && !entry.trials.is_empty(),
                "HIP dense cache timings invalid"
            );
            Ok(())
        };
        let (sel, filled) = if path.try_exists()? {
            let entry: DenseSelection = serde_json::from_slice(&std::fs::read(&path)?)?;
            validate(&entry)?;
            (entry, false)
        } else {
            std::fs::create_dir_all(runtime)?;
            let lock = std::fs::OpenOptions::new()
                .create(true)
                .truncate(false)
                .write(true)
                .open(path.with_extension("lock"))?;
            lock.lock()?;
            if path.try_exists()? {
                let entry: DenseSelection = serde_json::from_slice(&std::fs::read(&path)?)?;
                validate(&entry)?;
                (entry, false)
            } else {
                let sel = self.measure_dense_selection(&desc)?;
                validate(&sel)?;
                crate::backend::gpu::calibrate::closure::write_cache(&path, &sel)?;
                (sel, true)
            }
        };
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"dense_hip":{"filled":filled,"selection":sel}})
            );
        }
        self.bind_dense_winner(shape, desc.workspace, sel.winner)
    }

    fn dense_cache_path(
        runtime: &std::path::Path,
        desc: &DenseDescriptor,
    ) -> Result<std::path::PathBuf> {
        Ok(runtime.join(format!(
            "dense-v1-{}.json",
            crate::backend::gpu::calibrate::closure::hash(&serde_json::to_vec(desc)?)
        )))
    }

    fn ensure_after_round_support(&mut self, rows: usize, output: usize) -> Result<()> {
        let count = rows
            .checked_mul(output)
            .context("HIP rounded output extent overflow")?;
        let buffer = self.rounded_output.get_mut();
        if buffer.as_ref().is_none_or(|b| b.len() < count) {
            *buffer = Some(self.stream.alloc_zeros(count)?);
        }
        if self.bias_add.is_none() {
            self.bias_add = Some(
                crate::backend::gpu::cubin::module(self.stream.context(), "q38_common")?
                    .load_function("q38_bias_add")?,
            );
        }
        Ok(())
    }

    fn qualify_invariant_family(
        &self,
        canonical_rows: usize,
        [output, input]: [usize; 2],
        mode: Option<LinearBiasMode>,
    ) -> Result<RowFamily> {
        let key = (canonical_rows, output, input, mode);
        if let Some(&family) = self.invariant_families.borrow().get(&key) {
            return Ok(family);
        }
        let shape = LinearShape {
            rows: canonical_rows,
            output,
            input,
        };
        let has_bias = mode == Some(LinearBiasMode::BeforeOutputRound);
        let output_f32 = mode == Some(LinearBiasMode::AfterOutputRound);
        let family = self.qualify_row_family(shape, has_bias, output_f32, false, &[0.0])?;
        self.invariant_families.borrow_mut().insert(key, family);
        Ok(family)
    }

    fn prepare_invariant_plan(
        &self,
        shape: LinearShape,
        canonical_rows: usize,
        bias: Option<u64>,
        mode: LinearBiasMode,
    ) -> Result<bool> {
        self.stream
            .require_eager("invariant linear plan preparation")?;
        self.stream.context().bind_to_thread()?;
        checked_dims(shape.rows, shape.output, shape.input)?;
        checked_dims(canonical_rows, shape.output, shape.input)?;
        let key = (shape, bias, mode);
        if self.plans.borrow().contains_key(&key) {
            return Ok(false);
        }
        let lt_bias = bias.filter(|_| mode == LinearBiasMode::BeforeOutputRound);
        let family = self.qualify_invariant_family(
            canonical_rows,
            [shape.output, shape.input],
            bias.is_some().then_some(mode),
        )?;
        match family {
            RowFamily::Library { algorithm, index } => {
                let output_f32 = bias.is_some() && mode == LinearBiasMode::AfterOutputRound;
                let plan = self.build_fixed_lt_plan(
                    shape,
                    (algorithm, index),
                    lt_bias,
                    output_f32,
                    &[0.0],
                )?;
                self.plans.borrow_mut().insert(key, Arc::new(plan));
                Ok(output_f32)
            }
            RowFamily::Wmma => {
                let [max_grid_x, max_grid_y, _] =
                    crate::backend::gpu::max_grid_dim(self.stream.context())?;
                ensure!(
                    shape.output.div_ceil(64) <= max_grid_x as usize
                        && shape.rows.div_ceil(64) <= max_grid_y as usize,
                    "HIP invariant WMMA grid exceeds device limit for {shape:?}"
                );
                let mut plan = self.empty_lt_plan(shape);
                plan.choice.bias = bias.is_some();
                plan.row_invariant = true;
                self.plans.borrow_mut().insert(key, Arc::new(plan));
                Ok(false)
            }
        }
    }

    pub(crate) fn prepare_request_invariant(
        &self,
        (rows, canonical_rows): (usize, usize),
        [output, input]: [u32; 2],
    ) -> Result<()> {
        let shape = LinearShape {
            rows,
            output: output as usize,
            input: input as usize,
        };
        self.prepare_invariant_plan(
            shape,
            canonical_rows,
            None,
            LinearBiasMode::BeforeOutputRound,
        )?;
        Ok(())
    }

    pub(crate) fn prepare_biased(
        &mut self,
        rows: u32,
        output: u32,
        input: u32,
        bias: crate::backend::gpu::contracts::Tensor<bf16, 1>,
        mode: LinearBiasMode,
    ) -> Result<()> {
        bias.validate()?;
        ensure!(
            bias.shape == [output] && bias.stride == [1],
            "linear bias shape mismatch"
        );
        self.stream.require_eager("biased projection preparation")?;
        if mode == LinearBiasMode::AfterOutputRound {
            self.ensure_after_round_support(rows as usize, output as usize)?;
        }
        self.prepare_binding(
            LinearShape {
                rows: rows as usize,
                output: output as usize,
                input: input as usize,
            },
            Some(bias.ptr),
            None,
            mode,
            None,
        )?;
        Ok(())
    }

    pub(crate) fn prepare_biased_invariant(
        &mut self,
        (rows, canonical_rows): (usize, usize),
        [output, input]: [u32; 2],
        bias: crate::backend::gpu::contracts::Tensor<bf16, 1>,
        mode: LinearBiasMode,
    ) -> Result<()> {
        bias.validate()?;
        ensure!(
            bias.shape == [output] && bias.stride == [1],
            "linear bias shape mismatch"
        );
        let need_rounded = self.prepare_invariant_plan(
            LinearShape {
                rows,
                output: output as usize,
                input: input as usize,
            },
            canonical_rows,
            Some(bias.ptr),
            mode,
        )?;
        if need_rounded {
            self.ensure_after_round_support(rows, output as usize)?;
        }
        Ok(())
    }

    pub(crate) fn linear_biased(
        &self,
        weight: crate::backend::gpu::contracts::Tensor<bf16, 2>,
        bias: crate::backend::gpu::contracts::Tensor<bf16, 1>,
        input: crate::backend::gpu::contracts::Tensor<bf16, 2>,
        output: &mut crate::backend::gpu::contracts::TensorMut<bf16, 2>,
        mode: LinearBiasMode,
    ) -> Result<()> {
        use crate::backend::gpu::ops::linear;
        weight.validate()?;
        bias.validate()?;
        let shape = LinearShape {
            rows: input.shape[0] as usize,
            output: weight.shape[0] as usize,
            input: weight.shape[1] as usize,
        };
        let x_pitch = input.stride[0];
        let padded = x_pitch != shape.input as u64;
        if padded {
            input.validate()?;
            output.0.validate()?;
            ensure!(
                weight.shape[0] > 0
                    && weight.shape[1] > 0
                    && weight.shape.iter().all(|&v| v <= i32::MAX as u32)
                    && input.shape[1] == weight.shape[1]
                    && output.0.shape == [input.shape[0], weight.shape[0]]
                    && input.stride[1] == 1
                    && x_pitch == shape.input as u64 + 128
                    && output.0.stride == [u64::from(weight.shape[0]), 1],
                "pitched biased linear activation layout mismatch"
            );
            linear::disjoint(&input, &output.0)?;
        } else {
            linear::validate_call(weight.shape, input, &output.0)?;
        }
        ensure!(
            weight.stride == [u64::from(weight.shape[1]), 1]
                && bias.shape == [weight.shape[0]]
                && bias.stride == [1],
            "biased linear layout mismatch"
        );
        linear::disjoint(&weight, &output.0)?;
        linear::disjoint(&bias, &output.0)?;
        let plans = self.plans.borrow();
        let plan = plans
            .get(&(shape, Some(bias.ptr), mode))
            .context("HIP biased linear shape/binding/rounding not prepared")?;
        if plan.row_invariant {
            if padded {
                ensure!(
                    plan.choice.algorithm.is_none() && self.row_invariant_pitched.is_some(),
                    "pitched biased linear requires row-invariant WMMA"
                );
            }
            let bias_mode = match mode {
                LinearBiasMode::BeforeOutputRound => 1,
                LinearBiasMode::AfterOutputRound => 2,
            };
            return self.launch_row_invariant_wmma(
                [shape, shape],
                [weight.ptr, input.ptr, output.0.ptr],
                [1.0, 0.0],
                bias.ptr,
                bias_mode,
                padded.then_some([shape.input as i32, x_pitch as i32]),
            );
        }
        ensure!(!padded, "pitched biased linear requires row-invariant plan");
        if mode == LinearBiasMode::AfterOutputRound {
            let mut buffer = self
                .rounded_output
                .try_borrow_mut()
                .context("HIP rounded projection buffer already borrowed")?;
            let storage = buffer
                .as_mut()
                .context("HIP rounded projection buffer not prepared")?;
            ensure!(
                storage.len() >= shape.rows * shape.output,
                "HIP rounded projection buffer capacity exceeded"
            );
            let (unrounded, _write) = storage.device_ptr_mut(&self.stream);
            self.library_raw(plan, shape, [weight.ptr, input.ptr, unrounded])?;
            let add = self
                .bias_add
                .as_ref()
                .context("HIP bias add kernel not prepared")?;
            let count = u64::from(output.0.shape[0]) * u64::from(output.0.shape[1]);
            unsafe {
                self.stream
                    .launch_builder(add)
                    .arg(&unrounded)
                    .arg(&output.0.ptr)
                    .arg(&bias.ptr)
                    .arg(&count)
                    .arg(&output.0.shape[1])
                    .launch(crate::backend::gpu::ops::common::grid(
                        count.div_ceil(256).min(65535) as usize,
                        256,
                    ))?;
            }
        } else {
            self.library_raw(plan, shape, [weight.ptr, input.ptr, output.0.ptr])?;
        }
        Ok(())
    }

    pub(crate) fn prepare_skinny(&self, shape: LinearShape) -> Result<()> {
        self.stream
            .require_eager("invariant WMMA plan preparation")?;
        ensure!(
            self.wmma_candidate(shape),
            "HIP invariant WMMA shape unsupported: {shape:?}"
        );
        Ok(())
    }

    pub(crate) fn linear_typed(
        &self,
        phase: crate::plan::op_contract::ExecutionPhase,
        weight: crate::backend::gpu::ops::linear::LinearWeightRef,
        x: crate::backend::gpu::contracts::Tensor<bf16, 2>,
        y: &mut crate::backend::gpu::contracts::TensorMut<bf16, 2>,
    ) -> Result<()> {
        self.linear_typed_bound(phase, weight, x, y, 0)
    }

    pub(crate) fn linear_typed_bound(
        &self,
        phase: crate::plan::op_contract::ExecutionPhase,
        weight: crate::backend::gpu::ops::linear::LinearWeightRef,
        x: crate::backend::gpu::contracts::Tensor<bf16, 2>,
        y: &mut crate::backend::gpu::contracts::TensorMut<bf16, 2>,
        invariant_rows: usize,
    ) -> Result<()> {
        use crate::backend::gpu::ops::linear;
        let linear::LinearWeightRef::Bf16(w) = weight else {
            anyhow::bail!("HIP FP8 projection requires a setup-bound channel call");
        };
        if phase == crate::plan::op_contract::ExecutionPhase::Decode {
            ensure!(x.shape[0] == 1, "Decode requires M1");
        }
        w.validate()?;
        linear::validate_call(w.shape, x, &y.0)?;
        linear::disjoint(&w, &y.0)?;
        ensure!(
            w.stride == [u64::from(w.shape[1]), 1],
            "HIP BF16 weight requires row-major layout"
        );
        let shape = LinearShape {
            rows: x.shape[0] as usize,
            output: w.shape[0] as usize,
            input: w.shape[1] as usize,
        };
        if (1..=invariant_rows).contains(&shape.rows) {
            ensure!(
                self.wmma_candidate(shape),
                "HIP invariant WMMA shape unsupported: {shape:?}"
            );
            return self.wmma_raw(shape, shape.input, [w.ptr, x.ptr, y.0.ptr, 0]);
        }
        let plans = self.plans.borrow();
        let binding = LinearShape {
            rows: if (1..=self.invariant_rows).contains(&shape.rows) {
                1
            } else {
                shape.rows
            },
            ..shape
        };
        let plan = plans
            .get(&(shape, None, LinearBiasMode::BeforeOutputRound))
            .or_else(|| plans.get(&(binding, None, LinearBiasMode::BeforeOutputRound)))
            .context("HIP fixed linear shape not prepared")?;
        if plan.row_invariant {
            return self.launch_row_invariant_wmma(
                [shape, shape],
                [w.ptr, x.ptr, y.0.ptr],
                [1.0, 0.0],
                0,
                0,
                None,
            );
        }
        if plan.choice.implementation == Implementation::Wmma {
            return self.wmma_raw(shape, shape.input, [w.ptr, x.ptr, y.0.ptr, 0]);
        }
        self.library_raw(plan, shape, [w.ptr, x.ptr, y.0.ptr])
    }

    pub fn calibrate_shape(
        &self,
        shape: LinearShape,
        weight: &impl DevicePtr<bf16>,
        input: &impl DevicePtr<bf16>,
    ) -> Result<Choice> {
        let mut choice = self.prepare_choice(shape, None, None)?;
        if !self.wmma_candidate(shape) {
            return Ok(choice);
        }
        ensure!(
            choice.setup_median_ms.is_none(),
            "HIP linear shape already calibrated"
        );
        let mut output = self.stream.alloc_zeros::<bf16>(shape.rows * shape.output)?;
        self.linear_with_bias(shape, None, weight, input, &mut output)?;
        let reference = self.stream.clone_dtoh(&output)?;
        self.wmma((shape, shape.input), None, weight, input, &mut output)?;
        let actual = self.stream.clone_dtoh(&output)?;
        ensure!(
            crate::format::tensors::bf16_finite(&reference)
                && crate::format::tensors::bf16_finite(&actual),
            "HIP linear setup produced nonfinite output"
        );
        let signal: f64 = reference
            .iter()
            .map(|v| f64::from(v.to_f32()).powi(2))
            .sum();
        ensure!(signal > 0.0, "HIP linear setup has zero reference signal");
        let error: f64 = reference
            .iter()
            .zip(&actual)
            .map(|(a, b)| (f64::from(a.to_f32()) - f64::from(b.to_f32())).powi(2))
            .sum();
        let bound = crate::backend::gpu::bf16_chain_bound(1, &[shape.input]);
        ensure!(
            (error / signal).sqrt() <= bound,
            "HIP WMMA setup exceeds BF16 numerical bound {bound}"
        );
        let begin = self.stream.context().new_event(None)?;
        let end = self.stream.context().new_event(None)?;
        let mut times = [0.0; 2];
        for (candidate, median) in times.iter_mut().enumerate() {
            let mut samples = Vec::with_capacity(12);
            for sample in 0..14 {
                begin.record(&self.stream)?;
                if candidate == 0 {
                    self.linear_with_bias(shape, None, weight, input, &mut output)?;
                } else {
                    self.wmma((shape, shape.input), None, weight, input, &mut output)?;
                }
                end.record(&self.stream)?;
                end.synchronize()?;
                if sample >= 2 {
                    samples.push(f64::from(begin.elapsed_ms(&end)?));
                }
            }
            samples.sort_by(f64::total_cmp);
            *median = (samples[5] + samples[6]) * 0.5;
        }
        choice.setup_median_ms = Some(times);
        choice.implementation = if times[1] < times[0] {
            Implementation::Wmma
        } else {
            Implementation::Library
        };
        self.validate_choice(&choice)?;
        let mut plans = self.plans.borrow_mut();
        let plan = plans
            .get_mut(&(shape, None, LinearBiasMode::BeforeOutputRound))
            .context("HIP calibrated plan missing")?;
        Arc::get_mut(plan)
            .context("HIP captured plan cannot be recalibrated")?
            .choice = choice.clone();
        eprintln!(
            "{}",
            serde_json::json!({"hip_linear_setup":{"choice":choice,"samples":12,"untuned":true,"relative_rmse":(error/signal).sqrt()}})
        );
        Ok(choice)
    }
}

unsafe fn desc_attribute<T>(desc: Handle, attribute: i32, value: &T) -> Result<()> {
    unsafe {
        check(
            hipblasLtMatmulDescSetAttribute(
                desc,
                attribute,
                (value as *const T).cast(),
                size_of::<T>(),
            ),
            "hipblasLtMatmulDescSetAttribute",
        )
    }
}

impl Blas {
    pub(crate) fn bind_invariant(
        &mut self,
        ctx: &Arc<crate::backend::gpu::CudaContext>,
        rows: usize,
    ) -> Result<()> {
        ctx.require_wmma()?;
        ensure!(
            (1..=crate::plan::linear::MAX_SKINNY_ROWS).contains(&rows),
            "HIP invariant row bound exceeds skinny capacity: {rows}"
        );
        self.invariant_rows = rows;
        Ok(())
    }

    pub fn prepare(&self, rows: usize, output: usize, input: usize) -> Result<()> {
        let shape = LinearShape {
            rows: if (1..=self.invariant_rows).contains(&rows) {
                1
            } else {
                rows
            },
            output,
            input,
        };
        ensure!(
            self.plans
                .borrow()
                .contains_key(&(shape, None, LinearBiasMode::BeforeOutputRound)),
            "HIP linear shape is outside the frozen setup closure: {shape:?}"
        );
        Ok(())
    }
    pub fn linear(
        &self,
        weight: &impl DevicePtr<bf16>,
        x: &impl DevicePtr<bf16>,
        y: &mut impl DevicePtrMut<bf16>,
        rows: usize,
        output: usize,
        input: usize,
    ) -> Result<()> {
        self.linear_with_bias(
            LinearShape {
                rows,
                output,
                input,
            },
            None,
            weight,
            x,
            y,
        )
    }
    pub fn decode_impl(&self) -> &'static str {
        "HIP BLAS BF16 with FP32 accumulation"
    }

    fn build_lt_plan(
        &self,
        shape: LinearShape,
        b_ld: usize,
        candidate_rank: usize,
        check_betas: &[f32],
    ) -> Result<Plan> {
        let mut plan = self.empty_lt_plan(shape);
        self.prepare_lt_plan(&mut plan, b_ld, candidate_rank, check_betas, None)?;
        Ok(plan)
    }

    fn algo_names(&self, algo: &Algorithm) -> Result<(String, String)> {
        let mut raw = *algo;
        let mut sol = [0i8; 1024];
        let mut kern = [0i8; 1024];
        unsafe {
            check(
                ff_hip_lt_algo_names(
                    self.handles.lt,
                    &mut raw,
                    sol.as_mut_ptr(),
                    sol.len(),
                    kern.as_mut_ptr(),
                    kern.len(),
                ),
                "ff_hip_lt_algo_names",
            )?;
            Ok((
                CStr::from_ptr(sol.as_ptr()).to_str()?.to_owned(),
                CStr::from_ptr(kern.as_ptr()).to_str()?.to_owned(),
            ))
        }
    }

    fn solution_metrics(&self, shape: LinearShape, algo: &Algorithm) -> Result<SolutionMetrics> {
        let (sol, _kern) = self.algo_names(algo)?;
        let mt = sol
            .split('_')
            .find(|tok| tok.starts_with("MT"))
            .and_then(|tok| tok.strip_prefix("MT"))
            .with_context(|| format!("hipBLASLt solution missing macro tile: {sol}"))?;
        let mut dims = mt.split('x');
        let mt_m: usize = dims
            .next()
            .and_then(|v| v.parse().ok())
            .filter(|&v| v > 0)
            .with_context(|| format!("hipBLASLt invalid macro-tile M in {sol}"))?;
        let mt_n: usize = dims
            .next()
            .and_then(|v| v.parse().ok())
            .filter(|&v| v > 0)
            .with_context(|| format!("hipBLASLt invalid macro-tile N in {sol}"))?;
        let gsu: usize = sol
            .split('_')
            .find_map(|tok| tok.strip_prefix("GSU").and_then(|v| v.parse().ok()))
            .filter(|&v| v > 0)
            .with_context(|| format!("hipBLASLt invalid GSU in {sol}"))?;
        let sk: usize = sol
            .split('_')
            .find_map(|tok| tok.strip_prefix("SK").and_then(|v| v.parse().ok()))
            .with_context(|| format!("hipBLASLt invalid SK in {sol}"))?;
        let cu = positive_compute_units(self.stream.context().properties.compute_units)?;
        let blocks = shape
            .output
            .div_ceil(mt_m)
            .checked_mul(shape.rows.div_ceil(mt_n))
            .and_then(|n| n.checked_mul(gsu))
            .context("HIP grid block count overflow")?;
        Ok(SolutionMetrics {
            waves: blocks as f64 / cu as f64,
            reduction: usize::from(gsu > 1 || sk > 0),
            stagger_u: parse_stagger_u(&sol),
        })
    }

    fn init_lt_descriptors(
        &self,
        plan: &mut Plan,
        b_ld: usize,
        max_workspace: usize,
    ) -> Result<()> {
        let s = plan.choice.shape;
        let c_type = if plan.output_f32 { 0 } else { 14 };
        unsafe {
            check(
                hipblasLtMatmulDescCreate(&mut plan.desc, 2, 0),
                "hipblasLtMatmulDescCreate",
            )?;
            let transpose = 112i32;
            desc_attribute(plan.desc, 0, &transpose)?;
            if let Some(bias) = plan.bias_binding {
                desc_attribute(plan.desc, 2, &4u32)?;
                desc_attribute(plan.desc, 3, &bias)?;
                desc_attribute(plan.desc, 4, &14i32)?;
            }
            check(
                hipblasLtMatrixLayoutCreate(
                    &mut plan.a,
                    14,
                    s.input as u64,
                    s.output as u64,
                    s.input as i64,
                ),
                "hipblasLtMatrixLayoutCreate(A)",
            )?;
            check(
                hipblasLtMatrixLayoutCreate(
                    &mut plan.b,
                    14,
                    s.input as u64,
                    s.rows as u64,
                    b_ld as i64,
                ),
                "hipblasLtMatrixLayoutCreate(B)",
            )?;
            check(
                hipblasLtMatrixLayoutCreate(
                    &mut plan.c,
                    c_type,
                    s.output as u64,
                    s.rows as u64,
                    s.output as i64,
                ),
                "hipblasLtMatrixLayoutCreate(C)",
            )?;
            check(
                hipblasLtMatmulPreferenceCreate(&mut plan.preference),
                "hipblasLtMatmulPreferenceCreate",
            )?;
            let workspace = max_workspace as u64;
            check(
                hipblasLtMatmulPreferenceSetAttribute(
                    plan.preference,
                    1,
                    (&workspace as *const u64).cast(),
                    8,
                ),
                "hipblasLtMatmulPreferenceSetAttribute(workspace)",
            )?;
        }
        Ok(())
    }

    fn empty_lt_plan(&self, shape: LinearShape) -> Plan {
        Plan {
            context: self.stream.context().clone(),
            desc: std::ptr::null_mut(),
            a: std::ptr::null_mut(),
            b: std::ptr::null_mut(),
            c: std::ptr::null_mut(),
            preference: std::ptr::null_mut(),
            algorithm: Algorithm::default(),
            waves: 0.0,
            algo_count: 0,
            choice: Choice {
                identity: self.identity.clone(),
                shape,
                bias: false,
                algorithm: None,
                workspace: 0,
                implementation: Implementation::Library,
                setup_median_ms: None,
            },
            _bias_owner: None,
            bias_binding: None,
            output_f32: false,
            row_invariant: false,
        }
    }

    fn configure_lt_plan(
        &self,
        shape: LinearShape,
        lt_bias: Option<u64>,
        output_f32: bool,
    ) -> Plan {
        let mut plan = self.empty_lt_plan(shape);
        plan.choice.bias = lt_bias.is_some();
        plan.bias_binding = lt_bias;
        plan.output_f32 = output_f32;
        plan
    }

    fn lt_heuristics(
        &self,
        shape: LinearShape,
        max_workspace: usize,
        lt_bias: Option<u64>,
        output_f32: bool,
    ) -> Result<Vec<(i32, Heuristic)>> {
        let mut plan = self.configure_lt_plan(shape, lt_bias, output_f32);
        self.init_lt_descriptors(&mut plan, shape.input, max_workspace)?;
        let mut candidates = [Heuristic::default(); 64];
        let mut count = 0;
        let status = unsafe {
            hipblasLtMatmulAlgoGetHeuristic(
                self.handles.lt,
                plan.desc,
                plan.a,
                plan.b,
                plan.c,
                plan.c,
                plan.preference,
                candidates.len() as i32,
                candidates.as_mut_ptr(),
                &mut count,
            )
        };
        if output_f32 && status == HIPBLAS_STATUS_NOT_SUPPORTED {
            return Ok(Vec::new());
        }
        check(status, "hipblasLtMatmulAlgoGetHeuristic")?;
        let mut choices = Vec::new();
        for candidate in &mut candidates[..count.max(0) as usize] {
            if candidate.status != 0 {
                continue;
            }
            let index = unsafe { ff_hip_lt_index(&mut candidate.algorithm) };
            if index >= 0 {
                choices.push((index, *candidate));
            }
        }
        Ok(choices)
    }

    fn build_fixed_lt_plan(
        &self,
        shape: LinearShape,
        (mut algorithm, index): (Algorithm, i32),
        lt_bias: Option<u64>,
        output_f32: bool,
        check_betas: &[f32],
    ) -> Result<Plan> {
        let mut plan = self.configure_lt_plan(shape, lt_bias, output_f32);
        self.init_lt_descriptors(&mut plan, shape.input, 0)?;
        let mut required = 0usize;
        for &beta in check_betas {
            let mut one = 0usize;
            unsafe {
                check(
                    ff_hip_lt_supported(
                        self.handles.lt,
                        plan.desc,
                        plan.a,
                        plan.b,
                        plan.c,
                        beta,
                        &mut algorithm,
                        &mut one,
                    ),
                    "hipBLASLt algorithm support query",
                )?;
            }
            required = required.max(one);
        }
        ensure!(
            required == 0,
            "HIP algorithm {index} requires workspace {required}"
        );
        plan.waves = self.solution_metrics(shape, &algorithm)?.waves as f32;
        plan.algorithm = algorithm;
        plan.choice.algorithm = Some(index);
        plan.choice.workspace = required;
        Ok(plan)
    }

    fn probe_lt_candidate<Y: super::InvarianceElement>(
        &self,
        probe: &mut Option<super::RowInvarianceProbe<Y>>,
        shape: LinearShape,
        plan_a: &Arc<Plan>,
        plan_b: &Arc<Plan>,
    ) -> Result<bool> {
        let buffers = match probe {
            Some(buffers) => buffers,
            None => probe.insert(super::RowInvarianceProbe::<Y>::new(
                &self.stream,
                false,
                shape.output,
                shape.input,
            )?),
        };
        buffers.matches(&self.stream, |rows, ptrs| {
            let plan = if rows == super::ROW_INVARIANCE_ROWS_A {
                plan_a
            } else {
                plan_b
            };
            self.launch_lt_plan(plan, ptrs, 1.0, 0.0)
        })
    }

    /// Qualifies one row-offset- and row-count-invariant BF16 algorithm for `(output, input)`.
    fn qualify_row_family(
        &self,
        shape: LinearShape,
        has_bias: bool,
        output_f32: bool,
        lower_wave: bool,
        check_betas: &[f32],
    ) -> Result<RowFamily> {
        use super::{ROW_INVARIANCE_ROWS_A, ROW_INVARIANCE_ROWS_B, RowInvarianceProbe};

        let probe_bias = has_bias
            .then(|| self.stream.alloc_zeros::<bf16>(shape.output))
            .transpose()?;
        let (probe_bias_ptr, _probe_bias_guard) = match probe_bias.as_ref() {
            Some(buf) => {
                let (ptr, guard) = buf.device_ptr(&self.stream);
                (Some(ptr), Some(guard))
            }
            None => (None, None),
        };
        let candidates = self.lt_heuristics(shape, 0, probe_bias_ptr, output_f32)?;
        let want = if lower_wave { 2 } else { 1 };
        let mut static_survivors = 0usize;
        let mut probe_bf16: Option<RowInvarianceProbe<bf16>> = None;
        let mut probe_f32: Option<RowInvarianceProbe<f32>> = None;
        let mut qualified: Vec<(Algorithm, i32, f64)> = Vec::new();

        for &(index, cand) in &candidates {
            if cand.workspace != 0 {
                continue;
            }
            let Ok(metrics) = self.solution_metrics(shape, &cand.algorithm) else {
                continue;
            };
            if metrics.reduction > 0 || metrics.stagger_u > 0 {
                continue;
            }
            static_survivors += 1;
            let fixed = |rows: usize| {
                self.build_fixed_lt_plan(
                    LinearShape { rows, ..shape },
                    (cand.algorithm, index),
                    probe_bias_ptr,
                    output_f32,
                    check_betas,
                )
                .ok()
            };
            if fixed(1).is_none() || fixed(shape.rows).is_none() {
                continue;
            }
            let (Some(plan_a), Some(plan_b)) =
                (fixed(ROW_INVARIANCE_ROWS_A), fixed(ROW_INVARIANCE_ROWS_B))
            else {
                continue;
            };
            let plan_a = Arc::new(plan_a);
            let plan_b = Arc::new(plan_b);
            let matched = if output_f32 {
                self.probe_lt_candidate(&mut probe_f32, shape, &plan_a, &plan_b)?
            } else {
                self.probe_lt_candidate(&mut probe_bf16, shape, &plan_a, &plan_b)?
            };
            if matched {
                let waves = if cand.waves > 0.0 {
                    f64::from(cand.waves)
                } else {
                    metrics.waves
                };
                qualified.push((cand.algorithm, index, waves));
                if qualified.len() >= want {
                    break;
                }
            }
        }

        let family = if !qualified.is_empty() {
            let pick = if lower_wave && qualified.len() >= 2 {
                lower_wave_index(&[qualified[0].2, qualified[1].2])?
            } else {
                0
            };
            let (algorithm, index, _) = qualified[pick];
            RowFamily::Library { algorithm, index }
        } else if self.row_invariant.is_some() {
            self.stream.context().require_wmma()?;
            RowFamily::Wmma
        } else {
            anyhow::bail!(
                "no single-pass row-invariant BF16 algorithm for output={} input={}",
                shape.output,
                shape.input
            );
        };

        if crate::backend::diagnostics_enabled() {
            let (implementation, algorithm) = match family {
                RowFamily::Library { index, .. } => ("hipblaslt", Some(index)),
                RowFamily::Wmma => ("gemm_bf16_row_invariant", None),
            };
            eprintln!(
                "{}",
                serde_json::json!({"hip_row_family":{
                    "output": shape.output,
                    "input": shape.input,
                    "candidates": candidates.len(),
                    "static_survivors": static_survivors,
                    "implementation": implementation,
                    "algorithm": algorithm
                }})
            );
        }
        Ok(family)
    }

    fn launch_lt_plan(
        &self,
        plan: &Arc<Plan>,
        pointers: [u64; 3],
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        self.stream.context().bind_to_thread()?;
        self.stream.retain(plan);
        let workspace_owner = self.workspace.borrow();
        ensure!(
            plan.choice.workspace <= workspace_owner.len(),
            "HIP Lt workspace not bound: need={} have={}",
            plan.choice.workspace,
            workspace_owner.len()
        );
        let (workspace, _work) = workspace_owner.device_ptr(&self.stream);
        unsafe {
            check(
                hipblasLtMatmul(
                    self.handles.lt,
                    plan.desc,
                    (&alpha as *const f32).cast(),
                    pointers[0] as *const c_void,
                    plan.a,
                    pointers[1] as *const c_void,
                    plan.b,
                    (&beta as *const f32).cast(),
                    pointers[2] as *const c_void,
                    plan.c,
                    pointers[2] as Handle,
                    plan.c,
                    &plan.algorithm,
                    workspace as Handle,
                    self.workspace_bytes(),
                    self.stream.raw(),
                ),
                "hipblasLtMatmul",
            )?;
        }
        Ok(())
    }

    pub(crate) fn workspace_bytes(&self) -> usize {
        self.workspace_limit.get()
    }

    pub(crate) fn bind_workspace(&self, bytes: usize) -> Result<()> {
        crate::backend::gpu::grow_workspace(&self.stream, &self.workspace, bytes)?;
        self.workspace_limit.set(self.workspace_bytes().max(bytes));
        Ok(())
    }

    pub(crate) fn prepare_fixed_b_ld(
        &self,
        rows: u32,
        output: u32,
        input: u32,
        b_ld: u32,
    ) -> Result<()> {
        ensure!(
            [rows, output, input, b_ld]
                .iter()
                .all(|&n| n > 0 && n <= i32::MAX as u32)
                && b_ld >= input,
            "invalid pitched linear dimensions"
        );
        if b_ld == input {
            return self.prepare_fixed(rows, output, input);
        }
        let key = (
            rows as usize,
            output as usize,
            input as usize,
            b_ld as usize,
        );
        if !self.pitched_b.borrow().contains_key(&key) {
            let plan = Arc::new(self.build_lt_plan(
                LinearShape {
                    rows: key.0,
                    output: key.1,
                    input: key.2,
                },
                key.3,
                0,
                &[0.0],
            )?);
            self.pitched_b.borrow_mut().insert(key, plan);
        }
        Ok(())
    }

    pub(crate) fn linear_bf16_b_ld(
        &self,
        weight: crate::backend::gpu::contracts::Tensor<bf16, 2>,
        x: crate::backend::gpu::contracts::Tensor<bf16, 2>,
        y: &mut crate::backend::gpu::contracts::TensorMut<bf16, 2>,
        b_ld: usize,
    ) -> Result<()> {
        weight.validate()?;
        x.validate()?;
        y.0.validate()?;
        ensure!(
            weight.stride == [u64::from(weight.shape[1]), 1],
            "BF16 linear requires row-major weight"
        );
        ensure!(
            b_ld >= weight.shape[1] as usize
                && x.shape[1] == weight.shape[1]
                && y.0.shape == [x.shape[0], weight.shape[0]]
                && x.stride == [u64::try_from(b_ld)?, 1]
                && y.0.stride == [u64::from(weight.shape[0]), 1],
            "pitched linear shape rows={} output={} input={} b_ld={b_ld}",
            x.shape[0],
            weight.shape[0],
            weight.shape[1]
        );
        crate::backend::gpu::ops::linear::disjoint(&weight, &y.0)?;
        crate::backend::gpu::ops::linear::disjoint(&x, &y.0)?;
        if b_ld == weight.shape[1] as usize {
            return self.linear_typed(
                crate::plan::op_contract::ExecutionPhase::Prefill,
                crate::backend::gpu::ops::linear::LinearWeightRef::Bf16(weight),
                x,
                y,
            );
        }
        let plans = self.pitched_b.borrow();
        let plan = plans
            .get(&(
                x.shape[0] as usize,
                weight.shape[0] as usize,
                weight.shape[1] as usize,
                b_ld,
            ))
            .with_context(|| {
                format!(
                    "pitched Lt plan missing; bind before run rows={} output={} input={} b_ld={b_ld}",
                    x.shape[0], weight.shape[0], weight.shape[1]
                )
            })?;
        self.launch_lt_plan(plan, [weight.ptr, x.ptr, y.0.ptr], 1.0, 0.0)
    }

    fn row_family_waves(&self, shape: LinearShape) -> Result<f64> {
        let blocks = shape
            .output
            .div_ceil(64)
            .checked_mul(shape.rows.div_ceil(64))
            .context("HIP row-family grid overflow")?;
        let cu = positive_compute_units(self.stream.context().properties.compute_units)?;
        Ok(blocks as f64 / cu as f64)
    }

    pub(crate) fn pad_ffn_input(&self, output: usize, input: usize) -> bool {
        // gfx1151, BF16 14336 columns: +256 B per X row reduced kernel time by 19%.
        let families = self.row_families.borrow();
        self.row_invariant_pitched.is_some()
            && (input * size_of::<bf16>()).is_multiple_of(4096)
            && matches!(families.get(&(output, input)), Some(RowFamily::Wmma))
    }

    fn pad_biased_eligible(has_pitched: bool, input: usize, family: Option<RowFamily>) -> bool {
        has_pitched
            && (input * size_of::<bf16>()).is_multiple_of(4096)
            && matches!(family, Some(RowFamily::Wmma))
    }

    pub(crate) fn bind_biased_invariant_family(
        &self,
        canonical_rows: usize,
        output: usize,
        input: usize,
        mode: LinearBiasMode,
    ) -> Result<()> {
        self.stream
            .require_eager("invariant linear family binding")?;
        self.stream.context().bind_to_thread()?;
        checked_dims(canonical_rows, output, input)?;
        let _ = self.qualify_invariant_family(canonical_rows, [output, input], Some(mode))?;
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn force_invariant_library_for_test(
        &self,
        canonical_rows: usize,
        output: usize,
        input: usize,
        mode: LinearBiasMode,
    ) {
        self.invariant_families.borrow_mut().insert(
            (canonical_rows, output, input, Some(mode)),
            RowFamily::Library {
                algorithm: Algorithm::default(),
                index: 0,
            },
        );
    }

    pub(crate) fn pad_biased_input(
        &self,
        canonical_rows: usize,
        output: usize,
        input: usize,
    ) -> bool {
        let families = self.invariant_families.borrow();
        let key = (
            canonical_rows,
            output,
            input,
            Some(LinearBiasMode::BeforeOutputRound),
        );
        Self::pad_biased_eligible(
            self.row_invariant_pitched.is_some(),
            input,
            families.get(&key).copied(),
        )
    }

    pub(crate) fn bf16_row_family(&self) -> bool {
        true
    }

    pub(crate) fn bind_base_ffn_family(&self, shape: LinearShape, lower_wave: bool) -> Result<()> {
        checked_dims(shape.rows, shape.output, shape.input)?;
        let key = (shape.output, shape.input);
        if self.row_families.borrow().contains_key(&key) {
            return Ok(());
        }
        let family = self.qualify_row_family(shape, false, false, lower_wave, &[0.0, 1.0])?;
        self.row_families.borrow_mut().insert(key, family);
        Ok(())
    }

    pub(crate) fn bind_row_family(&self, shape: LinearShape) -> Result<()> {
        checked_dims(shape.rows, shape.output, shape.input)?;
        let key = (shape.output, shape.input);
        ensure!(
            !self.row_families.borrow().contains_key(&key),
            "row family already bound {key:?}"
        );
        let family = self.qualify_row_family(shape, false, false, false, &[0.0, 1.0])?;
        self.row_families.borrow_mut().insert(key, family);
        Ok(())
    }

    fn row_family_wmma_label(&self, s: LinearShape) -> &'static str {
        if self.row_family_gemm_ex.borrow().get(&s) == Some(&true) {
            "hipblasGemmEx"
        } else {
            "gemm_bf16_row_invariant"
        }
    }

    fn compare_row_repeat_bf16(
        &self,
        full_ptr: u64,
        period_ref: &CudaSlice<bf16>,
        [rows, cols, period]: [usize; 3],
    ) -> Result<[u64; 3]> {
        let f = self.row_repeat_bit_equal.as_ref().context("comparator")?;
        let s = &self.stream;
        let mut stats = s.alloc_zeros::<u64>(3)?;
        let [rp, sp] = [period_ref.device_ptr(s).0, stats.device_ptr_mut(s).0];
        let [r, c, p] = [rows as u64, cols as u64, period as u64];
        let cfg = LaunchConfig {
            grid_dim: (cols.div_ceil(256).min(64) as u32, rows.min(64) as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut b = s.launch_builder(f);
        b.arg(&full_ptr).arg(&rp).arg(&r).arg(&c).arg(&p).arg(&sp);
        unsafe { b.launch(cfg)? };
        let h = s.clone_dtoh(&stats)?;
        Ok([h[0], h[1], h[2]])
    }

    pub(crate) fn row_family_gemm_ex_worth(
        s: LinearShape,
        launches: usize,
        wave_cost: f64,
        (peak, bw): (f64, f64),
    ) -> bool {
        if launches == 0 || peak <= 0.0 || bw <= 0.0 || !wave_cost.is_finite() {
            return false;
        }
        let t_call = (2.0 * s.rows as f64 * s.output as f64 * s.input as f64 * wave_cost) / peak;
        let t_ref = t_call * (s.rows.min(2048) as f64 / s.rows as f64);
        let bytes = (2 * (s.output * s.input + s.rows * s.input) + 4 * s.rows * s.output) * 2;
        0.05 * t_call * launches as f64 >= 10.0 * (t_call + t_ref + bytes as f64 / bw + 0.020)
    }

    pub(crate) fn qualify_row_family_gemm_ex(
        &self,
        shape: LinearShape,
        launches: usize,
        rates: (f64, f64),
        scratch: Option<[(u64, usize); 3]>,
    ) -> Result<bool> {
        let (r, o, k) = (shape.rows, shape.output, shape.input);
        checked_dims(r, o, k)?;
        let fam = self.row_families.borrow().get(&(o, k)).copied();
        let ok = matches!(fam, Some(RowFamily::Wmma))
            && row_family_gemm_ex_eligible(&self.identity.architecture, self.pad_ffn_input(o, k));
        let wc = wave_multiplier(self.row_family_waves(shape)?)?;
        if !ok || !Self::row_family_gemm_ex_worth(shape, launches, wc, rates) {
            return Ok(false);
        }
        if let Some(&ok) = self.row_family_gemm_ex.borrow().get(&shape) {
            return Ok(ok);
        }
        let s = &self.stream;
        s.require_eager("HIP GemmEx qual")?;
        s.context().bind_to_thread()?;
        let disjoint = scratch.is_none_or(|b| {
            [(0, 1), (0, 2), (1, 2)].into_iter().all(|(i, j)| {
                let ((a, al), (c, cl)) = (b[i], b[j]);
                a == 0 || c == 0 || a + al as u64 <= c || c + cl as u64 <= a
            })
        });
        ensure!(disjoint, "HIP GemmEx scratch overlap");
        let (mut owned, mut ptrs, mut reused) = (Vec::new(), [0u64; 3], true);
        for (i, &elems) in [o * k, r * k, r * o].iter().enumerate() {
            if let Some((p, span)) = scratch.map(|b| b[i])
                && p != 0
                && p.is_multiple_of(256)
                && span >= elems * 2
            {
                ptrs[i] = p;
            } else {
                reused = false;
                let mut buf = unsafe { s.alloc::<bf16>(elems)? };
                ptrs[i] = buf.device_ptr_mut(s).0;
                owned.push(buf);
            }
        }
        let (period, ref_rows) = (r.min(64), r.min(2048));
        let (ws, xa, _) = super::row_invariance_inputs(false, o.min(384), k, [period, 0]);
        self.fill_tiled_bf16_ptr(&s.clone_htod(&ws)?, ptrs[0], o * k)?;
        self.fill_tiled_bf16_ptr(&s.clone_htod(&xa)?, ptrs[1], r * k)?;
        let (ev0, ev1) = (s.context().new_event(None)?, s.context().new_event(None)?);
        let time = |f: &dyn Fn() -> Result<()>| -> Result<f64> {
            ev0.record(s)?;
            f()?;
            ev1.record(s)?;
            ev1.synchronize()?;
            let ms = f64::from(ev0.elapsed_ms(&ev1)?);
            ensure!(ms.is_finite() && ms > 0.0, "HIP qual timing: {ms}");
            Ok(ms)
        };
        let rsh = [
            shape,
            LinearShape {
                rows: ref_rows,
                ..shape
            },
        ];
        let wmma_ref_ms =
            time(&|| self.launch_row_invariant_wmma(rsh, ptrs, [1.0, 0.0], 0, 0, None))?;
        // Extrapolate from ref_rows <= 2048 with 0.98 factor.
        let scale = if ref_rows < r {
            r as f64 / ref_rows as f64 * 0.98
        } else {
            1.0
        };
        let (wmma_ms, mut rh) = (wmma_ref_ms * scale, vec![bf16::ZERO; period * o]);
        unsafe { s.copy_raw(rh.as_mut_ptr() as u64, ptrs[2], rh.len() * 2, 2)? };
        s.synchronize()?;
        let ok_ref = crate::format::tensors::first_nonfinite_half(&rh, false).is_none()
            && rh.iter().any(|v| v.to_f32() != 0.0);
        ensure!(ok_ref, "HIP WMMA qual ref invalid");
        let y_ref = s.clone_htod(&rh)?;
        unsafe { s.memset_bytes(ptrs[2], 0xff, r * o * 2)? };
        let run_ex = || self.launch_dense_candidate(shape, DenseBackend::GemmEx, None, ptrs);
        let ms1 = time(&run_ex)?;
        let [diffs, nf, nz] = self.compare_row_repeat_bf16(ptrs[2], &y_ref, [r, o, period])?;
        ensure!(
            nf == 0 && nz > 0,
            "HIP GemmEx qual invalid: nf={nf} nz={nz}"
        );
        let (use_ex, ex_ms) = if diffs != 0 || ms1 <= 0.95 * wmma_ms {
            (diffs == 0, ms1)
        } else {
            let ms2 = time(&run_ex)?;
            (ms2 <= 0.95 * wmma_ms, ms2)
        };
        self.row_family_gemm_ex.borrow_mut().insert(shape, use_ex);
        if crate::backend::diagnostics_enabled() {
            let sel = self.row_family_wmma_label(shape);
            eprintln!(
                "{}",
                serde_json::json!({"hip_row_family_gemm_ex": {
                    "rows": r, "output": o, "input": k, "selected": sel, "bit_exact": diffs == 0,
                    "ref_rows": ref_rows, "reused_scratch": reused,
                    "wmma_ref_ms": wmma_ref_ms, "wmma_ms": wmma_ms, "gemmex_ms": ex_ms
                }})
            );
        }
        Ok(use_ex)
    }

    #[cfg(test)]
    pub(crate) fn row_family_identity(&self, shape: LinearShape) -> Result<String> {
        let plans = self.family_plans.borrow();
        match plans.get(&shape).context("row family plan missing")? {
            Some(lt) => Ok(format!(
                "hipblaslt:{}",
                lt.choice.algorithm.context("row family algo")?
            )),
            None => Ok(self.row_family_wmma_label(shape).to_owned()),
        }
    }

    pub(crate) fn prepare_row_family(&self, shape: LinearShape) -> Result<()> {
        checked_dims(shape.rows, shape.output, shape.input)?;
        let family = *self
            .row_families
            .borrow()
            .get(&(shape.output, shape.input))
            .context("row family was not bound")?;
        if self.family_plans.borrow().contains_key(&shape) {
            return Ok(());
        }
        let plan =
            match family {
                RowFamily::Library { algorithm, index } => Some(Arc::new(
                    self.build_fixed_lt_plan(shape, (algorithm, index), None, false, &[0.0, 1.0])?,
                )),
                RowFamily::Wmma => {
                    let [gx, gy, _] = crate::backend::gpu::max_grid_dim(self.stream.context())?;
                    ensure!(
                        shape.output.div_ceil(64) <= gx as usize
                            && shape.rows.div_ceil(64) <= gy as usize,
                        "HIP row-family grid exceeds device limit for {shape:?}"
                    );
                    None
                }
            };
        self.family_plans.borrow_mut().insert(shape, plan);
        Ok(())
    }

    pub(crate) fn fixed_workspace(&self, shape: LinearShape, family: bool) -> Result<usize> {
        if family {
            self.prepare_row_family(shape)?;
            return Ok(0);
        }
        self.prepare_fixed(
            u32::try_from(shape.rows)?,
            u32::try_from(shape.output)?,
            u32::try_from(shape.input)?,
        )?;
        let plan_ws = self
            .plans
            .borrow()
            .get(&(shape, None, LinearBiasMode::BeforeOutputRound))
            .context("fixed workspace plan missing")?
            .choice
            .workspace;
        Ok(if plan_ws > self.workspace_bytes() {
            plan_ws
        } else {
            0
        })
    }

    pub(crate) fn bind_lower_wave(&self, shape: LinearShape) -> Result<()> {
        let key = (shape, None, LinearBiasMode::BeforeOutputRound);
        let (waves, algo_count, has_lt_algo) = {
            let plans = self.plans.borrow();
            let plan = plans.get(&key).context("fixed linear cost plan missing")?;
            (
                f64::from(plan.waves),
                plan.algo_count,
                plan.choice.algorithm.is_some(),
            )
        };
        if !has_lt_algo || algo_count < 2 {
            return Ok(());
        }
        let alternative = Arc::new(self.build_lt_plan(shape, shape.input, 1, &[0.0])?);
        let index = lower_wave_index(&[waves, f64::from(alternative.waves)])?;
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"h3_down_wave":{
                    "rows": shape.rows, "output": shape.output, "input": shape.input,
                    "waves0": waves, "waves1": alternative.waves, "index": index
                }})
            );
        }
        if index == 0 {
            return Ok(());
        }
        self.bind_workspace(alternative.choice.workspace)?;
        self.plans.borrow_mut().insert(key, alternative);
        Ok(())
    }

    pub(crate) fn fixed_plan_cost(
        &self,
        shape: LinearShape,
        describe: bool,
        family: bool,
    ) -> Result<(f64, usize)> {
        if family {
            self.prepare_row_family(shape)?;
            let lt_plan = self
                .family_plans
                .borrow()
                .get(&shape)
                .cloned()
                .context("row family plan missing")?;
            if let Some(lt) = lt_plan {
                let metrics = self.solution_metrics(shape, &lt.algorithm)?;
                let waves = if lt.waves > 0.0 {
                    f64::from(lt.waves)
                } else {
                    metrics.waves
                };
                if describe && crate::backend::diagnostics_enabled() {
                    let (sol, kern) = self.algo_names(&lt.algorithm)?;
                    eprintln!(
                        "{}",
                        serde_json::json!({"hipblaslt_plan":{
                            "rows": shape.rows, "output": shape.output, "input": shape.input,
                            "family": true, "algorithm": lt.choice.algorithm,
                            "solution": sol, "kernel": kern,
                            "estimated_waves": waves, "workspace_bytes": lt.choice.workspace
                        }})
                    );
                }
                return Ok((wave_multiplier(waves)?, metrics.reduction));
            }
            let waves = self.row_family_waves(shape)?;
            let label = self.row_family_wmma_label(shape);
            if describe && crate::backend::diagnostics_enabled() {
                eprintln!(
                    "{}",
                    serde_json::json!({"hipblaslt_plan":{
                        "rows": shape.rows, "output": shape.output, "input": shape.input,
                        "family": true, "algorithm": null,
                        "solution": label, "kernel": label,
                        "estimated_waves": waves, "workspace_bytes": 0
                    }})
                );
            }
            return Ok((wave_multiplier(waves)?, 0));
        }
        self.prepare_fixed(
            u32::try_from(shape.rows)?,
            u32::try_from(shape.output)?,
            u32::try_from(shape.input)?,
        )?;
        let plan = Arc::clone(
            self.plans
                .borrow()
                .get(&(shape, None, LinearBiasMode::BeforeOutputRound))
                .context("fixed linear cost plan missing")?,
        );
        if plan.row_invariant {
            let waves = if plan.waves > 0.0 {
                f64::from(plan.waves)
            } else {
                self.row_family_waves(shape)?
            };
            if describe && crate::backend::diagnostics_enabled() {
                eprintln!(
                    "{}",
                    serde_json::json!({"hipblaslt_plan":{
                        "rows": shape.rows, "output": shape.output, "input": shape.input,
                        "family": false, "algorithm": null,
                        "solution": "gemm_bf16_row_invariant", "kernel": "gemm_bf16_row_invariant",
                        "estimated_waves": waves, "workspace_bytes": 0
                    }})
                );
            }
            return Ok((wave_multiplier(waves)?, 0));
        }
        let lt_plan = if plan.choice.algorithm.is_some() {
            None
        } else {
            Some(self.build_lt_plan(shape, shape.input, 0, &[0.0])?)
        };
        let active = lt_plan.as_ref().unwrap_or(&*plan);
        let metrics = self.solution_metrics(shape, &active.algorithm)?;
        let waves = if active.waves > 0.0 {
            f64::from(active.waves)
        } else {
            metrics.waves
        };
        let is_gemm_ex =
            plan.choice.algorithm.is_none() && !plan.row_invariant && plan.desc.is_null();
        let (sol, kern, alg_id, ws_bytes) = if is_gemm_ex {
            (
                "hipblasGemmEx".to_owned(),
                "hipblasGemmEx".to_owned(),
                None,
                0,
            )
        } else {
            let (sol, kern) = self.algo_names(&active.algorithm)?;
            (sol, kern, active.choice.algorithm, active.choice.workspace)
        };
        if describe && crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"hipblaslt_plan":{
                    "rows": shape.rows, "output": shape.output, "input": shape.input,
                    "family": false, "algorithm": alg_id,
                    "solution": sol, "kernel": kern,
                    "estimated_waves": waves, "workspace_bytes": ws_bytes
                }})
            );
        }
        Ok((wave_multiplier(waves)?, metrics.reduction))
    }

    pub(crate) fn linear_row_family(
        &self,
        weight: crate::backend::gpu::contracts::Tensor<bf16, 2>,
        x: crate::backend::gpu::contracts::Tensor<bf16, 2>,
        y: &mut crate::backend::gpu::contracts::TensorMut<bf16, 2>,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        self.accumulate_bound(weight, x, y, alpha, beta, true)
    }

    fn accumulate_bound(
        &self,
        weight: crate::backend::gpu::contracts::Tensor<bf16, 2>,
        x: crate::backend::gpu::contracts::Tensor<bf16, 2>,
        y: &mut crate::backend::gpu::contracts::TensorMut<bf16, 2>,
        alpha: f32,
        beta: f32,
        fixed: bool,
    ) -> Result<()> {
        weight.validate()?;
        x.validate()?;
        y.0.validate()?;
        let rows = x.shape[0] as usize;
        let input = x.shape[1] as usize;
        let output = weight.shape[0] as usize;
        checked_dims(rows, output, input)?;
        let (x_pitch, y_pitch) = (x.stride[0], y.0.stride[0]);
        ensure!(
            weight.shape == [output as u32, input as u32]
                && weight.stride == [input as u64, 1]
                && x.stride[1] == 1
                && x_pitch >= input as u64
                && y.0.shape == [rows as u32, output as u32]
                && y.0.stride[1] == 1
                && y_pitch >= output as u64
                && x_pitch <= i32::MAX as u64
                && y_pitch <= i32::MAX as u64,
            "accumulating linear requires dense [output,input] weights and unit-stride rows"
        );
        ensure!(alpha.is_finite(), "accumulating linear alpha {alpha}");
        if fixed {
            ensure!(
                beta == 0.0 || beta == 1.0,
                "linear beta must be zero or one"
            );
            crate::backend::gpu::ops::linear::disjoint(&weight, &y.0)?;
            crate::backend::gpu::ops::linear::disjoint(&x, &y.0)?;
            ensure!(
                [weight.ptr, x.ptr, y.0.ptr]
                    .iter()
                    .all(|p| p.is_multiple_of(256)),
                "fixed family pointer alignment"
            );
            ensure!(
                self.row_families.borrow().contains_key(&(output, input)),
                "accumulating row family not bound"
            );
            ensure!(
                y_pitch == output as u64,
                "fixed accumulating family requires dense output rows"
            );
            let shape = LinearShape {
                rows,
                output,
                input,
            };
            let lt_plan = self
                .family_plans
                .borrow()
                .get(&shape)
                .cloned()
                .context("accumulating family was not prepared")?;
            let padded = x_pitch != input as u64;
            let gemm_ex =
                lt_plan.is_none() && self.row_family_gemm_ex.borrow().get(&shape) == Some(&true);
            if padded {
                ensure!(
                    x_pitch == input as u64 + 128 && lt_plan.is_none() && !gemm_ex,
                    "invalid X pitch"
                );
                x.validate()?;
            }
            let ptrs = [weight.ptr, x.ptr, y.0.ptr];
            if let Some(plan) = lt_plan {
                return self.launch_lt_plan(&plan, ptrs, alpha, beta);
            }
            if row_family_gemm_ex_dispatch(gemm_ex, padded, alpha, beta) {
                return self.launch_dense_candidate(shape, DenseBackend::GemmEx, None, ptrs);
            }
            return self.launch_row_invariant_wmma(
                [shape, shape],
                ptrs,
                [alpha, beta],
                0,
                0,
                padded.then_some([weight.stride[0] as i32, x_pitch as i32]),
            );
        }
        unsafe {
            self.bf16_gemm_scaled(
                LinearShape {
                    rows,
                    output,
                    input,
                },
                [weight.ptr, x.ptr, y.0.ptr],
                [input, x_pitch as usize, y_pitch as usize],
                [alpha, beta],
                None,
                false,
            )
        }
    }

    fn select_row_invariant_tile(
        &self,
        shape: LinearShape,
        pointers: [u64; 3],
    ) -> Result<(&CudaFunction, usize, usize, u32)> {
        let cu = positive_compute_units(self.stream.context().properties.compute_units)?;
        let grid_fits = |bout: usize, brow: usize, min_waves: usize| {
            shape.output.div_ceil(bout) * shape.rows.div_ceil(brow) >= min_waves * cu
        };
        let aligned_bk64 = shape.input.is_multiple_of(64)
            && pointers[0].is_multiple_of(16)
            && pointers[1].is_multiple_of(16);
        if shape.input >= 2048 && shape.output >= 256 {
            if let Some(f) = &self.row_invariant_64x128_bk64_pad
                && aligned_bk64
                && shape.rows >= 128
                && shape.output >= 2 * shape.rows
                && grid_fits(64, 128, 1)
            {
                return Ok((f, 64, 128, 128));
            }
            if let Some(f) = &self.row_invariant_128x64_bk64_pad
                && shape.rows >= 64
                && grid_fits(128, 64, 1)
            {
                return Ok((f, 128, 64, 256));
            }
            if let Some(f) = &self.row_invariant_64_bk64
                && shape.rows >= 64
                && grid_fits(64, 64, 2)
            {
                return Ok((f, 64, 64, 128));
            }
        }
        if let Some(f) = &self.row_invariant_128
            && shape.rows >= 128
            && shape.output >= 256
            && grid_fits(128, 128, 1)
        {
            return Ok((f, 128, 128, 256));
        }
        let f = self
            .row_invariant
            .as_ref()
            .context("HIP row-invariant WMMA kernel not bound")?;
        Ok((f, 64, 64, 128))
    }

    fn row_invariant_swz(shape: LinearShape, bout: usize, brow: usize) -> i32 {
        let gx = shape.output.div_ceil(bout);
        let gy = shape.rows.div_ceil(brow);
        let w_cap = (16 * 1024 * 1024 / (bout * shape.input * 2).max(1)).clamp(2, 8);
        let x_cap = (16 * 1024 * 1024 / (brow * shape.input * 2).max(1)).clamp(2, 8);
        if gx >= 2 * gy && gy >= 2 {
            gx.min(w_cap) as i32
        } else if gx > gy && gy >= 2 {
            -(gy.min(x_cap) as i32)
        } else if gy > gx && gx >= 2 {
            gx.min(w_cap) as i32
        } else if gx >= 2 && gy >= 2 {
            -(gy.min(4) as i32)
        } else {
            0
        }
    }

    fn launch_row_invariant_wmma(
        &self,
        [tile_shape, shape]: [LinearShape; 2],
        pointers: [u64; 3],
        scale: [f32; 2],
        bias_ptr: u64,
        bias_mode: i32,
        pitches: Option<[i32; 2]>,
    ) -> Result<()> {
        let (function, bout, brow, threads) = if pitches.is_some() {
            let f = self.row_invariant_pitched.as_ref();
            (f.context("missing pitched WMMA")?, 128, 64, 256)
        } else {
            self.select_row_invariant_tile(tile_shape, pointers)?
        };
        let [w, x, y] = pointers;
        let [alpha, beta] = scale;
        let (rows_i, out_i, in_i) = (shape.rows as i32, shape.output as i32, shape.input as i32);
        let gx = shape.output.div_ceil(bout);
        let gy = shape.rows.div_ceil(brow);
        let swz = Self::row_invariant_swz(shape, bout, brow);
        let grid_x = u32::try_from(gx)?;
        let grid_y = u32::try_from(gy)?;
        unsafe {
            let mut launch = self.stream.launch_builder(function);
            launch
                .arg(&w)
                .arg(&x)
                .arg(&y)
                .arg(&rows_i)
                .arg(&out_i)
                .arg(&in_i)
                .arg(&alpha)
                .arg(&beta)
                .arg(&bias_ptr)
                .arg(&bias_mode)
                .arg(&swz);
            if let Some([ldw, ldx]) = pitches {
                launch.arg(&ldw).arg(&ldx);
            }
            launch.launch(LaunchConfig {
                grid_dim: (grid_x, grid_y, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }

    fn linear_bf16_strided(
        &self,
        weight: crate::backend::gpu::contracts::Tensor<bf16, 2>,
        x: crate::backend::gpu::contracts::Tensor<bf16, 2>,
        y_ptr: u64,
        y_shape: [u32; 2],
        y_stride: [u64; 2],
        output_f32: bool,
    ) -> Result<()> {
        weight.validate()?;
        x.validate()?;
        let rows = x.shape[0] as usize;
        let input = x.shape[1] as usize;
        let output = weight.shape[0] as usize;
        checked_dims(rows, output, input)?;
        let (x_pitch, y_pitch) = (x.stride[0], y_stride[0]);
        ensure!(
            weight.shape == [output as u32, input as u32]
                && weight.stride == [input as u64, 1]
                && x.stride[1] == 1
                && x_pitch >= input as u64
                && y_shape == [rows as u32, output as u32]
                && y_stride[1] == 1
                && y_pitch >= output as u64
                && x_pitch <= i32::MAX as u64
                && y_pitch <= i32::MAX as u64,
            "HIP linear_bf16 requires dense weights and unit-stride rows"
        );
        unsafe {
            self.bf16_gemm_scaled(
                LinearShape {
                    rows,
                    output,
                    input,
                },
                [weight.ptr, x.ptr, y_ptr],
                [input, x_pitch as usize, y_pitch as usize],
                [1.0, 0.0],
                None,
                output_f32,
            )
        }
    }

    pub(crate) fn initial_lt_workspace_bytes(
        _arch: &crate::backend::setup::DeviceArchitecture,
    ) -> usize {
        4 * 1024 * 1024
    }

    pub(crate) fn gemm_bf16(
        &self,
        trans_a: bool,
        w: u64,
        x: u64,
        y: u64,
        [rows, output, input]: [usize; 3],
    ) -> Result<()> {
        checked_dims(rows, output, input)?;
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let op_a = if trans_a { 112 } else { 111 };
        let lda = if trans_a { input as i32 } else { output as i32 };
        unsafe {
            check(
                hipblasGemmEx(
                    self.handles.handle,
                    op_a,
                    111,
                    output as i32,
                    rows as i32,
                    input as i32,
                    (&alpha as *const f32).cast(),
                    w as *const c_void,
                    14,
                    lda,
                    x as *const c_void,
                    14,
                    input as i32,
                    (&beta as *const f32).cast(),
                    y as Handle,
                    14,
                    output as i32,
                    2,
                    160,
                ),
                "hipblasGemmEx BF16",
            )?;
        }
        Ok(())
    }

    /// Binds nothing: a stored-weight linear has no plan on this backend, its call goes through
    /// `hipblasGemmEx`.
    pub(crate) fn prepare_fixed_stored_weight(
        &self,
        rows: u32,
        output: u32,
        input: u32,
    ) -> Result<()> {
        ensure!(
            [rows, output, input]
                .iter()
                .all(|&n| n > 0 && n <= i32::MAX as u32),
            "invalid stored-weight linear dimensions"
        );
        Ok(())
    }

    /// BF16 GEMM whose weight is read in its stored order `[input, output]`: `y = x @ weight`.
    pub(crate) fn linear_bf16_stored_weight(
        &self,
        weight: crate::backend::gpu::contracts::Tensor<bf16, 2>,
        x: crate::backend::gpu::contracts::Tensor<bf16, 2>,
        y: &mut crate::backend::gpu::contracts::TensorMut<bf16, 2>,
    ) -> Result<()> {
        weight.validate()?;
        x.validate()?;
        y.0.validate()?;
        ensure!(
            weight.stride == [u64::from(weight.shape[1]), 1]
                && x.shape[1] == weight.shape[0]
                && y.0.shape == [x.shape[0], weight.shape[1]]
                && x.stride == [u64::from(x.shape[1]), 1]
                && y.0.stride == [u64::from(weight.shape[1]), 1],
            "stored-weight linear shape rows={} output={} input={}",
            x.shape[0],
            weight.shape[1],
            weight.shape[0]
        );
        crate::backend::gpu::ops::linear::disjoint(&weight, &y.0)?;
        crate::backend::gpu::ops::linear::disjoint(&x, &y.0)?;
        self.gemm_bf16(
            false,
            weight.ptr,
            x.ptr,
            y.0.ptr,
            [
                x.shape[0] as usize,
                weight.shape[1] as usize,
                weight.shape[0] as usize,
            ],
        )
    }

    pub(crate) fn linear_bf16(
        &self,
        weight: crate::backend::gpu::contracts::Tensor<bf16, 2>,
        x: crate::backend::gpu::contracts::Tensor<bf16, 2>,
        y: &mut crate::backend::gpu::contracts::TensorMut<bf16, 2>,
    ) -> Result<()> {
        y.0.validate()?;
        self.linear_bf16_strided(weight, x, y.0.ptr, y.0.shape, y.0.stride, false)
    }

    #[cfg(test)]
    pub(crate) fn linear_bf16_to_f32(
        &self,
        weight: crate::backend::gpu::contracts::Tensor<bf16, 2>,
        x: crate::backend::gpu::contracts::Tensor<bf16, 2>,
        y: &mut crate::backend::gpu::contracts::TensorMut<f32, 2>,
    ) -> Result<()> {
        y.0.validate()?;
        self.linear_bf16_strided(weight, x, y.0.ptr, y.0.shape, y.0.stride, true)
    }

    #[cfg(test)]
    pub(crate) fn bound_plan_receipt(&self) -> Result<serde_json::Value> {
        let mut lt = Vec::new();
        for ((shape, bias, _mode), p) in self.plans.borrow().iter() {
            let (sol, kern) = if p.choice.algorithm.is_some() {
                self.algo_names(&p.algorithm)?
            } else if p.row_invariant && p.desc.is_null() {
                (
                    "gemm_bf16_row_invariant".to_owned(),
                    "gemm_bf16_row_invariant".to_owned(),
                )
            } else if !p.row_invariant && p.desc.is_null() {
                ("hipblasGemmEx".to_owned(), "hipblasGemmEx".to_owned())
            } else {
                (String::new(), String::new())
            };
            lt.push(serde_json::json!({
                "rows": shape.rows,
                "output": shape.output,
                "input": shape.input,
                "bias": bias.is_some(),
                "algo_index": p.choice.algorithm,
                "row_family": false,
                "workspace_bytes": p.choice.workspace,
                "waves": p.waves,
                "solution": sol,
                "kernel": kern,
            }));
        }
        for (&shape, plan) in self.family_plans.borrow().iter() {
            if let Some(p) = plan {
                let (sol, kern) = self.algo_names(&p.algorithm)?;
                lt.push(serde_json::json!({
                    "rows": shape.rows,
                    "output": shape.output,
                    "input": shape.input,
                    "bias": false,
                    "algo_index": p.choice.algorithm,
                    "row_family": true,
                    "workspace_bytes": p.choice.workspace,
                    "waves": p.waves,
                    "solution": sol,
                    "kernel": kern,
                }));
            } else {
                let label = self.row_family_wmma_label(shape);
                lt.push(serde_json::json!({
                    "rows": shape.rows,
                    "output": shape.output,
                    "input": shape.input,
                    "bias": false,
                    "algo_index": serde_json::Value::Null,
                    "row_family": true,
                    "workspace_bytes": 0,
                    "waves": self.row_family_waves(shape)? as f32,
                    "solution": label,
                    "kernel": label,
                }));
            }
        }
        ensure!(!lt.is_empty(), "fixed HIP Lt plans missing");
        Ok(serde_json::json!({
            "lt": lt,
            "pitched_plans": self.pitched_b.borrow().len(),
            "row_families": self.row_families.borrow().len(),
            "workspace_bytes": self.workspace_bytes(),
        }))
    }
}

#[cfg(test)]
mod tests;
