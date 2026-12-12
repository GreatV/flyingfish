mod dense;
mod fixed;
pub(crate) mod fp32;
mod output;

pub(crate) use output::*;

use crate::backend::cuda::Device;
use crate::backend::cuda::contracts;
use crate::backend::cuda::copy;
use crate::backend::cuda::cubin;
use crate::backend::cuda::ops::common as ops;
use crate::backend::cuda::ops::common::Ops;
use crate::backend::cuda::ops::linear;
use crate::backend::cuda::ops::linear::Fp8Ops;
use crate::backend::cuda::ops::linear::calibrate as linear_calibrate;

/// cuBLASLt heuristic candidates trialled per linear shape, alongside Skinny.
pub const LT_CANDIDATES: u32 = 2;

unsafe fn heuristic_algos(
    handle: sys::cublasLtHandle_t,
    desc: sys::cublasLtMatmulDesc_t,
    a: sys::cublasLtMatrixLayout_t,
    b: sys::cublasLtMatrixLayout_t,
    c: sys::cublasLtMatrixLayout_t,
    pref: sys::cublasLtMatmulPreference_t,
    limit: u32,
) -> Result<Vec<sys::cublasLtMatmulHeuristicResult_t>> {
    let mut results = vec![
        std::mem::MaybeUninit::<sys::cublasLtMatmulHeuristicResult_t>::uninit();
        limit as usize
    ];
    let mut count = 0i32;
    unsafe {
        sys::cublasLtMatmulAlgoGetHeuristic(
            handle,
            desc,
            a,
            b,
            c,
            c,
            pref,
            limit as i32,
            results.as_mut_ptr().cast(),
            &mut count,
        )
        .result()?;
    }
    ensure!(count >= 1, "cuBLASLt returned no algorithm");
    results.truncate(count as usize);
    let ok: Vec<sys::cublasLtMatmulHeuristicResult_t> = results
        .into_iter()
        .filter_map(|r| {
            let r = unsafe { r.assume_init() };
            r.state.result().is_ok().then_some(r)
        })
        .collect();
    ensure!(!ok.is_empty(), "cuBLASLt returned no successful algorithm");
    Ok(ok)
}
use crate::backend::cuda::ops::moe::route::ROUTE_LOGITS_WORKSPACE_BYTES;
use crate::backend::setup::{LinearChoice, LinearImpl, LinearShape, LtAlgorithm};
use anyhow::{Context, Result, ensure};
use cudarc::{
    cublas::{CudaBlas, Gemm, GemmConfig, sys as bs},
    cublaslt::{result as lt, sys},
    driver::{
        CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr, DevicePtrMut,
        LaunchConfig, PushKernelArg,
    },
};
use half::bf16;
use std::{
    cell::{RefCell, RefMut},
    collections::BTreeMap,
    mem::size_of,
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
};

/// Algorithm selection for one plan: a heuristic rank or a fixed algorithm.
enum PlanAlgo {
    Heuristic(u32),
    Fixed(sys::cublasLtMatmulAlgo_t),
}

#[derive(Clone, Copy)]
struct PlanOperands {
    ab: sys::cudaDataType_t,
    c: sys::cudaDataType_t,
    device_alpha: bool,
}

/// A plan over a strided batch: the count and, a batch, the offset of each operand in values;
/// the offset of the bias when its vectors differ a batch.
struct PlanBatch {
    count: i32,
    offsets: [i64; 3],
    bias: Option<i64>,
}

/// Config identity of a raw Lt algorithm struct.
fn algo_config(algo: &sys::cublasLtMatmulAlgo_t) -> Result<LtAlgorithm> {
    use sys::cublasLtMatmulAlgoConfigAttributes_t as A;
    let read = |attr: sys::cublasLtMatmulAlgoConfigAttributes_t, width: usize| -> Result<i64> {
        let mut value = 0i64;
        let mut written = 0usize;
        unsafe {
            sys::cublasLtMatmulAlgoConfigGetAttribute(
                algo,
                attr,
                (&mut value as *mut i64).cast(),
                width,
                &mut written,
            )
            .result()?;
        }
        ensure!(
            written == width,
            "Lt attribute {attr:?} returned {written} bytes"
        );
        Ok(value)
    };
    Ok(LtAlgorithm {
        id: read(A::CUBLASLT_ALGO_CONFIG_ID, size_of::<i32>())? as i32,
        tile: read(A::CUBLASLT_ALGO_CONFIG_TILE_ID, size_of::<i32>())? as i32,
        split_k: read(A::CUBLASLT_ALGO_CONFIG_SPLITK_NUM, size_of::<i32>())? as i32,
        reduction: read(A::CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, size_of::<i32>())? as i32,
        swizzle: read(A::CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, size_of::<i32>())? as i32,
        custom: read(A::CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, size_of::<i32>())? as i32,
        stages: read(A::CUBLASLT_ALGO_CONFIG_STAGES_ID, size_of::<i32>())? as i32,
        inner: read(A::CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, size_of::<u16>())? as u16,
        cluster: read(A::CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, size_of::<u16>())? as u16,
    })
}

/// One candidate of a row-invariant family with its counted occupancy at one row and at the verify rows.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowFamilyCandidate {
    pub(crate) id: LtAlgorithm,
    /// `None` when the candidate passed the row-invariance probe.
    pub(crate) rejected: Option<&'static str>,
    /// CTAs of the one-row plan; `None` when the algorithm's tile is undefined.
    pub(crate) ctas_one_row: Option<usize>,
    pub(crate) ctas_verify_rows: Option<usize>,
    pub(crate) waves_one_row: f32,
    pub(crate) reduction_launches: usize,
    pub(crate) workspace: usize,
    algo: sys::cublasLtMatmulAlgo_t,
}

/// Workspace bytes the covering row-family probe may use for its 577- and 317-row plans; a split-K candidate needs
/// split_k * 577 * output * 4 bytes there.
const ROW_FAMILY_PROBE_WORKSPACE_BYTES: usize = 64 << 20;

/// The M and N extents of a `cublasLtMatmulTile_t` id of the pinned headers; `None` for the undefined tile.
fn tile_extent(tile: i32) -> (Option<usize>, usize) {
    const TILES: [(usize, usize); 32] = [
        (0, 0),
        (8, 8),
        (8, 16),
        (16, 8),
        (8, 32),
        (16, 16),
        (32, 8),
        (8, 64),
        (16, 32),
        (32, 16),
        (64, 8),
        (32, 32),
        (32, 64),
        (64, 32),
        (32, 128),
        (64, 64),
        (128, 32),
        (64, 128),
        (128, 64),
        (64, 256),
        (128, 128),
        (256, 64),
        (64, 512),
        (128, 256),
        (256, 128),
        (512, 64),
        (64, 96),
        (96, 64),
        (96, 128),
        (128, 160),
        (160, 128),
        (192, 128),
    ];
    match usize::try_from(tile)
        .ok()
        .and_then(|index| TILES.get(index))
    {
        Some(&(0, _)) | None => (None, 0),
        Some(&(m, n)) => (Some(m), n),
    }
}

struct Plan {
    desc: sys::cublasLtMatmulDesc_t,
    a: sys::cublasLtMatrixLayout_t,
    b: sys::cublasLtMatrixLayout_t,
    c: sys::cublasLtMatrixLayout_t,
    pref: sys::cublasLtMatmulPreference_t,
    algo: Option<sys::cublasLtMatmulAlgo_t>,
    algo_index: u32,
    algo_count: usize,
    waves: f32,
    workspace: usize,
}

impl Plan {
    fn identity(&self) -> Result<LtAlgorithm> {
        algo_config(self.algo.as_ref().context("Lt algorithm missing")?)
    }

    fn attr(&self, attr: sys::cublasLtMatmulAlgoConfigAttributes_t) -> Result<i32> {
        let mut value = 0i32;
        let mut written = 0usize;
        unsafe {
            sys::cublasLtMatmulAlgoConfigGetAttribute(
                self.algo.as_ref().context("Lt algorithm missing")?,
                attr,
                (&mut value as *mut i32).cast(),
                size_of::<i32>(),
                &mut written,
            )
            .result()?;
        }
        ensure!(
            written == size_of::<i32>(),
            "Lt attribute {attr:?} returned {written} bytes"
        );
        Ok(value)
    }

    fn heuristic_candidates(
        &self,
        handle: sys::cublasLtHandle_t,
        limit: u32,
    ) -> Result<Vec<sys::cublasLtMatmulHeuristicResult_t>> {
        unsafe { heuristic_algos(handle, self.desc, self.a, self.b, self.c, self.pref, limit) }
    }

    fn describe(&self, rows: usize, output: usize, input: usize) -> Result<()> {
        use sys::cublasLtMatmulAlgoConfigAttributes_t as A;
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"cublaslt_plan":{"rows":rows,"output":output,"input":input,
                "id":self.attr(A::CUBLASLT_ALGO_CONFIG_ID)?,"tile":self.attr(A::CUBLASLT_ALGO_CONFIG_TILE_ID)?,
                "split_k":self.attr(A::CUBLASLT_ALGO_CONFIG_SPLITK_NUM)?,"reduction_scheme":self.attr(A::CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME)?,
                "estimated_waves":self.waves,"workspace_bytes":self.workspace}})
            );
        }
        Ok(())
    }

    fn new(
        handle: sys::cublasLtHandle_t,
        rows: usize,
        output: usize,
        input: usize,
        workspace: usize,
        algo_index: u32,
        ab: sys::cudaDataType_t,
    ) -> Result<Self> {
        Self::build(
            handle,
            (rows, output, input, input),
            workspace,
            None,
            PlanOperands {
                ab,
                c: ab,
                device_alpha: false,
            },
            PlanAlgo::Heuristic(algo_index),
        )
    }

    /// F16-input plan bound to the heuristic first result, the reference
    /// library's pick for plain F16 linears.
    fn new_f16(
        handle: sys::cublasLtHandle_t,
        rows: usize,
        output: usize,
        input: usize,
        workspace: usize,
        algo_index: u32,
    ) -> Result<Self> {
        Self::build(
            handle,
            (rows, output, input, input),
            workspace,
            None,
            PlanOperands {
                ab: sys::cudaDataType_t::CUDA_R_16F,
                c: sys::cudaDataType_t::CUDA_R_16F,
                device_alpha: false,
            },
            PlanAlgo::Heuristic(algo_index),
        )
    }

    /// F32-output variant of the plain plan: same geometry and heuristic
    /// contract, C/D stored as CUDA_R_32F.
    fn new_f32_out(
        handle: sys::cublasLtHandle_t,
        rows: usize,
        output: usize,
        input: usize,
        workspace: usize,
        algo_index: u32,
        half: sys::cudaDataType_t,
    ) -> Result<Self> {
        Self::build(
            handle,
            (rows, output, input, input),
            workspace,
            None,
            PlanOperands {
                ab: half,
                c: sys::cudaDataType_t::CUDA_R_32F,
                device_alpha: false,
            },
            PlanAlgo::Heuristic(algo_index),
        )
    }

    /// Geometry tuple is `(rows, output, input, b_ld)`.
    fn build(
        handle: sys::cublasLtHandle_t,
        geometry: (usize, usize, usize, usize),
        workspace: usize,
        bias: Option<u64>,
        operands: PlanOperands,
        select: PlanAlgo,
    ) -> Result<Self> {
        Self::build_with(handle, geometry, workspace, bias, operands, select, None)
    }

    /// `batch` makes the plan a strided batch.
    fn build_with(
        handle: sys::cublasLtHandle_t,
        geometry: (usize, usize, usize, usize),
        workspace: usize,
        bias: Option<u64>,
        operands: PlanOperands,
        select: PlanAlgo,
        batch: Option<PlanBatch>,
    ) -> Result<Self> {
        let (rows, output, input, b_ld) = geometry;
        let b_ld = i64::try_from(b_ld).context("Lt B leading dimension")?;
        ensure!(
            b_ld >= i64::try_from(input).context("Lt K")?,
            "Lt B leading dimension {b_ld} is below K {input}"
        );
        let mut p = Self {
            desc: std::ptr::null_mut(),
            a: std::ptr::null_mut(),
            b: std::ptr::null_mut(),
            c: std::ptr::null_mut(),
            pref: std::ptr::null_mut(),
            algo: None,
            algo_index: 0,
            algo_count: 0,
            waves: 0.0,
            workspace: 0,
        };
        p.desc = lt::create_matmul_desc(
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            cuda_lt_dtype(lt_compute_operand()),
        )?;
        let transpose = 1i32;
        unsafe {
            lt::set_matmul_desc_attribute(
                p.desc,
                sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                (&transpose as *const i32).cast(),
                size_of::<i32>(),
            )?;
            if operands.device_alpha {
                let pointer_mode = sys::cublasLtPointerMode_t::CUBLASLT_POINTER_MODE_DEVICE as i32;
                lt::set_matmul_desc_attribute(
                    p.desc,
                    sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_POINTER_MODE,
                    (&pointer_mode as *const i32).cast(),
                    size_of::<i32>(),
                )?;
            }
        }
        let dtype = operands.ab;
        if let Some(ptr) = bias {
            let epilogue = sys::cublasLtEpilogue_t::CUBLASLT_EPILOGUE_BIAS;
            unsafe {
                lt::set_matmul_desc_attribute(
                    p.desc,
                    sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_EPILOGUE,
                    (&epilogue as *const sys::cublasLtEpilogue_t).cast(),
                    size_of::<sys::cublasLtEpilogue_t>(),
                )?;
                lt::set_matmul_desc_attribute(
                    p.desc,
                    sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                    (&ptr as *const u64).cast(),
                    size_of::<u64>(),
                )?;
                lt::set_matmul_desc_attribute(
                    p.desc,
                    sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                    (&operands.c as *const sys::cudaDataType_t).cast(),
                    size_of::<sys::cudaDataType_t>(),
                )?;
            }
        }
        p.a = lt::create_matrix_layout(dtype, input as u64, output as u64, input as i64)?;
        p.b = lt::create_matrix_layout(dtype, input as u64, rows as u64, b_ld)?;
        p.c = lt::create_matrix_layout(operands.c, output as u64, rows as u64, output as i64)?;
        if let Some(batch) = batch {
            for (layout, offset) in [p.a, p.b, p.c].into_iter().zip(batch.offsets) {
                unsafe {
                    lt::set_matrix_layout_attribute(
                        layout,
                        sys::cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                        (&batch.count as *const i32).cast(),
                        size_of::<i32>(),
                    )?;
                    lt::set_matrix_layout_attribute(
                        layout,
                        sys::cublasLtMatrixLayoutAttribute_t::CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                        (&offset as *const i64).cast(),
                        size_of::<i64>(),
                    )?;
                }
            }
            if let Some(stride) = batch.bias
                && bias.is_some()
            {
                unsafe {
                    lt::set_matmul_desc_attribute(
                        p.desc,
                        sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE,
                        (&stride as *const i64).cast(),
                        size_of::<i64>(),
                    )?;
                }
            }
        }
        p.pref = lt::create_matmul_pref()?;
        unsafe {
            // Biased and zero-workspace plans are single-pass; split-K bias epilogues round before bias.
            let reduction_mask = if bias.is_some() || workspace == 0 {
                sys::cublasLtReductionScheme_t::CUBLASLT_REDUCTION_SCHEME_NONE as u32
            } else {
                sys::cublasLtReductionScheme_t::CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE as u32
            };
            lt::set_matmul_pref_attribute(p.pref, sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                (&reduction_mask as *const u32).cast(), size_of::<u32>())?;
            lt::set_matmul_pref_attribute(
                p.pref,
                sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                (&workspace as *const usize).cast(),
                size_of::<usize>(),
            )?;
            let checked = match select {
                PlanAlgo::Heuristic(index) => {
                    let algos =
                        heuristic_algos(handle, p.desc, p.a, p.b, p.c, p.pref, LT_CANDIDATES)?;
                    ensure!(
                        (index as usize) < algos.len(),
                        "Lt heuristic returned {} algos; index {index} unavailable",
                        algos.len()
                    );
                    p.algo_count = algos.len();
                    let heuristic = &algos[index as usize];
                    heuristic.state.result()?;
                    p.waves = heuristic.wavesCount;
                    p.workspace = heuristic.workspaceSize;
                    p.algo = Some(heuristic.algo);
                    p.algo_index = index;
                    None
                }
                PlanAlgo::Fixed(algo) => Some(algo),
            };
            if let Some(algo) = checked {
                let mut result = std::mem::MaybeUninit::uninit();
                sys::cublasLtMatmulAlgoCheck(
                    handle,
                    p.desc,
                    p.a,
                    p.b,
                    p.c,
                    p.c,
                    &algo,
                    result.as_mut_ptr(),
                )
                .result()
                .with_context(|| {
                    format!("fixed Lt AlgoCheck rows={rows} output={output} input={input}")
                })?;
                let result = result.assume_init();
                result.state.result()?;
                p.algo = Some(algo);
                p.waves = result.wavesCount;
                p.workspace = result.workspaceSize;
                p.algo_count = 1;
            }
        }
        let split_k =
            p.attr(sys::cublasLtMatmulAlgoConfigAttributes_t::CUBLASLT_ALGO_CONFIG_SPLITK_NUM)?;
        let reduction = p.attr(
            sys::cublasLtMatmulAlgoConfigAttributes_t::CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
        )?;
        if bias.is_some() {
            ensure!(
                split_k == 1
                    && reduction
                        == sys::cublasLtReductionScheme_t::CUBLASLT_REDUCTION_SCHEME_NONE as i32,
                "biased Lt plan must add bias before output rounding: split_k={split_k}, reduction={reduction}"
            );
        }
        ensure!(
            split_k <= 1
                || reduction
                    == sys::cublasLtReductionScheme_t::CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE
                        as i32,
            "Lt selected non-FP32 split-K reduction {reduction}"
        );
        Ok(p)
    }
}

impl Drop for Plan {
    fn drop(&mut self) {
        unsafe {
            for (name, x) in [
                ("destroy Lt layout A", self.a),
                ("destroy Lt layout B", self.b),
                ("destroy Lt layout C", self.c),
            ] {
                if !x.is_null() {
                    drop_result(name, lt::destroy_matrix_layout(x));
                }
            }
            if !self.desc.is_null() {
                drop_result("destroy Lt descriptor", lt::destroy_matmul_desc(self.desc));
            }
            if !self.pref.is_null() {
                drop_result("destroy Lt preference", lt::destroy_matmul_pref(self.pref));
            }
        }
    }
}

/// Lt GEMM plans for the MoE route logits: BF16 or FP16 operands, CUBLAS_COMPUTE_32F,
/// F32 output. Plans are bound on first use per geometry; the
/// workspace is preallocated so captured launches perform no allocation.
pub(crate) struct RouteLogits {
    handle: sys::cublasLtHandle_t,
    half_dtype: sys::cudaDataType_t,
    stream: Arc<CudaStream>,
    workspace: CudaSlice<u8>,
    workspace_ptr: u64,
    plans: RouteLogitsPlans,
}

/// Keyed by (rows, experts, hidden): (BF16-out prefill plan, F32-out plan).
/// Keyed by (rows, experts, hidden).
type RouteLogitsPlans = RefCell<BTreeMap<(usize, usize, usize), Plan>>;

impl RouteLogits {
    pub(crate) fn new(stream: &Arc<CudaStream>) -> Result<Self> {
        let sm = crate::backend::cuda::cubin::capability(stream.context())?;
        let half_dtype =
            cuda_lt_dtype(crate::backend::setup::DeviceArchitecture::Cuda(sm).published_bf16_lt());
        let handle = lt::create_handle()?;
        let workspace = stream.alloc_zeros::<u8>(ROUTE_LOGITS_WORKSPACE_BYTES)?;
        let workspace_ptr = {
            use cudarc::driver::DevicePtr;
            let (ptr, _guard) = workspace.device_ptr(stream);
            ptr
        };
        Ok(Self {
            handle,
            half_dtype,
            stream: stream.clone(),
            workspace,
            workspace_ptr,
            plans: RefCell::new(BTreeMap::new()),
        })
    }

    pub(crate) fn plan_for(&self, rows: usize, experts: usize, hidden: usize) -> Result<()> {
        if self.plans.borrow().contains_key(&(rows, experts, hidden)) {
            return Ok(());
        }
        let workspace = self.workspace.len();
        let plan = Plan::new_f32_out(
            self.handle,
            rows,
            experts,
            hidden,
            workspace,
            0,
            self.half_dtype,
        )?;
        self.plans
            .borrow_mut()
            .insert((rows, experts, hidden), plan);
        Ok(())
    }

    pub(crate) fn matmul_f32(
        &self,
        weight: &crate::backend::cuda::contracts::Tensor<bf16, 2>,
        x: &crate::backend::cuda::contracts::Tensor<bf16, 2>,
        y: &crate::backend::cuda::contracts::Tensor<f32, 2>,
    ) -> Result<()> {
        let plans = self.plans.borrow();
        let p = plans
            .get(&(
                x.shape[0] as usize,
                weight.shape[0] as usize,
                weight.shape[1] as usize,
            ))
            .expect("route logits F32 plan bound before run");
        let alpha = 1f32;
        let beta = 0f32;
        unsafe {
            lt::matmul(
                self.handle,
                p.desc,
                (&alpha as *const f32).cast(),
                (&beta as *const f32).cast(),
                weight.ptr as _,
                p.a,
                x.ptr as _,
                p.b,
                y.ptr as _,
                p.c,
                y.ptr as _,
                p.c,
                p.algo.as_ref().context("route logits F32 algo missing")?,
                self.workspace_ptr as _,
                self.workspace.len(),
                self.stream.cu_stream() as _,
            )?;
        }
        Ok(())
    }
}

impl Drop for RouteLogits {
    fn drop(&mut self) {
        unsafe {
            drop_result(
                "destroy route logits Lt handle",
                lt::destroy_handle(self.handle),
            );
        }
    }
}

type LinearPlans = RefCell<BTreeMap<(usize, usize, usize, u32, bool), Plan>>;

/// A strided-batch biased linear: `batch` matmuls of `rows × output × input`; the weights, the
/// inputs and the outputs sit `offsets` values apart a batch, the biases `bias_stride` values apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct BatchedLinear {
    pub rows: usize,
    pub output: usize,
    pub input: usize,
    pub batch: usize,
    pub offsets: [i64; 3],
    pub bias_stride: i64,
}

fn biased_group_dtypes(half: sys::cudaDataType_t) -> (sys::cudaDataType_t, sys::cudaDataType_t) {
    (half, half)
}

fn cuda_lt_dtype(operand: LtOperand) -> sys::cudaDataType_t {
    match operand {
        LtOperand::F32 => sys::cudaDataType_t::CUDA_R_32F,
        LtOperand::F16 => sys::cudaDataType_t::CUDA_R_16F,
        LtOperand::Bf16 => sys::cudaDataType_t::CUDA_R_16BF,
    }
}

fn cuda_bs_dtype(half: sys::cudaDataType_t) -> Result<bs::cudaDataType_t> {
    match half {
        sys::cudaDataType_t::CUDA_R_16F => Ok(bs::cudaDataType_t::CUDA_R_16F),
        sys::cudaDataType_t::CUDA_R_16BF => Ok(bs::cudaDataType_t::CUDA_R_16BF),
        other => anyhow::bail!("unsupported stored half dtype {other:?}"),
    }
}

struct SkinnyLaunch {
    buckets: [LaunchConfig; 2],
    tiny: bool,
}

pub struct Blas {
    choices: RefCell<BTreeMap<LinearShape, (LinearChoice, u32)>>,
    coverage: Option<(usize, std::collections::BTreeSet<(usize, usize)>)>,
    calibration: linear_calibrate::Environment,
    fp8: Option<Fp8Ops>,
    nvfp4: Option<crate::backend::cuda::ops::linear::NvFp4Ops>,
    skinny: CudaFunction,
    skinny_fault: Option<Arc<crate::backend::cuda::ops::linear::skinny_fault::StoreFault>>,
    skinny_device: (usize, usize),
    memory_bytes_per_second: f64,
    skinny_plans: RefCell<BTreeMap<(usize, usize), SkinnyLaunch>>,
    invariant_rows: usize,
    plans: LinearPlans,
    #[cfg(test)]
    dense_parents: RefCell<BTreeMap<(LinearShape, bool), Plan>>,
    pitched_b: RefCell<BTreeMap<(usize, usize, usize, usize), Plan>>,
    row_families: RefCell<BTreeMap<(usize, usize), (sys::cublasLtMatmulAlgo_t, usize)>>,
    biased_families: RefCell<BTreeMap<(usize, usize, usize), sys::cublasLtMatmulAlgo_t>>,
    biased_plans: RefCell<
        BTreeMap<
            (
                LinearShape,
                u64,
                crate::backend::cuda::ops::linear::LinearBiasMode,
            ),
            Plan,
        >,
    >,
    batched_biased: RefCell<BTreeMap<(BatchedLinear, u64), Plan>>,
    wide_plans: RefCell<BTreeMap<(LinearShape, u8), Plan>>,
    wide_families: RefCell<BTreeMap<(usize, usize), sys::cublasLtMatmulAlgo_t>>,
    biased_f32_out: RefCell<BTreeMap<(LinearShape, u64), Plan>>,
    // F32 bias storage. Dropped after the Lt descriptors, which keep this pointer.
    biased_f32_bias: RefCell<BTreeMap<u64, CudaSlice<f32>>>,
    f16_reference: bool,
    f16_plans: RefCell<BTreeMap<LinearShape, Plan>>,
    bias_add: Option<CudaFunction>,
    bias_fill_f16: Option<CudaFunction>,
    handle: sys::cublasLtHandle_t,
    half_dtype: sys::cudaDataType_t,
    decode: CudaBlas,
    workspace: RefCell<CudaSlice<u8>>,
    stream: Arc<CudaStream>,
    closure: Rc<crate::backend::cuda::calibrate::closure::Closure>,
}

/// Bounds the i32-cast paths (rows == 1 cuBLAS and skinny); the cuBLASLt path passes u64/i64 layouts.
fn checked_dims(rows: usize, output: usize, input: usize) -> Result<()> {
    ensure!(
        rows > 0
            && output > 0
            && input > 0
            && rows <= i32::MAX as usize
            && output <= i32::MAX as usize
            && input <= i32::MAX as usize,
        "linear dimensions must fit i32: rows={rows} output={output} input={input}"
    );
    Ok(())
}

fn algorithm_index(candidates: &[LinearImpl], implementation: &LinearImpl) -> Result<u32> {
    if *implementation == LinearImpl::Skinny {
        return Ok(0);
    }
    let matches: Vec<_> = candidates
        .iter()
        .enumerate()
        .filter(|(_, candidate)| *candidate == implementation)
        .map(|(index, _)| index)
        .collect();
    ensure!(
        matches.len() == 1,
        "frozen algorithm {implementation:?} has {} matches in current Lt candidates {candidates:?}",
        matches.len()
    );
    Ok(matches[0] as u32)
}

pub(crate) struct F32Workspace<'a> {
    blas: &'a Blas,
    _workspace: RefMut<'a, CudaSlice<u8>>,
}

impl Drop for F32Workspace<'_> {
    fn drop(&mut self) {
        let result = unsafe {
            cudarc::cublas::result::set_stream(
                *self.blas.decode.handle(),
                self.blas.stream.cu_stream() as _,
            )
        };
        drop_result("restore cuBLAS default F32 workspace", result);
    }
}

impl Blas {
    /// The decode handle uses the default pool outside the exclusive workspace guard.
    pub(crate) fn bind_f32_workspace(&self) -> Result<F32Workspace<'_>> {
        let workspace = self
            .workspace
            .try_borrow_mut()
            .context("cuBLAS F32 workspace is already borrowed")?;
        {
            let (ptr, _read) = workspace.device_ptr(&self.stream);
            unsafe {
                bs::cublasSetWorkspace_v2(
                    *self.decode.handle(),
                    ptr as *mut core::ffi::c_void,
                    workspace.len(),
                )
                .result()
                .context("cublasSetWorkspace")?;
            }
        }
        Ok(F32Workspace {
            blas: self,
            _workspace: workspace,
        })
    }

    #[cfg(test)]
    pub(in crate::backend::cuda) fn calibration_identity_gate(
        device: &Device,
        ops: &Ops,
        runtime: &Path,
    ) -> Result<()> {
        use std::collections::BTreeSet;
        let stream = &device.stream;
        let mut discriminating = 0;
        for (output, input) in [(2048, 2048), (12288, 2048), (2048, 6144)] {
            let shape = LinearShape {
                rows: 8,
                output,
                input,
            };
            let mut blas = Self::new(
                device,
                ops,
                runtime,
                Rc::new(crate::backend::cuda::calibrate::closure::Closure::new(
                    true,
                    "Lt identity gate".into(),
                )),
            )?;
            let w = stream.clone_htod(&crate::backend::cuda::random(output * input, 13))?;
            let x = stream.clone_htod(&crate::backend::cuda::random(8 * input, 17))?;
            blas.calibrate_shape(&w, &x.slice(..), shape, &mut None)?;
            let candidates = blas.candidates(shape)?;
            let Some(other) = candidates
                .iter()
                .position(|candidate| *candidate != candidates[0])
            else {
                println!("Lt identity cell {shape:?} has one distinct candidate");
                continue;
            };
            discriminating += 1;
            let path = blas.choice_path(shape);
            let cold = std::fs::read(&path)?;
            let mut cache: serde_json::Value = serde_json::from_slice(&cold)?;
            let trials = cache["trials"]
                .as_array_mut()
                .context("Lt trials missing")?;
            for (i, trial) in trials.iter_mut().enumerate() {
                let median = (i + 1) as f64;
                trial["median_us"] = median.into();
                trial["p10_us"] = median.into();
                trial["p90_us"] = median.into();
            }
            let implementation = serde_json::to_value(&candidates[0])?;
            cache["choice"]["implementation"] = implementation.clone();
            cache["choice"]["median_us"] = 1.0.into();
            let frozen = serde_json::to_vec_pretty(&cache)?;
            std::fs::write(&path, &frozen)?;
            let mut y = stream.alloc_zeros::<bf16>(8 * output)?;
            blas.cublas(&w, &x.slice(..), &mut y.slice_mut(..), shape, 0)?;
            let expected = stream.clone_dtoh(&y)?;
            {
                let mut plans = blas.plans.borrow_mut();
                let first = plans
                    .remove(&(8, output, input, 0, false))
                    .context("first Lt plan missing")?;
                let second = plans
                    .remove(&(8, output, input, other as u32, false))
                    .context("second Lt plan missing")?;
                plans.insert((8, output, input, 0, false), second);
                plans.insert((8, output, input, other as u32, false), first);
            }
            blas.choices.borrow_mut().clear();
            blas.load_choices(&BTreeSet::from([shape]))?;
            let index = blas
                .choices
                .borrow()
                .get(&shape)
                .context("bound choice missing")?
                .1;
            let actual_identity = blas
                .plans
                .borrow()
                .get(&(8, output, input, index, false))
                .context("bound Lt plan missing")?
                .identity()?;
            ensure!(
                LinearImpl::CublasLt(actual_identity) == candidates[0],
                "DEFECT Lt identity binding after reorder: expected={:?} actual={actual_identity:?} index={index}",
                candidates[0]
            );
            for graph in [false, true] {
                if graph {
                    stream.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                }
                blas.linear(&w, &x.slice(..), &mut y.slice_mut(..), 8, output, input)?;
                if graph {
                    let captured = crate::backend::cuda::ops::linear::skinny_fault::end_capture(
                        stream.clone(),
                        cudarc::driver::sys::CUgraphInstantiate_flags(0),
                    )?
                    .context("Lt gate captured no graph")?;
                    captured.launch()?;
                    stream.synchronize()?;
                }
                let actual = stream.clone_dtoh(&y)?;
                ensure!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "DEFECT Lt identity output changed after reuse {shape:?} graph={graph}"
                );
            }
            ensure!(
                std::fs::read(&path)? == frozen,
                "Lt cache changed during reuse"
            );
            let wrong_tile = i32::MAX;
            cache["choice"]["implementation"]["CublasLt"]["tile"] = wrong_tile.into();
            cache["trials"][0]["implementation"]["CublasLt"]["tile"] = wrong_tile.into();
            std::fs::write(&path, serde_json::to_vec(&cache)?)?;
            blas.choices.borrow_mut().clear();
            ensure!(
                blas.load_choices(&BTreeSet::from([shape])).is_err(),
                "invalid Lt tile was accepted"
            );
            std::fs::write(&path, &frozen)?;
            println!(
                "PASS calibration_lt_identity shape={shape:?} id={} tile={} reordered_index={index} eager_graph_bits=0 missing_tile=rejected fixture=planted_frozen_choice",
                actual_identity.id, actual_identity.tile
            );
        }
        ensure!(
            discriminating > 0,
            "no native Lt shape distinguishes reordered algorithm identities"
        );
        Ok(())
    }

    pub(crate) fn initial_lt_workspace_bytes(
        arch: &crate::backend::setup::DeviceArchitecture,
    ) -> usize {
        match arch {
            crate::backend::setup::DeviceArchitecture::Cuda(sm) if *sm >= 90 => 32 * 1024 * 1024,
            _ => 4 * 1024 * 1024,
        }
    }

    pub(crate) fn new(
        device: &Device,
        ops: &Ops,
        runtime: &Path,
        closure: Rc<crate::backend::cuda::calibrate::closure::Closure>,
    ) -> Result<Self> {
        device.info.require_cuda_tensor_ops("gemm_skinny")?;
        let half_dtype = cuda_lt_dtype(device.info.arch.published_bf16_lt());
        ensure!(
            cuda_lt_dtype(device.info.arch.published_f32_lt()) == sys::cudaDataType_t::CUDA_R_32F,
            "published F32 Lt operand is CUDA_R_32F"
        );
        let stream = device.stream.clone();
        let calibration =
            linear_calibrate::Environment::new(device, ops, runtime, closure.clone())?;
        let decode = CudaBlas::new(stream.clone())?;
        unsafe {
            bs::cublasSetMathMode(
                *decode.handle(),
                bs::cublasMath_t::CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION,
            )
            .result()?;
        }
        let workspace =
            stream.alloc_zeros::<u8>(Self::initial_lt_workspace_bytes(&device.info.arch))?;
        let skinny_module = cubin::module(&device.ctx, "gemm_skinny")?;
        let skinny = skinny_module.load_function("gemm_skinny_bf16")?;
        let skinny_fault = device
            .info
            .arch
            .fp16_stored_half()
            .then(|| {
                crate::backend::cuda::ops::linear::skinny_fault::StoreFault::new(
                    skinny_module,
                    &stream,
                )
            })
            .transpose()?;
        let handle = lt::create_handle()?;
        Ok(Self {
            choices: RefCell::new(BTreeMap::new()),
            coverage: None,
            calibration,
            fp8: None,
            nvfp4: None,
            skinny,
            skinny_fault,
            skinny_device: (device.info.sms, device.info.l2_bytes),
            memory_bytes_per_second: device.info.memory_bytes_per_second,
            skinny_plans: RefCell::new(BTreeMap::new()),
            invariant_rows: 0,
            plans: RefCell::new(BTreeMap::new()),
            #[cfg(test)]
            dense_parents: RefCell::default(),
            pitched_b: RefCell::new(BTreeMap::new()),
            row_families: RefCell::new(BTreeMap::new()),
            biased_families: RefCell::new(BTreeMap::new()),
            biased_plans: RefCell::new(BTreeMap::new()),
            batched_biased: RefCell::new(BTreeMap::new()),
            wide_plans: RefCell::new(BTreeMap::new()),
            wide_families: RefCell::new(BTreeMap::new()),
            biased_f32_out: RefCell::new(BTreeMap::new()),
            biased_f32_bias: RefCell::new(BTreeMap::new()),
            f16_reference: false,
            f16_plans: RefCell::new(BTreeMap::new()),
            bias_add: None,
            bias_fill_f16: None,
            handle,
            half_dtype,
            decode,
            workspace: RefCell::new(workspace),
            stream,
            closure,
        })
    }

    pub(crate) fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// The runtime directory this `Blas` keeps its records under.
    pub(crate) fn runtime(&self) -> Option<&Path> {
        Some(self.calibration.runtime())
    }

    pub fn declare(&mut self, rows: usize, pairs: &std::collections::BTreeSet<(usize, usize)>) {
        self.coverage = Some((rows, pairs.clone()));
    }
    pub fn choice_path(&self, shape: LinearShape) -> PathBuf {
        self.calibration.path(shape)
    }
    pub fn load_choices(&mut self, shapes: &std::collections::BTreeSet<LinearShape>) -> Result<()> {
        for &shape in shapes {
            let choice = self.calibration.read(shape)?;
            let index = algorithm_index(&self.candidates(shape)?, &choice.implementation)
                .with_context(|| format!("bind frozen Lt choice for {shape:?}"))?;
            if choice.implementation == LinearImpl::Skinny {
                self.prepare_skinny(shape)?;
            }
            self.choices.borrow_mut().insert(shape, (choice, index));
        }
        Ok(())
    }
    pub fn prepare(&mut self, rows: usize, output: usize, input: usize) -> Result<()> {
        self.prepare_with(rows, output, input, 0)
    }

    pub fn prepare_with(
        &self,
        rows: usize,
        output: usize,
        input: usize,
        algo_index: u32,
    ) -> Result<()> {
        if (1..=crate::plan::linear::MAX_SKINNY_ROWS).contains(&rows)
            && (input.is_multiple_of(256) || rows <= self.invariant_rows)
        {
            self.prepare_skinny(LinearShape {
                rows,
                output,
                input,
            })?;
        }
        if rows > 1
            && !self
                .plans
                .borrow()
                .contains_key(&(rows, output, input, algo_index, false))
        {
            let p = Plan::new(
                self.handle,
                rows,
                output,
                input,
                self.workspace.borrow().len(),
                algo_index,
                self.half_dtype,
            )
            .with_context(|| format!("Lt plan rows={rows} output={output} input={input}"))?;
            p.describe(rows, output, input)?;
            self.plans
                .borrow_mut()
                .insert((rows, output, input, algo_index, false), p);
        }
        Ok(())
    }

    pub fn lt_algo_count(&self, rows: usize, output: usize, input: usize) -> Result<u32> {
        if rows <= 1 {
            return Ok(1);
        }
        self.prepare_with(rows, output, input, 0)?;
        let count = self
            .plans
            .borrow()
            .get(&(rows, output, input, 0, false))
            .context("Lt plan missing")?
            .algo_count;
        Ok(count as u32)
    }

    fn candidates(&self, shape: LinearShape) -> Result<Vec<LinearImpl>> {
        let LinearShape {
            rows,
            output,
            input,
        } = shape;
        if rows == 1 {
            return Ok(vec![LinearImpl::Cublas]);
        }
        let count = self.lt_algo_count(rows, output, input)?;
        (0..count)
            .map(|index| {
                self.prepare_with(rows, output, input, index)?;
                let plans = self.plans.borrow();
                let plan = plans
                    .get(&(rows, output, input, index, false))
                    .context("Lt candidate missing")?;
                Ok(LinearImpl::CublasLt(plan.identity()?))
            })
            .collect()
    }

    pub fn linear(
        &self,
        w: &impl DevicePtr<bf16>,
        x: &CudaView<'_, bf16>,
        y: &mut CudaViewMut<'_, bf16>,
        rows: usize,
        output: usize,
        input: usize,
    ) -> Result<()> {
        let shape = LinearShape {
            rows,
            output,
            input,
        };
        ensure!(
            !linear_calibrate::supports(shape) || self.choices.borrow().contains_key(&shape),
            "missing frozen linear choice: {shape:?}; run calibrate for this deployment"
        );
        if !linear_calibrate::supports(shape) {
            let (limit, pairs) = self
                .coverage
                .as_ref()
                .context("linear coverage was not declared")?;
            ensure!(
                shape.rows > 0
                    && shape.rows <= *limit
                    && pairs.contains(&(shape.output, shape.input)),
                "linear shape outside cuBLAS-only coverage: {shape:?}"
            );
        }
        let mut algo = 0u32;
        if let Some((choice, index)) = self.choices.borrow().get(&shape) {
            match &choice.implementation {
                LinearImpl::Cublas | LinearImpl::CublasLt(_) => algo = *index,
                LinearImpl::Skinny => return self.skinny(w, x, y, shape),
            }
        }
        self.prepare_with(rows, output, input, algo)?;
        self.cublas(w, x, y, shape, algo)
    }

    pub(in crate::backend::cuda) fn calibrate_shape(
        &mut self,
        w: &impl DevicePtr<bf16>,
        x: &CudaView<'_, bf16>,
        shape: LinearShape,
        scratch: &mut Option<linear_calibrate::ColdL2>,
    ) -> Result<()> {
        linear_calibrate::check_extent(shape, w.len(), x.len())?;
        self.prepare_skinny(shape)?;
        let candidates = self.candidates(shape)?;
        let (rows, output) = (shape.rows, shape.output);
        {
            let choice =
                self.calibration
                    .load(shape, (&candidates, scratch), |implementation, out| {
                        let mut y = out.slice_mut(..rows * output);
                        match implementation {
                            LinearImpl::Cublas | LinearImpl::CublasLt(_) => {
                                let index = algorithm_index(&candidates, implementation)?;
                                self.cublas(w, x, &mut y, shape, index)
                            }
                            LinearImpl::Skinny => self.skinny(w, x, &mut y, shape),
                        }
                    })?;
            let index = algorithm_index(&candidates, &choice.implementation)?;
            self.choices.borrow_mut().insert(shape, (choice, index));
        }
        Ok(())
    }

    fn skinny(
        &self,
        w: &impl DevicePtr<bf16>,
        x: &CudaView<'_, bf16>,
        y: &mut CudaViewMut<'_, bf16>,
        shape: LinearShape,
    ) -> Result<()> {
        let (wp, _w) = w.device_ptr(&self.stream);
        let (xp, _x) = x.device_ptr(&self.stream);
        let (yp, _y) = y.device_ptr_mut(&self.stream);
        self.skinny_raw(wp, xp, yp, shape)
    }
    fn skinny_raw(&self, wp: u64, xp: u64, yp: u64, shape: LinearShape) -> Result<()> {
        ensure!(
            (1..=crate::plan::linear::MAX_SKINNY_ROWS).contains(&shape.rows),
            "skinny rows exceed the bound: {shape:?}"
        );
        let plans = self.skinny_plans.borrow();
        let plan = plans
            .get(&(shape.output, shape.input))
            .context("skinny launch missing; bind before run/capture")?;
        let tiny = plan.tiny;
        let mut launch = plan.buckets[usize::from(shape.rows > 8)];
        if tiny {
            launch.grid_dim.1 = shape.rows as u32;
        }
        let launch = || -> Result<()> {
            unsafe {
                self.stream
                    .launch_builder(&self.skinny)
                    .arg(&wp)
                    .arg(&xp)
                    .arg(&yp)
                    .arg(&(shape.output as i32))
                    .arg(&(shape.input as i32))
                    .arg(&(shape.input as i64))
                    .arg(&(shape.rows as i32))
                    .arg(&i32::from(tiny))
                    .launch(launch)?;
            }
            Ok(())
        };
        if let Some(fault) = &self.skinny_fault {
            fault.run(&self.stream, launch)
        } else {
            launch()
        }
    }
    pub(in crate::backend::cuda) fn prepare_skinny(&self, shape: LinearShape) -> Result<()> {
        let mut plans = self.skinny_plans.borrow_mut();
        if let std::collections::btree_map::Entry::Vacant(entry) =
            plans.entry((shape.output, shape.input))
        {
            let bytes = shape
                .output
                .checked_mul(shape.input)
                .and_then(|n| n.checked_mul(size_of::<bf16>()))
                .context("skinny weight byte extent overflow")?;
            let tiny = shape.output <= 16 * 4
                && shape.output.div_ceil(16) < self.skinny_device.0
                && bytes <= self.skinny_device.1;
            let bucket = |rows| Self::skinny_launch(LinearShape { rows, ..shape }, tiny);
            entry.insert(SkinnyLaunch {
                buckets: [bucket(1)?, bucket(16)?],
                tiny,
            });
        }
        Ok(())
    }
    pub(in crate::backend::cuda) fn skinny_launch(
        shape: LinearShape,
        tiny: bool,
    ) -> Result<LaunchConfig> {
        checked_dims(shape.rows, shape.output, shape.input)?;
        ensure!(
            (1..=crate::plan::linear::MAX_SKINNY_ROWS).contains(&shape.rows)
                && shape.input.is_multiple_of(if tiny { 2 } else { 256 }),
            "unsupported skinny GEMM shape: {shape:?}"
        );
        Ok(LaunchConfig {
            grid_dim: (
                if tiny {
                    shape.output
                } else {
                    shape.output.div_ceil(16)
                } as u32,
                1,
                1,
            ),
            block_dim: (128, 1, 1),
            shared_mem_bytes: if tiny {
                4 * size_of::<f32>() as u32
            } else {
                crate::backend::cuda::ops::linear::skinny_stage_bytes(shape.rows)
            },
        })
    }

    pub fn decode_impl(&self) -> &'static str {
        let choices = self.choices.borrow();
        if choices.values().any(|(choice, _)| {
            choice.shape.rows == 1 && choice.implementation == LinearImpl::Skinny
        }) {
            "calibrated cuBLAS/skinny BF16, FP32 accumulation"
        } else {
            "calibrated cuBLAS BF16, FP32 accumulation"
        }
    }

    fn cublas(
        &self,
        w: &impl DevicePtr<bf16>,
        x: &CudaView<'_, bf16>,
        y: &mut CudaViewMut<'_, bf16>,
        shape: LinearShape,
        algo_index: u32,
    ) -> Result<()> {
        let LinearShape {
            rows,
            output,
            input,
        } = shape;
        if rows == 1 {
            // This branch casts the dimensions to i32.
            checked_dims(rows, output, input)?;
            if self.half_dtype == sys::cudaDataType_t::CUDA_R_16F {
                let (a, _ra) = w.device_ptr(&self.stream);
                let (b, _rb) = x.device_ptr(&self.stream);
                let (c, _rc) = y.device_ptr_mut(&self.stream);
                let alpha = 1f32;
                let beta = 0f32;
                unsafe {
                    bs::cublasGemmEx(
                        *self.decode.handle(),
                        bs::cublasOperation_t::CUBLAS_OP_T,
                        bs::cublasOperation_t::CUBLAS_OP_N,
                        output as i32,
                        1,
                        input as i32,
                        (&alpha as *const f32).cast(),
                        a as *const core::ffi::c_void,
                        bs::cudaDataType_t::CUDA_R_16F,
                        input as i32,
                        b as *const core::ffi::c_void,
                        bs::cudaDataType_t::CUDA_R_16F,
                        input as i32,
                        (&beta as *const f32).cast(),
                        c as *mut core::ffi::c_void,
                        bs::cudaDataType_t::CUDA_R_16F,
                        output as i32,
                        bs::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                        bs::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                    )
                    .result()?;
                }
            } else {
                ensure!(
                    self.half_dtype == sys::cudaDataType_t::CUDA_R_16BF,
                    "unsupported decode half dtype {:?}",
                    self.half_dtype
                );
                let cfg = GemmConfig {
                    transa: bs::cublasOperation_t::CUBLAS_OP_T,
                    transb: bs::cublasOperation_t::CUBLAS_OP_N,
                    m: output as i32,
                    n: 1,
                    k: input as i32,
                    alpha: bf16::ONE,
                    lda: input as i32,
                    ldb: input as i32,
                    beta: bf16::ZERO,
                    ldc: output as i32,
                };
                unsafe {
                    self.decode.gemm(cfg, w, x, y)?;
                }
            }
        } else {
            let plans = self.plans.borrow();
            let p = plans
                .get(&(rows, output, input, algo_index, false))
                .context("Lt shape was not prepared")?;
            let (a, _ra) = w.device_ptr(&self.stream);
            let (b, _rb) = x.device_ptr(&self.stream);
            let (c, _rc) = y.device_ptr_mut(&self.stream);
            let workspace_owner = self.workspace.borrow();
            let (work, _rw) = workspace_owner.device_ptr(&self.stream);
            let alpha = 1f32;
            let beta = 0f32;
            unsafe {
                lt::matmul(
                    self.handle,
                    p.desc,
                    (&alpha as *const f32).cast(),
                    (&beta as *const f32).cast(),
                    a as _,
                    p.a,
                    b as _,
                    p.b,
                    c as _,
                    p.c,
                    c as _,
                    p.c,
                    p.algo.as_ref().context("Lt algorithm missing")?,
                    work as _,
                    self.workspace.borrow().len(),
                    self.stream.cu_stream() as _,
                )?;
            }
        }
        Ok(())
    }
}

impl Drop for Blas {
    fn drop(&mut self) {
        drop_result("synchronize BLAS stream", self.stream.synchronize());
        self.plans.borrow_mut().clear();
        self.biased_plans.borrow_mut().clear();
        self.batched_biased.borrow_mut().clear();
        self.wide_plans.borrow_mut().clear();
        self.biased_f32_out.borrow_mut().clear();
        self.pitched_b.borrow_mut().clear();
        unsafe {
            drop_result("destroy Lt handle", lt::destroy_handle(self.handle));
        }
    }
}

fn drop_result(name: &str, result: std::result::Result<(), impl std::fmt::Debug>) {
    if let Err(error) = result {
        use std::io::Write;
        let _ = writeln!(
            std::io::stderr().lock(),
            "{name} failed during drop: {error:?}"
        );
    }
}

impl Blas {
    pub(crate) fn fp8_direct_rows(invariant_rows: usize) -> std::ops::RangeInclusive<usize> {
        let rows = match invariant_rows {
            0 => crate::generate::mtp::MAX_VERIFY_ROWS,
            rows => rows,
        };
        1..=rows
    }

    pub(crate) fn direct_fp8_rows(&self) -> std::ops::RangeInclusive<usize> {
        Self::fp8_direct_rows(self.invariant_rows)
    }

    /// The rows an NVFP4 weight serves on its codes; none when no NVFP4 operator is bound.
    pub(crate) fn direct_quant_rows(&self) -> std::ops::RangeInclusive<usize> {
        1..=self
            .nvfp4
            .as_ref()
            .map_or(0, |nvfp4| nvfp4.direct_max_rows())
    }

    pub(crate) fn bind_invariant(
        &mut self,
        ctx: &Arc<cudarc::driver::CudaContext>,
        rows: usize,
    ) -> Result<()> {
        ensure!(
            (1..=crate::plan::linear::MAX_SKINNY_ROWS).contains(&rows),
            "invariant linear row bound={rows} exceeds {}",
            crate::plan::linear::MAX_SKINNY_ROWS
        );
        if self.fp8.is_some() {
            let fp8 = Fp8Ops::for_rows(ctx, rows, self.memory_bytes_per_second)?;
            fp8.require_rows(rows)?;
            self.fp8 = Some(fp8);
        }
        if let Some(nvfp4) = &self.nvfp4 {
            nvfp4.require_rows(rows)?;
        }
        self.invariant_rows = rows;
        Ok(())
    }
    pub(crate) fn enable_fp8(&mut self, ctx: &Arc<cudarc::driver::CudaContext>) -> Result<()> {
        ensure!(self.fp8.is_none(), "FP8 operators already bound");
        let rows = *self.direct_fp8_rows().end();
        let fp8 = Fp8Ops::for_rows(ctx, rows, self.memory_bytes_per_second)?;
        fp8.require_rows(rows)?;
        self.fp8 = Some(fp8);
        Ok(())
    }
    pub(crate) fn enable_nvfp4(&mut self, device: &crate::backend::cuda::Device) -> Result<()> {
        ensure!(self.nvfp4.is_none(), "NVFP4 operators already bound");
        let nvfp4 = crate::backend::cuda::ops::linear::NvFp4Ops::new(device)?;
        nvfp4.require_rows(crate::plan::linear::MAX_SKINNY_ROWS)?;
        self.nvfp4 = Some(nvfp4);
        Ok(())
    }
    #[cfg(test)]
    pub(crate) fn bound_plan_receipt(&self) -> Result<serde_json::Value> {
        let mut plans = Vec::new();
        for (&(rows, output, input, index, row_family), p) in self.plans.borrow().iter() {
            let id = p.identity()?;
            plans.push(serde_json::json!({
                "rows":rows,"output":output,"input":input,"algo_index":index,"row_family":row_family,
                "id":id.id,
                "tile":id.tile,
                "split_k":id.split_k,
                "reduction_scheme":id.reduction,
                "workspace_bytes":p.workspace,
                "cta_swizzling":id.swizzle,
                "custom_option":id.custom,
                "stages_id":id.stages,
                "inner_shape_id":id.inner,
                "cluster_shape_id":id.cluster,
                "opaque_algorithm":p.algo.as_ref().context("fixed Lt algorithm missing")?.data
            }));
        }
        ensure!(!plans.is_empty(), "fixed Lt plans missing");
        Ok(
            serde_json::json!({"lt":plans,"fp8_small_bound":self.fp8.is_some(),"biased_plans":self.biased_plans.borrow().len(),"measured_choices":self.choices.borrow().len()}),
        )
    }
    pub(crate) fn fp8_ops(&self) -> Result<&Fp8Ops> {
        self.fp8.as_ref().context("FP8 operators not bound")
    }
    pub(crate) fn nvfp4_ops(&self) -> Result<&crate::backend::cuda::ops::linear::NvFp4Ops> {
        self.nvfp4.as_ref().context("NVFP4 operators not bound")
    }
    // Setup/eager binding for the fixed BF16 Lt path.
    pub(crate) fn prepare_fixed(&self, rows: u32, output: u32, input: u32) -> Result<()> {
        let key = (rows as usize, output as usize, input as usize, 0, false);
        if !self.plans.borrow().contains_key(&key) {
            self.closure.bind_fixed()?;
            self.prepare_request_fixed(rows, output, input)?;
        }
        Ok(())
    }

    /// B leading dimension `b_ld` with logical K = `input`. The plan is not the packed `(rows, output, input)` plan.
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
        let key = (
            rows as usize,
            output as usize,
            input as usize,
            b_ld as usize,
        );
        if !self.pitched_b.borrow().contains_key(&key) {
            self.closure.bind_fixed()?;
            let plan = Plan::build(
                self.handle,
                (key.0, key.1, key.2, key.3),
                self.workspace.borrow().len(),
                None,
                PlanOperands {
                    ab: self.half_dtype,
                    c: self.half_dtype,
                    device_alpha: false,
                },
                PlanAlgo::Heuristic(0),
            )?;
            self.pitched_b.borrow_mut().insert(key, plan);
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn qualify_stored_operand(
        &mut self,
        arch: crate::backend::setup::DeviceArchitecture,
    ) {
        self.half_dtype = cuda_lt_dtype(arch.published_bf16_lt());
    }

    pub(crate) fn bf16_row_family(&self) -> bool {
        self.half_dtype == sys::cudaDataType_t::CUDA_R_16BF
    }

    /// `None` when `algo` builds for rows 1 and `shape.rows` within `limit_ws`, builds for both probe row counts
    /// within `probe_ws`, and matches the row-invariance probe run in `probe_workspace`; otherwise the reason it
    /// was rejected.
    fn row_family_rejection(
        &self,
        shape: LinearShape,
        bias: Option<u64>,
        probe_bias: Option<u64>,
        algo: sys::cublasLtMatmulAlgo_t,
        limit_ws: usize,
        probe_ws: usize,
        probe_workspace: &CudaSlice<u8>,
        probe: &mut Option<super::RowInvarianceProbe<bf16>>,
    ) -> Result<Option<&'static str>> {
        use super::{ROW_INVARIANCE_ROWS_A, ROW_INVARIANCE_ROWS_B};
        let fp16 = match self.half_dtype {
            sys::cudaDataType_t::CUDA_R_16F => true,
            sys::cudaDataType_t::CUDA_R_16BF => false,
            other => anyhow::bail!("unsupported row-family half dtype {other:?}"),
        };
        let operands = PlanOperands {
            ab: self.half_dtype,
            c: self.half_dtype,
            device_alpha: false,
        };
        let check = |rows: usize, plan_bias: Option<u64>, ws: usize| {
            Plan::build(
                self.handle,
                (rows, shape.output, shape.input, shape.input),
                ws,
                plan_bias,
                operands,
                PlanAlgo::Fixed(algo),
            )
            .ok()
            .filter(|p| p.workspace <= ws)
        };
        if (bias.is_none() && check(1, None, limit_ws).is_none())
            || check(shape.rows, bias, limit_ws).is_none()
        {
            return Ok(Some("algo_check"));
        }
        let (Some(plan_a), Some(plan_b)) = (
            check(ROW_INVARIANCE_ROWS_A, probe_bias, probe_ws),
            check(ROW_INVARIANCE_ROWS_B, probe_bias, probe_ws),
        ) else {
            return Ok(Some("probe_algo_check"));
        };
        let buffers = match probe {
            Some(buffers) => buffers,
            None => probe.insert(super::RowInvarianceProbe::<bf16>::new(
                &self.stream,
                fp16,
                shape.output,
                shape.input,
            )?),
        };
        let matched = buffers.matches(&self.stream, |rows, [w, x, y]| {
            let p = if rows == ROW_INVARIANCE_ROWS_A {
                &plan_a
            } else {
                &plan_b
            };
            ensure!(
                p.workspace <= probe_workspace.len(),
                "row-family probe workspace {} exceeds {}",
                p.workspace,
                probe_workspace.len()
            );
            let (workspace, _guard) = probe_workspace.device_ptr(&self.stream);
            let (alpha, beta) = (1.0f32, 0.0f32);
            unsafe {
                lt::matmul(
                    self.handle,
                    p.desc,
                    (&alpha as *const f32).cast(),
                    (&beta as *const f32).cast(),
                    w as _,
                    p.a,
                    x as _,
                    p.b,
                    y as _,
                    p.c,
                    y as _,
                    p.c,
                    p.algo.as_ref().context("row-family probe algo missing")?,
                    workspace as _,
                    probe_workspace.len(),
                    self.stream.cu_stream() as _,
                )?;
            }
            Ok(())
        })?;
        Ok(if matched {
            None
        } else {
            Some("row_invariance_probe")
        })
    }

    /// Qualifies one row-offset- and row-count-invariant stored-half Lt algorithm for `shape`
    /// (with optional `bias` pointer for `BeforeOutputRound` epilogue) over the ordered heuristic
    /// candidates. `lower_wave` compares the first two qualified candidates by whole-wave
    /// multiplier and selects the second only when strictly smaller.
    pub(super) fn qualify_row_family(
        &self,
        shape: LinearShape,
        bias: Option<u64>,
        lower_wave: bool,
    ) -> Result<(sys::cublasLtMatmulAlgo_t, usize, bool)> {
        use super::RowInvarianceProbe;
        const CANDIDATE_LIMIT: u32 = 32;

        checked_dims(shape.rows, shape.output, shape.input)?;
        let limit_ws = self.workspace.borrow().len();
        let operands = PlanOperands {
            ab: self.half_dtype,
            c: self.half_dtype,
            device_alpha: false,
        };
        let mut seen = std::collections::BTreeSet::new();
        let mut candidates = Vec::new();
        let mut collect = |ws: usize| -> Result<()> {
            let seed = Plan::build(
                self.handle,
                (shape.rows, shape.output, shape.input, shape.input),
                ws,
                bias,
                operands,
                PlanAlgo::Heuristic(0),
            )?;
            for cand in seed.heuristic_candidates(self.handle, CANDIDATE_LIMIT)? {
                let id = algo_config(&cand.algo)?;
                if seen.insert(id) {
                    candidates.push((id, cand.algo, cand.wavesCount, cand.workspaceSize));
                }
            }
            Ok(())
        };
        collect(limit_ws)?;
        if limit_ws > 0 {
            collect(0)?;
        }

        let probe_bias = bias
            .is_some()
            .then(|| self.stream.alloc_zeros::<bf16>(shape.output))
            .transpose()?;
        let (probe_bias_ptr, _probe_bias_guard) = match probe_bias.as_ref() {
            Some(buf) => {
                let (ptr, guard) = buf.device_ptr(&self.stream);
                (Some(ptr), Some(guard))
            }
            None => (None, None),
        };

        let want = if lower_wave { 2 } else { 1 };
        let mut probe: Option<RowInvarianceProbe<bf16>> = None;
        let mut qualified = Vec::with_capacity(want);
        let mut rejected = 0usize;
        let mut first_rejected: Option<(usize, LtAlgorithm, &'static str)> = None;

        for (index, &(id, algo, waves, cand_ws)) in candidates.iter().enumerate() {
            match self.row_family_rejection(
                shape,
                bias,
                probe_bias_ptr,
                algo,
                limit_ws,
                limit_ws,
                &self.workspace.borrow(),
                &mut probe,
            )? {
                None => {
                    qualified.push((algo, waves, cand_ws, id, index));
                    if qualified.len() >= want {
                        break;
                    }
                }
                Some(reason) => {
                    rejected += 1;
                    first_rejected.get_or_insert((index, id, reason));
                }
            }
        }

        ensure!(
            !qualified.is_empty(),
            "no row-invariant Lt algorithm for {shape:?} (biased={}) after probing {} candidates",
            bias.is_some(),
            candidates.len()
        );
        let pick = if lower_wave && qualified.len() >= 2 {
            lower_wave_index(&[f64::from(qualified[0].1), f64::from(qualified[1].1)])?
        } else {
            0
        };
        let (algo, _, cand_ws, chosen_id, chosen_index) = qualified[pick];
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"cuda_row_family":{
                    "output": shape.output, "input": shape.input, "rows": shape.rows,
                    "biased": bias.is_some(), "lower_wave": lower_wave,
                    "index": chosen_index, "rejected": rejected,
                    "candidates": candidates.len(), "algo": chosen_id,
                    "first_rejected": first_rejected.map(|(i, id, reason)| serde_json::json!({
                        "index": i, "reason": reason, "algo": id
                    }))
                }})
            );
        }
        Ok((algo, cand_ws, pick == 1))
    }

    /// One row-invariant opaque algorithm for an unbound base FFN `(output, input)`, qualified
    /// at `shape.rows`. `lower_wave` compares the first two qualified candidates by whole-wave
    /// multiplier.
    pub(crate) fn bind_base_ffn_family(&self, shape: LinearShape, lower_wave: bool) -> Result<()> {
        let key = (shape.output, shape.input);
        if self.row_families.borrow().contains_key(&key) {
            return Ok(());
        }
        let (algo, cand_ws, picked_alt) = self.qualify_row_family(shape, None, lower_wave)?;
        if lower_wave && picked_alt {
            self.bind_workspace(cand_ws)?;
        }
        let limit = self.workspace.borrow().len();
        self.row_families.borrow_mut().insert(key, (algo, limit));
        Ok(())
    }

    /// Stores `algo` for `(output, input)` and rebuilds the prepared family plans through AlgoCheck.
    pub(crate) fn adopt_qualified_gate_family(
        &self,
        output: usize,
        input: usize,
        algo: sys::cublasLtMatmulAlgo_t,
    ) -> Result<()> {
        let keys: Vec<_> = self
            .plans
            .borrow()
            .keys()
            .copied()
            .filter(|&(_, plan_output, plan_input, index, family)| {
                family && index == 0 && plan_output == output && plan_input == input
            })
            .collect();
        let limit = self.workspace.borrow().len();
        self.row_families
            .borrow_mut()
            .insert((output, input), (algo, limit));
        for (rows, plan_output, plan_input, _, _) in keys {
            let plan = Plan::build(
                self.handle,
                (rows, plan_output, plan_input, plan_input),
                self.workspace.borrow().len(),
                None,
                PlanOperands {
                    ab: self.half_dtype,
                    c: self.half_dtype,
                    device_alpha: false,
                },
                PlanAlgo::Fixed(algo),
            )?;
            self.bind_workspace(plan.workspace)?;
            let key = (rows, plan_output, plan_input, 0, true);
            if let Some(previous) = self.plans.borrow_mut().insert(key, plan) {
                #[cfg(test)]
                self.dense_parents.borrow_mut().insert(
                    (
                        LinearShape {
                            rows,
                            output: plan_output,
                            input: plan_input,
                        },
                        true,
                    ),
                    previous,
                );
                #[cfg(not(test))]
                drop(previous);
            }
        }
        let limit = self.workspace.borrow().len();
        self.row_families
            .borrow_mut()
            .insert((output, input), (algo, limit));
        Ok(())
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn row_family_identity(&self, shape: LinearShape) -> Result<LtAlgorithm> {
        self.plans
            .borrow()
            .get(&(shape.rows, shape.output, shape.input, 0, true))
            .context("row family plan missing")?
            .identity()
    }

    #[cfg(test)]
    pub(crate) fn fixed_plan_identity(&self, shape: LinearShape) -> Result<LtAlgorithm> {
        self.plans
            .borrow()
            .get(&(shape.rows, shape.output, shape.input, 0, false))
            .context("fixed Lt plan missing")?
            .identity()
    }

    /// Replaces the prepared fixed plan for `shape` with the `nth` heuristic candidate whose
    /// identity differs from `avoid`, ordering candidates with a different `(id, split_k, reduction)`
    /// first and growing the workspace if required. Returns `None` when fewer than `nth + 1`
    /// distinct candidates exist.
    #[cfg(test)]
    pub(crate) fn bind_distinct_fixed_candidate(
        &self,
        shape: LinearShape,
        avoid: LtAlgorithm,
        nth: usize,
        limit: u32,
    ) -> Result<Option<LtAlgorithm>> {
        let key = (shape.rows, shape.output, shape.input, 0, false);
        let avoid_family = (avoid.id, avoid.split_k, avoid.reduction);
        let chosen = {
            let plans = self.plans.borrow();
            let existing = plans.get(&key).context("fixed Lt plan missing")?;
            let candidates = existing.heuristic_candidates(self.handle, limit)?;
            let mut seen = std::collections::BTreeSet::new();
            seen.insert(avoid);
            let mut different_family = Vec::new();
            let mut same_family = Vec::new();
            for cand in candidates {
                let id = algo_config(&cand.algo)?;
                if seen.insert(id) {
                    if (id.id, id.split_k, id.reduction) != avoid_family {
                        different_family.push((id, cand.algo, cand.workspaceSize));
                    } else {
                        same_family.push((id, cand.algo, cand.workspaceSize));
                    }
                }
            }
            different_family.extend(same_family);
            different_family.get(nth).copied()
        };
        let Some((id, algo, cand_workspace)) = chosen else {
            return Ok(None);
        };
        let workspace = self.workspace.borrow().len().max(cand_workspace);
        let plan = Plan::build(
            self.handle,
            (shape.rows, shape.output, shape.input, shape.input),
            workspace,
            None,
            PlanOperands {
                ab: self.half_dtype,
                c: self.half_dtype,
                device_alpha: false,
            },
            PlanAlgo::Fixed(algo),
        )?;
        self.bind_workspace(plan.workspace)?;
        self.plans.borrow_mut().insert(key, plan);
        Ok(Some(id))
    }

    /// One row-invariant opaque algorithm per `(output, input)` family, qualified at `shape.rows`.
    pub(crate) fn bind_row_family(&self, shape: LinearShape) -> Result<()> {
        let key = (shape.output, shape.input);
        ensure!(
            !self.row_families.borrow().contains_key(&key),
            "row family already bound {key:?}"
        );
        let (algo, _, _) = self.qualify_row_family(shape, None, false)?;
        self.row_families
            .borrow_mut()
            .insert(key, (algo, self.workspace.borrow().len()));
        Ok(())
    }

    /// Every row-invariant candidate of `shape`: the ordered heuristic candidates of the verify rows and the
    /// algorithm of the bound one-row plan, each probed and counted.
    pub(crate) fn row_family_candidates(
        &self,
        shape: LinearShape,
    ) -> Result<Vec<RowFamilyCandidate>> {
        const CANDIDATE_LIMIT: u32 = 32;
        checked_dims(shape.rows, shape.output, shape.input)?;
        let limit_ws = self.workspace.borrow().len();
        let operands = PlanOperands {
            ab: self.half_dtype,
            c: self.half_dtype,
            device_alpha: false,
        };
        let mut seen = std::collections::BTreeSet::new();
        let mut algos = Vec::new();
        let mut collect = |ws: usize| -> Result<()> {
            let seed = Plan::build(
                self.handle,
                (shape.rows, shape.output, shape.input, shape.input),
                ws,
                None,
                operands,
                PlanAlgo::Heuristic(0),
            )?;
            for cand in seed.heuristic_candidates(self.handle, CANDIDATE_LIMIT)? {
                if seen.insert(algo_config(&cand.algo)?) {
                    algos.push(cand.algo);
                }
            }
            Ok(())
        };
        collect(limit_ws)?;
        if limit_ws > 0 {
            collect(0)?;
        }
        let one_row = self
            .plans
            .borrow()
            .get(&(1, shape.output, shape.input, 0, false))
            .and_then(|plan| plan.algo);
        if let Some(algo) = one_row
            && seen.insert(algo_config(&algo)?)
        {
            algos.push(algo);
        }
        let mut probe: Option<super::RowInvarianceProbe<bf16>> = None;
        let probe_ws = limit_ws.max(ROW_FAMILY_PROBE_WORKSPACE_BYTES);
        let probe_workspace = self.stream.alloc_zeros::<u8>(probe_ws)?;
        let mut out = Vec::new();
        for algo in algos {
            let id = algo_config(&algo)?;
            let rejected = self.row_family_rejection(
                shape,
                None,
                None,
                algo,
                limit_ws,
                probe_ws,
                &probe_workspace,
                &mut probe,
            )?;
            let plan = Plan::build(
                self.handle,
                (1, shape.output, shape.input, shape.input),
                limit_ws,
                None,
                operands,
                PlanAlgo::Fixed(algo),
            )
            .ok()
            .filter(|p| p.workspace <= limit_ws);
            let (tile_m, tile_n) = tile_extent(id.tile);
            let split = id.split_k.max(1) as usize;
            let ctas = |rows: usize| {
                tile_m.map(|tile_m| rows.div_ceil(tile_m) * shape.output.div_ceil(tile_n) * split)
            };
            out.push(RowFamilyCandidate {
                id,
                rejected,
                ctas_one_row: ctas(1),
                ctas_verify_rows: ctas(shape.rows),
                waves_one_row: plan.as_ref().map_or(0.0, |p| p.waves),
                reduction_launches: usize::from(id.split_k > 1),
                workspace: plan.as_ref().map_or(usize::MAX, |p| p.workspace),
                algo,
            });
        }
        Ok(out)
    }

    /// Binds the row-invariant family for `shape` whose one-row plan covers every SM; among those the fewest
    /// reduction launches, then the smallest workspace, then heuristic order. An error names the shape when no
    /// qualified candidate covers the SMs.
    pub(crate) fn bind_covering_row_family(
        &self,
        shape: LinearShape,
    ) -> Result<RowFamilyCandidate> {
        let key = (shape.output, shape.input);
        ensure!(
            !self.row_families.borrow().contains_key(&key),
            "row family already bound {key:?}"
        );
        let sms = self.skinny_device.0;
        let candidates = self.row_family_candidates(shape)?;
        let covers = |candidate: &RowFamilyCandidate| match candidate.ctas_one_row {
            Some(ctas) => ctas >= sms,
            None => candidate.waves_one_row >= 1.0,
        };
        let qualified = candidates.iter().filter(|c| c.rejected.is_none()).count();
        let chosen = candidates
            .iter()
            .filter(|c| c.rejected.is_none() && covers(c))
            .min_by_key(|c| (c.reduction_launches, c.workspace))
            .copied();
        let Some(chosen) = chosen else {
            let best = candidates
                .iter()
                .filter(|c| c.rejected.is_none())
                .max_by_key(|c| c.ctas_one_row.unwrap_or(usize::MAX))
                .map(|c| (c.id, c.ctas_one_row, c.ctas_verify_rows));
            anyhow::bail!(
                "no row-invariant Lt algorithm for {shape:?} covers {sms} SMs at one row: {qualified} qualified candidates, best {best:?}"
            );
        };
        self.bind_workspace(chosen.workspace)?;
        let limit = self.workspace.borrow().len();
        self.row_families
            .borrow_mut()
            .insert(key, (chosen.algo, limit));
        Ok(chosen)
    }

    pub(crate) fn prepare_row_family(&self, shape: LinearShape) -> Result<()> {
        checked_dims(shape.rows, shape.output, shape.input)?;
        let key = (shape.rows, shape.output, shape.input, 0, true);
        if !self.plans.borrow().contains_key(&key) {
            self.closure.bind_fixed()?;
            let algo = self
                .row_families
                .borrow()
                .get(&(shape.output, shape.input))
                .map(|&(algo, _)| algo)
                .context("row family was not bound")?;
            let plan = Plan::build(
                self.handle,
                (shape.rows, shape.output, shape.input, shape.input),
                self.workspace.borrow().len(),
                None,
                PlanOperands {
                    ab: self.half_dtype,
                    c: self.half_dtype,
                    device_alpha: false,
                },
                PlanAlgo::Fixed(algo),
            )?;
            self.plans.borrow_mut().insert(key, plan);
        }
        Ok(())
    }

    pub(crate) fn fixed_workspace(&self, shape: LinearShape, family: bool) -> Result<usize> {
        if family {
            self.prepare_row_family(shape)?;
        } else {
            self.prepare_fixed(
                u32::try_from(shape.rows)?,
                u32::try_from(shape.output)?,
                u32::try_from(shape.input)?,
            )?;
        }
        let plans = self.plans.borrow();
        let plan = plans
            .get(&(shape.rows, shape.output, shape.input, 0, family))
            .context("fixed workspace plan missing")?;
        Ok(if plan.workspace > self.workspace.borrow().len() {
            plan.workspace
        } else {
            0
        })
    }

    /// Full replacement allocation while the old workspace remains live. A CUDA graph captured in
    /// the frozen stage holds the workspace pointer recorded at its capture, so the replacement is
    /// a fixed-operator binding.
    pub(crate) fn bind_workspace(&self, bytes: usize) -> Result<()> {
        self.closure.bind_fixed()?;
        crate::backend::gpu::grow_workspace(&self.stream, &self.workspace, bytes)
    }

    pub(crate) fn is_not_supported(error: &anyhow::Error) -> bool {
        error
            .downcast_ref::<cudarc::cublaslt::result::CublasError>()
            .is_some_and(|e| {
                e.0 == cudarc::cublaslt::sys::cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED
            })
    }
}

pub(crate) use crate::backend::cuda::ops::linear::lower_wave_index;
pub(crate) use crate::backend::cuda::ops::linear::wave_multiplier;

#[cfg(test)]
mod tests;

/// Operand type of a published BF16 or F32 Lt plan. Compute stays F32.
#[cfg(any(test, feature = "cuda"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LtOperand {
    #[cfg(feature = "cuda")]
    F32,
    F16,
    Bf16,
}

#[cfg(feature = "cuda")]
pub(crate) const fn lt_compute_operand() -> LtOperand {
    LtOperand::F32
}

impl crate::backend::setup::DeviceArchitecture {
    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn published_bf16_lt(&self) -> LtOperand {
        if self.fp16_stored_half() {
            LtOperand::F16
        } else {
            LtOperand::Bf16
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn published_f32_lt(&self) -> LtOperand {
        match self {
            Self::Cuda(_) | Self::Hip(_) | Self::Tpu(_) => LtOperand::F32,
        }
    }
}
