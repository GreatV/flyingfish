mod dense;

use super::{Device, cubin, linear_calibrate, ops::Ops};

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
use crate::backend::cuda::moe::route::ROUTE_LOGITS_WORKSPACE_BYTES;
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
    cell::RefCell,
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
            cuda_lt_dtype(crate::backend::setup::lt_compute_operand()),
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
        let sm = super::cubin::capability(stream.context())?;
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

fn cuda_lt_dtype(operand: crate::backend::setup::LtOperand) -> sys::cudaDataType_t {
    use crate::backend::setup::LtOperand;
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
    fp8: Option<super::linear::Fp8Ops>,
    nvfp4: Option<super::linear::NvFp4Ops>,
    skinny: CudaFunction,
    skinny_fault: Option<Arc<super::skinny_fault::StoreFault>>,
    skinny_device: (usize, usize),
    skinny_plans: RefCell<BTreeMap<(usize, usize), SkinnyLaunch>>,
    invariant_rows: usize,
    plans: LinearPlans,
    #[cfg(test)]
    dense_parents: RefCell<BTreeMap<(LinearShape, bool), Plan>>,
    pitched_b: RefCell<BTreeMap<(usize, usize, usize, usize), Plan>>,
    row_families: RefCell<BTreeMap<(usize, usize), (sys::cublasLtMatmulAlgo_t, usize)>>,
    biased_plans: RefCell<BTreeMap<(LinearShape, u64, super::linear::LinearBiasMode), Plan>>,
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
    closure: Rc<super::closure::Closure>,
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
}

impl Drop for F32Workspace<'_> {
    fn drop(&mut self) {
        drop_result(
            "clear cuBLAS F32 workspace",
            self.blas.clear_f32_workspace(),
        );
    }
}

impl Blas {
    /// Binds self.workspace to the cuBLAS decode handle until the guard drops.
    pub(crate) fn bind_f32_workspace(&self) -> Result<F32Workspace<'_>> {
        let workspace = self.workspace.borrow();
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
        Ok(F32Workspace { blas: self })
    }

    fn clear_f32_workspace(&self) -> Result<()> {
        unsafe {
            bs::cublasSetWorkspace_v2(*self.decode.handle(), core::ptr::null_mut(), 0)
                .result()
                .context("cublasSetWorkspace clear")?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn calibration_identity_gate(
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
                Rc::new(super::closure::Closure::new(
                    true,
                    "Lt identity gate".into(),
                )),
            )?;
            let w = stream.clone_htod(&super::random(output * input, 13))?;
            let x = stream.clone_htod(&super::random(8 * input, 17))?;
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
                    let captured = crate::backend::cuda::skinny_fault::end_capture(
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
        closure: Rc<super::closure::Closure>,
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
            .then(|| super::skinny_fault::StoreFault::new(skinny_module, &stream))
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
            skinny_plans: RefCell::new(BTreeMap::new()),
            invariant_rows: 0,
            plans: RefCell::new(BTreeMap::new()),
            #[cfg(test)]
            dense_parents: RefCell::default(),
            pitched_b: RefCell::new(BTreeMap::new()),
            row_families: RefCell::new(BTreeMap::new()),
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
        if (1..=crate::linear_plan::MAX_SKINNY_ROWS).contains(&rows)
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

    pub(super) fn calibrate_shape(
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
            (1..=crate::linear_plan::MAX_SKINNY_ROWS).contains(&shape.rows),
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
    pub(super) fn prepare_skinny(&self, shape: LinearShape) -> Result<()> {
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
    pub(super) fn skinny_launch(shape: LinearShape, tiny: bool) -> Result<LaunchConfig> {
        checked_dims(shape.rows, shape.output, shape.input)?;
        ensure!(
            (1..=crate::linear_plan::MAX_SKINNY_ROWS).contains(&shape.rows)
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
                super::linear::skinny_stage_bytes(shape.rows)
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
            0 => crate::mtp::MAX_VERIFY_ROWS,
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
            (1..=crate::linear_plan::MAX_SKINNY_ROWS).contains(&rows),
            "invariant linear row bound={rows} exceeds {}",
            crate::linear_plan::MAX_SKINNY_ROWS
        );
        if self.fp8.is_some() {
            let fp8 = super::linear::Fp8Ops::for_rows(ctx, rows)?;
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
        let fp8 = match self.invariant_rows {
            0 => crate::backend::gpu::linear::Fp8Ops::new(ctx)?,
            rows => super::linear::Fp8Ops::for_rows(ctx, rows)?,
        };
        fp8.require_rows(*self.direct_fp8_rows().end())?;
        self.fp8 = Some(fp8);
        Ok(())
    }
    pub(crate) fn enable_nvfp4(&mut self, device: &super::Device) -> Result<()> {
        ensure!(self.nvfp4.is_none(), "NVFP4 operators already bound");
        let nvfp4 = super::linear::NvFp4Ops::new(device)?;
        nvfp4.require_rows(crate::linear_plan::MAX_SKINNY_ROWS)?;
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
    pub(crate) fn fp8_ops(&self) -> Result<&super::linear::Fp8Ops> {
        self.fp8.as_ref().context("FP8 operators not bound")
    }
    pub(crate) fn nvfp4_ops(&self) -> Result<&super::linear::NvFp4Ops> {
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

    /// One opaque algorithm for an unbound base FFN `(output, input)`, chosen at `shape.rows`.
    /// `lower_wave` replaces heuristic 0 only when index 1 has a strictly smaller whole-wave multiplier.
    pub(crate) fn bind_base_ffn_family(&self, shape: LinearShape, lower_wave: bool) -> Result<()> {
        let key = (shape.output, shape.input);
        if self.row_families.borrow().contains_key(&key) {
            return Ok(());
        }
        let mut chosen = Plan::new(
            self.handle,
            shape.rows,
            shape.output,
            shape.input,
            self.workspace.borrow().len(),
            0,
            self.half_dtype,
        )?;
        if lower_wave && chosen.algo_count >= 2 {
            let alternative = Plan::new(
                self.handle,
                shape.rows,
                shape.output,
                shape.input,
                self.workspace.borrow().len(),
                1,
                self.half_dtype,
            )?;
            if lower_wave_index(&[f64::from(chosen.waves), f64::from(alternative.waves)])? == 1 {
                self.bind_workspace(alternative.workspace)?;
                chosen = alternative;
            }
        }
        let algo = chosen.algo.context("base FFN family algorithm missing")?;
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

    /// One opaque algorithm per (output,input) family, selected at the canonical row count.
    pub(crate) fn bind_row_family(&self, shape: LinearShape) -> Result<()> {
        let key = (shape.output, shape.input);
        ensure!(
            !self.row_families.borrow().contains_key(&key),
            "row family already bound {key:?}"
        );
        let plan = Plan::new(
            self.handle,
            shape.rows,
            shape.output,
            shape.input,
            self.workspace.borrow().len(),
            0,
            self.half_dtype,
        )?;
        let algo = plan.algo.context("canonical Lt algorithm missing")?;
        self.row_families
            .borrow_mut()
            .insert(key, (algo, self.workspace.borrow().len()));
        Ok(())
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
        if bytes > self.workspace.borrow().len() {
            let workspace = self.stream.alloc_zeros::<u8>(bytes)?;
            *self.workspace.borrow_mut() = workspace;
        }
        Ok(())
    }

    pub(crate) fn is_not_supported(error: &anyhow::Error) -> bool {
        error
            .downcast_ref::<cudarc::cublaslt::result::CublasError>()
            .is_some_and(|e| {
                e.0 == cudarc::cublaslt::sys::cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED
            })
    }
}

pub(crate) use super::linear::{lower_wave_index, wave_multiplier};

impl Blas {
    /// Stores the lower whole-wave heuristic of this down shape at plan index 0. A tie keeps 0. `algo_count < 2` keeps 0.
    pub(crate) fn bind_lower_wave(&self, shape: LinearShape) -> Result<()> {
        let key = (shape.rows, shape.output, shape.input, 0u32, false);
        let (waves, algo_count) = {
            let plans = self.plans.borrow();
            let plan = plans.get(&key).context("fixed linear cost plan missing")?;
            (f64::from(plan.waves), plan.algo_count)
        };
        if algo_count < 2 {
            return Ok(());
        }
        let alternative = Plan::new(
            self.handle,
            shape.rows,
            shape.output,
            shape.input,
            self.workspace.borrow().len(),
            1,
            self.half_dtype,
        )?;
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
        self.bind_workspace(alternative.workspace)?;
        self.plans.borrow_mut().insert(key, alternative);
        Ok(())
    }

    /// Fixed Lt plan's whole-wave work multiplier and separate split-K reduction launch count.
    pub(crate) fn fixed_plan_cost(
        &self,
        shape: LinearShape,
        describe: bool,
        family: bool,
    ) -> Result<(f64, usize)> {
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
            .context("fixed linear cost plan missing")?;
        let waves = f64::from(plan.waves);
        if describe {
            plan.describe(shape.rows, shape.output, shape.input)?;
            if let Some(&(_, original_workspace)) = self
                .row_families
                .borrow()
                .get(&(shape.output, shape.input))
                .filter(|_| family)
            {
                let previous = Plan::new(
                    self.handle,
                    shape.rows,
                    shape.output,
                    shape.input,
                    original_workspace,
                    0,
                    self.half_dtype,
                )?;
                if crate::backend::diagnostics_enabled() {
                    eprintln!(
                        "{}",
                        serde_json::json!({"row_family_comparison":{
                            "rows":shape.rows,"output":shape.output,"input":shape.input,
                            "bound":plan.identity()?,"heuristic":previous.identity()?,
                            "bound_workspace":plan.workspace,"heuristic_workspace":previous.workspace,
                            "bound_waves":plan.waves,"heuristic_waves":previous.waves
                        }})
                    );
                }
            }
        }
        let split =
            plan.attr(sys::cublasLtMatmulAlgoConfigAttributes_t::CUBLASLT_ALGO_CONFIG_SPLITK_NUM)?;
        Ok((wave_multiplier(waves)?, usize::from(split > 1)))
    }

    /// Request-bound BF16 Lt plans have no measured choices or calibration files.
    pub(crate) fn prepare_request_fixed(&self, rows: u32, output: u32, input: u32) -> Result<()> {
        ensure!(
            [rows, output, input]
                .iter()
                .all(|&n| n > 0 && n <= i32::MAX as u32),
            "invalid fixed linear dimensions"
        );
        let key = (rows as usize, output as usize, input as usize, 0, false);
        if (1..=crate::linear_plan::MAX_SKINNY_ROWS).contains(&key.0)
            && (input.is_multiple_of(256) || key.0 <= self.invariant_rows)
        {
            self.prepare_skinny(LinearShape {
                rows: key.0,
                output: key.1,
                input: key.2,
            })?;
        }
        if !self.plans.borrow().contains_key(&key) {
            let p = Plan::new(
                self.handle,
                key.0,
                key.1,
                key.2,
                self.workspace.borrow().len(),
                0,
                self.half_dtype,
            )?;
            self.plans.borrow_mut().insert(key, p);
        }
        Ok(())
    }
    #[cfg(test)]
    pub(super) fn fixed_plan_count(&self) -> usize {
        self.plans.borrow().len()
    }
    #[cfg(test)]
    pub(super) fn has_fixed_plan(&self, rows: u32) -> bool {
        self.plans.borrow().keys().any(|key| key.0 == rows as usize)
    }
    #[inline(always)]
    pub(crate) fn linear_f32(
        &self,
        weight: super::contracts::Tensor<f32, 2>,
        x: super::contracts::Tensor<f32, 2>,
        y: &mut super::contracts::TensorMut<f32, 2>,
    ) -> Result<()> {
        linear_f32_on(&self.decode, weight, x, y)
    }

    /// `linear_f32` with TF32 tensor-core products (`CUBLAS_COMPUTE_32F_FAST_TF32`), sm80 and newer.
    pub(crate) fn linear_f32_tf32(
        &self,
        weight: super::contracts::Tensor<f32, 2>,
        x: super::contracts::Tensor<f32, 2>,
        y: &mut super::contracts::TensorMut<f32, 2>,
    ) -> Result<()> {
        linear_f32_tf32_on(&self.decode, weight, x, y, false)
    }

    pub(crate) fn linear_f16(
        &self,
        weight: super::contracts::Tensor<half::f16, 2>,
        x: super::contracts::Tensor<half::f16, 2>,
        y: &mut super::contracts::TensorMut<half::f16, 2>,
        accumulate: bool,
    ) -> Result<()> {
        weight.validate()?;
        x.validate()?;
        y.0.validate()?;
        let rows = x.shape[0] as usize;
        let input = x.shape[1] as usize;
        let output = weight.shape[0] as usize;
        checked_dims(rows, output, input)?;
        ensure!(
            weight.shape == [output as u32, input as u32]
                && weight.stride == [input as u64, 1]
                && x.stride == [input as u64, 1]
                && y.0.shape == [rows as u32, output as u32]
                && y.0.stride == [output as u64, 1],
            "FP16 linear requires dense [output,input] x [rows,input] -> [rows,output]"
        );
        if self.f16_reference {
            return self.linear_f16_reference(weight, x, y, accumulate);
        }
        let alpha = 1f32;
        let beta = if accumulate { 1f32 } else { 0f32 };
        unsafe {
            bs::cublasGemmEx(
                *self.decode.handle(),
                bs::cublasOperation_t::CUBLAS_OP_T,
                bs::cublasOperation_t::CUBLAS_OP_N,
                output as i32,
                rows as i32,
                input as i32,
                (&alpha as *const f32).cast(),
                weight.ptr as *const core::ffi::c_void,
                bs::cudaDataType_t::CUDA_R_16F,
                input as i32,
                x.ptr as *const core::ffi::c_void,
                bs::cudaDataType_t::CUDA_R_16F,
                input as i32,
                (&beta as *const f32).cast(),
                y.0.ptr as *mut core::ffi::c_void,
                bs::cudaDataType_t::CUDA_R_16F,
                output as i32,
                bs::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                bs::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
            .result()?;
        }
        Ok(())
    }

    /// Binds subsequent F16 linears to the heuristic first result, the
    /// reference library's algorithm pick, instead of the legacy GEMM entry.
    pub(crate) fn enable_f16_reference(&mut self) {
        self.f16_reference = true;
    }

    fn linear_f16_reference(
        &self,
        weight: super::contracts::Tensor<half::f16, 2>,
        x: super::contracts::Tensor<half::f16, 2>,
        y: &mut super::contracts::TensorMut<half::f16, 2>,
        accumulate: bool,
    ) -> Result<()> {
        let shape = LinearShape {
            rows: x.shape[0] as usize,
            output: weight.shape[0] as usize,
            input: weight.shape[1] as usize,
        };
        {
            let mut plans = self.f16_plans.borrow_mut();
            if let std::collections::btree_map::Entry::Vacant(entry) = plans.entry(shape) {
                let plan = Plan::new_f16(
                    self.handle,
                    shape.rows,
                    shape.output,
                    shape.input,
                    1 << 20,
                    0,
                )?;
                entry.insert(plan);
            }
        }
        let plans = self.f16_plans.borrow();
        let p = plans.get(&shape).context("F16 reference plan missing")?;
        let workspace_owner = self.workspace.borrow();
        let (workspace, _read) = workspace_owner.device_ptr(&self.stream);
        let alpha = 1f32;
        let beta = if accumulate { 1f32 } else { 0f32 };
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
                y.0.ptr as _,
                p.c,
                y.0.ptr as _,
                p.c,
                p.algo.as_ref().context("F16 reference algo missing")?,
                workspace as _,
                workspace_owner.len(),
                self.stream.cu_stream() as _,
            )?;
        }
        Ok(())
    }

    pub(crate) fn prepare_f16_biased(&mut self) -> Result<()> {
        if self.bias_fill_f16.is_none() {
            self.bias_fill_f16 = Some(
                cubin::module(self.stream.context(), "q38_common")?
                    .load_function("q38_bias_fill_f16")?,
            );
        }
        Ok(())
    }

    pub(crate) fn linear_f16_biased(
        &self,
        weight: super::contracts::Tensor<half::f16, 2>,
        bias: super::contracts::Tensor<half::f16, 1>,
        x: super::contracts::Tensor<half::f16, 2>,
        y: &mut super::contracts::TensorMut<half::f16, 2>,
    ) -> Result<()> {
        let kernel = self
            .bias_fill_f16
            .as_ref()
            .context("F16 bias fill not prepared")?;
        self.linear_f16_biased_with_fill(kernel, weight, bias, x, y)
    }

    pub(crate) fn linear_f16_biased_with_fill(
        &self,
        kernel: &CudaFunction,
        weight: super::contracts::Tensor<half::f16, 2>,
        bias: super::contracts::Tensor<half::f16, 1>,
        x: super::contracts::Tensor<half::f16, 2>,
        y: &mut super::contracts::TensorMut<half::f16, 2>,
    ) -> Result<()> {
        Self::validate_f16_bias(weight, bias, x, y)?;
        unsafe {
            self.stream
                .launch_builder(kernel)
                .arg(&y.0.ptr)
                .arg(&bias.ptr)
                .arg(&(u64::from(y.0.shape[0]) * u64::from(y.0.shape[1])))
                .arg(&y.0.shape[1])
                .launch(LaunchConfig {
                    grid_dim: (
                        (u64::from(y.0.shape[0]) * u64::from(y.0.shape[1]))
                            .div_ceil(256)
                            .min(65535) as u32,
                        1,
                        1,
                    ),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        self.linear_f16(weight, x, y, true)
    }

    fn validate_f16_bias(
        weight: super::contracts::Tensor<half::f16, 2>,
        bias: super::contracts::Tensor<half::f16, 1>,
        x: super::contracts::Tensor<half::f16, 2>,
        y: &super::contracts::TensorMut<half::f16, 2>,
    ) -> Result<()> {
        bias.validate()?;
        super::linear::validate_call(weight.shape, x, &y.0)?;
        ensure!(
            bias.shape == [weight.shape[0]] && bias.stride == [1],
            "F16 bias extent"
        );
        super::linear::disjoint(&bias, &y.0)?;
        super::linear::disjoint(&weight, &y.0)
    }

    pub(crate) fn linear_f16_prefilled(
        &self,
        weight: super::contracts::Tensor<half::f16, 2>,
        bias: super::contracts::Tensor<half::f16, 1>,
        x: super::contracts::Tensor<half::f16, 2>,
        y: &mut super::contracts::TensorMut<half::f16, 2>,
    ) -> Result<()> {
        Self::validate_f16_bias(weight, bias, x, y)?;
        self.linear_f16(weight, x, y, true)
    }

    /// `y = bf16(y + alpha * x * weight^T)` with BF16 operands and FP32 compute. `weight` is dense
    /// `[output, input]`; `x [rows, input]` and `y [rows, output]` may have row pitches above their widths.
    pub(crate) fn linear_accumulate(
        &self,
        weight: super::contracts::Tensor<bf16, 2>,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<bf16, 2>,
        alpha: f32,
    ) -> Result<()> {
        self.accumulate_bound(weight, x, y, alpha, 1.0, false)
    }

    pub(crate) fn linear_row_family(
        &self,
        weight: super::contracts::Tensor<bf16, 2>,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<bf16, 2>,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        self.accumulate_bound(weight, x, y, alpha, beta, true)
    }

    fn accumulate_bound(
        &self,
        weight: super::contracts::Tensor<bf16, 2>,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<bf16, 2>,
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
            super::linear::disjoint(&weight, &y.0)?;
            super::linear::disjoint(&x, &y.0)?;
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
                x_pitch == input as u64 && y_pitch == output as u64,
                "fixed accumulating family requires dense rows"
            );
            let plans = self.plans.borrow();
            let p = plans
                .get(&(rows, output, input, 0, true))
                .context("accumulating family was not prepared")?;
            let owner = self.workspace.borrow();
            ensure!(
                p.workspace <= owner.len(),
                "fixed accumulating workspace was not bound"
            );
            let (workspace, _guard) = owner.device_ptr(&self.stream);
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
                    y.0.ptr as _,
                    p.c,
                    y.0.ptr as _,
                    p.c,
                    p.algo.as_ref().context("accumulating algorithm missing")?,
                    workspace as _,
                    owner.len(),
                    self.stream.cu_stream() as _,
                )?;
            }
            return Ok(());
        }
        let half = cuda_bs_dtype(self.half_dtype)?;
        unsafe {
            bs::cublasGemmEx(
                *self.decode.handle(),
                bs::cublasOperation_t::CUBLAS_OP_T,
                bs::cublasOperation_t::CUBLAS_OP_N,
                output as i32,
                rows as i32,
                input as i32,
                (&alpha as *const f32).cast(),
                weight.ptr as *const core::ffi::c_void,
                half,
                input as i32,
                x.ptr as *const core::ffi::c_void,
                half,
                x_pitch as i32,
                (&beta as *const f32).cast(),
                y.0.ptr as *mut core::ffi::c_void,
                half,
                y_pitch as i32,
                bs::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                bs::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
            .result()?;
        }
        Ok(())
    }

    pub(crate) fn linear_bf16(
        &self,
        weight: super::contracts::Tensor<bf16, 2>,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<bf16, 2>,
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
            "linear_bf16 requires dense weights and unit-stride rows"
        );
        let alpha = 1f32;
        let beta = 0f32;
        let half = cuda_bs_dtype(self.half_dtype)?;
        unsafe {
            bs::cublasGemmEx(
                *self.decode.handle(),
                bs::cublasOperation_t::CUBLAS_OP_T,
                bs::cublasOperation_t::CUBLAS_OP_N,
                output as i32,
                rows as i32,
                input as i32,
                (&alpha as *const f32).cast(),
                weight.ptr as *const core::ffi::c_void,
                half,
                input as i32,
                x.ptr as *const core::ffi::c_void,
                half,
                x_pitch as i32,
                (&beta as *const f32).cast(),
                y.0.ptr as *mut core::ffi::c_void,
                half,
                y_pitch as i32,
                bs::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                bs::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
            .result()?;
        }
        Ok(())
    }

    /// `y[b] = x[b] W[b]^T` over a strided batch in BF16 with FP32 accumulation: the weights
    /// `[batch, output, input]` beside each other, `x [batch, rows, input]`, `y [batch, rows, output]`.
    pub(crate) fn linear_bf16_batched(
        &self,
        weight: super::contracts::Tensor<bf16, 3>,
        x: super::contracts::Tensor<bf16, 3>,
        y: &mut super::contracts::TensorMut<bf16, 3>,
    ) -> Result<()> {
        use super::contracts::no_overlap;
        weight.validate()?;
        x.validate()?;
        y.0.validate()?;
        let [batch, rows, input] = x.shape;
        let output = weight.shape[1];
        checked_dims(
            usize::try_from(rows)?,
            usize::try_from(output)?,
            usize::try_from(input)?,
        )?;
        ensure!(
            self.bf16_row_family(),
            "a batched BF16 projection takes BF16 rows, which this device does not store"
        );
        ensure!(
            batch > 0
                && weight.shape == [batch, output, input]
                && weight.stride == [u64::from(output) * u64::from(input), u64::from(input), 1]
                && x.stride == [x.stride[0], u64::from(input), 1]
                && y.0.shape == [batch, rows, output]
                && y.0.stride == [y.0.stride[0], u64::from(output), 1]
                && x.stride[0] >= u64::from(input)
                && y.0.stride[0] >= u64::from(output),
            "linear_bf16_batched requires dense weights and unit-stride rows"
        );
        no_overlap(&weight, &y.0, "weights", "output")?;
        no_overlap(&x, &y.0, "input", "output")?;
        let alpha = 1f32;
        let beta = 0f32;
        unsafe {
            bs::cublasGemmStridedBatchedEx(
                *self.decode.handle(),
                bs::cublasOperation_t::CUBLAS_OP_T,
                bs::cublasOperation_t::CUBLAS_OP_N,
                output as i32,
                rows as i32,
                input as i32,
                (&alpha as *const f32).cast(),
                weight.ptr as *const core::ffi::c_void,
                bs::cudaDataType_t::CUDA_R_16BF,
                input as i32,
                i64::try_from(weight.stride[0])?,
                x.ptr as *const core::ffi::c_void,
                bs::cudaDataType_t::CUDA_R_16BF,
                input as i32,
                i64::try_from(x.stride[0])?,
                (&beta as *const f32).cast(),
                y.0.ptr as *mut core::ffi::c_void,
                bs::cudaDataType_t::CUDA_R_16BF,
                output as i32,
                i64::try_from(y.0.stride[0])?,
                i32::try_from(batch)?,
                bs::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                bs::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
            .result()?;
        }
        Ok(())
    }

    /// `y = x @ weight^T`, 16-bit operands (`self.half_dtype`), F32 output and accumulation.
    pub(crate) fn linear_bf16_to_f32(
        &self,
        weight: super::contracts::Tensor<bf16, 2>,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<f32, 2>,
    ) -> Result<()> {
        let operand = cuda_bs_dtype(self.half_dtype)?;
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
            "linear_bf16_to_f32 requires dense weights and unit-stride rows"
        );
        let alpha = 1f32;
        let beta = 0f32;
        unsafe {
            bs::cublasGemmEx(
                *self.decode.handle(),
                bs::cublasOperation_t::CUBLAS_OP_T,
                bs::cublasOperation_t::CUBLAS_OP_N,
                output as i32,
                rows as i32,
                input as i32,
                (&alpha as *const f32).cast(),
                weight.ptr as *const core::ffi::c_void,
                operand,
                input as i32,
                x.ptr as *const core::ffi::c_void,
                operand,
                x_pitch as i32,
                (&beta as *const f32).cast(),
                y.0.ptr as *mut core::ffi::c_void,
                bs::cudaDataType_t::CUDA_R_32F,
                y_pitch as i32,
                bs::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                bs::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
            .result()?;
        }
        Ok(())
    }

    pub(crate) fn linear_typed(
        &self,
        phase: crate::op_contract::ExecutionPhase,
        weight: super::linear::LinearWeightRef,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<bf16, 2>,
    ) -> Result<()> {
        self.linear_typed_bound(phase, weight, x, y, 0)
    }
    pub(crate) fn linear_typed_bound(
        &self,
        phase: crate::op_contract::ExecutionPhase,
        weight: super::linear::LinearWeightRef,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<bf16, 2>,
        invariant_rows: usize,
    ) -> Result<()> {
        use super::linear::LinearWeightRef;
        if phase == crate::op_contract::ExecutionPhase::Decode {
            ensure!(x.shape[0] == 1, "Decode requires M1");
        }
        match weight {
            LinearWeightRef::Fp8 {
                codes,
                scale,
                layout,
            } => {
                let fp8 = self.fp8_ops()?;
                let direct_rows = match layout {
                    crate::fp8::Fp8ScaleLayout::PerChannel => 1..=fp8.channel_direct_rows(),
                    crate::fp8::Fp8ScaleLayout::Block(_) => self.direct_fp8_rows(),
                };
                ensure!(
                    direct_rows.contains(&(x.shape[0] as usize)),
                    "direct FP8 rows={} exceeds the bound={} and requires materialized BF16 weight",
                    x.shape[0],
                    direct_rows.end()
                );
                fp8.small_gemm(&self.stream, codes, scale, layout, x, y)
            }
            LinearWeightRef::NvFp4 {
                codes,
                scale,
                global_scale,
            } => {
                let nvfp4 = self.nvfp4_ops()?;
                let direct_rows = 1..=nvfp4.direct_max_rows();
                ensure!(
                    direct_rows.contains(&(x.shape[0] as usize)),
                    "direct NVFP4 rows={} exceeds the bound={} and requires materialized BF16 weight",
                    x.shape[0],
                    direct_rows.end()
                );
                nvfp4.gemm(&self.stream, codes, scale, global_scale, x, y)
            }
            LinearWeightRef::Bf16(w) => {
                w.validate()?;
                super::linear::validate_call(w.shape, x, &y.0)?;
                super::linear::disjoint(&w, &y.0)?;
                ensure!(
                    w.stride == [u64::from(w.shape[1]), 1],
                    "BF16 linear requires row-major weight"
                );
                if (1..=self.invariant_rows.max(invariant_rows)).contains(&(x.shape[0] as usize)) {
                    #[cfg(test)]
                    if std::env::var_os("FF_ORACLE_ROWS").is_some() {
                        eprintln!(
                            "GEMMA4_LINEAR_LAUNCH backend=skinny phase={phase:?} rows={} output={} input={}",
                            x.shape[0], w.shape[0], w.shape[1]
                        );
                    }
                    return self.skinny_raw(
                        w.ptr,
                        x.ptr,
                        y.0.ptr,
                        LinearShape {
                            rows: x.shape[0] as usize,
                            output: w.shape[0] as usize,
                            input: w.shape[1] as usize,
                        },
                    );
                }
                let plans = self.plans.borrow();
                let p = plans
                    .get(&(
                        x.shape[0] as usize,
                        w.shape[0] as usize,
                        w.shape[1] as usize,
                        0,
                        false,
                    ))
                    .with_context(|| {
                        format!(
                            "fixed Lt plan missing; bind before run/capture rows={} output={} input={}",
                            x.shape[0], w.shape[0], w.shape[1]
                        )
                    })?;
                #[cfg(test)]
                if std::env::var_os("FF_ORACLE_ROWS").is_some() {
                    eprintln!(
                        "GEMMA4_LINEAR_LAUNCH backend=lt phase={phase:?} rows={} output={} input={}",
                        x.shape[0], w.shape[0], w.shape[1]
                    );
                }
                let alpha = 1f32;
                let beta = 0f32;
                let workspace_owner = self.workspace.borrow();
                ensure!(
                    p.workspace <= workspace_owner.len(),
                    "fixed Lt workspace not bound"
                );
                let (workspace, _guard) = workspace_owner.device_ptr(&self.stream);
                unsafe {
                    lt::matmul(
                        self.handle,
                        p.desc,
                        (&alpha as *const f32).cast(),
                        (&beta as *const f32).cast(),
                        w.ptr as _,
                        p.a,
                        x.ptr as _,
                        p.b,
                        y.0.ptr as _,
                        p.c,
                        y.0.ptr as _,
                        p.c,
                        p.algo.as_ref().context("fixed Lt algo missing")?,
                        workspace as _,
                        self.workspace.borrow().len(),
                        self.stream.cu_stream() as _,
                    )?;
                }
                Ok(())
            }
        }
    }

    /// BF16 Lt GEMM whose B leading dimension is `b_ld` and whose K stays `weight.shape[1]`.
    pub(crate) fn linear_bf16_b_ld(
        &self,
        weight: super::contracts::Tensor<bf16, 2>,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<bf16, 2>,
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
        super::linear::disjoint(&weight, &y.0)?;
        super::linear::disjoint(&x, &y.0)?;
        let plans = self.pitched_b.borrow();
        let p = plans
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
        let alpha = 1f32;
        let beta = 0f32;
        let workspace_owner = self.workspace.borrow();
        ensure!(
            p.workspace <= workspace_owner.len(),
            "pitched Lt workspace not bound"
        );
        let (workspace, _guard) = workspace_owner.device_ptr(&self.stream);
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
                y.0.ptr as _,
                p.c,
                y.0.ptr as _,
                p.c,
                p.algo.as_ref().context("pitched Lt algo missing")?,
                workspace as _,
                self.workspace.borrow().len(),
                self.stream.cu_stream() as _,
            )?;
        }
        Ok(())
    }
}

impl Blas {
    pub(crate) fn workspace_bytes(&self) -> usize {
        self.workspace.borrow().len()
    }

    fn prepare_output_bias(&mut self, mode: super::linear::LinearBiasMode) -> Result<()> {
        if mode == super::linear::LinearBiasMode::AfterOutputRound && self.bias_add.is_none() {
            let symbol = match self.half_dtype {
                sys::cudaDataType_t::CUDA_R_16F => "q38_bias_add_f16",
                sys::cudaDataType_t::CUDA_R_16BF => "q38_bias_add",
                dtype => anyhow::bail!("unsupported bias-add output type {dtype:?}"),
            };
            self.bias_add =
                Some(cubin::module(self.stream.context(), "q38_common")?.load_function(symbol)?);
        }
        Ok(())
    }

    /// Request-bound BF16 Lt plans are keyed by geometry, bias pointer and rounding mode.
    pub(crate) fn prepare_biased(
        &mut self,
        rows: u32,
        output: u32,
        input: u32,
        bias: super::contracts::Tensor<bf16, 1>,
        mode: super::linear::LinearBiasMode,
    ) -> Result<()> {
        ensure!(
            [rows, output, input]
                .iter()
                .all(|&n| n > 0 && n <= i32::MAX as u32),
            "invalid biased linear dimensions"
        );
        bias.validate()?;
        ensure!(
            bias.shape == [output] && bias.stride == [1],
            "linear bias shape mismatch"
        );
        let shape = LinearShape {
            rows: rows as usize,
            output: output as usize,
            input: input as usize,
        };
        self.prepare_output_bias(mode)?;
        let key = (shape, bias.ptr, mode);
        let mut plans = self.biased_plans.borrow_mut();
        if let std::collections::btree_map::Entry::Vacant(entry) = plans.entry(key) {
            let plan = Plan::build(
                self.handle,
                (shape.rows, shape.output, shape.input, shape.input),
                self.workspace.borrow().len(),
                (mode == super::linear::LinearBiasMode::BeforeOutputRound).then_some(bias.ptr),
                PlanOperands {
                    ab: self.half_dtype,
                    c: self.half_dtype,
                    device_alpha: false,
                },
                PlanAlgo::Heuristic(0),
            )?;
            plan.describe(shape.rows, shape.output, shape.input)?;
            entry.insert(plan);
        }
        Ok(())
    }

    pub(crate) fn prepare_biased_group(
        &mut self,
        (rows, canonical_rows): (usize, usize),
        [output, input]: [u32; 2],
        bias: super::contracts::Tensor<bf16, 1>,
    ) -> Result<()> {
        let mode = super::linear::LinearBiasMode::BeforeOutputRound;
        self.prepare_biased(u32::try_from(canonical_rows)?, output, input, bias, mode)?;
        let shape = LinearShape {
            rows,
            output: output as usize,
            input: input as usize,
        };
        checked_dims(rows, shape.output, shape.input)?;
        let canonical = LinearShape {
            rows: canonical_rows,
            ..shape
        };
        let mut plans = self.biased_plans.borrow_mut();
        let algo = plans[&(canonical, bias.ptr, mode)]
            .algo
            .context("canonical biased Lt algorithm missing")?;
        if let std::collections::btree_map::Entry::Vacant(entry) =
            plans.entry((shape, bias.ptr, mode))
        {
            let workspace = self.workspace.borrow().len();
            let (ab, c) = biased_group_dtypes(self.half_dtype);
            let plan = Plan::build(
                self.handle,
                (rows, shape.output, shape.input, shape.input),
                workspace,
                Some(bias.ptr),
                PlanOperands {
                    ab,
                    c,
                    device_alpha: false,
                },
                PlanAlgo::Fixed(algo),
            )?;
            ensure!(
                plan.workspace <= workspace,
                "grouped biased Lt plan exceeds workspace"
            );
            plan.describe(rows, shape.output, shape.input)?;
            entry.insert(plan);
        }
        Ok(())
    }

    /// Biased Lt plan bound at heuristic rank 0 under a 1 MiB workspace
    /// preference.
    pub(crate) fn prepare_biased_reference(
        &mut self,
        rows: u32,
        output: u32,
        input: u32,
        bias: super::contracts::Tensor<bf16, 1>,
        mode: super::linear::LinearBiasMode,
    ) -> Result<()> {
        ensure!(
            [rows, output, input]
                .iter()
                .all(|&n| n > 0 && n <= i32::MAX as u32),
            "invalid biased linear dimensions"
        );
        bias.validate()?;
        ensure!(
            bias.shape == [output] && bias.stride == [1],
            "linear bias shape mismatch"
        );
        let shape = LinearShape {
            rows: rows as usize,
            output: output as usize,
            input: input as usize,
        };
        self.prepare_output_bias(mode)?;
        let key = (shape, bias.ptr, mode);
        let mut plans = self.biased_plans.borrow_mut();
        if let std::collections::btree_map::Entry::Vacant(entry) = plans.entry(key) {
            let plan = Plan::build(
                self.handle,
                (shape.rows, shape.output, shape.input, shape.input),
                1 << 20,
                (mode == super::linear::LinearBiasMode::BeforeOutputRound).then_some(bias.ptr),
                PlanOperands {
                    ab: self.half_dtype,
                    c: self.half_dtype,
                    device_alpha: false,
                },
                PlanAlgo::Heuristic(0),
            )?;
            plan.describe(shape.rows, shape.output, shape.input)?;
            entry.insert(plan);
        }
        Ok(())
    }

    /// FP32 accumulation with bias before or after rounding to the device's stored half.
    pub(crate) fn linear_biased(
        &self,
        weight: super::contracts::Tensor<bf16, 2>,
        bias: super::contracts::Tensor<bf16, 1>,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<bf16, 2>,
        mode: super::linear::LinearBiasMode,
    ) -> Result<()> {
        weight.validate()?;
        bias.validate()?;
        super::linear::validate_call(weight.shape, x, &y.0)?;
        ensure!(
            weight.stride == [u64::from(weight.shape[1]), 1]
                && bias.shape == [weight.shape[0]]
                && bias.stride == [1],
            "biased linear layout mismatch"
        );
        super::linear::disjoint(&weight, &y.0)?;
        super::linear::disjoint(&bias, &y.0)?;
        let add = match mode {
            super::linear::LinearBiasMode::BeforeOutputRound => None,
            super::linear::LinearBiasMode::AfterOutputRound => Some(
                self.bias_add
                    .as_ref()
                    .context("bias add kernel not prepared")?,
            ),
        };
        let shape = LinearShape {
            rows: x.shape[0] as usize,
            output: weight.shape[0] as usize,
            input: weight.shape[1] as usize,
        };
        let plans = self.biased_plans.borrow();
        let p = plans
            .get(&(shape, bias.ptr, mode))
            .with_context(|| format!(
                "biased Lt plan missing rows={} output={} input={} mode={mode:?}; bind before run/capture",
                x.shape[0], weight.shape[0], weight.shape[1],
            ))?;
        let workspace_owner = self.workspace.borrow();
        let (workspace, _read) = workspace_owner.device_ptr(&self.stream);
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
                y.0.ptr as _,
                p.c,
                y.0.ptr as _,
                p.c,
                p.algo.as_ref().context("biased Lt algo missing")?,
                workspace as _,
                self.workspace.borrow().len(),
                self.stream.cu_stream() as _,
            )?;
        }
        if let Some(add) = add {
            let count = u64::from(y.0.shape[0]) * u64::from(y.0.shape[1]);
            unsafe {
                self.stream
                    .launch_builder(add)
                    .arg(&y.0.ptr)
                    .arg(&bias.ptr)
                    .arg(&count)
                    .arg(&y.0.shape[1])
                    .launch(super::ops::grid(
                        count.div_ceil(256).min(65535) as usize,
                        256,
                    ))?;
            }
        }
        Ok(())
    }

    /// Request-bound strided-batch biased Lt plans are keyed by geometry and bias pointer. The
    /// bias is added before the output round.
    pub(crate) fn prepare_biased_batched(
        &mut self,
        shape: BatchedLinear,
        bias: super::contracts::Tensor<bf16, 1>,
    ) -> Result<()> {
        let BatchedLinear {
            rows,
            output,
            input,
            batch,
            offsets,
            bias_stride,
        } = shape;
        ensure!(
            [rows, output, input, batch]
                .iter()
                .all(|&n| n > 0 && n <= i32::MAX as usize)
                && offsets.iter().all(|&offset| offset > 0)
                && bias_stride > 0,
            "invalid batched biased linear geometry {shape:?}"
        );
        bias.validate()?;
        ensure!(
            bias.shape == [u32::try_from(output)?] && bias.stride == [1],
            "linear bias shape mismatch"
        );
        let mut plans = self.batched_biased.borrow_mut();
        if let std::collections::btree_map::Entry::Vacant(entry) = plans.entry((shape, bias.ptr)) {
            let plan = Plan::build_with(
                self.handle,
                (rows, output, input, input),
                self.workspace.borrow().len(),
                Some(bias.ptr),
                PlanOperands {
                    ab: self.half_dtype,
                    c: self.half_dtype,
                    device_alpha: false,
                },
                PlanAlgo::Heuristic(0),
                Some(PlanBatch {
                    count: i32::try_from(batch)?,
                    offsets,
                    bias: Some(bias_stride),
                }),
            )?;
            entry.insert(plan);
        }
        Ok(())
    }

    /// BF16 inputs/weights/bias and FP32 accumulation over a strided batch: `weight [batch,
    /// output, input]`, `x [batch, rows, input]`, `y [batch, rows, output]`, the bias before the
    /// BF16 output round.
    pub(crate) fn linear_biased_batched(
        &self,
        shape: BatchedLinear,
        weight: super::contracts::Tensor<bf16, 3>,
        bias: super::contracts::Tensor<bf16, 1>,
        x: super::contracts::Tensor<bf16, 3>,
        y: &mut super::contracts::TensorMut<bf16, 3>,
    ) -> Result<()> {
        use super::contracts::no_overlap;
        weight.validate()?;
        bias.validate()?;
        x.validate()?;
        y.0.validate()?;
        let [batch, rows, output, input] = [
            u32::try_from(shape.batch)?,
            u32::try_from(shape.rows)?,
            u32::try_from(shape.output)?,
            u32::try_from(shape.input)?,
        ];
        ensure!(
            self.bf16_row_family(),
            "a biased batched projection takes BF16 rows, which this device does not store"
        );
        let [a, b, c] = shape.offsets.map(|offset| offset as u64);
        ensure!(
            weight.shape == [batch, output, input]
                && weight.stride == [a, u64::from(input), 1]
                && x.shape == [batch, rows, input]
                && x.stride == [b, u64::from(input), 1]
                && y.0.shape == [batch, rows, output]
                && y.0.stride == [c, u64::from(output), 1]
                && bias.shape == [output]
                && bias.stride == [1],
            "strided-batch biased linear layout mismatch {shape:?}"
        );
        no_overlap(&weight, &y.0, "weights", "output")?;
        no_overlap(&bias, &y.0, "bias", "output")?;
        no_overlap(&x, &y.0, "input", "output")?;
        let plans = self.batched_biased.borrow();
        let p = plans.get(&(shape, bias.ptr)).with_context(|| {
            format!("strided-batch biased Lt plan missing {shape:?}; bind before run/capture")
        })?;
        let workspace_owner = self.workspace.borrow();
        ensure!(
            p.workspace <= workspace_owner.len(),
            "the biased batched plan's workspace {} exceeds the bound {}",
            p.workspace,
            workspace_owner.len()
        );
        let (workspace, _read) = workspace_owner.device_ptr(&self.stream);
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
                y.0.ptr as _,
                p.c,
                y.0.ptr as _,
                p.c,
                p.algo.as_ref().context("biased Lt algo missing")?,
                workspace as _,
                self.workspace.borrow().len(),
                self.stream.cu_stream() as _,
            )?;
        }
        Ok(())
    }

    /// FP16 A/B, F32 C, host alpha 1. `device_alpha` selects the device-pointer plan.
    pub(crate) fn prepare_wide_f32(
        &self,
        rows: usize,
        output: usize,
        input: usize,
        device_alpha: bool,
    ) -> Result<()> {
        checked_dims(rows, output, input)?;
        let shape = LinearShape {
            rows,
            output,
            input,
        };
        let key = (shape, u8::from(device_alpha));
        let mut plans = self.wide_plans.borrow_mut();
        if let std::collections::btree_map::Entry::Vacant(entry) = plans.entry(key) {
            let plan = Plan::build(
                self.handle,
                (rows, output, input, input),
                self.workspace.borrow().len(),
                None,
                PlanOperands {
                    ab: self.half_dtype,
                    c: sys::cudaDataType_t::CUDA_R_32F,
                    device_alpha,
                },
                PlanAlgo::Heuristic(0),
            )?;
            plan.describe(rows, output, input)?;
            entry.insert(plan);
        }
        Ok(())
    }

    /// `y = x @ weight^T`, stored 16-bit operands to F32 with one single-pass Lt algorithm per
    /// `(output, input)`, invariant across row counts.
    pub(crate) fn linear_wide_f32_invariant(
        &self,
        weight: super::contracts::Tensor<bf16, 2>,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<f32, 2>,
    ) -> Result<()> {
        let shape = wide_f32_shape(weight, x, &y.0)?;
        let algo = {
            let mut families = self.wide_families.borrow_mut();
            if let Some(&algo) = families.get(&(shape.output, shape.input)) {
                algo
            } else {
                let algo = self.pick_wide_f32_family(shape.output, shape.input)?;
                families.insert((shape.output, shape.input), algo);
                algo
            }
        };
        let call = {
            let mut plans = self.wide_plans.borrow_mut();
            let plan = match plans.entry((shape, 2)) {
                std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::btree_map::Entry::Vacant(entry) => {
                    let plan = Plan::build(
                        self.handle,
                        (shape.rows, shape.output, shape.input, shape.input),
                        0,
                        None,
                        PlanOperands {
                            ab: self.half_dtype,
                            c: sys::cudaDataType_t::CUDA_R_32F,
                            device_alpha: false,
                        },
                        PlanAlgo::Fixed(algo),
                    )?;
                    entry.insert(plan)
                }
            };
            wide_call(plan)?
        };
        let alpha = 1f32;
        let beta = 0f32;
        self.launch_wide(
            call,
            weight.ptr,
            x.ptr,
            y.0.ptr,
            (&alpha as *const f32).cast(),
            (&beta as *const f32).cast(),
        )
    }

    /// First zero-workspace, single-pass Lt heuristic algorithm for `(output, input)` that also
    /// passes `cublasLtMatmulAlgoCheck` at `rows = 1`.
    fn pick_wide_f32_family(
        &self,
        output: usize,
        input: usize,
    ) -> Result<sys::cublasLtMatmulAlgo_t> {
        let operands = PlanOperands {
            ab: self.half_dtype,
            c: sys::cudaDataType_t::CUDA_R_32F,
            device_alpha: false,
        };
        let mut limit = 1usize;
        let mut index = 0u32;
        while (index as usize) < limit {
            let plan = Plan::build(
                self.handle,
                (1024, output, input, input),
                0,
                None,
                operands,
                PlanAlgo::Heuristic(index),
            )?;
            limit = plan.algo_count;
            let split_k = plan
                .attr(sys::cublasLtMatmulAlgoConfigAttributes_t::CUBLASLT_ALGO_CONFIG_SPLITK_NUM)?;
            let algo = plan.algo.context("wide F32 family algorithm missing")?;
            if split_k <= 1
                && Plan::build(
                    self.handle,
                    (1, output, input, input),
                    0,
                    None,
                    operands,
                    PlanAlgo::Fixed(algo),
                )
                .is_ok()
            {
                return Ok(algo);
            }
            index += 1;
        }
        anyhow::bail!(
            "no single-pass row-invariant wide F32 Lt algorithm for output={output} input={input}"
        )
    }

    pub(crate) fn linear_wide_f32(
        &self,
        weight: super::contracts::Tensor<bf16, 2>,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<f32, 2>,
    ) -> Result<()> {
        let shape = wide_f32_shape(weight, x, &y.0)?;
        let call = {
            let plans = self.wide_plans.borrow();
            let plan = plans.get(&(shape, 0)).with_context(|| {
                format!(
                    "wide F32 Lt plan missing rows={} output={} input={}",
                    shape.rows, shape.output, shape.input
                )
            })?;
            wide_call(plan)?
        };
        let alpha = 1f32;
        let beta = 0f32;
        self.launch_wide(
            call,
            weight.ptr,
            x.ptr,
            y.0.ptr,
            (&alpha as *const f32).cast(),
            (&beta as *const f32).cast(),
        )
    }

    /// Device alpha and beta. Both pointers are device addresses.
    pub(crate) fn linear_wide_f32_device(
        &self,
        weight: super::contracts::Tensor<bf16, 2>,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<f32, 2>,
        alpha: u64,
        beta: u64,
    ) -> Result<()> {
        let shape = wide_f32_shape(weight, x, &y.0)?;
        ensure!(
            alpha != 0 && beta != 0 && alpha.is_multiple_of(4) && beta.is_multiple_of(4),
            "wide device scale pointers"
        );
        let call = {
            let plans = self.wide_plans.borrow();
            let plan = plans.get(&(shape, 1)).with_context(|| {
                format!(
                    "wide device-alpha Lt plan missing rows={} output={} input={}",
                    shape.rows, shape.output, shape.input
                )
            })?;
            wide_call(plan)?
        };
        self.launch_wide(
            call,
            weight.ptr,
            x.ptr,
            y.0.ptr,
            alpha as *const std::ffi::c_void,
            beta as *const std::ffi::c_void,
        )
    }

    fn launch_wide(
        &self,
        plan: WideCall,
        weight: u64,
        x: u64,
        y: u64,
        alpha: *const std::ffi::c_void,
        beta: *const std::ffi::c_void,
    ) -> Result<()> {
        let workspace_owner = self.workspace.borrow();
        let (workspace, _read) = workspace_owner.device_ptr(&self.stream);
        let workspace_bytes = workspace_owner.len();
        unsafe {
            lt::matmul(
                self.handle,
                plan.desc,
                alpha,
                beta,
                weight as _,
                plan.a,
                x as _,
                plan.b,
                y as _,
                plan.c,
                y as _,
                plan.c,
                &plan.algo,
                workspace as _,
                workspace_bytes,
                self.stream.cu_stream() as _,
            )?;
        }
        Ok(())
    }

    fn stored_half_f32(&self, bits: u16) -> Result<f32> {
        match self.half_dtype {
            sys::cudaDataType_t::CUDA_R_16F => Ok(half::f16::from_bits(bits).to_f32()),
            sys::cudaDataType_t::CUDA_R_16BF => Ok(bf16::from_bits(bits).to_f32()),
            _ => anyhow::bail!("F32-output Lt bias storage is not FP16 or BF16"),
        }
    }

    /// One F32 device buffer per source pointer. Length is `output`.
    fn f32_bias_ptr(&self, bias: super::contracts::Tensor<bf16, 1>, output: u32) -> Result<u64> {
        let output = output as usize;
        let reused = {
            let stored = self.biased_f32_bias.borrow();
            match stored.get(&bias.ptr) {
                Some(slice) => {
                    ensure!(slice.len() == output, "F32 bias length mismatch");
                    let (ptr, _guard) = slice.device_ptr(&self.stream);
                    Some(ptr)
                }
                None => None,
            }
        };
        if let Some(ptr) = reused {
            return Ok(ptr);
        }
        let mut bits = vec![0u16; output];
        unsafe { super::copy::dtoh_async(&mut bits, bias.ptr, &self.stream)? };
        self.stream.synchronize()?;
        let mut values = Vec::with_capacity(output);
        for word in bits {
            values.push(self.stored_half_f32(word)?);
        }
        let device = self.stream.clone_htod(&values)?;
        let ptr = {
            let (ptr, _guard) = device.device_ptr(&self.stream);
            ptr
        };
        self.biased_f32_bias.borrow_mut().insert(bias.ptr, device);
        Ok(ptr)
    }

    /// A/B are the stored half type, C and the bias vector are F32.
    pub(crate) fn prepare_biased_f32(
        &self,
        rows: u32,
        output: u32,
        input: u32,
        bias: super::contracts::Tensor<bf16, 1>,
    ) -> Result<()> {
        ensure!(
            [rows, output, input]
                .iter()
                .all(|&n| n > 0 && n <= i32::MAX as u32),
            "invalid biased F32 linear dimensions"
        );
        bias.validate()?;
        ensure!(
            bias.shape == [output] && bias.stride == [1],
            "linear bias shape mismatch"
        );
        let shape = LinearShape {
            rows: rows as usize,
            output: output as usize,
            input: input as usize,
        };
        let bias_ptr = self.f32_bias_ptr(bias, output)?;
        let mut plans = self.biased_f32_out.borrow_mut();
        if let std::collections::btree_map::Entry::Vacant(entry) = plans.entry((shape, bias.ptr)) {
            let plan = Plan::build(
                self.handle,
                (shape.rows, shape.output, shape.input, shape.input),
                self.workspace.borrow().len(),
                Some(bias_ptr),
                PlanOperands {
                    ab: self.half_dtype,
                    c: sys::cudaDataType_t::CUDA_R_32F,
                    device_alpha: false,
                },
                PlanAlgo::Heuristic(0),
            )?;
            plan.describe(shape.rows, shape.output, shape.input)?;
            entry.insert(plan);
        }
        Ok(())
    }

    pub(crate) fn linear_biased_f32(
        &self,
        weight: super::contracts::Tensor<bf16, 2>,
        bias: super::contracts::Tensor<bf16, 1>,
        x: super::contracts::Tensor<bf16, 2>,
        y: &mut super::contracts::TensorMut<f32, 2>,
    ) -> Result<()> {
        weight.validate()?;
        bias.validate()?;
        let shape = wide_f32_shape(weight, x, &y.0)?;
        ensure!(
            bias.shape == [weight.shape[0]] && bias.stride == [1],
            "biased F32 linear layout mismatch"
        );
        super::linear::disjoint(&bias, &y.0)?;
        let call = {
            let plans = self.biased_f32_out.borrow();
            let plan = plans.get(&(shape, bias.ptr)).with_context(|| {
                format!(
                    "biased F32 Lt plan missing rows={} output={} input={}",
                    shape.rows, shape.output, shape.input
                )
            })?;
            wide_call(plan)?
        };
        let alpha = 1f32;
        let beta = 0f32;
        self.launch_wide(
            call,
            weight.ptr,
            x.ptr,
            y.0.ptr,
            (&alpha as *const f32).cast(),
            (&beta as *const f32).cast(),
        )
    }
}

struct WideCall {
    desc: sys::cublasLtMatmulDesc_t,
    a: sys::cublasLtMatrixLayout_t,
    b: sys::cublasLtMatrixLayout_t,
    c: sys::cublasLtMatrixLayout_t,
    algo: sys::cublasLtMatmulAlgo_t,
}

fn wide_call(plan: &Plan) -> Result<WideCall> {
    Ok(WideCall {
        desc: plan.desc,
        a: plan.a,
        b: plan.b,
        c: plan.c,
        algo: *plan.algo.as_ref().context("wide Lt algo missing")?,
    })
}

fn wide_f32_shape(
    weight: super::contracts::Tensor<bf16, 2>,
    x: super::contracts::Tensor<bf16, 2>,
    y: &super::contracts::Tensor<f32, 2>,
) -> Result<LinearShape> {
    weight.validate()?;
    x.validate()?;
    y.validate()?;
    ensure!(
        weight.shape[0] > 0
            && weight.shape[1] > 0
            && weight.shape.iter().all(|&v| v <= i32::MAX as u32)
            && weight.stride == [u64::from(weight.shape[1]), 1]
            && x.shape[1] == weight.shape[1]
            && y.shape == [x.shape[0], weight.shape[0]]
            && x.stride == [u64::from(weight.shape[1]), 1]
            && y.stride == [u64::from(weight.shape[0]), 1],
        "wide F32 linear layout"
    );
    super::linear::disjoint(&weight, y)?;
    super::linear::disjoint(&x, y)?;
    Ok(LinearShape {
        rows: x.shape[0] as usize,
        output: weight.shape[0] as usize,
        input: weight.shape[1] as usize,
    })
}

pub(crate) fn linear_f32_on(
    blas: &CudaBlas,
    weight: super::contracts::Tensor<f32, 2>,
    x: super::contracts::Tensor<f32, 2>,
    y: &mut super::contracts::TensorMut<f32, 2>,
) -> Result<()> {
    linear_f32_with(
        blas,
        (weight, x, y),
        bs::cublasComputeType_t::CUBLAS_COMPUTE_32F,
        0.0,
    )
}

/// `y = x weight^T + beta y` with TF32 tensor-core products (`CUBLAS_COMPUTE_32F_FAST_TF32`), sm80 and
/// newer; `beta` is 1 when `accumulate`, else 0.
pub(crate) fn linear_f32_tf32_on(
    blas: &CudaBlas,
    weight: super::contracts::Tensor<f32, 2>,
    x: super::contracts::Tensor<f32, 2>,
    y: &mut super::contracts::TensorMut<f32, 2>,
    accumulate: bool,
) -> Result<()> {
    linear_f32_with(
        blas,
        (weight, x, y),
        bs::cublasComputeType_t::CUBLAS_COMPUTE_32F_FAST_TF32,
        if accumulate { 1.0 } else { 0.0 },
    )
}

/// Dense F32 operands; the output is column-major, or row-major with a row pitch of at least its width.
fn linear_f32_with(
    blas: &CudaBlas,
    (weight, x, y): (
        super::contracts::Tensor<f32, 2>,
        super::contracts::Tensor<f32, 2>,
        &mut super::contracts::TensorMut<f32, 2>,
    ),
    compute: bs::cublasComputeType_t,
    beta: f32,
) -> Result<()> {
    weight.validate()?;
    x.validate()?;
    y.0.validate()?;
    let rows = x.shape[0] as usize;
    let input = x.shape[1] as usize;
    let output = weight.shape[0] as usize;
    checked_dims(rows, output, input)?;
    let column_major = y.0.stride[0] == 1 && y.0.stride[1] >= rows as u64;
    let row_major = y.0.stride[1] == 1 && y.0.stride[0] >= output as u64;
    ensure!(
        weight.shape == [output as u32, input as u32]
            && weight.stride == [input as u64, 1]
            && x.stride == [input as u64, 1]
            && y.0.shape == [rows as u32, output as u32]
            && (row_major || column_major),
        "FP32 linear requires dense operands and row/column-major output"
    );
    let (m, n, a, b, ld) = if column_major {
        (
            rows,
            output,
            x.ptr,
            weight.ptr,
            usize::try_from(y.0.stride[1])?,
        )
    } else {
        (
            output,
            rows,
            weight.ptr,
            x.ptr,
            usize::try_from(y.0.stride[0])?,
        )
    };
    ensure!(ld <= i32::MAX as usize, "FP32 linear output pitch overflow");
    let alpha = 1f32;
    unsafe {
        bs::cublasGemmEx(
            *blas.handle(),
            bs::cublasOperation_t::CUBLAS_OP_T,
            bs::cublasOperation_t::CUBLAS_OP_N,
            m as i32,
            n as i32,
            input as i32,
            (&alpha as *const f32).cast(),
            a as *const core::ffi::c_void,
            bs::cudaDataType_t::CUDA_R_32F,
            input as i32,
            b as *const core::ffi::c_void,
            bs::cudaDataType_t::CUDA_R_32F,
            input as i32,
            (&beta as *const f32).cast(),
            y.0.ptr as *mut core::ffi::c_void,
            bs::cudaDataType_t::CUDA_R_32F,
            ld as i32,
            compute,
            bs::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
        )
        .result()?;
    }
    Ok(())
}

/// `y = x weight^T + beta y` over `batches` of `pixels` rows. The activation batch stride
/// may exceed `pixels * input` (the stride-1 pad gap is `2 * input`).
/// # Safety
/// Pointers cover the strided matrices.
/// Their allocations and ordering remain valid until the stream completes.
pub(crate) unsafe fn linear_f32_strided_batch_on(
    blas: &CudaBlas,
    weight: super::contracts::Tensor<f32, 2>,
    (x, x_stride): (u64, i64),
    (y, y_stride): (u64, i64),
    (batches, pixels): (u32, u32),
    beta: f32,
) -> Result<()> {
    weight.validate()?;
    let output = weight.shape[0] as usize;
    let input = weight.shape[1] as usize;
    let rows = pixels as usize;
    checked_dims(rows, output, input)?;
    ensure!(
        batches > 0
            && weight.shape == [output as u32, input as u32]
            && weight.stride == [input as u64, 1]
            && x != 0
            && y != 0
            && x % 4 == 0
            && y % 4 == 0
            && x_stride > 0
            && y_stride > 0
            && beta.is_finite(),
        "strided F32 linear layout"
    );
    let dense_x = i64::try_from(rows)? * i64::try_from(input)?;
    let dense_y = i64::try_from(rows)? * i64::try_from(output)?;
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
        super::contracts::spans_disjoint(weight.ptr, weight.span_bytes, y, y_bytes)?,
        "strided F32 weight overlaps output"
    );
    ensure!(
        super::contracts::spans_disjoint(x, x_bytes, y, y_bytes)?,
        "strided F32 activation overlaps output"
    );
    let alpha = 1f32;
    unsafe {
        bs::cublasGemmStridedBatchedEx(
            *blas.handle(),
            bs::cublasOperation_t::CUBLAS_OP_T,
            bs::cublasOperation_t::CUBLAS_OP_N,
            output as i32,
            pixels as i32,
            input as i32,
            (&alpha as *const f32).cast(),
            weight.ptr as *const core::ffi::c_void,
            bs::cudaDataType_t::CUDA_R_32F,
            input as i32,
            0,
            x as *const core::ffi::c_void,
            bs::cudaDataType_t::CUDA_R_32F,
            input as i32,
            x_stride,
            (&beta as *const f32).cast(),
            y as *mut core::ffi::c_void,
            bs::cudaDataType_t::CUDA_R_32F,
            output as i32,
            y_stride,
            i32::try_from(batches)?,
            bs::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            bs::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
        )
        .result()?;
    }
    Ok(())
}

pub(crate) fn batched_f32_on(
    blas: &CudaBlas,
    left: super::contracts::Tensor<f32, 3>,
    right: super::contracts::Tensor<f32, 3>,
    output: &mut super::contracts::TensorMut<f32, 3>,
    transpose: [bool; 2],
    alpha: f32,
) -> Result<()> {
    use super::contracts::no_overlap;
    for t in [&left, &right, &output.0] {
        t.validate()?;
        ensure!(
            t.stride[2] == 1
                && t.stride[1] >= u64::from(t.shape[2])
                && (t.stride[0] >= u64::from(t.shape[1]) * t.stride[1]
                    || (t.stride[0] == u64::from(t.shape[2])
                        && t.stride[1] >= u64::from(t.shape[0]) * t.stride[0])),
            "F32 batched GEMM row/head stride"
        );
    }
    no_overlap(&left, &output.0, "left", "output")?;
    no_overlap(&right, &output.0, "right", "output")?;
    let [m, k] = if transpose[0] {
        [left.shape[2], left.shape[1]]
    } else {
        [left.shape[1], left.shape[2]]
    };
    let [rk, n] = if transpose[1] {
        [right.shape[2], right.shape[1]]
    } else {
        [right.shape[1], right.shape[2]]
    };
    let batches = left.shape[0];
    ensure!(
        k == rk
            && right.shape[0] == batches
            && output.0.shape == [batches, m, n]
            && alpha.is_finite(),
        "F32 batched GEMM shape/scale mismatch"
    );
    let trans = |value: bool| {
        if value {
            bs::cublasOperation_t::CUBLAS_OP_T
        } else {
            bs::cublasOperation_t::CUBLAS_OP_N
        }
    };
    let beta = 0f32;
    unsafe {
        bs::cublasGemmStridedBatchedEx(
            *blas.handle(),
            trans(transpose[1]),
            trans(transpose[0]),
            i32::try_from(n)?,
            i32::try_from(m)?,
            i32::try_from(k)?,
            (&alpha as *const f32).cast(),
            right.ptr as *const core::ffi::c_void,
            bs::cudaDataType_t::CUDA_R_32F,
            i32::try_from(right.stride[1])?,
            i64::try_from(right.stride[0])?,
            left.ptr as *const core::ffi::c_void,
            bs::cudaDataType_t::CUDA_R_32F,
            i32::try_from(left.stride[1])?,
            i64::try_from(left.stride[0])?,
            (&beta as *const f32).cast(),
            output.0.ptr as *mut core::ffi::c_void,
            bs::cudaDataType_t::CUDA_R_32F,
            i32::try_from(output.0.stride[1])?,
            i64::try_from(output.0.stride[0])?,
            i32::try_from(batches)?,
            bs::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            bs::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
        )
        .result()?;
    }
    Ok(())
}

impl Blas {
    /// `y = x weight^T + beta y` over `batches` of `pixels` rows. The activation batch stride
    /// may exceed `pixels * input` (the stride-1 pad gap is `2 * input`).
    /// # Safety
    /// Pointers cover the strided matrices.
    /// Their allocations and ordering remain valid until the stream completes.
    pub(crate) unsafe fn linear_f32_strided_batch(
        &self,
        weight: super::contracts::Tensor<f32, 2>,
        x: (u64, i64),
        y: (u64, i64),
        tile: (u32, u32),
        beta: f32,
    ) -> Result<()> {
        unsafe { linear_f32_strided_batch_on(&self.decode, weight, x, y, tile, beta) }
    }

    pub(crate) fn batched_f32(
        &self,
        left: super::contracts::Tensor<f32, 3>,
        right: super::contracts::Tensor<f32, 3>,
        output: &mut super::contracts::TensorMut<f32, 3>,
        transpose: [bool; 2],
        alpha: f32,
    ) -> Result<()> {
        batched_f32_on(&self.decode, left, right, output, transpose, alpha)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    #[test]
    #[ignore = "GPU window required"]
    fn skinny_staging_row_buckets_gpu() -> Result<()> {
        use super::super::contracts::view;
        use super::super::linear::Bf16F32Plan;
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let d = Device::new(0)?;
        let ops = Ops::new(&d.ctx)?;
        let b = Blas::new(
            &d,
            &ops,
            &std::env::temp_dir(),
            Rc::new(super::super::closure::Closure::new(
                false,
                "skinny staging".into(),
            )),
        )?;
        let stream = &d.stream;
        let narrow = |v: f32| {
            if d.info.arch.fp16_stored_half() {
                bf16::from_bits(f16::from_f32(v).to_bits())
            } else {
                bf16::from_f32(v)
            }
        };
        let (n, k) = (67usize, 512usize);
        let w = stream.clone_htod(
            &(0..n * k)
                .map(|i| narrow(((i * 17 + i / k) % 11) as f32 - 5.))
                .collect::<Vec<_>>(),
        )?;
        let x = stream.clone_htod(
            &(0..16 * k)
                .map(|i| narrow(((i * 19 + i / k) % 7) as f32 - 3.))
                .collect::<Vec<_>>(),
        )?;
        for m in [8, 9, 1, 16, 8] {
            let shape = LinearShape {
                rows: m,
                output: n,
                input: k,
            };
            b.prepare_skinny(shape)?;
            let mut y = stream.alloc_zeros::<bf16>(m * n)?;
            let wide = stream.alloc_zeros::<f32>(m * n)?;
            let xf = view(&x, stream, 0, [m as u32, k as u32], [k as u64, 1])?;
            let wf = view(&w, stream, 0, [n as u32, k as u32], [k as u64, 1])?;
            let yf = view(&wide, stream, 0, [m as u32, n as u32], [n as u64, 1])?;
            let wide_plan = Bf16F32Plan::new(&d.ctx, xf, wf, yf)?;
            d.finish_upload()?;
            for graph in [false, true] {
                if graph {
                    stream.synchronize()?;
                    stream.begin_capture(
                        cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                    )?;
                }
                b.skinny(&w, &x.slice(..m * k), &mut y.slice_mut(..), shape)?;
                wide_plan.run(stream)?;
                if graph {
                    crate::backend::cuda::skinny_fault::end_capture(
                        stream.clone(),
                        cudarc::driver::sys::CUgraphInstantiate_flags(0),
                    )?
                    .context("empty skinny graph")?
                    .launch()?;
                }
                let small = stream.clone_dtoh(&y)?;
                let large = stream.clone_dtoh(&wide)?;
                for r in 0..m {
                    for o in 0..n {
                        let expected = (0..k)
                            .map(|c| {
                                ((((o * k + c) * 17 + o) % 11) as i32 - 5)
                                    * ((((r * k + c) * 19 + r) % 7) as i32 - 3)
                            })
                            .sum::<i32>() as f32;
                        ensure!(
                            large[r * n + o].to_bits() == expected.to_bits()
                                && small[r * n + o].to_bits() == narrow(expected).to_bits(),
                            "skinny m={m} r={r} o={o}"
                        );
                    }
                }
                ensure!(
                    m == 1 || small[..n] != small[n..2 * n],
                    "row displacement control"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn bind_workspace_is_refused_once_the_closure_is_ready() -> Result<()> {
        let runtime =
            std::env::temp_dir().join(format!("ff-bind-workspace-{}", std::process::id()));
        std::fs::create_dir_all(&runtime)?;
        let result = (|| -> Result<()> {
            let device = super::super::Device::new(0)?;
            let ops = super::super::ops::Ops::new(&device.ctx)?;
            let closure = Rc::new(super::super::closure::Closure::new(
                true,
                "bind workspace guard".into(),
            ));
            let blas = Blas::new(&device, &ops, &runtime, closure.clone())?;
            let initial = blas.workspace_bytes();
            blas.bind_workspace(initial + 1024 * 1024)?;
            ensure!(
                blas.workspace.borrow().len() == initial + 1024 * 1024,
                "the workspace did not grow before Ready: {} against {initial}",
                blas.workspace.borrow().len()
            );
            closure.freeze_fixed()?;
            closure.ready(std::time::Instant::now())?;
            let error = blas
                .bind_workspace(initial + 2 * 1024 * 1024)
                .expect_err("bind_workspace ran after Ready");
            ensure!(error.to_string().contains("must precede Ready"), "{error}");
            ensure!(
                closure.assert_ready().is_err(),
                "the late binding was not recorded"
            );
            Ok(())
        })();
        let _ = std::fs::remove_dir_all(&runtime);
        result
    }

    #[test]
    fn lt_operand_maps_to_cublas_data_type() {
        use crate::backend::setup::{LtOperand, lt_compute_operand};
        assert_eq!(
            cuda_lt_dtype(LtOperand::F16),
            sys::cudaDataType_t::CUDA_R_16F
        );
        assert_eq!(
            cuda_lt_dtype(LtOperand::Bf16),
            sys::cudaDataType_t::CUDA_R_16BF
        );
        assert_eq!(
            cuda_lt_dtype(LtOperand::F32),
            sys::cudaDataType_t::CUDA_R_32F
        );
        assert_eq!(
            cuda_lt_dtype(lt_compute_operand()),
            sys::cudaDataType_t::CUDA_R_32F
        );
    }

    #[test]
    fn grouped_biased_plan_keeps_the_fp16_operand() {
        let fp16 = sys::cudaDataType_t::CUDA_R_16F;
        assert_eq!(biased_group_dtypes(fp16), (fp16, fp16));
        let bf16 = sys::cudaDataType_t::CUDA_R_16BF;
        assert_eq!(biased_group_dtypes(bf16), (bf16, bf16));
    }

    #[test]
    fn cublas_half_dtype_follows_stored_half_operand() -> Result<()> {
        assert_eq!(
            cuda_bs_dtype(sys::cudaDataType_t::CUDA_R_16F)?,
            bs::cudaDataType_t::CUDA_R_16F
        );
        assert_eq!(
            cuda_bs_dtype(sys::cudaDataType_t::CUDA_R_16BF)?,
            bs::cudaDataType_t::CUDA_R_16BF
        );
        assert!(cuda_bs_dtype(sys::cudaDataType_t::CUDA_R_32F).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "exclusive CUDA window and an empty FLYINGFISH_RUNTIME_DIR"]
    fn m1_calibration_binds_skinny_gpu() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let runtime = PathBuf::from(
            std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
        );
        ensure!(
            std::fs::read_dir(&runtime)?.next().is_none(),
            "runtime must be empty"
        );
        let device = Device::new(0)?;
        let ops = Ops::new(&device.ctx)?;
        device.finish_upload()?;
        let stream = &device.stream;
        for output in [32, 2048] {
            let shape = LinearShape {
                rows: 1,
                output,
                input: 2048,
            };
            let mut cold = Blas::new(
                &device,
                &ops,
                &runtime,
                Rc::new(super::super::closure::Closure::new(
                    true,
                    "cold M1 gate".into(),
                )),
            )?;
            cold.prepare(128, output, shape.input)?;
            assert!(cold.skinny_plans.borrow().is_empty());
            let w = stream.clone_htod(&super::super::random(output * shape.input, 13))?;
            let x = stream.clone_htod(&super::super::random(shape.input, 17))?;
            cold.calibrate_shape(&w, &x.slice(..), shape, &mut None)?;
            let mut y = stream.alloc_zeros::<bf16>(output)?;
            cold.skinny(&w, &x.slice(..), &mut y.slice_mut(..), shape)?;
            let expected = stream.clone_dtoh(&y)?;
            ensure!(
                expected.iter().all(|v| v.is_finite()),
                "nonfinite M1 reference"
            );
            let path = cold.choice_path(shape);
            let mut cache: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
            let skinny = serde_json::to_value(LinearImpl::Skinny)?;
            for trial in cache["trials"]
                .as_array_mut()
                .context("linear trials missing")?
            {
                let median = if trial["implementation"] == skinny {
                    1.0
                } else {
                    2.0
                };
                for key in ["median_us", "p10_us", "p90_us"] {
                    trial[key] = median.into();
                }
            }
            cache["choice"]["implementation"] = skinny;
            cache["choice"]["median_us"] = 1.0.into();
            let frozen = serde_json::to_vec(&cache)?;
            std::fs::write(&path, &frozen)?;
            for cached_calibration in [false, true] {
                let mut loaded = Blas::new(
                    &device,
                    &ops,
                    &runtime,
                    Rc::new(super::super::closure::Closure::new(
                        false,
                        "frozen M1 gate".into(),
                    )),
                )?;
                assert!(loaded.skinny_plans.borrow().is_empty());
                if cached_calibration {
                    let mut scratch = None;
                    loaded.calibrate_shape(&w, &x.slice(..), shape, &mut scratch)?;
                    assert!(scratch.is_none());
                } else {
                    loaded.load_choices(&std::collections::BTreeSet::from([shape]))?;
                }
                for graph in [false, true] {
                    if graph {
                        stream.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                    }
                    let launch = loaded.linear(
                        &w,
                        &x.slice(..),
                        &mut y.slice_mut(..),
                        1,
                        output,
                        shape.input,
                    );
                    if graph {
                        let captured = crate::backend::cuda::skinny_fault::end_capture(
                            stream.clone(),
                            cudarc::driver::sys::CUgraphInstantiate_flags(0),
                        );
                        launch?;
                        captured?.context("M1 gate captured no graph")?.launch()?;
                    } else {
                        launch?;
                    }
                    let actual = stream.clone_dtoh(&y)?;
                    ensure!(
                        actual
                            .iter()
                            .zip(&expected)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "DEFECT M1 frozen Skinny output changed: {shape:?} cached_calibration={cached_calibration} graph={graph}"
                    );
                }
                ensure!(std::fs::read(&path)? == frozen, "frozen M1 cache changed");
            }
            println!(
                "PASS M1_SKINNY_BINDING weight=[{output},2048] cold=true cached_calibration=true frozen_load=true eager_graph_bits=0 fixture=planted_frozen_skinny"
            );
        }
        Ok(())
    }

    #[test]
    fn algorithm_identity_survives_heuristic_reordering() -> Result<()> {
        let a = LtAlgorithm {
            id: 7,
            tile: 20,
            split_k: 1,
            reduction: 0,
            swizzle: 0,
            custom: 0,
            stages: 16,
            inner: 0,
            cluster: 0,
        };
        let b = LtAlgorithm { tile: 21, ..a };
        let original = [LinearImpl::CublasLt(a), LinearImpl::CublasLt(b)];
        let reordered = [original[1].clone(), original[0].clone()];
        assert_eq!(algorithm_index(&original, &original[0])?, 0);
        assert_eq!(algorithm_index(&reordered, &original[0])?, 1);
        for wrong in [
            LtAlgorithm { id: 8, ..a },
            LtAlgorithm { tile: 22, ..a },
            LtAlgorithm { stages: 17, ..a },
        ] {
            assert!(algorithm_index(&original, &LinearImpl::CublasLt(wrong)).is_err());
        }
        assert!(
            algorithm_index(&[original[0].clone(), original[0].clone()], &original[0]).is_err()
        );
        Ok(())
    }

    /// Only the i32-cast paths (rows == 1 cuBLAS and skinny) are bounded.
    #[test]
    fn linear_dimensions_must_fit_i32() {
        checked_dims(1, 5120, 17408).expect("Q38 M1 shape");
        checked_dims(16, 17408, 5120).expect("skinny-bounded rows");
        checked_dims(2048, 17408, 5120).expect("multi-row Lt shape passes the pure check");
        assert!(checked_dims(1, (i32::MAX as usize) + 1, 17408).is_err());
        assert!(checked_dims(1, 5120, (i32::MAX as usize) + 1).is_err());
        assert!(checked_dims(0, 5120, 17408).is_err());
        for (output, input, tiny) in [
            (32, 2, true),
            (32, 128, true),
            (32, 130, true),
            (64, 130, true),
            (32, 2048, true),
            (48, 5120, true),
            (65, 256, false),
        ] {
            for rows in [1, 16] {
                let launch = Blas::skinny_launch(
                    LinearShape {
                        rows,
                        output,
                        input,
                    },
                    tiny,
                )
                .expect("supported skinny shape");
                assert_eq!(
                    launch.grid_dim.0 as usize,
                    if tiny { output } else { output.div_ceil(16) }
                );
                assert_eq!(
                    launch.shared_mem_bytes,
                    if tiny {
                        16
                    } else if rows <= 8 {
                        27_648
                    } else {
                        36_864
                    }
                );
            }
        }
        for (rows, output, input, tiny) in [
            (1, 32, 129, true),
            (1, 65, 128, false),
            (1, 32, 128, false),
            (0, 32, 128, true),
            (17, 32, 128, true),
            (1, 0, 128, true),
            (1, 32, 0, true),
        ] {
            assert!(
                Blas::skinny_launch(
                    LinearShape {
                        rows,
                        output,
                        input
                    },
                    tiny
                )
                .is_err()
            );
        }
    }

    struct Floor {
        name: &'static str,
        m: i32,
        out: i32,
        k: i32,
        tiny: i32,
        pad_k: i32,
        tile: bool,
        max_abs: f64,
        rmse: f64,
    }

    // Twice the 2026-11-19T10:35:51Z floor. eps_min 1e-6 / 1e-7 does not bind.
    const FLOOR: &[Floor] = &[
        Floor {
            name: "tiny1",
            m: 1,
            out: 8,
            k: 32,
            tiny: 1,
            pad_k: 0,
            tile: false,
            max_abs: 0.015625,
            rmse: 0.0126576966,
        },
        Floor {
            name: "tiny7",
            m: 7,
            out: 16,
            k: 128,
            tiny: 1,
            pad_k: 0,
            tile: false,
            max_abs: 0.5,
            rmse: 0.123593084,
        },
        Floor {
            name: "full16",
            m: 16,
            out: 48,
            k: 256,
            tiny: 0,
            pad_k: 0,
            tile: false,
            max_abs: 1.0,
            rmse: 0.167570942,
        },
        Floor {
            name: "m1",
            m: 1,
            out: 48,
            k: 256,
            tiny: 0,
            pad_k: 0,
            tile: false,
            max_abs: 0.375,
            rmse: 0.142660596,
        },
        Floor {
            name: "m17",
            m: 17,
            out: 32,
            k: 256,
            tiny: 0,
            pad_k: 0,
            tile: true,
            max_abs: 0.5,
            rmse: 0.154278528,
        },
        Floor {
            name: "m64",
            m: 64,
            out: 64,
            k: 512,
            tiny: 0,
            pad_k: 0,
            tile: true,
            max_abs: 1.0,
            rmse: 0.2326228,
        },
        Floor {
            name: "prod64",
            m: 64,
            out: 5376,
            k: 5376,
            tiny: 0,
            pad_k: 0,
            tile: true,
            max_abs: 4.0,
            rmse: 0.73971736,
        },
        Floor {
            name: "tail12",
            m: 8,
            out: 32,
            k: 12,
            tiny: 0,
            pad_k: 256,
            tile: true,
            max_abs: 0.125,
            rmse: 0.037559314,
        },
    ];

    struct Draw(u32);

    impl Draw {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
            (self.0 >> 8) as f32 * (1.0 / 16777216.0) * 6.0 - 3.0
        }
    }

    struct Row {
        w: u64,
        x: u64,
        y: u64,
        out: i32,
        k: i32,
        m: i32,
        tiny: i32,
    }

    fn launch_row(stream: &Arc<CudaStream>, function: &CudaFunction, row: Row) -> Result<()> {
        let (grid_x, grid_y, smem) = if row.tiny != 0 {
            (row.out as u32, row.m as u32, 16)
        } else {
            (
                (row.out as u32).div_ceil(16),
                1,
                super::super::linear::skinny_stage_bytes(row.m as usize),
            )
        };
        unsafe {
            stream
                .launch_builder(function)
                .arg(&row.w)
                .arg(&row.x)
                .arg(&row.y)
                .arg(&row.out)
                .arg(&row.k)
                .arg(&(i64::from(row.k)))
                .arg(&row.m)
                .arg(&row.tiny)
                .launch(LaunchConfig {
                    grid_dim: (grid_x, grid_y, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: smem,
                })?;
        }
        Ok(())
    }

    fn rounded_pair(draw: &mut Draw, rows: i32, cols: i32, live: i32) -> (Vec<bf16>, Vec<f16>) {
        let mut b = Vec::with_capacity((rows as usize) * (cols as usize));
        let mut f = Vec::with_capacity((rows as usize) * (cols as usize));
        for _row in 0..rows {
            for col in 0..cols {
                let v = if col < live { draw.next() } else { 0.0 };
                let bits = bf16::from_f32(v);
                b.push(bits);
                f.push(f16::from_f32(bits.to_f32()));
            }
        }
        (b, f)
    }

    fn distance(fp: &[f16], bf: &[bf16]) -> (f64, f64) {
        let mut max_abs = 0.0f64;
        let mut sse = 0.0f64;
        for (a, b) in fp.iter().zip(bf) {
            let d = f64::from(a.to_f32()) - f64::from(b.to_f32());
            max_abs = max_abs.max(d.abs());
            sse += d * d;
        }
        (max_abs, (sse / fp.len() as f64).sqrt())
    }

    fn score_cell(
        stream: &Arc<CudaStream>,
        bf16_fn: &CudaFunction,
        fp16_fn: &CudaFunction,
        draw: &mut Draw,
        cell: &Floor,
    ) -> Result<bool> {
        let bf_k = if cell.pad_k > 0 { cell.pad_k } else { cell.k };
        let y_n = (cell.m as usize)
            .checked_mul(cell.out as usize)
            .context("output extent")?;
        let (hw, fw) = rounded_pair(draw, cell.out, bf_k, cell.k);
        let (hx, fx) = rounded_pair(draw, cell.m, bf_k, cell.k);
        let dw = stream.clone_htod(&hw)?;
        let dx = stream.clone_htod(&hx)?;
        let mut dy = stream.alloc_zeros::<bf16>(y_n)?;
        {
            let (wp, _wg) = dw.device_ptr(stream);
            let (xp, _xg) = dx.device_ptr(stream);
            let (yp, _yg) = dy.device_ptr_mut(stream);
            if cell.tile {
                let mut m0 = 0i32;
                while m0 < cell.m {
                    let mt = (cell.m - m0).min(16);
                    launch_row(
                        stream,
                        bf16_fn,
                        Row {
                            w: wp,
                            x: xp + (m0 as u64) * (bf_k as u64) * 2,
                            y: yp + (m0 as u64) * (cell.out as u64) * 2,
                            out: cell.out,
                            k: bf_k,
                            m: mt,
                            tiny: 0,
                        },
                    )?;
                    m0 += 16;
                }
            } else {
                launch_row(
                    stream,
                    bf16_fn,
                    Row {
                        w: wp,
                        x: xp,
                        y: yp,
                        out: cell.out,
                        k: bf_k,
                        m: cell.m,
                        tiny: cell.tiny,
                    },
                )?;
            }
        }
        let (ew, ex, fp_k) = if cell.pad_k > 0 {
            let mut pw = Vec::new();
            let mut px = Vec::new();
            for row in 0..cell.out as usize {
                let start = row * bf_k as usize;
                pw.extend_from_slice(&fw[start..start + cell.k as usize]);
            }
            for row in 0..cell.m as usize {
                let start = row * bf_k as usize;
                px.extend_from_slice(&fx[start..start + cell.k as usize]);
            }
            (stream.clone_htod(&pw)?, stream.clone_htod(&px)?, cell.k)
        } else {
            (stream.clone_htod(&fw)?, stream.clone_htod(&fx)?, bf_k)
        };
        let mut ey = stream.alloc_zeros::<f16>(y_n)?;
        {
            let (ewp, _ewg) = ew.device_ptr(stream);
            let (exp, _exg) = ex.device_ptr(stream);
            let (eyp, _eyg) = ey.device_ptr_mut(stream);
            launch_row(
                stream,
                fp16_fn,
                Row {
                    w: ewp,
                    x: exp,
                    y: eyp,
                    out: cell.out,
                    k: fp_k,
                    m: cell.m,
                    tiny: cell.tiny,
                },
            )?;
        }
        let hy = stream.clone_dtoh(&dy)?;
        let fy = stream.clone_dtoh(&ey)?;
        ensure!(
            hy.iter().all(|v| v.is_finite()) && fy.iter().all(|v| v.is_finite()),
            "non-finite output {}",
            cell.name
        );
        let (max_abs, rmse) = distance(&fy, &hy);
        let pass = max_abs <= cell.max_abs && rmse <= cell.rmse;
        println!(
            "CASE {} m={} out={} in={} tiny={} max_abs={max_abs:.8} rmse={rmse:.8} n={y_n} bound_abs={} bound_rmse={} {}",
            cell.name,
            cell.m,
            cell.out,
            cell.k,
            cell.tiny,
            cell.max_abs,
            cell.rmse,
            if pass { "PASS" } else { "DEFECT" }
        );
        Ok(pass)
    }

    fn check_skinny_range(
        stream: &Arc<CudaStream>,
        module: &Arc<cudarc::driver::CudaModule>,
    ) -> Result<()> {
        use crate::backend::cuda::skinny_fault::{StoreFault, end_capture};
        use cudarc::driver::sys::{CUgraphInstantiate_flags, CUstreamCaptureMode};
        let store = StoreFault::new(module.clone(), stream)?;
        let half = module.load_function("gemm_skinny_bf16")?;
        let wide = module.load_function("gemm_skinny_bf16_f32")?;
        let (out, k) = (32usize, 256usize);
        let mut weights = vec![f16::ZERO; out * k];
        for row in weights.chunks_exact_mut(k) {
            row[0] = f16::from_f32(256.0);
            row[1] = f16::ONE;
        }
        let weights = stream.clone_htod(&weights)?;
        let (wp, _wg) = weights.device_ptr(stream);
        for m in [1usize, 16] {
            let mut x = stream.alloc_zeros::<f16>(m * k)?;
            let safe = stream.alloc_zeros::<f16>(m * k)?;
            let mut y = stream.alloc_zeros::<f16>(m * out)?;
            let mut safe_y = stream.alloc_zeros::<f16>(m * out)?;
            let mut wide_y = stream.alloc_zeros::<f32>(m * out)?;
            let xp = x.device_ptr(stream).0;
            let safe_xp = safe.device_ptr(stream).0;
            let yp = y.device_ptr_mut(stream).0;
            let safe_yp = safe_y.device_ptr_mut(stream).0;
            let wide_yp = wide_y.device_ptr_mut(stream).0;
            for tiny in [0, 1] {
                let project = |x, y| {
                    store.run(stream, || {
                        launch_row(
                            stream,
                            &half,
                            Row {
                                w: wp,
                                x,
                                y,
                                out: out as i32,
                                k: k as i32,
                                m: m as i32,
                                tiny,
                            },
                        )
                    })
                };
                stream.synchronize()?;
                stream.begin_capture(CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                let captured = project(xp, yp).and_then(|()| project(safe_xp, safe_yp));
                let graph = end_capture(stream.clone(), CUgraphInstantiate_flags(0));
                captured?;
                let graph = graph?.context("skinny range graph is empty")?;
                for replay in [false, true] {
                    for (first, second, valid) in [
                        (256.0, -32.0, true),
                        (256.0, 0.0, false),
                        (256.0, -32.0, true),
                        (-256.0, 0.0, false),
                        (-256.0, 32.0, true),
                        (f32::NAN, 0.0, false),
                        (256.0, -32.0, true),
                    ] {
                        let mut input = vec![f16::ZERO; m * k];
                        for row in input.chunks_exact_mut(k) {
                            row[0] = f16::from_f32(first);
                            row[1] = f16::from_f32(second);
                        }
                        stream.memcpy_htod(&input, &mut x)?;
                        let result = if replay {
                            graph.launch()
                        } else {
                            project(xp, yp)
                        };
                        if valid {
                            result?;
                            let expected = f16::from_f32(first * 256.0 + second);
                            ensure!(
                                stream.clone_dtoh(&y)?.iter().all(|v| *v == expected),
                                "skinny store value m={m} tiny={tiny} replay={replay} expected={expected}"
                            );
                        } else {
                            let err = result.expect_err("skinny GEMM accepted overflow or NaN");
                            ensure!(
                                err.to_string().contains("skinny GEMM FP16 output"),
                                "unexpected skinny error: {err:#}"
                            );
                        }
                        if first == 256.0 && second == 0.0 && !valid && !replay && tiny == 0 {
                            unsafe {
                                stream
                                    .launch_builder(&wide)
                                    .arg(&wp)
                                    .arg(&xp)
                                    .arg(&wide_yp)
                                    .arg(&(out as i32))
                                    .arg(&(k as i32))
                                    .arg(&(k as i64))
                                    .arg(&(m as i32))
                                    .launch(Blas::skinny_launch(
                                        LinearShape {
                                            rows: m,
                                            output: out,
                                            input: k,
                                        },
                                        false,
                                    )?)?;
                            }
                            ensure!(
                                stream.clone_dtoh(&wide_y)?.iter().all(|&v| v == 65_536.0),
                                "F32 skinny GEMM lost exact +65536 at m={m}"
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "FP16 skinny GEMM boundaries and BF16 production floor"]
    fn gemm_skinny_fp16_matches_bf16_floor_gpu() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let device = Device::new(0)?;
        let sm = cubin::capability(&device.ctx)?;
        let name = if sm == 75 {
            "gemm_skinny"
        } else {
            "gemm_skinny_fp16"
        };
        let fp16_module = cubin::module(&device.ctx, name)?;
        let stream = &device.stream;
        check_skinny_range(stream, &fp16_module)?;
        println!("SKINNY_FP16_RANGE_SUMMARY sm={sm} half_cases=56 wide_cases=2 defects=0");
        if sm == 75 {
            return Ok(());
        }
        let fp16 = fp16_module.load_function("gemm_skinny_bf16")?;
        let bf16_module = cubin::module(&device.ctx, "gemm_skinny")?;
        let bf16_fn = bf16_module.load_function("gemm_skinny_bf16")?;
        println!("GPU sm_{sm}");
        let mut draw = Draw(1);
        let mut defects = 0usize;
        for cell in FLOOR {
            if !score_cell(stream, &bf16_fn, &fp16, &mut draw, cell)? {
                defects += 1;
            }
        }
        let (m, out, k) = (16i32, 32i32, 256i32);
        let mut flip = Draw(99);
        let mut fw = Vec::new();
        for _ in 0..(out as usize) * (k as usize) {
            fw.push(f16::from_f32(flip.next()));
        }
        let mut fx = Vec::new();
        for _ in 0..(m as usize) * (k as usize) {
            fx.push(f16::from_f32(flip.next()));
        }
        let mut ew = stream.clone_htod(&fw)?;
        let ex = stream.clone_htod(&fx)?;
        let y_n = (m as usize) * (out as usize);
        let mut ey = stream.alloc_zeros::<f16>(y_n)?;
        {
            let (ewp, _ewg) = ew.device_ptr(stream);
            let (exp, _exg) = ex.device_ptr(stream);
            let (eyp, _eyg) = ey.device_ptr_mut(stream);
            launch_row(
                stream,
                &fp16,
                Row {
                    w: ewp,
                    x: exp,
                    y: eyp,
                    out,
                    k,
                    m,
                    tiny: 0,
                },
            )?;
        }
        let fy0 = stream.clone_dtoh(&ey)?;
        let before = fw[3].to_bits();
        fw[3] = f16::from_f32(fw[3].to_f32() + 1.0);
        ensure!(
            fw[3].to_bits() != before,
            "bit flip did not change the input"
        );
        stream.memcpy_htod(&fw, &mut ew)?;
        {
            let (ewp, _ewg) = ew.device_ptr(stream);
            let (exp, _exg) = ex.device_ptr(stream);
            let (eyp, _eyg) = ey.device_ptr_mut(stream);
            launch_row(
                stream,
                &fp16,
                Row {
                    w: ewp,
                    x: exp,
                    y: eyp,
                    out,
                    k,
                    m,
                    tiny: 0,
                },
            )?;
        }
        let fy1 = stream.clone_dtoh(&ey)?;
        let changed = fy0
            .iter()
            .zip(&fy1)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!("FLIP full16 changed={changed} of {y_n}");
        ensure!(changed > 0, "bit flip left the output unchanged");
        ensure!(defects == 0, "FP16_GEMM defects={defects}");
        println!("FP16_GEMM cells={} defects={defects}", FLOOR.len());
        Ok(())
    }

    struct Dot {
        rows: usize,
        output: usize,
        input: usize,
        scale: f32,
    }

    fn cycle(index: usize, step: usize) -> f32 {
        const VALUES: [f32; 4] = [0.5, 1.0, 2.0, -1.0];
        VALUES[(index * step) % 4]
    }

    fn fill_weight(output: usize, input: usize) -> Vec<f32> {
        let mut weight = Vec::with_capacity(output * input);
        for o in 0..output {
            for k in 0..input {
                weight.push(cycle(o + k, 3));
            }
        }
        weight
    }

    fn fill_x(rows: usize, input: usize) -> Vec<f32> {
        let mut x = Vec::with_capacity(rows * input);
        for r in 0..rows {
            for k in 0..input {
                x.push(cycle(r + k, 1));
            }
        }
        x
    }

    fn fill_bias(output: usize) -> Vec<f32> {
        (0..output)
            .map(|o| if o % 2 == 0 { 1.0 } else { -1.0 })
            .collect()
    }

    /// Bit patterns in the device's stored half type.
    fn stored(values: &[f32], half_dtype: sys::cudaDataType_t) -> Vec<half::bf16> {
        values
            .iter()
            .map(|&value| match half_dtype {
                sys::cudaDataType_t::CUDA_R_16F => {
                    half::bf16::from_bits(f16::from_f32(value).to_bits())
                }
                _ => half::bf16::from_f32(value),
            })
            .collect()
    }

    fn host_dot(weight: &[f32], x: &[f32], bias: Option<&[f32]>, dot: Dot) -> Vec<f32> {
        let mut y = vec![0f32; dot.rows * dot.output];
        for r in 0..dot.rows {
            let xrow = &x[r * dot.input..(r + 1) * dot.input];
            for o in 0..dot.output {
                let wrow = &weight[o * dot.input..(o + 1) * dot.input];
                let mut acc = 0f32;
                for (wv, xv) in wrow.iter().zip(xrow) {
                    acc += wv * xv;
                }
                acc *= dot.scale;
                if let Some(values) = bias {
                    acc += values[o];
                }
                y[r * dot.output + o] = acc;
            }
        }
        y
    }

    fn mat2<T: Copy>(
        ptr: u64,
        rows: usize,
        cols: usize,
    ) -> Result<crate::backend::cuda::contracts::Tensor<T, 2>> {
        unsafe {
            crate::backend::cuda::contracts::Tensor::new(
                ptr,
                [rows as u32, cols as u32],
                [cols as u64, 1],
                (rows * cols * std::mem::size_of::<T>()) as u64,
            )
        }
    }

    fn mat2_mut<T: Copy>(
        ptr: u64,
        rows: usize,
        cols: usize,
    ) -> Result<crate::backend::cuda::contracts::TensorMut<T, 2>> {
        unsafe {
            crate::backend::cuda::contracts::TensorMut::new(
                ptr,
                [rows as u32, cols as u32],
                [cols as u64, 1],
                (rows * cols * std::mem::size_of::<T>()) as u64,
            )
        }
    }

    fn vec1<T: Copy>(ptr: u64, n: usize) -> Result<crate::backend::cuda::contracts::Tensor<T, 1>> {
        unsafe {
            crate::backend::cuda::contracts::Tensor::new(
                ptr,
                [n as u32],
                [1],
                (n * std::mem::size_of::<T>()) as u64,
            )
        }
    }

    fn score_f32(
        label: &str,
        actual: &[f32],
        expected: &[f32],
        max_abs_limit: f32,
        rmse_limit: f32,
    ) -> Result<()> {
        ensure!(actual.len() == expected.len(), "{label} length");
        let mut max_abs = 0f32;
        let mut sse = 0f64;
        for (got, want) in actual.iter().zip(expected) {
            ensure!(got.is_finite() && want.is_finite(), "{label} non-finite");
            let delta = (got - want).abs();
            if delta > max_abs {
                max_abs = delta;
            }
            sse += f64::from(delta) * f64::from(delta);
        }
        let rmse = (sse / actual.len() as f64).sqrt();
        println!("f32_output_lt {label} max_abs={max_abs} rmse={rmse}");
        ensure!(max_abs <= max_abs_limit, "{label} max_abs {max_abs}");
        ensure!(rmse <= f64::from(rmse_limit), "{label} rmse {rmse}");
        Ok(())
    }

    struct WideMats {
        weight: Vec<half::bf16>,
        x: Vec<half::bf16>,
        weight_f32: Vec<f32>,
        x_f32: Vec<f32>,
    }

    struct WideCheck<'a> {
        blas: &'a Blas,
        stream: &'a Arc<CudaStream>,
        rows: usize,
        output: usize,
        max_abs: f32,
        rmse: f32,
    }

    impl WideCheck<'_> {
        fn operands(&self, input: usize) -> Result<WideMats> {
            let weight_f32 = fill_weight(self.output, input);
            let x_f32 = fill_x(self.rows, input);
            Ok(WideMats {
                weight: stored(&weight_f32, self.blas.half_dtype),
                x: stored(&x_f32, self.blas.half_dtype),
                weight_f32,
                x_f32,
            })
        }

        fn read_y(&self, y: &CudaSlice<f32>, label: &str, expected: &[f32]) -> Result<()> {
            self.stream.synchronize()?;
            let actual = self.stream.clone_dtoh(y)?;
            score_f32(label, &actual, expected, self.max_abs, self.rmse)
        }

        fn host(&self, input: usize) -> Result<()> {
            let label = format!("host_alpha input={input}");
            println!(
                "f32_output_lt {label} rows={} output={}",
                self.rows, self.output
            );
            let mats = self.operands(input)?;
            let expected = host_dot(
                &mats.weight_f32,
                &mats.x_f32,
                None,
                Dot {
                    rows: self.rows,
                    output: self.output,
                    input,
                    scale: 1.0,
                },
            );
            let w = self.stream.clone_htod(&mats.weight)?;
            let xv = self.stream.clone_htod(&mats.x)?;
            let mut y = self.stream.alloc_zeros::<f32>(self.rows * self.output)?;
            self.blas
                .prepare_wide_f32(self.rows, self.output, input, false)?;
            {
                let (wp, _wg) = w.device_ptr(self.stream);
                let (xp, _xg) = xv.device_ptr(self.stream);
                let (yp, _yg) = y.device_ptr_mut(self.stream);
                let wt = mat2::<half::bf16>(wp, self.output, input)?;
                let xt = mat2::<half::bf16>(xp, self.rows, input)?;
                let mut yt = mat2_mut::<f32>(yp, self.rows, self.output)?;
                self.blas.linear_wide_f32(wt, xt, &mut yt)?;
            }
            self.read_y(&y, &label, &expected)
        }

        fn device(&self, input: usize) -> Result<()> {
            let label = format!("device_alpha input={input}");
            println!(
                "f32_output_lt {label} rows={} output={}",
                self.rows, self.output
            );
            let mats = self.operands(input)?;
            let expected = host_dot(
                &mats.weight_f32,
                &mats.x_f32,
                None,
                Dot {
                    rows: self.rows,
                    output: self.output,
                    input,
                    scale: 0.5,
                },
            );
            let w = self.stream.clone_htod(&mats.weight)?;
            let xv = self.stream.clone_htod(&mats.x)?;
            let mut y = self.stream.alloc_zeros::<f32>(self.rows * self.output)?;
            let alpha = self.stream.clone_htod(&[0.5f32])?;
            let beta = self.stream.clone_htod(&[0f32])?;
            self.blas
                .prepare_wide_f32(self.rows, self.output, input, true)?;
            {
                let (wp, _wg) = w.device_ptr(self.stream);
                let (xp, _xg) = xv.device_ptr(self.stream);
                let (yp, _yg) = y.device_ptr_mut(self.stream);
                let (ap, _ag) = alpha.device_ptr(self.stream);
                let (bp, _bg) = beta.device_ptr(self.stream);
                let wt = mat2::<half::bf16>(wp, self.output, input)?;
                let xt = mat2::<half::bf16>(xp, self.rows, input)?;
                let mut yt = mat2_mut::<f32>(yp, self.rows, self.output)?;
                self.blas.linear_wide_f32_device(wt, xt, &mut yt, ap, bp)?;
            }
            self.read_y(&y, &label, &expected)
        }

        fn biased(
            &self,
            bias_dev: &CudaSlice<half::bf16>,
            bias_f32: &[f32],
            input: usize,
            step: u32,
        ) -> Result<()> {
            let label = format!("biased step={step} input={input}");
            println!(
                "f32_output_lt {label} rows={} output={}",
                self.rows, self.output
            );
            let mats = self.operands(input)?;
            let expected = host_dot(
                &mats.weight_f32,
                &mats.x_f32,
                Some(bias_f32),
                Dot {
                    rows: self.rows,
                    output: self.output,
                    input,
                    scale: 1.0,
                },
            );
            let w = self.stream.clone_htod(&mats.weight)?;
            let xv = self.stream.clone_htod(&mats.x)?;
            let mut y = self.stream.alloc_zeros::<f32>(self.rows * self.output)?;
            println!(
                "f32_output_lt step={step} prepare_biased_f32 rows={} output={} input={input}",
                self.rows, self.output
            );
            {
                let (bp, _bg) = bias_dev.device_ptr(self.stream);
                let bias = vec1::<half::bf16>(bp, self.output)?;
                self.blas.prepare_biased_f32(
                    u32::try_from(self.rows)?,
                    u32::try_from(self.output)?,
                    u32::try_from(input)?,
                    bias,
                )?;
                let (wp, _wg) = w.device_ptr(self.stream);
                let (xp, _xg) = xv.device_ptr(self.stream);
                let (yp, _yg) = y.device_ptr_mut(self.stream);
                let (bp, _bg) = bias_dev.device_ptr(self.stream);
                let wt = mat2::<half::bf16>(wp, self.output, input)?;
                let xt = mat2::<half::bf16>(xp, self.rows, input)?;
                let bias = vec1::<half::bf16>(bp, self.output)?;
                let mut yt = mat2_mut::<f32>(yp, self.rows, self.output)?;
                self.blas.linear_biased_f32(wt, bias, xt, &mut yt)?;
            }
            self.read_y(&y, &label, &expected)
        }
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn stored_bias_rounding_gpu() -> Result<()> {
        use super::super::linear::LinearBiasMode::{AfterOutputRound, BeforeOutputRound};
        let device = Device::new(0)?;
        let ops = Ops::new(&device.ctx)?;
        device.finish_upload()?;
        let s = &device.stream;
        let native = cuda_lt_dtype(device.info.arch.published_bf16_lt());
        let mut dtypes = vec![native, sys::cudaDataType_t::CUDA_R_16F];
        dtypes.dedup();
        for dtype in dtypes {
            for reference in [false, true] {
                let mut blas = Blas::new(
                    &device,
                    &ops,
                    &std::env::temp_dir(),
                    Rc::new(super::super::closure::Closure::new(
                        true,
                        "bias rounding".into(),
                    )),
                )?;
                blas.half_dtype = dtype;
                for (rows, width, input) in [(5, 72, 8), (1, 1024, 588)] {
                    let mut w = vec![0.0; width * input];
                    let mut x = vec![0.0; rows * input];
                    let mut b = vec![1.0; width];
                    for (col, row) in w.chunks_exact_mut(input).enumerate() {
                        row[0] = 1.0;
                        if col % 2 == 1 {
                            row[1] = 1.0;
                            b[col] = -1.0;
                        }
                    }
                    for row in x.chunks_exact_mut(input) {
                        row[0] = 1.0;
                        row[1] = 1.0 / 2048.0;
                    }
                    let weights = s.clone_htod(&stored(&w, dtype))?;
                    let pixels = s.clone_htod(&stored(&x, dtype))?;
                    let bias = s.clone_htod(&stored(&b, dtype))?;
                    let guard = bf16::from_bits(0x42f6);
                    let output = s.clone_htod(&vec![guard; rows * width + 16])?;
                    let w = mat2(weights.device_ptr(s).0, width, input)?;
                    let x = mat2(pixels.device_ptr(s).0, rows, input)?;
                    let b = vec1(bias.device_ptr(s).0, width)?;
                    let mut y = mat2_mut(output.device_ptr(s).0, rows, width)?;
                    for mode in [AfterOutputRound, BeforeOutputRound] {
                        if reference {
                            blas.prepare_biased_reference(
                                rows as u32,
                                width as u32,
                                input as u32,
                                b,
                                mode,
                            )?;
                        } else {
                            blas.prepare_biased(rows as u32, width as u32, input as u32, b, mode)?;
                        }
                        let odd = if mode == AfterOutputRound {
                            0.0
                        } else {
                            1.0 / 2048.0
                        };
                        let expected = stored(&[2.0, odd], dtype);
                        for graph in [false, true] {
                            if graph {
                                super::super::moe::testing::capture(s, || {
                                    blas.linear_biased(w, b, x, &mut y, mode)
                                })?
                                .launch()?;
                            } else {
                                blas.linear_biased(w, b, x, &mut y, mode)?;
                            }
                            let got = s.clone_dtoh(&output)?;
                            ensure!(
                                got[..rows * width]
                                    .iter()
                                    .enumerate()
                                    .all(|(i, v)| v.to_bits() == expected[i % 2].to_bits())
                                    && got[rows * width..]
                                        .iter()
                                        .all(|v| v.to_bits() == guard.to_bits()),
                                "bias rounding {dtype:?} reference={reference} {mode:?} graph={graph} shape={rows}x{width}x{input}"
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA sm75 device and isolated failure controls"]
    fn stored_bias_range_sm75_gpu() -> Result<()> {
        use std::io::Write;
        let ctx = cudarc::driver::CudaContext::new(0)?;
        ensure!(
            cubin::capability(&ctx)? == 75,
            "sm75 required for checked FP16 bias stores"
        );
        let pairs = [
            (65504.0, 1.0),
            (32768.0, 32768.0),
            (f32::INFINITY, -1.0),
            (1.0, f32::NAN),
        ];
        let Ok(case) = std::env::var("FF_TEST_BIAS_RANGE_CASE") else {
            for index in 0..pairs.len() * 2 {
                let output = std::process::Command::new(std::env::current_exe()?)
                    .args([
                        "backend::cuda::blas::tests::stored_bias_range_sm75_gpu",
                        "--exact",
                        "--include-ignored",
                        "--nocapture",
                        "--test-threads=1",
                    ])
                    .env("FF_TEST_BIAS_RANGE_CASE", index.to_string())
                    .output()?;
                ensure!(
                    output.status.success()
                        && String::from_utf8_lossy(&output.stdout)
                            .contains(&format!("BIAS_RANGE_REJECTED {index}")),
                    "bias range case {index}: {:?} {}",
                    output.status,
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            return Ok(());
        };
        let index: usize = case.parse()?;
        let &(product, bias) = pairs.get(index / 2).context("invalid bias control")?;
        let s = ctx.new_stream()?;
        let y = s.clone_htod(&[f16::from_f32(product)])?;
        let b = s.clone_htod(&[f16::from_f32(bias)])?;
        let add = cubin::module(&ctx, "q38_common")?.load_function("q38_bias_add_f16")?;
        let launch = || -> Result<()> {
            unsafe {
                s.launch_builder(&add)
                    .arg(&y)
                    .arg(&b)
                    .arg(&1u64)
                    .arg(&1u32)
                    .launch(super::super::ops::flat(1))?;
            }
            Ok(())
        };
        let _graph = if index % 2 == 1 {
            let graph = super::super::moe::testing::capture(&s, launch)?;
            graph.launch()?;
            Some(graph)
        } else {
            launch()?;
            None
        };
        let err = s.synchronize().expect_err("invalid FP16 sum succeeded");
        ensure!(
            err.0 == cudarc::driver::sys::CUresult::CUDA_ERROR_ASSERT,
            "unexpected CUDA error {err:?}"
        );
        println!("BIAS_RANGE_REJECTED {index}");
        std::io::stdout().flush()?;
        std::process::exit(0);
    }

    /// 263 by 5376. max abs 0.5, rmse 0.1.
    #[test]
    #[ignore = "exclusive CUDA window and an empty FLYINGFISH_RUNTIME_DIR"]
    fn f32_output_lt_matches_the_host_dot() -> Result<()> {
        const MAX_ABS: f32 = 0.5;
        const RMSE: f32 = 0.1;
        const ROWS: usize = 263;
        const OUTPUT: usize = 5376;
        for value in [0.5f32, 1.0, 2.0, -1.0] {
            ensure!(
                half::bf16::from_f32(value).to_f32() == value,
                "{value} bf16"
            );
            ensure!(f16::from_f32(value).to_f32() == value, "{value} fp16");
        }
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let runtime = PathBuf::from(
            std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
        );
        ensure!(
            std::fs::read_dir(&runtime)?.next().is_none(),
            "runtime must be empty"
        );
        let device = Device::new(0)?;
        let ops = Ops::new(&device.ctx)?;
        device.finish_upload()?;
        let stream = &device.stream;
        let blas = Blas::new(
            &device,
            &ops,
            &runtime,
            Rc::new(super::super::closure::Closure::new(
                true,
                "F32 output Lt".into(),
            )),
        )?;
        println!("f32_output_lt half={:?}", blas.half_dtype);
        let check = WideCheck {
            blas: &blas,
            stream,
            rows: ROWS,
            output: OUTPUT,
            max_abs: MAX_ABS,
            rmse: RMSE,
        };
        check.host(7168)?;
        check.device(14336)?;
        let bias_f32 = fill_bias(OUTPUT);
        let bias_dev = stream.clone_htod(&stored(&bias_f32, blas.half_dtype))?;
        check.biased(&bias_dev, &bias_f32, 7168, 3)?;
        check.biased(&bias_dev, &bias_f32, 5120, 4)?;
        Ok(())
    }

    #[test]
    fn initial_lt_workspace_scales_for_hopper_and_blackwell() {
        use crate::backend::setup::DeviceArchitecture as Arch;
        for sm in [75, 80, 86, 89] {
            assert_eq!(Blas::initial_lt_workspace_bytes(&Arch::Cuda(sm)), 4 << 20);
        }
        for sm in [90, 120] {
            assert_eq!(Blas::initial_lt_workspace_bytes(&Arch::Cuda(sm)), 32 << 20);
        }
        assert_eq!(
            Blas::initial_lt_workspace_bytes(&Arch::Hip("gfx1100".into())),
            4 << 20
        );
    }
}
