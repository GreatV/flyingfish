mod dense;
mod fixed;
pub(crate) mod fp32;
mod output;

#[cfg(test)]
pub(crate) use dense::REJECT_ANCHOR;
pub(crate) use output::*;

use crate::backend::gpu::Device;
use crate::backend::gpu::contracts;
use crate::backend::gpu::copy;
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::common as ops;
use crate::backend::gpu::ops::common::Ops;
use crate::backend::gpu::ops::linear;
use crate::backend::gpu::ops::linear::Fp8Ops;
use crate::backend::gpu::ops::linear::calibrate as linear_calibrate;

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
    #[cfg(test)]
    LT_HEURISTIC_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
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
use crate::backend::gpu::ops::moe::route::ROUTE_LOGITS_WORKSPACE_BYTES;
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

/// Storage order of the weight read as A: `[output, input]` row-major behind `TRANSA=T`, or the stored
/// order `[input, output]` behind `TRANSA=N` (`y = x @ weight`).
#[derive(Clone, Copy)]
enum WeightOrder {
    Transposed,
    Stored,
}

/// Calls of `cublasLtMatmulAlgoGetHeuristic` in this process.
#[cfg(test)]
static LT_HEURISTIC_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Plans built over a split K, and those of them that reduce in the compute type.
#[cfg(test)]
static LT_SPLIT_K_PLANS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(test)]
static LT_COMPUTE_TYPE_REDUCTIONS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// A plan over a strided batch: the count and, a batch, the offset of each operand in values;
/// the offset of the bias when its vectors differ a batch.
#[derive(Clone, Copy)]
struct PlanBatch {
    count: i32,
    offsets: [i64; 3],
    bias: Option<i64>,
}

/// What stands beside the shape and the operand types of a plan: the device pointer of a bias vector,
/// a strided batch, and the storage order of the weight read as A.
#[derive(Clone, Copy)]
struct PlanForm {
    bias: Option<u64>,
    batch: Option<PlanBatch>,
    weight: WeightOrder,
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
    /// CTAs of the one-row plan; `None` when the algorithm's tile is undefined or unmapped.
    pub(crate) ctas_one_row: Option<usize>,
    pub(crate) ctas_verify_rows: Option<usize>,
    pub(crate) reduction_launches: usize,
    /// The larger workspace of the one-row and verify-row plans.
    pub(crate) workspace: usize,
    algo: sys::cublasLtMatmulAlgo_t,
}

const ROW_FAMILY_CACHE: &str = "row-family-v1";

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct RowFamilyDescriptor {
    key: crate::backend::setup::CacheKey,
    sm: u32,
    half_dtype: u32,
    shape: LinearShape,
    biased: bool,
    workspace: usize,
    lower_wave: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct RowFamilyRecord {
    descriptor: RowFamilyDescriptor,
    algorithm: LtAlgorithm,
    workspace: usize,
    picked_alt: bool,
}

impl RowFamilyRecord {
    fn validate(&self, desc: &RowFamilyDescriptor) -> Result<()> {
        ensure!(
            &self.descriptor == desc,
            "row-family cache descriptor differs"
        );
        ensure!(
            self.workspace <= desc.workspace,
            "row-family cache workspace {} exceeds {}",
            self.workspace,
            desc.workspace
        );
        ensure!(
            !self.picked_alt || desc.lower_wave,
            "row-family cache picked_alt requires lower_wave"
        );
        Ok(())
    }
}

struct RowFamilyProbeOutcome {
    chosen_index: usize,
    rejected: usize,
    candidates: usize,
    first_rejected: Option<(usize, LtAlgorithm, &'static str)>,
}

/// The probe context of one row-family qualification: the epilogue bias, the workspace limits, the workspace the
/// probe runs in, and the probe buffers.
struct RowFamilyProbe<'a> {
    bias: Option<u64>,
    probe_bias: Option<u64>,
    limit_ws: usize,
    probe_ws: usize,
    workspace: &'a CudaSlice<u8>,
    buffers: &'a mut Option<super::RowInvarianceProbe<bf16>>,
}

/// Workspace bytes the covering row-family probe may use for its 577- and 317-row plans; a split-K candidate needs
/// split_k * 577 * output * 4 bytes there.
const ROW_FAMILY_PROBE_WORKSPACE_BYTES: usize = 64 << 20;

/// `cublasLtMatmulTile_t` extents `MxN` of the pinned headers indexed by tile id; `0x0` is the undefined tile.
const TILE_EXTENTS: &str = "0x0;8x8;8x16;16x8;8x32;16x16;32x8;8x64;16x32;32x16;64x8;32x32;32x64;64x32;32x128;64x64;128x32;64x128;128x64;64x256;128x128;256x64;64x512;128x256;256x128;512x64;64x96;96x64;96x128;128x160;160x128;192x128;128x192;128x96;32x256;256x32;8x128;8x192;8x256;8x320;8x384;8x448;8x512;8x576;8x640;8x704;8x768;16x64;16x128;16x192;16x256;16x320;16x384;16x448;16x512;16x576;16x640;16x704;16x768;24x64;24x128;24x192;24x256;24x320;24x384;24x448;24x512;24x576;24x640;24x704;24x768;32x192;32x320;32x384;32x448;32x512;32x576;32x640;32x704;32x768;40x64;40x128;40x192;40x256;40x320;40x384;40x448;40x512;40x576;40x640;40x704;40x768;48x64;48x128;48x192;48x256;48x320;48x384;48x448;48x512;48x576;48x640;48x704;48x768;56x64;56x128;56x192;56x256;56x320;56x384;56x448;56x512;56x576;56x640;56x704;56x768;64x192;64x320;64x384;64x448;64x576;64x640;64x704;64x768;72x64;72x128;72x192;72x256;72x320;72x384;72x448;72x512;72x576;72x640;80x64;80x128;80x192;80x256;80x320;80x384;80x448;80x512;80x576;88x64;88x128;88x192;88x256;88x320;88x384;88x448;88x512;96x192;96x256;96x320;96x384;96x448;96x512;104x64;104x128;104x192;104x256;104x320;104x384;104x448;112x64;112x128;112x192;112x256;112x320;112x384;120x64;120x128;120x192;120x256;120x320;120x384;128x320;128x384;136x64;136x128;136x192;136x256;136x320;144x64;144x128;144x192;144x256;144x320;152x64;152x128;152x192;152x256;152x320;160x64;160x192;160x256;168x64;168x128;168x192;168x256;176x64;176x128;176x192;176x256;184x64;184x128;184x192;184x256;192x64;192x192;192x256;200x64;200x128;200x192;208x64;208x128;208x192;216x64;216x128;216x192;224x64;224x128;224x192;232x64;232x128;232x192;240x64;240x128;240x192;248x64;248x128;248x192;256x192;264x64;264x128;272x64;272x128;280x64;280x128;288x64;288x128;296x64;296x128;304x64;304x128;312x64;312x128;320x64;320x128;328x64;328x128;336x64;336x128;344x64;344x128;352x64;352x128;360x64;360x128;368x64;368x128;376x64;376x128;384x64;384x128;392x64;400x64;408x64;416x64;424x64;432x64;440x64;448x64;456x64;464x64;472x64;480x64;488x64;496x64;504x64;520x64;528x64;536x64;544x64;552x64;560x64;568x64;576x64;584x64;592x64;600x64;608x64;616x64;624x64;632x64;640x64;648x64;656x64;664x64;672x64;680x64;688x64;696x64;704x64;712x64;720x64;728x64;736x64;744x64;752x64;760x64;768x64;64x16;64x24;64x40;64x48;64x56;64x72;64x80;64x88;64x104;64x112;64x120;64x136;64x144;64x152;64x160;64x168;64x176;64x184;64x200;64x208;64x216;64x224;64x232;64x240;64x248;64x264;64x272;64x280;64x288;64x296;64x304;64x312;64x328;64x336;64x344;64x352;64x360;64x368;64x376;64x392;64x400;64x408;64x416;64x424;64x432;64x440;64x456;64x464;64x472;64x480;64x488;64x496;64x504;64x520;64x528;64x536;64x544;64x552;64x560;64x568;64x584;64x592;64x600;64x608;64x616;64x624;64x632;64x648;64x656;64x664;64x672;64x680;64x688;64x696;64x712;64x720;64x728;64x736;64x744;64x752;64x760;128x8;128x16;128x24;128x40;128x48;128x56;128x72;128x80;128x88;128x104;128x112;128x120;128x136;128x144;128x152;128x168;128x176;128x184;128x200;128x208;128x216;128x224;128x232;128x240;128x248;128x264;128x272;128x280;128x288;128x296;128x304;128x312;128x328;128x336;128x344;128x352;128x360;128x368;128x376;128x392;128x400;128x408;128x416;128x424;128x432;128x440;128x448;128x456;128x464;128x472;128x480;128x488;128x496;128x504;128x512;192x8;192x16;192x24;192x32;192x40;192x48;192x56;192x72;192x80;192x88;192x96;192x104;192x112;192x120;192x136;192x144;192x152;192x160;192x168;192x176;192x184;192x200;192x208;192x216;192x224;192x232;192x240;192x248;192x264;192x272;192x280;192x288;192x296;192x304;192x312;192x320;192x328;192x336;256x8;256x16;256x24;256x40;256x48;256x56;256x72;256x80;256x88;256x96;256x104;256x112;256x120;256x136;256x144;256x152;256x160;256x168;256x176;256x184;256x200;256x208;256x216;256x224;256x232;256x240;256x248;256x256;320x8;320x16;320x24;320x32;320x40;320x48;320x56;320x72;320x80;320x88;320x96;320x104;320x112;320x120;320x136;320x144;320x152;320x160;320x168;320x176;320x184;320x192;320x200;384x8;384x16;384x24;384x32;384x40;384x48;384x56;384x72;384x80;384x88;384x96;384x104;384x112;384x120;384x136;384x144;384x152;384x160;384x168;448x8;448x16;448x24;448x32;448x40;448x48;448x56;448x72;448x80;448x88;448x96;448x104;448x112;448x120;448x128;448x136;448x144;512x8;512x16;512x24;512x32;512x40;512x48;512x56;512x72;512x80;512x88;512x96;512x104;512x112;512x120;512x128;576x8;576x16;576x24;576x32;576x40;576x48;576x56;576x72;576x80;576x88;576x96;576x104;576x112;640x8;640x16;640x24;640x32;640x40;640x48;640x56;640x72;640x80;640x88;640x96;704x8;704x16;704x24;704x32;704x40;704x48;704x56;704x72;704x80;704x88;768x8;768x16;768x24;768x32;768x40;768x48;768x56;768x72;768x80;256x512;256x1024;512x512;512x1024;4x1;8x1;16x1;24x1;32x1;40x1;48x1;64x1;128x1;192x1;256x1";

/// The M and N extents of a `cublasLtMatmulTile_t` id; `None` for the undefined tile and for an id the headers
/// do not define.
fn tile_extent(tile: i32) -> Option<(usize, usize)> {
    static TILES: std::sync::OnceLock<Vec<(usize, usize)>> = std::sync::OnceLock::new();
    let tiles = TILES.get_or_init(|| {
        TILE_EXTENTS
            .split(';')
            .filter_map(|token| token.split_once('x'))
            .map(|(m, n)| (m.parse().unwrap_or(0), n.parse().unwrap_or(0)))
            .collect()
    });
    usize::try_from(tile)
        .ok()
        .and_then(|index| tiles.get(index).copied())
        .filter(|&(m, _)| m != 0)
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

    /// BF16-in BF16-out plan over a weight read in its stored order `[input, output]`, the heuristic
    /// first result.
    fn build_stored(
        handle: sys::cublasLtHandle_t,
        (rows, output, input): (usize, usize, usize),
        workspace: usize,
        half: sys::cudaDataType_t,
    ) -> Result<Self> {
        Self::build_with(
            handle,
            (rows, output, input, input),
            workspace,
            PlanForm {
                bias: None,
                batch: None,
                weight: WeightOrder::Stored,
            },
            PlanOperands {
                ab: half,
                c: half,
                device_alpha: false,
            },
            PlanAlgo::Heuristic(0),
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
        Self::build_with(
            handle,
            geometry,
            workspace,
            PlanForm {
                bias,
                batch: None,
                weight: WeightOrder::Transposed,
            },
            operands,
            select,
        )
    }

    fn build_with(
        handle: sys::cublasLtHandle_t,
        geometry: (usize, usize, usize, usize),
        workspace: usize,
        form: PlanForm,
        operands: PlanOperands,
        select: PlanAlgo,
    ) -> Result<Self> {
        let PlanForm {
            bias,
            batch,
            weight,
        } = form;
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
        let transa = match weight {
            WeightOrder::Transposed => bs::cublasOperation_t::CUBLAS_OP_T,
            WeightOrder::Stored => bs::cublasOperation_t::CUBLAS_OP_N,
        } as i32;
        unsafe {
            lt::set_matmul_desc_attribute(
                p.desc,
                sys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
                (&transa as *const i32).cast(),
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
        p.a = match weight {
            WeightOrder::Transposed => {
                lt::create_matrix_layout(dtype, input as u64, output as u64, input as i64)?
            }
            WeightOrder::Stored => {
                lt::create_matrix_layout(dtype, output as u64, input as u64, output as i64)?
            }
        };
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
        let biased_half = bias.is_some()
            && (operands.ab != sys::cudaDataType_t::CUDA_R_32F
                || operands.c != sys::cudaDataType_t::CUDA_R_32F);
        p.pref = lt::create_matmul_pref()?;
        unsafe {
            // Split-K rounds stored-half products before the bias epilogue.
            let reduction_mask = if biased_half || workspace == 0 {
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
        if biased_half {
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
        #[cfg(test)]
        if split_k > 1 {
            LT_SPLIT_K_PLANS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if reduction
                == sys::cublasLtReductionScheme_t::CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE as i32
            {
                LT_COMPUTE_TYPE_REDUCTIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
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
        let sm = crate::backend::gpu::cubin::capability(stream.context())?;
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
        weight: &crate::backend::gpu::contracts::Tensor<bf16, 2>,
        x: &crate::backend::gpu::contracts::Tensor<bf16, 2>,
        y: &crate::backend::gpu::contracts::Tensor<f32, 2>,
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

type BiasedPlans = RefCell<
    BTreeMap<
        (
            LinearShape,
            u64,
            crate::backend::gpu::ops::linear::LinearBiasMode,
        ),
        Plan,
    >,
>;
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

type InvariantFamilyKey = (
    usize,
    usize,
    usize,
    Option<crate::backend::gpu::ops::linear::LinearBiasMode>,
);

/// Prepared projections for one geometry. The handle, stream and physical workspace stay in Blas.
#[derive(Default)]
pub(crate) struct ProjectionPlans {
    plans: LinearPlans,
    #[cfg(test)]
    dense_parents: RefCell<BTreeMap<(LinearShape, bool), Plan>>,
    row_families: RefCell<BTreeMap<(usize, usize), (sys::cublasLtMatmulAlgo_t, usize)>>,
    biased_plans: BiasedPlans,
    wide_plans: RefCell<BTreeMap<(LinearShape, u8), Plan>>,
    wide_families: RefCell<BTreeMap<(usize, usize), sys::cublasLtMatmulAlgo_t>>,
    biased_f32_out: RefCell<BTreeMap<(LinearShape, u64), Plan>>,
    limit: std::cell::Cell<usize>,
}

impl Blas {
    pub(crate) fn exchange_projections(&self, plans: &ProjectionPlans) {
        self.plans.swap(&plans.plans);
        #[cfg(test)]
        self.dense_parents.swap(&plans.dense_parents);
        self.row_families.swap(&plans.row_families);
        self.biased_plans.swap(&plans.biased_plans);
        self.wide_plans.swap(&plans.wide_plans);
        self.wide_families.swap(&plans.wide_families);
        self.biased_f32_out.swap(&plans.biased_f32_out);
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
    choices: RefCell<BTreeMap<LinearShape, (LinearChoice, u32)>>,
    coverage: Option<(usize, std::collections::BTreeSet<(usize, usize)>)>,
    calibration: linear_calibrate::Environment,
    fp8: Option<Fp8Ops>,
    nvfp4: Option<crate::backend::gpu::ops::linear::NvFp4Ops>,
    skinny: CudaFunction,
    skinny_fault: Option<Arc<crate::backend::gpu::ops::linear::skinny_fault::StoreFault>>,
    skinny_device: (usize, usize),
    uncovered_families: RefCell<std::collections::BTreeSet<(usize, usize)>>,
    memory_bytes_per_second: f64,
    skinny_plans: RefCell<BTreeMap<(usize, usize), SkinnyLaunch>>,
    invariant_rows: usize,
    plans: LinearPlans,
    #[cfg(test)]
    dense_parents: RefCell<BTreeMap<(LinearShape, bool), Plan>>,
    pitched_b: RefCell<BTreeMap<(usize, usize, usize, usize), Plan>>,
    stored_weights: RefCell<BTreeMap<(usize, usize, usize), Plan>>,
    row_families: RefCell<BTreeMap<(usize, usize), (sys::cublasLtMatmulAlgo_t, usize)>>,
    invariant_families: RefCell<BTreeMap<InvariantFamilyKey, sys::cublasLtMatmulAlgo_t>>,
    biased_plans: BiasedPlans,
    batched_biased: RefCell<BTreeMap<(BatchedLinear, u64), Plan>>,
    wide_plans: RefCell<BTreeMap<(LinearShape, u8), Plan>>,
    wide_families: RefCell<BTreeMap<(usize, usize), sys::cublasLtMatmulAlgo_t>>,
    biased_f32_out: RefCell<BTreeMap<(LinearShape, u64), Plan>>,
    // F32 bias storage. Dropped after the Lt descriptors, which keep this pointer.
    biased_f32_bias: RefCell<BTreeMap<u64, CudaSlice<f32>>>,
    f16_reference: bool,
    f16_plans: RefCell<BTreeMap<LinearShape, Plan>>,
    bias_add: Option<CudaFunction>,
    bias_fault: Option<Arc<crate::backend::gpu::ops::linear::skinny_fault::StoreFault>>,
    bias_fill_f16: Option<CudaFunction>,
    lt_fp16_check: Option<(
        CudaFunction,
        Arc<crate::backend::gpu::ops::linear::skinny_fault::StoreFault>,
    )>,
    #[cfg(test)]
    lt_fp16_check_launches: std::cell::Cell<usize>,
    handle: sys::cublasLtHandle_t,
    half_dtype: sys::cudaDataType_t,
    decode: CudaBlas,
    workspace: RefCell<CudaSlice<u8>>,
    stream: Arc<CudaStream>,
    closure: Rc<crate::backend::gpu::calibrate::closure::Closure>,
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
                    self.workspace_bytes(),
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
    pub(in crate::backend::gpu) fn calibration_identity_gate(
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
                Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
                    true,
                    "Lt identity gate".into(),
                )),
            )?;
            let w = stream.clone_htod(&crate::backend::gpu::random(output * input, 13))?;
            let x = stream.clone_htod(&crate::backend::gpu::random(8 * input, 17))?;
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
                    let captured = crate::backend::gpu::ops::linear::skinny_fault::end_capture(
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
        closure: Rc<crate::backend::gpu::calibrate::closure::Closure>,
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
                crate::backend::gpu::ops::linear::skinny_fault::StoreFault::new(
                    skinny_module,
                    &stream,
                )
            })
            .transpose()?;
        let lt_fp16_check = if device.info.arch.fp16_stored_half() {
            let common = cubin::module(&device.ctx, "q38_common")?;
            let check = common.load_function("q38_check_f16_finite")?;
            let fault = crate::backend::gpu::ops::linear::skinny_fault::StoreFault::for_operation(
                common,
                &stream,
                "cuBLASLt FP16",
            )?;
            Some((check, fault))
        } else {
            None
        };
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
            uncovered_families: RefCell::new(std::collections::BTreeSet::new()),
            memory_bytes_per_second: device.info.memory_bytes_per_second,
            skinny_plans: RefCell::new(BTreeMap::new()),
            invariant_rows: 0,
            plans: RefCell::new(BTreeMap::new()),
            #[cfg(test)]
            dense_parents: RefCell::default(),
            pitched_b: RefCell::new(BTreeMap::new()),
            stored_weights: RefCell::new(BTreeMap::new()),
            row_families: RefCell::new(BTreeMap::new()),
            invariant_families: RefCell::new(BTreeMap::new()),
            biased_plans: RefCell::new(BTreeMap::new()),
            batched_biased: RefCell::new(BTreeMap::new()),
            wide_plans: RefCell::new(BTreeMap::new()),
            wide_families: RefCell::new(BTreeMap::new()),
            biased_f32_out: RefCell::new(BTreeMap::new()),
            biased_f32_bias: RefCell::new(BTreeMap::new()),
            f16_reference: false,
            f16_plans: RefCell::new(BTreeMap::new()),
            bias_add: None,
            bias_fault: None,
            bias_fill_f16: None,
            lt_fp16_check,
            #[cfg(test)]
            lt_fp16_check_launches: std::cell::Cell::new(0),
            handle,
            half_dtype,
            decode,
            workspace_limit: std::cell::Cell::new(workspace.len()),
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
                self.workspace_bytes(),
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

    pub(in crate::backend::gpu) fn calibrate_shape(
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
        let (launch, tiny) = self.skinny_launch_for(shape)?;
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
    #[cfg(test)]
    pub(crate) fn fp16_check_launches(&self) -> usize {
        self.lt_fp16_check_launches.get()
    }
    #[cfg(test)]
    pub(crate) fn reset_fp16_check_launches(&self) {
        self.lt_fp16_check_launches.set(0);
    }
    pub(super) fn check_lt_fp16_output(&self, y: &contracts::Tensor<bf16, 2>) -> Result<()> {
        self.check_fp16_ptr(y.ptr, u64::from(y.shape[0]), y.shape[1], y.stride[0])
    }
    pub(super) fn check_fp16_ptr(
        &self,
        ptr: u64,
        rows: u64,
        width: u32,
        stride0: u64,
    ) -> Result<()> {
        if self.half_dtype != sys::cudaDataType_t::CUDA_R_16F {
            return Ok(());
        }
        let Some((kernel, fault)) = &self.lt_fp16_check else {
            return Ok(());
        };
        let count = rows
            .checked_mul(u64::from(width))
            .context("FP16 output check element count overflow")?;
        let contiguous =
            stride0 == u64::from(width) && width.is_multiple_of(8) && ptr.is_multiple_of(16);
        let work = if contiguous { count / 8 } else { count };
        let blocks = work.div_ceil(256).clamp(1, 65535) as u32;
        #[cfg(test)]
        self.lt_fp16_check_launches
            .set(self.lt_fp16_check_launches.get() + 1);
        fault.run(&self.stream, || unsafe {
            self.stream
                .launch_builder(kernel)
                .arg(&ptr)
                .arg(&rows)
                .arg(&width)
                .arg(&stride0)
                .launch(LaunchConfig {
                    grid_dim: (blocks, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            Ok(())
        })
    }
    fn skinny_launch_for(
        &self,
        shape: LinearShape,
    ) -> Result<(crate::backend::gpu::LaunchConfig, bool)> {
        let plans = self.skinny_plans.borrow();
        let plan = plans
            .get(&(shape.output, shape.input))
            .context("skinny launch missing; bind before run/capture")?;
        let mut launch = plan.buckets[usize::from(shape.rows > 8)];
        if plan.tiny {
            launch.grid_dim.1 = shape.rows as u32;
        }
        Ok((launch, plan.tiny))
    }
    /// The launch grid the skinny kernel uses for `shape`; its product is the CTA count.
    pub(crate) fn skinny_grid(&self, shape: LinearShape) -> Result<(u32, u32, u32)> {
        Ok(self.skinny_launch_for(shape)?.0.grid_dim)
    }
    pub(in crate::backend::gpu) fn prepare_skinny(&self, shape: LinearShape) -> Result<()> {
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
    pub(in crate::backend::gpu) fn skinny_launch(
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
                crate::backend::gpu::ops::linear::skinny_stage_bytes(shape.rows)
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
                self.check_fp16_ptr(c, u64::from(rows as u32), output as u32, output as u64)?;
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
                    self.workspace_bytes(),
                    self.stream.cu_stream() as _,
                )?;
            }
            self.check_fp16_ptr(c, u64::from(rows as u32), output as u32, output as u64)?;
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
        self.stored_weights.borrow_mut().clear();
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
    pub(crate) fn enable_nvfp4(&mut self, device: &crate::backend::gpu::Device) -> Result<()> {
        ensure!(self.nvfp4.is_none(), "NVFP4 operators already bound");
        let nvfp4 = crate::backend::gpu::ops::linear::NvFp4Ops::new(device)?;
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
    #[cfg(test)]
    pub(crate) fn projection_receipt(&self, shape: LinearShape) -> Result<serde_json::Value> {
        let receipt = self.bound_plan_receipt()?;
        let plans = self.biased_plans.borrow();
        let (_, biased) = plans
            .iter()
            .find(|((s, _, _), _)| *s == shape)
            .context("missing biased projection")?;
        Ok(
            serde_json::json!({"fixed": receipt["lt"], "bias":biased.identity()?, "raw":biased.algo.as_ref().context("missing bias algorithm")?.data, "required":biased.workspace, "limit":self.workspace_bytes()}),
        )
    }

    pub(crate) fn fp8_ops(&self) -> Result<&Fp8Ops> {
        self.fp8.as_ref().context("FP8 operators not bound")
    }
    pub(crate) fn nvfp4_ops(&self) -> Result<&crate::backend::gpu::ops::linear::NvFp4Ops> {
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
                self.workspace_bytes(),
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

    /// Binds a plan whose weight is read in its stored order `[input, output]`:
    /// `y[rows, output] = x[rows, input] @ weight`.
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
        let key = (rows as usize, output as usize, input as usize);
        if !self.stored_weights.borrow().contains_key(&key) {
            self.closure.bind_fixed()?;
            let plan =
                Plan::build_stored(self.handle, key, self.workspace_bytes(), self.half_dtype)?;
            self.stored_weights.borrow_mut().insert(key, plan);
        }
        Ok(())
    }

    /// Calls of `cublasLtMatmulAlgoGetHeuristic` in this process.
    #[cfg(test)]
    pub(crate) fn lt_heuristic_calls(&self) -> usize {
        LT_HEURISTIC_CALLS.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Plans built over a split K, and those of them that reduce in the compute type.
    #[cfg(test)]
    pub(crate) fn lt_split_k_plans(&self) -> (usize, usize) {
        (
            LT_SPLIT_K_PLANS.load(std::sync::atomic::Ordering::Relaxed),
            LT_COMPUTE_TYPE_REDUCTIONS.load(std::sync::atomic::Ordering::Relaxed),
        )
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

    pub(crate) fn pad_ffn_input(&self, _output: usize, _input: usize) -> bool {
        false
    }

    pub(crate) fn bind_biased_invariant_family(
        &self,
        _canonical_rows: usize,
        _output: usize,
        _input: usize,
        _mode: crate::backend::gpu::ops::linear::LinearBiasMode,
    ) -> Result<()> {
        Ok(())
    }

    pub(crate) fn pad_biased_input(
        &self,
        _canonical_rows: usize,
        _output: usize,
        _input: usize,
    ) -> bool {
        false
    }

    /// `None` when `algo` builds for rows 1 and `shape.rows` within the probe's workspace limit, builds for both
    /// probe row counts within its probe limit, and matches the row-invariance probe; otherwise the reason it was
    /// rejected.
    fn row_family_rejection(
        &self,
        shape: LinearShape,
        algo: sys::cublasLtMatmulAlgo_t,
        probe: &mut RowFamilyProbe<'_>,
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
        if (probe.bias.is_none() && check(1, None, probe.limit_ws).is_none())
            || check(shape.rows, probe.bias, probe.limit_ws).is_none()
        {
            return Ok(Some("algo_check"));
        }
        let (Some(plan_a), Some(plan_b)) = (
            check(ROW_INVARIANCE_ROWS_A, probe.probe_bias, probe.probe_ws),
            check(ROW_INVARIANCE_ROWS_B, probe.probe_bias, probe.probe_ws),
        ) else {
            return Ok(Some("probe_algo_check"));
        };
        if probe.buffers.is_none() {
            *probe.buffers = Some(super::RowInvarianceProbe::<bf16>::new(
                &self.stream,
                fp16,
                shape.output,
                shape.input,
            )?);
        }
        let Some(buffers) = probe.buffers.as_mut() else {
            anyhow::bail!("row-family probe buffers missing");
        };
        let probe_workspace = probe.workspace;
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

    fn row_family_descriptor(
        &self,
        shape: LinearShape,
        biased: bool,
        lower_wave: bool,
        workspace: usize,
    ) -> Result<RowFamilyDescriptor> {
        Ok(RowFamilyDescriptor {
            key: self.calibration.key.clone(),
            sm: cubin::capability(self.stream.context())?,
            half_dtype: self.half_dtype as u32,
            shape,
            biased,
            workspace,
            lower_wave,
        })
    }

    fn probe_row_family(
        &self,
        desc: RowFamilyDescriptor,
        bias: Option<u64>,
        operands: PlanOperands,
    ) -> Result<(RowFamilyRecord, RowFamilyProbeOutcome)> {
        use super::RowInvarianceProbe;
        const CANDIDATE_LIMIT: u32 = 32;

        let shape = desc.shape;
        let limit_ws = desc.workspace;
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

        let want = if desc.lower_wave { 2 } else { 1 };
        let mut probe: Option<RowInvarianceProbe<bf16>> = None;
        let mut qualified = Vec::with_capacity(want);
        let mut rejected = 0usize;
        let mut first_rejected: Option<(usize, LtAlgorithm, &'static str)> = None;

        for (index, &(id, algo, waves, cand_ws)) in candidates.iter().enumerate() {
            match self.row_family_rejection(
                shape,
                algo,
                &mut RowFamilyProbe {
                    bias,
                    probe_bias: probe_bias_ptr,
                    limit_ws,
                    probe_ws: limit_ws,
                    workspace: &self.workspace.borrow(),
                    buffers: &mut probe,
                },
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
        let pick = if desc.lower_wave && qualified.len() >= 2 {
            lower_wave_index(&[f64::from(qualified[0].1), f64::from(qualified[1].1)])?
        } else {
            0
        };
        let (algo, _, _, chosen_id, chosen_index) = qualified[pick];
        let bound = Plan::build(
            self.handle,
            (shape.rows, shape.output, shape.input, shape.input),
            limit_ws,
            bias,
            operands,
            PlanAlgo::Fixed(algo),
        )?;
        ensure!(
            bound.workspace <= limit_ws,
            "row-family workspace {} exceeds {limit_ws}",
            bound.workspace
        );
        Ok((
            RowFamilyRecord {
                descriptor: desc,
                algorithm: chosen_id,
                workspace: bound.workspace,
                picked_alt: pick == 1,
            },
            RowFamilyProbeOutcome {
                chosen_index,
                rejected,
                candidates: candidates.len(),
                first_rejected,
            },
        ))
    }

    /// Qualifies one row-offset- and row-count-invariant stored-half Lt algorithm for `shape`
    /// (with optional `bias` pointer for `BeforeOutputRound` epilogue) over the ordered heuristic
    /// candidates. `lower_wave` compares the first two qualified candidates by whole-wave
    /// multiplier and selects the second only when strictly smaller. Results are cached under
    /// `runtime` as `row-family-v1` and rechecked through `AlgoCheck` on load.
    pub(super) fn qualify_row_family(
        &self,
        shape: LinearShape,
        bias: Option<u64>,
        lower_wave: bool,
    ) -> Result<(sys::cublasLtMatmulAlgo_t, usize, bool)> {
        checked_dims(shape.rows, shape.output, shape.input)?;
        let limit_ws = self.workspace_bytes();
        let operands = PlanOperands {
            ab: self.half_dtype,
            c: self.half_dtype,
            device_alpha: false,
        };
        let desc = self.row_family_descriptor(shape, bias.is_some(), lower_wave, limit_ws)?;
        let runtime = self.calibration.runtime();
        let path = dense::cache_path(runtime, ROW_FAMILY_CACHE, &desc)?;
        let mut outcome: Option<RowFamilyProbeOutcome> = None;
        let (record, filled) = dense::cached_selection(
            runtime,
            ROW_FAMILY_CACHE,
            &desc,
            || {
                let (record, probed) = self.probe_row_family(desc.clone(), bias, operands)?;
                outcome = Some(probed);
                Ok(record)
            },
            |entry| entry.validate(&desc),
        )?;
        let algo = dense::restore_dense_algo(self.handle, self.half_dtype, record.algorithm)
            .with_context(|| format!("restore row-family cache {}", path.display()))?;
        let bound = Plan::build(
            self.handle,
            (shape.rows, shape.output, shape.input, shape.input),
            limit_ws,
            bias,
            operands,
            PlanAlgo::Fixed(algo),
        )
        .with_context(|| format!("recheck row-family cache {}", path.display()))?;
        ensure!(
            bound.workspace == record.workspace,
            "row-family cache {} workspace recheck differs: expected {}, got {}",
            path.display(),
            record.workspace,
            bound.workspace
        );
        if crate::backend::diagnostics_enabled() {
            let line = match outcome {
                Some(probed) => serde_json::json!({"cuda_row_family":{
                    "cache": ROW_FAMILY_CACHE, "cached": !filled,
                    "output": shape.output, "input": shape.input, "rows": shape.rows,
                    "biased": bias.is_some(), "lower_wave": lower_wave,
                    "index": probed.chosen_index, "rejected": probed.rejected,
                    "candidates": probed.candidates, "algo": record.algorithm,
                    "first_rejected": probed.first_rejected.map(|(i, id, reason)| serde_json::json!({
                        "index": i, "reason": reason, "algo": id
                    }))
                }}),
                None => serde_json::json!({"cuda_row_family":{
                    "cache": ROW_FAMILY_CACHE, "cached": !filled,
                    "output": shape.output, "input": shape.input, "rows": shape.rows,
                    "biased": bias.is_some(), "lower_wave": lower_wave,
                    "algo": record.algorithm
                }}),
            };
            eprintln!("{line}");
        }
        Ok((algo, record.workspace, record.picked_alt))
    }

    pub(super) fn qualify_invariant_family(
        &self,
        canonical_rows: usize,
        [output, input]: [u32; 2],
        bias: Option<(u64, crate::backend::gpu::ops::linear::LinearBiasMode)>,
    ) -> Result<sys::cublasLtMatmulAlgo_t> {
        let key = (
            canonical_rows,
            output as usize,
            input as usize,
            bias.map(|(_, mode)| mode),
        );
        if let Some(&algo) = self.invariant_families.borrow().get(&key) {
            return Ok(algo);
        }
        let shape = LinearShape {
            rows: canonical_rows,
            output: output as usize,
            input: input as usize,
        };
        let lt_bias = bias.and_then(|(ptr, mode)| {
            (mode == crate::backend::gpu::ops::linear::LinearBiasMode::BeforeOutputRound)
                .then_some(ptr)
        });
        let (algo, _, _) = self.qualify_row_family(shape, lt_bias, false)?;
        self.invariant_families.borrow_mut().insert(key, algo);
        Ok(algo)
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
        let limit = self.workspace_bytes();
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
        let limit = self.workspace_bytes();
        self.row_families
            .borrow_mut()
            .insert((output, input), (algo, limit));
        for (rows, plan_output, plan_input, _, _) in keys {
            let plan = Plan::build(
                self.handle,
                (rows, plan_output, plan_input, plan_input),
                self.workspace_bytes(),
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
        let limit = self.workspace_bytes();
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
        let workspace = self.workspace_bytes().max(cand_workspace);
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
            .insert(key, (algo, self.workspace_bytes()));
        Ok(())
    }

    /// Every row-invariant candidate of `shape`: the ordered heuristic candidates of the verify rows, then those
    /// of one row, then the algorithm of the bound one-row plan, each probed and counted.
    pub(crate) fn row_family_candidates(
        &self,
        shape: LinearShape,
    ) -> Result<Vec<RowFamilyCandidate>> {
        const CANDIDATE_LIMIT: u32 = 32;
        checked_dims(shape.rows, shape.output, shape.input)?;
        let limit_ws = self.workspace_bytes();
        let operands = PlanOperands {
            ab: self.half_dtype,
            c: self.half_dtype,
            device_alpha: false,
        };
        let mut seen = std::collections::BTreeSet::new();
        let mut algos = Vec::new();
        let mut collect = |rows: usize, ws: usize| -> Result<()> {
            let seed = Plan::build(
                self.handle,
                (rows, shape.output, shape.input, shape.input),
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
        collect(shape.rows, limit_ws)?;
        collect(1, limit_ws)?;
        if limit_ws > 0 {
            collect(shape.rows, 0)?;
            collect(1, 0)?;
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
            let rejected = self.row_family_rejection(
                shape,
                algo,
                &mut RowFamilyProbe {
                    bias: None,
                    probe_bias: None,
                    limit_ws,
                    probe_ws,
                    workspace: &probe_workspace,
                    buffers: &mut probe,
                },
            )?;
            out.push(RowFamilyCandidate {
                rejected,
                ..self.row_family_candidate(shape, algo, limit_ws)?
            });
        }
        Ok(out)
    }

    /// The counted quantities of `algo` as the family of `shape`: CTAs at one row and at the verify rows from the
    /// tile and split-K, the one-row wave estimate, and the larger workspace of the two row counts.
    fn row_family_candidate(
        &self,
        shape: LinearShape,
        algo: sys::cublasLtMatmulAlgo_t,
        limit_ws: usize,
    ) -> Result<RowFamilyCandidate> {
        let operands = PlanOperands {
            ab: self.half_dtype,
            c: self.half_dtype,
            device_alpha: false,
        };
        let build = |rows: usize| {
            Plan::build(
                self.handle,
                (rows, shape.output, shape.input, shape.input),
                limit_ws,
                None,
                operands,
                PlanAlgo::Fixed(algo),
            )
            .ok()
            .filter(|p| p.workspace <= limit_ws)
        };
        let one = build(1);
        let verify = build(shape.rows);
        let id = algo_config(&algo)?;
        let split = id.split_k.max(1) as usize;
        let ctas = |rows: usize| {
            tile_extent(id.tile).map(|(tile_m, tile_n)| {
                shape.output.div_ceil(tile_m) * rows.div_ceil(tile_n) * split
            })
        };
        Ok(RowFamilyCandidate {
            id,
            rejected: None,
            ctas_one_row: ctas(1),
            ctas_verify_rows: ctas(shape.rows),
            reduction_launches: usize::from(id.split_k > 1),
            workspace: one
                .as_ref()
                .map_or(usize::MAX, |p| p.workspace)
                .max(verify.as_ref().map_or(usize::MAX, |p| p.workspace)),
            algo,
        })
    }

    /// Binds the row-invariant family for `shape` whose one-row plan covers every SM; among those the fewest
    /// reduction launches, then the smallest workspace, then heuristic order. `None` when no qualified candidate
    /// covers the SMs; nothing is bound then. A family already bound for the shape is reused.
    pub(crate) fn bind_covering_row_family(
        &self,
        shape: LinearShape,
    ) -> Result<Option<RowFamilyCandidate>> {
        let key = (shape.output, shape.input);
        let limit_ws = self.workspace_bytes();
        let bound = self.row_families.borrow().get(&key).map(|&(algo, _)| algo);
        if let Some(algo) = bound {
            return Ok(Some(self.row_family_candidate(shape, algo, limit_ws)?));
        }
        if self.uncovered_families.borrow().contains(&key) {
            return Ok(None);
        }
        let sms = self.skinny_device.0;
        let candidates = self.row_family_candidates(shape)?;
        for candidate in candidates.iter().filter(|c| c.rejected.is_none()) {
            ensure!(
                candidate.ctas_one_row.is_some(),
                "row-invariant candidate {:?} for {shape:?} has tile id {} without a mapped extent",
                candidate.id,
                candidate.id.tile
            );
        }
        let chosen = candidates
            .iter()
            .filter(|c| c.rejected.is_none() && c.ctas_one_row.is_some_and(|ctas| ctas >= sms))
            .min_by_key(|c| (c.reduction_launches, c.workspace))
            .copied();
        let Some(chosen) = chosen else {
            self.uncovered_families.borrow_mut().insert(key);
            return Ok(None);
        };
        self.bind_workspace(chosen.workspace)?;
        let limit = self.workspace_bytes();
        self.row_families
            .borrow_mut()
            .insert(key, (chosen.algo, limit));
        Ok(Some(chosen))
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
                self.workspace_bytes(),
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
        Ok(if plan.workspace > self.workspace_bytes() {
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
        crate::backend::gpu::grow_workspace(&self.stream, &self.workspace, bytes)?;
        self.workspace_limit.set(self.workspace_bytes().max(bytes));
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

pub(crate) use crate::backend::gpu::ops::linear::lower_wave_index;
pub(crate) use crate::backend::gpu::ops::linear::wave_multiplier;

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
