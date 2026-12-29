//! Setup selection for packed BF16 TN projections with FP32 accumulation.
use super::{Blas, LtAlgorithm, Plan, algo_config, heuristic_algos, sys};
use anyhow::{Context, Result, ensure};
use std::{collections::BTreeSet, mem::MaybeUninit};

type Algo = sys::cublasLtMatmulAlgo_t;
type Cap = sys::cublasLtMatmulAlgoCapAttributes_t;
type Attr = sys::cublasLtMatmulAlgoConfigAttributes_t;

#[cfg(test)]
thread_local! {
    pub(crate) static REJECT_ANCHOR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) fn capability<T: Default>(algo: &Algo, key: Cap) -> Result<T> {
    let mut value = T::default();
    let mut bytes = 0;
    unsafe {
        sys::cublasLtMatmulAlgoCapGetAttribute(
            algo,
            key,
            (&raw mut value).cast(),
            size_of::<T>(),
            &mut bytes,
        )
        .result()?;
    }
    ensure!(
        bytes == size_of::<T>(),
        "Lt capability {key:?} returned {bytes} bytes"
    );
    Ok(value)
}

fn options(algo: &Algo, key: Cap) -> Result<Vec<u32>> {
    let mut bytes = 0;
    unsafe {
        sys::cublasLtMatmulAlgoCapGetAttribute(algo, key, std::ptr::null_mut(), 0, &mut bytes)
            .result()?;
    }
    ensure!(
        bytes.is_multiple_of(size_of::<u32>()),
        "Lt option list {key:?} length {bytes}"
    );
    if bytes == 0 {
        return Ok(vec![0]);
    }
    let mut values = vec![0u32; bytes / size_of::<u32>()];
    let mut written = 0;
    unsafe {
        sys::cublasLtMatmulAlgoCapGetAttribute(
            algo,
            key,
            values.as_mut_ptr().cast(),
            bytes,
            &mut written,
        )
        .result()?;
    }
    ensure!(written == bytes, "Lt option list {key:?} changed length");
    Ok(values)
}

fn configure<T>(algo: &mut Algo, key: Attr, value: T) -> Result<()> {
    unsafe {
        sys::cublasLtMatmulAlgoConfigSetAttribute(
            algo,
            key,
            (&raw const value).cast(),
            size_of::<T>(),
        )
        .result()?;
    }
    Ok(())
}

fn init_dense_algo(
    handle: sys::cublasLtHandle_t,
    dt: sys::cudaDataType_t,
    id: i32,
) -> Result<Algo> {
    // cuBLASLt 13.3 leaves bytes 34 and 35 untouched.
    let mut algo = MaybeUninit::zeroed();
    unsafe {
        sys::cublasLtMatmulAlgoInit(
            handle,
            sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            sys::cudaDataType_t::CUDA_R_32F,
            dt,
            dt,
            dt,
            dt,
            id,
            algo.as_mut_ptr(),
        )
        .result()?;
        Ok(algo.assume_init())
    }
}

pub(super) fn restore_dense_algo(
    handle: sys::cublasLtHandle_t,
    dt: sys::cudaDataType_t,
    id: LtAlgorithm,
) -> Result<Algo> {
    let mut algo = init_dense_algo(handle, dt, id.id)?;
    for (attr, value) in [
        (Attr::CUBLASLT_ALGO_CONFIG_TILE_ID, id.tile),
        (Attr::CUBLASLT_ALGO_CONFIG_SPLITK_NUM, id.split_k),
        (Attr::CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, id.reduction),
        (Attr::CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, id.swizzle),
        (Attr::CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, id.custom),
        (Attr::CUBLASLT_ALGO_CONFIG_STAGES_ID, id.stages),
    ] {
        configure(&mut algo, attr, value)?;
    }
    configure(
        &mut algo,
        Attr::CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID,
        id.inner,
    )?;
    configure(
        &mut algo,
        Attr::CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID,
        id.cluster,
    )?;
    ensure!(
        algo_config(&algo)? == id,
        "Lt algorithm configuration failed to round trip: {id:?}"
    );
    Ok(algo)
}

impl Blas {
    fn dense_algos(&self, plan: &Plan, desc: &Descriptor, only: Option<Algo>) -> Result<Vec<Algo>> {
        let budget = self.workspace_bytes();
        let incumbent = plan.algo.context("dense Lt incumbent missing")?;
        let mut search = Search {
            blas: self,
            plan,
            budget,
            alignment: desc.alignment,
            seen: BTreeSet::new(),
            legal: Vec::new(),
        };
        search.consider(incumbent, false)?;
        ensure!(
            !search.legal.is_empty(),
            "dense Lt incumbent fails its numerical or resource contract"
        );
        if let Some(algo) = only {
            search.consider(algo, true)?;
            return Ok(search.legal);
        }
        // The deployed descriptor can have been prepared with a smaller workspace.
        let pref = super::lt::create_matmul_pref()?;
        let result = (|| {
            let mask =
                sys::cublasLtReductionScheme_t::CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE as u32;
            unsafe {
                super::lt::set_matmul_pref_attribute(pref,sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,(&raw const budget).cast(),size_of::<usize>())?;
                super::lt::set_matmul_pref_attribute(pref,sys::cublasLtMatmulPreferenceAttributes_t::CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,(&raw const mask).cast(),size_of::<u32>())?;
                heuristic_algos(self.handle, plan.desc, plan.a, plan.b, plan.c, pref, 32)
            }
        })();
        unsafe {
            super::lt::destroy_matmul_pref(pref)?;
        }
        for heuristic in result? {
            search.consider(heuristic.algo, false)?;
            if search.legal.len() == 8 {
                break;
            }
        }
        if search.legal.len() == 1 {
            search.enumerate()?;
        }
        if desc.ffn_tail.is_some() {
            search.rectangular(incumbent)?;
        }
        Ok(search.legal)
    }
}

struct Search<'a> {
    blas: &'a Blas,
    plan: &'a Plan,
    budget: usize,
    alignment: [u32; 4],
    seen: BTreeSet<LtAlgorithm>,
    legal: Vec<Algo>,
}

impl Search<'_> {
    fn consider(&mut self, algo: Algo, trial_tile: bool) -> Result<()> {
        let id = algo_config(&algo)?;
        if !self.seen.insert(id) {
            return Ok(());
        }
        let _supported_reductions: u32 =
            capability(&algo, Cap::CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK)?;
        if id.split_k > 1
            || id.reduction != sys::cublasLtReductionScheme_t::CUBLASLT_REDUCTION_SCHEME_NONE as i32
        {
            return Ok(());
        }
        let flags: u64 = capability(&algo, Cap::CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS)?;
        // cuBLASLt numerical implementation flags: BF16 input (bit 17), F32 accumulator (bit 9).
        if flags & (1 << 17) == 0 || flags & (1 << 9) == 0 {
            return Ok(());
        }
        for (key, alignment) in [
            Cap::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES,
            Cap::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_B_BYTES,
            Cap::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_C_BYTES,
            Cap::CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_D_BYTES,
        ]
        .into_iter()
        .zip(self.alignment)
        {
            if capability::<u32>(&algo, key)? > alignment {
                return Ok(());
            }
        }
        let mut check = MaybeUninit::uninit();
        let p = self.plan;
        let status = unsafe {
            sys::cublasLtMatmulAlgoCheck(
                self.blas.handle,
                p.desc,
                p.a,
                p.b,
                p.c,
                p.c,
                &algo,
                check.as_mut_ptr(),
            )
        };
        use sys::cublasStatus_t::{
            CUBLAS_STATUS_ARCH_MISMATCH, CUBLAS_STATUS_INVALID_VALUE, CUBLAS_STATUS_NOT_SUPPORTED,
        };
        let rejects = |s| {
            matches!(s, CUBLAS_STATUS_NOT_SUPPORTED | CUBLAS_STATUS_ARCH_MISMATCH)
                || (trial_tile && s == CUBLAS_STATUS_INVALID_VALUE)
        };
        if rejects(status) {
            return Ok(());
        }
        status.result()?;
        let check = unsafe { check.assume_init() };
        if rejects(check.state) {
            return Ok(());
        }
        check.state.result()?;
        if check.workspaceSize <= self.budget {
            self.legal.push(algo);
        }
        Ok(())
    }

    fn rectangular(&mut self, incumbent: Algo) -> Result<()> {
        use sys::cublasLtMatmulTile_t::{CUBLASLT_MATMUL_TILE_64x128, CUBLASLT_MATMUL_TILE_128x64};
        let mut tiles = options(&incumbent, Cap::CUBLASLT_ALGO_CAP_TILE_IDS)?;
        tiles.retain(|&t| {
            t == CUBLASLT_MATMUL_TILE_64x128 as u32 || t == CUBLASLT_MATMUL_TILE_128x64 as u32
        });
        tiles.sort_unstable();
        let current = u32::try_from(algo_config(&incumbent)?.stages)?;
        let mut stages = options(&incumbent, Cap::CUBLASLT_ALGO_CAP_STAGES_IDS)?;
        stages.sort_unstable_by_key(|&stage| (stage.abs_diff(current), stage));
        let limit = self.legal.len() + 4;
        for stage in stages {
            for &tile in &tiles {
                let mut algo = incumbent;
                let config = configure(&mut algo, Attr::CUBLASLT_ALGO_CONFIG_TILE_ID, tile)
                    .and_then(|()| {
                        configure(&mut algo, Attr::CUBLASLT_ALGO_CONFIG_STAGES_ID, stage)
                    });
                if let Err(error) = config {
                    use sys::cublasStatus_t::{
                        CUBLAS_STATUS_INVALID_VALUE, CUBLAS_STATUS_NOT_SUPPORTED,
                    };
                    if error
                        .downcast_ref::<cudarc::cublaslt::result::CublasError>()
                        .is_some_and(|e| {
                            matches!(
                                e.0,
                                CUBLAS_STATUS_INVALID_VALUE | CUBLAS_STATUS_NOT_SUPPORTED
                            )
                        })
                    {
                        continue;
                    }
                    return Err(error);
                }
                self.consider(algo, true)?;
                if self.legal.len() == limit {
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    fn enumerate(&mut self) -> Result<()> {
        let dt = self.blas.half_dtype;
        let mut ids = [0i32; 256];
        let mut count = 0;
        unsafe {
            sys::cublasLtMatmulAlgoGetIds(
                self.blas.handle,
                sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                sys::cudaDataType_t::CUDA_R_32F,
                dt,
                dt,
                dt,
                dt,
                ids.len() as i32,
                ids.as_mut_ptr(),
                &mut count,
            )
            .result()?;
        }
        let mut variants = Vec::new();
        for &id in ids
            .get(..usize::try_from(count)?)
            .context("Lt algorithm count")?
        {
            let algo = init_dense_algo(self.blas.handle, self.blas.half_dtype, id)?;
            let tiles = options(&algo, Cap::CUBLASLT_ALGO_CAP_TILE_IDS)?;
            let stages = options(&algo, Cap::CUBLASLT_ALGO_CAP_STAGES_IDS)?;
            variants.push((algo, tiles, stages));
        }
        let mut tried = 0;
        let max = variants
            .iter()
            .map(|(_, tiles, stages)| tiles.len() * stages.len())
            .max()
            .unwrap_or(0);
        for i in 0..=max {
            for (base, tiles, stages) in &variants {
                let mut algo = *base;
                if i > 0 {
                    let Some(stage) = stages.get((i - 1) / tiles.len()) else {
                        continue;
                    };
                    configure(
                        &mut algo,
                        Attr::CUBLASLT_ALGO_CONFIG_TILE_ID,
                        tiles[(i - 1) % tiles.len()],
                    )?;
                    configure(&mut algo, Attr::CUBLASLT_ALGO_CONFIG_STAGES_ID, *stage)?;
                }
                if self.seen.contains(&algo_config(&algo)?) {
                    continue;
                }
                self.consider(algo, false)?;
                tried += 1;
                if tried == 128 || self.legal.len() == 8 {
                    return Ok(());
                }
            }
        }
        Ok(())
    }
}

use crate::backend::gpu::contracts::Tensor;
use crate::backend::setup::{CacheKey, LinearShape};
use half::bf16;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Descriptor {
    key: CacheKey,
    sm: u32,
    shape: LinearShape,
    alignment: [u32; 4],
    workspace: usize,
    ffn_tail: Option<usize>,
    incumbent: LtAlgorithm,
    family: bool,
}

#[derive(Serialize, Deserialize)]
struct Selection {
    descriptor: Descriptor,
    incumbent: LtAlgorithm,
    algorithm: LtAlgorithm,
    required_workspace: usize,
    medians_ms: Vec<(LtAlgorithm, f32)>,
    challenger_margin: Option<f64>,
    fill_seconds: f64,
    /// With minimum_of, medians_ms holds the minimum of that many timed launches.
    #[serde(skip_serializing_if = "Option::is_none")]
    minimum_of: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    anchor_rows: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    anchor_rejection: Option<(LtAlgorithm, String)>,
}

struct Operands {
    weight: Tensor<bf16, 2>,
    input: Tensor<bf16, 2>,
    output: Tensor<bf16, 2>,
}

impl Operands {
    fn alignments(&self) -> [u32; 4] {
        [
            self.weight.ptr,
            self.input.ptr,
            self.output.ptr,
            self.output.ptr,
        ]
        .map(|p| 1u32 << p.trailing_zeros().min(8))
    }

    fn launch(&self, blas: &Blas, plan: &Plan, algo: &Algo) -> Result<()> {
        use cudarc::driver::DevicePtr;
        let workspace = blas.workspace.borrow();
        let (scratch, _guard) = workspace.device_ptr(&blas.stream);
        let (alpha, beta) = (1f32, 0f32);
        unsafe {
            super::lt::matmul(
                blas.handle,
                plan.desc,
                (&raw const alpha).cast(),
                (&raw const beta).cast(),
                self.weight.ptr as _,
                plan.a,
                self.input.ptr as _,
                plan.b,
                self.output.ptr as _,
                plan.c,
                self.output.ptr as _,
                plan.c,
                algo,
                scratch as _,
                workspace.len(),
                blas.stream.cu_stream() as _,
            )?;
        }
        Ok(())
    }
}

pub(super) fn measured_winner<A: Ord>(
    times: &[(A, f32)],
    anchored: bool,
) -> Result<(usize, Option<f64>)> {
    ensure!(
        !times.is_empty() && times.iter().all(|(_, t)| t.is_finite() && *t > 0.0),
        "dense Lt invalid timings"
    );
    let Some((i, &(_, fastest))) = times
        .iter()
        .enumerate()
        .skip(1)
        .min_by(|a, b| a.1.1.total_cmp(&b.1.1).then_with(|| a.1.0.cmp(&b.1.0)))
    else {
        return Ok((0, None));
    };
    let baseline = f64::from(times[0].1);
    let improvement = (baseline - f64::from(fastest)) / baseline;
    let threshold = if anchored { 0.0225 } else { 0.03 };
    let winner = if improvement < threshold {
        0
    } else if anchored {
        (1..=i)
            .find(|&j| f64::from(times[j].1) / f64::from(fastest) <= 1.0085)
            .context("missing dense Lt tie winner")?
    } else {
        i
    };
    Ok((winner, Some(improvement)))
}

impl Blas {
    fn time_dense(
        &self,
        plan: &Plan,
        operands: &Operands,
        legal: &[Algo],
        anchored: bool,
    ) -> Result<Vec<(LtAlgorithm, f32)>> {
        let times = trial_times(&self.stream, legal.len(), anchored, |_, i| {
            operands.launch(self, plan, &legal[i])
        })?;
        legal
            .iter()
            .zip(times)
            .map(|(algo, t)| Ok((algo_config(algo)?, t)))
            .collect()
    }
}
pub(super) const TRIAL_SAMPLES: usize = 11;
const MIN_SAMPLES: usize = 5;

pub(super) fn trial_times(
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    count: usize,
    anchored: bool,
    mut launch: impl FnMut(usize, usize) -> Result<()>,
) -> Result<Vec<f32>> {
    let flags = cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
    let begin = stream.context().new_event(Some(flags))?;
    let end = stream.context().new_event(Some(flags))?;
    let n = if anchored { MIN_SAMPLES } else { TRIAL_SAMPLES };
    let mut samples = vec![Vec::with_capacity(n); count];
    let warmup = if anchored { 1 } else { 3 };
    for round in 0..warmup + n {
        for i in 0..count {
            let index = if round % 2 == 0 { i } else { count - 1 - i };
            if round >= warmup {
                if anchored {
                    launch(round, index)?;
                }
                begin.record(stream)?;
            }
            launch(round, index)?;
            if round >= warmup {
                end.record(stream)?;
                end.synchronize()?;
                samples[index].push(begin.elapsed_ms(&end)?);
            }
        }
    }
    samples
        .into_iter()
        .map(|mut times| {
            ensure!(
                times.len() == n && times.iter().all(|t| t.is_finite() && *t > 0.0),
                "dense Lt invalid launch times"
            );
            times.sort_unstable_by(f32::total_cmp);
            Ok(times[if anchored { 0 } else { n / 2 }])
        })
        .collect()
}

fn repeat_flags(
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    scan: &cudarc::driver::CudaFunction,
    flags: &mut cudarc::driver::CudaSlice<u32>,
    pair: [u64; 2],
    len: usize,
    sms: usize,
) -> Result<u32> {
    use cudarc::driver::PushKernelArg;
    let blocks = scan_blocks(len, sms)?;
    stream.memset_zeros(flags)?;
    unsafe {
        stream
            .launch_builder(scan)
            .arg(&pair[0])
            .arg(&pair[1])
            .arg(&u64::try_from(len)?)
            .arg(&mut *flags)
            .launch(scan_launch(blocks))?;
    }
    let mut bits = [0u32];
    stream.memcpy_dtoh(flags, &mut bits)?;
    stream.synchronize()?;
    Ok(bits[0])
}

/// Blocks of 256 threads a scan of `len` elements launches: one per 256 elements, at most 8 per SM.
fn scan_blocks(len: usize, sms: usize) -> Result<u32> {
    let blocks = u32::try_from(len.div_ceil(256).min(8 * sms))?;
    ensure!(blocks > 0, "dense Lt scan has no elements or SMs");
    Ok(blocks)
}

fn scan_launch(blocks: u32) -> cudarc::driver::LaunchConfig {
    cudarc::driver::LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// `bf16_agreement_partials` of `len` BF16 pairs: five F64 a block, `blocks * 5` read back.
fn agreement_partials(
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    kernel: &cudarc::driver::CudaFunction,
    partials: &mut cudarc::driver::CudaSlice<f64>,
    pair: [u64; 2],
    (len, sms): (usize, usize),
) -> Result<Vec<f64>> {
    use cudarc::driver::PushKernelArg;
    let blocks = scan_blocks(len, sms)?;
    let words = 5 * blocks as usize;
    ensure!(
        words <= partials.len(),
        "dense Lt agreement partials exceed their buffer"
    );
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(&pair[0])
            .arg(&pair[1])
            .arg(&u64::try_from(len)?)
            .arg(&mut *partials)
            .launch(scan_launch(blocks))?;
    }
    let mut host = vec![0f64; words];
    stream.memcpy_dtoh(&partials.slice(..words), &mut host)?;
    stream.synchronize()?;
    Ok(host)
}

fn flags_match(bits: u32) -> Result<bool> {
    ensure!(bits & 2 == 0, "nonfinite dense Lt setup output");
    ensure!(bits & 4 != 0, "dense Lt setup output has no signal");
    Ok(bits & 1 == 0)
}

fn comparison_stripes(
    words: usize,
    capacity: usize,
) -> impl Iterator<Item = std::ops::Range<usize>> {
    (0..words)
        .step_by(capacity)
        .map(move |at| at..at + capacity.min(words - at))
}

#[derive(Default)]
struct Agreement {
    different: bool,
    largest: f32,
    peak: f32,
    residual: f64,
    energy: f64,
}

impl Agreement {
    /// Folds `bf16_agreement_partials` blocks in index order.
    fn fold(&mut self, partials: &[f64]) -> Result<()> {
        let (blocks, rest) = partials.as_chunks::<5>();
        ensure!(
            rest.is_empty(),
            "dense Lt agreement partials are not whole blocks"
        );
        for &[flags, largest, peak, residual, energy] in blocks {
            ensure!(
                flags == 0.0 || flags == 1.0,
                "nonfinite dense Lt setup output"
            );
            self.different |= flags == 1.0;
            self.largest = self.largest.max(largest as f32);
            self.peak = self.peak.max(peak as f32);
            self.residual += residual;
            self.energy += energy;
        }
        Ok(())
    }

    fn accepts(&self, exact: bool) -> Result<bool> {
        ensure!(self.energy > 0.0, "dense Lt setup output has no signal");
        Ok(!self.different
            || (!exact
                && self.largest <= 2f32.powi(self.peak.log2().floor() as i32 - 7)
                && self.residual <= self.energy * (1.0 / 256.0f64).powi(2)))
    }
}

struct Trial {
    algo: Algo,
    suffix: Option<Plan>,
    repeat: u32,
    reference: u32,
    row_order: u32,
    agreement: Agreement,
}

impl Blas {
    fn dense_plan(&self, desc: &Descriptor, algo: Algo, rows: usize) -> Result<Option<Plan>> {
        let shape = desc.shape;
        let smaller = Plan::build(
            self.handle,
            (rows, shape.output, shape.input, shape.input),
            desc.workspace,
            None,
            super::PlanOperands {
                ab: self.half_dtype,
                c: self.half_dtype,
                device_alpha: false,
            },
            super::PlanAlgo::Fixed(algo),
        );
        let p = match smaller {
            Ok(plan) => plan,
            Err(error) if Self::is_not_supported(&error) => return Ok(None),
            Err(error) => return Err(error),
        };
        Ok((p.workspace <= desc.workspace).then_some(p))
    }

    fn check_dense(
        &self,
        plan: &Plan,
        desc: &Descriptor,
        ops: &Operands,
        copies: [Tensor<bf16, 2>; 2],
        candidates: Vec<Algo>,
        checking_anchor_winner: bool,
    ) -> Result<Vec<Algo>> {
        let LinearShape {
            rows,
            output,
            input,
        } = desc.shape;
        let words = rows
            .checked_mul(output)
            .context("dense setup output size")?;
        let stripe_words = copies[0].shape.iter().map(|&n| n as usize).product();
        let suffix_rows = desc.ffn_tail.map(|r| r.max(1)).filter(|&r| r < rows);
        let suffix_start = rows - suffix_rows.unwrap_or(0);
        let mut suffix_ops = Operands { ..*ops };
        if suffix_rows.is_some() {
            suffix_ops.input.ptr += u64::try_from(suffix_start * input * 2)?;
        }
        let suffix_offset = suffix_start * output;
        let mut trials = Vec::with_capacity(candidates.len());
        for (i, algo) in candidates.into_iter().enumerate() {
            let suffix = match suffix_rows {
                Some(n) if i != 0 => self.dense_plan(desc, algo, n)?,
                _ => None,
            };
            trials.push(Trial {
                algo,
                suffix,
                repeat: 0,
                reference: 0,
                row_order: 0,
                agreement: Agreement::default(),
            });
        }
        let module = super::cubin::module(self.stream.context(), "q38_common")?;
        let scan = module.load_function("bf16_repeat_flags")?;
        let partial = module.load_function("bf16_agreement_partials")?;
        let sms = self.skinny_device.0;
        let mut flags = self.stream.alloc_zeros::<u32>(1)?;
        let mut partials = self.stream.alloc_zeros::<f64>(5 * 8 * sms)?;
        let mut compare = |a, b, n| repeat_flags(&self.stream, &scan, &mut flags, [a, b], n, sms);
        let mut agree =
            |a, b, n| agreement_partials(&self.stream, &partial, &mut partials, [a, b], (n, sms));
        let exact = desc.ffn_tail.is_some_and(|n| n > 0);
        let [reference, first] = copies.map(|c| c.ptr);
        let mut compared = 0;
        for stripe in comparison_stripes(words, stripe_words) {
            let (begin, end) = (stripe.start, stripe.end);
            let count = stripe.len();
            let actual = ops.output.ptr + u64::try_from(begin * 2)?;
            for (i, trial) in trials.iter_mut().enumerate() {
                let saved = if i == 0 { reference } else { first };
                ops.launch(self, plan, &trial.algo)?;
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(
                        saved,
                        actual,
                        count * 2,
                        self.stream.cu_stream(),
                    )?;
                }
                ops.launch(self, plan, &trial.algo)?;
                trial.repeat |= compare(saved, actual, count)?;
                if i == 0 {
                    continue;
                }
                if exact {
                    trial.reference |= compare(reference, actual, count)?;
                } else {
                    trial.agreement.fold(&agree(reference, actual, count)?)?;
                }
                if let Some(suffix) = &trial.suffix
                    && end > suffix_offset
                {
                    let at = begin.max(suffix_offset);
                    suffix_ops.launch(self, suffix, &trial.algo)?;
                    trial.row_order |= compare(
                        first + u64::try_from((at - begin) * 2)?,
                        ops.output.ptr + u64::try_from((at - suffix_offset) * 2)?,
                        end - at,
                    )?;
                }
            }
            compared += count;
        }
        ensure!(
            compared == words,
            "dense comparison covered {compared} of {words} elements"
        );
        let mut legal = Vec::new();
        for (i, trial) in trials.into_iter().enumerate() {
            if !flags_match(trial.repeat)? {
                ensure!(
                    checking_anchor_winner && i != 0,
                    "unsplit dense Lt same-plan repeat differs: {:?}",
                    algo_config(&trial.algo)?
                );
                continue;
            }
            if i != 0 {
                let agrees = if exact {
                    flags_match(trial.reference)?
                } else {
                    trial.agreement.accepts(false)?
                };
                if !agrees
                    || (suffix_rows.is_some()
                        && (trial.suffix.is_none() || !flags_match(trial.row_order)?))
                {
                    continue;
                }
            }
            legal.push(trial.algo);
        }
        Ok(legal)
    }

    fn fill_dense(
        &self,
        plan: &Plan,
        desc: Descriptor,
        ops: &Operands,
        copies: [Tensor<bf16, 2>; 2],
        anchored: bool,
    ) -> Result<Selection> {
        let start = std::time::Instant::now();
        let rows = desc.shape.rows;
        let h = desc.anchor_rows();
        let mut anchor_rejection = None;
        if anchored && h < rows {
            let head = if desc.family {
                self.dense_plan(&desc, plan.algo.context("missing dense family")?, h)?
                    .context("unsupported dense family anchor")?
            } else {
                let LinearShape { output, input, .. } = desc.shape;
                let budget = desc.workspace;
                Plan::new(self.handle, h, output, input, budget, 0, self.half_dtype)?
            };
            let mut anchor = desc.clone();
            anchor.shape.rows = h;
            anchor.incumbent = head.identity()?;
            let (mut choice, _) = anchor.selection(self.calibration.runtime(), || {
                self.fill_dense(&head, anchor.clone(), ops, copies, true)
            })?;
            let algo = restore_dense_algo(self.handle, self.half_dtype, choice.algorithm)?;
            let pair = self.dense_algos(plan, &desc, Some(algo))?;
            let supported = pair.len() == 2 || choice.algorithm == desc.incumbent;
            #[cfg(test)]
            let supported = supported && !REJECT_ANCHOR.replace(false);
            let reason = if !supported {
                "unsupported target plan"
            } else {
                let legal = self.check_dense(plan, &desc, ops, copies, pair, true)?;
                if legal.len() == 2 || choice.algorithm == desc.incumbent {
                    choice.required_workspace = self
                        .dense_plan(&desc, algo, rows)?
                        .context("missing checked dense target")?
                        .workspace;
                    choice.descriptor = desc;
                    choice.anchor_rows = Some(h);
                    choice.fill_seconds = start.elapsed().as_secs_f64();
                    return Ok(choice);
                }
                "target repeat, agreement or suffix mismatch"
            };
            anchor_rejection = Some((choice.algorithm, reason.to_owned()));
        }
        let mut candidates = self.dense_algos(plan, &desc, None)?;
        if !anchored {
            candidates = self.check_dense(plan, &desc, ops, copies, candidates, false)?;
        }
        let mut medians_ms = self.time_dense(plan, ops, &candidates, anchored)?;
        let (index, challenger_margin) = loop {
            let winner = measured_winner(&medians_ms, anchored)?;
            if !anchored {
                break winner;
            }
            let i = winner.0;
            let mut pair = vec![candidates[0]];
            if i != 0 {
                pair.push(candidates[i]);
            }
            let legal = self.check_dense(plan, &desc, ops, copies, pair, false)?;
            if i == 0 || legal.len() == 2 {
                break winner;
            }
            candidates.remove(i);
            medians_ms.remove(i);
        };
        let algorithm = medians_ms[index].0;
        let fixed = self
            .dense_plan(&desc, candidates[index], rows)?
            .context("missing checked dense winner")?;
        Ok(Selection {
            descriptor: desc,
            incumbent: medians_ms[0].0,
            algorithm,
            required_workspace: fixed.workspace,
            medians_ms,
            challenger_margin,
            fill_seconds: start.elapsed().as_secs_f64(),
            minimum_of: anchored.then_some(MIN_SAMPLES),
            anchor_rows: None,
            anchor_rejection,
        })
    }
}

impl Descriptor {
    const CACHE: &'static str = "dense-v1";

    fn anchor_rows(&self) -> usize {
        (self.shape.rows - 1) / 1024 * 1024 + 1
    }

    fn selection(
        &self,
        runtime: &std::path::Path,
        measure: impl FnOnce() -> Result<Selection>,
    ) -> Result<(Selection, bool)> {
        cached_selection(runtime, Self::CACHE, self, measure, |entry| {
            entry.validate(self)
        })
    }
}
pub(super) fn cache_path(
    runtime: &std::path::Path,
    format: &str,
    desc: &impl Serialize,
) -> Result<std::path::PathBuf> {
    Ok(runtime.join(format!(
        "{format}-{}.json",
        crate::backend::gpu::calibrate::closure::hash(&serde_json::to_vec(desc)?)
    )))
}
pub(super) fn cached_selection<T: Serialize + serde::de::DeserializeOwned>(
    runtime: &std::path::Path,
    format: &str,
    desc: &impl Serialize,
    measure: impl FnOnce() -> Result<T>,
    validate: impl Fn(&T) -> Result<()>,
) -> Result<(T, bool)> {
    std::fs::create_dir_all(runtime)?;
    let path = cache_path(runtime, format, desc)?;
    let read = || -> Result<(T, bool)> {
        let bytes =
            std::fs::read(&path).with_context(|| format!("read cache {}", path.display()))?;
        let entry: T = serde_json::from_slice(&bytes)
            .with_context(|| format!("parse cache {}", path.display()))?;
        validate(&entry).with_context(|| format!("invalid cache {}", path.display()))?;
        Ok((entry, false))
    };
    if path.try_exists()? {
        return read();
    }
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path.with_extension("lock"))?;
    lock.lock()?;
    if path.try_exists()? {
        return read();
    }
    let result = measure()?;
    validate(&result).with_context(|| format!("invalid cache {}", path.display()))?;
    crate::backend::gpu::calibrate::closure::write_cache(&path, &result)?;
    Ok((result, true))
}
impl Selection {
    fn validate(&self, desc: &Descriptor) -> Result<()> {
        ensure!(
            &self.descriptor == desc
                && self.minimum_of.is_none_or(|n| n == MIN_SAMPLES)
                && self.anchor_rows.is_none_or(|h| {
                    h == desc.anchor_rows()
                        && h < desc.shape.rows
                        && self.anchor_rejection.is_none()
                }),
            "dense Lt cache descriptor differs"
        );
        let limit = if desc.ffn_tail.is_some() { 12 } else { 8 };
        ensure!(
            self.medians_ms.len() <= limit,
            "dense Lt candidate count exceeds {limit}"
        );
        let (winner, margin) = measured_winner(&self.medians_ms, self.minimum_of.is_some())?;
        ensure!(
            self.fill_seconds.is_finite()
                && self.fill_seconds >= 0.0
                && self.medians_ms[0].0 == self.incumbent
                && self.medians_ms[winner].0 == self.algorithm
                && self
                    .medians_ms
                    .iter()
                    .map(|v| v.0)
                    .collect::<BTreeSet<_>>()
                    .len()
                    == self.medians_ms.len()
                && match (margin, self.challenger_margin) {
                    (None, None) => true,
                    (Some(a), Some(b)) => (a - b).abs() <= 4.0 * f64::EPSILON,
                    _ => false,
                },
            "dense Lt cache winner or measured margin differs"
        );
        ensure!(
            self.required_workspace <= desc.workspace
                && self.algorithm.split_k <= 1
                && self.algorithm.reduction == 0,
            "dense Lt cache requires unsupported workspace or reduction"
        );
        Ok(())
    }
}

fn adopts_qualified_family(family: bool, rows: usize, ffn_tail: Option<usize>) -> bool {
    family && ffn_tail != Some(rows)
}

impl Blas {
    pub(crate) fn bind_dense_projection(
        &self,
        matrices: [Tensor<bf16, 2>; 3],
        copies: [Tensor<bf16, 2>; 2],
        source: &cudarc::driver::CudaSlice<bf16>,
        ffn_tail: Option<usize>,
        family: bool,
        anchored: bool,
    ) -> Result<()> {
        use crate::backend::gpu::contracts::no_overlap;
        let setup_start = std::time::Instant::now();
        use cudarc::driver::DevicePtr;
        let [weight, input, output] = matrices;
        for t in matrices.into_iter().chain(copies) {
            t.validate()?;
            ensure!(
                t.stride == [u64::from(t.shape[1]), 1],
                "dense Lt qualification requires packed matrices"
            );
        }
        let shape = LinearShape {
            rows: input.shape[0] as usize,
            input: input.shape[1] as usize,
            output: weight.shape[0] as usize,
        };
        let adopt_family = adopts_qualified_family(family, shape.rows, ffn_tail);
        ensure!(
            weight.shape[1] == input.shape[1]
                && output.shape == [input.shape[0], weight.shape[0]]
                && copies[0].shape == copies[1].shape
                && copies[0].shape[0] <= output.shape[0]
                && (copies[0].shape[1] == output.shape[1]
                    || (copies[0].shape[0] == 1 && copies[0].shape[1] < output.shape[1])),
            "dense Lt qualification geometry"
        );
        let operands = Operands {
            weight,
            input,
            output,
        };
        let protected = [weight, input, output, copies[0], copies[1]];
        for (i, a) in protected.iter().enumerate() {
            for b in &protected[i + 1..] {
                no_overlap(a, b, "setup matrix", "setup matrix")?;
            }
        }
        ensure!(
            self.stream.capture_status()?
                == cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE,
            "dense Lt calibration inside stream capture"
        );
        self.closure.require_setup()?;
        let key = (shape.rows, shape.output, shape.input, 0, family);
        let algo = {
            let mut plans = self.plans.borrow_mut();
            let plan = plans
                .get_mut(&key)
                .context("dense Lt projection lacks an incumbent")?;
            let incumbent = plan.identity()?;
            let desc = Descriptor {
                key: self.calibration.key.clone(),
                sm: super::cubin::capability(self.stream.context())?,
                shape,
                alignment: operands.alignments(),
                workspace: self.workspace_bytes(),
                ffn_tail,
                incumbent,
                family,
            };
            let (choice, filled) = desc.selection(self.calibration.runtime(), || {
                let bytes = input
                    .span_bytes
                    .min(u64::from(input.shape[0]) * u64::from(input.shape[1]) * 2)
                    as usize;
                let (src, _guard) = source.device_ptr(&self.stream);
                let source_bytes = std::mem::size_of::<bf16>() * source.len();
                ensure!(source_bytes > 0, "dense setup activation is empty");
                for at in (0..bytes).step_by(source_bytes) {
                    unsafe {
                        cudarc::driver::result::memcpy_dtod_async(
                            input.ptr + at as u64,
                            src,
                            source_bytes.min(bytes - at),
                            self.stream.cu_stream(),
                        )?;
                    }
                }
                self.fill_dense(plan, desc.clone(), &operands, copies, anchored)
            })?;
            let algo = restore_dense_algo(self.handle, self.half_dtype, choice.algorithm)?;
            let bound = Plan::build(
                self.handle,
                (shape.rows, shape.output, shape.input, shape.input),
                desc.workspace,
                None,
                super::PlanOperands {
                    ab: self.half_dtype,
                    c: self.half_dtype,
                    device_alpha: false,
                },
                super::PlanAlgo::Fixed(algo),
            )?;
            ensure!(
                bound.workspace == choice.required_workspace,
                "dense Lt cache workspace recheck differs"
            );
            if crate::backend::diagnostics_enabled() {
                let words = copies[0]
                    .shape
                    .iter()
                    .map(|&n| n as usize)
                    .product::<usize>();
                eprintln!(
                    "{}",
                    serde_json::json!({"dense_lt":{"cache":Descriptor::CACHE,"filled":filled,"setup_seconds":setup_start.elapsed().as_secs_f64(),"comparison_elements":words,"comparison_stripes":(shape.rows * shape.output).div_ceil(words),"selection":choice}})
                );
            }
            if !family {
                let original = std::mem::replace(plan, bound);
                #[cfg(test)]
                self.dense_parents
                    .borrow_mut()
                    .insert((shape, false), original);
                #[cfg(not(test))]
                drop(original);
            }
            algo
        };
        if adopt_family {
            self.adopt_qualified_gate_family(shape.output, shape.input, algo)?;
        }
        Ok(())
    }

    #[cfg(test)]
    fn exchange_dense_parents<T>(
        parents: &mut std::collections::BTreeMap<(LinearShape, bool), T>,
        plans: &mut std::collections::BTreeMap<(usize, usize, usize, u32, bool), T>,
    ) -> Result<usize> {
        for ((shape, family), old) in parents.iter_mut() {
            let current = plans
                .get_mut(&(shape.rows, shape.output, shape.input, 0, *family))
                .context("dense test binding missing")?;
            std::mem::swap(current, old);
        }
        Ok(parents.len())
    }

    #[cfg(test)]
    pub(crate) fn dense_parent_count(&self, shape: LinearShape, family: bool) -> usize {
        usize::from(self.dense_parents.borrow().contains_key(&(shape, family)))
    }

    #[cfg(test)]
    pub(crate) fn swap_dense_parents(&self) -> Result<usize> {
        self.stream.synchronize()?;
        Self::exchange_dense_parents(
            &mut self.dense_parents.borrow_mut(),
            &mut self.plans.borrow_mut(),
        )
    }
}

#[cfg(test)]
mod tests;
