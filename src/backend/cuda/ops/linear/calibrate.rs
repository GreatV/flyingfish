use crate::backend::cuda::Device;
use crate::backend::cuda::bf16_chain_bound;
use crate::backend::cuda::calibrate;
use crate::backend::cuda::calibrate::closure::Closure;
use crate::backend::cuda::ops::common::Ops;
use crate::backend::cuda::ops::common::grid;
use crate::backend::setup::{CacheKey, LinearChoice, LinearImpl, LinearShape};
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, PushKernelArg, sys};
use half::bf16;
use serde::{Deserialize, Serialize};
use std::{
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Serialize, Deserialize)]
struct Trial {
    implementation: LinearImpl,
    samples: usize,
    median_us: f64,
    p10_us: f64,
    p90_us: f64,
}

#[derive(Serialize, Deserialize)]
struct Cache {
    schema: u32,
    choice: LinearChoice,
    trials: Vec<Trial>,
    rel_rmse: f64,
    wall_ms: f64,
}

pub(in crate::backend::cuda) fn stimulus(n: usize, seed: u32, fp16: bool) -> Vec<bf16> {
    if fp16 {
        crate::backend::cuda::random_values(n, seed)
            .map(|x| bf16::from_bits(half::f16::from_f32(x).to_bits()))
            .collect()
    } else {
        crate::backend::cuda::random(n, seed)
    }
}

fn cache_schema(fp16: bool) -> u32 {
    4 + u32::from(fp16)
}

fn rounding_bound(input: usize, fp16: bool) -> f64 {
    if fp16 {
        2.0 * (2f64.powi(-11) + crate::backend::cuda::gamma(input, 2f64.powi(-24)))
    } else {
        bf16_chain_bound(1, &[input])
    }
}

fn relative_error(reference: &[bf16], actual: &[bf16], fp16: bool) -> Result<f64> {
    ensure!(
        !reference.is_empty() && reference.len() == actual.len(),
        "linear calibration output extents differ or are empty"
    );
    let decode = |word: bf16| {
        if fp16 {
            f64::from(half::f16::from_bits(word.to_bits()).to_f32())
        } else {
            f64::from(word.to_f32())
        }
    };
    let mut signal = 0.0;
    let mut error = 0.0;
    for (&expected, &observed) in reference.iter().zip(actual) {
        let (a, b) = (decode(expected), decode(observed));
        ensure!(
            a.is_finite() && b.is_finite(),
            "nonfinite linear calibration output"
        );
        signal += a * a;
        error += (a - b) * (a - b);
    }
    Ok((error / signal.max(1e-30)).sqrt())
}

pub(in crate::backend::cuda) fn supports(shape: LinearShape) -> bool {
    shape.rows > 0
        && shape.rows <= 16
        && shape.output > 0
        && shape.input > 0
        && shape.input.is_multiple_of(256)
}

pub(in crate::backend::cuda) fn check_extent(
    shape: LinearShape,
    weights: usize,
    inputs: usize,
) -> Result<()> {
    ensure!(
        supports(shape),
        "invalid linear calibration shape: {shape:?}"
    );
    let required_w = shape
        .output
        .checked_mul(shape.input)
        .context("calibration weight extent overflow")?;
    let required_x = shape
        .rows
        .checked_mul(shape.input)
        .context("calibration input extent overflow")?;
    ensure!(
        weights == required_w && inputs == required_x,
        "calibration matrix extent mismatch: {shape:?}; weights={weights} required={required_w}, inputs={inputs} required={required_x}"
    );
    Ok(())
}

pub(in crate::backend::cuda) struct Environment {
    pub key: CacheKey,
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    residual: CudaFunction,
    l2_bytes: usize,
    fp16: bool,
    runtime: PathBuf,
    closure: Rc<Closure>,
}

pub(in crate::backend::cuda) struct ColdL2 {
    flush: CudaSlice<bf16>,
    zeros: CudaSlice<bf16>,
}

impl ColdL2 {
    fn prepare<'a>(
        slot: &'a mut Option<Self>,
        stream: &Arc<CudaStream>,
        l2_bytes: usize,
    ) -> Result<&'a mut Self> {
        if let Some(buffers) = slot {
            return Ok(buffers);
        }
        let count = l2_bytes.max(1024 * 1024);
        ensure!(
            i32::try_from(count).is_ok(),
            "linear L2 eviction extent exceeds kernel limit"
        );
        let mut flush = stream.alloc_zeros::<bf16>(count)?;
        let zeros = stream.alloc_zeros::<bf16>(count)?;
        let tile = vec![bf16::ONE; 512 * 1024];
        for offset in (0..count).step_by(tile.len()) {
            let n = tile.len().min(count - offset);
            stream.memcpy_htod(&tile[..n], &mut flush.slice_mut(offset..offset + n))?;
        }
        Ok(slot.insert(Self { flush, zeros }))
    }

    fn evict(&mut self, stream: &Arc<CudaStream>, residual: &CudaFunction) -> Result<()> {
        let count = self.flush.len();
        unsafe {
            stream
                .launch_builder(residual)
                .arg(&mut self.flush)
                .arg(&self.zeros)
                .arg(&(count as i32))
                .launch(grid(count.div_ceil(2048), 256))?;
        }
        Ok(())
    }
}

impl Environment {
    pub fn new(d: &Device, ops: &Ops, runtime: &Path, closure: Rc<Closure>) -> Result<Self> {
        ensure!(
            d.info.shared_bytes
                >= crate::backend::cuda::ops::linear::skinny_stage_bytes(16) as usize,
            "skinny GEMM requires 36864 bytes shared memory"
        );
        Ok(Self {
            key: d.key.clone(),
            ctx: d.ctx.clone(),
            stream: d.stream.clone(),
            residual: ops.residual.clone(),
            l2_bytes: d.info.l2_bytes,
            fp16: d.info.arch.fp16_stored_half(),
            runtime: runtime.to_path_buf(),
            closure,
        })
    }

    pub(in crate::backend::cuda) fn runtime(&self) -> &Path {
        &self.runtime
    }

    pub fn path(&self, shape: LinearShape) -> PathBuf {
        self.runtime.join(format!(
            "linear-v{}-m{}-o{}-i{}-{}.json",
            cache_schema(self.fp16),
            shape.rows,
            shape.output,
            shape.input,
            self.key.tag()
        ))
    }
    pub fn read(&self, shape: LinearShape) -> Result<LinearChoice> {
        let path = self.path(shape);
        ensure!(
            self.closure.access(&path)?,
            "missing linear cache {}",
            path.display()
        );
        let cache: Cache = serde_json::from_slice(&std::fs::read(&path)?)?;
        check(&cache, &self.key, shape, self.fp16)?;
        Ok(cache.choice)
    }
    pub fn load(
        &self,
        shape: LinearShape,
        algorithms: (&[LinearImpl], &mut Option<ColdL2>),
        launch: impl Fn(&LinearImpl, &mut CudaSlice<bf16>) -> Result<()>,
    ) -> Result<LinearChoice> {
        ensure!(
            self.stream.capture_status()?
                == sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE,
            "linear calibration must finish before Graph capture: {shape:?}"
        );
        let path = self.path(shape);
        let (cache, hit) = if self.closure.access(&path)? {
            let cache: Cache = serde_json::from_slice(&std::fs::read(&path)?)?;
            check(&cache, &self.key, shape, self.fp16)?;
            (cache, true)
        } else {
            let cache = self.measure(shape, algorithms, launch)?;
            check(&cache, &self.key, shape, self.fp16)?;
            crate::backend::cuda::calibrate::closure::write_cache(&path, &cache)?;
            (cache, false)
        };
        eprintln!(
            "{}",
            serde_json::json!({"backend_setup":{"linear":{
            "shape":shape,"selection":cache.choice,"cached":hit,"calibration":cache,
            "path":path,"method":"single-op CUDA Graph; cold L2 outside timed events"}}})
        );
        Ok(cache.choice)
    }

    fn poison(&self, out: &mut CudaSlice<bf16>) -> Result<()> {
        use cudarc::driver::{DevicePtrMut, result};
        let bytes = out.len() * size_of::<bf16>();
        let (ptr, _guard) = out.device_ptr_mut(&self.stream);
        unsafe {
            result::memset_d8_async(ptr, 0xff, bytes, self.stream.cu_stream())?;
        }
        Ok(())
    }

    fn measure(
        &self,
        shape: LinearShape,
        (algorithms, scratch): (&[LinearImpl], &mut Option<ColdL2>),
        launch: impl Fn(&LinearImpl, &mut CudaSlice<bf16>) -> Result<()>,
    ) -> Result<Cache> {
        self.closure.measurement()?;
        let started = Instant::now();
        let s = &self.stream;
        let mut out = s.alloc_zeros::<bf16>(shape.rows * shape.output)?;
        let reference_impl = algorithms
            .first()
            .context("no linear algorithm candidates")?;
        self.poison(&mut out)?;
        launch(reference_impl, &mut out)?;
        let reference = s.clone_dtoh(&out)?;
        let bound = rounding_bound(shape.input, self.fp16);
        let qualify = |implementation: &LinearImpl, out: &CudaSlice<bf16>| -> Result<f64> {
            let actual = s.clone_dtoh(out)?;
            let candidate = relative_error(&reference, &actual, self.fp16)
                .with_context(|| format!("linear calibration {implementation:?} {shape:?}"))?;
            ensure!(
                candidate <= bound,
                "{implementation:?} calibration rel_rmse={candidate} exceeds {bound} for {shape:?}"
            );
            Ok(candidate)
        };
        let mut rel_rmse = 0.0f64;
        for implementation in algorithms
            .iter()
            .skip(1)
            .cloned()
            .chain([LinearImpl::Skinny])
        {
            self.poison(&mut out)?;
            launch(&implementation, &mut out)?;
            rel_rmse = rel_rmse.max(qualify(&implementation, &out)?);
        }
        let scratch = ColdL2::prepare(scratch, s, self.l2_bytes)?;
        let begin = self
            .ctx
            .new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        let end = self
            .ctx
            .new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        let mut trials = Vec::new();
        let candidates: Vec<LinearImpl> = algorithms
            .iter()
            .cloned()
            .chain([LinearImpl::Skinny])
            .collect();
        for implementation in candidates {
            launch(&implementation, &mut out)?;
            s.synchronize()?;
            s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let launched = launch(&implementation, &mut out);
            let captured = crate::backend::cuda::ops::linear::skinny_fault::end_capture(
                s.clone(),
                sys::CUgraphInstantiate_flags(0),
            );
            launched?;
            let graph = captured?.context("empty linear candidate Graph")?;
            graph.upload()?;
            self.poison(&mut out)?;
            graph.launch()?;
            rel_rmse = rel_rmse.max(qualify(&implementation, &out)?);
            let timer = Instant::now();
            let mut samples = Vec::new();
            while timer.elapsed() < Duration::from_millis(20) || samples.len() < 12 {
                scratch.evict(s, &self.residual)?;
                begin.record(s)?;
                graph.launch()?;
                end.record(s)?;
                end.synchronize()?;
                samples.push(begin.elapsed_ms(&end)? as f64 * 1000.0);
            }
            trials.push(Trial {
                implementation,
                samples: samples.len(),
                median_us: calibrate::percentile("linear_calibrate.samples.median", &samples, 0.5)?,
                p10_us: calibrate::percentile("linear_calibrate.samples.p10", &samples, 0.1)?,
                p90_us: calibrate::percentile("linear_calibrate.samples.p90", &samples, 0.9)?,
            });
        }
        let best = best(&trials)?;
        Ok(Cache {
            schema: cache_schema(self.fp16),
            choice: LinearChoice {
                shape,
                key: self.key.clone(),
                implementation: best.implementation.clone(),
                median_us: best.median_us,
            },
            trials,
            rel_rmse,
            wall_ms: started.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

fn best(trials: &[Trial]) -> Result<&Trial> {
    trials
        .iter()
        .min_by(|a, b| {
            a.median_us
                .total_cmp(&b.median_us)
                .then(a.p90_us.total_cmp(&b.p90_us))
        })
        .context("empty linear candidate measurements")
}

fn check(cache: &Cache, key: &CacheKey, shape: LinearShape, fp16: bool) -> Result<()> {
    ensure!(
        cache.schema == cache_schema(fp16)
            && cache.choice.key == *key
            && cache.choice.shape == shape,
        "linear cache identity mismatch"
    );
    let lt: Vec<_> = cache
        .trials
        .iter()
        .filter_map(|t| match t.implementation {
            LinearImpl::CublasLt(identity) => Some(identity),
            _ => None,
        })
        .collect();
    let unique: std::collections::BTreeSet<_> = lt.iter().collect();
    let cublas = cache
        .trials
        .iter()
        .filter(|t| t.implementation == LinearImpl::Cublas)
        .count();
    let native_count = if shape.rows == 1 {
        ensure!(
            cublas == 1 && lt.is_empty(),
            "single-row cache requires cuBLAS"
        );
        1
    } else {
        ensure!(
            cublas == 0
                && !lt.is_empty()
                && lt.len() <= crate::backend::cuda::ops::blas::LT_CANDIDATES as usize
                && unique.len() == lt.len()
                && lt.iter().all(|a| a.id >= 0
                    && a.tile >= 0
                    && a.split_k >= 0
                    && a.reduction >= 0
                    && a.swizzle >= 0
                    && a.custom >= 0
                    && a.stages >= 0),
            "linear cache Lt candidate identity mismatch"
        );
        lt.len()
    };
    ensure!(
        cache
            .trials
            .iter()
            .filter(|t| t.implementation == LinearImpl::Skinny)
            .count()
            == 1
            && cache.trials.len() == native_count + 1,
        "linear cache candidate list mismatch"
    );
    ensure!(
        cache.wall_ms.is_finite()
            && cache.wall_ms > 0.0
            && cache.rel_rmse.is_finite()
            && cache.rel_rmse <= rounding_bound(shape.input, fp16)
            && cache.rel_rmse >= 0.0
            && cache.trials.iter().all(|t| t.samples >= 12
                && t.median_us.is_finite()
                && t.median_us > 0.0
                && t.p90_us.is_finite()
                && t.p90_us >= t.median_us
                && t.p10_us.is_finite()
                && t.p10_us > 0.0
                && t.p10_us <= t.median_us),
        "invalid linear calibration measurements"
    );
    let best = best(&cache.trials)?;
    ensure!(
        cache.choice.implementation == best.implementation
            && cache.choice.median_us == best.median_us,
        "linear cache winner mismatch"
    );
    Ok(())
}

#[cfg(test)]
mod tests;
