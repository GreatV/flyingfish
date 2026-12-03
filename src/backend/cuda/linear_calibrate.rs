use super::{
    Device, bf16_chain_bound, calibrate,
    closure::Closure,
    ops::{Ops, grid},
};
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

pub(super) fn stimulus(n: usize, seed: u32, fp16: bool) -> Vec<bf16> {
    if fp16 {
        super::random_values(n, seed)
            .map(|x| bf16::from_bits(half::f16::from_f32(x).to_bits()))
            .collect()
    } else {
        super::random(n, seed)
    }
}

fn cache_schema(fp16: bool) -> u32 {
    4 + u32::from(fp16)
}

fn rounding_bound(input: usize, fp16: bool) -> f64 {
    if fp16 {
        2.0 * (2f64.powi(-11) + super::gamma(input, 2f64.powi(-24)))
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

pub(super) fn supports(shape: LinearShape) -> bool {
    shape.rows > 0
        && shape.rows <= 16
        && shape.output > 0
        && shape.input > 0
        && shape.input.is_multiple_of(256)
}

pub(super) fn check_extent(shape: LinearShape, weights: usize, inputs: usize) -> Result<()> {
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

pub(super) struct Environment {
    pub key: CacheKey,
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    residual: CudaFunction,
    l2_bytes: usize,
    fp16: bool,
    runtime: PathBuf,
    closure: Rc<Closure>,
}

pub(super) struct ColdL2 {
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
            d.info.shared_bytes >= super::linear::skinny_stage_bytes(16) as usize,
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

    pub(super) fn runtime(&self) -> &Path {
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
            super::closure::write_cache(&path, &cache)?;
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
            let captured = crate::backend::cuda::skinny_fault::end_capture(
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
                && lt.len() <= super::blas::LT_CANDIDATES as usize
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
mod tests {
    use super::*;

    #[test]
    fn calibration_decodes_the_stored_half() -> Result<()> {
        for bits in [0x7c00, 0xfc00] {
            let pair = [bf16::from_bits(bits)];
            assert_eq!(relative_error(&pair, &pair, false)?, 0.0);
            assert!(relative_error(&pair, &pair, true).is_err());
        }
        for bits in [0x7bff, 0xfbff] {
            let value = [bf16::from_bits(bits)];
            assert_eq!(relative_error(&value, &value, true)?, 0.0);
        }
        let one = [bf16::from_bits(0x3c00)];
        let twice = [bf16::from_bits(0x4000)];
        assert_eq!(relative_error(&one, &twice, true)?, 1.0);
        assert_eq!(relative_error(&one, &twice, false)?, 255.0);
        let raw = super::super::random_values(257, 1);
        let fp16 = stimulus(257, 1, true);
        let bf16 = stimulus(257, 1, false);
        assert!(raw.zip(fp16).zip(bf16).all(|((x, a), b)| {
            a.to_bits() == half::f16::from_f32(x).to_bits() && b == half::bf16::from_f32(x)
        }));
        Ok(())
    }

    #[test]
    #[ignore = "CUDA correctness window and an empty runtime directory"]
    fn native_and_skinny_stored_half_gpu() -> Result<()> {
        use super::super::blas::Blas;
        use std::collections::BTreeSet;
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let device = Device::new(0)?;
        let ops = Ops::new(&device.ctx)?;
        device.finish_upload()?;
        let stream = &device.stream;
        let fp16 = device.info.arch.fp16_stored_half();
        let runtime = PathBuf::from(
            std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("runtime directory required")?,
        );
        ensure!(
            runtime.read_dir()?.next().is_none(),
            "empty runtime required"
        );
        let (output, input) = (1024, 2048);
        let select = |o: usize| (29 * o + 7) % input;
        let mut weights = vec![bf16::ZERO; output * input];
        for o in 0..output {
            weights[o * input + select(o)] = if fp16 {
                bf16::from_bits(0x3c00)
            } else {
                bf16::ONE
            };
        }
        let w = stream.clone_htod(&weights)?;
        for rows in [1, 2, 16] {
            let shape = LinearShape {
                rows,
                output,
                input,
            };
            let mut blas = Blas::new(
                &device,
                &ops,
                &runtime,
                Rc::new(Closure::new(false, "stored half gate".into())),
            )?;
            let native = if rows == 1 {
                LinearImpl::Cublas
            } else {
                blas.bind_row_family(shape)?;
                blas.prepare_row_family(shape)?;
                LinearImpl::CublasLt(blas.row_family_identity(shape)?)
            };
            let values = stimulus(rows * input, 1, fp16);
            let expected: Vec<_> = values
                .chunks_exact(input)
                .flat_map(|row| (0..output).map(move |o| row[select(o)]))
                .collect();
            let x = stream.clone_htod(&values)?;
            let mut y = stream.alloc_zeros(rows * output)?;
            for winner in [native.clone(), LinearImpl::Skinny] {
                let trials = [native.clone(), LinearImpl::Skinny]
                    .into_iter()
                    .map(|implementation| {
                        let median = if implementation == winner { 1.0 } else { 2.0 };
                        Trial {
                            implementation,
                            samples: 12,
                            median_us: median,
                            p10_us: median,
                            p90_us: median,
                        }
                    })
                    .collect();
                let cache = Cache {
                    schema: cache_schema(fp16),
                    choice: LinearChoice {
                        shape,
                        key: device.key.clone(),
                        implementation: winner.clone(),
                        median_us: 1.0,
                    },
                    trials,
                    rel_rmse: 0.0,
                    wall_ms: 1.0,
                };
                super::super::closure::write_cache(&blas.choice_path(shape), &cache)?;
                blas.load_choices(&BTreeSet::from([shape]))?;
                blas.linear(&w, &x.slice(..), &mut y.slice_mut(..), rows, output, input)?;
                let actual = stream.clone_dtoh(&y)?;
                ensure!(
                    relative_error(&expected, &actual, fp16)? == 0.0,
                    "stored-half calibration {shape:?} {winner:?}"
                );
            }
        }
        println!(
            "PASS linear_calibration_stored_half fp16={fp16} rows=1,2,16 weight=1024x2048 arms=6 error=0"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires a GPU window"]
    fn partial_linear_writers_fail_before_timing_gpu() -> Result<()> {
        ensure!(std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"));
        let d = Device::new(0)?;
        let ops = Ops::new(&d.ctx)?;
        let env = Environment::new(
            &d,
            &ops,
            Path::new("."),
            Rc::new(Closure::new(true, "output coverage".into())),
        )?;
        let shape = LinearShape {
            rows: 8,
            output: 2048,
            input: 256,
        };
        let s = &d.stream;
        let source = s.clone_htod(&vec![bf16::ONE; shape.rows * shape.output])?;
        d.finish_upload()?;
        let mut scratch = None;
        for graph_only in [false, true] {
            let trial = (&[LinearImpl::Cublas][..], &mut scratch);
            let result = env.measure(shape, trial, |implementation, out| {
                let captured = s.capture_status()?
                    != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
                let omit = if graph_only {
                    captured
                } else {
                    *implementation == LinearImpl::Skinny
                };
                let n = if omit {
                    out.len() - shape.output
                } else {
                    out.len()
                };
                s.memcpy_dtod(&source.slice(..n), &mut out.slice_mut(..n))?;
                Ok(())
            });
            let cause = result.err().context("partial linear writer passed")?;
            ensure!(
                cause
                    .root_cause()
                    .to_string()
                    .contains("nonfinite linear calibration output"),
                "{cause:#}"
            );
        }
        Ok(())
    }

    #[test]
    fn cache_rejects_stale_identity_and_wrong_winner() {
        let valid = LinearShape {
            rows: 1,
            output: 2048,
            input: 10240,
        };
        check_extent(valid, 2048 * 10240, 10240).unwrap();
        assert!(
            check_extent(
                LinearShape {
                    input: 86016,
                    ..valid
                },
                2048 * 10240,
                86016
            )
            .is_err()
        );
        assert!(check_extent(valid, 2048 * 10240 - 1, 10240).is_err());
        assert!(check_extent(valid, 2048 * 10240, 10239).is_err());
        let key = CacheKey {
            device_uuid: "device".into(),
            driver_version: "driver".into(),
            binary_version: "binary".into(),
            cublaslt_version: 130201,
        };
        let shape = LinearShape {
            rows: 8,
            output: 2048,
            input: 2048,
        };
        let identities = [0, 1].map(|id| {
            LinearImpl::CublasLt(crate::backend::setup::LtAlgorithm {
                id,
                tile: 20,
                split_k: 1,
                reduction: 0,
                swizzle: 0,
                custom: 0,
                stages: 16,
                inner: 0,
                cluster: 0,
            })
        });
        let mut cache = Cache {
            schema: cache_schema(false),
            choice: LinearChoice {
                shape,
                key: key.clone(),
                implementation: LinearImpl::Skinny,
                median_us: 10.0,
            },
            trials: vec![
                Trial {
                    implementation: identities[0].clone(),
                    samples: 12,
                    median_us: 20.0,
                    p10_us: 18.0,
                    p90_us: 22.0,
                },
                Trial {
                    implementation: identities[1].clone(),
                    samples: 12,
                    median_us: 21.0,
                    p10_us: 19.0,
                    p90_us: 23.0,
                },
                Trial {
                    implementation: LinearImpl::Skinny,
                    samples: 12,
                    median_us: 10.0,
                    p10_us: 9.0,
                    p90_us: 11.0,
                },
            ],
            rel_rmse: 0.003,
            wall_ms: 50.0,
        };
        check(&cache, &key, shape, false).unwrap();
        assert!(check(&cache, &key, shape, true).is_err());
        cache.schema = cache_schema(true);
        assert!(check(&cache, &key, shape, true).is_err());
        cache.rel_rmse = 0.0;
        check(&cache, &key, shape, true).unwrap();
        cache.schema = cache_schema(false);
        let elapsed = cache.wall_ms;
        for invalid in [-1.0, 0.0, f64::NAN, f64::INFINITY] {
            cache.wall_ms = invalid;
            assert!(check(&cache, &key, shape, false).is_err());
        }
        cache.wall_ms = elapsed;
        let old = cache.trials[0].p10_us;
        cache.trials[0].p10_us = cache.trials[0].median_us + 1.0;
        assert!(check(&cache, &key, shape, false).is_err());
        cache.trials[0].p10_us = cache.trials[0].median_us;
        check(&cache, &key, shape, false).unwrap();
        cache.trials[0].p10_us = old;
        let mut stale = key.clone();
        stale.cublaslt_version += 1;
        assert!(check(&cache, &stale, shape, false).is_err());
        stale = key.clone();
        stale.driver_version = "new driver".into();
        assert!(
            check(&cache, &stale, shape, false)
                .unwrap_err()
                .to_string()
                .contains("identity")
        );
        cache.choice.implementation = identities[0].clone();
        assert!(
            check(&cache, &key, shape, false)
                .unwrap_err()
                .to_string()
                .contains("winner")
        );
        cache.choice.implementation = LinearImpl::Skinny;
        cache.trials[1].median_us = f64::NAN;
        assert!(
            check(&cache, &key, shape, false)
                .unwrap_err()
                .to_string()
                .contains("measurements")
        );
    }

    #[test]
    #[ignore = "GPU required for cold L2 scratch"]
    fn calibration_scratch_gpu() -> Result<()> {
        use cudarc::driver::DevicePtr;
        let device = Device::new(0)?;
        let ops = Ops::new(&device.ctx)?;
        let stream = &device.stream;
        let count = device.info.l2_bytes.max(1024 * 1024);
        let mut group = None;
        let mut previous = None;
        for (label, samples) in [(c"linear.l2.first", 2), (c"linear.l2.reuse", 3)] {
            let _range = super::super::profile::Range::new(true, label);
            let buffers = ColdL2::prepare(&mut group, stream, device.info.l2_bytes)?;
            let pointers = (
                buffers.flush.device_ptr(stream).0,
                buffers.zeros.device_ptr(stream).0,
            );
            ensure!(
                pointers.0 != pointers.1
                    && buffers.flush.len() == count
                    && buffers.zeros.len() == count,
                "invalid L2 scratch"
            );
            if let Some(old) = previous {
                ensure!(
                    old == pointers,
                    "cold shapes did not reuse both allocations"
                );
            }
            previous = Some(pointers);
            for _ in 0..samples {
                buffers.evict(stream, &ops.residual)?;
            }
            stream.synchronize()?;
            for i in [0, 512 * 1024 - 1, 512 * 1024, count - 1] {
                ensure!(
                    stream.clone_dtoh(&buffers.flush.slice(i..i + 1))?[0].to_bits()
                        == bf16::ONE.to_bits(),
                    "eviction changed seeded value"
                );
                ensure!(
                    stream.clone_dtoh(&buffers.zeros.slice(i..i + 1))?[0].to_bits() == 0,
                    "eviction changed zero operand"
                );
            }
        }
        {
            let _range = super::super::profile::Range::new(true, c"linear.l2.release");
            drop(group);
            stream.synchronize()?;
        }
        println!(
            "PASS calibration_scratch elements={count} seed_bytes={} device_bytes={} evictions=5",
            count * 2,
            count * 4
        );
        Ok(())
    }
}
