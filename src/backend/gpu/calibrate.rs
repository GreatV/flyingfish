pub(in crate::backend::gpu) mod closure;
#[cfg(feature = "cuda")]
pub mod multi;
use crate::backend::cpu::expert_ffn::Form;
use crate::backend::gpu::Device;
#[cfg(feature = "rocm")]
use crate::backend::gpu::DevicePtr;
#[cfg(feature = "cuda")]
use crate::backend::gpu::ops::attention::decode::Attention;
#[cfg(feature = "cuda")]
use crate::backend::gpu::ops::common::Ops;
#[cfg(feature = "cuda")]
use crate::backend::gpu::ops::common::grid;
#[cfg(feature = "cuda")]
use crate::backend::setup::ATTENTION_LENGTHS;
#[cfg(feature = "cuda")]
use crate::backend::setup::AttentionPlan;
use crate::backend::setup::CacheKey;
#[cfg(feature = "cuda")]
use crate::backend::setup::Selection;
#[cfg(feature = "cuda")]
use crate::backend::setup::attention_bucket;
#[cfg(feature = "cuda")]
use crate::backend::setup::attention_chunks;
#[cfg(feature = "cuda")]
use crate::backend::setup::attention_lengths;
#[cfg(feature = "cuda")]
use crate::model_spec::config::Config;
use anyhow::{Context, Result, ensure};
#[cfg(feature = "cuda")]
use cudarc::driver::{DevicePtr, PushKernelArg, sys};
#[cfg(feature = "cuda")]
use half::bf16;
use serde::{Deserialize, Serialize};
#[cfg(feature = "cuda")]
use std::time::Duration;
use std::{collections::hash_map::DefaultHasher, fs::File, hash::Hasher, io::Read, sync::OnceLock};

use std::{
    path::{Path, PathBuf},
    time::Instant,
};

#[cfg(feature = "cuda")]
const LENGTHS: [usize; 5] = ATTENTION_LENGTHS;

#[derive(Clone, Serialize, Deserialize)]
#[cfg(feature = "cuda")]
struct Trial {
    length: usize,
    plan: AttentionPlan,
    samples: usize,
    median_us: f64,
    p10_us: f64,
    p90_us: f64,
    wall_ms: f64,
    max_abs_error: f64,
    evaluation_lengths: [usize; 4],
}

#[derive(Serialize, Deserialize)]
#[cfg(feature = "cuda")]
struct Occupancy {
    plan: AttentionPlan,
    blocks: usize,
    active_per_sm: usize,
}

#[cfg(feature = "cuda")]
impl Occupancy {
    #[cfg(test)]
    fn fits(&self, sms: usize) -> bool {
        self.blocks <= sms.saturating_mul(self.active_per_sm)
    }

    fn waves(&self, sms: usize) -> usize {
        let capacity = sms.saturating_mul(self.active_per_sm);
        if capacity == 0 {
            usize::MAX
        } else {
            self.blocks.div_ceil(capacity)
        }
    }
}

#[cfg(feature = "cuda")]
fn eligible_wave_limit(records: &[Occupancy], sms: usize) -> usize {
    records
        .iter()
        .map(|record| record.waves(sms))
        .min()
        .unwrap_or(1)
        .max(1)
}

// Decode phase 1 packs q_heads_per_block query heads onto one KV head; qpack must
// divide the GQA ratio. GQA divisible by 4 keeps the [2, 4] lattice unchanged.
#[cfg(feature = "cuda")]
fn qpack_candidates(gqa: usize) -> Vec<usize> {
    let candidates: Vec<usize> = [2, 4]
        .into_iter()
        .filter(|q| gqa.is_multiple_of(*q))
        .collect();
    if candidates.is_empty() {
        vec![1]
    } else {
        candidates
    }
}

#[cfg(feature = "cuda")]
fn plans(bucket: usize, gqa: usize) -> Vec<AttentionPlan> {
    let mut plans = Vec::new();
    for &chunk in attention_chunks(bucket) {
        for qpack in qpack_candidates(gqa) {
            for threads in [128, 256] {
                for merge_threads in [256, 512] {
                    plans.push(AttentionPlan {
                        chunk,
                        qpack,
                        threads,
                        merge_threads,
                    });
                }
            }
        }
    }
    plans
}

#[derive(Serialize, Deserialize)]
#[cfg(feature = "cuda")]
struct Cache {
    schema: u32,
    key: CacheKey,
    heads: [usize; 3],
    winner: AttentionPlan,
    bucket: usize,
    capacity: usize,
    lengths: [usize; 5],
    trials: Vec<Trial>,
    sms: usize,
    phase1: Vec<Occupancy>,
    wall_ms: f64,
}

#[derive(Serialize)]
#[cfg(feature = "cuda")]
pub struct Calibrated {
    cache: Cache,
    hit: bool,
    path: PathBuf,
}

#[cfg(feature = "cuda")]
impl Calibrated {
    pub fn choose(&self, capacity: usize) -> Result<(AttentionPlan, Selection)> {
        let bucket = attention_bucket(capacity)?;
        ensure!(
            self.cache.bucket == bucket && self.cache.capacity == capacity,
            "decode calibration bucket does not match capacity"
        );
        eprintln!(
            "{}",
            serde_json::json!({"attention_calibration_selection":{"capacity":capacity,"bucket":bucket,"measured_length":self.cache.trials[0].length,"plan":self.cache.winner}})
        );
        Ok((
            self.cache.winner,
            Selection::Calibrated {
                key: self.cache.key.clone(),
                cached: self.hit,
            },
        ))
    }
}

#[cfg(feature = "cuda")]
pub use closure::runtime_dir;

#[cfg(feature = "cuda")]
fn driver_release(text: &str) -> Result<String> {
    text.lines()
        .find_map(|line| line.strip_prefix("NVRM version:"))
        .and_then(|line| {
            line.split_whitespace().find(|part| {
                let pieces: Vec<_> = part.split('.').collect();
                matches!(pieces.len(), 2 | 3)
                    && pieces
                        .iter()
                        .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
            })
        })
        .map(str::to_owned)
        .context("NVRM version line has no NVIDIA driver release")
}

pub(in crate::backend::gpu) fn binary_key() -> Result<&'static str> {
    static BINARY: OnceLock<std::result::Result<String, String>> = OnceLock::new();
    let binary_version = BINARY
        .get_or_init(|| {
            (|| -> Result<String> {
                let mut file = File::open(std::env::current_exe()?)?;
                let mut hash = DefaultHasher::new();
                let mut buffer = [0u8; 65536];
                loop {
                    let count = file.read(&mut buffer)?;
                    if count == 0 {
                        break;
                    }
                    hash.write(&buffer[..count]);
                }
                Ok(format!("hash64-{:016x}", hash.finish()))
            })()
            .map_err(|error| format!("{error:#}"))
        })
        .as_ref()
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok(binary_version)
}

#[cfg(feature = "cuda")]
pub(in crate::backend::gpu) fn key(ctx: &cudarc::driver::CudaContext) -> Result<CacheKey> {
    static DRIVER: OnceLock<std::result::Result<String, String>> = OnceLock::new();
    let version = DRIVER
        .get_or_init(|| {
            std::fs::read_to_string("/proc/driver/nvidia/version")
                .context("read NVIDIA kernel-module release")
                .and_then(|text| driver_release(&text))
                .map_err(|error| format!("{error:#}"))
        })
        .as_ref()
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    let bytes = ctx.uuid()?.bytes;
    let hex: Vec<String> = bytes
        .iter()
        .map(|&v| format!("{:02x}", v.to_ne_bytes()[0]))
        .collect();
    let uuid = format!(
        "GPU-{}-{}-{}-{}-{}",
        hex[0..4].concat(),
        hex[4..6].concat(),
        hex[6..8].concat(),
        hex[8..10].concat(),
        hex[10..16].concat()
    );
    let cublaslt_version = unsafe { cudarc::cublaslt::sys::cublasLtGetVersion() };
    ensure!(
        cublaslt_version > 0,
        "cuBLASLt returned an invalid library version"
    );
    Ok(CacheKey {
        device_uuid: uuid,
        driver_version: version.clone(),
        binary_version: binary_key()?.to_owned(),
        cublaslt_version,
    })
}

#[cfg(feature = "cuda")]
fn cmp_trial(a: &Trial, b: &Trial) -> std::cmp::Ordering {
    a.median_us
        .total_cmp(&b.median_us)
        .then_with(|| a.p90_us.total_cmp(&b.p90_us))
        .then_with(|| (usize::MAX - a.plan.chunk).cmp(&(usize::MAX - b.plan.chunk)))
}

/// `[q_heads, kv_heads, kv_dim]` of an attention calibration: every count positive, and `q_heads` and `kv_dim`
/// whole multiples of `kv_heads`.
#[cfg(feature = "cuda")]
pub(in crate::backend::gpu) fn check_head_geometry(heads: [usize; 3]) -> Result<()> {
    let [q_heads, kv_heads, kv_dim] = heads;
    ensure!(
        q_heads > 0
            && kv_heads > 0
            && kv_dim > 0
            && q_heads.is_multiple_of(kv_heads)
            && kv_dim.is_multiple_of(kv_heads),
        "invalid attention calibration head geometry {heads:?}"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn check(cache: &Cache, key: &CacheKey, capacity: usize, heads: [usize; 3]) -> Result<()> {
    check_head_geometry(heads)?;
    let [q_heads, kv_heads, _] = heads;
    let gqa = q_heads / kv_heads;
    let bucket = attention_bucket(capacity)?;
    let evaluation_lengths = attention_lengths(capacity, 0)?;
    let expected = plans(bucket, gqa);
    let filtered = bucket >= 3;
    ensure!(
        cache.schema == 4
            && cache.heads == heads
            && cache.capacity == capacity
            && cache.lengths == LENGTHS
            && cache.key == *key
            && bucket < LENGTHS.len()
            && cache.bucket == bucket
            && cache.sms > 0,
        "invalid attention calibration cache identity"
    );
    ensure!(
        cache.phase1.len() == if filtered { expected.len() } else { 0 },
        "invalid phase1 occupancy lattice"
    );
    let length = &evaluation_lengths[0];
    let trials: Vec<_> = cache
        .trials
        .iter()
        .filter(|t| t.length == *length)
        .collect();
    ensure!(
        trials.len() == cache.trials.len(),
        "cache contains another length bucket"
    );
    if filtered {
        for plan in &expected {
            let records: Vec<_> = cache.phase1.iter().filter(|o| o.plan == *plan).collect();
            ensure!(records.len() == 1, "missing or duplicate phase1 occupancy");
            let o = records[0];
            ensure!(
                o.blocks == capacity.div_ceil(plan.chunk) * (q_heads / plan.qpack)
                    && o.active_per_sm > 0,
                "invalid phase1 occupancy record"
            );
        }
    }
    let wave_limit = if filtered {
        eligible_wave_limit(&cache.phase1, cache.sms)
    } else {
        1
    };
    let mut timed = 0;
    for plan in &expected {
        let eligible = if filtered {
            let o = cache
                .phase1
                .iter()
                .find(|o| o.plan == *plan)
                .context("missing or duplicate phase1 occupancy")?;
            o.waves(cache.sms) <= wave_limit
        } else {
            true
        };
        ensure!(
            trials.iter().filter(|t| t.plan == *plan).count() == usize::from(eligible),
            "attention candidate timing/filter lattice mismatch"
        );
        timed += usize::from(eligible);
    }
    ensure!(
        cache.trials.len() == timed,
        "unknown attention calibration candidate"
    );
    ensure!(
        trials.iter().all(|t| t.samples > 0
            && t.median_us.is_finite()
            && t.median_us > 0.0
            && t.p10_us.is_finite()
            && t.p10_us > 0.0
            && t.p90_us.is_finite()
            && t.p90_us > 0.0
            && t.evaluation_lengths == evaluation_lengths),
        "invalid calibration sample"
    );
    let best = trials
        .into_iter()
        .min_by(|a, b| cmp_trial(a, b))
        .context("empty calibration bucket")?;
    ensure!(
        cache.winner == best.plan,
        "cache winner is not the measured minimum"
    );
    Ok(())
}

/// `[q_heads, kv_heads, kv_dim]`: the head geometry a calibration cache is measured on.
#[cfg(feature = "cuda")]
pub(in crate::backend::gpu) fn head_geometry(c: &Config) -> [usize; 3] {
    [c.num_attention_heads, c.num_key_value_heads, c.kv_dim()]
}

#[cfg(feature = "cuda")]
pub(in crate::backend::gpu) fn cache_path(
    dir: &Path,
    key: &CacheKey,
    bucket: usize,
    capacity: usize,
    [q_heads, kv_heads, kv_dim]: [usize; 3],
) -> PathBuf {
    dir.join(format!(
        "attention-long-v4-b{bucket}-c{capacity}-q{q_heads}-kv{kv_heads}-d{kv_dim}-{}.json",
        key.tag()
    ))
}

#[cfg(feature = "cuda")]
pub(in crate::backend::gpu) fn load(
    d: &Device,
    ops: &Ops,
    c: &Config,
    dir: &Path,
    capacity: usize,
    closure: &crate::backend::gpu::calibrate::closure::Closure,
) -> Result<Calibrated> {
    let bucket = attention_bucket(capacity)?;
    crate::backend::setup::check_decode_attention_shape(c, 1)?;
    let heads = head_geometry(c);
    let key = d.key.clone();
    let path = cache_path(dir, &key, bucket, capacity, heads);
    let (cache, hit) = if closure.access(&path)? {
        let cache: Cache = serde_json::from_slice(&std::fs::read(&path)?)
            .with_context(|| format!("read calibration cache {}", path.display()))?;
        ensure!(cache.sms == d.info.sms, "attention cache SM count mismatch");
        check(&cache, &key, capacity, heads)?;
        (cache, true)
    } else {
        eprintln!(
            "{}",
            serde_json::json!({"attention_calibration_cache":{"schema":4,"heads":heads,"lengths":LENGTHS,"bucket":bucket,"capacity":capacity,"path":path,"cached":false,"action":"measure requested bucket"}})
        );
        let cache =
            measure(d, ops, c, key, capacity, closure).context("measure attention candidates")?;
        check(&cache, &cache.key, capacity, heads)?;
        crate::backend::gpu::calibrate::closure::write_cache(&path, &cache)?;
        (cache, false)
    };
    Ok(Calibrated { cache, hit, path })
}

#[cfg(feature = "cuda")]
pub(in crate::backend::gpu) fn load_recorded(
    d: &Device,
    dir: &Path,
    capacity: usize,
    heads: [usize; 3],
) -> Result<Calibrated> {
    let bucket = attention_bucket(capacity)?;
    let key = d.key.clone();
    let path = cache_path(dir, &key, bucket, capacity, heads);
    let cache: Cache = serde_json::from_slice(&std::fs::read(&path)?)
        .with_context(|| format!("read calibration cache {}", path.display()))?;
    ensure!(cache.sms == d.info.sms, "attention cache SM count mismatch");
    check(&cache, &key, capacity, heads)?;
    Ok(Calibrated {
        cache,
        hit: true,
        path,
    })
}

pub(in crate::backend::gpu) use crate::numerics::verify::percentile;

#[cfg(feature = "cuda")]
fn sorted_percentile(cell: &str, sorted: &[f64], q: f64) -> Result<f64> {
    ensure!(!sorted.is_empty(), "Runner FAIL {cell}: empty percentile");
    ensure!(
        q.is_finite() && (0.0..=1.0).contains(&q),
        "Runner FAIL {cell}: invalid percentile q={q}"
    );
    let index = q * (sorted.len() - 1) as f64;
    let lo = sorted[index.floor() as usize];
    let hi = sorted[index.ceil() as usize];
    let value = if lo == hi {
        lo
    } else {
        lo + (hi - lo) * (index - index.floor())
    };
    ensure!(
        value.is_finite(),
        "Runner FAIL {cell}: non-finite percentile result"
    );
    Ok(value)
}

/// Uniform-attention max |actual − expected| and max error / bound over elements.
/// Bound: a + half_ulp_bf16(|expected| + a), a = γ_{chunk + ⌈keys/chunk⌉}(2^-23)·max|V| for the
/// split-KV sums of at most `chunk` and ⌈keys/chunk⌉ FP32 terms, the reciprocal and the product.
#[cfg(feature = "cuda")]
pub(in crate::backend::gpu) fn uniform_attention_error(
    c: &Config,
    actual: impl Iterator<Item = f32>,
    expected: &[f64],
    chunk: usize,
    keys: usize,
    v_max: f64,
) -> (f64, f64) {
    let accumulation =
        crate::backend::gpu::gamma(chunk + keys.div_ceil(chunk), 2f64.powi(-23)) * v_max;
    actual
        .enumerate()
        .map(|(i, v)| {
            let width = c.num_attention_heads * c.head_dim;
            let row = i / width;
            let head = (i % width) / c.head_dim;
            let kv_head = head / (c.num_attention_heads / c.num_key_value_heads);
            let e = expected[row * c.kv_dim() + kv_head * c.head_dim + i % c.head_dim];
            let error = (f64::from(v) - e).abs();
            (
                error,
                error
                    / (accumulation
                        + crate::numerics::verify::bf16_half_ulp(e.abs() + accumulation)),
            )
        })
        .fold((0f64, 0f64), |(a, r), (e, q)| (a.max(e), r.max(q)))
}

#[cfg(feature = "cuda")]
use crate::backend::gpu::random;

#[cfg(feature = "cuda")]
fn measure(
    d: &Device,
    ops: &Ops,
    c: &Config,
    key: CacheKey,
    capacity: usize,
    closure: &crate::backend::gpu::calibrate::closure::Closure,
) -> Result<Cache> {
    let gqa = crate::backend::setup::check_decode_attention_shape(c, 1)?;
    let selected = attention_bucket(capacity)?;
    let evaluation_lengths = attention_lengths(capacity, 0)?;
    closure.measurement()?;
    let start = Instant::now();
    let s = &d.stream;
    let trial_ms = 30;
    let attention_width = c.num_attention_heads * c.head_dim;
    let mut q = s.alloc_zeros::<bf16>(attention_width)?;
    let zero_q = vec![bf16::ZERO; attention_width];
    let fp16_store = d.info.arch.fp16_stored_half();
    let queries = multi::fixture_words(random(attention_width, 4), fp16_store)?;
    let k = s.clone_htod(&multi::fixture_words(
        random(capacity * c.kv_dim(), 1),
        fp16_store,
    )?)?;
    let v_values = multi::fixture_words(random(capacity * c.kv_dim(), 2), fp16_store)?;
    let v_max = v_values
        .iter()
        .map(|&v| multi::fixture_value(v, fp16_store).abs() as f64)
        .fold(0f64, f64::max);
    let v = s.clone_htod(&v_values)?;
    let mut out = s.alloc_zeros::<bf16>(attention_width)?;
    let mut length = s.alloc_zeros::<i32>(1)?;
    let flush_count = d.info.l2_bytes.max(1024 * 1024);
    let mut flush = s.alloc_zeros::<bf16>(flush_count)?;
    let zeros = s.alloc_zeros::<bf16>(flush_count)?;
    let flush_tile = multi::fixture_words(random(512 * 1024, 3), fp16_store)?;
    let first = flush_tile.len().min(flush_count);
    s.memcpy_htod(&flush_tile[..first], &mut flush.slice_mut(0..first))?;
    if first < flush_count {
        use cudarc::driver::DevicePtrMut;
        d.ctx.bind_to_thread()?;
        let (base, _guard) = flush.device_ptr_mut(s);
        let mut filled = first;
        while filled < flush_count {
            let copy = filled.min(flush_count - filled);
            unsafe {
                sys::cuMemcpyDtoDAsync_v2(
                    base + (filled * std::mem::size_of::<bf16>()) as u64,
                    base,
                    copy * std::mem::size_of::<bf16>(),
                    s.cu_stream(),
                )
                .result()
                .context("replicate calibration L2 flush buffer")?;
            }
            filled += copy;
        }
    }
    let pairs: Vec<_> = (0..8)
        .map(|_| {
            Ok((
                d.ctx
                    .new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?,
                d.ctx
                    .new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?,
            ))
        })
        .collect::<Result<_>>()?;
    s.synchronize()?;
    let mut trials = Vec::new();
    let mut phase1 = Vec::new();
    let mut winner = None;
    let bucket = selected;
    let l = evaluation_lengths[0];
    {
        let mut expected = vec![0f64; c.kv_dim()];
        for kv_head in 0..c.num_key_value_heads {
            let mut sum = vec![0f64; c.head_dim];
            for row in 0..l {
                for (dim, value) in sum.iter_mut().enumerate() {
                    *value += multi::fixture_value(
                        v_values[(kv_head * capacity + row) * c.head_dim + dim],
                        fp16_store,
                    ) as f64;
                }
            }
            for (dim, value) in sum.iter().enumerate() {
                expected[kv_head * c.head_dim + dim] = *value / l as f64;
            }
        }
        let mut best = (f64::INFINITY, f64::INFINITY, usize::MAX);
        let candidate_plans = plans(bucket, gqa);
        if bucket >= 3 {
            for &plan in &candidate_plans {
                let attention = Attention::candidate(&d.ctx, s, c, capacity, plan, false)?;
                let record = Occupancy {
                    plan,
                    blocks: capacity.div_ceil(plan.chunk) * (c.num_attention_heads / plan.qpack),
                    active_per_sm: attention
                        .phase1_blocks_per_sm()
                        .context("query decode phase1 occupancy")?,
                };
                ensure!(record.active_per_sm > 0, "decode phase1 has zero occupancy");
                phase1.push(record);
            }
        }
        let wave_limit = if bucket >= 3 {
            eligible_wave_limit(&phase1, d.info.sms)
        } else {
            1
        };
        for (plan_index, plan) in candidate_plans.into_iter().enumerate() {
            let chunk = plan.chunk;
            if bucket >= 3 {
                let record = &phase1[plan_index];
                let waves = record.waves(d.info.sms);
                let timed = waves <= wave_limit;
                eprintln!(
                    "{}",
                    serde_json::json!({"phase1_calibration_filter":{"length":l,"plan":plan,"sms":d.info.sms,"blocks":record.blocks,"active_per_sm":record.active_per_sm,"waves":waves,"wave_limit":wave_limit,"timed":timed}})
                );
                if !timed {
                    continue;
                }
            }
            let mut attention = Attention::candidate(&d.ctx, s, c, capacity, plan, false)?;
            s.memcpy_htod(&zero_q, &mut q)?;
            attention.set_length(s, i32::try_from(l)?, &mut length)?;
            attention
                .run(s, &q, &k, &v, &mut out, &length)
                .context("warm attention candidate")?;
            s.synchronize()?;
            let actual = s.clone_dtoh(&out)?;
            ensure!(
                crate::format::tensors::first_nonfinite_half(&actual, fp16_store).is_none(),
                "nonfinite calibration output"
            );
            let (max_error, ratio) = uniform_attention_error(
                c,
                actual.iter().map(|&v| multi::fixture_value(v, fp16_store)),
                &expected,
                chunk,
                l,
                v_max,
            );
            ensure!(
                ratio <= 1.0,
                "calibration uniform-attention reference mismatch: max_error={max_error} error/bound={ratio}"
            );
            s.memcpy_htod(&queries, &mut q)?;
            s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let launch = attention.run(s, &q, &k, &v, &mut out, &length);
            let graph = s.end_capture(sys::CUgraphInstantiate_flags(0));
            launch?;
            let graph = graph?.context("empty calibration graph")?;
            graph.upload().context("upload candidate graph")?;
            graph.launch().context("launch candidate graph")?;
            s.synchronize()?;
            let timer = Instant::now();
            let mut samples = Vec::new();
            while samples.is_empty() || timer.elapsed() < Duration::from_millis(trial_ms) {
                for (index, (begin, end)) in pairs.iter().enumerate() {
                    let measured_length = evaluation_lengths[index % 4];
                    attention.set_length(s, i32::try_from(measured_length)?, &mut length)?;
                    unsafe {
                        s.launch_builder(&ops.residual)
                            .arg(&mut flush)
                            .arg(&zeros)
                            .arg(&(flush_count as i32))
                            .launch(grid(flush_count.div_ceil(2048), 256))?;
                    }
                    begin.record(s).context("record calibration begin event")?;
                    graph.launch().context("launch candidate graph")?;
                    end.record(s).context("record calibration end event")?;
                }
                s.synchronize()?;
                for (begin, end) in &pairs {
                    let us = begin
                        .elapsed_ms(end)
                        .context("calibration elapsed event time")?
                        as f64
                        * 1000.0;
                    ensure!(
                        us.is_finite() && us > 0.0,
                        "invalid calibration elapsed time us={us}"
                    );
                    samples.push(us);
                }
            }
            let wall_ms = timer.elapsed().as_secs_f64() * 1000.0;
            samples.sort_by(f64::total_cmp);
            let p10_us = sorted_percentile("calibrate.samples.p10", &samples, 0.1)?;
            let median_us = sorted_percentile("calibrate.samples.median", &samples, 0.5)?;
            let p90_us = sorted_percentile("calibrate.samples.p90", &samples, 0.9)?;
            ensure!(
                crate::format::tensors::first_nonfinite_half(&s.clone_dtoh(&out)?, fp16_store)
                    .is_none(),
                "nonfinite calibration output"
            );
            let score = (median_us, p90_us, usize::MAX - chunk);
            if score < best {
                best = score;
                winner = Some(plan);
            }
            trials.push(Trial {
                length: l,
                plan,
                samples: samples.len(),
                median_us,
                p10_us,
                p90_us,
                wall_ms,
                max_abs_error: max_error,
                evaluation_lengths,
            });
        }
    }
    let wall_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok(Cache {
        schema: 4,
        heads: head_geometry(c),
        capacity,
        lengths: LENGTHS,
        key,
        winner: winner.context("no measured decode attention candidate")?,
        bucket: selected,
        trials,
        sms: d.info.sms,
        phase1,
        wall_ms,
    })
}

mod expert;
mod transfer;

pub(crate) use expert::PEER_TRANSFER_BYTES;
#[cfg(all(feature = "cuda", target_os = "linux"))]
pub(in crate::backend::gpu) use expert::host_registration_supported;
#[cfg(test)]
use expert::{
    EXPERT_SERVICE_ROWS, ExpertCache, ExpertHost, ExpertTransfer, cpu_identity, parse_cpu_list,
};
pub(in crate::backend::gpu) use expert::{ExpertCalibration, copy_engines, expert_key};
#[cfg(all(test, feature = "cuda"))]
use transfer::measure_expert_transfer;
#[cfg(test)]
use transfer::{
    PINNED_H2D_SCHEMA, PinnedH2dRecord, check_expert_transfer, expert_cache_path,
    fill_expert_transfer_pattern, load_or_measure_pinned_h2d, registration_extent,
};
pub(in crate::backend::gpu) use transfer::{cache_key_tag, load_experts, pinned_h2d_rate};

#[cfg(test)]
mod tests;
