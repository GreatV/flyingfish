use super::Device;
#[cfg(feature = "cuda")]
use super::{
    decode::Attention,
    ops::{Ops, grid},
};
#[cfg(feature = "rocm")]
use crate::backend::gpu::DevicePtr;
use crate::backend::setup::CacheKey;
use crate::cpu::expert_ffn::Form;
#[cfg(feature = "cuda")]
use crate::{
    backend::setup::{
        ATTENTION_LENGTHS, AttentionPlan, Selection, attention_bucket, attention_chunks,
        attention_lengths,
    },
    config::Config,
};
use anyhow::{Context, Result, ensure};
#[cfg(feature = "cuda")]
use cudarc::driver::{DevicePtr, PushKernelArg, sys};
#[cfg(feature = "cuda")]
use half::bf16;
use serde::{Deserialize, Serialize};
#[cfg(feature = "cuda")]
use std::{
    collections::hash_map::DefaultHasher, fs::File, hash::Hasher, io::Read, sync::OnceLock,
    time::Duration,
};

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
pub use super::closure::runtime_dir;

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

#[cfg(feature = "cuda")]
pub(super) fn key(ctx: &cudarc::driver::CudaContext) -> Result<CacheKey> {
    static DRIVER: OnceLock<std::result::Result<String, String>> = OnceLock::new();
    static BINARY: OnceLock<std::result::Result<String, String>> = OnceLock::new();
    let version = DRIVER
        .get_or_init(|| {
            std::fs::read_to_string("/proc/driver/nvidia/version")
                .context("read NVIDIA kernel-module release")
                .and_then(|text| driver_release(&text))
                .map_err(|error| format!("{error:#}"))
        })
        .as_ref()
        .map_err(|error| anyhow::anyhow!("{error}"))?;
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
    let bytes = ctx.uuid()?.bytes;
    let hex: Vec<String> = bytes.iter().map(|&v| format!("{:02x}", v as u8)).collect();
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
        binary_version: binary_version.clone(),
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
pub(super) fn check_head_geometry(heads: [usize; 3]) -> Result<()> {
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
pub(super) fn head_geometry(c: &Config) -> [usize; 3] {
    [c.num_attention_heads, c.num_key_value_heads, c.kv_dim()]
}

#[cfg(feature = "cuda")]
pub(super) fn cache_path(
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
pub(super) fn load(
    d: &Device,
    ops: &Ops,
    c: &Config,
    dir: &Path,
    capacity: usize,
    closure: &super::closure::Closure,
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
        super::closure::write_cache(&path, &cache)?;
        (cache, false)
    };
    Ok(Calibrated { cache, hit, path })
}

#[cfg(feature = "cuda")]
pub(super) fn load_recorded(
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

pub(super) use crate::verify::percentile;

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
pub(super) fn uniform_attention_error(
    c: &Config,
    actual: impl Iterator<Item = f32>,
    expected: &[f64],
    chunk: usize,
    keys: usize,
    v_max: f64,
) -> (f64, f64) {
    let accumulation = super::gamma(chunk + keys.div_ceil(chunk), 2f64.powi(-23)) * v_max;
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
                error / (accumulation + crate::verify::bf16_half_ulp(e.abs() + accumulation)),
            )
        })
        .fold((0f64, 0f64), |(a, r), (e, q)| (a.max(e), r.max(q)))
}

#[cfg(feature = "cuda")]
use super::random;

#[cfg(feature = "cuda")]
fn measure(
    d: &Device,
    ops: &Ops,
    c: &Config,
    key: CacheKey,
    capacity: usize,
    closure: &super::closure::Closure,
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
    let queries = random(attention_width, 4);
    let k = s.clone_htod(&random(capacity * c.kv_dim(), 1))?;
    let v_values = random(capacity * c.kv_dim(), 2);
    let v_max = v_values
        .iter()
        .map(|v| v.to_f32().abs() as f64)
        .fold(0f64, f64::max);
    let v = s.clone_htod(&v_values)?;
    let mut out = s.alloc_zeros::<bf16>(attention_width)?;
    let mut length = s.alloc_zeros::<i32>(1)?;
    let flush_count = d.info.l2_bytes.max(1024 * 1024);
    let mut flush = s.alloc_zeros::<bf16>(flush_count)?;
    let zeros = s.alloc_zeros::<bf16>(flush_count)?;
    let flush_tile = random(512 * 1024, 3);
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
                    *value +=
                        v_values[(kv_head * capacity + row) * c.head_dim + dim].to_f32() as f64;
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
                actual.iter().all(|v| v.is_finite()),
                "nonfinite calibration output"
            );
            let (max_error, ratio) = uniform_attention_error(
                c,
                actual.iter().map(|v| v.to_f32()),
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
                s.clone_dtoh(&out)?.iter().all(|v| v.is_finite()),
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

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct ExpertHost {
    cpu: String,
    isa: String,
    affinity: String,
    threads: u32,
    llc_bytes: u64,
}

fn parse_cpu_list(text: &str) -> Result<std::collections::BTreeSet<u32>> {
    let mut cpus = std::collections::BTreeSet::new();
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(cpus);
    }
    for range in trimmed.split(',') {
        let (first, last) = range.split_once('-').unwrap_or((range, range));
        let first: u32 = first.trim().parse().context("invalid CPU affinity start")?;
        let last: u32 = last.trim().parse().context("invalid CPU affinity end")?;
        ensure!(first <= last, "reversed CPU affinity range {range}");
        cpus.extend(first..=last);
    }
    Ok(cpus)
}

impl ExpertHost {
    fn read() -> Result<Self> {
        let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").context("read host CPU identity")?;
        let cpu = cpuinfo
            .split("\n\n")
            .next()
            .context("empty host CPU identity")?
            .lines()
            .filter(|line| {
                line.split_once(':').is_some_and(|(name, _)| {
                    [
                        "vendor_id",
                        "cpu family",
                        "model",
                        "stepping",
                        "model name",
                        "flags",
                    ]
                    .contains(&name.trim())
                })
            })
            .collect::<Vec<_>>()
            .join("\n");
        ensure!(!cpu.is_empty(), "host CPU identity has no hardware fields");
        let status = std::fs::read_to_string("/proc/self/status").context("read CPU affinity")?;
        let affinity = status
            .lines()
            .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
            .context("missing Cpus_allowed_list")?
            .trim()
            .to_owned();
        let mut cpus = parse_cpu_list(&affinity)?;
        let online = parse_cpu_list(
            &std::fs::read_to_string("/sys/devices/system/cpu/online")
                .context("read online host CPUs")?,
        )?;
        cpus.retain(|cpu| online.contains(cpu));
        ensure!(!cpus.is_empty(), "no online CPUs in affinity {affinity}");
        let mut caches = std::collections::BTreeMap::new();
        let mut max_level = 0u32;
        let mut covered_llc = std::collections::BTreeSet::new();
        for cpu in cpus {
            if covered_llc.contains(&cpu) {
                continue;
            }
            let directory = PathBuf::from(format!("/sys/devices/system/cpu/cpu{cpu}/cache"));
            let mut cpu_max: Option<(u32, String)> = None;
            for entry in std::fs::read_dir(&directory)
                .with_context(|| format!("read cache topology {}", directory.display()))?
            {
                let entry = entry?.path();
                if !entry.is_dir()
                    || !entry
                        .file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| name.starts_with("index"))
                {
                    continue;
                }
                let read = |field| {
                    std::fs::read_to_string(entry.join(field))
                        .with_context(|| format!("read host cache {field} at {}", entry.display()))
                };
                let kind = read("type")?;
                if !matches!(kind.trim(), "Data" | "Unified") {
                    continue;
                }
                let level: u32 = read("level")?
                    .trim()
                    .parse()
                    .with_context(|| format!("parse host cache level at {}", entry.display()))?;
                let shared = read("shared_cpu_list")?;
                let size = read("size")?;
                let size = size.trim();
                let digits = size.chars().take_while(char::is_ascii_digit).count();
                let number: u64 = size[..digits].parse().context("invalid host cache size")?;
                let multiplier = match &size[digits..] {
                    "" => 1,
                    "K" => 1 << 10,
                    "M" => 1 << 20,
                    "G" => 1 << 30,
                    unit => anyhow::bail!("invalid host cache size unit {unit}"),
                };
                let bytes = number
                    .checked_mul(multiplier)
                    .context("host cache size overflow")?;
                if cpu_max.as_ref().is_none_or(|(best, _)| level > *best) {
                    cpu_max = Some((level, shared.clone()));
                }
                caches.insert((level, shared), bytes);
            }
            if let Some((level, shared)) = cpu_max {
                if level > max_level {
                    max_level = level;
                    covered_llc.clear();
                }
                if level == max_level
                    && let Ok(siblings) = parse_cpu_list(&shared)
                {
                    covered_llc.extend(siblings);
                }
            }
        }
        let level = caches
            .keys()
            .map(|(level, _)| *level)
            .max()
            .context("no host data cache")?;
        let llc_bytes = caches
            .iter()
            .filter(|((l, _), _)| *l == level)
            .try_fold(0u64, |sum, (_, &bytes)| sum.checked_add(bytes))
            .context("host LLC extent overflow")?;
        ensure!(llc_bytes > 0, "zero host LLC bytes");
        Ok(Self {
            cpu,
            isa: crate::cpu::expert_ffn::Isa::detect().name().into(),
            affinity,
            threads: u32::try_from(std::thread::available_parallelism()?.get())?,
            llc_bytes,
        })
    }

    fn workers(&self) -> Vec<u32> {
        let limit = self.threads.min(256);
        (0..=8)
            .map(|shift| 1 << shift)
            .chain([limit - limit / 4, limit])
            .filter(|&n| n > 0 && n <= limit)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    fn ring_experts(
        &self,
        geometry: &crate::experts::catalogue::ExpertGeometry,
        slot_bytes: u64,
    ) -> Result<u32> {
        let bytes = self
            .llc_bytes
            .checked_mul(8)
            .context("CPU service ring extent overflow")?;
        u32::try_from(
            bytes
                .div_ceil(slot_bytes)
                .max(u64::from(geometry.top_k) * 6),
        )
        .context("CPU service ring exceeds u32 experts")
    }
}

#[derive(Serialize, Deserialize)]
struct ExpertTransfer {
    bytes: u64,
    h2d_seconds: [f64; 5],
    d2h_seconds: [f64; 5],
}

const EXPERT_SERVICE_ROWS: [u32; 7] = [1, 2, 5, 8, 16, 32, 64];
pub(crate) const PEER_TRANSFER_BYTES: [u64; 3] = [4_096, 8 * 1024 * 1024, 68 * 1024 * 1024];

#[derive(Serialize, Deserialize)]
struct ExpertCache {
    schema: u32,
    form: Form,
    expert_format: crate::model_spec::ExpertFormat,
    slot_bytes: u64,
    key: CacheKey,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    peer_key: Option<CacheKey>,
    host: ExpertHost,
    geometry: crate::experts::catalogue::ExpertGeometry,
    copy_engines: u32,
    ring_experts: u32,
    host_registration_bytes: u64,
    host_registration_seconds: [f64; 3],
    transfers: Vec<ExpertTransfer>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    peer_transfers: Vec<ExpertTransfer>,
    service: Vec<crate::experts::plan::ServiceCell>,
}

pub(super) struct ExpertCalibration {
    pub h2d_bytes_per_second: f64,
    pub d2h_bytes_per_second: f64,
    pub copy_engines: u32,
    pub host_registration_bytes: u64,
    pub peer_transfers: Vec<(u64, f64, f64)>,
    pub service: crate::experts::plan::ServiceTable,
}

impl ExpertCache {
    fn check(
        &self,
        key: &CacheKey,
        peer_key: Option<&CacheKey>,
        host: &ExpertHost,
        geometry: &crate::experts::catalogue::ExpertGeometry,
        expert_format: crate::model_spec::ExpertFormat,
        form: Form,
    ) -> Result<ExpertCalibration> {
        ensure!(
            self.schema == 4,
            "expert calibration schema {} expected 4",
            self.schema
        );
        ensure!(
            self.form == form,
            "expert calibration form {:?} expected {form:?}",
            self.form
        );
        let slot_bytes =
            crate::experts::catalogue::ExpertLayout::new(expert_format, geometry)?.slot_bytes();
        ensure!(
            self.expert_format == expert_format && self.slot_bytes == slot_bytes,
            "expert calibration format={:?} expected={expert_format:?} slot_bytes={} expected={slot_bytes}",
            self.expert_format,
            self.slot_bytes
        );
        ensure!(
            self.key == *key,
            "expert calibration key {:?} expected {key:?}",
            self.key
        );
        ensure!(
            self.peer_key.as_ref() == peer_key,
            "expert calibration peer key {:?} expected {peer_key:?}",
            self.peer_key
        );
        ensure!(
            self.host == *host,
            "expert calibration host {:?} expected {host:?}",
            self.host
        );
        ensure!(
            self.geometry == *geometry,
            "expert calibration geometry {:?} expected {geometry:?}",
            self.geometry
        );
        ensure!(
            self.copy_engines > 0 && self.copy_engines <= 16,
            "invalid expert async engine count {}",
            self.copy_engines
        );
        ensure!(
            self.ring_experts == host.ring_experts(geometry, slot_bytes)?,
            "expert ring count {} differs from host-derived count",
            self.ring_experts
        );
        let expert_bytes = u64::from(geometry.layers)
            .checked_mul(u64::from(geometry.experts))
            .and_then(|n| n.checked_mul(slot_bytes))
            .context("expert registration extent overflow")?;
        ensure!(
            self.host_registration_bytes <= expert_bytes
                && self.host_registration_bytes.is_multiple_of(slot_bytes)
                && if self.host_registration_bytes == 0 {
                    self.host_registration_seconds[0].is_finite()
                        && self.host_registration_seconds[0] >= 0.0
                        && self.host_registration_seconds[1..] == [0.0; 2]
                } else {
                    self.host_registration_seconds
                        .iter()
                        .all(|&n| n.is_finite() && n > 0.0)
                },
            "invalid measured host registration bytes={} seconds={:?}",
            self.host_registration_bytes,
            self.host_registration_seconds
        );
        let sizes = [1, geometry.top_k]
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .map(|n| {
                u64::from(n)
                    .checked_mul(slot_bytes)
                    .context("expert transfer extent overflow")
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            self.transfers.len() == sizes.len(),
            "expert transfer lattice size {} expected {}",
            self.transfers.len(),
            sizes.len()
        );
        for (cell, bytes) in self.transfers.iter().zip(sizes) {
            ensure!(
                cell.bytes == bytes
                    && cell
                        .h2d_seconds
                        .iter()
                        .chain(&cell.d2h_seconds)
                        .all(|&n| n.is_finite() && n > 0.0),
                "invalid expert transfer cell bytes={} expected={bytes}",
                cell.bytes
            );
        }
        let mut peer_transfers = Vec::new();
        if peer_key.is_some() {
            ensure!(
                self.peer_transfers.len() == PEER_TRANSFER_BYTES.len(),
                "expert peer transfer lattice size {} expected {}",
                self.peer_transfers.len(),
                PEER_TRANSFER_BYTES.len()
            );
            for (cell, bytes) in self.peer_transfers.iter().zip(PEER_TRANSFER_BYTES) {
                ensure!(
                    cell.bytes == bytes
                        && cell
                            .h2d_seconds
                            .iter()
                            .chain(&cell.d2h_seconds)
                            .all(|&n| n.is_finite() && n > 0.0),
                    "invalid expert peer transfer cell bytes={} expected={bytes}",
                    cell.bytes
                );
                let rate_0_to_1 = cell.bytes as f64
                    / percentile("calibrate.peer.h2d.median", &cell.h2d_seconds, 0.5)?;
                let rate_1_to_0 = cell.bytes as f64
                    / percentile("calibrate.peer.d2h.median", &cell.d2h_seconds, 0.5)?;
                ensure!(
                    rate_0_to_1.is_finite()
                        && rate_1_to_0.is_finite()
                        && rate_0_to_1 > 0.0
                        && rate_1_to_0 > 0.0,
                    "non-finite peer transfer rate 0->1={rate_0_to_1} 1->0={rate_1_to_0}"
                );
                peer_transfers.push((cell.bytes, rate_0_to_1, rate_1_to_0));
            }
        } else {
            ensure!(
                self.peer_transfers.is_empty(),
                "unexpected expert peer transfer cells without peer device"
            );
        }
        let missed: Vec<_> = [1, 2, 4, geometry.top_k]
            .into_iter()
            .filter(|&n| n <= geometry.top_k)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let workers = host.workers();
        let expected = workers.len() * EXPERT_SERVICE_ROWS.len() * missed.len();
        ensure!(
            self.service.len() == expected,
            "expert CPU service cells {} expected {expected}",
            self.service.len()
        );
        for &workers in &workers {
            for rows in EXPERT_SERVICE_ROWS {
                for &experts in &missed {
                    ensure!(
                        self.service
                            .iter()
                            .filter(|c| c.workers == workers
                                && c.rows == rows
                                && c.experts == experts)
                            .count()
                            == 1,
                        "missing or duplicate expert CPU cell workers={workers} rows={rows} experts={experts}"
                    );
                }
            }
        }
        let service = crate::experts::plan::ServiceTable::new(&host.isa, self.service.clone())?;
        let slot = self
            .transfers
            .first()
            .context("missing native-slot transfer cell")?;
        let h2d_bytes_per_second =
            slot.bytes as f64 / percentile("calibrate.native.h2d.median", &slot.h2d_seconds, 0.5)?;
        let d2h_bytes_per_second =
            slot.bytes as f64 / percentile("calibrate.native.d2h.median", &slot.d2h_seconds, 0.5)?;
        ensure!(
            h2d_bytes_per_second.is_finite() && d2h_bytes_per_second.is_finite(),
            "non-finite expert transfer rate h2d={h2d_bytes_per_second} d2h={d2h_bytes_per_second}"
        );
        Ok(ExpertCalibration {
            h2d_bytes_per_second,
            d2h_bytes_per_second,
            copy_engines: self.copy_engines,
            host_registration_bytes: self.host_registration_bytes,
            peer_transfers,
            service,
        })
    }
}

const fn expert_transfer_tile() -> [u8; 251] {
    let mut tile = [0u8; 251];
    let mut index = 0;
    while index < tile.len() {
        tile[index] = index as u8;
        index += 1;
    }
    tile
}

const EXPERT_TRANSFER_TILE: [u8; 251] = expert_transfer_tile();

fn fill_expert_transfer_pattern(bytes: &mut [u8]) {
    for chunk in bytes.chunks_mut(EXPERT_TRANSFER_TILE.len()) {
        chunk.copy_from_slice(&EXPERT_TRANSFER_TILE[..chunk.len()]);
    }
}

fn check_expert_transfer(bytes: &[u8]) -> Result<()> {
    for (chunk_idx, chunk) in bytes.chunks(EXPERT_TRANSFER_TILE.len()).enumerate() {
        let expected = &EXPERT_TRANSFER_TILE[..chunk.len()];
        if chunk != expected {
            let offset = chunk
                .iter()
                .zip(expected)
                .position(|(actual, expected)| actual != expected)
                .unwrap_or(0);
            let index = chunk_idx * EXPERT_TRANSFER_TILE.len() + offset;
            anyhow::bail!(
                "expert transfer byte {index}: actual={} expected={} bytes={}",
                chunk[offset],
                expected[offset],
                bytes.len()
            );
        }
    }
    Ok(())
}

struct UploadSyncGuard<'a>(&'a crate::backend::gpu::CudaStream);

impl Drop for UploadSyncGuard<'_> {
    fn drop(&mut self) {
        let _ = self.0.synchronize();
    }
}

fn expert_key(device: &Device) -> Result<CacheKey> {
    #[cfg(feature = "cuda")]
    {
        Ok(device.key.clone())
    }
    #[cfg(feature = "rocm")]
    {
        static KEYS: std::sync::OnceLock<
            std::sync::Mutex<std::collections::HashMap<[u8; 16], CacheKey>>,
        > = std::sync::OnceLock::new();
        let uuid = device.ctx.properties.uuid;
        let cache = KEYS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
        if let Some(key) = cache
            .lock()
            .map_err(|_| anyhow::anyhow!("ROCm expert key cache poisoned"))?
            .get(&uuid)
        {
            return Ok(key.clone());
        }
        let blas = super::blas::Blas::new(device.stream.clone())?;
        let identity = blas.identity();
        let key = CacheKey {
            device_uuid: identity.device_uuid.clone(),
            driver_version: serde_json::to_string(identity)?,
            binary_version: identity.binary.clone(),
            cublaslt_version: usize::try_from(identity.library)?,
        };
        cache
            .lock()
            .map_err(|_| anyhow::anyhow!("ROCm expert key cache poisoned"))?
            .insert(uuid, key.clone());
        Ok(key)
    }
}

pub(super) fn copy_engines(device: &Device) -> Result<u32> {
    #[cfg(feature = "cuda")]
    let count = device
        .ctx
        .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT)?;
    #[cfg(feature = "rocm")]
    let count = device.ctx.properties.async_engines;
    ensure!(
        count > 0,
        "expert device reports no asynchronous copy engine"
    );
    Ok(u32::try_from(count)?)
}

fn host_registration_supported(device: &Device) -> Result<bool> {
    #[cfg(feature = "cuda")]
    let supported = device
        .ctx
        .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED)?;
    #[cfg(feature = "rocm")]
    let supported = device.ctx.properties.host_register_supported;
    ensure!(
        matches!(supported, 0 | 1),
        "invalid expert device host-registration capability {supported}"
    );
    Ok(supported != 0)
}

fn copy_expert_transfer(
    device: &Device,
    host: &mut crate::backend::gpu::PinnedHostSlice<u8>,
    allocation: &mut crate::backend::gpu::CudaSlice<u8>,
    download: bool,
) -> Result<()> {
    ensure!(
        host.len() == allocation.len(),
        "expert transfer extent mismatch"
    );
    #[cfg(feature = "cuda")]
    {
        use cudarc::driver::DevicePtrMut;
        device.ctx.bind_to_thread()?;
        if download {
            let (gpu, _guard) = allocation.device_ptr(&device.upload);
            let cpu = host.as_mut_ptr()?.cast::<std::ffi::c_void>();
            // Both owners outlive UploadSyncGuard synchronization.
            unsafe {
                sys::cuMemcpyDtoHAsync_v2(cpu, gpu, host.len(), device.upload.cu_stream())
                    .result()?;
            }
        } else {
            let (gpu, _guard) = allocation.device_ptr_mut(&device.upload);
            let cpu = host.as_ptr()?.cast::<std::ffi::c_void>();
            // Both owners outlive UploadSyncGuard synchronization.
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(gpu, cpu, host.len(), device.upload.cu_stream())
                    .result()?;
            }
        }
        Ok(())
    }
    #[cfg(feature = "rocm")]
    {
        let (gpu, _guard) = allocation.device_ptr(&device.upload);
        let cpu = host.as_mut_ptr()? as u64;
        let (dst, src, kind) = if download {
            (cpu, gpu, 2)
        } else {
            (gpu, cpu, 1)
        };
        // Both owners outlive UploadSyncGuard synchronization.
        unsafe { device.upload.copy_raw(dst, src, host.len(), kind) }
    }
}

#[cfg(feature = "rocm")]
fn measure_peer_transfer(
    _device: &Device,
    _peer: &Device,
    _bytes: usize,
) -> Result<ExpertTransfer> {
    anyhow::bail!("HIP expert peer transfer calibration is not implemented")
}

pub(super) fn pinned_h2d_rate(device: &Device) -> Result<f64> {
    let transfer =
        measure_expert_transfer_mode(device, usize::try_from(PEER_TRANSFER_BYTES[2])?, false)?;
    let mut seconds = transfer.h2d_seconds;
    seconds.sort_by(f64::total_cmp);
    Ok(transfer.bytes as f64 / seconds[seconds.len() / 2])
}

fn measure_expert_transfer(d: &Device, bytes: usize) -> Result<ExpertTransfer> {
    measure_expert_transfer_mode(d, bytes, true)
}

fn measure_expert_transfer_mode(
    d: &Device,
    bytes: usize,
    measure_d2h: bool,
) -> Result<ExpertTransfer> {
    let mut host = unsafe { d.ctx.alloc_pinned_with_flags::<u8>(bytes, 0) }
        .with_context(|| format!("allocate expert transfer pinned bytes={bytes}"))?;
    fill_expert_transfer_pattern(host.as_mut_slice()?);
    let mut device = d
        .upload
        .alloc_zeros::<u8>(bytes)
        .with_context(|| format!("allocate expert transfer device bytes={bytes}"))?;
    let _sync = UploadSyncGuard(&d.upload);
    copy_expert_transfer(d, &mut host, &mut device, false)
        .with_context(|| format!("expert transfer roundtrip H2D bytes={bytes}"))?;
    d.upload
        .synchronize()
        .with_context(|| format!("synchronize expert transfer roundtrip H2D bytes={bytes}"))?;
    host.as_mut_slice()?.fill(0);
    copy_expert_transfer(d, &mut host, &mut device, true)
        .with_context(|| format!("expert transfer roundtrip D2H bytes={bytes}"))?;
    d.upload
        .synchronize()
        .with_context(|| format!("synchronize expert transfer roundtrip bytes={bytes}"))?;
    check_expert_transfer(host.as_slice()?)?;
    #[cfg(feature = "cuda")]
    let event_flags = sys::CUevent_flags::CU_EVENT_DEFAULT;
    #[cfg(feature = "rocm")]
    let event_flags = 0;
    let mut cell = ExpertTransfer {
        bytes: bytes as u64,
        h2d_seconds: [0.0; 5],
        d2h_seconds: [0.0; 5],
    };
    let directions: &[bool] = if measure_d2h {
        &[false, true]
    } else {
        &[false]
    };
    for &download in directions {
        for trial in 0..6 {
            let begin = d.upload.record_event(Some(event_flags)).with_context(|| {
                format!("record expert transfer begin bytes={bytes} d2h={download} trial={trial}")
            })?;
            for _ in 0..16 {
                if download {
                    copy_expert_transfer(d, &mut host, &mut device, true).with_context(|| {
                        format!("expert transfer timed D2H bytes={bytes} trial={trial}")
                    })?;
                } else {
                    copy_expert_transfer(d, &mut host, &mut device, false).with_context(|| {
                        format!("expert transfer timed H2D bytes={bytes} trial={trial}")
                    })?;
                }
            }
            let end = d.upload.record_event(Some(event_flags)).with_context(|| {
                format!("record expert transfer end bytes={bytes} d2h={download} trial={trial}")
            })?;
            end.synchronize().with_context(|| {
                format!(
                    "synchronize expert transfer end bytes={bytes} d2h={download} trial={trial}"
                )
            })?;
            let seconds = f64::from(begin.elapsed_ms(&end).with_context(|| {
                format!("time expert transfer events bytes={bytes} d2h={download} trial={trial}")
            })?) / 16000.0;
            ensure!(
                seconds.is_finite() && seconds > 0.0,
                "invalid expert transfer sample seconds={seconds} bytes={bytes} d2h={download}"
            );
            if trial > 0 {
                if download {
                    cell.d2h_seconds[trial - 1] = seconds;
                } else {
                    cell.h2d_seconds[trial - 1] = seconds;
                }
            }
        }
    }
    Ok(cell)
}

#[cfg(feature = "cuda")]
fn measure_peer_transfer(d: &Device, peer: &Device, bytes: usize) -> Result<ExpertTransfer> {
    struct PortableBuf {
        ctx: std::sync::Arc<cudarc::driver::CudaContext>,
        ptr: *mut std::ffi::c_void,
    }
    impl Drop for PortableBuf {
        fn drop(&mut self) {
            let _ = self.ctx.bind_to_thread();
            unsafe {
                let _ = sys::cuMemFreeHost(self.ptr);
            }
        }
    }
    let mut host = unsafe { d.ctx.alloc_pinned_with_flags::<u8>(bytes, 0) }
        .with_context(|| format!("allocate peer transfer pinned bytes={bytes}"))?;
    fill_expert_transfer_pattern(host.as_mut_slice()?);
    let mut dev0 = d
        .upload
        .alloc_zeros::<u8>(bytes)
        .with_context(|| format!("allocate peer transfer device 0 bytes={bytes}"))?;
    let dev1 = peer
        .upload
        .alloc_zeros::<u8>(bytes)
        .with_context(|| format!("allocate peer transfer device 1 bytes={bytes}"))?;
    let portable_bounce = if bytes == 4_096 {
        d.ctx.bind_to_thread()?;
        let mut raw = std::ptr::null_mut();
        unsafe {
            sys::cuMemHostAlloc(&mut raw, bytes, sys::CU_MEMHOSTALLOC_PORTABLE)
                .result()
                .with_context(|| format!("allocate portable bounce bytes={bytes}"))?;
            std::ptr::write_bytes(raw.cast::<u8>(), 0, bytes);
        }
        Some(PortableBuf {
            ctx: d.ctx.clone(),
            ptr: raw,
        })
    } else {
        None
    };
    let mut bounce_graphs: Option<(cudarc::driver::CudaGraph, cudarc::driver::CudaGraph)> = None;
    let _sync_d = UploadSyncGuard(&d.upload);
    let _sync_peer = UploadSyncGuard(&peer.upload);
    peer.upload.synchronize()?;
    d.ctx.bind_to_thread()?;
    d.upload
        .memcpy_htod(&host, &mut dev0)
        .with_context(|| format!("peer transfer roundtrip H2D bytes={bytes}"))?;
    d.upload.synchronize()?;
    let (ptr0, _g0) = dev0.device_ptr(&d.upload);
    let (ptr1, _g1) = dev1.device_ptr(&peer.upload);
    if let Some(buf) = &portable_bounce {
        let buf_ptr = buf.ptr;
        let ev0 = d
            .ctx
            .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))?;
        let ev1 = peer
            .ctx
            .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))?;
        d.upload
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .context("begin peer bounce 0->1 capture")?;
        let launched = (|| -> Result<()> {
            unsafe {
                sys::cuMemcpyDtoHAsync_v2(buf_ptr, ptr0, bytes, d.upload.cu_stream())
                    .result()
                    .context("peer bounce capture D2H 0")?;
            }
            ev0.record(&d.upload)?;
            peer.ctx.bind_to_thread()?;
            peer.upload.wait(&ev0)?;
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(ptr1, buf_ptr, bytes, peer.upload.cu_stream())
                    .result()
                    .context("peer bounce capture H2D 1")?;
            }
            ev1.record(&peer.upload)?;
            d.ctx.bind_to_thread()?;
            d.upload.wait(&ev1)?;
            Ok(())
        })();
        let _ = d.ctx.bind_to_thread();
        let captured = d
            .upload
            .end_capture(sys::CUgraphInstantiate_flags(0))
            .context("end peer bounce 0->1 capture");
        let _ = peer.ctx.bind_to_thread();
        if peer
            .upload
            .capture_status()
            .is_ok_and(|status| status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
        {
            let _ = peer.upload.end_capture(sys::CUgraphInstantiate_flags(0));
        }
        let _ = d.ctx.bind_to_thread();
        launched?;
        let graph_0_to_1 = captured?.context("empty peer bounce 0->1 graph")?;
        graph_0_to_1
            .upload()
            .context("upload peer bounce 0->1 graph")?;
        d.upload
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .context("begin peer bounce 1->0 capture")?;
        let launched = (|| -> Result<()> {
            ev0.record(&d.upload)?;
            peer.ctx.bind_to_thread()?;
            peer.upload.wait(&ev0)?;
            unsafe {
                sys::cuMemcpyDtoHAsync_v2(buf_ptr, ptr1, bytes, peer.upload.cu_stream())
                    .result()
                    .context("peer bounce capture D2H 1")?;
            }
            ev1.record(&peer.upload)?;
            d.ctx.bind_to_thread()?;
            d.upload.wait(&ev1)?;
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(ptr0, buf_ptr, bytes, d.upload.cu_stream())
                    .result()
                    .context("peer bounce capture H2D 0")?;
            }
            Ok(())
        })();
        let _ = d.ctx.bind_to_thread();
        let captured = d
            .upload
            .end_capture(sys::CUgraphInstantiate_flags(0))
            .context("end peer bounce 1->0 capture");
        let _ = peer.ctx.bind_to_thread();
        if peer
            .upload
            .capture_status()
            .is_ok_and(|status| status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
        {
            let _ = peer.upload.end_capture(sys::CUgraphInstantiate_flags(0));
        }
        let _ = d.ctx.bind_to_thread();
        launched?;
        let graph_1_to_0 = captured?.context("empty peer bounce 1->0 graph")?;
        graph_1_to_0
            .upload()
            .context("upload peer bounce 1->0 graph")?;
        d.upload.synchronize()?;
        graph_0_to_1
            .launch()
            .context("peer bounce roundtrip launch 0->1")?;
        d.upload.synchronize()?;
        host.as_mut_slice()?.fill(0);
        unsafe {
            std::ptr::write_bytes(buf_ptr.cast::<u8>(), 0, bytes);
            sys::cuMemsetD8Async(ptr0, 0, bytes, d.upload.cu_stream())
                .result()
                .context("peer bounce zero dev0")?;
        }
        d.upload.synchronize()?;
        graph_1_to_0
            .launch()
            .context("peer bounce roundtrip launch 1->0")?;
        bounce_graphs = Some((graph_0_to_1, graph_1_to_0));
    } else {
        unsafe {
            sys::cuMemcpyPeerAsync(
                ptr1,
                peer.ctx.cu_ctx(),
                ptr0,
                d.ctx.cu_ctx(),
                bytes,
                d.upload.cu_stream(),
            )
            .result()
            .with_context(|| format!("peer transfer roundtrip 0->1 bytes={bytes}"))?;
            d.upload.synchronize()?;
            host.as_mut_slice()?.fill(0);
            sys::cuMemsetD8Async(ptr0, 0, bytes, d.upload.cu_stream())
                .result()
                .with_context(|| format!("peer transfer roundtrip zero device 0 bytes={bytes}"))?;
            sys::cuMemcpyPeerAsync(
                ptr0,
                d.ctx.cu_ctx(),
                ptr1,
                peer.ctx.cu_ctx(),
                bytes,
                d.upload.cu_stream(),
            )
            .result()
            .with_context(|| format!("peer transfer roundtrip 1->0 bytes={bytes}"))?;
        }
    }
    drop((_g0, _g1));
    d.upload
        .memcpy_dtoh(&dev0, &mut host)
        .with_context(|| format!("peer transfer roundtrip D2H bytes={bytes}"))?;
    d.upload
        .synchronize()
        .with_context(|| format!("synchronize peer transfer roundtrip bytes={bytes}"))?;
    check_expert_transfer(host.as_slice()?)?;
    let (ptr0, _g0) = dev0.device_ptr(&d.upload);
    let (ptr1, _g1) = dev1.device_ptr(&peer.upload);
    let mut cell = ExpertTransfer {
        bytes: bytes as u64,
        h2d_seconds: [0.0; 5],
        d2h_seconds: [0.0; 5],
    };
    for reverse in [false, true] {
        for trial in 0..6 {
            let begin = d
                .upload
                .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
                .with_context(|| {
                    format!(
                        "record peer transfer begin bytes={bytes} reverse={reverse} trial={trial}"
                    )
                })?;
            if let Some((graph_0_to_1, graph_1_to_0)) = &bounce_graphs {
                let graph = if reverse { graph_1_to_0 } else { graph_0_to_1 };
                for _ in 0..16 {
                    graph.launch().with_context(|| {
                        format!("peer bounce timed graph launch reverse={reverse} trial={trial}")
                    })?;
                }
            } else {
                for _ in 0..16 {
                    let (dst, dst_ctx, src, src_ctx) = if reverse {
                        (ptr0, d.ctx.cu_ctx(), ptr1, peer.ctx.cu_ctx())
                    } else {
                        (ptr1, peer.ctx.cu_ctx(), ptr0, d.ctx.cu_ctx())
                    };
                    unsafe {
                        sys::cuMemcpyPeerAsync(dst, dst_ctx, src, src_ctx, bytes, d.upload.cu_stream())
                            .result()
                            .with_context(|| {
                                format!(
                                    "peer transfer timed copy bytes={bytes} reverse={reverse} trial={trial}"
                                )
                            })?;
                    }
                }
            }
            let end = d
                .upload
                .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
                .with_context(|| {
                    format!(
                        "record peer transfer end bytes={bytes} reverse={reverse} trial={trial}"
                    )
                })?;
            end.synchronize().with_context(|| {
                format!(
                    "synchronize peer transfer end bytes={bytes} reverse={reverse} trial={trial}"
                )
            })?;
            let seconds = f64::from(begin.elapsed_ms(&end).with_context(|| {
                format!("time peer transfer events bytes={bytes} reverse={reverse} trial={trial}")
            })?) / 16000.0;
            ensure!(
                seconds.is_finite() && seconds > 0.0,
                "invalid peer transfer sample seconds={seconds} bytes={bytes} reverse={reverse}"
            );
            if trial > 0 {
                if reverse {
                    cell.d2h_seconds[trial - 1] = seconds;
                } else {
                    cell.h2d_seconds[trial - 1] = seconds;
                }
            }
        }
    }
    Ok(cell)
}

fn registration_extent<T>(
    maximum: u64,
    mut register: impl FnMut(u64) -> Result<Option<T>>,
) -> Result<Option<(u64, T)>> {
    let (mut accepted, mut end, mut probe) = (0, maximum, maximum);
    let mut measured = None;
    while accepted < end {
        match register(probe)? {
            Some(value) => {
                accepted = probe;
                measured = Some(value);
            }
            None => end = probe - 1,
        }
        probe = accepted + (end - accepted).div_ceil(2);
    }
    Ok(measured.map(|value| (accepted, value)))
}

fn measure_host_registration(d: &Device, bytes: u64, slot_bytes: u64) -> Result<(u64, [f64; 3])> {
    let (status_field, success_status, oom_status) = if cfg!(feature = "cuda") {
        ("cuda_result", "CUDA_SUCCESS", "CUDA_ERROR_OUT_OF_MEMORY")
    } else {
        ("hip_result", "hipSuccess", "hipErrorOutOfMemory")
    };
    if !host_registration_supported(d)? {
        return Ok((0, [0.0; 3]));
    }
    ensure!(
        bytes > 0 && slot_bytes > 0 && bytes.is_multiple_of(slot_bytes),
        "invalid host registration measurement bytes={bytes} slot_bytes={slot_bytes}"
    );
    let start = Instant::now();
    let mut allocation = memmap2::MmapMut::map_anon(usize::try_from(bytes)?)
        .with_context(|| format!("allocate host registration measurement: bytes={bytes}"))?;
    allocation.fill(0);
    let allocated = start.elapsed().as_secs_f64();
    d.ctx.bind_to_thread()?;
    let pointer = allocation.as_mut_ptr().cast::<std::ffi::c_void>();
    let measured = registration_extent(bytes / slot_bytes, |slots| {
        let extent = usize::try_from(slots * slot_bytes)?;
        let start = Instant::now();
        // SAFETY: every prefix stays within the owned mapping and has no DMA users.
        #[cfg(feature = "cuda")]
        let result = unsafe { sys::cuMemHostRegister_v2(pointer, extent, 0).result() };
        #[cfg(feature = "rocm")]
        let result = unsafe { d.ctx.register_host(pointer as u64, extent, false) };
        let registered = start.elapsed().as_secs_f64();
        if let Err(error) = result {
            #[cfg(feature = "cuda")]
            let out_of_memory = error.0 == sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY;
            #[cfg(feature = "rocm")]
            let out_of_memory = error
                .downcast_ref::<crate::backend::hip::RuntimeError>()
                .is_some_and(|error| error.status == 2);
            if out_of_memory {
                eprintln!(
                    "{}",
                    serde_json::json!({"host_registration_capacity_probe": {
                        "bytes":extent,(status_field):oom_status,
                        "register_seconds":registered
                    }})
                );
                return Ok(None);
            }
            return Err(error)
                .with_context(|| format!("measure host registration: bytes={extent}"));
        }
        let start = Instant::now();
        // SAFETY: pointer is the successfully registered prefix and has no DMA users.
        #[cfg(feature = "cuda")]
        let result = unsafe { sys::cuMemHostUnregister(pointer).result() };
        #[cfg(feature = "rocm")]
        let result = unsafe { d.ctx.unregister_host(pointer as u64) };
        result
            .with_context(|| format!("unregister host registration measurement: bytes={extent}"))?;
        Ok(Some([registered, start.elapsed().as_secs_f64()]))
    })?;
    let (extent, [registered, unregistered]) = measured
        .map(|(slots, seconds)| (slots * slot_bytes, seconds))
        .unwrap_or((0, [0.0; 2]));
    eprintln!(
        "{}",
        serde_json::json!({"host_registration_measurement": {
            "bytes":extent,"allocation_bytes":bytes,"allocation_seconds":allocated,
            (status_field):if extent > 0 {success_status} else {oom_status},
            "register_seconds":registered,"unregister_seconds":unregistered
        }})
    );
    Ok((extent, [allocated, registered, unregistered]))
}

fn expert_cache_path(dir: &Path, key: &CacheKey, identity: &str) -> PathBuf {
    let tag = key.tag();
    #[cfg(feature = "rocm")]
    let tag = super::closure::hash(tag.as_bytes());
    dir.join(format!("experts-v4-{tag}-{identity}.json"))
}

pub(super) fn load_experts(
    d: &Device,
    dir: &Path,
    geometry: crate::experts::catalogue::ExpertGeometry,
    expert_format: crate::model_spec::ExpertFormat,
    form: Form,
    closure: &super::closure::Closure,
) -> Result<ExpertCalibration> {
    let slot_bytes =
        crate::experts::catalogue::ExpertLayout::new(expert_format, &geometry)?.slot_bytes();
    let key = expert_key(d)?;
    let peer = d.peer()?;
    let peer_key = peer.as_ref().map(expert_key).transpose()?;
    let host = ExpertHost::read()?;
    let identity = if let Some(peer_key) = &peer_key {
        super::closure::hash(&serde_json::to_vec(&(
            &host,
            geometry,
            expert_format,
            form,
            peer_key,
        ))?)
    } else {
        super::closure::hash(&serde_json::to_vec(&(
            &host,
            geometry,
            expert_format,
            form,
        ))?)
    };
    let path = expert_cache_path(dir, &key, &identity);
    let (cache, hit, measured) = if closure.access(&path)? {
        (
            serde_json::from_slice::<ExpertCache>(&std::fs::read(&path)?)
                .with_context(|| format!("read expert calibration {}", path.display()))?,
            true,
            None,
        )
    } else {
        closure.measurement()?;
        let ring_experts = host.ring_experts(&geometry, slot_bytes)?;
        let ring_bytes = u64::from(ring_experts)
            .checked_mul(slot_bytes)
            .context("expert ring bytes overflow")?;
        let available = crate::backend::setup::host_memory(Path::new("/"))?;
        ensure!(
            ring_bytes <= available / 2,
            "expert service ring {ring_bytes} B exceeds half of effective available host memory {available} B"
        );
        let copy_engines = copy_engines(d)?;
        let registration_slots = ((available - available / 16) / slot_bytes)
            .min(u64::from(geometry.layers) * u64::from(geometry.experts));
        let (host_registration_bytes, host_registration_seconds) =
            measure_host_registration(d, registration_slots * slot_bytes, slot_bytes)?;
        let transfers = [1, geometry.top_k]
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .map(|n| {
                measure_expert_transfer(
                    d,
                    usize::try_from(
                        u64::from(n)
                            .checked_mul(slot_bytes)
                            .context("expert transfer extent overflow")?,
                    )?,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let peer_transfers = if let Some(peer) = &peer {
            PEER_TRANSFER_BYTES
                .into_iter()
                .map(|bytes| measure_peer_transfer(d, peer, usize::try_from(bytes)?))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let missed: Vec<_> = [1, 2, 4, geometry.top_k]
            .into_iter()
            .filter(|&n| n <= geometry.top_k)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let service = crate::cpu::expert_ffn::measure_service_table(
            crate::cpu::expert_ffn::Shape::new(
                geometry.hidden as usize,
                geometry.intermediate as usize,
            )?,
            ring_experts,
            &host.workers(),
            &EXPERT_SERVICE_ROWS,
            &missed,
            expert_format,
            form,
        )?;
        let cache = ExpertCache {
            schema: 4,
            form,
            expert_format,
            slot_bytes,
            key: key.clone(),
            peer_key: peer_key.clone(),
            host: host.clone(),
            geometry,
            copy_engines,
            ring_experts,
            host_registration_bytes,
            host_registration_seconds,
            transfers,
            peer_transfers,
            service,
        };
        let measured = cache.check(
            &key,
            peer_key.as_ref(),
            &host,
            &geometry,
            expert_format,
            form,
        )?;
        super::closure::write_cache(&path, &cache)?;
        (cache, false, Some(measured))
    };
    let measured_engines = copy_engines(d)?;
    ensure!(
        cache.copy_engines == measured_engines,
        "expert cache engine count {} differs from driver {measured_engines}",
        cache.copy_engines
    );
    let registration_supported = host_registration_supported(d)?;
    ensure!(
        registration_supported || cache.host_registration_bytes == 0,
        "expert host registration profile differs from driver support={registration_supported} bytes={}",
        cache.host_registration_bytes
    );
    let measured = match measured {
        Some(measured) => measured,
        None => cache.check(
            &key,
            peer_key.as_ref(),
            &host,
            &geometry,
            expert_format,
            form,
        )?,
    };
    eprintln!(
        "{}",
        serde_json::json!({"expert_calibration":{"path":path,"cached":hit,"cells":cache,"h2d_bytes_per_second":measured.h2d_bytes_per_second,"d2h_bytes_per_second":measured.d2h_bytes_per_second,"peer_transfers":measured.peer_transfers}})
    );
    Ok(measured)
}

#[cfg(test)]
mod long_tests {
    use super::*;

    #[test]
    #[cfg(feature = "cuda")]
    fn uniform_attention_error_maps_query_heads_to_kv_heads() {
        let c = Config {
            model_type: "llama".into(),
            hidden_size: 2048,
            intermediate_size: 8192,
            num_hidden_layers: 1,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 128,
            vocab_size: 128,
            max_position_embeddings: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_scaling: None,
            hidden_act: "silu".into(),
            tie_word_embeddings: false,
            torch_dtype: "bfloat16".into(),
            eos_token_id: vec![1],
            attention_bias: false,
            mlp_bias: false,
        };
        let expected: Vec<_> = (0..c.num_key_value_heads)
            .flat_map(|head| vec![f64::from(head as u32); c.head_dim])
            .collect();
        let actual: Vec<_> = (0..c.num_attention_heads)
            .flat_map(|head| vec![bf16::from_f32(head as f32); c.head_dim])
            .collect();
        let (max_error, _) = uniform_attention_error(
            &c,
            actual.iter().map(|v| v.to_f32()),
            &expected,
            c.head_dim,
            1,
            1.0,
        );
        assert_eq!(max_error, 14.0);
        let fine = half::f16::from_bits(0x3c01).to_f32();
        let (max_error, _) = uniform_attention_error(
            &c,
            std::iter::repeat_n(fine, c.hidden_size),
            &vec![1.0; c.kv_dim()],
            c.head_dim,
            1,
            1.0,
        );
        assert_eq!(max_error, 1.0 / 1024.0);
    }

    #[test]
    fn expert_cells_guard_capacity_inputs() -> Result<()> {
        use crate::experts::{catalogue::ExpertGeometry, plan::ServiceCell};
        for limit in 0..=17 {
            let measured = registration_extent(17, |slots| Ok((slots <= limit).then_some(slots)))?;
            assert_eq!(measured.map(|(slots, _)| slots).unwrap_or(0), limit);
            assert!(measured.is_none_or(|(slots, value)| slots == value));
        }
        let mut attempts = 0;
        assert_eq!(
            registration_extent(17, |_| {
                attempts += 1;
                Ok(Some(()))
            })?,
            Some((17, ()))
        );
        assert_eq!(attempts, 1);
        assert!(
            registration_extent::<()>(0, |_| panic!("zero extent must not register"))?.is_none()
        );
        assert!(registration_extent::<()>(17, |_| anyhow::bail!("register failed")).is_err());
        println!(
            "PASS host_registration_search maximum_slots=17 exact_limits=0..17 fatal_error=propagated"
        );
        let mut bytes: Vec<u8> = (0..4096).map(|index| (index % 251) as u8).collect();
        check_expert_transfer(&bytes)?;
        bytes[2048] ^= 1;
        assert!(check_expert_transfer(&bytes).is_err());
        let key = CacheKey {
            device_uuid: "fixture".into(),
            driver_version: "fixture".into(),
            binary_version: "fixture".into(),
            cublaslt_version: 130201,
        };
        #[cfg(feature = "rocm")]
        {
            let mut long = key.clone();
            long.driver_version = "identity".repeat(128);
            let path = expert_cache_path(Path::new(""), &long, "0123456789abcdef");
            assert!(path.as_os_str().len() < 255);
            long.driver_version.push('1');
            assert_ne!(
                path,
                expert_cache_path(Path::new(""), &long, "0123456789abcdef")
            );
        }
        #[cfg(feature = "cuda")]
        assert_eq!(
            expert_cache_path(Path::new(""), &key, "0123456789abcdef"),
            PathBuf::from(format!("experts-v4-{}-0123456789abcdef.json", key.tag()))
        );
        let host = ExpertHost {
            cpu: "fixture".into(),
            isa: "fixture".into(),
            affinity: "0-1".into(),
            threads: 2,
            llc_bytes: 128,
        };
        let geometry = ExpertGeometry {
            first_layer: 0,
            layers: 2,
            experts: 8,
            hidden: 16,
            intermediate: 8,
            top_k: 2,
        };
        let slot_bytes = crate::experts::catalogue::ExpertLayout::new(
            crate::model_spec::ExpertFormat::Bf16,
            &geometry,
        )?
        .slot_bytes();
        let mut cache = ExpertCache {
            schema: 4,
            form: Form::Lane16,
            expert_format: crate::model_spec::ExpertFormat::Bf16,
            slot_bytes,
            key: key.clone(),
            peer_key: None,
            host: host.clone(),
            geometry,
            copy_engines: 2,
            ring_experts: host.ring_experts(&geometry, slot_bytes)?,
            host_registration_bytes: 16 * slot_bytes,
            host_registration_seconds: [0.001; 3],
            transfers: [768, 1536]
                .map(|bytes| ExpertTransfer {
                    bytes,
                    h2d_seconds: [0.001; 5],
                    d2h_seconds: [0.002; 5],
                })
                .into(),
            peer_transfers: Vec::new(),
            service: [1, 2]
                .into_iter()
                .flat_map(|workers| {
                    EXPERT_SERVICE_ROWS.into_iter().flat_map(move |rows| {
                        [1, 2].into_iter().map(move |experts| ServiceCell {
                            workers,
                            rows,
                            experts,
                            seconds: 0.001,
                        })
                    })
                })
                .collect(),
        };
        let serialized = serde_json::to_vec(&cache)?;
        let decoded: ExpertCache = serde_json::from_slice(&serialized)?;
        assert_eq!(decoded.form, Form::Lane16);
        let bf16 = crate::model_spec::ExpertFormat::Bf16;
        let mismatch = decoded
            .check(&key, None, &host, &geometry, bf16, Form::Lane8)
            .err()
            .context("mismatched expert calibration form accepted")?;
        assert!(format!("{mismatch:#}").contains("expert calibration form"));
        let measured = cache.check(&key, None, &host, &geometry, bf16, Form::Lane16)?;
        cache.host_registration_bytes = 0;
        cache.host_registration_seconds = [0.001, 0.0, 0.0];
        assert_eq!(
            cache
                .check(&key, None, &host, &geometry, bf16, Form::Lane16)?
                .host_registration_bytes,
            0
        );
        cache.host_registration_bytes = 16 * slot_bytes;
        cache.host_registration_seconds = [0.001; 3];
        let mut invalid_registration = serde_json::to_value(&cache)?;
        invalid_registration["host_registration_bytes"] = serde_json::json!(u64::MAX);
        let invalid_registration: ExpertCache = serde_json::from_value(invalid_registration)?;
        assert!(
            invalid_registration
                .check(&key, None, &host, &geometry, bf16, Form::Lane16)
                .is_err()
        );
        assert_eq!(measured.host_registration_bytes, 16 * slot_bytes);
        for seconds in [[f64::NAN, 0.001, 0.001], [0.001, 0.0, 0.001]] {
            cache.host_registration_seconds = seconds;
            assert!(
                cache
                    .check(&key, None, &host, &geometry, bf16, Form::Lane16)
                    .is_err()
            );
        }
        cache.host_registration_seconds = [0.001; 3];
        cache.expert_format = crate::model_spec::ExpertFormat::Fp8W8a16;
        assert!(
            cache
                .check(&key, None, &host, &geometry, bf16, Form::Lane16)
                .is_err()
        );
        cache.expert_format = crate::model_spec::ExpertFormat::Bf16;
        cache.slot_bytes += 16;
        assert!(
            cache
                .check(&key, None, &host, &geometry, bf16, Form::Lane16)
                .is_err()
        );
        cache.slot_bytes = slot_bytes;
        assert_eq!(measured.h2d_bytes_per_second, 768000.0);
        assert_eq!(measured.d2h_bytes_per_second, 384000.0);
        assert_eq!(measured.copy_engines, 2);
        assert_eq!(measured.service.seconds(1, 1, 1)?, 0.001);
        assert_eq!(measured.service.seconds(64, 1, 1)?, 0.001);
        let large = cache.service.iter().position(|c| c.rows == 64).unwrap();
        let cell = cache.service.remove(large);
        assert!(
            cache
                .check(&key, None, &host, &geometry, bf16, Form::Lane16)
                .is_err()
        );
        cache.service.insert(large, cell);
        cache.transfers[0].d2h_seconds[0] = f64::NAN;
        assert!(
            cache
                .check(&key, None, &host, &geometry, bf16, Form::Lane16)
                .is_err()
        );
        cache.transfers[0].d2h_seconds[0] = 0.0;
        assert!(
            cache
                .check(&key, None, &host, &geometry, bf16, Form::Lane16)
                .is_err()
        );
        cache.transfers[0].d2h_seconds[0] = 0.002;
        cache.service[0].experts = 2;
        assert!(
            cache
                .check(&key, None, &host, &geometry, bf16, Form::Lane16)
                .is_err()
        );
        cache.service[0].experts = 1;
        cache.copy_engines = 0;
        assert!(
            cache
                .check(&key, None, &host, &geometry, bf16, Form::Lane16)
                .is_err()
        );
        cache.copy_engines = 2;
        cache.host.affinity = "2-3".into();
        assert!(
            cache
                .check(&key, None, &host, &geometry, bf16, Form::Lane16)
                .is_err()
        );
        cache.host = host.clone();
        cache.geometry.hidden += 4;
        assert!(
            cache
                .check(&key, None, &host, &geometry, bf16, Form::Lane16)
                .is_err()
        );
        cache.geometry = geometry;
        cache.key.binary_version = "changed".into();
        assert!(
            cache
                .check(&key, None, &host, &geometry, bf16, Form::Lane16)
                .is_err()
        );
        cache.key = key.clone();
        cache.transfers[0].bytes -= 1;
        assert!(
            cache
                .check(&key, None, &host, &geometry, bf16, Form::Lane16)
                .is_err()
        );
        cache.transfers[0].bytes += 1;
        cache.peer_key = Some(key.clone());
        assert!(
            cache
                .check(&key, Some(&key), &host, &geometry, bf16, Form::Lane16)
                .is_err()
        );
        cache.peer_transfers = PEER_TRANSFER_BYTES
            .map(|bytes| ExpertTransfer {
                bytes,
                h2d_seconds: [0.001; 5],
                d2h_seconds: [0.002; 5],
            })
            .into();
        let peer_measured = cache.check(&key, Some(&key), &host, &geometry, bf16, Form::Lane16)?;
        assert_eq!(peer_measured.peer_transfers.len(), 3);
        Ok(())
    }

    #[test]
    #[ignore = "requires exclusive CUDA calibration"]
    #[cfg(feature = "cuda")]
    fn expert_setup_smoke_gpu() -> Result<()> {
        let device = Device::new(0)?;
        let untimed_begin = device
            .upload
            .record_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))?;
        let untimed_end = device
            .upload
            .record_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))?;
        let untimed_error = untimed_begin
            .elapsed_ms(&untimed_end)
            .expect_err("untimed events produced elapsed time");
        ensure!(
            untimed_error.0 == sys::cudaError_enum::CUDA_ERROR_INVALID_HANDLE,
            "untimed expert transfer events returned {untimed_error:?}, expected CUDA_ERROR_INVALID_HANDLE"
        );
        println!("PASS expert_setup_event_control untimed=CUDA_ERROR_INVALID_HANDLE");
        measure_expert_transfer(&device, 4096)?;
        let host = ExpertHost::read()?;
        let cells = crate::cpu::expert_ffn::measure_service_table(
            crate::cpu::expert_ffn::Shape::new(16, 8)?,
            12,
            &[1],
            &[1],
            &[1],
            crate::model_spec::ExpertFormat::Bf16,
            Form::Lane8,
        )?;
        let table = crate::experts::plan::ServiceTable::new(&host.isa, cells)?;
        ensure!(
            table.seconds(1, 1, 1)? > 0.0,
            "invalid CPU smoke service time"
        );
        println!(
            "PASS expert_setup_smoke transfer_bytes=4096 directions=2 CPU_cells=1 host={}",
            serde_json::to_string(&host)?
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires exclusive CUDA calibration and an empty runtime directory"]
    #[cfg(feature = "cuda")]
    fn expert_setup_measurements_gpu() -> Result<()> {
        let model = PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
        let runtime = PathBuf::from(
            std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
        );
        let runtime = runtime_dir(&runtime, &model, true)?;
        ensure!(
            std::fs::read_dir(&runtime)?.next().is_none(),
            "expert measurement gate runtime directory must be empty: {}",
            runtime.display()
        );
        let spec = crate::model_spec::ModelSpec::read(&model)?;
        let geometry = crate::experts::catalogue::ExpertGeometry::from_model(&spec)?;
        let slot_bytes = crate::experts::catalogue::ExpertLayout::new(
            spec.expert_format.context("MoE expert_format missing")?,
            &geometry,
        )?
        .slot_bytes();
        super::super::engine::Engine::calibrate(
            &model,
            0,
            32,
            None,
            crate::backend::Settings {
                tree_builder: crate::backend::TreeBuilder::Waves,
                spec_budget: crate::backend::SpecBudget::Chain,
                spec_graph: false,
                draft_model: None,
                prefix_cache: false,
                device_budget_gib: None,
                kv_format: crate::kv::KvFormat::Bf16,
                runtime_dir: Some(runtime.clone()),
            },
        )?;
        let entries = std::fs::read_dir(&runtime)?.collect::<std::result::Result<Vec<_>, _>>()?;
        ensure!(
            entries.len() == 1,
            "expert measurement gate wrote {} files",
            entries.len()
        );
        let path = entries[0].path();
        let bytes = std::fs::read(&path)?;
        let modified = std::fs::metadata(&path)?.modified()?;
        let device = Device::new(0)?;
        let peer = device.peer()?;
        let measured: ExpertCache = serde_json::from_slice(&bytes)?;
        let measured = measured.check(
            &device.key,
            peer.as_ref().map(|p| &p.key),
            &ExpertHost::read()?,
            &geometry,
            spec.expert_format.context("MoE expert_format missing")?,
            Form::Lane8,
        )?;
        let reader = super::super::closure::Closure::new(false, "calibrate".into());
        let reused = load_experts(
            &device,
            &runtime,
            geometry,
            spec.expert_format.context("MoE expert_format missing")?,
            Form::Lane8,
            &reader,
        )?;
        assert_eq!(measured.h2d_bytes_per_second, reused.h2d_bytes_per_second);
        assert_eq!(measured.d2h_bytes_per_second, reused.d2h_bytes_per_second);
        assert_eq!(measured.copy_engines, reused.copy_engines);
        assert_eq!(
            measured.host_registration_bytes,
            reused.host_registration_bytes
        );
        assert_eq!(measured.service, reused.service);
        assert_eq!(std::fs::read(&path)?, bytes);
        assert_eq!(std::fs::metadata(&path)?.modified()?, modified);
        let (device_free, device_total) = device.ctx.mem_get_info()?;
        let available = crate::backend::setup::host_memory(Path::new("/"))?;
        let copies = measured.copy_engines.min(2);
        let reserves = crate::experts::plan::Reserves {
            device_fixed_bytes: device_total as u64 / 16,
            host_fixed_bytes: available / 16,
            residual_row_bytes: 0,
            normalized_row_bytes: 0,
            contribution_row_bytes: 0,
            done_row_bytes: 0,
            route_row_bytes: 0,
            prefill_staging_slots: copies,
            disk_ring_slots: copies,
        };
        let capacity = crate::experts::plan::capacity(
            &crate::experts::plan::PlanInputs {
                geometry,
                layout: crate::experts::catalogue::ExpertLayout::new(
                    spec.expert_format.context("MoE expert_format missing")?,
                    &geometry,
                )?,
                device_free_bytes: device_free as u64,
                host_available_bytes: available,
                h2d_bytes_per_second: measured.h2d_bytes_per_second,
                d2h_bytes_per_second: measured.d2h_bytes_per_second,
                copy_engines: measured.copy_engines,
                disk_readers: copies,
                host_registration_bytes: measured.host_registration_bytes,
                service: &measured.service,
                reserves: &reserves,
                span_rows: 1,
                wave_rows: 1,
            },
            1,
        )?;
        println!(
            "PASS expert_setup_capacity_probe {}",
            serde_json::json!({"pinned":capacity.pinned,"geometry":geometry,
                "slot_bytes":slot_bytes,"registered_bytes":measured.host_registration_bytes,
                "host_blocks":capacity.host_blocks,"spare_blocks":capacity.spare_blocks,
                "disk_bytes":capacity.disk_bytes,"device_free_bytes":device_free,
                "device_fixed_bytes":reserves.device_fixed_bytes,
                "host_available_bytes":available,"host_fixed_bytes":reserves.host_fixed_bytes,
                "prefill_staging_slots":copies,"disk_ring_slots":copies,
                "span_rows":1,"wave_rows":1,"admission_cap":1,
                "scope":"calibration capacity probe; model weights and inference workspace not loaded"})
        );
        let mut invalid: ExpertCache = serde_json::from_slice(&bytes)?;
        invalid.form = Form::Lane16;
        std::fs::write(&path, serde_json::to_vec(&invalid)?)?;
        let wrong_form = load_experts(
            &device,
            &runtime,
            geometry,
            spec.expert_format.context("MoE expert_format missing")?,
            Form::Lane8,
            &reader,
        );
        let error = wrong_form
            .err()
            .context("mismatched calibration form accepted at load")?;
        ensure!(
            format!("{error:#}").contains("expert calibration form"),
            "unexpected calibration error: {error:#}"
        );
        println!(
            "PASS expert_setup_form_control measured=Lane8 mismatched=Lane16 rejected={error}"
        );
        invalid.form = Form::Lane8;
        invalid.transfers[0].d2h_seconds[0] = 0.0;
        std::fs::write(&path, serde_json::to_vec(&invalid)?)?;
        let rejected = load_experts(
            &device,
            &runtime,
            geometry,
            spec.expert_format.context("MoE expert_format missing")?,
            Form::Lane8,
            &reader,
        );
        std::fs::write(&path, &bytes)?;
        assert!(rejected.is_err());
        device.upload.synchronize()?;
        device.stream.synchronize()?;
        println!(
            "PASS expert_setup_measurements cold_cells=true cache_reuse=byte_identical invalid_d2h=rejected"
        );
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn calibration_expected(
        c: &Config,
        values: &[bf16],
        shape: crate::backend::setup::MultiShape,
        prefix: usize,
        tree: bool,
    ) -> Vec<f64> {
        let mut expected = vec![0.0; shape.rows * c.kv_dim()];
        let mut masks = vec![1u64; shape.rows];
        for row in 1..shape.rows {
            masks[row] = masks[(row - 1) / 4] | (1u64 << row);
        }
        for head in 0..c.num_key_value_heads {
            for dim in 0..c.head_dim {
                let value = |position: usize| {
                    values[(head * shape.capacity + position) * c.head_dim + dim].to_f32() as f64
                };
                let sum: f64 = (0..prefix).map(value).sum();
                for row in 0..shape.rows {
                    let (extra, count) = if shape.rows == 1 {
                        (0.0, 0)
                    } else if tree {
                        let positions =
                            (0..shape.rows).filter(|&col| masks[row] & (1u64 << col) != 0);
                        (
                            positions.map(|col| value(prefix + col)).sum(),
                            masks[row].count_ones() as usize,
                        )
                    } else {
                        let count = if shape.causal { row + 1 } else { shape.rows };
                        ((0..count).map(|col| value(prefix + col)).sum(), count)
                    };
                    expected[(row * c.num_key_value_heads + head) * c.head_dim + dim] =
                        (sum + extra) / (prefix + count) as f64;
                }
            }
        }
        expected
    }

    #[cfg(feature = "cuda")]
    fn calibration_attention_cell(
        d: &Device,
        ops: &Ops,
        c: &Config,
        dir: &Path,
        shape: crate::backend::setup::MultiShape,
        tree: bool,
    ) -> Result<()> {
        use super::super::{flash::Shape, verification::Verification};
        use crate::backend::setup::attention_lengths;
        let crate::backend::setup::MultiShape {
            capacity,
            rows,
            causal,
        } = shape;
        let lengths = attention_lengths(capacity, if rows == 1 { 0 } else { rows })?;
        let bucket = attention_bucket(capacity)?;
        let writer = super::super::closure::Closure::new(true, "capacity calibration gate".into());
        let reader = super::super::closure::Closure::new(false, "capacity calibration gate".into());
        let cold = Instant::now();
        let (plan, mut decode, mut multi, path) = if rows == 1 {
            let calibrated = load(d, ops, c, dir, capacity, &writer)?;
            let plan = calibrated.choose(capacity)?.0;
            let path = cache_path(dir, &d.key, bucket, capacity, head_geometry(c));
            let bytes = std::fs::read(&path)?;
            let hit = load(d, ops, c, dir, capacity, &reader)?;
            ensure!(
                hit.hit && std::fs::read(&path)? == bytes,
                "decode cache hit changed bytes"
            );
            let wrong = if capacity == 131072 {
                capacity - 1
            } else {
                capacity + 1
            };
            ensure!(
                hit.choose(wrong).is_err(),
                "decode accepted another capacity"
            );
            (
                plan,
                Some(Attention::candidate(
                    &d.ctx, &d.stream, c, capacity, plan, false,
                )?),
                None,
                path,
            )
        } else {
            let calibrated = if tree {
                super::super::multi_calibrate::load_tree(d, ops, c, dir, rows, capacity, &writer)?
            } else {
                super::super::multi_calibrate::load(d, ops, c, dir, shape, &writer)?
            };
            let plan = calibrated.choose(capacity)?.0;
            let path = super::super::multi_calibrate::cache_path(
                dir,
                &d.key,
                bucket,
                shape,
                tree,
                head_geometry(c),
            );
            let bytes = std::fs::read(&path)?;
            let hit = if tree {
                super::super::multi_calibrate::load_tree(d, ops, c, dir, rows, capacity, &reader)?
            } else {
                super::super::multi_calibrate::load(d, ops, c, dir, shape, &reader)?
            };
            ensure!(
                std::fs::read(&path)? == bytes,
                "multi cache hit changed bytes"
            );
            let wrong = if capacity == 131072 {
                capacity - 1
            } else {
                capacity + 1
            };
            ensure!(
                hit.choose(wrong).is_err(),
                "multi accepted another capacity"
            );
            (
                plan.launch,
                None,
                Some(Verification::with_plan(&d.ctx, &d.stream, c, shape, plan)?),
                path,
            )
        };
        let cold_and_reload_s = cold.elapsed().as_secs_f64();
        let cache: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
        ensure!(
            cache["capacity"].as_u64() == Some(capacity as u64),
            "calibration capacity differs from allocation"
        );
        let cold_ms = cache["wall_ms"]
            .as_f64()
            .context("calibration wall_ms missing")?;
        let s = &d.stream;
        let q = s.alloc_zeros::<bf16>(rows * c.qkv_dim())?;
        let k = s.alloc_zeros::<bf16>(capacity * c.kv_dim())?;
        let values: Vec<_> = (0..capacity * c.kv_dim())
            .map(|i| bf16::from_f32(((i * 37 + i / 128 * 11) % 263) as f32 / 512.0 - 131.0 / 512.0))
            .collect();
        let v = s.clone_htod(&values)?;
        let mut out = s.alloc_zeros::<bf16>(rows * c.hidden_size)?;
        let mut prefix = s.alloc_zeros::<i32>(1)?;
        let mut masks = vec![1u64; rows];
        for row in 1..rows {
            masks[row] = masks[(row - 1) / 4] | (1u64 << row);
        }
        let ancestors = s.clone_htod(&masks)?;
        for length in lengths {
            ensure!(
                length + if rows == 1 { 0 } else { rows } <= capacity,
                "calibration evaluation exceeds capacity"
            );
            s.memcpy_htod(&[length as i32], &mut prefix)?;
            let mut launch = |out: &mut cudarc::driver::CudaSlice<bf16>| -> Result<()> {
                if let Some(op) = &mut decode {
                    return op.run(s, &q, &k, &v, out, &prefix);
                }
                let op = multi.as_mut().context("multi operation missing")?;
                let geometry = Shape {
                    rows,
                    start: 0,
                    q_heads: c.num_attention_heads,
                    kv_heads: c.num_key_value_heads,
                    capacity,
                    head_dim: c.head_dim,
                    causal,
                    window_left: None,
                };
                if tree {
                    op.run_tree(
                        super::super::verification::Query {
                            qkv: &q,
                            k: &k,
                            v: &v,
                            out,
                            prefix: &prefix,
                            shape: geometry,
                        },
                        &ancestors,
                    )
                } else {
                    op.run(&q, &k, &v, out, &prefix, geometry)
                }
            };
            launch(&mut out)?;
            let eager = s.clone_dtoh(&out)?;
            ensure!(
                eager.iter().all(|v| v.is_finite()),
                "nonfinite selected attention output"
            );
            let expected = calibration_expected(c, &values, shape, length, tree);
            let (error, ratio) = uniform_attention_error(
                c,
                eager.iter().map(|v| v.to_f32()),
                &expected,
                plan.chunk,
                length + if rows == 1 { 0 } else { rows },
                0.5,
            );
            ensure!(
                ratio <= 1.0,
                "DEFECT selected calibration attention error={error} error/bound={ratio} C={capacity} R={rows} tree={tree}"
            );
            s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let launch_result = launch(&mut out);
            let graph = s.end_capture(sys::CUgraphInstantiate_flags(0));
            launch_result?;
            let graph = graph?.context("selected attention graph missing")?;
            graph.launch()?;
            let actual = s.clone_dtoh(&out)?;
            ensure!(
                actual
                    .iter()
                    .zip(&eager)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "DEFECT selected attention graph/eager bits differ"
            );
        }
        println!(
            "PASS calibration_attention_capacity C={capacity} R={rows} causal={causal} tree={tree} lengths={lengths:?} kv=[2,{capacity},128] cold_ms={cold_ms} cold_and_reload_s={cold_and_reload_s} cache_reuse=byte_identical uniform_bound=1 graph_eager_bits=0"
        );
        Ok(())
    }

    #[test]
    #[ignore = "exclusive CUDA, FF_ARGMAX_MODEL and an empty FLYINGFISH_RUNTIME_DIR"]
    #[cfg(feature = "cuda")]
    fn calibration_identity_capacity_gpu() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let model =
            PathBuf::from(std::env::var_os("FF_ARGMAX_MODEL").context("FF_ARGMAX_MODEL missing")?);
        let c = Config::read(&model)?;
        ensure!(
            c.hidden_size == 2048
                && c.num_attention_heads == 16
                && c.num_key_value_heads == 2
                && c.head_dim == 128,
            "calibration gate requires native MiniCPM5-2B geometry"
        );
        let dir = runtime_dir(
            &PathBuf::from(
                std::env::var_os("FLYINGFISH_RUNTIME_DIR")
                    .context("FLYINGFISH_RUNTIME_DIR missing")?,
            ),
            &model,
            true,
        )?;
        let d = Device::new(0)?;
        let ops = Ops::new(&d.ctx)?;
        d.finish_upload()?;
        let mut defects = 0;
        let mut cells = 0;
        for capacity in [1, 64, 257, 1023, 1312, 2049, 16385, 49153, 98305, 131072] {
            for (rows, causal, tree) in [
                (1, false, false),
                (7, false, false),
                (8, true, false),
                (16, false, true),
                (64, false, true),
            ] {
                if capacity < rows {
                    continue;
                }
                cells += 1;
                let shape = crate::backend::setup::MultiShape {
                    capacity,
                    rows,
                    causal,
                };
                if let Err(error) = calibration_attention_cell(&d, &ops, &c, &dir, shape, tree) {
                    let message = format!("{error:#}");
                    ensure!(
                        message.contains("DEFECT") || message.contains("reference mismatch"),
                        "RUNNER FAIL calibration C={capacity} R={rows} tree={tree}: {message}"
                    );
                    defects += 1;
                    println!(
                        "DEFECT calibration_attention_capacity C={capacity} R={rows} causal={causal} tree={tree} error={error:#}"
                    );
                }
            }
        }
        if let Err(error) = super::super::blas::Blas::calibration_identity_gate(&d, &ops, &dir) {
            ensure!(
                format!("{error:#}").contains("DEFECT"),
                "RUNNER FAIL Lt identity: {error:#}"
            );
            defects += 1;
            println!("DEFECT calibration_lt_identity error={error:#}");
        }
        d.stream.synchronize()?;
        println!(
            "{} calibration_identity_capacity cells={cells} defects={defects}",
            if defects == 0 { "PASS" } else { "DEFECT" }
        );
        ensure!(defects == 0, "DEFECT calibration gate cells={defects}");
        Ok(())
    }

    #[test]
    #[cfg(feature = "cuda")]
    fn qpack_candidates_derive_from_gqa_ratio() {
        assert_eq!(qpack_candidates(8), vec![2, 4]);
        assert_eq!(qpack_candidates(4), vec![2, 4]);
        assert_eq!(qpack_candidates(16), vec![2, 4]);
        assert_eq!(qpack_candidates(2), vec![2]);
        assert_eq!(qpack_candidates(7), vec![1]);
        assert_eq!(qpack_candidates(1), vec![1]);
        for bucket in 0..crate::backend::setup::ATTENTION_CAPACITIES.len() {
            let mut baseline = Vec::new();
            for &chunk in attention_chunks(bucket) {
                for qpack in [2, 4] {
                    for threads in [128, 256] {
                        for merge_threads in [256, 512] {
                            baseline.push(AttentionPlan {
                                chunk,
                                qpack,
                                threads,
                                merge_threads,
                            });
                        }
                    }
                }
            }
            assert_eq!(plans(bucket, 8), baseline, "GQA 8 baseline unchanged");
            let gqa7 = plans(bucket, 7);
            assert_eq!(
                gqa7.len(),
                baseline.len() / 2,
                "GQA 7 has one candidate set"
            );
            assert!(gqa7.iter().all(|p| p.qpack == 1), "GQA 7 admits only QP=1");
        }
    }

    #[test]
    #[cfg(feature = "cuda")]
    fn cache_requires_measured_bucket_and_complete_candidates() -> Result<()> {
        let gqa = 8usize;
        let q_heads = 16usize;
        let config = |q_heads: usize, kv_heads: usize| -> Result<Config> {
            Ok(serde_json::from_value(serde_json::json!({
                "model_type": "test", "hidden_size": 2048, "intermediate_size": 6144,
                "num_hidden_layers": 1, "num_attention_heads": q_heads,
                "num_key_value_heads": kv_heads, "head_dim": 128, "vocab_size": 32,
                "max_position_embeddings": 131072, "rms_norm_eps": 1e-6, "rope_theta": 1e6,
                "rope_scaling": null, "hidden_act": "silu", "tie_word_embeddings": false,
                "torch_dtype": "bfloat16", "eos_token_id": 1
            }))?)
        };
        let heads = head_geometry(&config(q_heads, q_heads / gqa)?);
        let more_q = head_geometry(&config(2 * q_heads, q_heads / gqa)?);
        let more_kv = head_geometry(&config(q_heads, 2 * q_heads / gqa)?);
        let mut narrow = config(q_heads, q_heads / gqa)?;
        narrow.head_dim = 64;
        let narrow = head_geometry(&narrow);
        assert_eq!(heads, [16, 2, 256]);
        assert_eq!(
            driver_release(
                "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64 595.99.02 Release Build"
            )?,
            "595.99.02"
        );
        assert!(driver_release("NVRM version: unavailable").is_err());
        assert!(driver_release("GCC version: 13.3.0").is_err());
        for (bucket, &capacity) in crate::backend::setup::ATTENTION_CAPACITIES
            .iter()
            .enumerate()
        {
            let lengths = attention_lengths(capacity, 0)?;
            let length = lengths[0];
            let key = CacheKey {
                device_uuid: "test".into(),
                driver_version: "test".into(),
                binary_version: "test".into(),
                cublaslt_version: 130201,
            };
            let mut trials = Vec::new();
            let mut phase1 = Vec::new();
            for plan in plans(bucket, gqa) {
                if bucket >= 3 {
                    let o = Occupancy {
                        plan,
                        blocks: capacity.div_ceil(plan.chunk) * (q_heads / plan.qpack),
                        active_per_sm: 8,
                    };
                    let fits = o.fits(128);
                    phase1.push(o);
                    if !fits {
                        continue;
                    }
                }
                let median_us = (trials.len() + 1) as f64;
                trials.push(Trial {
                    length,
                    plan,
                    samples: 1,
                    median_us,
                    p10_us: median_us,
                    p90_us: median_us,
                    wall_ms: 1.0,
                    max_abs_error: 0.0,
                    evaluation_lengths: lengths,
                });
            }
            let mut cache = Cache {
                schema: 4,
                heads,
                key,
                winner: trials[0].plan,
                bucket,
                capacity,
                lengths: LENGTHS,
                trials,
                sms: 128,
                phase1,
                wall_ms: 1.0,
            };
            check(&cache, &cache.key, capacity, heads)?;
            assert!(check(&cache, &cache.key, capacity - 1, heads).is_err());
            let mut stale = cache.key.clone();
            stale.cublaslt_version += 1;
            assert!(check(&cache, &stale, capacity, heads).is_err());
            let winner = cache.winner;
            cache.winner = cache.trials[1].plan;
            assert!(check(&cache, &cache.key, capacity, heads).is_err());
            cache.winner = winner;
            if bucket >= 3 {
                cache.phase1[0].blocks += 1;
                assert!(check(&cache, &cache.key, capacity, heads).is_err());
                cache.phase1[0].blocks -= 1;
            }
            cache.schema = 3;
            assert!(check(&cache, &cache.key, capacity, heads).is_err());
            cache.schema = 4;
            for other in [more_q, more_kv, narrow] {
                assert!(check(&cache, &cache.key, capacity, other).is_err());
                assert_ne!(
                    cache_path(Path::new(""), &cache.key, bucket, capacity, heads),
                    cache_path(Path::new(""), &cache.key, bucket, capacity, other)
                );
            }
            cache.trials[0].evaluation_lengths[3] = capacity + 1;
            assert!(check(&cache, &cache.key, capacity, heads).is_err());
            cache.trials[0].evaluation_lengths = lengths;
            cache.trials.pop();
            assert!(check(&cache, &cache.key, capacity, heads).is_err());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(feature = "cuda")]
    fn driver_release_accepts_two_and_three_component_versions() -> Result<()> {
        assert_eq!(
            driver_release(
                "NVRM version: NVIDIA UNIX x86_64 Kernel Module  550.67  Tue Mar 12 23:54:15 UTC 2024"
            )?,
            "550.67"
        );
        assert_eq!(
            driver_release(
                "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64 570.133 Release Build"
            )?,
            "570.133"
        );
        assert_eq!(
            driver_release(
                "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64 595.99.02 Release Build"
            )?,
            "595.99.02"
        );
        assert!(driver_release("NVRM version: 550 Release").is_err());
        assert!(driver_release("NVRM version: 550.67.1.2 Release").is_err());
        assert!(driver_release("NVRM version: 550..67 Release").is_err());
        assert!(driver_release("NVRM version: 550.67a Release").is_err());
        Ok(())
    }

    #[test]
    #[cfg(feature = "cuda")]
    fn multiwave_occupancy_preserves_4090_and_enables_t4_a4000() -> Result<()> {
        let key = CacheKey {
            device_uuid: "test".into(),
            driver_version: "550.67".into(),
            binary_version: "hash64-0000000000000001".into(),
            cublaslt_version: 130201,
        };
        let overflow_probe = Occupancy {
            plan: AttentionPlan {
                chunk: 256,
                qpack: 1,
                threads: 128,
                merge_threads: 256,
            },
            blocks: 1024,
            active_per_sm: usize::MAX,
        };
        assert!(overflow_probe.fits(2));
        assert_eq!(overflow_probe.waves(2), 1);

        // T4 (40 SMs, Qwen GQA=7, q_heads=28) and A4000 (48 SMs, GQA=4, q_heads=32) at bucket >= 3
        // where no candidate fits in 1 wave at active_per_sm=2.
        for (sms, q_heads, gqa, bucket, active_per_sm, expected_min_waves) in [
            (40usize, 28usize, 7usize, 3usize, 2usize, true),
            (48usize, 32usize, 4usize, 4usize, 2usize, true),
            (128usize, 16usize, 8usize, 3usize, 8usize, false),
        ] {
            let capacity = crate::backend::setup::ATTENTION_CAPACITIES[bucket];
            let lengths = attention_lengths(capacity, 0)?;
            let length = lengths[0];
            let all_plans = plans(bucket, gqa);
            let phase1: Vec<_> = all_plans
                .iter()
                .map(|&plan| Occupancy {
                    plan,
                    blocks: capacity.div_ceil(plan.chunk) * (q_heads / plan.qpack),
                    active_per_sm,
                })
                .collect();
            let wave_limit = eligible_wave_limit(&phase1, sms);
            if expected_min_waves {
                assert!(
                    wave_limit > 1,
                    "expected multi-wave tier for sms={sms} q_heads={q_heads} bucket={bucket}"
                );
                assert!(phase1.iter().all(|o| !o.fits(sms)));
            } else {
                assert_eq!(wave_limit, 1, "4090 must stay strictly 1-wave");
            }
            let mut trials = Vec::new();
            for o in &phase1 {
                if o.waves(sms) <= wave_limit {
                    let median_us = (trials.len() + 1) as f64;
                    trials.push(Trial {
                        length,
                        plan: o.plan,
                        samples: 8,
                        median_us,
                        p10_us: median_us * 0.9,
                        p90_us: median_us * 1.1,
                        wall_ms: 1.0,
                        max_abs_error: 0.0,
                        evaluation_lengths: lengths,
                    });
                }
            }
            assert!(!trials.is_empty());
            let heads = [q_heads, q_heads / gqa, 128 * (q_heads / gqa)];
            let mut cache = Cache {
                schema: 4,
                heads,
                key: key.clone(),
                winner: trials[0].plan,
                bucket,
                capacity,
                lengths: LENGTHS,
                trials,
                sms,
                phase1,
                wall_ms: 1.0,
            };
            check(&cache, &key, capacity, heads)?;
            // Stored and requested alike: no KV heads, no query heads, no KV width, and (with more than one KV head) query
            // heads or KV width that the KV heads do not divide.
            let [_, kv_heads, kv_dim] = heads;
            let mut bad = vec![
                [q_heads, 0, kv_dim],
                [0, kv_heads, kv_dim],
                [q_heads, kv_heads, 0],
            ];
            if kv_heads > 1 {
                bad.push([q_heads + 1, kv_heads, kv_dim]);
                bad.push([q_heads, kv_heads, kv_heads + 1]);
            }
            for geometry in bad {
                cache.heads = geometry;
                assert!(
                    check(&cache, &key, capacity, geometry).is_err(),
                    "{geometry:?}"
                );
            }
            cache.heads = heads;

            let orig_p90 = cache.trials[0].p90_us;
            cache.trials[0].p90_us = f64::NAN;
            assert!(check(&cache, &key, capacity, heads).is_err());
            cache.trials[0].p90_us = 0.0;
            assert!(check(&cache, &key, capacity, heads).is_err());
            cache.trials[0].p90_us = orig_p90;

            let orig_p10 = cache.trials[0].p10_us;
            cache.trials[0].p10_us = f64::NAN;
            assert!(check(&cache, &key, capacity, heads).is_err());
            cache.trials[0].p10_us = 0.0;
            assert!(check(&cache, &key, capacity, heads).is_err());
            cache.trials[0].p10_us = orig_p10;
        }
        Ok(())
    }

    #[test]
    #[cfg(feature = "cuda")]
    fn sorted_percentile_matches_verify_percentile() -> Result<()> {
        for raw in [
            vec![42.5],
            vec![12.0, 3.0, 9.5, 1.25, 18.75],
            vec![7.0, 2.0, 10.0, 4.0, 8.0, 1.0, 6.0, 5.0],
        ] {
            let mut sorted = raw.clone();
            sorted.sort_by(f64::total_cmp);
            for q in [0.1, 0.5, 0.9] {
                let expected = percentile("p9.ref", &raw, q)?;
                let actual = sorted_percentile("p9.sorted", &sorted, q)?;
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
        Ok(())
    }

    #[test]
    fn expert_cache_rejects_same_slot_bytes_different_format() -> Result<()> {
        use crate::experts::{catalogue::ExpertGeometry, plan::ServiceCell};
        use crate::model_spec::ExpertFormat;
        let key = CacheKey {
            device_uuid: "fixture".into(),
            driver_version: "fixture".into(),
            binary_version: "fixture".into(),
            cublaslt_version: 130201,
        };
        let host = ExpertHost {
            cpu: "fixture".into(),
            isa: "fixture".into(),
            affinity: "0-1".into(),
            threads: 2,
            llc_bytes: 128,
        };
        let geometry = ExpertGeometry {
            first_layer: 0,
            layers: 2,
            experts: 8,
            hidden: 16,
            intermediate: 8,
            top_k: 2,
        };
        let bf16_slot =
            crate::experts::catalogue::ExpertLayout::new(ExpertFormat::Bf16, &geometry)?
                .slot_bytes();
        let sep_slot =
            crate::experts::catalogue::ExpertLayout::new(ExpertFormat::Bf16Separate, &geometry)?
                .slot_bytes();
        assert_eq!(bf16_slot, sep_slot);
        let cache = ExpertCache {
            schema: 4,
            form: Form::Lane16,
            expert_format: ExpertFormat::Bf16Separate,
            slot_bytes: sep_slot,
            key: key.clone(),
            peer_key: None,
            host: host.clone(),
            geometry,
            copy_engines: 2,
            ring_experts: host.ring_experts(&geometry, sep_slot)?,
            host_registration_bytes: 0,
            host_registration_seconds: [0.001, 0.0, 0.0],
            transfers: [bf16_slot, 2 * bf16_slot]
                .map(|bytes| ExpertTransfer {
                    bytes,
                    h2d_seconds: [0.001; 5],
                    d2h_seconds: [0.002; 5],
                })
                .into(),
            peer_transfers: Vec::new(),
            service: [1, 2]
                .into_iter()
                .flat_map(|workers| {
                    EXPERT_SERVICE_ROWS.into_iter().flat_map(move |rows| {
                        [1, 2].into_iter().map(move |experts| ServiceCell {
                            workers,
                            rows,
                            experts,
                            seconds: 0.001,
                        })
                    })
                })
                .collect(),
        };
        cache.check(
            &key,
            None,
            &host,
            &geometry,
            ExpertFormat::Bf16Separate,
            Form::Lane16,
        )?;
        let err = cache
            .check(
                &key,
                None,
                &host,
                &geometry,
                ExpertFormat::Bf16,
                Form::Lane16,
            )
            .err()
            .context("Bf16Separate cache accepted for Bf16 request")?;
        assert!(format!("{err:#}").contains("expert calibration format"));
        Ok(())
    }

    #[test]
    fn expert_transfer_tile_fill_and_check_match_mod251() -> Result<()> {
        for len in [0usize, 1, 250, 251, 252, 502, 4096] {
            let mut buf = vec![0xA5u8; len];
            fill_expert_transfer_pattern(&mut buf);
            for (i, &b) in buf.iter().enumerate() {
                assert_eq!(b, (i % 251) as u8);
            }
            check_expert_transfer(&buf)?;
            if len > 0 {
                for idx in [0, len / 2, len - 1] {
                    buf[idx] ^= 1;
                    let err = check_expert_transfer(&buf)
                        .err()
                        .context("corrupted transfer accepted")?;
                    assert!(
                        format!("{err:#}").contains(&format!("expert transfer byte {idx}:")),
                        "unexpected mismatch message: {err:#}"
                    );
                    buf[idx] ^= 1;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn parse_cpu_list_handles_ranges_singles_and_rejects_reversed() -> Result<()> {
        let mut allowed = parse_cpu_list("0-3,8,10-12")?;
        let online = parse_cpu_list("0-1,8,11-15")?;
        allowed.retain(|cpu| online.contains(cpu));
        assert_eq!(
            allowed.into_iter().collect::<Vec<_>>(),
            vec![0, 1, 8, 11, 12]
        );
        assert!(parse_cpu_list("4-2").is_err());
        assert!(parse_cpu_list("x").is_err());
        Ok(())
    }
}
