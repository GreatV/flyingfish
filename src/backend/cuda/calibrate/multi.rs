use crate::backend::cuda::Device;
use crate::backend::cuda::calibrate;
use crate::backend::cuda::ops::attention::flash::Shape;
use crate::backend::cuda::ops::attention::verification::Query;
use crate::backend::cuda::ops::attention::verification::Verification;
use crate::backend::cuda::ops::attention::verification::phase1_residency;
use crate::backend::cuda::ops::common::Ops;
use crate::backend::cuda::ops::common::grid;
use crate::backend::cuda::random;
use crate::backend::setup::ATTENTION_LENGTHS;
use crate::backend::setup::AttentionPlan;
use crate::backend::setup::CacheKey;
use crate::backend::setup::DeviceArchitecture;
use crate::backend::setup::MultiImpl;
use crate::backend::setup::MultiPlan;
use crate::backend::setup::MultiShape;
use crate::backend::setup::Selection;
use crate::backend::setup::attention_bucket;
use crate::backend::setup::attention_chunks;
use crate::backend::setup::attention_lengths;
use crate::model_spec::config::Config;
use anyhow::{Context, Result, ensure};
use cudarc::driver::{PushKernelArg, sys};
use half::{bf16, f16};
use serde::{Deserialize, Serialize};
use std::{
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

const LENGTHS: [usize; 5] = ATTENTION_LENGTHS;

#[derive(Serialize, Deserialize)]
struct Trial {
    bucket: usize,
    plan: MultiPlan,
    samples: usize,
    median_us: f64,
    p90_us: f64,
    p10_us: f64,
    max_abs_error: f64,
}

#[derive(Serialize, Deserialize)]
struct Cache {
    key: CacheKey,
    heads: [usize; 3],
    rows: usize,
    causal: bool,
    tree: bool,
    winner: MultiPlan,
    bucket: usize,
    capacity: usize,
    evaluation_lengths: [usize; 4],
    schema: u32,
    lengths: [usize; 5],
    trials: Vec<Trial>,
    wall_ms: f64,
}

#[derive(Serialize)]
pub struct Calibrated {
    cache: Cache,
    hit: bool,
    path: PathBuf,
}

impl Calibrated {
    pub fn choose(&self, capacity: usize) -> Result<(MultiPlan, Selection)> {
        let bucket = attention_bucket(capacity)?;
        ensure!(
            self.cache.bucket == bucket && self.cache.capacity == capacity,
            "multi calibration bucket does not match capacity"
        );
        eprintln!(
            "{}",
            serde_json::json!({"attention_calibration_selection":{"capacity":capacity,"bucket":bucket,"measured_length":self.cache.evaluation_lengths[0],"plan":self.cache.winner}})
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

#[derive(Clone, Copy)]
struct Budget {
    kv_bytes_per_token: usize,
    l2_bytes: usize,
    sms: usize,
    /// Resident phase-1 blocks per SM, one entry per phase-1 body in
    /// `MultiImpl` order: V1, Tcmqa, TcmqaW, TcmqaWs.
    phase1_resident: [usize; 4],
    kv_heads: usize,
    warp: usize,
}

fn native_draft_half(arch: &DeviceArchitecture, causal: bool, tree: bool) -> bool {
    !causal && !tree && arch.fp16_stored_half()
}

pub(super) fn fixture_words(mut values: Vec<bf16>, native_half: bool) -> Result<Vec<bf16>> {
    if native_half {
        for word in &mut values {
            let value = word.to_f32();
            ensure!(
                value.is_finite() && value.abs() <= f16::MAX.to_f32(),
                "attention calibration input {value} outside finite FP16 range"
            );
            *word = bf16::from_bits(f16::from_f32(value).to_bits());
        }
    }
    Ok(values)
}

pub(super) fn fixture_value(word: bf16, native_half: bool) -> f32 {
    if native_half {
        f16::from_bits(word.to_bits()).to_f32()
    } else {
        word.to_f32()
    }
}

fn budget(d: &Device, c: &Config, shape: MultiShape, tree: bool) -> Result<Budget> {
    let native_half = native_draft_half(&d.info.arch, shape.causal, tree);
    Ok(Budget {
        kv_bytes_per_token: c.kv_dim() * std::mem::size_of::<bf16>() * 2,
        l2_bytes: d.info.l2_bytes,
        sms: d.info.sms,
        phase1_resident: phase1_residency(&d.ctx, native_half)?,
        kv_heads: c.num_key_value_heads,
        warp: d.info.warp,
    })
}

/// Phase-1 CTAs that fit on the whole device: SM count times the driver-reported
/// resident blocks per SM for that implementation's block size and dynamic
/// shared memory.
fn phase1_slots(budget: Budget, implementation: MultiImpl) -> usize {
    budget.sms * budget.phase1_resident[implementation.phase1() as usize].max(1)
}

/// 64-position-step chunks whose phase-1 grid fills at most one and two whole waves of resident CTAs.
/// The grid is ceil(capacity / chunk) chunks per KV head times the row tiles.
fn wave_chunks(
    capacity: usize,
    rows: usize,
    kv_heads: usize,
    budget: Budget,
    implementation: MultiImpl,
) -> Vec<usize> {
    let tiles = (8 * rows)
        .div_ceil(implementation.phase1_tile_rows())
        .max(1);
    let per_wave = (phase1_slots(budget, implementation) / (kv_heads * tiles)).max(1);
    let work = capacity;
    let mut chunks: Vec<usize> = [1usize, 2]
        .into_iter()
        .map(|waves| work.div_ceil(per_wave * waves).div_ceil(64) * 64)
        .collect();
    chunks.sort_unstable();
    chunks.dedup();
    chunks
}

/// Baseline chunk candidates, always offered alongside the derived ones.
fn baseline_chunks(bucket: usize, rows: usize) -> [usize; 2] {
    match (bucket, rows) {
        (0, 1..=32) => [64, 128],
        (0, _) => [128, 64],
        (1, 1..=8) => [128, 256],
        (1, 9..=32) => [256, 128],
        (1, _) => [512, 256],
        (2, 1..=8) => [256, 512],
        (2, 9..=16) => [512, 1024],
        (2, 17..=32) => [1024, 512],
        (2, _) => [2048, 1024],
        (3, 1..=8) => [512, 1024],
        (3, 9..=16) => [1024, 2048],
        (3, 17..=32) => [2048, 1024],
        (3, _) => [4096, 2048],
        (4, 1..=8) => [1024, 2048],
        (4, 9..=16) => [2048, 4096],
        (4, 17..=32) => [4096, 2048],
        (4, _) => [4096, 2048],
        _ => unreachable!(),
    }
}

fn candidates(shape: MultiShape, tree: bool, budget: Budget) -> Result<Vec<MultiPlan>> {
    let rows = shape.rows;
    let causal = shape.causal;
    ensure!(
        (1..=64).contains(&rows),
        "multi attention M must be within 1..64"
    );
    ensure!(!(tree && causal), "tree attention cannot be causal");
    ensure!(
        budget.sms > 0 && budget.kv_heads > 0 && budget.warp > 0,
        "invalid multi attention device budget"
    );
    let bucket = attention_bucket(shape.capacity)?;
    let length = attention_lengths(shape.capacity, shape.rows)?[0];
    let mut plans = Vec::new();
    if causal && !tree && rows <= 16 {
        for &chunk in attention_chunks(bucket) {
            for qpack in [1, 2, 4, 8] {
                for threads in [128, 256] {
                    plans.push(MultiPlan {
                        implementation: MultiImpl::V1,
                        launch: AttentionPlan {
                            chunk,
                            qpack,
                            threads,
                            merge_threads: 256,
                        },
                    });
                }
            }
        }
    }
    let has_tcmqa = budget.phase1_resident[MultiImpl::Tcmqa as usize] > 0;
    let has_wide = 8 * rows > 64 && length * budget.kv_bytes_per_token > budget.l2_bytes;
    let has_tcmqa_w = has_wide && budget.phase1_resident[MultiImpl::TcmqaW as usize] > 0;
    let has_tcmqa_ws = has_wide && budget.phase1_resident[MultiImpl::TcmqaWs as usize] > 0;
    // Chunk lattice shared by active phase-1 variants: baseline seeds plus resident whole-wave chunks.
    if has_tcmqa || has_tcmqa_w || has_tcmqa_ws {
        let mut chunks: Vec<usize> = baseline_chunks(bucket, rows).to_vec();
        for implementation in [MultiImpl::Tcmqa, MultiImpl::TcmqaW, MultiImpl::TcmqaWs] {
            if budget.phase1_resident[implementation as usize] > 0 {
                chunks.extend(wave_chunks(
                    shape.capacity,
                    rows,
                    budget.kv_heads,
                    budget,
                    implementation,
                ));
            }
        }
        chunks.sort_unstable();
        chunks.dedup();
        if has_tcmqa {
            for &chunk in &chunks {
                plans.push(MultiPlan {
                    implementation: MultiImpl::Tcmqa,
                    launch: AttentionPlan {
                        chunk,
                        qpack: 8,
                        threads: 128,
                        merge_threads: 256,
                    },
                });
            }
        }
        // 128-row tile variant: offered when rows span two or more 64-row tiles and one layer's K/V prefix exceeds L2.
        if has_tcmqa_w {
            for &chunk in &chunks {
                plans.push(MultiPlan {
                    implementation: MultiImpl::TcmqaW,
                    launch: AttentionPlan {
                        chunk,
                        qpack: 8,
                        threads: 256,
                        merge_threads: 256,
                    },
                });
            }
        }
        if has_tcmqa_ws {
            for &chunk in &chunks {
                plans.push(MultiPlan {
                    implementation: MultiImpl::TcmqaWs,
                    launch: AttentionPlan {
                        chunk,
                        qpack: 8,
                        threads: 256,
                        merge_threads: 256,
                    },
                });
            }
        }
    }
    ensure!(
        !plans.is_empty(),
        "no supported multi attention candidates for rows={rows} causal={causal} tree={tree}"
    );
    if bucket < 2 {
        let capacity = shape.capacity;
        let short: Vec<_> = plans
            .iter()
            .filter_map(|p| {
                let implementation = match p.implementation {
                    MultiImpl::Tcmqa => MultiImpl::TcmqaShort,
                    MultiImpl::TcmqaW => MultiImpl::TcmqaWShort,
                    _ => return None,
                };
                (capacity.div_ceil(p.launch.chunk) <= 2 * budget.warp).then_some(MultiPlan {
                    implementation,
                    ..*p
                })
            })
            .collect();
        plans.extend(short);
    }
    Ok(plans
        .into_iter()
        .flat_map(|p| {
            [
                p,
                MultiPlan {
                    launch: AttentionPlan {
                        merge_threads: 512,
                        ..p.launch
                    },
                    ..p
                },
            ]
        })
        .collect())
}

fn check(
    cache: &Cache,
    key: &CacheKey,
    shape: MultiShape,
    tree: bool,
    budget: Budget,
    heads: [usize; 3],
) -> Result<()> {
    calibrate::check_head_geometry(heads)?;
    ensure!(
        heads[1] == budget.kv_heads
            && heads[2] * std::mem::size_of::<bf16>() * 2 == budget.kv_bytes_per_token,
        "multi attention calibration heads {heads:?} differ from {} KV heads and {} KV bytes per token",
        budget.kv_heads,
        budget.kv_bytes_per_token
    );
    let bucket = attention_bucket(shape.capacity)?;
    let rows = shape.rows;
    let causal = shape.causal;
    let evaluation_lengths = attention_lengths(shape.capacity, rows)?;
    ensure!(
        cache.schema == 5
            && cache.heads == heads
            && cache.capacity == shape.capacity
            && cache.evaluation_lengths == evaluation_lengths
            && cache.lengths == LENGTHS
            && cache.key == *key
            && cache.rows == rows
            && cache.causal == causal
            && cache.tree == tree
            && bucket < LENGTHS.len()
            && cache.bucket == bucket,
        "multi attention cache identity mismatch"
    );
    let expected = candidates(shape, tree, budget)?;
    let trials: Vec<_> = cache.trials.iter().filter(|t| t.bucket == bucket).collect();
    ensure!(
        cache.trials.len() == expected.len() && trials.len() == expected.len(),
        "multi attention cache candidate count mismatch"
    );
    for plan in expected {
        ensure!(
            trials.iter().filter(|t| t.plan == plan).count() == 1,
            "multi attention cache lacks a candidate"
        );
    }
    ensure!(
        cache.wall_ms.is_finite()
            && cache.wall_ms >= 0.0
            && trials.iter().all(|t| t.samples > 0
                && t.median_us.is_finite()
                && t.median_us > 0.0
                && t.p10_us.is_finite()
                && t.p10_us > 0.0
                && t.p10_us <= t.median_us
                && t.p90_us.is_finite()
                && t.p90_us >= t.median_us
                && t.max_abs_error.is_finite()
                && t.max_abs_error >= 0.0),
        "invalid multi attention timing"
    );
    let best = trials
        .into_iter()
        .min_by(|a, b| {
            a.median_us
                .total_cmp(&b.median_us)
                .then(a.p90_us.total_cmp(&b.p90_us))
        })
        .context("empty multi attention bucket")?;
    ensure!(
        cache.winner == best.plan,
        "multi attention cache winner mismatch"
    );
    Ok(())
}

pub(in crate::backend::cuda) fn load(
    d: &Device,
    ops: &Ops,
    c: &Config,
    dir: &Path,
    shape: MultiShape,
    closure: &crate::backend::cuda::calibrate::closure::Closure,
) -> Result<Calibrated> {
    load_mask(d, ops, c, dir, shape, false, closure)
}

pub(in crate::backend::cuda) fn load_tree(
    d: &Device,
    ops: &Ops,
    c: &Config,
    dir: &Path,
    rows: usize,
    capacity: usize,
    closure: &crate::backend::cuda::calibrate::closure::Closure,
) -> Result<Calibrated> {
    ensure!(
        [16, 32, 64].contains(&rows),
        "tree calibration requires budget16/32/64"
    );
    load_mask(
        d,
        ops,
        c,
        dir,
        MultiShape {
            rows,
            causal: false,
            capacity,
        },
        true,
        closure,
    )
}

pub(in crate::backend::cuda) fn cache_path(
    dir: &Path,
    key: &CacheKey,
    bucket: usize,
    shape: MultiShape,
    tree: bool,
    [q_heads, kv_heads, kv_dim]: [usize; 3],
) -> PathBuf {
    let rows = shape.rows;
    let capacity = shape.capacity;
    dir.join(format!(
        "multi-long-v5-b{bucket}-c{capacity}-m{rows}-q{q_heads}-kv{kv_heads}-d{kv_dim}-{}-{}.json",
        if tree {
            "tree"
        } else if shape.causal {
            "causal"
        } else {
            "full"
        },
        key.tag()
    ))
}

fn check_config(c: &Config) -> Result<()> {
    ensure!(
        c.num_attention_heads == 16
            && c.num_key_value_heads == 2
            && c.head_dim == 128
            && c.hidden_size == 16 * 128,
        "multi attention calibration requires 16 Q heads, 2 KV heads, head_dim 128, hidden_size 2048"
    );
    Ok(())
}

fn load_mask(
    d: &Device,
    ops: &Ops,
    c: &Config,
    dir: &Path,
    shape: MultiShape,
    tree: bool,
    closure: &crate::backend::cuda::calibrate::closure::Closure,
) -> Result<Calibrated> {
    let rows = shape.rows;
    let bucket = attention_bucket(shape.capacity)?;
    ensure!(
        (1..=64).contains(&rows),
        "multi attention M must be within 1..64"
    );
    check_config(c)?;
    let key = d.key.clone();
    attention_lengths(shape.capacity, rows)?;
    let heads = calibrate::head_geometry(c);
    let path = cache_path(dir, &key, bucket, shape, tree, heads);
    let (cache, hit) = if closure.access(&path)? {
        let cache: Cache = serde_json::from_slice(&std::fs::read(&path)?)?;
        check(&cache, &key, shape, tree, budget(d, c, shape, tree)?, heads)?;
        (cache, true)
    } else {
        eprintln!(
            "{}",
            serde_json::json!({"attention_calibration_cache":{"schema":5,"heads":heads,"lengths":LENGTHS,"bucket":bucket,"capacity":shape.capacity,"path":path,"cached":false,"action":"measure requested bucket"}})
        );
        let cache = measure(d, ops, c, key, shape, tree, closure)?;
        check(
            &cache,
            &cache.key,
            shape,
            tree,
            budget(d, c, shape, tree)?,
            heads,
        )?;
        crate::backend::cuda::calibrate::closure::write_cache(&path, &cache)?;
        (cache, false)
    };
    Ok(Calibrated { cache, hit, path })
}

fn group_amplitude(head: usize, dim: usize) -> f64 {
    let magnitude = if head == 0 { 1.0 } else { 0.5 };
    if (dim % 7).is_multiple_of(2) {
        magnitude
    } else {
        -magnitude
    }
}

fn check_nonuniform(
    shape: MultiShape,
    masks: Option<&[u64]>,
    prefix: usize,
    chunk: usize,
    native_half: bool,
    actual: &[bf16],
) -> Result<()> {
    let width = 16 * 128;
    ensure!(
        actual.len() == shape.rows * width && prefix + shape.rows <= shape.capacity,
        "nonuniform attention extent"
    );
    let score = 16.0 / 128.0_f64.sqrt();
    let odds = (-2.0 * score).exp();
    let accum = 4.0
        * crate::backend::cuda::gamma(
            chunk + (prefix + shape.rows).div_ceil(chunk) + 16,
            f64::from(f32::EPSILON),
        );
    for (row, output) in actual.chunks_exact(width).enumerate() {
        let tail = if shape.causal { row + 1 } else { shape.rows };
        let mut even = prefix.div_ceil(2);
        let mut total = prefix;
        for col in 0..tail {
            if masks.is_none_or(|bits| bits[row] & (1u64 << col) != 0) {
                even += usize::from((prefix + col).is_multiple_of(2));
                total += 1;
            }
        }
        for (qh, head_out) in output.as_chunks::<128>().0.iter().enumerate() {
            let kv = qh / 8;
            let (a, b) = if (row + qh).is_multiple_of(2) {
                (1.0, odds)
            } else {
                (odds, 1.0)
            };
            let even_mass = even as f64 * a;
            let odd_mass = (total - even) as f64 * b;
            let mean = (even_mass - odd_mass) / (even_mass + odd_mass);
            for (dim, &value) in head_out.iter().enumerate() {
                let amplitude = group_amplitude(kv, dim);
                let want = mean * amplitude;
                // The BF16 bound covers both stored formats for this fixture.
                let inner = amplitude.abs() * (2.0_f64.powi(-8) + accum);
                let bound = inner + crate::numerics::verify::bf16_half_ulp(want.abs() + inner);
                let value = fixture_value(value, native_half);
                let error = (f64::from(value) - want).abs();
                ensure!(
                    value.is_finite() && error <= bound,
                    "nonuniform attention row={row} head={qh} dim={dim} prefix={prefix} chunk={chunk} expected={want} actual={value} error={error} bound={bound}"
                );
            }
        }
    }
    Ok(())
}

fn qualify_nonuniform(
    d: &Device,
    c: &Config,
    shape: MultiShape,
    ancestors: Option<(&[u64], &cudarc::driver::CudaSlice<u64>)>,
    plans: &[MultiPlan],
    native_half: bool,
) -> Result<()> {
    let s = &d.stream;
    ensure!(
        c.num_attention_heads == 16
            && c.num_key_value_heads == 2
            && c.head_dim == 128
            && c.hidden_size == 2048,
        "nonuniform calibration requires D128 GQA 16:2"
    );
    let mut q = vec![bf16::ZERO; shape.rows * c.qkv_dim()];
    for (row, qkv) in q.chunks_exact_mut(c.qkv_dim()).enumerate() {
        for head in 0..16 {
            qkv[head * 128] = bf16::from_f32(if (row + head).is_multiple_of(2) {
                4.0
            } else {
                -4.0
            });
        }
    }
    let q = s.clone_htod(&fixture_words(q, native_half)?)?;
    let mut kv = vec![bf16::ZERO; shape.capacity * c.kv_dim()];
    for (index, key) in kv.as_chunks_mut::<128>().0.iter_mut().enumerate() {
        key[0] = bf16::from_f32(if (index % shape.capacity).is_multiple_of(2) {
            4.0
        } else {
            -4.0
        });
    }
    kv = fixture_words(kv, native_half)?;
    let k = s.clone_htod(&kv)?;
    for (index, value) in kv.as_chunks_mut::<128>().0.iter_mut().enumerate() {
        let head = index / shape.capacity;
        let sign = if (index % shape.capacity).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        for (dim, el) in value.iter_mut().enumerate() {
            *el = bf16::from_f32((sign * group_amplitude(head, dim)) as f32);
        }
    }
    let v = s.clone_htod(&fixture_words(kv, native_half)?)?;
    let poison = vec![bf16::NAN; shape.rows * c.hidden_size];
    let mut out = s.alloc_zeros::<bf16>(poison.len())?;
    let mut length = s.alloc_zeros::<i32>(1)?;
    let maximum = shape.capacity - shape.rows;
    for &plan in plans {
        let mut op = Verification::with_storage(&d.ctx, s, c, shape, plan, native_half)?;
        let extent = Shape {
            rows: shape.rows,
            start: 0,
            q_heads: 16,
            kv_heads: 2,
            capacity: shape.capacity,
            head_dim: 128,
            causal: shape.causal,
            window_left: None,
        };
        s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let result = execute(
            &mut op,
            Query {
                qkv: &q,
                k: &k,
                v: &v,
                out: &mut out,
                prefix: &length,
                shape: extent,
            },
            ancestors.map(|(_, gpu)| gpu),
        );
        let captured = s.end_capture(sys::CUgraphInstantiate_flags(0));
        result?;
        let graph = captured?.context("empty nonuniform attention graph")?;
        graph.upload()?;
        let chunk = plan.launch.chunk;
        let mut lengths = attention_lengths(shape.capacity, shape.rows)?.to_vec();
        lengths.extend([0, 1, chunk - 1, chunk, chunk + 1].map(|prefix| prefix.min(maximum)));
        lengths.sort_unstable();
        lengths.dedup();
        for prefix in lengths {
            s.memcpy_htod(&poison, &mut out)?;
            s.memcpy_htod(&[prefix as i32], &mut length)?;
            graph.launch()?;
            let actual = s.clone_dtoh(&out)?;
            check_nonuniform(
                shape,
                ancestors.map(|(host, _)| host),
                prefix,
                chunk,
                native_half,
                &actual,
            )
            .with_context(|| format!("qualifying {:?}", plan.implementation))?;
        }
    }
    Ok(())
}

fn measure(
    d: &Device,
    ops: &Ops,
    c: &Config,
    key: CacheKey,
    shape: MultiShape,
    tree: bool,
    closure: &crate::backend::cuda::calibrate::closure::Closure,
) -> Result<Cache> {
    closure.measurement()?;
    let rows = shape.rows;
    let causal = shape.causal;
    let native_half = native_draft_half(&d.info.arch, causal, tree);
    let decode = |word| fixture_value(word, native_half);
    let selected = attention_bucket(shape.capacity)?;
    let start = Instant::now();
    let trial_ms = if causal { 10 } else { 30 };
    let s = &d.stream;
    let evaluation_lengths = attention_lengths(shape.capacity, rows)?;
    let capacity = shape.capacity;
    let mut masks = vec![1u64; rows];
    for i in 1..rows {
        masks[i] = masks[(i - 1) / 4] | (1u64 << i);
    }
    let anc = if tree {
        Some(s.clone_htod(&masks)?)
    } else {
        None
    };
    let plans = candidates(shape, tree, budget(d, c, shape, tree)?)?;
    qualify_nonuniform(
        d,
        c,
        shape,
        anc.as_ref().map(|gpu| (masks.as_slice(), gpu)),
        &plans,
        native_half,
    )?;
    let q_values = fixture_words(random(rows * c.qkv_dim(), 4), native_half)?;
    let zero_q = vec![bf16::ZERO; q_values.len()];
    let q = s.clone_htod(&q_values)?;
    let k = s.clone_htod(&fixture_words(
        random(capacity * c.kv_dim(), 1),
        native_half,
    )?)?;
    let v_values = fixture_words(random(capacity * c.kv_dim(), 2), native_half)?;
    let v_max = v_values
        .iter()
        .map(|&v| f64::from(decode(v).abs()))
        .fold(0f64, f64::max);
    let v = s.clone_htod(&v_values)?;
    let mut out = s.alloc_zeros::<bf16>(rows * c.hidden_size)?;
    let mut length = s.alloc_zeros::<i32>(1)?;
    let flush_n = d.info.l2_bytes.max(1024 * 1024);
    let mut flush = s.clone_htod(&random(flush_n, 3))?;
    let zero = s.alloc_zeros::<bf16>(flush_n)?;
    let events: Vec<_> = (0..4)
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
    let zero_q_dev = s.clone_htod(&zero_q)?;
    let eval_lengths_dev = s.clone_htod(&evaluation_lengths.map(|x| x as i32))?;
    let poison_out = s.clone_htod(&vec![bf16::NAN; out.len()])?;
    let mut current_length = None;
    let mut trials = Vec::new();
    let mut winner = None;
    let bucket = selected;
    let l = evaluation_lengths[0];
    {
        let mut expected = vec![0f64; rows * c.kv_dim()];
        for head in 0..c.num_key_value_heads {
            let mut sum = vec![0f64; c.head_dim];
            for pos in 0..l {
                for (dim, a) in sum.iter_mut().enumerate() {
                    *a += f64::from(decode(v_values[(head * capacity + pos) * c.head_dim + dim]));
                }
            }
            if !causal && !tree {
                for pos in l..l + rows {
                    for (dim, a) in sum.iter_mut().enumerate() {
                        *a +=
                            f64::from(decode(v_values[(head * capacity + pos) * c.head_dim + dim]));
                    }
                }
            }
            for row in 0..rows {
                if tree {
                    for (dim, &prefix_sum) in sum.iter().enumerate() {
                        let mut value = prefix_sum;
                        for col in 0..rows {
                            if masks[row] & (1u64 << col) != 0 {
                                value += f64::from(decode(
                                    v_values[(head * capacity + l + col) * c.head_dim + dim],
                                ));
                            }
                        }
                        expected[(row * c.num_key_value_heads + head) * c.head_dim + dim] =
                            value / (l + masks[row].count_ones() as usize) as f64;
                    }
                    continue;
                }
                for (dim, a) in sum.iter_mut().enumerate() {
                    if causal {
                        *a += f64::from(decode(
                            v_values[(head * capacity + l + row) * c.head_dim + dim],
                        ));
                    }
                    expected[(row * c.num_key_value_heads + head) * c.head_dim + dim] = *a
                        / if causal {
                            (l + row + 1) as f64
                        } else {
                            (l + rows) as f64
                        };
                }
            }
        }
        let mut best = (f64::INFINITY, f64::INFINITY);
        for plan in plans {
            let mut op = Verification::with_storage(&d.ctx, s, c, shape, plan, native_half)?;
            let shape = || Shape {
                rows,
                start: 0,
                q_heads: 16,
                kv_heads: 2,
                capacity,
                head_dim: 128,
                causal,
                window_left: None,
            };
            s.memcpy_dtod(&poison_out, &mut out)?;
            if needs_length_update(&mut current_length, l) {
                s.memcpy_dtod(&eval_lengths_dev.slice(0..1), &mut length)?;
            }
            execute(
                &mut op,
                Query {
                    qkv: &zero_q_dev,
                    k: &k,
                    v: &v,
                    out: &mut out,
                    prefix: &length,
                    shape: shape(),
                },
                anc.as_ref(),
            )?;
            s.synchronize()?;
            let actual = s.clone_dtoh(&out)?;
            ensure!(
                actual.iter().copied().map(decode).all(f32::is_finite),
                "nonfinite multi attention calibration output"
            );
            let (max_error, ratio) = calibrate::uniform_attention_error(
                c,
                actual.iter().copied().map(decode),
                &expected,
                plan.launch.chunk,
                l + rows,
                v_max,
            );
            ensure!(
                ratio <= 1.0,
                "multi attention uniform reference mismatch: max_error={max_error} error/bound={ratio}"
            );
            s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let launched = execute(
                &mut op,
                Query {
                    qkv: &q,
                    k: &k,
                    v: &v,
                    out: &mut out,
                    prefix: &length,
                    shape: shape(),
                },
                anc.as_ref(),
            );
            let captured = s.end_capture(sys::CUgraphInstantiate_flags(0));
            launched?;
            let graph = captured?.context("empty multi attention candidate graph")?;
            graph.upload()?;
            graph.launch()?;
            s.synchronize()?;
            let timer = Instant::now();
            let mut samples = Vec::new();
            while should_continue_timing(samples.len(), timer.elapsed(), trial_ms) {
                for (index, (begin, end)) in events.iter().enumerate() {
                    if needs_length_update(&mut current_length, evaluation_lengths[index]) {
                        s.memcpy_dtod(&eval_lengths_dev.slice(index..index + 1), &mut length)?;
                    }
                    unsafe {
                        s.launch_builder(&ops.residual)
                            .arg(&mut flush)
                            .arg(&zero)
                            .arg(&(flush_n as i32))
                            .launch(grid(flush_n.div_ceil(2048), 256))?;
                    }
                    begin.record(s)?;
                    graph.launch()?;
                    end.record(s)?;
                }
                s.synchronize()?;
                for (begin, end) in &events {
                    samples.push(begin.elapsed_ms(end)? as f64 * 1000.0);
                }
            }
            let median = calibrate::percentile("multi_calibrate.samples.median", &samples, 0.5)?;
            let p90 = calibrate::percentile("multi_calibrate.samples.p90", &samples, 0.9)?;
            if (median, p90) < best {
                best = (median, p90);
                winner = Some(plan);
            }
            trials.push(Trial {
                bucket,
                plan,
                samples: samples.len(),
                median_us: median,
                p90_us: p90,
                p10_us: calibrate::percentile("multi_calibrate.samples.p10", &samples, 0.1)?,
                max_abs_error: max_error,
            });
        }
    }
    let wall_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok(Cache {
        schema: 5,
        heads: calibrate::head_geometry(c),
        capacity,
        evaluation_lengths,
        lengths: LENGTHS,
        key,
        rows,
        causal,
        tree,
        winner: winner.context("no measured multi attention candidate")?,
        bucket: selected,
        trials,
        wall_ms,
    })
}

fn should_continue_timing(samples: usize, elapsed: Duration, trial_ms: u64) -> bool {
    samples == 0 || elapsed < Duration::from_millis(trial_ms)
}

fn needs_length_update(current: &mut Option<usize>, target: usize) -> bool {
    if *current == Some(target) {
        false
    } else {
        *current = Some(target);
        true
    }
}

fn execute(
    op: &mut Verification,
    query: Query<'_>,
    anc: Option<&cudarc::driver::CudaSlice<u64>>,
) -> Result<()> {
    if let Some(anc) = anc {
        op.run_tree(query, anc)
    } else {
        op.run(
            query.qkv,
            query.k,
            query.v,
            query.out,
            query.prefix,
            query.shape,
        )
    }
}

#[cfg(test)]
mod tests;
