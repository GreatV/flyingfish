use super::{
    Device, calibrate,
    flash::Shape,
    ops::{Ops, grid},
    random,
    verification::{Query, Verification, phase1_residency},
};
use crate::{
    backend::setup::{
        ATTENTION_LENGTHS, AttentionPlan, CacheKey, DeviceArchitecture, MultiImpl, MultiPlan,
        MultiShape, Selection, attention_bucket, attention_chunks, attention_lengths,
    },
    config::Config,
};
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

fn fixture_words(mut values: Vec<bf16>, native_half: bool) -> Result<Vec<bf16>> {
    if native_half {
        for word in &mut values {
            let value = word.to_f32();
            ensure!(
                value.is_finite() && value.abs() <= f16::MAX.to_f32(),
                "multi attention calibration input {value} outside finite FP16 range"
            );
            *word = bf16::from_bits(f16::from_f32(value).to_bits());
        }
    }
    Ok(values)
}

fn fixture_value(word: bf16, native_half: bool) -> f32 {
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
    let bucket = attention_bucket(shape.capacity)?;
    let length = attention_lengths(shape.capacity, shape.rows)?[0];
    let rows = shape.rows;
    let causal = shape.causal;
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
    // Chunk lattice shared by all phase-1 variants: baseline seeds plus every
    // variant's whole-wave chunks.
    let mut chunks: Vec<usize> = baseline_chunks(bucket, rows).to_vec();
    for implementation in [MultiImpl::Tcmqa, MultiImpl::TcmqaW, MultiImpl::TcmqaWs] {
        chunks.extend(wave_chunks(
            shape.capacity,
            rows,
            budget.kv_heads,
            budget,
            implementation,
        ));
    }
    chunks.sort_unstable();
    chunks.dedup();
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
    // 128-row tile variant: offered when rows span two or more 64-row tiles and one layer's K/V prefix exceeds L2.
    if 8 * rows > 64 && length * budget.kv_bytes_per_token > budget.l2_bytes {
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
) -> Result<()> {
    let bucket = attention_bucket(shape.capacity)?;
    let rows = shape.rows;
    let causal = shape.causal;
    let evaluation_lengths = attention_lengths(shape.capacity, rows)?;
    ensure!(
        cache.schema == 4
            && cache.capacity == shape.capacity
            && cache.evaluation_lengths == evaluation_lengths
            && cache.lengths == LENGTHS
            && cache.key == *key
            && cache.rows == rows
            && cache.causal == causal
            && cache.tree == tree
            && bucket < LENGTHS.len()
            && cache.bucket == bucket
            && cache.trials.len() == candidates(shape, tree, budget)?.len(),
        "multi attention cache identity mismatch"
    );
    let expected = candidates(shape, tree, budget)?;
    let trials: Vec<_> = cache.trials.iter().filter(|t| t.bucket == bucket).collect();
    ensure!(
        trials.len() == expected.len(),
        "multi attention cache candidate count mismatch"
    );
    for plan in expected {
        ensure!(
            trials.iter().filter(|t| t.plan == plan).count() == 1,
            "multi attention cache lacks a candidate"
        );
    }
    ensure!(
        trials.iter().all(|t| t.samples > 0
            && t.median_us.is_finite()
            && t.median_us > 0.0
            && t.p90_us.is_finite()),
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

pub(super) fn load(
    d: &Device,
    ops: &Ops,
    c: &Config,
    dir: &Path,
    shape: MultiShape,
    closure: &super::closure::Closure,
) -> Result<Calibrated> {
    load_mask(d, ops, c, dir, shape, false, closure)
}

pub(super) fn load_tree(
    d: &Device,
    ops: &Ops,
    c: &Config,
    dir: &Path,
    rows: usize,
    capacity: usize,
    closure: &super::closure::Closure,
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

pub(super) fn cache_path(
    dir: &Path,
    key: &CacheKey,
    bucket: usize,
    shape: MultiShape,
    tree: bool,
) -> PathBuf {
    let rows = shape.rows;
    let capacity = shape.capacity;
    dir.join(format!(
        "multi-long-v4-b{bucket}-c{capacity}-m{rows}-{}-{}.json",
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

fn load_mask(
    d: &Device,
    ops: &Ops,
    c: &Config,
    dir: &Path,
    shape: MultiShape,
    tree: bool,
    closure: &super::closure::Closure,
) -> Result<Calibrated> {
    let rows = shape.rows;
    let bucket = attention_bucket(shape.capacity)?;
    ensure!(
        (1..=64).contains(&rows),
        "multi attention M must be within1..64"
    );
    let key = d.key.clone();
    attention_lengths(shape.capacity, rows)?;
    let path = cache_path(dir, &key, bucket, shape, tree);
    let (cache, hit) = if closure.access(&path)? {
        let cache: Cache = serde_json::from_slice(&std::fs::read(&path)?)?;
        check(&cache, &key, shape, tree, budget(d, c, shape, tree)?)?;
        (cache, true)
    } else {
        eprintln!(
            "{}",
            serde_json::json!({"attention_calibration_cache":{"schema":4,"lengths":LENGTHS,"bucket":bucket,"capacity":shape.capacity,"path":path,"cached":false,"action":"measure requested bucket"}})
        );
        let cache = measure(d, ops, c, key, shape, tree, closure)?;
        check(&cache, &cache.key, shape, tree, budget(d, c, shape, tree)?)?;
        super::closure::write_cache(&path, &cache)?;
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
        * super::gamma(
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
                let bound = inner + crate::verify::bf16_half_ulp(want.abs() + inner);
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
    closure: &super::closure::Closure,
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
    let mut q = s.clone_htod(&q_values)?;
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
            s.memcpy_htod(&zero_q, &mut q)?;
            s.memcpy_htod(&[l as i32], &mut length)?;
            execute(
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
            s.memcpy_htod(&q_values, &mut q)?;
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
            while timer.elapsed() < Duration::from_millis(trial_ms) {
                for (index, (begin, end)) in events.iter().enumerate() {
                    s.memcpy_htod(&[evaluation_lengths[index] as i32], &mut length)?;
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
        schema: 4,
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
mod long_tests {
    use super::*;

    #[test]
    fn native_draft_calibration_words_match_the_selected_storage() -> Result<()> {
        let turing = DeviceArchitecture::Cuda(75);
        assert!(native_draft_half(&turing, false, false));
        assert!(!native_draft_half(&turing, true, false));
        assert!(!native_draft_half(&turing, false, true));
        assert!(!native_draft_half(
            &DeviceArchitecture::Cuda(89),
            false,
            false
        ));
        let source = vec![bf16::ONE, bf16::from_f32(2.0_f32.powi(-25))];
        assert_eq!(fixture_words(source.clone(), false)?, source);
        let words = fixture_words(source, true)?;
        assert_eq!([words[0].to_bits(), words[1].to_bits()], [0x3c00, 0]);
        let fine = bf16::from_bits(0x3c01);
        assert_eq!(fixture_value(fine, true), 1.0 + 1.0 / 1024.0);
        assert_eq!(fixture_value(fine, false), fine.to_f32());
        for value in [65_536.0, f32::NAN] {
            assert!(fixture_words(vec![bf16::from_f32(value)], true).is_err());
        }
        Ok(())
    }

    #[test]
    fn uniform_scores_fail_nonuniform_gate() -> Result<()> {
        let shape = MultiShape {
            rows: 9,
            capacity: 257,
            causal: false,
        };
        let masks: Vec<_> = (0..9).map(|row| 1 | (1u64 << row)).collect();
        for (causal, ancestors) in [(true, None), (false, None), (false, Some(masks.as_slice()))] {
            let shape = MultiShape { causal, ..shape };
            let prefix = 3;
            let mut actual = Vec::new();
            let mut uniform = Vec::new();
            for row in 0..shape.rows {
                let positions: Vec<_> = (0..prefix + shape.rows)
                    .filter(|&p| {
                        p < prefix
                            || (p - prefix <= row || !causal)
                                && ancestors.is_none_or(|a| a[row] & (1 << (p - prefix)) != 0)
                    })
                    .collect();
                for qh in 0..16 {
                    let mut weighted = 0.0;
                    let mut mass = 0.0;
                    let mut unweighted = 0.0;
                    for &pos in &positions {
                        let k = if pos.is_multiple_of(2) { 4.0 } else { -4.0 };
                        let q = if (row + qh).is_multiple_of(2) {
                            4.0
                        } else {
                            -4.0
                        };
                        let e = f64::exp(q * k / f64::sqrt(128.0));
                        weighted += e * k / 4.0;
                        unweighted += k / 4.0;
                        mass += e;
                    }
                    for dim in 0..128 {
                        let a = group_amplitude(qh / 8, dim);
                        actual.push((a * weighted / mass) as f32);
                        uniform.push((a * unweighted / positions.len() as f64) as f32);
                    }
                }
            }
            for native_half in [false, true] {
                let encode = |value: f32| {
                    if native_half {
                        bf16::from_bits(f16::from_f32(value).to_bits())
                    } else {
                        bf16::from_f32(value)
                    }
                };
                let mut stored: Vec<_> = actual.iter().copied().map(encode).collect();
                let uniform: Vec<_> = uniform.iter().copied().map(encode).collect();
                check_nonuniform(shape, ancestors, prefix, 64, native_half, &stored)?;
                assert!(
                    check_nonuniform(shape, ancestors, prefix, 64, !native_half, &stored).is_err()
                );
                assert!(
                    check_nonuniform(shape, ancestors, prefix, 64, native_half, &uniform).is_err()
                );
                stored[0] = encode(f32::NAN);
                assert!(
                    check_nonuniform(shape, ancestors, prefix, 64, native_half, &stored).is_err()
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn multi_calibration_qk_gpu() -> Result<()> {
        let d = Device::new(0)?;
        let c = Config {
            model_type: "llama".into(),
            hidden_size: 2048,
            intermediate_size: 8192,
            num_hidden_layers: 1,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 128,
            vocab_size: 128,
            max_position_embeddings: 2049,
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
        d.finish_upload()?;
        for (rows, capacity, causal, tree) in [
            (1, 257, true, false),
            (8, 2048, false, false),
            (9, 2049, true, false),
            (16, 257, false, true),
        ] {
            let shape = MultiShape {
                rows,
                capacity,
                causal,
            };
            let mut masks = vec![1u64; rows];
            for r in 1..rows {
                masks[r] = masks[(r - 1) / 4] | (1 << r);
            }
            let anc = if tree {
                Some(d.stream.clone_htod(&masks)?)
            } else {
                None
            };
            let mut kinds = Vec::new();
            let mut plans = candidates(shape, tree, budget(&d, &c, shape, tree)?)?;
            plans.retain(|p| {
                if kinds.contains(&p.implementation) {
                    false
                } else {
                    kinds.push(p.implementation);
                    true
                }
            });
            qualify_nonuniform(
                &d,
                &c,
                shape,
                anc.as_ref().map(|g| (masks.as_slice(), g)),
                &plans,
                native_draft_half(&d.info.arch, causal, tree),
            )?;
            println!(
                "PASS multi_calibration_qk rows={rows} capacity={capacity} causal={causal} tree={tree} implementations={kinds:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn measured_bucket_has_complete_candidates_and_valid_launches() -> Result<()> {
        let budget = Budget {
            kv_bytes_per_token: 2 * 128 * size_of::<bf16>() * 2,
            l2_bytes: 4 << 20,
            sms: 48,
            phase1_resident: [0, 2, 1, 2],
            kv_heads: 2,
            warp: 32,
        };
        for (rows, causal, tree) in [
            (7, false, false),
            (8, true, false),
            (16, false, true),
            (64, false, true),
        ] {
            for (bucket, &capacity) in crate::backend::setup::ATTENTION_CAPACITIES
                .iter()
                .enumerate()
            {
                let shape = MultiShape {
                    capacity,
                    rows,
                    causal,
                };
                let key = CacheKey {
                    device_uuid: "test".into(),
                    driver_version: "test".into(),
                    binary_version: "test".into(),
                    cublaslt_version: 130201,
                };
                let plans = candidates(shape, tree, budget)?;
                assert_eq!(
                    plans.iter().any(|p| p.implementation.short_merge()),
                    bucket < 2
                );
                let mut union = baseline_chunks(bucket, rows).to_vec();
                for variant in [MultiImpl::Tcmqa, MultiImpl::TcmqaW, MultiImpl::TcmqaWs] {
                    union.extend(wave_chunks(
                        capacity,
                        rows,
                        budget.kv_heads,
                        budget,
                        variant,
                    ));
                }
                union.sort_unstable();
                union.dedup();
                for variant in [MultiImpl::Tcmqa, MultiImpl::TcmqaW, MultiImpl::TcmqaWs] {
                    let mut offered: Vec<_> = plans
                        .iter()
                        .filter(|p| p.implementation == variant)
                        .map(|p| p.launch.chunk)
                        .collect();
                    offered.sort_unstable();
                    offered.dedup();
                    assert!(offered.is_empty() || offered == union);
                }
                let mut trials = Vec::new();
                for (i, plan) in plans.into_iter().enumerate() {
                    assert!(
                        (2 * capacity.div_ceil(plan.launch.chunk)
                            + plan.launch.merge_threads as usize)
                            * 4
                            <= 49152
                    );
                    if plan.implementation.short_merge() {
                        assert!(
                            bucket < 2 && capacity.div_ceil(plan.launch.chunk) <= 2 * budget.warp
                        );
                        assert!(matches!(plan.launch.merge_threads, 256 | 512));
                    }
                    let median_us = (i + 1) as f64;
                    trials.push(Trial {
                        bucket,
                        plan,
                        samples: 1,
                        median_us,
                        p90_us: median_us,
                        p10_us: median_us,
                        max_abs_error: 0.0,
                    });
                }
                let mut cache = Cache {
                    key,
                    rows,
                    causal,
                    tree,
                    winner: trials[0].plan,
                    bucket,
                    capacity,
                    evaluation_lengths: attention_lengths(capacity, rows)?,
                    schema: 4,
                    lengths: LENGTHS,
                    trials,
                    wall_ms: 1.0,
                };
                check(&cache, &cache.key, shape, tree, budget)?;
                assert!(
                    check(
                        &cache,
                        &cache.key,
                        MultiShape {
                            capacity: capacity - 1,
                            ..shape
                        },
                        tree,
                        budget
                    )
                    .is_err()
                );
                cache.schema = 3;
                assert!(check(&cache, &cache.key, shape, tree, budget).is_err());
                cache.schema = 4;
                cache.evaluation_lengths[3] = capacity;
                assert!(check(&cache, &cache.key, shape, tree, budget).is_err());
                cache.evaluation_lengths = attention_lengths(capacity, rows)?;
                cache.winner = cache.trials[1].plan;
                assert!(check(&cache, &cache.key, shape, tree, budget).is_err());
                cache.winner = cache.trials[0].plan;
                cache.trials.pop();
                assert!(check(&cache, &cache.key, shape, tree, budget).is_err());
            }
            assert!(
                candidates(
                    MultiShape {
                        capacity: rows - 1,
                        rows,
                        causal
                    },
                    tree,
                    budget
                )
                .is_err()
            );
        }
        Ok(())
    }
}
