use std::{
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use super::{
    Device, cubin,
    markov::MarkovShape,
    ops::{Ops, grid},
    random,
};
use crate::backend::setup::CacheKey;
use anyhow::{Context, Result, ensure};
use cudarc::driver::{PushKernelArg, sys};
use half::bf16;
use serde::{Deserialize, Serialize};

// Markov phase-1 small body per P bucket {1, 8}: F1 (cp.async pipeline) or preF1 (LDG.32 direct read).
// Metric: per-launch mean of a 7-launch burst after one L2 flush; the first launch is stored as cold time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Body {
    F1,
    PreF1,
}

impl Body {
    pub(super) fn symbol(self, p: usize) -> &'static str {
        match (self, p) {
            (Body::F1, 1) => "markov2_top4_phase1_p1",
            (Body::F1, 8) => "markov2_top4_phase1_p8",
            (Body::PreF1, 1) => "markov2_top4_phase1_preF1_p1",
            (Body::PreF1, 8) => "markov2_top4_phase1_preF1_p8",
            _ => unreachable!(),
        }
    }
}

const BUCKETS: [usize; 2] = [1, 8];
const BURST: usize = 7;

#[derive(Serialize, Deserialize)]
struct Trial {
    body: Body,
    bursts: usize,
    burst_mean_us: f64,
    burst_p90_us: f64,
    cold_first_us: f64,
}

#[derive(Serialize, Deserialize)]
struct Choice {
    p: usize,
    winner: Body,
    trials: Vec<Trial>,
}

#[derive(Serialize, Deserialize)]
struct Cache {
    key: CacheKey,
    schema: u32,
    choices: Vec<Choice>,
    wall_ms: f64,
    shape: MarkovShape,
}

pub(super) struct Calibrated {
    cache: Cache,
    hit: bool,
    path: PathBuf,
}

impl Calibrated {
    pub(super) fn cached(&self) -> bool {
        self.hit
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }

    pub(super) fn choice(&self, p: usize) -> Result<Body> {
        let choice = self
            .cache
            .choices
            .iter()
            .find(|c| c.p == p)
            .with_context(|| format!("Markov calibration has no P={p} bucket"))?;
        Ok(choice.winner)
    }
}

fn check(cache: &Cache, key: &CacheKey, shape: MarkovShape) -> Result<()> {
    ensure!(
        cache.schema == 3 && cache.key == *key && cache.shape == shape,
        "markov phase-1 cache identity mismatch"
    );
    ensure!(
        cache.choices.len() == BUCKETS.len(),
        "markov phase-1 cache bucket count mismatch"
    );
    for &p in &BUCKETS {
        let choice = cache
            .choices
            .iter()
            .find(|c| c.p == p)
            .with_context(|| format!("markov phase-1 cache lacks P={p}"))?;
        ensure!(
            choice.trials.len() == 2
                && choice.trials.iter().filter(|t| t.body == Body::F1).count() == 1
                && choice
                    .trials
                    .iter()
                    .filter(|t| t.body == Body::PreF1)
                    .count()
                    == 1,
            "markov phase-1 cache P={p} trials must cover both bodies once"
        );
        ensure!(
            choice.trials.iter().all(|t| {
                t.bursts > 0
                    && t.burst_mean_us.is_finite()
                    && t.burst_mean_us > 0.0
                    && t.cold_first_us.is_finite()
                    && t.cold_first_us > 0.0
            }),
            "invalid markov phase-1 timing"
        );
        let best = choice
            .trials
            .iter()
            .min_by(|a, b| {
                a.burst_mean_us
                    .total_cmp(&b.burst_mean_us)
                    .then(a.burst_p90_us.total_cmp(&b.burst_p90_us))
            })
            .context("empty markov phase-1 bucket")?;
        ensure!(
            choice.winner == best.body,
            "markov phase-1 cache winner mismatch for P={p}"
        );
    }
    Ok(())
}

pub(super) fn cache_path(dir: &Path, key: &CacheKey, shape: MarkovShape) -> PathBuf {
    dir.join(format!(
        "markov-phase1-v3-{}-{}-{}-{}-{}.json",
        key.tag(),
        shape.rows,
        shape.vocab,
        shape.rank,
        shape.rounding as i32
    ))
}

pub(super) fn load(
    d: &Device,
    ops: &Ops,
    dir: &Path,
    closure: &super::closure::Closure,
    shape: MarkovShape,
) -> Result<Calibrated> {
    shape.validate()?;
    let key = d.key.clone();
    let path = cache_path(dir, &key, shape);
    let (cache, hit) = if closure.access(&path)? {
        let cache: Cache = serde_json::from_slice(&std::fs::read(&path)?)?;
        check(&cache, &key, shape)?;
        (cache, true)
    } else {
        eprintln!(
            "{}",
            serde_json::json!({"markov_phase1_calibration":{"schema":3,"shape":shape,"buckets":BUCKETS,"path":path,"cached":false,"action":"measure both bodies"}})
        );
        let cache = measure(d, ops, key.clone(), closure, shape)?;
        check(&cache, &key, shape)?;
        super::closure::write_cache(&path, &cache)?;
        (cache, false)
    };
    Ok(Calibrated { cache, hit, path })
}

fn seeded_input(d: &Device, count: usize, seed: u32) -> Result<cudarc::driver::CudaSlice<bf16>> {
    let mut values = random(count, seed);
    if d.info.arch.fp16_stored_half() {
        crate::tensors::bf16_table_to_runtime_half("Markov calibration stimulus", &mut values)?;
    }
    Ok(d.stream.clone_htod(&values)?)
}

fn poisoned_partials(
    d: &Device,
    live: usize,
    bits: u32,
) -> Result<(
    cudarc::driver::CudaSlice<f32>,
    cudarc::driver::CudaSlice<f32>,
)> {
    let poison = f32::from_bits(bits);
    Ok((
        d.stream.clone_htod(&vec![poison; live * 8])?,
        d.stream.clone_htod(&vec![poison; live * 2])?,
    ))
}

fn compare_phase1_bodies(
    d: &Device,
    state: &super::markov::Phase1State<'_>,
    functions: &[(Body, cudarc::driver::CudaFunction)],
) -> Result<()> {
    let reference = super::markov::phase1_bits(&d.stream, &functions[0].1, state)?;
    let (partial_top, partial_lse) =
        poisoned_partials(d, state.shape.tiles() * state.p, 0x7fc0_0002)?;
    let candidate_state = super::markov::Phase1State {
        partial_top: &partial_top,
        partial_lse: &partial_lse,
        ..*state
    };
    let candidate = super::markov::phase1_bits(&d.stream, &functions[1].1, &candidate_state)?;
    ensure!(
        reference
            .0
            .iter()
            .chain(&reference.1)
            .zip(candidate.0.iter().chain(&candidate.1))
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "Markov phase-1 bodies diverge bitwise at P={}",
        state.p
    );
    Ok(())
}

fn measure(
    d: &Device,
    ops: &Ops,
    key: CacheKey,
    closure: &super::closure::Closure,
    shape: MarkovShape,
) -> Result<Cache> {
    closure.measurement()?;
    let start = Instant::now();
    let s = &d.stream;
    let module = cubin::module(&d.ctx, "markov")?;
    let base = seeded_input(d, shape.rows * shape.vocab, 11)?;
    let w1 = seeded_input(d, shape.vocab * shape.rank, 12)?;
    let w2 = seeded_input(d, shape.vocab * shape.rank, 13)?;
    let flush_n = d.info.l2_bytes.max(1024 * 1024);
    let mut flush = seeded_input(d, flush_n, 14)?;
    let zero = s.alloc_zeros::<bf16>(flush_n)?;
    let (begin, end) = (
        d.ctx
            .new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?,
        d.ctx
            .new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?,
    );
    let mut choices = Vec::new();
    for &p in &BUCKETS {
        let tokens: Vec<u32> = (0..p)
            .map(|i| ((1000 + 7 * i) % shape.vocab) as u32)
            .collect();
        let rows: Vec<i32> = (0..p).map(|i| (i % shape.rows) as i32).collect();
        let tokens = s.clone_htod(&tokens)?;
        let rows = s.clone_htod(&rows)?;
        let (partial_top, partial_lse) = poisoned_partials(d, shape.tiles() * p, 0x7fc0_0001)?;
        let mut functions = Vec::new();
        for body in [Body::F1, Body::PreF1] {
            functions.push((body, module.load_function(body.symbol(p))?));
        }
        let state = super::markov::Phase1State {
            base: &base,
            w1: &w1,
            w2: &w2,
            tokens: &tokens,
            rows: &rows,
            partial_top: &partial_top,
            partial_lse: &partial_lse,
            p,
            shape,
        };
        compare_phase1_bodies(d, &state, &functions)?;
        let mut trials = Vec::new();
        for &(body, ref function) in functions.iter() {
            s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let launched = unsafe { super::markov::phase1_launch(s, function, &state) };
            let captured = s.end_capture(sys::CUgraphInstantiate_flags(0));
            launched?;
            let graph = captured?.context("empty markov phase-1 candidate graph")?;
            graph.upload()?;
            graph.launch()?;
            s.synchronize()?;
            let timer = Instant::now();
            let mut burst_means = Vec::new();
            let mut cold_firsts = Vec::new();
            while timer.elapsed() < Duration::from_millis(40) || burst_means.len() < 12 {
                unsafe {
                    s.launch_builder(&ops.residual)
                        .arg(&mut flush)
                        .arg(&zero)
                        .arg(&(flush_n as i32))
                        .launch(grid(flush_n.div_ceil(2048), 256))?;
                }
                let mut launch_us = Vec::with_capacity(BURST);
                for _ in 0..BURST {
                    begin.record(s)?;
                    graph.launch()?;
                    end.record(s)?;
                    s.synchronize()?;
                    launch_us.push(begin.elapsed_ms(&end)? as f64 * 1000.0);
                }
                cold_firsts.push(launch_us[0]);
                burst_means.push(launch_us.iter().sum::<f64>() / BURST as f64);
            }
            trials.push(Trial {
                body,
                bursts: burst_means.len(),
                burst_mean_us: super::calibrate::percentile(
                    "markov_calibrate.burst.median",
                    &burst_means,
                    0.5,
                )?,
                burst_p90_us: super::calibrate::percentile(
                    "markov_calibrate.burst.p90",
                    &burst_means,
                    0.9,
                )?,
                cold_first_us: super::calibrate::percentile(
                    "markov_calibrate.cold_first.median",
                    &cold_firsts,
                    0.5,
                )?,
            });
        }
        let winner = trials
            .iter()
            .min_by(|a, b| {
                a.burst_mean_us
                    .total_cmp(&b.burst_mean_us)
                    .then(a.burst_p90_us.total_cmp(&b.burst_p90_us))
            })
            .context("empty markov phase-1 bucket")?
            .body;
        choices.push(Choice { p, winner, trials });
    }
    Ok(Cache {
        key,
        schema: 3,
        choices,
        wall_ms: start.elapsed().as_secs_f64() * 1000.0,
        shape,
    })
}

#[cfg(test)]
mod tests {
    use super::super::markov::{Phase1State, ScoreRounding, phase1_bits, validate_phase1_words};
    use super::*;

    #[test]
    fn markov_phase1_skipped_write() -> Result<()> {
        let shape = MarkovShape {
            rows: 1,
            vocab: 257,
            rank: 256,
            rounding: ScoreRounding::Bf16,
        };
        let mut top = Vec::new();
        for (score, id) in [
            (3.0, 3),
            (2.0, 2),
            (1.0, 1),
            (0.0, 0),
            (2.0, 256),
            (f32::NEG_INFINITY, u32::MAX),
            (f32::NEG_INFINITY, u32::MAX),
            (f32::NEG_INFINITY, u32::MAX),
        ] {
            top.extend([score, f32::from_bits(id)]);
        }
        let lse = [3.0, 1.5, 2.0, 1.0];
        validate_phase1_words(shape, 1, &top, &lse)?;
        for poison in [0x7fc0_0001, 0x7fc0_0002] {
            for i in 0..top.len() + lse.len() {
                let mut scores = top.clone();
                let mut sums = lse;
                if i < top.len() {
                    scores[i] = f32::from_bits(poison);
                } else {
                    sums[i - top.len()] = f32::from_bits(poison);
                }
                assert!(
                    validate_phase1_words(shape, 1, &scores, &sums).is_err(),
                    "skipped field {i}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn markov_partial_publication_gpu() -> Result<()> {
        let d = Device::new(0)?;
        let s = &d.stream;
        let module = cubin::module(&d.ctx, "markov")?;
        for vocab in [259, 130560] {
            let shape = MarkovShape {
                rows: 8,
                vocab,
                rank: 256,
                rounding: ScoreRounding::Bf16,
            };
            let base = seeded_input(&d, shape.rows * vocab, 11)?;
            let w1 = seeded_input(&d, vocab * 256, 12)?;
            let w2 = seeded_input(&d, vocab * 256, 13)?;
            for p in [1, 8, 64] {
                let tokens = s.clone_htod(
                    &(0..p)
                        .map(|i| ((1000 + 7 * i) % vocab) as u32)
                        .collect::<Vec<_>>(),
                )?;
                let rows =
                    s.clone_htod(&(0..p).map(|i| (i % shape.rows) as i32).collect::<Vec<_>>())?;
                let (top, lse) = poisoned_partials(&d, shape.tiles() * p, 0x7fc0_0001)?;
                let state = Phase1State {
                    base: &base,
                    w1: &w1,
                    w2: &w2,
                    tokens: &tokens,
                    rows: &rows,
                    partial_top: &top,
                    partial_lse: &lse,
                    p,
                    shape,
                };
                if p == 64 {
                    phase1_bits(s, &module.load_function("markov2_top4_phase1_p64")?, &state)?;
                } else {
                    let functions = [
                        (Body::F1, module.load_function(Body::F1.symbol(p))?),
                        (Body::PreF1, module.load_function(Body::PreF1.symbol(p))?),
                    ];
                    compare_phase1_bodies(&d, &state, &functions)?;
                }
            }
        }
        println!("PASS markov_partial_publication vocab=259,130560 p=1,8,64");
        Ok(())
    }
}
