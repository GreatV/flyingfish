use super::calibrate::directory_key;
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
use super::calibrate::{CALIBRATIONS, DirectoryKey};
#[cfg(test)]
use super::calibrate::{DISK_READ_ROUNDS, DISK_READ_SCHEMA, DiskReadWorkers, pick_disk_workers};
use crate::experts::disk::{AlignedBytes, SpanReader};
use crate::format::checkpoint::TensorManifest;
use crate::generate::prefill::READER_COUNTS;
use anyhow::{Context, Result, ensure};
use std::path::Path;

/// The shards a stage loads: name, size and modification time.
pub(super) type ShardSet = Vec<(String, u64, (i64, i32))>;

/// Measured read rate of the shards one stage loads, kept under runtime with their file set and
/// measured again at every setup: a stage is priced by the files it reads, where the calibration
/// of the reader count reads the first directory only. Behind a record of the same shards a slow
/// class once recorded is kept, at a bound that only goes down.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct StageRead {
    pub(super) schema: u32,
    pub(super) canonical_dir: String,
    pub(super) mount_identity: String,
    /// The shards the stage loads: name, size and modification time.
    pub(super) files: ShardSet,
    /// Reader count the stage probe ran at.
    pub(super) workers: usize,
    /// Windows planned and windows read over the probe's passes; they differ when a pass stopped
    /// at its limit.
    pub(super) windows: usize,
    pub(super) read: usize,
    /// Payload bytes a second of every window the stage's readers read together.
    pub(super) aggregate: f64,
    /// The slow windows' share of the bytes read one window at a time and the rate the stage is
    /// priced at in place of its aggregate: for one file set the least bound a probe or its record
    /// has given, kept while a probe finds no class. `None` when the stage is priced at its
    /// aggregate.
    pub(super) slow: Option<(f64, f64)>,
    /// The rate the stage is priced at every count of [`READER_COUNTS`]: its rate at `workers`
    /// scaled by each count's first-round rate over the one measured at `workers`. Set for a
    /// stage whose placement prices every count.
    pub(crate) rounds: Option<[f64; 4]>,
}

impl StageRead {
    /// The rate the stage is priced at.
    pub(crate) fn rate(&self) -> f64 {
        self.slow.map_or(self.aggregate, |(_, bound)| bound)
    }

    fn report(&self, workers: usize) -> serde_json::Value {
        serde_json::json!({"stage_read": {
            "canonical_dir": self.canonical_dir, "mount_identity": self.mount_identity,
            "workers": workers, "windows": self.windows, "read": self.read,
            "aggregate_bytes_per_second": self.aggregate,
            "slow_share": self.slow.map(|(share, _)| share),
            "rate_bytes_per_second": self.rate(),
            "rounds_bytes_per_second": self.rounds}})
    }
}

pub(super) const STAGE_READ_SCHEMA: u32 = 6;
pub(super) const STAGE_READ_WINDOW: u64 = 8 << 20;
/// The time a pass may take past its first round before it stops reading.
pub(crate) const STAGE_READ_LIMIT: std::time::Duration = std::time::Duration::from_secs(4);
/// Windows a pass reads of every shard for each leaf drive behind the stage's device, and the
/// least number of windows a pass reads over every shard.
const STAGE_READ_WINDOWS_A_DRIVE: usize = 4;
const STAGE_READ_LEAST: usize = 48;
/// A window read alone is slow-class below this fraction of the fastest window's rate.
const STAGE_SLOW_FRACTION: f64 = 0.5;
/// The slow class holds at least this many windows and this share of the bytes read alone.
const STAGE_SLOW_WINDOWS: usize = 2;
const STAGE_SLOW_SHARE: f64 = 0.1;

/// Position `index` of the van der Corput sequence in base two as a fraction: its numerator and
/// the shift of its denominator (0, 1/2, 1/4, 3/4, 1/8, ...).
pub(super) fn van_der_corput(index: u64) -> (u64, u32) {
    if index == 0 {
        return (0, 0);
    }
    let bits = index.ilog2() + 1;
    (index.reverse_bits() >> (64 - bits), bits)
}

/// The windows the probe reads of one shard of `len` bytes, in reading order: `count` windows of
/// `window` bytes at the van der Corput positions of the shard's span, each started at a multiple
/// of `align`; a shard no longer than `window` gives one window of its whole length. Every
/// prefix of the order is spread over the shard, so a probe that stops at its limit has read
/// every shard evenly.
pub(super) fn stage_windows(len: u64, count: usize, window: u64, align: u64) -> Vec<(u64, u64)> {
    if len == 0 {
        return Vec::new();
    }
    if len <= window {
        return vec![(0, len)];
    }
    let span = u128::from(len - window);
    (0..count as u64)
        .map(|index| {
            let (numerator, shift) = van_der_corput(index);
            let at = u64::try_from((span * u128::from(numerator)) >> shift).unwrap_or(u64::MAX);
            let at = at / align * align;
            (at, window.min(len - at))
        })
        .collect()
}

/// The windows beside those of [`stage_windows`] in a shard of `len` bytes: one window after a
/// point while the shard holds it, else one window before, else the point itself.
pub(super) fn stage_neighbours(points: &[(u64, u64)], len: u64, window: u64) -> Vec<(u64, u64)> {
    points
        .iter()
        .map(|&(at, _)| {
            let at = if at + 2 * window <= len {
                at + window
            } else if at >= window {
                at - window
            } else {
                at
            };
            (at, window.min(len - at))
        })
        .collect()
}

/// The slow class of the windows read one at a time, each as its bytes and its rate: their
/// share of the bytes and their median rate, when at least [`STAGE_SLOW_WINDOWS`] windows read
/// below [`STAGE_SLOW_FRACTION`] of the fastest window's rate and hold at least
/// [`STAGE_SLOW_SHARE`] of the bytes.
pub(super) fn slow_windows(alone: &[(u64, f64)]) -> Option<(f64, f64)> {
    let fastest = alone
        .iter()
        .fold(0.0f64, |fastest, &(_, rate)| fastest.max(rate));
    let mut slow: Vec<(f64, u64)> = alone
        .iter()
        .copied()
        .filter(|&(_, rate)| rate < STAGE_SLOW_FRACTION * fastest)
        .map(|(bytes, rate)| (rate, bytes))
        .collect();
    let held: u64 = slow.iter().map(|&(_, bytes)| bytes).sum();
    let total: u64 = alone.iter().map(|&(bytes, _)| bytes).sum();
    if slow.len() < STAGE_SLOW_WINDOWS || (held as f64) < STAGE_SLOW_SHARE * total as f64 {
        return None;
    }
    slow.sort_by(|left, right| left.0.total_cmp(&right.0));
    let middle = slow.len() / 2;
    let median = if slow.len() % 2 == 1 {
        slow[middle].0
    } else {
        (slow[middle - 1].0 + slow[middle].0) / 2.0
    };
    Some((held as f64 / total as f64, median))
}

/// The slow class a probe finds behind a record of other shards: its bound is the least of its
/// median rate and the rate that record held; no class stays none.
pub(super) fn bounded(slow: Option<(f64, f64)>, prior: Option<f64>) -> Option<(f64, f64)> {
    slow.map(|(share, median)| {
        let bound = prior.map_or(median, |prior| median.min(prior));
        (share, bound)
    })
}

/// The slow class a probe finds behind a record of the same shards: a recorded class is kept when
/// the probe finds none, and a found one takes the lesser of its median rate and the recorded
/// bound.
pub(super) fn kept(slow: Option<(f64, f64)>, recorded: Option<(f64, f64)>) -> Option<(f64, f64)> {
    match (slow, recorded) {
        (Some((share, median)), Some((_, bound))) => Some((share, median.min(bound))),
        (None, recorded) => recorded,
        (slow, None) => slow,
    }
}

/// The shards `manifest` loads from `dir` with their sizes and modification times.
pub(super) fn stage_files(dir: &Path, manifest: &TensorManifest) -> Result<ShardSet> {
    let shards = manifest
        .entries
        .values()
        .filter(|entry| entry.load)
        .map(|entry| entry.shard.as_str())
        .collect::<std::collections::BTreeSet<_>>();
    ensure!(
        !shards.is_empty(),
        "stage of {} loads no shard",
        dir.display()
    );
    shards
        .into_iter()
        .map(|shard| {
            let path = dir.join(shard);
            let metadata =
                std::fs::metadata(&path).with_context(|| format!("stat {}", path.display()))?;
            let modified = metadata
                .modified()?
                .duration_since(std::time::UNIX_EPOCH)
                .context("shard modification time before the epoch")?;
            Ok((
                shard.to_string(),
                metadata.len(),
                (modified.as_secs() as i64, modified.subsec_nanos() as i32),
            ))
        })
        .collect()
}

/// The windows one probe read: every window of the probe's size read alone as its bytes and
/// rate, the windows planned and read over its passes, the aggregate rate of the windows read
/// together, and that of their first round at every reader count.
#[derive(Debug)]
pub(super) struct StageProbe {
    pub(super) alone: Vec<(u64, f64)>,
    pub(super) windows: usize,
    pub(super) read: usize,
    pub(super) aggregate: f64,
    /// Every reader count of [`READER_COUNTS`] with the payload bytes a second of its pass over
    /// the first round; `None` when the probe read `workers` alone.
    rounds: Option<[(usize, f64); 4]>,
}

impl StageProbe {
    /// A pass stopped at its limit.
    #[cfg(test)]
    pub(super) fn partial(&self) -> bool {
        self.read < self.windows
    }
}

/// Reads `windows` with `count` threads, `count` windows in flight: the first `round` of them
/// whole whatever their time, the rest until `limit` has passed past that round. Returns the
/// windows read and their payload bytes a second.
pub(super) fn read_together(
    readers: &[SpanReader],
    windows: &[(usize, u64, u64)],
    (count, round, alignment): (usize, usize, usize),
    limit: std::time::Duration,
) -> Result<(usize, f64)> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let began = std::time::Instant::now();
    std::thread::scope(|scope| -> Result<()> {
        let mut handles = Vec::with_capacity(count);
        for _ in 0..count {
            let (readers, windows, next, stop) = (&readers, &windows, &next, &stop);
            handles.push(scope.spawn(move || -> Result<()> {
                let mut buffer = AlignedBytes::new(STAGE_READ_WINDOW as usize, alignment)?;
                while !stop.load(Ordering::Relaxed) {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(shard, at, width)) = windows.get(index) else {
                        break;
                    };
                    readers[shard].read_direct(at, width, buffer.as_mut())?;
                    if began.elapsed() > limit && next.load(Ordering::Relaxed) >= round {
                        stop.store(true, Ordering::Relaxed);
                    }
                }
                Ok(())
            }));
        }
        for handle in handles {
            handle.join().expect("stage read probe reader panicked")?;
        }
        Ok(())
    })?;
    let read = next.load(Ordering::Relaxed).min(windows.len());
    let bytes: u64 = windows[..read].iter().map(|&(_, _, width)| width).sum();
    let elapsed = began.elapsed().as_secs_f64();
    ensure!(
        elapsed.is_finite() && elapsed > 0.0,
        "stage read probe of the windows read together took no time"
    );
    Ok((read, bytes as f64 / elapsed))
}

/// Reads the windows of `files` in `dir` in two passes. The first reads one window at a time,
/// in rounds of one window a shard at the points of [`stage_windows`]; the second reads the
/// windows beside them with `workers` readers, `workers` windows in flight. Each pass reads its
/// first round, one window of every shard, whole whatever its time, and stops at `limit` after
/// it; it keeps what it read, and a first round slower than the limit is the measurement. With
/// `every` the second pass's first round is read before it at every count of [`READER_COUNTS`],
/// ascending.
pub(super) fn stage_probe(
    dir: &Path,
    files: &[(String, u64, (i64, i32))],
    (workers, count): (usize, usize),
    (every, limit): (bool, std::time::Duration),
) -> Result<StageProbe> {
    ensure!(workers > 0, "stage read probe worker count is zero");
    let mut readers = Vec::with_capacity(files.len());
    let mut alignment = 0u64;
    for (shard, _, _) in files {
        let reader = SpanReader::open(&dir.join(shard), true)?;
        alignment = alignment.max(reader.alignment);
        readers.push(reader);
    }
    let points: Vec<Vec<(u64, u64)>> = files
        .iter()
        .map(|(_, len, _)| stage_windows(*len, count, STAGE_READ_WINDOW, alignment))
        .collect();
    let beside: Vec<Vec<(u64, u64)>> = points
        .iter()
        .zip(files)
        .map(|(windows, (_, len, _))| stage_neighbours(windows, *len, STAGE_READ_WINDOW))
        .collect();
    let rounds = |windows: &[Vec<(u64, u64)>]| -> Vec<(usize, u64, u64)> {
        (0..count)
            .flat_map(|round| {
                windows
                    .iter()
                    .enumerate()
                    .filter_map(move |(shard, windows)| {
                        windows.get(round).map(|&(at, width)| (shard, at, width))
                    })
            })
            .collect()
    };
    let alone = rounds(&points);
    let together = rounds(&beside);
    ensure!(
        !alone.is_empty() && !together.is_empty(),
        "stage of {} holds no window",
        dir.display()
    );
    let mut buffer = AlignedBytes::new(STAGE_READ_WINDOW as usize, alignment as usize)?;
    let mut read_alone = Vec::with_capacity(alone.len());
    let mut alone_read = 0;
    let round = points.iter().filter(|windows| !windows.is_empty()).count();
    let began = std::time::Instant::now();
    for &(shard, at, width) in &alone {
        if alone_read >= round && began.elapsed() > limit {
            break;
        }
        let started = std::time::Instant::now();
        readers[shard].read_direct(at, width, buffer.as_mut())?;
        let took = started.elapsed().as_secs_f64();
        ensure!(
            took.is_finite() && took > 0.0,
            "stage read probe of {} read {} bytes of {} in no time",
            dir.display(),
            width,
            files[shard].0
        );
        // A shard no longer than the window is read whole: its time is the device's latency,
        // so it is no member of a class.
        if width == STAGE_READ_WINDOW {
            read_alone.push((width, width as f64 / took));
        }
        alone_read += 1;
    }
    let pass = |windows: &[(usize, u64, u64)], count: usize| {
        read_together(&readers, windows, (count, round, alignment as usize), limit)
    };
    let mut planned = alone.len();
    let mut read_all = alone_read;
    let rounds = if every {
        ensure!(
            READER_COUNTS.contains(&workers),
            "stage read probe worker count {workers} is no reader count"
        );
        let mut rounds = [(0, 0.0); 4];
        for (slot, count) in rounds.iter_mut().zip(READER_COUNTS) {
            let (read, rate) = pass(&together[..round], count)?;
            *slot = (count, rate);
            planned += round;
            read_all += read;
        }
        Some(rounds)
    } else {
        None
    };
    let (read, aggregate) = pass(&together, workers)?;
    planned += together.len();
    read_all += read;
    Ok(StageProbe {
        alone: read_alone,
        windows: planned,
        read: read_all,
        aggregate,
        rounds,
    })
}

/// The rate at every reader count: `priced`, the rate at `workers`, scaled by each count's
/// first-round rate over the one measured at `workers`.
pub(super) fn anchored_rates(priced: f64, rounds: [(usize, f64); 4], workers: usize) -> [f64; 4] {
    let first = |count: usize| {
        rounds
            .iter()
            .find(|(other, _)| *other == count)
            .map_or(priced, |&(_, rate)| rate)
    };
    std::array::from_fn(|index| priced * first(READER_COUNTS[index]) / first(workers))
}

/// The read rate of the shards `manifest` loads from `dir`, measured at every setup: its
/// aggregate over the windows its readers read together, or the slow class's bound in its place.
/// `drives`, the leaf drives behind the directory's device, and the shard count set the windows
/// a pass reads of every shard. Under `runtime` the measurement is kept for the directory's
/// canonical path and mount identity beside its file set: behind a record of the same shards a
/// class once recorded is kept at a bound that only goes down, and behind a record of other
/// shards a class found takes the recorded rate at most. A probe that stopped at its limit is
/// kept as any other. `limit` is the time a pass may take past its first round. With `every` the
/// record carries the stage's rate at every reader count of [`READER_COUNTS`]: its rate at
/// `workers`, the aggregate or the slow class's bound, scaled by each count's first-round rate
/// over the one measured at `workers`.
pub(crate) fn stage_read(
    dir: &Path,
    manifest: &TensorManifest,
    runtime: &Path,
    (workers, drives): (usize, usize),
    limit: std::time::Duration,
    every: bool,
) -> Result<StageRead> {
    let key = directory_key(dir)?;
    #[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
    PROBED_COUNTS.with(|probed| probed.borrow_mut().push((key.clone(), workers)));
    std::fs::create_dir_all(runtime)
        .with_context(|| format!("create runtime directory {}", runtime.display()))?;
    let path = runtime.join(format!(
        "disk-read-stage-v{STAGE_READ_SCHEMA}-{}.json",
        key.slug
    ));
    let prior = std::fs::read(&path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<StageRead>(&bytes).ok())
        .filter(|cache| cache.schema == STAGE_READ_SCHEMA)
        .map(|cache| -> Result<StageRead> {
            ensure!(
                cache.canonical_dir == key.canonical_dir
                    && cache.mount_identity == key.mount_identity,
                "stage read calibration directory mismatch {}",
                path.display()
            );
            Ok(cache)
        })
        .transpose()?;
    let files = stage_files(dir, manifest)?;
    if let Some(prior) = &prior
        && prior.files == files
        && prior.windows > 0
        && prior.workers == workers
        && prior.aggregate.is_finite()
        && prior.aggregate > 0.0
        && (!every
            || prior
                .rounds
                .is_some_and(|r| r.iter().all(|&v| v.is_finite() && v > 0.0)))
    {
        if crate::backend::diagnostics_enabled() {
            eprintln!("{}", prior.report(workers));
        }
        return Ok(prior.clone());
    }
    let count = STAGE_READ_WINDOWS_A_DRIVE
        .checked_mul(drives)
        .context("stage read window count overflow")?
        .max(STAGE_READ_LEAST.div_ceil(files.len()));
    let probe = stage_probe(dir, &files, (workers, count), (every, limit))?;
    let class = slow_windows(&probe.alone);
    let slow = match &prior {
        Some(prior) if prior.files == files => kept(class, prior.slow),
        Some(prior) => bounded(class, Some(prior.rate())),
        None => class,
    };
    let mut measured = StageRead {
        schema: STAGE_READ_SCHEMA,
        canonical_dir: key.canonical_dir,
        mount_identity: key.mount_identity,
        files,
        workers,
        windows: probe.windows,
        read: probe.read,
        aggregate: probe.aggregate,
        slow,
        rounds: None,
    };
    measured.rounds = probe.rounds.map(|rounds| {
        let anchored = anchored_rates(measured.rate(), rounds, workers);
        std::array::from_fn(|index| {
            if READER_COUNTS[index] == workers {
                measured.rate()
            } else {
                anchored[index]
            }
        })
    });
    crate::backend::gpu::calibrate::closure::write_cache(&path, &measured)?;
    if crate::backend::diagnostics_enabled() {
        eprintln!("{}", measured.report(workers));
    }
    Ok(measured)
}

/// Writes a stage's record into `runtime` as a probe of a slow drive keeps it: the stage's file
/// set and a class of `share` of the bytes at `bound` bytes a second.
#[cfg(test)]
pub(crate) fn plant_stage_bound(
    runtime: &Path,
    dir: &Path,
    manifest: &TensorManifest,
    (share, bound): (f64, f64),
) -> Result<()> {
    let key = directory_key(dir)?;
    let record = StageRead {
        schema: STAGE_READ_SCHEMA,
        canonical_dir: key.canonical_dir,
        mount_identity: key.mount_identity,
        files: stage_files(dir, manifest)?,
        workers: 0,
        windows: 0,
        read: 0,
        aggregate: bound,
        slow: Some((share, bound)),
        rounds: None,
    };
    crate::backend::gpu::calibrate::closure::write_cache(
        &runtime.join(format!(
            "disk-read-stage-v{STAGE_READ_SCHEMA}-{}.json",
            key.slug
        )),
        &record,
    )
}

/// Writes the calibration of `dir`'s shard directory into `runtime` with `rates` at the reader
/// counts of [`READER_COUNTS`], as an earlier setup kept it. Returns the count the rule picks.
#[cfg(test)]
pub(crate) fn plant_reader_calibration(
    runtime: &Path,
    dir: &Path,
    rates: [f64; 4],
) -> Result<usize> {
    let key = directory_key(dir)?;
    let rounds = vec![rates; DISK_READ_ROUNDS];
    let (workers, rates) = pick_disk_workers(&rounds)?;
    std::fs::write(
        runtime.join(format!(
            "disk-read-workers-v{DISK_READ_SCHEMA}-{}.json",
            key.slug
        )),
        serde_json::to_vec(&DiskReadWorkers {
            schema: DISK_READ_SCHEMA,
            canonical_dir: key.canonical_dir,
            mount_identity: key.mount_identity,
            probe_bytes: 83886080,
            rounds,
            rates,
            workers,
        })?,
    )?;
    Ok(workers)
}

// The reader counts `stage_read` probed at in this thread, a directory an entry: a test reads them.
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
thread_local! {
    static PROBED_COUNTS: std::cell::RefCell<Vec<(DirectoryKey, usize)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The reader counts `stage_read` probed `dir`'s directory at in this thread.
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) fn probed_counts(dir: &Path) -> Result<Vec<usize>> {
    let key = directory_key(dir)?;
    Ok(PROBED_COUNTS.with(|probed| {
        probed
            .borrow()
            .iter()
            .filter(|(at, _)| *at == key)
            .map(|(_, workers)| *workers)
            .collect()
    }))
}

/// Forgets the calibration the process holds for `dir`'s directory: consecutive tests can share
/// a directory path.
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) fn forget_reader_calibration(dir: &Path) -> Result<()> {
    let key = directory_key(dir)?;
    CALIBRATIONS
        .lock()
        .expect("reader calibrations")
        .directories
        .remove(&key);
    Ok(())
}
