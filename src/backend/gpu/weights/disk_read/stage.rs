#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
use super::calibrate::{CALIBRATIONS, DirectoryKey};
#[cfg(test)]
use super::calibrate::{DISK_READ_ROUNDS, DISK_READ_SCHEMA, DiskReadWorkers, pick_disk_workers};
use super::calibrate::{directory_key, median_rate};
use crate::experts::disk::{AlignedBytes, SpanReader};
use crate::format::checkpoint::TensorManifest;
use crate::generate::prefill::READER_COUNTS;
use anyhow::{Context, Result, ensure};
use std::path::Path;

/// The shards a stage loads: name, size and modification time.
pub(super) type ShardSet = Vec<(String, u64, (i64, i32))>;
/// Coalesced file ranges for one streamed layer: `(layer, [(shard_idx, start, end)])`.
pub(super) type LayerRange = (u32, Vec<(usize, u64, u64)>);
/// Coalesced file ranges for each streamed layer.
pub(super) type LayerRanges = Vec<LayerRange>;
/// Key for `layer_strata`: coalesced layer ranges plus each shard's `(ctime, ctime_nsec)`.
pub(super) type LayerKey = (LayerRanges, Vec<(i64, i64)>);
/// One layer sample: `(layer, shard_idx, offset, len, confirm_offset)`.
pub(super) type LayerSample = (u32, usize, u64, u64, u64);
/// Confirmed slow strata count per layer (one number per layer).
pub(super) type LayerStrata = std::collections::BTreeMap<u32, u32>;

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
    /// Layer byte ranges and shard ctimes keying `layer_strata`.
    pub(super) layer_key: LayerKey,
    /// Confirmed slow strata counts by layer; empty when no repeatable slow contrast was found.
    pub(crate) layer_strata: LayerStrata,
}

impl StageRead {
    /// The rate the stage is priced at.
    pub(crate) fn rate(&self) -> f64 {
        self.slow.map_or(self.aggregate, |(_, bound)| bound)
    }

    fn report(&self, workers: usize, layer_report: Option<serde_json::Value>) -> serde_json::Value {
        serde_json::json!({"stage_read": {
            "canonical_dir": self.canonical_dir, "mount_identity": self.mount_identity,
            "workers": workers, "windows": self.windows, "read": self.read,
            "aggregate_bytes_per_second": self.aggregate,
            "slow_share": self.slow.map(|(share, _)| share),
            "rate_bytes_per_second": self.rate(),
            "rounds_bytes_per_second": self.rounds,
            "layer_strata": self.layer_strata,
            "layer_probe": layer_report}})
    }
}

pub(super) const STAGE_READ_SCHEMA: u32 = 7;
pub(super) const STAGE_READ_WINDOW: u64 = 8 << 20;
const LAYER_SAMPLE_BYTES: u64 = 256 << 10;
const LAYER_STRIDE_BYTES: u64 = 8 << 20;
const LAYER_SLOW_FRACTION: f64 = 0.25;
const LAYER_MIN_STRATA: u32 = 2;
const LAYER_PROBE_WORKERS: usize = 8;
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

/// The shards `manifest` loads from `dir`: `(name, size, mtime)` and `(ctime, ctime_nsec)`.
pub(super) fn stage_files(
    dir: &Path,
    manifest: &TensorManifest,
) -> Result<(ShardSet, Vec<(i64, i64)>)> {
    use std::os::unix::fs::MetadataExt;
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
    let mut files = Vec::with_capacity(shards.len());
    let mut ctimes = Vec::with_capacity(shards.len());
    for shard in shards {
        let path = dir.join(shard);
        let metadata =
            std::fs::metadata(&path).with_context(|| format!("stat {}", path.display()))?;
        let modified = metadata
            .modified()?
            .duration_since(std::time::UNIX_EPOCH)
            .context("shard modification time before the epoch")?;
        files.push((
            shard.to_string(),
            metadata.len(),
            (modified.as_secs() as i64, modified.subsec_nanos() as i32),
        ));
        ctimes.push((metadata.ctime(), metadata.ctime_nsec()));
    }
    Ok((files, ctimes))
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

/// Sorted coalesced byte ranges of loaded rank-2 layer tensors in `manifest`.
pub(super) fn stage_layer_ranges(
    manifest: &TensorManifest,
    files: &ShardSet,
) -> Result<LayerRanges> {
    let mut by_layer: std::collections::BTreeMap<u32, Vec<(usize, u64, u64)>> =
        std::collections::BTreeMap::new();
    for entry in manifest.entries.values() {
        let Some(layer) = entry.layer else { continue };
        if !entry.load || entry.shape.len() != 2 || entry.bytes == 0 {
            continue;
        }
        let shard = files
            .binary_search_by(|f| f.0.cmp(&entry.shard))
            .ok()
            .with_context(|| format!("missing shard {} for layer {layer}", entry.shard))?;
        let start = entry
            .data_start
            .checked_add(entry.data_offsets[0])
            .context("layer range start overflow")?;
        let end = entry
            .data_start
            .checked_add(entry.data_offsets[1])
            .context("layer range end overflow")?;
        ensure!(
            end > start && end <= files[shard].1,
            "invalid layer {layer} range {start}..{end} in {} ({})",
            files[shard].0,
            files[shard].1
        );
        by_layer.entry(layer).or_default().push((shard, start, end));
    }
    for items in by_layer.values_mut() {
        items.sort_unstable();
        items.dedup_by(|later, earlier| {
            if later.0 != earlier.0 || later.1 > earlier.2 {
                return false;
            }
            earlier.2 = earlier.2.max(later.2);
            true
        });
    }
    Ok(by_layer.into_iter().collect())
}

/// Samples each layer extent every `stride_bytes`, keeping only samples with a distinct aligned neighbor in the same stratum.
pub(super) fn layer_samples(
    ranges: &[LayerRange],
    (sample_bytes, stride_bytes, alignment): (u64, u64, u64),
) -> Result<Vec<LayerSample>> {
    ensure!(
        alignment > 0
            && alignment.is_power_of_two()
            && sample_bytes >= alignment
            && sample_bytes.is_multiple_of(alignment)
            && stride_bytes >= sample_bytes
            && stride_bytes.is_multiple_of(alignment),
        "invalid layer probe sample {sample_bytes} stride {stride_bytes} alignment {alignment}"
    );
    let mut per_layer: Vec<Vec<LayerSample>> = Vec::with_capacity(ranges.len());
    let mut max_len = 0usize;
    for (layer, exts) in ranges {
        let phase = ((u64::from(*layer).wrapping_mul(2_654_435_761) % stride_bytes) / alignment
            * alignment)
            .min(stride_bytes - sample_bytes);
        let mut pts = Vec::new();
        let mut cursor = 0u64;
        for &(shard, raw_start, raw_end) in exts {
            let pos = raw_start
                .checked_add(alignment - 1)
                .context("layer sample offset overflow")?
                & !(alignment - 1);
            if pos >= raw_end {
                continue;
            }
            let mut at = pos + (phase + stride_bytes - cursor % stride_bytes) % stride_bytes;
            while at + sample_bytes <= raw_end {
                let conf = if phase + 2 * sample_bytes <= stride_bytes
                    && at + 2 * sample_bytes <= raw_end
                {
                    Some(at + sample_bytes)
                } else if phase >= sample_bytes && at >= pos + sample_bytes {
                    Some(at - sample_bytes)
                } else {
                    None
                };
                if let Some(conf) = conf {
                    pts.push((*layer, shard, at, sample_bytes, conf));
                }
                at += stride_bytes;
            }
            cursor = cursor
                .checked_add((raw_end - pos) & !(alignment - 1))
                .context("layer extent length overflow")?;
        }
        max_len = max_len.max(pts.len());
        per_layer.push(pts);
    }
    Ok((0..max_len)
        .flat_map(|round| {
            per_layer
                .iter()
                .filter_map(move |pts| pts.get(round).copied())
        })
        .collect())
}

/// Counts strata where primary and confirmation reads both fall below `cutoff` bytes/s, keeping layers with at least `min_strata`.
pub(super) fn confirm_layer_strata(
    samples: &[LayerSample],
    suspects: &[usize],
    confirmations: &[f64],
    cutoff: f64,
    min_strata: u32,
) -> LayerStrata {
    let mut counts = LayerStrata::new();
    for (&idx, &rate) in suspects.iter().zip(confirmations) {
        if rate < cutoff {
            *counts.entry(samples[idx].0).or_insert(0) += 1;
        }
    }
    counts.retain(|_, &mut count| count >= min_strata);
    counts
}

fn read_indexed_direct(
    readers: &[SpanReader],
    files: &ShardSet,
    samples: &[LayerSample],
    subset: Option<&[usize]>,
    (workers, sample_bytes, alignment): (usize, usize, usize),
) -> Result<Vec<f64>> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let n = subset.map_or(samples.len(), <[usize]>::len);
    let pass = if subset.is_some() {
        "confirm"
    } else {
        "primary"
    };
    let next = AtomicUsize::new(0);
    let mut out = vec![0.0; n];
    std::thread::scope(|scope| -> Result<()> {
        let handles: Vec<_> = (0..workers.min(n))
            .map(|_| {
                let next = &next;
                scope.spawn(move || -> Result<Vec<(usize, f64)>> {
                    let mut buf = AlignedBytes::new(sample_bytes, alignment)?;
                    let mut local = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        let (layer, shard, at, len, conf) = samples[subset.map_or(i, |s| s[i])];
                        let off = if subset.is_some() { conf } else { at };
                        let started = std::time::Instant::now();
                        readers[shard]
                            .read_direct(off, len, &mut buf.as_mut()[..len as usize])
                            .with_context(|| {
                                format!(
                                    "layer {layer} {pass} read of {} at {off} ({len}B)",
                                    files[shard].0
                                )
                            })?;
                        let dt = started.elapsed().as_secs_f64();
                        ensure!(
                            dt.is_finite() && dt > 0.0,
                            "layer {layer} {pass} read of {} at {off} took no time",
                            files[shard].0
                        );
                        local.push((i, len as f64 / dt));
                    }
                    Ok(local)
                })
            })
            .collect();
        for handle in handles {
            for (i, rate) in handle.join().expect("layer probe worker panicked")? {
                out[i] = rate;
            }
        }
        Ok(())
    })?;
    Ok(out)
}

#[cfg(test)]
thread_local! {
    static LAYER_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(super) fn layer_probe_count() -> usize {
    LAYER_PROBES.with(std::cell::Cell::get)
}

fn probe_layer_strata(
    dir: &Path,
    files: &ShardSet,
    ranges: &[LayerRange],
    workers: usize,
) -> Result<(LayerStrata, serde_json::Value)> {
    #[cfg(test)]
    LAYER_PROBES.with(|c| c.set(c.get() + 1));
    if ranges.is_empty() {
        return Ok((LayerStrata::new(), serde_json::Value::Null));
    }
    let began = std::time::Instant::now();
    let mut readers = Vec::with_capacity(files.len());
    let mut alignment = 0u64;
    for (shard, _, _) in files {
        let reader = SpanReader::open(&dir.join(shard), true)?;
        alignment = alignment.max(reader.alignment);
        readers.push(reader);
    }
    let samples = layer_samples(ranges, (LAYER_SAMPLE_BYTES, LAYER_STRIDE_BYTES, alignment))?;
    if samples.is_empty() {
        return Ok((LayerStrata::new(), serde_json::Value::Null));
    }
    let dims = (workers, LAYER_SAMPLE_BYTES as usize, alignment as usize);
    let rates = read_indexed_direct(&readers, files, &samples, None, dims)?;
    let baseline = median_rate(&mut rates.clone());
    let cutoff = baseline * LAYER_SLOW_FRACTION;
    let suspects: Vec<usize> = rates
        .iter()
        .enumerate()
        .filter_map(|(i, &r)| (r < cutoff).then_some(i))
        .collect();
    let confirmed = read_indexed_direct(&readers, files, &samples, Some(&suspects), dims)?;
    let counts = confirm_layer_strata(&samples, &suspects, &confirmed, cutoff, LAYER_MIN_STRATA);
    let report = serde_json::json!({
        "samples": samples.len(), "suspects": suspects.len(),
        "baseline_bytes_per_second": baseline, "slow_fraction": LAYER_SLOW_FRACTION,
        "min_strata": LAYER_MIN_STRATA,
        "sample_bytes": LAYER_SAMPLE_BYTES, "stride_bytes": LAYER_STRIDE_BYTES,
        "workers": workers, "elapsed_seconds": began.elapsed().as_secs_f64(),
    });
    Ok((counts, report))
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
    (every, score_layers): (bool, bool),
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
    let (files, ctimes) = stage_files(dir, manifest)?;
    let layer_key = if score_layers {
        (stage_layer_ranges(manifest, &files)?, ctimes)
    } else {
        (Vec::new(), Vec::new())
    };
    let rate_hit = prior.as_ref().is_some_and(|p| {
        p.files == files
            && p.windows > 0
            && p.workers == workers
            && p.aggregate.is_finite()
            && p.aggregate > 0.0
            && (!every
                || p.rounds
                    .is_some_and(|r| r.iter().all(|&v| v.is_finite() && v > 0.0)))
    });
    let layer_hit = !score_layers
        || prior
            .as_ref()
            .is_some_and(|p| p.layer_key == layer_key && !p.layer_strata.is_empty());
    if rate_hit && layer_hit {
        let cached = prior.expect("rate hit implies prior");
        if crate::backend::diagnostics_enabled() {
            eprintln!("{}", cached.report(workers, None));
        }
        return Ok(cached);
    }
    let mut measured = if rate_hit {
        prior.expect("rate hit implies prior")
    } else {
        let count = STAGE_READ_WINDOWS_A_DRIVE
            .checked_mul(drives)
            .context("stage read window count overflow")?
            .max(STAGE_READ_LEAST.div_ceil(files.len()));
        let probe = stage_probe(dir, &files, (workers, count), (every, limit))?;
        let class = slow_windows(&probe.alone);
        let slow = match &prior {
            Some(p) if p.files == files => kept(class, p.slow),
            Some(p) => bounded(class, Some(p.rate())),
            None => class,
        };
        let (layer_key, layer_strata) = prior
            .filter(|p| p.files == files)
            .map(|p| (p.layer_key, p.layer_strata))
            .unwrap_or_default();
        let mut record = StageRead {
            schema: STAGE_READ_SCHEMA,
            canonical_dir: key.canonical_dir,
            mount_identity: key.mount_identity,
            files: files.clone(),
            workers,
            windows: probe.windows,
            read: probe.read,
            aggregate: probe.aggregate,
            slow,
            rounds: None,
            layer_key,
            layer_strata,
        };
        record.rounds = probe.rounds.map(|rounds| {
            let anchored = anchored_rates(record.rate(), rounds, workers);
            std::array::from_fn(|index| {
                if READER_COUNTS[index] == workers {
                    record.rate()
                } else {
                    anchored[index]
                }
            })
        });
        record
    };
    let mut layer_report = None;
    if score_layers {
        let (found, report) = probe_layer_strata(dir, &files, &layer_key.0, LAYER_PROBE_WORKERS)?;
        if !layer_hit {
            measured.layer_strata.clear();
        }
        for (layer, count) in found {
            let entry = measured.layer_strata.entry(layer).or_insert(0);
            *entry = (*entry).max(count);
        }
        measured.layer_key = layer_key;
        layer_report = Some(report);
    }
    crate::backend::gpu::calibrate::closure::write_cache(&path, &measured)?;
    if crate::backend::diagnostics_enabled() {
        eprintln!("{}", measured.report(workers, layer_report));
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
    let files = stage_files(dir, manifest)?.0;
    let record = StageRead {
        schema: STAGE_READ_SCHEMA,
        canonical_dir: key.canonical_dir,
        mount_identity: key.mount_identity,
        files,
        workers: 0,
        windows: 0,
        read: 0,
        aggregate: bound,
        slow: Some((share, bound)),
        rounds: None,
        layer_key: (Vec::new(), Vec::new()),
        layer_strata: LayerStrata::new(),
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
