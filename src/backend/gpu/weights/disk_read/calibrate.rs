use super::{MountInfoEntry, claim_order, parse_mountinfo_line, split_ascii_ws};
use crate::experts::disk::{AlignedBytes, SpanReader};
use crate::format::checkpoint::{TensorEntry, TensorManifest};
use crate::generate::prefill::READER_COUNTS;
use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

pub(super) const DISK_READ_SCHEMA: u32 = 5;
pub(super) const DISK_READ_ROUNDS: usize = 5;

/// Measured aggregate direct-read rate per candidate worker count over interleaved rounds,
/// persisted for one shard directory of one mount identity.
#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct DiskReadWorkers {
    pub(super) schema: u32,
    pub(super) canonical_dir: String,
    pub(super) mount_identity: String,
    pub(super) probe_bytes: usize,
    pub(super) rounds: Vec<[f64; 4]>,
    pub(super) rates: [f64; 4],
    pub(super) workers: usize,
}

pub(super) fn median_rate(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        0.5 * (values[mid - 1] + values[mid])
    } else {
        values[mid]
    }
}

/// Smallest candidate whose median rate across rounds reaches 90% of the best median rate.
pub(super) fn pick_disk_workers(rounds: &[[f64; 4]]) -> Result<(usize, [f64; 4])> {
    ensure!(!rounds.is_empty(), "disk read calibration holds no rounds");
    for round in rounds {
        ensure!(
            round.iter().all(|rate| rate.is_finite() && *rate > 0.0),
            "disk read rates {round:?}"
        );
    }
    let mut medians = [0.0f64; 4];
    let mut col = Vec::with_capacity(rounds.len());
    for (i, slot) in medians.iter_mut().enumerate() {
        col.clear();
        col.extend(rounds.iter().map(|round| round[i]));
        *slot = median_rate(&mut col);
    }
    let best = medians.iter().copied().fold(f64::NAN, f64::max).max(0.0);
    ensure!(
        best.is_finite() && best > 0.0,
        "disk read rates {medians:?}"
    );
    let picked = medians
        .iter()
        .position(|rate| *rate >= 0.9 * best)
        .context("disk read rates hold no candidate")?;
    Ok((READER_COUNTS[picked], medians))
}

/// One directory's reader-count calibration: the probe bytes, the rate at the picked count, the
/// count, and whether an earlier process measured it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::backend::gpu) struct ReaderCalibration {
    pub(in crate::backend::gpu) probe_bytes: usize,
    pub(in crate::backend::gpu) rate: f64,
    pub(in crate::backend::gpu) workers: usize,
    /// Set when the count came from the directory's record.
    pub(in crate::backend::gpu) from_record: bool,
}

impl ReaderCalibration {
    /// The calibration as a plan line prints it.
    pub(in crate::backend::gpu) fn report(&self) -> serde_json::Value {
        serde_json::json!({
            "probe_bytes": self.probe_bytes,
            "rate_bytes_per_second": self.rate,
            "workers": self.workers,
            "from_record": self.from_record,
        })
    }
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct DirectoryKey {
    pub(super) canonical_dir: String,
    pub(super) mount_identity: String,
    pub(super) slug: String,
}

/// The calibrations a process holds, one a directory.
pub(super) struct ReaderCalibrations {
    pub(super) directories: BTreeMap<DirectoryKey, ReaderCalibration>,
}

const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";

fn encode_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX_DIGITS[(b >> 4) as usize] as char);
        out.push(HEX_DIGITS[(b & 0x0f) as usize] as char);
    }
    out
}

fn format_mount_field(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len());
    for &b in bytes {
        if b.is_ascii() && b != b'\t' && b != b'\n' && b != b'\r' && b != b'%' {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX_DIGITS[(b >> 4) as usize] as char);
            out.push(HEX_DIGITS[(b & 0x0f) as usize] as char);
        }
    }
    out
}

fn unescape_mountinfo(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\'
            && i + 3 < bytes.len()
            && bytes[i + 1..i + 4]
                .iter()
                .all(|b| (b'0'..=b'7').contains(b))
        {
            let code =
                ((bytes[i + 1] - b'0') << 6) | ((bytes[i + 2] - b'0') << 3) | (bytes[i + 3] - b'0');
            out.push(code);
            i += 4;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    out
}

fn mount_point_matches(mount_point: &[u8], canonical_dir: &[u8]) -> bool {
    if mount_point == b"/" {
        return canonical_dir.starts_with(b"/");
    }
    canonical_dir == mount_point
        || canonical_dir
            .strip_prefix(mount_point)
            .is_some_and(|rest| rest.starts_with(b"/"))
}

pub(super) fn mount_identity_for_dev_with(
    canonical_dir: &[u8],
    dev: u64,
    mountinfo_path: &Path,
) -> Result<String> {
    let (maj, min) = (u64::from(libc::major(dev)), u64::from(libc::minor(dev)));
    let target = format!("{maj}:{min}");
    let mountinfo = std::fs::read(mountinfo_path)
        .with_context(|| format!("read {}", mountinfo_path.display()))?;
    let mut best: Option<(usize, MountInfoEntry<'_>)> = None;
    for line in mountinfo.split(|&b| b == b'\n') {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        if line.is_empty() {
            continue;
        }
        if split_ascii_ws(line).nth(2) != Some(target.as_bytes()) {
            continue;
        }
        let entry = parse_mountinfo_line(line)?;
        let unescaped = unescape_mountinfo(entry.mount_point);
        if mount_point_matches(&unescaped, canonical_dir) {
            let depth = unescaped.len();
            if best
                .as_ref()
                .is_none_or(|(best_depth, _)| depth >= *best_depth)
            {
                best = Some((depth, entry));
            }
        }
    }
    let (_, entry) = best.with_context(|| {
        format!(
            "mountinfo {} lacks mount for {target} containing {}",
            mountinfo_path.display(),
            String::from_utf8_lossy(canonical_dir)
        )
    })?;
    Ok(format!(
        "{}\t{}\t{}\t{}\t{}",
        format_mount_field(entry.mount_root),
        format_mount_field(entry.mount_point),
        format_mount_field(entry.fstype),
        format_mount_field(entry.source),
        format_mount_field(entry.super_opts),
    ))
}

pub(super) fn directory_key_with(dir: &Path, mountinfo_path: &Path) -> Result<DirectoryKey> {
    use std::os::unix::{ffi::OsStrExt, fs::MetadataExt};
    let canonical =
        std::fs::canonicalize(dir).with_context(|| format!("canonicalize {}", dir.display()))?;
    let metadata =
        std::fs::metadata(&canonical).with_context(|| format!("stat {}", canonical.display()))?;
    let canonical_bytes = canonical.as_os_str().as_bytes();
    let canonical_dir = encode_hex(canonical_bytes);
    let mount_identity =
        mount_identity_for_dev_with(canonical_bytes, metadata.dev(), mountinfo_path)?;
    let mut encoded = Vec::with_capacity(16 + canonical_bytes.len() + mount_identity.len());
    encoded.extend_from_slice(&(canonical_bytes.len() as u64).to_le_bytes());
    encoded.extend_from_slice(canonical_bytes);
    encoded.extend_from_slice(&(mount_identity.len() as u64).to_le_bytes());
    encoded.extend_from_slice(mount_identity.as_bytes());
    let slug = crate::generate::prefix_state::sha256(&encoded);
    Ok(DirectoryKey {
        canonical_dir,
        mount_identity,
        slug,
    })
}

/// The canonical path, mount identity and hash slug of directory `dir`.
pub(super) fn directory_key(dir: &Path) -> Result<DirectoryKey> {
    directory_key_with(dir, Path::new("/proc/self/mountinfo"))
}

impl ReaderCalibrations {
    pub(super) const fn new() -> Self {
        Self {
            directories: BTreeMap::new(),
        }
    }

    /// The calibration of `dir`'s directory: the one held, else one taken now and held.
    pub(super) fn get(
        &mut self,
        dir: &Path,
        manifest: &TensorManifest,
        runtime: Option<&Path>,
    ) -> Result<ReaderCalibration> {
        let key = directory_key(dir)?;
        if let Some(&calibration) = self.directories.get(&key) {
            return Ok(calibration);
        }
        let calibration = disk_reader_calibration(dir, manifest, runtime, &key)?;
        self.directories.insert(key, calibration);
        Ok(calibration)
    }
}

pub(super) static CALIBRATIONS: std::sync::Mutex<ReaderCalibrations> =
    std::sync::Mutex::new(ReaderCalibrations::new());

/// The reader-count calibration of `dir`'s shard directory: the one this process holds for that
/// directory, otherwise its record under `runtime` when that file exists, otherwise measured
/// and written under `runtime`. The calibrations are locked across a lookup, so a directory is
/// probed once a process. A directory is known by its canonical path and mount identity: one
/// deleted and recreated at the same canonical path while the process lives keeps the entry of
/// the earlier one.
pub(in crate::backend::gpu) fn dense_supply_workers(
    dir: &Path,
    manifest: &TensorManifest,
    runtime: Option<&Path>,
) -> Result<ReaderCalibration> {
    CALIBRATIONS
        .lock()
        .expect("reader calibrations")
        .get(dir, manifest, runtime)
}

/// Sample tensors of the calibration probe: one request per largest reader candidate, so
/// every candidate runs its own reader count. Largest first and round-robin over the shards,
/// taking the size classes in order 4 to 64 MiB, at most 128 MiB, at most 1 MiB. A manifest
/// with fewer sample tensors repeats them.
pub(super) fn disk_read_samples(manifest: &TensorManifest) -> Result<Vec<(&str, &TensorEntry)>> {
    let mut classes: [BTreeMap<&str, Vec<(&str, &TensorEntry)>>; 3] = Default::default();
    for (name, entry) in &manifest.entries {
        if !entry.load || entry.bytes == 0 {
            continue;
        }
        let class = if (4 << 20..=64 << 20).contains(&entry.bytes) {
            0
        } else if entry.bytes <= (128 << 20) {
            1
        } else if entry.bytes <= (1 << 20) {
            2
        } else {
            continue;
        };
        classes[class]
            .entry(entry.shard.as_str())
            .or_default()
            .push((name.as_str(), entry));
    }
    for entries in classes.iter_mut().flat_map(BTreeMap::values_mut) {
        entries.sort_by_key(|&(name, entry)| (std::cmp::Reverse(entry.bytes), name));
    }
    let count = READER_COUNTS[READER_COUNTS.len() - 1];
    let mut samples = Vec::with_capacity(count);
    for class in classes.iter().filter(|class| !class.is_empty()) {
        let shards: Vec<&Vec<_>> = class.values().collect();
        for round in 0..shards
            .iter()
            .map(|entries| entries.len())
            .max()
            .unwrap_or(0)
        {
            for entries in &shards {
                if samples.len() < count
                    && let Some(&sample) = entries.get(round)
                {
                    samples.push(sample);
                }
            }
        }
        if samples.len() == count {
            break;
        }
    }
    ensure!(
        !samples.is_empty(),
        "resident disk rate needs a published conditioner read sample"
    );
    let distinct = samples.len();
    for index in distinct..count {
        samples.push(samples[index % distinct]);
    }
    Ok(samples)
}

/// The reader-count calibration of `dir`'s shards: each candidate's aggregate rate through the
/// fill reader over the same samples, picked by [`pick_disk_workers`]. Under `runtime` the count
/// comes from the record persisted for the directory `key` names when that file holds one, and
/// is measured and persisted otherwise.
fn disk_reader_calibration(
    dir: &Path,
    manifest: &TensorManifest,
    runtime: Option<&Path>,
    key: &DirectoryKey,
) -> Result<ReaderCalibration> {
    if let Some(runtime) = runtime {
        std::fs::create_dir_all(runtime)
            .with_context(|| format!("create runtime directory {}", runtime.display()))?;
    }
    let path = runtime.map(|runtime| {
        runtime.join(format!(
            "disk-read-workers-v{DISK_READ_SCHEMA}-{}.json",
            key.slug
        ))
    });
    let existing_bytes = match path.as_ref() {
        Some(path) => match std::fs::read(path) {
            Ok(bytes) => Some((path, bytes)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("read disk read calibration {}", path.display()));
            }
        },
        None => None,
    };
    if let Some((path, bytes)) = existing_bytes {
        let cache: DiskReadWorkers = serde_json::from_slice(&bytes)
            .with_context(|| format!("read disk read calibration {}", path.display()))?;
        ensure!(
            cache.schema == DISK_READ_SCHEMA
                && cache.canonical_dir == key.canonical_dir
                && cache.mount_identity == key.mount_identity,
            "disk read calibration directory mismatch {}",
            path.display()
        );
        let (workers, medians) = pick_disk_workers(&cache.rounds)?;
        ensure!(
            workers == cache.workers
                && cache
                    .rates
                    .iter()
                    .zip(medians)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            "disk read calibration worker mismatch {}",
            path.display()
        );
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"disk_read_calibration": {
                    "canonical_dir": key.canonical_dir, "mount_identity": key.mount_identity,
                    "workers": cache.workers, "rates_bytes_per_second": cache.rates,
                    "rounds_bytes_per_second": cache.rounds,
                    "probe_bytes": cache.probe_bytes, "cached": true}})
            );
        }
        let rate = cache.rates[READER_COUNTS
            .iter()
            .position(|&workers| workers == cache.workers)
            .expect("persisted worker is a candidate")];
        return Ok(ReaderCalibration {
            probe_bytes: cache.probe_bytes,
            rate,
            workers: cache.workers,
            from_record: true,
        });
    }
    let samples = disk_read_samples(manifest)?;
    let mut bufs: Vec<_> = samples
        .iter()
        .map(|(_, entry)| vec![0u8; entry.bytes])
        .collect();
    let probe_bytes = bufs.iter().map(Vec::len).sum::<usize>();
    // The rate probe reads raw published bytes; the FP16 rewrite is a consumer-side
    // transform after the slot fill, so it does not gate on fp16_weights here.
    let mut readers = BTreeMap::new();
    for shard in samples
        .iter()
        .map(|(_, entry)| entry.shard.as_str())
        .collect::<BTreeSet<_>>()
    {
        readers.insert(shard.to_owned(), SpanReader::open(&dir.join(shard), true)?);
    }
    let mut rounds = Vec::with_capacity(DISK_READ_ROUNDS);
    for round in 0..DISK_READ_ROUNDS {
        let mut rates = [0f64; 4];
        let order = if round.is_multiple_of(2) {
            [0usize, 1, 2, 3]
        } else {
            [3usize, 2, 1, 0]
        };
        for index in order {
            let workers = READER_COUNTS[index];
            ensure!(
                samples.len() >= workers,
                "disk read calibration holds {} samples for {workers} readers",
                samples.len()
            );
            let began = std::time::Instant::now();
            read_samples(&readers, &samples, &mut bufs, workers)?;
            let seconds = began.elapsed().as_secs_f64();
            ensure!(
                seconds.is_finite() && seconds > 0.0,
                "invalid resident I1 fill duration"
            );
            rates[index] = probe_bytes as f64 / seconds;
        }
        rounds.push(rates);
    }
    let (workers, rates) = pick_disk_workers(&rounds)?;
    let cache = DiskReadWorkers {
        schema: DISK_READ_SCHEMA,
        canonical_dir: key.canonical_dir.clone(),
        mount_identity: key.mount_identity.clone(),
        probe_bytes,
        rounds,
        rates,
        workers,
    };
    if let Some(path) = &path {
        crate::backend::gpu::calibrate::closure::write_cache(path, &cache)?;
    }
    if crate::backend::diagnostics_enabled() {
        eprintln!(
            "{}",
            serde_json::json!({"disk_read_calibration": {
                "canonical_dir": key.canonical_dir, "mount_identity": key.mount_identity,
                "workers": workers, "rates_bytes_per_second": rates,
                "rounds_bytes_per_second": cache.rounds,
                "probe_bytes": probe_bytes, "requests": samples.len(), "cached": false}})
        );
    }
    let rate = rates[READER_COUNTS
        .iter()
        .position(|&candidate| candidate == workers)
        .expect("picked worker is a candidate")];
    Ok(ReaderCalibration {
        probe_bytes,
        rate,
        workers,
        from_record: false,
    })
}

/// Reads every sample of `samples` into its buffer with `workers` readers, as a fill reads its
/// requests: one open reader a shard, the readers claiming the samples round-robin over the
/// shards, and each sample one aligned window through a bounce buffer and one copy into its
/// buffer.
pub(super) fn read_samples(
    readers: &BTreeMap<String, SpanReader>,
    samples: &[(&str, &TensorEntry)],
    buffers: &mut [Vec<u8>],
    workers: usize,
) -> Result<()> {
    ensure!(workers > 0, "disk read calibration reader count is zero");
    ensure!(
        buffers.len() == samples.len(),
        "disk read calibration holds {} buffers for {} samples",
        buffers.len(),
        samples.len()
    );
    let order = claim_order(samples, |(_, entry)| entry.shard.as_str());
    let in_flight = workers.min(order.len().max(1));
    let next = std::sync::atomic::AtomicUsize::new(0);
    // A reader takes the buffer of the sample it claimed and holds it until it is written.
    let buffers = std::sync::Mutex::new(buffers.iter_mut().map(Some).collect::<Vec<_>>());
    std::thread::scope(|scope| -> Result<()> {
        let handles: Vec<_> = (0..in_flight)
            .map(|_| {
                scope.spawn(|| -> Result<()> {
                    let mut bounce = AlignedBytes::new(4096, 4096)?;
                    loop {
                        let claimed = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        let Some(&index) = order.get(claimed) else {
                            return Ok(());
                        };
                        let (name, entry) = samples[index];
                        let slot =
                            buffers.lock().expect("disk read calibration buffers")[index].take();
                        let buffer = slot.expect("a claimed sample holds its buffer");
                        let reader = readers.get(&entry.shard).with_context(|| {
                            format!("{name}: shard {} is not open", entry.shard)
                        })?;
                        let start = entry
                            .data_start
                            .checked_add(entry.data_offsets[0])
                            .context("tensor offset overflow")?;
                        let source = reader.read_window(start, buffer.len(), &mut bounce)?;
                        buffer.copy_from_slice(source);
                    }
                })
            })
            .collect();
        for handle in handles {
            handle
                .join()
                .map_err(|_| anyhow::anyhow!("disk read calibration reader panicked"))??;
        }
        Ok(())
    })
}
