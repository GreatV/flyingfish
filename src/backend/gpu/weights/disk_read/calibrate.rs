use super::{MountInfoEntry, parse_mountinfo_line, split_ascii_ws};
use crate::experts::disk::{AlignedBytes, SpanReader};
use crate::format::checkpoint::TensorManifest;
use crate::generate::prefill::READER_COUNTS;
use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

pub(super) const DISK_READ_SCHEMA: u32 = 6;
pub(super) const DISK_READ_ROUNDS: usize = 5;

/// The record key covers the binary, mounts, direct I/O alignment, windows and reader counts.
#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct DiskReadWorkers {
    pub(super) schema: u32,
    pub(super) key: String,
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

/// The rate is the median at the selected reader count, in bytes per second.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::backend::gpu) struct ReaderCalibration {
    pub(in crate::backend::gpu) probe_bytes: usize,
    pub(in crate::backend::gpu) rate: f64,
    pub(in crate::backend::gpu) workers: usize,
    /// Set when the count came from a persistent record.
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

/// Directories with the same probe key share one calibration per process.
pub(super) struct ReaderCalibrations {
    pub(super) probes: BTreeMap<String, ReaderCalibration>,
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

/// All reader counts use the same shard indices, offsets and window lengths.
pub(super) struct Probe {
    readers: Vec<SpanReader>,
    windows: Vec<(usize, u64, usize)>,
    pub(super) key: String,
}

impl Probe {
    pub(super) fn open(files: impl IntoIterator<Item = std::path::PathBuf>) -> Result<Self> {
        use std::os::unix::fs::MetadataExt;
        const WINDOW: u64 = 32 << 20;
        let count = READER_COUNTS[READER_COUNTS.len() - 1];
        let mut readers = Vec::new();
        let mut disks = Vec::new();
        for path in files.into_iter().take(count) {
            let reader = SpanReader::open(&path, true)?;
            ensure!(reader.file_len() != 0, "empty shard {}", path.display());
            let dev = std::fs::metadata(&path)?.dev();
            let mount = directory_key(&path)?.mount_identity;
            disks.push((dev, mount, reader.alignment));
            readers.push(reader);
        }
        ensure!(!readers.is_empty(), "disk read calibration holds no shards");
        let windows = (0..count)
            .map(|i| {
                let which = i % readers.len();
                let size = readers[which].file_len();
                let at = (i / readers.len()) as u64 % (size / WINDOW).max(1) * WINDOW;
                (which, at, size.min(WINDOW) as usize)
            })
            .collect::<Vec<_>>();
        let key = Self::signature(
            crate::backend::gpu::calibrate::binary_key()?,
            &disks,
            &windows,
        )?;
        Ok(Self {
            readers,
            windows,
            key,
        })
    }

    pub(super) fn signature(
        binary: &str,
        disks: &[(u64, String, u64)],
        windows: &[(usize, u64, usize)],
    ) -> Result<String> {
        Ok(crate::generate::prefix_state::sha256(&serde_json::to_vec(
            &(binary, disks, windows, READER_COUNTS),
        )?))
    }

    pub(super) fn path(&self, runtime: &Path) -> std::path::PathBuf {
        runtime.join(format!(
            "disk-read-workers-v{DISK_READ_SCHEMA}-{}.json",
            self.key
        ))
    }

    pub(super) fn bytes(&self) -> usize {
        self.windows.iter().map(|w| w.2).sum()
    }
}

impl ReaderCalibrations {
    pub(super) const fn new() -> Self {
        Self {
            probes: BTreeMap::new(),
        }
    }

    pub(super) fn get(
        &mut self,
        dir: &Path,
        manifest: &TensorManifest,
        runtime: Option<&Path>,
    ) -> Result<ReaderCalibration> {
        let shards = manifest
            .entries
            .values()
            .filter(|e| e.load)
            .map(|e| &e.shard)
            .collect::<BTreeSet<_>>();
        let probe = Probe::open(shards.into_iter().map(|shard| dir.join(shard)))?;
        if let Some(&calibration) = self.probes.get(&probe.key) {
            return Ok(calibration);
        }
        let calibration = disk_reader_calibration(runtime, &probe)?;
        self.probes.insert(probe.key, calibration);
        Ok(calibration)
    }
}

pub(super) static CALIBRATIONS: std::sync::Mutex<ReaderCalibrations> =
    std::sync::Mutex::new(ReaderCalibrations::new());

/// The lock spans lookup, measurement and insertion for each probe key.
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

fn disk_reader_calibration(runtime: Option<&Path>, probe: &Probe) -> Result<ReaderCalibration> {
    if let Some(runtime) = runtime {
        std::fs::create_dir_all(runtime)
            .with_context(|| format!("create runtime directory {}", runtime.display()))?;
    }
    let path = runtime.map(|runtime| probe.path(runtime));
    let probe_bytes = probe.bytes();
    if let Some(path) = &path
        && let Some(cache) = crate::backend::gpu::calibrate::closure::read_optional_cache_schema::<
            DiskReadWorkers,
        >(path, DISK_READ_SCHEMA)?
    {
        ensure!(
            cache.key == probe.key
                && cache.probe_bytes == probe_bytes
                && cache.rounds.len() == DISK_READ_ROUNDS,
            "disk read calibration key mismatch {}",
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
                    "key": probe.key,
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
    let samples = &probe.windows;
    let mut bufs: Vec<_> = samples.iter().map(|w| vec![0u8; w.2]).collect();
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
            read_samples(&probe.readers, samples, &mut bufs, workers)?;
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
        key: probe.key.clone(),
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
                "key": probe.key,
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

pub(super) fn read_samples(
    readers: &[SpanReader],
    samples: &[(usize, u64, usize)],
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
    let in_flight = workers.min(samples.len());
    let next = std::sync::atomic::AtomicUsize::new(0);
    // A reader takes the buffer of the sample it claimed and holds it until it is written.
    let buffers = std::sync::Mutex::new(buffers.iter_mut().map(Some).collect::<Vec<_>>());
    std::thread::scope(|scope| -> Result<()> {
        let handles: Vec<_> = (0..in_flight)
            .map(|_| {
                scope.spawn(|| -> Result<()> {
                    let mut bounce = AlignedBytes::new(4096, 4096)?;
                    loop {
                        let index = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        let Some(&(file, start, len)) = samples.get(index) else {
                            return Ok(());
                        };
                        let buffer = buffers.lock().expect("disk read calibration buffers")[index]
                            .take()
                            .expect("claimed once");
                        let source = readers[file].read_window(start, len, &mut bounce)?;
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
