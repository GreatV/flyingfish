//! The leaf drives behind a directory, the reader count a directory's shards take and the rate a
//! stage's shards read at, shared by every model that streams weights from disk.

use crate::checkpoint::{TensorEntry, TensorManifest};
use crate::experts::disk::{AlignedBytes, SpanReader};
use crate::prefill::READER_COUNTS;
use anyhow::{Context, Result, ensure};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

fn parse_dev_pair(text: &str, context: &str) -> Result<(u64, u64)> {
    let trimmed = text.trim();
    let (maj, min) = trimmed
        .split_once(':')
        .with_context(|| format!("{context}: invalid major:minor {trimmed:?}"))?;
    Ok((
        maj.parse::<u64>()
            .with_context(|| format!("{context}: invalid major {maj:?}"))?,
        min.parse::<u64>()
            .with_context(|| format!("{context}: invalid minor {min:?}"))?,
    ))
}

fn collect_leaf_drives(
    root: &Path,
    maj: u64,
    min: u64,
    visited: &mut std::collections::BTreeSet<(u64, u64)>,
    leaves: &mut std::collections::BTreeSet<(u64, u64)>,
) -> Result<()> {
    if !visited.insert((maj, min)) {
        return Ok(());
    }
    let node = root.join(format!("sys/dev/block/{maj}:{min}"));
    ensure!(node.exists(), "sysfs block node {} missing", node.display());
    let slaves_dir = node.join("slaves");
    let mut slaves = Vec::new();
    if slaves_dir.is_dir() {
        for entry in std::fs::read_dir(&slaves_dir)
            .with_context(|| format!("read {}", slaves_dir.display()))?
        {
            let entry = entry?;
            let dev_path = entry.path().join("dev");
            let text = std::fs::read_to_string(&dev_path)
                .with_context(|| format!("read {}", dev_path.display()))?;
            slaves.push(parse_dev_pair(&text, &dev_path.display().to_string())?);
        }
    }
    if !slaves.is_empty() {
        for (smaj, smin) in slaves {
            collect_leaf_drives(root, smaj, smin, visited, leaves)?;
        }
        return Ok(());
    }
    if node.join("partition").exists() {
        let canonical = std::fs::canonicalize(&node)
            .with_context(|| format!("canonicalize {}", node.display()))?;
        let parent = canonical
            .parent()
            .with_context(|| format!("partition {} lacks parent disk", canonical.display()))?;
        let dev_path = parent.join("dev");
        let text = std::fs::read_to_string(&dev_path)
            .with_context(|| format!("read {}", dev_path.display()))?;
        leaves.insert(parse_dev_pair(&text, &dev_path.display().to_string())?);
    } else {
        leaves.insert((maj, min));
    }
    Ok(())
}

fn overlay_backing_path(super_opts: &str) -> Option<&str> {
    for opt in super_opts.split(',') {
        if let Some(path) = opt.strip_prefix("upperdir=")
            && !path.is_empty()
        {
            return Some(path);
        }
    }
    for opt in super_opts.split(',') {
        if let Some(paths) = opt.strip_prefix("lowerdir=")
            && let Some(first) = paths.split(':').find(|p| !p.is_empty())
        {
            return Some(first);
        }
    }
    None
}

#[derive(Clone, Copy)]
struct PathStat {
    dev: u64,
    rdev: u64,
    is_block: bool,
}

fn stat_path(path: &Path) -> std::io::Result<PathStat> {
    use std::os::unix::fs::{FileTypeExt, MetadataExt};
    let meta = std::fs::metadata(path)?;
    Ok(PathStat {
        dev: meta.dev(),
        rdev: meta.rdev(),
        is_block: meta.file_type().is_block_device(),
    })
}

fn btrfs_fsid_devices(root: &Path, target: (u64, u64)) -> Result<Option<Vec<(u64, u64)>>> {
    let btrfs_root = root.join("sys/fs/btrfs");
    let entries = match std::fs::read_dir(&btrfs_root) {
        Ok(entries) => entries,
        Err(error) if error.raw_os_error() == Some(libc::ENOENT) => return Ok(None),
        Err(error) => return Err(error).with_context(|| format!("read {}", btrfs_root.display())),
    };
    for entry in entries {
        let entry = entry.with_context(|| format!("read {}", btrfs_root.display()))?;
        let fsid_path = entry.path();
        let ftype = entry
            .file_type()
            .with_context(|| format!("stat {}", fsid_path.display()))?;
        if !ftype.is_dir() && !ftype.is_symlink() {
            continue;
        }
        let devices_dir = fsid_path.join("devices");
        let dev_entries = match std::fs::read_dir(&devices_dir) {
            Ok(entries) => entries,
            Err(error) if error.raw_os_error() == Some(libc::ENOENT) => continue,
            Err(error) => {
                return Err(error).with_context(|| format!("read {}", devices_dir.display()));
            }
        };
        let mut devs = Vec::new();
        for dev_entry in dev_entries {
            let dev_entry = dev_entry.with_context(|| format!("read {}", devices_dir.display()))?;
            let dev_path = dev_entry.path().join("dev");
            let text = std::fs::read_to_string(&dev_path)
                .with_context(|| format!("read {}", dev_path.display()))?;
            devs.push(parse_dev_pair(&text, &dev_path.display().to_string())?);
        }
        if devs.contains(&target) {
            return Ok(Some(devs));
        }
    }
    Ok(None)
}

fn block_drive_count_for_dev_with(
    dev: u64,
    root: &Path,
    dir: &Path,
    stat_fn: &dyn Fn(&Path) -> std::io::Result<PathStat>,
) -> Result<(usize, String)> {
    let (maj, min) = (u64::from(libc::major(dev)), u64::from(libc::minor(dev)));
    if maj == 0 {
        let mountinfo_path = root.join("proc/self/mountinfo");
        let mountinfo = std::fs::read_to_string(&mountinfo_path)
            .with_context(|| format!("read {}", mountinfo_path.display()))?;
        let target = format!("0:{min}");
        let line = mountinfo
            .lines()
            .find(|line| line.split_whitespace().nth(2) == Some(target.as_str()))
            .with_context(|| {
                format!(
                    "mountinfo {} lacks device {target} for {}",
                    mountinfo_path.display(),
                    dir.display()
                )
            })?;
        let (_, tail) = line
            .split_once(" - ")
            .with_context(|| format!("mountinfo line missing separator: {line}"))?;
        let mut fields = tail.split_whitespace();
        let fstype = fields.next().context("mountinfo missing fstype")?;
        let source = fields.next().unwrap_or("");
        let super_opts = fields.next().unwrap_or("");
        let resolve_under_root = |path: &str| {
            if root == Path::new("/") {
                PathBuf::from(path)
            } else {
                root.join(path.trim_start_matches('/'))
            }
        };
        if fstype == "overlay" {
            let backing = overlay_backing_path(super_opts).with_context(|| {
                format!(
                    "overlay mount 0:{min} lacks upperdir/lowerdir for {}",
                    dir.display()
                )
            })?;
            let backing_path = resolve_under_root(backing);
            let backing_dev = match stat_fn(&backing_path) {
                Ok(st) => st.dev,
                Err(error) if error.raw_os_error() == Some(libc::ENOENT) => {
                    return Ok((1, "overlay_backing_unresolved".into()));
                }
                Err(error) => {
                    return Err(error).with_context(|| {
                        format!("stat overlay backing {}", backing_path.display())
                    });
                }
            };
            let bmaj = u64::from(libc::major(backing_dev));
            if bmaj == 0 {
                return Ok((1, "overlay_virtual_backing".into()));
            }
            return block_drive_count_for_dev_with(backing_dev, root, &backing_path, stat_fn);
        }
        if matches!(
            fstype,
            "tmpfs" | "ramfs" | "fuse" | "fuseblk" | "nfs" | "nfs4" | "9p" | "virtiofs"
        ) || fstype.starts_with("fuse.")
        {
            return Ok((1, "virtual_fs".into()));
        }
        let source_paths: Vec<&str> = source.split(':').collect();
        if !source.is_empty() && source_paths.iter().all(|p| p.starts_with('/')) {
            let mut visited = std::collections::BTreeSet::new();
            let mut leaves = std::collections::BTreeSet::new();
            let mut used_btrfs_sysfs = false;
            for src in source_paths {
                let src_path = resolve_under_root(src);
                let st = match stat_fn(&src_path) {
                    Ok(st) => st,
                    Err(error) if error.raw_os_error() == Some(libc::ENOENT) => continue,
                    Err(error) => {
                        return Err(error)
                            .with_context(|| format!("stat mount source {}", src_path.display()));
                    }
                };
                if !st.is_block {
                    continue;
                }
                let rpair = (
                    u64::from(libc::major(st.rdev)),
                    u64::from(libc::minor(st.rdev)),
                );
                if fstype == "btrfs"
                    && let Some(devs) = btrfs_fsid_devices(root, rpair)?
                {
                    used_btrfs_sysfs = true;
                    for (dmaj, dmin) in devs {
                        collect_leaf_drives(root, dmaj, dmin, &mut visited, &mut leaves)?;
                    }
                    continue;
                }
                collect_leaf_drives(root, rpair.0, rpair.1, &mut visited, &mut leaves)?;
            }
            if !leaves.is_empty() {
                let reason = if used_btrfs_sysfs {
                    "btrfs_devices"
                } else {
                    "mount_source"
                };
                return Ok((leaves.len(), reason.into()));
            }
        }
        return Ok((1, format!("unresolved_fs:{fstype}")));
    }
    let mut visited = std::collections::BTreeSet::new();
    let mut leaves = std::collections::BTreeSet::new();
    collect_leaf_drives(root, maj, min, &mut visited, &mut leaves)?;
    ensure!(
        !leaves.is_empty(),
        "no physical drives resolved for {maj}:{min} ({})",
        dir.display()
    );
    Ok((leaves.len(), "sysfs_block".into()))
}

fn block_drive_count_for_dev(dev: u64, root: &Path, dir: &Path) -> Result<(usize, String)> {
    block_drive_count_for_dev_with(dev, root, dir, &stat_path)
}

pub(in crate::backend::cuda) fn block_drive_count(dir: &Path) -> Result<(usize, String)> {
    use std::os::unix::fs::MetadataExt;
    let dev = std::fs::metadata(dir)
        .with_context(|| format!("stat {}", dir.display()))?
        .dev();
    block_drive_count_for_dev(dev, Path::new("/"), dir)
}

/// Round-robin claim order across the shard queues of `requests`: position-major over the
/// per-shard tensor queues, so concurrent claimers spread across shards.
pub(crate) fn claim_order<'a, T>(
    requests: &'a [T],
    shard: impl Fn(&'a T) -> &'a str,
) -> Vec<usize> {
    let mut queues: BTreeMap<&'a str, Vec<usize>> = BTreeMap::new();
    for (index, request) in requests.iter().enumerate() {
        queues.entry(shard(request)).or_default().push(index);
    }
    let queues: Vec<Vec<usize>> = queues.into_values().collect();
    let total: usize = queues.iter().map(Vec::len).sum();
    let mut order = Vec::with_capacity(total);
    let deepest = queues.iter().map(Vec::len).max().unwrap_or(0);
    for position in 0..deepest {
        for queue in &queues {
            if let Some(&index) = queue.get(position) {
                order.push(index);
            }
        }
    }
    order
}

const DISK_READ_SCHEMA: u32 = 3;

/// Measured aggregate direct-read rate per candidate worker count, persisted for one shard
/// directory of one device: a volume over drives of different speed gives every directory
/// its own rate.
#[derive(serde::Serialize, serde::Deserialize)]
struct DiskReadWorkers {
    schema: u32,
    st_dev: u64,
    st_ino: u64,
    probe_bytes: usize,
    rates: [f64; 4],
    workers: usize,
}

/// The smallest candidate whose rate reaches 90% of the best measured rate.
fn pick_disk_workers(rates: &[f64; 4]) -> Result<usize> {
    let best = rates.iter().copied().fold(f64::NAN, f64::max).max(0.0);
    ensure!(
        rates.iter().all(|rate| rate.is_finite() && *rate > 0.0) && best > 0.0,
        "disk read rates {rates:?}"
    );
    let picked = rates
        .iter()
        .position(|rate| *rate >= 0.9 * best)
        .context("disk read rates hold no candidate")?;
    Ok(READER_COUNTS[picked])
}

/// One directory's reader-count calibration: the probe bytes, the rate at the picked count, the
/// count, and whether an earlier process measured it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::backend::cuda) struct ReaderCalibration {
    pub(in crate::backend::cuda) probe_bytes: usize,
    pub(in crate::backend::cuda) rate: f64,
    pub(in crate::backend::cuda) workers: usize,
    /// Set when the count came from the directory's record.
    pub(in crate::backend::cuda) from_record: bool,
}

impl ReaderCalibration {
    /// The calibration as a plan line prints it.
    pub(in crate::backend::cuda) fn report(&self) -> serde_json::Value {
        serde_json::json!({
            "probe_bytes": self.probe_bytes,
            "rate_bytes_per_second": self.rate,
            "workers": self.workers,
            "from_record": self.from_record,
        })
    }
}

/// The calibrations a process holds, one a directory.
struct ReaderCalibrations {
    directories: BTreeMap<(u64, u64), ReaderCalibration>,
}

/// The device and inode of directory `dir`.
fn directory_key(dir: &Path) -> std::io::Result<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let metadata = std::fs::metadata(dir)?;
    Ok((metadata.dev(), metadata.ino()))
}

impl ReaderCalibrations {
    const fn new() -> Self {
        Self {
            directories: BTreeMap::new(),
        }
    }

    /// The calibration of `dir`'s directory: the one held, else one taken now and held.
    fn get(
        &mut self,
        dir: &Path,
        manifest: &TensorManifest,
        runtime: Option<&Path>,
    ) -> Result<ReaderCalibration> {
        let key = directory_key(dir)?;
        if let Some(&calibration) = self.directories.get(&key) {
            return Ok(calibration);
        }
        let calibration = disk_reader_calibration(dir, manifest, runtime, key)?;
        self.directories.insert(key, calibration);
        Ok(calibration)
    }
}

static CALIBRATIONS: std::sync::Mutex<ReaderCalibrations> =
    std::sync::Mutex::new(ReaderCalibrations::new());

/// The reader-count calibration of `dir`'s shard directory: the one this process holds for that
/// directory, otherwise its record under `runtime` when that file exists, otherwise measured
/// and written under `runtime`. The calibrations are locked across a lookup, so a directory is
/// probed once a process. A directory is known by its device and inode: one deleted and
/// recreated while the process lives keeps the entry of the earlier one.
pub(in crate::backend::cuda) fn dense_supply_workers(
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
fn disk_read_samples(manifest: &TensorManifest) -> Result<Vec<(&str, &TensorEntry)>> {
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
    key: (u64, u64),
) -> Result<ReaderCalibration> {
    let (st_dev, st_ino) = key;
    if let Some(runtime) = runtime {
        std::fs::create_dir_all(runtime)
            .with_context(|| format!("create runtime directory {}", runtime.display()))?;
    }
    let path = runtime.map(|runtime| {
        runtime.join(format!(
            "disk-read-workers-v{DISK_READ_SCHEMA}-{st_dev}-{st_ino}.json"
        ))
    });
    if let Some(path) = path.as_ref()
        && let Ok(bytes) = std::fs::read(path)
    {
        let cache: DiskReadWorkers = serde_json::from_slice(&bytes)
            .with_context(|| format!("read disk read calibration {}", path.display()))?;
        ensure!(
            cache.schema == DISK_READ_SCHEMA && cache.st_dev == st_dev && cache.st_ino == st_ino,
            "disk read calibration directory mismatch {}",
            path.display()
        );
        let workers = pick_disk_workers(&cache.rates)?;
        ensure!(
            workers == cache.workers,
            "disk read calibration worker mismatch {}",
            path.display()
        );
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"disk_read_calibration": {"st_dev": st_dev, "st_ino": st_ino,
                    "workers": cache.workers, "rates_bytes_per_second": cache.rates,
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
    let mut rates = [0f64; 4];
    for (index, &workers) in READER_COUNTS.iter().enumerate() {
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
    let workers = pick_disk_workers(&rates)?;
    let cache = DiskReadWorkers {
        schema: DISK_READ_SCHEMA,
        st_dev,
        st_ino,
        probe_bytes,
        rates,
        workers,
    };
    if let Some(path) = &path {
        crate::backend::cuda::closure::write_cache(path, &cache)?;
    }
    if crate::backend::diagnostics_enabled() {
        eprintln!(
            "{}",
            serde_json::json!({"disk_read_calibration": {"st_dev": st_dev, "st_ino": st_ino,
                "workers": workers, "rates_bytes_per_second": rates,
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
fn read_samples(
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

/// The shards a stage loads: name, size and modification time.
type ShardSet = Vec<(String, u64, (i64, i32))>;

/// Measured read rate of the shards one stage loads, kept under runtime with their file set and
/// measured again at every setup: a stage is priced by the files it reads, where the calibration
/// of the reader count reads the first directory only. Behind a record of the same shards a slow
/// class once recorded is kept, at a bound that only goes down.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) struct StageRead {
    schema: u32,
    st_dev: u64,
    st_ino: u64,
    /// The shards the stage loads: name, size and modification time.
    files: ShardSet,
    /// Windows planned and windows read over the probe's passes; they differ when a pass stopped
    /// at its limit.
    windows: usize,
    read: usize,
    /// Payload bytes a second of every window the stage's readers read together.
    aggregate: f64,
    /// The slow windows' share of the bytes read one window at a time and the rate the stage is
    /// priced at in place of its aggregate: for one file set the least bound a probe or its record
    /// has given, kept while a probe finds no class. `None` when the stage is priced at its
    /// aggregate.
    slow: Option<(f64, f64)>,
    /// The rate the stage is priced at every count of [`READER_COUNTS`]: its rate at `workers`
    /// scaled by each count's first-round rate over the one measured at `workers`. Set for a
    /// stage whose placement prices every count.
    #[serde(skip)]
    pub(crate) rounds: Option<[f64; 4]>,
}

impl StageRead {
    /// The rate the stage is priced at.
    pub(crate) fn rate(&self) -> f64 {
        self.slow.map_or(self.aggregate, |(_, bound)| bound)
    }

    fn report(&self, workers: usize) -> serde_json::Value {
        serde_json::json!({"stage_read": {
            "st_dev": self.st_dev, "st_ino": self.st_ino, "workers": workers,
            "windows": self.windows, "read": self.read,
            "aggregate_bytes_per_second": self.aggregate,
            "slow_share": self.slow.map(|(share, _)| share),
            "rate_bytes_per_second": self.rate(),
            "rounds_bytes_per_second": self.rounds}})
    }
}

const STAGE_READ_SCHEMA: u32 = 4;
const STAGE_READ_WINDOW: u64 = 8 << 20;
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
fn van_der_corput(index: u64) -> (u64, u32) {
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
fn stage_windows(len: u64, count: usize, window: u64, align: u64) -> Vec<(u64, u64)> {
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
fn stage_neighbours(points: &[(u64, u64)], len: u64, window: u64) -> Vec<(u64, u64)> {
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
fn slow_windows(alone: &[(u64, f64)]) -> Option<(f64, f64)> {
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
fn bounded(slow: Option<(f64, f64)>, prior: Option<f64>) -> Option<(f64, f64)> {
    slow.map(|(share, median)| {
        let bound = prior.map_or(median, |prior| median.min(prior));
        (share, bound)
    })
}

/// The slow class a probe finds behind a record of the same shards: a recorded class is kept when
/// the probe finds none, and a found one takes the lesser of its median rate and the recorded
/// bound.
fn kept(slow: Option<(f64, f64)>, recorded: Option<(f64, f64)>) -> Option<(f64, f64)> {
    match (slow, recorded) {
        (Some((share, median)), Some((_, bound))) => Some((share, median.min(bound))),
        (None, recorded) => recorded,
        (slow, None) => slow,
    }
}

/// The shards `manifest` loads from `dir` with their sizes and modification times.
fn stage_files(dir: &Path, manifest: &TensorManifest) -> Result<ShardSet> {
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
struct StageProbe {
    alone: Vec<(u64, f64)>,
    windows: usize,
    read: usize,
    aggregate: f64,
    /// Every reader count of [`READER_COUNTS`] with the payload bytes a second of its pass over
    /// the first round; `None` when the probe read `workers` alone.
    rounds: Option<[(usize, f64); 4]>,
}

impl StageProbe {
    /// A pass stopped at its limit.
    #[cfg(test)]
    fn partial(&self) -> bool {
        self.read < self.windows
    }
}

/// Reads `windows` with `count` threads, `count` windows in flight: the first `round` of them
/// whole whatever their time, the rest until `limit` has passed past that round. Returns the
/// windows read and their payload bytes a second.
fn read_together(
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
fn stage_probe(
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
fn anchored_rates(priced: f64, rounds: [(usize, f64); 4], workers: usize) -> [f64; 4] {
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
/// device and inode beside its file set: behind a record of the same shards a class once recorded
/// is kept at a bound that only goes down, and behind a record of other shards a class found takes
/// the recorded rate at most. A probe that stopped at its limit is kept as any other. `limit` is
/// the time a pass may take past its first round. With `every` the record carries the stage's
/// rate at every reader count of [`READER_COUNTS`]: its rate at `workers`, the aggregate or the
/// slow class's bound, scaled by each count's first-round rate over the one measured at `workers`.
pub(crate) fn stage_read(
    dir: &Path,
    manifest: &TensorManifest,
    runtime: &Path,
    (workers, drives): (usize, usize),
    limit: std::time::Duration,
    every: bool,
) -> Result<StageRead> {
    use std::os::unix::fs::MetadataExt;
    let metadata = std::fs::metadata(dir).with_context(|| format!("stat {}", dir.display()))?;
    let (st_dev, st_ino) = (metadata.dev(), metadata.ino());
    #[cfg(all(test, feature = "cuda"))]
    PROBED_COUNTS.with(|probed| probed.borrow_mut().push(((st_dev, st_ino), workers)));
    std::fs::create_dir_all(runtime)
        .with_context(|| format!("create runtime directory {}", runtime.display()))?;
    let path = runtime.join(format!(
        "disk-read-stage-v{STAGE_READ_SCHEMA}-{st_dev}-{st_ino}.json"
    ));
    let prior = std::fs::read(&path)
        .ok()
        .map(|bytes| -> Result<StageRead> {
            let cache: StageRead = serde_json::from_slice(&bytes)
                .with_context(|| format!("read stage read calibration {}", path.display()))?;
            ensure!(
                cache.schema == STAGE_READ_SCHEMA
                    && cache.st_dev == st_dev
                    && cache.st_ino == st_ino,
                "stage read calibration directory mismatch {}",
                path.display()
            );
            Ok(cache)
        })
        .transpose()?;
    let files = stage_files(dir, manifest)?;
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
        st_dev,
        st_ino,
        files,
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
    crate::backend::cuda::closure::write_cache(&path, &measured)?;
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
    use std::os::unix::fs::MetadataExt;
    let metadata = std::fs::metadata(dir)?;
    let record = StageRead {
        schema: STAGE_READ_SCHEMA,
        st_dev: metadata.dev(),
        st_ino: metadata.ino(),
        files: stage_files(dir, manifest)?,
        windows: 0,
        read: 0,
        aggregate: bound,
        slow: Some((share, bound)),
        rounds: None,
    };
    crate::backend::cuda::closure::write_cache(
        &runtime.join(format!(
            "disk-read-stage-v{STAGE_READ_SCHEMA}-{}-{}.json",
            record.st_dev, record.st_ino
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
    use std::os::unix::fs::MetadataExt;
    let metadata = std::fs::metadata(dir)?;
    let (st_dev, st_ino) = (metadata.dev(), metadata.ino());
    let workers = pick_disk_workers(&rates)?;
    std::fs::write(
        runtime.join(format!(
            "disk-read-workers-v{DISK_READ_SCHEMA}-{st_dev}-{st_ino}.json"
        )),
        serde_json::to_vec(&DiskReadWorkers {
            schema: DISK_READ_SCHEMA,
            st_dev,
            st_ino,
            probe_bytes: 83886080,
            rates,
            workers,
        })?,
    )?;
    Ok(workers)
}

// The reader counts `stage_read` probed at in this thread, a directory an entry: a test reads them.
#[cfg(all(test, feature = "cuda"))]
thread_local! {
    static PROBED_COUNTS: std::cell::RefCell<Vec<((u64, u64), usize)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The reader counts `stage_read` probed `dir`'s directory at in this thread.
#[cfg(all(test, feature = "cuda"))]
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

/// Forgets the calibration the process holds for `dir`'s directory: a test's directory can carry
/// the inode of one an earlier test of the process calibrated.
#[cfg(all(test, feature = "cuda"))]
pub(crate) fn forget_reader_calibration(dir: &Path) -> Result<()> {
    let key = directory_key(dir)?;
    CALIBRATIONS
        .lock()
        .expect("reader calibrations")
        .directories
        .remove(&key);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::Dtype;

    #[test]
    fn leaf_drives_resolve_through_sysfs_mounts_and_overlays() -> Result<()> {
        let root =
            std::env::temp_dir().join(format!("ff-disk-read-topology-{}", std::process::id()));
        std::fs::remove_dir_all(&root).ok();
        let result = (|| -> Result<()> {
            // Synthetic sysfs topologies: 1-drive partition (T4), 2 partitions on 1 disk,
            // 3-drive LVM (4090), tmpfs, and missing sysfs node error.
            let sys_block = root.join("sys/dev/block");
            let devices = root.join("sys/devices");
            std::fs::create_dir_all(&sys_block)?;
            // Disk sda (8:0) with two partitions sda1 (8:1) and sda2 (8:2).
            let sda = devices.join("sda");
            let sda1 = sda.join("sda1");
            let sda2 = sda.join("sda2");
            std::fs::create_dir_all(&sda1)?;
            std::fs::create_dir_all(&sda2)?;
            std::fs::write(sda.join("dev"), "8:0\n")?;
            std::fs::write(sda1.join("dev"), "8:1\n")?;
            std::fs::write(sda1.join("partition"), "1\n")?;
            std::fs::write(sda2.join("dev"), "8:2\n")?;
            std::fs::write(sda2.join("partition"), "2\n")?;
            std::os::unix::fs::symlink(&sda, sys_block.join("8:0"))?;
            std::os::unix::fs::symlink(&sda1, sys_block.join("8:1"))?;
            std::os::unix::fs::symlink(&sda2, sys_block.join("8:2"))?;
            // LVM dm-1 (252:1) spanning sda1 + sda2 -> 1 physical disk.
            let dm1 = devices.join("dm-1");
            std::fs::create_dir_all(dm1.join("slaves"))?;
            std::fs::write(dm1.join("dev"), "252:1\n")?;
            std::os::unix::fs::symlink(&sda1, dm1.join("slaves/sda1"))?;
            std::os::unix::fs::symlink(&sda2, dm1.join("slaves/sda2"))?;
            std::os::unix::fs::symlink(&dm1, sys_block.join("252:1"))?;
            // 3-NVMe LVM dm-0 (252:0): nvme0n1 (259:0), nvme1n1p3 (259:5 -> nvme1n1 259:2), nvme2n1 (259:1).
            let nvme0 = devices.join("nvme0n1");
            let nvme1 = devices.join("nvme1n1");
            let nvme1p3 = nvme1.join("nvme1n1p3");
            let nvme2 = devices.join("nvme2n1");
            for d in [&nvme0, &nvme1p3, &nvme2] {
                std::fs::create_dir_all(d)?;
            }
            std::fs::write(nvme0.join("dev"), "259:0\n")?;
            std::fs::write(nvme1.join("dev"), "259:2\n")?;
            std::fs::write(nvme1p3.join("dev"), "259:5\n")?;
            std::fs::write(nvme1p3.join("partition"), "3\n")?;
            std::fs::write(nvme2.join("dev"), "259:1\n")?;
            std::os::unix::fs::symlink(&nvme0, sys_block.join("259:0"))?;
            std::os::unix::fs::symlink(&nvme1, sys_block.join("259:2"))?;
            std::os::unix::fs::symlink(&nvme1p3, sys_block.join("259:5"))?;
            std::os::unix::fs::symlink(&nvme2, sys_block.join("259:1"))?;
            let dm0 = devices.join("dm-0");
            std::fs::create_dir_all(dm0.join("slaves"))?;
            std::fs::write(dm0.join("dev"), "252:0\n")?;
            std::os::unix::fs::symlink(&nvme0, dm0.join("slaves/nvme0n1"))?;
            std::os::unix::fs::symlink(&nvme1p3, dm0.join("slaves/nvme1n1p3"))?;
            std::os::unix::fs::symlink(&nvme2, dm0.join("slaves/nvme2n1"))?;
            std::os::unix::fs::symlink(&dm0, sys_block.join("252:0"))?;
            std::fs::create_dir_all(root.join("proc/self"))?;
            let existing_upper = root.join("existing_upper");
            std::fs::create_dir_all(&existing_upper)?;
            std::fs::write(root.join("not_a_dir"), b"x")?;
            std::fs::write(
                root.join("proc/self/mountinfo"),
                concat!(
                    "28 24 0:25 / /run rw - tmpfs tmpfs rw\n",
                    "29 24 0:26 / /content rw - overlay overlay rw,upperdir=/missing/host/upper,lowerdir=/missing/host/lower\n",
                    "30 24 0:27 / /bad rw - overlay overlay rw,upperdir=/not_a_dir/upper,lowerdir=/missing/host/lower\n",
                    "31 24 0:28 / /resolved rw - overlay overlay rw,upperdir=/existing_upper,lowerdir=/missing/host/lower\n",
                    "32 24 0:29 /@ /btrfs_single rw - btrfs /dev/dm-0 rw,subvol=/@\n",
                    "33 24 0:30 /@ /btrfs_multi rw - btrfs /dev/nvme0n1 rw,subvol=/@\n",
                    "34 24 0:31 / /zfs_models rw - zfs rpool/models rw\n",
                    "35 24 0:32 / /btrfs_bad rw - btrfs /not_a_dir/dev rw\n",
                    "36 24 0:33 / /btrfs_missing rw - btrfs /dev/missing_btrfs_dev rw\n",
                ),
            )?;
            let btrfs_features = root.join("sys/fs/btrfs/features");
            std::fs::create_dir_all(&btrfs_features)?;
            std::fs::write(root.join("sys/fs/btrfs/attr"), b"1\n")?;
            let btrfs_devs = root.join("sys/fs/btrfs/11111111-2222-3333-4444-555555555555/devices");
            std::fs::create_dir_all(&btrfs_devs)?;
            std::os::unix::fs::symlink(&nvme0, btrfs_devs.join("nvme0n1"))?;
            std::os::unix::fs::symlink(&nvme2, btrfs_devs.join("nvme2n1"))?;
            let makedev = |maj: u64, min: u64| libc::makedev(maj as u32, min as u32);
            assert_eq!(
                block_drive_count_for_dev(makedev(8, 1), &root, &root)?,
                (1, "sysfs_block".into())
            );
            assert_eq!(
                block_drive_count_for_dev(makedev(252, 1), &root, &root)?,
                (1, "sysfs_block".into())
            );
            assert_eq!(
                block_drive_count_for_dev(makedev(252, 0), &root, &root)?,
                (3, "sysfs_block".into())
            );
            assert_eq!(
                block_drive_count_for_dev(makedev(0, 25), &root, &root)?,
                (1, "virtual_fs".into())
            );
            assert_eq!(
                block_drive_count_for_dev(makedev(0, 26), &root, &root)?,
                (1, "overlay_backing_unresolved".into())
            );
            let non_enoent = block_drive_count_for_dev(makedev(0, 27), &root, &root)
                .err()
                .context("ENOTDIR overlay backing stat must error")?;
            assert!(
                non_enoent.to_string().contains("not_a_dir/upper"),
                "unexpected ENOTDIR error: {non_enoent:#}"
            );
            assert_eq!(
                block_drive_count_for_dev_with(makedev(0, 28), &root, &root, &|path| {
                    assert_eq!(path, existing_upper.as_path());
                    Ok(PathStat {
                        dev: makedev(252, 0),
                        rdev: 0,
                        is_block: false,
                    })
                })?,
                (3, "sysfs_block".into())
            );
            assert_eq!(
                block_drive_count_for_dev_with(makedev(0, 29), &root, &root, &|path| {
                    assert_eq!(path, root.join("dev/dm-0").as_path());
                    Ok(PathStat {
                        dev: makedev(0, 5),
                        rdev: makedev(252, 0),
                        is_block: true,
                    })
                })?,
                (3, "mount_source".into())
            );
            assert_eq!(
                block_drive_count_for_dev_with(makedev(0, 30), &root, &root, &|path| {
                    assert_eq!(path, root.join("dev/nvme0n1").as_path());
                    Ok(PathStat {
                        dev: makedev(0, 5),
                        rdev: makedev(259, 0),
                        is_block: true,
                    })
                })?,
                (2, "btrfs_devices".into())
            );
            assert_eq!(
                block_drive_count_for_dev(makedev(0, 31), &root, &root)?,
                (1, "unresolved_fs:zfs".into())
            );
            let bad_src = block_drive_count_for_dev(makedev(0, 32), &root, &root)
                .err()
                .context("ENOTDIR mount source stat must error")?;
            assert!(
                bad_src.to_string().contains("not_a_dir/dev"),
                "unexpected ENOTDIR mount source error: {bad_src:#}"
            );
            assert_eq!(
                block_drive_count_for_dev(makedev(0, 33), &root, &root)?,
                (1, "unresolved_fs:btrfs".into())
            );
            {
                use std::os::unix::fs::MetadataExt;
                let upper_dev = std::fs::metadata(&existing_upper)?.dev();
                let (umaj, umin) = (
                    u64::from(libc::major(upper_dev)),
                    u64::from(libc::minor(upper_dev)),
                );
                if umaj != 0 {
                    let ov_root = root.join("overlay_real_stat");
                    let ov_sys_block = ov_root.join("sys/dev/block");
                    let ov_devs = ov_root.join("sys/devices");
                    let leaf_maj = if umaj == 259 { 258 } else { 259 };
                    std::fs::create_dir_all(&ov_sys_block)?;
                    let dm_ov = ov_devs.join("dm-ov");
                    std::fs::create_dir_all(dm_ov.join("slaves"))?;
                    std::fs::write(dm_ov.join("dev"), format!("{umaj}:{umin}\n"))?;
                    for (idx, min_id) in [0u64, 1, 2].into_iter().enumerate() {
                        let leaf = ov_devs.join(format!("disk{idx}"));
                        std::fs::create_dir_all(&leaf)?;
                        std::fs::write(leaf.join("dev"), format!("{leaf_maj}:{min_id}\n"))?;
                        std::os::unix::fs::symlink(
                            &leaf,
                            ov_sys_block.join(format!("{leaf_maj}:{min_id}")),
                        )?;
                        std::os::unix::fs::symlink(&leaf, dm_ov.join(format!("slaves/disk{idx}")))?;
                    }
                    std::os::unix::fs::symlink(
                        &dm_ov,
                        ov_sys_block.join(format!("{umaj}:{umin}")),
                    )?;
                    std::fs::create_dir_all(ov_root.join("proc/self"))?;
                    std::fs::create_dir_all(ov_root.join("existing_upper"))?;
                    std::fs::write(
                        ov_root.join("proc/self/mountinfo"),
                        "31 24 0:28 / /resolved rw - overlay overlay rw,upperdir=/existing_upper,lowerdir=/missing/host/lower\n",
                    )?;
                    assert_eq!(
                        block_drive_count_for_dev(makedev(0, 28), &ov_root, &ov_root)?,
                        (3, "sysfs_block".into())
                    );
                }
            }
            assert!(block_drive_count_for_dev(makedev(8, 99), &root, &root).is_err());
            Ok(())
        })();
        std::fs::remove_dir_all(&root).ok();
        result
    }

    #[test]
    fn disk_worker_pick_takes_the_smallest_candidate_near_the_best_rate() -> Result<()> {
        use super::pick_disk_workers;
        use crate::prefill::READER_COUNTS;
        assert_eq!(pick_disk_workers(&[1.0e9, 5.0e9, 8.0e9, 7.0e9])?, 4);
        assert_eq!(pick_disk_workers(&[1.0e9, 7.6e9, 8.0e9, 7.9e9])?, 2);
        assert_eq!(pick_disk_workers(&[6.0e9, 7.0e9, 8.0e9, 7.5e9])?, 4);
        assert_eq!(pick_disk_workers(&[2.0e9, 2.0e9, 2.0e9, 2.0e9])?, 1);
        assert!(pick_disk_workers(&[0.0, 1.0e9, 1.0e9, 1.0e9]).is_err());
        assert!(pick_disk_workers(&[f64::NAN, 1.0e9, 1.0e9, 1.0e9]).is_err());
        assert_eq!(READER_COUNTS, [1, 2, 4, 8]);
        Ok(())
    }

    #[test]
    fn every_directory_keeps_its_own_reader_count() -> Result<()> {
        let root = std::env::temp_dir().join(format!("ff-disk-calibration-{}", std::process::id()));
        let result = (|| -> Result<()> {
            let runtime = root.join("runtime");
            let mut calibrations = ReaderCalibrations::new();
            std::fs::create_dir_all(&runtime)?;
            let empty = TensorManifest {
                entries: BTreeMap::new(),
                resident_bytes: 0,
            };
            // Two directories hold records at different counts.
            let first = root.join("first");
            let second = root.join("second");
            std::fs::create_dir_all(&first)?;
            std::fs::create_dir_all(&second)?;
            plant_reader_calibration(&runtime, &first, [2.0; 4])?;
            plant_reader_calibration(&runtime, &second, [0.5, 3.0e9, 3.0e9, 3.0e9])?;
            let one = calibrations.get(&first, &empty, Some(&runtime))?;
            ensure!(
                one == ReaderCalibration {
                    probe_bytes: 83_886_080,
                    rate: 2.0,
                    workers: 1,
                    from_record: true
                },
                "the first directory's calibration is {one:?}"
            );
            let two = calibrations.get(&second, &empty, Some(&runtime))?;
            ensure!(
                two == ReaderCalibration {
                    probe_bytes: 83_886_080,
                    rate: 3.0e9,
                    workers: 2,
                    from_record: true
                },
                "the second directory's calibration is {two:?}"
            );
            // The third directory holds no record: its rate is measured on its shards and kept.
            let third = root.join("third");
            let kib = 1usize << 10;
            std::fs::create_dir_all(&third)?;
            std::fs::write(third.join("shard.bin"), vec![0u8; 128 * kib])?;
            let entry = |offset: u64| TensorEntry {
                dtype: Dtype::BF16,
                shape: vec![32 * kib],
                shard: "shard.bin".to_owned(),
                bytes: 64 * kib,
                load: true,
                data_start: 0,
                data_offsets: [offset, offset + (64 * kib) as u64],
                scope: crate::checkpoint::TensorScope::Text,
                layer: None,
                role: String::new(),
                scale_name: None,
                quant: None,
                swap_halves: false,
            };
            let manifest = TensorManifest {
                entries: [
                    ("t0".to_owned(), entry(0)),
                    ("t1".to_owned(), entry((64 * kib) as u64)),
                ]
                .into_iter()
                .collect(),
                resident_bytes: 0,
            };
            let measured = calibrations.get(&third, &manifest, Some(&runtime))?;
            ensure!(
                !measured.from_record
                    && measured.rate.is_finite()
                    && measured.rate > 0.0
                    && READER_COUNTS.contains(&measured.workers),
                "the third directory's calibration is {measured:?}"
            );
            let key = directory_key(&third)?;
            let record = runtime.join(format!(
                "disk-read-workers-v{DISK_READ_SCHEMA}-{}-{}.json",
                key.0, key.1
            ));
            ensure!(record.is_file(), "the measured calibration was not written");
            ensure!(
                std::fs::read_dir(&runtime)?.count() == 3,
                "three directories left another number of records"
            );
            // Without its shards and its record the third directory is served from the held calibrations.
            std::fs::remove_file(third.join("shard.bin"))?;
            std::fs::remove_file(&record)?;
            let again = calibrations.get(&third, &manifest, Some(&runtime))?;
            ensure!(
                again == measured,
                "the third directory's calibration changed to {again:?}"
            );
            let fresh = ReaderCalibrations::new()
                .get(&third, &manifest, Some(&runtime))
                .unwrap_err()
                .to_string();
            ensure!(
                fresh.contains("shard.bin"),
                "a new process calibrated the third directory without its shards or record: {fresh}"
            );
            Ok(())
        })();
        std::fs::remove_dir_all(&root)?;
        result
    }

    #[test]
    fn stage_probe_windows_are_aligned_and_every_prefix_is_spread() {
        use super::{STAGE_READ_WINDOW, stage_windows, van_der_corput};
        let fraction = |index: u64| {
            let (numerator, shift) = van_der_corput(index);
            numerator as f64 / 2f64.powi(shift as i32)
        };
        let got: Vec<f64> = (0..10).map(fraction).collect();
        let want = [
            0.0, 0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875, 0.0625, 0.5625,
        ];
        assert!(
            got.iter().zip(want).all(|(g, w)| (g - w).abs() < 1e-15),
            "{got:?}"
        );
        // The probe reads at most 256 windows a shard; beyond 53 bits the fraction rounds.
        assert!((1..256u64).all(|index| fraction(index) < 1.0));
        let (len, count, window, align) = (5_331_906_296u64, 12, STAGE_READ_WINDOW, 4096);
        let windows = stage_windows(len, count, window, align);
        assert_eq!(windows.len(), count);
        for &(at, width) in &windows {
            assert!(at.is_multiple_of(align) && width == window && at + width <= len);
        }
        assert_eq!(windows[0].0, 0);
        let span = len - window;
        assert!((windows[1].0 as f64 - span as f64 / 2.0).abs() < align as f64);
        // The greatest gap between neighbouring windows of a prefix is at most twice the gap
        // of an even spread of that prefix.
        for prefix in 2..=count {
            let mut at: Vec<u64> = windows[..prefix].iter().map(|w| w.0).collect();
            at.push(len);
            at.sort_unstable();
            let gap = at.windows(2).map(|pair| pair[1] - pair[0]).max().unwrap();
            assert!(
                gap as f64 <= 2.0 * len as f64 / prefix as f64,
                "prefix {prefix}: gap {gap}"
            );
        }
        // A shard no longer than a window is read once, whole; none gives no window.
        assert_eq!(stage_windows(4097, count, window, align), vec![(0, 4097)]);
        assert_eq!(
            stage_windows(window, count, window, align),
            vec![(0, window)]
        );
        assert!(stage_windows(0, count, window, align).is_empty());
        assert!(stage_windows(len, 0, window, align).is_empty());
    }

    #[test]
    fn stage_windows_beside_the_points_stay_in_their_shard() {
        use super::{STAGE_READ_WINDOW, stage_neighbours, stage_windows};
        let (window, align) = (STAGE_READ_WINDOW, 4096);
        let len = 5_331_906_296;
        // Every point of the spread holds the window after it.
        let points = stage_windows(len, 12, window, align);
        assert_eq!(
            stage_neighbours(&points, len, window),
            points
                .iter()
                .map(|&(at, width)| (at + window, width))
                .collect::<Vec<_>>()
        );
        // A point near the end takes the window before it.
        let last = len - window;
        assert_eq!(
            stage_neighbours(
                &[
                    (last, window),
                    (last - window, window),
                    (window / 2, window)
                ],
                len,
                window,
            ),
            vec![
                (last - window, window),
                (last, window),
                (window / 2 + window, window)
            ]
        );
        // Points that hold no window after or before them are their own neighbours.
        let points = stage_windows(9 << 20, 2, window, align);
        assert_eq!(stage_neighbours(&points, 9 << 20, window), points);
        assert_eq!(
            stage_neighbours(&[(0, 4097)], 4097, window),
            vec![(0, 4097)]
        );
    }

    #[test]
    fn a_slow_class_needs_two_windows_below_half_the_fastest_and_a_tenth_of_the_bytes() {
        use super::{bounded, kept, slow_windows};
        let mib = |bytes: u64, rates: &[f64]| -> Vec<(u64, f64)> {
            rates.iter().map(|&rate| (bytes, rate)).collect()
        };
        let near = |got: Option<(f64, f64)>, share: f64, bound: f64| {
            got.is_some_and(|(s, b)| (s - share).abs() < 1e-12 && (b - bound).abs() < 1e-12)
        };
        // No window reads below half the fastest.
        assert_eq!(slow_windows(&mib(8 << 20, &[5.9, 3.0, 4.1, 5.4])), None);
        // Half the fastest is not below half.
        assert_eq!(slow_windows(&mib(8 << 20, &[2.0, 1.0, 1.0, 1.0])), None);
        // One slow window is no class.
        assert_eq!(slow_windows(&mib(8 << 20, &[5.9, 0.65, 5.4, 5.1])), None);
        // Two of twenty-five windows hold less than a tenth of the bytes.
        assert_eq!(
            slow_windows(&mib(
                8 << 20,
                &[
                    5.9, 0.65, 0.62, 5.4, 5.1, 5.3, 5.0, 5.2, 5.5, 5.6, 5.7, 5.8, 5.9, 5.2, 5.3,
                    5.4, 5.5, 5.6, 5.7, 5.8, 5.9, 5.0, 5.1, 5.2, 5.3
                ]
            )),
            None
        );
        // Two of eight: a quarter of the bytes, the mean of two rates.
        assert!(near(
            slow_windows(&mib(8 << 20, &[5.9, 0.65, 5.4, 0.62, 5.1, 5.3, 5.0, 5.2])),
            0.25,
            0.635
        ));
        // Four of six: the mean of the two middle rates.
        assert!(near(
            slow_windows(&mib(8 << 20, &[6.0, 0.8, 0.6, 0.9, 0.7, 6.0])),
            4.0 / 6.0,
            0.75
        ));
        // Five of nine: the middle rate.
        assert!(near(
            slow_windows(&mib(
                8 << 20,
                &[6.0, 0.8, 0.6, 0.9, 0.7, 0.65, 6.0, 6.0, 6.0]
            )),
            5.0 / 9.0,
            0.7
        ));
        // The share counts bytes: two slow windows of four MiB among five of eight.
        let windows = [
            (8 << 20, 6.0),
            (4 << 20, 0.5),
            (8 << 20, 6.0),
            (4 << 20, 0.5),
            (8 << 20, 6.0),
            (8 << 20, 6.0),
            (8 << 20, 6.0),
        ];
        assert!(near(slow_windows(&windows), 8.0 / 48.0, 0.5));
        assert_eq!(slow_windows(&[]), None);
        // Behind a record of other shards: the rate it held lowers a found class's bound and
        // never raises it; no class stays none.
        assert!(near(bounded(Some((0.3, 0.8)), Some(0.5)), 0.3, 0.5));
        assert!(near(bounded(Some((0.3, 0.8)), Some(2.0)), 0.3, 0.8));
        assert!(near(bounded(Some((0.3, 0.8)), None), 0.3, 0.8));
        assert_eq!(bounded(None, Some(0.5)), None);
        // Behind a record of the same shards: a found class takes the lesser of its median and
        // the recorded bound; a recorded class survives a probe that finds none; without a
        // recorded class the found one stands.
        assert!(near(kept(Some((0.4, 0.8)), Some((0.3, 0.5))), 0.4, 0.5));
        assert!(near(kept(Some((0.4, 0.3)), Some((0.3, 0.5))), 0.4, 0.3));
        assert!(near(kept(None, Some((0.3, 0.5))), 0.3, 0.5));
        assert!(near(kept(Some((0.4, 0.8)), None), 0.4, 0.8));
        assert_eq!(kept(None, None), None);
    }

    #[test]
    fn stage_read_measures_at_every_setup_and_keeps_a_recorded_class() -> Result<()> {
        use super::{
            STAGE_READ_SCHEMA, StageRead, plant_stage_bound, stage_files, stage_probe, stage_read,
        };
        let root = std::env::temp_dir().join(format!("ff-stage-read-{}", std::process::id()));
        std::fs::create_dir_all(root.join("model"))?;
        std::fs::create_dir_all(root.join("runtime"))?;
        let result = (|| -> Result<()> {
            let dir = root.join("model");
            let runtime = root.join("runtime");
            // Two shards a window longer than the probe's window give four windows each; a
            // short shard gives one of its whole length.
            let write = |sizes: [(&str, usize); 3]| -> Result<TensorManifest> {
                let mut entries = BTreeMap::new();
                for ((shard, bytes), layer) in sizes.into_iter().zip(0..) {
                    std::fs::write(dir.join(shard), vec![layer as u8 + 1; bytes])?;
                    // A direct read of a range held dirty waits for its write.
                    std::fs::OpenOptions::new()
                        .write(true)
                        .open(dir.join(shard))?
                        .sync_all()?;
                    entries.insert(
                        shard.to_owned(),
                        TensorEntry {
                            dtype: Dtype::BF16,
                            shape: vec![bytes / 2],
                            shard: shard.to_owned(),
                            bytes,
                            load: true,
                            data_start: 0,
                            data_offsets: [0, bytes as u64],
                            scope: crate::checkpoint::TensorScope::Text,
                            layer: Some(layer),
                            role: shard.to_owned(),
                            scale_name: None,
                            quant: None,
                            swap_halves: false,
                        },
                    );
                }
                Ok(TensorManifest {
                    entries,
                    resident_bytes: 0,
                })
            };
            let manifest = write([("a.bin", 9 << 20), ("b.bin", 9 << 20), ("s.bin", 4097)])?;
            let files = stage_files(&dir, &manifest)?;
            assert_eq!(
                files
                    .iter()
                    .map(|(name, len, _)| (name.as_str(), *len))
                    .collect::<Vec<_>>(),
                [("a.bin", 9 << 20), ("b.bin", 9 << 20), ("s.bin", 4097)]
            );
            // A pass the test expects complete runs without a limit: no elapsed time exceeds
            // Duration::MAX, so what the pass reads does not depend on the drive's rate.
            let whole = std::time::Duration::MAX;
            // Each pass reads rounds of one window a shard: three, then two, two and two. The
            // short shard's window is read and is no member of a class.
            let probe = stage_probe(&dir, &files, (2, 4), (false, whole))?;
            ensure!(
                probe.windows == 18
                    && probe.read == 18
                    && !probe.partial()
                    && probe.alone.len() == 8
                    && probe.alone.iter().all(|&(bytes, rate)| {
                        bytes == super::STAGE_READ_WINDOW && rate.is_finite() && rate > 0.0
                    })
                    && probe.aggregate.is_finite()
                    && probe.aggregate > 0.0,
                "{probe:?}"
            );
            // A limit of zero plants a reader slower than any limit: every read ends after it.
            // Each pass still reads its first round, one window of every shard, and that round
            // is the measurement: one reader reads exactly the six windows, more readers leave
            // one window in flight each at most.
            for workers in [1, 2, 3] {
                let slow = stage_probe(
                    &dir,
                    &files,
                    (workers, 4),
                    (false, std::time::Duration::ZERO),
                )?;
                ensure!(
                    slow.partial()
                        && slow.windows == 18
                        && slow.read >= 6
                        && slow.read < 6 + workers
                        && slow.alone.len() == 2
                        && slow.alone.iter().all(|&(bytes, rate)| {
                            bytes == super::STAGE_READ_WINDOW && rate.is_finite() && rate > 0.0
                        })
                        && slow.aggregate.is_finite()
                        && slow.aggregate > 0.0,
                    "workers {workers}: {slow:?}"
                );
            }
            // A probe out of time in both passes keeps what it read: 1,024 windows of every long
            // shard in each pass, three readers and 20 ms leave 4,098 planned, the first round of
            // each pass read and more.
            let partial = stage_probe(
                &dir,
                &files,
                (3, 1024),
                (false, std::time::Duration::from_millis(20)),
            )?;
            ensure!(
                partial.partial()
                    && partial.windows == 4098
                    && partial.read >= 6
                    && !partial.alone.is_empty(),
                "{partial:?}"
            );
            // A pass read together reads its first round, one window of every shard, whole
            // whatever the limit, at every reader count.
            let readers = [
                SpanReader::open(&dir.join("a.bin"), true)?,
                SpanReader::open(&dir.join("b.bin"), true)?,
                SpanReader::open(&dir.join("s.bin"), true)?,
            ];
            let first_round = [(0, 0, 8 << 20), (1, 0, 8 << 20), (2, 0, 4097)];
            let alignment = readers
                .iter()
                .map(|reader| reader.alignment as usize)
                .max()
                .unwrap_or(4096);
            for count in [1, 2, 4, 8] {
                let (read, rate) = read_together(
                    &readers,
                    &first_round,
                    (count, 3, alignment),
                    std::time::Duration::ZERO,
                )?;
                ensure!(
                    read == 3 && rate.is_finite() && rate > 0.0,
                    "count {count}: {read} windows at {rate}"
                );
            }
            // Every reader count: before the second pass its first round is read at each of the
            // four counts. Four readers and 20 ms plan 12 windows more, 4,110, and read the four
            // rounds beside the first round of each pass.
            let counted = stage_probe(
                &dir,
                &files,
                (4, 1024),
                (true, std::time::Duration::from_millis(20)),
            )?;
            let rounds = counted
                .rounds
                .filter(|rounds| {
                    rounds
                        .iter()
                        .all(|&(_, rate)| rate.is_finite() && rate > 0.0)
                })
                .map(|rounds| rounds.map(|(count, _)| count));
            ensure!(
                rounds == Some([1, 2, 4, 8])
                    && counted.windows == 4110
                    && counted.read >= 18
                    && counted.read <= 4110,
                "{counted:?}"
            );
            ensure!(
                stage_probe(
                    &dir,
                    &files,
                    (3, 4),
                    (true, std::time::Duration::from_secs(60))
                )
                .is_err(),
                "a worker count outside the reader counts probed every count"
            );
            // A count's rate is the aggregate scaled by its first-round rate over the calibrated
            // count's.
            assert_eq!(
                anchored_rates(6.0, [(1, 2.0), (2, 4.0), (4, 5.0), (8, 3.0)], 2),
                [3.0, 6.0, 7.5, 4.5]
            );
            // Measured and kept first. One leaf drive behind the directory: a pass still reads
            // the least 48 windows, 16 of every long shard. The record carries the rate at every
            // reader count, its own at the calibrated count; the file keeps none of them.
            let first = stage_read(&dir, &manifest, &runtime, (2, 1), whole, true)?;
            ensure!(
                first.windows == 66 + 4 * 3
                    && first.read == 66 + 4 * 3
                    && first.aggregate > 0.0
                    && first.rounds.is_some_and(|rounds| {
                        rounds[1] == first.rate()
                            && rounds.iter().all(|&rate| rate.is_finite() && rate > 0.0)
                    }),
                "{first:?}"
            );
            let record = runtime.join(format!(
                "disk-read-stage-v{STAGE_READ_SCHEMA}-{}-{}.json",
                first.st_dev, first.st_ino
            ));
            let kept_record =
                || -> Result<StageRead> { Ok(serde_json::from_slice(&std::fs::read(&record)?)?) };
            ensure!(
                kept_record()?.rounds.is_none(),
                "the record file keeps the rates of the reader counts"
            );
            // Shards no longer than a window are read whole, so no probe of them finds a class.
            let short = write([("a.bin", 5 << 20), ("b.bin", 4 << 20), ("s.bin", 4097)])?;
            // A recorded class survives a later probe of the same shards that finds none, in the
            // session and in the record, and that probe is a new measurement.
            plant_stage_bound(&runtime, &dir, &short, (0.25, 0.5))?;
            let again = stage_read(&dir, &short, &runtime, (2, 4), whole, true)?;
            ensure!(
                again.windows == 18
                    && again.read == 18
                    && again.aggregate > 0.5
                    && again.slow == Some((0.25, 0.5))
                    && again.rate() == 0.5
                    && kept_record()?.rate() == 0.5
                    // Under a kept class every count's rate is the bound scaled by its round rate.
                    && again.rounds.is_some_and(|rounds| {
                        rounds[1] == 0.5 && rounds.iter().all(|&rate| rate > 0.0)
                    }),
                "{again:?}"
            );
            // Without a recorded class the stage is priced at what the probe measured.
            let mut bare: StageRead = kept_record()?;
            bare.slow = None;
            std::fs::write(&record, serde_json::to_vec(&bare)?)?;
            let again = stage_read(&dir, &short, &runtime, (2, 4), whole, false)?;
            ensure!(
                again.windows == 6
                    && again.read == 6
                    && again.slow.is_none()
                    && again.rate() == again.aggregate,
                "{again:?}"
            );
            // A changed shard is measured again and keeps no class of the old shards.
            plant_stage_bound(&runtime, &dir, &short, (0.25, 0.5))?;
            let mut more = std::fs::read(dir.join("s.bin"))?;
            more.push(0);
            std::fs::write(dir.join("s.bin"), &more)?;
            let remeasured = stage_read(&dir, &short, &runtime, (2, 8), whole, false)?;
            ensure!(
                remeasured.windows == 6
                    && remeasured.read == 6
                    && remeasured.aggregate > 0.5
                    && remeasured.slow.is_none()
                    && kept_record()?.files == remeasured.files,
                "{remeasured:?}"
            );
            Ok(())
        })();
        std::fs::remove_dir_all(&root)?;
        result
    }

    #[test]
    fn disk_probe_samples_hold_one_request_per_reader() -> Result<()> {
        let mib = 1usize << 20;
        let kib = 1usize << 10;
        let entry = |name: &str, shard: &str, bytes: usize, load: bool| {
            (
                name.to_owned(),
                TensorEntry {
                    dtype: Dtype::BF16,
                    shape: vec![bytes / 2],
                    shard: shard.to_owned(),
                    bytes,
                    load,
                    data_start: 0,
                    data_offsets: [0, 0],
                    scope: crate::checkpoint::TensorScope::Text,
                    layer: None,
                    role: String::new(),
                    scale_name: None,
                    quant: None,
                    swap_halves: false,
                },
            )
        };
        let manifest = |entries: &[(&str, &str, usize, bool)]| TensorManifest {
            entries: entries
                .iter()
                .map(|&(name, shard, bytes, load)| entry(name, shard, bytes, load))
                .collect(),
            resident_bytes: 0,
        };
        fn names(manifest: &TensorManifest) -> Result<Vec<&str>> {
            Ok(super::disk_read_samples(manifest)?
                .iter()
                .map(|(name, _)| *name)
                .collect())
        }
        // Two shards of five window tensors: one per shard and round, largest first. Tensors
        // of the other classes, above every class and not loaded stay out.
        let entries = [
            ("a.0", "a", 10 * mib, true),
            ("a.1", "a", 20 * mib, true),
            ("a.2", "a", 30 * mib, true),
            ("a.3", "a", 40 * mib, true),
            ("a.4", "a", 50 * mib, true),
            ("b.0", "b", 12 * mib, true),
            ("b.1", "b", 22 * mib, true),
            ("b.2", "b", 32 * mib, true),
            ("b.3", "b", 42 * mib, true),
            ("b.4", "b", 52 * mib, true),
            ("huge", "a", 200 * mib, true),
            ("large", "a", 70 * mib, true),
            ("tiny", "a", mib, true),
            ("skip", "a", 30 * mib, false),
        ];
        assert_eq!(
            names(&manifest(&entries))?,
            ["a.4", "b.4", "a.3", "b.3", "a.2", "b.2", "a.1", "b.1"]
        );
        // Three sample tensors repeat to one request per reader.
        assert_eq!(
            names(&manifest(&[
                ("t0", "a", 10 * mib, true),
                ("t1", "a", 20 * mib, true),
                ("t2", "a", 30 * mib, true),
            ]))?,
            ["t2", "t1", "t0", "t2", "t1", "t0", "t2", "t1"]
        );
        // Without a window tensor the larger class comes first, then the small one.
        assert_eq!(
            names(&manifest(&[
                ("l.0", "a", 70 * mib, true),
                ("l.1", "a", 80 * mib, true),
                ("s.0", "a", 512 * kib, true),
                ("s.1", "a", 700 * kib, true),
                ("s.2", "a", 900 * kib, true),
                ("s.3", "a", mib, true),
            ]))?,
            ["l.1", "l.0", "s.3", "s.2", "s.1", "s.0", "l.1", "l.0"]
        );
        assert!(
            super::disk_read_samples(&manifest(&[("huge", "a", 200 * mib, true)])).is_err(),
            "a manifest without a sample tensor yielded samples"
        );
        Ok(())
    }

    #[test]
    fn the_calibration_probe_reads_every_sample_bytes() -> Result<()> {
        let root =
            std::env::temp_dir().join(format!("ff-disk-read-samples-{}", std::process::id()));
        std::fs::create_dir_all(&root)?;
        let result = (|| -> Result<()> {
            // Three shards; a tensor starts three bytes off every alignment, and the last tensor
            // of a shard ends at the end of its file.
            let kib = 1usize << 10;
            let lengths: [&[usize]; 3] = [
                &[300 * kib + 137, 64 * kib + 5],
                &[17 * kib + 3, 5 * kib],
                &[64 * kib + 7],
            ];
            let mut entries = Vec::new();
            let mut wanted = Vec::new();
            for (shard, lengths) in lengths.into_iter().enumerate() {
                let mut file = Vec::new();
                for (tensor, &len) in lengths.iter().enumerate() {
                    let bytes: Vec<u8> = (0..len)
                        .map(|index| (index % 251) as u8 ^ (shard as u8 * 37 + tensor as u8))
                        .collect();
                    entries.push(TensorEntry {
                        dtype: Dtype::BF16,
                        shape: vec![len / 2],
                        shard: format!("shard{shard}.bin"),
                        bytes: len,
                        load: true,
                        data_start: (file.len() + 3) as u64,
                        data_offsets: [0, len as u64],
                        scope: crate::checkpoint::TensorScope::Text,
                        layer: None,
                        role: String::new(),
                        scale_name: None,
                        quant: None,
                        swap_halves: false,
                    });
                    file.extend([0xab; 3]);
                    file.extend_from_slice(&bytes);
                    wanted.push(bytes);
                }
                std::fs::write(root.join(format!("shard{shard}.bin")), &file)?;
            }
            let names: Vec<String> = (0..entries.len())
                .map(|index| format!("t{index}"))
                .collect();
            let samples: Vec<(&str, &TensorEntry)> =
                names.iter().map(String::as_str).zip(&entries).collect();
            let mut readers = BTreeMap::new();
            for shard in ["shard0.bin", "shard1.bin", "shard2.bin"] {
                readers.insert(shard.to_owned(), SpanReader::open(&root.join(shard), true)?);
            }
            for workers in READER_COUNTS {
                let mut buffers: Vec<Vec<u8>> =
                    entries.iter().map(|entry| vec![0u8; entry.bytes]).collect();
                read_samples(&readers, &samples, &mut buffers, workers)?;
                ensure!(
                    buffers == wanted,
                    "{workers} readers: a sample's bytes differ"
                );
            }
            Ok(())
        })();
        std::fs::remove_dir_all(&root)?;
        result
    }
}
