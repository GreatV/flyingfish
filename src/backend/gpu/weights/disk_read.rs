//! The leaf drives behind a directory, the reader count a directory's shards take and the rate a
//! stage's shards read at, shared by every model that streams weights from disk.

use crate::experts::disk::{AlignedBytes, SpanReader};
use crate::format::checkpoint::TensorEntry;
use crate::format::checkpoint::TensorManifest;
use crate::generate::prefill::READER_COUNTS;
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

struct MountInfoEntry<'a> {
    mount_root: &'a [u8],
    mount_point: &'a [u8],
    fstype: &'a [u8],
    source: &'a [u8],
    super_opts: &'a [u8],
}

fn split_ascii_ws(slice: &[u8]) -> impl Iterator<Item = &[u8]> {
    slice
        .split(|b| b.is_ascii_whitespace())
        .filter(|field| !field.is_empty())
}

fn parse_mountinfo_line(line: &[u8]) -> Result<MountInfoEntry<'_>> {
    let sep = line
        .windows(3)
        .position(|window| window == b" - ")
        .with_context(|| {
            format!(
                "mountinfo line missing separator: {}",
                String::from_utf8_lossy(line)
            )
        })?;
    let (head, tail) = (&line[..sep], &line[sep + 3..]);
    let mut head_fields = split_ascii_ws(head);
    let _mount_id = head_fields.next().context("mountinfo missing mount id")?;
    let _parent_id = head_fields.next().context("mountinfo missing parent id")?;
    let _dev = head_fields.next().context("mountinfo missing device")?;
    let mount_root = head_fields.next().context("mountinfo missing root")?;
    let mount_point = head_fields
        .next()
        .context("mountinfo missing mount point")?;
    let mut tail_fields = split_ascii_ws(tail);
    let fstype = tail_fields.next().context("mountinfo missing fstype")?;
    let source = tail_fields.next().unwrap_or(b"");
    let super_opts = tail_fields.next().unwrap_or(b"");
    Ok(MountInfoEntry {
        mount_root,
        mount_point,
        fstype,
        source,
        super_opts,
    })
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
        let mountinfo = std::fs::read(&mountinfo_path)
            .with_context(|| format!("read {}", mountinfo_path.display()))?;
        let target = format!("0:{min}");
        let line = mountinfo
            .split(|&b| b == b'\n')
            .map(|line| line.strip_suffix(b"\r").unwrap_or(line))
            .find(|line| split_ascii_ws(line).nth(2) == Some(target.as_bytes()))
            .with_context(|| {
                format!(
                    "mountinfo {} lacks device {target} for {}",
                    mountinfo_path.display(),
                    dir.display()
                )
            })?;
        let MountInfoEntry {
            fstype,
            source,
            super_opts,
            ..
        } = parse_mountinfo_line(line)?;
        let fstype = std::str::from_utf8(fstype).context("non-utf8 mountinfo fstype")?;
        let source = std::str::from_utf8(source).context("non-utf8 mountinfo source")?;
        let super_opts =
            std::str::from_utf8(super_opts).context("non-utf8 mountinfo super_opts")?;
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

pub(in crate::backend::gpu) fn block_drive_count(dir: &Path) -> Result<(usize, String)> {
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

const DISK_READ_SCHEMA: u32 = 5;
const DISK_READ_ROUNDS: usize = 5;

/// Measured aggregate direct-read rate per candidate worker count over interleaved rounds,
/// persisted for one shard directory of one mount identity.
#[derive(serde::Serialize, serde::Deserialize)]
struct DiskReadWorkers {
    schema: u32,
    canonical_dir: String,
    mount_identity: String,
    probe_bytes: usize,
    rounds: Vec<[f64; 4]>,
    rates: [f64; 4],
    workers: usize,
}

fn median_rate(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        0.5 * (values[mid - 1] + values[mid])
    } else {
        values[mid]
    }
}

/// Smallest candidate whose median rate across rounds reaches 90% of the best median rate.
fn pick_disk_workers(rounds: &[[f64; 4]]) -> Result<(usize, [f64; 4])> {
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
struct DirectoryKey {
    canonical_dir: String,
    mount_identity: String,
    slug: String,
}

/// The calibrations a process holds, one a directory.
struct ReaderCalibrations {
    directories: BTreeMap<DirectoryKey, ReaderCalibration>,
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

fn mount_identity_for_dev_with(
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

fn directory_key_with(dir: &Path, mountinfo_path: &Path) -> Result<DirectoryKey> {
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
fn directory_key(dir: &Path) -> Result<DirectoryKey> {
    directory_key_with(dir, Path::new("/proc/self/mountinfo"))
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
        let calibration = disk_reader_calibration(dir, manifest, runtime, &key)?;
        self.directories.insert(key, calibration);
        Ok(calibration)
    }
}

static CALIBRATIONS: std::sync::Mutex<ReaderCalibrations> =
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
    if let Some(path) = path.as_ref()
        && let Ok(bytes) = std::fs::read(path)
    {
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
    canonical_dir: String,
    mount_identity: String,
    /// The shards the stage loads: name, size and modification time.
    files: ShardSet,
    /// Reader count the stage probe ran at.
    workers: usize,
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

const STAGE_READ_SCHEMA: u32 = 6;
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

#[cfg(test)]
mod tests;
