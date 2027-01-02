//! The leaf drives behind a directory, the reader count per probe geometry and the rate a
//! stage's shards read at, shared by every model that streams weights from disk.

mod calibrate;
mod stage;

#[cfg(test)]
use self::calibrate::{
    DISK_READ_ROUNDS, DISK_READ_SCHEMA, DiskReadWorkers, Probe, ReaderCalibrations, directory_key,
    directory_key_with, mount_id, mount_identity_with, pick_disk_workers, probe_rounds,
    read_samples, ring_buffer, round_order,
};
pub(in crate::backend::gpu) use self::calibrate::{ReadKind, ReaderCalibration};
pub(crate) use self::stage::{STAGE_READ_LIMIT, stage_read};
#[cfg(test)]
use self::stage::{
    STAGE_READ_SCHEMA, STAGE_READ_WINDOW, StageRead, anchored_rates, bounded, confirm_layer_strata,
    kept, layer_probe_count, layer_samples, read_together, slow_windows, stage_files,
    stage_layer_ranges, stage_neighbours, stage_probe, stage_windows, van_der_corput,
};
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) use self::stage::{forget_reader_calibration, probed_counts};
#[cfg(test)]
pub(crate) use self::stage::{plant_reader_calibration, plant_stage_bound};
#[cfg(test)]
use crate::{
    experts::disk::SpanReader,
    format::checkpoint::{TensorEntry, TensorManifest},
    generate::prefill::READER_COUNTS,
};
use anyhow::{Context, Result, ensure};
#[cfg(test)]
use std::collections::BTreeSet;
use std::{
    collections::BTreeMap,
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

#[cfg(test)]
mod tests;
