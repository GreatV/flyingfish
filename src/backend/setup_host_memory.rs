use anyhow::{Context, Result, bail, ensure};
use std::path::{Path, PathBuf};

fn decode_mount_field(field: &str) -> String {
    field
        .replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
}

fn cgroup_path_parts(path: &str) -> Vec<&str> {
    path.split('/').filter(|part| !part.is_empty()).collect()
}

fn cgroup_v2_chains(
    root: &Path,
    group: &str,
    mounts: &str,
) -> Result<Vec<(PathBuf, PathBuf, bool)>> {
    let group_parts = cgroup_path_parts(group);
    let mut tried = Vec::new();
    let mut chains = Vec::new();
    for line in mounts.lines() {
        let Some((paths, options)) = line.split_once(" - ") else {
            continue;
        };
        let mut options = options.split_whitespace();
        if options.next() != Some("cgroup2") {
            continue;
        }
        let mut paths = paths.split_whitespace().skip(3);
        let (Some(base_field), Some(point_field)) = (paths.next(), paths.next()) else {
            continue;
        };
        let base = decode_mount_field(base_field);
        let point = decode_mount_field(point_field);
        let base_parts = cgroup_path_parts(&base);
        tried.push(format!("{point} (root {base})"));
        let Some(rest) = group_parts.strip_prefix(base_parts.as_slice()) else {
            continue;
        };
        // Remainder `..` is outside this mount.
        if rest.contains(&"..") {
            continue;
        }
        let mount = root.join(point.trim_start_matches('/'));
        let mut directory = mount.clone();
        for part in rest {
            directory.push(part);
        }
        // Empty mount root is the hierarchy root.
        chains.push((mount, directory, base_parts.is_empty()));
    }
    if chains.is_empty() {
        let tried = tried.join(", ");
        bail!("expert cgroup v2 mount missing for {group}; tried {tried}");
    }
    Ok(chains)
}

fn cgroup_charged_bytes(directory: &Path, current_name: &str, v1: bool) -> Result<u64> {
    let current = directory.join(current_name);
    let used = std::fs::read_to_string(&current)
        .with_context(|| format!("read expert cgroup usage {}", current.display()))?
        .trim()
        .parse::<u64>()?;
    let statistics = directory.join("memory.stat");
    let statistics = std::fs::read_to_string(&statistics)
        .with_context(|| format!("read expert cgroup statistics {}", statistics.display()))?;
    let counter = |name: &str| -> Result<u64> {
        statistics
            .lines()
            .find_map(|line| {
                let mut fields = line.split_whitespace();
                (fields.next()? == name).then(|| fields.next()).flatten()
            })
            .with_context(|| {
                format!(
                    "expert cgroup statistics missing {name} in {}",
                    directory.display()
                )
            })?
            .parse::<u64>()
            .with_context(|| format!("invalid expert cgroup counter {name}"))
    };
    let reclaimable = if v1 {
        counter("total_active_file")?
            .checked_add(counter("total_inactive_file")?)
            .context("expert cgroup file LRU bytes overflow")?
    } else {
        counter("file")?.saturating_sub(counter("shmem")?)
    };
    Ok(used.saturating_sub(reclaimable))
}

/// Effective available host RAM under `root`: `MemAvailable` bounded by cgroup v1/v2 limits and RLIMIT_RSS.
pub fn host_memory(root: &Path) -> Result<u64> {
    let meminfo = std::fs::read_to_string(root.join("proc/meminfo"))?;
    let mut available = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))
        .and_then(|line| line.split_whitespace().next())
        .context("expert host profile has no MemAvailable")?
        .parse::<u64>()?
        .checked_mul(1024)
        .context("expert available host bytes overflow")?;
    let groups = std::fs::read_to_string(root.join("proc/self/cgroup"))?;
    let memory = groups.lines().find_map(|line| {
        let (_, rest) = line.split_once(':')?;
        let (controllers, group) = rest.split_once(':')?;
        controllers
            .split(',')
            .any(|controller| controller == "memory")
            .then_some(group)
    });
    if let Some(group) = memory {
        let mounts = std::fs::read_to_string(root.join("proc/self/mountinfo"))?;
        let (_, point, relative) = mounts
            .lines()
            .filter_map(|line| {
                let (paths, options) = line.split_once(" - ")?;
                let mut options = options.split_whitespace();
                if options.next()? != "cgroup" {
                    return None;
                }
                options.next()?;
                if !options.next()?.split(',').any(|name| name == "memory") {
                    return None;
                }
                let mut paths = paths.split_whitespace().skip(3);
                let base = decode_mount_field(paths.next()?);
                let point = decode_mount_field(paths.next()?);
                let relative = Path::new(group).strip_prefix(&base).ok()?.to_path_buf();
                Some((Path::new(&base).components().count(), point, relative))
            })
            .min_by_key(|(depth, _, _)| *depth)
            .with_context(|| format!("expert v1 memory controller mount missing for {group}"))?;
        let mount = root.join(point.trim_start_matches('/'));
        let mut directory = mount.join(relative);
        loop {
            let maximum = directory.join("memory.limit_in_bytes");
            if directory == mount && !maximum.try_exists()? {
                break;
            }
            let limit = std::fs::read_to_string(&maximum)
                .with_context(|| format!("read expert cgroup limit {}", maximum.display()))?;
            let used = cgroup_charged_bytes(&directory, "memory.usage_in_bytes", true)?;
            available = available.min(limit.trim().parse::<u64>()?.saturating_sub(used));
            if directory == mount {
                break;
            }
            ensure!(
                directory.pop(),
                "expert cgroup has no parent under {}",
                mount.display()
            );
        }
    } else {
        let group = groups
            .lines()
            .find_map(|line| line.strip_prefix("0::"))
            .context("expert memory controller missing from v1 and v2 cgroup memberships")?;
        let mounts = std::fs::read_to_string(root.join("proc/self/mountinfo"))?;
        let chains = cgroup_v2_chains(root, group, &mounts)?;
        let root_membership = cgroup_path_parts(group).is_empty();
        let mut tried = Vec::new();
        let mut saw_v2_controller = false;
        let mut root_unlimited = false;
        for (mount, mut directory, hierarchy_root) in chains {
            loop {
                let maximum = directory.join("memory.max");
                match std::fs::read_to_string(&maximum) {
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                        if root_membership && hierarchy_root && directory == mount {
                            root_unlimited = true;
                        } else {
                            tried.push(maximum.display().to_string());
                        }
                    }
                    Err(error) => {
                        Err(error).with_context(|| {
                            format!("read expert cgroup limit {}", maximum.display())
                        })?;
                    }
                    Ok(limit) => {
                        saw_v2_controller = true;
                        let high_path = directory.join("memory.high");
                        let high = match std::fs::read_to_string(&high_path) {
                            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
                            other => Some(other.with_context(|| {
                                format!("read expert cgroup limit {}", high_path.display())
                            })?),
                        };
                        let finite = |text: &str| text.trim() != "max";
                        if finite(&limit) || high.as_ref().is_some_and(|text| finite(text)) {
                            let used = cgroup_charged_bytes(&directory, "memory.current", false)?;
                            if finite(&limit) {
                                available = available
                                    .min(limit.trim().parse::<u64>()?.saturating_sub(used));
                            }
                            if let Some(text) = high.as_deref().filter(|text| finite(text)) {
                                available =
                                    available.min(text.trim().parse::<u64>()?.saturating_sub(used));
                            }
                        }
                    }
                }
                if directory == mount {
                    break;
                }
                ensure!(
                    directory.pop(),
                    "expert cgroup has no parent under {}",
                    mount.display()
                );
            }
        }
        let tried = tried.join(", ");
        ensure!(
            saw_v2_controller || root_unlimited,
            "expert cgroup v2 memory controller missing; tried {tried}"
        );
    }
    let limits = std::fs::read_to_string(root.join("proc/self/limits"))?;
    let resident_limit = limits
        .lines()
        .find_map(|line| line.strip_prefix("Max resident set"))
        .and_then(|line| line.split_whitespace().next())
        .context("expert process has no resident-set limit")?;
    if resident_limit != "unlimited" {
        let status = std::fs::read_to_string(root.join("proc/self/status"))?;
        let resident = status
            .lines()
            .find_map(|line| line.strip_prefix("VmRSS:"))
            .and_then(|line| line.split_whitespace().next())
            .context("expert process has no VmRSS")?
            .parse::<u64>()?
            .checked_mul(1024)
            .context("expert resident bytes overflow")?;
        available = available.min(resident_limit.parse::<u64>()?.saturating_sub(resident));
    }
    Ok(available)
}

/// `MemTotal` of the host under `root`, in bytes.
pub fn host_total(root: &Path) -> Result<u64> {
    let meminfo = std::fs::read_to_string(root.join("proc/meminfo"))?;
    meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemTotal:"))
        .and_then(|line| line.split_whitespace().next())
        .context("host profile has no MemTotal")?
        .parse::<u64>()?
        .checked_mul(1024)
        .context("host total bytes overflow")
}
