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

fn cgroup_charged_bytes(
    directory: &Path,
    current_name: &str,
    v1: bool,
    driver_cap: Option<u64>,
) -> Result<(u64, u64)> {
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
    let charged = used.saturating_sub(reclaimable);
    let credit = if let Some(cap) = driver_cap {
        let mut residual = counter("kernel")?;
        for key in [
            "slab",
            "pagetables",
            "sec_pagetables",
            "kernel_stack",
            "percpu",
            "vmalloc",
            "sock",
        ] {
            residual = residual.saturating_sub(counter(key)?);
        }
        // GB10 reused 45,030,047,744 of 48,211,685,376 non-slab reclaimable bytes.
        (u128::from(residual.min(charged).min(cap)) * 93 / 100) as u64
    } else {
        0
    };
    Ok((charged, credit))
}

/// Headroom a resident session must keep on the pool its budget reads: on a GB10 the
/// available bytes `Device::pool_memory` uses (the reading plus the credited driver pages),
/// elsewhere `host_memory`.
#[cfg(test)]
pub(crate) fn resident_headroom(root: &Path, gb10: bool) -> Result<u64> {
    if gb10 {
        let (available, credit) = memory_available(root, true)?;
        available
            .checked_add(credit)
            .context("pool headroom overflow")
    } else {
        host_memory(root)
    }
}

/// Effective available host RAM under `root`: `MemAvailable` bounded by cgroup v1/v2 limits and RLIMIT_RSS.
pub fn host_memory(root: &Path) -> Result<u64> {
    Ok(memory_available(root, false)?.0)
}

/// Ordinary available memory and additional capacity backed by the GB10 driver pool.
pub(crate) fn memory_available(root: &Path, gb10: bool) -> Result<(u64, u64)> {
    let meminfo = std::fs::read_to_string(root.join("proc/meminfo"))?;
    let kib = |key: &str| -> Result<u64> {
        meminfo
            .lines()
            .find_map(|line| line.split_once(':').filter(|(name, _)| *name == key))
            .and_then(|(_, value)| value.split_whitespace().next())
            .with_context(|| format!("host meminfo missing {key}"))?
            .parse::<u64>()
            .with_context(|| format!("invalid host meminfo {key}"))?
            .checked_mul(1024)
            .with_context(|| format!("host meminfo {key} overflow"))
    };
    let mut available = kib("MemAvailable")?;
    let mut device_available = available;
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
            let (used, _) = cgroup_charged_bytes(&directory, "memory.usage_in_bytes", true, None)?;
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
        device_available = available;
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
        let principal = format!("/user.slice/user-{}.slice", unsafe { libc::geteuid() });
        let principal = Path::new(&principal);
        let driver_cap = if gb10 && Path::new(group).starts_with(principal) {
            let path = root.join("proc/driver/nvidia/params");
            let params = std::fs::read_to_string(&path)
                .with_context(|| format!("read NVIDIA parameters {}", path.display()))?;
            let mask = params
                .lines()
                .find_map(|line| line.strip_prefix("EnableSystemMemoryPools:"))
                .context("NVIDIA parameters missing EnableSystemMemoryPools")?
                .trim()
                .parse::<u32>()
                .context("invalid NVIDIA EnableSystemMemoryPools")?;
            if mask == 0x211 {
                Some(kib("KReclaimable")?.saturating_sub(kib("SReclaimable")?))
            } else {
                None
            }
        } else {
            None
        };
        for (mount, mut directory, hierarchy_root) in chains {
            let mut logical = PathBuf::from(group);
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
                            let cap = driver_cap.filter(|_| logical.starts_with(principal));
                            let (used, credit) =
                                cgroup_charged_bytes(&directory, "memory.current", false, cap)?;
                            for value in [Some(limit.as_str()), high.as_deref()]
                                .into_iter()
                                .flatten()
                                .filter(|v| finite(v))
                            {
                                let limit = value.trim().parse::<u64>()?;
                                available = available.min(limit.saturating_sub(used));
                                device_available =
                                    device_available.min(limit.saturating_sub(used - credit));
                            }
                        }
                    }
                }
                if directory == mount {
                    break;
                }
                logical.pop();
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
        let headroom = resident_limit.parse::<u64>()?.saturating_sub(resident);
        available = available.min(headroom);
        device_available = device_available.min(headroom);
    }
    Ok((available, device_available - available))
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
