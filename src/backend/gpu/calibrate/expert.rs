use super::*;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct ExpertHost {
    pub(super) cpu: String,
    pub(super) isa: String,
    pub(super) affinity: String,
    pub(super) threads: u32,
    pub(super) llc_bytes: u64,
}

pub(super) fn parse_cpu_list(text: &str) -> Result<std::collections::BTreeSet<u32>> {
    let mut cpus = std::collections::BTreeSet::new();
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(cpus);
    }
    for range in trimmed.split(',') {
        let (first, last) = range.split_once('-').unwrap_or((range, range));
        let first: u32 = first.trim().parse().context("invalid CPU affinity start")?;
        let last: u32 = last.trim().parse().context("invalid CPU affinity end")?;
        ensure!(first <= last, "reversed CPU affinity range {range}");
        cpus.extend(first..=last);
    }
    Ok(cpus)
}

/// The hardware lines of every distinct processor block of a cpuinfo text, in order of first appearance.
pub(super) fn cpu_identity(cpuinfo: &str) -> Result<String> {
    let mut blocks = Vec::new();
    for block in cpuinfo.split("\n\n") {
        let fields = block
            .lines()
            .filter(|line| {
                line.split_once(':').is_some_and(|(name, _)| {
                    [
                        "vendor_id",
                        "cpu family",
                        "model",
                        "stepping",
                        "model name",
                        "flags",
                        "CPU implementer",
                        "CPU architecture",
                        "CPU variant",
                        "CPU part",
                        "CPU revision",
                        "Features",
                    ]
                    .contains(&name.trim())
                })
            })
            .collect::<Vec<_>>()
            .join("\n");
        if !fields.is_empty() && !blocks.contains(&fields) {
            blocks.push(fields);
        }
    }
    let cpu = blocks.join("\n");
    ensure!(!cpu.is_empty(), "host CPU identity has no hardware fields");
    Ok(cpu)
}

impl ExpertHost {
    pub(super) fn read() -> Result<Self> {
        let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").context("read host CPU identity")?;
        let cpu = cpu_identity(&cpuinfo)?;
        let status = std::fs::read_to_string("/proc/self/status").context("read CPU affinity")?;
        let affinity = status
            .lines()
            .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))
            .context("missing Cpus_allowed_list")?
            .trim()
            .to_owned();
        let mut cpus = parse_cpu_list(&affinity)?;
        let online = parse_cpu_list(
            &std::fs::read_to_string("/sys/devices/system/cpu/online")
                .context("read online host CPUs")?,
        )?;
        cpus.retain(|cpu| online.contains(cpu));
        ensure!(!cpus.is_empty(), "no online CPUs in affinity {affinity}");
        let mut caches = std::collections::BTreeMap::new();
        let mut max_level = 0u32;
        let mut covered_llc = std::collections::BTreeSet::new();
        for cpu in cpus {
            if covered_llc.contains(&cpu) {
                continue;
            }
            let directory = PathBuf::from(format!("/sys/devices/system/cpu/cpu{cpu}/cache"));
            let mut cpu_max: Option<(u32, String)> = None;
            for entry in std::fs::read_dir(&directory)
                .with_context(|| format!("read cache topology {}", directory.display()))?
            {
                let entry = entry?.path();
                if !entry.is_dir()
                    || !entry
                        .file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| name.starts_with("index"))
                {
                    continue;
                }
                let read = |field| {
                    std::fs::read_to_string(entry.join(field))
                        .with_context(|| format!("read host cache {field} at {}", entry.display()))
                };
                let kind = read("type")?;
                if !matches!(kind.trim(), "Data" | "Unified") {
                    continue;
                }
                let level: u32 = read("level")?
                    .trim()
                    .parse()
                    .with_context(|| format!("parse host cache level at {}", entry.display()))?;
                let shared = read("shared_cpu_list")?;
                let size = read("size")?;
                let size = size.trim();
                let digits = size.chars().take_while(char::is_ascii_digit).count();
                let number: u64 = size[..digits].parse().context("invalid host cache size")?;
                let multiplier = match &size[digits..] {
                    "" => 1,
                    "K" => 1 << 10,
                    "M" => 1 << 20,
                    "G" => 1 << 30,
                    unit => anyhow::bail!("invalid host cache size unit {unit}"),
                };
                let bytes = number
                    .checked_mul(multiplier)
                    .context("host cache size overflow")?;
                if cpu_max.as_ref().is_none_or(|(best, _)| level > *best) {
                    cpu_max = Some((level, shared.clone()));
                }
                caches.insert((level, shared), bytes);
            }
            if let Some((level, shared)) = cpu_max {
                if level > max_level {
                    max_level = level;
                    covered_llc.clear();
                }
                if level == max_level
                    && let Ok(siblings) = parse_cpu_list(&shared)
                {
                    covered_llc.extend(siblings);
                }
            }
        }
        let level = caches
            .keys()
            .map(|(level, _)| *level)
            .max()
            .context("no host data cache")?;
        let llc_bytes = caches
            .iter()
            .filter(|((l, _), _)| *l == level)
            .try_fold(0u64, |sum, (_, &bytes)| sum.checked_add(bytes))
            .context("host LLC extent overflow")?;
        ensure!(llc_bytes > 0, "zero host LLC bytes");
        Ok(Self {
            cpu,
            isa: crate::backend::cpu::expert_ffn::Isa::detect().name().into(),
            affinity,
            threads: u32::try_from(std::thread::available_parallelism()?.get())?,
            llc_bytes,
        })
    }

    pub(super) fn workers(&self) -> Vec<u32> {
        let limit = self.threads.min(256);
        (0..=8)
            .map(|shift| 1 << shift)
            .chain([limit - limit / 4, limit])
            .filter(|&n| n > 0 && n <= limit)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    pub(super) fn ring_experts(
        &self,
        geometry: &crate::experts::catalogue::ExpertGeometry,
        slot_bytes: u64,
    ) -> Result<u32> {
        let bytes = self
            .llc_bytes
            .checked_mul(8)
            .context("CPU service ring extent overflow")?;
        u32::try_from(
            bytes
                .div_ceil(slot_bytes)
                .max(u64::from(geometry.top_k) * 6),
        )
        .context("CPU service ring exceeds u32 experts")
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct ExpertTransfer {
    pub(super) bytes: u64,
    pub(super) h2d_seconds: [f64; 5],
    pub(super) d2h_seconds: [f64; 5],
}

pub(super) const EXPERT_SERVICE_ROWS: [u32; 7] = [1, 2, 5, 8, 16, 32, 64];
pub(crate) const PEER_TRANSFER_BYTES: [u64; 3] = [4_096, 8 * 1024 * 1024, 68 * 1024 * 1024];

#[derive(Serialize, Deserialize)]
pub(super) struct ExpertCache {
    pub(super) schema: u32,
    pub(super) form: Form,
    pub(super) expert_format: crate::model_spec::ExpertFormat,
    pub(super) slot_bytes: u64,
    pub(super) key: CacheKey,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) peer_key: Option<CacheKey>,
    pub(super) host: ExpertHost,
    pub(super) geometry: crate::experts::catalogue::ExpertGeometry,
    pub(super) copy_engines: u32,
    pub(super) ring_experts: u32,
    pub(super) host_registration_bytes: u64,
    pub(super) host_registration_seconds: [f64; 3],
    pub(super) transfers: Vec<ExpertTransfer>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(super) peer_transfers: Vec<ExpertTransfer>,
    pub(super) service: Vec<crate::experts::plan::ServiceCell>,
}

pub(in crate::backend::gpu) struct ExpertCalibration {
    pub h2d_bytes_per_second: f64,
    pub d2h_bytes_per_second: f64,
    pub copy_engines: u32,
    pub host_registration_bytes: u64,
    pub peer_transfers: Vec<(u64, f64, f64)>,
    pub service: crate::experts::plan::ServiceTable,
}

impl ExpertCache {
    pub(super) fn check(
        &self,
        key: &CacheKey,
        peer_key: Option<&CacheKey>,
        host: &ExpertHost,
        geometry: &crate::experts::catalogue::ExpertGeometry,
        expert_format: crate::model_spec::ExpertFormat,
        form: Form,
    ) -> Result<ExpertCalibration> {
        ensure!(
            self.schema == 4,
            "expert calibration schema {} expected 4",
            self.schema
        );
        ensure!(
            self.form == form,
            "expert calibration form {:?} expected {form:?}",
            self.form
        );
        let slot_bytes =
            crate::experts::catalogue::ExpertLayout::new(expert_format, geometry)?.slot_bytes();
        ensure!(
            self.expert_format == expert_format && self.slot_bytes == slot_bytes,
            "expert calibration format={:?} expected={expert_format:?} slot_bytes={} expected={slot_bytes}",
            self.expert_format,
            self.slot_bytes
        );
        ensure!(
            self.key == *key,
            "expert calibration key {:?} expected {key:?}",
            self.key
        );
        ensure!(
            self.peer_key.as_ref() == peer_key,
            "expert calibration peer key {:?} expected {peer_key:?}",
            self.peer_key
        );
        ensure!(
            self.host == *host,
            "expert calibration host {:?} expected {host:?}",
            self.host
        );
        ensure!(
            self.geometry == *geometry,
            "expert calibration geometry {:?} expected {geometry:?}",
            self.geometry
        );
        ensure!(
            self.copy_engines > 0 && self.copy_engines <= 16,
            "invalid expert async engine count {}",
            self.copy_engines
        );
        ensure!(
            self.ring_experts == host.ring_experts(geometry, slot_bytes)?,
            "expert ring count {} differs from host-derived count",
            self.ring_experts
        );
        let expert_bytes = u64::from(geometry.layers)
            .checked_mul(u64::from(geometry.experts))
            .and_then(|n| n.checked_mul(slot_bytes))
            .context("expert registration extent overflow")?;
        ensure!(
            self.host_registration_bytes <= expert_bytes
                && self.host_registration_bytes.is_multiple_of(slot_bytes)
                && if self.host_registration_bytes == 0 {
                    self.host_registration_seconds[0].is_finite()
                        && self.host_registration_seconds[0] >= 0.0
                        && self.host_registration_seconds[1..] == [0.0; 2]
                } else {
                    self.host_registration_seconds
                        .iter()
                        .all(|&n| n.is_finite() && n > 0.0)
                },
            "invalid measured host registration bytes={} seconds={:?}",
            self.host_registration_bytes,
            self.host_registration_seconds
        );
        let sizes = [1, geometry.top_k]
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .map(|n| {
                u64::from(n)
                    .checked_mul(slot_bytes)
                    .context("expert transfer extent overflow")
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            self.transfers.len() == sizes.len(),
            "expert transfer lattice size {} expected {}",
            self.transfers.len(),
            sizes.len()
        );
        for (cell, bytes) in self.transfers.iter().zip(sizes) {
            ensure!(
                cell.bytes == bytes
                    && cell
                        .h2d_seconds
                        .iter()
                        .chain(&cell.d2h_seconds)
                        .all(|&n| n.is_finite() && n > 0.0),
                "invalid expert transfer cell bytes={} expected={bytes}",
                cell.bytes
            );
        }
        let mut peer_transfers = Vec::new();
        if peer_key.is_some() {
            ensure!(
                self.peer_transfers.len() == PEER_TRANSFER_BYTES.len(),
                "expert peer transfer lattice size {} expected {}",
                self.peer_transfers.len(),
                PEER_TRANSFER_BYTES.len()
            );
            for (cell, bytes) in self.peer_transfers.iter().zip(PEER_TRANSFER_BYTES) {
                ensure!(
                    cell.bytes == bytes
                        && cell
                            .h2d_seconds
                            .iter()
                            .chain(&cell.d2h_seconds)
                            .all(|&n| n.is_finite() && n > 0.0),
                    "invalid expert peer transfer cell bytes={} expected={bytes}",
                    cell.bytes
                );
                let rate_0_to_1 = cell.bytes as f64
                    / percentile("calibrate.peer.h2d.median", &cell.h2d_seconds, 0.5)?;
                let rate_1_to_0 = cell.bytes as f64
                    / percentile("calibrate.peer.d2h.median", &cell.d2h_seconds, 0.5)?;
                ensure!(
                    rate_0_to_1.is_finite()
                        && rate_1_to_0.is_finite()
                        && rate_0_to_1 > 0.0
                        && rate_1_to_0 > 0.0,
                    "non-finite peer transfer rate 0->1={rate_0_to_1} 1->0={rate_1_to_0}"
                );
                peer_transfers.push((cell.bytes, rate_0_to_1, rate_1_to_0));
            }
        } else {
            ensure!(
                self.peer_transfers.is_empty(),
                "unexpected expert peer transfer cells without peer device"
            );
        }
        let missed: Vec<_> = [1, 2, 4, geometry.top_k]
            .into_iter()
            .filter(|&n| n <= geometry.top_k)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let workers = host.workers();
        let expected = workers.len() * EXPERT_SERVICE_ROWS.len() * missed.len();
        ensure!(
            self.service.len() == expected,
            "expert CPU service cells {} expected {expected}",
            self.service.len()
        );
        for &workers in &workers {
            for rows in EXPERT_SERVICE_ROWS {
                for &experts in &missed {
                    ensure!(
                        self.service
                            .iter()
                            .filter(|c| c.workers == workers
                                && c.rows == rows
                                && c.experts == experts)
                            .count()
                            == 1,
                        "missing or duplicate expert CPU cell workers={workers} rows={rows} experts={experts}"
                    );
                }
            }
        }
        let service = crate::experts::plan::ServiceTable::new(&host.isa, self.service.clone())?;
        let slot = self
            .transfers
            .first()
            .context("missing native-slot transfer cell")?;
        let h2d_bytes_per_second =
            slot.bytes as f64 / percentile("calibrate.native.h2d.median", &slot.h2d_seconds, 0.5)?;
        let d2h_bytes_per_second =
            slot.bytes as f64 / percentile("calibrate.native.d2h.median", &slot.d2h_seconds, 0.5)?;
        ensure!(
            h2d_bytes_per_second.is_finite() && d2h_bytes_per_second.is_finite(),
            "non-finite expert transfer rate h2d={h2d_bytes_per_second} d2h={d2h_bytes_per_second}"
        );
        Ok(ExpertCalibration {
            h2d_bytes_per_second,
            d2h_bytes_per_second,
            copy_engines: self.copy_engines,
            host_registration_bytes: self.host_registration_bytes,
            peer_transfers,
            service,
        })
    }
}

pub(in crate::backend::gpu) fn expert_key(device: &Device) -> Result<CacheKey> {
    #[cfg(feature = "cuda")]
    {
        Ok(device.key.clone())
    }
    #[cfg(feature = "rocm")]
    {
        static KEYS: std::sync::OnceLock<
            std::sync::Mutex<std::collections::HashMap<[u8; 16], CacheKey>>,
        > = std::sync::OnceLock::new();
        let uuid = device.ctx.properties.uuid;
        let cache = KEYS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
        if let Some(key) = cache
            .lock()
            .map_err(|_| anyhow::anyhow!("ROCm expert key cache poisoned"))?
            .get(&uuid)
        {
            return Ok(key.clone());
        }
        let blas = crate::backend::gpu::ops::blas::Blas::new(device.stream.clone())?;
        let identity = blas.identity();
        let key = CacheKey {
            device_uuid: identity.device_uuid.clone(),
            driver_version: serde_json::to_string(identity)?,
            binary_version: identity.binary.clone(),
            cublaslt_version: usize::try_from(identity.library)?,
        };
        cache
            .lock()
            .map_err(|_| anyhow::anyhow!("ROCm expert key cache poisoned"))?
            .insert(uuid, key.clone());
        Ok(key)
    }
}

pub(in crate::backend::gpu) fn copy_engines(device: &Device) -> Result<u32> {
    #[cfg(feature = "cuda")]
    let count = device
        .ctx
        .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT)?;
    #[cfg(feature = "rocm")]
    let count = device.ctx.properties.async_engines;
    ensure!(
        count > 0,
        "expert device reports no asynchronous copy engine"
    );
    Ok(u32::try_from(count)?)
}

pub(in crate::backend::gpu) fn host_registration_supported(device: &Device) -> Result<bool> {
    #[cfg(feature = "cuda")]
    let supported = device
        .ctx
        .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED)?;
    #[cfg(feature = "rocm")]
    let supported = device.ctx.properties.host_register_supported;
    ensure!(
        matches!(supported, 0 | 1),
        "invalid device host-registration capability {supported}"
    );
    Ok(supported != 0)
}
