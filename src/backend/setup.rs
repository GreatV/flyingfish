use crate::config::Config;
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeviceArchitecture {
    Cuda(u32),
    Hip(String),
    Tpu(String),
}

impl Serialize for DeviceArchitecture {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct TpuTag<'a> {
            tpu: &'a str,
        }
        match self {
            Self::Cuda(sm) => serializer.serialize_u32(*sm),
            Self::Hip(gfx) => serializer.serialize_str(gfx),
            Self::Tpu(chip) => TpuTag { tpu: chip }.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for DeviceArchitecture {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Repr {
            Cuda(u32),
            Hip(String),
            Tpu { tpu: String },
        }
        match Repr::deserialize(deserializer)? {
            Repr::Cuda(sm) => Ok(Self::Cuda(sm)),
            Repr::Hip(gfx) => Ok(Self::Hip(gfx)),
            Repr::Tpu { tpu } => Ok(Self::Tpu(tpu)),
        }
    }
}

impl std::fmt::Display for DeviceArchitecture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cuda(sm) => sm.fmt(f),
            Self::Hip(gfx) => gfx.fmt(f),
            Self::Tpu(chip) => chip.fmt(f),
        }
    }
}

#[cfg(any(test, feature = "cuda"))]
#[derive(Clone, Copy)]
pub(crate) struct Hopper {
    pub(crate) tma: bool,
    pub(crate) optin_shared_bytes: usize,
}

#[cfg(any(test, feature = "cuda"))]
impl Hopper {
    pub(crate) fn fits(self, shared_bytes: usize) -> bool {
        self.tma && self.optin_shared_bytes >= shared_bytes
    }

    pub(crate) fn d128_eligible(self) -> bool {
        self.fits(SM90_D128_SMEM_BYTES as usize)
    }

    pub(crate) fn d256_eligible(self) -> bool {
        self.fits(SM90_D256_SMEM_BYTES as usize)
    }

    pub(crate) fn d512_eligible(self) -> bool {
        self.fits(SM90_D512_SMEM_BYTES as usize)
    }

    pub(crate) fn d64_windows(self, video: bool, longest: u32) -> bool {
        video && longest > 64 && self.fits(SM90_D64_SMEM_BYTES as usize)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeviceInfo {
    pub name: String,
    pub arch: DeviceArchitecture,
    pub sms: usize,
    pub l2_bytes: usize,
    pub warp: usize,
    pub max_threads: u32,
    pub shared_bytes: usize,
    pub sm_shared_bytes: usize,
    pub cooperative: bool,
    pub optin_shared_bytes: usize,
    pub clock_khz: i32,
    pub memory_bytes_per_second: f64,
}

/// Dense FP16/BF16-input FP32-accumulate FLOPs per SM clock, counting two FLOPs per FMA.
pub(crate) fn cuda_dense_fp32_accumulate_ops(sm: u32, name: &str) -> Result<u32> {
    match (sm, name) {
        (75, "Tesla T4" | "NVIDIA T4")
        | (86, "NVIDIA RTX A4000")
        | (89, "NVIDIA L4")
        | (
            120,
            "NVIDIA RTX PRO 6000 Blackwell Server Edition"
            | "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"
            | "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
        ) => Ok(1024),
        (75 | 86 | 87 | 89 | 120, _) => Ok(512),
        (80, _) => Ok(2048),
        (90 | 100, _) => Ok(4096),
        _ => bail!("no tensor-core rate defined for device architecture {sm} (int8=false)"),
    }
}

impl DeviceInfo {
    pub fn require_cuda_tensor_ops(&self, operation: &str) -> Result<()> {
        ensure!(
            matches!(self.arch, DeviceArchitecture::Cuda(sm) if sm >= 75) && self.warp == 32,
            "{operation} requires implemented CUDA mma.sync/ldmatrix/cp.async; device architecture {} wave{}",
            self.arch,
            self.warp
        );
        Ok(())
    }

    /// Peak dense BF16/FP16-input FP32-accumulate (`int8 == false`) or INT8 (`int8 == true`)
    /// tensor-core operations per second from sensed SM/CU count and clock rate.
    pub fn peak_tensor_ops_per_second(&self, int8: bool) -> Result<f64> {
        ensure!(
            self.sms > 0 && self.clock_khz > 0,
            "invalid device topology for tensor peak: sms={} clock_khz={}",
            self.sms,
            self.clock_khz
        );
        let ops_per_sm_clock: u32 = match (&self.arch, int8) {
            (DeviceArchitecture::Cuda(sm), false) => {
                cuda_dense_fp32_accumulate_ops(*sm, &self.name)?
            }
            (DeviceArchitecture::Cuda(75 | 86 | 87 | 89 | 120), true) => 2048,
            (DeviceArchitecture::Cuda(80), true) => 4096,
            (DeviceArchitecture::Cuda(90 | 100), true) => 8192,
            (DeviceArchitecture::Hip(arch), false) if arch.starts_with("gfx11") => 512,
            (DeviceArchitecture::Hip(arch), true) if arch.starts_with("gfx11") => 512,
            (DeviceArchitecture::Hip(arch), false) if arch.starts_with("gfx12") => 1024,
            (DeviceArchitecture::Hip(arch), true) if arch.starts_with("gfx12") => 2048,
            (other, _) => anyhow::bail!(
                "no tensor-core rate defined for device architecture {other} (int8={int8})"
            ),
        };
        let peak =
            (self.sms as f64) * f64::from(ops_per_sm_clock) * (f64::from(self.clock_khz) * 1000.0);
        ensure!(
            peak.is_finite() && peak > 0.0,
            "non-finite tensor peak {peak} for {}",
            self.arch
        );
        Ok(peak)
    }
}

/// Operand type of a published BF16 or F32 Lt plan. Compute stays F32.
#[cfg(any(test, feature = "cuda"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LtOperand {
    F32,
    F16,
    Bf16,
}

#[cfg(any(test, feature = "cuda"))]
pub(crate) const fn lt_compute_operand() -> LtOperand {
    LtOperand::F32
}

#[cfg(any(test, feature = "cuda", feature = "rocm"))]
pub(crate) const IMAGE_D128_RESIDUAL: &str = "attention_prefill_d128_bidirectional";
#[cfg(any(test, feature = "cuda"))]
pub(crate) const IMAGE_D128_SINGLE_PV: &str = "attention_prefill_d128_bidirectional_single_pv";
#[cfg(any(test, feature = "cuda", feature = "rocm"))]
pub(crate) const CONDITIONER_D128: &str = "attention_prefill_d128";
#[cfg(any(test, feature = "cuda", feature = "rocm"))]
pub(crate) const VAE_D64_WINDOWS: &str = "attention_prefill_d64_bidirectional_windows";
#[cfg(any(test, feature = "cuda"))]
pub(crate) const VAE_D64_SINGLE_PV: &str = "attention_prefill_d64_bidirectional_windows_single_pv";
#[cfg(any(test, feature = "cuda"))]
pub(crate) const VAE_D64_SINGLE_PV_Q128: &str =
    "attention_prefill_d64_bidirectional_windows_single_pv_q128";
#[cfg(any(test, feature = "cuda"))]
pub(crate) const SM90_D128_SINGLE_PV: &str = "attention_sm90_d128_bidir_single_pv";
#[cfg(any(test, feature = "cuda"))]
pub(crate) const SM90_D128_CAUSAL: &str = "attention_sm90_d128_causal";
#[cfg(any(test, feature = "cuda"))]
pub(crate) const SM90_D128_BIDIR: &str = "attention_sm90_d128_bidir";
#[cfg(any(test, feature = "cuda"))]
pub(crate) const SM90_D128_PREFIX: &str = "attention_sm90_d128_prefix";
#[cfg(any(test, feature = "cuda"))]
pub(crate) const SM90_D128_WINDOW: &str = "attention_sm90_d128_window";
#[cfg(any(test, feature = "cuda"))]
pub(crate) const SM90_D256_CAUSAL: &str = "attention_sm90_d256_causal";
#[cfg(any(test, feature = "cuda"))]
pub(crate) const SM90_D256_BIDIR: &str = "attention_sm90_d256_bidir";
#[cfg(any(test, feature = "cuda"))]
pub(crate) const SM90_D256_WINDOW: &str = "attention_sm90_d256_window";
#[cfg(any(test, feature = "cuda"))]
pub(crate) const SM90_D256_SYMMETRIC: &str = "attention_sm90_d256_symmetric";
#[cfg(any(test, feature = "cuda"))]
pub(crate) const SM90_D512_CAUSAL: &str = "attention_sm90_d512_causal";
#[cfg(any(test, feature = "cuda"))]
pub(crate) const SM90_D512_BIDIR: &str = "attention_sm90_d512_bidir";
#[cfg(any(test, feature = "cuda"))]
pub(crate) const SM90_D64_WINDOWS_SINGLE_PV: &str = "attention_sm90_d64_bidir_windows_single_pv";
#[cfg(any(test, feature = "cuda"))]
pub(crate) const SM90_D128_SMEM_BYTES: u32 = 229_504;
#[cfg(any(test, feature = "cuda"))]
pub(crate) const SM90_D256_SMEM_BYTES: u32 = 196_736;
#[cfg(any(test, feature = "cuda"))]
pub(crate) const SM90_D512_SMEM_BYTES: u32 = 213_120;
#[cfg(any(test, feature = "cuda"))]
pub(crate) const SM90_D64_SMEM_BYTES: u32 = 147_712;

#[cfg(any(test, feature = "cuda", feature = "rocm"))]
pub(crate) const DECODER_F32_NARROW_FP16: &str = "vision_downcast_f32_to_f16_checked";
#[cfg(any(test, feature = "cuda", feature = "rocm"))]
pub(crate) const DECODER_F32_NARROW_BF16: &str = "vision_downcast_f32_to_bf16_checked";

#[cfg(feature = "cuda")]
pub(crate) const IMAGE_D128_SINGLE_PV_Q128: &str =
    "attention_prefill_d128_bidirectional_single_pv_q128";
#[cfg(any(test, feature = "cuda"))]
pub(crate) const IMAGE_D128_Q128_SMEM_BYTES: u32 = 65_536;
#[cfg(any(feature = "cuda", all(test, feature = "rocm")))]
pub(crate) const IMAGE_D128_Q128_TILE: usize = 128;

#[cfg(any(test, feature = "cuda", feature = "rocm"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DecoderNarrow {
    RawF32,
    F32ToBf16,
    F32ToFp16,
}

#[cfg(any(test, feature = "cuda", feature = "rocm", feature = "tpu"))]
pub(crate) fn decoder_weight_is_raw_f32(name: &str) -> bool {
    name.split('.')
        .any(|part| matches!(part, "norm1" | "norm2" | "norm_out" | "scale1" | "scale2"))
}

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

#[cfg(any(test, feature = "cuda", feature = "rocm"))]
impl DeviceArchitecture {
    /// Published BF16 weights store and compute as FP16 below sm80; sm80+ and HIP keep BF16.
    pub(crate) fn fp16_stored_half(&self) -> bool {
        matches!(self, Self::Cuda(sm) if *sm < 80)
    }

    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn published_bf16_lt(&self) -> LtOperand {
        if self.fp16_stored_half() {
            LtOperand::F16
        } else {
            LtOperand::Bf16
        }
    }

    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn published_f32_lt(&self) -> LtOperand {
        match self {
            Self::Cuda(_) | Self::Hip(_) | Self::Tpu(_) => LtOperand::F32,
        }
    }

    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn vae_d64_window_symbol(&self, video: bool) -> &'static str {
        match self {
            Self::Cuda(sm) if video && *sm >= 75 => VAE_D64_SINGLE_PV,
            _ => VAE_D64_WINDOWS,
        }
    }

    /// Returns `(symbol, q_tile_rows, dynamic_shared_bytes)` for grouped BF16 D64 windows.
    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn vae_d64_window_plan(
        &self,
        video: bool,
        longest_window: u32,
        optin_shared_bytes: usize,
    ) -> (&'static str, u32, u32) {
        if matches!(self, Self::Cuda(80 | 120))
            && video
            && longest_window > 64
            && optin_shared_bytes >= 33_792
        {
            (VAE_D64_SINGLE_PV_Q128, 128, 32_768)
        } else {
            (self.vae_d64_window_symbol(video), 64, 24_576)
        }
    }

    /// Image D128 full attention. sm75+ keeps the single-probability body.
    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn image_d128_full_symbol(&self) -> &'static str {
        match self {
            Self::Cuda(sm) if *sm >= 75 => IMAGE_D128_SINGLE_PV,
            Self::Cuda(_) | Self::Hip(_) | Self::Tpu(_) => IMAGE_D128_RESIDUAL,
        }
    }

    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn hopper(&self, optin_shared_bytes: usize) -> Hopper {
        Hopper {
            tma: *self == Self::Cuda(90),
            optin_shared_bytes,
        }
    }

    pub(crate) fn decoder_weight_narrow(&self, name: &str) -> DecoderNarrow {
        if decoder_weight_is_raw_f32(name) {
            DecoderNarrow::RawF32
        } else {
            match self {
                Self::Cuda(sm) if *sm < 80 => DecoderNarrow::F32ToFp16,
                Self::Cuda(_) | Self::Hip(_) | Self::Tpu(_) => DecoderNarrow::F32ToBf16,
            }
        }
    }

    pub(crate) fn decoder_f32_narrow_symbol(&self) -> &'static str {
        match self {
            Self::Cuda(sm) if *sm < 80 => DECODER_F32_NARROW_FP16,
            Self::Cuda(_) | Self::Hip(_) | Self::Tpu(_) => DECODER_F32_NARROW_BF16,
        }
    }

    // BQ=128 (32 Q rows/warp, 65536 B SMEM) single-PV D128 prefill for sm_80.
    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn image_d128_q128_eligible(&self, optin_shared_bytes: usize) -> bool {
        matches!(self, Self::Cuda(80)) && optin_shared_bytes >= IMAGE_D128_Q128_SMEM_BYTES as usize
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheKey {
    pub device_uuid: String,
    pub driver_version: String,
    pub binary_version: String,
    pub cublaslt_version: usize,
}

impl CacheKey {
    pub fn tag(&self) -> String {
        format!(
            "{}-{}-{}-lt{}",
            self.device_uuid, self.driver_version, self.binary_version, self.cublaslt_version
        )
    }
}

#[derive(Clone, Debug, Serialize)]
pub enum Selection {
    Calibrated { key: CacheKey, cached: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttentionPlan {
    pub chunk: usize,
    pub qpack: usize,
    pub threads: u32,
    pub merge_threads: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MultiImpl {
    V1,
    Tcmqa,
    TcmqaW,
    TcmqaWs,
    TcmqaShort,
    TcmqaWShort,
}

impl MultiImpl {
    pub fn phase1(self) -> Self {
        match self {
            Self::TcmqaShort => Self::Tcmqa,
            Self::TcmqaWShort => Self::TcmqaW,
            other => other,
        }
    }

    pub fn short_merge(self) -> bool {
        matches!(self, Self::TcmqaShort | Self::TcmqaWShort)
    }

    /// Query rows covered by one phase-1 tile (blockIdx.z).
    pub fn phase1_tile_rows(self) -> usize {
        match self {
            MultiImpl::V1 => 64,
            MultiImpl::Tcmqa | MultiImpl::TcmqaShort => 64,
            MultiImpl::TcmqaW | MultiImpl::TcmqaWShort | MultiImpl::TcmqaWs => 128,
        }
    }

    /// Dynamic shared memory the phase-1 kernel is launched with.
    pub fn phase1_smem_bytes(self) -> usize {
        #[cfg(feature = "rocm")]
        if matches!(self, Self::Tcmqa | Self::TcmqaShort) {
            return (64 * 128 + 16 * 128 * 2 + 64 * 16) * 2 + 64 * 8;
        }
        match self {
            MultiImpl::V1 => 0,
            MultiImpl::Tcmqa | MultiImpl::TcmqaShort => 35328,
            MultiImpl::TcmqaW | MultiImpl::TcmqaWShort => 52736,
            MultiImpl::TcmqaWs => 50176,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultiPlan {
    pub implementation: MultiImpl,
    pub launch: AttentionPlan,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultiShape {
    pub capacity: usize,
    pub rows: usize,
    pub causal: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct LinearShape {
    pub rows: usize,
    pub output: usize,
    pub input: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LinearImpl {
    Cublas,
    CublasLt(LtAlgorithm),
    Skinny,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct LtAlgorithm {
    pub id: i32,
    pub tile: i32,
    pub split_k: i32,
    pub reduction: i32,
    pub swizzle: i32,
    pub custom: i32,
    pub stages: i32,
    pub inner: u16,
    pub cluster: u16,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LinearChoice {
    pub shape: LinearShape,
    pub implementation: LinearImpl,
    pub key: CacheKey,
    pub median_us: f64,
}

#[derive(Debug, Serialize)]
pub struct Setup {
    pub device: DeviceInfo,
    pub selection: Selection,
    pub attention: AttentionPlan,
}

pub fn check_decode_attention_shape(c: &Config, qpack: usize) -> Result<usize> {
    ensure!(c.head_dim == 128, "decode attention requires head_dim 128");
    ensure!(
        c.num_attention_heads > 0
            && c.num_key_value_heads > 0
            && c.num_attention_heads.is_multiple_of(c.num_key_value_heads),
        "decode attention requires positive Q/KV heads with Q divisible by KV, got {}/{}",
        c.num_attention_heads,
        c.num_key_value_heads
    );
    let gqa = c.num_attention_heads / c.num_key_value_heads;
    ensure!(
        [1, 2, 4, 8].contains(&qpack) && gqa.is_multiple_of(qpack),
        "attention pack {qpack} must be in {{1, 2, 4, 8}} and divide GQA ratio {gqa}"
    );
    Ok(gqa)
}

impl Setup {
    pub fn select(
        info: DeviceInfo,
        c: &Config,
        capacity: usize,
        choose: impl FnOnce(&DeviceInfo, usize) -> Result<(AttentionPlan, Selection)>,
    ) -> Result<Self> {
        let (attention, selection) = choose(&info, capacity)?;
        let chunk = attention.chunk;
        ensure!(
            capacity > 0 && capacity < i32::MAX as usize && c.head_dim > 0,
            "invalid backend capacity or head dimension"
        );
        ensure!(info.warp == 32, "CUDA attention requires a 32-thread warp");
        check_decode_attention_shape(c, attention.qpack)?;
        ensure!(
            attention.threads >= 32
                && attention.threads <= info.max_threads
                && attention.threads.is_multiple_of(32),
            "attention threads exceed device limits or are not a multiple of 32"
        );
        ensure!(
            attention.merge_threads >= 128
                && attention.merge_threads <= info.max_threads
                && attention.merge_threads.is_power_of_two(),
            "attention merge threads exceed device limits or are not a power of two"
        );
        ensure!(
            chunk > 0 && chunk <= i32::MAX as usize - capacity,
            "attention chunk and capacity must fit int"
        );
        ensure!(
            capacity <= i32::MAX as usize / c.head_dim,
            "attention KV stride exceeds int range"
        );
        let chunks = capacity.div_ceil(chunk);
        let first = attention.qpack * (attention.threads as usize / info.warp) * 130 * 4;
        let second = (2 * chunks + attention.merge_threads as usize) * 4;
        ensure!(
            first.max(second) <= info.shared_bytes.min(48 * 1024),
            "attention shared memory exceeds device/kernel limit"
        );
        Ok(Self {
            device: info,
            selection,
            attention,
        })
    }
}

pub const ATTENTION_CAPACITIES: [usize; 5] = [2048, 16384, 49152, 98304, 131072];

pub const ATTENTION_LENGTHS: [usize; 5] = [1024, 8192, 32768, 65536, 130752];

pub fn attention_bucket(capacity: usize) -> Result<usize> {
    ensure!(
        capacity > 0 && capacity <= ATTENTION_CAPACITIES[ATTENTION_CAPACITIES.len() - 1],
        "attention capacity {capacity} is outside supported buckets"
    );
    Ok(ATTENTION_CAPACITIES.partition_point(|&upper| upper < capacity))
}

pub fn attention_lengths(capacity: usize, rows: usize) -> Result<[usize; 4]> {
    let bucket = attention_bucket(capacity)?;
    let maximum = capacity
        .checked_sub(rows)
        .context("attention query rows exceed capacity")?;
    let base = ATTENTION_LENGTHS[bucket].min(maximum);
    Ok([0, 1, 128, 256].map(|growth| (base + growth).min(maximum)))
}

pub fn attention_chunks(bucket: usize) -> &'static [usize] {
    if bucket < 3 {
        &[128, 256, 512, 1024]
    } else {
        &[256, 512, 1024, 2048, 4096]
    }
}

#[cfg(test)]
#[path = "setup_long_tests.rs"]
mod long_tests;
