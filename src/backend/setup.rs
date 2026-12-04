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
mod long_tests {
    use super::*;

    #[test]
    fn long_buckets_cover_capacity_and_growth() -> Result<()> {
        let mut lower = 1;
        for (bucket, &upper) in ATTENTION_CAPACITIES.iter().enumerate() {
            assert!(lower <= upper);
            assert_eq!(attention_bucket(lower)?, bucket);
            assert_eq!(attention_bucket(upper)?, bucket);
            lower = upper + 1;
        }
        for (capacity, expected) in [
            (2048, 0),
            (2049, 1),
            (16384, 1),
            (16385, 2),
            (33024, 2),
            (66048, 3),
            (131072, 4),
        ] {
            assert_eq!(attention_bucket(capacity)?, expected);
        }
        assert!(attention_bucket(0).is_err());
        assert!(attention_bucket(131073).is_err());
        for capacity in [
            1, 7, 64, 257, 1023, 1024, 1280, 1312, 2048, 2049, 16384, 16385, 49152, 49153, 98304,
            98305, 131072,
        ] {
            for rows in [0, 7, 8, 16, 64] {
                if capacity < rows {
                    assert!(attention_lengths(capacity, rows).is_err());
                    continue;
                }
                let lengths = attention_lengths(capacity, rows)?;
                assert!(lengths.iter().all(|&length| length + rows <= capacity));
                assert_eq!(
                    lengths[0],
                    ATTENTION_LENGTHS[attention_bucket(capacity)?].min(capacity - rows)
                );
                assert!(lengths.windows(2).all(|pair| pair[0] <= pair[1]));
            }
        }
        for length in ATTENTION_LENGTHS {
            assert!(length + 256 + 64 <= 131072);
        }
        for capacity in [66048usize, 131072] {
            assert!(capacity * 128 < i32::MAX as usize);
            for &chunk in attention_chunks(attention_bucket(capacity)?) {
                assert!((2 * capacity.div_ceil(chunk) + 256) * 4 <= 49152);
            }
        }
        Ok(())
    }

    #[test]
    fn merge_threads_must_be_a_power_of_two() -> Result<()> {
        let c: Config = serde_json::from_value(serde_json::json!({
            "model_type": "llama", "hidden_size": 2048, "intermediate_size": 8192,
            "num_hidden_layers": 1, "num_attention_heads": 16, "num_key_value_heads": 2,
            "head_dim": 128, "vocab_size": 1024, "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "rope_scaling": null,
            "hidden_act": "silu", "tie_word_embeddings": false, "torch_dtype": "bfloat16",
            "eos_token_id": [1]
        }))?;
        let mut info = DeviceInfo {
            name: String::new(),
            arch: DeviceArchitecture::Cuda(89),
            sms: 128,
            l2_bytes: 72 << 20,
            warp: 32,
            max_threads: 1024,
            shared_bytes: 48 << 10,
            sm_shared_bytes: 100 << 10,
            cooperative: true,
            optin_shared_bytes: 99 << 10,
            clock_khz: 2_520_000,
            memory_bytes_per_second: 1_008_096_000_000.0,
        };
        info.require_cuda_tensor_ops("gemm_skinny")?;
        let cuda_arch = info.arch.clone();
        info.arch = DeviceArchitecture::Hip("gfx1100".into());
        for operation in [
            "gemm_skinny",
            "tcmqa",
            "markov",
            "moe_prefill",
            "vision_attn",
            "gdn_chunkwise",
        ] {
            assert!(info.require_cuda_tensor_ops(operation).is_err());
        }
        info.arch = cuda_arch;
        for (merge_threads, valid) in [
            (128, true),
            (256, true),
            (512, true),
            (1024, true),
            (384, false),
            (640, false),
            (768, false),
            (896, false),
        ] {
            let plan = AttentionPlan {
                chunk: 512,
                qpack: 2,
                threads: 128,
                merge_threads,
            };
            let selected = Setup::select(info.clone(), &c, 2048, |_, _| {
                Ok((
                    plan,
                    Selection::Calibrated {
                        key: CacheKey {
                            device_uuid: String::new(),
                            driver_version: String::new(),
                            binary_version: String::new(),
                            cublaslt_version: 130201,
                        },
                        cached: true,
                    },
                ))
            });
            assert_eq!(selected.is_ok(), valid, "merge_threads={merge_threads}");
        }
        Ok(())
    }

    #[test]
    fn sm75_published_bf16_selects_fp16_operands() {
        let info89 = DeviceInfo {
            name: String::new(),
            arch: DeviceArchitecture::Cuda(89),
            sms: 128,
            l2_bytes: 72 << 20,
            warp: 32,
            max_threads: 1024,
            shared_bytes: 48 << 10,
            sm_shared_bytes: 100 << 10,
            cooperative: true,
            optin_shared_bytes: 99 << 10,
            clock_khz: 2_520_000,
            memory_bytes_per_second: 1_008_096_000_000.0,
        };
        let mut info75 = info89.clone();
        info75.arch = DeviceArchitecture::Cuda(75);
        let mut info70 = info89.clone();
        info70.arch = DeviceArchitecture::Cuda(70);
        let mut info80 = info89.clone();
        info80.arch = DeviceArchitecture::Cuda(80);
        let mut hip = info89.clone();
        hip.arch = DeviceArchitecture::Hip("gfx1100".into());
        let mut warp64 = info89.clone();
        warp64.warp = 64;

        assert!(info75.require_cuda_tensor_ops("gemm_skinny").is_ok());
        assert!(info70.require_cuda_tensor_ops("gemm_skinny").is_err());
        assert!(warp64.require_cuda_tensor_ops("gemm_skinny").is_err());
        assert!(hip.require_cuda_tensor_ops("gemm_skinny").is_err());
        assert!(info80.require_cuda_tensor_ops("gemm_skinny").is_ok());
        assert!(info89.require_cuda_tensor_ops("gemm_skinny").is_ok());

        assert_eq!(info75.arch.published_bf16_lt(), LtOperand::F16);
        assert_eq!(info70.arch.published_bf16_lt(), LtOperand::F16);
        assert_eq!(info80.arch.published_bf16_lt(), LtOperand::Bf16);
        assert_eq!(info89.arch.published_bf16_lt(), LtOperand::Bf16);
        assert_eq!(hip.arch.published_bf16_lt(), LtOperand::Bf16);
        assert!(info75.arch.fp16_stored_half());
        assert!(info70.arch.fp16_stored_half());
        assert!(!info80.arch.fp16_stored_half());
        assert!(!info89.arch.fp16_stored_half());
        assert!(!hip.arch.fp16_stored_half());
        assert_eq!(info75.arch.published_f32_lt(), LtOperand::F32);
        assert_eq!(info89.arch.published_f32_lt(), LtOperand::F32);
        assert_eq!(hip.arch.published_f32_lt(), LtOperand::F32);
        assert_eq!(lt_compute_operand(), LtOperand::F32);

        assert_eq!(info89.arch.image_d128_full_symbol(), IMAGE_D128_SINGLE_PV);
        assert_eq!(info80.arch.image_d128_full_symbol(), IMAGE_D128_SINGLE_PV);
        assert_eq!(info75.arch.image_d128_full_symbol(), IMAGE_D128_SINGLE_PV);
        assert_eq!(info70.arch.image_d128_full_symbol(), IMAGE_D128_RESIDUAL);
        assert_eq!(hip.arch.image_d128_full_symbol(), IMAGE_D128_RESIDUAL);
        assert_eq!(CONDITIONER_D128, "attention_prefill_d128");
        assert_eq!(
            VAE_D64_WINDOWS,
            "attention_prefill_d64_bidirectional_windows"
        );

        for sm in [75, 80, 86, 89, 90, 120] {
            let arch = DeviceArchitecture::Cuda(sm);
            assert_eq!(arch.vae_d64_window_symbol(true), VAE_D64_SINGLE_PV);
            assert_eq!(arch.vae_d64_window_symbol(false), VAE_D64_WINDOWS);
        }
        for sm in [80, 120] {
            let arch = DeviceArchitecture::Cuda(sm);
            assert_eq!(
                arch.vae_d64_window_plan(true, 1797, 101_376),
                (VAE_D64_SINGLE_PV_Q128, 128, 32_768)
            );
            assert_eq!(
                arch.vae_d64_window_plan(true, 64, 101_376),
                (VAE_D64_SINGLE_PV, 64, 24_576)
            );
            assert_eq!(
                arch.vae_d64_window_plan(true, 1797, 32_768),
                (VAE_D64_SINGLE_PV, 64, 24_576)
            );
            assert_eq!(
                arch.vae_d64_window_plan(false, 1797, 101_376),
                (VAE_D64_WINDOWS, 64, 24_576)
            );
        }
        for sm in [75, 86, 89, 90] {
            let arch = DeviceArchitecture::Cuda(sm);
            assert_eq!(
                arch.vae_d64_window_plan(true, 1797, 101_376),
                (VAE_D64_SINGLE_PV, 64, 24_576)
            );
        }
        assert_eq!(
            info70.arch.vae_d64_window_plan(true, 1797, 65_536),
            (VAE_D64_WINDOWS, 64, 24_576)
        );
        assert_eq!(
            hip.arch.vae_d64_window_plan(true, 1797, 65_536),
            (VAE_D64_WINDOWS, 64, 24_576)
        );
        assert_eq!(info70.arch.vae_d64_window_symbol(true), VAE_D64_WINDOWS);
        assert_eq!(hip.arch.vae_d64_window_symbol(true), VAE_D64_WINDOWS);

        let arch90 = DeviceArchitecture::Cuda(90);
        assert!(arch90.hopper(232_448).d128_eligible());
        assert!(!arch90.hopper(166_912).d128_eligible());
        assert!(!info89.arch.hopper(232_448).d128_eligible());
        assert!(
            !DeviceArchitecture::Cuda(120)
                .hopper(232_448)
                .d128_eligible()
        );
        assert!(arch90.hopper(232_448).d64_windows(true, 1797));
        assert!(!arch90.hopper(232_448).d64_windows(false, 1797));
        assert!(!arch90.hopper(232_448).d64_windows(true, 64));
        assert!(!arch90.hopper(101_376).d64_windows(true, 1797));
        assert!(!info89.arch.hopper(232_448).d64_windows(true, 1797));
        assert_eq!(SM90_D128_SINGLE_PV, "attention_sm90_d128_bidir_single_pv");
        assert_eq!(SM90_D128_CAUSAL, "attention_sm90_d128_causal");
        assert_eq!(SM90_D128_BIDIR, "attention_sm90_d128_bidir");
        assert_eq!(SM90_D128_PREFIX, "attention_sm90_d128_prefix");
        assert_eq!(SM90_D128_WINDOW, "attention_sm90_d128_window");
        assert!(arch90.hopper(232_448).d256_eligible());
        assert!(arch90.hopper(196_736).d256_eligible());
        assert!(!arch90.hopper(196_735).d256_eligible());
        assert!(!info89.arch.hopper(232_448).d256_eligible());
        assert!(
            !DeviceArchitecture::Cuda(120)
                .hopper(232_448)
                .d256_eligible()
        );
        assert_eq!(SM90_D256_CAUSAL, "attention_sm90_d256_causal");
        assert_eq!(SM90_D256_BIDIR, "attention_sm90_d256_bidir");
        assert_eq!(SM90_D256_WINDOW, "attention_sm90_d256_window");
        assert_eq!(SM90_D256_SYMMETRIC, "attention_sm90_d256_symmetric");
        assert!(arch90.hopper(232_448).d512_eligible());
        assert!(arch90.hopper(213_120).d512_eligible());
        assert!(!arch90.hopper(213_119).d512_eligible());
        assert!(!info89.arch.hopper(232_448).d512_eligible());
        assert!(
            !DeviceArchitecture::Cuda(120)
                .hopper(232_448)
                .d512_eligible()
        );
        assert_eq!(SM90_D512_CAUSAL, "attention_sm90_d512_causal");
        assert_eq!(SM90_D512_BIDIR, "attention_sm90_d512_bidir");
        assert_eq!(
            SM90_D64_WINDOWS_SINGLE_PV,
            "attention_sm90_d64_bidir_windows_single_pv"
        );

        let narrow = "decoder.mid_block.resnets.0.conv1.weight";
        let raw = "decoder.transformer_blocks.0.norm1.weight";
        assert!(!decoder_weight_is_raw_f32(narrow));
        assert!(decoder_weight_is_raw_f32(raw));
        assert_eq!(
            info75.arch.decoder_weight_narrow(narrow),
            DecoderNarrow::F32ToFp16
        );
        assert_eq!(
            info89.arch.decoder_weight_narrow(narrow),
            DecoderNarrow::F32ToBf16
        );
        assert_eq!(
            hip.arch.decoder_weight_narrow(narrow),
            DecoderNarrow::F32ToBf16
        );
        assert_eq!(
            info75.arch.decoder_weight_narrow(raw),
            DecoderNarrow::RawF32
        );
        assert_eq!(
            info89.arch.decoder_weight_narrow(raw),
            DecoderNarrow::RawF32
        );
        assert_eq!(
            info75.arch.decoder_f32_narrow_symbol(),
            DECODER_F32_NARROW_FP16
        );
        assert_eq!(
            info89.arch.decoder_f32_narrow_symbol(),
            DECODER_F32_NARROW_BF16
        );
        assert_eq!(
            hip.arch.decoder_f32_narrow_symbol(),
            DECODER_F32_NARROW_BF16
        );

        assert!(!crate::convrot::qkv_product_eligible(
            &info75,
            263,
            (5376, 7168)
        ));
        assert!(crate::convrot::qkv_product_eligible(
            &info89,
            263,
            (5376, 7168)
        ));
        assert!(crate::gdn_plan::GdnPolicy::for_device(&info75).cw_p2_for_step(5));
        assert!(crate::gdn_plan::GdnPolicy::for_device(&info89).cw_p2_for_step(5));
    }

    #[test]
    fn tpu_architecture_serde_roundtrips_without_colliding_with_hip_or_cuda() -> Result<()> {
        let cuda = DeviceArchitecture::Cuda(89);
        let hip = DeviceArchitecture::Hip("gfx1100".into());
        let tpu = DeviceArchitecture::Tpu("TPU v5 lite".into());
        assert_eq!(serde_json::to_string(&cuda)?, "89");
        assert_eq!(serde_json::to_string(&hip)?, "\"gfx1100\"");
        let tpu_json = serde_json::to_string(&tpu)?;
        assert_eq!(serde_json::from_str::<DeviceArchitecture>(&tpu_json)?, tpu);
        assert_eq!(serde_json::from_str::<DeviceArchitecture>("89")?, cuda);
        assert_eq!(
            serde_json::from_str::<DeviceArchitecture>("\"gfx1100\"")?,
            hip
        );
        let tpu_info = DeviceInfo {
            name: "TPU v5 lite".into(),
            arch: tpu,
            sms: 1,
            l2_bytes: 0,
            warp: 128,
            max_threads: 1,
            shared_bytes: 0,
            sm_shared_bytes: 0,
            cooperative: false,
            optin_shared_bytes: 0,
            clock_khz: 0,
            memory_bytes_per_second: 0.0,
        };
        assert!(tpu_info.require_cuda_tensor_ops("convrot").is_err());
        Ok(())
    }

    #[test]
    fn peak_tensor_ops_matches_supported_tables_and_rejects_unknown() -> Result<()> {
        let make = |arch: DeviceArchitecture, sms: usize, clock_khz: i32| DeviceInfo {
            name: String::new(),
            arch,
            sms,
            l2_bytes: 0,
            warp: 32,
            max_threads: 1024,
            shared_bytes: 49_152,
            sm_shared_bytes: 65_536,
            cooperative: true,
            optin_shared_bytes: 65_536,
            clock_khz,
            memory_bytes_per_second: 1.0e12,
        };
        let cases = [
            (DeviceArchitecture::Cuda(75), 40, 1_590_000, 512.0, 2048.0),
            (DeviceArchitecture::Cuda(80), 108, 1_410_000, 2048.0, 4096.0),
            (DeviceArchitecture::Cuda(86), 48, 1_560_000, 512.0, 2048.0),
            (DeviceArchitecture::Cuda(89), 128, 2_520_000, 512.0, 2048.0),
            (DeviceArchitecture::Cuda(90), 132, 1_830_000, 4096.0, 8192.0),
            (DeviceArchitecture::Cuda(120), 170, 2_410_000, 512.0, 2048.0),
            (
                DeviceArchitecture::Hip("gfx1100".into()),
                96,
                2_500_000,
                512.0,
                512.0,
            ),
            (
                DeviceArchitecture::Hip("gfx1201".into()),
                64,
                2_970_000,
                1024.0,
                2048.0,
            ),
        ];
        for (arch, sms, clock_khz, bf16_rate, int8_rate) in cases {
            let info = make(arch, sms, clock_khz);
            let hz = f64::from(clock_khz) * 1000.0;
            assert!(
                (info.peak_tensor_ops_per_second(false)? - (sms as f64) * bf16_rate * hz).abs()
                    < 1.0
            );
            assert!(
                (info.peak_tensor_ops_per_second(true)? - (sms as f64) * int8_rate * hz).abs()
                    < 1.0
            );
        }
        let server = "NVIDIA RTX PRO 6000 Blackwell Server Edition";
        let workstation = "NVIDIA RTX PRO 6000 Blackwell Workstation Edition";
        let max_q = "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition";
        let other_pro = "NVIDIA RTX PRO 5000 Blackwell";
        for (name, sm, sms, clock_khz, dense, int8) in [
            ("Tesla T4", 75, 40, 1_590_000, 65.1, 130.3),
            ("NVIDIA T4", 75, 40, 1_590_000, 65.1, 130.3),
            ("NVIDIA L4", 89, 58, 2_040_000, 121.2, 242.3),
            ("NVIDIA RTX A4000", 86, 48, 1_560_000, 76.7, 153.4),
            ("NVIDIA GeForce RTX 2080", 75, 46, 1_710_000, 40.3, 161.1),
            ("NVIDIA GeForce RTX 3070", 86, 46, 1_725_000, 40.6, 162.5),
            (server, 120, 188, 2_430_000, 467.8, 935.6),
            (workstation, 120, 188, 2_617_000, 503.8, 1007.6),
            (max_q, 120, 188, 2_280_000, 438.9, 877.9),
            ("NVIDIA GeForce RTX 5090", 120, 170, 2_407_000, 209.5, 838.0),
            ("NVIDIA GeForce RTX 4090", 89, 128, 2_520_000, 165.2, 660.6),
            // Only the device name differs from the Server Edition case.
            (other_pro, 120, 188, 2_430_000, 233.9, 935.6),
        ] {
            let mut info = make(DeviceArchitecture::Cuda(sm), sms, clock_khz);
            info.name = name.into();
            for (use_int8, expected) in [(false, dense), (true, int8)] {
                let tops = info.peak_tensor_ops_per_second(use_int8)? / 1e12;
                assert!(
                    (tops - expected).abs() < 0.05,
                    "{name} int8={use_int8} expected {expected} TOPS, got {tops}"
                );
            }
        }
        assert!(
            make(DeviceArchitecture::Cuda(70), 80, 1_530_000)
                .peak_tensor_ops_per_second(false)
                .is_err()
        );
        assert!(
            make(DeviceArchitecture::Hip("gfx90a".into()), 104, 1_700_000)
                .peak_tensor_ops_per_second(false)
                .is_err()
        );
        assert!(
            make(DeviceArchitecture::Cuda(89), 128, 0)
                .peak_tensor_ops_per_second(false)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn image_d128_q128_qualifies_sm80_and_skips_other_arches() {
        let arch = DeviceArchitecture::Cuda(80);
        assert!(arch.image_d128_q128_eligible(166_912));
        assert!(arch.image_d128_q128_eligible(IMAGE_D128_Q128_SMEM_BYTES as usize));
        assert!(!arch.image_d128_q128_eligible(IMAGE_D128_Q128_SMEM_BYTES as usize - 1));
        assert!(!arch.image_d128_q128_eligible(49_152));
        assert_eq!(arch.image_d128_full_symbol(), IMAGE_D128_SINGLE_PV);
        for sm in [75, 86, 89, 90, 120] {
            assert!(!DeviceArchitecture::Cuda(sm).image_d128_q128_eligible(232_448));
        }
        assert!(!DeviceArchitecture::Hip("gfx1100".into()).image_d128_q128_eligible(232_448));
        assert!(!DeviceArchitecture::Tpu("TPU v6e".into()).image_d128_q128_eligible(232_448));
    }
}
