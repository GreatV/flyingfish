use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};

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
        // GB10: 1024 a SM clock. The DGX Spark user guide gives up to 1000 TOPS at FP4 with
        // sparsity; over 48 SMs at 2418 MHz that is 8616 a SM clock, the 8192 step: FP4 sparse
        // 8192, FP4 dense 4096, FP8 dense 2048, BF16 dense 1024.
        (121, _) => Ok(1024),
        (75 | 86 | 87 | 89 | 120, _) => Ok(512),
        (80, _) => Ok(2048),
        (90 | 100, _) => Ok(4096),
        _ => bail!("no tensor-core rate defined for device architecture {sm} (int8=false)"),
    }
}

/// Bytes a second of a CUDA device's memory: twice the reported clock times the bus width, since
/// a discrete card reports half its data rate (RTX 4090: 10501 MHz on 384 bits is 1008 GB/s). A
/// unified pool reports the data rate itself (GB10: 8533 MHz on 256 bits is 273 GB/s).
#[cfg(any(test, feature = "cuda"))]
pub(crate) fn memory_bytes_per_second(
    (clock_khz, bus_bits): (i32, i32),
    unified_pool: bool,
) -> Result<f64> {
    ensure!(
        clock_khz > 0 && bus_bits > 0,
        "invalid CUDA memory clock={clock_khz} kHz bus={bus_bits} bits"
    );
    let data_rate = if unified_pool { 1.0 } else { 2.0 };
    Ok(data_rate * (f64::from(clock_khz) * 1000.0) * (f64::from(bus_bits) / 8.0))
}

/// One memory pool of host and device: an integrated device that reaches pageable memory through
/// the host page tables, with a device total equal to the host's `MemTotal` within a sixteenth.
#[cfg(any(test, feature = "cuda"))]
pub(crate) fn unified_pool_from(
    (integrated, pageable_access, host_page_tables): (bool, bool, bool),
    (device_total, host_total): (u64, u64),
) -> Result<bool> {
    if !integrated {
        return Ok(false);
    }
    ensure!(
        pageable_access && host_page_tables,
        "integrated device without pageable access through the host page tables: PAGEABLE_MEMORY_ACCESS={pageable_access} PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES={host_page_tables}"
    );
    ensure!(
        device_total.abs_diff(host_total) <= device_total.max(host_total) / 16,
        "integrated device whose memory is not the host's: device total {device_total} B, host MemTotal {host_total} B"
    );
    Ok(true)
}

/// One memory pool of host and device on an integrated HIP device: the device reaches host memory through
/// registration, and its pool is never larger than the host's memory.
#[cfg(any(test, feature = "rocm"))]
pub(crate) fn apu_pool_from(
    (integrated, host_register): (i32, i32),
    (pool_total, host_total): (u64, u64),
) -> Result<bool> {
    if integrated == 0 {
        return Ok(false);
    }
    ensure!(
        host_register != 0,
        "integrated HIP device without host memory registration"
    );
    ensure!(
        pool_total <= host_total,
        "integrated HIP device with a pool of {pool_total} B above host MemTotal {host_total} B"
    );
    Ok(true)
}

/// The one pool of an integrated HIP device: the bytes the device reaches now lie within the free part of its
/// pool and within the host's available memory, and the pool's total is what hipMemGetInfo reports.
#[cfg(any(test, feature = "rocm"))]
pub(crate) fn apu_pool_memory(
    (pool_free, pool_total): (usize, usize),
    (host_available, host_total): (u64, u64),
) -> Result<(usize, usize, usize)> {
    let host_total = usize::try_from(host_total)?;
    let host_available = usize::try_from(host_available)?.min(host_total);
    ensure!(
        pool_free <= pool_total && pool_total <= host_total,
        "invalid HIP pool sample: free={pool_free} total={pool_total} host MemTotal {host_total}"
    );
    Ok((pool_free.min(host_available), pool_total, 0))
}

impl DeviceInfo {
    pub fn derived_min_blocks(&self, target_blocks: usize, total_shared_bytes: usize) -> usize {
        if target_blocks == 0 {
            return 0;
        }
        if total_shared_bytes == 0 {
            return target_blocks;
        }
        (self.sm_shared_bytes / total_shared_bytes).min(target_blocks)
    }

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
            // GB10: 2048, the FP8 dense step of the ladder above, as every architecture of this arm.
            (DeviceArchitecture::Cuda(75 | 86 | 87 | 89 | 120 | 121), true) => 2048,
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
    #[cfg(feature = "cuda")]
    F32,
    F16,
    Bf16,
}

#[cfg(feature = "cuda")]
pub(crate) const fn lt_compute_operand() -> LtOperand {
    LtOperand::F32
}

#[cfg(any(test, feature = "cuda", feature = "rocm"))]
pub(crate) const IMAGE_D128_RESIDUAL: &str = "attention_prefill_d128_bidirectional";
#[cfg(any(test, feature = "cuda"))]
pub(crate) const IMAGE_D128_SINGLE_PV: &str = "attention_prefill_d128_bidirectional_single_pv";
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) const CONDITIONER_D128: &str = "attention_prefill_d128";
#[cfg(any(test, feature = "cuda", feature = "rocm"))]
pub(crate) const VAE_D64_WINDOWS: &str = "attention_prefill_d64_bidirectional_windows";
#[cfg(any(test, feature = "cuda"))]
pub(crate) const VAE_D64_SINGLE_PV: &str = "attention_prefill_d64_bidirectional_windows_single_pv";
#[cfg(any(test, feature = "cuda"))]
pub(crate) const VAE_D64_SINGLE_PV_Q128: &str =
    "attention_prefill_d64_bidirectional_windows_single_pv_q128";
#[cfg(feature = "cuda")]
pub(crate) const SM90_D128_SINGLE_PV: &str = "attention_sm90_d128_bidir_single_pv";
#[cfg(feature = "cuda")]
pub(crate) const SM90_D128_CAUSAL: &str = "attention_sm90_d128_causal";
#[cfg(feature = "cuda")]
pub(crate) const SM90_D128_BIDIR: &str = "attention_sm90_d128_bidir";
#[cfg(feature = "cuda")]
pub(crate) const SM90_D128_PREFIX: &str = "attention_sm90_d128_prefix";
#[cfg(feature = "cuda")]
pub(crate) const SM90_D128_WINDOW: &str = "attention_sm90_d128_window";
#[cfg(feature = "cuda")]
pub(crate) const SM90_D256_CAUSAL: &str = "attention_sm90_d256_causal";
#[cfg(feature = "cuda")]
pub(crate) const SM90_D256_BIDIR: &str = "attention_sm90_d256_bidir";
#[cfg(feature = "cuda")]
pub(crate) const SM90_D256_WINDOW: &str = "attention_sm90_d256_window";
#[cfg(feature = "cuda")]
pub(crate) const SM90_D256_SYMMETRIC: &str = "attention_sm90_d256_symmetric";
#[cfg(feature = "cuda")]
pub(crate) const SM90_D512_CAUSAL: &str = "attention_sm90_d512_causal";
#[cfg(feature = "cuda")]
pub(crate) const SM90_D512_BIDIR: &str = "attention_sm90_d512_bidir";
#[cfg(feature = "cuda")]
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
pub(crate) const IMAGE_D128_Q128_THREADS: u32 = 128;
/// The Q tile (128 rows), the K and V tiles (64 keys each) of D=128 BF16, then four F32 row peaks a
/// thread.
#[cfg(any(test, feature = "cuda"))]
pub(crate) const IMAGE_D128_Q128_SMEM_BYTES: u32 =
    (128 + 64 + 64) * 128 * 2 + IMAGE_D128_Q128_THREADS * 4 * 4;
#[cfg(feature = "cuda")]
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

#[cfg(any(test, feature = "cuda", feature = "rocm"))]
impl DeviceArchitecture {
    pub(crate) fn sm12x_family(&self) -> bool {
        matches!(self, Self::Cuda(120 | 121))
    }
    /// Published BF16 weights store and compute as FP16 below sm80; sm80+ and HIP keep BF16.
    pub(crate) fn fp16_stored_half(&self) -> bool {
        matches!(self, Self::Cuda(sm) if *sm < 80)
    }

    /// Turing (`sm_75`) CUDA tensor-core FP16-only path.
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn is_sm75(&self) -> bool {
        matches!(self, Self::Cuda(75))
    }

    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn published_bf16_lt(&self) -> LtOperand {
        if self.fp16_stored_half() {
            LtOperand::F16
        } else {
            LtOperand::Bf16
        }
    }

    #[cfg(feature = "cuda")]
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
        if (matches!(self, Self::Cuda(80)) || self.sm12x_family())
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

    // BQ=128 (32 Q rows/warp, 67584 B SMEM) single-PV D128 prefill for sm_80.
    #[cfg(any(test, feature = "cuda"))]
    pub(crate) fn image_d128_q128_eligible(&self, optin_shared_bytes: usize) -> bool {
        matches!(self, Self::Cuda(80)) && optin_shared_bytes >= IMAGE_D128_Q128_SMEM_BYTES as usize
    }
}
