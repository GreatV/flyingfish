use super::DeviceInfo;
use crate::model_spec::config::Config;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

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
