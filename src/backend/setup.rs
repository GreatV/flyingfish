mod device;
mod host_memory;
mod selection;

#[cfg(test)]
use crate::model_spec::config::Config;
#[cfg(test)]
use anyhow::Result;

#[cfg(feature = "cuda")]
pub(crate) use device::Hopper;
#[cfg(any(test, feature = "cuda"))]
pub(crate) use device::cuda_dense_fp32_accumulate_ops;
#[cfg(any(test, feature = "cuda", feature = "rocm"))]
pub(crate) use device::memory_bytes_per_second;
#[cfg(any(test, feature = "cuda"))]
pub(crate) use device::unified_pool_from;
pub use device::{DeviceArchitecture, DeviceInfo};
#[cfg(any(test, feature = "rocm"))]
pub(crate) use device::{apu_pool_from, apu_pool_memory};
#[cfg(feature = "cuda")]
pub(crate) use host_memory::memory_available;
#[cfg(test)]
pub(crate) use host_memory::resident_headroom;
pub use host_memory::{host_memory, host_total};
pub use selection::{
    ATTENTION_CAPACITIES, ATTENTION_LENGTHS, AttentionPlan, CacheKey, LinearChoice, LinearImpl,
    LinearShape, LtAlgorithm, MultiImpl, MultiPlan, MultiShape, Selection, Setup, attention_bucket,
    attention_chunks, attention_lengths, check_decode_attention_shape,
};

#[cfg(test)]
mod tests;
