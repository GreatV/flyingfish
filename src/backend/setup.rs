mod device;
mod host_memory;
mod selection;

#[cfg(test)]
use crate::model_spec::config::Config;
#[cfg(test)]
use anyhow::Result;
#[cfg(test)]
use device::{DECODER_F32_NARROW_BF16, DECODER_F32_NARROW_FP16};

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) use device::CONDITIONER_D128;
#[cfg(feature = "cuda")]
pub(crate) use device::IMAGE_D128_Q128_THREADS;
#[cfg(feature = "cuda")]
pub(crate) use device::IMAGE_D128_Q128_TILE;
#[cfg(any(test, feature = "cuda"))]
pub(crate) use device::cuda_dense_fp32_accumulate_ops;
#[cfg(any(test, feature = "cuda", feature = "rocm", feature = "tpu"))]
pub(crate) use device::decoder_weight_is_raw_f32;
#[cfg(any(test, feature = "cuda"))]
pub(crate) use device::memory_bytes_per_second;
#[cfg(any(test, feature = "cuda"))]
pub(crate) use device::unified_pool_from;
#[cfg(any(test, feature = "cuda", feature = "rocm"))]
pub(crate) use device::{DecoderNarrow, IMAGE_D128_RESIDUAL, VAE_D64_WINDOWS};
pub use device::{DeviceArchitecture, DeviceInfo};
#[cfg(feature = "cuda")]
pub(crate) use device::{
    Hopper, IMAGE_D128_SINGLE_PV_Q128, SM90_D64_SMEM_BYTES, SM90_D64_WINDOWS_SINGLE_PV,
    SM90_D128_BIDIR, SM90_D128_CAUSAL, SM90_D128_PREFIX, SM90_D128_SINGLE_PV, SM90_D128_SMEM_BYTES,
    SM90_D128_WINDOW, SM90_D256_BIDIR, SM90_D256_CAUSAL, SM90_D256_SMEM_BYTES, SM90_D256_SYMMETRIC,
    SM90_D256_WINDOW, SM90_D512_BIDIR, SM90_D512_CAUSAL, SM90_D512_SMEM_BYTES, lt_compute_operand,
};
#[cfg(any(test, feature = "cuda"))]
pub(crate) use device::{
    IMAGE_D128_Q128_SMEM_BYTES, IMAGE_D128_SINGLE_PV, LtOperand, VAE_D64_SINGLE_PV,
    VAE_D64_SINGLE_PV_Q128,
};
#[cfg(any(test, feature = "rocm"))]
pub(crate) use device::{apu_pool_from, apu_pool_memory};
#[cfg(feature = "cuda")]
pub(crate) use host_memory::memory_available;
pub use host_memory::{host_memory, host_total};
pub use selection::{
    ATTENTION_CAPACITIES, ATTENTION_LENGTHS, AttentionPlan, CacheKey, LinearChoice, LinearImpl,
    LinearShape, LtAlgorithm, MultiImpl, MultiPlan, MultiShape, Selection, Setup, attention_bucket,
    attention_chunks, attention_lengths, check_decode_attention_shape,
};

#[cfg(test)]
mod tests;
