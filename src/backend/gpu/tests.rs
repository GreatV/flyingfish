#[cfg(any(feature = "cuda", feature = "rocm"))]
mod branch_gelu;
#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "rocm")]
#[path = "tests/gemma4_ops/decode.rs"]
mod gemma4_decode;
#[cfg(feature = "cuda")]
mod gemma4_ops;
mod gpu_ops;
#[cfg(feature = "cuda")]
mod kv_cache;
#[cfg(feature = "cuda")]
mod q38;
#[cfg(feature = "rocm")]
mod rocm_m0;
#[cfg(feature = "cuda")]
mod vec_kernel;
