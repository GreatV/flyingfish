#[cfg(feature = "cuda")]
pub(crate) mod clef_flash;
pub(crate) mod deepseek;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(super) mod diffusion;
#[cfg(feature = "cuda")]
pub mod haru;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(in crate::backend::gpu::engine) mod loopvl;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(super) mod mtp;
pub(super) mod qwen;
