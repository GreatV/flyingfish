pub(in crate::backend::cuda) mod audio;
#[cfg(feature = "cuda")]
pub mod breeze;
#[cfg(feature = "cuda")]
pub mod canary;
#[cfg(feature = "cuda")]
pub(crate) mod clef_flash;
pub(crate) mod deepseek;
#[cfg(feature = "cuda")]
pub mod diarization;
#[cfg(feature = "cuda")]
pub(super) mod diffusion;
#[cfg(feature = "cuda")]
pub mod eou;
#[cfg(feature = "cuda")]
pub mod haru;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(in crate::backend::cuda::engine) mod loopvl;
#[cfg(feature = "cuda")]
pub mod magi2;
pub mod minimax_h3;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(super) mod mtp;
#[cfg(feature = "cuda")]
pub mod multitalker;
#[cfg(feature = "cuda")]
pub mod music3;
#[cfg(feature = "cuda")]
pub(crate) mod nemotron;
#[cfg(feature = "cuda")]
pub mod parakeet;
#[cfg(feature = "cuda")]
pub mod pixal3d;
pub(super) mod qwen;
#[cfg(feature = "cuda")]
pub(crate) mod rnnt;
pub(crate) mod sophon;
#[cfg(feature = "cuda")]
pub mod trellis2;
pub mod vision;
