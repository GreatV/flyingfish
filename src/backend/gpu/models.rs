pub(in crate::backend::gpu) mod audio;
#[cfg(feature = "cuda")]
pub mod breeze;
#[cfg(feature = "cuda")]
pub mod canary;
#[cfg(feature = "cuda")]
pub mod diarization;
#[cfg(feature = "cuda")]
pub mod eou;
#[cfg(feature = "cuda")]
pub mod magi2;
pub mod minimax_h3;
#[cfg(feature = "cuda")]
pub mod multitalker;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub mod music3;
#[cfg(feature = "cuda")]
pub(crate) mod nemotron;
#[cfg(feature = "cuda")]
pub mod parakeet;
#[cfg(feature = "cuda")]
pub mod pixal3d;
#[cfg(feature = "cuda")]
pub(crate) mod rnnt;
pub(crate) mod sophon;
#[cfg(feature = "cuda")]
pub mod trellis2;
pub mod vision;
