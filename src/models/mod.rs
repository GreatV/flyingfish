#[cfg(any(feature = "cuda", test))]
pub mod breeze;
pub mod canary;
pub mod diarization;
pub mod dspark;
pub mod engram;
pub mod eou;
pub mod haru;
pub mod magi2;
pub mod minimax_h3;
pub mod multitalker;
pub mod music3;
pub mod nemotron;
pub mod parakeet;
pub mod pixal3d;
pub mod sophon;
mod speech_config;
