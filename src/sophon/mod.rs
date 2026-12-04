//! Sophon-Realtime-32B header contract, DuplexJev config arm, one-layer audio forward, audio stack, and one thinker layer.
//! Safetensors census reads stop after the JSON header. Tensor copies read one span.

mod audio;
mod audio_cuda;
mod audio_stack;
mod census;
mod contract;
mod dequant;
mod header;
mod published_config;
mod published_tree;
mod thinker_config;
mod thinker_layer;
mod tree_files;

pub use audio::{
    AudioActivation, AudioEncoderLayer, AudioProjector, AudioSpec, ENCODER_BF16_F32_MAX_ABS,
    PROJECTOR_BF16_F32_MAX_ABS, read_audio_spec,
};
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use audio_cuda::forward_audio_chunk;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) use audio_cuda::{decode_stored_half, expect_stack, narrow_audio};
pub use audio_stack::{AUDIO_STACK_BF16_F32_MAX_ABS, AudioStack};
pub use contract::reject_flash_encoder_names;
pub use dequant::channel_weight_bf16;
pub use header::{Census, HeaderDtype, SafetensorsHeader, TensorHeader, read_safetensors_header};
pub(crate) use header::{CopiedTensor, MappedSafetensors, copied_bf16};
pub use published_tree::check_published_tree;
pub use thinker_config::{ThinkerArm, read_thinker};
pub use thinker_layer::{THINKER_LAYER0_BF16_F32_MAX_ABS, ThinkerLayer};

#[cfg(test)]
mod tests;
