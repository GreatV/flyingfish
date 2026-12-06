//! Pure-Rust StableHLO MLIR text emitter for TPU execution via PJRT.
#[path = "hlo_attention.rs"]
mod attention;
#[path = "hlo_h3_audio_vae.rs"]
mod h3_audio_vae;
#[path = "hlo_h3_dit.rs"]
mod h3_dit;
#[path = "hlo_h3_refiner.rs"]
mod h3_refiner;
#[path = "hlo_h3_vae.rs"]
mod h3_vae;
#[path = "hlo_ops.rs"]
mod ops;
#[path = "hlo_qwen3_vl_text.rs"]
mod qwen3_vl_text;
#[path = "hlo_qwen3_vl_vision.rs"]
mod qwen3_vl_vision;
#[path = "hlo_specs.rs"]
mod specs;

pub use attention::emit_bf16_flash_attention;
use attention::{
    push_bidirectional_chunked_attention, push_fused_qkv_bf16, push_qk_tiled_attention,
    push_tiled_online_sdpa,
};
#[cfg(test)]
pub(crate) use h3_audio_vae::{emit_activation1d_f32, emit_h3_audio_vae_post_with_control};
pub use h3_audio_vae::{
    emit_conv_transpose1d_f32, emit_conv1d_f32, emit_h3_audio_vae_level, emit_h3_audio_vae_post,
    emit_h3_audio_vae_pre, emit_sine_f32, emit_snake_beta_f32, push_activation1d_f32,
    push_clamp_f32, push_conv_transpose1d_f32, push_conv1d_f32, push_replicate_pad1d_f32,
    push_snake_beta_f32,
};
pub use h3_dit::{
    emit_h3_dit_block, emit_h3_dit_block_fused_qkv, emit_h3_dit_block_segmented,
    emit_h3_dit_context_embedder, emit_h3_dit_proj_in_pack,
};
pub use h3_refiner::{
    emit_h3_dit_norm_out, emit_h3_dit_norm_out_pdd_proj_out, emit_h3_dit_pdd_proj_out,
    emit_h3_dit_refiner_block, emit_h3_dit_refiner_block_tiled, emit_h3_video_norm_out_heads,
    emit_h3_video_proj_in_pack,
};
pub use h3_vae::{
    emit_h3_image_vae_block, emit_h3_image_vae_post, emit_h3_image_vae_pre,
    emit_h3_vae_block_qtiled, emit_h3_vae_enc_conv_in, emit_h3_vae_enc_downsample,
    emit_h3_vae_enc_out_head, emit_h3_vae_enc_resnet,
};
#[cfg(test)]
pub(crate) use h3_vae::{
    emit_h3_vae_enc_conv_in_with_pad, emit_h3_vae_enc_downsample_with_pad,
    emit_h3_vae_enc_out_head_with_pad,
};
pub(super) use h3_vae::{
    push_batched_biased_bf16_linear, push_rope_4d, push_vae_qk_rms_norm_4d,
    push_vae_rms_norm_f32_to_bf16,
};
pub use ops::{
    emit_bf16_adaln_proj, emit_bf16_add_2d, emit_bf16_attention, emit_bf16_biased_linear_add,
    emit_bf16_gelu_exact, emit_bf16_gelu_tanh, emit_bf16_lora_branch, emit_bf16_matmul,
    emit_bf16_rms_norm, emit_f32_conv2d,
};
pub(super) use ops::{
    f32_hex, push_bf16_biased_linear_2d, push_bf16_layer_norm_2d, push_f32_conv2d,
    push_f32_gelu_tanh, push_full_rope_3d_f32, push_reflect_pad_2d,
};
use ops::{
    push_bf16_linear, push_f32_gelu_exact, push_full_rope_3d, push_rms_norm_bf16, push_swiglu_act,
};
pub use qwen3_vl_text::{emit_qwen3_vl_text_layer, emit_qwen3_vl_text_layer_tiled};
pub use qwen3_vl_vision::{emit_qwen3_vl_vision_block, emit_qwen3_vl_vision_merger};
use specs::TiledSdpaSpec;
pub use specs::{
    AudioVaeLevelHloSpec, Conv1dHloSpec, Conv2dHloSpec, ConvTranspose1dHloSpec, DitBlockHloSpec,
    DitNormOutSpec, DitRefinerBlockHloSpec, DitRefinerTiledHloSpec, FlashAttentionHloSpec,
    Qwen3VlLayerHloSpec, Qwen3VlTiledLayerHloSpec, Qwen3VlVisionBlockHloSpec,
    Qwen3VlVisionMergerHloSpec, VaeBlockHloSpec, VaeEncResnetHloSpec, VaePostHloSpec,
    VaePreHloSpec, VideoNormOutHeadsHloSpec, VideoProjInHloSpec,
};

#[cfg(test)]
#[path = "hlo_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "hlo_track_b_ops_tests.rs"]
mod track_b_ops_tests;

#[cfg(test)]
#[path = "hlo_v6e_tiled_tests.rs"]
mod v6e_tiled_tests;
