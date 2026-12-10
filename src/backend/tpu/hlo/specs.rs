use anyhow::{Result, ensure};

/// Geometry and loop-chunking parameters of one MiniMax-H3 DiT main block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DitBlockHloSpec {
    pub rows: usize,
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub rotary_dim: usize,
    pub head_chunk: usize,
    pub q_tile: usize,
    pub k_tile: usize,
    pub ffn_chunk: usize,
    #[cfg(test)]
    pub repeat_ffn_input: bool,
    pub lora_rank: usize,
    #[cfg(test)]
    pub mask_last_key_tile: bool,
    pub adaln_pairs: usize,
    pub norm_eps: f32,
    pub qk_norm_eps: f32,
}

/// Geometry of one plain pre-norm MiniMax-H3 token refiner block (no AdaLN, no RoPE).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DitRefinerBlockHloSpec {
    pub rows: usize,
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub head_chunk: usize,
    pub lora_rank: usize,
    pub norm_eps: f32,
    pub qk_norm_eps: f32,
}

/// Geometry of standalone online-softmax Q+K-tiled BF16 bidirectional FlashAttention.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlashAttentionHloSpec {
    pub rows: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub head_chunk: usize,
    pub q_tile: usize,
    pub k_tile: usize,
    pub scale: f32,
    #[cfg(test)]
    pub mask_last_key_tile: bool,
}

/// Geometry of MiniMax-H3 video F32 `proj_in` + `audio_proj_in` pack into `[text | cond | audio | gen]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoProjInHloSpec {
    pub text_rows: usize,
    pub condition_video_rows: usize,
    pub audio_rows: usize,
    pub gen_video_rows: usize,
    pub video_patch_dim: usize,
    pub audio_dim: usize,
    pub hidden: usize,
}

/// Geometry of MiniMax-H3 video BF16 `norm_out` + dual F32 `HIGHEST` `proj_out` and `audio_proj_out`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoNormOutHeadsHloSpec {
    pub rows: usize,
    pub audio_start: usize,
    pub audio_rows: usize,
    pub gen_video_start: usize,
    pub gen_video_rows: usize,
    pub hidden: usize,
    pub video_patch_dim: usize,
    pub audio_dim: usize,
    pub timesteps: usize,
    pub row_chunk: usize,
    pub final_norm_eps: f32,
}

/// Geometry of one MiniMax-H3-Image ViT VAE decoder block (BF16 projections, F32 norms/scales/residual).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VaeBlockHloSpec {
    pub batch: usize,
    pub tokens: usize,
    pub dim: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub rotary_dim: usize,
    pub norm_eps: f32,
}

/// Geometry of one Qwen3-VL text decoder layer (causal GQA, QK-RMSNorm, interleaved mRoPE, SwiGLU).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen3VlLayerHloSpec {
    pub rows: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub head_chunk: usize,
    pub rms_norm_eps: f32,
    #[cfg(test)]
    pub causal: bool,
}

/// Geometry of BF16 `norm_out` (RMSNorm + AdaLN shift/scale + image-row slice).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DitNormOutSpec {
    pub rows: usize,
    pub text_rows: usize,
    pub hidden: usize,
    pub timesteps: usize,
    pub final_norm_eps: f32,
}

/// Geometry of Image VAE pre-projection (`post_quant_conv` + `proj_in` + register/cls append).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VaePreHloSpec {
    pub batch: usize,
    pub patches: usize,
    pub latent_channels: usize,
    pub dim: usize,
    pub registers: usize,
}

/// Geometry of Image VAE post-projection (`norm_out` F32 LayerNorm -> BF16 `proj_out`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VaePostHloSpec {
    pub batch: usize,
    pub tokens: usize,
    pub num_patches: usize,
    pub dim: usize,
    pub patch_width: usize,
    pub norm_eps: f32,
}

/// Geometry of an NCHW F32 2D convolution (`[B, C_in, H, W] * [C_out, C_in, kH, kW] + bias[C_out]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv2dHloSpec {
    pub batch: usize,
    pub in_ch: usize,
    pub out_ch: usize,
    pub in_h: usize,
    pub in_w: usize,
    pub kh: usize,
    pub kw: usize,
    pub stride: [usize; 2],
    pub pad_h: [usize; 2],
    pub pad_w: [usize; 2],
    pub lhs_dilate: [usize; 2],
    pub rhs_dilate: [usize; 2],
}

impl Conv2dHloSpec {
    /// Output spatial `[out_h, out_w]` after dilation, padding, and stride.
    pub fn out_hw(&self) -> Result<[usize; 2]> {
        ensure!(
            self.batch > 0
                && self.in_ch > 0
                && self.out_ch > 0
                && self.in_h > 0
                && self.in_w > 0
                && self.kh > 0
                && self.kw > 0
                && self.stride[0] > 0
                && self.stride[1] > 0
                && self.lhs_dilate[0] > 0
                && self.lhs_dilate[1] > 0
                && self.rhs_dilate[0] > 0
                && self.rhs_dilate[1] > 0,
            "invalid conv2d spec: {self:?}"
        );
        let eff_kh = (self.kh - 1) * self.rhs_dilate[0] + 1;
        let eff_kw = (self.kw - 1) * self.rhs_dilate[1] + 1;
        let eff_h = (self.in_h - 1) * self.lhs_dilate[0] + 1 + self.pad_h[0] + self.pad_h[1];
        let eff_w = (self.in_w - 1) * self.lhs_dilate[1] + 1 + self.pad_w[0] + self.pad_w[1];
        ensure!(
            eff_h >= eff_kh && eff_w >= eff_kw,
            "conv2d kernel ({eff_kh}x{eff_kw}) exceeds effective input ({eff_h}x{eff_w})"
        );
        Ok([
            (eff_h - eff_kh) / self.stride[0] + 1,
            (eff_w - eff_kw) / self.stride[1] + 1,
        ])
    }
}

/// Geometry of one single-frame F32 H3-Image VAE encoder ResNet block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VaeEncResnetHloSpec {
    pub batch: usize,
    pub in_ch: usize,
    pub out_ch: usize,
    pub h: usize,
    pub w: usize,
    pub groups: usize,
    pub eps: f32,
    #[cfg(test)]
    pub zero_pad: bool,
}

/// Geometry of one Qwen3-VL vision transformer block (BF16 projections, F32 2D RoPE, GELU-tanh MLP).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen3VlVisionBlockHloSpec {
    pub rows: usize,
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub head_chunk: usize,
    pub q_tile: usize,
    pub ln_eps: f32,
}

/// Geometry of one Qwen3-VL vision spatial patch merger (main pre-shuffle norm or deepstack post-shuffle norm).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen3VlVisionMergerHloSpec {
    pub patch_rows: usize,
    pub hidden: usize,
    pub merge: usize,
    pub out_hidden: usize,
    pub ln_eps: f32,
    pub postshuffle_norm: bool,
}

/// Dimensions of a 1D F32 convolution (`[B, C_in, L]` x `[C_out, C_in / G, K]` -> `[B, C_out, L_out]`).
#[derive(Clone, Copy, Debug)]
pub struct Conv1dHloSpec {
    pub batch: usize,
    pub in_ch: usize,
    pub out_ch: usize,
    pub in_len: usize,
    pub kernel: usize,
    pub stride: usize,
    pub pad_left: usize,
    pub pad_right: usize,
    pub dilation: usize,
    pub groups: usize,
    pub has_bias: bool,
}

impl Conv1dHloSpec {
    /// Returns the output temporal length after dilation, padding and stride.
    pub fn out_len(&self) -> Result<usize> {
        ensure!(
            self.batch > 0
                && self.in_ch > 0
                && self.out_ch > 0
                && self.in_len > 0
                && self.kernel > 0
                && self.stride > 0
                && self.dilation > 0
                && self.groups > 0,
            "conv1d dims must be positive: {self:?}"
        );
        ensure!(
            self.in_ch.is_multiple_of(self.groups) && self.out_ch.is_multiple_of(self.groups),
            "conv1d channels ({}, {}) not divisible by groups {}",
            self.in_ch,
            self.out_ch,
            self.groups
        );
        let eff_k = (self.kernel - 1)
            .checked_mul(self.dilation)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| anyhow::anyhow!("conv1d effective kernel overflow"))?;
        let padded = self
            .in_len
            .checked_add(self.pad_left)
            .and_then(|v| v.checked_add(self.pad_right))
            .ok_or_else(|| anyhow::anyhow!("conv1d padded length overflow"))?;
        ensure!(
            padded >= eff_k,
            "conv1d padded len {padded} < effective kernel {eff_k}"
        );
        Ok((padded - eff_k) / self.stride + 1)
    }
}

/// Dimensions of a 1D F32 transposed convolution (`[B, C_in, L]` x `[C_in, C_out / G, K]` -> `[B, C_out, L_out]`).
#[derive(Clone, Copy, Debug)]
pub struct ConvTranspose1dHloSpec {
    pub batch: usize,
    pub in_ch: usize,
    pub out_ch: usize,
    pub in_len: usize,
    pub kernel: usize,
    pub stride: usize,
    pub pad: usize,
    pub groups: usize,
    pub has_bias: bool,
    pub reverse_kernel: bool,
}

impl ConvTranspose1dHloSpec {
    /// Returns `(conv_pad, out_len)` where `conv_pad = kernel - 1 - pad`.
    pub fn geometry(&self) -> Result<(usize, usize)> {
        ensure!(
            self.batch > 0
                && self.in_ch > 0
                && self.out_ch > 0
                && self.in_len > 0
                && self.kernel > 0
                && self.stride > 0
                && self.groups > 0,
            "conv_transpose1d dims must be positive: {self:?}"
        );
        ensure!(
            self.in_ch.is_multiple_of(self.groups) && self.out_ch.is_multiple_of(self.groups),
            "conv_transpose1d channels ({}, {}) not divisible by groups {}",
            self.in_ch,
            self.out_ch,
            self.groups
        );
        let conv_pad = (self.kernel - 1).checked_sub(self.pad).ok_or_else(|| {
            anyhow::anyhow!(
                "conv_transpose1d pad {} exceeds kernel - 1 ({})",
                self.pad,
                self.kernel - 1
            )
        })?;
        let span = (self.in_len - 1)
            .checked_mul(self.stride)
            .and_then(|v| v.checked_add(self.kernel))
            .ok_or_else(|| anyhow::anyhow!("conv_transpose1d output length overflow"))?;
        let out_len = span
            .checked_sub(2 * self.pad)
            .filter(|&v| v > 0)
            .ok_or_else(|| anyhow::anyhow!("conv_transpose1d output length non-positive"))?;
        Ok((conv_pad, out_len))
    }
}

/// Dimensions of one BigVGAN Audio VAE upsample level (`ConvTranspose1d` + 3 parallel `AMPBlock1` branches).
#[derive(Clone, Copy, Debug)]
pub struct AudioVaeLevelHloSpec {
    pub batch: usize,
    pub in_ch: usize,
    pub out_ch: usize,
    pub in_len: usize,
    pub up_kernel: usize,
    pub up_stride: usize,
    pub resblock_kernels: [usize; 3],
    pub resblock_dilations: [usize; 3],
    #[cfg(test)]
    pub alias_free: bool,
}

/// Geometry of a Q+K-tiled Qwen3-VL text layer with fused QKV, fused gate+up, and native GQA.
#[derive(Clone, Copy, Debug)]
pub struct Qwen3VlTiledLayerHloSpec {
    pub rows: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub kv_head_chunk: usize,
    pub q_tile: usize,
    pub k_tile: usize,
    pub rms_norm_eps: f32,
    pub causal: bool,
}

/// Geometry of a Q+K-tiled DiT token refiner block with fused QKV and optional online LoRA.
#[derive(Clone, Copy, Debug)]
pub struct DitRefinerTiledHloSpec {
    pub rows: usize,
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub head_chunk: usize,
    pub q_tile: usize,
    pub k_tile: usize,
    pub lora_rank: usize,
    pub norm_eps: f32,
    pub qk_norm_eps: f32,
}

#[derive(Clone, Copy)]
pub(super) struct TiledSdpaSpec {
    pub(super) rows: usize,
    pub(super) kv_heads: usize,
    pub(super) group: usize,
    pub(super) head_dim: usize,
    pub(super) kv_chunk: usize,
    pub(super) q_tile: usize,
    pub(super) k_tile: usize,
    pub(super) causal: bool,
}
