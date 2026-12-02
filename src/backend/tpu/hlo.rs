//! Pure-Rust StableHLO MLIR text emitter for TPU execution via PJRT.

use anyhow::{Result, ensure};
use std::fmt::Write;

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

/// Emits `Y[M, N] = bf16(f32_acc(X[M, K] @ W[N, K]^T))` using BF16 MXU `dot_general`.
pub fn emit_bf16_matmul(m: usize, k: usize, n: usize) -> Result<String> {
    ensure!(
        m > 0 && k > 0 && n > 0,
        "matmul dims must be positive: ({m}, {k}, {n})"
    );
    Ok(format!(
        "\
module @ff_bf16_matmul {{
  func.func public @main(%x: tensor<{m}x{k}xbf16>, %w: tensor<{n}x{k}xbf16>) -> tensor<{m}x{n}xbf16> {{
    %acc = stablehlo.dot_general %x, %w, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{m}x{k}xbf16>, tensor<{n}x{k}xbf16>) -> tensor<{m}x{n}xf32>
    %out = stablehlo.convert %acc : (tensor<{m}x{n}xf32>) -> tensor<{m}x{n}xbf16>
    func.return %out : tensor<{m}x{n}xbf16>
  }}
}}
"
    ))
}

/// Emits `Y[T, N] = bf16(f32_acc(X[T, K] @ W[N, K]^T) + f32(bias[N]))` for setup-time AdaLN projections.
pub fn emit_bf16_adaln_proj(timesteps: usize, time_dim: usize, out_dim: usize) -> Result<String> {
    ensure!(
        timesteps > 0 && time_dim > 0 && out_dim > 0,
        "adaln_proj dims must be positive: ({timesteps}, {time_dim}, {out_dim})"
    );
    Ok(format!(
        "\
module @ff_bf16_adaln_proj {{
  func.func public @main(%x: tensor<{timesteps}x{time_dim}xbf16>, %w: tensor<{out_dim}x{time_dim}xbf16>, %b: tensor<{out_dim}xbf16>) -> tensor<{timesteps}x{out_dim}xbf16> {{
    %acc = stablehlo.dot_general %x, %w, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{timesteps}x{time_dim}xbf16>, tensor<{out_dim}x{time_dim}xbf16>) -> tensor<{timesteps}x{out_dim}xf32>
    %b_f32 = stablehlo.convert %b : (tensor<{out_dim}xbf16>) -> tensor<{out_dim}xf32>
    %b_b = stablehlo.broadcast_in_dim %b_f32, dims = [1] : (tensor<{out_dim}xf32>) -> tensor<{timesteps}x{out_dim}xf32>
    %sum = stablehlo.add %acc, %b_b : tensor<{timesteps}x{out_dim}xf32>
    %out = stablehlo.convert %sum : (tensor<{timesteps}x{out_dim}xf32>) -> tensor<{timesteps}x{out_dim}xbf16>
    func.return %out : tensor<{timesteps}x{out_dim}xbf16>
  }}
}}
"
    ))
}

/// Emits bidirectional BF16 self-attention on packed `[R, H, D]` tensors with F32 softmax
/// and BF16 probability-plane `P @ V` accumulation.
pub fn emit_bf16_attention(
    rows: usize,
    heads: usize,
    head_dim: usize,
    scale: f32,
) -> Result<String> {
    ensure!(
        rows > 0 && heads > 0 && head_dim > 0,
        "attention dims must be positive: ({rows}, {heads}, {head_dim})"
    );
    ensure!(
        scale.is_finite() && scale > 0.0,
        "attention scale must be finite positive: {scale}"
    );
    let scale_hex = f32_hex(scale);
    Ok(format!(
        "\
module @ff_bf16_attention {{
  func.func public @main(%q: tensor<{rows}x{heads}x{head_dim}xbf16>, %k: tensor<{rows}x{heads}x{head_dim}xbf16>, %v: tensor<{rows}x{heads}x{head_dim}xbf16>) -> tensor<{rows}x{heads}x{head_dim}xbf16> {{
    %qk = stablehlo.dot_general %q, %k, batching_dims = [1] x [1], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<{rows}x{heads}x{head_dim}xbf16>, tensor<{rows}x{heads}x{head_dim}xbf16>) -> tensor<{heads}x{rows}x{rows}xf32>
    %scale = stablehlo.constant dense<{scale_hex}> : tensor<{heads}x{rows}x{rows}xf32>
    %scores = stablehlo.multiply %qk, %scale : tensor<{heads}x{rows}x{rows}xf32>
    %neg_inf = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %max = \"stablehlo.reduce\"(%scores, %neg_inf) ({{
      ^bb0(%a: tensor<f32>, %b: tensor<f32>):
        %m = stablehlo.maximum %a, %b : tensor<f32>
        stablehlo.return %m : tensor<f32>
    }}) {{dimensions = array<i64: 2>}} : (tensor<{heads}x{rows}x{rows}xf32>, tensor<f32>) -> tensor<{heads}x{rows}xf32>
    %max_b = stablehlo.broadcast_in_dim %max, dims = [0, 1] : (tensor<{heads}x{rows}xf32>) -> tensor<{heads}x{rows}x{rows}xf32>
    %shifted = stablehlo.subtract %scores, %max_b : tensor<{heads}x{rows}x{rows}xf32>
    %exp = stablehlo.exponential %shifted : tensor<{heads}x{rows}x{rows}xf32>
    %zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %sum = \"stablehlo.reduce\"(%exp, %zero) ({{
      ^bb0(%a: tensor<f32>, %b: tensor<f32>):
        %s = stablehlo.add %a, %b : tensor<f32>
        stablehlo.return %s : tensor<f32>
    }}) {{dimensions = array<i64: 2>}} : (tensor<{heads}x{rows}x{rows}xf32>, tensor<f32>) -> tensor<{heads}x{rows}xf32>
    %sum_b = stablehlo.broadcast_in_dim %sum, dims = [0, 1] : (tensor<{heads}x{rows}xf32>) -> tensor<{heads}x{rows}x{rows}xf32>
    %probs_f32 = stablehlo.divide %exp, %sum_b : tensor<{heads}x{rows}x{rows}xf32>
    %probs = stablehlo.convert %probs_f32 : (tensor<{heads}x{rows}x{rows}xf32>) -> tensor<{heads}x{rows}x{rows}xbf16>
    %pv = stablehlo.dot_general %probs, %v, batching_dims = [0] x [1], contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<{heads}x{rows}x{rows}xbf16>, tensor<{rows}x{heads}x{head_dim}xbf16>) -> tensor<{heads}x{rows}x{head_dim}xf32>
    %trans = stablehlo.transpose %pv, dims = [1, 0, 2] : (tensor<{heads}x{rows}x{head_dim}xf32>) -> tensor<{rows}x{heads}x{head_dim}xf32>
    %out = stablehlo.convert %trans : (tensor<{rows}x{heads}x{head_dim}xf32>) -> tensor<{rows}x{heads}x{head_dim}xbf16>
    func.return %out : tensor<{rows}x{heads}x{head_dim}xbf16>
  }}
}}
"
    ))
}

/// Emits standalone BF16 LoRA residual branch: `bf16(lora_scale * f32_acc(bf16(f32_acc(X @ A^T)) @ B^T))`.
pub fn emit_bf16_lora_branch(
    rows: usize,
    in_dim: usize,
    rank: usize,
    out_dim: usize,
) -> Result<String> {
    ensure!(
        rows > 0 && in_dim > 0 && rank > 0 && out_dim > 0,
        "lora_branch dims must be positive: ({rows}, {in_dim}, {rank}, {out_dim})"
    );
    Ok(format!(
        "\
module @ff_bf16_lora_branch {{
  func.func public @main(
    %x: tensor<{rows}x{in_dim}xbf16>,
    %wa: tensor<{rank}x{in_dim}xbf16>,
    %wb: tensor<{out_dim}x{rank}xbf16>,
    %lora_scale: tensor<1xf32>
  ) -> tensor<{rows}x{out_dim}xbf16> {{
    %la_f32 = stablehlo.dot_general %x, %wa, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{rows}x{in_dim}xbf16>, tensor<{rank}x{in_dim}xbf16>) -> tensor<{rows}x{rank}xf32>
    %la = stablehlo.convert %la_f32 : (tensor<{rows}x{rank}xf32>) -> tensor<{rows}x{rank}xbf16>
    %lb_f32 = stablehlo.dot_general %la, %wb, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{rows}x{rank}xbf16>, tensor<{out_dim}x{rank}xbf16>) -> tensor<{rows}x{out_dim}xf32>
    %ls_s = stablehlo.reshape %lora_scale : (tensor<1xf32>) -> tensor<f32>
    %ls = stablehlo.broadcast_in_dim %ls_s, dims = [] : (tensor<f32>) -> tensor<{rows}x{out_dim}xf32>
    %scaled = stablehlo.multiply %lb_f32, %ls : tensor<{rows}x{out_dim}xf32>
    %out = stablehlo.convert %scaled : (tensor<{rows}x{out_dim}xf32>) -> tensor<{rows}x{out_dim}xbf16>
    func.return %out : tensor<{rows}x{out_dim}xbf16>
  }}
}}
"
    ))
}

/// Emits standalone bidirectional BF16 FlashAttention with online-softmax Q+K tiling on `[R, H, D]`.
pub fn emit_bf16_flash_attention(spec: &FlashAttentionHloSpec) -> Result<String> {
    let r = spec.rows;
    let h = spec.heads;
    let hd = spec.head_dim;
    let hc = spec.head_chunk;
    ensure!(
        r > 0 && h > 0 && hd > 0 && hc > 0 && h.is_multiple_of(hc),
        "flash attention dims invalid: {spec:?}"
    );
    ensure!(
        spec.q_tile > 0 && spec.q_tile < r && spec.k_tile > 0 && spec.k_tile < r,
        "flash attention requires 0 < q_tile, k_tile < rows: {spec:?}"
    );
    ensure!(
        spec.scale.is_finite() && spec.scale > 0.0,
        "flash attention scale invalid: {}",
        spec.scale
    );
    let chunks = h / hc;
    let chunk_ty = format!("tensor<{chunks}x{hc}x{r}x{hd}xbf16>");
    let scale_hex = f32_hex(spec.scale);
    let mut out = String::with_capacity(12_288);
    writeln!(
        out,
        "module @ff_bf16_flash_attention {{
  func.func public @main(
    %q_rot: tensor<{r}x{h}x{hd}xbf16>,
    %k_rot: tensor<{r}x{h}x{hd}xbf16>,
    %v_3d: tensor<{r}x{h}x{hd}xbf16>
  ) -> tensor<{r}x{h}x{hd}xbf16> {{
    %f32_zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %bf16_zero_s = stablehlo.convert %f32_zero : (tensor<f32>) -> tensor<bf16>"
    )?;
    let attn_res = push_qk_tiled_attention(&mut out, *spec, &scale_hex)?;
    writeln!(
        out,
        "    %attn_t = stablehlo.transpose {attn_res}, dims = [2, 0, 1, 3] : ({chunk_ty}) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>
    %out = stablehlo.reshape %attn_t : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> tensor<{r}x{h}x{hd}xbf16>
    func.return %out : tensor<{r}x{h}x{hd}xbf16>
  }}
}}"
    )?;
    Ok(out)
}

/// Emits one MiniMax-H3 DiT main block in published BF16 precision:
/// RMSNorm1 -> AdaLN modulate -> Q/K/V -> QK-RMSNorm -> 3D RoPE -> head-chunked bidirectional SDPA
/// -> to_out -> AdaLN gated residual -> RMSNorm2 -> AdaLN modulate -> SwiGLU FFN -> AdaLN gated residual.
pub fn emit_h3_dit_block(spec: &DitBlockHloSpec) -> Result<String> {
    emit_h3_dit_block_with_adaln(spec, None)
}

/// Emits one MiniMax-H3 DiT main block whose AdaLN modulation is broadcast across contiguous
/// modality row segments `segment_rows` (no `%row_pairs` input or `stablehlo.gather`).
pub fn emit_h3_dit_block_segmented(
    spec: &DitBlockHloSpec,
    segment_rows: &[usize],
) -> Result<String> {
    ensure!(
        !segment_rows.is_empty() && segment_rows.iter().all(|&n| n > 0),
        "segmented DiT block requires positive segment row counts: {segment_rows:?}"
    );
    let total: usize = segment_rows.iter().copied().sum();
    ensure!(
        total == spec.rows,
        "segment_rows sum {total} != spec.rows {}",
        spec.rows
    );
    ensure!(
        segment_rows.len() == spec.adaln_pairs,
        "segment_rows len {} != adaln_pairs {}",
        segment_rows.len(),
        spec.adaln_pairs
    );
    emit_h3_dit_block_with_adaln(spec, Some(segment_rows))
}

fn emit_h3_dit_block_with_adaln(
    spec: &DitBlockHloSpec,
    segment_rows: Option<&[usize]>,
) -> Result<String> {
    let r = spec.rows;
    let d = spec.hidden;
    let h = spec.heads;
    let hd = spec.head_dim;
    let f = spec.ffn;
    let rot = spec.rotary_dim;
    let hc = spec.head_chunk;
    let p = spec.adaln_pairs;
    let lr = spec.lora_rank;
    ensure!(
        r > 0 && d > 0 && h > 0 && hd > 0 && f > 0 && p > 0,
        "DiT block dims must be positive: {spec:?}"
    );
    ensure!(
        rot > 0 && rot <= hd && rot.is_multiple_of(2),
        "rotary_dim {rot} must be even and within head_dim {hd}"
    );
    ensure!(
        hc > 0 && h.is_multiple_of(hc),
        "head_chunk {hc} must divide heads {h}"
    );
    ensure!(
        spec.q_tile == 0 || spec.q_tile < r,
        "q_tile {} must be 0 or < rows {r}",
        spec.q_tile
    );
    ensure!(
        spec.k_tile == 0 || (spec.q_tile > 0 && spec.k_tile < r),
        "k_tile {} requires q_tile > 0 and k_tile < rows {r}",
        spec.k_tile
    );
    ensure!(
        spec.ffn_chunk == 0 || spec.ffn_chunk < r,
        "ffn_chunk {} must be 0 or < rows {r}",
        spec.ffn_chunk
    );
    #[cfg(test)]
    {
        ensure!(
            !spec.repeat_ffn_input || (spec.ffn_chunk > 0 && spec.ffn_chunk < r),
            "repeat_ffn_input requires 0 < ffn_chunk < rows"
        );
        ensure!(
            !spec.mask_last_key_tile || (spec.q_tile > 0 && spec.q_tile < r),
            "mask_last_key_tile requires 0 < q_tile < rows"
        );
    }
    ensure!(
        spec.norm_eps.is_finite()
            && spec.norm_eps > 0.0
            && spec.qk_norm_eps.is_finite()
            && spec.qk_norm_eps > 0.0,
        "RMSNorm eps must be finite positive: norm={} qk={}",
        spec.norm_eps,
        spec.qk_norm_eps
    );

    let width = h * hd;
    let chunks = h / hc;
    let half_rot = rot / 2;
    let ffn2 = 2 * f;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let scale_hex = f32_hex(scale);
    let mod_name = if segment_rows.is_some() {
        "@ff_h3_dit_block_segmented"
    } else {
        "@ff_h3_dit_block"
    };
    let row_pairs_arg = if segment_rows.is_some() {
        String::new()
    } else {
        format!("\n    %row_pairs: tensor<{r}xi32>,")
    };

    let mut out = String::with_capacity(24_576);
    writeln!(
        out,
        "module {mod_name} {{
  func.func public @main(
    %x: tensor<{r}x{d}xbf16>,
    %adaln: tensor<{p}x6x{d}xbf16>,{row_pairs_arg}
    %rotary: tensor<{r}x{rot}xbf16>,
    %norm1_w: tensor<{d}xbf16>,
    %wq: tensor<{width}x{d}xbf16>,
    %wk: tensor<{width}x{d}xbf16>,
    %wv: tensor<{width}x{d}xbf16>,
    %norm_q_w: tensor<{hd}xbf16>,
    %norm_k_w: tensor<{hd}xbf16>,
    %wout: tensor<{d}x{width}xbf16>,
    %norm2_w: tensor<{d}xbf16>,
    %wff0: tensor<{ffn2}x{d}xbf16>,
    %wff2: tensor<{d}x{f}xbf16>{}
  ) -> tensor<{r}x{d}xbf16> {{",
        if lr > 0 {
            format!(
                ",
    %lora_scale: tensor<1xf32>,
    %wq_a: tensor<{lr}x{d}xbf16>,
    %wq_b: tensor<{width}x{lr}xbf16>,
    %wk_a: tensor<{lr}x{d}xbf16>,
    %wk_b: tensor<{width}x{lr}xbf16>,
    %wv_a: tensor<{lr}x{d}xbf16>,
    %wv_b: tensor<{width}x{lr}xbf16>,
    %wout_a: tensor<{lr}x{width}xbf16>,
    %wout_b: tensor<{d}x{lr}xbf16>,
    %wff0_a: tensor<{lr}x{d}xbf16>,
    %wff0_b: tensor<{ffn2}x{lr}xbf16>,
    %wff2_a: tensor<{lr}x{f}xbf16>,
    %wff2_b: tensor<{d}x{lr}xbf16>"
            )
        } else {
            String::new()
        }
    )?;

    writeln!(
        out,
        "    %f32_zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>"
    )?;
    writeln!(
        out,
        "    %f32_one = stablehlo.constant dense<1.000000e+00> : tensor<f32>"
    )?;
    writeln!(
        out,
        "    %bf16_zero_s = stablehlo.convert %f32_zero : (tensor<f32>) -> tensor<bf16>"
    )?;
    writeln!(
        out,
        "    %bf16_one_s = stablehlo.convert %f32_one : (tensor<f32>) -> tensor<bf16>"
    )?;
    writeln!(
        out,
        "    %bf16_one = stablehlo.broadcast_in_dim %bf16_one_s, dims = [] : (tensor<bf16>) -> tensor<{r}x{d}xbf16>"
    )?;
    if lr > 0 {
        writeln!(
            out,
            "    %lora_scale_s = stablehlo.reshape %lora_scale : (tensor<1xf32>) -> tensor<f32>"
        )?;
    }

    // 0. Expand AdaLN table once across all 6 modulation slots.
    if let Some(segs) = segment_rows {
        push_adaln_segments(&mut out, segs, spec)?;
    } else {
        writeln!(
            out,
            "    %adaln_rows = \"stablehlo.gather\"(%adaln, %row_pairs) {{dimension_numbers = #stablehlo.gather<offset_dims = [1, 2], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 6, {d}>}} : (tensor<{p}x6x{d}xbf16>, tensor<{r}xi32>) -> tensor<{r}x6x{d}xbf16>"
        )?;
    }

    // 1. Pre-attention RMSNorm + AdaLN modulate
    push_rms_norm_bf16(
        &mut out,
        ("n1", "%x", "%norm1_w"),
        &[spec.rows],
        spec.hidden,
        spec.norm_eps,
    )?;
    push_adaln_slot(&mut out, "shift_msa", 0, spec)?;
    push_adaln_slot(&mut out, "scale_msa", 1, spec)?;
    writeln!(
        out,
        "    %msa_scale = stablehlo.add %bf16_one, %scale_msa : tensor<{r}x{d}xbf16>"
    )?;
    writeln!(
        out,
        "    %msa_mul = stablehlo.multiply %n1, %msa_scale : tensor<{r}x{d}xbf16>"
    )?;
    writeln!(
        out,
        "    %h1 = stablehlo.add %msa_mul, %shift_msa : tensor<{r}x{d}xbf16>"
    )?;

    // 2. Q, K, V projections (with optional online LoRA)
    let q_lora = (lr > 0).then_some(("%wq_a", "%wq_b", "%lora_scale_s", lr));
    let k_lora = (lr > 0).then_some(("%wk_a", "%wk_b", "%lora_scale_s", lr));
    let v_lora = (lr > 0).then_some(("%wv_a", "%wv_b", "%lora_scale_s", lr));
    push_bf16_linear(
        &mut out,
        "    ",
        ("q_2d", "%h1", "%wq"),
        (r, d, width),
        q_lora,
    )?;
    writeln!(
        out,
        "    %q_3d = stablehlo.reshape %q_2d : (tensor<{r}x{width}xbf16>) -> tensor<{r}x{h}x{hd}xbf16>"
    )?;
    push_bf16_linear(
        &mut out,
        "    ",
        ("k_2d", "%h1", "%wk"),
        (r, d, width),
        k_lora,
    )?;
    writeln!(
        out,
        "    %k_3d = stablehlo.reshape %k_2d : (tensor<{r}x{width}xbf16>) -> tensor<{r}x{h}x{hd}xbf16>"
    )?;
    push_bf16_linear(
        &mut out,
        "    ",
        ("v_2d", "%h1", "%wv"),
        (r, d, width),
        v_lora,
    )?;
    writeln!(
        out,
        "    %v_3d = stablehlo.reshape %v_2d : (tensor<{r}x{width}xbf16>) -> tensor<{r}x{h}x{hd}xbf16>"
    )?;

    // 3. QK-RMSNorm
    push_rms_norm_bf16(
        &mut out,
        ("qn", "%q_3d", "%norm_q_w"),
        &[spec.rows, spec.heads],
        spec.head_dim,
        spec.qk_norm_eps,
    )?;
    push_rms_norm_bf16(
        &mut out,
        ("kn", "%k_3d", "%norm_k_w"),
        &[spec.rows, spec.heads],
        spec.head_dim,
        spec.qk_norm_eps,
    )?;

    // 4. 3D RoPE on leading rotary_dim channels, passing trailing channels unchanged
    writeln!(
        out,
        "    %cos_2d = \"stablehlo.slice\"(%rotary) {{start_indices = array<i64: 0, 0>, limit_indices = array<i64: {r}, {half_rot}>, strides = array<i64: 1, 1>}} : (tensor<{r}x{rot}xbf16>) -> tensor<{r}x{half_rot}xbf16>"
    )?;
    writeln!(
        out,
        "    %sin_2d = \"stablehlo.slice\"(%rotary) {{start_indices = array<i64: 0, {half_rot}>, limit_indices = array<i64: {r}, {rot}>, strides = array<i64: 1, 1>}} : (tensor<{r}x{rot}xbf16>) -> tensor<{r}x{half_rot}xbf16>"
    )?;
    writeln!(
        out,
        "    %cos_b = stablehlo.broadcast_in_dim %cos_2d, dims = [0, 2] : (tensor<{r}x{half_rot}xbf16>) -> tensor<{r}x{h}x{half_rot}xbf16>"
    )?;
    writeln!(
        out,
        "    %sin_b = stablehlo.broadcast_in_dim %sin_2d, dims = [0, 2] : (tensor<{r}x{half_rot}xbf16>) -> tensor<{r}x{h}x{half_rot}xbf16>"
    )?;
    push_rope_3d(&mut out, "q_rot", "%qn", spec)?;
    push_rope_3d(&mut out, "k_rot", "%kn", spec)?;

    // 5. Head-chunked bidirectional SDPA (Q+K online-softmax when k_tile > 0, Q-tiled when q_tile > 0).
    let chunk_ty = format!("tensor<{chunks}x{hc}x{r}x{hd}xbf16>");
    let attn_res = if spec.k_tile > 0 {
        push_qk_tiled_attention(
            &mut out,
            FlashAttentionHloSpec {
                rows: r,
                heads: h,
                head_dim: hd,
                head_chunk: hc,
                q_tile: spec.q_tile,
                k_tile: spec.k_tile,
                scale,
                #[cfg(test)]
                mask_last_key_tile: spec.mask_last_key_tile,
            },
            &scale_hex,
        )?
    } else {
        push_bidirectional_chunked_attention(
            &mut out,
            (r, h, hd, hc),
            spec.q_tile,
            #[cfg(test)]
            spec.mask_last_key_tile,
            &scale_hex,
        )?
    };
    writeln!(
        out,
        "    %attn_t = stablehlo.transpose {attn_res}, dims = [2, 0, 1, 3] : ({chunk_ty}) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>
    %attn_flat = stablehlo.reshape %attn_t : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> tensor<{r}x{width}xbf16>"
    )?;

    // 6. Attention output projection + AdaLN gated residual
    let out_lora = (lr > 0).then_some(("%wout_a", "%wout_b", "%lora_scale_s", lr));
    push_bf16_linear(
        &mut out,
        "    ",
        ("aout", "%attn_flat", "%wout"),
        (r, width, d),
        out_lora,
    )?;
    push_adaln_slot(&mut out, "gate_msa", 2, spec)?;
    writeln!(
        out,
        "    %gated_attn = stablehlo.multiply %gate_msa, %aout : tensor<{r}x{d}xbf16>"
    )?;
    writeln!(
        out,
        "    %x_mid = stablehlo.add %x, %gated_attn : tensor<{r}x{d}xbf16>"
    )?;

    // 7. Pre-FFN RMSNorm + AdaLN modulate
    push_rms_norm_bf16(
        &mut out,
        ("n2", "%x_mid", "%norm2_w"),
        &[spec.rows],
        spec.hidden,
        spec.norm_eps,
    )?;
    push_adaln_slot(&mut out, "shift_mlp", 3, spec)?;
    push_adaln_slot(&mut out, "scale_mlp", 4, spec)?;
    writeln!(
        out,
        "    %mlp_scale = stablehlo.add %bf16_one, %scale_mlp : tensor<{r}x{d}xbf16>"
    )?;
    writeln!(
        out,
        "    %mlp_mul = stablehlo.multiply %n2, %mlp_scale : tensor<{r}x{d}xbf16>"
    )?;
    writeln!(
        out,
        "    %h2 = stablehlo.add %mlp_mul, %shift_mlp : tensor<{r}x{d}xbf16>"
    )?;

    // 8. SwiGLU FFN (row-chunked when ffn_chunk > 0, with optional online LoRA)
    if spec.ffn_chunk > 0 {
        push_chunked_swiglu_ffn(
            &mut out,
            (r, d, f, spec.ffn_chunk),
            lr,
            #[cfg(test)]
            spec.repeat_ffn_input,
        )?;
    } else {
        let ff0_lora = (lr > 0).then_some(("%wff0_a", "%wff0_b", "%lora_scale_s", lr));
        let ff2_lora = (lr > 0).then_some(("%wff2_a", "%wff2_b", "%lora_scale_s", lr));
        push_bf16_linear(
            &mut out,
            "    ",
            ("up", "%h2", "%wff0"),
            (r, d, ffn2),
            ff0_lora,
        )?;
        push_swiglu_act(&mut out, "    ", ("ff_act", "%up"), (r, f))?;
        push_bf16_linear(
            &mut out,
            "    ",
            ("ff_out", "%ff_act", "%wff2"),
            (r, f, d),
            ff2_lora,
        )?;
    }

    // 9. FFN AdaLN gated residual
    push_adaln_slot(&mut out, "gate_mlp", 5, spec)?;
    writeln!(
        out,
        "    %gated_ff = stablehlo.multiply %gate_mlp, %ff_out : tensor<{r}x{d}xbf16>"
    )?;
    writeln!(
        out,
        "    %out = stablehlo.add %x_mid, %gated_ff : tensor<{r}x{d}xbf16>"
    )?;
    writeln!(out, "    func.return %out : tensor<{r}x{d}xbf16>")?;
    writeln!(out, "  }}\n}}")?;
    Ok(out)
}

fn push_bf16_linear(
    out: &mut String,
    indent: &str,
    (name, input, weight): (&str, &str, &str),
    (rows, in_dim, out_dim): (usize, usize, usize),
    lora: Option<(&str, &str, &str, usize)>,
) -> Result<()> {
    match lora {
        None => {
            writeln!(
                out,
                "{indent}%{name}_f32 = stablehlo.dot_general {input}, {weight}, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{rows}x{in_dim}xbf16>, tensor<{out_dim}x{in_dim}xbf16>) -> tensor<{rows}x{out_dim}xf32>
{indent}%{name} = stablehlo.convert %{name}_f32 : (tensor<{rows}x{out_dim}xf32>) -> tensor<{rows}x{out_dim}xbf16>"
            )?;
        }
        Some((wa, wb, scale_s, rank)) => {
            writeln!(
                out,
                "{indent}%{name}_base_f32 = stablehlo.dot_general {input}, {weight}, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{rows}x{in_dim}xbf16>, tensor<{out_dim}x{in_dim}xbf16>) -> tensor<{rows}x{out_dim}xf32>
{indent}%{name}_zf = stablehlo.constant dense<0.000000e+00> : tensor<f32>
{indent}%{name}_is_z = stablehlo.compare EQ, {scale_s}, %{name}_zf, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
{indent}%{name}_f32 = \"stablehlo.if\"(%{name}_is_z) ({{
{indent}  stablehlo.return %{name}_base_f32 : tensor<{rows}x{out_dim}xf32>
{indent}}}, {{
{indent}  %{name}_la_f32 = stablehlo.dot_general {input}, {wa}, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{rows}x{in_dim}xbf16>, tensor<{rank}x{in_dim}xbf16>) -> tensor<{rows}x{rank}xf32>
{indent}  %{name}_la = stablehlo.convert %{name}_la_f32 : (tensor<{rows}x{rank}xf32>) -> tensor<{rows}x{rank}xbf16>
{indent}  %{name}_lb_f32 = stablehlo.dot_general %{name}_la, {wb}, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{rows}x{rank}xbf16>, tensor<{out_dim}x{rank}xbf16>) -> tensor<{rows}x{out_dim}xf32>
{indent}  %{name}_ls = stablehlo.broadcast_in_dim {scale_s}, dims = [] : (tensor<f32>) -> tensor<{rows}x{out_dim}xf32>
{indent}  %{name}_ld = stablehlo.multiply %{name}_lb_f32, %{name}_ls : tensor<{rows}x{out_dim}xf32>
{indent}  %{name}_add_f32 = stablehlo.add %{name}_base_f32, %{name}_ld : tensor<{rows}x{out_dim}xf32>
{indent}  stablehlo.return %{name}_add_f32 : tensor<{rows}x{out_dim}xf32>
{indent}}}) : (tensor<i1>) -> tensor<{rows}x{out_dim}xf32>
{indent}%{name} = stablehlo.convert %{name}_f32 : (tensor<{rows}x{out_dim}xf32>) -> tensor<{rows}x{out_dim}xbf16>"
            )?;
        }
    }
    Ok(())
}

fn push_swiglu_act(
    out: &mut String,
    indent: &str,
    (name, up): (&str, &str),
    (rows, ffn): (usize, usize),
) -> Result<()> {
    let ffn2 = 2 * ffn;
    writeln!(
        out,
        "{indent}%{name}_val = \"stablehlo.slice\"({up}) {{start_indices = array<i64: 0, 0>, limit_indices = array<i64: {rows}, {ffn}>, strides = array<i64: 1, 1>}} : (tensor<{rows}x{ffn2}xbf16>) -> tensor<{rows}x{ffn}xbf16>
{indent}%{name}_gate = \"stablehlo.slice\"({up}) {{start_indices = array<i64: 0, {ffn}>, limit_indices = array<i64: {rows}, {ffn2}>, strides = array<i64: 1, 1>}} : (tensor<{rows}x{ffn2}xbf16>) -> tensor<{rows}x{ffn}xbf16>
{indent}%{name}_gate_f32 = stablehlo.convert %{name}_gate : (tensor<{rows}x{ffn}xbf16>) -> tensor<{rows}x{ffn}xf32>
{indent}%{name}_sig_f32 = stablehlo.logistic %{name}_gate_f32 : tensor<{rows}x{ffn}xf32>
{indent}%{name}_silu_f32 = stablehlo.multiply %{name}_gate_f32, %{name}_sig_f32 : tensor<{rows}x{ffn}xf32>
{indent}%{name}_silu = stablehlo.convert %{name}_silu_f32 : (tensor<{rows}x{ffn}xf32>) -> tensor<{rows}x{ffn}xbf16>
{indent}%{name} = stablehlo.multiply %{name}_val, %{name}_silu : tensor<{rows}x{ffn}xbf16>"
    )?;
    Ok(())
}

fn push_chunked_swiglu_ffn(
    out: &mut String,
    (r, d, f, chunk): (usize, usize, usize, usize),
    lr: usize,
    #[cfg(test)] repeat_ffn_input: bool,
) -> Result<()> {
    let ffn2 = 2 * f;
    let n_chunks = r.div_ceil(chunk);
    let r_pad = n_chunks * chunk;
    let pad_rows = r_pad - r;
    let pad_ty = format!("tensor<{r_pad}x{d}xbf16>");
    #[cfg(not(test))]
    let in_off = "%foff";
    #[cfg(test)]
    let in_off = if repeat_ffn_input { "%fc0" } else { "%foff" };
    if pad_rows > 0 {
        writeln!(
            out,
            "    %ff_pad_z = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> tensor<{pad_rows}x{d}xbf16>
    %h2_pad = \"stablehlo.concatenate\"(%h2, %ff_pad_z) {{dimension = 0 : i64}} : (tensor<{r}x{d}xbf16>, tensor<{pad_rows}x{d}xbf16>) -> {pad_ty}"
        )?;
    } else {
        writeln!(
            out,
            "    %h2_pad = stablehlo.reshape %h2 : (tensor<{r}x{d}xbf16>) -> {pad_ty}"
        )?;
    }
    writeln!(
        out,
        "    %ff_i0 = stablehlo.constant dense<0> : tensor<i32>
    %ff_acc0 = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> {pad_ty}"
    )?;
    let w0_ty = format!("tensor<{ffn2}x{d}xbf16>");
    let w2_ty = format!("tensor<{d}x{f}xbf16>");
    if lr == 0 {
        writeln!(
            out,
            "    %ff_while:5 = \"stablehlo.while\"(%ff_i0, %ff_acc0, %h2_pad, %wff0, %wff2) ({{
      ^bb0(%fi: tensor<i32>, %facc: {pad_ty}, %fh: {pad_ty}, %fw0: {w0_ty}, %fw2: {w2_ty}):
        %flim = stablehlo.constant dense<{n_chunks}> : tensor<i32>
        %fcond = stablehlo.compare LT, %fi, %flim, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
        stablehlo.return %fcond : tensor<i1>
    }}, {{
      ^bb0(%fi: tensor<i32>, %facc: {pad_ty}, %fh: {pad_ty}, %fw0: {w0_ty}, %fw2: {w2_ty}):
        %fc0 = stablehlo.constant dense<0> : tensor<i32>
        %fc1 = stablehlo.constant dense<1> : tensor<i32>
        %fstep = stablehlo.constant dense<{chunk}> : tensor<i32>
        %foff = stablehlo.multiply %fi, %fstep : tensor<i32>
        %fslice = \"stablehlo.dynamic_slice\"(%fh, {in_off}, %fc0) {{slice_sizes = array<i64: {chunk}, {d}>}} : ({pad_ty}, tensor<i32>, tensor<i32>) -> tensor<{chunk}x{d}xbf16>"
        )?;
        push_bf16_linear(
            out,
            "        ",
            ("fup", "%fslice", "%fw0"),
            (chunk, d, ffn2),
            None,
        )?;
        push_swiglu_act(out, "        ", ("fact", "%fup"), (chunk, f))?;
        push_bf16_linear(
            out,
            "        ",
            ("fout", "%fact", "%fw2"),
            (chunk, f, d),
            None,
        )?;
        writeln!(
            out,
            "        %facc_next = \"stablehlo.dynamic_update_slice\"(%facc, %fout, %foff, %fc0) : ({pad_ty}, tensor<{chunk}x{d}xbf16>, tensor<i32>, tensor<i32>) -> {pad_ty}
        %fi_next = stablehlo.add %fi, %fc1 : tensor<i32>
        stablehlo.return %fi_next, %facc_next, %fh, %fw0, %fw2 : tensor<i32>, {pad_ty}, {pad_ty}, {w0_ty}, {w2_ty}
    }}) : (tensor<i32>, {pad_ty}, {pad_ty}, {w0_ty}, {w2_ty}) -> (tensor<i32>, {pad_ty}, {pad_ty}, {w0_ty}, {w2_ty})"
        )?;
    } else {
        let w0a_ty = format!("tensor<{lr}x{d}xbf16>");
        let w0b_ty = format!("tensor<{ffn2}x{lr}xbf16>");
        let w2a_ty = format!("tensor<{lr}x{f}xbf16>");
        let w2b_ty = format!("tensor<{d}x{lr}xbf16>");
        let tup = format!(
            "tensor<i32>, {pad_ty}, {pad_ty}, {w0_ty}, {w2_ty}, tensor<f32>, {w0a_ty}, {w0b_ty}, {w2a_ty}, {w2b_ty}"
        );
        writeln!(
            out,
            "    %ff_while:10 = \"stablehlo.while\"(%ff_i0, %ff_acc0, %h2_pad, %wff0, %wff2, %lora_scale_s, %wff0_a, %wff0_b, %wff2_a, %wff2_b) ({{
      ^bb0(%fi: tensor<i32>, %facc: {pad_ty}, %fh: {pad_ty}, %fw0: {w0_ty}, %fw2: {w2_ty}, %fls: tensor<f32>, %fw0a: {w0a_ty}, %fw0b: {w0b_ty}, %fw2a: {w2a_ty}, %fw2b: {w2b_ty}):
        %flim = stablehlo.constant dense<{n_chunks}> : tensor<i32>
        %fcond = stablehlo.compare LT, %fi, %flim, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
        stablehlo.return %fcond : tensor<i1>
    }}, {{
      ^bb0(%fi: tensor<i32>, %facc: {pad_ty}, %fh: {pad_ty}, %fw0: {w0_ty}, %fw2: {w2_ty}, %fls: tensor<f32>, %fw0a: {w0a_ty}, %fw0b: {w0b_ty}, %fw2a: {w2a_ty}, %fw2b: {w2b_ty}):
        %fc0 = stablehlo.constant dense<0> : tensor<i32>
        %fc1 = stablehlo.constant dense<1> : tensor<i32>
        %fstep = stablehlo.constant dense<{chunk}> : tensor<i32>
        %foff = stablehlo.multiply %fi, %fstep : tensor<i32>
        %fslice = \"stablehlo.dynamic_slice\"(%fh, {in_off}, %fc0) {{slice_sizes = array<i64: {chunk}, {d}>}} : ({pad_ty}, tensor<i32>, tensor<i32>) -> tensor<{chunk}x{d}xbf16>"
        )?;
        push_bf16_linear(
            out,
            "        ",
            ("fup", "%fslice", "%fw0"),
            (chunk, d, ffn2),
            Some(("%fw0a", "%fw0b", "%fls", lr)),
        )?;
        push_swiglu_act(out, "        ", ("fact", "%fup"), (chunk, f))?;
        push_bf16_linear(
            out,
            "        ",
            ("fout", "%fact", "%fw2"),
            (chunk, f, d),
            Some(("%fw2a", "%fw2b", "%fls", lr)),
        )?;
        writeln!(
            out,
            "        %facc_next = \"stablehlo.dynamic_update_slice\"(%facc, %fout, %foff, %fc0) : ({pad_ty}, tensor<{chunk}x{d}xbf16>, tensor<i32>, tensor<i32>) -> {pad_ty}
        %fi_next = stablehlo.add %fi, %fc1 : tensor<i32>
        stablehlo.return %fi_next, %facc_next, %fh, %fw0, %fw2, %fls, %fw0a, %fw0b, %fw2a, %fw2b : {tup}
    }}) : ({tup}) -> ({tup})"
        )?;
    }
    if pad_rows > 0 {
        writeln!(
            out,
            "    %ff_out = \"stablehlo.slice\"(%ff_while#1) {{start_indices = array<i64: 0, 0>, limit_indices = array<i64: {r}, {d}>, strides = array<i64: 1, 1>}} : ({pad_ty}) -> tensor<{r}x{d}xbf16>"
        )?;
    } else {
        writeln!(
            out,
            "    %ff_out = stablehlo.reshape %ff_while#1 : ({pad_ty}) -> tensor<{r}x{d}xbf16>"
        )?;
    }
    Ok(())
}

fn push_qk_tiled_attention(
    out: &mut String,
    spec: FlashAttentionHloSpec,
    scale_hex: &str,
) -> Result<&'static str> {
    let r = spec.rows;
    let h = spec.heads;
    let hd = spec.head_dim;
    let hc = spec.head_chunk;
    let chunks = h / hc;
    let qt = spec.q_tile;
    let kt = spec.k_tile;
    let q_tiles = r.div_ceil(qt);
    let r_qpad = q_tiles * qt;
    let q_pad = r_qpad - r;
    let k_tiles = r.div_ceil(kt);
    let r_kpad = k_tiles * kt;
    let k_pad = r_kpad - r;
    #[cfg(not(test))]
    let (need_mask, valid_k_lim) = (k_pad > 0, r);
    #[cfg(test)]
    let (need_mask, valid_k_lim) = (
        k_pad > 0 || spec.mask_last_key_tile,
        if spec.mask_last_key_tile {
            (k_tiles - 1) * kt
        } else {
            r
        },
    );

    let chunk_ty = format!("tensor<{chunks}x{hc}x{r}x{hd}xbf16>");
    let q_chunk_ty = format!("tensor<{chunks}x{hc}x{r_qpad}x{hd}xbf16>");
    let kv_chunk_4d_ty = format!("tensor<{chunks}x{hc}x{r_kpad}x{hd}xbf16>");
    let q_acc_ty = format!("tensor<{hc}x{r_qpad}x{hd}xbf16>");
    let kv_pad_ty = format!("tensor<{hc}x{r_kpad}x{hd}xbf16>");
    let q_tile_ty = format!("tensor<{hc}x{qt}x{hd}xbf16>");
    let kv_tile_ty = format!("tensor<{hc}x{kt}x{hd}xbf16>");
    let score_ty = format!("tensor<{hc}x{qt}x{kt}xf32>");
    let prob_ty = format!("tensor<{hc}x{qt}x{kt}xbf16>");
    let stat_ty = format!("tensor<{hc}x{qt}xf32>");
    let o_ty = format!("tensor<{hc}x{qt}x{hd}xf32>");

    let mask_setup = if need_mask {
        format!(
            "                %kiota = \"stablehlo.iota\"() {{iota_dimension = 0 : i64}} : () -> tensor<{kt}xi32>
                %koff_b = stablehlo.broadcast_in_dim %koff, dims = [] : (tensor<i32>) -> tensor<{kt}xi32>
                %kpos = stablehlo.add %kiota, %koff_b : tensor<{kt}xi32>
                %kvlim_s = stablehlo.constant dense<{valid_k_lim}> : tensor<i32>
                %kvlim = stablehlo.broadcast_in_dim %kvlim_s, dims = [] : (tensor<i32>) -> tensor<{kt}xi32>
                %kvalid_1d = stablehlo.compare LT, %kpos, %kvlim, SIGNED : (tensor<{kt}xi32>, tensor<{kt}xi32>) -> tensor<{kt}xi1>
                %kvalid = stablehlo.broadcast_in_dim %kvalid_1d, dims = [2] : (tensor<{kt}xi1>) -> tensor<{hc}x{qt}x{kt}xi1>
                %kneg_inf_t = stablehlo.broadcast_in_dim %kneg_inf, dims = [] : (tensor<f32>) -> {score_ty}
                %kscores_m = \"stablehlo.select\"(%kvalid, %kscores_raw, %kneg_inf_t) : (tensor<{hc}x{qt}x{kt}xi1>, {score_ty}, {score_ty}) -> {score_ty}\n"
        )
    } else {
        String::new()
    };
    let score_for_max = if need_mask {
        "%kscores_m"
    } else {
        "%kscores_raw"
    };
    let exp_block = if need_mask {
        format!(
            "                %kzero_sc = stablehlo.broadcast_in_dim %kzero, dims = [] : (tensor<f32>) -> {score_ty}
                %kshifted = \"stablehlo.select\"(%kvalid, %kshifted_raw, %kzero_sc) : (tensor<{hc}x{qt}x{kt}xi1>, {score_ty}, {score_ty}) -> {score_ty}
                %kp_exp = stablehlo.exponential %kshifted : {score_ty}
                %kp_f32 = \"stablehlo.select\"(%kvalid, %kp_exp, %kzero_sc) : (tensor<{hc}x{qt}x{kt}xi1>, {score_ty}, {score_ty}) -> {score_ty}"
        )
    } else {
        format!("                %kp_f32 = stablehlo.exponential %kshifted_raw : {score_ty}")
    };
    let k_tup =
        format!("tensor<i32>, {stat_ty}, {stat_ty}, {o_ty}, {q_tile_ty}, {kv_pad_ty}, {kv_pad_ty}");
    let q_loop_body = format!(
        "        %wzero_f = stablehlo.constant dense<0.000000e+00> : tensor<f32>
        %wzero_bf16 = stablehlo.convert %wzero_f : (tensor<f32>) -> tensor<bf16>
        %qacc_init = stablehlo.broadcast_in_dim %wzero_bf16, dims = [] : (tensor<bf16>) -> {q_acc_ty}
        %q_while:5 = \"stablehlo.while\"(%wc0, %qacc_init, %wqc_pad, %wkc, %wvc) ({{
          ^bb0(%qi: tensor<i32>, %qacc: {q_acc_ty}, %qqc: {q_acc_ty}, %qkc: {kv_pad_ty}, %qvc: {kv_pad_ty}):
            %qlim = stablehlo.constant dense<{q_tiles}> : tensor<i32>
            %qcond = stablehlo.compare LT, %qi, %qlim, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
            stablehlo.return %qcond : tensor<i1>
        }}, {{
          ^bb0(%qi: tensor<i32>, %qacc: {q_acc_ty}, %qqc: {q_acc_ty}, %qkc: {kv_pad_ty}, %qvc: {kv_pad_ty}):
            %ic0 = stablehlo.constant dense<0> : tensor<i32>
            %ic1 = stablehlo.constant dense<1> : tensor<i32>
            %iqstep = stablehlo.constant dense<{qt}> : tensor<i32>
            %iqoff = stablehlo.multiply %qi, %iqstep : tensor<i32>
            %iqtile = \"stablehlo.dynamic_slice\"(%qqc, %ic0, %iqoff, %ic0) {{slice_sizes = array<i64: {hc}, {qt}, {hd}>}} : ({q_acc_ty}, tensor<i32>, tensor<i32>, tensor<i32>) -> {q_tile_ty}
            %ineg_inf_s = stablehlo.constant dense<0xFF800000> : tensor<f32>
            %izero_s = stablehlo.constant dense<0.000000e+00> : tensor<f32>
            %m_init = stablehlo.broadcast_in_dim %ineg_inf_s, dims = [] : (tensor<f32>) -> {stat_ty}
            %l_init = stablehlo.broadcast_in_dim %izero_s, dims = [] : (tensor<f32>) -> {stat_ty}
            %o_init = stablehlo.broadcast_in_dim %izero_s, dims = [] : (tensor<f32>) -> {o_ty}
            %k_while:7 = \"stablehlo.while\"(%ic0, %m_init, %l_init, %o_init, %iqtile, %qkc, %qvc) ({{
              ^bb0(%ki: tensor<i32>, %km: {stat_ty}, %kl: {stat_ty}, %ko: {o_ty}, %kq: {q_tile_ty}, %kkc: {kv_pad_ty}, %kvc: {kv_pad_ty}):
                %klim = stablehlo.constant dense<{k_tiles}> : tensor<i32>
                %kcond = stablehlo.compare LT, %ki, %klim, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
                stablehlo.return %kcond : tensor<i1>
            }}, {{
              ^bb0(%ki: tensor<i32>, %km: {stat_ty}, %kl: {stat_ty}, %ko: {o_ty}, %kq: {q_tile_ty}, %kkc: {kv_pad_ty}, %kvc: {kv_pad_ty}):
                %kc0 = stablehlo.constant dense<0> : tensor<i32>
                %kc1 = stablehlo.constant dense<1> : tensor<i32>
                %kstep = stablehlo.constant dense<{kt}> : tensor<i32>
                %koff = stablehlo.multiply %ki, %kstep : tensor<i32>
                %ktile = \"stablehlo.dynamic_slice\"(%kkc, %kc0, %koff, %kc0) {{slice_sizes = array<i64: {hc}, {kt}, {hd}>}} : ({kv_pad_ty}, tensor<i32>, tensor<i32>, tensor<i32>) -> {kv_tile_ty}
                %vtile = \"stablehlo.dynamic_slice\"(%kvc, %kc0, %koff, %kc0) {{slice_sizes = array<i64: {hc}, {kt}, {hd}>}} : ({kv_pad_ty}, tensor<i32>, tensor<i32>, tensor<i32>) -> {kv_tile_ty}
                %kqk = stablehlo.dot_general %kq, %ktile, batching_dims = [0] x [0], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : ({q_tile_ty}, {kv_tile_ty}) -> {score_ty}
                %kscale_s = stablehlo.constant dense<{scale_hex}> : tensor<f32>
                %kscale = stablehlo.broadcast_in_dim %kscale_s, dims = [] : (tensor<f32>) -> {score_ty}
                %kscores_raw = stablehlo.multiply %kqk, %kscale : {score_ty}
                %kneg_inf = stablehlo.constant dense<0xFF800000> : tensor<f32>
                %kzero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
{mask_setup}                %km_tile = \"stablehlo.reduce\"({score_for_max}, %kneg_inf) ({{
                  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
                    %m = stablehlo.maximum %a, %b : tensor<f32>
                    stablehlo.return %m : tensor<f32>
                }}) {{dimensions = array<i64: 2>}} : ({score_ty}, tensor<f32>) -> {stat_ty}
                %km_new = stablehlo.maximum %km, %km_tile : {stat_ty}
                %kfirst_s = stablehlo.compare EQ, %ki, %kc0, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
                %kfirst = stablehlo.broadcast_in_dim %kfirst_s, dims = [] : (tensor<i1>) -> tensor<{hc}x{qt}xi1>
                %kzero_st = stablehlo.broadcast_in_dim %kzero, dims = [] : (tensor<f32>) -> {stat_ty}
                %km_diff_raw = stablehlo.subtract %km, %km_new : {stat_ty}
                %km_diff = \"stablehlo.select\"(%kfirst, %kzero_st, %km_diff_raw) : (tensor<{hc}x{qt}xi1>, {stat_ty}, {stat_ty}) -> {stat_ty}
                %kalpha_exp = stablehlo.exponential %km_diff : {stat_ty}
                %kalpha = \"stablehlo.select\"(%kfirst, %kzero_st, %kalpha_exp) : (tensor<{hc}x{qt}xi1>, {stat_ty}, {stat_ty}) -> {stat_ty}
                %km_new_b = stablehlo.broadcast_in_dim %km_new, dims = [0, 1] : ({stat_ty}) -> {score_ty}
                %kshifted_raw = stablehlo.subtract %kscores_raw, %km_new_b : {score_ty}
{exp_block}
                %kp_sum = \"stablehlo.reduce\"(%kp_f32, %kzero) ({{
                  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
                    %s = stablehlo.add %a, %b : tensor<f32>
                    stablehlo.return %s : tensor<f32>
                }}) {{dimensions = array<i64: 2>}} : ({score_ty}, tensor<f32>) -> {stat_ty}
                %kl_scaled = stablehlo.multiply %kalpha, %kl : {stat_ty}
                %kl_new = stablehlo.add %kl_scaled, %kp_sum : {stat_ty}
                %kp_bf16 = stablehlo.convert %kp_f32 : ({score_ty}) -> {prob_ty}
                %kpv = stablehlo.dot_general %kp_bf16, %vtile, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : ({prob_ty}, {kv_tile_ty}) -> {o_ty}
                %kalpha_o = stablehlo.broadcast_in_dim %kalpha, dims = [0, 1] : ({stat_ty}) -> {o_ty}
                %ko_scaled = stablehlo.multiply %kalpha_o, %ko : {o_ty}
                %ko_new = stablehlo.add %ko_scaled, %kpv : {o_ty}
                %ki_next = stablehlo.add %ki, %kc1 : tensor<i32>
                stablehlo.return %ki_next, %km_new, %kl_new, %ko_new, %kq, %kkc, %kvc : {k_tup}
            }}) : ({k_tup}) -> ({k_tup})
            %il_b = stablehlo.broadcast_in_dim %k_while#2, dims = [0, 1] : ({stat_ty}) -> {o_ty}
            %io_f32 = stablehlo.divide %k_while#3, %il_b : {o_ty}
            %io_bf16 = stablehlo.convert %io_f32 : ({o_ty}) -> {q_tile_ty}
            %qacc_next = \"stablehlo.dynamic_update_slice\"(%qacc, %io_bf16, %ic0, %iqoff, %ic0) : ({q_acc_ty}, {q_tile_ty}, tensor<i32>, tensor<i32>, tensor<i32>) -> {q_acc_ty}
            %qi_next = stablehlo.add %qi, %ic1 : tensor<i32>
            stablehlo.return %qi_next, %qacc_next, %qqc, %qkc, %qvc : tensor<i32>, {q_acc_ty}, {q_acc_ty}, {kv_pad_ty}, {kv_pad_ty}
        }}) : (tensor<i32>, {q_acc_ty}, {q_acc_ty}, {kv_pad_ty}, {kv_pad_ty}) -> (tensor<i32>, {q_acc_ty}, {q_acc_ty}, {kv_pad_ty}, {kv_pad_ty})"
    );
    let slice_line = if q_pad > 0 {
        format!(
            "        %wacc_chunk = \"stablehlo.slice\"(%q_while#1) {{start_indices = array<i64: 0, 0, 0>, limit_indices = array<i64: {hc}, {r}, {hd}>, strides = array<i64: 1, 1, 1>}} : ({q_acc_ty}) -> tensor<{hc}x{r}x{hd}xbf16>
        %wpv_4d = stablehlo.reshape %wacc_chunk : (tensor<{hc}x{r}x{hd}xbf16>) -> tensor<1x{hc}x{r}x{hd}xbf16>"
        )
    } else {
        format!(
            "        %wpv_4d = stablehlo.reshape %q_while#1 : (tensor<{hc}x{r}x{hd}xbf16>) -> tensor<1x{hc}x{r}x{hd}xbf16>"
        )
    };

    if chunks == 1 {
        let single_ty = format!("tensor<{hc}x{r}x{hd}xbf16>");
        if q_pad > 0 {
            writeln!(
                out,
                "    %qt_unpad = stablehlo.transpose %q_rot, dims = [1, 0, 2] : (tensor<{r}x{hc}x{hd}xbf16>) -> {single_ty}
    %q_pad_zeros = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> tensor<{hc}x{q_pad}x{hd}xbf16>
    %wqc_pad = \"stablehlo.concatenate\"(%qt_unpad, %q_pad_zeros) {{dimension = 1 : i64}} : ({single_ty}, tensor<{hc}x{q_pad}x{hd}xbf16>) -> {q_acc_ty}"
            )?;
        } else {
            writeln!(
                out,
                "    %wqc_pad = stablehlo.transpose %q_rot, dims = [1, 0, 2] : (tensor<{r}x{hc}x{hd}xbf16>) -> {q_acc_ty}"
            )?;
        }
        if k_pad > 0 {
            writeln!(
                out,
                "    %kt_unpad = stablehlo.transpose %k_rot, dims = [1, 0, 2] : (tensor<{r}x{hc}x{hd}xbf16>) -> {single_ty}
    %vt_unpad = stablehlo.transpose %v_3d, dims = [1, 0, 2] : (tensor<{r}x{hc}x{hd}xbf16>) -> {single_ty}
    %kv_pad_zeros = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> tensor<{hc}x{k_pad}x{hd}xbf16>
    %wkc = \"stablehlo.concatenate\"(%kt_unpad, %kv_pad_zeros) {{dimension = 1 : i64}} : ({single_ty}, tensor<{hc}x{k_pad}x{hd}xbf16>) -> {kv_pad_ty}
    %wvc = \"stablehlo.concatenate\"(%vt_unpad, %kv_pad_zeros) {{dimension = 1 : i64}} : ({single_ty}, tensor<{hc}x{k_pad}x{hd}xbf16>) -> {kv_pad_ty}"
            )?;
        } else {
            writeln!(
                out,
                "    %wkc = stablehlo.transpose %k_rot, dims = [1, 0, 2] : (tensor<{r}x{hc}x{hd}xbf16>) -> {kv_pad_ty}
    %wvc = stablehlo.transpose %v_3d, dims = [1, 0, 2] : (tensor<{r}x{hc}x{hd}xbf16>) -> {kv_pad_ty}"
            )?;
        }
        writeln!(
            out,
            "    %wc0 = stablehlo.constant dense<0> : tensor<i32>
{q_loop_body}
{slice_line}"
        )?;
        return Ok("%wpv_4d");
    }

    writeln!(
        out,
        "    %q_4d = stablehlo.reshape %q_rot : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>"
    )?;
    if q_pad > 0 {
        writeln!(
            out,
            "    %qt_unpad = stablehlo.transpose %q_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> {chunk_ty}
    %q_pad_zeros = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> tensor<{chunks}x{hc}x{q_pad}x{hd}xbf16>
    %qt = \"stablehlo.concatenate\"(%qt_unpad, %q_pad_zeros) {{dimension = 2 : i64}} : ({chunk_ty}, tensor<{chunks}x{hc}x{q_pad}x{hd}xbf16>) -> {q_chunk_ty}"
        )?;
    } else {
        writeln!(
            out,
            "    %qt = stablehlo.transpose %q_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> {q_chunk_ty}"
        )?;
    }
    writeln!(
        out,
        "    %k_4d = stablehlo.reshape %k_rot : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>
    %v_4d = stablehlo.reshape %v_3d : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>"
    )?;
    if k_pad > 0 {
        writeln!(
            out,
            "    %kt_unpad = stablehlo.transpose %k_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> {chunk_ty}
    %vt_unpad = stablehlo.transpose %v_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> {chunk_ty}
    %kv_pad_zeros = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> tensor<{chunks}x{hc}x{k_pad}x{hd}xbf16>
    %kt = \"stablehlo.concatenate\"(%kt_unpad, %kv_pad_zeros) {{dimension = 2 : i64}} : ({chunk_ty}, tensor<{chunks}x{hc}x{k_pad}x{hd}xbf16>) -> {kv_chunk_4d_ty}
    %vt = \"stablehlo.concatenate\"(%vt_unpad, %kv_pad_zeros) {{dimension = 2 : i64}} : ({chunk_ty}, tensor<{chunks}x{hc}x{k_pad}x{hd}xbf16>) -> {kv_chunk_4d_ty}"
        )?;
    } else {
        writeln!(
            out,
            "    %kt = stablehlo.transpose %k_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> {kv_chunk_4d_ty}
    %vt = stablehlo.transpose %v_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> {kv_chunk_4d_ty}"
        )?;
    }

    writeln!(
        out,
        "    %i_init = stablehlo.constant dense<0> : tensor<i32>
    %acc_init = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> {chunk_ty}
    %attn_while:5 = \"stablehlo.while\"(%i_init, %acc_init, %qt, %kt, %vt) ({{
      ^bb0(%wi: tensor<i32>, %wacc: {chunk_ty}, %wqt: {q_chunk_ty}, %wkt: {kv_chunk_4d_ty}, %wvt: {kv_chunk_4d_ty}):
        %wlim = stablehlo.constant dense<{chunks}> : tensor<i32>
        %wcond = stablehlo.compare LT, %wi, %wlim, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
        stablehlo.return %wcond : tensor<i1>
    }}, {{
      ^bb0(%wi: tensor<i32>, %wacc: {chunk_ty}, %wqt: {q_chunk_ty}, %wkt: {kv_chunk_4d_ty}, %wvt: {kv_chunk_4d_ty}):
        %wc0 = stablehlo.constant dense<0> : tensor<i32>
        %wc1 = stablehlo.constant dense<1> : tensor<i32>
        %wqc_4d = \"stablehlo.dynamic_slice\"(%wqt, %wi, %wc0, %wc0, %wc0) {{slice_sizes = array<i64: 1, {hc}, {r_qpad}, {hd}>}} : ({q_chunk_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{hc}x{r_qpad}x{hd}xbf16>
        %wqc_pad = stablehlo.reshape %wqc_4d : (tensor<1x{hc}x{r_qpad}x{hd}xbf16>) -> {q_acc_ty}
        %wkc_4d = \"stablehlo.dynamic_slice\"(%wkt, %wi, %wc0, %wc0, %wc0) {{slice_sizes = array<i64: 1, {hc}, {r_kpad}, {hd}>}} : ({kv_chunk_4d_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{hc}x{r_kpad}x{hd}xbf16>
        %wkc = stablehlo.reshape %wkc_4d : (tensor<1x{hc}x{r_kpad}x{hd}xbf16>) -> {kv_pad_ty}
        %wvc_4d = \"stablehlo.dynamic_slice\"(%wvt, %wi, %wc0, %wc0, %wc0) {{slice_sizes = array<i64: 1, {hc}, {r_kpad}, {hd}>}} : ({kv_chunk_4d_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{hc}x{r_kpad}x{hd}xbf16>
        %wvc = stablehlo.reshape %wvc_4d : (tensor<1x{hc}x{r_kpad}x{hd}xbf16>) -> {kv_pad_ty}
{q_loop_body}
{slice_line}
        %wacc_next = \"stablehlo.dynamic_update_slice\"(%wacc, %wpv_4d, %wi, %wc0, %wc0, %wc0) : ({chunk_ty}, tensor<1x{hc}x{r}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> {chunk_ty}
        %wi_next = stablehlo.add %wi, %wc1 : tensor<i32>
        stablehlo.return %wi_next, %wacc_next, %wqt, %wkt, %wvt : tensor<i32>, {chunk_ty}, {q_chunk_ty}, {kv_chunk_4d_ty}, {kv_chunk_4d_ty}
    }}) : (tensor<i32>, {chunk_ty}, {q_chunk_ty}, {kv_chunk_4d_ty}, {kv_chunk_4d_ty}) -> (tensor<i32>, {chunk_ty}, {q_chunk_ty}, {kv_chunk_4d_ty}, {kv_chunk_4d_ty})"
    )?;
    Ok("%attn_while#1")
}

fn push_bidirectional_chunked_attention(
    out: &mut String,
    (r, h, hd, hc): (usize, usize, usize, usize),
    qt_size: usize,
    #[cfg(test)] mask_last_key_tile: bool,
    scale_hex: &str,
) -> Result<&'static str> {
    let chunks = h / hc;
    let chunk_ty = format!("tensor<{chunks}x{hc}x{r}x{hd}xbf16>");
    if qt_size == 0 {
        let direct_body = format!(
            "        %wqk = stablehlo.dot_general %wqc, %wkc, batching_dims = [0] x [0], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<{hc}x{r}x{hd}xbf16>, tensor<{hc}x{r}x{hd}xbf16>) -> tensor<{hc}x{r}x{r}xf32>
        %wscale_s = stablehlo.constant dense<{scale_hex}> : tensor<f32>
        %wscale = stablehlo.broadcast_in_dim %wscale_s, dims = [] : (tensor<f32>) -> tensor<{hc}x{r}x{r}xf32>
        %wscores = stablehlo.multiply %wqk, %wscale : tensor<{hc}x{r}x{r}xf32>
        %wneg_inf = stablehlo.constant dense<0xFF800000> : tensor<f32>
        %wmax = \"stablehlo.reduce\"(%wscores, %wneg_inf) ({{
          ^bb0(%a: tensor<f32>, %b: tensor<f32>):
            %m = stablehlo.maximum %a, %b : tensor<f32>
            stablehlo.return %m : tensor<f32>
        }}) {{dimensions = array<i64: 2>}} : (tensor<{hc}x{r}x{r}xf32>, tensor<f32>) -> tensor<{hc}x{r}xf32>
        %wmax_b = stablehlo.broadcast_in_dim %wmax, dims = [0, 1] : (tensor<{hc}x{r}xf32>) -> tensor<{hc}x{r}x{r}xf32>
        %wshifted = stablehlo.subtract %wscores, %wmax_b : tensor<{hc}x{r}x{r}xf32>
        %wexp = stablehlo.exponential %wshifted : tensor<{hc}x{r}x{r}xf32>
        %wzero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
        %wsum = \"stablehlo.reduce\"(%wexp, %wzero) ({{
          ^bb0(%a: tensor<f32>, %b: tensor<f32>):
            %s = stablehlo.add %a, %b : tensor<f32>
            stablehlo.return %s : tensor<f32>
        }}) {{dimensions = array<i64: 2>}} : (tensor<{hc}x{r}x{r}xf32>, tensor<f32>) -> tensor<{hc}x{r}xf32>
        %wsum_b = stablehlo.broadcast_in_dim %wsum, dims = [0, 1] : (tensor<{hc}x{r}xf32>) -> tensor<{hc}x{r}x{r}xf32>
        %wprobs_f32 = stablehlo.divide %wexp, %wsum_b : tensor<{hc}x{r}x{r}xf32>
        %wprobs = stablehlo.convert %wprobs_f32 : (tensor<{hc}x{r}x{r}xf32>) -> tensor<{hc}x{r}x{r}xbf16>
        %wpv_f32 = stablehlo.dot_general %wprobs, %wvc, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{hc}x{r}x{r}xbf16>, tensor<{hc}x{r}x{hd}xbf16>) -> tensor<{hc}x{r}x{hd}xf32>
        %wpv_bf16 = stablehlo.convert %wpv_f32 : (tensor<{hc}x{r}x{hd}xf32>) -> tensor<{hc}x{r}x{hd}xbf16>
        %wpv_4d = stablehlo.reshape %wpv_bf16 : (tensor<{hc}x{r}x{hd}xbf16>) -> tensor<1x{hc}x{r}x{hd}xbf16>"
        );
        if chunks == 1 {
            writeln!(
                out,
                "    %wqc = stablehlo.transpose %q_rot, dims = [1, 0, 2] : (tensor<{r}x{hc}x{hd}xbf16>) -> tensor<{hc}x{r}x{hd}xbf16>
    %wkc = stablehlo.transpose %k_rot, dims = [1, 0, 2] : (tensor<{r}x{hc}x{hd}xbf16>) -> tensor<{hc}x{r}x{hd}xbf16>
    %wvc = stablehlo.transpose %v_3d, dims = [1, 0, 2] : (tensor<{r}x{hc}x{hd}xbf16>) -> tensor<{hc}x{r}x{hd}xbf16>
{direct_body}"
            )?;
            return Ok("%wpv_4d");
        }
        writeln!(
            out,
            "    %q_4d = stablehlo.reshape %q_rot : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>
    %qt = stablehlo.transpose %q_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> {chunk_ty}
    %k_4d = stablehlo.reshape %k_rot : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>
    %kt = stablehlo.transpose %k_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> {chunk_ty}
    %v_4d = stablehlo.reshape %v_3d : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>
    %vt = stablehlo.transpose %v_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> {chunk_ty}
    %i_init = stablehlo.constant dense<0> : tensor<i32>
    %acc_init = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> {chunk_ty}
    %attn_while:5 = \"stablehlo.while\"(%i_init, %acc_init, %qt, %kt, %vt) ({{
      ^bb0(%wi: tensor<i32>, %wacc: {chunk_ty}, %wqt: {chunk_ty}, %wkt: {chunk_ty}, %wvt: {chunk_ty}):
        %wlim = stablehlo.constant dense<{chunks}> : tensor<i32>
        %wcond = stablehlo.compare LT, %wi, %wlim, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
        stablehlo.return %wcond : tensor<i1>
    }}, {{
      ^bb0(%wi: tensor<i32>, %wacc: {chunk_ty}, %wqt: {chunk_ty}, %wkt: {chunk_ty}, %wvt: {chunk_ty}):
        %wc0 = stablehlo.constant dense<0> : tensor<i32>
        %wc1 = stablehlo.constant dense<1> : tensor<i32>
        %wqc_4d = \"stablehlo.dynamic_slice\"(%wqt, %wi, %wc0, %wc0, %wc0) {{slice_sizes = array<i64: 1, {hc}, {r}, {hd}>}} : ({chunk_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{hc}x{r}x{hd}xbf16>
        %wqc = stablehlo.reshape %wqc_4d : (tensor<1x{hc}x{r}x{hd}xbf16>) -> tensor<{hc}x{r}x{hd}xbf16>
        %wkc_4d = \"stablehlo.dynamic_slice\"(%wkt, %wi, %wc0, %wc0, %wc0) {{slice_sizes = array<i64: 1, {hc}, {r}, {hd}>}} : ({chunk_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{hc}x{r}x{hd}xbf16>
        %wkc = stablehlo.reshape %wkc_4d : (tensor<1x{hc}x{r}x{hd}xbf16>) -> tensor<{hc}x{r}x{hd}xbf16>
        %wvc_4d = \"stablehlo.dynamic_slice\"(%wvt, %wi, %wc0, %wc0, %wc0) {{slice_sizes = array<i64: 1, {hc}, {r}, {hd}>}} : ({chunk_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{hc}x{r}x{hd}xbf16>
        %wvc = stablehlo.reshape %wvc_4d : (tensor<1x{hc}x{r}x{hd}xbf16>) -> tensor<{hc}x{r}x{hd}xbf16>
{direct_body}
        %wacc_next = \"stablehlo.dynamic_update_slice\"(%wacc, %wpv_4d, %wi, %wc0, %wc0, %wc0) : ({chunk_ty}, tensor<1x{hc}x{r}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> {chunk_ty}
        %wi_next = stablehlo.add %wi, %wc1 : tensor<i32>
        stablehlo.return %wi_next, %wacc_next, %wqt, %wkt, %wvt : tensor<i32>, {chunk_ty}, {chunk_ty}, {chunk_ty}, {chunk_ty}
    }}) : (tensor<i32>, {chunk_ty}, {chunk_ty}, {chunk_ty}, {chunk_ty}) -> (tensor<i32>, {chunk_ty}, {chunk_ty}, {chunk_ty}, {chunk_ty})"
        )?;
        return Ok("%attn_while#1");
    }
    let q_tiles = r.div_ceil(qt_size);
    let r_pad = q_tiles * qt_size;
    let pad_rows = r_pad - r;
    let q_chunk_ty = format!("tensor<{chunks}x{hc}x{r_pad}x{hd}xbf16>");
    let q_tile_acc_ty = format!("tensor<{hc}x{r_pad}x{hd}xbf16>");
    let kv_chunk_ty = format!("tensor<{hc}x{r}x{hd}xbf16>");
    let q_tile_ty = format!("tensor<{hc}x{qt_size}x{hd}xbf16>");
    let score_ty = format!("tensor<{hc}x{qt_size}x{r}xf32>");
    let prob_ty = format!("tensor<{hc}x{qt_size}x{r}xbf16>");
    let row_stat_ty = format!("tensor<{hc}x{qt_size}xf32>");

    #[cfg(not(test))]
    let (mask_block, score_var) = (String::new(), "%iscores_raw");
    #[cfg(test)]
    let (mask_block, score_var) = if mask_last_key_tile {
        let keep_keys = r - qt_size;
        (
            format!(
                "        %ik_1d = \"stablehlo.iota\"() {{iota_dimension = 0 : i64}} : () -> tensor<{r}xi32>
        %ik_lim_s = stablehlo.constant dense<{keep_keys}> : tensor<i32>
        %ik_lim = stablehlo.broadcast_in_dim %ik_lim_s, dims = [] : (tensor<i32>) -> tensor<{r}xi32>
        %ik_keep_1d = stablehlo.compare LT, %ik_1d, %ik_lim, SIGNED : (tensor<{r}xi32>, tensor<{r}xi32>) -> tensor<{r}xi1>
        %ik_keep = stablehlo.broadcast_in_dim %ik_keep_1d, dims = [2] : (tensor<{r}xi1>) -> tensor<{hc}x{qt_size}x{r}xi1>
        %ineg_inf_t = stablehlo.broadcast_in_dim %ineg_inf, dims = [] : (tensor<f32>) -> {score_ty}
        %iscores = \"stablehlo.select\"(%ik_keep, %iscores_raw, %ineg_inf_t) : (tensor<{hc}x{qt_size}x{r}xi1>, {score_ty}, {score_ty}) -> {score_ty}\n"
            ),
            "%iscores",
        )
    } else {
        (String::new(), "%iscores_raw")
    };
    let slice_line = if pad_rows > 0 {
        format!(
            "        %wacc_chunk = \"stablehlo.slice\"(%q_while#1) {{start_indices = array<i64: 0, 0, 0>, limit_indices = array<i64: {hc}, {r}, {hd}>, strides = array<i64: 1, 1, 1>}} : ({q_tile_acc_ty}) -> {kv_chunk_ty}
        %wpv_4d = stablehlo.reshape %wacc_chunk : ({kv_chunk_ty}) -> tensor<1x{hc}x{r}x{hd}xbf16>"
        )
    } else {
        format!(
            "        %wpv_4d = stablehlo.reshape %q_while#1 : ({kv_chunk_ty}) -> tensor<1x{hc}x{r}x{hd}xbf16>"
        )
    };
    let qtiled_body = format!(
        "        %wzero_f = stablehlo.constant dense<0.000000e+00> : tensor<f32>
        %wzero_bf16 = stablehlo.convert %wzero_f : (tensor<f32>) -> tensor<bf16>
        %qacc_init = stablehlo.broadcast_in_dim %wzero_bf16, dims = [] : (tensor<bf16>) -> {q_tile_acc_ty}
        %q_while:5 = \"stablehlo.while\"(%wc0, %qacc_init, %wqc_pad, %wkc, %wvc) ({{
          ^bb0(%qi: tensor<i32>, %qacc: {q_tile_acc_ty}, %qqc: {q_tile_acc_ty}, %qkc: {kv_chunk_ty}, %qvc: {kv_chunk_ty}):
            %qlim = stablehlo.constant dense<{q_tiles}> : tensor<i32>
            %qcond = stablehlo.compare LT, %qi, %qlim, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
            stablehlo.return %qcond : tensor<i1>
        }}, {{
          ^bb0(%qi: tensor<i32>, %qacc: {q_tile_acc_ty}, %qqc: {q_tile_acc_ty}, %qkc: {kv_chunk_ty}, %qvc: {kv_chunk_ty}):
            %ic0 = stablehlo.constant dense<0> : tensor<i32>
            %ic1 = stablehlo.constant dense<1> : tensor<i32>
            %iqstep = stablehlo.constant dense<{qt_size}> : tensor<i32>
            %iqoff = stablehlo.multiply %qi, %iqstep : tensor<i32>
            %iqtile = \"stablehlo.dynamic_slice\"(%qqc, %ic0, %iqoff, %ic0) {{slice_sizes = array<i64: {hc}, {qt_size}, {hd}>}} : ({q_tile_acc_ty}, tensor<i32>, tensor<i32>, tensor<i32>) -> {q_tile_ty}
            %iqk = stablehlo.dot_general %iqtile, %qkc, batching_dims = [0] x [0], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : ({q_tile_ty}, {kv_chunk_ty}) -> {score_ty}
            %iscale_s = stablehlo.constant dense<{scale_hex}> : tensor<f32>
            %iscale = stablehlo.broadcast_in_dim %iscale_s, dims = [] : (tensor<f32>) -> {score_ty}
            %iscores_raw = stablehlo.multiply %iqk, %iscale : {score_ty}
            %ineg_inf = stablehlo.constant dense<0xFF800000> : tensor<f32>
{mask_block}            %imax = \"stablehlo.reduce\"({score_var}, %ineg_inf) ({{
              ^bb0(%a: tensor<f32>, %b: tensor<f32>):
                %m = stablehlo.maximum %a, %b : tensor<f32>
                stablehlo.return %m : tensor<f32>
            }}) {{dimensions = array<i64: 2>}} : ({score_ty}, tensor<f32>) -> {row_stat_ty}
            %imax_b = stablehlo.broadcast_in_dim %imax, dims = [0, 1] : ({row_stat_ty}) -> {score_ty}
            %ishifted = stablehlo.subtract {score_var}, %imax_b : {score_ty}
            %iexp = stablehlo.exponential %ishifted : {score_ty}
            %izero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
            %isum = \"stablehlo.reduce\"(%iexp, %izero) ({{
              ^bb0(%a: tensor<f32>, %b: tensor<f32>):
                %s = stablehlo.add %a, %b : tensor<f32>
                stablehlo.return %s : tensor<f32>
            }}) {{dimensions = array<i64: 2>}} : ({score_ty}, tensor<f32>) -> {row_stat_ty}
            %isum_b = stablehlo.broadcast_in_dim %isum, dims = [0, 1] : ({row_stat_ty}) -> {score_ty}
            %iprobs_f32 = stablehlo.divide %iexp, %isum_b : {score_ty}
            %iprobs = stablehlo.convert %iprobs_f32 : ({score_ty}) -> {prob_ty}
            %ipv_f32 = stablehlo.dot_general %iprobs, %qvc, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : ({prob_ty}, {kv_chunk_ty}) -> tensor<{hc}x{qt_size}x{hd}xf32>
            %ipv_bf16 = stablehlo.convert %ipv_f32 : (tensor<{hc}x{qt_size}x{hd}xf32>) -> {q_tile_ty}
            %qacc_next = \"stablehlo.dynamic_update_slice\"(%qacc, %ipv_bf16, %ic0, %iqoff, %ic0) : ({q_tile_acc_ty}, {q_tile_ty}, tensor<i32>, tensor<i32>, tensor<i32>) -> {q_tile_acc_ty}
            %qi_next = stablehlo.add %qi, %ic1 : tensor<i32>
            stablehlo.return %qi_next, %qacc_next, %qqc, %qkc, %qvc : tensor<i32>, {q_tile_acc_ty}, {q_tile_acc_ty}, {kv_chunk_ty}, {kv_chunk_ty}
        }}) : (tensor<i32>, {q_tile_acc_ty}, {q_tile_acc_ty}, {kv_chunk_ty}, {kv_chunk_ty}) -> (tensor<i32>, {q_tile_acc_ty}, {q_tile_acc_ty}, {kv_chunk_ty}, {kv_chunk_ty})"
    );

    if chunks == 1 {
        if pad_rows > 0 {
            writeln!(
                out,
                "    %qt_unpad = stablehlo.transpose %q_rot, dims = [1, 0, 2] : (tensor<{r}x{hc}x{hd}xbf16>) -> {kv_chunk_ty}
    %q_pad_zeros = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> tensor<{hc}x{pad_rows}x{hd}xbf16>
    %wqc_pad = \"stablehlo.concatenate\"(%qt_unpad, %q_pad_zeros) {{dimension = 1 : i64}} : ({kv_chunk_ty}, tensor<{hc}x{pad_rows}x{hd}xbf16>) -> {q_tile_acc_ty}"
            )?;
        } else {
            writeln!(
                out,
                "    %wqc_pad = stablehlo.transpose %q_rot, dims = [1, 0, 2] : (tensor<{r}x{hc}x{hd}xbf16>) -> {q_tile_acc_ty}"
            )?;
        }
        writeln!(
            out,
            "    %wkc = stablehlo.transpose %k_rot, dims = [1, 0, 2] : (tensor<{r}x{hc}x{hd}xbf16>) -> {kv_chunk_ty}
    %wvc = stablehlo.transpose %v_3d, dims = [1, 0, 2] : (tensor<{r}x{hc}x{hd}xbf16>) -> {kv_chunk_ty}
    %wc0 = stablehlo.constant dense<0> : tensor<i32>
{qtiled_body}
{slice_line}"
        )?;
        return Ok("%wpv_4d");
    }

    writeln!(
        out,
        "    %q_4d = stablehlo.reshape %q_rot : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>"
    )?;
    if pad_rows > 0 {
        writeln!(
            out,
            "    %qt_unpad = stablehlo.transpose %q_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> {chunk_ty}
    %q_pad_zeros = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> tensor<{chunks}x{hc}x{pad_rows}x{hd}xbf16>
    %qt = \"stablehlo.concatenate\"(%qt_unpad, %q_pad_zeros) {{dimension = 2 : i64}} : ({chunk_ty}, tensor<{chunks}x{hc}x{pad_rows}x{hd}xbf16>) -> {q_chunk_ty}"
        )?;
    } else {
        writeln!(
            out,
            "    %qt = stablehlo.transpose %q_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> {q_chunk_ty}"
        )?;
    }

    writeln!(
        out,
        "    %k_4d = stablehlo.reshape %k_rot : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>
    %kt = stablehlo.transpose %k_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> {chunk_ty}
    %v_4d = stablehlo.reshape %v_3d : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>
    %vt = stablehlo.transpose %v_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> {chunk_ty}
    %i_init = stablehlo.constant dense<0> : tensor<i32>
    %acc_init = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> {chunk_ty}
    %attn_while:5 = \"stablehlo.while\"(%i_init, %acc_init, %qt, %kt, %vt) ({{
      ^bb0(%wi: tensor<i32>, %wacc: {chunk_ty}, %wqt: {q_chunk_ty}, %wkt: {chunk_ty}, %wvt: {chunk_ty}):
        %wlim = stablehlo.constant dense<{chunks}> : tensor<i32>
        %wcond = stablehlo.compare LT, %wi, %wlim, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
        stablehlo.return %wcond : tensor<i1>
    }}, {{
      ^bb0(%wi: tensor<i32>, %wacc: {chunk_ty}, %wqt: {q_chunk_ty}, %wkt: {chunk_ty}, %wvt: {chunk_ty}):
        %wc0 = stablehlo.constant dense<0> : tensor<i32>
        %wc1 = stablehlo.constant dense<1> : tensor<i32>
        %wqc_4d = \"stablehlo.dynamic_slice\"(%wqt, %wi, %wc0, %wc0, %wc0) {{slice_sizes = array<i64: 1, {hc}, {r_pad}, {hd}>}} : ({q_chunk_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{hc}x{r_pad}x{hd}xbf16>
        %wqc_pad = stablehlo.reshape %wqc_4d : (tensor<1x{hc}x{r_pad}x{hd}xbf16>) -> {q_tile_acc_ty}
        %wkc_4d = \"stablehlo.dynamic_slice\"(%wkt, %wi, %wc0, %wc0, %wc0) {{slice_sizes = array<i64: 1, {hc}, {r}, {hd}>}} : ({chunk_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{hc}x{r}x{hd}xbf16>
        %wkc = stablehlo.reshape %wkc_4d : (tensor<1x{hc}x{r}x{hd}xbf16>) -> {kv_chunk_ty}
        %wvc_4d = \"stablehlo.dynamic_slice\"(%wvt, %wi, %wc0, %wc0, %wc0) {{slice_sizes = array<i64: 1, {hc}, {r}, {hd}>}} : ({chunk_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{hc}x{r}x{hd}xbf16>
        %wvc = stablehlo.reshape %wvc_4d : (tensor<1x{hc}x{r}x{hd}xbf16>) -> {kv_chunk_ty}
{qtiled_body}
{slice_line}
        %wacc_next = \"stablehlo.dynamic_update_slice\"(%wacc, %wpv_4d, %wi, %wc0, %wc0, %wc0) : ({chunk_ty}, tensor<1x{hc}x{r}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> {chunk_ty}
        %wi_next = stablehlo.add %wi, %wc1 : tensor<i32>
        stablehlo.return %wi_next, %wacc_next, %wqt, %wkt, %wvt : tensor<i32>, {chunk_ty}, {q_chunk_ty}, {chunk_ty}, {chunk_ty}
    }}) : (tensor<i32>, {chunk_ty}, {q_chunk_ty}, {chunk_ty}, {chunk_ty}) -> (tensor<i32>, {chunk_ty}, {q_chunk_ty}, {chunk_ty}, {chunk_ty})"
    )?;
    Ok("%attn_while#1")
}

fn f32_hex(v: f32) -> String {
    format!("0x{:08X}", v.to_bits())
}

fn push_adaln_segments(
    out: &mut String,
    segment_rows: &[usize],
    spec: &DitBlockHloSpec,
) -> Result<()> {
    let pairs = spec.adaln_pairs;
    let hidden = spec.hidden;
    let mut parts = Vec::with_capacity(segment_rows.len());
    let mut types = Vec::with_capacity(segment_rows.len());
    for (idx, &seg_len) in segment_rows.iter().enumerate() {
        let next = idx + 1;
        writeln!(
            out,
            "    %adaln_seg_{idx}_3d = \"stablehlo.slice\"(%adaln) {{start_indices = array<i64: {idx}, 0, 0>, limit_indices = array<i64: {next}, 6, {hidden}>, strides = array<i64: 1, 1, 1>}} : (tensor<{pairs}x6x{hidden}xbf16>) -> tensor<1x6x{hidden}xbf16>
    %adaln_seg_{idx}_2d = stablehlo.reshape %adaln_seg_{idx}_3d : (tensor<1x6x{hidden}xbf16>) -> tensor<6x{hidden}xbf16>
    %adaln_seg_{idx} = stablehlo.broadcast_in_dim %adaln_seg_{idx}_2d, dims = [1, 2] : (tensor<6x{hidden}xbf16>) -> tensor<{seg_len}x6x{hidden}xbf16>"
        )?;
        parts.push(format!("%adaln_seg_{idx}"));
        types.push(format!("tensor<{seg_len}x6x{hidden}xbf16>"));
    }
    if segment_rows.len() == 1 {
        writeln!(
            out,
            "    %adaln_rows = stablehlo.reshape %adaln_seg_0 : (tensor<{}x6x{hidden}xbf16>) -> tensor<{}x6x{hidden}xbf16>",
            spec.rows, spec.rows
        )?;
    } else {
        writeln!(
            out,
            "    %adaln_rows = \"stablehlo.concatenate\"({}) {{dimension = 0 : i64}} : ({}) -> tensor<{}x6x{hidden}xbf16>",
            parts.join(", "),
            types.join(", "),
            spec.rows
        )?;
    }
    Ok(())
}

fn push_adaln_slot(
    out: &mut String,
    name: &str,
    slot: usize,
    spec: &DitBlockHloSpec,
) -> Result<()> {
    let rows = spec.rows;
    let hidden = spec.hidden;
    let next_slot = slot + 1;
    writeln!(
        out,
        "    %{name}_3d = \"stablehlo.slice\"(%adaln_rows) {{start_indices = array<i64: 0, {slot}, 0>, limit_indices = array<i64: {rows}, {next_slot}, {hidden}>, strides = array<i64: 1, 1, 1>}} : (tensor<{rows}x6x{hidden}xbf16>) -> tensor<{rows}x1x{hidden}xbf16>
    %{name} = stablehlo.reshape %{name}_3d : (tensor<{rows}x1x{hidden}xbf16>) -> tensor<{rows}x{hidden}xbf16>"
    )?;
    Ok(())
}

/// Emits BF16->F32->BF16 RMSNorm over the trailing axis `dim` for rank `leading_dims.len() + 1`.
fn push_rms_norm_bf16(
    out: &mut String,
    (prefix, input, weight): (&str, &str, &str),
    leading_dims: &[usize],
    dim: usize,
    eps: f32,
) -> Result<()> {
    ensure!(
        !leading_dims.is_empty() && leading_dims.iter().all(|&d| d > 0) && dim > 0,
        "rms_norm dims must be positive: leading={leading_dims:?} dim={dim}"
    );
    ensure!(eps.is_finite() && eps > 0.0, "rms_norm eps invalid: {eps}");
    let reduce_dim = leading_dims.len();
    let mut lead_shape = String::new();
    let mut lead_axes = String::new();
    for (idx, &d) in leading_dims.iter().enumerate() {
        if idx > 0 {
            lead_shape.push('x');
            lead_axes.push_str(", ");
        }
        write!(lead_shape, "{d}")?;
        write!(lead_axes, "{idx}")?;
    }
    let full_shape = format!("{lead_shape}x{dim}");
    let inv_d = f32_hex(1.0f32 / dim as f32);
    let eps_hex = f32_hex(eps);
    writeln!(
        out,
        "    %{prefix}_f32 = stablehlo.convert {input} : (tensor<{full_shape}xbf16>) -> tensor<{full_shape}xf32>
    %{prefix}_sq = stablehlo.multiply %{prefix}_f32, %{prefix}_f32 : tensor<{full_shape}xf32>
    %{prefix}_sum = \"stablehlo.reduce\"(%{prefix}_sq, %f32_zero) ({{
      ^bb0(%a: tensor<f32>, %b: tensor<f32>):
        %s = stablehlo.add %a, %b : tensor<f32>
        stablehlo.return %s : tensor<f32>
    }}) {{dimensions = array<i64: {reduce_dim}>}} : (tensor<{full_shape}xf32>, tensor<f32>) -> tensor<{lead_shape}xf32>
    %{prefix}_inv_s = stablehlo.constant dense<{inv_d}> : tensor<f32>
    %{prefix}_inv = stablehlo.broadcast_in_dim %{prefix}_inv_s, dims = [] : (tensor<f32>) -> tensor<{lead_shape}xf32>
    %{prefix}_mean = stablehlo.multiply %{prefix}_sum, %{prefix}_inv : tensor<{lead_shape}xf32>
    %{prefix}_eps_s = stablehlo.constant dense<{eps_hex}> : tensor<f32>
    %{prefix}_eps = stablehlo.broadcast_in_dim %{prefix}_eps_s, dims = [] : (tensor<f32>) -> tensor<{lead_shape}xf32>
    %{prefix}_var = stablehlo.add %{prefix}_mean, %{prefix}_eps : tensor<{lead_shape}xf32>
    %{prefix}_rstd = stablehlo.rsqrt %{prefix}_var : tensor<{lead_shape}xf32>
    %{prefix}_rstd_b = stablehlo.broadcast_in_dim %{prefix}_rstd, dims = [{lead_axes}] : (tensor<{lead_shape}xf32>) -> tensor<{full_shape}xf32>
    %{prefix}_norm = stablehlo.multiply %{prefix}_f32, %{prefix}_rstd_b : tensor<{full_shape}xf32>
    %{prefix}_wf32 = stablehlo.convert {weight} : (tensor<{dim}xbf16>) -> tensor<{dim}xf32>
    %{prefix}_wb = stablehlo.broadcast_in_dim %{prefix}_wf32, dims = [{reduce_dim}] : (tensor<{dim}xf32>) -> tensor<{full_shape}xf32>
    %{prefix}_scaled = stablehlo.multiply %{prefix}_norm, %{prefix}_wb : tensor<{full_shape}xf32>
    %{prefix} = stablehlo.convert %{prefix}_scaled : (tensor<{full_shape}xf32>) -> tensor<{full_shape}xbf16>"
    )?;
    Ok(())
}

fn push_rope_3d(out: &mut String, prefix: &str, input: &str, spec: &DitBlockHloSpec) -> Result<()> {
    let rows = spec.rows;
    let heads = spec.heads;
    let head_dim = spec.head_dim;
    let rotary_dim = spec.rotary_dim;
    let half = rotary_dim / 2;
    let pass = head_dim - rotary_dim;
    writeln!(
        out,
        "    %{prefix}_x1 = \"stablehlo.slice\"({input}) {{start_indices = array<i64: 0, 0, 0>, limit_indices = array<i64: {rows}, {heads}, {half}>, strides = array<i64: 1, 1, 1>}} : (tensor<{rows}x{heads}x{head_dim}xbf16>) -> tensor<{rows}x{heads}x{half}xbf16>"
    )?;
    writeln!(
        out,
        "    %{prefix}_x2 = \"stablehlo.slice\"({input}) {{start_indices = array<i64: 0, 0, {half}>, limit_indices = array<i64: {rows}, {heads}, {rotary_dim}>, strides = array<i64: 1, 1, 1>}} : (tensor<{rows}x{heads}x{head_dim}xbf16>) -> tensor<{rows}x{heads}x{half}xbf16>"
    )?;
    writeln!(
        out,
        "    %{prefix}_t1 = stablehlo.multiply %{prefix}_x1, %cos_b : tensor<{rows}x{heads}x{half}xbf16>"
    )?;
    writeln!(
        out,
        "    %{prefix}_t2 = stablehlo.multiply %{prefix}_x2, %sin_b : tensor<{rows}x{heads}x{half}xbf16>"
    )?;
    writeln!(
        out,
        "    %{prefix}_lo = stablehlo.subtract %{prefix}_t1, %{prefix}_t2 : tensor<{rows}x{heads}x{half}xbf16>"
    )?;
    writeln!(
        out,
        "    %{prefix}_t3 = stablehlo.multiply %{prefix}_x2, %cos_b : tensor<{rows}x{heads}x{half}xbf16>"
    )?;
    writeln!(
        out,
        "    %{prefix}_t4 = stablehlo.multiply %{prefix}_x1, %sin_b : tensor<{rows}x{heads}x{half}xbf16>"
    )?;
    writeln!(
        out,
        "    %{prefix}_hi = stablehlo.add %{prefix}_t3, %{prefix}_t4 : tensor<{rows}x{heads}x{half}xbf16>"
    )?;
    if pass > 0 {
        writeln!(
            out,
            "    %{prefix}_xp = \"stablehlo.slice\"({input}) {{start_indices = array<i64: 0, 0, {rotary_dim}>, limit_indices = array<i64: {rows}, {heads}, {head_dim}>, strides = array<i64: 1, 1, 1>}} : (tensor<{rows}x{heads}x{head_dim}xbf16>) -> tensor<{rows}x{heads}x{pass}xbf16>"
        )?;
        writeln!(
            out,
            "    %{prefix} = \"stablehlo.concatenate\"(%{prefix}_lo, %{prefix}_hi, %{prefix}_xp) {{dimension = 2 : i64}} : (tensor<{rows}x{heads}x{half}xbf16>, tensor<{rows}x{heads}x{half}xbf16>, tensor<{rows}x{heads}x{pass}xbf16>) -> tensor<{rows}x{heads}x{head_dim}xbf16>"
        )?;
    } else {
        writeln!(
            out,
            "    %{prefix} = \"stablehlo.concatenate\"(%{prefix}_lo, %{prefix}_hi) {{dimension = 2 : i64}} : (tensor<{rows}x{heads}x{half}xbf16>, tensor<{rows}x{heads}x{half}xbf16>) -> tensor<{rows}x{heads}x{head_dim}xbf16>"
        )?;
    }
    Ok(())
}

/// Emits F32 `proj_in` (`precision = [HIGHEST, HIGHEST]`) + BF16 cast + `[text | image]` concat.
pub fn emit_h3_dit_proj_in_pack(
    text_rows: usize,
    img_rows: usize,
    patch_dim: usize,
    hidden: usize,
) -> Result<String> {
    ensure!(
        text_rows > 0 && img_rows > 0 && patch_dim > 0 && hidden > 0,
        "proj_in dims must be positive: text={text_rows} img={img_rows} patch={patch_dim} hidden={hidden}"
    );
    let total = text_rows + img_rows;
    Ok(format!(
        "\
module @ff_h3_dit_proj_in_pack {{
  func.func public @main(
    %text: tensor<{text_rows}x{hidden}xbf16>,
    %latents: tensor<{img_rows}x{patch_dim}xf32>,
    %w: tensor<{hidden}x{patch_dim}xf32>,
    %b: tensor<{hidden}xf32>
  ) -> tensor<{total}x{hidden}xbf16> {{
    %dot = stablehlo.dot_general %latents, %w, contracting_dims = [1] x [1], precision = [HIGHEST, HIGHEST] : (tensor<{img_rows}x{patch_dim}xf32>, tensor<{hidden}x{patch_dim}xf32>) -> tensor<{img_rows}x{hidden}xf32>
    %b_b = stablehlo.broadcast_in_dim %b, dims = [1] : (tensor<{hidden}xf32>) -> tensor<{img_rows}x{hidden}xf32>
    %img_f32 = stablehlo.add %dot, %b_b : tensor<{img_rows}x{hidden}xf32>
    %img = stablehlo.convert %img_f32 : (tensor<{img_rows}x{hidden}xf32>) -> tensor<{img_rows}x{hidden}xbf16>
    %out = \"stablehlo.concatenate\"(%text, %img) {{dimension = 0 : i64}} : (tensor<{text_rows}x{hidden}xbf16>, tensor<{img_rows}x{hidden}xbf16>) -> tensor<{total}x{hidden}xbf16>
    func.return %out : tensor<{total}x{hidden}xbf16>
  }}
}}
"
    ))
}

/// Emits BF16 `context_embedder`: `bf16(f32_acc(X @ W^T) + f32(bias))`.
pub fn emit_h3_dit_context_embedder(rows: usize, text_dim: usize, hidden: usize) -> Result<String> {
    ensure!(
        rows > 0 && text_dim > 0 && hidden > 0,
        "context_embedder dims must be positive: ({rows}, {text_dim}, {hidden})"
    );
    Ok(format!(
        "\
module @ff_h3_dit_context_embedder {{
  func.func public @main(
    %x: tensor<{rows}x{text_dim}xbf16>,
    %w: tensor<{hidden}x{text_dim}xbf16>,
    %b: tensor<{hidden}xbf16>
  ) -> tensor<{rows}x{hidden}xbf16> {{
    %acc = stablehlo.dot_general %x, %w, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{rows}x{text_dim}xbf16>, tensor<{hidden}x{text_dim}xbf16>) -> tensor<{rows}x{hidden}xf32>
    %b_f32 = stablehlo.convert %b : (tensor<{hidden}xbf16>) -> tensor<{hidden}xf32>
    %b_b = stablehlo.broadcast_in_dim %b_f32, dims = [1] : (tensor<{hidden}xf32>) -> tensor<{rows}x{hidden}xf32>
    %sum = stablehlo.add %acc, %b_b : tensor<{rows}x{hidden}xf32>
    %out = stablehlo.convert %sum : (tensor<{rows}x{hidden}xf32>) -> tensor<{rows}x{hidden}xbf16>
    func.return %out : tensor<{rows}x{hidden}xbf16>
  }}
}}
"
    ))
}

/// Emits BF16 RMSNorm with F32 variance (`token_refiner.final_norm`).
pub fn emit_bf16_rms_norm(rows: usize, dim: usize, eps: f32) -> Result<String> {
    ensure!(rows > 0 && dim > 0, "rms_norm dims must be positive");
    ensure!(eps.is_finite() && eps > 0.0, "rms_norm eps invalid: {eps}");
    let mut out = String::with_capacity(2048);
    writeln!(
        out,
        "module @ff_bf16_rms_norm {{
  func.func public @main(%x: tensor<{rows}x{dim}xbf16>, %w: tensor<{dim}xbf16>) -> tensor<{rows}x{dim}xbf16> {{
    %f32_zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>"
    )?;
    push_rms_norm_bf16(&mut out, ("n", "%x", "%w"), &[rows], dim, eps)?;
    writeln!(
        out,
        "    func.return %n : tensor<{rows}x{dim}xbf16>\n  }}\n}}"
    )?;
    Ok(out)
}

/// Emits one plain pre-norm BF16 `token_refiner` block (no AdaLN, no RoPE, bidirectional SDPA, SwiGLU).
pub fn emit_h3_dit_refiner_block(spec: &DitRefinerBlockHloSpec) -> Result<String> {
    let r = spec.rows;
    let d = spec.hidden;
    let h = spec.heads;
    let hd = spec.head_dim;
    let f = spec.ffn;
    let hc = spec.head_chunk;
    let lr = spec.lora_rank;
    ensure!(
        r > 0 && d > 0 && h > 0 && hd > 0 && f > 0,
        "refiner block dims must be positive: {spec:?}"
    );
    ensure!(
        hc > 0 && h.is_multiple_of(hc),
        "head_chunk {hc} must divide heads {h}"
    );
    ensure!(
        spec.norm_eps.is_finite()
            && spec.norm_eps > 0.0
            && spec.qk_norm_eps.is_finite()
            && spec.qk_norm_eps > 0.0,
        "refiner RMSNorm eps invalid"
    );
    let width = h * hd;
    let chunks = h / hc;
    let ffn2 = 2 * f;
    let scale_hex = f32_hex(1.0f32 / (hd as f32).sqrt());
    let chunk_ty = format!("tensor<{chunks}x{hc}x{r}x{hd}xbf16>");

    let mut out = String::with_capacity(16_384);
    writeln!(
        out,
        "module @ff_h3_dit_refiner_block {{
  func.func public @main(
    %x: tensor<{r}x{d}xbf16>,
    %norm1_w: tensor<{d}xbf16>,
    %wq: tensor<{width}x{d}xbf16>,
    %wk: tensor<{width}x{d}xbf16>,
    %wv: tensor<{width}x{d}xbf16>,
    %norm_q_w: tensor<{hd}xbf16>,
    %norm_k_w: tensor<{hd}xbf16>,
    %wout: tensor<{d}x{width}xbf16>,
    %norm2_w: tensor<{d}xbf16>,
    %wff0: tensor<{ffn2}x{d}xbf16>,
    %wff2: tensor<{d}x{f}xbf16>{}
  ) -> tensor<{r}x{d}xbf16> {{
    %f32_zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>",
        if lr > 0 {
            format!(
                ",
    %lora_scale: tensor<1xf32>,
    %wq_a: tensor<{lr}x{d}xbf16>,
    %wq_b: tensor<{width}x{lr}xbf16>,
    %wk_a: tensor<{lr}x{d}xbf16>,
    %wk_b: tensor<{width}x{lr}xbf16>,
    %wv_a: tensor<{lr}x{d}xbf16>,
    %wv_b: tensor<{width}x{lr}xbf16>,
    %wout_a: tensor<{lr}x{width}xbf16>,
    %wout_b: tensor<{d}x{lr}xbf16>,
    %wff0_a: tensor<{lr}x{d}xbf16>,
    %wff0_b: tensor<{ffn2}x{lr}xbf16>,
    %wff2_a: tensor<{lr}x{f}xbf16>,
    %wff2_b: tensor<{d}x{lr}xbf16>"
            )
        } else {
            String::new()
        }
    )?;
    if lr > 0 {
        writeln!(
            out,
            "    %lora_scale_s = stablehlo.reshape %lora_scale : (tensor<1xf32>) -> tensor<f32>"
        )?;
    }
    push_rms_norm_bf16(&mut out, ("h1", "%x", "%norm1_w"), &[r], d, spec.norm_eps)?;
    let q_lora = (lr > 0).then_some(("%wq_a", "%wq_b", "%lora_scale_s", lr));
    let k_lora = (lr > 0).then_some(("%wk_a", "%wk_b", "%lora_scale_s", lr));
    let v_lora = (lr > 0).then_some(("%wv_a", "%wv_b", "%lora_scale_s", lr));
    push_bf16_linear(
        &mut out,
        "    ",
        ("q_2d", "%h1", "%wq"),
        (r, d, width),
        q_lora,
    )?;
    writeln!(
        out,
        "    %q_3d = stablehlo.reshape %q_2d : (tensor<{r}x{width}xbf16>) -> tensor<{r}x{h}x{hd}xbf16>"
    )?;
    push_bf16_linear(
        &mut out,
        "    ",
        ("k_2d", "%h1", "%wk"),
        (r, d, width),
        k_lora,
    )?;
    writeln!(
        out,
        "    %k_3d = stablehlo.reshape %k_2d : (tensor<{r}x{width}xbf16>) -> tensor<{r}x{h}x{hd}xbf16>"
    )?;
    push_bf16_linear(
        &mut out,
        "    ",
        ("v_2d", "%h1", "%wv"),
        (r, d, width),
        v_lora,
    )?;
    writeln!(
        out,
        "    %v_3d = stablehlo.reshape %v_2d : (tensor<{r}x{width}xbf16>) -> tensor<{r}x{h}x{hd}xbf16>"
    )?;
    push_rms_norm_bf16(
        &mut out,
        ("qn", "%q_3d", "%norm_q_w"),
        &[r, h],
        hd,
        spec.qk_norm_eps,
    )?;
    push_rms_norm_bf16(
        &mut out,
        ("kn", "%k_3d", "%norm_k_w"),
        &[r, h],
        hd,
        spec.qk_norm_eps,
    )?;
    if chunks == 1 {
        writeln!(
            out,
            "    %qt = stablehlo.transpose %qn, dims = [1, 0, 2] : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{h}x{r}x{hd}xbf16>
    %kt = stablehlo.transpose %kn, dims = [1, 0, 2] : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{h}x{r}x{hd}xbf16>
    %vt = stablehlo.transpose %v_3d, dims = [1, 0, 2] : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{h}x{r}x{hd}xbf16>
    %qk = stablehlo.dot_general %qt, %kt, batching_dims = [0] x [0], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<{h}x{r}x{hd}xbf16>, tensor<{h}x{r}x{hd}xbf16>) -> tensor<{h}x{r}x{r}xf32>
    %scale_s = stablehlo.constant dense<{scale_hex}> : tensor<f32>
    %scale = stablehlo.broadcast_in_dim %scale_s, dims = [] : (tensor<f32>) -> tensor<{h}x{r}x{r}xf32>
    %scores = stablehlo.multiply %qk, %scale : tensor<{h}x{r}x{r}xf32>
    %neg_inf = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %max = \"stablehlo.reduce\"(%scores, %neg_inf) ({{
      ^bb0(%a: tensor<f32>, %b: tensor<f32>):
        %m = stablehlo.maximum %a, %b : tensor<f32>
        stablehlo.return %m : tensor<f32>
    }}) {{dimensions = array<i64: 2>}} : (tensor<{h}x{r}x{r}xf32>, tensor<f32>) -> tensor<{h}x{r}xf32>
    %max_b = stablehlo.broadcast_in_dim %max, dims = [0, 1] : (tensor<{h}x{r}xf32>) -> tensor<{h}x{r}x{r}xf32>
    %shifted = stablehlo.subtract %scores, %max_b : tensor<{h}x{r}x{r}xf32>
    %exp = stablehlo.exponential %shifted : tensor<{h}x{r}x{r}xf32>
    %sum = \"stablehlo.reduce\"(%exp, %f32_zero) ({{
      ^bb0(%a: tensor<f32>, %b: tensor<f32>):
        %s = stablehlo.add %a, %b : tensor<f32>
        stablehlo.return %s : tensor<f32>
    }}) {{dimensions = array<i64: 2>}} : (tensor<{h}x{r}x{r}xf32>, tensor<f32>) -> tensor<{h}x{r}xf32>
    %sum_b = stablehlo.broadcast_in_dim %sum, dims = [0, 1] : (tensor<{h}x{r}xf32>) -> tensor<{h}x{r}x{r}xf32>
    %probs_f32 = stablehlo.divide %exp, %sum_b : tensor<{h}x{r}x{r}xf32>
    %probs = stablehlo.convert %probs_f32 : (tensor<{h}x{r}x{r}xf32>) -> tensor<{h}x{r}x{r}xbf16>
    %pv_f32 = stablehlo.dot_general %probs, %vt, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{h}x{r}x{r}xbf16>, tensor<{h}x{r}x{hd}xbf16>) -> tensor<{h}x{r}x{hd}xf32>
    %pv_bf16 = stablehlo.convert %pv_f32 : (tensor<{h}x{r}x{hd}xf32>) -> tensor<{h}x{r}x{hd}xbf16>
    %attn_t = stablehlo.transpose %pv_bf16, dims = [1, 0, 2] : (tensor<{h}x{r}x{hd}xbf16>) -> tensor<{r}x{h}x{hd}xbf16>
    %attn_flat = stablehlo.reshape %attn_t : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{width}xbf16>"
        )?;
    } else {
        writeln!(
            out,
            "    %q_4d = stablehlo.reshape %qn : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>
    %qt = stablehlo.transpose %q_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> {chunk_ty}
    %k_4d = stablehlo.reshape %kn : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>
    %kt = stablehlo.transpose %k_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> {chunk_ty}
    %v_4d = stablehlo.reshape %v_3d : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>
    %vt = stablehlo.transpose %v_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> {chunk_ty}
    %i_init = stablehlo.constant dense<0> : tensor<i32>
    %bf16_zero_s = stablehlo.convert %f32_zero : (tensor<f32>) -> tensor<bf16>
    %acc_init = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> {chunk_ty}
    %attn_while:5 = \"stablehlo.while\"(%i_init, %acc_init, %qt, %kt, %vt) ({{
      ^bb0(%wi: tensor<i32>, %wacc: {chunk_ty}, %wqt: {chunk_ty}, %wkt: {chunk_ty}, %wvt: {chunk_ty}):
        %wlim = stablehlo.constant dense<{chunks}> : tensor<i32>
        %wcond = stablehlo.compare LT, %wi, %wlim, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
        stablehlo.return %wcond : tensor<i1>
    }}, {{
      ^bb0(%wi: tensor<i32>, %wacc: {chunk_ty}, %wqt: {chunk_ty}, %wkt: {chunk_ty}, %wvt: {chunk_ty}):
        %wc0 = stablehlo.constant dense<0> : tensor<i32>
        %wc1 = stablehlo.constant dense<1> : tensor<i32>
        %wqc_4d = \"stablehlo.dynamic_slice\"(%wqt, %wi, %wc0, %wc0, %wc0) {{slice_sizes = array<i64: 1, {hc}, {r}, {hd}>}} : ({chunk_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{hc}x{r}x{hd}xbf16>
        %wqc = stablehlo.reshape %wqc_4d : (tensor<1x{hc}x{r}x{hd}xbf16>) -> tensor<{hc}x{r}x{hd}xbf16>
        %wkc_4d = \"stablehlo.dynamic_slice\"(%wkt, %wi, %wc0, %wc0, %wc0) {{slice_sizes = array<i64: 1, {hc}, {r}, {hd}>}} : ({chunk_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{hc}x{r}x{hd}xbf16>
        %wkc = stablehlo.reshape %wkc_4d : (tensor<1x{hc}x{r}x{hd}xbf16>) -> tensor<{hc}x{r}x{hd}xbf16>
        %wvc_4d = \"stablehlo.dynamic_slice\"(%wvt, %wi, %wc0, %wc0, %wc0) {{slice_sizes = array<i64: 1, {hc}, {r}, {hd}>}} : ({chunk_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{hc}x{r}x{hd}xbf16>
        %wvc = stablehlo.reshape %wvc_4d : (tensor<1x{hc}x{r}x{hd}xbf16>) -> tensor<{hc}x{r}x{hd}xbf16>
        %wqk = stablehlo.dot_general %wqc, %wkc, batching_dims = [0] x [0], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<{hc}x{r}x{hd}xbf16>, tensor<{hc}x{r}x{hd}xbf16>) -> tensor<{hc}x{r}x{r}xf32>
        %wscale_s = stablehlo.constant dense<{scale_hex}> : tensor<f32>
        %wscale = stablehlo.broadcast_in_dim %wscale_s, dims = [] : (tensor<f32>) -> tensor<{hc}x{r}x{r}xf32>
        %wscores = stablehlo.multiply %wqk, %wscale : tensor<{hc}x{r}x{r}xf32>
        %wneg_inf = stablehlo.constant dense<0xFF800000> : tensor<f32>
        %wmax = \"stablehlo.reduce\"(%wscores, %wneg_inf) ({{
          ^bb0(%a: tensor<f32>, %b: tensor<f32>):
            %m = stablehlo.maximum %a, %b : tensor<f32>
            stablehlo.return %m : tensor<f32>
        }}) {{dimensions = array<i64: 2>}} : (tensor<{hc}x{r}x{r}xf32>, tensor<f32>) -> tensor<{hc}x{r}xf32>
        %wmax_b = stablehlo.broadcast_in_dim %wmax, dims = [0, 1] : (tensor<{hc}x{r}xf32>) -> tensor<{hc}x{r}x{r}xf32>
        %wshifted = stablehlo.subtract %wscores, %wmax_b : tensor<{hc}x{r}x{r}xf32>
        %wexp = stablehlo.exponential %wshifted : tensor<{hc}x{r}x{r}xf32>
        %wzero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
        %wsum = \"stablehlo.reduce\"(%wexp, %wzero) ({{
          ^bb0(%a: tensor<f32>, %b: tensor<f32>):
            %s = stablehlo.add %a, %b : tensor<f32>
            stablehlo.return %s : tensor<f32>
        }}) {{dimensions = array<i64: 2>}} : (tensor<{hc}x{r}x{r}xf32>, tensor<f32>) -> tensor<{hc}x{r}xf32>
        %wsum_b = stablehlo.broadcast_in_dim %wsum, dims = [0, 1] : (tensor<{hc}x{r}xf32>) -> tensor<{hc}x{r}x{r}xf32>
        %wprobs_f32 = stablehlo.divide %wexp, %wsum_b : tensor<{hc}x{r}x{r}xf32>
        %wprobs = stablehlo.convert %wprobs_f32 : (tensor<{hc}x{r}x{r}xf32>) -> tensor<{hc}x{r}x{r}xbf16>
        %wpv_f32 = stablehlo.dot_general %wprobs, %wvc, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{hc}x{r}x{r}xbf16>, tensor<{hc}x{r}x{hd}xbf16>) -> tensor<{hc}x{r}x{hd}xf32>
        %wpv_bf16 = stablehlo.convert %wpv_f32 : (tensor<{hc}x{r}x{hd}xf32>) -> tensor<{hc}x{r}x{hd}xbf16>
        %wpv_4d = stablehlo.reshape %wpv_bf16 : (tensor<{hc}x{r}x{hd}xbf16>) -> tensor<1x{hc}x{r}x{hd}xbf16>
        %wacc_next = \"stablehlo.dynamic_update_slice\"(%wacc, %wpv_4d, %wi, %wc0, %wc0, %wc0) : ({chunk_ty}, tensor<1x{hc}x{r}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> {chunk_ty}
        %wi_next = stablehlo.add %wi, %wc1 : tensor<i32>
        stablehlo.return %wi_next, %wacc_next, %wqt, %wkt, %wvt : tensor<i32>, {chunk_ty}, {chunk_ty}, {chunk_ty}, {chunk_ty}
    }}) : (tensor<i32>, {chunk_ty}, {chunk_ty}, {chunk_ty}, {chunk_ty}) -> (tensor<i32>, {chunk_ty}, {chunk_ty}, {chunk_ty}, {chunk_ty})
    %attn_t = stablehlo.transpose %attn_while#1, dims = [2, 0, 1, 3] : ({chunk_ty}) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>
    %attn_flat = stablehlo.reshape %attn_t : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> tensor<{r}x{width}xbf16>"
        )?;
    }
    let out_lora = (lr > 0).then_some(("%wout_a", "%wout_b", "%lora_scale_s", lr));
    push_bf16_linear(
        &mut out,
        "    ",
        ("aout", "%attn_flat", "%wout"),
        (r, width, d),
        out_lora,
    )?;
    writeln!(
        out,
        "    %x_mid = stablehlo.add %x, %aout : tensor<{r}x{d}xbf16>"
    )?;
    push_rms_norm_bf16(
        &mut out,
        ("h2", "%x_mid", "%norm2_w"),
        &[r],
        d,
        spec.norm_eps,
    )?;
    let ff0_lora = (lr > 0).then_some(("%wff0_a", "%wff0_b", "%lora_scale_s", lr));
    let ff2_lora = (lr > 0).then_some(("%wff2_a", "%wff2_b", "%lora_scale_s", lr));
    push_bf16_linear(
        &mut out,
        "    ",
        ("up", "%h2", "%wff0"),
        (r, d, ffn2),
        ff0_lora,
    )?;
    push_swiglu_act(&mut out, "    ", ("ff_act", "%up"), (r, f))?;
    push_bf16_linear(
        &mut out,
        "    ",
        ("ff_out", "%ff_act", "%wff2"),
        (r, f, d),
        ff2_lora,
    )?;
    writeln!(
        out,
        "    %out = stablehlo.add %x_mid, %ff_out : tensor<{r}x{d}xbf16>
    func.return %out : tensor<{r}x{d}xbf16>
  }}
}}"
    )?;
    Ok(out)
}

/// Emits F32 `HIGHEST` `proj_in` + `audio_proj_in` -> BF16 cast + contiguous `[text | cond | audio | gen]` pack.
pub fn emit_h3_video_proj_in_pack(spec: &VideoProjInHloSpec) -> Result<String> {
    let t = spec.text_rows;
    let c = spec.condition_video_rows;
    let a = spec.audio_rows;
    let g = spec.gen_video_rows;
    let pv = spec.video_patch_dim;
    let pa = spec.audio_dim;
    let d = spec.hidden;
    ensure!(
        t > 0 && a > 0 && g > 0 && pv > 0 && pa > 0 && d > 0,
        "video proj_in dims invalid: {spec:?}"
    );
    let v = c + g;
    let total = t + c + a + g;
    let concat_block = if c > 0 {
        format!(
            "    %v_cond = \"stablehlo.slice\"(%v_bf16) {{start_indices = array<i64: 0, 0>, limit_indices = array<i64: {c}, {d}>, strides = array<i64: 1, 1>}} : (tensor<{v}x{d}xbf16>) -> tensor<{c}x{d}xbf16>
    %v_gen = \"stablehlo.slice\"(%v_bf16) {{start_indices = array<i64: {c}, 0>, limit_indices = array<i64: {v}, {d}>, strides = array<i64: 1, 1>}} : (tensor<{v}x{d}xbf16>) -> tensor<{g}x{d}xbf16>
    %out = \"stablehlo.concatenate\"(%text, %v_cond, %a_bf16, %v_gen) {{dimension = 0 : i64}} : (tensor<{t}x{d}xbf16>, tensor<{c}x{d}xbf16>, tensor<{a}x{d}xbf16>, tensor<{g}x{d}xbf16>) -> tensor<{total}x{d}xbf16>"
        )
    } else {
        format!(
            "    %out = \"stablehlo.concatenate\"(%text, %a_bf16, %v_bf16) {{dimension = 0 : i64}} : (tensor<{t}x{d}xbf16>, tensor<{a}x{d}xbf16>, tensor<{v}x{d}xbf16>) -> tensor<{total}x{d}xbf16>"
        )
    };
    Ok(format!(
        "\
module @ff_h3_video_proj_in_pack {{
  func.func public @main(
    %text: tensor<{t}x{d}xbf16>,
    %video_latents: tensor<{v}x{pv}xf32>,
    %audio_latents: tensor<{a}x{pa}xf32>,
    %vw: tensor<{d}x{pv}xf32>,
    %vb: tensor<{d}xf32>,
    %aw: tensor<{d}x{pa}xf32>,
    %ab: tensor<{d}xf32>
  ) -> tensor<{total}x{d}xbf16> {{
    %v_dot = stablehlo.dot_general %video_latents, %vw, contracting_dims = [1] x [1], precision = [HIGHEST, HIGHEST] : (tensor<{v}x{pv}xf32>, tensor<{d}x{pv}xf32>) -> tensor<{v}x{d}xf32>
    %vb_b = stablehlo.broadcast_in_dim %vb, dims = [1] : (tensor<{d}xf32>) -> tensor<{v}x{d}xf32>
    %v_f32 = stablehlo.add %v_dot, %vb_b : tensor<{v}x{d}xf32>
    %v_bf16 = stablehlo.convert %v_f32 : (tensor<{v}x{d}xf32>) -> tensor<{v}x{d}xbf16>
    %a_dot = stablehlo.dot_general %audio_latents, %aw, contracting_dims = [1] x [1], precision = [HIGHEST, HIGHEST] : (tensor<{a}x{pa}xf32>, tensor<{d}x{pa}xf32>) -> tensor<{a}x{d}xf32>
    %ab_b = stablehlo.broadcast_in_dim %ab, dims = [1] : (tensor<{d}xf32>) -> tensor<{a}x{d}xf32>
    %a_f32 = stablehlo.add %a_dot, %ab_b : tensor<{a}x{d}xf32>
    %a_bf16 = stablehlo.convert %a_f32 : (tensor<{a}x{d}xf32>) -> tensor<{a}x{d}xbf16>
{concat_block}
    func.return %out : tensor<{total}x{d}xbf16>
  }}
}}
"
    ))
}

/// Emits BF16 `norm_out` (RMSNorm + per-row-timestep AdaLN) on `[audio | gen_video]` + F32 `HIGHEST` `proj_out` and `audio_proj_out`.
pub fn emit_h3_video_norm_out_heads(spec: &VideoNormOutHeadsHloSpec) -> Result<String> {
    let r = spec.rows;
    let a_s = spec.audio_start;
    let a = spec.audio_rows;
    let g_s = spec.gen_video_start;
    let g = spec.gen_video_rows;
    let d = spec.hidden;
    let pv = spec.video_patch_dim;
    let pa = spec.audio_dim;
    let ts = spec.timesteps;
    let rc = spec.row_chunk;
    ensure!(
        a > 0 && g > 0 && d > 0 && pv > 0 && pa > 0 && ts > 0 && a_s + a == g_s && g_s + g == r,
        "video norm_out_heads dims invalid: {spec:?}"
    );
    ensure!(
        rc == 0 || rc < g,
        "video norm_out_heads row_chunk {rc} must be 0 or < gen_video_rows {g}"
    );
    ensure!(
        spec.final_norm_eps.is_finite() && spec.final_norm_eps > 0.0,
        "final_norm_eps invalid: {}",
        spec.final_norm_eps
    );
    let mut out = String::with_capacity(8192);
    writeln!(
        out,
        "module @ff_h3_video_norm_out_heads {{
  func.func public @main(
    %x: tensor<{r}x{d}xbf16>,
    %norm_w: tensor<{d}xbf16>,
    %norm_adaln: tensor<{ts}x2x{d}xbf16>,
    %row_timesteps: tensor<{r}xi32>,
    %vw: tensor<{pv}x{d}xf32>,
    %vb: tensor<{pv}xf32>,
    %aw: tensor<{pa}x{d}xf32>,
    %ab: tensor<{pa}xf32>
  ) -> (tensor<{g}x{pv}xf32>, tensor<{a}x{pa}xf32>) {{
    %f32_zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %f32_one = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %bf16_zero_s = stablehlo.convert %f32_zero : (tensor<f32>) -> tensor<bf16>
    %bf16_one_s = stablehlo.convert %f32_one : (tensor<f32>) -> tensor<bf16>
    %shift_3d = \"stablehlo.slice\"(%norm_adaln) {{start_indices = array<i64: 0, 0, 0>, limit_indices = array<i64: {ts}, 1, {d}>, strides = array<i64: 1, 1, 1>}} : (tensor<{ts}x2x{d}xbf16>) -> tensor<{ts}x1x{d}xbf16>
    %shift_tbl = stablehlo.reshape %shift_3d : (tensor<{ts}x1x{d}xbf16>) -> tensor<{ts}x{d}xbf16>
    %scale_3d = \"stablehlo.slice\"(%norm_adaln) {{start_indices = array<i64: 0, 1, 0>, limit_indices = array<i64: {ts}, 2, {d}>, strides = array<i64: 1, 1, 1>}} : (tensor<{ts}x2x{d}xbf16>) -> tensor<{ts}x1x{d}xbf16>
    %scale_tbl = stablehlo.reshape %scale_3d : (tensor<{ts}x1x{d}xbf16>) -> tensor<{ts}x{d}xbf16>
    %xa = \"stablehlo.slice\"(%x) {{start_indices = array<i64: {a_s}, 0>, limit_indices = array<i64: {g_s}, {d}>, strides = array<i64: 1, 1>}} : (tensor<{r}x{d}xbf16>) -> tensor<{a}x{d}xbf16>
    %tsa = \"stablehlo.slice\"(%row_timesteps) {{start_indices = array<i64: {a_s}>, limit_indices = array<i64: {g_s}>, strides = array<i64: 1>}} : (tensor<{r}xi32>) -> tensor<{a}xi32>"
    )?;
    push_rms_norm_bf16(
        &mut out,
        ("na", "%xa", "%norm_w"),
        &[a],
        d,
        spec.final_norm_eps,
    )?;
    writeln!(
        out,
        "    %a_shift = \"stablehlo.gather\"(%shift_tbl, %tsa) {{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, {d}>}} : (tensor<{ts}x{d}xbf16>, tensor<{a}xi32>) -> tensor<{a}x{d}xbf16>
    %a_scale = \"stablehlo.gather\"(%scale_tbl, %tsa) {{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, {d}>}} : (tensor<{ts}x{d}xbf16>, tensor<{a}xi32>) -> tensor<{a}x{d}xbf16>
    %a_one = stablehlo.broadcast_in_dim %bf16_one_s, dims = [] : (tensor<bf16>) -> tensor<{a}x{d}xbf16>
    %a_scale1 = stablehlo.add %a_one, %a_scale : tensor<{a}x{d}xbf16>
    %a_mul = stablehlo.multiply %na, %a_scale1 : tensor<{a}x{d}xbf16>
    %a_mod = stablehlo.add %a_mul, %a_shift : tensor<{a}x{d}xbf16>
    %a_f32 = stablehlo.convert %a_mod : (tensor<{a}x{d}xbf16>) -> tensor<{a}x{d}xf32>
    %a_dot = stablehlo.dot_general %a_f32, %aw, contracting_dims = [1] x [1], precision = [HIGHEST, HIGHEST] : (tensor<{a}x{d}xf32>, tensor<{pa}x{d}xf32>) -> tensor<{a}x{pa}xf32>
    %ab_b = stablehlo.broadcast_in_dim %ab, dims = [1] : (tensor<{pa}xf32>) -> tensor<{a}x{pa}xf32>
    %audio_vel = stablehlo.add %a_dot, %ab_b : tensor<{a}x{pa}xf32>
    %xg = \"stablehlo.slice\"(%x) {{start_indices = array<i64: {g_s}, 0>, limit_indices = array<i64: {r}, {d}>, strides = array<i64: 1, 1>}} : (tensor<{r}x{d}xbf16>) -> tensor<{g}x{d}xbf16>
    %tsg = \"stablehlo.slice\"(%row_timesteps) {{start_indices = array<i64: {g_s}>, limit_indices = array<i64: {r}>, strides = array<i64: 1>}} : (tensor<{r}xi32>) -> tensor<{g}xi32>"
    )?;
    if rc == 0 {
        push_rms_norm_bf16(
            &mut out,
            ("ng", "%xg", "%norm_w"),
            &[g],
            d,
            spec.final_norm_eps,
        )?;
        writeln!(
            out,
            "    %g_shift = \"stablehlo.gather\"(%shift_tbl, %tsg) {{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, {d}>}} : (tensor<{ts}x{d}xbf16>, tensor<{g}xi32>) -> tensor<{g}x{d}xbf16>
    %g_scale = \"stablehlo.gather\"(%scale_tbl, %tsg) {{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, {d}>}} : (tensor<{ts}x{d}xbf16>, tensor<{g}xi32>) -> tensor<{g}x{d}xbf16>
    %g_one = stablehlo.broadcast_in_dim %bf16_one_s, dims = [] : (tensor<bf16>) -> tensor<{g}x{d}xbf16>
    %g_scale1 = stablehlo.add %g_one, %g_scale : tensor<{g}x{d}xbf16>
    %g_mul = stablehlo.multiply %ng, %g_scale1 : tensor<{g}x{d}xbf16>
    %g_mod = stablehlo.add %g_mul, %g_shift : tensor<{g}x{d}xbf16>
    %g_f32 = stablehlo.convert %g_mod : (tensor<{g}x{d}xbf16>) -> tensor<{g}x{d}xf32>
    %g_dot = stablehlo.dot_general %g_f32, %vw, contracting_dims = [1] x [1], precision = [HIGHEST, HIGHEST] : (tensor<{g}x{d}xf32>, tensor<{pv}x{d}xf32>) -> tensor<{g}x{pv}xf32>
    %vb_b = stablehlo.broadcast_in_dim %vb, dims = [1] : (tensor<{pv}xf32>) -> tensor<{g}x{pv}xf32>
    %video_vel = stablehlo.add %g_dot, %vb_b : tensor<{g}x{pv}xf32>"
        )?;
    } else {
        let n_chunks = g.div_ceil(rc);
        let g_pad = n_chunks * rc;
        let pad_rows = g_pad - g;
        let xg_pad_ty = format!("tensor<{g_pad}x{d}xbf16>");
        let tsg_pad_ty = format!("tensor<{g_pad}xi32>");
        let vacc_ty = format!("tensor<{g_pad}x{pv}xf32>");
        let tbl_ty = format!("tensor<{ts}x{d}xbf16>");
        let nw_ty = format!("tensor<{d}xbf16>");
        let vw_ty = format!("tensor<{pv}x{d}xf32>");
        let vb_ty = format!("tensor<{pv}xf32>");
        if pad_rows > 0 {
            writeln!(
                out,
                "    %xg_pz = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> tensor<{pad_rows}x{d}xbf16>
    %xg_pad = \"stablehlo.concatenate\"(%xg, %xg_pz) {{dimension = 0 : i64}} : (tensor<{g}x{d}xbf16>, tensor<{pad_rows}x{d}xbf16>) -> {xg_pad_ty}
    %i32_zero = stablehlo.constant dense<0> : tensor<i32>
    %tsg_pz = stablehlo.broadcast_in_dim %i32_zero, dims = [] : (tensor<i32>) -> tensor<{pad_rows}xi32>
    %tsg_pad = \"stablehlo.concatenate\"(%tsg, %tsg_pz) {{dimension = 0 : i64}} : (tensor<{g}xi32>, tensor<{pad_rows}xi32>) -> {tsg_pad_ty}"
            )?;
        } else {
            writeln!(
                out,
                "    %xg_pad = stablehlo.reshape %xg : (tensor<{g}x{d}xbf16>) -> {xg_pad_ty}
    %tsg_pad = stablehlo.reshape %tsg : (tensor<{g}xi32>) -> {tsg_pad_ty}"
            )?;
        }
        let inv_d = f32_hex(1.0f32 / d as f32);
        let eps_hex = f32_hex(spec.final_norm_eps);
        let tup = format!(
            "tensor<i32>, {vacc_ty}, {xg_pad_ty}, {tsg_pad_ty}, {nw_ty}, {tbl_ty}, {tbl_ty}, {vw_ty}, {vb_ty}"
        );
        writeln!(
            out,
            "    %vi0 = stablehlo.constant dense<0> : tensor<i32>
    %vacc0 = stablehlo.broadcast_in_dim %f32_zero, dims = [] : (tensor<f32>) -> {vacc_ty}
    %v_while:9 = \"stablehlo.while\"(%vi0, %vacc0, %xg_pad, %tsg_pad, %norm_w, %shift_tbl, %scale_tbl, %vw, %vb) ({{
      ^bb0(%vi: tensor<i32>, %vacc: {vacc_ty}, %vxg: {xg_pad_ty}, %vts: {tsg_pad_ty}, %vnw: {nw_ty}, %vsh: {tbl_ty}, %vsc: {tbl_ty}, %vvw: {vw_ty}, %vvb: {vb_ty}):
        %vlim = stablehlo.constant dense<{n_chunks}> : tensor<i32>
        %vcond = stablehlo.compare LT, %vi, %vlim, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
        stablehlo.return %vcond : tensor<i1>
    }}, {{
      ^bb0(%vi: tensor<i32>, %vacc: {vacc_ty}, %vxg: {xg_pad_ty}, %vts: {tsg_pad_ty}, %vnw: {nw_ty}, %vsh: {tbl_ty}, %vsc: {tbl_ty}, %vvw: {vw_ty}, %vvb: {vb_ty}):
        %vc0 = stablehlo.constant dense<0> : tensor<i32>
        %vc1 = stablehlo.constant dense<1> : tensor<i32>
        %vstep = stablehlo.constant dense<{rc}> : tensor<i32>
        %voff = stablehlo.multiply %vi, %vstep : tensor<i32>
        %vx = \"stablehlo.dynamic_slice\"(%vxg, %voff, %vc0) {{slice_sizes = array<i64: {rc}, {d}>}} : ({xg_pad_ty}, tensor<i32>, tensor<i32>) -> tensor<{rc}x{d}xbf16>
        %vt = \"stablehlo.dynamic_slice\"(%vts, %voff) {{slice_sizes = array<i64: {rc}>}} : ({tsg_pad_ty}, tensor<i32>) -> tensor<{rc}xi32>
        %vzero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
        %vone_f = stablehlo.constant dense<1.000000e+00> : tensor<f32>
        %vone_s = stablehlo.convert %vone_f : (tensor<f32>) -> tensor<bf16>
        %vone = stablehlo.broadcast_in_dim %vone_s, dims = [] : (tensor<bf16>) -> tensor<{rc}x{d}xbf16>
        %vx_f32 = stablehlo.convert %vx : (tensor<{rc}x{d}xbf16>) -> tensor<{rc}x{d}xf32>
        %vx_sq = stablehlo.multiply %vx_f32, %vx_f32 : tensor<{rc}x{d}xf32>
        %vx_sum = \"stablehlo.reduce\"(%vx_sq, %vzero) ({{
          ^bb0(%a: tensor<f32>, %b: tensor<f32>):
            %s = stablehlo.add %a, %b : tensor<f32>
            stablehlo.return %s : tensor<f32>
        }}) {{dimensions = array<i64: 1>}} : (tensor<{rc}x{d}xf32>, tensor<f32>) -> tensor<{rc}xf32>
        %vinv_s = stablehlo.constant dense<{inv_d}> : tensor<f32>
        %vinv = stablehlo.broadcast_in_dim %vinv_s, dims = [] : (tensor<f32>) -> tensor<{rc}xf32>
        %vmean = stablehlo.multiply %vx_sum, %vinv : tensor<{rc}xf32>
        %veps_s = stablehlo.constant dense<{eps_hex}> : tensor<f32>
        %veps = stablehlo.broadcast_in_dim %veps_s, dims = [] : (tensor<f32>) -> tensor<{rc}xf32>
        %vvar = stablehlo.add %vmean, %veps : tensor<{rc}xf32>
        %vrstd = stablehlo.rsqrt %vvar : tensor<{rc}xf32>
        %vrstd_b = stablehlo.broadcast_in_dim %vrstd, dims = [0] : (tensor<{rc}xf32>) -> tensor<{rc}x{d}xf32>
        %vnorm = stablehlo.multiply %vx_f32, %vrstd_b : tensor<{rc}x{d}xf32>
        %vnw_f32 = stablehlo.convert %vnw : ({nw_ty}) -> tensor<{d}xf32>
        %vnw_b = stablehlo.broadcast_in_dim %vnw_f32, dims = [1] : (tensor<{d}xf32>) -> tensor<{rc}x{d}xf32>
        %vscaled = stablehlo.multiply %vnorm, %vnw_b : tensor<{rc}x{d}xf32>
        %vn = stablehlo.convert %vscaled : (tensor<{rc}x{d}xf32>) -> tensor<{rc}x{d}xbf16>
        %vg_sh = \"stablehlo.gather\"(%vsh, %vt) {{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, {d}>}} : ({tbl_ty}, tensor<{rc}xi32>) -> tensor<{rc}x{d}xbf16>
        %vg_sc = \"stablehlo.gather\"(%vsc, %vt) {{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, {d}>}} : ({tbl_ty}, tensor<{rc}xi32>) -> tensor<{rc}x{d}xbf16>
        %vg_sc1 = stablehlo.add %vone, %vg_sc : tensor<{rc}x{d}xbf16>
        %vg_mul = stablehlo.multiply %vn, %vg_sc1 : tensor<{rc}x{d}xbf16>
        %vg_mod = stablehlo.add %vg_mul, %vg_sh : tensor<{rc}x{d}xbf16>
        %vg_f32 = stablehlo.convert %vg_mod : (tensor<{rc}x{d}xbf16>) -> tensor<{rc}x{d}xf32>
        %vg_dot = stablehlo.dot_general %vg_f32, %vvw, contracting_dims = [1] x [1], precision = [HIGHEST, HIGHEST] : (tensor<{rc}x{d}xf32>, {vw_ty}) -> tensor<{rc}x{pv}xf32>
        %vvb_b = stablehlo.broadcast_in_dim %vvb, dims = [1] : ({vb_ty}) -> tensor<{rc}x{pv}xf32>
        %vg_out = stablehlo.add %vg_dot, %vvb_b : tensor<{rc}x{pv}xf32>
        %vacc_next = \"stablehlo.dynamic_update_slice\"(%vacc, %vg_out, %voff, %vc0) : ({vacc_ty}, tensor<{rc}x{pv}xf32>, tensor<i32>, tensor<i32>) -> {vacc_ty}
        %vi_next = stablehlo.add %vi, %vc1 : tensor<i32>
        stablehlo.return %vi_next, %vacc_next, %vxg, %vts, %vnw, %vsh, %vsc, %vvw, %vvb : {tup}
    }}) : ({tup}) -> ({tup})"
        )?;
        if pad_rows > 0 {
            writeln!(
                out,
                "    %video_vel = \"stablehlo.slice\"(%v_while#1) {{start_indices = array<i64: 0, 0>, limit_indices = array<i64: {g}, {pv}>, strides = array<i64: 1, 1>}} : ({vacc_ty}) -> tensor<{g}x{pv}xf32>"
            )?;
        } else {
            writeln!(
                out,
                "    %video_vel = stablehlo.reshape %v_while#1 : ({vacc_ty}) -> tensor<{g}x{pv}xf32>"
            )?;
        }
    }
    writeln!(
        out,
        "    func.return %video_vel, %audio_vel : tensor<{g}x{pv}xf32>, tensor<{a}x{pa}xf32>
  }}
}}"
    )?;
    Ok(out)
}

/// Emits BF16 `norm_out` (RMSNorm + per-row-timestep AdaLN shift/scale) on image rows `[text_rows..rows]`.
pub fn emit_h3_dit_norm_out(spec: &DitNormOutSpec) -> Result<String> {
    emit_h3_dit_norm_out_inner(spec, None)
}

/// Emits fused image-row `norm_out` (BF16) -> F32 `HIGHEST` `pdd_proj_out`, removing the
/// intermediate `[img_rows, hidden]` BF16 HBM round-trip between the two executables.
pub fn emit_h3_dit_norm_out_pdd_proj_out(
    spec: &DitNormOutSpec,
    patch_dim: usize,
) -> Result<String> {
    ensure!(patch_dim > 0, "pdd_proj_out patch_dim must be positive");
    emit_h3_dit_norm_out_inner(spec, Some(patch_dim))
}

fn emit_h3_dit_norm_out_inner(
    spec: &DitNormOutSpec,
    pdd_patch_dim: Option<usize>,
) -> Result<String> {
    let r = spec.rows;
    let t = spec.text_rows;
    let d = spec.hidden;
    let ts = spec.timesteps;
    ensure!(
        t > 0 && r > t && d > 0 && ts > 0,
        "norm_out dims invalid: {spec:?}"
    );
    ensure!(
        spec.final_norm_eps.is_finite() && spec.final_norm_eps > 0.0,
        "final_norm_eps invalid: {}",
        spec.final_norm_eps
    );
    let img = r - t;
    let (mod_name, extra_args, ret_ty) = match pdd_patch_dim {
        Some(pd) => (
            "@ff_h3_dit_norm_out_pdd_proj_out",
            format!(",\n    %w_out: tensor<{pd}x{d}xf32>,\n    %b_out: tensor<{pd}xf32>"),
            format!("tensor<{img}x{pd}xf32>"),
        ),
        None => (
            "@ff_h3_dit_norm_out",
            String::new(),
            format!("tensor<{img}x{d}xbf16>"),
        ),
    };
    let mut out = String::with_capacity(4096);
    writeln!(
        out,
        "module {mod_name} {{
  func.func public @main(
    %x: tensor<{r}x{d}xbf16>,
    %norm_w: tensor<{d}xbf16>,
    %norm_adaln: tensor<{ts}x2x{d}xbf16>,
    %row_timesteps: tensor<{r}xi32>{extra_args}
  ) -> {ret_ty} {{
    %f32_zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %f32_one = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %bf16_one_s = stablehlo.convert %f32_one : (tensor<f32>) -> tensor<bf16>
    %bf16_one = stablehlo.broadcast_in_dim %bf16_one_s, dims = [] : (tensor<bf16>) -> tensor<{img}x{d}xbf16>
    %x_img = \"stablehlo.slice\"(%x) {{start_indices = array<i64: {t}, 0>, limit_indices = array<i64: {r}, {d}>, strides = array<i64: 1, 1>}} : (tensor<{r}x{d}xbf16>) -> tensor<{img}x{d}xbf16>
    %ts_img = \"stablehlo.slice\"(%row_timesteps) {{start_indices = array<i64: {t}>, limit_indices = array<i64: {r}>, strides = array<i64: 1>}} : (tensor<{r}xi32>) -> tensor<{img}xi32>"
    )?;
    push_rms_norm_bf16(
        &mut out,
        ("n", "%x_img", "%norm_w"),
        &[img],
        d,
        spec.final_norm_eps,
    )?;
    writeln!(
        out,
        "    %adaln_img = \"stablehlo.gather\"(%norm_adaln, %ts_img) {{dimension_numbers = #stablehlo.gather<offset_dims = [1, 2], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 2, {d}>}} : (tensor<{ts}x2x{d}xbf16>, tensor<{img}xi32>) -> tensor<{img}x2x{d}xbf16>
    %shift_3d = \"stablehlo.slice\"(%adaln_img) {{start_indices = array<i64: 0, 0, 0>, limit_indices = array<i64: {img}, 1, {d}>, strides = array<i64: 1, 1, 1>}} : (tensor<{img}x2x{d}xbf16>) -> tensor<{img}x1x{d}xbf16>
    %shift = stablehlo.reshape %shift_3d : (tensor<{img}x1x{d}xbf16>) -> tensor<{img}x{d}xbf16>
    %scale_3d = \"stablehlo.slice\"(%adaln_img) {{start_indices = array<i64: 0, 1, 0>, limit_indices = array<i64: {img}, 2, {d}>, strides = array<i64: 1, 1, 1>}} : (tensor<{img}x2x{d}xbf16>) -> tensor<{img}x1x{d}xbf16>
    %scale = stablehlo.reshape %scale_3d : (tensor<{img}x1x{d}xbf16>) -> tensor<{img}x{d}xbf16>
    %scale1 = stablehlo.add %bf16_one, %scale : tensor<{img}x{d}xbf16>
    %mod_mul = stablehlo.multiply %n, %scale1 : tensor<{img}x{d}xbf16>
    %img_bf16 = stablehlo.add %mod_mul, %shift : tensor<{img}x{d}xbf16>"
    )?;
    if let Some(pd) = pdd_patch_dim {
        writeln!(
            out,
            "    %img_f32 = stablehlo.convert %img_bf16 : (tensor<{img}x{d}xbf16>) -> tensor<{img}x{d}xf32>
    %vel_dot = stablehlo.dot_general %img_f32, %w_out, contracting_dims = [1] x [1], precision = [HIGHEST, HIGHEST] : (tensor<{img}x{d}xf32>, tensor<{pd}x{d}xf32>) -> tensor<{img}x{pd}xf32>
    %b_b = stablehlo.broadcast_in_dim %b_out, dims = [1] : (tensor<{pd}xf32>) -> tensor<{img}x{pd}xf32>
    %vel = stablehlo.add %vel_dot, %b_b : tensor<{img}x{pd}xf32>
    func.return %vel : tensor<{img}x{pd}xf32>
  }}
}}"
        )?;
    } else {
        writeln!(
            out,
            "    func.return %img_bf16 : tensor<{img}x{d}xbf16>
  }}
}}"
        )?;
    }
    Ok(out)
}

/// Emits F32 `pdd_proj_out` (`precision = [HIGHEST, HIGHEST]`) from BF16 `norm_out` image rows.
pub fn emit_h3_dit_pdd_proj_out(
    img_rows: usize,
    hidden: usize,
    patch_dim: usize,
) -> Result<String> {
    ensure!(
        img_rows > 0 && hidden > 0 && patch_dim > 0,
        "pdd_proj_out dims invalid: img_rows={img_rows} hidden={hidden} patch_dim={patch_dim}"
    );
    Ok(format!(
        "\
module @ff_h3_dit_pdd_proj_out {{
  func.func public @main(
    %img_bf16: tensor<{img_rows}x{hidden}xbf16>,
    %w_out: tensor<{patch_dim}x{hidden}xf32>,
    %b_out: tensor<{patch_dim}xf32>
  ) -> tensor<{img_rows}x{patch_dim}xf32> {{
    %img_f32 = stablehlo.convert %img_bf16 : (tensor<{img_rows}x{hidden}xbf16>) -> tensor<{img_rows}x{hidden}xf32>
    %vel_dot = stablehlo.dot_general %img_f32, %w_out, contracting_dims = [1] x [1], precision = [HIGHEST, HIGHEST] : (tensor<{img_rows}x{hidden}xf32>, tensor<{patch_dim}x{hidden}xf32>) -> tensor<{img_rows}x{patch_dim}xf32>
    %b_b = stablehlo.broadcast_in_dim %b_out, dims = [1] : (tensor<{patch_dim}xf32>) -> tensor<{img_rows}x{patch_dim}xf32>
    %vel = stablehlo.add %vel_dot, %b_b : tensor<{img_rows}x{patch_dim}xf32>
    func.return %vel : tensor<{img_rows}x{patch_dim}xf32>
  }}
}}
"
    ))
}

/// Emits Image VAE pre-projection: BF16 `post_quant_conv` -> BF16 `proj_in` -> append `register_tokens` + zero cls -> F32 stream.
pub fn emit_h3_image_vae_pre(spec: &VaePreHloSpec) -> Result<String> {
    let b = spec.batch;
    let p = spec.patches;
    let c = spec.latent_channels;
    let d = spec.dim;
    let reg = spec.registers;
    ensure!(
        b > 0 && p > 0 && c > 0 && d > 0 && reg > 0,
        "vae_pre dims must be positive: {spec:?}"
    );
    let tok = p + reg + 1;
    Ok(format!(
        "\
module @ff_h3_image_vae_pre {{
  func.func public @main(
    %z: tensor<{b}x{p}x{c}xbf16>,
    %pq_w: tensor<{c}x{c}xbf16>,
    %pq_b: tensor<{c}xbf16>,
    %pin_w: tensor<{d}x{c}xbf16>,
    %pin_b: tensor<{d}xbf16>,
    %regs: tensor<{reg}x{d}xbf16>
  ) -> tensor<{b}x{tok}x{d}xf32> {{
    %pq_dot = stablehlo.dot_general %z, %pq_w, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{b}x{p}x{c}xbf16>, tensor<{c}x{c}xbf16>) -> tensor<{b}x{p}x{c}xf32>
    %pq_bf32 = stablehlo.convert %pq_b : (tensor<{c}xbf16>) -> tensor<{c}xf32>
    %pq_bb = stablehlo.broadcast_in_dim %pq_bf32, dims = [2] : (tensor<{c}xf32>) -> tensor<{b}x{p}x{c}xf32>
    %pq_sum = stablehlo.add %pq_dot, %pq_bb : tensor<{b}x{p}x{c}xf32>
    %pq = stablehlo.convert %pq_sum : (tensor<{b}x{p}x{c}xf32>) -> tensor<{b}x{p}x{c}xbf16>
    %in_dot = stablehlo.dot_general %pq, %pin_w, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{b}x{p}x{c}xbf16>, tensor<{d}x{c}xbf16>) -> tensor<{b}x{p}x{d}xf32>
    %in_bf32 = stablehlo.convert %pin_b : (tensor<{d}xbf16>) -> tensor<{d}xf32>
    %in_bb = stablehlo.broadcast_in_dim %in_bf32, dims = [2] : (tensor<{d}xf32>) -> tensor<{b}x{p}x{d}xf32>
    %in_sum = stablehlo.add %in_dot, %in_bb : tensor<{b}x{p}x{d}xf32>
    %patches = stablehlo.convert %in_sum : (tensor<{b}x{p}x{d}xf32>) -> tensor<{b}x{p}x{d}xbf16>
    %regs_b = stablehlo.broadcast_in_dim %regs, dims = [1, 2] : (tensor<{reg}x{d}xbf16>) -> tensor<{b}x{reg}x{d}xbf16>
    %z0_f32 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %z0_bf16 = stablehlo.convert %z0_f32 : (tensor<f32>) -> tensor<bf16>
    %cls = stablehlo.broadcast_in_dim %z0_bf16, dims = [] : (tensor<bf16>) -> tensor<{b}x1x{d}xbf16>
    %cat = \"stablehlo.concatenate\"(%patches, %regs_b, %cls) {{dimension = 1 : i64}} : (tensor<{b}x{p}x{d}xbf16>, tensor<{b}x{reg}x{d}xbf16>, tensor<{b}x1x{d}xbf16>) -> tensor<{b}x{tok}x{d}xbf16>
    %out = stablehlo.convert %cat : (tensor<{b}x{tok}x{d}xbf16>) -> tensor<{b}x{tok}x{d}xf32>
    func.return %out : tensor<{b}x{tok}x{d}xf32>
  }}
}}
"
    ))
}

/// Emits one Image VAE 2D ViT decoder block in publisher mixed precision:
/// F32 residual/norms/scales + BF16 biased linears/SDPA + F32 affine-free QK-RMSNorm + 2D split-half RoPE.
pub fn emit_h3_image_vae_block(spec: &VaeBlockHloSpec) -> Result<String> {
    let b = spec.batch;
    let tok = spec.tokens;
    let d = spec.dim;
    let h = spec.heads;
    let hd = spec.head_dim;
    let f = spec.ffn;
    let rot = spec.rotary_dim;
    ensure!(
        b > 0 && tok > 0 && d > 0 && h > 0 && hd > 0 && f > 0 && d == h * hd,
        "vae_block dims invalid: {spec:?}"
    );
    ensure!(
        rot > 0 && rot <= hd && rot.is_multiple_of(2),
        "vae_block rotary_dim {rot} invalid for head_dim {hd}"
    );
    ensure!(
        spec.norm_eps.is_finite() && spec.norm_eps > 0.0,
        "vae_block norm_eps invalid: {}",
        spec.norm_eps
    );
    let f2 = 2 * f;
    let half = rot / 2;
    let pass = hd - rot;
    let scale_hex = f32_hex(1.0f32 / (hd as f32).sqrt());
    let mut out = String::with_capacity(14_336);
    writeln!(
        out,
        "module @ff_h3_image_vae_block {{
  func.func public @main(
    %x: tensor<{b}x{tok}x{d}xf32>,
    %rotary: tensor<{tok}x{rot}xbf16>,
    %norm1_w: tensor<{d}xf32>,
    %wq: tensor<{d}x{d}xbf16>,
    %bq: tensor<{d}xbf16>,
    %wk: tensor<{d}x{d}xbf16>,
    %bk: tensor<{d}xbf16>,
    %wv: tensor<{d}x{d}xbf16>,
    %bv: tensor<{d}xbf16>,
    %wout: tensor<{d}x{d}xbf16>,
    %bout: tensor<{d}xbf16>,
    %scale1: tensor<{d}xf32>,
    %norm2_w: tensor<{d}xf32>,
    %wff0: tensor<{f2}x{d}xbf16>,
    %bff0: tensor<{f2}xbf16>,
    %wff2: tensor<{d}x{f}xbf16>,
    %bff2: tensor<{d}xbf16>,
    %scale2: tensor<{d}xf32>
  ) -> tensor<{b}x{tok}x{d}xf32> {{
    %f32_zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>"
    )?;
    push_vae_rms_norm_f32_to_bf16(&mut out, "h1", "%x", "%norm1_w", (b, tok, d, spec.norm_eps))?;
    push_batched_biased_bf16_linear(&mut out, "q_2d", "%h1", ("%wq", "%bq"), (b, tok, d, d))?;
    push_batched_biased_bf16_linear(&mut out, "k_2d", "%h1", ("%wk", "%bk"), (b, tok, d, d))?;
    push_batched_biased_bf16_linear(&mut out, "v_2d", "%h1", ("%wv", "%bv"), (b, tok, d, d))?;
    writeln!(
        out,
        "    %q_4d = stablehlo.reshape %q_2d : (tensor<{b}x{tok}x{d}xbf16>) -> tensor<{b}x{tok}x{h}x{hd}xbf16>
    %k_4d = stablehlo.reshape %k_2d : (tensor<{b}x{tok}x{d}xbf16>) -> tensor<{b}x{tok}x{h}x{hd}xbf16>
    %v_4d = stablehlo.reshape %v_2d : (tensor<{b}x{tok}x{d}xbf16>) -> tensor<{b}x{tok}x{h}x{hd}xbf16>"
    )?;
    push_vae_qk_rms_norm_4d(&mut out, "qn", "%q_4d", (b, tok, h, hd, spec.norm_eps))?;
    push_vae_qk_rms_norm_4d(&mut out, "kn", "%k_4d", (b, tok, h, hd, spec.norm_eps))?;
    writeln!(
        out,
        "    %cos_2d = \"stablehlo.slice\"(%rotary) {{start_indices = array<i64: 0, 0>, limit_indices = array<i64: {tok}, {half}>, strides = array<i64: 1, 1>}} : (tensor<{tok}x{rot}xbf16>) -> tensor<{tok}x{half}xbf16>
    %sin_2d = \"stablehlo.slice\"(%rotary) {{start_indices = array<i64: 0, {half}>, limit_indices = array<i64: {tok}, {rot}>, strides = array<i64: 1, 1>}} : (tensor<{tok}x{rot}xbf16>) -> tensor<{tok}x{half}xbf16>
    %cos_b = stablehlo.broadcast_in_dim %cos_2d, dims = [1, 3] : (tensor<{tok}x{half}xbf16>) -> tensor<{b}x{tok}x{h}x{half}xbf16>
    %sin_b = stablehlo.broadcast_in_dim %sin_2d, dims = [1, 3] : (tensor<{tok}x{half}xbf16>) -> tensor<{b}x{tok}x{h}x{half}xbf16>"
    )?;
    push_rope_4d(&mut out, "q_rot", "%qn", (b, tok, h, hd), (rot, pass))?;
    push_rope_4d(&mut out, "k_rot", "%kn", (b, tok, h, hd), (rot, pass))?;
    writeln!(
        out,
        "    %qt = stablehlo.transpose %q_rot, dims = [0, 2, 1, 3] : (tensor<{b}x{tok}x{h}x{hd}xbf16>) -> tensor<{b}x{h}x{tok}x{hd}xbf16>
    %kt = stablehlo.transpose %k_rot, dims = [0, 2, 1, 3] : (tensor<{b}x{tok}x{h}x{hd}xbf16>) -> tensor<{b}x{h}x{tok}x{hd}xbf16>
    %vt = stablehlo.transpose %v_4d, dims = [0, 2, 1, 3] : (tensor<{b}x{tok}x{h}x{hd}xbf16>) -> tensor<{b}x{h}x{tok}x{hd}xbf16>
    %qk = stablehlo.dot_general %qt, %kt, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3], precision = [DEFAULT, DEFAULT] : (tensor<{b}x{h}x{tok}x{hd}xbf16>, tensor<{b}x{h}x{tok}x{hd}xbf16>) -> tensor<{b}x{h}x{tok}x{tok}xf32>
    %scale_s = stablehlo.constant dense<{scale_hex}> : tensor<f32>
    %scale_t = stablehlo.broadcast_in_dim %scale_s, dims = [] : (tensor<f32>) -> tensor<{b}x{h}x{tok}x{tok}xf32>
    %scores = stablehlo.multiply %qk, %scale_t : tensor<{b}x{h}x{tok}x{tok}xf32>
    %neg_inf = stablehlo.constant dense<0xFF800000> : tensor<f32>
    %smax = \"stablehlo.reduce\"(%scores, %neg_inf) ({{
      ^bb0(%a: tensor<f32>, %c: tensor<f32>):
        %m = stablehlo.maximum %a, %c : tensor<f32>
        stablehlo.return %m : tensor<f32>
    }}) {{dimensions = array<i64: 3>}} : (tensor<{b}x{h}x{tok}x{tok}xf32>, tensor<f32>) -> tensor<{b}x{h}x{tok}xf32>
    %smax_b = stablehlo.broadcast_in_dim %smax, dims = [0, 1, 2] : (tensor<{b}x{h}x{tok}xf32>) -> tensor<{b}x{h}x{tok}x{tok}xf32>
    %shifted = stablehlo.subtract %scores, %smax_b : tensor<{b}x{h}x{tok}x{tok}xf32>
    %exp = stablehlo.exponential %shifted : tensor<{b}x{h}x{tok}x{tok}xf32>
    %esum = \"stablehlo.reduce\"(%exp, %f32_zero) ({{
      ^bb0(%a: tensor<f32>, %c: tensor<f32>):
        %s = stablehlo.add %a, %c : tensor<f32>
        stablehlo.return %s : tensor<f32>
    }}) {{dimensions = array<i64: 3>}} : (tensor<{b}x{h}x{tok}x{tok}xf32>, tensor<f32>) -> tensor<{b}x{h}x{tok}xf32>
    %esum_b = stablehlo.broadcast_in_dim %esum, dims = [0, 1, 2] : (tensor<{b}x{h}x{tok}xf32>) -> tensor<{b}x{h}x{tok}x{tok}xf32>
    %probs_f32 = stablehlo.divide %exp, %esum_b : tensor<{b}x{h}x{tok}x{tok}xf32>
    %probs = stablehlo.convert %probs_f32 : (tensor<{b}x{h}x{tok}x{tok}xf32>) -> tensor<{b}x{h}x{tok}x{tok}xbf16>
    %pv_f32 = stablehlo.dot_general %probs, %vt, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2], precision = [DEFAULT, DEFAULT] : (tensor<{b}x{h}x{tok}x{tok}xbf16>, tensor<{b}x{h}x{tok}x{hd}xbf16>) -> tensor<{b}x{h}x{tok}x{hd}xf32>
    %pv_bf16 = stablehlo.convert %pv_f32 : (tensor<{b}x{h}x{tok}x{hd}xf32>) -> tensor<{b}x{h}x{tok}x{hd}xbf16>
    %pv_t = stablehlo.transpose %pv_bf16, dims = [0, 2, 1, 3] : (tensor<{b}x{h}x{tok}x{hd}xbf16>) -> tensor<{b}x{tok}x{h}x{hd}xbf16>
    %attn_flat = stablehlo.reshape %pv_t : (tensor<{b}x{tok}x{h}x{hd}xbf16>) -> tensor<{b}x{tok}x{d}xbf16>"
    )?;
    push_batched_biased_bf16_linear(
        &mut out,
        "aout",
        "%attn_flat",
        ("%wout", "%bout"),
        (b, tok, d, d),
    )?;
    writeln!(
        out,
        "    %aout_f32 = stablehlo.convert %aout : (tensor<{b}x{tok}x{d}xbf16>) -> tensor<{b}x{tok}x{d}xf32>
    %s1_b = stablehlo.broadcast_in_dim %scale1, dims = [2] : (tensor<{d}xf32>) -> tensor<{b}x{tok}x{d}xf32>
    %aout_s = stablehlo.multiply %aout_f32, %s1_b : tensor<{b}x{tok}x{d}xf32>
    %x_mid = stablehlo.add %x, %aout_s : tensor<{b}x{tok}x{d}xf32>"
    )?;
    push_vae_rms_norm_f32_to_bf16(
        &mut out,
        "h2",
        "%x_mid",
        "%norm2_w",
        (b, tok, d, spec.norm_eps),
    )?;
    push_batched_biased_bf16_linear(&mut out, "up", "%h2", ("%wff0", "%bff0"), (b, tok, d, f2))?;
    writeln!(
        out,
        "    %ff_val = \"stablehlo.slice\"(%up) {{start_indices = array<i64: 0, 0, 0>, limit_indices = array<i64: {b}, {tok}, {f}>, strides = array<i64: 1, 1, 1>}} : (tensor<{b}x{tok}x{f2}xbf16>) -> tensor<{b}x{tok}x{f}xbf16>
    %ff_gate = \"stablehlo.slice\"(%up) {{start_indices = array<i64: 0, 0, {f}>, limit_indices = array<i64: {b}, {tok}, {f2}>, strides = array<i64: 1, 1, 1>}} : (tensor<{b}x{tok}x{f2}xbf16>) -> tensor<{b}x{tok}x{f}xbf16>
    %ff_gate_f32 = stablehlo.convert %ff_gate : (tensor<{b}x{tok}x{f}xbf16>) -> tensor<{b}x{tok}x{f}xf32>
    %ff_sig_f32 = stablehlo.logistic %ff_gate_f32 : tensor<{b}x{tok}x{f}xf32>
    %ff_silu_f32 = stablehlo.multiply %ff_gate_f32, %ff_sig_f32 : tensor<{b}x{tok}x{f}xf32>
    %ff_silu = stablehlo.convert %ff_silu_f32 : (tensor<{b}x{tok}x{f}xf32>) -> tensor<{b}x{tok}x{f}xbf16>
    %ff_act = stablehlo.multiply %ff_val, %ff_silu : tensor<{b}x{tok}x{f}xbf16>"
    )?;
    push_batched_biased_bf16_linear(
        &mut out,
        "ff_out",
        "%ff_act",
        ("%wff2", "%bff2"),
        (b, tok, f, d),
    )?;
    writeln!(
        out,
        "    %ff_out_f32 = stablehlo.convert %ff_out : (tensor<{b}x{tok}x{d}xbf16>) -> tensor<{b}x{tok}x{d}xf32>
    %s2_b = stablehlo.broadcast_in_dim %scale2, dims = [2] : (tensor<{d}xf32>) -> tensor<{b}x{tok}x{d}xf32>
    %ff_out_s = stablehlo.multiply %ff_out_f32, %s2_b : tensor<{b}x{tok}x{d}xf32>
    %out = stablehlo.add %x_mid, %ff_out_s : tensor<{b}x{tok}x{d}xf32>
    func.return %out : tensor<{b}x{tok}x{d}xf32>
  }}
}}"
    )?;
    Ok(out)
}

/// Emits Image VAE post-projection: F32 `LayerNorm` (`norm_out`) -> BF16 -> slice `:num_patches` -> BF16 `proj_out`.
pub fn emit_h3_image_vae_post(spec: &VaePostHloSpec) -> Result<String> {
    let b = spec.batch;
    let tok = spec.tokens;
    let p = spec.num_patches;
    let d = spec.dim;
    let pw = spec.patch_width;
    ensure!(
        b > 0 && p > 0 && p <= tok && d > 0 && pw > 0,
        "vae_post dims invalid: {spec:?}"
    );
    ensure!(
        spec.norm_eps.is_finite() && spec.norm_eps > 0.0,
        "vae_post norm_eps invalid: {}",
        spec.norm_eps
    );
    let inv_d = f32_hex(1.0f32 / d as f32);
    let eps_hex = f32_hex(spec.norm_eps);
    Ok(format!(
        "\
module @ff_h3_image_vae_post {{
  func.func public @main(
    %x: tensor<{b}x{tok}x{d}xf32>,
    %norm_w: tensor<{d}xf32>,
    %norm_b: tensor<{d}xf32>,
    %w_out: tensor<{pw}x{d}xbf16>,
    %b_out: tensor<{pw}xbf16>
  ) -> tensor<{b}x{p}x{pw}xbf16> {{
    %f32_zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %x_patches = \"stablehlo.slice\"(%x) {{start_indices = array<i64: 0, 0, 0>, limit_indices = array<i64: {b}, {p}, {d}>, strides = array<i64: 1, 1, 1>}} : (tensor<{b}x{tok}x{d}xf32>) -> tensor<{b}x{p}x{d}xf32>
    %sum = \"stablehlo.reduce\"(%x_patches, %f32_zero) ({{
      ^bb0(%a: tensor<f32>, %c: tensor<f32>):
        %s = stablehlo.add %a, %c : tensor<f32>
        stablehlo.return %s : tensor<f32>
    }}) {{dimensions = array<i64: 2>}} : (tensor<{b}x{p}x{d}xf32>, tensor<f32>) -> tensor<{b}x{p}xf32>
    %inv_s = stablehlo.constant dense<{inv_d}> : tensor<f32>
    %inv_t = stablehlo.broadcast_in_dim %inv_s, dims = [] : (tensor<f32>) -> tensor<{b}x{p}xf32>
    %mean = stablehlo.multiply %sum, %inv_t : tensor<{b}x{p}xf32>
    %mean_b = stablehlo.broadcast_in_dim %mean, dims = [0, 1] : (tensor<{b}x{p}xf32>) -> tensor<{b}x{p}x{d}xf32>
    %centered = stablehlo.subtract %x_patches, %mean_b : tensor<{b}x{p}x{d}xf32>
    %sq = stablehlo.multiply %centered, %centered : tensor<{b}x{p}x{d}xf32>
    %vsum = \"stablehlo.reduce\"(%sq, %f32_zero) ({{
      ^bb0(%a: tensor<f32>, %c: tensor<f32>):
        %s = stablehlo.add %a, %c : tensor<f32>
        stablehlo.return %s : tensor<f32>
    }}) {{dimensions = array<i64: 2>}} : (tensor<{b}x{p}x{d}xf32>, tensor<f32>) -> tensor<{b}x{p}xf32>
    %var = stablehlo.multiply %vsum, %inv_t : tensor<{b}x{p}xf32>
    %eps_s = stablehlo.constant dense<{eps_hex}> : tensor<f32>
    %eps_t = stablehlo.broadcast_in_dim %eps_s, dims = [] : (tensor<f32>) -> tensor<{b}x{p}xf32>
    %veps = stablehlo.add %var, %eps_t : tensor<{b}x{p}xf32>
    %rstd = stablehlo.rsqrt %veps : tensor<{b}x{p}xf32>
    %rstd_b = stablehlo.broadcast_in_dim %rstd, dims = [0, 1] : (tensor<{b}x{p}xf32>) -> tensor<{b}x{p}x{d}xf32>
    %normed = stablehlo.multiply %centered, %rstd_b : tensor<{b}x{p}x{d}xf32>
    %wb = stablehlo.broadcast_in_dim %norm_w, dims = [2] : (tensor<{d}xf32>) -> tensor<{b}x{p}x{d}xf32>
    %bb = stablehlo.broadcast_in_dim %norm_b, dims = [2] : (tensor<{d}xf32>) -> tensor<{b}x{p}x{d}xf32>
    %scaled = stablehlo.multiply %normed, %wb : tensor<{b}x{p}x{d}xf32>
    %ln_f32 = stablehlo.add %scaled, %bb : tensor<{b}x{p}x{d}xf32>
    %ln = stablehlo.convert %ln_f32 : (tensor<{b}x{p}x{d}xf32>) -> tensor<{b}x{p}x{d}xbf16>
    %dot = stablehlo.dot_general %ln, %w_out, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{b}x{p}x{d}xbf16>, tensor<{pw}x{d}xbf16>) -> tensor<{b}x{p}x{pw}xf32>
    %bo_f32 = stablehlo.convert %b_out : (tensor<{pw}xbf16>) -> tensor<{pw}xf32>
    %bo_b = stablehlo.broadcast_in_dim %bo_f32, dims = [2] : (tensor<{pw}xf32>) -> tensor<{b}x{p}x{pw}xf32>
    %sum_out = stablehlo.add %dot, %bo_b : tensor<{b}x{p}x{pw}xf32>
    %out = stablehlo.convert %sum_out : (tensor<{b}x{p}x{pw}xf32>) -> tensor<{b}x{p}x{pw}xbf16>
    func.return %out : tensor<{b}x{p}x{pw}xbf16>
  }}
}}
"
    ))
}

/// Emits one Qwen3-VL text decoder layer in published BF16 precision (causal GQA, QK-RMSNorm, split-half mRoPE, SwiGLU).
pub fn emit_qwen3_vl_text_layer(spec: &Qwen3VlLayerHloSpec) -> Result<String> {
    let r = spec.rows;
    let d = spec.hidden;
    let h = spec.heads;
    let kvh = spec.kv_heads;
    let hd = spec.head_dim;
    let inter = spec.intermediate;
    let hc = spec.head_chunk;
    ensure!(
        r > 0 && d > 0 && h > 0 && kvh > 0 && hd > 0 && inter > 0,
        "qwen3_vl layer dims must be positive: {spec:?}"
    );
    ensure!(
        h.is_multiple_of(kvh) && hc > 0 && h.is_multiple_of(hc) && hd.is_multiple_of(2),
        "qwen3_vl head geometry invalid: {spec:?}"
    );
    ensure!(
        spec.rms_norm_eps.is_finite() && spec.rms_norm_eps > 0.0,
        "qwen3_vl rms_norm_eps invalid: {}",
        spec.rms_norm_eps
    );
    let q_width = h * hd;
    let kv_width = kvh * hd;
    let group = h / kvh;
    let chunks = h / hc;
    let half = hd / 2;
    let scale_hex = f32_hex(1.0f32 / (hd as f32).sqrt());
    let chunk_ty = format!("tensor<{chunks}x{hc}x{r}x{hd}xbf16>");
    let mask_ty = format!("tensor<{hc}x{r}x{r}xi1>");

    let mut out = String::with_capacity(14_336);
    writeln!(
        out,
        "module @ff_qwen3_vl_text_layer {{
  func.func public @main(
    %x: tensor<{r}x{d}xbf16>,
    %rope: tensor<{r}x{hd}xbf16>,
    %norm1_w: tensor<{d}xbf16>,
    %wq: tensor<{q_width}x{d}xbf16>,
    %wk: tensor<{kv_width}x{d}xbf16>,
    %wv: tensor<{kv_width}x{d}xbf16>,
    %qn_w: tensor<{hd}xbf16>,
    %kn_w: tensor<{hd}xbf16>,
    %wo: tensor<{d}x{q_width}xbf16>,
    %norm2_w: tensor<{d}xbf16>,
    %wgate: tensor<{inter}x{d}xbf16>,
    %wup: tensor<{inter}x{d}xbf16>,
    %wdown: tensor<{d}x{inter}xbf16>
  ) -> tensor<{r}x{d}xbf16> {{
    %f32_zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>"
    )?;
    push_rms_norm_bf16(
        &mut out,
        ("h1", "%x", "%norm1_w"),
        &[r],
        d,
        spec.rms_norm_eps,
    )?;
    writeln!(
        out,
        "    %q_f32 = stablehlo.dot_general %h1, %wq, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{r}x{d}xbf16>, tensor<{q_width}x{d}xbf16>) -> tensor<{r}x{q_width}xf32>
    %q_2d = stablehlo.convert %q_f32 : (tensor<{r}x{q_width}xf32>) -> tensor<{r}x{q_width}xbf16>
    %q_3d = stablehlo.reshape %q_2d : (tensor<{r}x{q_width}xbf16>) -> tensor<{r}x{h}x{hd}xbf16>
    %k_f32 = stablehlo.dot_general %h1, %wk, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{r}x{d}xbf16>, tensor<{kv_width}x{d}xbf16>) -> tensor<{r}x{kv_width}xf32>
    %k_2d = stablehlo.convert %k_f32 : (tensor<{r}x{kv_width}xf32>) -> tensor<{r}x{kv_width}xbf16>
    %k_3d = stablehlo.reshape %k_2d : (tensor<{r}x{kv_width}xbf16>) -> tensor<{r}x{kvh}x{hd}xbf16>
    %v_f32 = stablehlo.dot_general %h1, %wv, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{r}x{d}xbf16>, tensor<{kv_width}x{d}xbf16>) -> tensor<{r}x{kv_width}xf32>
    %v_2d = stablehlo.convert %v_f32 : (tensor<{r}x{kv_width}xf32>) -> tensor<{r}x{kv_width}xbf16>
    %v_3d = stablehlo.reshape %v_2d : (tensor<{r}x{kv_width}xbf16>) -> tensor<{r}x{kvh}x{hd}xbf16>"
    )?;
    push_rms_norm_bf16(
        &mut out,
        ("qn", "%q_3d", "%qn_w"),
        &[r, h],
        hd,
        spec.rms_norm_eps,
    )?;
    push_rms_norm_bf16(
        &mut out,
        ("kn", "%k_3d", "%kn_w"),
        &[r, kvh],
        hd,
        spec.rms_norm_eps,
    )?;
    writeln!(
        out,
        "    %cos_2d = \"stablehlo.slice\"(%rope) {{start_indices = array<i64: 0, 0>, limit_indices = array<i64: {r}, {half}>, strides = array<i64: 1, 1>}} : (tensor<{r}x{hd}xbf16>) -> tensor<{r}x{half}xbf16>
    %sin_2d = \"stablehlo.slice\"(%rope) {{start_indices = array<i64: 0, {half}>, limit_indices = array<i64: {r}, {hd}>, strides = array<i64: 1, 1>}} : (tensor<{r}x{hd}xbf16>) -> tensor<{r}x{half}xbf16>
    %cos_q = stablehlo.broadcast_in_dim %cos_2d, dims = [0, 2] : (tensor<{r}x{half}xbf16>) -> tensor<{r}x{h}x{half}xbf16>
    %sin_q = stablehlo.broadcast_in_dim %sin_2d, dims = [0, 2] : (tensor<{r}x{half}xbf16>) -> tensor<{r}x{h}x{half}xbf16>
    %cos_k = stablehlo.broadcast_in_dim %cos_2d, dims = [0, 2] : (tensor<{r}x{half}xbf16>) -> tensor<{r}x{kvh}x{half}xbf16>
    %sin_k = stablehlo.broadcast_in_dim %sin_2d, dims = [0, 2] : (tensor<{r}x{half}xbf16>) -> tensor<{r}x{kvh}x{half}xbf16>"
    )?;
    push_full_rope_3d(&mut out, "q_rot", "%qn", ("%cos_q", "%sin_q"), (r, h, hd))?;
    push_full_rope_3d(&mut out, "k_rot", "%kn", ("%cos_k", "%sin_k"), (r, kvh, hd))?;
    #[cfg(not(test))]
    let is_causal = true;
    #[cfg(test)]
    let is_causal = spec.causal;
    if chunks == 1 {
        writeln!(
            out,
            "    %q_4d = stablehlo.reshape %q_rot : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{kvh}x{group}x{hd}xbf16>
    %qt = stablehlo.transpose %q_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{kvh}x{group}x{hd}xbf16>) -> tensor<{kvh}x{group}x{r}x{hd}xbf16>
    %kt = stablehlo.transpose %k_rot, dims = [1, 0, 2] : (tensor<{r}x{kvh}x{hd}xbf16>) -> tensor<{kvh}x{r}x{hd}xbf16>
    %vt = stablehlo.transpose %v_3d, dims = [1, 0, 2] : (tensor<{r}x{kvh}x{hd}xbf16>) -> tensor<{kvh}x{r}x{hd}xbf16>
    %qk = stablehlo.dot_general %qt, %kt, batching_dims = [0] x [0], contracting_dims = [3] x [2], precision = [DEFAULT, DEFAULT] : (tensor<{kvh}x{group}x{r}x{hd}xbf16>, tensor<{kvh}x{r}x{hd}xbf16>) -> tensor<{kvh}x{group}x{r}x{r}xf32>
    %scale_s = stablehlo.constant dense<{scale_hex}> : tensor<f32>
    %scale = stablehlo.broadcast_in_dim %scale_s, dims = [] : (tensor<f32>) -> tensor<{kvh}x{group}x{r}x{r}xf32>
    %scores_raw = stablehlo.multiply %qk, %scale : tensor<{kvh}x{group}x{r}x{r}xf32>
    %neg_inf = stablehlo.constant dense<0xFF800000> : tensor<f32>"
        )?;
        let score_var = if is_causal {
            writeln!(
                out,
                "    %idx = \"stablehlo.iota\"() {{iota_dimension = 0 : i64}} : () -> tensor<{r}xi32>
    %q_pos = stablehlo.broadcast_in_dim %idx, dims = [0] : (tensor<{r}xi32>) -> tensor<{r}x{r}xi32>
    %k_pos = stablehlo.broadcast_in_dim %idx, dims = [1] : (tensor<{r}xi32>) -> tensor<{r}x{r}xi32>
    %mask_2d = stablehlo.compare GE, %q_pos, %k_pos, SIGNED : (tensor<{r}x{r}xi32>, tensor<{r}x{r}xi32>) -> tensor<{r}x{r}xi1>
    %causal_mask = stablehlo.broadcast_in_dim %mask_2d, dims = [2, 3] : (tensor<{r}x{r}xi1>) -> tensor<{kvh}x{group}x{r}x{r}xi1>
    %neg_inf_t = stablehlo.broadcast_in_dim %neg_inf, dims = [] : (tensor<f32>) -> tensor<{kvh}x{group}x{r}x{r}xf32>
    %scores = \"stablehlo.select\"(%causal_mask, %scores_raw, %neg_inf_t) : (tensor<{kvh}x{group}x{r}x{r}xi1>, tensor<{kvh}x{group}x{r}x{r}xf32>, tensor<{kvh}x{group}x{r}x{r}xf32>) -> tensor<{kvh}x{group}x{r}x{r}xf32>"
            )?;
            "%scores"
        } else {
            "%scores_raw"
        };
        writeln!(
            out,
            "    %max = \"stablehlo.reduce\"({score_var}, %neg_inf) ({{
      ^bb0(%a: tensor<f32>, %b: tensor<f32>):
        %m = stablehlo.maximum %a, %b : tensor<f32>
        stablehlo.return %m : tensor<f32>
    }}) {{dimensions = array<i64: 3>}} : (tensor<{kvh}x{group}x{r}x{r}xf32>, tensor<f32>) -> tensor<{kvh}x{group}x{r}xf32>
    %max_b = stablehlo.broadcast_in_dim %max, dims = [0, 1, 2] : (tensor<{kvh}x{group}x{r}xf32>) -> tensor<{kvh}x{group}x{r}x{r}xf32>
    %shifted = stablehlo.subtract {score_var}, %max_b : tensor<{kvh}x{group}x{r}x{r}xf32>
    %exp = stablehlo.exponential %shifted : tensor<{kvh}x{group}x{r}x{r}xf32>
    %sum = \"stablehlo.reduce\"(%exp, %f32_zero) ({{
      ^bb0(%a: tensor<f32>, %b: tensor<f32>):
        %s = stablehlo.add %a, %b : tensor<f32>
        stablehlo.return %s : tensor<f32>
    }}) {{dimensions = array<i64: 3>}} : (tensor<{kvh}x{group}x{r}x{r}xf32>, tensor<f32>) -> tensor<{kvh}x{group}x{r}xf32>
    %sum_b = stablehlo.broadcast_in_dim %sum, dims = [0, 1, 2] : (tensor<{kvh}x{group}x{r}xf32>) -> tensor<{kvh}x{group}x{r}x{r}xf32>
    %probs_f32 = stablehlo.divide %exp, %sum_b : tensor<{kvh}x{group}x{r}x{r}xf32>
    %probs = stablehlo.convert %probs_f32 : (tensor<{kvh}x{group}x{r}x{r}xf32>) -> tensor<{kvh}x{group}x{r}x{r}xbf16>
    %pv_f32 = stablehlo.dot_general %probs, %vt, batching_dims = [0] x [0], contracting_dims = [3] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{kvh}x{group}x{r}x{r}xbf16>, tensor<{kvh}x{r}x{hd}xbf16>) -> tensor<{kvh}x{group}x{r}x{hd}xf32>
    %pv_bf16 = stablehlo.convert %pv_f32 : (tensor<{kvh}x{group}x{r}x{hd}xf32>) -> tensor<{kvh}x{group}x{r}x{hd}xbf16>
    %attn_t = stablehlo.transpose %pv_bf16, dims = [2, 0, 1, 3] : (tensor<{kvh}x{group}x{r}x{hd}xbf16>) -> tensor<{r}x{kvh}x{group}x{hd}xbf16>
    %attn_flat = stablehlo.reshape %attn_t : (tensor<{r}x{kvh}x{group}x{hd}xbf16>) -> tensor<{r}x{q_width}xbf16>"
        )?;
    } else if hc.is_multiple_of(group) {
        let kvc = hc / group;
        let q_chunk_ty = format!("tensor<{chunks}x{kvc}x{group}x{r}x{hd}xbf16>");
        let kv_chunk_ty = format!("tensor<{chunks}x{kvc}x{r}x{hd}xbf16>");
        let gqa_mask_ty = format!("tensor<{kvc}x{group}x{r}x{r}xi1>");
        let score_ty = format!("tensor<{kvc}x{group}x{r}x{r}xf32>");
        let stat_ty = format!("tensor<{kvc}x{group}x{r}xf32>");
        let (mask_line, extra_zero_t) = if is_causal {
            (
                format!(
                    "        %wneg_inf_t = stablehlo.broadcast_in_dim %wneg_inf, dims = [] : (tensor<f32>) -> {score_ty}
        %wscores = \"stablehlo.select\"(%wmask, %wscores_raw, %wneg_inf_t) : ({gqa_mask_ty}, {score_ty}, {score_ty}) -> {score_ty}"
                ),
                String::new(),
            )
        } else {
            (
                format!("        %wscores = stablehlo.add %wscores_raw, %wzero_t : {score_ty}"),
                format!(
                    "        %wzero_s = stablehlo.constant dense<0.000000e+00> : tensor<f32>
        %wzero_t = stablehlo.broadcast_in_dim %wzero_s, dims = [] : (tensor<f32>) -> {score_ty}\n"
                ),
            )
        };
        writeln!(
            out,
            "    %q_5d = stablehlo.reshape %q_rot : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{chunks}x{kvc}x{group}x{hd}xbf16>
    %qt = stablehlo.transpose %q_5d, dims = [1, 2, 3, 0, 4] : (tensor<{r}x{chunks}x{kvc}x{group}x{hd}xbf16>) -> {q_chunk_ty}
    %k_4d = stablehlo.reshape %k_rot : (tensor<{r}x{kvh}x{hd}xbf16>) -> tensor<{r}x{chunks}x{kvc}x{hd}xbf16>
    %kt = stablehlo.transpose %k_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{kvc}x{hd}xbf16>) -> {kv_chunk_ty}
    %v_4d = stablehlo.reshape %v_3d : (tensor<{r}x{kvh}x{hd}xbf16>) -> tensor<{r}x{chunks}x{kvc}x{hd}xbf16>
    %vt = stablehlo.transpose %v_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{kvc}x{hd}xbf16>) -> {kv_chunk_ty}
    %idx = \"stablehlo.iota\"() {{iota_dimension = 0 : i64}} : () -> tensor<{r}xi32>
    %q_pos = stablehlo.broadcast_in_dim %idx, dims = [0] : (tensor<{r}xi32>) -> tensor<{r}x{r}xi32>
    %k_pos = stablehlo.broadcast_in_dim %idx, dims = [1] : (tensor<{r}xi32>) -> tensor<{r}x{r}xi32>
    %mask_2d = stablehlo.compare GE, %q_pos, %k_pos, SIGNED : (tensor<{r}x{r}xi32>, tensor<{r}x{r}xi32>) -> tensor<{r}x{r}xi1>
    %causal_mask = stablehlo.broadcast_in_dim %mask_2d, dims = [2, 3] : (tensor<{r}x{r}xi1>) -> {gqa_mask_ty}
    %i_init = stablehlo.constant dense<0> : tensor<i32>
    %bf16_zero_s = stablehlo.convert %f32_zero : (tensor<f32>) -> tensor<bf16>
    %acc_init = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> {q_chunk_ty}
    %attn_while:6 = \"stablehlo.while\"(%i_init, %acc_init, %qt, %kt, %vt, %causal_mask) ({{
      ^bb0(%wi: tensor<i32>, %wacc: {q_chunk_ty}, %wqt: {q_chunk_ty}, %wkt: {kv_chunk_ty}, %wvt: {kv_chunk_ty}, %wmask: {gqa_mask_ty}):
        %wlim = stablehlo.constant dense<{chunks}> : tensor<i32>
        %wcond = stablehlo.compare LT, %wi, %wlim, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
        stablehlo.return %wcond : tensor<i1>
    }}, {{
      ^bb0(%wi: tensor<i32>, %wacc: {q_chunk_ty}, %wqt: {q_chunk_ty}, %wkt: {kv_chunk_ty}, %wvt: {kv_chunk_ty}, %wmask: {gqa_mask_ty}):
        %wc0 = stablehlo.constant dense<0> : tensor<i32>
        %wc1 = stablehlo.constant dense<1> : tensor<i32>
        %wqc_5d = \"stablehlo.dynamic_slice\"(%wqt, %wi, %wc0, %wc0, %wc0, %wc0) {{slice_sizes = array<i64: 1, {kvc}, {group}, {r}, {hd}>}} : ({q_chunk_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{kvc}x{group}x{r}x{hd}xbf16>
        %wqc = stablehlo.reshape %wqc_5d : (tensor<1x{kvc}x{group}x{r}x{hd}xbf16>) -> tensor<{kvc}x{group}x{r}x{hd}xbf16>
        %wkc_4d = \"stablehlo.dynamic_slice\"(%wkt, %wi, %wc0, %wc0, %wc0) {{slice_sizes = array<i64: 1, {kvc}, {r}, {hd}>}} : ({kv_chunk_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{kvc}x{r}x{hd}xbf16>
        %wkc = stablehlo.reshape %wkc_4d : (tensor<1x{kvc}x{r}x{hd}xbf16>) -> tensor<{kvc}x{r}x{hd}xbf16>
        %wvc_4d = \"stablehlo.dynamic_slice\"(%wvt, %wi, %wc0, %wc0, %wc0) {{slice_sizes = array<i64: 1, {kvc}, {r}, {hd}>}} : ({kv_chunk_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{kvc}x{r}x{hd}xbf16>
        %wvc = stablehlo.reshape %wvc_4d : (tensor<1x{kvc}x{r}x{hd}xbf16>) -> tensor<{kvc}x{r}x{hd}xbf16>
        %wqk = stablehlo.dot_general %wqc, %wkc, batching_dims = [0] x [0], contracting_dims = [3] x [2], precision = [DEFAULT, DEFAULT] : (tensor<{kvc}x{group}x{r}x{hd}xbf16>, tensor<{kvc}x{r}x{hd}xbf16>) -> {score_ty}
        %wscale_s = stablehlo.constant dense<{scale_hex}> : tensor<f32>
        %wscale = stablehlo.broadcast_in_dim %wscale_s, dims = [] : (tensor<f32>) -> {score_ty}
        %wscores_raw = stablehlo.multiply %wqk, %wscale : {score_ty}
        %wneg_inf = stablehlo.constant dense<0xFF800000> : tensor<f32>
{extra_zero_t}{mask_line}
        %wmax = \"stablehlo.reduce\"(%wscores, %wneg_inf) ({{
          ^bb0(%a: tensor<f32>, %b: tensor<f32>):
            %m = stablehlo.maximum %a, %b : tensor<f32>
            stablehlo.return %m : tensor<f32>
        }}) {{dimensions = array<i64: 3>}} : ({score_ty}, tensor<f32>) -> {stat_ty}
        %wmax_b = stablehlo.broadcast_in_dim %wmax, dims = [0, 1, 2] : ({stat_ty}) -> {score_ty}
        %wshifted = stablehlo.subtract %wscores, %wmax_b : {score_ty}
        %wexp = stablehlo.exponential %wshifted : {score_ty}
        %wzero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
        %wsum = \"stablehlo.reduce\"(%wexp, %wzero) ({{
          ^bb0(%a: tensor<f32>, %b: tensor<f32>):
            %s = stablehlo.add %a, %b : tensor<f32>
            stablehlo.return %s : tensor<f32>
        }}) {{dimensions = array<i64: 3>}} : ({score_ty}, tensor<f32>) -> {stat_ty}
        %wsum_b = stablehlo.broadcast_in_dim %wsum, dims = [0, 1, 2] : ({stat_ty}) -> {score_ty}
        %wprobs_f32 = stablehlo.divide %wexp, %wsum_b : {score_ty}
        %wprobs = stablehlo.convert %wprobs_f32 : ({score_ty}) -> tensor<{kvc}x{group}x{r}x{r}xbf16>
        %wpv_f32 = stablehlo.dot_general %wprobs, %wvc, batching_dims = [0] x [0], contracting_dims = [3] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{kvc}x{group}x{r}x{r}xbf16>, tensor<{kvc}x{r}x{hd}xbf16>) -> tensor<{kvc}x{group}x{r}x{hd}xf32>
        %wpv_bf16 = stablehlo.convert %wpv_f32 : (tensor<{kvc}x{group}x{r}x{hd}xf32>) -> tensor<{kvc}x{group}x{r}x{hd}xbf16>
        %wpv_5d = stablehlo.reshape %wpv_bf16 : (tensor<{kvc}x{group}x{r}x{hd}xbf16>) -> tensor<1x{kvc}x{group}x{r}x{hd}xbf16>
        %wacc_next = \"stablehlo.dynamic_update_slice\"(%wacc, %wpv_5d, %wi, %wc0, %wc0, %wc0, %wc0) : ({q_chunk_ty}, tensor<1x{kvc}x{group}x{r}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> {q_chunk_ty}
        %wi_next = stablehlo.add %wi, %wc1 : tensor<i32>
        stablehlo.return %wi_next, %wacc_next, %wqt, %wkt, %wvt, %wmask : tensor<i32>, {q_chunk_ty}, {q_chunk_ty}, {kv_chunk_ty}, {kv_chunk_ty}, {gqa_mask_ty}
    }}) : (tensor<i32>, {q_chunk_ty}, {q_chunk_ty}, {kv_chunk_ty}, {kv_chunk_ty}, {gqa_mask_ty}) -> (tensor<i32>, {q_chunk_ty}, {q_chunk_ty}, {kv_chunk_ty}, {kv_chunk_ty}, {gqa_mask_ty})
    %attn_t = stablehlo.transpose %attn_while#1, dims = [3, 0, 1, 2, 4] : ({q_chunk_ty}) -> tensor<{r}x{chunks}x{kvc}x{group}x{hd}xbf16>
    %attn_flat = stablehlo.reshape %attn_t : (tensor<{r}x{chunks}x{kvc}x{group}x{hd}xbf16>) -> tensor<{r}x{q_width}xbf16>"
        )?;
    } else if group.is_multiple_of(hc) {
        let sub = group / hc;
        let kv_ty = format!("tensor<{kvh}x{r}x{hd}xbf16>");
        let (mask_line, extra_zero_t) = if is_causal {
            (
                format!(
                    "        %wneg_inf_t = stablehlo.broadcast_in_dim %wneg_inf, dims = [] : (tensor<f32>) -> tensor<{hc}x{r}x{r}xf32>
        %wscores = \"stablehlo.select\"(%wmask, %wscores_raw, %wneg_inf_t) : ({mask_ty}, tensor<{hc}x{r}x{r}xf32>, tensor<{hc}x{r}x{r}xf32>) -> tensor<{hc}x{r}x{r}xf32>"
                ),
                String::new(),
            )
        } else {
            (
                format!("        %wscores = stablehlo.add %wscores_raw, %wzero_t : tensor<{hc}x{r}x{r}xf32>"),
                format!(
                    "        %wzero_s = stablehlo.constant dense<0.000000e+00> : tensor<f32>
        %wzero_t = stablehlo.broadcast_in_dim %wzero_s, dims = [] : (tensor<f32>) -> tensor<{hc}x{r}x{r}xf32>\n"
                ),
            )
        };
        writeln!(
            out,
            "    %q_4d = stablehlo.reshape %q_rot : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>
    %qt = stablehlo.transpose %q_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> {chunk_ty}
    %kt = stablehlo.transpose %k_rot, dims = [1, 0, 2] : (tensor<{r}x{kvh}x{hd}xbf16>) -> {kv_ty}
    %vt = stablehlo.transpose %v_3d, dims = [1, 0, 2] : (tensor<{r}x{kvh}x{hd}xbf16>) -> {kv_ty}
    %idx = \"stablehlo.iota\"() {{iota_dimension = 0 : i64}} : () -> tensor<{r}xi32>
    %q_pos = stablehlo.broadcast_in_dim %idx, dims = [0] : (tensor<{r}xi32>) -> tensor<{r}x{r}xi32>
    %k_pos = stablehlo.broadcast_in_dim %idx, dims = [1] : (tensor<{r}xi32>) -> tensor<{r}x{r}xi32>
    %mask_2d = stablehlo.compare GE, %q_pos, %k_pos, SIGNED : (tensor<{r}x{r}xi32>, tensor<{r}x{r}xi32>) -> tensor<{r}x{r}xi1>
    %causal_mask = stablehlo.broadcast_in_dim %mask_2d, dims = [1, 2] : (tensor<{r}x{r}xi1>) -> {mask_ty}
    %i_init = stablehlo.constant dense<0> : tensor<i32>
    %bf16_zero_s = stablehlo.convert %f32_zero : (tensor<f32>) -> tensor<bf16>
    %acc_init = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> {chunk_ty}
    %attn_while:6 = \"stablehlo.while\"(%i_init, %acc_init, %qt, %kt, %vt, %causal_mask) ({{
      ^bb0(%wi: tensor<i32>, %wacc: {chunk_ty}, %wqt: {chunk_ty}, %wkt: {kv_ty}, %wvt: {kv_ty}, %wmask: {mask_ty}):
        %wlim = stablehlo.constant dense<{chunks}> : tensor<i32>
        %wcond = stablehlo.compare LT, %wi, %wlim, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
        stablehlo.return %wcond : tensor<i1>
    }}, {{
      ^bb0(%wi: tensor<i32>, %wacc: {chunk_ty}, %wqt: {chunk_ty}, %wkt: {kv_ty}, %wvt: {kv_ty}, %wmask: {mask_ty}):
        %wc0 = stablehlo.constant dense<0> : tensor<i32>
        %wc1 = stablehlo.constant dense<1> : tensor<i32>
        %wsub = stablehlo.constant dense<{sub}> : tensor<i32>
        %wkv_i = stablehlo.divide %wi, %wsub : tensor<i32>
        %wqc_4d = \"stablehlo.dynamic_slice\"(%wqt, %wi, %wc0, %wc0, %wc0) {{slice_sizes = array<i64: 1, {hc}, {r}, {hd}>}} : ({chunk_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{hc}x{r}x{hd}xbf16>
        %wqc = stablehlo.reshape %wqc_4d : (tensor<1x{hc}x{r}x{hd}xbf16>) -> tensor<{hc}x{r}x{hd}xbf16>
        %wkc_3d = \"stablehlo.dynamic_slice\"(%wkt, %wkv_i, %wc0, %wc0) {{slice_sizes = array<i64: 1, {r}, {hd}>}} : ({kv_ty}, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{r}x{hd}xbf16>
        %wkc = stablehlo.reshape %wkc_3d : (tensor<1x{r}x{hd}xbf16>) -> tensor<{r}x{hd}xbf16>
        %wvc_3d = \"stablehlo.dynamic_slice\"(%wvt, %wkv_i, %wc0, %wc0) {{slice_sizes = array<i64: 1, {r}, {hd}>}} : ({kv_ty}, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{r}x{hd}xbf16>
        %wvc = stablehlo.reshape %wvc_3d : (tensor<1x{r}x{hd}xbf16>) -> tensor<{r}x{hd}xbf16>
        %wqk = stablehlo.dot_general %wqc, %wkc, batching_dims = [] x [], contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{hc}x{r}x{hd}xbf16>, tensor<{r}x{hd}xbf16>) -> tensor<{hc}x{r}x{r}xf32>
        %wscale_s = stablehlo.constant dense<{scale_hex}> : tensor<f32>
        %wscale = stablehlo.broadcast_in_dim %wscale_s, dims = [] : (tensor<f32>) -> tensor<{hc}x{r}x{r}xf32>
        %wscores_raw = stablehlo.multiply %wqk, %wscale : tensor<{hc}x{r}x{r}xf32>
        %wneg_inf = stablehlo.constant dense<0xFF800000> : tensor<f32>
{extra_zero_t}{mask_line}
        %wmax = \"stablehlo.reduce\"(%wscores, %wneg_inf) ({{
          ^bb0(%a: tensor<f32>, %b: tensor<f32>):
            %m = stablehlo.maximum %a, %b : tensor<f32>
            stablehlo.return %m : tensor<f32>
        }}) {{dimensions = array<i64: 2>}} : (tensor<{hc}x{r}x{r}xf32>, tensor<f32>) -> tensor<{hc}x{r}xf32>
        %wmax_b = stablehlo.broadcast_in_dim %wmax, dims = [0, 1] : (tensor<{hc}x{r}xf32>) -> tensor<{hc}x{r}x{r}xf32>
        %wshifted = stablehlo.subtract %wscores, %wmax_b : tensor<{hc}x{r}x{r}xf32>
        %wexp = stablehlo.exponential %wshifted : tensor<{hc}x{r}x{r}xf32>
        %wzero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
        %wsum = \"stablehlo.reduce\"(%wexp, %wzero) ({{
          ^bb0(%a: tensor<f32>, %b: tensor<f32>):
            %s = stablehlo.add %a, %b : tensor<f32>
            stablehlo.return %s : tensor<f32>
        }}) {{dimensions = array<i64: 2>}} : (tensor<{hc}x{r}x{r}xf32>, tensor<f32>) -> tensor<{hc}x{r}xf32>
        %wsum_b = stablehlo.broadcast_in_dim %wsum, dims = [0, 1] : (tensor<{hc}x{r}xf32>) -> tensor<{hc}x{r}x{r}xf32>
        %wprobs_f32 = stablehlo.divide %wexp, %wsum_b : tensor<{hc}x{r}x{r}xf32>
        %wprobs = stablehlo.convert %wprobs_f32 : (tensor<{hc}x{r}x{r}xf32>) -> tensor<{hc}x{r}x{r}xbf16>
        %wpv_f32 = stablehlo.dot_general %wprobs, %wvc, batching_dims = [] x [], contracting_dims = [2] x [0], precision = [DEFAULT, DEFAULT] : (tensor<{hc}x{r}x{r}xbf16>, tensor<{r}x{hd}xbf16>) -> tensor<{hc}x{r}x{hd}xf32>
        %wpv_bf16 = stablehlo.convert %wpv_f32 : (tensor<{hc}x{r}x{hd}xf32>) -> tensor<{hc}x{r}x{hd}xbf16>
        %wpv_4d = stablehlo.reshape %wpv_bf16 : (tensor<{hc}x{r}x{hd}xbf16>) -> tensor<1x{hc}x{r}x{hd}xbf16>
        %wacc_next = \"stablehlo.dynamic_update_slice\"(%wacc, %wpv_4d, %wi, %wc0, %wc0, %wc0) : ({chunk_ty}, tensor<1x{hc}x{r}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> {chunk_ty}
        %wi_next = stablehlo.add %wi, %wc1 : tensor<i32>
        stablehlo.return %wi_next, %wacc_next, %wqt, %wkt, %wvt, %wmask : tensor<i32>, {chunk_ty}, {chunk_ty}, {kv_ty}, {kv_ty}, {mask_ty}
    }}) : (tensor<i32>, {chunk_ty}, {chunk_ty}, {kv_ty}, {kv_ty}, {mask_ty}) -> (tensor<i32>, {chunk_ty}, {chunk_ty}, {kv_ty}, {kv_ty}, {mask_ty})
    %attn_t = stablehlo.transpose %attn_while#1, dims = [2, 0, 1, 3] : ({chunk_ty}) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>
    %attn_flat = stablehlo.reshape %attn_t : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> tensor<{r}x{q_width}xbf16>"
        )?;
    } else {
        let (mask_line, extra_zero_t) = if is_causal {
            (
                format!(
                    "        %wneg_inf_t = stablehlo.broadcast_in_dim %wneg_inf, dims = [] : (tensor<f32>) -> tensor<{hc}x{r}x{r}xf32>
        %wscores = \"stablehlo.select\"(%wmask, %wscores_raw, %wneg_inf_t) : ({mask_ty}, tensor<{hc}x{r}x{r}xf32>, tensor<{hc}x{r}x{r}xf32>) -> tensor<{hc}x{r}x{r}xf32>"
                ),
                String::new(),
            )
        } else {
            (
                format!("        %wscores = stablehlo.add %wscores_raw, %wzero_t : tensor<{hc}x{r}x{r}xf32>"),
                format!(
                    "        %wzero_s = stablehlo.constant dense<0.000000e+00> : tensor<f32>
        %wzero_t = stablehlo.broadcast_in_dim %wzero_s, dims = [] : (tensor<f32>) -> tensor<{hc}x{r}x{r}xf32>\n"
                ),
            )
        };
        writeln!(
            out,
            "    %k_rep = stablehlo.broadcast_in_dim %k_rot, dims = [0, 1, 3] : (tensor<{r}x{kvh}x{hd}xbf16>) -> tensor<{r}x{kvh}x{group}x{hd}xbf16>
    %k_full = stablehlo.reshape %k_rep : (tensor<{r}x{kvh}x{group}x{hd}xbf16>) -> tensor<{r}x{h}x{hd}xbf16>
    %v_rep = stablehlo.broadcast_in_dim %v_3d, dims = [0, 1, 3] : (tensor<{r}x{kvh}x{hd}xbf16>) -> tensor<{r}x{kvh}x{group}x{hd}xbf16>
    %v_full = stablehlo.reshape %v_rep : (tensor<{r}x{kvh}x{group}x{hd}xbf16>) -> tensor<{r}x{h}x{hd}xbf16>
    %q_4d = stablehlo.reshape %q_rot : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>
    %qt = stablehlo.transpose %q_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> {chunk_ty}
    %k_4d = stablehlo.reshape %k_full : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>
    %kt = stablehlo.transpose %k_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> {chunk_ty}
    %v_4d = stablehlo.reshape %v_full : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>
    %vt = stablehlo.transpose %v_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> {chunk_ty}
    %idx = \"stablehlo.iota\"() {{iota_dimension = 0 : i64}} : () -> tensor<{r}xi32>
    %q_pos = stablehlo.broadcast_in_dim %idx, dims = [0] : (tensor<{r}xi32>) -> tensor<{r}x{r}xi32>
    %k_pos = stablehlo.broadcast_in_dim %idx, dims = [1] : (tensor<{r}xi32>) -> tensor<{r}x{r}xi32>
    %mask_2d = stablehlo.compare GE, %q_pos, %k_pos, SIGNED : (tensor<{r}x{r}xi32>, tensor<{r}x{r}xi32>) -> tensor<{r}x{r}xi1>
    %causal_mask = stablehlo.broadcast_in_dim %mask_2d, dims = [1, 2] : (tensor<{r}x{r}xi1>) -> {mask_ty}
    %i_init = stablehlo.constant dense<0> : tensor<i32>
    %bf16_zero_s = stablehlo.convert %f32_zero : (tensor<f32>) -> tensor<bf16>
    %acc_init = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> {chunk_ty}
    %attn_while:6 = \"stablehlo.while\"(%i_init, %acc_init, %qt, %kt, %vt, %causal_mask) ({{
      ^bb0(%wi: tensor<i32>, %wacc: {chunk_ty}, %wqt: {chunk_ty}, %wkt: {chunk_ty}, %wvt: {chunk_ty}, %wmask: {mask_ty}):
        %wlim = stablehlo.constant dense<{chunks}> : tensor<i32>
        %wcond = stablehlo.compare LT, %wi, %wlim, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
        stablehlo.return %wcond : tensor<i1>
    }}, {{
      ^bb0(%wi: tensor<i32>, %wacc: {chunk_ty}, %wqt: {chunk_ty}, %wkt: {chunk_ty}, %wvt: {chunk_ty}, %wmask: {mask_ty}):
        %wc0 = stablehlo.constant dense<0> : tensor<i32>
        %wc1 = stablehlo.constant dense<1> : tensor<i32>
        %wqc_4d = \"stablehlo.dynamic_slice\"(%wqt, %wi, %wc0, %wc0, %wc0) {{slice_sizes = array<i64: 1, {hc}, {r}, {hd}>}} : ({chunk_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{hc}x{r}x{hd}xbf16>
        %wqc = stablehlo.reshape %wqc_4d : (tensor<1x{hc}x{r}x{hd}xbf16>) -> tensor<{hc}x{r}x{hd}xbf16>
        %wkc_4d = \"stablehlo.dynamic_slice\"(%wkt, %wi, %wc0, %wc0, %wc0) {{slice_sizes = array<i64: 1, {hc}, {r}, {hd}>}} : ({chunk_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{hc}x{r}x{hd}xbf16>
        %wkc = stablehlo.reshape %wkc_4d : (tensor<1x{hc}x{r}x{hd}xbf16>) -> tensor<{hc}x{r}x{hd}xbf16>
        %wvc_4d = \"stablehlo.dynamic_slice\"(%wvt, %wi, %wc0, %wc0, %wc0) {{slice_sizes = array<i64: 1, {hc}, {r}, {hd}>}} : ({chunk_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{hc}x{r}x{hd}xbf16>
        %wvc = stablehlo.reshape %wvc_4d : (tensor<1x{hc}x{r}x{hd}xbf16>) -> tensor<{hc}x{r}x{hd}xbf16>
        %wqk = stablehlo.dot_general %wqc, %wkc, batching_dims = [0] x [0], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<{hc}x{r}x{hd}xbf16>, tensor<{hc}x{r}x{hd}xbf16>) -> tensor<{hc}x{r}x{r}xf32>
        %wscale_s = stablehlo.constant dense<{scale_hex}> : tensor<f32>
        %wscale = stablehlo.broadcast_in_dim %wscale_s, dims = [] : (tensor<f32>) -> tensor<{hc}x{r}x{r}xf32>
        %wscores_raw = stablehlo.multiply %wqk, %wscale : tensor<{hc}x{r}x{r}xf32>
        %wneg_inf = stablehlo.constant dense<0xFF800000> : tensor<f32>
{extra_zero_t}{mask_line}
        %wmax = \"stablehlo.reduce\"(%wscores, %wneg_inf) ({{
          ^bb0(%a: tensor<f32>, %b: tensor<f32>):
            %m = stablehlo.maximum %a, %b : tensor<f32>
            stablehlo.return %m : tensor<f32>
        }}) {{dimensions = array<i64: 2>}} : (tensor<{hc}x{r}x{r}xf32>, tensor<f32>) -> tensor<{hc}x{r}xf32>
        %wmax_b = stablehlo.broadcast_in_dim %wmax, dims = [0, 1] : (tensor<{hc}x{r}xf32>) -> tensor<{hc}x{r}x{r}xf32>
        %wshifted = stablehlo.subtract %wscores, %wmax_b : tensor<{hc}x{r}x{r}xf32>
        %wexp = stablehlo.exponential %wshifted : tensor<{hc}x{r}x{r}xf32>
        %wzero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
        %wsum = \"stablehlo.reduce\"(%wexp, %wzero) ({{
          ^bb0(%a: tensor<f32>, %b: tensor<f32>):
            %s = stablehlo.add %a, %b : tensor<f32>
            stablehlo.return %s : tensor<f32>
        }}) {{dimensions = array<i64: 2>}} : (tensor<{hc}x{r}x{r}xf32>, tensor<f32>) -> tensor<{hc}x{r}xf32>
        %wsum_b = stablehlo.broadcast_in_dim %wsum, dims = [0, 1] : (tensor<{hc}x{r}xf32>) -> tensor<{hc}x{r}x{r}xf32>
        %wprobs_f32 = stablehlo.divide %wexp, %wsum_b : tensor<{hc}x{r}x{r}xf32>
        %wprobs = stablehlo.convert %wprobs_f32 : (tensor<{hc}x{r}x{r}xf32>) -> tensor<{hc}x{r}x{r}xbf16>
        %wpv_f32 = stablehlo.dot_general %wprobs, %wvc, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{hc}x{r}x{r}xbf16>, tensor<{hc}x{r}x{hd}xbf16>) -> tensor<{hc}x{r}x{hd}xf32>
        %wpv_bf16 = stablehlo.convert %wpv_f32 : (tensor<{hc}x{r}x{hd}xf32>) -> tensor<{hc}x{r}x{hd}xbf16>
        %wpv_4d = stablehlo.reshape %wpv_bf16 : (tensor<{hc}x{r}x{hd}xbf16>) -> tensor<1x{hc}x{r}x{hd}xbf16>
        %wacc_next = \"stablehlo.dynamic_update_slice\"(%wacc, %wpv_4d, %wi, %wc0, %wc0, %wc0) : ({chunk_ty}, tensor<1x{hc}x{r}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> {chunk_ty}
        %wi_next = stablehlo.add %wi, %wc1 : tensor<i32>
        stablehlo.return %wi_next, %wacc_next, %wqt, %wkt, %wvt, %wmask : tensor<i32>, {chunk_ty}, {chunk_ty}, {chunk_ty}, {chunk_ty}, {mask_ty}
    }}) : (tensor<i32>, {chunk_ty}, {chunk_ty}, {chunk_ty}, {chunk_ty}, {mask_ty}) -> (tensor<i32>, {chunk_ty}, {chunk_ty}, {chunk_ty}, {chunk_ty}, {mask_ty})
    %attn_t = stablehlo.transpose %attn_while#1, dims = [2, 0, 1, 3] : ({chunk_ty}) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>
    %attn_flat = stablehlo.reshape %attn_t : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> tensor<{r}x{q_width}xbf16>"
        )?;
    }
    writeln!(
        out,
        "    %aout_f32 = stablehlo.dot_general %attn_flat, %wo, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{r}x{q_width}xbf16>, tensor<{d}x{q_width}xbf16>) -> tensor<{r}x{d}xf32>
    %aout = stablehlo.convert %aout_f32 : (tensor<{r}x{d}xf32>) -> tensor<{r}x{d}xbf16>
    %x_mid = stablehlo.add %x, %aout : tensor<{r}x{d}xbf16>"
    )?;
    push_rms_norm_bf16(
        &mut out,
        ("h2", "%x_mid", "%norm2_w"),
        &[r],
        d,
        spec.rms_norm_eps,
    )?;
    writeln!(
        out,
        "    %gate_f32 = stablehlo.dot_general %h2, %wgate, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{r}x{d}xbf16>, tensor<{inter}x{d}xbf16>) -> tensor<{r}x{inter}xf32>
    %gate = stablehlo.convert %gate_f32 : (tensor<{r}x{inter}xf32>) -> tensor<{r}x{inter}xbf16>
    %up_f32 = stablehlo.dot_general %h2, %wup, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{r}x{d}xbf16>, tensor<{inter}x{d}xbf16>) -> tensor<{r}x{inter}xf32>
    %up = stablehlo.convert %up_f32 : (tensor<{r}x{inter}xf32>) -> tensor<{r}x{inter}xbf16>
    %g_f32 = stablehlo.convert %gate : (tensor<{r}x{inter}xbf16>) -> tensor<{r}x{inter}xf32>
    %g_sig = stablehlo.logistic %g_f32 : tensor<{r}x{inter}xf32>
    %g_silu_f32 = stablehlo.multiply %g_f32, %g_sig : tensor<{r}x{inter}xf32>
    %g_silu = stablehlo.convert %g_silu_f32 : (tensor<{r}x{inter}xf32>) -> tensor<{r}x{inter}xbf16>
    %mlp_act = stablehlo.multiply %g_silu, %up : tensor<{r}x{inter}xbf16>
    %down_f32 = stablehlo.dot_general %mlp_act, %wdown, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{r}x{inter}xbf16>, tensor<{d}x{inter}xbf16>) -> tensor<{r}x{d}xf32>
    %down = stablehlo.convert %down_f32 : (tensor<{r}x{d}xf32>) -> tensor<{r}x{d}xbf16>
    %out = stablehlo.add %x_mid, %down : tensor<{r}x{d}xbf16>
    func.return %out : tensor<{r}x{d}xbf16>
  }}
}}"
    )?;
    Ok(out)
}

fn push_full_rope_3d(
    out: &mut String,
    prefix: &str,
    input: &str,
    (cos_name, sin_name): (&str, &str),
    (rows, heads, head_dim): (usize, usize, usize),
) -> Result<()> {
    let half = head_dim / 2;
    writeln!(
        out,
        "    %{prefix}_x1 = \"stablehlo.slice\"({input}) {{start_indices = array<i64: 0, 0, 0>, limit_indices = array<i64: {rows}, {heads}, {half}>, strides = array<i64: 1, 1, 1>}} : (tensor<{rows}x{heads}x{head_dim}xbf16>) -> tensor<{rows}x{heads}x{half}xbf16>
    %{prefix}_x2 = \"stablehlo.slice\"({input}) {{start_indices = array<i64: 0, 0, {half}>, limit_indices = array<i64: {rows}, {heads}, {head_dim}>, strides = array<i64: 1, 1, 1>}} : (tensor<{rows}x{heads}x{head_dim}xbf16>) -> tensor<{rows}x{heads}x{half}xbf16>
    %{prefix}_t1 = stablehlo.multiply %{prefix}_x1, {cos_name} : tensor<{rows}x{heads}x{half}xbf16>
    %{prefix}_t2 = stablehlo.multiply %{prefix}_x2, {sin_name} : tensor<{rows}x{heads}x{half}xbf16>
    %{prefix}_lo = stablehlo.subtract %{prefix}_t1, %{prefix}_t2 : tensor<{rows}x{heads}x{half}xbf16>
    %{prefix}_t3 = stablehlo.multiply %{prefix}_x2, {cos_name} : tensor<{rows}x{heads}x{half}xbf16>
    %{prefix}_t4 = stablehlo.multiply %{prefix}_x1, {sin_name} : tensor<{rows}x{heads}x{half}xbf16>
    %{prefix}_hi = stablehlo.add %{prefix}_t3, %{prefix}_t4 : tensor<{rows}x{heads}x{half}xbf16>
    %{prefix} = \"stablehlo.concatenate\"(%{prefix}_lo, %{prefix}_hi) {{dimension = 2 : i64}} : (tensor<{rows}x{heads}x{half}xbf16>, tensor<{rows}x{heads}x{half}xbf16>) -> tensor<{rows}x{heads}x{head_dim}xbf16>"
    )?;
    Ok(())
}

fn push_vae_rms_norm_f32_to_bf16(
    out: &mut String,
    prefix: &str,
    input: &str,
    weight_f32: &str,
    (batch, tokens, dim, eps): (usize, usize, usize, f32),
) -> Result<()> {
    let inv_d = f32_hex(1.0f32 / dim as f32);
    let eps_hex = f32_hex(eps);
    writeln!(
        out,
        "    %{prefix}_sq = stablehlo.multiply {input}, {input} : tensor<{batch}x{tokens}x{dim}xf32>
    %{prefix}_sum = \"stablehlo.reduce\"(%{prefix}_sq, %f32_zero) ({{
      ^bb0(%a: tensor<f32>, %c: tensor<f32>):
        %s = stablehlo.add %a, %c : tensor<f32>
        stablehlo.return %s : tensor<f32>
    }}) {{dimensions = array<i64: 2>}} : (tensor<{batch}x{tokens}x{dim}xf32>, tensor<f32>) -> tensor<{batch}x{tokens}xf32>
    %{prefix}_inv_s = stablehlo.constant dense<{inv_d}> : tensor<f32>
    %{prefix}_inv = stablehlo.broadcast_in_dim %{prefix}_inv_s, dims = [] : (tensor<f32>) -> tensor<{batch}x{tokens}xf32>
    %{prefix}_mean = stablehlo.multiply %{prefix}_sum, %{prefix}_inv : tensor<{batch}x{tokens}xf32>
    %{prefix}_eps_s = stablehlo.constant dense<{eps_hex}> : tensor<f32>
    %{prefix}_eps = stablehlo.broadcast_in_dim %{prefix}_eps_s, dims = [] : (tensor<f32>) -> tensor<{batch}x{tokens}xf32>
    %{prefix}_var = stablehlo.add %{prefix}_mean, %{prefix}_eps : tensor<{batch}x{tokens}xf32>
    %{prefix}_rstd = stablehlo.rsqrt %{prefix}_var : tensor<{batch}x{tokens}xf32>
    %{prefix}_rstd_b = stablehlo.broadcast_in_dim %{prefix}_rstd, dims = [0, 1] : (tensor<{batch}x{tokens}xf32>) -> tensor<{batch}x{tokens}x{dim}xf32>
    %{prefix}_norm = stablehlo.multiply {input}, %{prefix}_rstd_b : tensor<{batch}x{tokens}x{dim}xf32>
    %{prefix}_wb = stablehlo.broadcast_in_dim {weight_f32}, dims = [2] : (tensor<{dim}xf32>) -> tensor<{batch}x{tokens}x{dim}xf32>
    %{prefix}_scaled = stablehlo.multiply %{prefix}_norm, %{prefix}_wb : tensor<{batch}x{tokens}x{dim}xf32>
    %{prefix} = stablehlo.convert %{prefix}_scaled : (tensor<{batch}x{tokens}x{dim}xf32>) -> tensor<{batch}x{tokens}x{dim}xbf16>"
    )?;
    Ok(())
}

fn push_batched_biased_bf16_linear(
    out: &mut String,
    prefix: &str,
    input: &str,
    (weight, bias): (&str, &str),
    (batch, tokens, in_dim, out_dim): (usize, usize, usize, usize),
) -> Result<()> {
    writeln!(
        out,
        "    %{prefix}_dot = stablehlo.dot_general {input}, {weight}, contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{batch}x{tokens}x{in_dim}xbf16>, tensor<{out_dim}x{in_dim}xbf16>) -> tensor<{batch}x{tokens}x{out_dim}xf32>
    %{prefix}_bf32 = stablehlo.convert {bias} : (tensor<{out_dim}xbf16>) -> tensor<{out_dim}xf32>
    %{prefix}_bb = stablehlo.broadcast_in_dim %{prefix}_bf32, dims = [2] : (tensor<{out_dim}xf32>) -> tensor<{batch}x{tokens}x{out_dim}xf32>
    %{prefix}_sum = stablehlo.add %{prefix}_dot, %{prefix}_bb : tensor<{batch}x{tokens}x{out_dim}xf32>
    %{prefix} = stablehlo.convert %{prefix}_sum : (tensor<{batch}x{tokens}x{out_dim}xf32>) -> tensor<{batch}x{tokens}x{out_dim}xbf16>"
    )?;
    Ok(())
}

fn push_vae_qk_rms_norm_4d(
    out: &mut String,
    prefix: &str,
    input: &str,
    (batch, tokens, heads, head_dim, eps): (usize, usize, usize, usize, f32),
) -> Result<()> {
    let inv_d = f32_hex(1.0f32 / head_dim as f32);
    let eps_hex = f32_hex(eps);
    writeln!(
        out,
        "    %{prefix}_f32 = stablehlo.convert {input} : (tensor<{batch}x{tokens}x{heads}x{head_dim}xbf16>) -> tensor<{batch}x{tokens}x{heads}x{head_dim}xf32>
    %{prefix}_sq = stablehlo.multiply %{prefix}_f32, %{prefix}_f32 : tensor<{batch}x{tokens}x{heads}x{head_dim}xf32>
    %{prefix}_sum = \"stablehlo.reduce\"(%{prefix}_sq, %f32_zero) ({{
      ^bb0(%a: tensor<f32>, %c: tensor<f32>):
        %s = stablehlo.add %a, %c : tensor<f32>
        stablehlo.return %s : tensor<f32>
    }}) {{dimensions = array<i64: 3>}} : (tensor<{batch}x{tokens}x{heads}x{head_dim}xf32>, tensor<f32>) -> tensor<{batch}x{tokens}x{heads}xf32>
    %{prefix}_inv_s = stablehlo.constant dense<{inv_d}> : tensor<f32>
    %{prefix}_inv = stablehlo.broadcast_in_dim %{prefix}_inv_s, dims = [] : (tensor<f32>) -> tensor<{batch}x{tokens}x{heads}xf32>
    %{prefix}_mean = stablehlo.multiply %{prefix}_sum, %{prefix}_inv : tensor<{batch}x{tokens}x{heads}xf32>
    %{prefix}_eps_s = stablehlo.constant dense<{eps_hex}> : tensor<f32>
    %{prefix}_eps = stablehlo.broadcast_in_dim %{prefix}_eps_s, dims = [] : (tensor<f32>) -> tensor<{batch}x{tokens}x{heads}xf32>
    %{prefix}_var = stablehlo.add %{prefix}_mean, %{prefix}_eps : tensor<{batch}x{tokens}x{heads}xf32>
    %{prefix}_rstd = stablehlo.rsqrt %{prefix}_var : tensor<{batch}x{tokens}x{heads}xf32>
    %{prefix}_rstd_b = stablehlo.broadcast_in_dim %{prefix}_rstd, dims = [0, 1, 2] : (tensor<{batch}x{tokens}x{heads}xf32>) -> tensor<{batch}x{tokens}x{heads}x{head_dim}xf32>
    %{prefix}_norm = stablehlo.multiply %{prefix}_f32, %{prefix}_rstd_b : tensor<{batch}x{tokens}x{heads}x{head_dim}xf32>
    %{prefix} = stablehlo.convert %{prefix}_norm : (tensor<{batch}x{tokens}x{heads}x{head_dim}xf32>) -> tensor<{batch}x{tokens}x{heads}x{head_dim}xbf16>"
    )?;
    Ok(())
}

fn push_rope_4d(
    out: &mut String,
    prefix: &str,
    input: &str,
    (batch, tokens, heads, head_dim): (usize, usize, usize, usize),
    (rotary_dim, pass): (usize, usize),
) -> Result<()> {
    let half = rotary_dim / 2;
    writeln!(
        out,
        "    %{prefix}_x1 = \"stablehlo.slice\"({input}) {{start_indices = array<i64: 0, 0, 0, 0>, limit_indices = array<i64: {batch}, {tokens}, {heads}, {half}>, strides = array<i64: 1, 1, 1, 1>}} : (tensor<{batch}x{tokens}x{heads}x{head_dim}xbf16>) -> tensor<{batch}x{tokens}x{heads}x{half}xbf16>
    %{prefix}_x2 = \"stablehlo.slice\"({input}) {{start_indices = array<i64: 0, 0, 0, {half}>, limit_indices = array<i64: {batch}, {tokens}, {heads}, {rotary_dim}>, strides = array<i64: 1, 1, 1, 1>}} : (tensor<{batch}x{tokens}x{heads}x{head_dim}xbf16>) -> tensor<{batch}x{tokens}x{heads}x{half}xbf16>
    %{prefix}_t1 = stablehlo.multiply %{prefix}_x1, %cos_b : tensor<{batch}x{tokens}x{heads}x{half}xbf16>
    %{prefix}_t2 = stablehlo.multiply %{prefix}_x2, %sin_b : tensor<{batch}x{tokens}x{heads}x{half}xbf16>
    %{prefix}_lo = stablehlo.subtract %{prefix}_t1, %{prefix}_t2 : tensor<{batch}x{tokens}x{heads}x{half}xbf16>
    %{prefix}_t3 = stablehlo.multiply %{prefix}_x2, %cos_b : tensor<{batch}x{tokens}x{heads}x{half}xbf16>
    %{prefix}_t4 = stablehlo.multiply %{prefix}_x1, %sin_b : tensor<{batch}x{tokens}x{heads}x{half}xbf16>
    %{prefix}_hi = stablehlo.add %{prefix}_t3, %{prefix}_t4 : tensor<{batch}x{tokens}x{heads}x{half}xbf16>"
    )?;
    if pass > 0 {
        writeln!(
            out,
            "    %{prefix}_xp = \"stablehlo.slice\"({input}) {{start_indices = array<i64: 0, 0, 0, {rotary_dim}>, limit_indices = array<i64: {batch}, {tokens}, {heads}, {head_dim}>, strides = array<i64: 1, 1, 1, 1>}} : (tensor<{batch}x{tokens}x{heads}x{head_dim}xbf16>) -> tensor<{batch}x{tokens}x{heads}x{pass}xbf16>
    %{prefix} = \"stablehlo.concatenate\"(%{prefix}_lo, %{prefix}_hi, %{prefix}_xp) {{dimension = 3 : i64}} : (tensor<{batch}x{tokens}x{heads}x{half}xbf16>, tensor<{batch}x{tokens}x{heads}x{half}xbf16>, tensor<{batch}x{tokens}x{heads}x{pass}xbf16>) -> tensor<{batch}x{tokens}x{heads}x{head_dim}xbf16>"
        )?;
    } else {
        writeln!(
            out,
            "    %{prefix} = \"stablehlo.concatenate\"(%{prefix}_lo, %{prefix}_hi) {{dimension = 3 : i64}} : (tensor<{batch}x{tokens}x{heads}x{half}xbf16>, tensor<{batch}x{tokens}x{heads}x{half}xbf16>) -> tensor<{batch}x{tokens}x{heads}x{head_dim}xbf16>"
        )?;
    }
    Ok(())
}

/// Emits `Y[R, D] = bf16(X[R, D] + Delta[R, D])` for in-HBM residual / deepstack injection.
pub fn emit_bf16_add_2d(rows: usize, dim: usize) -> Result<String> {
    ensure!(rows > 0 && dim > 0, "add_2d dims must be positive");
    Ok(format!(
        "\
module @ff_bf16_add_2d {{
  func.func public @main(%x: tensor<{rows}x{dim}xbf16>, %delta: tensor<{rows}x{dim}xbf16>) -> tensor<{rows}x{dim}xbf16> {{
    %out = stablehlo.add %x, %delta : tensor<{rows}x{dim}xbf16>
    func.return %out : tensor<{rows}x{dim}xbf16>
  }}
}}
"
    ))
}

/// Emits `Y[R, N] = bf16(f32_acc(X[R, K] @ W[N, K]^T) + f32(bias[N])) + add[R, N]`.
pub fn emit_bf16_biased_linear_add(rows: usize, in_dim: usize, out_dim: usize) -> Result<String> {
    ensure!(
        rows > 0 && in_dim > 0 && out_dim > 0,
        "biased_linear_add dims must be positive"
    );
    Ok(format!(
        "\
module @ff_bf16_biased_linear_add {{
  func.func public @main(
    %x: tensor<{rows}x{in_dim}xbf16>,
    %w: tensor<{out_dim}x{in_dim}xbf16>,
    %b: tensor<{out_dim}xbf16>,
    %add: tensor<{rows}x{out_dim}xbf16>
  ) -> tensor<{rows}x{out_dim}xbf16> {{
    %acc = stablehlo.dot_general %x, %w, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{rows}x{in_dim}xbf16>, tensor<{out_dim}x{in_dim}xbf16>) -> tensor<{rows}x{out_dim}xf32>
    %bf32 = stablehlo.convert %b : (tensor<{out_dim}xbf16>) -> tensor<{out_dim}xf32>
    %bb = stablehlo.broadcast_in_dim %bf32, dims = [1] : (tensor<{out_dim}xf32>) -> tensor<{rows}x{out_dim}xf32>
    %sum = stablehlo.add %acc, %bb : tensor<{rows}x{out_dim}xf32>
    %proj = stablehlo.convert %sum : (tensor<{rows}x{out_dim}xf32>) -> tensor<{rows}x{out_dim}xbf16>
    %out = stablehlo.add %proj, %add : tensor<{rows}x{out_dim}xbf16>
    func.return %out : tensor<{rows}x{out_dim}xbf16>
  }}
}}
"
    ))
}

/// Emits standalone BF16 `GELU_tanh` (`stablehlo.tanh` in F32, cast back to BF16).
pub fn emit_bf16_gelu_tanh(rows: usize, dim: usize) -> Result<String> {
    ensure!(rows > 0 && dim > 0, "gelu_tanh dims must be positive");
    let mut out = String::with_capacity(2048);
    writeln!(
        out,
        "module @ff_bf16_gelu_tanh {{
  func.func public @main(%x: tensor<{rows}x{dim}xbf16>) -> tensor<{rows}x{dim}xbf16> {{
    %xf32 = stablehlo.convert %x : (tensor<{rows}x{dim}xbf16>) -> tensor<{rows}x{dim}xf32>"
    )?;
    push_f32_gelu_tanh(&mut out, "g", "%xf32", (rows, dim))?;
    writeln!(
        out,
        "    %out = stablehlo.convert %g : (tensor<{rows}x{dim}xf32>) -> tensor<{rows}x{dim}xbf16>
    func.return %out : tensor<{rows}x{dim}xbf16>
  }}
}}"
    )?;
    Ok(out)
}

/// Emits standalone BF16 exact GELU using the A&S 7.1.26 F32 rational `erf` polynomial.
pub fn emit_bf16_gelu_exact(rows: usize, dim: usize) -> Result<String> {
    ensure!(rows > 0 && dim > 0, "gelu_exact dims must be positive");
    let mut out = String::with_capacity(3072);
    writeln!(
        out,
        "module @ff_bf16_gelu_exact {{
  func.func public @main(%x: tensor<{rows}x{dim}xbf16>) -> tensor<{rows}x{dim}xbf16> {{
    %xf32 = stablehlo.convert %x : (tensor<{rows}x{dim}xbf16>) -> tensor<{rows}x{dim}xf32>"
    )?;
    push_f32_gelu_exact(&mut out, "g", "%xf32", (rows, dim))?;
    writeln!(
        out,
        "    %out = stablehlo.convert %g : (tensor<{rows}x{dim}xf32>) -> tensor<{rows}x{dim}xbf16>
    func.return %out : tensor<{rows}x{dim}xbf16>
  }}
}}"
    )?;
    Ok(out)
}

/// Emits standalone NCHW F32 2D convolution (`HIGHEST` precision) plus per-channel bias.
pub fn emit_f32_conv2d(spec: &Conv2dHloSpec) -> Result<String> {
    let [oh, ow] = spec.out_hw()?;
    let mut out = String::with_capacity(2048);
    writeln!(
        out,
        "module @ff_f32_conv2d {{
  func.func public @main(
    %x: tensor<{b}x{ic}x{ih}x{iw}xf32>,
    %w: tensor<{oc}x{ic}x{kh}x{kw}xf32>,
    %bias: tensor<{oc}xf32>
  ) -> tensor<{b}x{oc}x{oh}x{ow}xf32> {{",
        b = spec.batch,
        ic = spec.in_ch,
        ih = spec.in_h,
        iw = spec.in_w,
        oc = spec.out_ch,
        kh = spec.kh,
        kw = spec.kw,
    )?;
    push_f32_conv2d(&mut out, "y", "%x", ("%w", "%bias"), spec)?;
    writeln!(
        out,
        "    func.return %y : tensor<{b}x{oc}x{oh}x{ow}xf32>
  }}
}}",
        b = spec.batch,
        oc = spec.out_ch,
    )?;
    Ok(out)
}

/// Emits `encoder.conv_in` (3x3 stride-1 F32 conv with 1-px spatial reflect pad).
pub fn emit_h3_vae_enc_conv_in(
    batch: usize,
    (in_ch, out_ch): (usize, usize),
    (h, w): (usize, usize),
) -> Result<String> {
    #[cfg(not(test))]
    {
        emit_h3_vae_enc_conv_in_inner(batch, (in_ch, out_ch), (h, w))
    }
    #[cfg(test)]
    {
        emit_h3_vae_enc_conv_in_with_pad(batch, (in_ch, out_ch), (h, w), false)
    }
}

#[cfg(test)]
pub(crate) fn emit_h3_vae_enc_conv_in_with_pad(
    batch: usize,
    (in_ch, out_ch): (usize, usize),
    (h, w): (usize, usize),
    zero_pad: bool,
) -> Result<String> {
    emit_h3_vae_enc_conv_in_inner(batch, (in_ch, out_ch), (h, w), zero_pad)
}

fn emit_h3_vae_enc_conv_in_inner(
    batch: usize,
    (in_ch, out_ch): (usize, usize),
    (h, w): (usize, usize),
    #[cfg(test)] zero_pad: bool,
) -> Result<String> {
    ensure!(
        batch > 0 && in_ch > 0 && out_ch > 0 && h >= 2 && w >= 2,
        "invalid VAE encoder conv_in geometry"
    );
    let mut out = String::with_capacity(2048);
    writeln!(
        out,
        "module @ff_h3_vae_enc_conv_in {{
  func.func public @main(
    %x: tensor<{batch}x{in_ch}x{h}x{w}xf32>,
    %w: tensor<{out_ch}x{in_ch}x3x3xf32>,
    %b: tensor<{out_ch}xf32>
  ) -> tensor<{batch}x{out_ch}x{h}x{w}xf32> {{"
    )?;
    #[cfg(test)]
    if zero_pad {
        let conv = Conv2dHloSpec {
            batch,
            in_ch,
            out_ch,
            in_h: h,
            in_w: w,
            kh: 3,
            kw: 3,
            stride: [1, 1],
            pad_h: [1, 1],
            pad_w: [1, 1],
            lhs_dilate: [1, 1],
            rhs_dilate: [1, 1],
        };
        push_f32_conv2d(&mut out, "out", "%x", ("%w", "%b"), &conv)?;
        writeln!(
            out,
            "    func.return %out : tensor<{batch}x{out_ch}x{h}x{w}xf32>
  }}
}}"
        )?;
        return Ok(out);
    }
    push_reflect_pad_2d(&mut out, "xp", "%x", (batch, in_ch, h, w), ([1, 1], [1, 1]))?;
    let conv = Conv2dHloSpec {
        batch,
        in_ch,
        out_ch,
        in_h: h + 2,
        in_w: w + 2,
        kh: 3,
        kw: 3,
        stride: [1, 1],
        pad_h: [0, 0],
        pad_w: [0, 0],
        lhs_dilate: [1, 1],
        rhs_dilate: [1, 1],
    };
    push_f32_conv2d(&mut out, "out", "%xp", ("%w", "%b"), &conv)?;
    writeln!(
        out,
        "    func.return %out : tensor<{batch}x{out_ch}x{h}x{w}xf32>
  }}
}}"
    )?;
    Ok(out)
}

/// Emits one single-frame F32 H3-Image VAE encoder ResNet block (GroupNorm+SiLU+Conv3x3 x2 + shortcut).
pub fn emit_h3_vae_enc_resnet(spec: &VaeEncResnetHloSpec) -> Result<String> {
    let (b, ic, oc, h, w) = (spec.batch, spec.in_ch, spec.out_ch, spec.h, spec.w);
    ensure!(
        b > 0
            && ic > 0
            && oc > 0
            && h >= 2
            && w >= 2
            && spec.groups > 0
            && ic.is_multiple_of(spec.groups)
            && oc.is_multiple_of(spec.groups)
            && spec.eps.is_finite()
            && spec.eps > 0.0,
        "invalid VAE encoder resnet spec: {spec:?}"
    );
    let has_shortcut = ic != oc;
    let mut out = String::with_capacity(8192);
    writeln!(
        out,
        "module @ff_h3_vae_enc_resnet {{
  func.func public @main(
    %x: tensor<{b}x{ic}x{h}x{w}xf32>,
    %gn1_w: tensor<{ic}xf32>,
    %gn1_b: tensor<{ic}xf32>,
    %c1_w: tensor<{oc}x{ic}x3x3xf32>,
    %c1_b: tensor<{oc}xf32>,
    %gn2_w: tensor<{oc}xf32>,
    %gn2_b: tensor<{oc}xf32>,
    %c2_w: tensor<{oc}x{oc}x3x3xf32>,
    %c2_b: tensor<{oc}xf32>{shortcut_args}
  ) -> tensor<{b}x{oc}x{h}x{w}xf32> {{
    %f32_zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>",
        shortcut_args = if has_shortcut {
            format!(",\n    %sc_w: tensor<{oc}x{ic}x1x1xf32>,\n    %sc_b: tensor<{oc}xf32>")
        } else {
            String::new()
        }
    )?;
    push_f32_group_norm(
        &mut out,
        "h1",
        "%x",
        ("%gn1_w", "%gn1_b"),
        (b, ic, h, w),
        (spec.groups, spec.eps, true),
    )?;
    #[cfg(test)]
    if spec.zero_pad {
        let c1 = Conv2dHloSpec {
            batch: b,
            in_ch: ic,
            out_ch: oc,
            in_h: h,
            in_w: w,
            kh: 3,
            kw: 3,
            stride: [1, 1],
            pad_h: [1, 1],
            pad_w: [1, 1],
            lhs_dilate: [1, 1],
            rhs_dilate: [1, 1],
        };
        push_f32_conv2d(&mut out, "c1", "%h1", ("%c1_w", "%c1_b"), &c1)?;
    } else {
        push_reflect_pad_2d(&mut out, "h1p", "%h1", (b, ic, h, w), ([1, 1], [1, 1]))?;
        let c1 = Conv2dHloSpec {
            batch: b,
            in_ch: ic,
            out_ch: oc,
            in_h: h + 2,
            in_w: w + 2,
            kh: 3,
            kw: 3,
            stride: [1, 1],
            pad_h: [0, 0],
            pad_w: [0, 0],
            lhs_dilate: [1, 1],
            rhs_dilate: [1, 1],
        };
        push_f32_conv2d(&mut out, "c1", "%h1p", ("%c1_w", "%c1_b"), &c1)?;
    }
    #[cfg(not(test))]
    {
        push_reflect_pad_2d(&mut out, "h1p", "%h1", (b, ic, h, w), ([1, 1], [1, 1]))?;
        let c1 = Conv2dHloSpec {
            batch: b,
            in_ch: ic,
            out_ch: oc,
            in_h: h + 2,
            in_w: w + 2,
            kh: 3,
            kw: 3,
            stride: [1, 1],
            pad_h: [0, 0],
            pad_w: [0, 0],
            lhs_dilate: [1, 1],
            rhs_dilate: [1, 1],
        };
        push_f32_conv2d(&mut out, "c1", "%h1p", ("%c1_w", "%c1_b"), &c1)?;
    }
    push_f32_group_norm(
        &mut out,
        "h2",
        "%c1",
        ("%gn2_w", "%gn2_b"),
        (b, oc, h, w),
        (spec.groups, spec.eps, true),
    )?;
    #[cfg(test)]
    if spec.zero_pad {
        let c2 = Conv2dHloSpec {
            batch: b,
            in_ch: oc,
            out_ch: oc,
            in_h: h,
            in_w: w,
            kh: 3,
            kw: 3,
            stride: [1, 1],
            pad_h: [1, 1],
            pad_w: [1, 1],
            lhs_dilate: [1, 1],
            rhs_dilate: [1, 1],
        };
        push_f32_conv2d(&mut out, "c2", "%h2", ("%c2_w", "%c2_b"), &c2)?;
    } else {
        push_reflect_pad_2d(&mut out, "h2p", "%h2", (b, oc, h, w), ([1, 1], [1, 1]))?;
        let c2 = Conv2dHloSpec {
            batch: b,
            in_ch: oc,
            out_ch: oc,
            in_h: h + 2,
            in_w: w + 2,
            kh: 3,
            kw: 3,
            stride: [1, 1],
            pad_h: [0, 0],
            pad_w: [0, 0],
            lhs_dilate: [1, 1],
            rhs_dilate: [1, 1],
        };
        push_f32_conv2d(&mut out, "c2", "%h2p", ("%c2_w", "%c2_b"), &c2)?;
    }
    #[cfg(not(test))]
    {
        push_reflect_pad_2d(&mut out, "h2p", "%h2", (b, oc, h, w), ([1, 1], [1, 1]))?;
        let c2 = Conv2dHloSpec {
            batch: b,
            in_ch: oc,
            out_ch: oc,
            in_h: h + 2,
            in_w: w + 2,
            kh: 3,
            kw: 3,
            stride: [1, 1],
            pad_h: [0, 0],
            pad_w: [0, 0],
            lhs_dilate: [1, 1],
            rhs_dilate: [1, 1],
        };
        push_f32_conv2d(&mut out, "c2", "%h2p", ("%c2_w", "%c2_b"), &c2)?;
    }
    if has_shortcut {
        let sc = Conv2dHloSpec {
            batch: b,
            in_ch: ic,
            out_ch: oc,
            in_h: h,
            in_w: w,
            kh: 1,
            kw: 1,
            stride: [1, 1],
            pad_h: [0, 0],
            pad_w: [0, 0],
            lhs_dilate: [1, 1],
            rhs_dilate: [1, 1],
        };
        push_f32_conv2d(&mut out, "res", "%x", ("%sc_w", "%sc_b"), &sc)?;
        writeln!(
            out,
            "    %out = stablehlo.add %res, %c2 : tensor<{b}x{oc}x{h}x{w}xf32>"
        )?;
    } else {
        writeln!(
            out,
            "    %out = stablehlo.add %x, %c2 : tensor<{b}x{oc}x{h}x{w}xf32>"
        )?;
    }
    writeln!(
        out,
        "    func.return %out : tensor<{b}x{oc}x{h}x{w}xf32>
  }}
}}"
    )?;
    Ok(out)
}

/// Emits one H3-Image VAE encoder spatial 2x downsampler (asymmetric bottom/right reflect pad of 1 + 3x3 stride-2 F32 conv).
pub fn emit_h3_vae_enc_downsample(
    batch: usize,
    ch: usize,
    (h, w): (usize, usize),
) -> Result<String> {
    #[cfg(not(test))]
    {
        emit_h3_vae_enc_downsample_inner(batch, ch, (h, w))
    }
    #[cfg(test)]
    {
        emit_h3_vae_enc_downsample_with_pad(batch, ch, (h, w), false)
    }
}

#[cfg(test)]
pub(crate) fn emit_h3_vae_enc_downsample_with_pad(
    batch: usize,
    ch: usize,
    (h, w): (usize, usize),
    zero_pad: bool,
) -> Result<String> {
    emit_h3_vae_enc_downsample_inner(batch, ch, (h, w), zero_pad)
}

fn emit_h3_vae_enc_downsample_inner(
    batch: usize,
    ch: usize,
    (h, w): (usize, usize),
    #[cfg(test)] zero_pad: bool,
) -> Result<String> {
    ensure!(
        batch > 0 && ch > 0 && h >= 2 && w >= 2 && h.is_multiple_of(2) && w.is_multiple_of(2),
        "invalid VAE encoder downsample geometry: b={batch} ch={ch} hw=({h},{w})"
    );
    let (oh, ow) = (h / 2, w / 2);
    let mut out = String::with_capacity(2048);
    writeln!(
        out,
        "module @ff_h3_vae_enc_downsample {{
  func.func public @main(
    %x: tensor<{batch}x{ch}x{h}x{w}xf32>,
    %w: tensor<{ch}x{ch}x3x3xf32>,
    %b: tensor<{ch}xf32>
  ) -> tensor<{batch}x{ch}x{oh}x{ow}xf32> {{"
    )?;
    #[cfg(test)]
    if zero_pad {
        let conv = Conv2dHloSpec {
            batch,
            in_ch: ch,
            out_ch: ch,
            in_h: h,
            in_w: w,
            kh: 3,
            kw: 3,
            stride: [2, 2],
            pad_h: [0, 1],
            pad_w: [0, 1],
            lhs_dilate: [1, 1],
            rhs_dilate: [1, 1],
        };
        push_f32_conv2d(&mut out, "out", "%x", ("%w", "%b"), &conv)?;
        writeln!(
            out,
            "    func.return %out : tensor<{batch}x{ch}x{oh}x{ow}xf32>
  }}
}}"
        )?;
        return Ok(out);
    }
    push_reflect_pad_2d(&mut out, "xp", "%x", (batch, ch, h, w), ([0, 1], [0, 1]))?;
    let conv = Conv2dHloSpec {
        batch,
        in_ch: ch,
        out_ch: ch,
        in_h: h + 1,
        in_w: w + 1,
        kh: 3,
        kw: 3,
        stride: [2, 2],
        pad_h: [0, 0],
        pad_w: [0, 0],
        lhs_dilate: [1, 1],
        rhs_dilate: [1, 1],
    };
    push_f32_conv2d(&mut out, "out", "%xp", ("%w", "%b"), &conv)?;
    writeln!(
        out,
        "    func.return %out : tensor<{batch}x{ch}x{oh}x{ow}xf32>
  }}
}}"
    )?;
    Ok(out)
}

/// Emits H3-Image VAE encoder output head (`norm_out` GroupNorm+SiLU -> 3x3 `conv_out` -> 1x1 `quant_conv`).
pub fn emit_h3_vae_enc_out_head(
    batch: usize,
    (in_ch, out_ch): (usize, usize),
    (h, w): (usize, usize),
    (groups, eps): (usize, f32),
) -> Result<String> {
    #[cfg(not(test))]
    {
        emit_h3_vae_enc_out_head_inner(batch, (in_ch, out_ch), (h, w), (groups, eps))
    }
    #[cfg(test)]
    {
        emit_h3_vae_enc_out_head_with_pad(batch, (in_ch, out_ch), (h, w), (groups, eps, false))
    }
}

#[cfg(test)]
pub(crate) fn emit_h3_vae_enc_out_head_with_pad(
    batch: usize,
    (in_ch, out_ch): (usize, usize),
    (h, w): (usize, usize),
    (groups, eps, zero_pad): (usize, f32, bool),
) -> Result<String> {
    emit_h3_vae_enc_out_head_inner(batch, (in_ch, out_ch), (h, w), (groups, eps), zero_pad)
}

fn emit_h3_vae_enc_out_head_inner(
    batch: usize,
    (in_ch, out_ch): (usize, usize),
    (h, w): (usize, usize),
    (groups, eps): (usize, f32),
    #[cfg(test)] zero_pad: bool,
) -> Result<String> {
    ensure!(
        batch > 0
            && in_ch > 0
            && out_ch > 0
            && h >= 2
            && w >= 2
            && groups > 0
            && in_ch.is_multiple_of(groups)
            && eps.is_finite()
            && eps > 0.0,
        "invalid VAE encoder out_head geometry"
    );
    let mut out = String::with_capacity(4096);
    writeln!(
        out,
        "module @ff_h3_vae_enc_out_head {{
  func.func public @main(
    %x: tensor<{batch}x{in_ch}x{h}x{w}xf32>,
    %gn_w: tensor<{in_ch}xf32>,
    %gn_b: tensor<{in_ch}xf32>,
    %cout_w: tensor<{out_ch}x{in_ch}x3x3xf32>,
    %cout_b: tensor<{out_ch}xf32>,
    %qc_w: tensor<{out_ch}x{out_ch}x1x1xf32>,
    %qc_b: tensor<{out_ch}xf32>
  ) -> tensor<{batch}x{out_ch}x{h}x{w}xf32> {{
    %f32_zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>"
    )?;
    push_f32_group_norm(
        &mut out,
        "hn",
        "%x",
        ("%gn_w", "%gn_b"),
        (batch, in_ch, h, w),
        (groups, eps, true),
    )?;
    #[cfg(test)]
    if zero_pad {
        let co = Conv2dHloSpec {
            batch,
            in_ch,
            out_ch,
            in_h: h,
            in_w: w,
            kh: 3,
            kw: 3,
            stride: [1, 1],
            pad_h: [1, 1],
            pad_w: [1, 1],
            lhs_dilate: [1, 1],
            rhs_dilate: [1, 1],
        };
        push_f32_conv2d(&mut out, "co", "%hn", ("%cout_w", "%cout_b"), &co)?;
    } else {
        push_reflect_pad_2d(
            &mut out,
            "hnp",
            "%hn",
            (batch, in_ch, h, w),
            ([1, 1], [1, 1]),
        )?;
        let co = Conv2dHloSpec {
            batch,
            in_ch,
            out_ch,
            in_h: h + 2,
            in_w: w + 2,
            kh: 3,
            kw: 3,
            stride: [1, 1],
            pad_h: [0, 0],
            pad_w: [0, 0],
            lhs_dilate: [1, 1],
            rhs_dilate: [1, 1],
        };
        push_f32_conv2d(&mut out, "co", "%hnp", ("%cout_w", "%cout_b"), &co)?;
    }
    #[cfg(not(test))]
    {
        push_reflect_pad_2d(
            &mut out,
            "hnp",
            "%hn",
            (batch, in_ch, h, w),
            ([1, 1], [1, 1]),
        )?;
        let co = Conv2dHloSpec {
            batch,
            in_ch,
            out_ch,
            in_h: h + 2,
            in_w: w + 2,
            kh: 3,
            kw: 3,
            stride: [1, 1],
            pad_h: [0, 0],
            pad_w: [0, 0],
            lhs_dilate: [1, 1],
            rhs_dilate: [1, 1],
        };
        push_f32_conv2d(&mut out, "co", "%hnp", ("%cout_w", "%cout_b"), &co)?;
    }
    let qc = Conv2dHloSpec {
        batch,
        in_ch: out_ch,
        out_ch,
        in_h: h,
        in_w: w,
        kh: 1,
        kw: 1,
        stride: [1, 1],
        pad_h: [0, 0],
        pad_w: [0, 0],
        lhs_dilate: [1, 1],
        rhs_dilate: [1, 1],
    };
    push_f32_conv2d(&mut out, "out", "%co", ("%qc_w", "%qc_b"), &qc)?;
    writeln!(
        out,
        "    func.return %out : tensor<{batch}x{out_ch}x{h}x{w}xf32>
  }}
}}"
    )?;
    Ok(out)
}

/// Emits one Qwen3-VL vision transformer block:
/// LayerNorm1 -> biased QKV -> F32 2D RoPE -> head-chunked/Q-tiled bidirectional SDPA -> biased proj + residual
/// -> LayerNorm2 -> biased fc1 -> GELU_tanh -> biased fc2 + residual.
pub fn emit_qwen3_vl_vision_block(spec: &Qwen3VlVisionBlockHloSpec) -> Result<String> {
    let (r, d, h, hd, inter, hc) = (
        spec.rows,
        spec.hidden,
        spec.heads,
        spec.head_dim,
        spec.intermediate,
        spec.head_chunk,
    );
    ensure!(
        r > 0 && d > 0 && h > 0 && hd > 0 && inter > 0 && d == h * hd && hd.is_multiple_of(2),
        "invalid vision block dims: {spec:?}"
    );
    ensure!(
        hc > 0 && h.is_multiple_of(hc),
        "vision head_chunk {hc} must divide heads {h}"
    );
    ensure!(
        spec.q_tile == 0 || spec.q_tile < r,
        "vision q_tile {} must be 0 or < rows {r}",
        spec.q_tile
    );
    ensure!(
        spec.ln_eps.is_finite() && spec.ln_eps > 0.0,
        "vision ln_eps must be finite positive"
    );
    let qkv_dim = 3 * d;
    let half_hd = hd / 2;
    let chunks = h / hc;
    let chunk_ty = format!("tensor<{chunks}x{hc}x{r}x{hd}xbf16>");
    let scale_hex = f32_hex(1.0f32 / (hd as f32).sqrt());

    let mut out = String::with_capacity(16_384);
    writeln!(
        out,
        "module @ff_qwen3_vl_vision_block {{
  func.func public @main(
    %x: tensor<{r}x{d}xbf16>,
    %rotary: tensor<{r}x{hd}xf32>,
    %norm1_w: tensor<{d}xbf16>,
    %norm1_b: tensor<{d}xbf16>,
    %wqkv: tensor<{qkv_dim}x{d}xbf16>,
    %bqkv: tensor<{qkv_dim}xbf16>,
    %wproj: tensor<{d}x{d}xbf16>,
    %bproj: tensor<{d}xbf16>,
    %norm2_w: tensor<{d}xbf16>,
    %norm2_b: tensor<{d}xbf16>,
    %wfc1: tensor<{inter}x{d}xbf16>,
    %bfc1: tensor<{inter}xbf16>,
    %wfc2: tensor<{d}x{inter}xbf16>,
    %bfc2: tensor<{d}xbf16>
  ) -> tensor<{r}x{d}xbf16> {{
    %f32_zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %bf16_zero_s = stablehlo.convert %f32_zero : (tensor<f32>) -> tensor<bf16>"
    )?;
    push_bf16_layer_norm_2d(
        &mut out,
        "h1",
        "%x",
        ("%norm1_w", "%norm1_b"),
        (r, d, spec.ln_eps),
    )?;
    push_bf16_biased_linear_2d(&mut out, "qkv", "%h1", ("%wqkv", "%bqkv"), (r, d, qkv_dim))?;
    writeln!(
        out,
        "    %q_2d = \"stablehlo.slice\"(%qkv) {{start_indices = array<i64: 0, 0>, limit_indices = array<i64: {r}, {d}>, strides = array<i64: 1, 1>}} : (tensor<{r}x{qkv_dim}xbf16>) -> tensor<{r}x{d}xbf16>
    %k_2d = \"stablehlo.slice\"(%qkv) {{start_indices = array<i64: 0, {d}>, limit_indices = array<i64: {r}, {d2}>, strides = array<i64: 1, 1>}} : (tensor<{r}x{qkv_dim}xbf16>) -> tensor<{r}x{d}xbf16>
    %v_2d = \"stablehlo.slice\"(%qkv) {{start_indices = array<i64: 0, {d2}>, limit_indices = array<i64: {r}, {qkv_dim}>, strides = array<i64: 1, 1>}} : (tensor<{r}x{qkv_dim}xbf16>) -> tensor<{r}x{d}xbf16>
    %q_3d = stablehlo.reshape %q_2d : (tensor<{r}x{d}xbf16>) -> tensor<{r}x{h}x{hd}xbf16>
    %k_3d = stablehlo.reshape %k_2d : (tensor<{r}x{d}xbf16>) -> tensor<{r}x{h}x{hd}xbf16>
    %v_3d = stablehlo.reshape %v_2d : (tensor<{r}x{d}xbf16>) -> tensor<{r}x{h}x{hd}xbf16>
    %cos_2d = \"stablehlo.slice\"(%rotary) {{start_indices = array<i64: 0, 0>, limit_indices = array<i64: {r}, {half_hd}>, strides = array<i64: 1, 1>}} : (tensor<{r}x{hd}xf32>) -> tensor<{r}x{half_hd}xf32>
    %sin_2d = \"stablehlo.slice\"(%rotary) {{start_indices = array<i64: 0, {half_hd}>, limit_indices = array<i64: {r}, {hd}>, strides = array<i64: 1, 1>}} : (tensor<{r}x{hd}xf32>) -> tensor<{r}x{half_hd}xf32>
    %cos_b = stablehlo.broadcast_in_dim %cos_2d, dims = [0, 2] : (tensor<{r}x{half_hd}xf32>) -> tensor<{r}x{h}x{half_hd}xf32>
    %sin_b = stablehlo.broadcast_in_dim %sin_2d, dims = [0, 2] : (tensor<{r}x{half_hd}xf32>) -> tensor<{r}x{h}x{half_hd}xf32>",
        d2 = 2 * d,
    )?;
    push_full_rope_3d_f32(&mut out, "q_rot", "%q_3d", ("%cos_b", "%sin_b"), (r, h, hd))?;
    push_full_rope_3d_f32(&mut out, "k_rot", "%k_3d", ("%cos_b", "%sin_b"), (r, h, hd))?;
    let attn_res = push_bidirectional_chunked_attention(
        &mut out,
        (r, h, hd, hc),
        spec.q_tile,
        #[cfg(test)]
        false,
        &scale_hex,
    )?;
    writeln!(
        out,
        "    %attn_t = stablehlo.transpose {attn_res}, dims = [2, 0, 1, 3] : ({chunk_ty}) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>
    %attn_flat = stablehlo.reshape %attn_t : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> tensor<{r}x{d}xbf16>"
    )?;
    push_bf16_biased_linear_2d(
        &mut out,
        "aout",
        "%attn_flat",
        ("%wproj", "%bproj"),
        (r, d, d),
    )?;
    writeln!(
        out,
        "    %x_mid = stablehlo.add %x, %aout : tensor<{r}x{d}xbf16>"
    )?;
    push_bf16_layer_norm_2d(
        &mut out,
        "h2",
        "%x_mid",
        ("%norm2_w", "%norm2_b"),
        (r, d, spec.ln_eps),
    )?;
    push_bf16_biased_linear_2d(&mut out, "fc1", "%h2", ("%wfc1", "%bfc1"), (r, d, inter))?;
    writeln!(
        out,
        "    %fc1_f32 = stablehlo.convert %fc1 : (tensor<{r}x{inter}xbf16>) -> tensor<{r}x{inter}xf32>"
    )?;
    push_f32_gelu_tanh(&mut out, "act_f32", "%fc1_f32", (r, inter))?;
    writeln!(
        out,
        "    %act = stablehlo.convert %act_f32 : (tensor<{r}x{inter}xf32>) -> tensor<{r}x{inter}xbf16>"
    )?;
    push_bf16_biased_linear_2d(&mut out, "fc2", "%act", ("%wfc2", "%bfc2"), (r, inter, d))?;
    writeln!(
        out,
        "    %out = stablehlo.add %x_mid, %fc2 : tensor<{r}x{d}xbf16>
    func.return %out : tensor<{r}x{d}xbf16>
  }}
}}"
    )?;
    Ok(out)
}

/// Emits one Qwen3-VL vision spatial merger (`postshuffle_norm=false` for main merger, `true` for deepstack mergers)
/// with exact GELU via the A&S 7.1.26 F32 rational `erf` polynomial.
pub fn emit_qwen3_vl_vision_merger(spec: &Qwen3VlVisionMergerHloSpec) -> Result<String> {
    let m2 = spec
        .merge
        .checked_mul(spec.merge)
        .filter(|&v| v > 0)
        .ok_or_else(|| anyhow::anyhow!("vision merger merge overflow"))?;
    ensure!(
        spec.patch_rows > 0
            && spec.patch_rows.is_multiple_of(m2)
            && spec.hidden > 0
            && spec.out_hidden > 0
            && spec.ln_eps.is_finite()
            && spec.ln_eps > 0.0,
        "invalid vision merger spec: {spec:?}"
    );
    let r = spec.patch_rows;
    let d = spec.hidden;
    let tokens = r / m2;
    let merged_dim = d * m2;
    let norm_dim = if spec.postshuffle_norm { merged_dim } else { d };
    let out_d = spec.out_hidden;

    let mut out = String::with_capacity(8192);
    writeln!(
        out,
        "module @ff_qwen3_vl_vision_merger {{
  func.func public @main(
    %x: tensor<{r}x{d}xbf16>,
    %norm_w: tensor<{norm_dim}xbf16>,
    %norm_b: tensor<{norm_dim}xbf16>,
    %wfc1: tensor<{merged_dim}x{merged_dim}xbf16>,
    %bfc1: tensor<{merged_dim}xbf16>,
    %wfc2: tensor<{out_d}x{merged_dim}xbf16>,
    %bfc2: tensor<{out_d}xbf16>
  ) -> tensor<{tokens}x{out_d}xbf16> {{
    %f32_zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>"
    )?;
    if spec.postshuffle_norm {
        writeln!(
            out,
            "    %x_grp = stablehlo.reshape %x : (tensor<{r}x{d}xbf16>) -> tensor<{tokens}x{merged_dim}xbf16>"
        )?;
        push_bf16_layer_norm_2d(
            &mut out,
            "normed",
            "%x_grp",
            ("%norm_w", "%norm_b"),
            (tokens, merged_dim, spec.ln_eps),
        )?;
    } else {
        push_bf16_layer_norm_2d(
            &mut out,
            "norm_pre",
            "%x",
            ("%norm_w", "%norm_b"),
            (r, d, spec.ln_eps),
        )?;
        writeln!(
            out,
            "    %normed = stablehlo.reshape %norm_pre : (tensor<{r}x{d}xbf16>) -> tensor<{tokens}x{merged_dim}xbf16>"
        )?;
    }
    push_bf16_biased_linear_2d(
        &mut out,
        "fc1",
        "%normed",
        ("%wfc1", "%bfc1"),
        (tokens, merged_dim, merged_dim),
    )?;
    writeln!(
        out,
        "    %fc1_f32 = stablehlo.convert %fc1 : (tensor<{tokens}x{merged_dim}xbf16>) -> tensor<{tokens}x{merged_dim}xf32>"
    )?;
    push_f32_gelu_exact(&mut out, "act_f32", "%fc1_f32", (tokens, merged_dim))?;
    writeln!(
        out,
        "    %act = stablehlo.convert %act_f32 : (tensor<{tokens}x{merged_dim}xf32>) -> tensor<{tokens}x{merged_dim}xbf16>"
    )?;
    push_bf16_biased_linear_2d(
        &mut out,
        "out",
        "%act",
        ("%wfc2", "%bfc2"),
        (tokens, merged_dim, out_d),
    )?;
    writeln!(
        out,
        "    func.return %out : tensor<{tokens}x{out_d}xbf16>
  }}
}}"
    )?;
    Ok(out)
}

fn push_f32_conv2d(
    out: &mut String,
    prefix: &str,
    input: &str,
    (weight, bias): (&str, &str),
    spec: &Conv2dHloSpec,
) -> Result<()> {
    let [oh, ow] = spec.out_hw()?;
    let (b, ic, oc, ih, iw, kh, kw) = (
        spec.batch,
        spec.in_ch,
        spec.out_ch,
        spec.in_h,
        spec.in_w,
        spec.kh,
        spec.kw,
    );
    writeln!(
        out,
        "    %{prefix}_raw = stablehlo.convolution({input}, {weight}) dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], window = {{stride = [{sh}, {sw}], pad = [[{pt}, {pb}], [{pl}, {pr}]], lhs_dilate = [{ldh}, {ldw}], rhs_dilate = [{rdh}, {rdw}]}} {{batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}} : (tensor<{b}x{ic}x{ih}x{iw}xf32>, tensor<{oc}x{ic}x{kh}x{kw}xf32>) -> tensor<{b}x{oc}x{oh}x{ow}xf32>
    %{prefix}_bb = stablehlo.broadcast_in_dim {bias}, dims = [1] : (tensor<{oc}xf32>) -> tensor<{b}x{oc}x{oh}x{ow}xf32>
    %{prefix} = stablehlo.add %{prefix}_raw, %{prefix}_bb : tensor<{b}x{oc}x{oh}x{ow}xf32>",
        sh = spec.stride[0],
        sw = spec.stride[1],
        pt = spec.pad_h[0],
        pb = spec.pad_h[1],
        pl = spec.pad_w[0],
        pr = spec.pad_w[1],
        ldh = spec.lhs_dilate[0],
        ldw = spec.lhs_dilate[1],
        rdh = spec.rhs_dilate[0],
        rdw = spec.rhs_dilate[1],
    )?;
    Ok(())
}

fn push_reflect_pad_2d(
    out: &mut String,
    prefix: &str,
    input: &str,
    (b, c, h, w): (usize, usize, usize, usize),
    (pad_h, pad_w): ([usize; 2], [usize; 2]),
) -> Result<()> {
    ensure!(
        h >= 2 && w >= 2 && pad_h[0] <= 1 && pad_h[1] <= 1 && pad_w[0] <= 1 && pad_w[1] <= 1,
        "reflect_pad_2d requires h,w >= 2 and pad <= 1"
    );
    let hp = h + pad_h[0] + pad_h[1];
    let wp = w + pad_w[0] + pad_w[1];
    let h_out = if pad_h[0] == 0 && pad_h[1] == 0 {
        input.to_string()
    } else {
        let mut parts = Vec::new();
        let mut types = Vec::new();
        if pad_h[0] == 1 {
            writeln!(
                out,
                "    %{prefix}_top = \"stablehlo.slice\"({input}) {{start_indices = array<i64: 0, 0, 1, 0>, limit_indices = array<i64: {b}, {c}, 2, {w}>, strides = array<i64: 1, 1, 1, 1>}} : (tensor<{b}x{c}x{h}x{w}xf32>) -> tensor<{b}x{c}x1x{w}xf32>"
            )?;
            parts.push(format!("%{prefix}_top"));
            types.push(format!("tensor<{b}x{c}x1x{w}xf32>"));
        }
        parts.push(input.to_string());
        types.push(format!("tensor<{b}x{c}x{h}x{w}xf32>"));
        if pad_h[1] == 1 {
            let s = h - 2;
            let e = h - 1;
            writeln!(
                out,
                "    %{prefix}_bot = \"stablehlo.slice\"({input}) {{start_indices = array<i64: 0, 0, {s}, 0>, limit_indices = array<i64: {b}, {c}, {e}, {w}>, strides = array<i64: 1, 1, 1, 1>}} : (tensor<{b}x{c}x{h}x{w}xf32>) -> tensor<{b}x{c}x1x{w}xf32>"
            )?;
            parts.push(format!("%{prefix}_bot"));
            types.push(format!("tensor<{b}x{c}x1x{w}xf32>"));
        }
        let h_name = if pad_w[0] == 0 && pad_w[1] == 0 {
            format!("%{prefix}")
        } else {
            format!("%{prefix}_h")
        };
        writeln!(
            out,
            "    {h_name} = \"stablehlo.concatenate\"({}) {{dimension = 2 : i64}} : ({}) -> tensor<{b}x{c}x{hp}x{w}xf32>",
            parts.join(", "),
            types.join(", ")
        )?;
        h_name
    };
    if pad_w[0] > 0 || pad_w[1] > 0 {
        let mut parts = Vec::new();
        let mut types = Vec::new();
        if pad_w[0] == 1 {
            writeln!(
                out,
                "    %{prefix}_left = \"stablehlo.slice\"({h_out}) {{start_indices = array<i64: 0, 0, 0, 1>, limit_indices = array<i64: {b}, {c}, {hp}, 2>, strides = array<i64: 1, 1, 1, 1>}} : (tensor<{b}x{c}x{hp}x{w}xf32>) -> tensor<{b}x{c}x{hp}x1xf32>"
            )?;
            parts.push(format!("%{prefix}_left"));
            types.push(format!("tensor<{b}x{c}x{hp}x1xf32>"));
        }
        parts.push(h_out);
        types.push(format!("tensor<{b}x{c}x{hp}x{w}xf32>"));
        if pad_w[1] == 1 {
            let s = w - 2;
            let e = w - 1;
            writeln!(
                out,
                "    %{prefix}_right = \"stablehlo.slice\"({input_w}) {{start_indices = array<i64: 0, 0, 0, {s}>, limit_indices = array<i64: {b}, {c}, {hp}, {e}>, strides = array<i64: 1, 1, 1, 1>}} : (tensor<{b}x{c}x{hp}x{w}xf32>) -> tensor<{b}x{c}x{hp}x1xf32>",
                input_w = parts.last().expect("h_out present")
            )?;
            parts.push(format!("%{prefix}_right"));
            types.push(format!("tensor<{b}x{c}x{hp}x1xf32>"));
        }
        writeln!(
            out,
            "    %{prefix} = \"stablehlo.concatenate\"({}) {{dimension = 3 : i64}} : ({}) -> tensor<{b}x{c}x{hp}x{wp}xf32>",
            parts.join(", "),
            types.join(", ")
        )?;
    }
    Ok(())
}

fn push_f32_group_norm(
    out: &mut String,
    prefix: &str,
    input: &str,
    (weight, bias): (&str, &str),
    (b, c, h, w): (usize, usize, usize, usize),
    (groups, eps, silu): (usize, f32, bool),
) -> Result<()> {
    let cg = c / groups;
    let inv_n = f32_hex(1.0f32 / (cg * h * w) as f32);
    let eps_hex = f32_hex(eps);
    let final_var = if silu {
        format!("%{prefix}_aff")
    } else {
        format!("%{prefix}")
    };
    writeln!(
        out,
        "    %{prefix}_5d = stablehlo.reshape {input} : (tensor<{b}x{c}x{h}x{w}xf32>) -> tensor<{b}x{groups}x{cg}x{h}x{w}xf32>
    %{prefix}_sum = \"stablehlo.reduce\"(%{prefix}_5d, %f32_zero) ({{
      ^bb0(%a: tensor<f32>, %acc: tensor<f32>):
        %s = stablehlo.add %a, %acc : tensor<f32>
        stablehlo.return %s : tensor<f32>
    }}) {{dimensions = array<i64: 2, 3, 4>}} : (tensor<{b}x{groups}x{cg}x{h}x{w}xf32>, tensor<f32>) -> tensor<{b}x{groups}xf32>
    %{prefix}_inv_s = stablehlo.constant dense<{inv_n}> : tensor<f32>
    %{prefix}_inv = stablehlo.broadcast_in_dim %{prefix}_inv_s, dims = [] : (tensor<f32>) -> tensor<{b}x{groups}xf32>
    %{prefix}_mean = stablehlo.multiply %{prefix}_sum, %{prefix}_inv : tensor<{b}x{groups}xf32>
    %{prefix}_mean_b = stablehlo.broadcast_in_dim %{prefix}_mean, dims = [0, 1] : (tensor<{b}x{groups}xf32>) -> tensor<{b}x{groups}x{cg}x{h}x{w}xf32>
    %{prefix}_diff = stablehlo.subtract %{prefix}_5d, %{prefix}_mean_b : tensor<{b}x{groups}x{cg}x{h}x{w}xf32>
    %{prefix}_sq = stablehlo.multiply %{prefix}_diff, %{prefix}_diff : tensor<{b}x{groups}x{cg}x{h}x{w}xf32>
    %{prefix}_vsum = \"stablehlo.reduce\"(%{prefix}_sq, %f32_zero) ({{
      ^bb0(%a: tensor<f32>, %acc: tensor<f32>):
        %s = stablehlo.add %a, %acc : tensor<f32>
        stablehlo.return %s : tensor<f32>
    }}) {{dimensions = array<i64: 2, 3, 4>}} : (tensor<{b}x{groups}x{cg}x{h}x{w}xf32>, tensor<f32>) -> tensor<{b}x{groups}xf32>
    %{prefix}_var = stablehlo.multiply %{prefix}_vsum, %{prefix}_inv : tensor<{b}x{groups}xf32>
    %{prefix}_eps_s = stablehlo.constant dense<{eps_hex}> : tensor<f32>
    %{prefix}_eps = stablehlo.broadcast_in_dim %{prefix}_eps_s, dims = [] : (tensor<f32>) -> tensor<{b}x{groups}xf32>
    %{prefix}_veps = stablehlo.add %{prefix}_var, %{prefix}_eps : tensor<{b}x{groups}xf32>
    %{prefix}_rstd = stablehlo.rsqrt %{prefix}_veps : tensor<{b}x{groups}xf32>
    %{prefix}_rstd_b = stablehlo.broadcast_in_dim %{prefix}_rstd, dims = [0, 1] : (tensor<{b}x{groups}xf32>) -> tensor<{b}x{groups}x{cg}x{h}x{w}xf32>
    %{prefix}_norm5 = stablehlo.multiply %{prefix}_diff, %{prefix}_rstd_b : tensor<{b}x{groups}x{cg}x{h}x{w}xf32>
    %{prefix}_norm4 = stablehlo.reshape %{prefix}_norm5 : (tensor<{b}x{groups}x{cg}x{h}x{w}xf32>) -> tensor<{b}x{c}x{h}x{w}xf32>
    %{prefix}_wb = stablehlo.broadcast_in_dim {weight}, dims = [1] : (tensor<{c}xf32>) -> tensor<{b}x{c}x{h}x{w}xf32>
    %{prefix}_bb = stablehlo.broadcast_in_dim {bias}, dims = [1] : (tensor<{c}xf32>) -> tensor<{b}x{c}x{h}x{w}xf32>
    %{prefix}_scaled = stablehlo.multiply %{prefix}_norm4, %{prefix}_wb : tensor<{b}x{c}x{h}x{w}xf32>
    {final_var} = stablehlo.add %{prefix}_scaled, %{prefix}_bb : tensor<{b}x{c}x{h}x{w}xf32>"
    )?;
    if silu {
        writeln!(
            out,
            "    %{prefix}_sig = stablehlo.logistic {final_var} : tensor<{b}x{c}x{h}x{w}xf32>
    %{prefix} = stablehlo.multiply {final_var}, %{prefix}_sig : tensor<{b}x{c}x{h}x{w}xf32>"
        )?;
    }
    Ok(())
}

fn push_bf16_layer_norm_2d(
    out: &mut String,
    prefix: &str,
    input: &str,
    (weight, bias): (&str, &str),
    (rows, dim, eps): (usize, usize, f32),
) -> Result<()> {
    let inv_d = f32_hex(1.0f32 / dim as f32);
    let eps_hex = f32_hex(eps);
    writeln!(
        out,
        "    %{prefix}_f32 = stablehlo.convert {input} : (tensor<{rows}x{dim}xbf16>) -> tensor<{rows}x{dim}xf32>
    %{prefix}_sum = \"stablehlo.reduce\"(%{prefix}_f32, %f32_zero) ({{
      ^bb0(%a: tensor<f32>, %b: tensor<f32>):
        %s = stablehlo.add %a, %b : tensor<f32>
        stablehlo.return %s : tensor<f32>
    }}) {{dimensions = array<i64: 1>}} : (tensor<{rows}x{dim}xf32>, tensor<f32>) -> tensor<{rows}xf32>
    %{prefix}_inv_s = stablehlo.constant dense<{inv_d}> : tensor<f32>
    %{prefix}_inv = stablehlo.broadcast_in_dim %{prefix}_inv_s, dims = [] : (tensor<f32>) -> tensor<{rows}xf32>
    %{prefix}_mean = stablehlo.multiply %{prefix}_sum, %{prefix}_inv : tensor<{rows}xf32>
    %{prefix}_mean_b = stablehlo.broadcast_in_dim %{prefix}_mean, dims = [0] : (tensor<{rows}xf32>) -> tensor<{rows}x{dim}xf32>
    %{prefix}_diff = stablehlo.subtract %{prefix}_f32, %{prefix}_mean_b : tensor<{rows}x{dim}xf32>
    %{prefix}_sq = stablehlo.multiply %{prefix}_diff, %{prefix}_diff : tensor<{rows}x{dim}xf32>
    %{prefix}_vsum = \"stablehlo.reduce\"(%{prefix}_sq, %f32_zero) ({{
      ^bb0(%a: tensor<f32>, %b: tensor<f32>):
        %s = stablehlo.add %a, %b : tensor<f32>
        stablehlo.return %s : tensor<f32>
    }}) {{dimensions = array<i64: 1>}} : (tensor<{rows}x{dim}xf32>, tensor<f32>) -> tensor<{rows}xf32>
    %{prefix}_var = stablehlo.multiply %{prefix}_vsum, %{prefix}_inv : tensor<{rows}xf32>
    %{prefix}_eps_s = stablehlo.constant dense<{eps_hex}> : tensor<f32>
    %{prefix}_eps = stablehlo.broadcast_in_dim %{prefix}_eps_s, dims = [] : (tensor<f32>) -> tensor<{rows}xf32>
    %{prefix}_veps = stablehlo.add %{prefix}_var, %{prefix}_eps : tensor<{rows}xf32>
    %{prefix}_rstd = stablehlo.rsqrt %{prefix}_veps : tensor<{rows}xf32>
    %{prefix}_rstd_b = stablehlo.broadcast_in_dim %{prefix}_rstd, dims = [0] : (tensor<{rows}xf32>) -> tensor<{rows}x{dim}xf32>
    %{prefix}_norm = stablehlo.multiply %{prefix}_diff, %{prefix}_rstd_b : tensor<{rows}x{dim}xf32>
    %{prefix}_wf32 = stablehlo.convert {weight} : (tensor<{dim}xbf16>) -> tensor<{dim}xf32>
    %{prefix}_bf32 = stablehlo.convert {bias} : (tensor<{dim}xbf16>) -> tensor<{dim}xf32>
    %{prefix}_wb = stablehlo.broadcast_in_dim %{prefix}_wf32, dims = [1] : (tensor<{dim}xf32>) -> tensor<{rows}x{dim}xf32>
    %{prefix}_bb = stablehlo.broadcast_in_dim %{prefix}_bf32, dims = [1] : (tensor<{dim}xf32>) -> tensor<{rows}x{dim}xf32>
    %{prefix}_scaled = stablehlo.multiply %{prefix}_norm, %{prefix}_wb : tensor<{rows}x{dim}xf32>
    %{prefix}_aff = stablehlo.add %{prefix}_scaled, %{prefix}_bb : tensor<{rows}x{dim}xf32>
    %{prefix} = stablehlo.convert %{prefix}_aff : (tensor<{rows}x{dim}xf32>) -> tensor<{rows}x{dim}xbf16>"
    )?;
    Ok(())
}

fn push_bf16_biased_linear_2d(
    out: &mut String,
    prefix: &str,
    input: &str,
    (weight, bias): (&str, &str),
    (rows, in_dim, out_dim): (usize, usize, usize),
) -> Result<()> {
    writeln!(
        out,
        "    %{prefix}_dot = stablehlo.dot_general {input}, {weight}, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{rows}x{in_dim}xbf16>, tensor<{out_dim}x{in_dim}xbf16>) -> tensor<{rows}x{out_dim}xf32>
    %{prefix}_bf32 = stablehlo.convert {bias} : (tensor<{out_dim}xbf16>) -> tensor<{out_dim}xf32>
    %{prefix}_bb = stablehlo.broadcast_in_dim %{prefix}_bf32, dims = [1] : (tensor<{out_dim}xf32>) -> tensor<{rows}x{out_dim}xf32>
    %{prefix}_sum = stablehlo.add %{prefix}_dot, %{prefix}_bb : tensor<{rows}x{out_dim}xf32>
    %{prefix} = stablehlo.convert %{prefix}_sum : (tensor<{rows}x{out_dim}xf32>) -> tensor<{rows}x{out_dim}xbf16>"
    )?;
    Ok(())
}

fn push_full_rope_3d_f32(
    out: &mut String,
    prefix: &str,
    input: &str,
    (cos_name, sin_name): (&str, &str),
    (rows, heads, head_dim): (usize, usize, usize),
) -> Result<()> {
    let half = head_dim / 2;
    writeln!(
        out,
        "    %{prefix}_f32 = stablehlo.convert {input} : (tensor<{rows}x{heads}x{head_dim}xbf16>) -> tensor<{rows}x{heads}x{head_dim}xf32>
    %{prefix}_x1 = \"stablehlo.slice\"(%{prefix}_f32) {{start_indices = array<i64: 0, 0, 0>, limit_indices = array<i64: {rows}, {heads}, {half}>, strides = array<i64: 1, 1, 1>}} : (tensor<{rows}x{heads}x{head_dim}xf32>) -> tensor<{rows}x{heads}x{half}xf32>
    %{prefix}_x2 = \"stablehlo.slice\"(%{prefix}_f32) {{start_indices = array<i64: 0, 0, {half}>, limit_indices = array<i64: {rows}, {heads}, {head_dim}>, strides = array<i64: 1, 1, 1>}} : (tensor<{rows}x{heads}x{head_dim}xf32>) -> tensor<{rows}x{heads}x{half}xf32>
    %{prefix}_t1 = stablehlo.multiply %{prefix}_x1, {cos_name} : tensor<{rows}x{heads}x{half}xf32>
    %{prefix}_t2 = stablehlo.multiply %{prefix}_x2, {sin_name} : tensor<{rows}x{heads}x{half}xf32>
    %{prefix}_lo = stablehlo.subtract %{prefix}_t1, %{prefix}_t2 : tensor<{rows}x{heads}x{half}xf32>
    %{prefix}_t3 = stablehlo.multiply %{prefix}_x2, {cos_name} : tensor<{rows}x{heads}x{half}xf32>
    %{prefix}_t4 = stablehlo.multiply %{prefix}_x1, {sin_name} : tensor<{rows}x{heads}x{half}xf32>
    %{prefix}_hi = stablehlo.add %{prefix}_t3, %{prefix}_t4 : tensor<{rows}x{heads}x{half}xf32>
    %{prefix}_cat = \"stablehlo.concatenate\"(%{prefix}_lo, %{prefix}_hi) {{dimension = 2 : i64}} : (tensor<{rows}x{heads}x{half}xf32>, tensor<{rows}x{heads}x{half}xf32>) -> tensor<{rows}x{heads}x{head_dim}xf32>
    %{prefix} = stablehlo.convert %{prefix}_cat : (tensor<{rows}x{heads}x{head_dim}xf32>) -> tensor<{rows}x{heads}x{head_dim}xbf16>"
    )?;
    Ok(())
}

fn push_f32_gelu_tanh(
    out: &mut String,
    prefix: &str,
    input: &str,
    (rows, dim): (usize, usize),
) -> Result<()> {
    let half_hex = f32_hex(0.5f32);
    let one_hex = f32_hex(1.0f32);
    let k_hex = f32_hex((2.0f64 / std::f64::consts::PI).sqrt() as f32);
    let c_hex = f32_hex(0.044715f32);
    let ty = format!("tensor<{rows}x{dim}xf32>");
    writeln!(
        out,
        "    %{prefix}_c_s = stablehlo.constant dense<{c_hex}> : tensor<f32>
    %{prefix}_c = stablehlo.broadcast_in_dim %{prefix}_c_s, dims = [] : (tensor<f32>) -> {ty}
    %{prefix}_k_s = stablehlo.constant dense<{k_hex}> : tensor<f32>
    %{prefix}_k = stablehlo.broadcast_in_dim %{prefix}_k_s, dims = [] : (tensor<f32>) -> {ty}
    %{prefix}_half_s = stablehlo.constant dense<{half_hex}> : tensor<f32>
    %{prefix}_half = stablehlo.broadcast_in_dim %{prefix}_half_s, dims = [] : (tensor<f32>) -> {ty}
    %{prefix}_one_s = stablehlo.constant dense<{one_hex}> : tensor<f32>
    %{prefix}_one = stablehlo.broadcast_in_dim %{prefix}_one_s, dims = [] : (tensor<f32>) -> {ty}
    %{prefix}_x2 = stablehlo.multiply {input}, {input} : {ty}
    %{prefix}_x3 = stablehlo.multiply %{prefix}_x2, {input} : {ty}
    %{prefix}_cx3 = stablehlo.multiply %{prefix}_c, %{prefix}_x3 : {ty}
    %{prefix}_inner = stablehlo.add {input}, %{prefix}_cx3 : {ty}
    %{prefix}_arg = stablehlo.multiply %{prefix}_k, %{prefix}_inner : {ty}
    %{prefix}_th = stablehlo.tanh %{prefix}_arg : {ty}
    %{prefix}_1pt = stablehlo.add %{prefix}_one, %{prefix}_th : {ty}
    %{prefix}_hx = stablehlo.multiply %{prefix}_half, {input} : {ty}
    %{prefix} = stablehlo.multiply %{prefix}_hx, %{prefix}_1pt : {ty}"
    )?;
    Ok(())
}

/// F32 Abramowitz & Stegun 7.1.26 rational `erf` (`max_abs_err = 4.619e-7` over `[-20, 20]`).
fn push_f32_erf_as7126(
    out: &mut String,
    prefix: &str,
    input: &str,
    (rows, dim): (usize, usize),
) -> Result<()> {
    let ty = format!("tensor<{rows}x{dim}xf32>");
    let one_hex = f32_hex(1.0f32);
    let p_hex = f32_hex(0.3275911f32);
    let a1_hex = f32_hex(0.254_829_6_f32);
    let a2_hex = f32_hex(-0.284_496_72_f32);
    let a3_hex = f32_hex(1.421_413_8_f32);
    let a4_hex = f32_hex(-1.453_152_1_f32);
    let a5_hex = f32_hex(1.061_405_4_f32);
    writeln!(
        out,
        "    %{prefix}_ax = stablehlo.abs {input} : {ty}
    %{prefix}_sgn = stablehlo.sign {input} : {ty}
    %{prefix}_one_s = stablehlo.constant dense<{one_hex}> : tensor<f32>
    %{prefix}_one = stablehlo.broadcast_in_dim %{prefix}_one_s, dims = [] : (tensor<f32>) -> {ty}
    %{prefix}_p_s = stablehlo.constant dense<{p_hex}> : tensor<f32>
    %{prefix}_p = stablehlo.broadcast_in_dim %{prefix}_p_s, dims = [] : (tensor<f32>) -> {ty}
    %{prefix}_pax = stablehlo.multiply %{prefix}_p, %{prefix}_ax : {ty}
    %{prefix}_den = stablehlo.add %{prefix}_one, %{prefix}_pax : {ty}
    %{prefix}_t = stablehlo.divide %{prefix}_one, %{prefix}_den : {ty}
    %{prefix}_a5_s = stablehlo.constant dense<{a5_hex}> : tensor<f32>
    %{prefix}_a5 = stablehlo.broadcast_in_dim %{prefix}_a5_s, dims = [] : (tensor<f32>) -> {ty}
    %{prefix}_a4_s = stablehlo.constant dense<{a4_hex}> : tensor<f32>
    %{prefix}_a4 = stablehlo.broadcast_in_dim %{prefix}_a4_s, dims = [] : (tensor<f32>) -> {ty}
    %{prefix}_a3_s = stablehlo.constant dense<{a3_hex}> : tensor<f32>
    %{prefix}_a3 = stablehlo.broadcast_in_dim %{prefix}_a3_s, dims = [] : (tensor<f32>) -> {ty}
    %{prefix}_a2_s = stablehlo.constant dense<{a2_hex}> : tensor<f32>
    %{prefix}_a2 = stablehlo.broadcast_in_dim %{prefix}_a2_s, dims = [] : (tensor<f32>) -> {ty}
    %{prefix}_a1_s = stablehlo.constant dense<{a1_hex}> : tensor<f32>
    %{prefix}_a1 = stablehlo.broadcast_in_dim %{prefix}_a1_s, dims = [] : (tensor<f32>) -> {ty}
    %{prefix}_h4m = stablehlo.multiply %{prefix}_a5, %{prefix}_t : {ty}
    %{prefix}_h4 = stablehlo.add %{prefix}_h4m, %{prefix}_a4 : {ty}
    %{prefix}_h3m = stablehlo.multiply %{prefix}_h4, %{prefix}_t : {ty}
    %{prefix}_h3 = stablehlo.add %{prefix}_h3m, %{prefix}_a3 : {ty}
    %{prefix}_h2m = stablehlo.multiply %{prefix}_h3, %{prefix}_t : {ty}
    %{prefix}_h2 = stablehlo.add %{prefix}_h2m, %{prefix}_a2 : {ty}
    %{prefix}_h1m = stablehlo.multiply %{prefix}_h2, %{prefix}_t : {ty}
    %{prefix}_h1 = stablehlo.add %{prefix}_h1m, %{prefix}_a1 : {ty}
    %{prefix}_poly = stablehlo.multiply %{prefix}_h1, %{prefix}_t : {ty}
    %{prefix}_ax2 = stablehlo.multiply %{prefix}_ax, %{prefix}_ax : {ty}
    %{prefix}_neg_ax2 = stablehlo.negate %{prefix}_ax2 : {ty}
    %{prefix}_exp = stablehlo.exponential %{prefix}_neg_ax2 : {ty}
    %{prefix}_pe = stablehlo.multiply %{prefix}_poly, %{prefix}_exp : {ty}
    %{prefix}_mag = stablehlo.subtract %{prefix}_one, %{prefix}_pe : {ty}
    %{prefix} = stablehlo.multiply %{prefix}_sgn, %{prefix}_mag : {ty}"
    )?;
    Ok(())
}

fn push_f32_gelu_exact(
    out: &mut String,
    prefix: &str,
    input: &str,
    (rows, dim): (usize, usize),
) -> Result<()> {
    let ty = format!("tensor<{rows}x{dim}xf32>");
    let inv_sqrt2_hex = f32_hex(std::f64::consts::FRAC_1_SQRT_2 as f32);
    let half_hex = f32_hex(0.5f32);
    let one_hex = f32_hex(1.0f32);
    writeln!(
        out,
        "    %{prefix}_is2_s = stablehlo.constant dense<{inv_sqrt2_hex}> : tensor<f32>
    %{prefix}_is2 = stablehlo.broadcast_in_dim %{prefix}_is2_s, dims = [] : (tensor<f32>) -> {ty}
    %{prefix}_u = stablehlo.multiply {input}, %{prefix}_is2 : {ty}"
    )?;
    push_f32_erf_as7126(
        out,
        &format!("{prefix}_erf"),
        &format!("%{prefix}_u"),
        (rows, dim),
    )?;
    writeln!(
        out,
        "    %{prefix}_half_s = stablehlo.constant dense<{half_hex}> : tensor<f32>
    %{prefix}_half = stablehlo.broadcast_in_dim %{prefix}_half_s, dims = [] : (tensor<f32>) -> {ty}
    %{prefix}_one_s = stablehlo.constant dense<{one_hex}> : tensor<f32>
    %{prefix}_one = stablehlo.broadcast_in_dim %{prefix}_one_s, dims = [] : (tensor<f32>) -> {ty}
    %{prefix}_1pe = stablehlo.add %{prefix}_one, %{prefix}_erf : {ty}
    %{prefix}_hx = stablehlo.multiply %{prefix}_half, {input} : {ty}
    %{prefix} = stablehlo.multiply %{prefix}_hx, %{prefix}_1pe : {ty}"
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_dot_precisions(
        mlir: &str,
        expected_f32_highest: usize,
        expected_bf16_default: usize,
    ) {
        let mut f32_highest = 0usize;
        let mut bf16_default = 0usize;
        for line in mlir.lines() {
            if !line.contains("stablehlo.dot_general") {
                continue;
            }
            if line.contains("xf32>, tensor<") {
                assert!(
                    line.contains("precision = [HIGHEST, HIGHEST]"),
                    "F32 dot_general missing HIGHEST precision: {line}"
                );
                f32_highest += 1;
            } else if line.contains("xbf16>, tensor<") {
                assert!(
                    line.contains("precision = [DEFAULT, DEFAULT]")
                        && line.contains("-> tensor<")
                        && line.trim_end().ends_with("xf32>"),
                    "BF16 dot_general must use DEFAULT precision with f32 result: {line}"
                );
                bf16_default += 1;
            } else {
                panic!("unexpected dot_general operand dtype: {line}");
            }
        }
        assert_eq!(f32_highest, expected_f32_highest, "F32 HIGHEST dot count");
        assert_eq!(
            bf16_default, expected_bf16_default,
            "BF16 DEFAULT dot count"
        );
    }

    #[test]
    fn emits_h3_image_ops_and_dit_block_stablehlo() -> Result<()> {
        let mm = emit_bf16_matmul(4103, 5376, 7168)?;
        assert!(mm.contains("tensor<4103x5376xbf16>"));
        assert!(mm.contains("tensor<7168x5376xbf16>"));
        assert!(mm.contains("contracting_dims = [1] x [1]"));
        assert_dot_precisions(&mm, 0, 1);

        let adaln = emit_bf16_adaln_proj(6, 2688, 64512)?;
        assert!(adaln.contains("tensor<6x2688xbf16>"));
        assert!(adaln.contains("tensor<64512x2688xbf16>"));
        assert!(adaln.contains("-> tensor<6x64512xbf16>"));
        assert_dot_precisions(&adaln, 0, 1);

        let scale = 1.0f32 / 128.0f32.sqrt();
        let attn = emit_bf16_attention(1031, 56, 128, scale)?;
        assert!(attn.contains("tensor<56x1031x1031xf32>"));
        assert!(attn.contains("dense<0x3DB504F3>"));
        assert_dot_precisions(&attn, 0, 2);

        let block_spec = DitBlockHloSpec {
            rows: 4103,
            hidden: 5376,
            heads: 56,
            head_dim: 128,
            ffn: 14336,
            rotary_dim: 96,
            head_chunk: 2,
            q_tile: 0,
            k_tile: 0,
            ffn_chunk: 0,
            repeat_ffn_input: false,
            lora_rank: 0,
            mask_last_key_tile: false,
            adaln_pairs: 12,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
        };
        let block = emit_h3_dit_block(&block_spec)?;
        assert!(block.contains("%x: tensor<4103x5376xbf16>"));
        assert!(block.contains("%adaln: tensor<12x6x5376xbf16>"));
        assert!(block.contains("%row_pairs: tensor<4103xi32>"));
        assert!(block.contains("%rotary: tensor<4103x96xbf16>"));
        assert!(block.contains("tensor<28x2x4103x128xbf16>"));
        assert!(block.contains("tensor<2x4103x4103xf32>"));
        assert!(block.contains("stablehlo.logistic"));
        assert!(block.contains("stablehlo.rsqrt"));
        assert!(block.contains("\"stablehlo.gather\""));
        assert!(block.contains("\"stablehlo.while\""));
        assert_dot_precisions(&block, 0, 8);

        let proj_in = emit_h3_dit_proj_in_pack(7, 512, 96, 5376)?;
        assert_dot_precisions(&proj_in, 1, 0);
        assert!(proj_in.contains("tensor<519x5376xbf16>"));

        let ctx = emit_h3_dit_context_embedder(7, 5120, 5376)?;
        assert_dot_precisions(&ctx, 0, 1);

        let refiner_direct = emit_h3_dit_refiner_block(&DitRefinerBlockHloSpec {
            rows: 7,
            hidden: 5376,
            heads: 56,
            head_dim: 128,
            ffn: 14336,
            head_chunk: 56,
            lora_rank: 0,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
        })?;
        assert_dot_precisions(&refiner_direct, 0, 8);
        assert!(!refiner_direct.contains("stablehlo.while"));
        assert!(!refiner_direct.contains("stablehlo.dynamic_slice"));
        assert!(refiner_direct.contains("tensor<56x7x7xf32>"));

        let refiner_chunked = emit_h3_dit_refiner_block(&DitRefinerBlockHloSpec {
            rows: 256,
            hidden: 5376,
            heads: 56,
            head_dim: 128,
            ffn: 14336,
            head_chunk: 8,
            lora_rank: 0,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
        })?;
        assert_dot_precisions(&refiner_chunked, 0, 8);
        assert!(refiner_chunked.contains("\"stablehlo.while\""));
        assert!(refiner_chunked.contains("\"stablehlo.dynamic_slice\""));

        let norm_out = emit_h3_dit_norm_out(&DitNormOutSpec {
            rows: 519,
            text_rows: 7,
            hidden: 5376,
            timesteps: 6,
            final_norm_eps: 1e-5,
        })?;
        assert_dot_precisions(&norm_out, 0, 0);
        assert!(norm_out.contains("-> tensor<512x5376xbf16>"));

        let pdd = emit_h3_dit_pdd_proj_out(512, 5376, 96)?;
        assert_dot_precisions(&pdd, 1, 0);
        assert!(pdd.contains("-> tensor<512x96xf32>"));

        let vae_pre = emit_h3_image_vae_pre(&VaePreHloSpec {
            batch: 15,
            patches: 256,
            latent_channels: 24,
            dim: 1024,
            registers: 4,
        })?;
        assert_dot_precisions(&vae_pre, 0, 2);
        assert!(vae_pre.contains("-> tensor<15x261x1024xf32>"));

        let vae_blk = emit_h3_image_vae_block(&VaeBlockHloSpec {
            batch: 15,
            tokens: 261,
            dim: 1024,
            heads: 16,
            head_dim: 64,
            ffn: 4096,
            rotary_dim: 32,
            norm_eps: 1e-5,
        })?;
        assert_dot_precisions(&vae_blk, 0, 8);

        let vae_post = emit_h3_image_vae_post(&VaePostHloSpec {
            batch: 15,
            tokens: 261,
            num_patches: 256,
            dim: 1024,
            patch_width: 768,
            norm_eps: 1e-5,
        })?;
        assert_dot_precisions(&vae_post, 0, 1);

        let qwen_direct = emit_qwen3_vl_text_layer(&Qwen3VlLayerHloSpec {
            rows: 7,
            hidden: 5120,
            heads: 64,
            kv_heads: 8,
            head_dim: 128,
            intermediate: 25600,
            head_chunk: 64,
            rms_norm_eps: 1e-6,
            causal: true,
        })?;
        assert_dot_precisions(&qwen_direct, 0, 9);
        assert!(!qwen_direct.contains("stablehlo.while"));
        assert!(!qwen_direct.contains("stablehlo.dynamic_slice"));
        assert!(qwen_direct.contains("\"stablehlo.iota\""));
        assert!(qwen_direct.contains("\"stablehlo.select\""));

        let qwen_uncausal = emit_qwen3_vl_text_layer(&Qwen3VlLayerHloSpec {
            rows: 7,
            hidden: 5120,
            heads: 64,
            kv_heads: 8,
            head_dim: 128,
            intermediate: 25600,
            head_chunk: 64,
            rms_norm_eps: 1e-6,
            causal: false,
        })?;
        assert_dot_precisions(&qwen_uncausal, 0, 9);
        assert!(!qwen_uncausal.contains("\"stablehlo.select\""));

        let qwen_chunked = emit_qwen3_vl_text_layer(&Qwen3VlLayerHloSpec {
            rows: 256,
            hidden: 5120,
            heads: 64,
            kv_heads: 8,
            head_dim: 128,
            intermediate: 25600,
            head_chunk: 8,
            rms_norm_eps: 1e-6,
            causal: true,
        })?;
        assert_dot_precisions(&qwen_chunked, 0, 9);
        assert!(qwen_chunked.contains("\"stablehlo.while\""));
        assert!(qwen_chunked.contains("\"stablehlo.iota\""));
        assert!(qwen_chunked.contains("\"stablehlo.select\""));

        let mut bad = block_spec;
        bad.head_chunk = 3;
        assert!(emit_h3_dit_block(&bad).is_err());
        assert!(emit_bf16_matmul(0, 5376, 7168).is_err());
        assert!(emit_bf16_attention(1031, 56, 128, f32::NAN).is_err());
        Ok(())
    }

    fn verify_padded_q_rows_sliced_before_downstream(
        mlir: &str,
        rows: usize,
        r_pad: usize,
        head_chunk: usize,
        head_dim: usize,
    ) -> Result<()> {
        let slice_pat = format!(
            "%wacc_chunk = \"stablehlo.slice\"(%q_while#1) {{start_indices = array<i64: 0, 0, 0>, limit_indices = array<i64: {head_chunk}, {rows}, {head_dim}>, strides = array<i64: 1, 1, 1>}} : (tensor<{head_chunk}x{r_pad}x{head_dim}xbf16>) -> tensor<{head_chunk}x{rows}x{head_dim}xbf16>"
        );
        let slice_pos = mlir.find(&slice_pat).ok_or_else(|| {
            anyhow::anyhow!("missing padded-Q truncation slice before downstream ops")
        })?;
        let update_pos = mlir
            .find("%wacc_next = \"stablehlo.dynamic_update_slice\"(%wacc, %wpv_4d")
            .ok_or_else(|| anyhow::anyhow!("missing outer attention accumulator update"))?;
        ensure!(
            slice_pos < update_pos,
            "padded-Q slice must occur before outer accumulator update"
        );
        let downstream_pos = mlir
            .find("%attn_t = stablehlo.transpose %attn_while#1")
            .ok_or_else(|| anyhow::anyhow!("missing %attn_t downstream entry"))?;
        ensure!(
            update_pos < downstream_pos,
            "outer accumulator update must precede %attn_t"
        );
        let downstream = &mlir[downstream_pos..];
        let pad_dim_tok = format!("tensor<{r_pad}x");
        let pad_mid_tok = format!("x{r_pad}x");
        ensure!(
            !downstream.contains(&pad_dim_tok) && !downstream.contains(&pad_mid_tok),
            "downstream op reads padded row dimension {r_pad}"
        );
        Ok(())
    }

    #[test]
    fn dit_qtiled_attention_slices_padded_q_rows_before_downstream_ops() -> Result<()> {
        // Production 2048x1024 shape: rows=4102, q_tile=256 -> r_pad=4352 (250 padded rows).
        let spec_4102 = DitBlockHloSpec {
            rows: 4102,
            hidden: 5376,
            heads: 56,
            head_dim: 128,
            ffn: 14336,
            rotary_dim: 96,
            head_chunk: 2,
            q_tile: 256,
            k_tile: 0,
            ffn_chunk: 0,
            repeat_ffn_input: false,
            lora_rank: 0,
            mask_last_key_tile: false,
            adaln_pairs: 12,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
        };
        let mlir_4102 = emit_h3_dit_block(&spec_4102)?;
        assert_dot_precisions(&mlir_4102, 0, 8);
        assert!(mlir_4102.contains("tensor<2x256x4102xf32>"));
        assert!(!mlir_4102.contains("tensor<2x4102x4102xf32>"));
        assert!(!mlir_4102.contains("\"stablehlo.select\""));
        verify_padded_q_rows_sliced_before_downstream(&mlir_4102, 4102, 4352, 2, 128)?;

        // Planted mutant 1: downstream op reads padded row count 4352 instead of 4102.
        let mutant_downstream = mlir_4102.replacen(
            "%attn_flat = stablehlo.reshape %attn_t : (tensor<4102x28x2x128xbf16>) -> tensor<4102x7168xbf16>",
            "%attn_flat = stablehlo.reshape %attn_t : (tensor<4102x28x2x128xbf16>) -> tensor<4352x7168xbf16>",
            1,
        );
        assert_ne!(mutant_downstream, mlir_4102);
        assert!(
            verify_padded_q_rows_sliced_before_downstream(&mutant_downstream, 4102, 4352, 2, 128)
                .is_err()
        );

        // Planted mutant 2: slice leaves padded rows intact (limit 4352 instead of 4102).
        let mutant_untruncated = mlir_4102.replacen(
            "limit_indices = array<i64: 2, 4102, 128>",
            "limit_indices = array<i64: 2, 4352, 128>",
            1,
        );
        assert_ne!(mutant_untruncated, mlir_4102);
        assert!(
            verify_padded_q_rows_sliced_before_downstream(&mutant_untruncated, 4102, 4352, 2, 128)
                .is_err()
        );

        // Step-3 1024x512 shape forced to q_tile=256 (rows=519 -> r_pad=768, 249 padded rows) + last-key mask control.
        let spec_519_mask = DitBlockHloSpec {
            rows: 519,
            head_chunk: 4,
            q_tile: 256,
            mask_last_key_tile: true,
            ..spec_4102
        };
        let mlir_519_mask = emit_h3_dit_block(&spec_519_mask)?;
        assert_dot_precisions(&mlir_519_mask, 0, 8);
        assert!(mlir_519_mask.contains("tensor<4x256x519xf32>"));
        assert!(mlir_519_mask.contains("dense<263> : tensor<i32>"));
        assert!(mlir_519_mask.contains("\"stablehlo.select\""));
        verify_padded_q_rows_sliced_before_downstream(&mlir_519_mask, 519, 768, 4, 128)?;

        // Exact-multiple rows=512, q_tile=256 requires no padding concat or slice.
        let spec_512 = DitBlockHloSpec {
            rows: 512,
            head_chunk: 4,
            q_tile: 256,
            mask_last_key_tile: false,
            ..spec_4102
        };
        let mlir_512 = emit_h3_dit_block(&spec_512)?;
        assert_dot_precisions(&mlir_512, 0, 8);
        assert!(!mlir_512.contains("%q_pad_zeros"));
        assert!(!mlir_512.contains("%wacc_chunk"));

        // Reject invalid q_tile >= rows and mask_last_key_tile without q_tile.
        assert!(
            emit_h3_dit_block(&DitBlockHloSpec {
                rows: 256,
                q_tile: 256,
                ..spec_512
            })
            .is_err()
        );
        assert!(
            emit_h3_dit_block(&DitBlockHloSpec {
                q_tile: 0,
                mask_last_key_tile: true,
                ..spec_4102
            })
            .is_err()
        );
        Ok(())
    }

    fn assert_f32_conv_highest(mlir: &str, expected_convs: usize) {
        let mut count = 0usize;
        for line in mlir.lines() {
            if !line.contains("stablehlo.convolution(") {
                continue;
            }
            assert!(
                line.contains("precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]"),
                "F32 conv2d missing HIGHEST precision: {line}"
            );
            count += 1;
        }
        assert_eq!(count, expected_convs, "F32 conv2d count");
    }

    #[test]
    fn emits_step5_conv2d_vision_and_vae_encoder_stablehlo() -> Result<()> {
        let add = emit_bf16_add_2d(1300, 5120)?;
        assert!(add.contains("stablehlo.add %x, %delta : tensor<1300x5120xbf16>"));

        let lin_add = emit_bf16_biased_linear_add(640, 1536, 1152)?;
        assert_dot_precisions(&lin_add, 0, 1);
        assert!(lin_add.contains("stablehlo.add %proj, %add : tensor<640x1152xbf16>"));

        let gt = emit_bf16_gelu_tanh(640, 4304)?;
        assert!(gt.contains("stablehlo.tanh"));
        let ge = emit_bf16_gelu_exact(160, 4608)?;
        assert!(ge.contains("stablehlo.abs"));
        assert!(ge.contains("stablehlo.sign"));
        assert!(ge.contains("stablehlo.exponential"));

        let conv = emit_f32_conv2d(&Conv2dHloSpec {
            batch: 4,
            in_ch: 3,
            out_ch: 128,
            in_h: 256,
            in_w: 256,
            kh: 3,
            kw: 3,
            stride: [1, 1],
            pad_h: [1, 1],
            pad_w: [1, 1],
            lhs_dilate: [1, 1],
            rhs_dilate: [1, 1],
        })?;
        assert_f32_conv_highest(&conv, 1);
        assert!(conv.contains("-> tensor<4x128x256x256xf32>"));

        let cin_ref = emit_h3_vae_enc_conv_in(4, (3, 128), (256, 256))?;
        assert_f32_conv_highest(&cin_ref, 1);
        assert!(cin_ref.contains("tensor<4x3x258x258xf32>"));
        assert!(cin_ref.contains("pad = [[0, 0], [0, 0]]"));
        let cin_z = emit_h3_vae_enc_conv_in_with_pad(4, (3, 128), (256, 256), true)?;
        assert_f32_conv_highest(&cin_z, 1);
        assert!(cin_z.contains("pad = [[1, 1], [1, 1]]"));

        let res_sc = emit_h3_vae_enc_resnet(&VaeEncResnetHloSpec {
            batch: 4,
            in_ch: 128,
            out_ch: 256,
            h: 128,
            w: 128,
            groups: 32,
            eps: 1e-6,
            zero_pad: false,
        })?;
        assert_f32_conv_highest(&res_sc, 3);
        assert!(res_sc.contains("stablehlo.logistic"));
        assert!(res_sc.contains("dimensions = array<i64: 2, 3, 4>"));

        let res_id = emit_h3_vae_enc_resnet(&VaeEncResnetHloSpec {
            batch: 4,
            in_ch: 256,
            out_ch: 256,
            h: 64,
            w: 64,
            groups: 32,
            eps: 1e-6,
            zero_pad: true,
        })?;
        assert_f32_conv_highest(&res_id, 2);

        let ds = emit_h3_vae_enc_downsample(4, 128, (256, 256))?;
        assert_f32_conv_highest(&ds, 1);
        assert!(ds.contains("tensor<4x128x257x257xf32>"));
        assert!(ds.contains("-> tensor<4x128x128x128xf32>"));
        let ds_z = emit_h3_vae_enc_downsample_with_pad(4, 128, (256, 256), true)?;
        assert!(ds_z.contains("pad = [[0, 1], [0, 1]]"));

        let oh = emit_h3_vae_enc_out_head(4, (1024, 48), (16, 16), (32, 1e-6))?;
        assert_f32_conv_highest(&oh, 2);
        assert!(oh.contains("-> tensor<4x48x16x16xf32>"));

        // Vision block untiled (512x320 -> 640 patches) and Q-tiled (1280x1024 -> 5120 patches).
        let vblk_small = emit_qwen3_vl_vision_block(&Qwen3VlVisionBlockHloSpec {
            rows: 640,
            hidden: 1152,
            heads: 16,
            head_dim: 72,
            intermediate: 4304,
            head_chunk: 4,
            q_tile: 0,
            ln_eps: 1e-6,
        })?;
        assert_dot_precisions(&vblk_small, 0, 6);
        assert!(vblk_small.contains("stablehlo.tanh"));
        assert!(vblk_small.contains("tensor<4x640x640xf32>"));

        let vblk_full = emit_qwen3_vl_vision_block(&Qwen3VlVisionBlockHloSpec {
            rows: 5120,
            hidden: 1152,
            heads: 16,
            head_dim: 72,
            intermediate: 4304,
            head_chunk: 2,
            q_tile: 256,
            ln_eps: 1e-6,
        })?;
        assert_dot_precisions(&vblk_full, 0, 6);
        assert!(vblk_full.contains("tensor<2x256x5120xf32>"));
        assert!(!vblk_full.contains("tensor<2x5120x5120xf32>"));

        // Main merger (pre-shuffle LN on 1152) vs deepstack merger (post-shuffle LN on 4608).
        let main_m = emit_qwen3_vl_vision_merger(&Qwen3VlVisionMergerHloSpec {
            patch_rows: 5120,
            hidden: 1152,
            merge: 2,
            out_hidden: 5120,
            ln_eps: 1e-6,
            postshuffle_norm: false,
        })?;
        assert_dot_precisions(&main_m, 0, 2);
        assert!(main_m.contains("%norm_w: tensor<1152xbf16>"));
        assert!(main_m.contains("stablehlo.abs"));
        assert!(main_m.contains("-> tensor<1280x5120xbf16>"));

        let ds_m = emit_qwen3_vl_vision_merger(&Qwen3VlVisionMergerHloSpec {
            patch_rows: 5120,
            hidden: 1152,
            merge: 2,
            out_hidden: 5120,
            ln_eps: 1e-6,
            postshuffle_norm: true,
        })?;
        assert_dot_precisions(&ds_m, 0, 2);
        assert!(ds_m.contains("%norm_w: tensor<4608xbf16>"));
        assert!(ds_m.contains("-> tensor<1280x5120xbf16>"));

        Ok(())
    }

    #[test]
    fn emits_video_dit_qk_flash_chunked_ffn_lora_and_dual_heads() -> Result<()> {
        let scale = 1.0f32 / 128.0f32.sqrt();
        let flash = emit_bf16_flash_attention(&FlashAttentionHloSpec {
            rows: 2500,
            heads: 8,
            head_dim: 128,
            head_chunk: 2,
            q_tile: 256,
            k_tile: 1024,
            scale,
            mask_last_key_tile: false,
        })?;
        assert_dot_precisions(&flash, 0, 2);
        assert!(flash.contains("tensor<2x256x1024xf32>"));
        assert!(flash.contains("dense<2500> : tensor<i32>"));
        assert!(flash.contains("%k_while:7"));
        assert!(flash.contains("limit_indices = array<i64: 2, 2500, 128>"));

        let flash_masked = emit_bf16_flash_attention(&FlashAttentionHloSpec {
            rows: 2500,
            heads: 8,
            head_dim: 128,
            head_chunk: 2,
            q_tile: 256,
            k_tile: 1024,
            scale,
            mask_last_key_tile: true,
        })?;
        assert!(flash_masked.contains("dense<2048> : tensor<i32>"));

        // Production 5.2 s R=40045 block: q_tile=256, k_tile=1024, ffn_chunk=8192, lora_rank=128.
        let vid_spec = DitBlockHloSpec {
            rows: 40045,
            hidden: 5376,
            heads: 56,
            head_dim: 128,
            ffn: 14336,
            rotary_dim: 96,
            head_chunk: 2,
            q_tile: 256,
            k_tile: 1024,
            ffn_chunk: 8192,
            repeat_ffn_input: false,
            lora_rank: 128,
            mask_last_key_tile: false,
            adaln_pairs: 25,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
        };
        let vid_blk = emit_h3_dit_block(&vid_spec)?;
        // 8 base dots + 6 * 2 LoRA dots = 20 BF16 DEFAULT dots, 0 F32 HIGHEST.
        assert_dot_precisions(&vid_blk, 0, 20);
        assert!(vid_blk.contains("%lora_scale: tensor<1xf32>"));
        assert!(vid_blk.contains("tensor<2x256x1024xf32>"));
        assert!(!vid_blk.contains("tensor<2x256x40045xf32>"));
        assert!(vid_blk.contains("%ff_while:10"));
        assert!(vid_blk.contains("tensor<8192x28672xbf16>"));
        assert!(!vid_blk.contains("tensor<40045x28672xbf16>"));
        assert!(vid_blk.contains("limit_indices = array<i64: 40045, 5376>"));
        verify_padded_q_rows_sliced_before_downstream(&vid_blk, 40045, 40192, 2, 128)?;

        // Refiner block with online rank-128 LoRA.
        let ref_lora = emit_h3_dit_refiner_block(&DitRefinerBlockHloSpec {
            rows: 1327,
            hidden: 5376,
            heads: 56,
            head_dim: 128,
            ffn: 14336,
            head_chunk: 4,
            lora_rank: 128,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
        })?;
        assert_dot_precisions(&ref_lora, 0, 20);
        assert!(ref_lora.contains("%lora_scale: tensor<1xf32>"));

        // 3-stream pack: I2VA (cond > 0) and T2VA (cond == 0).
        let pack_i2va = emit_h3_video_proj_in_pack(&VideoProjInHloSpec {
            text_rows: 1327,
            condition_video_rows: 1008,
            audio_rows: 414,
            gen_video_rows: 37296,
            video_patch_dim: 96,
            audio_dim: 32,
            hidden: 5376,
        })?;
        assert_dot_precisions(&pack_i2va, 2, 0);
        assert!(pack_i2va.contains("%v_cond"));
        assert!(pack_i2va.contains("-> tensor<40045x5376xbf16>"));

        let pack_t2va = emit_h3_video_proj_in_pack(&VideoProjInHloSpec {
            text_rows: 137,
            condition_video_rows: 0,
            audio_rows: 42,
            gen_video_rows: 192,
            video_patch_dim: 96,
            audio_dim: 32,
            hidden: 5376,
        })?;
        assert_dot_precisions(&pack_t2va, 2, 0);
        assert!(!pack_t2va.contains("%v_cond"));
        assert!(pack_t2va.contains("-> tensor<371x5376xbf16>"));

        // Dual norm_out + F32 HIGHEST heads (both direct and row-chunked).
        let heads_chunked = emit_h3_video_norm_out_heads(&VideoNormOutHeadsHloSpec {
            rows: 40045,
            audio_start: 2335,
            audio_rows: 414,
            gen_video_start: 2749,
            gen_video_rows: 37296,
            hidden: 5376,
            video_patch_dim: 96,
            audio_dim: 32,
            timesteps: 16,
            row_chunk: 8192,
            final_norm_eps: 1e-5,
        })?;
        assert_dot_precisions(&heads_chunked, 2, 0);
        assert!(heads_chunked.contains("%v_while:9"));
        assert!(heads_chunked.contains("limit_indices = array<i64: 37296, 96>"));
        assert!(heads_chunked.contains("(tensor<37296x96xf32>, tensor<414x32xf32>)"));

        let heads_direct = emit_h3_video_norm_out_heads(&VideoNormOutHeadsHloSpec {
            rows: 435,
            audio_start: 201,
            audio_rows: 42,
            gen_video_start: 243,
            gen_video_rows: 192,
            hidden: 5376,
            video_patch_dim: 96,
            audio_dim: 32,
            timesteps: 3,
            row_chunk: 0,
            final_norm_eps: 1e-5,
        })?;
        assert_dot_precisions(&heads_direct, 2, 0);
        assert!(!heads_direct.contains("%v_while"));

        let lora_br = emit_bf16_lora_branch(2500, 5376, 128, 7168)?;
        assert_dot_precisions(&lora_br, 0, 2);
        assert!(lora_br.contains("%lora_scale: tensor<1xf32>"));
        assert!(lora_br.contains("-> tensor<2500x7168xbf16>"));

        let vid_rep = emit_h3_dit_block(&DitBlockHloSpec {
            repeat_ffn_input: true,
            ..vid_spec
        })?;
        assert!(vid_rep.contains("\"stablehlo.dynamic_slice\"(%fh, %fc0, %fc0)"));
        assert!(
            emit_h3_dit_block(&DitBlockHloSpec {
                ffn_chunk: 0,
                repeat_ffn_input: true,
                ..vid_spec
            })
            .is_err()
        );

        // Invalid k_tile without q_tile and invalid ffn_chunk >= rows must error.
        assert!(
            emit_h3_dit_block(&DitBlockHloSpec {
                q_tile: 0,
                k_tile: 1024,
                ..vid_spec
            })
            .is_err()
        );
        assert!(
            emit_h3_dit_block(&DitBlockHloSpec {
                ffn_chunk: 40045,
                ..vid_spec
            })
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn rank2_hlo_fusions_eliminate_gqa_replication_extra_gathers_and_one_iter_whiles() -> Result<()>
    {
        // 1. Native grouped GQA across chunks==1, hc%group==0, and group%hc==0: zero k_rep/v_rep.
        for &(rows, hc) in &[(7usize, 64usize), (256, 8), (256, 4)] {
            let qwen = emit_qwen3_vl_text_layer(&Qwen3VlLayerHloSpec {
                rows,
                hidden: 5120,
                heads: 64,
                kv_heads: 8,
                head_dim: 128,
                intermediate: 25600,
                head_chunk: hc,
                rms_norm_eps: 1e-6,
                causal: true,
            })?;
            assert_dot_precisions(&qwen, 0, 9);
            assert!(
                !qwen.contains("%k_rep") && !qwen.contains("%v_rep"),
                "native GQA must not expand K/V for rows={rows} hc={hc}"
            );
        }

        // 2. Single-gather AdaLN (1 gather vs 6) + scalar stablehlo.if LoRA (0 [R,N] i1 selects).
        let dit_lora = emit_h3_dit_block(&DitBlockHloSpec {
            rows: 519,
            hidden: 5376,
            heads: 56,
            head_dim: 128,
            ffn: 14336,
            rotary_dim: 96,
            head_chunk: 56,
            q_tile: 0,
            k_tile: 0,
            ffn_chunk: 0,
            repeat_ffn_input: false,
            lora_rank: 128,
            mask_last_key_tile: false,
            adaln_pairs: 2,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
        })?;
        assert_dot_precisions(&dit_lora, 0, 20);
        assert_eq!(dit_lora.matches("\"stablehlo.gather\"").count(), 1);
        assert_eq!(dit_lora.matches("\"stablehlo.if\"").count(), 6);
        assert!(!dit_lora.contains("\"stablehlo.select\""));
        // chunks==1 omits outer while and dynamic_slice/dynamic_update_slice.
        assert!(!dit_lora.contains("\"stablehlo.while\""));
        assert!(!dit_lora.contains("\"stablehlo.dynamic_slice\""));

        // 3. Contiguous segment-broadcast AdaLN: zero gathers, zero %row_pairs input.
        let dit_seg = emit_h3_dit_block_segmented(
            &DitBlockHloSpec {
                rows: 519,
                hidden: 5376,
                heads: 56,
                head_dim: 128,
                ffn: 14336,
                rotary_dim: 96,
                head_chunk: 56,
                q_tile: 256,
                k_tile: 256,
                ffn_chunk: 0,
                repeat_ffn_input: false,
                lora_rank: 0,
                mask_last_key_tile: false,
                adaln_pairs: 2,
                norm_eps: 1e-5,
                qk_norm_eps: 1e-5,
            },
            &[7, 512],
        )?;
        assert_eq!(dit_seg.matches("\"stablehlo.gather\"").count(), 0);
        assert!(!dit_seg.contains("%row_pairs"));
        // chunks==1 with Q+K tiling has only %q_while and %k_while (no outer %attn_while).
        assert!(!dit_seg.contains("%attn_while"));
        assert!(dit_seg.contains("%q_while:5"));
        assert!(dit_seg.contains("%k_while:7"));
        assert!(
            emit_h3_dit_block_segmented(
                &DitBlockHloSpec {
                    rows: 519,
                    hidden: 5376,
                    heads: 56,
                    head_dim: 128,
                    ffn: 14336,
                    rotary_dim: 96,
                    head_chunk: 56,
                    q_tile: 0,
                    k_tile: 0,
                    ffn_chunk: 0,
                    repeat_ffn_input: false,
                    lora_rank: 0,
                    mask_last_key_tile: false,
                    adaln_pairs: 2,
                    norm_eps: 1e-5,
                    qk_norm_eps: 1e-5,
                },
                &[7, 500],
            )
            .is_err()
        );

        // 4. Pre-sliced norm_out (RMSNorm & 1 gather on img=512 rows, not total=519) + fused pdd_proj_out.
        let norm_spec = DitNormOutSpec {
            rows: 519,
            text_rows: 7,
            hidden: 5376,
            timesteps: 6,
            final_norm_eps: 1e-5,
        };
        let norm_out = emit_h3_dit_norm_out(&norm_spec)?;
        assert_eq!(norm_out.matches("\"stablehlo.gather\"").count(), 1);
        assert!(norm_out.contains("%n_f32 = stablehlo.convert %x_img : (tensor<512x5376xbf16>)"));
        assert!(!norm_out.contains("tensor<519x5376xf32>"));

        let fused_out = emit_h3_dit_norm_out_pdd_proj_out(&norm_spec, 96)?;
        assert_dot_precisions(&fused_out, 1, 0);
        assert_eq!(fused_out.matches("\"stablehlo.gather\"").count(), 1);
        assert!(fused_out.contains("-> tensor<512x96xf32>"));

        // 5. Image VAE converts PV to BF16 before transposing; Q-tiled VAE with groups==1 omits outer while.
        let img_vae = emit_h3_image_vae_block(&VaeBlockHloSpec {
            batch: 4,
            tokens: 261,
            dim: 1024,
            heads: 16,
            head_dim: 64,
            ffn: 4096,
            rotary_dim: 32,
            norm_eps: 1e-5,
        })?;
        assert!(img_vae.contains("%pv_t = stablehlo.transpose %pv_bf16, dims = [0, 2, 1, 3]"));
        let vae_g1 = emit_h3_vae_block_qtiled(
            &VaeBlockHloSpec {
                batch: 2,
                tokens: 512,
                dim: 512,
                heads: 8,
                head_dim: 64,
                ffn: 2048,
                rotary_dim: 32,
                norm_eps: 1e-5,
            },
            8,
            128,
        )?;
        assert!(!vae_g1.contains("%attn_while"));
        assert!(vae_g1.contains("%q_while:2"));
        Ok(())
    }

    #[test]
    fn activation1d_polyphase_fir_matches_conv_transpose_and_conv1d_reference() {
        let len = 17usize;
        let x: Vec<f32> = (0..len)
            .map(|i| ((i * 7 + 3) as f32 * 0.13).sin())
            .collect();
        let up_f: [f32; 12] = std::array::from_fn(|k| ((k * 5 + 1) as f32 * 0.19).cos() * 0.25);
        let dn_f: [f32; 12] = std::array::from_fn(|k| ((k * 3 + 2) as f32 * 0.17).sin() * 0.25);

        // Replicate pad (5, 5).
        let mut upad = vec![x[0]; 5];
        upad.extend_from_slice(&x);
        upad.extend(std::iter::repeat_n(*x.last().unwrap(), 5));

        // Reference: 2 * ConvTranspose1d(stride=2, kernel=12, pad=0, reverse=true) cropped [15..15+2*len].
        let raw_len = (upad.len() - 1) * 2 + 12;
        let mut conv_t = vec![0.0f32; raw_len];
        for (j, &u) in upad.iter().enumerate() {
            for (k, &fk) in up_f.iter().enumerate() {
                conv_t[2 * j + k] += u * fk;
            }
        }
        let ref_up: Vec<f32> = conv_t[15..15 + 2 * len].iter().map(|&v| v * 2.0).collect();

        // Polyphase 6-tap VPU FIR (exact indices emitted by push_activation1d_f32).
        let mut fir_up = vec![0.0f32; 2 * len];
        for (t, out_pair) in fir_up.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let mut even = 0.0f32;
            let mut odd = 0.0f32;
            for m in 0..6usize {
                even += upad[t + 2 + m] * (2.0 * up_f[11 - 2 * m]);
                odd += upad[t + 3 + m] * (2.0 * up_f[10 - 2 * m]);
            }
            out_pair[0] = even;
            out_pair[1] = odd;
        }
        let max_up_err = ref_up
            .iter()
            .zip(&fir_up)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_up_err <= 1e-6, "upsample FIR mismatch: {max_up_err}");

        // Downsample: replicate pad (5, 6), Conv1d(stride=2, k=12) vs 12-tap strided-2 VPU FIR.
        let mut dpad = vec![fir_up[0]; 5];
        dpad.extend_from_slice(&fir_up);
        dpad.extend(std::iter::repeat_n(*fir_up.last().unwrap(), 6));
        let mut ref_dn = vec![0.0f32; len];
        let mut fir_dn = vec![0.0f32; len];
        for (t, (ref_slot, fir_slot)) in ref_dn.iter_mut().zip(&mut fir_dn).enumerate() {
            let mut s = 0.0f32;
            for (k, &fk) in dn_f.iter().enumerate() {
                s += dpad[2 * t + k] * fk;
            }
            *ref_slot = s;
            *fir_slot = dn_f
                .iter()
                .enumerate()
                .fold(0.0f32, |acc, (k, &fk)| acc + dpad[k + 2 * t] * fk);
        }
        assert_eq!(ref_dn, fir_dn);
    }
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

/// Appends a 1D F32 convolution (`precision = [HIGHEST, HIGHEST]`), assigning `%{prefix}`.
pub fn push_conv1d_f32(
    out: &mut String,
    prefix: &str,
    input: &str,
    weight: &str,
    bias: Option<&str>,
    spec: &Conv1dHloSpec,
) -> Result<usize> {
    let out_len = spec.out_len()?;
    ensure!(
        spec.has_bias == bias.is_some(),
        "conv1d bias presence mismatch for {prefix}"
    );
    let b = spec.batch;
    let ic = spec.in_ch;
    let oc = spec.out_ch;
    let il = spec.in_len;
    let k = spec.kernel;
    let ic_g = ic / spec.groups;
    let conv_name = if bias.is_some() {
        format!("%{prefix}_raw")
    } else {
        format!("%{prefix}")
    };
    writeln!(
        out,
        "    {conv_name} = stablehlo.convolution({input}, {weight}) dim_numbers = [b, f, 0]x[o, i, 0]->[b, f, 0], window = {{stride = [{s}], pad = [[{pl}, {pr}]], lhs_dilate = [1], rhs_dilate = [{d}]}} {{batch_group_count = 1 : i64, feature_group_count = {g} : i64, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}} : (tensor<{b}x{ic}x{il}xf32>, tensor<{oc}x{ic_g}x{k}xf32>) -> tensor<{b}x{oc}x{out_len}xf32>",
        s = spec.stride,
        pl = spec.pad_left,
        pr = spec.pad_right,
        d = spec.dilation,
        g = spec.groups,
    )?;
    if let Some(bias_var) = bias {
        writeln!(
            out,
            "    %{prefix}_bb = stablehlo.broadcast_in_dim {bias_var}, dims = [1] : (tensor<{oc}xf32>) -> tensor<{b}x{oc}x{out_len}xf32>
    %{prefix} = stablehlo.add {conv_name}, %{prefix}_bb : tensor<{b}x{oc}x{out_len}xf32>"
        )?;
    }
    Ok(out_len)
}

/// Emits a standalone 1D F32 convolution module (`precision = [HIGHEST, HIGHEST]`).
pub fn emit_conv1d_f32(spec: &Conv1dHloSpec) -> Result<String> {
    let out_len = spec.out_len()?;
    let b = spec.batch;
    let ic = spec.in_ch;
    let oc = spec.out_ch;
    let il = spec.in_len;
    let k = spec.kernel;
    let ic_g = ic / spec.groups;
    let mut out = String::with_capacity(2048);
    if spec.has_bias {
        writeln!(
            out,
            "module @ff_conv1d_f32 {{
  func.func public @main(
    %x: tensor<{b}x{ic}x{il}xf32>,
    %w: tensor<{oc}x{ic_g}x{k}xf32>,
    %b: tensor<{oc}xf32>
  ) -> tensor<{b}x{oc}x{out_len}xf32> {{"
        )?;
        push_conv1d_f32(&mut out, "y", "%x", "%w", Some("%b"), spec)?;
    } else {
        writeln!(
            out,
            "module @ff_conv1d_f32 {{
  func.func public @main(
    %x: tensor<{b}x{ic}x{il}xf32>,
    %w: tensor<{oc}x{ic_g}x{k}xf32>
  ) -> tensor<{b}x{oc}x{out_len}xf32> {{"
        )?;
        push_conv1d_f32(&mut out, "y", "%x", "%w", None, spec)?;
    }
    writeln!(
        out,
        "    func.return %y : tensor<{b}x{oc}x{out_len}xf32>
  }}
}}"
    )?;
    Ok(out)
}

/// Appends a 1D F32 transposed convolution (`precision = [HIGHEST, HIGHEST]`), assigning `%{prefix}`.
pub fn push_conv_transpose1d_f32(
    out: &mut String,
    prefix: &str,
    input: &str,
    weight: &str,
    bias: Option<&str>,
    spec: &ConvTranspose1dHloSpec,
) -> Result<usize> {
    let (conv_pad, out_len) = spec.geometry()?;
    ensure!(
        spec.has_bias == bias.is_some(),
        "conv_transpose1d bias presence mismatch for {prefix}"
    );
    let b = spec.batch;
    let ic = spec.in_ch;
    let oc = spec.out_ch;
    let il = spec.in_len;
    let k = spec.kernel;
    let g = spec.groups;
    let oc_g = oc / g;
    let ic_g = ic / g;

    let (w_prepared, w_type, dim_rhs) = if g == 1 {
        (
            weight.to_owned(),
            format!("tensor<{ic}x{oc}x{k}xf32>"),
            "[i, o, 0]",
        )
    } else if g == ic && g == oc {
        (
            weight.to_owned(),
            format!("tensor<{oc}x1x{k}xf32>"),
            "[o, i, 0]",
        )
    } else {
        writeln!(
            out,
            "    %{prefix}_w4 = stablehlo.reshape {weight} : (tensor<{ic}x{oc_g}x{k}xf32>) -> tensor<{g}x{ic_g}x{oc_g}x{k}xf32>
    %{prefix}_wt = stablehlo.transpose %{prefix}_w4, dims = [0, 2, 1, 3] : (tensor<{g}x{ic_g}x{oc_g}x{k}xf32>) -> tensor<{g}x{oc_g}x{ic_g}x{k}xf32>
    %{prefix}_wo = stablehlo.reshape %{prefix}_wt : (tensor<{g}x{oc_g}x{ic_g}x{k}xf32>) -> tensor<{oc}x{ic_g}x{k}xf32>"
        )?;
        (
            format!("%{prefix}_wo"),
            format!("tensor<{oc}x{ic_g}x{k}xf32>"),
            "[o, i, 0]",
        )
    };

    let w_conv = if spec.reverse_kernel {
        writeln!(
            out,
            "    %{prefix}_wrev = \"stablehlo.reverse\"({w_prepared}) {{dimensions = array<i64: 2>}} : ({w_type}) -> {w_type}"
        )?;
        format!("%{prefix}_wrev")
    } else {
        w_prepared
    };

    let conv_name = if bias.is_some() {
        format!("%{prefix}_raw")
    } else {
        format!("%{prefix}")
    };
    writeln!(
        out,
        "    {conv_name} = stablehlo.convolution({input}, {w_conv}) dim_numbers = [b, f, 0]x{dim_rhs}->[b, f, 0], window = {{stride = [1], pad = [[{conv_pad}, {conv_pad}]], lhs_dilate = [{s}], rhs_dilate = [1]}} {{batch_group_count = 1 : i64, feature_group_count = {g} : i64, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}} : (tensor<{b}x{ic}x{il}xf32>, {w_type}) -> tensor<{b}x{oc}x{out_len}xf32>",
        s = spec.stride,
    )?;
    if let Some(bias_var) = bias {
        writeln!(
            out,
            "    %{prefix}_bb = stablehlo.broadcast_in_dim {bias_var}, dims = [1] : (tensor<{oc}xf32>) -> tensor<{b}x{oc}x{out_len}xf32>
    %{prefix} = stablehlo.add {conv_name}, %{prefix}_bb : tensor<{b}x{oc}x{out_len}xf32>"
        )?;
    }
    Ok(out_len)
}

/// Emits a standalone 1D F32 transposed convolution module (`precision = [HIGHEST, HIGHEST]`).
pub fn emit_conv_transpose1d_f32(spec: &ConvTranspose1dHloSpec) -> Result<String> {
    let (_, out_len) = spec.geometry()?;
    let b = spec.batch;
    let ic = spec.in_ch;
    let oc = spec.out_ch;
    let il = spec.in_len;
    let k = spec.kernel;
    let oc_g = oc / spec.groups;
    let mut out = String::with_capacity(2048);
    if spec.has_bias {
        writeln!(
            out,
            "module @ff_conv_transpose1d_f32 {{
  func.func public @main(
    %x: tensor<{b}x{ic}x{il}xf32>,
    %w: tensor<{ic}x{oc_g}x{k}xf32>,
    %b: tensor<{oc}xf32>
  ) -> tensor<{b}x{oc}x{out_len}xf32> {{"
        )?;
        push_conv_transpose1d_f32(&mut out, "y", "%x", "%w", Some("%b"), spec)?;
    } else {
        writeln!(
            out,
            "module @ff_conv_transpose1d_f32 {{
  func.func public @main(
    %x: tensor<{b}x{ic}x{il}xf32>,
    %w: tensor<{ic}x{oc_g}x{k}xf32>
  ) -> tensor<{b}x{oc}x{out_len}xf32> {{"
        )?;
        push_conv_transpose1d_f32(&mut out, "y", "%x", "%w", None, spec)?;
    }
    writeln!(
        out,
        "    func.return %y : tensor<{b}x{oc}x{out_len}xf32>
  }}
}}"
    )?;
    Ok(out)
}

/// Appends 1D replicate padding along axis 2 of `[B, C, L]` F32, assigning `%{prefix}`.
pub fn push_replicate_pad1d_f32(
    out: &mut String,
    prefix: &str,
    input: &str,
    (b, c, len): (usize, usize, usize),
    (pad_left, pad_right): (usize, usize),
) -> Result<usize> {
    ensure!(b > 0 && c > 0 && len > 0, "replicate_pad1d dims invalid");
    let out_len = len + pad_left + pad_right;
    if pad_left == 0 && pad_right == 0 {
        writeln!(
            out,
            "    %{prefix} = stablehlo.reshape {input} : (tensor<{b}x{c}x{len}xf32>) -> tensor<{b}x{c}x{len}xf32>"
        )?;
        return Ok(out_len);
    }
    let mut parts: Vec<String> = Vec::with_capacity(3);
    let mut types: Vec<String> = Vec::with_capacity(3);
    if pad_left > 0 {
        writeln!(
            out,
            "    %{prefix}_l0 = \"stablehlo.slice\"({input}) {{start_indices = array<i64: 0, 0, 0>, limit_indices = array<i64: {b}, {c}, 1>, strides = array<i64: 1, 1, 1>}} : (tensor<{b}x{c}x{len}xf32>) -> tensor<{b}x{c}x1xf32>
    %{prefix}_l2 = stablehlo.reshape %{prefix}_l0 : (tensor<{b}x{c}x1xf32>) -> tensor<{b}x{c}xf32>
    %{prefix}_lp = stablehlo.broadcast_in_dim %{prefix}_l2, dims = [0, 1] : (tensor<{b}x{c}xf32>) -> tensor<{b}x{c}x{pad_left}xf32>"
        )?;
        parts.push(format!("%{prefix}_lp"));
        types.push(format!("tensor<{b}x{c}x{pad_left}xf32>"));
    }
    parts.push(input.to_owned());
    types.push(format!("tensor<{b}x{c}x{len}xf32>"));
    if pad_right > 0 {
        let last = len - 1;
        writeln!(
            out,
            "    %{prefix}_r0 = \"stablehlo.slice\"({input}) {{start_indices = array<i64: 0, 0, {last}>, limit_indices = array<i64: {b}, {c}, {len}>, strides = array<i64: 1, 1, 1>}} : (tensor<{b}x{c}x{len}xf32>) -> tensor<{b}x{c}x1xf32>
    %{prefix}_r2 = stablehlo.reshape %{prefix}_r0 : (tensor<{b}x{c}x1xf32>) -> tensor<{b}x{c}xf32>
    %{prefix}_rp = stablehlo.broadcast_in_dim %{prefix}_r2, dims = [0, 1] : (tensor<{b}x{c}xf32>) -> tensor<{b}x{c}x{pad_right}xf32>"
        )?;
        parts.push(format!("%{prefix}_rp"));
        types.push(format!("tensor<{b}x{c}x{pad_right}xf32>"));
    }
    writeln!(
        out,
        "    %{prefix} = \"stablehlo.concatenate\"({}) {{dimension = 2 : i64}} : ({}) -> tensor<{b}x{c}x{out_len}xf32>",
        parts.join(", "),
        types.join(", "),
    )?;
    Ok(out_len)
}

/// Emits standalone elementwise F32 `stablehlo.sine` on `[B, C, L]`.
pub fn emit_sine_f32(batch: usize, channels: usize, len: usize) -> Result<String> {
    ensure!(
        batch > 0 && channels > 0 && len > 0,
        "sine dims must be positive"
    );
    Ok(format!(
        "\
module @ff_sine_f32 {{
  func.func public @main(
    %x: tensor<{batch}x{channels}x{len}xf32>
  ) -> tensor<{batch}x{channels}x{len}xf32> {{
    %y = stablehlo.sine %x : tensor<{batch}x{channels}x{len}xf32>
    func.return %y : tensor<{batch}x{channels}x{len}xf32>
  }}
}}
"
    ))
}

/// Appends F32 `SnakeBeta`: `x + (exp(beta) + 1e-9)^-1 * sin(exp(alpha) * x)^2`, assigning `%{prefix}`.
pub fn push_snake_beta_f32(
    out: &mut String,
    prefix: &str,
    input: &str,
    (alpha, beta): (&str, &str),
    (b, c, len): (usize, usize, usize),
) -> Result<()> {
    let eps_hex = f32_hex(1e-9_f32);
    let one_hex = f32_hex(1.0_f32);
    writeln!(
        out,
        "    %{prefix}_ea = stablehlo.exponential {alpha} : tensor<{c}xf32>
    %{prefix}_eb = stablehlo.exponential {beta} : tensor<{c}xf32>
    %{prefix}_eps_s = stablehlo.constant dense<{eps_hex}> : tensor<f32>
    %{prefix}_eps = stablehlo.broadcast_in_dim %{prefix}_eps_s, dims = [] : (tensor<f32>) -> tensor<{c}xf32>
    %{prefix}_one_s = stablehlo.constant dense<{one_hex}> : tensor<f32>
    %{prefix}_one = stablehlo.broadcast_in_dim %{prefix}_one_s, dims = [] : (tensor<f32>) -> tensor<{c}xf32>
    %{prefix}_den = stablehlo.add %{prefix}_eb, %{prefix}_eps : tensor<{c}xf32>
    %{prefix}_inv = stablehlo.divide %{prefix}_one, %{prefix}_den : tensor<{c}xf32>
    %{prefix}_ea_b = stablehlo.broadcast_in_dim %{prefix}_ea, dims = [1] : (tensor<{c}xf32>) -> tensor<{b}x{c}x{len}xf32>
    %{prefix}_inv_b = stablehlo.broadcast_in_dim %{prefix}_inv, dims = [1] : (tensor<{c}xf32>) -> tensor<{b}x{c}x{len}xf32>
    %{prefix}_ax = stablehlo.multiply %{prefix}_ea_b, {input} : tensor<{b}x{c}x{len}xf32>
    %{prefix}_sin = stablehlo.sine %{prefix}_ax : tensor<{b}x{c}x{len}xf32>
    %{prefix}_sin2 = stablehlo.multiply %{prefix}_sin, %{prefix}_sin : tensor<{b}x{c}x{len}xf32>
    %{prefix}_term = stablehlo.multiply %{prefix}_inv_b, %{prefix}_sin2 : tensor<{b}x{c}x{len}xf32>
    %{prefix} = stablehlo.add {input}, %{prefix}_term : tensor<{b}x{c}x{len}xf32>"
    )?;
    Ok(())
}

/// Emits a standalone F32 `SnakeBeta` module (`[B, C, L]`, `alpha [C]`, `beta [C]`).
pub fn emit_snake_beta_f32(batch: usize, channels: usize, len: usize) -> Result<String> {
    ensure!(
        batch > 0 && channels > 0 && len > 0,
        "snake_beta dims invalid"
    );
    let mut out = String::with_capacity(2048);
    writeln!(
        out,
        "module @ff_snake_beta_f32 {{
  func.func public @main(
    %x: tensor<{batch}x{channels}x{len}xf32>,
    %alpha: tensor<{channels}xf32>,
    %beta: tensor<{channels}xf32>
  ) -> tensor<{batch}x{channels}x{len}xf32> {{"
    )?;
    push_snake_beta_f32(
        &mut out,
        "y",
        "%x",
        ("%alpha", "%beta"),
        (batch, channels, len),
    )?;
    writeln!(
        out,
        "    func.return %y : tensor<{batch}x{channels}x{len}xf32>
  }}
}}"
    )?;
    Ok(out)
}

/// Appends F32 clamp `[lo, hi]` on `[B, C, L]`, assigning `%{prefix}`.
pub fn push_clamp_f32(
    out: &mut String,
    prefix: &str,
    input: &str,
    (b, c, len): (usize, usize, usize),
    (lo, hi): (f32, f32),
) -> Result<()> {
    let lo_hex = f32_hex(lo);
    let hi_hex = f32_hex(hi);
    writeln!(
        out,
        "    %{prefix}_lo_s = stablehlo.constant dense<{lo_hex}> : tensor<f32>
    %{prefix}_lo = stablehlo.broadcast_in_dim %{prefix}_lo_s, dims = [] : (tensor<f32>) -> tensor<{b}x{c}x{len}xf32>
    %{prefix}_hi_s = stablehlo.constant dense<{hi_hex}> : tensor<f32>
    %{prefix}_hi = stablehlo.broadcast_in_dim %{prefix}_hi_s, dims = [] : (tensor<f32>) -> tensor<{b}x{c}x{len}xf32>
    %{prefix}_c0 = stablehlo.maximum {input}, %{prefix}_lo : tensor<{b}x{c}x{len}xf32>
    %{prefix} = stablehlo.minimum %{prefix}_c0, %{prefix}_hi : tensor<{b}x{c}x{len}xf32>"
    )?;
    Ok(())
}

/// Appends BigVGAN F32 `Activation1d`: `UpSample1d(2, 12) -> SnakeBeta -> DownSample1d(2, 12)`.
pub fn push_activation1d_f32(
    out: &mut String,
    prefix: &str,
    input: &str,
    (alpha, beta, up_filt, dn_filt): (&str, &str, &str, &str),
    (b, c, len): (usize, usize, usize),
    #[cfg(test)] alias_free: bool,
) -> Result<()> {
    #[cfg(test)]
    if !alias_free {
        return push_snake_beta_f32(out, prefix, input, (alpha, beta), (b, c, len));
    }
    let pad_up_len =
        push_replicate_pad1d_f32(out, &format!("{prefix}_upad"), input, (b, c, len), (5, 5))?;
    let two_len = 2 * len;
    let two_hex = f32_hex(2.0_f32);
    // 12-tap polyphase F32 VPU FIR equivalent to `2 * ConvTranspose1d(s=2, k=12, rev=true)[15..15+2L]`:
    // even[t] = sum_{m=0..6} u[t + 2 + m] * (2 * f[11 - 2*m]),
    // odd[t]  = sum_{m=0..6} u[t + 3 + m] * (2 * f[10 - 2*m]).
    writeln!(
        out,
        "    %{prefix}_two_s = stablehlo.constant dense<{two_hex}> : tensor<f32>
    %{prefix}_two_f = stablehlo.broadcast_in_dim %{prefix}_two_s, dims = [] : (tensor<f32>) -> tensor<12xf32>
    %{prefix}_uf2 = stablehlo.multiply {up_filt}, %{prefix}_two_f : tensor<12xf32>"
    )?;
    for phase in 0..2usize {
        let pname = if phase == 0 { "even" } else { "odd" };
        let base_off = 2 + phase;
        let mut acc = String::new();
        for m in 0..6usize {
            let u_start = base_off + m;
            let u_end = u_start + len;
            let tap = 11 - phase - 2 * m;
            let tap_end = tap + 1;
            let term = format!("%{prefix}_{pname}_t{m}");
            writeln!(
                out,
                "    %{prefix}_{pname}_u{m} = \"stablehlo.slice\"(%{prefix}_upad) {{start_indices = array<i64: 0, 0, {u_start}>, limit_indices = array<i64: {b}, {c}, {u_end}>, strides = array<i64: 1, 1, 1>}} : (tensor<{b}x{c}x{pad_up_len}xf32>) -> tensor<{b}x{c}x{len}xf32>
    %{prefix}_{pname}_c{m}_1 = \"stablehlo.slice\"(%{prefix}_uf2) {{start_indices = array<i64: {tap}>, limit_indices = array<i64: {tap_end}>, strides = array<i64: 1>}} : (tensor<12xf32>) -> tensor<1xf32>
    %{prefix}_{pname}_c{m}_s = stablehlo.reshape %{prefix}_{pname}_c{m}_1 : (tensor<1xf32>) -> tensor<f32>
    %{prefix}_{pname}_c{m} = stablehlo.broadcast_in_dim %{prefix}_{pname}_c{m}_s, dims = [] : (tensor<f32>) -> tensor<{b}x{c}x{len}xf32>
    {term} = stablehlo.multiply %{prefix}_{pname}_u{m}, %{prefix}_{pname}_c{m} : tensor<{b}x{c}x{len}xf32>"
            )?;
            if m == 0 {
                acc = term;
            } else {
                let next_acc = format!("%{prefix}_{pname}_a{m}");
                writeln!(
                    out,
                    "    {next_acc} = stablehlo.add {acc}, {term} : tensor<{b}x{c}x{len}xf32>"
                )?;
                acc = next_acc;
            }
        }
        writeln!(
            out,
            "    %{prefix}_{pname} = stablehlo.reshape {acc} : (tensor<{b}x{c}x{len}xf32>) -> tensor<{b}x{c}x{len}x1xf32>"
        )?;
    }
    writeln!(
        out,
        "    %{prefix}_up_pair = \"stablehlo.concatenate\"(%{prefix}_even, %{prefix}_odd) {{dimension = 3 : i64}} : (tensor<{b}x{c}x{len}x1xf32>, tensor<{b}x{c}x{len}x1xf32>) -> tensor<{b}x{c}x{len}x2xf32>
    %{prefix}_up = stablehlo.reshape %{prefix}_up_pair : (tensor<{b}x{c}x{len}x2xf32>) -> tensor<{b}x{c}x{two_len}xf32>"
    )?;
    push_snake_beta_f32(
        out,
        &format!("{prefix}_snk"),
        &format!("%{prefix}_up"),
        (alpha, beta),
        (b, c, two_len),
    )?;
    let pad_dn_len = push_replicate_pad1d_f32(
        out,
        &format!("{prefix}_dpad"),
        &format!("%{prefix}_snk"),
        (b, c, two_len),
        (5, 6),
    )?;
    // 12-tap stride-2 F32 VPU FIR equivalent to `Conv1d(s=2, k=12)` on `dpad[B, C, 2L+11]`.
    let mut dn_acc = String::new();
    for k in 0..12usize {
        let d_end = k + two_len;
        let k_end = k + 1;
        let term = format!("%{prefix}_dn_t{k}");
        writeln!(
            out,
            "    %{prefix}_dn_x{k} = \"stablehlo.slice\"(%{prefix}_dpad) {{start_indices = array<i64: 0, 0, {k}>, limit_indices = array<i64: {b}, {c}, {d_end}>, strides = array<i64: 1, 1, 2>}} : (tensor<{b}x{c}x{pad_dn_len}xf32>) -> tensor<{b}x{c}x{len}xf32>
    %{prefix}_dn_c{k}_1 = \"stablehlo.slice\"({dn_filt}) {{start_indices = array<i64: {k}>, limit_indices = array<i64: {k_end}>, strides = array<i64: 1>}} : (tensor<12xf32>) -> tensor<1xf32>
    %{prefix}_dn_c{k}_s = stablehlo.reshape %{prefix}_dn_c{k}_1 : (tensor<1xf32>) -> tensor<f32>
    %{prefix}_dn_c{k} = stablehlo.broadcast_in_dim %{prefix}_dn_c{k}_s, dims = [] : (tensor<f32>) -> tensor<{b}x{c}x{len}xf32>
    {term} = stablehlo.multiply %{prefix}_dn_x{k}, %{prefix}_dn_c{k} : tensor<{b}x{c}x{len}xf32>"
        )?;
        if k == 0 {
            dn_acc = term;
        } else {
            let next_acc = if k == 11 {
                format!("%{prefix}")
            } else {
                format!("%{prefix}_dn_a{k}")
            };
            writeln!(
                out,
                "    {next_acc} = stablehlo.add {dn_acc}, {term} : tensor<{b}x{c}x{len}xf32>"
            )?;
            dn_acc = next_acc;
        }
    }
    Ok(())
}

/// Emits a standalone F32 `Activation1d` module (`[B, C, L]`, `alpha [C]`, `beta [C]`, `up_f [12]`, `dn_f [12]`).
#[cfg(test)]
pub(crate) fn emit_activation1d_f32(
    batch: usize,
    channels: usize,
    len: usize,
    alias_free: bool,
) -> Result<String> {
    ensure!(
        batch > 0 && channels > 0 && len > 0,
        "activation1d dims invalid"
    );
    let mut out = String::with_capacity(4096);
    writeln!(
        out,
        "module @ff_activation1d_f32 {{
  func.func public @main(
    %x: tensor<{batch}x{channels}x{len}xf32>,
    %alpha: tensor<{channels}xf32>,
    %beta: tensor<{channels}xf32>,
    %up_f: tensor<12xf32>,
    %dn_f: tensor<12xf32>
  ) -> tensor<{batch}x{channels}x{len}xf32> {{"
    )?;
    push_activation1d_f32(
        &mut out,
        "y",
        "%x",
        ("%alpha", "%beta", "%up_f", "%dn_f"),
        (batch, channels, len),
        alias_free,
    )?;
    writeln!(
        out,
        "    func.return %y : tensor<{batch}x{channels}x{len}xf32>
  }}
}}"
    )?;
    Ok(out)
}

/// Emits BigVGAN Audio VAE pre-stage: `dec_in_proj (k=1)` -> `conv_pre (k=7, pad=3)`, all F32 `HIGHEST`.
pub fn emit_h3_audio_vae_pre(
    batch: usize,
    in_ch: usize,
    hidden_ch: usize,
    init_ch: usize,
    in_len: usize,
) -> Result<String> {
    let mut out = String::with_capacity(2048);
    writeln!(
        out,
        "module @ff_h3_audio_vae_pre {{
  func.func public @main(
    %x: tensor<{batch}x{in_ch}x{in_len}xf32>,
    %w_in: tensor<{hidden_ch}x{in_ch}x1xf32>,
    %b_in: tensor<{hidden_ch}xf32>,
    %w_pre: tensor<{init_ch}x{hidden_ch}x7xf32>,
    %b_pre: tensor<{init_ch}xf32>
  ) -> tensor<{batch}x{init_ch}x{in_len}xf32> {{"
    )?;
    let l1 = push_conv1d_f32(
        &mut out,
        "proj",
        "%x",
        "%w_in",
        Some("%b_in"),
        &Conv1dHloSpec {
            batch,
            in_ch,
            out_ch: hidden_ch,
            in_len,
            kernel: 1,
            stride: 1,
            pad_left: 0,
            pad_right: 0,
            dilation: 1,
            groups: 1,
            has_bias: true,
        },
    )?;
    let l2 = push_conv1d_f32(
        &mut out,
        "pre",
        "%proj",
        "%w_pre",
        Some("%b_pre"),
        &Conv1dHloSpec {
            batch,
            in_ch: hidden_ch,
            out_ch: init_ch,
            in_len: l1,
            kernel: 7,
            stride: 1,
            pad_left: 3,
            pad_right: 3,
            dilation: 1,
            groups: 1,
            has_bias: true,
        },
    )?;
    ensure!(l2 == in_len, "audio_vae_pre output len {l2} != {in_len}");
    writeln!(
        out,
        "    func.return %pre : tensor<{batch}x{init_ch}x{in_len}xf32>
  }}
}}"
    )?;
    Ok(out)
}

/// Emits one BigVGAN Audio VAE level: `ConvTranspose1d` + 3 parallel `AMPBlock1` branches averaged `/ 3.0`.
/// Arguments: `%x`, `%up_w`, `%up_b`, then for each branch `r in 0..3`: 6 `(w, b)` conv pairs plus stacked
/// `alpha [6, C]`, `beta [6, C]`, `up_f [6, 12]`, `dn_f [6, 12]` (`51` arguments total).
pub fn emit_h3_audio_vae_level(spec: &AudioVaeLevelHloSpec) -> Result<String> {
    ensure!(
        spec.up_kernel >= spec.up_stride && (spec.up_kernel - spec.up_stride).is_multiple_of(2),
        "audio_vae_level up_kernel/stride mismatch: {spec:?}"
    );
    let up_pad = (spec.up_kernel - spec.up_stride) / 2;
    let up_spec = ConvTranspose1dHloSpec {
        batch: spec.batch,
        in_ch: spec.in_ch,
        out_ch: spec.out_ch,
        in_len: spec.in_len,
        kernel: spec.up_kernel,
        stride: spec.up_stride,
        pad: up_pad,
        groups: 1,
        has_bias: true,
        reverse_kernel: true,
    };
    let (_, out_len) = up_spec.geometry()?;
    let b = spec.batch;
    let ic = spec.in_ch;
    let oc = spec.out_ch;
    let il = spec.in_len;
    let uk = spec.up_kernel;
    let mut out = String::with_capacity(65_536);
    writeln!(
        out,
        "module @ff_h3_audio_vae_level {{
  func.func public @main(
    %x: tensor<{b}x{ic}x{il}xf32>,
    %up_w: tensor<{ic}x{oc}x{uk}xf32>,
    %up_b: tensor<{oc}xf32>,"
    )?;
    for r in 0..3 {
        let rk = spec.resblock_kernels[r];
        for j in 0..3 {
            writeln!(
                out,
                "    %r{r}_c1_{j}_w: tensor<{oc}x{oc}x{rk}xf32>,
    %r{r}_c1_{j}_b: tensor<{oc}xf32>,
    %r{r}_c2_{j}_w: tensor<{oc}x{oc}x{rk}xf32>,
    %r{r}_c2_{j}_b: tensor<{oc}xf32>,"
            )?;
        }
        let comma = if r + 1 < 3 { "," } else { "" };
        writeln!(
            out,
            "    %r{r}_alpha: tensor<6x{oc}xf32>,
    %r{r}_beta: tensor<6x{oc}xf32>,
    %r{r}_up_f: tensor<6x12xf32>,
    %r{r}_dn_f: tensor<6x12xf32>{comma}"
        )?;
    }
    writeln!(out, "  ) -> tensor<{b}x{oc}x{out_len}xf32> {{")?;

    push_conv_transpose1d_f32(&mut out, "up", "%x", "%up_w", Some("%up_b"), &up_spec)?;
    for r in 0..3 {
        let rk = spec.resblock_kernels[r];
        ensure!(
            rk > 0 && !rk.is_multiple_of(2),
            "resblock kernel {rk} must be odd"
        );
        let mut cur = "%up".to_owned();
        for j in 0..3 {
            let d = spec.resblock_dilations[j];
            let p1 = (rk * d - d) / 2;
            let p2 = (rk - 1) / 2;
            let a1 = 2 * j;
            let a2 = 2 * j + 1;
            for idx in [a1, a2] {
                let next = idx + 1;
                writeln!(
                    out,
                    "    %r{r}_a{idx}_s = \"stablehlo.slice\"(%r{r}_alpha) {{start_indices = array<i64: {idx}, 0>, limit_indices = array<i64: {next}, {oc}>, strides = array<i64: 1, 1>}} : (tensor<6x{oc}xf32>) -> tensor<1x{oc}xf32>
    %r{r}_a{idx} = stablehlo.reshape %r{r}_a{idx}_s : (tensor<1x{oc}xf32>) -> tensor<{oc}xf32>
    %r{r}_b{idx}_s = \"stablehlo.slice\"(%r{r}_beta) {{start_indices = array<i64: {idx}, 0>, limit_indices = array<i64: {next}, {oc}>, strides = array<i64: 1, 1>}} : (tensor<6x{oc}xf32>) -> tensor<1x{oc}xf32>
    %r{r}_b{idx} = stablehlo.reshape %r{r}_b{idx}_s : (tensor<1x{oc}xf32>) -> tensor<{oc}xf32>
    %r{r}_uf{idx}_s = \"stablehlo.slice\"(%r{r}_up_f) {{start_indices = array<i64: {idx}, 0>, limit_indices = array<i64: {next}, 12>, strides = array<i64: 1, 1>}} : (tensor<6x12xf32>) -> tensor<1x12xf32>
    %r{r}_uf{idx} = stablehlo.reshape %r{r}_uf{idx}_s : (tensor<1x12xf32>) -> tensor<12xf32>
    %r{r}_df{idx}_s = \"stablehlo.slice\"(%r{r}_dn_f) {{start_indices = array<i64: {idx}, 0>, limit_indices = array<i64: {next}, 12>, strides = array<i64: 1, 1>}} : (tensor<6x12xf32>) -> tensor<1x12xf32>
    %r{r}_df{idx} = stablehlo.reshape %r{r}_df{idx}_s : (tensor<1x12xf32>) -> tensor<12xf32>"
                )?;
            }
            let act1 = format!("r{r}_j{j}_act1");
            push_activation1d_f32(
                &mut out,
                &act1,
                &cur,
                (
                    &format!("%r{r}_a{a1}"),
                    &format!("%r{r}_b{a1}"),
                    &format!("%r{r}_uf{a1}"),
                    &format!("%r{r}_df{a1}"),
                ),
                (b, oc, out_len),
                #[cfg(test)]
                spec.alias_free,
            )?;
            let c1 = format!("r{r}_j{j}_c1");
            push_conv1d_f32(
                &mut out,
                &c1,
                &format!("%{act1}"),
                &format!("%r{r}_c1_{j}_w"),
                Some(&format!("%r{r}_c1_{j}_b")),
                &Conv1dHloSpec {
                    batch: b,
                    in_ch: oc,
                    out_ch: oc,
                    in_len: out_len,
                    kernel: rk,
                    stride: 1,
                    pad_left: p1,
                    pad_right: p1,
                    dilation: d,
                    groups: 1,
                    has_bias: true,
                },
            )?;
            let act2 = format!("r{r}_j{j}_act2");
            push_activation1d_f32(
                &mut out,
                &act2,
                &format!("%{c1}"),
                (
                    &format!("%r{r}_a{a2}"),
                    &format!("%r{r}_b{a2}"),
                    &format!("%r{r}_uf{a2}"),
                    &format!("%r{r}_df{a2}"),
                ),
                (b, oc, out_len),
                #[cfg(test)]
                spec.alias_free,
            )?;
            let c2 = format!("r{r}_j{j}_c2");
            push_conv1d_f32(
                &mut out,
                &c2,
                &format!("%{act2}"),
                &format!("%r{r}_c2_{j}_w"),
                Some(&format!("%r{r}_c2_{j}_b")),
                &Conv1dHloSpec {
                    batch: b,
                    in_ch: oc,
                    out_ch: oc,
                    in_len: out_len,
                    kernel: rk,
                    stride: 1,
                    pad_left: p2,
                    pad_right: p2,
                    dilation: 1,
                    groups: 1,
                    has_bias: true,
                },
            )?;
            let next_cur = format!("%r{r}_j{j}_out");
            writeln!(
                out,
                "    {next_cur} = stablehlo.add {cur}, %{c2} : tensor<{b}x{oc}x{out_len}xf32>"
            )?;
            cur = next_cur;
        }
    }
    let inv3_hex = f32_hex(1.0_f32 / 3.0_f32);
    writeln!(
        out,
        "    %sum01 = stablehlo.add %r0_j2_out, %r1_j2_out : tensor<{b}x{oc}x{out_len}xf32>
    %sum012 = stablehlo.add %sum01, %r2_j2_out : tensor<{b}x{oc}x{out_len}xf32>
    %inv3_s = stablehlo.constant dense<{inv3_hex}> : tensor<f32>
    %inv3 = stablehlo.broadcast_in_dim %inv3_s, dims = [] : (tensor<f32>) -> tensor<{b}x{oc}x{out_len}xf32>
    %out = stablehlo.multiply %sum012, %inv3 : tensor<{b}x{oc}x{out_len}xf32>
    func.return %out : tensor<{b}x{oc}x{out_len}xf32>
  }}
}}"
    )?;
    Ok(out)
}

/// Emits BigVGAN Audio VAE post-stage: `activation_post` -> `conv_post (k=7, pad=3, no bias)` -> `clamp[-1, 1]`.
pub fn emit_h3_audio_vae_post(batch: usize, channels: usize, len: usize) -> Result<String> {
    #[cfg(not(test))]
    {
        emit_h3_audio_vae_post_inner(batch, channels, len)
    }
    #[cfg(test)]
    {
        emit_h3_audio_vae_post_with_control(batch, channels, len, true)
    }
}

#[cfg(test)]
pub(crate) fn emit_h3_audio_vae_post_with_control(
    batch: usize,
    channels: usize,
    len: usize,
    alias_free: bool,
) -> Result<String> {
    emit_h3_audio_vae_post_inner(batch, channels, len, alias_free)
}

fn emit_h3_audio_vae_post_inner(
    batch: usize,
    channels: usize,
    len: usize,
    #[cfg(test)] alias_free: bool,
) -> Result<String> {
    ensure!(
        batch > 0 && channels > 0 && len > 0,
        "audio_vae_post dims invalid"
    );
    let mut out = String::with_capacity(4096);
    writeln!(
        out,
        "module @ff_h3_audio_vae_post {{
  func.func public @main(
    %x: tensor<{batch}x{channels}x{len}xf32>,
    %alpha: tensor<{channels}xf32>,
    %beta: tensor<{channels}xf32>,
    %up_f: tensor<12xf32>,
    %dn_f: tensor<12xf32>,
    %w_post: tensor<1x{channels}x7xf32>
  ) -> tensor<{batch}x{len}xf32> {{"
    )?;
    push_activation1d_f32(
        &mut out,
        "act",
        "%x",
        ("%alpha", "%beta", "%up_f", "%dn_f"),
        (batch, channels, len),
        #[cfg(test)]
        alias_free,
    )?;
    push_conv1d_f32(
        &mut out,
        "post",
        "%act",
        "%w_post",
        None,
        &Conv1dHloSpec {
            batch,
            in_ch: channels,
            out_ch: 1,
            in_len: len,
            kernel: 7,
            stride: 1,
            pad_left: 3,
            pad_right: 3,
            dilation: 1,
            groups: 1,
            has_bias: false,
        },
    )?;
    push_clamp_f32(&mut out, "clamped", "%post", (batch, 1, len), (-1.0, 1.0))?;
    writeln!(
        out,
        "    %out = stablehlo.reshape %clamped : (tensor<{batch}x1x{len}xf32>) -> tensor<{batch}x{len}xf32>
    func.return %out : tensor<{batch}x{len}xf32>
  }}
}}"
    )?;
    Ok(out)
}

/// Emits one MiniMax-H3 ViT VAE decoder block with head-chunked + Q-tiled exact full-key attention.
/// Same 18-argument interface as `emit_h3_image_vae_block`; score tile is `[B, head_chunk, q_tile, tokens]` F32.
pub fn emit_h3_vae_block_qtiled(
    spec: &VaeBlockHloSpec,
    head_chunk: usize,
    q_tile: usize,
) -> Result<String> {
    let b = spec.batch;
    let tok = spec.tokens;
    let d = spec.dim;
    let h = spec.heads;
    let hd = spec.head_dim;
    let f = spec.ffn;
    let rot = spec.rotary_dim;
    ensure!(
        b > 0 && tok > 0 && d > 0 && h > 0 && hd > 0 && f > 0 && d == h * hd,
        "vae_block_qtiled dims invalid: {spec:?}"
    );
    ensure!(
        rot > 0 && rot <= hd && rot.is_multiple_of(2),
        "vae_block_qtiled rotary_dim {rot} invalid for head_dim {hd}"
    );
    ensure!(
        spec.norm_eps.is_finite() && spec.norm_eps > 0.0,
        "vae_block_qtiled norm_eps invalid: {}",
        spec.norm_eps
    );
    ensure!(
        head_chunk > 0 && h.is_multiple_of(head_chunk),
        "vae_block_qtiled head_chunk {head_chunk} must divide heads {h}"
    );
    ensure!(
        q_tile > 0 && q_tile < tok,
        "vae_block_qtiled q_tile {q_tile} must satisfy 0 < q_tile < tokens ({tok})"
    );
    let groups = h / head_chunk;
    let q_tiles = tok.div_ceil(q_tile);
    let tok_pad = q_tiles * q_tile;
    let pad_rows = tok_pad - tok;
    let f2 = 2 * f;
    let half = rot / 2;
    let pass = hd - rot;
    let scale_hex = f32_hex(1.0_f32 / (hd as f32).sqrt());

    let mut out = String::with_capacity(20_480);
    writeln!(
        out,
        "module @ff_h3_vae_block_qtiled {{
  func.func public @main(
    %x: tensor<{b}x{tok}x{d}xf32>,
    %rotary: tensor<{tok}x{rot}xbf16>,
    %norm1_w: tensor<{d}xf32>,
    %wq: tensor<{d}x{d}xbf16>,
    %bq: tensor<{d}xbf16>,
    %wk: tensor<{d}x{d}xbf16>,
    %bk: tensor<{d}xbf16>,
    %wv: tensor<{d}x{d}xbf16>,
    %bv: tensor<{d}xbf16>,
    %wout: tensor<{d}x{d}xbf16>,
    %bout: tensor<{d}xbf16>,
    %scale1: tensor<{d}xf32>,
    %norm2_w: tensor<{d}xf32>,
    %wff0: tensor<{f2}x{d}xbf16>,
    %bff0: tensor<{f2}xbf16>,
    %wff2: tensor<{d}x{f}xbf16>,
    %bff2: tensor<{d}xbf16>,
    %scale2: tensor<{d}xf32>
  ) -> tensor<{b}x{tok}x{d}xf32> {{
    %f32_zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %bf16_zero = stablehlo.constant dense<0.000000e+00> : tensor<bf16>
    %c0 = stablehlo.constant dense<0> : tensor<i32>
    %c1 = stablehlo.constant dense<1> : tensor<i32>
    %c_qtiles = stablehlo.constant dense<{q_tiles}> : tensor<i32>
    %c_qtile = stablehlo.constant dense<{q_tile}> : tensor<i32>
    %scale_s = stablehlo.constant dense<{scale_hex}> : tensor<f32>
    %neg_inf = stablehlo.constant dense<0xFF800000> : tensor<f32>"
    )?;
    push_vae_rms_norm_f32_to_bf16(&mut out, "h1", "%x", "%norm1_w", (b, tok, d, spec.norm_eps))?;
    push_batched_biased_bf16_linear(&mut out, "q_2d", "%h1", ("%wq", "%bq"), (b, tok, d, d))?;
    push_batched_biased_bf16_linear(&mut out, "k_2d", "%h1", ("%wk", "%bk"), (b, tok, d, d))?;
    push_batched_biased_bf16_linear(&mut out, "v_2d", "%h1", ("%wv", "%bv"), (b, tok, d, d))?;
    writeln!(
        out,
        "    %q_4d = stablehlo.reshape %q_2d : (tensor<{b}x{tok}x{d}xbf16>) -> tensor<{b}x{tok}x{h}x{hd}xbf16>
    %k_4d = stablehlo.reshape %k_2d : (tensor<{b}x{tok}x{d}xbf16>) -> tensor<{b}x{tok}x{h}x{hd}xbf16>
    %v_4d = stablehlo.reshape %v_2d : (tensor<{b}x{tok}x{d}xbf16>) -> tensor<{b}x{tok}x{h}x{hd}xbf16>"
    )?;
    push_vae_qk_rms_norm_4d(&mut out, "qn", "%q_4d", (b, tok, h, hd, spec.norm_eps))?;
    push_vae_qk_rms_norm_4d(&mut out, "kn", "%k_4d", (b, tok, h, hd, spec.norm_eps))?;
    writeln!(
        out,
        "    %cos_2d = \"stablehlo.slice\"(%rotary) {{start_indices = array<i64: 0, 0>, limit_indices = array<i64: {tok}, {half}>, strides = array<i64: 1, 1>}} : (tensor<{tok}x{rot}xbf16>) -> tensor<{tok}x{half}xbf16>
    %sin_2d = \"stablehlo.slice\"(%rotary) {{start_indices = array<i64: 0, {half}>, limit_indices = array<i64: {tok}, {rot}>, strides = array<i64: 1, 1>}} : (tensor<{tok}x{rot}xbf16>) -> tensor<{tok}x{half}xbf16>
    %cos_b = stablehlo.broadcast_in_dim %cos_2d, dims = [1, 3] : (tensor<{tok}x{half}xbf16>) -> tensor<{b}x{tok}x{h}x{half}xbf16>
    %sin_b = stablehlo.broadcast_in_dim %sin_2d, dims = [1, 3] : (tensor<{tok}x{half}xbf16>) -> tensor<{b}x{tok}x{h}x{half}xbf16>"
    )?;
    push_rope_4d(&mut out, "q_rot", "%qn", (b, tok, h, hd), (rot, pass))?;
    push_rope_4d(&mut out, "k_rot", "%kn", (b, tok, h, hd), (rot, pass))?;
    writeln!(
        out,
        "    %qt = stablehlo.transpose %q_rot, dims = [0, 2, 1, 3] : (tensor<{b}x{tok}x{h}x{hd}xbf16>) -> tensor<{b}x{h}x{tok}x{hd}xbf16>
    %kt = stablehlo.transpose %k_rot, dims = [0, 2, 1, 3] : (tensor<{b}x{tok}x{h}x{hd}xbf16>) -> tensor<{b}x{h}x{tok}x{hd}xbf16>
    %vt = stablehlo.transpose %v_4d, dims = [0, 2, 1, 3] : (tensor<{b}x{tok}x{h}x{hd}xbf16>) -> tensor<{b}x{h}x{tok}x{hd}xbf16>"
    )?;
    let vae_q_loop = format!(
        "      %qacc_init = stablehlo.broadcast_in_dim %bf16_zero, dims = [] : (tensor<bf16>) -> tensor<{b}x{head_chunk}x{tok_pad}x{hd}xbf16>
      %q_while:2 = \"stablehlo.while\"(%c0, %qacc_init) ({{
      ^bb0(%qi: tensor<i32>, %qacc: tensor<{b}x{head_chunk}x{tok_pad}x{hd}xbf16>):
        %qcond = stablehlo.compare LT, %qi, %c_qtiles : (tensor<i32>, tensor<i32>) -> tensor<i1>
        stablehlo.return %qcond : tensor<i1>
      }}, {{
      ^bb0(%qi: tensor<i32>, %qacc: tensor<{b}x{head_chunk}x{tok_pad}x{hd}xbf16>):
        %q_off = stablehlo.multiply %qi, %c_qtile : tensor<i32>
        %q_sl = \"stablehlo.dynamic_slice\"(%q_grp, %c0, %c0, %q_off, %c0) {{slice_sizes = array<i64: {b}, {head_chunk}, {q_tile}, {hd}>}} : (tensor<{b}x{head_chunk}x{tok_pad}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<{b}x{head_chunk}x{q_tile}x{hd}xbf16>
        %qk = stablehlo.dot_general %q_sl, %k_grp, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3], precision = [DEFAULT, DEFAULT] : (tensor<{b}x{head_chunk}x{q_tile}x{hd}xbf16>, tensor<{b}x{head_chunk}x{tok}x{hd}xbf16>) -> tensor<{b}x{head_chunk}x{q_tile}x{tok}xf32>
        %scale_t = stablehlo.broadcast_in_dim %scale_s, dims = [] : (tensor<f32>) -> tensor<{b}x{head_chunk}x{q_tile}x{tok}xf32>
        %scores = stablehlo.multiply %qk, %scale_t : tensor<{b}x{head_chunk}x{q_tile}x{tok}xf32>
        %smax = \"stablehlo.reduce\"(%scores, %neg_inf) ({{
        ^bb0(%a: tensor<f32>, %c: tensor<f32>):
          %m = stablehlo.maximum %a, %c : tensor<f32>
          stablehlo.return %m : tensor<f32>
        }}) {{dimensions = array<i64: 3>}} : (tensor<{b}x{head_chunk}x{q_tile}x{tok}xf32>, tensor<f32>) -> tensor<{b}x{head_chunk}x{q_tile}xf32>
        %smax_b = stablehlo.broadcast_in_dim %smax, dims = [0, 1, 2] : (tensor<{b}x{head_chunk}x{q_tile}xf32>) -> tensor<{b}x{head_chunk}x{q_tile}x{tok}xf32>
        %shifted = stablehlo.subtract %scores, %smax_b : tensor<{b}x{head_chunk}x{q_tile}x{tok}xf32>
        %exp = stablehlo.exponential %shifted : tensor<{b}x{head_chunk}x{q_tile}x{tok}xf32>
        %esum = \"stablehlo.reduce\"(%exp, %f32_zero) ({{
        ^bb0(%a: tensor<f32>, %c: tensor<f32>):
          %s = stablehlo.add %a, %c : tensor<f32>
          stablehlo.return %s : tensor<f32>
        }}) {{dimensions = array<i64: 3>}} : (tensor<{b}x{head_chunk}x{q_tile}x{tok}xf32>, tensor<f32>) -> tensor<{b}x{head_chunk}x{q_tile}xf32>
        %esum_b = stablehlo.broadcast_in_dim %esum, dims = [0, 1, 2] : (tensor<{b}x{head_chunk}x{q_tile}xf32>) -> tensor<{b}x{head_chunk}x{q_tile}x{tok}xf32>
        %probs_f32 = stablehlo.divide %exp, %esum_b : tensor<{b}x{head_chunk}x{q_tile}x{tok}xf32>
        %probs = stablehlo.convert %probs_f32 : (tensor<{b}x{head_chunk}x{q_tile}x{tok}xf32>) -> tensor<{b}x{head_chunk}x{q_tile}x{tok}xbf16>
        %pv_f32 = stablehlo.dot_general %probs, %v_grp, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2], precision = [DEFAULT, DEFAULT] : (tensor<{b}x{head_chunk}x{q_tile}x{tok}xbf16>, tensor<{b}x{head_chunk}x{tok}x{hd}xbf16>) -> tensor<{b}x{head_chunk}x{q_tile}x{hd}xf32>
        %pv_bf16 = stablehlo.convert %pv_f32 : (tensor<{b}x{head_chunk}x{q_tile}x{hd}xf32>) -> tensor<{b}x{head_chunk}x{q_tile}x{hd}xbf16>
        %qacc_next = \"stablehlo.dynamic_update_slice\"(%qacc, %pv_bf16, %c0, %c0, %q_off, %c0) : (tensor<{b}x{head_chunk}x{tok_pad}x{hd}xbf16>, tensor<{b}x{head_chunk}x{q_tile}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<{b}x{head_chunk}x{tok_pad}x{hd}xbf16>
        %qi_next = stablehlo.add %qi, %c1 : tensor<i32>
        stablehlo.return %qi_next, %qacc_next : tensor<i32>, tensor<{b}x{head_chunk}x{tok_pad}x{hd}xbf16>
      }}) : (tensor<i32>, tensor<{b}x{head_chunk}x{tok_pad}x{hd}xbf16>) -> (tensor<i32>, tensor<{b}x{head_chunk}x{tok_pad}x{hd}xbf16>)"
    );
    if groups == 1 {
        if pad_rows > 0 {
            writeln!(
                out,
                "    %q_pad_zeros = stablehlo.broadcast_in_dim %bf16_zero, dims = [] : (tensor<bf16>) -> tensor<{b}x{h}x{pad_rows}x{hd}xbf16>
    %q_grp = \"stablehlo.concatenate\"(%qt, %q_pad_zeros) {{dimension = 2 : i64}} : (tensor<{b}x{h}x{tok}x{hd}xbf16>, tensor<{b}x{h}x{pad_rows}x{hd}xbf16>) -> tensor<{b}x{h}x{tok_pad}x{hd}xbf16>"
            )?;
        } else {
            writeln!(
                out,
                "    %q_grp = stablehlo.reshape %qt : (tensor<{b}x{h}x{tok}x{hd}xbf16>) -> tensor<{b}x{h}x{tok_pad}x{hd}xbf16>"
            )?;
        }
        writeln!(
            out,
            "    %k_grp = stablehlo.reshape %kt : (tensor<{b}x{h}x{tok}x{hd}xbf16>) -> tensor<{b}x{h}x{tok}x{hd}xbf16>
    %v_grp = stablehlo.reshape %vt : (tensor<{b}x{h}x{tok}x{hd}xbf16>) -> tensor<{b}x{h}x{tok}x{hd}xbf16>
{vae_q_loop}"
        )?;
        let attn_h_var = if pad_rows > 0 {
            writeln!(
                out,
                "    %q_valid = \"stablehlo.slice\"(%q_while#1) {{start_indices = array<i64: 0, 0, 0, 0>, limit_indices = array<i64: {b}, {h}, {tok}, {hd}>, strides = array<i64: 1, 1, 1, 1>}} : (tensor<{b}x{h}x{tok_pad}x{hd}xbf16>) -> tensor<{b}x{h}x{tok}x{hd}xbf16>"
            )?;
            "%q_valid"
        } else {
            "%q_while#1"
        };
        writeln!(
            out,
            "    %attn_t = stablehlo.transpose {attn_h_var}, dims = [0, 2, 1, 3] : (tensor<{b}x{h}x{tok}x{hd}xbf16>) -> tensor<{b}x{tok}x{h}x{hd}xbf16>
    %attn_flat = stablehlo.reshape %attn_t : (tensor<{b}x{tok}x{h}x{hd}xbf16>) -> tensor<{b}x{tok}x{d}xbf16>"
        )?;
    } else {
        writeln!(
            out,
            "    %qt_g = stablehlo.reshape %qt : (tensor<{b}x{h}x{tok}x{hd}xbf16>) -> tensor<{b}x{groups}x{head_chunk}x{tok}x{hd}xbf16>
    %kt_g = stablehlo.reshape %kt : (tensor<{b}x{h}x{tok}x{hd}xbf16>) -> tensor<{b}x{groups}x{head_chunk}x{tok}x{hd}xbf16>
    %vt_g = stablehlo.reshape %vt : (tensor<{b}x{h}x{tok}x{hd}xbf16>) -> tensor<{b}x{groups}x{head_chunk}x{tok}x{hd}xbf16>"
        )?;
        let q_src = if pad_rows > 0 {
            writeln!(
                out,
                "    %q_pad_zeros = stablehlo.broadcast_in_dim %bf16_zero, dims = [] : (tensor<bf16>) -> tensor<{b}x{groups}x{head_chunk}x{pad_rows}x{hd}xbf16>
    %qt_pad = \"stablehlo.concatenate\"(%qt_g, %q_pad_zeros) {{dimension = 3 : i64}} : (tensor<{b}x{groups}x{head_chunk}x{tok}x{hd}xbf16>, tensor<{b}x{groups}x{head_chunk}x{pad_rows}x{hd}xbf16>) -> tensor<{b}x{groups}x{head_chunk}x{tok_pad}x{hd}xbf16>"
            )?;
            "%qt_pad"
        } else {
            "%qt_g"
        };
        writeln!(
            out,
            "    %c_groups = stablehlo.constant dense<{groups}> : tensor<i32>
    %acc_init = stablehlo.broadcast_in_dim %bf16_zero, dims = [] : (tensor<bf16>) -> tensor<{b}x{groups}x{head_chunk}x{tok}x{hd}xbf16>
    %attn_while:2 = \"stablehlo.while\"(%c0, %acc_init) ({{
    ^bb0(%gi: tensor<i32>, %wacc: tensor<{b}x{groups}x{head_chunk}x{tok}x{hd}xbf16>):
      %cond = stablehlo.compare LT, %gi, %c_groups : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    }}, {{
    ^bb0(%gi: tensor<i32>, %wacc: tensor<{b}x{groups}x{head_chunk}x{tok}x{hd}xbf16>):
      %q_g5 = \"stablehlo.dynamic_slice\"({q_src}, %c0, %gi, %c0, %c0, %c0) {{slice_sizes = array<i64: {b}, 1, {head_chunk}, {tok_pad}, {hd}>}} : (tensor<{b}x{groups}x{head_chunk}x{tok_pad}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<{b}x1x{head_chunk}x{tok_pad}x{hd}xbf16>
      %k_g5 = \"stablehlo.dynamic_slice\"(%kt_g, %c0, %gi, %c0, %c0, %c0) {{slice_sizes = array<i64: {b}, 1, {head_chunk}, {tok}, {hd}>}} : (tensor<{b}x{groups}x{head_chunk}x{tok}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<{b}x1x{head_chunk}x{tok}x{hd}xbf16>
      %v_g5 = \"stablehlo.dynamic_slice\"(%vt_g, %c0, %gi, %c0, %c0, %c0) {{slice_sizes = array<i64: {b}, 1, {head_chunk}, {tok}, {hd}>}} : (tensor<{b}x{groups}x{head_chunk}x{tok}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<{b}x1x{head_chunk}x{tok}x{hd}xbf16>
      %q_grp = stablehlo.reshape %q_g5 : (tensor<{b}x1x{head_chunk}x{tok_pad}x{hd}xbf16>) -> tensor<{b}x{head_chunk}x{tok_pad}x{hd}xbf16>
      %k_grp = stablehlo.reshape %k_g5 : (tensor<{b}x1x{head_chunk}x{tok}x{hd}xbf16>) -> tensor<{b}x{head_chunk}x{tok}x{hd}xbf16>
      %v_grp = stablehlo.reshape %v_g5 : (tensor<{b}x1x{head_chunk}x{tok}x{hd}xbf16>) -> tensor<{b}x{head_chunk}x{tok}x{hd}xbf16>
{vae_q_loop}"
        )?;
        let trimmed = if pad_rows > 0 {
            writeln!(
                out,
                "      %q_valid = \"stablehlo.slice\"(%q_while#1) {{start_indices = array<i64: 0, 0, 0, 0>, limit_indices = array<i64: {b}, {head_chunk}, {tok}, {hd}>, strides = array<i64: 1, 1, 1, 1>}} : (tensor<{b}x{head_chunk}x{tok_pad}x{hd}xbf16>) -> tensor<{b}x{head_chunk}x{tok}x{hd}xbf16>"
            )?;
            "%q_valid"
        } else {
            "%q_while#1"
        };
        writeln!(
            out,
            "      %g_out = stablehlo.reshape {trimmed} : (tensor<{b}x{head_chunk}x{tok}x{hd}xbf16>) -> tensor<{b}x1x{head_chunk}x{tok}x{hd}xbf16>
      %wacc_next = \"stablehlo.dynamic_update_slice\"(%wacc, %g_out, %c0, %gi, %c0, %c0, %c0) : (tensor<{b}x{groups}x{head_chunk}x{tok}x{hd}xbf16>, tensor<{b}x1x{head_chunk}x{tok}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<{b}x{groups}x{head_chunk}x{tok}x{hd}xbf16>
      %gi_next = stablehlo.add %gi, %c1 : tensor<i32>
      stablehlo.return %gi_next, %wacc_next : tensor<i32>, tensor<{b}x{groups}x{head_chunk}x{tok}x{hd}xbf16>
    }}) : (tensor<i32>, tensor<{b}x{groups}x{head_chunk}x{tok}x{hd}xbf16>) -> (tensor<i32>, tensor<{b}x{groups}x{head_chunk}x{tok}x{hd}xbf16>)
    %attn_h = stablehlo.reshape %attn_while#1 : (tensor<{b}x{groups}x{head_chunk}x{tok}x{hd}xbf16>) -> tensor<{b}x{h}x{tok}x{hd}xbf16>
    %attn_t = stablehlo.transpose %attn_h, dims = [0, 2, 1, 3] : (tensor<{b}x{h}x{tok}x{hd}xbf16>) -> tensor<{b}x{tok}x{h}x{hd}xbf16>
    %attn_flat = stablehlo.reshape %attn_t : (tensor<{b}x{tok}x{h}x{hd}xbf16>) -> tensor<{b}x{tok}x{d}xbf16>"
        )?;
    }
    push_batched_biased_bf16_linear(
        &mut out,
        "aout",
        "%attn_flat",
        ("%wout", "%bout"),
        (b, tok, d, d),
    )?;
    writeln!(
        out,
        "    %aout_f32 = stablehlo.convert %aout : (tensor<{b}x{tok}x{d}xbf16>) -> tensor<{b}x{tok}x{d}xf32>
    %s1_b = stablehlo.broadcast_in_dim %scale1, dims = [2] : (tensor<{d}xf32>) -> tensor<{b}x{tok}x{d}xf32>
    %aout_s = stablehlo.multiply %aout_f32, %s1_b : tensor<{b}x{tok}x{d}xf32>
    %x_mid = stablehlo.add %x, %aout_s : tensor<{b}x{tok}x{d}xf32>"
    )?;
    push_vae_rms_norm_f32_to_bf16(
        &mut out,
        "h2",
        "%x_mid",
        "%norm2_w",
        (b, tok, d, spec.norm_eps),
    )?;
    push_batched_biased_bf16_linear(&mut out, "up", "%h2", ("%wff0", "%bff0"), (b, tok, d, f2))?;
    writeln!(
        out,
        "    %ff_val = \"stablehlo.slice\"(%up) {{start_indices = array<i64: 0, 0, 0>, limit_indices = array<i64: {b}, {tok}, {f}>, strides = array<i64: 1, 1, 1>}} : (tensor<{b}x{tok}x{f2}xbf16>) -> tensor<{b}x{tok}x{f}xbf16>
    %ff_gate = \"stablehlo.slice\"(%up) {{start_indices = array<i64: 0, 0, {f}>, limit_indices = array<i64: {b}, {tok}, {f2}>, strides = array<i64: 1, 1, 1>}} : (tensor<{b}x{tok}x{f2}xbf16>) -> tensor<{b}x{tok}x{f}xbf16>
    %ff_gate_f32 = stablehlo.convert %ff_gate : (tensor<{b}x{tok}x{f}xbf16>) -> tensor<{b}x{tok}x{f}xf32>
    %ff_sig_f32 = stablehlo.logistic %ff_gate_f32 : tensor<{b}x{tok}x{f}xf32>
    %ff_silu_f32 = stablehlo.multiply %ff_gate_f32, %ff_sig_f32 : tensor<{b}x{tok}x{f}xf32>
    %ff_silu = stablehlo.convert %ff_silu_f32 : (tensor<{b}x{tok}x{f}xf32>) -> tensor<{b}x{tok}x{f}xbf16>
    %ff_act = stablehlo.multiply %ff_val, %ff_silu : tensor<{b}x{tok}x{f}xbf16>"
    )?;
    push_batched_biased_bf16_linear(
        &mut out,
        "ff_out",
        "%ff_act",
        ("%wff2", "%bff2"),
        (b, tok, f, d),
    )?;
    writeln!(
        out,
        "    %ff_out_f32 = stablehlo.convert %ff_out : (tensor<{b}x{tok}x{d}xbf16>) -> tensor<{b}x{tok}x{d}xf32>
    %s2_b = stablehlo.broadcast_in_dim %scale2, dims = [2] : (tensor<{d}xf32>) -> tensor<{b}x{tok}x{d}xf32>
    %ff_out_s = stablehlo.multiply %ff_out_f32, %s2_b : tensor<{b}x{tok}x{d}xf32>
    %out = stablehlo.add %x_mid, %ff_out_s : tensor<{b}x{tok}x{d}xf32>
    func.return %out : tensor<{b}x{tok}x{d}xf32>
  }}
}}"
    )?;
    Ok(out)
}

#[cfg(test)]
mod track_b_ops_tests {
    use super::*;

    fn assert_all_convs_f32_highest(mlir: &str, expected: usize) {
        let mut count = 0usize;
        for line in mlir.lines() {
            if !line.contains("stablehlo.convolution(") {
                continue;
            }
            assert!(
                line.contains(
                    "precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]"
                ),
                "F32 conv1d missing HIGHEST precision: {line}"
            );
            count += 1;
        }
        assert_eq!(count, expected, "F32 conv1d count mismatch");
    }

    #[test]
    fn emits_1d_conv_transpose_sine_and_bigvgan_hlo() -> Result<()> {
        let c_d5 = emit_conv1d_f32(&Conv1dHloSpec {
            batch: 2,
            in_ch: 16,
            out_ch: 16,
            in_len: 61,
            kernel: 11,
            stride: 1,
            pad_left: 25,
            pad_right: 25,
            dilation: 5,
            groups: 1,
            has_bias: true,
        })?;
        assert_all_convs_f32_highest(&c_d5, 1);
        assert!(c_d5.contains("rhs_dilate = [5]"));
        assert!(c_d5.contains("pad = [[25, 25]]"));
        assert!(c_d5.contains("-> tensor<2x16x61xf32>"));

        let c_dw = emit_conv1d_f32(&Conv1dHloSpec {
            batch: 2,
            in_ch: 16,
            out_ch: 16,
            in_len: 64,
            kernel: 12,
            stride: 2,
            pad_left: 0,
            pad_right: 0,
            dilation: 1,
            groups: 16,
            has_bias: false,
        })?;
        assert_all_convs_f32_highest(&c_dw, 1);
        assert!(c_dw.contains("feature_group_count = 16 : i64"));
        assert!(c_dw.contains("tensor<16x1x12xf32>"));

        let ct_s5 = emit_conv_transpose1d_f32(&ConvTranspose1dHloSpec {
            batch: 2,
            in_ch: 16,
            out_ch: 8,
            in_len: 19,
            kernel: 9,
            stride: 5,
            pad: 2,
            groups: 1,
            has_bias: true,
            reverse_kernel: true,
        })?;
        assert_all_convs_f32_highest(&ct_s5, 1);
        assert!(ct_s5.contains("\"stablehlo.reverse\""));
        assert!(ct_s5.contains("lhs_dilate = [5]"));
        assert!(ct_s5.contains("pad = [[6, 6]]"));
        assert!(ct_s5.contains("-> tensor<2x8x95xf32>"));

        let ct_norev = emit_conv_transpose1d_f32(&ConvTranspose1dHloSpec {
            batch: 2,
            in_ch: 16,
            out_ch: 8,
            in_len: 19,
            kernel: 9,
            stride: 5,
            pad: 2,
            groups: 1,
            has_bias: true,
            reverse_kernel: false,
        })?;
        assert!(!ct_norev.contains("\"stablehlo.reverse\""));

        let sin_mlir = emit_sine_f32(2, 16, 59)?;
        assert!(sin_mlir.contains("stablehlo.sine %x : tensor<2x16x59xf32>"));

        let act = emit_activation1d_f32(2, 16, 31, true)?;
        assert_all_convs_f32_highest(&act, 0);
        assert!(act.contains("stablehlo.sine"));
        assert!(act.contains("strides = array<i64: 1, 1, 2>"));
        let act_off = emit_activation1d_f32(2, 16, 31, false)?;
        assert_all_convs_f32_highest(&act_off, 0);
        assert!(act_off.contains("stablehlo.sine"));
        assert!(!act_off.contains("strides = array<i64: 1, 1, 2>"));

        let pre = emit_h3_audio_vae_pre(2, 32, 2048, 1024, 16)?;
        assert_all_convs_f32_highest(&pre, 2);
        assert!(pre.contains("-> tensor<2x1024x16xf32>"));

        let lvl = emit_h3_audio_vae_level(&AudioVaeLevelHloSpec {
            batch: 2,
            in_ch: 1024,
            out_ch: 512,
            in_len: 16,
            up_kernel: 9,
            up_stride: 5,
            resblock_kernels: [3, 7, 11],
            resblock_dilations: [1, 3, 5],
            alias_free: true,
        })?;
        // 1 upsample + 3 resblocks * 6 convs = 19 convs (Activation1d resampling lowered to 12-tap VPU FIR).
        assert_all_convs_f32_highest(&lvl, 19);
        assert!(lvl.contains("-> tensor<2x512x80xf32>"));

        let lvl_no_af = emit_h3_audio_vae_level(&AudioVaeLevelHloSpec {
            batch: 2,
            in_ch: 1024,
            out_ch: 512,
            in_len: 16,
            up_kernel: 9,
            up_stride: 5,
            resblock_kernels: [3, 7, 11],
            resblock_dilations: [1, 3, 5],
            alias_free: false,
        })?;
        assert_all_convs_f32_highest(&lvl_no_af, 19);

        let post = emit_h3_audio_vae_post(2, 8, 12800)?;
        // 1 conv_post (Activation1d resampling lowered to 12-tap VPU FIR).
        assert_all_convs_f32_highest(&post, 1);
        assert!(post.contains("stablehlo.maximum"));
        assert!(post.contains("stablehlo.minimum"));
        assert!(post.contains("-> tensor<2x12800xf32>"));
        Ok(())
    }

    #[test]
    fn emits_qtiled_3d_video_vae_block_and_slices_padded_q_rows() -> Result<()> {
        // Production 3D Video VAE tile: 7*16*16 + 4 + 1 = 1797 tokens, 32 heads x 64, rot 48.
        let spec = VaeBlockHloSpec {
            batch: 7,
            tokens: 1797,
            dim: 2048,
            heads: 32,
            head_dim: 64,
            ffn: 8192,
            rotary_dim: 48,
            norm_eps: 1e-5,
        };
        let mlir = emit_h3_vae_block_qtiled(&spec, 1, 256)?;
        assert!(mlir.contains("tensor<7x1x256x1797xf32>"));
        assert!(!mlir.contains("tensor<7x32x1797x1797xf32>"));
        assert!(mlir.contains("limit_indices = array<i64: 7, 1, 1797, 64>"));
        assert!(mlir.contains("-> tensor<7x1797x2048xf32>"));
        // Reject invalid head_chunk or q_tile >= tokens.
        assert!(emit_h3_vae_block_qtiled(&spec, 3, 256).is_err());
        assert!(emit_h3_vae_block_qtiled(&spec, 1, 1797).is_err());
        assert!(emit_h3_vae_block_qtiled(&spec, 1, 0).is_err());
        Ok(())
    }

    #[test]
    fn push_rms_norm_bf16_matches_exact_2d_and_3d_stablehlo() -> Result<()> {
        let mut ir2 = String::new();
        push_rms_norm_bf16(&mut ir2, ("n1", "%x", "%w"), &[17], 64, 1e-5)?;
        let inv64 = f32_hex(1.0f32 / 64.0);
        let eps5 = f32_hex(1e-5);
        assert!(ir2.contains("(tensor<17x64xbf16>) -> tensor<17x64xf32>"));
        assert!(ir2.contains(
            "{dimensions = array<i64: 1>} : (tensor<17x64xf32>, tensor<f32>) -> tensor<17xf32>"
        ));
        assert!(ir2.contains(&format!("dense<{inv64}>")));
        assert!(ir2.contains(&format!("dense<{eps5}>")));
        assert!(ir2.contains("%n1_rstd_b = stablehlo.broadcast_in_dim %n1_rstd, dims = [0] : (tensor<17xf32>) -> tensor<17x64xf32>"));
        assert!(ir2.contains("%n1_wb = stablehlo.broadcast_in_dim %n1_wf32, dims = [1] : (tensor<64xf32>) -> tensor<17x64xf32>"));
        assert!(ir2.contains(
            "%n1 = stablehlo.convert %n1_scaled : (tensor<17x64xf32>) -> tensor<17x64xbf16>"
        ));

        let mut ir3 = String::new();
        push_rms_norm_bf16(&mut ir3, ("qn", "%q_3d", "%qw"), &[17, 42], 128, 1e-6)?;
        assert!(ir3.contains("(tensor<17x42x128xbf16>) -> tensor<17x42x128xf32>"));
        assert!(ir3.contains("{dimensions = array<i64: 2>} : (tensor<17x42x128xf32>, tensor<f32>) -> tensor<17x42xf32>"));
        assert!(ir3.contains("%qn_rstd_b = stablehlo.broadcast_in_dim %qn_rstd, dims = [0, 1] : (tensor<17x42xf32>) -> tensor<17x42x128xf32>"));
        assert!(ir3.contains("%qn_wb = stablehlo.broadcast_in_dim %qn_wf32, dims = [2] : (tensor<128xf32>) -> tensor<17x42x128xf32>"));
        assert!(ir3.contains(
            "%qn = stablehlo.convert %qn_scaled : (tensor<17x42x128xf32>) -> tensor<17x42x128xbf16>"
        ));

        let mut bad = String::new();
        assert!(push_rms_norm_bf16(&mut bad, ("b", "%x", "%w"), &[], 64, 1e-5).is_err());
        assert!(push_rms_norm_bf16(&mut bad, ("b", "%x", "%w"), &[0], 64, 1e-5).is_err());
        assert!(push_rms_norm_bf16(&mut bad, ("b", "%x", "%w"), &[8], 0, 1e-5).is_err());
        assert!(push_rms_norm_bf16(&mut bad, ("b", "%x", "%w"), &[8], 64, 0.0).is_err());
        assert!(push_rms_norm_bf16(&mut bad, ("b", "%x", "%w"), &[8], 64, f32::NAN).is_err());
        Ok(())
    }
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
struct TiledSdpaSpec {
    rows: usize,
    kv_heads: usize,
    group: usize,
    head_dim: usize,
    kv_chunk: usize,
    q_tile: usize,
    k_tile: usize,
    causal: bool,
}

fn push_fused_qkv_bf16(
    out: &mut String,
    input: &str,
    (rows, hidden, width): (usize, usize, usize),
    lora: Option<usize>,
) -> Result<()> {
    let qkv_width = 3 * width;
    let width2 = 2 * width;
    match lora {
        None => {
            writeln!(
                out,
                "    %qkv_f32 = stablehlo.dot_general {input}, %wqkv, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{rows}x{hidden}xbf16>, tensor<{qkv_width}x{hidden}xbf16>) -> tensor<{rows}x{qkv_width}xf32>
    %qkv = stablehlo.convert %qkv_f32 : (tensor<{rows}x{qkv_width}xf32>) -> tensor<{rows}x{qkv_width}xbf16>
    %q_2d = \"stablehlo.slice\"(%qkv) {{start_indices = array<i64: 0, 0>, limit_indices = array<i64: {rows}, {width}>, strides = array<i64: 1, 1>}} : (tensor<{rows}x{qkv_width}xbf16>) -> tensor<{rows}x{width}xbf16>
    %k_2d = \"stablehlo.slice\"(%qkv) {{start_indices = array<i64: 0, {width}>, limit_indices = array<i64: {rows}, {width2}>, strides = array<i64: 1, 1>}} : (tensor<{rows}x{qkv_width}xbf16>) -> tensor<{rows}x{width}xbf16>
    %v_2d = \"stablehlo.slice\"(%qkv) {{start_indices = array<i64: 0, {width2}>, limit_indices = array<i64: {rows}, {qkv_width}>, strides = array<i64: 1, 1>}} : (tensor<{rows}x{qkv_width}xbf16>) -> tensor<{rows}x{width}xbf16>"
            )?;
        }
        Some(rank) => {
            let rank2 = 2 * rank;
            let rank3 = 3 * rank;
            writeln!(
                out,
                "    %qkv_base_f32 = stablehlo.dot_general {input}, %wqkv, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{rows}x{hidden}xbf16>, tensor<{qkv_width}x{hidden}xbf16>) -> tensor<{rows}x{qkv_width}xf32>
    %qkv_zf = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %qkv_is_z = stablehlo.compare EQ, %lora_scale_s, %qkv_zf, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
    %qkv_f32 = \"stablehlo.if\"(%qkv_is_z) ({{
      stablehlo.return %qkv_base_f32 : tensor<{rows}x{qkv_width}xf32>
    }}, {{
      %qkv_la_f32 = stablehlo.dot_general {input}, %wqkv_a, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{rows}x{hidden}xbf16>, tensor<{rank3}x{hidden}xbf16>) -> tensor<{rows}x{rank3}xf32>
      %qkv_la = stablehlo.convert %qkv_la_f32 : (tensor<{rows}x{rank3}xf32>) -> tensor<{rows}x{rank3}xbf16>
      %q_la = \"stablehlo.slice\"(%qkv_la) {{start_indices = array<i64: 0, 0>, limit_indices = array<i64: {rows}, {rank}>, strides = array<i64: 1, 1>}} : (tensor<{rows}x{rank3}xbf16>) -> tensor<{rows}x{rank}xbf16>
      %k_la = \"stablehlo.slice\"(%qkv_la) {{start_indices = array<i64: 0, {rank}>, limit_indices = array<i64: {rows}, {rank2}>, strides = array<i64: 1, 1>}} : (tensor<{rows}x{rank3}xbf16>) -> tensor<{rows}x{rank}xbf16>
      %v_la = \"stablehlo.slice\"(%qkv_la) {{start_indices = array<i64: 0, {rank2}>, limit_indices = array<i64: {rows}, {rank3}>, strides = array<i64: 1, 1>}} : (tensor<{rows}x{rank3}xbf16>) -> tensor<{rows}x{rank}xbf16>
      %q_lb_f32 = stablehlo.dot_general %q_la, %wq_b, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{rows}x{rank}xbf16>, tensor<{width}x{rank}xbf16>) -> tensor<{rows}x{width}xf32>
      %k_lb_f32 = stablehlo.dot_general %k_la, %wk_b, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{rows}x{rank}xbf16>, tensor<{width}x{rank}xbf16>) -> tensor<{rows}x{width}xf32>
      %v_lb_f32 = stablehlo.dot_general %v_la, %wv_b, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{rows}x{rank}xbf16>, tensor<{width}x{rank}xbf16>) -> tensor<{rows}x{width}xf32>
      %qkv_lb_f32 = \"stablehlo.concatenate\"(%q_lb_f32, %k_lb_f32, %v_lb_f32) {{dimension = 1 : i64}} : (tensor<{rows}x{width}xf32>, tensor<{rows}x{width}xf32>, tensor<{rows}x{width}xf32>) -> tensor<{rows}x{qkv_width}xf32>
      %qkv_ls = stablehlo.broadcast_in_dim %lora_scale_s, dims = [] : (tensor<f32>) -> tensor<{rows}x{qkv_width}xf32>
      %qkv_ld = stablehlo.multiply %qkv_lb_f32, %qkv_ls : tensor<{rows}x{qkv_width}xf32>
      %qkv_add_f32 = stablehlo.add %qkv_base_f32, %qkv_ld : tensor<{rows}x{qkv_width}xf32>
      stablehlo.return %qkv_add_f32 : tensor<{rows}x{qkv_width}xf32>
    }}) : (tensor<i1>) -> tensor<{rows}x{qkv_width}xf32>
    %qkv = stablehlo.convert %qkv_f32 : (tensor<{rows}x{qkv_width}xf32>) -> tensor<{rows}x{qkv_width}xbf16>
    %q_2d = \"stablehlo.slice\"(%qkv) {{start_indices = array<i64: 0, 0>, limit_indices = array<i64: {rows}, {width}>, strides = array<i64: 1, 1>}} : (tensor<{rows}x{qkv_width}xbf16>) -> tensor<{rows}x{width}xbf16>
    %k_2d = \"stablehlo.slice\"(%qkv) {{start_indices = array<i64: 0, {width}>, limit_indices = array<i64: {rows}, {width2}>, strides = array<i64: 1, 1>}} : (tensor<{rows}x{qkv_width}xbf16>) -> tensor<{rows}x{width}xbf16>
    %v_2d = \"stablehlo.slice\"(%qkv) {{start_indices = array<i64: 0, {width2}>, limit_indices = array<i64: {rows}, {qkv_width}>, strides = array<i64: 1, 1>}} : (tensor<{rows}x{qkv_width}xbf16>) -> tensor<{rows}x{width}xbf16>"
            )?;
        }
    }
    Ok(())
}

/// Appends Q+K-tiled online-softmax SDPA supporting native GQA (`group >= 1`) and upper-triangle
/// causal K-tile skipping (`causal == true`), omitting the outer head loop when `kv_chunk == kv_heads`.
/// Expects `%q_rot: [R, kv_heads*group, hd]`, `%k_rot: [R, kv_heads, hd]`, `%v_3d: [R, kv_heads, hd]`,
/// `%bf16_zero_s: bf16`, and defines `%attn_flat: tensor<R x (kv_heads*group*hd) x bf16>`.
fn push_tiled_online_sdpa(out: &mut String, spec: TiledSdpaSpec, scale_hex: &str) -> Result<()> {
    let r = spec.rows;
    let kvh = spec.kv_heads;
    let g = spec.group;
    let h = kvh * g;
    let hd = spec.head_dim;
    let q_width = h * hd;
    let kvc = spec.kv_chunk;
    let chunks = kvh / kvc;
    let qt = spec.q_tile;
    let kt = spec.k_tile;
    let q_tiles = r.div_ceil(qt);
    let r_qpad = q_tiles * qt;
    let q_pad = r_qpad - r;
    let k_tiles = r.div_ceil(kt);
    let r_kpad = k_tiles * kt;
    let k_pad = r_kpad - r;
    let need_mask = spec.causal || k_pad > 0;

    let q_acc_ty = format!("tensor<{kvc}x{g}x{r_qpad}x{hd}xbf16>");
    let q_unpad_ty = format!("tensor<{kvc}x{g}x{r}x{hd}xbf16>");
    let kv_pad_ty = format!("tensor<{kvc}x{r_kpad}x{hd}xbf16>");
    let kv_unpad_ty = format!("tensor<{kvc}x{r}x{hd}xbf16>");
    let q_tile_ty = format!("tensor<{kvc}x{g}x{qt}x{hd}xbf16>");
    let kv_tile_ty = format!("tensor<{kvc}x{kt}x{hd}xbf16>");
    let score_ty = format!("tensor<{kvc}x{g}x{qt}x{kt}xf32>");
    let prob_ty = format!("tensor<{kvc}x{g}x{qt}x{kt}xbf16>");
    let stat_ty = format!("tensor<{kvc}x{g}x{qt}xf32>");
    let o_ty = format!("tensor<{kvc}x{g}x{qt}x{hd}xf32>");

    let k_lim_expr = if spec.causal {
        let ceil_add = qt + kt - 1;
        format!(
            "            %iq_k_add = stablehlo.constant dense<{ceil_add}> : tensor<i32>
            %ik_step_q = stablehlo.constant dense<{kt}> : tensor<i32>
            %ik_total = stablehlo.constant dense<{k_tiles}> : tensor<i32>
            %iq_max_k = stablehlo.add %iqoff, %iq_k_add : tensor<i32>
            %ik_causal_lim = stablehlo.divide %iq_max_k, %ik_step_q : tensor<i32>
            %ik_lim = stablehlo.minimum %ik_causal_lim, %ik_total : tensor<i32>"
        )
    } else {
        format!("            %ik_lim = stablehlo.constant dense<{k_tiles}> : tensor<i32>")
    };

    let mask_setup = if spec.causal {
        format!(
            "                %kiota = \"stablehlo.iota\"() {{iota_dimension = 0 : i64}} : () -> tensor<{kt}xi32>
                %koff_b = stablehlo.broadcast_in_dim %koff, dims = [] : (tensor<i32>) -> tensor<{kt}xi32>
                %kpos = stablehlo.add %kiota, %koff_b : tensor<{kt}xi32>
                %kvlim_s = stablehlo.constant dense<{r}> : tensor<i32>
                %kvlim = stablehlo.broadcast_in_dim %kvlim_s, dims = [] : (tensor<i32>) -> tensor<{kt}xi32>
                %k_in_bounds = stablehlo.compare LT, %kpos, %kvlim, SIGNED : (tensor<{kt}xi32>, tensor<{kt}xi32>) -> tensor<{kt}xi1>
                %qiota = \"stablehlo.iota\"() {{iota_dimension = 0 : i64}} : () -> tensor<{qt}xi32>
                %kqoff_b = stablehlo.broadcast_in_dim %kqoff, dims = [] : (tensor<i32>) -> tensor<{qt}xi32>
                %qpos = stablehlo.add %qiota, %kqoff_b : tensor<{qt}xi32>
                %qpos_2d = stablehlo.broadcast_in_dim %qpos, dims = [0] : (tensor<{qt}xi32>) -> tensor<{qt}x{kt}xi32>
                %kpos_2d = stablehlo.broadcast_in_dim %kpos, dims = [1] : (tensor<{kt}xi32>) -> tensor<{qt}x{kt}xi32>
                %k_causal_2d = stablehlo.compare GE, %qpos_2d, %kpos_2d, SIGNED : (tensor<{qt}x{kt}xi32>, tensor<{qt}x{kt}xi32>) -> tensor<{qt}x{kt}xi1>
                %k_inb_2d = stablehlo.broadcast_in_dim %k_in_bounds, dims = [1] : (tensor<{kt}xi1>) -> tensor<{qt}x{kt}xi1>
                %kvalid_2d = stablehlo.and %k_causal_2d, %k_inb_2d : tensor<{qt}x{kt}xi1>
                %kvalid = stablehlo.broadcast_in_dim %kvalid_2d, dims = [2, 3] : (tensor<{qt}x{kt}xi1>) -> tensor<{kvc}x{g}x{qt}x{kt}xi1>
                %kneg_inf_t = stablehlo.broadcast_in_dim %kneg_inf, dims = [] : (tensor<f32>) -> {score_ty}
                %kscores_m = \"stablehlo.select\"(%kvalid, %kscores_raw, %kneg_inf_t) : (tensor<{kvc}x{g}x{qt}x{kt}xi1>, {score_ty}, {score_ty}) -> {score_ty}\n"
        )
    } else if k_pad > 0 {
        format!(
            "                %kiota = \"stablehlo.iota\"() {{iota_dimension = 0 : i64}} : () -> tensor<{kt}xi32>
                %koff_b = stablehlo.broadcast_in_dim %koff, dims = [] : (tensor<i32>) -> tensor<{kt}xi32>
                %kpos = stablehlo.add %kiota, %koff_b : tensor<{kt}xi32>
                %kvlim_s = stablehlo.constant dense<{r}> : tensor<i32>
                %kvlim = stablehlo.broadcast_in_dim %kvlim_s, dims = [] : (tensor<i32>) -> tensor<{kt}xi32>
                %kvalid_1d = stablehlo.compare LT, %kpos, %kvlim, SIGNED : (tensor<{kt}xi32>, tensor<{kt}xi32>) -> tensor<{kt}xi1>
                %kvalid = stablehlo.broadcast_in_dim %kvalid_1d, dims = [3] : (tensor<{kt}xi1>) -> tensor<{kvc}x{g}x{qt}x{kt}xi1>
                %kneg_inf_t = stablehlo.broadcast_in_dim %kneg_inf, dims = [] : (tensor<f32>) -> {score_ty}
                %kscores_m = \"stablehlo.select\"(%kvalid, %kscores_raw, %kneg_inf_t) : (tensor<{kvc}x{g}x{qt}x{kt}xi1>, {score_ty}, {score_ty}) -> {score_ty}\n"
        )
    } else {
        String::new()
    };

    let score_for_max = if need_mask {
        "%kscores_m"
    } else {
        "%kscores_raw"
    };
    let exp_block = if need_mask {
        format!(
            "                %kzero_sc = stablehlo.broadcast_in_dim %kzero, dims = [] : (tensor<f32>) -> {score_ty}
                %kshifted = \"stablehlo.select\"(%kvalid, %kshifted_raw, %kzero_sc) : (tensor<{kvc}x{g}x{qt}x{kt}xi1>, {score_ty}, {score_ty}) -> {score_ty}
                %kp_exp = stablehlo.exponential %kshifted : {score_ty}
                %kp_f32 = \"stablehlo.select\"(%kvalid, %kp_exp, %kzero_sc) : (tensor<{kvc}x{g}x{qt}x{kt}xi1>, {score_ty}, {score_ty}) -> {score_ty}"
        )
    } else {
        format!("                %kp_f32 = stablehlo.exponential %kshifted_raw : {score_ty}")
    };

    let k_tup = format!(
        "tensor<i32>, tensor<i32>, tensor<i32>, {stat_ty}, {stat_ty}, {o_ty}, {q_tile_ty}, {kv_pad_ty}, {kv_pad_ty}"
    );
    let q_loop = format!(
        "        %wzero_f = stablehlo.constant dense<0.000000e+00> : tensor<f32>
        %wzero_bf16 = stablehlo.convert %wzero_f : (tensor<f32>) -> tensor<bf16>
        %qacc_init = stablehlo.broadcast_in_dim %wzero_bf16, dims = [] : (tensor<bf16>) -> {q_acc_ty}
        %q_while:5 = \"stablehlo.while\"(%wc0, %qacc_init, %wqc_pad, %wkc, %wvc) ({{
          ^bb0(%qi: tensor<i32>, %qacc: {q_acc_ty}, %qqc: {q_acc_ty}, %qkc: {kv_pad_ty}, %qvc: {kv_pad_ty}):
            %qlim = stablehlo.constant dense<{q_tiles}> : tensor<i32>
            %qcond = stablehlo.compare LT, %qi, %qlim, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
            stablehlo.return %qcond : tensor<i1>
        }}, {{
          ^bb0(%qi: tensor<i32>, %qacc: {q_acc_ty}, %qqc: {q_acc_ty}, %qkc: {kv_pad_ty}, %qvc: {kv_pad_ty}):
            %ic0 = stablehlo.constant dense<0> : tensor<i32>
            %ic1 = stablehlo.constant dense<1> : tensor<i32>
            %iqstep = stablehlo.constant dense<{qt}> : tensor<i32>
            %iqoff = stablehlo.multiply %qi, %iqstep : tensor<i32>
            %iqtile = \"stablehlo.dynamic_slice\"(%qqc, %ic0, %ic0, %iqoff, %ic0) {{slice_sizes = array<i64: {kvc}, {g}, {qt}, {hd}>}} : ({q_acc_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> {q_tile_ty}
{k_lim_expr}
            %ineg_inf_s = stablehlo.constant dense<0xFF800000> : tensor<f32>
            %izero_s = stablehlo.constant dense<0.000000e+00> : tensor<f32>
            %m_init = stablehlo.broadcast_in_dim %ineg_inf_s, dims = [] : (tensor<f32>) -> {stat_ty}
            %l_init = stablehlo.broadcast_in_dim %izero_s, dims = [] : (tensor<f32>) -> {stat_ty}
            %o_init = stablehlo.broadcast_in_dim %izero_s, dims = [] : (tensor<f32>) -> {o_ty}
            %k_while:9 = \"stablehlo.while\"(%ic0, %ik_lim, %iqoff, %m_init, %l_init, %o_init, %iqtile, %qkc, %qvc) ({{
              ^bb0(%ki: tensor<i32>, %klim: tensor<i32>, %kqoff: tensor<i32>, %km: {stat_ty}, %kl: {stat_ty}, %ko: {o_ty}, %kq: {q_tile_ty}, %kkc: {kv_pad_ty}, %kvc: {kv_pad_ty}):
                %kcond = stablehlo.compare LT, %ki, %klim, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
                stablehlo.return %kcond : tensor<i1>
            }}, {{
              ^bb0(%ki: tensor<i32>, %klim: tensor<i32>, %kqoff: tensor<i32>, %km: {stat_ty}, %kl: {stat_ty}, %ko: {o_ty}, %kq: {q_tile_ty}, %kkc: {kv_pad_ty}, %kvc: {kv_pad_ty}):
                %kc0 = stablehlo.constant dense<0> : tensor<i32>
                %kc1 = stablehlo.constant dense<1> : tensor<i32>
                %kstep = stablehlo.constant dense<{kt}> : tensor<i32>
                %koff = stablehlo.multiply %ki, %kstep : tensor<i32>
                %ktile = \"stablehlo.dynamic_slice\"(%kkc, %kc0, %koff, %kc0) {{slice_sizes = array<i64: {kvc}, {kt}, {hd}>}} : ({kv_pad_ty}, tensor<i32>, tensor<i32>, tensor<i32>) -> {kv_tile_ty}
                %vtile = \"stablehlo.dynamic_slice\"(%kvc, %kc0, %koff, %kc0) {{slice_sizes = array<i64: {kvc}, {kt}, {hd}>}} : ({kv_pad_ty}, tensor<i32>, tensor<i32>, tensor<i32>) -> {kv_tile_ty}
                %kqk = stablehlo.dot_general %kq, %ktile, batching_dims = [0] x [0], contracting_dims = [3] x [2], precision = [DEFAULT, DEFAULT] : ({q_tile_ty}, {kv_tile_ty}) -> {score_ty}
                %kscale_s = stablehlo.constant dense<{scale_hex}> : tensor<f32>
                %kscale = stablehlo.broadcast_in_dim %kscale_s, dims = [] : (tensor<f32>) -> {score_ty}
                %kscores_raw = stablehlo.multiply %kqk, %kscale : {score_ty}
                %kneg_inf = stablehlo.constant dense<0xFF800000> : tensor<f32>
                %kzero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
{mask_setup}                %km_tile = \"stablehlo.reduce\"({score_for_max}, %kneg_inf) ({{
                  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
                    %m = stablehlo.maximum %a, %b : tensor<f32>
                    stablehlo.return %m : tensor<f32>
                }}) {{dimensions = array<i64: 3>}} : ({score_ty}, tensor<f32>) -> {stat_ty}
                %km_new = stablehlo.maximum %km, %km_tile : {stat_ty}
                %kfirst_s = stablehlo.compare EQ, %ki, %kc0, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
                %kfirst = stablehlo.broadcast_in_dim %kfirst_s, dims = [] : (tensor<i1>) -> tensor<{kvc}x{g}x{qt}xi1>
                %kzero_st = stablehlo.broadcast_in_dim %kzero, dims = [] : (tensor<f32>) -> {stat_ty}
                %km_diff_raw = stablehlo.subtract %km, %km_new : {stat_ty}
                %km_diff = \"stablehlo.select\"(%kfirst, %kzero_st, %km_diff_raw) : (tensor<{kvc}x{g}x{qt}xi1>, {stat_ty}, {stat_ty}) -> {stat_ty}
                %kalpha_exp = stablehlo.exponential %km_diff : {stat_ty}
                %kalpha = \"stablehlo.select\"(%kfirst, %kzero_st, %kalpha_exp) : (tensor<{kvc}x{g}x{qt}xi1>, {stat_ty}, {stat_ty}) -> {stat_ty}
                %km_new_b = stablehlo.broadcast_in_dim %km_new, dims = [0, 1, 2] : ({stat_ty}) -> {score_ty}
                %kshifted_raw = stablehlo.subtract %kscores_raw, %km_new_b : {score_ty}
{exp_block}
                %kp_sum = \"stablehlo.reduce\"(%kp_f32, %kzero) ({{
                  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
                    %s = stablehlo.add %a, %b : tensor<f32>
                    stablehlo.return %s : tensor<f32>
                }}) {{dimensions = array<i64: 3>}} : ({score_ty}, tensor<f32>) -> {stat_ty}
                %kl_scaled = stablehlo.multiply %kalpha, %kl : {stat_ty}
                %kl_new = stablehlo.add %kl_scaled, %kp_sum : {stat_ty}
                %kp_bf16 = stablehlo.convert %kp_f32 : ({score_ty}) -> {prob_ty}
                %kpv = stablehlo.dot_general %kp_bf16, %vtile, batching_dims = [0] x [0], contracting_dims = [3] x [1], precision = [DEFAULT, DEFAULT] : ({prob_ty}, {kv_tile_ty}) -> {o_ty}
                %kalpha_o = stablehlo.broadcast_in_dim %kalpha, dims = [0, 1, 2] : ({stat_ty}) -> {o_ty}
                %ko_scaled = stablehlo.multiply %kalpha_o, %ko : {o_ty}
                %ko_new = stablehlo.add %ko_scaled, %kpv : {o_ty}
                %ki_next = stablehlo.add %ki, %kc1 : tensor<i32>
                stablehlo.return %ki_next, %klim, %kqoff, %km_new, %kl_new, %ko_new, %kq, %kkc, %kvc : {k_tup}
            }}) : ({k_tup}) -> ({k_tup})
            %il_b = stablehlo.broadcast_in_dim %k_while#4, dims = [0, 1, 2] : ({stat_ty}) -> {o_ty}
            %io_f32 = stablehlo.divide %k_while#5, %il_b : {o_ty}
            %io_bf16 = stablehlo.convert %io_f32 : ({o_ty}) -> {q_tile_ty}
            %qacc_next = \"stablehlo.dynamic_update_slice\"(%qacc, %io_bf16, %ic0, %ic0, %iqoff, %ic0) : ({q_acc_ty}, {q_tile_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> {q_acc_ty}
            %qi_next = stablehlo.add %qi, %ic1 : tensor<i32>
            stablehlo.return %qi_next, %qacc_next, %qqc, %qkc, %qvc : tensor<i32>, {q_acc_ty}, {q_acc_ty}, {kv_pad_ty}, {kv_pad_ty}
        }}) : (tensor<i32>, {q_acc_ty}, {q_acc_ty}, {kv_pad_ty}, {kv_pad_ty}) -> (tensor<i32>, {q_acc_ty}, {q_acc_ty}, {kv_pad_ty}, {kv_pad_ty})"
    );

    if chunks == 1 {
        writeln!(
            out,
            "    %q_4d = stablehlo.reshape %q_rot : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{kvc}x{g}x{hd}xbf16>"
        )?;
        if q_pad > 0 {
            writeln!(
                out,
                "    %qt_unpad = stablehlo.transpose %q_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{kvc}x{g}x{hd}xbf16>) -> {q_unpad_ty}
    %q_pad_zeros = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> tensor<{kvc}x{g}x{q_pad}x{hd}xbf16>
    %wqc_pad = \"stablehlo.concatenate\"(%qt_unpad, %q_pad_zeros) {{dimension = 2 : i64}} : ({q_unpad_ty}, tensor<{kvc}x{g}x{q_pad}x{hd}xbf16>) -> {q_acc_ty}"
            )?;
        } else {
            writeln!(
                out,
                "    %wqc_pad = stablehlo.transpose %q_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{kvc}x{g}x{hd}xbf16>) -> {q_acc_ty}"
            )?;
        }
        if k_pad > 0 {
            writeln!(
                out,
                "    %kt_unpad = stablehlo.transpose %k_rot, dims = [1, 0, 2] : (tensor<{r}x{kvc}x{hd}xbf16>) -> {kv_unpad_ty}
    %vt_unpad = stablehlo.transpose %v_3d, dims = [1, 0, 2] : (tensor<{r}x{kvc}x{hd}xbf16>) -> {kv_unpad_ty}
    %kv_pad_zeros = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> tensor<{kvc}x{k_pad}x{hd}xbf16>
    %wkc = \"stablehlo.concatenate\"(%kt_unpad, %kv_pad_zeros) {{dimension = 1 : i64}} : ({kv_unpad_ty}, tensor<{kvc}x{k_pad}x{hd}xbf16>) -> {kv_pad_ty}
    %wvc = \"stablehlo.concatenate\"(%vt_unpad, %kv_pad_zeros) {{dimension = 1 : i64}} : ({kv_unpad_ty}, tensor<{kvc}x{k_pad}x{hd}xbf16>) -> {kv_pad_ty}"
            )?;
        } else {
            writeln!(
                out,
                "    %wkc = stablehlo.transpose %k_rot, dims = [1, 0, 2] : (tensor<{r}x{kvc}x{hd}xbf16>) -> {kv_pad_ty}
    %wvc = stablehlo.transpose %v_3d, dims = [1, 0, 2] : (tensor<{r}x{kvc}x{hd}xbf16>) -> {kv_pad_ty}"
            )?;
        }
        writeln!(
            out,
            "    %wc0 = stablehlo.constant dense<0> : tensor<i32>
{q_loop}"
        )?;
        let out_var = if q_pad > 0 {
            writeln!(
                out,
                "    %wacc_chunk = \"stablehlo.slice\"(%q_while#1) {{start_indices = array<i64: 0, 0, 0, 0>, limit_indices = array<i64: {kvc}, {g}, {r}, {hd}>, strides = array<i64: 1, 1, 1, 1>}} : ({q_acc_ty}) -> {q_unpad_ty}"
            )?;
            "%wacc_chunk"
        } else {
            "%q_while#1"
        };
        writeln!(
            out,
            "    %attn_t = stablehlo.transpose {out_var}, dims = [2, 0, 1, 3] : ({q_unpad_ty}) -> tensor<{r}x{kvc}x{g}x{hd}xbf16>
    %attn_flat = stablehlo.reshape %attn_t : (tensor<{r}x{kvc}x{g}x{hd}xbf16>) -> tensor<{r}x{q_width}xbf16>"
        )?;
        return Ok(());
    }

    let q_chunk_ty = format!("tensor<{chunks}x{kvc}x{g}x{r_qpad}x{hd}xbf16>");
    let q_out_ty = format!("tensor<{chunks}x{kvc}x{g}x{r}x{hd}xbf16>");
    let kv_chunk_ty = format!("tensor<{chunks}x{kvc}x{r_kpad}x{hd}xbf16>");
    let kv_chunk_unpad_ty = format!("tensor<{chunks}x{kvc}x{r}x{hd}xbf16>");
    writeln!(
        out,
        "    %q_5d = stablehlo.reshape %q_rot : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{chunks}x{kvc}x{g}x{hd}xbf16>"
    )?;
    if q_pad > 0 {
        writeln!(
            out,
            "    %qt_unpad = stablehlo.transpose %q_5d, dims = [1, 2, 3, 0, 4] : (tensor<{r}x{chunks}x{kvc}x{g}x{hd}xbf16>) -> {q_out_ty}
    %q_pad_zeros = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> tensor<{chunks}x{kvc}x{g}x{q_pad}x{hd}xbf16>
    %qt = \"stablehlo.concatenate\"(%qt_unpad, %q_pad_zeros) {{dimension = 3 : i64}} : ({q_out_ty}, tensor<{chunks}x{kvc}x{g}x{q_pad}x{hd}xbf16>) -> {q_chunk_ty}"
        )?;
    } else {
        writeln!(
            out,
            "    %qt = stablehlo.transpose %q_5d, dims = [1, 2, 3, 0, 4] : (tensor<{r}x{chunks}x{kvc}x{g}x{hd}xbf16>) -> {q_chunk_ty}"
        )?;
    }
    writeln!(
        out,
        "    %k_4d = stablehlo.reshape %k_rot : (tensor<{r}x{kvh}x{hd}xbf16>) -> tensor<{r}x{chunks}x{kvc}x{hd}xbf16>
    %v_4d = stablehlo.reshape %v_3d : (tensor<{r}x{kvh}x{hd}xbf16>) -> tensor<{r}x{chunks}x{kvc}x{hd}xbf16>"
    )?;
    if k_pad > 0 {
        writeln!(
            out,
            "    %kt_unpad = stablehlo.transpose %k_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{kvc}x{hd}xbf16>) -> {kv_chunk_unpad_ty}
    %vt_unpad = stablehlo.transpose %v_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{kvc}x{hd}xbf16>) -> {kv_chunk_unpad_ty}
    %kv_pad_zeros = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> tensor<{chunks}x{kvc}x{k_pad}x{hd}xbf16>
    %kt = \"stablehlo.concatenate\"(%kt_unpad, %kv_pad_zeros) {{dimension = 2 : i64}} : ({kv_chunk_unpad_ty}, tensor<{chunks}x{kvc}x{k_pad}x{hd}xbf16>) -> {kv_chunk_ty}
    %vt = \"stablehlo.concatenate\"(%vt_unpad, %kv_pad_zeros) {{dimension = 2 : i64}} : ({kv_chunk_unpad_ty}, tensor<{chunks}x{kvc}x{k_pad}x{hd}xbf16>) -> {kv_chunk_ty}"
        )?;
    } else {
        writeln!(
            out,
            "    %kt = stablehlo.transpose %k_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{kvc}x{hd}xbf16>) -> {kv_chunk_ty}
    %vt = stablehlo.transpose %v_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{kvc}x{hd}xbf16>) -> {kv_chunk_ty}"
        )?;
    }
    let slice_line = if q_pad > 0 {
        format!(
            "        %wacc_chunk = \"stablehlo.slice\"(%q_while#1) {{start_indices = array<i64: 0, 0, 0, 0>, limit_indices = array<i64: {kvc}, {g}, {r}, {hd}>, strides = array<i64: 1, 1, 1, 1>}} : ({q_acc_ty}) -> {q_unpad_ty}
        %wpv_5d = stablehlo.reshape %wacc_chunk : ({q_unpad_ty}) -> tensor<1x{kvc}x{g}x{r}x{hd}xbf16>"
        )
    } else {
        format!(
            "        %wpv_5d = stablehlo.reshape %q_while#1 : ({q_unpad_ty}) -> tensor<1x{kvc}x{g}x{r}x{hd}xbf16>"
        )
    };
    writeln!(
        out,
        "    %i_init = stablehlo.constant dense<0> : tensor<i32>
    %acc_init = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> {q_out_ty}
    %attn_while:5 = \"stablehlo.while\"(%i_init, %acc_init, %qt, %kt, %vt) ({{
      ^bb0(%wi: tensor<i32>, %wacc: {q_out_ty}, %wqt: {q_chunk_ty}, %wkt: {kv_chunk_ty}, %wvt: {kv_chunk_ty}):
        %wlim = stablehlo.constant dense<{chunks}> : tensor<i32>
        %wcond = stablehlo.compare LT, %wi, %wlim, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
        stablehlo.return %wcond : tensor<i1>
    }}, {{
      ^bb0(%wi: tensor<i32>, %wacc: {q_out_ty}, %wqt: {q_chunk_ty}, %wkt: {kv_chunk_ty}, %wvt: {kv_chunk_ty}):
        %wc0 = stablehlo.constant dense<0> : tensor<i32>
        %wc1 = stablehlo.constant dense<1> : tensor<i32>
        %wqc_5d = \"stablehlo.dynamic_slice\"(%wqt, %wi, %wc0, %wc0, %wc0, %wc0) {{slice_sizes = array<i64: 1, {kvc}, {g}, {r_qpad}, {hd}>}} : ({q_chunk_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{kvc}x{g}x{r_qpad}x{hd}xbf16>
        %wqc_pad = stablehlo.reshape %wqc_5d : (tensor<1x{kvc}x{g}x{r_qpad}x{hd}xbf16>) -> {q_acc_ty}
        %wkc_4d = \"stablehlo.dynamic_slice\"(%wkt, %wi, %wc0, %wc0, %wc0) {{slice_sizes = array<i64: 1, {kvc}, {r_kpad}, {hd}>}} : ({kv_chunk_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{kvc}x{r_kpad}x{hd}xbf16>
        %wkc = stablehlo.reshape %wkc_4d : (tensor<1x{kvc}x{r_kpad}x{hd}xbf16>) -> {kv_pad_ty}
        %wvc_4d = \"stablehlo.dynamic_slice\"(%wvt, %wi, %wc0, %wc0, %wc0) {{slice_sizes = array<i64: 1, {kvc}, {r_kpad}, {hd}>}} : ({kv_chunk_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{kvc}x{r_kpad}x{hd}xbf16>
        %wvc = stablehlo.reshape %wvc_4d : (tensor<1x{kvc}x{r_kpad}x{hd}xbf16>) -> {kv_pad_ty}
{q_loop}
{slice_line}
        %wacc_next = \"stablehlo.dynamic_update_slice\"(%wacc, %wpv_5d, %wi, %wc0, %wc0, %wc0, %wc0) : ({q_out_ty}, tensor<1x{kvc}x{g}x{r}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> {q_out_ty}
        %wi_next = stablehlo.add %wi, %wc1 : tensor<i32>
        stablehlo.return %wi_next, %wacc_next, %wqt, %wkt, %wvt : tensor<i32>, {q_out_ty}, {q_chunk_ty}, {kv_chunk_ty}, {kv_chunk_ty}
    }}) : (tensor<i32>, {q_out_ty}, {q_chunk_ty}, {kv_chunk_ty}, {kv_chunk_ty}) -> (tensor<i32>, {q_out_ty}, {q_chunk_ty}, {kv_chunk_ty}, {kv_chunk_ty})
    %attn_t = stablehlo.transpose %attn_while#1, dims = [3, 0, 1, 2, 4] : ({q_out_ty}) -> tensor<{r}x{chunks}x{kvc}x{g}x{hd}xbf16>
    %attn_flat = stablehlo.reshape %attn_t : (tensor<{r}x{chunks}x{kvc}x{g}x{hd}xbf16>) -> tensor<{r}x{q_width}xbf16>"
    )?;
    Ok(())
}

/// Emits one Qwen3-VL text transformer layer with fused QKV (`%wqkv`), fused gate+up (`%wgate_up`),
/// native grouped GQA, and Q+K-tiled online-softmax attention with upper-triangle causal K-tile skip.
pub fn emit_qwen3_vl_text_layer_tiled(spec: &Qwen3VlTiledLayerHloSpec) -> Result<String> {
    let r = spec.rows;
    let d = spec.hidden;
    let h = spec.heads;
    let kvh = spec.kv_heads;
    let hd = spec.head_dim;
    let inter = spec.intermediate;
    let kvc = spec.kv_head_chunk;
    ensure!(
        r > 0 && d > 0 && h > 0 && kvh > 0 && hd > 0 && inter > 0,
        "tiled qwen3_vl layer dims must be positive: {spec:?}"
    );
    ensure!(
        h.is_multiple_of(kvh) && kvc > 0 && kvh.is_multiple_of(kvc) && hd.is_multiple_of(2),
        "tiled qwen3_vl head geometry invalid: {spec:?}"
    );
    ensure!(
        spec.q_tile > 0 && spec.q_tile < r && spec.k_tile > 0 && spec.k_tile < r,
        "tiled qwen3_vl requires 0 < q_tile, k_tile < rows: {spec:?}"
    );
    ensure!(
        spec.rms_norm_eps.is_finite() && spec.rms_norm_eps > 0.0,
        "tiled qwen3_vl rms_norm_eps invalid: {}",
        spec.rms_norm_eps
    );
    let q_width = h * hd;
    let kv_width = kvh * hd;
    let qkv_width = q_width + 2 * kv_width;
    let qk_end = q_width + kv_width;
    let inter2 = 2 * inter;
    let group = h / kvh;
    let half = hd / 2;
    let scale_hex = f32_hex(1.0f32 / (hd as f32).sqrt());

    let mut out = String::with_capacity(20_480);
    writeln!(
        out,
        "module @ff_qwen3_vl_text_layer_tiled {{
  func.func public @main(
    %x: tensor<{r}x{d}xbf16>,
    %rope: tensor<{r}x{hd}xbf16>,
    %norm1_w: tensor<{d}xbf16>,
    %wqkv: tensor<{qkv_width}x{d}xbf16>,
    %qn_w: tensor<{hd}xbf16>,
    %kn_w: tensor<{hd}xbf16>,
    %wo: tensor<{d}x{q_width}xbf16>,
    %norm2_w: tensor<{d}xbf16>,
    %wgate_up: tensor<{inter2}x{d}xbf16>,
    %wdown: tensor<{d}x{inter}xbf16>
  ) -> tensor<{r}x{d}xbf16> {{
    %f32_zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %bf16_zero_s = stablehlo.convert %f32_zero : (tensor<f32>) -> tensor<bf16>"
    )?;
    push_rms_norm_bf16(
        &mut out,
        ("h1", "%x", "%norm1_w"),
        &[r],
        d,
        spec.rms_norm_eps,
    )?;
    writeln!(
        out,
        "    %qkv_f32 = stablehlo.dot_general %h1, %wqkv, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{r}x{d}xbf16>, tensor<{qkv_width}x{d}xbf16>) -> tensor<{r}x{qkv_width}xf32>
    %qkv = stablehlo.convert %qkv_f32 : (tensor<{r}x{qkv_width}xf32>) -> tensor<{r}x{qkv_width}xbf16>
    %q_2d = \"stablehlo.slice\"(%qkv) {{start_indices = array<i64: 0, 0>, limit_indices = array<i64: {r}, {q_width}>, strides = array<i64: 1, 1>}} : (tensor<{r}x{qkv_width}xbf16>) -> tensor<{r}x{q_width}xbf16>
    %k_2d = \"stablehlo.slice\"(%qkv) {{start_indices = array<i64: 0, {q_width}>, limit_indices = array<i64: {r}, {qk_end}>, strides = array<i64: 1, 1>}} : (tensor<{r}x{qkv_width}xbf16>) -> tensor<{r}x{kv_width}xbf16>
    %v_2d = \"stablehlo.slice\"(%qkv) {{start_indices = array<i64: 0, {qk_end}>, limit_indices = array<i64: {r}, {qkv_width}>, strides = array<i64: 1, 1>}} : (tensor<{r}x{qkv_width}xbf16>) -> tensor<{r}x{kv_width}xbf16>
    %q_3d = stablehlo.reshape %q_2d : (tensor<{r}x{q_width}xbf16>) -> tensor<{r}x{h}x{hd}xbf16>
    %k_3d = stablehlo.reshape %k_2d : (tensor<{r}x{kv_width}xbf16>) -> tensor<{r}x{kvh}x{hd}xbf16>
    %v_3d = stablehlo.reshape %v_2d : (tensor<{r}x{kv_width}xbf16>) -> tensor<{r}x{kvh}x{hd}xbf16>"
    )?;
    push_rms_norm_bf16(
        &mut out,
        ("qn", "%q_3d", "%qn_w"),
        &[r, h],
        hd,
        spec.rms_norm_eps,
    )?;
    push_rms_norm_bf16(
        &mut out,
        ("kn", "%k_3d", "%kn_w"),
        &[r, kvh],
        hd,
        spec.rms_norm_eps,
    )?;
    writeln!(
        out,
        "    %cos_2d = \"stablehlo.slice\"(%rope) {{start_indices = array<i64: 0, 0>, limit_indices = array<i64: {r}, {half}>, strides = array<i64: 1, 1>}} : (tensor<{r}x{hd}xbf16>) -> tensor<{r}x{half}xbf16>
    %sin_2d = \"stablehlo.slice\"(%rope) {{start_indices = array<i64: 0, {half}>, limit_indices = array<i64: {r}, {hd}>, strides = array<i64: 1, 1>}} : (tensor<{r}x{hd}xbf16>) -> tensor<{r}x{half}xbf16>
    %cos_q = stablehlo.broadcast_in_dim %cos_2d, dims = [0, 2] : (tensor<{r}x{half}xbf16>) -> tensor<{r}x{h}x{half}xbf16>
    %sin_q = stablehlo.broadcast_in_dim %sin_2d, dims = [0, 2] : (tensor<{r}x{half}xbf16>) -> tensor<{r}x{h}x{half}xbf16>
    %cos_k = stablehlo.broadcast_in_dim %cos_2d, dims = [0, 2] : (tensor<{r}x{half}xbf16>) -> tensor<{r}x{kvh}x{half}xbf16>
    %sin_k = stablehlo.broadcast_in_dim %sin_2d, dims = [0, 2] : (tensor<{r}x{half}xbf16>) -> tensor<{r}x{kvh}x{half}xbf16>"
    )?;
    push_full_rope_3d(&mut out, "q_rot", "%qn", ("%cos_q", "%sin_q"), (r, h, hd))?;
    push_full_rope_3d(&mut out, "k_rot", "%kn", ("%cos_k", "%sin_k"), (r, kvh, hd))?;
    push_tiled_online_sdpa(
        &mut out,
        TiledSdpaSpec {
            rows: r,
            kv_heads: kvh,
            group,
            head_dim: hd,
            kv_chunk: kvc,
            q_tile: spec.q_tile,
            k_tile: spec.k_tile,
            causal: spec.causal,
        },
        &scale_hex,
    )?;
    writeln!(
        out,
        "    %aout_f32 = stablehlo.dot_general %attn_flat, %wo, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{r}x{q_width}xbf16>, tensor<{d}x{q_width}xbf16>) -> tensor<{r}x{d}xf32>
    %aout = stablehlo.convert %aout_f32 : (tensor<{r}x{d}xf32>) -> tensor<{r}x{d}xbf16>
    %x_mid = stablehlo.add %x, %aout : tensor<{r}x{d}xbf16>"
    )?;
    push_rms_norm_bf16(
        &mut out,
        ("h2", "%x_mid", "%norm2_w"),
        &[r],
        d,
        spec.rms_norm_eps,
    )?;
    writeln!(
        out,
        "    %gu_f32 = stablehlo.dot_general %h2, %wgate_up, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{r}x{d}xbf16>, tensor<{inter2}x{d}xbf16>) -> tensor<{r}x{inter2}xf32>
    %gu = stablehlo.convert %gu_f32 : (tensor<{r}x{inter2}xf32>) -> tensor<{r}x{inter2}xbf16>
    %gate = \"stablehlo.slice\"(%gu) {{start_indices = array<i64: 0, 0>, limit_indices = array<i64: {r}, {inter}>, strides = array<i64: 1, 1>}} : (tensor<{r}x{inter2}xbf16>) -> tensor<{r}x{inter}xbf16>
    %up = \"stablehlo.slice\"(%gu) {{start_indices = array<i64: 0, {inter}>, limit_indices = array<i64: {r}, {inter2}>, strides = array<i64: 1, 1>}} : (tensor<{r}x{inter2}xbf16>) -> tensor<{r}x{inter}xbf16>
    %g_f32 = stablehlo.convert %gate : (tensor<{r}x{inter}xbf16>) -> tensor<{r}x{inter}xf32>
    %g_sig = stablehlo.logistic %g_f32 : tensor<{r}x{inter}xf32>
    %g_silu_f32 = stablehlo.multiply %g_f32, %g_sig : tensor<{r}x{inter}xf32>
    %g_silu = stablehlo.convert %g_silu_f32 : (tensor<{r}x{inter}xf32>) -> tensor<{r}x{inter}xbf16>
    %mlp_act = stablehlo.multiply %g_silu, %up : tensor<{r}x{inter}xbf16>
    %down_f32 = stablehlo.dot_general %mlp_act, %wdown, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{r}x{inter}xbf16>, tensor<{d}x{inter}xbf16>) -> tensor<{r}x{d}xf32>
    %down = stablehlo.convert %down_f32 : (tensor<{r}x{d}xf32>) -> tensor<{r}x{d}xbf16>
    %out = stablehlo.add %x_mid, %down : tensor<{r}x{d}xbf16>
    func.return %out : tensor<{r}x{d}xbf16>
  }}
}}"
    )?;
    Ok(out)
}

/// Emits one MiniMax-H3 token refiner block with fused QKV, optional fused QKV-LoRA-A,
/// and Q+K-tiled online-softmax bidirectional attention (eliminating O(R^2) score materialization).
pub fn emit_h3_dit_refiner_block_tiled(spec: &DitRefinerTiledHloSpec) -> Result<String> {
    let (r, d, h, hd, f, hc, lr) = (
        spec.rows,
        spec.hidden,
        spec.heads,
        spec.head_dim,
        spec.ffn,
        spec.head_chunk,
        spec.lora_rank,
    );
    ensure!(
        r > 0 && d > 0 && h > 0 && hd > 0 && f > 0 && hc > 0 && h.is_multiple_of(hc),
        "tiled refiner block dims invalid: {spec:?}"
    );
    ensure!(
        spec.q_tile > 0 && spec.q_tile < r && spec.k_tile > 0 && spec.k_tile < r,
        "tiled refiner requires 0 < q_tile, k_tile < rows: {spec:?}"
    );
    ensure!(
        spec.norm_eps.is_finite()
            && spec.norm_eps > 0.0
            && spec.qk_norm_eps.is_finite()
            && spec.qk_norm_eps > 0.0,
        "tiled refiner RMSNorm eps invalid"
    );
    let width = h * hd;
    let qkv_width = 3 * width;
    let ffn2 = 2 * f;
    let scale_hex = f32_hex(1.0f32 / (hd as f32).sqrt());
    let lora_args = if lr > 0 {
        let lr3 = 3 * lr;
        format!(
            ",
    %lora_scale: tensor<1xf32>,
    %wqkv_a: tensor<{lr3}x{d}xbf16>,
    %wq_b: tensor<{width}x{lr}xbf16>,
    %wk_b: tensor<{width}x{lr}xbf16>,
    %wv_b: tensor<{width}x{lr}xbf16>,
    %wout_a: tensor<{lr}x{width}xbf16>,
    %wout_b: tensor<{d}x{lr}xbf16>,
    %wff0_a: tensor<{lr}x{d}xbf16>,
    %wff0_b: tensor<{ffn2}x{lr}xbf16>,
    %wff2_a: tensor<{lr}x{f}xbf16>,
    %wff2_b: tensor<{d}x{lr}xbf16>"
        )
    } else {
        String::new()
    };

    let mut out = String::with_capacity(20_480);
    writeln!(
        out,
        "module @ff_h3_dit_refiner_block_tiled {{
  func.func public @main(
    %x: tensor<{r}x{d}xbf16>,
    %norm1_w: tensor<{d}xbf16>,
    %wqkv: tensor<{qkv_width}x{d}xbf16>,
    %norm_q_w: tensor<{hd}xbf16>,
    %norm_k_w: tensor<{hd}xbf16>,
    %wout: tensor<{d}x{width}xbf16>,
    %norm2_w: tensor<{d}xbf16>,
    %wff0: tensor<{ffn2}x{d}xbf16>,
    %wff2: tensor<{d}x{f}xbf16>{lora_args}
  ) -> tensor<{r}x{d}xbf16> {{
    %f32_zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %bf16_zero_s = stablehlo.convert %f32_zero : (tensor<f32>) -> tensor<bf16>"
    )?;
    if lr > 0 {
        writeln!(
            out,
            "    %lora_scale_s = stablehlo.reshape %lora_scale : (tensor<1xf32>) -> tensor<f32>"
        )?;
    }
    push_rms_norm_bf16(&mut out, ("h1", "%x", "%norm1_w"), &[r], d, spec.norm_eps)?;
    push_fused_qkv_bf16(&mut out, "%h1", (r, d, width), (lr > 0).then_some(lr))?;
    writeln!(
        out,
        "    %q_3d = stablehlo.reshape %q_2d : (tensor<{r}x{width}xbf16>) -> tensor<{r}x{h}x{hd}xbf16>
    %k_3d = stablehlo.reshape %k_2d : (tensor<{r}x{width}xbf16>) -> tensor<{r}x{h}x{hd}xbf16>
    %v_3d = stablehlo.reshape %v_2d : (tensor<{r}x{width}xbf16>) -> tensor<{r}x{h}x{hd}xbf16>"
    )?;
    push_rms_norm_bf16(
        &mut out,
        ("q_rot", "%q_3d", "%norm_q_w"),
        &[r, h],
        hd,
        spec.qk_norm_eps,
    )?;
    push_rms_norm_bf16(
        &mut out,
        ("k_rot", "%k_3d", "%norm_k_w"),
        &[r, h],
        hd,
        spec.qk_norm_eps,
    )?;
    push_tiled_online_sdpa(
        &mut out,
        TiledSdpaSpec {
            rows: r,
            kv_heads: h,
            group: 1,
            head_dim: hd,
            kv_chunk: hc,
            q_tile: spec.q_tile,
            k_tile: spec.k_tile,
            causal: false,
        },
        &scale_hex,
    )?;
    let out_lora = (lr > 0).then_some(("%wout_a", "%wout_b", "%lora_scale_s", lr));
    push_bf16_linear(
        &mut out,
        "    ",
        ("aout", "%attn_flat", "%wout"),
        (r, width, d),
        out_lora,
    )?;
    writeln!(
        out,
        "    %x_mid = stablehlo.add %x, %aout : tensor<{r}x{d}xbf16>"
    )?;
    push_rms_norm_bf16(
        &mut out,
        ("h2", "%x_mid", "%norm2_w"),
        &[r],
        d,
        spec.norm_eps,
    )?;
    let ff0_lora = (lr > 0).then_some(("%wff0_a", "%wff0_b", "%lora_scale_s", lr));
    let ff2_lora = (lr > 0).then_some(("%wff2_a", "%wff2_b", "%lora_scale_s", lr));
    push_bf16_linear(
        &mut out,
        "    ",
        ("up", "%h2", "%wff0"),
        (r, d, ffn2),
        ff0_lora,
    )?;
    push_swiglu_act(&mut out, "    ", ("ff_act", "%up"), (r, f))?;
    push_bf16_linear(
        &mut out,
        "    ",
        ("ff_out", "%ff_act", "%wff2"),
        (r, f, d),
        ff2_lora,
    )?;
    writeln!(
        out,
        "    %out = stablehlo.add %x_mid, %ff_out : tensor<{r}x{d}xbf16>
    func.return %out : tensor<{r}x{d}xbf16>
  }}
}}"
    )?;
    Ok(out)
}

/// Emits one MiniMax-H3 DiT main block with fused QKV (`%wqkv [3*width, hidden]`), fused QKV LoRA-A
/// (`%wqkv_a [3*rank, hidden]`, widening LoRA-A `N=128 -> 384` for v6e 256x256 MXU), single-gather AdaLN,
/// and Q+K-tiled online-softmax attention (`k_tile > 0`).
pub fn emit_h3_dit_block_fused_qkv(spec: &DitBlockHloSpec) -> Result<String> {
    let (r, d, h, hd, f, rot, hc, p, lr) = (
        spec.rows,
        spec.hidden,
        spec.heads,
        spec.head_dim,
        spec.ffn,
        spec.rotary_dim,
        spec.head_chunk,
        spec.adaln_pairs,
        spec.lora_rank,
    );
    ensure!(
        r > 0 && d > 0 && h > 0 && hd > 0 && f > 0 && p > 0,
        "fused-QKV DiT block dims must be positive: {spec:?}"
    );
    ensure!(
        rot > 0 && rot <= hd && rot.is_multiple_of(2) && hc > 0 && h.is_multiple_of(hc),
        "fused-QKV DiT block head/rotary geometry invalid: {spec:?}"
    );
    ensure!(
        spec.q_tile > 0 && spec.q_tile < r && spec.k_tile > 0 && spec.k_tile < r,
        "fused-QKV DiT block requires 0 < q_tile, k_tile < rows: {spec:?}"
    );
    ensure!(
        spec.ffn_chunk == 0 || spec.ffn_chunk < r,
        "fused-QKV DiT block ffn_chunk {} must be 0 or < rows {r}",
        spec.ffn_chunk
    );
    ensure!(
        spec.norm_eps.is_finite()
            && spec.norm_eps > 0.0
            && spec.qk_norm_eps.is_finite()
            && spec.qk_norm_eps > 0.0,
        "fused-QKV DiT block RMSNorm eps invalid"
    );

    let width = h * hd;
    let qkv_width = 3 * width;
    let half_rot = rot / 2;
    let ffn2 = 2 * f;
    let scale_hex = f32_hex(1.0f32 / (hd as f32).sqrt());
    let lora_args = if lr > 0 {
        let lr3 = 3 * lr;
        format!(
            ",
    %lora_scale: tensor<1xf32>,
    %wqkv_a: tensor<{lr3}x{d}xbf16>,
    %wq_b: tensor<{width}x{lr}xbf16>,
    %wk_b: tensor<{width}x{lr}xbf16>,
    %wv_b: tensor<{width}x{lr}xbf16>,
    %wout_a: tensor<{lr}x{width}xbf16>,
    %wout_b: tensor<{d}x{lr}xbf16>,
    %wff0_a: tensor<{lr}x{d}xbf16>,
    %wff0_b: tensor<{ffn2}x{lr}xbf16>,
    %wff2_a: tensor<{lr}x{f}xbf16>,
    %wff2_b: tensor<{d}x{lr}xbf16>"
        )
    } else {
        String::new()
    };

    let mut out = String::with_capacity(24_576);
    writeln!(
        out,
        "module @ff_h3_dit_block_fused_qkv {{
  func.func public @main(
    %x: tensor<{r}x{d}xbf16>,
    %adaln: tensor<{p}x6x{d}xbf16>,
    %row_pairs: tensor<{r}xi32>,
    %rotary: tensor<{r}x{rot}xbf16>,
    %norm1_w: tensor<{d}xbf16>,
    %wqkv: tensor<{qkv_width}x{d}xbf16>,
    %norm_q_w: tensor<{hd}xbf16>,
    %norm_k_w: tensor<{hd}xbf16>,
    %wout: tensor<{d}x{width}xbf16>,
    %norm2_w: tensor<{d}xbf16>,
    %wff0: tensor<{ffn2}x{d}xbf16>,
    %wff2: tensor<{d}x{f}xbf16>{lora_args}
  ) -> tensor<{r}x{d}xbf16> {{
    %f32_zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %f32_one = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %bf16_zero_s = stablehlo.convert %f32_zero : (tensor<f32>) -> tensor<bf16>
    %bf16_one_s = stablehlo.convert %f32_one : (tensor<f32>) -> tensor<bf16>
    %bf16_one = stablehlo.broadcast_in_dim %bf16_one_s, dims = [] : (tensor<bf16>) -> tensor<{r}x{d}xbf16>"
    )?;
    if lr > 0 {
        writeln!(
            out,
            "    %lora_scale_s = stablehlo.reshape %lora_scale : (tensor<1xf32>) -> tensor<f32>"
        )?;
    }
    writeln!(
        out,
        "    %adaln_rows = \"stablehlo.gather\"(%adaln, %row_pairs) {{dimension_numbers = #stablehlo.gather<offset_dims = [1, 2], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 6, {d}>}} : (tensor<{p}x6x{d}xbf16>, tensor<{r}xi32>) -> tensor<{r}x6x{d}xbf16>"
    )?;
    let emit_slot = |out: &mut String, name: &str, slot: usize| -> Result<()> {
        let next = slot + 1;
        writeln!(
            out,
            "    %{name}_3d = \"stablehlo.slice\"(%adaln_rows) {{start_indices = array<i64: 0, {slot}, 0>, limit_indices = array<i64: {r}, {next}, {d}>, strides = array<i64: 1, 1, 1>}} : (tensor<{r}x6x{d}xbf16>) -> tensor<{r}x1x{d}xbf16>
    %{name} = stablehlo.reshape %{name}_3d : (tensor<{r}x1x{d}xbf16>) -> tensor<{r}x{d}xbf16>"
        )?;
        Ok(())
    };
    push_rms_norm_bf16(&mut out, ("n1", "%x", "%norm1_w"), &[r], d, spec.norm_eps)?;
    emit_slot(&mut out, "shift_msa", 0)?;
    emit_slot(&mut out, "scale_msa", 1)?;
    writeln!(
        out,
        "    %msa_scale = stablehlo.add %bf16_one, %scale_msa : tensor<{r}x{d}xbf16>
    %msa_mul = stablehlo.multiply %n1, %msa_scale : tensor<{r}x{d}xbf16>
    %h1 = stablehlo.add %msa_mul, %shift_msa : tensor<{r}x{d}xbf16>"
    )?;
    push_fused_qkv_bf16(&mut out, "%h1", (r, d, width), (lr > 0).then_some(lr))?;
    writeln!(
        out,
        "    %q_3d = stablehlo.reshape %q_2d : (tensor<{r}x{width}xbf16>) -> tensor<{r}x{h}x{hd}xbf16>
    %k_3d = stablehlo.reshape %k_2d : (tensor<{r}x{width}xbf16>) -> tensor<{r}x{h}x{hd}xbf16>
    %v_3d = stablehlo.reshape %v_2d : (tensor<{r}x{width}xbf16>) -> tensor<{r}x{h}x{hd}xbf16>"
    )?;
    push_rms_norm_bf16(
        &mut out,
        ("qn", "%q_3d", "%norm_q_w"),
        &[r, h],
        hd,
        spec.qk_norm_eps,
    )?;
    push_rms_norm_bf16(
        &mut out,
        ("kn", "%k_3d", "%norm_k_w"),
        &[r, h],
        hd,
        spec.qk_norm_eps,
    )?;
    writeln!(
        out,
        "    %cos_2d = \"stablehlo.slice\"(%rotary) {{start_indices = array<i64: 0, 0>, limit_indices = array<i64: {r}, {half_rot}>, strides = array<i64: 1, 1>}} : (tensor<{r}x{rot}xbf16>) -> tensor<{r}x{half_rot}xbf16>
    %sin_2d = \"stablehlo.slice\"(%rotary) {{start_indices = array<i64: 0, {half_rot}>, limit_indices = array<i64: {r}, {rot}>, strides = array<i64: 1, 1>}} : (tensor<{r}x{rot}xbf16>) -> tensor<{r}x{half_rot}xbf16>
    %cos_b = stablehlo.broadcast_in_dim %cos_2d, dims = [0, 2] : (tensor<{r}x{half_rot}xbf16>) -> tensor<{r}x{h}x{half_rot}xbf16>
    %sin_b = stablehlo.broadcast_in_dim %sin_2d, dims = [0, 2] : (tensor<{r}x{half_rot}xbf16>) -> tensor<{r}x{h}x{half_rot}xbf16>"
    )?;
    push_rope_3d(&mut out, "q_rot", "%qn", spec)?;
    push_rope_3d(&mut out, "k_rot", "%kn", spec)?;
    push_tiled_online_sdpa(
        &mut out,
        TiledSdpaSpec {
            rows: r,
            kv_heads: h,
            group: 1,
            head_dim: hd,
            kv_chunk: hc,
            q_tile: spec.q_tile,
            k_tile: spec.k_tile,
            causal: false,
        },
        &scale_hex,
    )?;
    let out_lora = (lr > 0).then_some(("%wout_a", "%wout_b", "%lora_scale_s", lr));
    push_bf16_linear(
        &mut out,
        "    ",
        ("aout", "%attn_flat", "%wout"),
        (r, width, d),
        out_lora,
    )?;
    emit_slot(&mut out, "gate_msa", 2)?;
    writeln!(
        out,
        "    %gated_attn = stablehlo.multiply %gate_msa, %aout : tensor<{r}x{d}xbf16>
    %x_mid = stablehlo.add %x, %gated_attn : tensor<{r}x{d}xbf16>"
    )?;
    push_rms_norm_bf16(
        &mut out,
        ("n2", "%x_mid", "%norm2_w"),
        &[r],
        d,
        spec.norm_eps,
    )?;
    emit_slot(&mut out, "shift_mlp", 3)?;
    emit_slot(&mut out, "scale_mlp", 4)?;
    writeln!(
        out,
        "    %mlp_scale = stablehlo.add %bf16_one, %scale_mlp : tensor<{r}x{d}xbf16>
    %mlp_mul = stablehlo.multiply %n2, %mlp_scale : tensor<{r}x{d}xbf16>
    %h2 = stablehlo.add %mlp_mul, %shift_mlp : tensor<{r}x{d}xbf16>"
    )?;
    if spec.ffn_chunk > 0 {
        push_chunked_swiglu_ffn(
            &mut out,
            (r, d, f, spec.ffn_chunk),
            lr,
            #[cfg(test)]
            spec.repeat_ffn_input,
        )?;
    } else {
        let ff0_lora = (lr > 0).then_some(("%wff0_a", "%wff0_b", "%lora_scale_s", lr));
        let ff2_lora = (lr > 0).then_some(("%wff2_a", "%wff2_b", "%lora_scale_s", lr));
        push_bf16_linear(
            &mut out,
            "    ",
            ("up", "%h2", "%wff0"),
            (r, d, ffn2),
            ff0_lora,
        )?;
        push_swiglu_act(&mut out, "    ", ("ff_act", "%up"), (r, f))?;
        push_bf16_linear(
            &mut out,
            "    ",
            ("ff_out", "%ff_act", "%wff2"),
            (r, f, d),
            ff2_lora,
        )?;
    }
    emit_slot(&mut out, "gate_mlp", 5)?;
    writeln!(
        out,
        "    %gated_ff = stablehlo.multiply %gate_mlp, %ff_out : tensor<{r}x{d}xbf16>
    %out = stablehlo.add %x_mid, %gated_ff : tensor<{r}x{d}xbf16>
    func.return %out : tensor<{r}x{d}xbf16>
  }}
}}"
    )?;
    Ok(out)
}

#[cfg(test)]
mod v6e_tiled_tests {
    use super::*;

    fn count_dot_precisions(mlir: &str) -> (usize, usize) {
        let mut f32_highest = 0usize;
        let mut bf16_default = 0usize;
        for line in mlir.lines() {
            if !line.contains("stablehlo.dot_general") {
                continue;
            }
            if line.contains("precision = [HIGHEST, HIGHEST]") {
                f32_highest += 1;
            } else if line.contains("precision = [DEFAULT, DEFAULT]") {
                bf16_default += 1;
            }
        }
        (f32_highest, bf16_default)
    }

    #[test]
    fn emits_tiled_causal_gqa_qwen3_vl_and_refiner_and_fused_qkv_dit() -> Result<()> {
        // 1. Qwen3-VL causal Q+K-tiled native GQA with fused QKV & gate+up (6 BF16 dots vs 9).
        let qwen_causal = emit_qwen3_vl_text_layer_tiled(&Qwen3VlTiledLayerHloSpec {
            rows: 2044,
            hidden: 5120,
            heads: 64,
            kv_heads: 8,
            head_dim: 128,
            intermediate: 25600,
            kv_head_chunk: 2,
            q_tile: 256,
            k_tile: 256,
            rms_norm_eps: 1e-6,
            causal: true,
        })?;
        assert_eq!(count_dot_precisions(&qwen_causal), (0, 6));
        assert!(qwen_causal.contains("%wqkv: tensor<10240x5120xbf16>"));
        assert!(qwen_causal.contains("%wgate_up: tensor<51200x5120xbf16>"));
        assert!(qwen_causal.contains("tensor<2x8x256x256xf32>"));
        assert!(qwen_causal.contains("%ik_causal_lim = stablehlo.divide"));
        assert!(!qwen_causal.contains("%k_rep") && !qwen_causal.contains("%v_rep"));
        assert!(qwen_causal.contains("limit_indices = array<i64: 2, 8, 2044, 128>"));

        // kv_head_chunk == kv_heads omits outer head loop; non-causal omits %ik_causal_lim.
        let qwen_single = emit_qwen3_vl_text_layer_tiled(&Qwen3VlTiledLayerHloSpec {
            rows: 512,
            hidden: 5120,
            heads: 64,
            kv_heads: 8,
            head_dim: 128,
            intermediate: 25600,
            kv_head_chunk: 8,
            q_tile: 256,
            k_tile: 256,
            rms_norm_eps: 1e-6,
            causal: false,
        })?;
        assert!(!qwen_single.contains("%attn_while"));
        assert!(!qwen_single.contains("%ik_causal_lim"));

        // 2. DiT token refiner Q+K-tiled with fused QKV and online LoRA (16 BF16 dots vs 20).
        let ref_tiled = emit_h3_dit_refiner_block_tiled(&DitRefinerTiledHloSpec {
            rows: 2044,
            hidden: 5376,
            heads: 56,
            head_dim: 128,
            ffn: 14336,
            head_chunk: 2,
            q_tile: 256,
            k_tile: 512,
            lora_rank: 128,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
        })?;
        assert_eq!(count_dot_precisions(&ref_tiled), (0, 16));
        assert!(ref_tiled.contains("%wqkv: tensor<21504x5376xbf16>"));
        assert!(ref_tiled.contains("%wqkv_a: tensor<384x5376xbf16>"));
        assert!(ref_tiled.contains("tensor<2x1x256x512xf32>"));

        // 3. Fused-QKV H3 Video DiT block targeting v6e (q_tile=1024, k_tile=2048, hc=1).
        let dit_v6 = emit_h3_dit_block_fused_qkv(&DitBlockHloSpec {
            rows: 40_045,
            hidden: 5376,
            heads: 56,
            head_dim: 128,
            ffn: 14336,
            rotary_dim: 96,
            head_chunk: 1,
            q_tile: 1024,
            k_tile: 2048,
            ffn_chunk: 8192,
            repeat_ffn_input: false,
            lora_rank: 128,
            mask_last_key_tile: false,
            adaln_pairs: 25,
            norm_eps: 1e-5,
            qk_norm_eps: 1e-5,
        })?;
        assert_eq!(count_dot_precisions(&dit_v6), (0, 16));
        assert_eq!(dit_v6.matches("\"stablehlo.gather\"").count(), 1);
        assert!(dit_v6.contains("%wqkv: tensor<21504x5376xbf16>"));
        assert!(dit_v6.contains("%wqkv_a: tensor<384x5376xbf16>"));
        assert!(dit_v6.contains("tensor<1x1x1024x2048xf32>"));
        assert!(dit_v6.contains("limit_indices = array<i64: 1, 1, 40045, 128>"));

        // Invalid specs error explicitly.
        assert!(
            emit_qwen3_vl_text_layer_tiled(&Qwen3VlTiledLayerHloSpec {
                rows: 256,
                hidden: 5120,
                heads: 64,
                kv_heads: 8,
                head_dim: 128,
                intermediate: 25600,
                kv_head_chunk: 3,
                q_tile: 128,
                k_tile: 128,
                rms_norm_eps: 1e-6,
                causal: true,
            })
            .is_err()
        );
        assert!(
            emit_h3_dit_block_fused_qkv(&DitBlockHloSpec {
                rows: 40_045,
                hidden: 5376,
                heads: 56,
                head_dim: 128,
                ffn: 14336,
                rotary_dim: 96,
                head_chunk: 1,
                q_tile: 1024,
                k_tile: 0,
                ffn_chunk: 8192,
                repeat_ffn_input: false,
                lora_rank: 0,
                mask_last_key_tile: false,
                adaln_pairs: 25,
                norm_eps: 1e-5,
                qk_norm_eps: 1e-5,
            })
            .is_err()
        );
        Ok(())
    }
}
