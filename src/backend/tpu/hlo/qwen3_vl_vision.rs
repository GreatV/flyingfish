use super::{
    Qwen3VlVisionBlockHloSpec, Qwen3VlVisionMergerHloSpec, f32_hex, push_bf16_biased_linear_2d,
    push_bf16_layer_norm_2d, push_bidirectional_chunked_attention, push_f32_gelu_exact,
    push_f32_gelu_tanh, push_full_rope_3d_f32,
};
use anyhow::{Result, ensure};
use std::fmt::Write;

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
