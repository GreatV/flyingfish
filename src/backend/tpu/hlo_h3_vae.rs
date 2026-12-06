use super::{
    Conv2dHloSpec, VaeBlockHloSpec, VaeEncResnetHloSpec, VaePostHloSpec, VaePreHloSpec, f32_hex,
    push_f32_conv2d, push_reflect_pad_2d,
};
use anyhow::{Result, ensure};
use std::fmt::Write;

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

pub(crate) fn push_vae_rms_norm_f32_to_bf16(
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

pub(crate) fn push_batched_biased_bf16_linear(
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

pub(crate) fn push_vae_qk_rms_norm_4d(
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

pub(crate) fn push_rope_4d(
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
