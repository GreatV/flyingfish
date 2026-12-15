use super::Conv2dHloSpec;
use anyhow::{Result, ensure};
use std::fmt::Write;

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

pub(super) fn push_bf16_lora_update(
    out: &mut String,
    indent: &str,
    name: &str,
    scale: &str,
    rows: usize,
    width: usize,
) -> Result<()> {
    writeln!(
        out,
        "{indent}%{name}_lb = stablehlo.convert %{name}_lb_f32 : (tensor<{rows}x{width}xf32>) -> tensor<{rows}x{width}xbf16>
{indent}%{name}_lb_wide = stablehlo.convert %{name}_lb : (tensor<{rows}x{width}xbf16>) -> tensor<{rows}x{width}xf32>
{indent}%{name}_ls = stablehlo.broadcast_in_dim {scale}, dims = [] : (tensor<f32>) -> tensor<{rows}x{width}xf32>
{indent}%{name}_scaled = stablehlo.multiply %{name}_lb_wide, %{name}_ls : tensor<{rows}x{width}xf32>
{indent}%{name}_ld = stablehlo.convert %{name}_scaled : (tensor<{rows}x{width}xf32>) -> tensor<{rows}x{width}xbf16>"
    )?;
    Ok(())
}

/// Both dots accumulate in F32. The A projection, B projection and scaled update each round to BF16.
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
    let mut out = format!(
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
    %lora_lb_f32 = stablehlo.dot_general %la, %wb, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{rows}x{rank}xbf16>, tensor<{out_dim}x{rank}xbf16>) -> tensor<{rows}x{out_dim}xf32>
    %ls_s = stablehlo.reshape %lora_scale : (tensor<1xf32>) -> tensor<f32>
"
    );
    push_bf16_lora_update(&mut out, "    ", "lora", "%ls_s", rows, out_dim)?;
    writeln!(
        out,
        "    func.return %lora_ld : tensor<{rows}x{out_dim}xbf16>
  }}
}}"
    )?;
    Ok(out)
}

pub(super) fn push_bf16_linear(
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
{indent}%{name}_base = stablehlo.convert %{name}_base_f32 : (tensor<{rows}x{out_dim}xf32>) -> tensor<{rows}x{out_dim}xbf16>
{indent}%{name}_zf = stablehlo.constant dense<0.000000e+00> : tensor<f32>
{indent}%{name}_is_z = stablehlo.compare EQ, {scale_s}, %{name}_zf, FLOAT : (tensor<f32>, tensor<f32>) -> tensor<i1>
{indent}%{name} = \"stablehlo.if\"(%{name}_is_z) ({{
{indent}  stablehlo.return %{name}_base : tensor<{rows}x{out_dim}xbf16>
{indent}}}, {{
{indent}  %{name}_la_f32 = stablehlo.dot_general {input}, {wa}, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{rows}x{in_dim}xbf16>, tensor<{rank}x{in_dim}xbf16>) -> tensor<{rows}x{rank}xf32>
{indent}  %{name}_la = stablehlo.convert %{name}_la_f32 : (tensor<{rows}x{rank}xf32>) -> tensor<{rows}x{rank}xbf16>
{indent}  %{name}_lb_f32 = stablehlo.dot_general %{name}_la, {wb}, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{rows}x{rank}xbf16>, tensor<{out_dim}x{rank}xbf16>) -> tensor<{rows}x{out_dim}xf32>"
            )?;
            push_bf16_lora_update(out, &format!("{indent}  "), name, scale_s, rows, out_dim)?;
            writeln!(
                out,
                "{indent}  %{name}_add = stablehlo.add %{name}_base, %{name}_ld : tensor<{rows}x{out_dim}xbf16>
{indent}  stablehlo.return %{name}_add : tensor<{rows}x{out_dim}xbf16>
{indent}}}) : (tensor<i1>) -> tensor<{rows}x{out_dim}xbf16>"
            )?;
        }
    }
    Ok(())
}

pub(super) fn push_swiglu_act(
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

pub(crate) fn f32_hex(v: f32) -> String {
    format!("0x{:08X}", v.to_bits())
}

/// Emits BF16->F32->BF16 RMSNorm over the trailing axis `dim` for rank `leading_dims.len() + 1`.
pub(super) fn push_rms_norm_bf16(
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

pub(super) fn push_full_rope_3d(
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

pub(crate) fn push_f32_conv2d(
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

pub(crate) fn push_reflect_pad_2d(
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

pub(crate) fn push_bf16_layer_norm_2d(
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

pub(crate) fn push_bf16_biased_linear_2d(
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

pub(crate) fn push_full_rope_3d_f32(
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

pub(crate) fn push_f32_gelu_tanh(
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

pub(super) fn push_f32_gelu_exact(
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
