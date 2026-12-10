use super::{AudioVaeLevelHloSpec, Conv1dHloSpec, ConvTranspose1dHloSpec, f32_hex};
use anyhow::{Result, ensure};
use std::fmt::Write;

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
