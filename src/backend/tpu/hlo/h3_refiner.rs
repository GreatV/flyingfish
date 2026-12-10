use super::{
    DitNormOutSpec, DitRefinerBlockHloSpec, DitRefinerTiledHloSpec, TiledSdpaSpec,
    VideoNormOutHeadsHloSpec, VideoProjInHloSpec, f32_hex, push_bf16_linear, push_fused_qkv_bf16,
    push_rms_norm_bf16, push_swiglu_act, push_tiled_online_sdpa,
};
use anyhow::{Result, ensure};
use std::fmt::Write;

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
