use super::{
    Qwen3VlLayerHloSpec, Qwen3VlTiledLayerHloSpec, TiledSdpaSpec, f32_hex, push_full_rope_3d,
    push_rms_norm_bf16, push_tiled_online_sdpa,
};
use anyhow::{Result, ensure};
use std::fmt::Write;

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
