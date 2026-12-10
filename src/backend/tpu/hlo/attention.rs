use super::{FlashAttentionHloSpec, TiledSdpaSpec, f32_hex};
use anyhow::{Result, ensure};
use std::fmt::Write;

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

pub(super) fn push_qk_tiled_attention(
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

pub(super) fn push_bidirectional_chunked_attention(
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

pub(super) fn push_fused_qkv_bf16(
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
pub(super) fn push_tiled_online_sdpa(
    out: &mut String,
    spec: TiledSdpaSpec,
    scale_hex: &str,
) -> Result<()> {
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
