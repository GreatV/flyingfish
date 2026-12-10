use super::{
    DitBlockHloSpec, FlashAttentionHloSpec, TiledSdpaSpec, f32_hex, push_bf16_linear,
    push_bidirectional_chunked_attention, push_fused_qkv_bf16, push_qk_tiled_attention,
    push_rms_norm_bf16, push_swiglu_act, push_tiled_online_sdpa,
};
use anyhow::{Result, ensure};
use std::fmt::Write;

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
    let total = segment_rows
        .iter()
        .try_fold(0usize, |acc, &n| acc.checked_add(n))
        .ok_or_else(|| anyhow::anyhow!("segment_rows sum overflow"))?;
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
    push_rms_norm_bf16(&mut out, ("n1", "%x", "%norm1_w"), &[r], d, spec.norm_eps)?;
    push_adaln_slot(&mut out, "shift_msa", 0, spec)?;
    push_adaln_slot(&mut out, "scale_msa", 1, spec)?;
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
    push_adaln_slot(&mut out, "gate_msa", 2, spec)?;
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
    push_adaln_slot(&mut out, "shift_mlp", 3, spec)?;
    push_adaln_slot(&mut out, "scale_mlp", 4, spec)?;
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
    push_adaln_slot(&mut out, "gate_mlp", 5, spec)?;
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
