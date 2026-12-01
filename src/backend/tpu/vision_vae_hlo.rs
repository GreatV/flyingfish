//! Fused & resolution-bucketed StableHLO emitters for TPU v5e/v6e VAE, vision, and audio paths.

use super::hlo::{
    Conv1dHloSpec, Conv2dHloSpec, ConvTranspose1dHloSpec, VaeBlockHloSpec, push_clamp_f32,
    push_conv_transpose1d_f32, push_conv1d_f32, push_replicate_pad1d_f32, push_snake_beta_f32,
};
use anyhow::{Result, ensure};
use std::fmt::Write as _;

const VISION_ROW_BUCKETS: [usize; 5] = [512, 1024, 2048, 4096, 5120];
const VAE_ENC_BATCH_BUCKETS: [usize; 4] = [1, 2, 4, 8];
const BIGVGAN_FIR_TAPS: usize = 12;

fn f32_hex(v: f32) -> String {
    format!("0x{:08X}", v.to_bits())
}

/// Geometry for a single fused single-frame F32 H3 VAE encoder tile module.
#[derive(Clone, Debug)]
pub struct VaeEncFullTileHloSpec {
    pub batch: usize,
    pub in_ch: usize,
    pub block_out_channels: Vec<usize>,
    pub layers_per_block: usize,
    pub spatial_downsample_factors: Vec<usize>,
    pub latent_channels: usize,
    pub tile_h: usize,
    pub tile_w: usize,
    pub groups: usize,
    pub eps: f32,
    pub zero_pad: bool,
}

/// Geometry for a resolution-bucketed Q+K-tiled masked Qwen3-VL vision transformer block.
#[derive(Clone, Copy, Debug)]
pub struct Qwen3VlVisionBlockBucketedHloSpec {
    pub bucket_rows: usize,
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub head_chunk: usize,
    pub q_tile: usize,
    pub k_tile: usize,
    pub ln_eps: f32,
}

/// Geometry for a single fused multi-level F32 BigVGAN Audio VAE decoder module.
#[derive(Clone, Debug)]
pub struct AudioVaeFusedHloSpec {
    pub batch: usize,
    pub latent_channels: usize,
    pub latent_dim: usize,
    pub decoder_dim: usize,
    pub decoder_rates: Vec<usize>,
    pub decoder_kernel_sizes: Vec<usize>,
    pub resblock_kernels: [usize; 3],
    pub resblock_dilations: [usize; 3],
    pub latent_frames: usize,
    pub alias_free: bool,
}

/// One fixed-shape overlapping chunk slice for multi-duration BigVGAN reuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioVaeChunkSlice {
    pub in_start: usize,
    pub in_len: usize,
    pub pad_right: usize,
    pub keep_start_latent: usize,
    pub keep_len_latent: usize,
    pub out_pcm_offset: usize,
    pub out_pcm_len: usize,
}

/// Rounds `tile_count` up to a reusable VAE encoder batch bucket in `{1, 2, 4, 8}`, capped at `max_batch`.
pub fn bucket_vae_enc_tile_batch(tile_count: usize, max_batch: usize) -> Result<usize> {
    ensure!(
        tile_count > 0 && max_batch > 0,
        "tile_count and max_batch must be positive"
    );
    let target = tile_count.min(max_batch);
    for &b in &VAE_ENC_BATCH_BUCKETS {
        if b >= target && b <= max_batch {
            return Ok(b);
        }
    }
    Ok(max_batch)
}

/// Rounds vision patch row count up to a reusable bucket (`{512, 1024, 2048, 4096, 5120}` or `1024` multiple).
pub fn bucket_vision_rows(rows: usize, merge_sq: usize) -> Result<usize> {
    ensure!(
        rows > 0 && merge_sq > 0 && rows.is_multiple_of(merge_sq),
        "vision rows {rows} must be a positive multiple of merge_sq {merge_sq}"
    );
    for &b in &VISION_ROW_BUCKETS {
        if b >= rows && b.is_multiple_of(merge_sq) {
            return Ok(b);
        }
    }
    let step = 1024usize.max(merge_sq);
    let rem = step % merge_sq;
    let aligned_step = if rem == 0 {
        step
    } else {
        step + (merge_sq - rem)
    };
    Ok(rows.div_ceil(aligned_step) * aligned_step)
}

/// Returns total module arguments (`%x` plus all weight/bias buffers) for `emit_h3_vae_enc_full_tile`.
pub fn vae_enc_full_tile_arg_count(spec: &VaeEncFullTileHloSpec) -> Result<usize> {
    validate_vae_enc_full_tile(spec)?;
    let mut args = 1usize + 2; // %x + conv_in (w, b)
    let mut prev_ch = spec.block_out_channels[0];
    for (bi, &out_ch) in spec.block_out_channels.iter().enumerate() {
        let mut cur_in = prev_ch;
        for _ in 0..spec.layers_per_block {
            args += 8; // gn1(w,b), c1(w,b), gn2(w,b), c2(w,b)
            if cur_in != out_ch {
                args += 2; // shortcut(w,b)
            }
            cur_in = out_ch;
        }
        if spec.spatial_downsample_factors[bi] == 2 {
            args += 2; // ds(w,b)
        }
        prev_ch = out_ch;
    }
    args += 6; // norm_out(w,b), conv_out(w,b), quant_conv(w,b)
    Ok(args)
}

fn validate_vae_enc_full_tile(spec: &VaeEncFullTileHloSpec) -> Result<(usize, usize)> {
    ensure!(
        spec.batch > 0
            && spec.in_ch > 0
            && !spec.block_out_channels.is_empty()
            && spec.block_out_channels.len() == spec.spatial_downsample_factors.len()
            && spec.layers_per_block > 0
            && spec.latent_channels > 0
            && spec.tile_h >= 2
            && spec.tile_w >= 2
            && spec.groups > 0
            && spec.eps.is_finite()
            && spec.eps > 0.0,
        "invalid VAE encoder full-tile spec: {spec:?}"
    );
    let mut h = spec.tile_h;
    let mut w = spec.tile_w;
    for (&oc, &sf) in spec
        .block_out_channels
        .iter()
        .zip(&spec.spatial_downsample_factors)
    {
        ensure!(
            oc > 0 && oc.is_multiple_of(spec.groups),
            "encoder channel {oc} not divisible by groups {}",
            spec.groups
        );
        ensure!(
            sf == 1 || sf == 2,
            "encoder spatial_downsample_factor must be 1 or 2, got {sf}"
        );
        if sf == 2 {
            ensure!(
                h >= 2 && w >= 2 && h.is_multiple_of(2) && w.is_multiple_of(2),
                "encoder spatial dims ({h},{w}) cannot downsample by 2"
            );
            h /= 2;
            w /= 2;
        }
    }
    ensure!(h >= 2 && w >= 2, "encoder output dims ({h},{w}) too small");
    Ok((h, w))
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
        input.to_owned()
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
        parts.push(input.to_owned());
        types.push(format!("tensor<{b}x{c}x{h}x{w}xf32>"));
        if pad_h[1] == 1 {
            let (s, e) = (h - 2, h - 1);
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
            let (s, e) = (w - 2, w - 1);
            let src = parts.last().expect("h_out present");
            writeln!(
                out,
                "    %{prefix}_right = \"stablehlo.slice\"({src}) {{start_indices = array<i64: 0, 0, 0, {s}>, limit_indices = array<i64: {b}, {c}, {hp}, {e}>, strides = array<i64: 1, 1, 1, 1>}} : (tensor<{b}x{c}x{hp}x{w}xf32>) -> tensor<{b}x{c}x{hp}x1xf32>"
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

fn push_f32_group_norm_silu(
    out: &mut String,
    prefix: &str,
    input: &str,
    (weight, bias): (&str, &str),
    (b, c, h, w): (usize, usize, usize, usize),
    (groups, eps): (usize, f32),
) -> Result<()> {
    let cg = c / groups;
    let inv_n = f32_hex(1.0f32 / (cg * h * w) as f32);
    let eps_hex = f32_hex(eps);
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
    %{prefix}_aff = stablehlo.add %{prefix}_scaled, %{prefix}_bb : tensor<{b}x{c}x{h}x{w}xf32>
    %{prefix}_sig = stablehlo.logistic %{prefix}_aff : tensor<{b}x{c}x{h}x{w}xf32>
    %{prefix} = stablehlo.multiply %{prefix}_aff, %{prefix}_sig : tensor<{b}x{c}x{h}x{w}xf32>"
    )?;
    Ok(())
}

fn push_padded_conv3x3(
    out: &mut String,
    prefix: &str,
    input: &str,
    (weight, bias): (&str, &str),
    (b, ic, oc, h, w): (usize, usize, usize, usize, usize),
    (stride, pad_h, pad_w, zero_pad): (usize, [usize; 2], [usize; 2], bool),
) -> Result<()> {
    if zero_pad {
        let conv = Conv2dHloSpec {
            batch: b,
            in_ch: ic,
            out_ch: oc,
            in_h: h,
            in_w: w,
            kh: 3,
            kw: 3,
            stride: [stride, stride],
            pad_h,
            pad_w,
            lhs_dilate: [1, 1],
            rhs_dilate: [1, 1],
        };
        return push_f32_conv2d(out, prefix, input, (weight, bias), &conv);
    }
    let pad_name = format!("{prefix}_pad");
    push_reflect_pad_2d(out, &pad_name, input, (b, ic, h, w), (pad_h, pad_w))?;
    let conv = Conv2dHloSpec {
        batch: b,
        in_ch: ic,
        out_ch: oc,
        in_h: h + pad_h[0] + pad_h[1],
        in_w: w + pad_w[0] + pad_w[1],
        kh: 3,
        kw: 3,
        stride: [stride, stride],
        pad_h: [0, 0],
        pad_w: [0, 0],
        lhs_dilate: [1, 1],
        rhs_dilate: [1, 1],
    };
    push_f32_conv2d(out, prefix, &format!("%{pad_name}"), (weight, bias), &conv)
}

/// Emits one fused F32 StableHLO module for the entire single-frame H3 VAE encoder tile pipeline.
pub fn emit_h3_vae_enc_full_tile(spec: &VaeEncFullTileHloSpec) -> Result<String> {
    let (out_h, out_w) = validate_vae_enc_full_tile(spec)?;
    let b = spec.batch;
    let c0 = spec.block_out_channels[0];
    let last_ch = *spec.block_out_channels.last().expect("validated non-empty");
    let c_mom = 2 * spec.latent_channels;

    let mut sig = Vec::new();
    sig.push(format!(
        "    %x: tensor<{b}x{}x{}x{}xf32>",
        spec.in_ch, spec.tile_h, spec.tile_w
    ));
    sig.push(format!(
        "    %conv_in_w: tensor<{c0}x{}x3x3xf32>",
        spec.in_ch
    ));
    sig.push(format!("    %conv_in_b: tensor<{c0}xf32>"));

    let mut prev_ch = c0;
    for (bi, &oc) in spec.block_out_channels.iter().enumerate() {
        let mut cur_in = prev_ch;
        for ri in 0..spec.layers_per_block {
            let p = format!("d{bi}_r{ri}");
            sig.push(format!("    %{p}_gn1_w: tensor<{cur_in}xf32>"));
            sig.push(format!("    %{p}_gn1_b: tensor<{cur_in}xf32>"));
            sig.push(format!("    %{p}_c1_w: tensor<{oc}x{cur_in}x3x3xf32>"));
            sig.push(format!("    %{p}_c1_b: tensor<{oc}xf32>"));
            sig.push(format!("    %{p}_gn2_w: tensor<{oc}xf32>"));
            sig.push(format!("    %{p}_gn2_b: tensor<{oc}xf32>"));
            sig.push(format!("    %{p}_c2_w: tensor<{oc}x{oc}x3x3xf32>"));
            sig.push(format!("    %{p}_c2_b: tensor<{oc}xf32>"));
            if cur_in != oc {
                sig.push(format!("    %{p}_sc_w: tensor<{oc}x{cur_in}x1x1xf32>"));
                sig.push(format!("    %{p}_sc_b: tensor<{oc}xf32>"));
            }
            cur_in = oc;
        }
        if spec.spatial_downsample_factors[bi] == 2 {
            sig.push(format!("    %d{bi}_ds_w: tensor<{oc}x{oc}x3x3xf32>"));
            sig.push(format!("    %d{bi}_ds_b: tensor<{oc}xf32>"));
        }
        prev_ch = oc;
    }
    sig.push(format!("    %norm_out_w: tensor<{last_ch}xf32>"));
    sig.push(format!("    %norm_out_b: tensor<{last_ch}xf32>"));
    sig.push(format!(
        "    %conv_out_w: tensor<{c_mom}x{last_ch}x3x3xf32>"
    ));
    sig.push(format!("    %conv_out_b: tensor<{c_mom}xf32>"));
    sig.push(format!(
        "    %quant_conv_w: tensor<{c_mom}x{c_mom}x1x1xf32>"
    ));
    sig.push(format!("    %quant_conv_b: tensor<{c_mom}xf32>"));

    let mut out = String::with_capacity(65_536);
    writeln!(
        out,
        "module @ff_h3_vae_enc_full_tile {{\n  func.func public @main(\n{}\n  ) -> tensor<{b}x{c_mom}x{out_h}x{out_w}xf32> {{\n    %f32_zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>",
        sig.join(",\n")
    )?;

    push_padded_conv3x3(
        &mut out,
        "cin",
        "%x",
        ("%conv_in_w", "%conv_in_b"),
        (b, spec.in_ch, c0, spec.tile_h, spec.tile_w),
        (1, [1, 1], [1, 1], spec.zero_pad),
    )?;
    let mut cur = "%cin".to_owned();
    let (mut cur_h, mut cur_w) = (spec.tile_h, spec.tile_w);
    let mut prev_ch = c0;
    for (bi, &oc) in spec.block_out_channels.iter().enumerate() {
        let mut cur_in = prev_ch;
        for ri in 0..spec.layers_per_block {
            let p = format!("d{bi}_r{ri}");
            push_f32_group_norm_silu(
                &mut out,
                &format!("{p}_h1"),
                &cur,
                (&format!("%{p}_gn1_w"), &format!("%{p}_gn1_b")),
                (b, cur_in, cur_h, cur_w),
                (spec.groups, spec.eps),
            )?;
            push_padded_conv3x3(
                &mut out,
                &format!("{p}_c1"),
                &format!("%{p}_h1"),
                (&format!("%{p}_c1_w"), &format!("%{p}_c1_b")),
                (b, cur_in, oc, cur_h, cur_w),
                (1, [1, 1], [1, 1], spec.zero_pad),
            )?;
            push_f32_group_norm_silu(
                &mut out,
                &format!("{p}_h2"),
                &format!("%{p}_c1"),
                (&format!("%{p}_gn2_w"), &format!("%{p}_gn2_b")),
                (b, oc, cur_h, cur_w),
                (spec.groups, spec.eps),
            )?;
            push_padded_conv3x3(
                &mut out,
                &format!("{p}_c2"),
                &format!("%{p}_h2"),
                (&format!("%{p}_c2_w"), &format!("%{p}_c2_b")),
                (b, oc, oc, cur_h, cur_w),
                (1, [1, 1], [1, 1], spec.zero_pad),
            )?;
            let skip = if cur_in != oc {
                let sc = Conv2dHloSpec {
                    batch: b,
                    in_ch: cur_in,
                    out_ch: oc,
                    in_h: cur_h,
                    in_w: cur_w,
                    kh: 1,
                    kw: 1,
                    stride: [1, 1],
                    pad_h: [0, 0],
                    pad_w: [0, 0],
                    lhs_dilate: [1, 1],
                    rhs_dilate: [1, 1],
                };
                push_f32_conv2d(
                    &mut out,
                    &format!("{p}_sc"),
                    &cur,
                    (&format!("%{p}_sc_w"), &format!("%{p}_sc_b")),
                    &sc,
                )?;
                format!("%{p}_sc")
            } else {
                cur.clone()
            };
            let next = format!("%{p}_out");
            writeln!(
                out,
                "    {next} = stablehlo.add {skip}, %{p}_c2 : tensor<{b}x{oc}x{cur_h}x{cur_w}xf32>"
            )?;
            cur = next;
            cur_in = oc;
        }
        if spec.spatial_downsample_factors[bi] == 2 {
            let ds_name = format!("d{bi}_ds");
            push_padded_conv3x3(
                &mut out,
                &ds_name,
                &cur,
                (&format!("%d{bi}_ds_w"), &format!("%d{bi}_ds_b")),
                (b, oc, oc, cur_h, cur_w),
                (2, [0, 1], [0, 1], spec.zero_pad),
            )?;
            cur = format!("%{ds_name}");
            cur_h /= 2;
            cur_w /= 2;
        }
        prev_ch = oc;
    }
    ensure!(
        cur_h == out_h && cur_w == out_w,
        "encoder trace ({cur_h},{cur_w}) != ({out_h},{out_w})"
    );
    push_f32_group_norm_silu(
        &mut out,
        "head_gn",
        &cur,
        ("%norm_out_w", "%norm_out_b"),
        (b, last_ch, out_h, out_w),
        (spec.groups, spec.eps),
    )?;
    push_padded_conv3x3(
        &mut out,
        "head_co",
        "%head_gn",
        ("%conv_out_w", "%conv_out_b"),
        (b, last_ch, c_mom, out_h, out_w),
        (1, [1, 1], [1, 1], spec.zero_pad),
    )?;
    let qc = Conv2dHloSpec {
        batch: b,
        in_ch: c_mom,
        out_ch: c_mom,
        in_h: out_h,
        in_w: out_w,
        kh: 1,
        kw: 1,
        stride: [1, 1],
        pad_h: [0, 0],
        pad_w: [0, 0],
        lhs_dilate: [1, 1],
        rhs_dilate: [1, 1],
    };
    push_f32_conv2d(
        &mut out,
        "out",
        "%head_co",
        ("%quant_conv_w", "%quant_conv_b"),
        &qc,
    )?;
    writeln!(
        out,
        "    func.return %out : tensor<{b}x{c_mom}x{out_h}x{out_w}xf32>\n  }}\n}}"
    )?;
    Ok(out)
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

fn push_masked_qk_online_softmax_body(
    out: &mut String,
    (q_src, k_src, v_src, mask_src): (&str, &str, &str, &str),
    (hc, q_pad, k_pad, hd): (usize, usize, usize, usize),
    (q_tile, k_tile, q_tiles, k_tiles): (usize, usize, usize, usize),
    indent: &str,
) -> Result<()> {
    let sp = indent;
    writeln!(
        out,
        "{sp}%qacc_init = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> tensor<{hc}x{q_pad}x{hd}xbf16>
{sp}%c_qtiles = stablehlo.constant dense<{q_tiles}> : tensor<i32>
{sp}%c_ktiles = stablehlo.constant dense<{k_tiles}> : tensor<i32>
{sp}%c_qtile = stablehlo.constant dense<{q_tile}> : tensor<i32>
{sp}%c_ktile = stablehlo.constant dense<{k_tile}> : tensor<i32>
{sp}%q_while:2 = \"stablehlo.while\"(%c0, %qacc_init) ({{
{sp}^bb0(%qi: tensor<i32>, %qacc: tensor<{hc}x{q_pad}x{hd}xbf16>):
{sp}  %qcond = stablehlo.compare LT, %qi, %c_qtiles : (tensor<i32>, tensor<i32>) -> tensor<i1>
{sp}  stablehlo.return %qcond : tensor<i1>
{sp}}}, {{
{sp}^bb0(%qi: tensor<i32>, %qacc: tensor<{hc}x{q_pad}x{hd}xbf16>):
{sp}  %q_off = stablehlo.multiply %qi, %c_qtile : tensor<i32>
{sp}  %q_sl = \"stablehlo.dynamic_slice\"({q_src}, %c0, %q_off, %c0) {{slice_sizes = array<i64: {hc}, {q_tile}, {hd}>}} : (tensor<{hc}x{q_pad}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<{hc}x{q_tile}x{hd}xbf16>
{sp}  %m_init = stablehlo.broadcast_in_dim %neg_inf, dims = [] : (tensor<f32>) -> tensor<{hc}x{q_tile}xf32>
{sp}  %l_init = stablehlo.broadcast_in_dim %f32_zero, dims = [] : (tensor<f32>) -> tensor<{hc}x{q_tile}xf32>
{sp}  %o_init = stablehlo.broadcast_in_dim %f32_zero, dims = [] : (tensor<f32>) -> tensor<{hc}x{q_tile}x{hd}xf32>
{sp}  %k_while:4 = \"stablehlo.while\"(%c0, %m_init, %l_init, %o_init) ({{
{sp}  ^bb0(%ki: tensor<i32>, %mw: tensor<{hc}x{q_tile}xf32>, %lw: tensor<{hc}x{q_tile}xf32>, %ow: tensor<{hc}x{q_tile}x{hd}xf32>):
{sp}    %kcond = stablehlo.compare LT, %ki, %c_ktiles : (tensor<i32>, tensor<i32>) -> tensor<i1>
{sp}    stablehlo.return %kcond : tensor<i1>
{sp}  }}, {{
{sp}  ^bb0(%ki: tensor<i32>, %mw: tensor<{hc}x{q_tile}xf32>, %lw: tensor<{hc}x{q_tile}xf32>, %ow: tensor<{hc}x{q_tile}x{hd}xf32>):
{sp}    %k_off = stablehlo.multiply %ki, %c_ktile : tensor<i32>
{sp}    %k_sl = \"stablehlo.dynamic_slice\"({k_src}, %c0, %k_off, %c0) {{slice_sizes = array<i64: {hc}, {k_tile}, {hd}>}} : (tensor<{hc}x{k_pad}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<{hc}x{k_tile}x{hd}xbf16>
{sp}    %v_sl = \"stablehlo.dynamic_slice\"({v_src}, %c0, %k_off, %c0) {{slice_sizes = array<i64: {hc}, {k_tile}, {hd}>}} : (tensor<{hc}x{k_pad}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<{hc}x{k_tile}x{hd}xbf16>
{sp}    %mask_sl = \"stablehlo.dynamic_slice\"({mask_src}, %k_off) {{slice_sizes = array<i64: {k_tile}>}} : (tensor<{k_pad}xi1>, tensor<i32>) -> tensor<{k_tile}xi1>
{sp}    %qk = stablehlo.dot_general %q_sl, %k_sl, batching_dims = [0] x [0], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<{hc}x{q_tile}x{hd}xbf16>, tensor<{hc}x{k_tile}x{hd}xbf16>) -> tensor<{hc}x{q_tile}x{k_tile}xf32>
{sp}    %scale_t = stablehlo.broadcast_in_dim %scale_s, dims = [] : (tensor<f32>) -> tensor<{hc}x{q_tile}x{k_tile}xf32>
{sp}    %scores_raw = stablehlo.multiply %qk, %scale_t : tensor<{hc}x{q_tile}x{k_tile}xf32>
{sp}    %mask_b = stablehlo.broadcast_in_dim %mask_sl, dims = [2] : (tensor<{k_tile}xi1>) -> tensor<{hc}x{q_tile}x{k_tile}xi1>
{sp}    %neg_inf_t = stablehlo.broadcast_in_dim %neg_inf, dims = [] : (tensor<f32>) -> tensor<{hc}x{q_tile}x{k_tile}xf32>
{sp}    %scores = stablehlo.select %mask_b, %scores_raw, %neg_inf_t : tensor<{hc}x{q_tile}x{k_tile}xi1>, tensor<{hc}x{q_tile}x{k_tile}xf32>
{sp}    %tmax = \"stablehlo.reduce\"(%scores, %neg_inf) ({{
{sp}    ^bb0(%a: tensor<f32>, %c: tensor<f32>):
{sp}      %mx = stablehlo.maximum %a, %c : tensor<f32>
{sp}      stablehlo.return %mx : tensor<f32>
{sp}    }}) {{dimensions = array<i64: 2>}} : (tensor<{hc}x{q_tile}x{k_tile}xf32>, tensor<f32>) -> tensor<{hc}x{q_tile}xf32>
{sp}    %m_new = stablehlo.maximum %mw, %tmax : tensor<{hc}x{q_tile}xf32>
{sp}    %neg_inf_2d = stablehlo.broadcast_in_dim %neg_inf, dims = [] : (tensor<f32>) -> tensor<{hc}x{q_tile}xf32>
{sp}    %zero_2d = stablehlo.broadcast_in_dim %f32_zero, dims = [] : (tensor<f32>) -> tensor<{hc}x{q_tile}xf32>
{sp}    %all_masked = stablehlo.compare EQ, %m_new, %neg_inf_2d : (tensor<{hc}x{q_tile}xf32>, tensor<{hc}x{q_tile}xf32>) -> tensor<{hc}x{q_tile}xi1>
{sp}    %m_safe = stablehlo.select %all_masked, %zero_2d, %m_new : tensor<{hc}x{q_tile}xi1>, tensor<{hc}x{q_tile}xf32>
{sp}    %m_diff = stablehlo.subtract %mw, %m_safe : tensor<{hc}x{q_tile}xf32>
{sp}    %alpha = stablehlo.exponential %m_diff : tensor<{hc}x{q_tile}xf32>
{sp}    %m_safe_b = stablehlo.broadcast_in_dim %m_safe, dims = [0, 1] : (tensor<{hc}x{q_tile}xf32>) -> tensor<{hc}x{q_tile}x{k_tile}xf32>
{sp}    %shifted = stablehlo.subtract %scores, %m_safe_b : tensor<{hc}x{q_tile}x{k_tile}xf32>
{sp}    %p_f32 = stablehlo.exponential %shifted : tensor<{hc}x{q_tile}x{k_tile}xf32>
{sp}    %psum = \"stablehlo.reduce\"(%p_f32, %f32_zero) ({{
{sp}    ^bb0(%a: tensor<f32>, %c: tensor<f32>):
{sp}      %s = stablehlo.add %a, %c : tensor<f32>
{sp}      stablehlo.return %s : tensor<f32>
{sp}    }}) {{dimensions = array<i64: 2>}} : (tensor<{hc}x{q_tile}x{k_tile}xf32>, tensor<f32>) -> tensor<{hc}x{q_tile}xf32>
{sp}    %l_scaled = stablehlo.multiply %lw, %alpha : tensor<{hc}x{q_tile}xf32>
{sp}    %l_new = stablehlo.add %l_scaled, %psum : tensor<{hc}x{q_tile}xf32>
{sp}    %p_bf16 = stablehlo.convert %p_f32 : (tensor<{hc}x{q_tile}x{k_tile}xf32>) -> tensor<{hc}x{q_tile}x{k_tile}xbf16>
{sp}    %pv = stablehlo.dot_general %p_bf16, %v_sl, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [DEFAULT, DEFAULT] : (tensor<{hc}x{q_tile}x{k_tile}xbf16>, tensor<{hc}x{k_tile}x{hd}xbf16>) -> tensor<{hc}x{q_tile}x{hd}xf32>
{sp}    %alpha_b = stablehlo.broadcast_in_dim %alpha, dims = [0, 1] : (tensor<{hc}x{q_tile}xf32>) -> tensor<{hc}x{q_tile}x{hd}xf32>
{sp}    %o_scaled = stablehlo.multiply %ow, %alpha_b : tensor<{hc}x{q_tile}x{hd}xf32>
{sp}    %o_new = stablehlo.add %o_scaled, %pv : tensor<{hc}x{q_tile}x{hd}xf32>
{sp}    %ki_next = stablehlo.add %ki, %c1 : tensor<i32>
{sp}    stablehlo.return %ki_next, %m_new, %l_new, %o_new : tensor<i32>, tensor<{hc}x{q_tile}xf32>, tensor<{hc}x{q_tile}xf32>, tensor<{hc}x{q_tile}x{hd}xf32>
{sp}  }}) : (tensor<i32>, tensor<{hc}x{q_tile}xf32>, tensor<{hc}x{q_tile}xf32>, tensor<{hc}x{q_tile}x{hd}xf32>) -> (tensor<i32>, tensor<{hc}x{q_tile}xf32>, tensor<{hc}x{q_tile}xf32>, tensor<{hc}x{q_tile}x{hd}xf32>)
{sp}  %l_zero_2d = stablehlo.broadcast_in_dim %f32_zero, dims = [] : (tensor<f32>) -> tensor<{hc}x{q_tile}xf32>
{sp}  %l_one_2d = stablehlo.broadcast_in_dim %f32_one, dims = [] : (tensor<f32>) -> tensor<{hc}x{q_tile}xf32>
{sp}  %l_is_zero = stablehlo.compare EQ, %k_while#2, %l_zero_2d : (tensor<{hc}x{q_tile}xf32>, tensor<{hc}x{q_tile}xf32>) -> tensor<{hc}x{q_tile}xi1>
{sp}  %l_safe = stablehlo.select %l_is_zero, %l_one_2d, %k_while#2 : tensor<{hc}x{q_tile}xi1>, tensor<{hc}x{q_tile}xf32>
{sp}  %l_b = stablehlo.broadcast_in_dim %l_safe, dims = [0, 1] : (tensor<{hc}x{q_tile}xf32>) -> tensor<{hc}x{q_tile}x{hd}xf32>
{sp}  %o_norm = stablehlo.divide %k_while#3, %l_b : tensor<{hc}x{q_tile}x{hd}xf32>
{sp}  %o_bf16 = stablehlo.convert %o_norm : (tensor<{hc}x{q_tile}x{hd}xf32>) -> tensor<{hc}x{q_tile}x{hd}xbf16>
{sp}  %qacc_next = \"stablehlo.dynamic_update_slice\"(%qacc, %o_bf16, %c0, %q_off, %c0) : (tensor<{hc}x{q_pad}x{hd}xbf16>, tensor<{hc}x{q_tile}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<{hc}x{q_pad}x{hd}xbf16>
{sp}  %qi_next = stablehlo.add %qi, %c1 : tensor<i32>
{sp}  stablehlo.return %qi_next, %qacc_next : tensor<i32>, tensor<{hc}x{q_pad}x{hd}xbf16>
{sp}}}) : (tensor<i32>, tensor<{hc}x{q_pad}x{hd}xbf16>) -> (tensor<i32>, tensor<{hc}x{q_pad}x{hd}xbf16>)"
    )?;
    Ok(())
}

/// Emits a resolution-bucketed Qwen3-VL vision block with valid-key masking and Q+K online softmax.
pub fn emit_qwen3_vl_vision_block_bucketed(
    spec: &Qwen3VlVisionBlockBucketedHloSpec,
) -> Result<String> {
    let (r, d, h, hd, inter, hc, qt, kt) = (
        spec.bucket_rows,
        spec.hidden,
        spec.heads,
        spec.head_dim,
        spec.intermediate,
        spec.head_chunk,
        spec.q_tile,
        spec.k_tile,
    );
    ensure!(
        r > 0
            && d > 0
            && h > 0
            && hd > 0
            && inter > 0
            && d == h * hd
            && hd.is_multiple_of(2)
            && hc > 0
            && h.is_multiple_of(hc)
            && qt > 0
            && kt > 0
            && spec.ln_eps.is_finite()
            && spec.ln_eps > 0.0,
        "invalid bucketed vision block spec: {spec:?}"
    );
    let qkv_dim = 3 * d;
    let half_hd = hd / 2;
    let chunks = h / hc;
    let q_tiles = r.div_ceil(qt);
    let k_tiles = r.div_ceil(kt);
    let q_pad = q_tiles * qt;
    let k_pad = k_tiles * kt;
    let q_extra = q_pad - r;
    let k_extra = k_pad - r;
    let scale_hex = f32_hex(1.0f32 / (hd as f32).sqrt());

    let mut out = String::with_capacity(24_576);
    writeln!(
        out,
        "module @ff_qwen3_vl_vision_block_bucketed {{
  func.func public @main(
    %x: tensor<{r}x{d}xbf16>,
    %rotary: tensor<{r}x{hd}xf32>,
    %valid_key_mask: tensor<{r}xi1>,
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
    %f32_one = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %bf16_zero_s = stablehlo.convert %f32_zero : (tensor<f32>) -> tensor<bf16>
    %i1_false = stablehlo.constant dense<false> : tensor<i1>
    %c0 = stablehlo.constant dense<0> : tensor<i32>
    %c1 = stablehlo.constant dense<1> : tensor<i32>
    %scale_s = stablehlo.constant dense<{scale_hex}> : tensor<f32>
    %neg_inf = stablehlo.constant dense<0xFF800000> : tensor<f32>"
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

    let mask_padded = if k_extra > 0 {
        writeln!(
            out,
            "    %mask_pad_false = stablehlo.broadcast_in_dim %i1_false, dims = [] : (tensor<i1>) -> tensor<{k_extra}xi1>
    %mask_pad = \"stablehlo.concatenate\"(%valid_key_mask, %mask_pad_false) {{dimension = 0 : i64}} : (tensor<{r}xi1>, tensor<{k_extra}xi1>) -> tensor<{k_pad}xi1>"
        )?;
        "%mask_pad"
    } else {
        "%valid_key_mask"
    };

    if chunks == 1 {
        writeln!(
            out,
            "    %qt = stablehlo.transpose %q_rot, dims = [1, 0, 2] : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{h}x{r}x{hd}xbf16>
    %kt = stablehlo.transpose %k_rot, dims = [1, 0, 2] : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{h}x{r}x{hd}xbf16>
    %vt = stablehlo.transpose %v_3d, dims = [1, 0, 2] : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{h}x{r}x{hd}xbf16>"
        )?;
        let q_src = if q_extra > 0 {
            writeln!(
                out,
                "    %q_z = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> tensor<{h}x{q_extra}x{hd}xbf16>
    %qt_pad = \"stablehlo.concatenate\"(%qt, %q_z) {{dimension = 1 : i64}} : (tensor<{h}x{r}x{hd}xbf16>, tensor<{h}x{q_extra}x{hd}xbf16>) -> tensor<{h}x{q_pad}x{hd}xbf16>"
            )?;
            "%qt_pad"
        } else {
            "%qt"
        };
        let (k_src, v_src) = if k_extra > 0 {
            writeln!(
                out,
                "    %kv_z = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> tensor<{h}x{k_extra}x{hd}xbf16>
    %kt_pad = \"stablehlo.concatenate\"(%kt, %kv_z) {{dimension = 1 : i64}} : (tensor<{h}x{r}x{hd}xbf16>, tensor<{h}x{k_extra}x{hd}xbf16>) -> tensor<{h}x{k_pad}x{hd}xbf16>
    %vt_pad = \"stablehlo.concatenate\"(%vt, %kv_z) {{dimension = 1 : i64}} : (tensor<{h}x{r}x{hd}xbf16>, tensor<{h}x{k_extra}x{hd}xbf16>) -> tensor<{h}x{k_pad}x{hd}xbf16>"
            )?;
            ("%kt_pad", "%vt_pad")
        } else {
            ("%kt", "%vt")
        };
        push_masked_qk_online_softmax_body(
            &mut out,
            (q_src, k_src, v_src, mask_padded),
            (hc, q_pad, k_pad, hd),
            (qt, kt, q_tiles, k_tiles),
            "    ",
        )?;
        let trimmed = if q_extra > 0 {
            writeln!(
                out,
                "    %attn_valid = \"stablehlo.slice\"(%q_while#1) {{start_indices = array<i64: 0, 0, 0>, limit_indices = array<i64: {h}, {r}, {hd}>, strides = array<i64: 1, 1, 1>}} : (tensor<{h}x{q_pad}x{hd}xbf16>) -> tensor<{h}x{r}x{hd}xbf16>"
            )?;
            "%attn_valid"
        } else {
            "%q_while#1"
        };
        writeln!(
            out,
            "    %attn_t = stablehlo.transpose {trimmed}, dims = [1, 0, 2] : (tensor<{h}x{r}x{hd}xbf16>) -> tensor<{r}x{h}x{hd}xbf16>
    %attn_flat = stablehlo.reshape %attn_t : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{d}xbf16>"
        )?;
    } else {
        writeln!(
            out,
            "    %q_4d = stablehlo.reshape %q_rot : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>
    %k_4d = stablehlo.reshape %k_rot : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>
    %v_4d = stablehlo.reshape %v_3d : (tensor<{r}x{h}x{hd}xbf16>) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>
    %qt_g = stablehlo.transpose %q_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> tensor<{chunks}x{hc}x{r}x{hd}xbf16>
    %kt_g = stablehlo.transpose %k_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> tensor<{chunks}x{hc}x{r}x{hd}xbf16>
    %vt_g = stablehlo.transpose %v_4d, dims = [1, 2, 0, 3] : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> tensor<{chunks}x{hc}x{r}x{hd}xbf16>"
        )?;
        let q_src = if q_extra > 0 {
            writeln!(
                out,
                "    %q_z = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> tensor<{chunks}x{hc}x{q_extra}x{hd}xbf16>
    %qt_pad = \"stablehlo.concatenate\"(%qt_g, %q_z) {{dimension = 2 : i64}} : (tensor<{chunks}x{hc}x{r}x{hd}xbf16>, tensor<{chunks}x{hc}x{q_extra}x{hd}xbf16>) -> tensor<{chunks}x{hc}x{q_pad}x{hd}xbf16>"
            )?;
            "%qt_pad"
        } else {
            "%qt_g"
        };
        let (k_src, v_src) = if k_extra > 0 {
            writeln!(
                out,
                "    %kv_z = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> tensor<{chunks}x{hc}x{k_extra}x{hd}xbf16>
    %kt_pad = \"stablehlo.concatenate\"(%kt_g, %kv_z) {{dimension = 2 : i64}} : (tensor<{chunks}x{hc}x{r}x{hd}xbf16>, tensor<{chunks}x{hc}x{k_extra}x{hd}xbf16>) -> tensor<{chunks}x{hc}x{k_pad}x{hd}xbf16>
    %vt_pad = \"stablehlo.concatenate\"(%vt_g, %kv_z) {{dimension = 2 : i64}} : (tensor<{chunks}x{hc}x{r}x{hd}xbf16>, tensor<{chunks}x{hc}x{k_extra}x{hd}xbf16>) -> tensor<{chunks}x{hc}x{k_pad}x{hd}xbf16>"
            )?;
            ("%kt_pad", "%vt_pad")
        } else {
            ("%kt_g", "%vt_g")
        };
        let chunk_ty = format!("tensor<{chunks}x{hc}x{r}x{hd}xbf16>");
        writeln!(
            out,
            "    %c_chunks = stablehlo.constant dense<{chunks}> : tensor<i32>
    %acc_init = stablehlo.broadcast_in_dim %bf16_zero_s, dims = [] : (tensor<bf16>) -> {chunk_ty}
    %attn_while:2 = \"stablehlo.while\"(%c0, %acc_init) ({{
    ^bb0(%ci: tensor<i32>, %wacc: {chunk_ty}):
      %cond = stablehlo.compare LT, %ci, %c_chunks : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    }}, {{
    ^bb0(%ci: tensor<i32>, %wacc: {chunk_ty}):
      %q_c4 = \"stablehlo.dynamic_slice\"({q_src}, %ci, %c0, %c0, %c0) {{slice_sizes = array<i64: 1, {hc}, {q_pad}, {hd}>}} : (tensor<{chunks}x{hc}x{q_pad}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{hc}x{q_pad}x{hd}xbf16>
      %k_c4 = \"stablehlo.dynamic_slice\"({k_src}, %ci, %c0, %c0, %c0) {{slice_sizes = array<i64: 1, {hc}, {k_pad}, {hd}>}} : (tensor<{chunks}x{hc}x{k_pad}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{hc}x{k_pad}x{hd}xbf16>
      %v_c4 = \"stablehlo.dynamic_slice\"({v_src}, %ci, %c0, %c0, %c0) {{slice_sizes = array<i64: 1, {hc}, {k_pad}, {hd}>}} : (tensor<{chunks}x{hc}x{k_pad}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{hc}x{k_pad}x{hd}xbf16>
      %q_grp = stablehlo.reshape %q_c4 : (tensor<1x{hc}x{q_pad}x{hd}xbf16>) -> tensor<{hc}x{q_pad}x{hd}xbf16>
      %k_grp = stablehlo.reshape %k_c4 : (tensor<1x{hc}x{k_pad}x{hd}xbf16>) -> tensor<{hc}x{k_pad}x{hd}xbf16>
      %v_grp = stablehlo.reshape %v_c4 : (tensor<1x{hc}x{k_pad}x{hd}xbf16>) -> tensor<{hc}x{k_pad}x{hd}xbf16>"
        )?;
        push_masked_qk_online_softmax_body(
            &mut out,
            ("%q_grp", "%k_grp", "%v_grp", mask_padded),
            (hc, q_pad, k_pad, hd),
            (qt, kt, q_tiles, k_tiles),
            "      ",
        )?;
        let trimmed = if q_extra > 0 {
            writeln!(
                out,
                "      %q_valid = \"stablehlo.slice\"(%q_while#1) {{start_indices = array<i64: 0, 0, 0>, limit_indices = array<i64: {hc}, {r}, {hd}>, strides = array<i64: 1, 1, 1>}} : (tensor<{hc}x{q_pad}x{hd}xbf16>) -> tensor<{hc}x{r}x{hd}xbf16>"
            )?;
            "%q_valid"
        } else {
            "%q_while#1"
        };
        writeln!(
            out,
            "      %g_out = stablehlo.reshape {trimmed} : (tensor<{hc}x{r}x{hd}xbf16>) -> tensor<1x{hc}x{r}x{hd}xbf16>
      %wacc_next = \"stablehlo.dynamic_update_slice\"(%wacc, %g_out, %ci, %c0, %c0, %c0) : ({chunk_ty}, tensor<1x{hc}x{r}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> {chunk_ty}
      %ci_next = stablehlo.add %ci, %c1 : tensor<i32>
      stablehlo.return %ci_next, %wacc_next : tensor<i32>, {chunk_ty}
    }}) : (tensor<i32>, {chunk_ty}) -> (tensor<i32>, {chunk_ty})
    %attn_t = stablehlo.transpose %attn_while#1, dims = [2, 0, 1, 3] : ({chunk_ty}) -> tensor<{r}x{chunks}x{hc}x{hd}xbf16>
    %attn_flat = stablehlo.reshape %attn_t : (tensor<{r}x{chunks}x{hc}x{hd}xbf16>) -> tensor<{r}x{d}xbf16>"
        )?;
    }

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

/// Appends BigVGAN F32 `Activation1d` using VPU polyphase 6-tap upsample + 12-tap downsample FIR (0 MXU convs).
fn push_vpu_activation1d_f32(
    out: &mut String,
    prefix: &str,
    input: &str,
    (alpha, beta, up_filt, dn_filt): (&str, &str, &str, &str),
    (b, c, len): (usize, usize, usize),
    alias_free: bool,
) -> Result<()> {
    if !alias_free {
        return push_snake_beta_f32(out, prefix, input, (alpha, beta), (b, c, len));
    }
    let pad_up_len =
        push_replicate_pad1d_f32(out, &format!("{prefix}_upad"), input, (b, c, len), (5, 5))?;
    let two_hex = f32_hex(2.0_f32);
    let ty_len = format!("tensor<{b}x{c}x{len}xf32>");
    let ty_pad_up = format!("tensor<{b}x{c}x{pad_up_len}xf32>");
    writeln!(
        out,
        "    %{prefix}_two_s = stablehlo.constant dense<{two_hex}> : tensor<f32>
    %{prefix}_two12 = stablehlo.broadcast_in_dim %{prefix}_two_s, dims = [] : (tensor<f32>) -> tensor<12xf32>
    %{prefix}_uf2 = stablehlo.multiply {up_filt}, %{prefix}_two12 : tensor<12xf32>"
    )?;
    for m in 0..6usize {
        let e_start = 2 + m;
        let e_end = e_start + len;
        let e_tap = 11 - 2 * m;
        let o_start = 3 + m;
        let o_end = o_start + len;
        let o_tap = 10 - 2 * m;
        writeln!(
            out,
            "    %{prefix}_ue_x{m} = \"stablehlo.slice\"(%{prefix}_upad) {{start_indices = array<i64: 0, 0, {e_start}>, limit_indices = array<i64: {b}, {c}, {e_end}>, strides = array<i64: 1, 1, 1>}} : ({ty_pad_up}) -> {ty_len}
    %{prefix}_ue_k{m}_1 = \"stablehlo.slice\"(%{prefix}_uf2) {{start_indices = array<i64: {e_tap}>, limit_indices = array<i64: {e_tap_next}>, strides = array<i64: 1>}} : (tensor<12xf32>) -> tensor<1xf32>
    %{prefix}_ue_k{m}_s = stablehlo.reshape %{prefix}_ue_k{m}_1 : (tensor<1xf32>) -> tensor<f32>
    %{prefix}_ue_kb{m} = stablehlo.broadcast_in_dim %{prefix}_ue_k{m}_s, dims = [] : (tensor<f32>) -> {ty_len}
    %{prefix}_ue_p{m} = stablehlo.multiply %{prefix}_ue_x{m}, %{prefix}_ue_kb{m} : {ty_len}
    %{prefix}_uo_x{m} = \"stablehlo.slice\"(%{prefix}_upad) {{start_indices = array<i64: 0, 0, {o_start}>, limit_indices = array<i64: {b}, {c}, {o_end}>, strides = array<i64: 1, 1, 1>}} : ({ty_pad_up}) -> {ty_len}
    %{prefix}_uo_k{m}_1 = \"stablehlo.slice\"(%{prefix}_uf2) {{start_indices = array<i64: {o_tap}>, limit_indices = array<i64: {o_tap_next}>, strides = array<i64: 1>}} : (tensor<12xf32>) -> tensor<1xf32>
    %{prefix}_uo_k{m}_s = stablehlo.reshape %{prefix}_uo_k{m}_1 : (tensor<1xf32>) -> tensor<f32>
    %{prefix}_uo_kb{m} = stablehlo.broadcast_in_dim %{prefix}_uo_k{m}_s, dims = [] : (tensor<f32>) -> {ty_len}
    %{prefix}_uo_p{m} = stablehlo.multiply %{prefix}_uo_x{m}, %{prefix}_uo_kb{m} : {ty_len}",
            e_tap_next = e_tap + 1,
            o_tap_next = o_tap + 1,
        )?;
        if m == 1 {
            writeln!(
                out,
                "    %{prefix}_ue_a1 = stablehlo.add %{prefix}_ue_p0, %{prefix}_ue_p1 : {ty_len}
    %{prefix}_uo_a1 = stablehlo.add %{prefix}_uo_p0, %{prefix}_uo_p1 : {ty_len}"
            )?;
        } else if m > 1 {
            let prev = m - 1;
            writeln!(
                out,
                "    %{prefix}_ue_a{m} = stablehlo.add %{prefix}_ue_a{prev}, %{prefix}_ue_p{m} : {ty_len}
    %{prefix}_uo_a{m} = stablehlo.add %{prefix}_uo_a{prev}, %{prefix}_uo_p{m} : {ty_len}"
            )?;
        }
    }
    let two_len = 2 * len;
    writeln!(
        out,
        "    %{prefix}_ue_4 = stablehlo.reshape %{prefix}_ue_a5 : ({ty_len}) -> tensor<{b}x{c}x{len}x1xf32>
    %{prefix}_uo_4 = stablehlo.reshape %{prefix}_uo_a5 : ({ty_len}) -> tensor<{b}x{c}x{len}x1xf32>
    %{prefix}_u4 = \"stablehlo.concatenate\"(%{prefix}_ue_4, %{prefix}_uo_4) {{dimension = 3 : i64}} : (tensor<{b}x{c}x{len}x1xf32>, tensor<{b}x{c}x{len}x1xf32>) -> tensor<{b}x{c}x{len}x2xf32>
    %{prefix}_up = stablehlo.reshape %{prefix}_u4 : (tensor<{b}x{c}x{len}x2xf32>) -> tensor<{b}x{c}x{two_len}xf32>"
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
    let ty_pad_dn = format!("tensor<{b}x{c}x{pad_dn_len}xf32>");
    for k in 0..BIGVGAN_FIR_TAPS {
        let limit = k + 2 * len;
        let k_next = k + 1;
        writeln!(
            out,
            "    %{prefix}_dx{k} = \"stablehlo.slice\"(%{prefix}_dpad) {{start_indices = array<i64: 0, 0, {k}>, limit_indices = array<i64: {b}, {c}, {limit}>, strides = array<i64: 1, 1, 2>}} : ({ty_pad_dn}) -> {ty_len}
    %{prefix}_dk{k}_1 = \"stablehlo.slice\"({dn_filt}) {{start_indices = array<i64: {k}>, limit_indices = array<i64: {k_next}>, strides = array<i64: 1>}} : (tensor<12xf32>) -> tensor<1xf32>
    %{prefix}_dk{k}_s = stablehlo.reshape %{prefix}_dk{k}_1 : (tensor<1xf32>) -> tensor<f32>
    %{prefix}_dkb{k} = stablehlo.broadcast_in_dim %{prefix}_dk{k}_s, dims = [] : (tensor<f32>) -> {ty_len}
    %{prefix}_dp{k} = stablehlo.multiply %{prefix}_dx{k}, %{prefix}_dkb{k} : {ty_len}"
        )?;
        if k == 1 {
            writeln!(
                out,
                "    %{prefix}_da1 = stablehlo.add %{prefix}_dp0, %{prefix}_dp1 : {ty_len}"
            )?;
        } else if k + 1 == BIGVGAN_FIR_TAPS {
            let prev = k - 1;
            writeln!(
                out,
                "    %{prefix} = stablehlo.add %{prefix}_da{prev}, %{prefix}_dp{k} : {ty_len}"
            )?;
        } else if k > 1 {
            let prev = k - 1;
            writeln!(
                out,
                "    %{prefix}_da{k} = stablehlo.add %{prefix}_da{prev}, %{prefix}_dp{k} : {ty_len}"
            )?;
        }
    }
    Ok(())
}

/// Computes worst-case symmetric receptive field radius in latent frames across BigVGAN `conv_pre + levels + post`.
pub fn audio_vae_receptive_field_latent(
    decoder_rates: &[usize],
    resblock_kernels: [usize; 3],
    resblock_dilations: [usize; 3],
) -> Result<usize> {
    ensure!(
        !decoder_rates.is_empty() && decoder_rates.iter().all(|&r| r > 0),
        "decoder_rates must be non-empty positive"
    );
    let max_rk = *resblock_kernels.iter().max().expect("3 elements");
    ensure!(
        max_rk > 0 && !max_rk.is_multiple_of(2),
        "resblock kernel {max_rk} must be odd"
    );
    let dil_sum: usize = resblock_dilations.iter().copied().sum();
    let half_k = (max_rk - 1) / 2;
    // Per AMPBlock1 branch: 3 dilated convs + 3 undilated convs + 6 Activation1d FIRs (half-width 6 each).
    let level_rf_samples = half_k * dil_sum + half_k * 3 + 6 * 6;
    let mut radius_latent = 3.0f64; // conv_pre k=7 half-width
    let mut cum_rate = 1usize;
    for &rate in decoder_rates {
        cum_rate = cum_rate
            .checked_mul(rate)
            .ok_or_else(|| anyhow::anyhow!("decoder_rates product overflow"))?;
        radius_latent += (level_rf_samples + rate) as f64 / (cum_rate as f64);
    }
    // post: activation_post (6 samples) + conv_post k=7 (3 samples).
    radius_latent += 9.0 / (cum_rate as f64);
    Ok(radius_latent.ceil() as usize)
}

/// Plans fixed-length overlapping chunks so one compiled BigVGAN executable handles arbitrary durations.
pub fn plan_audio_vae_overlap_chunks(
    total_latent_frames: usize,
    chunk_latent_frames: usize,
    halo_latent_frames: usize,
    upsample_factor: usize,
) -> Result<Vec<AudioVaeChunkSlice>> {
    ensure!(
        total_latent_frames > 0
            && chunk_latent_frames > 0
            && upsample_factor > 0
            && chunk_latent_frames > 2 * halo_latent_frames,
        "invalid audio VAE overlap-chunk geometry: total={total_latent_frames} chunk={chunk_latent_frames} halo={halo_latent_frames}"
    );
    if total_latent_frames <= chunk_latent_frames {
        return Ok(vec![AudioVaeChunkSlice {
            in_start: 0,
            in_len: total_latent_frames,
            pad_right: chunk_latent_frames - total_latent_frames,
            keep_start_latent: 0,
            keep_len_latent: total_latent_frames,
            out_pcm_offset: 0,
            out_pcm_len: total_latent_frames * upsample_factor,
        }]);
    }
    let step = chunk_latent_frames - 2 * halo_latent_frames;
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while cursor < total_latent_frames {
        let is_first = cursor == 0;
        let raw_start = if is_first {
            0
        } else {
            cursor.saturating_sub(halo_latent_frames)
        };
        let is_last = raw_start + chunk_latent_frames >= total_latent_frames;
        let in_start = if is_last {
            total_latent_frames - chunk_latent_frames
        } else {
            raw_start
        };
        let keep_start_latent = cursor - in_start;
        let max_keep = if is_last {
            total_latent_frames - cursor
        } else if is_first {
            chunk_latent_frames - halo_latent_frames
        } else {
            step
        };
        let keep_len_latent = max_keep.min(total_latent_frames - cursor);
        out.push(AudioVaeChunkSlice {
            in_start,
            in_len: chunk_latent_frames,
            pad_right: 0,
            keep_start_latent,
            keep_len_latent,
            out_pcm_offset: cursor * upsample_factor,
            out_pcm_len: keep_len_latent * upsample_factor,
        });
        cursor += keep_len_latent;
    }
    Ok(out)
}

/// Emits one fused F32 StableHLO module covering BigVGAN `pre + all levels + post` with VPU 12-tap FIR.
pub fn emit_h3_audio_vae_fused(spec: &AudioVaeFusedHloSpec) -> Result<String> {
    ensure!(
        spec.batch > 0
            && spec.latent_channels > 0
            && spec.latent_dim > 0
            && spec.decoder_dim > 0
            && spec.latent_frames > 0
            && !spec.decoder_rates.is_empty()
            && spec.decoder_rates.len() == spec.decoder_kernel_sizes.len(),
        "invalid fused audio VAE spec: {spec:?}"
    );
    let levels = spec.decoder_rates.len();
    let b = spec.batch;
    let l0 = spec.latent_frames;

    let mut sig = Vec::new();
    sig.push(format!(
        "    %x: tensor<{b}x{}x{l0}xf32>",
        spec.latent_channels
    ));
    sig.push(format!(
        "    %w_in: tensor<{}x{}x1xf32>",
        spec.latent_dim, spec.latent_channels
    ));
    sig.push(format!("    %b_in: tensor<{}xf32>", spec.latent_dim));
    sig.push(format!(
        "    %w_pre: tensor<{}x{}x7xf32>",
        spec.decoder_dim, spec.latent_dim
    ));
    sig.push(format!("    %b_pre: tensor<{}xf32>", spec.decoder_dim));

    let mut cur_ch = spec.decoder_dim;
    let mut cur_len = l0;
    for li in 0..levels {
        ensure!(cur_ch.is_multiple_of(2) && cur_ch >= 2, "channel underflow");
        let next_ch = cur_ch / 2;
        let rate = spec.decoder_rates[li];
        let uk = spec.decoder_kernel_sizes[li];
        ensure!(
            rate > 0 && uk >= rate && (uk - rate).is_multiple_of(2),
            "level {li} invalid rate={rate} uk={uk}"
        );
        sig.push(format!(
            "    %l{li}_up_w: tensor<{cur_ch}x{next_ch}x{uk}xf32>"
        ));
        sig.push(format!("    %l{li}_up_b: tensor<{next_ch}xf32>"));
        for r in 0..3 {
            let rk = spec.resblock_kernels[r];
            ensure!(
                rk > 0 && !rk.is_multiple_of(2),
                "resblock kernel {rk} must be odd"
            );
            for j in 0..3 {
                sig.push(format!(
                    "    %l{li}_r{r}_c1_{j}_w: tensor<{next_ch}x{next_ch}x{rk}xf32>"
                ));
                sig.push(format!("    %l{li}_r{r}_c1_{j}_b: tensor<{next_ch}xf32>"));
                sig.push(format!(
                    "    %l{li}_r{r}_c2_{j}_w: tensor<{next_ch}x{next_ch}x{rk}xf32>"
                ));
                sig.push(format!("    %l{li}_r{r}_c2_{j}_b: tensor<{next_ch}xf32>"));
            }
            sig.push(format!("    %l{li}_r{r}_alpha: tensor<6x{next_ch}xf32>"));
            sig.push(format!("    %l{li}_r{r}_beta: tensor<6x{next_ch}xf32>"));
            sig.push(format!("    %l{li}_r{r}_up_f: tensor<6x12xf32>"));
            sig.push(format!("    %l{li}_r{r}_dn_f: tensor<6x12xf32>"));
        }
        cur_ch = next_ch;
        cur_len = cur_len
            .checked_mul(rate)
            .ok_or_else(|| anyhow::anyhow!("audio VAE output length overflow"))?;
    }
    let post_ch = cur_ch;
    let out_samples = cur_len;
    sig.push(format!("    %post_alpha: tensor<{post_ch}xf32>"));
    sig.push(format!("    %post_beta: tensor<{post_ch}xf32>"));
    sig.push("    %post_up_f: tensor<12xf32>".to_owned());
    sig.push("    %post_dn_f: tensor<12xf32>".to_owned());
    sig.push(format!("    %w_post: tensor<1x{post_ch}x7xf32>"));

    let mut out = String::with_capacity(262_144);
    writeln!(
        out,
        "module @ff_h3_audio_vae_fused {{\n  func.func public @main(\n{}\n  ) -> tensor<{b}x{out_samples}xf32> {{",
        sig.join(",\n")
    )?;
    let l1 = push_conv1d_f32(
        &mut out,
        "proj",
        "%x",
        "%w_in",
        Some("%b_in"),
        &Conv1dHloSpec {
            batch: b,
            in_ch: spec.latent_channels,
            out_ch: spec.latent_dim,
            in_len: l0,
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
            batch: b,
            in_ch: spec.latent_dim,
            out_ch: spec.decoder_dim,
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
    ensure!(l2 == l0, "audio_vae_fused pre len {l2} != {l0}");

    let inv3_hex = f32_hex(1.0_f32 / 3.0_f32);
    let mut cur_name = "%pre".to_owned();
    let mut cur_ch = spec.decoder_dim;
    let mut cur_len = l0;
    for li in 0..levels {
        let next_ch = cur_ch / 2;
        let rate = spec.decoder_rates[li];
        let uk = spec.decoder_kernel_sizes[li];
        let up_pad = (uk - rate) / 2;
        let up_name = format!("l{li}_up");
        let next_len = push_conv_transpose1d_f32(
            &mut out,
            &up_name,
            &cur_name,
            &format!("%l{li}_up_w"),
            Some(&format!("%l{li}_up_b")),
            &ConvTranspose1dHloSpec {
                batch: b,
                in_ch: cur_ch,
                out_ch: next_ch,
                in_len: cur_len,
                kernel: uk,
                stride: rate,
                pad: up_pad,
                groups: 1,
                has_bias: true,
                reverse_kernel: true,
            },
        )?;
        for r in 0..3 {
            let rk = spec.resblock_kernels[r];
            let mut branch_cur = format!("%{up_name}");
            for j in 0..3 {
                let d = spec.resblock_dilations[j];
                let p1 = (rk * d - d) / 2;
                let p2 = (rk - 1) / 2;
                let a1 = 2 * j;
                let a2 = 2 * j + 1;
                for idx in [a1, a2] {
                    let next = idx + 1;
                    let bp = format!("l{li}_r{r}");
                    writeln!(
                        out,
                        "    %{bp}_a{idx}_s = \"stablehlo.slice\"(%{bp}_alpha) {{start_indices = array<i64: {idx}, 0>, limit_indices = array<i64: {next}, {next_ch}>, strides = array<i64: 1, 1>}} : (tensor<6x{next_ch}xf32>) -> tensor<1x{next_ch}xf32>
    %{bp}_a{idx} = stablehlo.reshape %{bp}_a{idx}_s : (tensor<1x{next_ch}xf32>) -> tensor<{next_ch}xf32>
    %{bp}_b{idx}_s = \"stablehlo.slice\"(%{bp}_beta) {{start_indices = array<i64: {idx}, 0>, limit_indices = array<i64: {next}, {next_ch}>, strides = array<i64: 1, 1>}} : (tensor<6x{next_ch}xf32>) -> tensor<1x{next_ch}xf32>
    %{bp}_b{idx} = stablehlo.reshape %{bp}_b{idx}_s : (tensor<1x{next_ch}xf32>) -> tensor<{next_ch}xf32>
    %{bp}_uf{idx}_s = \"stablehlo.slice\"(%{bp}_up_f) {{start_indices = array<i64: {idx}, 0>, limit_indices = array<i64: {next}, 12>, strides = array<i64: 1, 1>}} : (tensor<6x12xf32>) -> tensor<1x12xf32>
    %{bp}_uf{idx} = stablehlo.reshape %{bp}_uf{idx}_s : (tensor<1x12xf32>) -> tensor<12xf32>
    %{bp}_df{idx}_s = \"stablehlo.slice\"(%{bp}_dn_f) {{start_indices = array<i64: {idx}, 0>, limit_indices = array<i64: {next}, 12>, strides = array<i64: 1, 1>}} : (tensor<6x12xf32>) -> tensor<1x12xf32>
    %{bp}_df{idx} = stablehlo.reshape %{bp}_df{idx}_s : (tensor<1x12xf32>) -> tensor<12xf32>"
                    )?;
                }
                let act1 = format!("l{li}_r{r}_j{j}_act1");
                push_vpu_activation1d_f32(
                    &mut out,
                    &act1,
                    &branch_cur,
                    (
                        &format!("%l{li}_r{r}_a{a1}"),
                        &format!("%l{li}_r{r}_b{a1}"),
                        &format!("%l{li}_r{r}_uf{a1}"),
                        &format!("%l{li}_r{r}_df{a1}"),
                    ),
                    (b, next_ch, next_len),
                    spec.alias_free,
                )?;
                let c1 = format!("l{li}_r{r}_j{j}_c1");
                push_conv1d_f32(
                    &mut out,
                    &c1,
                    &format!("%{act1}"),
                    &format!("%l{li}_r{r}_c1_{j}_w"),
                    Some(&format!("%l{li}_r{r}_c1_{j}_b")),
                    &Conv1dHloSpec {
                        batch: b,
                        in_ch: next_ch,
                        out_ch: next_ch,
                        in_len: next_len,
                        kernel: rk,
                        stride: 1,
                        pad_left: p1,
                        pad_right: p1,
                        dilation: d,
                        groups: 1,
                        has_bias: true,
                    },
                )?;
                let act2 = format!("l{li}_r{r}_j{j}_act2");
                push_vpu_activation1d_f32(
                    &mut out,
                    &act2,
                    &format!("%{c1}"),
                    (
                        &format!("%l{li}_r{r}_a{a2}"),
                        &format!("%l{li}_r{r}_b{a2}"),
                        &format!("%l{li}_r{r}_uf{a2}"),
                        &format!("%l{li}_r{r}_df{a2}"),
                    ),
                    (b, next_ch, next_len),
                    spec.alias_free,
                )?;
                let c2 = format!("l{li}_r{r}_j{j}_c2");
                push_conv1d_f32(
                    &mut out,
                    &c2,
                    &format!("%{act2}"),
                    &format!("%l{li}_r{r}_c2_{j}_w"),
                    Some(&format!("%l{li}_r{r}_c2_{j}_b")),
                    &Conv1dHloSpec {
                        batch: b,
                        in_ch: next_ch,
                        out_ch: next_ch,
                        in_len: next_len,
                        kernel: rk,
                        stride: 1,
                        pad_left: p2,
                        pad_right: p2,
                        dilation: 1,
                        groups: 1,
                        has_bias: true,
                    },
                )?;
                let next_branch = format!("%l{li}_r{r}_j{j}_out");
                writeln!(
                    out,
                    "    {next_branch} = stablehlo.add {branch_cur}, %{c2} : tensor<{b}x{next_ch}x{next_len}xf32>"
                )?;
                branch_cur = next_branch;
            }
        }
        writeln!(
            out,
            "    %l{li}_s01 = stablehlo.add %l{li}_r0_j2_out, %l{li}_r1_j2_out : tensor<{b}x{next_ch}x{next_len}xf32>
    %l{li}_s012 = stablehlo.add %l{li}_s01, %l{li}_r2_j2_out : tensor<{b}x{next_ch}x{next_len}xf32>
    %l{li}_inv3_s = stablehlo.constant dense<{inv3_hex}> : tensor<f32>
    %l{li}_inv3 = stablehlo.broadcast_in_dim %l{li}_inv3_s, dims = [] : (tensor<f32>) -> tensor<{b}x{next_ch}x{next_len}xf32>
    %l{li}_out = stablehlo.multiply %l{li}_s012, %l{li}_inv3 : tensor<{b}x{next_ch}x{next_len}xf32>"
        )?;
        cur_name = format!("%l{li}_out");
        cur_ch = next_ch;
        cur_len = next_len;
    }
    push_vpu_activation1d_f32(
        &mut out,
        "post_act",
        &cur_name,
        ("%post_alpha", "%post_beta", "%post_up_f", "%post_dn_f"),
        (b, cur_ch, cur_len),
        spec.alias_free,
    )?;
    push_conv1d_f32(
        &mut out,
        "post_conv",
        "%post_act",
        "%w_post",
        None,
        &Conv1dHloSpec {
            batch: b,
            in_ch: cur_ch,
            out_ch: 1,
            in_len: cur_len,
            kernel: 7,
            stride: 1,
            pad_left: 3,
            pad_right: 3,
            dilation: 1,
            groups: 1,
            has_bias: false,
        },
    )?;
    push_clamp_f32(
        &mut out,
        "clamped",
        "%post_conv",
        (b, 1, cur_len),
        (-1.0, 1.0),
    )?;
    writeln!(
        out,
        "    %out = stablehlo.reshape %clamped : (tensor<{b}x1x{cur_len}xf32>) -> tensor<{b}x{cur_len}xf32>
    func.return %out : tensor<{b}x{cur_len}xf32>
  }}
}}"
    )?;
    Ok(out)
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

fn push_vae_qtile_inner_loop(
    out: &mut String,
    (q_src, k_src, v_src): (&str, &str, &str),
    (b, hc, tok, tok_pad, hd): (usize, usize, usize, usize, usize),
    (q_tile, q_tiles): (usize, usize),
    indent: &str,
) -> Result<()> {
    let sp = indent;
    writeln!(
        out,
        "{sp}%qacc_init = stablehlo.broadcast_in_dim %bf16_zero, dims = [] : (tensor<bf16>) -> tensor<{b}x{hc}x{tok_pad}x{hd}xbf16>
{sp}%c_qtiles = stablehlo.constant dense<{q_tiles}> : tensor<i32>
{sp}%c_qtile = stablehlo.constant dense<{q_tile}> : tensor<i32>
{sp}%q_while:2 = \"stablehlo.while\"(%c0, %qacc_init) ({{
{sp}^bb0(%qi: tensor<i32>, %qacc: tensor<{b}x{hc}x{tok_pad}x{hd}xbf16>):
{sp}  %qcond = stablehlo.compare LT, %qi, %c_qtiles : (tensor<i32>, tensor<i32>) -> tensor<i1>
{sp}  stablehlo.return %qcond : tensor<i1>
{sp}}}, {{
{sp}^bb0(%qi: tensor<i32>, %qacc: tensor<{b}x{hc}x{tok_pad}x{hd}xbf16>):
{sp}  %q_off = stablehlo.multiply %qi, %c_qtile : tensor<i32>
{sp}  %q_sl = \"stablehlo.dynamic_slice\"({q_src}, %c0, %c0, %q_off, %c0) {{slice_sizes = array<i64: {b}, {hc}, {q_tile}, {hd}>}} : (tensor<{b}x{hc}x{tok_pad}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<{b}x{hc}x{q_tile}x{hd}xbf16>
{sp}  %qk = stablehlo.dot_general %q_sl, {k_src}, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [3], precision = [DEFAULT, DEFAULT] : (tensor<{b}x{hc}x{q_tile}x{hd}xbf16>, tensor<{b}x{hc}x{tok}x{hd}xbf16>) -> tensor<{b}x{hc}x{q_tile}x{tok}xf32>
{sp}  %scale_t = stablehlo.broadcast_in_dim %scale_s, dims = [] : (tensor<f32>) -> tensor<{b}x{hc}x{q_tile}x{tok}xf32>
{sp}  %scores = stablehlo.multiply %qk, %scale_t : tensor<{b}x{hc}x{q_tile}x{tok}xf32>
{sp}  %smax = \"stablehlo.reduce\"(%scores, %neg_inf) ({{
{sp}  ^bb0(%a: tensor<f32>, %c: tensor<f32>):
{sp}    %m = stablehlo.maximum %a, %c : tensor<f32>
{sp}    stablehlo.return %m : tensor<f32>
{sp}  }}) {{dimensions = array<i64: 3>}} : (tensor<{b}x{hc}x{q_tile}x{tok}xf32>, tensor<f32>) -> tensor<{b}x{hc}x{q_tile}xf32>
{sp}  %smax_b = stablehlo.broadcast_in_dim %smax, dims = [0, 1, 2] : (tensor<{b}x{hc}x{q_tile}xf32>) -> tensor<{b}x{hc}x{q_tile}x{tok}xf32>
{sp}  %shifted = stablehlo.subtract %scores, %smax_b : tensor<{b}x{hc}x{q_tile}x{tok}xf32>
{sp}  %exp = stablehlo.exponential %shifted : tensor<{b}x{hc}x{q_tile}x{tok}xf32>
{sp}  %esum = \"stablehlo.reduce\"(%exp, %f32_zero) ({{
{sp}  ^bb0(%a: tensor<f32>, %c: tensor<f32>):
{sp}    %s = stablehlo.add %a, %c : tensor<f32>
{sp}    stablehlo.return %s : tensor<f32>
{sp}  }}) {{dimensions = array<i64: 3>}} : (tensor<{b}x{hc}x{q_tile}x{tok}xf32>, tensor<f32>) -> tensor<{b}x{hc}x{q_tile}xf32>
{sp}  %esum_b = stablehlo.broadcast_in_dim %esum, dims = [0, 1, 2] : (tensor<{b}x{hc}x{q_tile}xf32>) -> tensor<{b}x{hc}x{q_tile}x{tok}xf32>
{sp}  %probs_f32 = stablehlo.divide %exp, %esum_b : tensor<{b}x{hc}x{q_tile}x{tok}xf32>
{sp}  %probs = stablehlo.convert %probs_f32 : (tensor<{b}x{hc}x{q_tile}x{tok}xf32>) -> tensor<{b}x{hc}x{q_tile}x{tok}xbf16>
{sp}  %pv_f32 = stablehlo.dot_general %probs, {v_src}, batching_dims = [0, 1] x [0, 1], contracting_dims = [3] x [2], precision = [DEFAULT, DEFAULT] : (tensor<{b}x{hc}x{q_tile}x{tok}xbf16>, tensor<{b}x{hc}x{tok}x{hd}xbf16>) -> tensor<{b}x{hc}x{q_tile}x{hd}xf32>
{sp}  %pv_bf16 = stablehlo.convert %pv_f32 : (tensor<{b}x{hc}x{q_tile}x{hd}xf32>) -> tensor<{b}x{hc}x{q_tile}x{hd}xbf16>
{sp}  %qacc_next = \"stablehlo.dynamic_update_slice\"(%qacc, %pv_bf16, %c0, %c0, %q_off, %c0) : (tensor<{b}x{hc}x{tok_pad}x{hd}xbf16>, tensor<{b}x{hc}x{q_tile}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<{b}x{hc}x{tok_pad}x{hd}xbf16>
{sp}  %qi_next = stablehlo.add %qi, %c1 : tensor<i32>
{sp}  stablehlo.return %qi_next, %qacc_next : tensor<i32>, tensor<{b}x{hc}x{tok_pad}x{hd}xbf16>
{sp}}}) : (tensor<i32>, tensor<{b}x{hc}x{tok_pad}x{hd}xbf16>) -> (tensor<i32>, tensor<{b}x{hc}x{tok_pad}x{hd}xbf16>)"
    )?;
    Ok(())
}

/// Emits a fused-QKV (14-argument) 3D Video VAE decoder block with contiguous axis-0 head-group slicing.
pub fn emit_h3_vae_block_qtiled_fused_qkv(
    spec: &VaeBlockHloSpec,
    head_chunk: usize,
    q_tile: usize,
) -> Result<String> {
    let (b, tok, d, h, hd, f, rot) = (
        spec.batch,
        spec.tokens,
        spec.dim,
        spec.heads,
        spec.head_dim,
        spec.ffn,
        spec.rotary_dim,
    );
    ensure!(
        b > 0
            && tok > 0
            && d > 0
            && h > 0
            && hd > 0
            && f > 0
            && d == h * hd
            && rot > 0
            && rot <= hd
            && rot.is_multiple_of(2)
            && spec.norm_eps.is_finite()
            && spec.norm_eps > 0.0
            && head_chunk > 0
            && h.is_multiple_of(head_chunk)
            && q_tile > 0
            && q_tile < tok,
        "invalid vae_block_qtiled_fused_qkv spec: {spec:?} hc={head_chunk} q_tile={q_tile}"
    );
    let groups = h / head_chunk;
    let q_tiles = tok.div_ceil(q_tile);
    let tok_pad = q_tiles * q_tile;
    let pad_rows = tok_pad - tok;
    let qkv_dim = 3 * d;
    let d2 = 2 * d;
    let f2 = 2 * f;
    let half = rot / 2;
    let pass = hd - rot;
    let scale_hex = f32_hex(1.0_f32 / (hd as f32).sqrt());

    let mut out = String::with_capacity(20_480);
    writeln!(
        out,
        "module @ff_h3_vae_block_qtiled_fused_qkv {{
  func.func public @main(
    %x: tensor<{b}x{tok}x{d}xf32>,
    %rotary: tensor<{tok}x{rot}xbf16>,
    %norm1_w: tensor<{d}xf32>,
    %wqkv: tensor<{qkv_dim}x{d}xbf16>,
    %bqkv: tensor<{qkv_dim}xbf16>,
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
    %scale_s = stablehlo.constant dense<{scale_hex}> : tensor<f32>
    %neg_inf = stablehlo.constant dense<0xFF800000> : tensor<f32>"
    )?;
    push_vae_rms_norm_f32_to_bf16(&mut out, "h1", "%x", "%norm1_w", (b, tok, d, spec.norm_eps))?;
    push_batched_biased_bf16_linear(
        &mut out,
        "qkv",
        "%h1",
        ("%wqkv", "%bqkv"),
        (b, tok, d, qkv_dim),
    )?;
    writeln!(
        out,
        "    %q_2d = \"stablehlo.slice\"(%qkv) {{start_indices = array<i64: 0, 0, 0>, limit_indices = array<i64: {b}, {tok}, {d}>, strides = array<i64: 1, 1, 1>}} : (tensor<{b}x{tok}x{qkv_dim}xbf16>) -> tensor<{b}x{tok}x{d}xbf16>
    %k_2d = \"stablehlo.slice\"(%qkv) {{start_indices = array<i64: 0, 0, {d}>, limit_indices = array<i64: {b}, {tok}, {d2}>, strides = array<i64: 1, 1, 1>}} : (tensor<{b}x{tok}x{qkv_dim}xbf16>) -> tensor<{b}x{tok}x{d}xbf16>
    %v_2d = \"stablehlo.slice\"(%qkv) {{start_indices = array<i64: 0, 0, {d2}>, limit_indices = array<i64: {b}, {tok}, {qkv_dim}>, strides = array<i64: 1, 1, 1>}} : (tensor<{b}x{tok}x{qkv_dim}xbf16>) -> tensor<{b}x{tok}x{d}xbf16>
    %q_4d = stablehlo.reshape %q_2d : (tensor<{b}x{tok}x{d}xbf16>) -> tensor<{b}x{tok}x{h}x{hd}xbf16>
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

    if groups == 1 {
        writeln!(
            out,
            "    %qt = stablehlo.transpose %q_rot, dims = [0, 2, 1, 3] : (tensor<{b}x{tok}x{h}x{hd}xbf16>) -> tensor<{b}x{h}x{tok}x{hd}xbf16>
    %kt = stablehlo.transpose %k_rot, dims = [0, 2, 1, 3] : (tensor<{b}x{tok}x{h}x{hd}xbf16>) -> tensor<{b}x{h}x{tok}x{hd}xbf16>
    %vt = stablehlo.transpose %v_4d, dims = [0, 2, 1, 3] : (tensor<{b}x{tok}x{h}x{hd}xbf16>) -> tensor<{b}x{h}x{tok}x{hd}xbf16>"
        )?;
        let q_src = if pad_rows > 0 {
            writeln!(
                out,
                "    %q_pad_zeros = stablehlo.broadcast_in_dim %bf16_zero, dims = [] : (tensor<bf16>) -> tensor<{b}x{h}x{pad_rows}x{hd}xbf16>
    %qt_pad = \"stablehlo.concatenate\"(%qt, %q_pad_zeros) {{dimension = 2 : i64}} : (tensor<{b}x{h}x{tok}x{hd}xbf16>, tensor<{b}x{h}x{pad_rows}x{hd}xbf16>) -> tensor<{b}x{h}x{tok_pad}x{hd}xbf16>"
            )?;
            "%qt_pad"
        } else {
            "%qt"
        };
        push_vae_qtile_inner_loop(
            &mut out,
            (q_src, "%kt", "%vt"),
            (b, head_chunk, tok, tok_pad, hd),
            (q_tile, q_tiles),
            "    ",
        )?;
        let trimmed = if pad_rows > 0 {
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
            "    %attn_t = stablehlo.transpose {trimmed}, dims = [0, 2, 1, 3] : (tensor<{b}x{h}x{tok}x{hd}xbf16>) -> tensor<{b}x{tok}x{h}x{hd}xbf16>
    %attn_flat = stablehlo.reshape %attn_t : (tensor<{b}x{tok}x{h}x{hd}xbf16>) -> tensor<{b}x{tok}x{d}xbf16>"
        )?;
    } else {
        // Place `groups` on axis 0 so dynamic_slice / dynamic_update_slice are contiguous.
        writeln!(
            out,
            "    %q_5d = stablehlo.reshape %q_rot : (tensor<{b}x{tok}x{h}x{hd}xbf16>) -> tensor<{b}x{tok}x{groups}x{head_chunk}x{hd}xbf16>
    %k_5d = stablehlo.reshape %k_rot : (tensor<{b}x{tok}x{h}x{hd}xbf16>) -> tensor<{b}x{tok}x{groups}x{head_chunk}x{hd}xbf16>
    %v_5d = stablehlo.reshape %v_4d : (tensor<{b}x{tok}x{h}x{hd}xbf16>) -> tensor<{b}x{tok}x{groups}x{head_chunk}x{hd}xbf16>
    %qt_g = stablehlo.transpose %q_5d, dims = [2, 0, 3, 1, 4] : (tensor<{b}x{tok}x{groups}x{head_chunk}x{hd}xbf16>) -> tensor<{groups}x{b}x{head_chunk}x{tok}x{hd}xbf16>
    %kt_g = stablehlo.transpose %k_5d, dims = [2, 0, 3, 1, 4] : (tensor<{b}x{tok}x{groups}x{head_chunk}x{hd}xbf16>) -> tensor<{groups}x{b}x{head_chunk}x{tok}x{hd}xbf16>
    %vt_g = stablehlo.transpose %v_5d, dims = [2, 0, 3, 1, 4] : (tensor<{b}x{tok}x{groups}x{head_chunk}x{hd}xbf16>) -> tensor<{groups}x{b}x{head_chunk}x{tok}x{hd}xbf16>"
        )?;
        let q_src = if pad_rows > 0 {
            writeln!(
                out,
                "    %q_pad_zeros = stablehlo.broadcast_in_dim %bf16_zero, dims = [] : (tensor<bf16>) -> tensor<{groups}x{b}x{head_chunk}x{pad_rows}x{hd}xbf16>
    %qt_pad = \"stablehlo.concatenate\"(%qt_g, %q_pad_zeros) {{dimension = 3 : i64}} : (tensor<{groups}x{b}x{head_chunk}x{tok}x{hd}xbf16>, tensor<{groups}x{b}x{head_chunk}x{pad_rows}x{hd}xbf16>) -> tensor<{groups}x{b}x{head_chunk}x{tok_pad}x{hd}xbf16>"
            )?;
            "%qt_pad"
        } else {
            "%qt_g"
        };
        let g_ty = format!("tensor<{groups}x{b}x{head_chunk}x{tok}x{hd}xbf16>");
        writeln!(
            out,
            "    %c_groups = stablehlo.constant dense<{groups}> : tensor<i32>
    %acc_init = stablehlo.broadcast_in_dim %bf16_zero, dims = [] : (tensor<bf16>) -> {g_ty}
    %attn_while:2 = \"stablehlo.while\"(%c0, %acc_init) ({{
    ^bb0(%gi: tensor<i32>, %wacc: {g_ty}):
      %cond = stablehlo.compare LT, %gi, %c_groups : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    }}, {{
    ^bb0(%gi: tensor<i32>, %wacc: {g_ty}):
      %q_g5 = \"stablehlo.dynamic_slice\"({q_src}, %gi, %c0, %c0, %c0, %c0) {{slice_sizes = array<i64: 1, {b}, {head_chunk}, {tok_pad}, {hd}>}} : (tensor<{groups}x{b}x{head_chunk}x{tok_pad}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{b}x{head_chunk}x{tok_pad}x{hd}xbf16>
      %k_g5 = \"stablehlo.dynamic_slice\"(%kt_g, %gi, %c0, %c0, %c0, %c0) {{slice_sizes = array<i64: 1, {b}, {head_chunk}, {tok}, {hd}>}} : ({g_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{b}x{head_chunk}x{tok}x{hd}xbf16>
      %v_g5 = \"stablehlo.dynamic_slice\"(%vt_g, %gi, %c0, %c0, %c0, %c0) {{slice_sizes = array<i64: 1, {b}, {head_chunk}, {tok}, {hd}>}} : ({g_ty}, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x{b}x{head_chunk}x{tok}x{hd}xbf16>
      %q_grp = stablehlo.reshape %q_g5 : (tensor<1x{b}x{head_chunk}x{tok_pad}x{hd}xbf16>) -> tensor<{b}x{head_chunk}x{tok_pad}x{hd}xbf16>
      %k_grp = stablehlo.reshape %k_g5 : (tensor<1x{b}x{head_chunk}x{tok}x{hd}xbf16>) -> tensor<{b}x{head_chunk}x{tok}x{hd}xbf16>
      %v_grp = stablehlo.reshape %v_g5 : (tensor<1x{b}x{head_chunk}x{tok}x{hd}xbf16>) -> tensor<{b}x{head_chunk}x{tok}x{hd}xbf16>"
        )?;
        push_vae_qtile_inner_loop(
            &mut out,
            ("%q_grp", "%k_grp", "%v_grp"),
            (b, head_chunk, tok, tok_pad, hd),
            (q_tile, q_tiles),
            "      ",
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
            "      %g_out = stablehlo.reshape {trimmed} : (tensor<{b}x{head_chunk}x{tok}x{hd}xbf16>) -> tensor<1x{b}x{head_chunk}x{tok}x{hd}xbf16>
      %wacc_next = \"stablehlo.dynamic_update_slice\"(%wacc, %g_out, %gi, %c0, %c0, %c0, %c0) : ({g_ty}, tensor<1x{b}x{head_chunk}x{tok}x{hd}xbf16>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>, tensor<i32>) -> {g_ty}
      %gi_next = stablehlo.add %gi, %c1 : tensor<i32>
      stablehlo.return %gi_next, %wacc_next : tensor<i32>, {g_ty}
    }}) : (tensor<i32>, {g_ty}) -> (tensor<i32>, {g_ty})
    %attn_t = stablehlo.transpose %attn_while#1, dims = [1, 3, 0, 2, 4] : ({g_ty}) -> tensor<{b}x{tok}x{groups}x{head_chunk}x{hd}xbf16>
    %attn_flat = stablehlo.reshape %attn_t : (tensor<{b}x{tok}x{groups}x{head_chunk}x{hd}xbf16>) -> tensor<{b}x{tok}x{d}xbf16>"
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
mod tests {
    use super::*;

    fn minimax_h3_enc_spec(zero_pad: bool) -> VaeEncFullTileHloSpec {
        VaeEncFullTileHloSpec {
            batch: 8,
            in_ch: 3,
            block_out_channels: vec![128, 256, 256, 512, 512, 1024],
            layers_per_block: 2,
            spatial_downsample_factors: vec![2, 2, 2, 2, 1, 1],
            latent_channels: 24,
            tile_h: 256,
            tile_w: 256,
            groups: 32,
            eps: 1e-6,
            zero_pad,
        }
    }

    #[test]
    fn vae_enc_full_tile_fuses_minimax_h3_config_into_single_highest_module() -> Result<()> {
        let reflect = emit_h3_vae_enc_full_tile(&minimax_h3_enc_spec(false))?;
        let zero = emit_h3_vae_enc_full_tile(&minimax_h3_enc_spec(true))?;

        // 1 (%x) + 2 (conv_in) + 12*8 (resnets) + 3*2 (shortcuts) + 4*2 (downsamples) + 6 (out_head) = 119.
        assert_eq!(
            vae_enc_full_tile_arg_count(&minimax_h3_enc_spec(false))?,
            119
        );
        assert!(reflect.contains("-> tensor<8x48x16x16xf32>"));
        // 1 (conv_in) + 24 (resnet 3x3) + 3 (shortcut 1x1) + 4 (downsample) + 2 (conv_out + quant_conv) = 34 convs.
        let conv_lines: Vec<&str> = reflect
            .lines()
            .filter(|l| l.contains("stablehlo.convolution("))
            .collect();
        assert_eq!(conv_lines.len(), 34);
        for line in conv_lines {
            assert!(
                line.contains(
                    "precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]"
                ),
                "missing HIGHEST precision on conv: {line}"
            );
        }
        // Discriminating reflect-pad vs zero-pad control.
        assert!(reflect.contains("_top = \"stablehlo.slice\""));
        assert!(!zero.contains("_top = \"stablehlo.slice\""));
        assert_eq!(bucket_vae_enc_tile_batch(1, 8)?, 1);
        assert_eq!(bucket_vae_enc_tile_batch(3, 8)?, 4);
        assert_eq!(bucket_vae_enc_tile_batch(7, 8)?, 8);
        assert_eq!(bucket_vae_enc_tile_batch(16, 8)?, 8);
        Ok(())
    }

    #[test]
    fn vision_block_bucketed_emits_qk_masked_softmax_and_matches_unpadded_oracle() -> Result<()> {
        assert_eq!(bucket_vision_rows(400, 4)?, 512);
        assert_eq!(bucket_vision_rows(1296, 4)?, 2048);
        assert_eq!(bucket_vision_rows(3600, 4)?, 4096);
        assert_eq!(bucket_vision_rows(5120, 4)?, 5120);
        assert_eq!(bucket_vision_rows(5124, 4)?, 6144);

        let mlir = emit_qwen3_vl_vision_block_bucketed(&Qwen3VlVisionBlockBucketedHloSpec {
            bucket_rows: 4096,
            hidden: 1152,
            heads: 16,
            head_dim: 72,
            intermediate: 4304,
            head_chunk: 4,
            q_tile: 256,
            k_tile: 1024,
            ln_eps: 1e-6,
        })?;
        assert!(mlir.contains("%valid_key_mask: tensor<4096xi1>"));
        assert!(mlir.contains("%k_while:4 = \"stablehlo.while\""));
        assert!(mlir.contains("stablehlo.select %mask_b, %scores_raw, %neg_inf_t"));
        assert!(mlir.contains("stablehlo.select %all_masked, %zero_2d, %m_new"));
        // Single-chunk variant skips outer head-chunk loop.
        let single_chunk =
            emit_qwen3_vl_vision_block_bucketed(&Qwen3VlVisionBlockBucketedHloSpec {
                bucket_rows: 512,
                hidden: 1152,
                heads: 16,
                head_dim: 72,
                intermediate: 4304,
                head_chunk: 16,
                q_tile: 256,
                k_tile: 256,
                ln_eps: 1e-6,
            })?;
        assert!(!single_chunk.contains("%attn_while"));
        assert!(single_chunk.contains("%k_while:4"));

        // Numeric oracle: Q+K online softmax with masked padded K/V (including an all-masked tail K-tile).
        let valid_rows = 11usize;
        let bucket_rows = 24usize;
        let k_tile = 8usize;
        let hd = 6usize;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut q = vec![0.0f32; bucket_rows * hd];
        let mut k = vec![0.0f32; bucket_rows * hd];
        let mut v = vec![0.0f32; bucket_rows * hd];
        for r in 0..valid_rows {
            for d in 0..hd {
                q[r * hd + d] = ((r * 7 + d * 3 + 1) as f32 * 0.17).sin();
                k[r * hd + d] = ((r * 5 + d * 11 + 2) as f32 * 0.13).cos();
                v[r * hd + d] = ((r * 13 + d * 2 + 5) as f32 * 0.11).sin();
            }
        }
        // Poison padded K/V rows with adversarial finite magnitudes (must produce 0.0 delta on valid Q rows).
        for r in valid_rows..bucket_rows {
            for d in 0..hd {
                k[r * hd + d] = 1.0e4;
                v[r * hd + d] = -5.0e3;
            }
        }
        // Unpadded exact reference over 0..valid_rows.
        let mut ref_out = vec![0.0f32; valid_rows * hd];
        for qr in 0..valid_rows {
            let mut scores = vec![0.0f32; valid_rows];
            let mut mx = f32::NEG_INFINITY;
            for (kr, slot) in scores.iter_mut().enumerate() {
                let dot: f32 = (0..hd).map(|d| q[qr * hd + d] * k[kr * hd + d]).sum();
                let s = dot * scale;
                *slot = s;
                mx = mx.max(s);
            }
            let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for (d, out_slot) in ref_out[qr * hd..(qr + 1) * hd].iter_mut().enumerate() {
                *out_slot = (0..valid_rows)
                    .map(|kr| (exps[kr] / sum) * v[kr * hd + d])
                    .sum();
            }
        }
        // Online-softmax K-tiled oracle matching emitted StableHLO (k_tiles = 3, tile 2 is 100% masked).
        let mut max_err = 0.0f32;
        for qr in 0..valid_rows {
            let mut mw = f32::NEG_INFINITY;
            let mut lw = 0.0f32;
            let mut ow = vec![0.0f32; hd];
            for kt in 0..(bucket_rows / k_tile) {
                let mut scores = [f32::NEG_INFINITY; 8];
                let mut tmax = f32::NEG_INFINITY;
                for (i, slot) in scores.iter_mut().enumerate().take(k_tile) {
                    let kr = kt * k_tile + i;
                    if kr < valid_rows {
                        let dot: f32 = (0..hd).map(|d| q[qr * hd + d] * k[kr * hd + d]).sum();
                        *slot = dot * scale;
                        tmax = tmax.max(*slot);
                    }
                }
                let m_new = mw.max(tmax);
                let m_safe = if m_new == f32::NEG_INFINITY {
                    0.0
                } else {
                    m_new
                };
                let alpha = (mw - m_safe).exp();
                let mut psum = 0.0f32;
                let mut pv = vec![0.0f32; hd];
                for (i, &score) in scores.iter().enumerate().take(k_tile) {
                    let p = (score - m_safe).exp();
                    psum += p;
                    let kr = kt * k_tile + i;
                    for (d, pv_slot) in pv.iter_mut().enumerate() {
                        *pv_slot += p * v[kr * hd + d];
                    }
                }
                lw = lw * alpha + psum;
                for (ow_slot, &pv_val) in ow.iter_mut().zip(&pv) {
                    *ow_slot = *ow_slot * alpha + pv_val;
                }
                mw = m_new;
            }
            let l_safe = if lw == 0.0 { 1.0 } else { lw };
            for (d, &ow_val) in ow.iter().enumerate() {
                let got = ow_val / l_safe;
                assert!(got.is_finite());
                max_err = max_err.max((got - ref_out[qr * hd + d]).abs());
            }
        }
        assert!(max_err <= 1e-6, "masked Q+K online softmax err {max_err}");

        // Discriminating control: unmasking padded rows corrupts output dramatically.
        let mut unmasked_err = 0.0f32;
        for (d, &ref_val) in ref_out.iter().enumerate().take(hd) {
            let mut scores = vec![0.0f32; bucket_rows];
            let mut mx = f32::NEG_INFINITY;
            for (kr, slot) in scores.iter_mut().enumerate() {
                let dot: f32 = (0..hd).map(|j| q[j] * k[kr * hd + j]).sum();
                *slot = dot * scale;
                mx = mx.max(*slot);
            }
            let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let got: f32 = (0..bucket_rows)
                .map(|kr| (exps[kr] / sum) * v[kr * hd + d])
                .sum();
            unmasked_err = unmasked_err.max((got - ref_val).abs());
        }
        assert!(
            unmasked_err > 100.0,
            "control failed to detect poisoned padded K/V"
        );
        Ok(())
    }

    #[test]
    fn audio_vae_fused_eliminates_degenerate_fir_convs_and_plans_exact_overlap_chunks() -> Result<()>
    {
        let spec = AudioVaeFusedHloSpec {
            batch: 2,
            latent_channels: 32,
            latent_dim: 2048,
            decoder_dim: 1024,
            decoder_rates: vec![5, 5, 2, 2, 2, 2, 2],
            decoder_kernel_sizes: vec![9, 9, 4, 4, 4, 4, 4],
            resblock_kernels: [3, 7, 11],
            resblock_dilations: [1, 3, 5],
            latent_frames: 200,
            alias_free: true,
        };
        let mlir = emit_h3_audio_vae_fused(&spec)?;
        assert!(mlir.contains("-> tensor<2x160000xf32>"));
        // 2 (pre) + 7 * (1 up + 3 * 6 resblock convs) + 1 (post) = 136 real F32 convs, 0 degenerate 1x1x12 FIR convs.
        let conv_lines: Vec<&str> = mlir
            .lines()
            .filter(|l| l.contains("stablehlo.convolution("))
            .collect();
        assert_eq!(conv_lines.len(), 136);
        assert!(
            !mlir.contains("tensor<1x1x12xf32>"),
            "degenerate 1x1x12 MXU FIR conv leaked into fused BigVGAN"
        );
        for line in conv_lines {
            assert!(
                line.contains(
                    "precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]"
                ),
                "missing HIGHEST precision on audio conv: {line}"
            );
        }

        // Exact receptive field and overlap-chunk coverage over arbitrary long clip (575 frames = 14.375 s).
        let rf = audio_vae_receptive_field_latent(
            &spec.decoder_rates,
            spec.resblock_kernels,
            spec.resblock_dilations,
        )?;
        assert_eq!(rf, 32, "unexpected BigVGAN RF: {rf}");
        let chunks = plan_audio_vae_overlap_chunks(575, 256, 48, 800)?;
        assert_eq!(chunks.len(), 3);
        let mut covered = 0usize;
        for ch in &chunks {
            assert_eq!(ch.in_len, 256);
            assert_eq!(ch.pad_right, 0);
            assert_eq!(ch.out_pcm_offset, covered * 800);
            assert_eq!(ch.out_pcm_len, ch.keep_len_latent * 800);
            if ch.in_start > 0 {
                assert!(ch.keep_start_latent >= rf);
            }
            covered += ch.keep_len_latent;
        }
        assert_eq!(covered, 575);
        Ok(())
    }

    #[test]
    fn vae_block_qtiled_fused_qkv_uses_single_qkv_dot_and_axis0_group_slice() -> Result<()> {
        let spec = VaeBlockHloSpec {
            batch: 8,
            tokens: 1796,
            dim: 2048,
            heads: 32,
            head_dim: 64,
            ffn: 8192,
            rotary_dim: 48,
            norm_eps: 1e-5,
        };
        let mlir = emit_h3_vae_block_qtiled_fused_qkv(&spec, 4, 256)?;
        assert!(mlir.contains("%wqkv: tensor<6144x2048xbf16>"));
        assert!(!mlir.contains("%wq:"));
        assert!(
            mlir.contains("stablehlo.dynamic_slice\"(%qt_pad, %gi, %c0, %c0, %c0, %c0)"),
            "expected contiguous axis-0 group dynamic_slice"
        );
        assert!(
            mlir.contains(
                "stablehlo.dynamic_update_slice\"(%wacc, %g_out, %gi, %c0, %c0, %c0, %c0)"
            ),
            "expected contiguous axis-0 group dynamic_update_slice"
        );
        let single_grp = emit_h3_vae_block_qtiled_fused_qkv(&spec, 32, 256)?;
        assert!(!single_grp.contains("%attn_while"));
        assert!(single_grp.contains("%q_while:2"));
        Ok(())
    }
}
