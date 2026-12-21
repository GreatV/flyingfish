mod flow;
mod vocoder;

use crate::backend::gpu::Device;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::models::music3::Music3SynWeights;
use crate::backend::gpu::{CudaFunction, DevicePtr, DevicePtrMut, PushKernelArg};
use crate::backend::gpu::{CudaSlice, CudaView, CudaViewMut};
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::sync::Arc;

/// Publisher Linear and Conv1d bias is added before the BF16 output round.
pub(crate) const BIAS_MODE: crate::backend::gpu::ops::linear::LinearBiasMode =
    crate::backend::gpu::ops::linear::LinearBiasMode::BeforeOutputRound;

/// Native MiniMax-Music3 synthesis engine: condition encoder, BF16 flow
/// transformer, FlowMatchEuler scheduler and vocoder, fed the condition
/// stream produced by the autoregressive stage. Linears use the shared
/// `Blas::linear_bf16` with F32 accumulation and no TF32; attention uses
/// the shared BF16 Flash prefill path.
pub struct Music3Syn {
    pub spec: crate::models::music3::SynSpec,
    pub weights: Music3SynWeights,
    pub stream: Arc<crate::backend::gpu::CudaStream>,
    pub blas: crate::backend::gpu::ops::blas::Blas,
    concat: CudaFunction,
    tail: CudaFunction,
    layernorm: CudaFunction,
    fourier: CudaFunction,
    rotary: CudaFunction,
    silu: CudaFunction,
    silu_mul: CudaFunction,
    add_scale: CudaFunction,
    cond_sum: CudaFunction,
    pad_rows_n: CudaFunction,
    nearest_rows: CudaFunction,
    snake_rows: CudaFunction,
    tanh_fn: CudaFunction,
    transpose: CudaFunction,
    pack_heads: CudaFunction,
    im2col: CudaFunction,
    conv_transpose: CudaFunction,
    guided_euler: CudaFunction,
    attention: crate::backend::gpu::ops::attention::flash::Flash,
    cond_weights: CudaSlice<bf16>,
    cond_scale: f32,
    guidance_scale: f32,
    vocoder_folds: VocoderFolds,
    max_length: usize,
}

/// One conv1d call site on the published folded [out, in*k] layout.
pub struct Conv1dSite<'a> {
    pub w: &'a CudaSlice<bf16>,
    pub x: &'a CudaSlice<bf16>,
    pub rows: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub out: &'a mut CudaSlice<bf16>,
    pub bias: &'a CudaSlice<u8>,
    pub dilation: usize,
    pub padded: &'a mut CudaSlice<bf16>,
    pub cols: &'a mut CudaSlice<bf16>,
}

/// k=3 condition conv call site on the published [out, in*3] bytes.
struct K3Site<'a> {
    w: &'a CudaSlice<u8>,
    x: &'a CudaSlice<bf16>,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    out: &'a mut CudaSlice<bf16>,
    bias: &'a CudaSlice<u8>,
    padded: &'a mut CudaSlice<bf16>,
    cols: &'a mut CudaSlice<bf16>,
}

/// Preallocated activation buffers for the synthesis path, sized at load
/// for `max_length` latents (pair rows = 2 * (max_length + 1) tokens).
pub struct Workspace {
    pub hidden: CudaSlice<bf16>,
    pub pre: CudaSlice<bf16>,
    pub wide: CudaSlice<bf16>,
    pub norm: CudaSlice<bf16>,
    pub q: CudaSlice<bf16>,
    pub k: CudaSlice<bf16>,
    pub v: CudaSlice<bf16>,
    pub attn: CudaSlice<bf16>,
    pub ff_buf: CudaSlice<bf16>,
    pub ff_gated: CudaSlice<bf16>,
    pub ff_out: CudaSlice<bf16>,
    pub proj: CudaSlice<bf16>,
    pub post: CudaSlice<bf16>,
    pub fourier: CudaSlice<bf16>,
    pub t1: CudaSlice<bf16>,
    pub temb: CudaSlice<bf16>,
    pub x: CudaSlice<bf16>,
    pub pair_v_c: CudaSlice<bf16>,
    pub pair_v_u: CudaSlice<bf16>,
    pub cond: CudaSlice<bf16>,
    pub zeros_cond: CudaSlice<bf16>,
    pub cond_fused: CudaSlice<bf16>,
    pub cond_conv: CudaSlice<bf16>,
    pub cond_pad: CudaSlice<bf16>,
    pub cond_cols: CudaSlice<bf16>,
    pub rotary_cos: CudaSlice<bf16>,
    pub rotary_sin: CudaSlice<bf16>,
    pub voc_x: CudaSlice<bf16>,
    pub voc_dec: CudaSlice<bf16>,
    pub voc_cur: CudaSlice<bf16>,
    pub voc_next: CudaSlice<bf16>,
    pub voc_sn1: CudaSlice<bf16>,
    pub voc_conv: CudaSlice<bf16>,
    pub voc_sn2: CudaSlice<bf16>,
    pub voc_gated: CudaSlice<bf16>,
    pub voc_pad: CudaSlice<bf16>,
    pub voc_cols: CudaSlice<bf16>,
    pub voc_out: CudaSlice<bf16>,
}

fn bf16_matrix(
    bytes: &CudaSlice<u8>,
    s: &Arc<crate::backend::gpu::CudaStream>,
    rows: usize,
    cols: usize,
) -> Result<Tensor<bf16, 2>> {
    ensure!(
        bytes.len() == rows * cols * 2,
        "BF16 weight byte extent mismatch"
    );
    unsafe {
        Tensor::new(
            bytes.device_ptr(s).0,
            [u32::try_from(rows)?, u32::try_from(cols)?],
            [cols as u64, 1],
            (rows * cols * 2) as u64,
        )
    }
}

fn bf16_bias(
    bytes: &CudaSlice<u8>,
    s: &Arc<crate::backend::gpu::CudaStream>,
    len: usize,
) -> Result<Tensor<bf16, 1>> {
    ensure!(bytes.len() == len * 2, "BF16 bias byte extent mismatch");
    unsafe { Tensor::new(bytes.device_ptr(s).0, [len as u32], [1], (len * 2) as u64) }
}

impl Music3Syn {
    pub(in crate::backend::gpu) fn transpose_symbol(
        arch: &crate::backend::setup::DeviceArchitecture,
        streams: usize,
    ) -> &'static str {
        if streams == 64
            && matches!(
                arch,
                crate::backend::setup::DeviceArchitecture::Cuda(75 | 80 | 86 | 90 | 120 | 121)
            )
        {
            "transpose_bf16_tile16"
        } else {
            "transpose_bf16"
        }
    }

    pub fn load(dir: &std::path::Path, d: &Device, max_length: usize) -> Result<Self> {
        ensure!(
            !d.info.arch.fp16_stored_half(),
            "Music3Syn requires native BF16 support; device architecture {} uses FP16 stored half",
            d.info.arch
        );
        let spec = crate::models::music3::SynSpec::read(dir)?;
        let weights = Music3SynWeights::load(dir, &spec, d)?;
        #[cfg(feature = "cuda")]
        let mut blas = {
            let ops = crate::backend::gpu::ops::common::Ops::new(&d.ctx)?;
            let closure = std::rc::Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
                false,
                "Music3Syn setup".into(),
            ));
            crate::backend::gpu::ops::blas::Blas::new(d, &ops, std::path::Path::new(""), closure)?
        };
        #[cfg(feature = "rocm")]
        let mut blas = crate::backend::gpu::ops::blas::Blas::new(Arc::clone(&d.stream))?;
        // All BF16 GEMMs share the Blas handle and accumulate in F32.
        let common = crate::backend::gpu::cubin::module(&d.ctx, "q38_common")?;
        let act = crate::backend::gpu::cubin::module(&d.ctx, "act")?;
        let rope = crate::backend::gpu::cubin::module(&d.ctx, "rope")?;
        let kernel = |m: &std::sync::Arc<crate::backend::gpu::CudaModule>, name: &str| {
            m.load_function(name)
                .with_context(|| format!("loading kernel {name}"))
        };
        let logits_bytes = d.stream.clone_dtoh(&weights.cond.layer_weight_logits)?;
        let logits: Vec<bf16> = logits_bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16::from_le_bytes([c[0], c[1]]))
            .collect();
        let exp_sum: f32 = logits.iter().map(|l| l.to_f32().exp()).sum();
        let softmax: Vec<bf16> = logits
            .iter()
            .map(|l| bf16::from_f32(l.to_f32().exp() / exp_sum))
            .collect();
        let cond_weights = d.stream.clone_htod(&softmax)?;
        let scale_bytes = d.stream.clone_dtoh(&weights.cond.layer_scale)?;
        let cond_scale = bf16::from_le_bytes(scale_bytes[0..2].try_into()?).to_f32();
        let wn_fold = kernel(&common, "weight_norm_fold_bf16")?;
        let s = &d.stream;
        let fold = |g: &CudaSlice<u8>, v: &CudaSlice<u8>, channels: usize, rest: usize| {
            fold_weight_norm(s, &wn_fold, g, v, channels, rest)
        };
        let vc = &weights.vocoder;
        let hidden = spec.decoder_hidden as usize;
        let input_dim = spec.decoder_input as usize;
        // The encoder conv is not weight-normed: the published [out, in*k]
        // bytes are the folded layout already.
        let conv_in_w = fold(&vc.conv_in_g, &vc.conv_in_v, hidden, input_dim * 7)?;
        let mut blocks = Vec::with_capacity(vc.blocks.len());
        let mut stage_in = hidden;
        for vb in vc.blocks.iter().zip(&spec.upsampling) {
            let (block, ratio) = vb;
            let stage_out = stage_in / 2;
            let stride = *ratio as usize;
            let conv_t_w = fold(
                &block.conv_t_g,
                &block.conv_t_v,
                stage_in,
                stage_out * 2 * stride,
            )?;
            let mut units = Vec::with_capacity(block.units.len());
            for u in &block.units {
                let c1_w = fold(&u.c1_g, &u.c1_v, stage_out, stage_out * 7)?;
                let c2_w = fold(&u.c2_g, &u.c2_v, stage_out, stage_out)?;
                units.push(VocoderUnitFold { c1_w, c2_w });
            }
            blocks.push(VocoderBlockFold { conv_t_w, units });
            stage_in = stage_out;
        }
        let tail_dim = stage_in;
        let conv_out_w = fold(&vc.conv_out_g, &vc.conv_out_v, 1, tail_dim * 7)?;
        let vocoder_folds = VocoderFolds {
            conv_in_w,
            blocks,
            conv_out_w,
        };
        let flow_heads = spec.flow_heads as usize;
        let flow_head_dim = spec.flow_head_dim as usize;
        let attention = crate::backend::gpu::ops::attention::flash::Flash::new_with_score(
            d.stream.clone(),
            2 * (max_length + 1),
            flow_heads,
            flow_heads,
            flow_head_dim,
            crate::backend::gpu::ops::attention::flash::Score::from_tokens(
                1.0 / (flow_head_dim as f32).sqrt(),
                None,
            )?,
            2 * (max_length + 1),
        )?;
        let mut prepare = |rows: usize, output: usize, input: usize, bias: &CudaSlice<u8>| {
            blas.prepare_biased(
                u32::try_from(rows)?,
                u32::try_from(output)?,
                u32::try_from(input)?,
                bf16_bias(bias, &d.stream, output)?,
                BIAS_MODE,
            )
        };
        let dim = spec.flow_dim() as usize;
        let ff = spec.flow_ff_inner as usize;
        prepare(1, dim, spec.fourier_dim as usize, &weights.flow.time_l1_b)?;
        prepare(1, dim, dim, &weights.flow.time_l2_b)?;
        for block in &weights.flow.blocks {
            for rows in [max_length + 1, 2 * (max_length + 1)] {
                prepare(rows, 2 * ff, dim, &block.ff_in_b)?;
                prepare(rows, dim, ff, &block.ff_out_b)?;
            }
        }
        let mut condition_plans = 0usize;
        for frames in 1..=max_length {
            if spec.latent_length(frames)? == max_length {
                prepare(
                    frames,
                    spec.cond_out as usize,
                    spec.cond_hidden as usize * 3,
                    &weights.cond.proj_b,
                )?;
                condition_plans += 1;
            }
        }
        ensure!(condition_plans > 0, "no condition shape for BF16 plans");
        let streams = spec.vocoder_stream_channels() as usize;
        let input_dim = spec.decoder_input as usize;
        let mut rows = max_length;
        let mut voc_dim = spec.decoder_hidden as usize;
        prepare(rows, input_dim, streams, &weights.vocoder.dec_in_proj_b)?;
        prepare(rows, voc_dim, input_dim * 7, &weights.vocoder.conv_in_b)?;
        for (index, ratio) in spec.upsampling.iter().enumerate() {
            rows *= *ratio as usize;
            voc_dim /= 2;
            for unit in &weights.vocoder.blocks[index].units {
                prepare(rows, voc_dim, voc_dim * 7, &unit.c1_b)?;
                prepare(rows, voc_dim, voc_dim, &unit.c2_b)?;
            }
        }
        prepare(rows, 1, voc_dim * 7, &weights.vocoder.conv_out_b)?;
        Ok(Self {
            spec,
            weights,
            stream: d.stream.clone(),
            blas,
            concat: kernel(&common, "concat_channels_bf16")?,
            tail: kernel(&common, "transpose_residual_bf16")?,
            layernorm: kernel(&common, "q38_layer_norm")?,
            fourier: kernel(&common, "fourier_time_bf16")?,
            rotary: kernel(&rope, "partial_rotary_bf16")?,
            silu: kernel(&act, "silu_bf16")?,
            silu_mul: kernel(&act, "silu_mul")?,
            add_scale: kernel(&common, "add_scale_bf16")?,
            cond_sum: kernel(&common, "weighted_layer_sum_bf16")?,
            pad_rows_n: kernel(&common, "pad_rows_n_bf16")?,
            nearest_rows: kernel(&common, "nearest_rows_bf16")?,
            snake_rows: kernel(&common, "snake_rows_bf16")?,
            tanh_fn: kernel(&common, "tanh_bf16")?,
            transpose: kernel(&common, Self::transpose_symbol(&d.info.arch, streams))?,
            pack_heads: kernel(&common, "pack_heads_bf16")?,
            im2col: kernel(&common, "conv_im2col_bf16")?,
            conv_transpose: kernel(&common, "conv_transpose_rows_bf16")?,
            guided_euler: kernel(&common, "guided_euler_bf16")?,
            attention,
            cond_weights,
            cond_scale,
            // Guidance 1.7 and 30 steps are the model definition's
            // denoise defaults (denoise.py), not published config keys.
            guidance_scale: 1.7,
            vocoder_folds,
            max_length,
        })
    }

    fn linear(
        &self,
        weight: &CudaSlice<u8>,
        out_rows: usize,
        in_cols: usize,
        input: &CudaView<bf16>,
        rows: usize,
        out: &mut CudaViewMut<bf16>,
    ) -> Result<()> {
        self.linear_impl(weight, [out_rows, in_cols], input, rows, out, None)
    }

    pub(crate) fn linear_biased(
        &self,
        weight: &CudaSlice<u8>,
        shape: [usize; 2],
        input: &CudaView<bf16>,
        rows: usize,
        out: &mut CudaViewMut<bf16>,
        bias: &CudaSlice<u8>,
    ) -> Result<()> {
        self.linear_impl(weight, shape, input, rows, out, Some(bias))
    }

    fn linear_impl(
        &self,
        weight: &CudaSlice<u8>,
        shape: [usize; 2],
        input: &CudaView<bf16>,
        rows: usize,
        out: &mut CudaViewMut<bf16>,
        bias: Option<&CudaSlice<u8>>,
    ) -> Result<()> {
        let [out_rows, in_cols] = shape;
        let mut view = TensorMut(unsafe {
            Tensor::new(
                out.device_ptr_mut(&self.stream).0,
                [rows as u32, out_rows as u32],
                [out_rows as u64, 1],
                (rows * out_rows * 2) as u64,
            )?
        });
        let weight = bf16_matrix(weight, &self.stream, out_rows, in_cols)?;
        let input = unsafe {
            Tensor::new(
                input.device_ptr(&self.stream).0,
                [rows as u32, in_cols as u32],
                [in_cols as u64, 1],
                (rows * in_cols * 2) as u64,
            )?
        };
        match bias {
            Some(bias) => self.blas.linear_biased(
                weight,
                bf16_bias(bias, &self.stream, out_rows)?,
                input,
                &mut view,
                BIAS_MODE,
            ),
            None => self.blas.linear_bf16(weight, input, &mut view),
        }
    }

    /// Flow sigma schedule for `steps` Euler steps: numpy-semantics
    /// linspace(steps ascending 1/steps..1 in f64, cast f32) with the
    /// terminal 0 first, 31 entries for 30 steps.
    pub fn sigma_schedule(steps: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; steps + 1];
        let start = 1.0f64 / steps as f64;
        let step = (1.0 - start) / (steps as f64 - 1.0);
        for i in 0..steps {
            out[i + 1] = (start + i as f64 * step) as f32;
        }
        out[steps] = 1.0;
        out
    }
}

/// Folded vocoder weights on the published layouts: conv weights
/// [out, in*k], transposed conv weights [in, out*k].
pub struct VocoderFolds {
    pub conv_in_w: CudaSlice<bf16>,
    pub blocks: Vec<VocoderBlockFold>,
    pub conv_out_w: CudaSlice<bf16>,
}

pub struct VocoderBlockFold {
    pub conv_t_w: CudaSlice<bf16>,
    pub units: Vec<VocoderUnitFold>,
}

pub struct VocoderUnitFold {
    pub c1_w: CudaSlice<bf16>,
    pub c2_w: CudaSlice<bf16>,
}

impl Music3Syn {
    pub fn workspace(
        spec: &crate::models::music3::SynSpec,
        d: &Device,
        max_length: usize,
    ) -> Result<Workspace> {
        build_workspace(spec, d, max_length)
    }
}

fn build_workspace(
    spec: &crate::models::music3::SynSpec,
    d: &Device,
    max_length: usize,
) -> Result<Workspace> {
    let s = &d.stream;
    let alloc = |n: usize| -> Result<CudaSlice<bf16>> { Ok(unsafe { s.alloc(n.max(1))? }) };
    let dim = spec.flow_dim() as usize;
    let concat_width = spec.concat_channels() as usize;
    let channels = spec.in_channels as usize;
    let cond_dim = spec.condition_dim as usize;
    let cond_hidden = spec.cond_hidden as usize;
    let ff = spec.flow_ff_inner as usize;
    let tokens = max_length + 1;
    let pair = 2 * tokens;
    let rotary_dim = spec.rotary_dim as usize;
    let streams = spec.vocoder_stream_channels() as usize;
    let decoder_input = spec.decoder_input as usize;
    // frames that produce max_length latent rows (inverse of latent_length)
    let cond_frames = (max_length as u64 * spec.input_rate as u64 * spec.output_hop as u64)
        .div_ceil(spec.output_rate as u64 * spec.input_hop as u64) as usize;
    let decoder_hidden = spec.decoder_hidden as usize;
    let voc_total: usize = spec.upsampling.iter().map(|r| *r as usize).product();
    // Largest vocoder stage extent over all blocks and both endpoints,
    // and the conv1d scratch extents (kernel 7, dilations 1/3/9).
    let mut voc_stage = max_length * decoder_hidden.max(decoder_input);
    let mut voc_pad = 0usize;
    let mut voc_cols = 0usize;
    {
        let mut note = |rows: usize, in_dim: usize, dilation: usize| {
            voc_pad = voc_pad.max((rows + 6 * dilation) * in_dim);
            voc_cols = voc_cols.max(rows * in_dim * 7);
        };
        note(max_length, decoder_input, 1);
        note(
            max_length * voc_total,
            1.max(spec.decoder_hidden as usize >> spec.upsampling.len()),
            1,
        );
        let (mut rows, mut dim) = (max_length, decoder_hidden);
        for r in spec.upsampling.iter() {
            rows *= *r as usize;
            dim /= 2;
            voc_stage = voc_stage.max(rows * dim);
            for dilation in [1usize, 3, 9] {
                note(rows, dim, dilation);
            }
        }
    }
    let half = rotary_dim / 2;
    let mut cos = Vec::with_capacity(tokens * rotary_dim);
    let mut sin = Vec::with_capacity(tokens * rotary_dim);
    for pos in 0..tokens {
        let freqs: Vec<f32> = (0..half)
            .map(|i| pos as f32 / 10000.0f32.powf((2 * i) as f32 / rotary_dim as f32))
            .collect();
        for _ in 0..2 {
            for f in &freqs {
                cos.push(bf16::from_f32(f.cos()));
                sin.push(bf16::from_f32(f.sin()));
            }
        }
    }
    Ok(Workspace {
        hidden: alloc(2 * max_length * concat_width)?,
        pre: alloc(2 * max_length * concat_width)?,
        wide: alloc(pair * dim)?,
        norm: alloc(pair * dim)?,
        q: alloc(pair * dim)?,
        k: alloc(pair * dim)?,
        v: alloc(pair * dim)?,
        attn: alloc(pair * dim)?,
        ff_buf: alloc(pair * 2 * ff)?,
        ff_gated: alloc(pair * ff)?,
        ff_out: alloc(pair * dim)?,
        proj: alloc(2 * max_length * channels)?,
        post: alloc(2 * max_length * channels)?,
        fourier: alloc(spec.fourier_dim as usize)?,
        t1: alloc(dim)?,
        temb: alloc(dim)?,
        x: alloc(channels * max_length)?,
        pair_v_c: alloc(channels * max_length)?,
        pair_v_u: alloc(channels * max_length)?,
        cond: alloc(max_length * cond_dim)?,
        zeros_cond: s.alloc_zeros(max_length * cond_dim)?,
        cond_fused: alloc(cond_frames * cond_hidden)?,
        cond_conv: alloc(cond_frames * cond_dim)?,
        cond_pad: alloc((cond_frames + 2) * cond_hidden)?,
        cond_cols: alloc(cond_frames * cond_hidden * 3)?,
        rotary_cos: s.clone_htod(&cos)?,
        rotary_sin: s.clone_htod(&sin)?,
        voc_x: alloc(max_length * streams)?,
        voc_dec: alloc(max_length * decoder_input)?,
        voc_cur: alloc(voc_stage)?,
        voc_next: alloc(voc_stage)?,
        voc_sn1: alloc(voc_stage)?,
        voc_conv: alloc(voc_stage)?,
        voc_sn2: alloc(voc_stage)?,
        voc_gated: alloc(voc_stage)?,
        voc_pad: alloc(voc_pad)?,
        voc_cols: alloc(voc_cols)?,
        voc_out: alloc(max_length * voc_total)?,
    })
}

fn fold_weight_norm(
    s: &Arc<crate::backend::gpu::CudaStream>,
    fold: &CudaFunction,
    g: &CudaSlice<u8>,
    v: &CudaSlice<u8>,
    channels: usize,
    rest: usize,
) -> Result<CudaSlice<bf16>> {
    // g is [C, 1, 1] bytes: C contiguous floats, read by the kernel directly.
    let mut folded: CudaSlice<bf16> = unsafe { s.alloc(channels * rest)? };
    unsafe {
        s.launch_builder(fold)
            .arg(g)
            .arg(v)
            .arg(&mut folded)
            .arg(&(channels as i64))
            .arg(&(rest as i64))
            .launch(crate::backend::gpu::ops::common::grid(channels, 256))?;
    }
    Ok(folded)
}
