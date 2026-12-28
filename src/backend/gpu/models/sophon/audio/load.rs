use super::{
    CHUNK, FFN_N, FLAT_N, HIDDEN, Kernels, LAYERS, LayerF32, LayerW, LnAffine, MAX_CONV, MEL_BINS,
    META, MID_N, PROJ_H_N, RMS_EPS, STACK_N, TEXT_N, Work, pointer,
};
use crate::backend::gpu::cubin;
use crate::backend::gpu::ops::common as ops;
use crate::backend::gpu::ops::common::GeluMode;
use crate::backend::gpu::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use crate::models::sophon::AudioStack;
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use std::sync::Arc;

pub(super) fn load_kernels(
    ctx: &Arc<crate::backend::gpu::CudaContext>,
    fp16: bool,
) -> Result<Kernels> {
    let speech = cubin::module(ctx, "speech_ops")?;
    let common = cubin::module(ctx, "q38_common")?;
    let vision = cubin::module(ctx, "vision_ops")?;
    let norm = cubin::module(ctx, "norm")?;
    let act = cubin::module(ctx, "act")?;
    let residual = norm.load_function("residual")?;
    let rms = norm.load_function("rms_norm")?;
    let silu = act.load_function("silu_mul_split")?;
    Ok(Kernels {
        conv: speech.load_function("speech_conv2d_f32")?,
        transpose_f32: common.load_function("transpose_f32")?,
        transpose_bf16: common.load_function("transpose_bf16")?,
        pack: common.load_function("pack_heads_bf16")?,
        upcast: vision.load_function("vision_upcast_f32")?,
        downcast: vision.load_function("vision_downcast_f32_to_bf16_checked")?,
        downcast_f16: vision.load_function("vision_downcast_f32_to_f16_checked")?,
        gelu_f16: common.load_function("q38_gelu_f16")?,
        layer_norm_f16: common.load_function("q38_layer_norm_f16")?,
        rms,
        silu,
        residual,
        fp16,
        common_module: common,
        vision_module: vision,
        norm_module: norm,
        act_module: act,
    })
}

#[cfg(feature = "cuda")]
pub(super) fn new_blas(
    device: &crate::backend::gpu::Device,
    _stream: &Arc<CudaStream>,
) -> Result<crate::backend::gpu::ops::blas::Blas> {
    let ops = crate::backend::gpu::ops::common::Ops::new(&device.ctx)?;
    let closure = std::rc::Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
        false,
        "sophon audio".into(),
    ));
    let runtime = std::env::temp_dir();
    crate::backend::gpu::ops::blas::Blas::new(device, &ops, &runtime, closure)
}

#[cfg(feature = "rocm")]
pub(super) fn new_blas(
    _device: &crate::backend::gpu::Device,
    stream: &Arc<CudaStream>,
) -> Result<crate::backend::gpu::ops::blas::Blas> {
    crate::backend::gpu::ops::blas::Blas::new(stream.clone())
}

pub(super) fn alloc_work(stream: &Arc<CudaStream>) -> Result<Work> {
    Ok(Work {
        mel: stream.alloc_zeros(MEL_BINS * CHUNK)?,
        f32_a: stream.alloc_zeros(MAX_CONV)?,
        f32_b: stream.alloc_zeros(MAX_CONV)?,
        scratch: stream.alloc_zeros(MAX_CONV)?,
        nchw: stream.alloc_zeros(MAX_CONV)?,
        flat: stream.alloc_zeros(FLAT_N)?,
        hidden: stream.alloc_zeros(HIDDEN)?,
        normed: stream.alloc_zeros(HIDDEN)?,
        q: stream.alloc_zeros(HIDDEN)?,
        k: stream.alloc_zeros(HIDDEN)?,
        v: stream.alloc_zeros(HIDDEN)?,
        attn: stream.alloc_zeros(HIDDEN)?,
        ffn: stream.alloc_zeros(FFN_N)?,
        ffn_act: stream.alloc_zeros(FFN_N)?,
        packed_k: stream.alloc_zeros(HIDDEN)?,
        packed_v: stream.alloc_zeros(HIDDEN)?,
        stack: stream.alloc_zeros(STACK_N)?,
        pre: stream.alloc_zeros(STACK_N)?,
        proj_h: stream.alloc_zeros(PROJ_H_N)?,
        value: stream.alloc_zeros(MID_N)?,
        gate: stream.alloc_zeros(MID_N)?,
        mid: stream.alloc_zeros(MID_N)?,
        proj_out: stream.alloc_zeros(TEXT_N)?,
    })
}

pub(super) fn upload_layers(
    stream: &Arc<CudaStream>,
    stack: &AudioStack,
    narrow: bool,
) -> Result<Vec<LayerW>> {
    let mut layers = Vec::with_capacity(LAYERS);
    for (index, layer) in stack.layers.iter().enumerate() {
        let prefix = format!("audio_tower.layers.{index}");
        layers.push(LayerW {
            norm1_w: upload_bf16(
                stream,
                &format!("{prefix}.self_attn_layer_norm.weight"),
                &layer.norm1_w,
                narrow,
            )?,
            norm1_b: upload_bf16(
                stream,
                &format!("{prefix}.self_attn_layer_norm.bias"),
                &layer.norm1_b,
                narrow,
            )?,
            q_w: upload_bf16(
                stream,
                &format!("{prefix}.self_attn.q_proj.weight"),
                &layer.q_w,
                narrow,
            )?,
            q_b: upload_bf16(
                stream,
                &format!("{prefix}.self_attn.q_proj.bias"),
                &layer.q_b,
                narrow,
            )?,
            k_w: upload_bf16(
                stream,
                &format!("{prefix}.self_attn.k_proj.weight"),
                &layer.k_w,
                narrow,
            )?,
            k_b: upload_bf16(
                stream,
                &format!("{prefix}.self_attn.k_proj.bias"),
                &layer.k_b,
                narrow,
            )?,
            v_w: upload_bf16(
                stream,
                &format!("{prefix}.self_attn.v_proj.weight"),
                &layer.v_w,
                narrow,
            )?,
            v_b: upload_bf16(
                stream,
                &format!("{prefix}.self_attn.v_proj.bias"),
                &layer.v_b,
                narrow,
            )?,
            o_w: upload_bf16(
                stream,
                &format!("{prefix}.self_attn.out_proj.weight"),
                &layer.o_w,
                narrow,
            )?,
            o_b: upload_bf16(
                stream,
                &format!("{prefix}.self_attn.out_proj.bias"),
                &layer.o_b,
                narrow,
            )?,
            norm2_w: upload_bf16(
                stream,
                &format!("{prefix}.final_layer_norm.weight"),
                &layer.norm2_w,
                narrow,
            )?,
            norm2_b: upload_bf16(
                stream,
                &format!("{prefix}.final_layer_norm.bias"),
                &layer.norm2_b,
                narrow,
            )?,
            fc1_w: upload_bf16(
                stream,
                &format!("{prefix}.fc1.weight"),
                &layer.fc1_w,
                narrow,
            )?,
            fc1_b: upload_bf16(stream, &format!("{prefix}.fc1.bias"), &layer.fc1_b, narrow)?,
            fc2_w: upload_bf16(
                stream,
                &format!("{prefix}.fc2.weight"),
                &layer.fc2_w,
                narrow,
            )?,
            fc2_b: upload_bf16(stream, &format!("{prefix}.fc2.bias"), &layer.fc2_b, narrow)?,
        });
    }
    Ok(layers)
}

pub(super) fn upload_bf16(
    stream: &Arc<CudaStream>,
    name: &str,
    values: &[bf16],
    narrow: bool,
) -> Result<CudaSlice<bf16>> {
    if narrow {
        let host = crate::models::sophon::narrow_audio(name, values)?;
        let out = stream.clone_htod(&host)?;
        Ok(out)
    } else {
        require_finite(name, values)?;
        let out = stream.clone_htod(values)?;
        Ok(out)
    }
}

pub(super) fn upload_ln_f32(
    stream: &Arc<CudaStream>,
    stack: &AudioStack,
) -> Result<(Vec<LayerF32>, LnAffine)> {
    let mut rows = Vec::with_capacity(LAYERS);
    for (index, layer) in stack.layers.iter().enumerate() {
        let prefix = format!("audio_tower.layers.{index}");
        rows.push(LayerF32 {
            norm1: LnAffine {
                w: upload_f32(
                    stream,
                    &format!("{prefix}.self_attn_layer_norm.weight"),
                    &layer.norm1_w,
                )?,
                b: upload_f32(
                    stream,
                    &format!("{prefix}.self_attn_layer_norm.bias"),
                    &layer.norm1_b,
                )?,
            },
            norm2: LnAffine {
                w: upload_f32(
                    stream,
                    &format!("{prefix}.final_layer_norm.weight"),
                    &layer.norm2_w,
                )?,
                b: upload_f32(
                    stream,
                    &format!("{prefix}.final_layer_norm.bias"),
                    &layer.norm2_b,
                )?,
            },
        });
    }
    let post = LnAffine {
        w: upload_f32(stream, "audio_tower.ln_post.weight", &stack.ln_post_w)?,
        b: upload_f32(stream, "audio_tower.ln_post.bias", &stack.ln_post_b)?,
    };
    Ok((rows, post))
}

pub(super) fn upload_f32(
    stream: &Arc<CudaStream>,
    name: &str,
    values: &[bf16],
) -> Result<CudaSlice<f32>> {
    require_finite(name, values)?;
    let host: Vec<f32> = values.iter().copied().map(bf16::to_f32).collect();
    let out = stream.clone_htod(&host)?;
    Ok(out)
}

pub(super) fn require_finite(name: &str, values: &[bf16]) -> Result<()> {
    if let Some(index) = crate::format::tensors::first_nonfinite_half(values, false) {
        bail!("non-finite {name} index {index}");
    }
    Ok(())
}

pub(super) struct LnF16<'a> {
    pub(super) x: &'a CudaSlice<bf16>,
    pub(super) weight: &'a CudaSlice<f32>,
    pub(super) bias: &'a CudaSlice<f32>,
    pub(super) y: &'a CudaSlice<bf16>,
    pub(super) rows: u32,
    pub(super) cols: u32,
    pub(super) eps: f32,
}

pub(super) fn proj_valid_rows() -> Result<usize> {
    let rows = META[1];
    ensure!(rows > 0 && rows <= META[3], "projector valid rows");
    usize::try_from(rows).context("projector valid rows")
}

pub(super) fn launch_gelu_f16(
    kernel: &CudaFunction,
    stream: &Arc<CudaStream>,
    src: u64,
    dst: u64,
    count: usize,
) -> Result<()> {
    let rows = u32::try_from(count)?;
    let one = 1u32;
    let stride = 1u64;
    let mode = GeluMode::Exact as i32;
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(&src)
            .arg(&dst)
            .arg(&rows)
            .arg(&one)
            .arg(&one)
            .arg(&stride)
            .arg(&stride)
            .arg(&stride)
            .arg(&stride)
            .arg(&stride)
            .arg(&stride)
            .arg(&mode)
            .launch(ops::grid(count.div_ceil(256).min(65535), 256))?;
    }
    Ok(())
}

pub(super) fn launch_layer_norm_f16(
    kernel: &CudaFunction,
    stream: &Arc<CudaStream>,
    spec: LnF16<'_>,
) -> Result<()> {
    let x = pointer(spec.x, stream);
    let weight = pointer(spec.weight, stream);
    let bias = pointer(spec.bias, stream);
    let y = pointer(spec.y, stream);
    let heads = 1u32;
    let stride0 = u64::from(spec.cols);
    let stride1 = u64::from(spec.cols);
    let stride2 = 1u64;
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(&x)
            .arg(&weight)
            .arg(&bias)
            .arg(&y)
            .arg(&spec.rows)
            .arg(&heads)
            .arg(&spec.cols)
            .arg(&stride0)
            .arg(&stride1)
            .arg(&stride2)
            .arg(&stride0)
            .arg(&stride1)
            .arg(&stride2)
            .arg(&spec.eps)
            .launch(ops::grid(usize::try_from(spec.rows)?, 256))?;
    }
    Ok(())
}

pub(super) fn launch_rms_f16(
    kernel: &CudaFunction,
    stream: &Arc<CudaStream>,
    weight: &CudaSlice<bf16>,
    x: &CudaSlice<bf16>,
    y: &CudaSlice<bf16>,
    cols: u32,
) -> Result<()> {
    // META[1] is valid_rows. rms_norm runs one block per given row.
    let rows = META[1];
    ensure!(rows > 0 && rows <= META[3], "projector valid rows");
    let x = pointer(x, stream);
    let weight = pointer(weight, stream);
    let y = pointer(y, stream);
    let dim = i32::try_from(cols)?;
    unsafe {
        stream
            .launch_builder(kernel)
            .arg(&x)
            .arg(&weight)
            .arg(&y)
            .arg(&rows)
            .arg(&dim)
            .arg(&RMS_EPS)
            .launch(LaunchConfig {
                grid_dim: (u32::try_from(rows)?, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    Ok(())
}

pub(super) fn clear_fp16_fault(stream: &Arc<CudaStream>, module: &Arc<CudaModule>) -> Result<()> {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (stream, module);
        bail!("FP16 store check requires CUDA");
    }
    #[cfg(feature = "cuda")]
    {
        let mut symbol = module.get_global("ff_fp16_store_fault", stream)?;
        ensure!(
            symbol.len() == 4,
            "ff_fp16_store_fault is {} bytes",
            symbol.len()
        );
        stream.memcpy_htod(&[0u8; 4], &mut symbol)?;
        Ok(())
    }
}

pub(super) fn read_fp16_fault(
    stream: &Arc<CudaStream>,
    module: &Arc<CudaModule>,
    tensor: &str,
) -> Result<()> {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (stream, module, tensor);
        bail!("FP16 store check requires CUDA");
    }
    #[cfg(feature = "cuda")]
    {
        let mut symbol = module.get_global("ff_fp16_store_fault", stream)?;
        ensure!(
            symbol.len() == 4,
            "ff_fp16_store_fault is {} bytes",
            symbol.len()
        );
        let bytes = stream.clone_dtoh(&symbol)?;
        stream.memcpy_htod(&[0u8; 4], &mut symbol)?;
        ensure!(
            bytes == [0u8; 4],
            "FP16 store of {tensor} is non-finite or above 65504"
        );
        Ok(())
    }
}
