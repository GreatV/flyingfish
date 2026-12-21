use super::{
    CODE_DIM, Causal, ConvNext, DecBlock, HIDDEN, LATENT, Layer, MLP, Q_WIDTH, Snake, Trans, Unit,
    VOCAB,
};
use crate::backend::gpu::{CudaSlice, CudaStream};
use crate::format::checkpoint::SafetensorsHeader;
use anyhow::{Context, Result, ensure};
use safetensors::Dtype;
use std::sync::Arc;

pub(super) fn rope_inv() -> [f32; 32] {
    let mut inv = [0f32; 32];
    for (index, slot) in inv.iter_mut().enumerate() {
        *slot = 1.0 / 10000f32.powf((2 * index) as f32 / 64.0);
    }
    inv
}

fn read_f32(st: (&SafetensorsHeader, &[u8]), key: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let view =
        st.0.tensor(st.1, key)
            .with_context(|| format!("missing {key}"))?;
    let count = shape.iter().product::<usize>();
    ensure!(view.dtype() == Dtype::F32, "{key} dtype");
    ensure!(view.shape() == shape, "{key} shape");
    let (chunks, rest) = view.data().as_chunks::<4>();
    ensure!(rest.is_empty() && chunks.len() == count, "{key} bytes");
    let mut values = Vec::with_capacity(count);
    for chunk in chunks {
        let value = f32::from_le_bytes(*chunk);
        ensure!(value.is_finite(), "non-finite {key}");
        values.push(value);
    }
    Ok(values)
}

pub(super) fn f32_tensor(
    st: (&SafetensorsHeader, &[u8]),
    stream: &Arc<CudaStream>,
    bytes: &mut u64,
    key: &str,
    shape: &[usize],
) -> Result<CudaSlice<f32>> {
    let values = read_f32(st, key, shape)?;
    *bytes += (values.len() * 4) as u64;
    stream
        .clone_htod(&values)
        .with_context(|| format!("upload {key}"))
}

pub(super) fn codebook(
    st: (&SafetensorsHeader, &[u8]),
    stream: &Arc<CudaStream>,
    bytes: &mut u64,
    prefix: &str,
) -> Result<CudaSlice<f32>> {
    let sum = read_f32(
        st,
        &format!("{prefix}.embedding_sum"),
        &[VOCAB as usize, CODE_DIM],
    )?;
    let usage = read_f32(st, &format!("{prefix}.cluster_usage"), &[VOCAB as usize])?;
    *bytes += ((sum.len() + usage.len()) * 4) as u64;
    let mut table = vec![0f32; sum.len()];
    for (row, used) in usage.iter().enumerate() {
        let denom = used.max(1e-5);
        for dim in 0..CODE_DIM {
            let value = sum[row * CODE_DIM + dim] / denom;
            ensure!(value.is_finite(), "non-finite {prefix}");
            table[row * CODE_DIM + dim] = value;
        }
    }
    stream
        .clone_htod(&table)
        .with_context(|| format!("upload {prefix}"))
}

fn pack_causal(published: &[f32], out: usize, in_pg: usize, kernel: usize) -> Vec<f32> {
    let mut device = vec![0f32; published.len()];
    for o in 0..out {
        for c in 0..in_pg {
            for k in 0..kernel {
                device[(k * in_pg + c) * out + o] = published[(o * in_pg + c) * kernel + k];
            }
        }
    }
    device
}

/// `[kernel, out, input]` from published values; `source(o, c, k)` is the published index of tap `k`.
fn pack_taps(
    published: &[f32],
    (out, input, kernel): (usize, usize, usize),
    source: impl Fn(usize, usize, usize) -> usize,
) -> Vec<f32> {
    let mut device = vec![0f32; published.len()];
    for k in 0..kernel {
        for o in 0..out {
            for c in 0..input {
                device[(k * out + o) * input + c] = published[source(o, c, k)];
            }
        }
    }
    device
}

pub(super) struct CausalSpec {
    pub(super) out_dim: usize,
    pub(super) in_dim: usize,
    pub(super) kernel: usize,
    pub(super) dilation: usize,
    pub(super) groups: usize,
    pub(super) bias: bool,
}

pub(super) struct TransSpec {
    pub(super) in_dim: usize,
    pub(super) out_dim: usize,
    pub(super) kernel: usize,
    pub(super) stride: usize,
    pub(super) trimmed: bool,
}

pub(super) fn causal_conv(
    st: (&SafetensorsHeader, &[u8]),
    stream: &Arc<CudaStream>,
    bytes: &mut u64,
    prefix: &str,
    spec: CausalSpec,
    tf32: bool,
) -> Result<Causal> {
    ensure!(
        spec.groups > 0
            && spec.in_dim.is_multiple_of(spec.groups)
            && spec.out_dim.is_multiple_of(spec.groups),
        "{prefix} groups"
    );
    let in_pg = spec.in_dim / spec.groups;
    let published = read_f32(
        st,
        &format!("{prefix}.weight"),
        &[spec.out_dim, in_pg, spec.kernel],
    )?;
    *bytes += (published.len() * 4) as u64;
    let taps = tf32 && spec.groups == 1 && spec.out_dim.is_multiple_of(4);
    let packed = if taps {
        pack_taps(&published, (spec.out_dim, in_pg, spec.kernel), |o, c, k| {
            (o * in_pg + c) * spec.kernel + k
        })
    } else {
        pack_causal(&published, spec.out_dim, in_pg, spec.kernel)
    };
    let weight = stream
        .clone_htod(&packed)
        .with_context(|| format!("upload {prefix}.weight"))?;
    let bias = if spec.bias {
        f32_tensor(
            st,
            stream,
            bytes,
            &format!("{prefix}.bias"),
            &[spec.out_dim],
        )?
    } else {
        stream
            .alloc_zeros::<f32>(spec.out_dim)
            .with_context(|| format!("zero bias {prefix}"))?
    };
    Ok(Causal {
        weight,
        bias,
        in_dim: i32::try_from(spec.in_dim)?,
        out_dim: i32::try_from(spec.out_dim)?,
        kernel: i32::try_from(spec.kernel)?,
        dilation: i32::try_from(spec.dilation)?,
        groups: i32::try_from(spec.groups)?,
        taps,
    })
}

pub(super) fn trans_conv(
    st: (&SafetensorsHeader, &[u8]),
    stream: &Arc<CudaStream>,
    bytes: &mut u64,
    prefix: &str,
    spec: TransSpec,
    tf32: bool,
) -> Result<Trans> {
    if spec.trimmed {
        ensure!(spec.kernel == 2 * spec.stride, "{prefix} trim geometry");
    } else {
        ensure!(spec.kernel == spec.stride, "{prefix} transpose geometry");
    }
    let shape = [spec.in_dim, spec.out_dim, spec.kernel];
    let taps = tf32 && spec.out_dim.is_multiple_of(4);
    let weight = if taps {
        let published = read_f32(st, &format!("{prefix}.weight"), &shape)?;
        *bytes += (published.len() * 4) as u64;
        let packed = pack_taps(
            &published,
            (spec.out_dim, spec.in_dim, spec.kernel),
            |o, c, k| (c * spec.out_dim + o) * spec.kernel + k,
        );
        stream
            .clone_htod(&packed)
            .with_context(|| format!("upload {prefix}.weight"))?
    } else {
        f32_tensor(st, stream, bytes, &format!("{prefix}.weight"), &shape)?
    };
    Ok(Trans {
        weight,
        bias: f32_tensor(
            st,
            stream,
            bytes,
            &format!("{prefix}.bias"),
            &[spec.out_dim],
        )?,
        in_dim: i32::try_from(spec.in_dim)?,
        out_dim: i32::try_from(spec.out_dim)?,
        kernel: i32::try_from(spec.kernel)?,
        stride: i32::try_from(spec.stride)?,
        trimmed: spec.trimmed,
        taps,
    })
}

pub(super) fn snake(
    st: (&SafetensorsHeader, &[u8]),
    stream: &Arc<CudaStream>,
    bytes: &mut u64,
    prefix: &str,
    channels: usize,
) -> Result<Snake> {
    Ok(Snake {
        frequency: f32_tensor(st, stream, bytes, &format!("{prefix}.alpha"), &[channels])?,
        inv_beta: f32_tensor(st, stream, bytes, &format!("{prefix}.beta"), &[channels])?,
        channels: u32::try_from(channels)?,
    })
}

pub(super) fn load_layer(
    st: (&SafetensorsHeader, &[u8]),
    stream: &Arc<CudaStream>,
    bytes: &mut u64,
    index: usize,
) -> Result<Layer> {
    let p = format!("decoder.pre_transformer.layers.{index}");
    let mut w =
        |name: &str, shape: &[usize]| f32_tensor(st, stream, bytes, &format!("{p}.{name}"), shape);
    Ok(Layer {
        rms1: w("input_layernorm.weight", &[HIDDEN])?,
        q: w("self_attn.q_proj.weight", &[Q_WIDTH, HIDDEN])?,
        k: w("self_attn.k_proj.weight", &[Q_WIDTH, HIDDEN])?,
        v: w("self_attn.v_proj.weight", &[Q_WIDTH, HIDDEN])?,
        o: w("self_attn.o_proj.weight", &[HIDDEN, Q_WIDTH])?,
        scale_attn: w("self_attn_layer_scale.scale", &[HIDDEN])?,
        rms2: w("post_attention_layernorm.weight", &[HIDDEN])?,
        gate: w("mlp.gate_proj.weight", &[MLP, HIDDEN])?,
        up: w("mlp.up_proj.weight", &[MLP, HIDDEN])?,
        down: w("mlp.down_proj.weight", &[HIDDEN, MLP])?,
        scale_mlp: w("mlp_layer_scale.scale", &[HIDDEN])?,
    })
}

pub(super) fn load_next(
    st: (&SafetensorsHeader, &[u8]),
    stream: &Arc<CudaStream>,
    bytes: &mut u64,
    prefix: &str,
    tf32: bool,
) -> Result<ConvNext> {
    Ok(ConvNext {
        dw: causal_conv(
            st,
            stream,
            bytes,
            &format!("{prefix}.dwconv.conv"),
            CausalSpec {
                out_dim: LATENT,
                in_dim: LATENT,
                kernel: 7,
                dilation: 1,
                groups: LATENT,
                bias: true,
            },
            tf32,
        )?,
        norm_w: f32_tensor(
            st,
            stream,
            bytes,
            &format!("{prefix}.norm.weight"),
            &[LATENT],
        )?,
        norm_b: f32_tensor(st, stream, bytes, &format!("{prefix}.norm.bias"), &[LATENT])?,
        pw1: f32_tensor(
            st,
            stream,
            bytes,
            &format!("{prefix}.pwconv1.weight"),
            &[LATENT * 4, LATENT],
        )?,
        pw1_b: f32_tensor(
            st,
            stream,
            bytes,
            &format!("{prefix}.pwconv1.bias"),
            &[LATENT * 4],
        )?,
        pw2: f32_tensor(
            st,
            stream,
            bytes,
            &format!("{prefix}.pwconv2.weight"),
            &[LATENT, LATENT * 4],
        )?,
        pw2_b: f32_tensor(
            st,
            stream,
            bytes,
            &format!("{prefix}.pwconv2.bias"),
            &[LATENT],
        )?,
        gamma: f32_tensor(st, stream, bytes, &format!("{prefix}.gamma"), &[LATENT])?,
    })
}

fn load_unit(
    st: (&SafetensorsHeader, &[u8]),
    stream: &Arc<CudaStream>,
    bytes: &mut u64,
    prefix: &str,
    channels: usize,
    dilation: usize,
    tf32: bool,
) -> Result<Unit> {
    Ok(Unit {
        act1: snake(st, stream, bytes, &format!("{prefix}.act1"), channels)?,
        conv7: causal_conv(
            st,
            stream,
            bytes,
            &format!("{prefix}.conv1.conv"),
            CausalSpec {
                out_dim: channels,
                in_dim: channels,
                kernel: 7,
                dilation,
                groups: 1,
                bias: true,
            },
            tf32,
        )?,
        act2: snake(st, stream, bytes, &format!("{prefix}.act2"), channels)?,
        conv1: causal_conv(
            st,
            stream,
            bytes,
            &format!("{prefix}.conv2.conv"),
            CausalSpec {
                out_dim: channels,
                in_dim: channels,
                kernel: 1,
                dilation: 1,
                groups: 1,
                bias: true,
            },
            tf32,
        )?,
    })
}

pub(super) fn load_block(
    st: (&SafetensorsHeader, &[u8]),
    stream: &Arc<CudaStream>,
    bytes: &mut u64,
    index: usize,
    (in_dim, out_dim, rate): (usize, usize, usize),
    tf32: bool,
) -> Result<DecBlock> {
    let prefix = format!("decoder.decoder.{index}.block");
    Ok(DecBlock {
        act: snake(st, stream, bytes, &format!("{prefix}.0"), in_dim)?,
        up: trans_conv(
            st,
            stream,
            bytes,
            &format!("{prefix}.1.conv"),
            TransSpec {
                in_dim,
                out_dim,
                kernel: 2 * rate,
                stride: rate,
                trimmed: true,
            },
            tf32,
        )?,
        units: [
            load_unit(st, stream, bytes, &format!("{prefix}.2"), out_dim, 1, tf32)?,
            load_unit(st, stream, bytes, &format!("{prefix}.3"), out_dim, 3, tf32)?,
            load_unit(st, stream, bytes, &format!("{prefix}.4"), out_dim, 9, tf32)?,
        ],
        stride: i32::try_from(rate)?,
    })
}
