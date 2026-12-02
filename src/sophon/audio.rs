//! One Qwen3-ASR encoder layer and the Ultravox SwiGLU projector.
//! Storage between ops is BF16. LayerNorm eps is 1e-5. RMSNorm eps is 1e-6.

use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use serde_json::Value;

use crate::model_spec::{equal, exact_keys};

/// Encoder BF16-vs-F32 max abs. Shape `[37, 896]`, seed 7.
pub const ENCODER_BF16_F32_MAX_ABS: f32 = 0.016_767_502;
/// Projector BF16-vs-F32 max abs. Shape `[1, 19, 5120]`, seed 7.
pub const PROJECTOR_BF16_F32_MAX_ABS: f32 = 0.013_298_988;

const LN_EPS: f32 = 1e-5;
const RMS_EPS: f32 = 1e-6;

/// Abramowitz & Stegun 7.1.26, |err| <= 1.5e-7.
fn erf(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let y = 1.0
        - ((((1.0614054 * t - 1.4531521) * t + 1.4214138) * t - 0.28449672) * t + 0.2548296)
            * t
            * (-x * x).exp();
    sign * y
}

/// Degree-3 correction of the base-2 exponential bit conversion.
fn exp_group(x: f32) -> f32 {
    let c0 = f32::from_bits(0x38e0_77a1);
    let c1 = f32::from_bits(0x3e9b_69f0);
    let c2 = f32::from_bits(0xbe65_b8f5);
    let c3 = f32::from_bits(0xbda2_35d5);
    let log2_e = f32::from_bits(0x3fb8_aa3b);
    let ln_min = f32::from_bits(0xc2ae_ac50);
    let ln_max = f32::from_bits(0x42b1_7218);
    match x.partial_cmp(&ln_min) {
        Some(std::cmp::Ordering::Less) | None => return 0.0,
        Some(std::cmp::Ordering::Equal | std::cmp::Ordering::Greater) => {}
    }
    if x > ln_max {
        return f32::INFINITY;
    }
    let mut src = x * log2_e;
    let frac = src - src.floor();
    let mut poly = frac.mul_add(c3, c2);
    poly = frac.mul_add(poly, c1);
    poly = frac.mul_add(poly, c0);
    src -= poly;
    let scale = f32::from_bits(0x4b00_0000);
    let tmp = scale.mul_add(src, scale * 127.0);
    f32::from_bits(tmp as i32 as u32)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AudioActivation {
    GeluExact,
    GeluPytorchTanh,
}

impl AudioActivation {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "gelu" => Ok(Self::GeluExact),
            "gelu_pytorch_tanh" => Ok(Self::GeluPytorchTanh),
            other => bail!("unsupported audio activation {other}"),
        }
    }

    pub(crate) fn apply(self, value: bf16) -> bf16 {
        let x = value.to_f32();
        let y = match self {
            Self::GeluExact => 0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2)),
            Self::GeluPytorchTanh => {
                let inner = x + 0.044715 * x * x * x;
                let k = std::f32::consts::FRAC_2_SQRT_PI * std::f32::consts::FRAC_1_SQRT_2;
                0.5 * x * (1.0 + (k * inner).tanh())
            }
        };
        bf16::from_f32(y)
    }
}

#[derive(Clone, Debug)]
pub struct AudioEncoderLayer {
    pub activation: AudioActivation,
    pub heads: usize,
    pub norm1_w: Vec<bf16>,
    pub norm1_b: Vec<bf16>,
    pub q_w: Vec<bf16>,
    pub q_b: Vec<bf16>,
    pub k_w: Vec<bf16>,
    pub k_b: Vec<bf16>,
    pub v_w: Vec<bf16>,
    pub v_b: Vec<bf16>,
    pub o_w: Vec<bf16>,
    pub o_b: Vec<bf16>,
    pub norm2_w: Vec<bf16>,
    pub norm2_b: Vec<bf16>,
    pub fc1_w: Vec<bf16>,
    pub fc1_b: Vec<bf16>,
    pub fc2_w: Vec<bf16>,
    pub fc2_b: Vec<bf16>,
}

impl AudioEncoderLayer {
    pub fn forward(&self, x: &[bf16]) -> Result<Vec<bf16>> {
        let dim = self.norm1_w.len();
        ensure!(
            dim > 0 && x.len().is_multiple_of(dim),
            "encoder input length"
        );
        let seq = x.len() / dim;
        self.forward_cu(x, &[0, seq])
    }

    /// QKV and the FFN run on the packed sequence. Only attention is split on `cu`.
    pub fn forward_cu(&self, x: &[bf16], cu: &[usize]) -> Result<Vec<bf16>> {
        let dim = self.norm1_w.len();
        ensure!(
            dim > 0 && x.len().is_multiple_of(dim),
            "encoder input length"
        );
        ensure!(
            self.heads > 0 && dim.is_multiple_of(self.heads),
            "encoder heads"
        );
        let seq = x.len() / dim;
        ensure!(
            cu.len() >= 2 && cu[0] == 0 && cu[cu.len() - 1] == seq,
            "cu_seqlens"
        );
        for pair in cu.windows(2) {
            ensure!(pair[1] > pair[0], "cu_seqlens");
        }
        let normed = layer_norm(x, &self.norm1_w, &self.norm1_b, seq, dim)?;
        let q = linear(&normed, &self.q_w, Some(&self.q_b), seq, dim, dim)?;
        let k = linear(&normed, &self.k_w, Some(&self.k_b), seq, dim, dim)?;
        let v = linear(&normed, &self.v_w, Some(&self.v_b), seq, dim, dim)?;
        let context = attention_cu(&q, &k, &v, seq, self.heads, dim, cu)?;
        let attended = linear(&context, &self.o_w, Some(&self.o_b), seq, dim, dim)?;
        let hidden = add(x, &attended)?;
        let normed = layer_norm(&hidden, &self.norm2_w, &self.norm2_b, seq, dim)?;
        let ffn = self.fc1_w.len() / dim;
        let up = linear(&normed, &self.fc1_w, Some(&self.fc1_b), seq, ffn, dim)?;
        let activated: Vec<bf16> = up
            .iter()
            .copied()
            .map(|v| self.activation.apply(v))
            .collect();
        let down = linear(&activated, &self.fc2_w, Some(&self.fc2_b), seq, dim, ffn)?;
        add(&hidden, &down)
    }
}

#[derive(Clone, Debug)]
pub struct AudioProjector {
    pub stack: usize,
    pub ln_pre: Vec<bf16>,
    pub linear_1: Vec<bf16>,
    pub ln_mid: Vec<bf16>,
    pub linear_2: Vec<bf16>,
}

impl AudioProjector {
    /// `swap_halves` exchanges the SwiGLU gate and value.
    pub fn forward(
        &self,
        x: &[bf16],
        batch: usize,
        time: usize,
        channels: usize,
        swap_halves: bool,
    ) -> Result<Vec<bf16>> {
        ensure!(self.stack > 0, "projector stack");
        ensure!(
            batch > 0 && x.len() == batch * time * channels,
            "projector input length"
        );
        let din = channels * self.stack;
        ensure!(self.ln_pre.len() == din, "projector ln_pre");
        ensure!(
            self.linear_1.len().is_multiple_of(din),
            "projector linear_1 length"
        );
        let hid = self.linear_1.len() / din;
        ensure!(
            hid.is_multiple_of(2) && self.ln_mid.len() == hid / 2,
            "projector ln_mid"
        );
        let mid = hid / 2;
        ensure!(
            self.linear_2.len().is_multiple_of(mid),
            "projector linear_2 length"
        );
        let text = self.linear_2.len() / mid;
        let out_time = time.div_ceil(self.stack);
        let mut stacked = vec![bf16::ZERO; batch * out_time * din];
        for b in 0..batch {
            for t in 0..time {
                let dst_t = t / self.stack;
                let part = t % self.stack;
                let src = ((b * time) + t) * channels;
                let dst = ((b * out_time) + dst_t) * din + part * channels;
                stacked[dst..dst + channels].copy_from_slice(&x[src..src + channels]);
            }
        }
        let rows = batch * out_time;
        let normed = rms_norm(&stacked, &self.ln_pre, rows, din)?;
        let hidden = linear(&normed, &self.linear_1, None, rows, hid, din)?;
        let mut gated = vec![bf16::ZERO; rows * mid];
        for row in 0..rows {
            for col in 0..mid {
                let left = hidden[row * hid + col];
                let right = hidden[row * hid + mid + col];
                let (value, gate) = if swap_halves {
                    (right, left)
                } else {
                    (left, right)
                };
                gated[row * mid + col] = mul(value, silu(gate));
            }
        }
        let mid_norm = rms_norm(&gated, &self.ln_mid, rows, mid)?;
        linear(&mid_norm, &self.linear_2, None, rows, text, mid)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioSpec {
    pub d_model: usize,
    pub heads: usize,
    pub ffn: usize,
    pub layers: usize,
    pub activation: AudioActivation,
    pub stack: usize,
    pub projector_hidden: usize,
    pub text_hidden: usize,
}

pub fn read_audio_spec(root: &Value) -> Result<AudioSpec> {
    equal(
        root,
        "architectures",
        serde_json::json!(["DuplexJevForConditionalGeneration"]),
    )?;
    equal(root, "model_type", "ultravox".into())?;
    equal(root, "projector_act", "swiglu".into())?;
    equal(root, "projector_ln_mid", true.into())?;
    equal(root, "torch_dtype", "bfloat16".into())?;
    let audio = root.get("audio_config").context("missing audio_config")?;
    exact_keys(
        audio,
        &[
            "activation_dropout",
            "activation_function",
            "attention_dropout",
            "conv_chunksize",
            "d_model",
            "downsample_hidden_size",
            "dropout",
            "encoder_attention_heads",
            "encoder_ffn_dim",
            "encoder_layers",
            "initializer_range",
            "max_position_embeddings",
            "max_source_positions",
            "model_type",
            "n_window",
            "n_window_infer",
            "num_key_value_heads",
            "num_mel_bins",
            "output_dim",
            "scale_embedding",
        ],
        "audio_config",
    )?;
    equal(audio, "model_type", "qwen3_asr_encoder_portable".into())?;
    let activation = audio
        .get("activation_function")
        .and_then(Value::as_str)
        .context("missing activation_function")?;
    let text = root.get("text_config").context("missing text_config")?;
    Ok(AudioSpec {
        d_model: usize_key(audio, "d_model")?,
        heads: usize_key(audio, "encoder_attention_heads")?,
        ffn: usize_key(audio, "encoder_ffn_dim")?,
        layers: usize_key(audio, "encoder_layers")?,
        activation: AudioActivation::parse(activation)?,
        stack: usize_key(root, "stack_factor")?,
        projector_hidden: usize_key(root, "hidden_size")?,
        text_hidden: usize_key(text, "hidden_size")?,
    })
}

fn usize_key(value: &Value, key: &str) -> Result<usize> {
    let number = value
        .get(key)
        .and_then(Value::as_u64)
        .with_context(|| format!("missing {key}"))?;
    usize::try_from(number).with_context(|| format!("{key} overflows usize"))
}

pub(crate) fn layer_norm(
    x: &[bf16],
    weight: &[bf16],
    bias: &[bf16],
    rows: usize,
    dim: usize,
) -> Result<Vec<bf16>> {
    ensure!(weight.len() == dim && bias.len() == dim, "layer norm width");
    let mut out = vec![bf16::ZERO; rows * dim];
    for row in 0..rows {
        let src = &x[row * dim..(row + 1) * dim];
        let mean = src.iter().map(|v| v.to_f32()).sum::<f32>() / dim as f32;
        let var = src
            .iter()
            .map(|v| {
                let d = v.to_f32() - mean;
                d * d
            })
            .sum::<f32>()
            / dim as f32;
        let inv = (var + LN_EPS).sqrt().recip();
        for col in 0..dim {
            let normed = (src[col].to_f32() - mean) * inv;
            out[row * dim + col] =
                bf16::from_f32(normed * weight[col].to_f32() + bias[col].to_f32());
        }
    }
    Ok(out)
}

pub(crate) fn rms_norm(x: &[bf16], weight: &[bf16], rows: usize, dim: usize) -> Result<Vec<bf16>> {
    ensure!(weight.len() == dim, "rms width");
    let mut out = vec![bf16::ZERO; rows * dim];
    for row in 0..rows {
        let src = &x[row * dim..(row + 1) * dim];
        let var = src.iter().map(|v| v.to_f32() * v.to_f32()).sum::<f32>() / dim as f32;
        let inv = (var + RMS_EPS).sqrt().recip();
        for col in 0..dim {
            let scaled = bf16::from_f32(src[col].to_f32() * inv);
            out[row * dim + col] = bf16::from_f32(scaled.to_f32() * weight[col].to_f32());
        }
    }
    Ok(out)
}

pub(crate) fn linear(
    x: &[bf16],
    weight: &[bf16],
    bias: Option<&[bf16]>,
    rows: usize,
    out_dim: usize,
    in_dim: usize,
) -> Result<Vec<bf16>> {
    ensure!(
        weight.len() == out_dim * in_dim,
        "linear weight [{out_dim}, {in_dim}]"
    );
    if let Some(bias) = bias {
        ensure!(bias.len() == out_dim, "linear bias {out_dim}");
    }
    ensure!(x.len() == rows * in_dim, "linear input");
    let mut out = vec![bf16::ZERO; rows * out_dim];
    for row in 0..rows {
        for col in 0..out_dim {
            // Products accumulate in f64. The stored value is one BF16 rounding.
            let mut acc = bias.map_or(0.0f64, |bias| f64::from(bias[col].to_f32()));
            let w = &weight[col * in_dim..(col + 1) * in_dim];
            let src = &x[row * in_dim..(row + 1) * in_dim];
            for (a, b) in src.iter().zip(w) {
                acc += f64::from(a.to_f32()) * f64::from(b.to_f32());
            }
            out[row * out_dim + col] = bf16::from_f32(acc as f32);
        }
    }
    Ok(out)
}

fn attention_cu(
    q: &[bf16],
    k: &[bf16],
    v: &[bf16],
    seq: usize,
    heads: usize,
    dim: usize,
    cu: &[usize],
) -> Result<Vec<bf16>> {
    let hd = dim / heads;
    let scale = bf16::from_f32((hd as f32).powf(-0.5)).to_f32();
    let mut out = vec![bf16::ZERO; seq * dim];
    for pair in cu.windows(2) {
        let start = pair[0];
        let end = pair[1];
        let len = end - start;
        for head in 0..heads {
            let mut scores = vec![0.0f32; len * len];
            for i in 0..len {
                for j in 0..len {
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        let qi = q[((start + i) * heads + head) * hd + d].to_f32();
                        let kj = k[((start + j) * heads + head) * hd + d].to_f32();
                        dot += qi * kj;
                    }
                    scores[i * len + j] = dot * scale;
                }
            }
            for i in 0..len {
                let row = &scores[i * len..(i + 1) * len];
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                // Complete groups of 16 keys use exp_group. The tail uses f32::exp.
                // Weights are BF16. The denominator sums the pre-round exponents.
                let grouped = len / 16 * 16;
                let mut denom = 0.0f32;
                let mut weights = vec![bf16::ZERO; len];
                for j in 0..len {
                    let z = row[j] - max;
                    let exponent = if j < grouped { exp_group(z) } else { z.exp() };
                    weights[j] = bf16::from_f32(exponent);
                    denom += exponent;
                }
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for j in 0..len {
                        let weight = weights[j].to_f32() / denom;
                        let value = v[((start + j) * heads + head) * hd + d].to_f32();
                        acc += weight * value;
                    }
                    out[((start + i) * heads + head) * hd + d] = bf16::from_f32(acc);
                }
            }
        }
    }
    Ok(out)
}

pub(crate) fn add(a: &[bf16], b: &[bf16]) -> Result<Vec<bf16>> {
    ensure!(a.len() == b.len(), "residual length");
    Ok(a.iter()
        .zip(b)
        .map(|(a, b)| bf16::from_f32(a.to_f32() + b.to_f32()))
        .collect())
}

pub(crate) fn mul(a: bf16, b: bf16) -> bf16 {
    bf16::from_f32(a.to_f32() * b.to_f32())
}

pub(crate) fn silu(value: bf16) -> bf16 {
    let x = value.to_f32();
    bf16::from_f32(x / (1.0 + (-x).exp()))
}

#[cfg(test)]
mod tests {
    use super::{
        AudioActivation, AudioEncoderLayer, AudioProjector, ENCODER_BF16_F32_MAX_ABS,
        PROJECTOR_BF16_F32_MAX_ABS, read_audio_spec,
    };
    use crate::sophon::published_config::AUDIO_CONFIG;
    use half::bf16;
    use serde_json::Value;

    fn bf(values: &[f32]) -> Vec<bf16> {
        values.iter().copied().map(bf16::from_f32).collect()
    }

    fn max_abs(a: &[bf16], b: &[bf16]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
            .fold(0.0, f32::max)
    }

    fn zeros(n: usize) -> Vec<bf16> {
        vec![bf16::ZERO; n]
    }

    #[test]
    fn audio_spec_is_gelu_and_swiglu() {
        let root: Value = serde_json::from_str(AUDIO_CONFIG).unwrap();
        let spec = read_audio_spec(&root).unwrap();
        assert_eq!(spec.d_model, 896);
        assert_eq!(spec.heads, 14);
        assert_eq!(spec.ffn, 3584);
        assert_eq!(spec.layers, 18);
        assert_eq!(spec.activation, AudioActivation::GeluExact);
        assert_eq!(spec.stack, 2);
        assert_eq!(spec.projector_hidden, 4096);
        assert_eq!(spec.text_hidden, 5120);
        let mut tanh = root.clone();
        tanh["audio_config"]["activation_function"] = "gelu_pytorch_tanh".into();
        assert_eq!(
            read_audio_spec(&tanh).unwrap().activation,
            AudioActivation::GeluPytorchTanh
        );
        tanh["projector_act"] = "silu".into();
        assert!(read_audio_spec(&tanh).is_err());
    }

    #[test]
    fn exact_gelu_matches_the_publisher_and_tanh_does_not() {
        let layer = AudioEncoderLayer {
            activation: AudioActivation::GeluExact,
            heads: 1,
            norm1_w: bf(&[1.0, 1.0]),
            norm1_b: bf(&[0.0, 0.0]),
            q_w: zeros(4),
            q_b: zeros(2),
            k_w: zeros(4),
            k_b: zeros(2),
            v_w: zeros(4),
            v_b: zeros(2),
            o_w: zeros(4),
            o_b: zeros(2),
            norm2_w: bf(&[1.0, 1.0]),
            norm2_b: bf(&[0.0, 0.0]),
            fc1_w: bf(&[-1.0, 0.0]),
            fc1_b: bf(&[0.0]),
            fc2_w: bf(&[1.0, 0.0]),
            fc2_b: bf(&[0.0, 0.0]),
        };
        let x = bf(&[1.0, -1.0]);
        let exact = layer.forward(&x).unwrap();
        assert_eq!(max_abs(&exact, &bf(&[0.84375, -1.0])), 0.0);
        let tanh = AudioEncoderLayer {
            activation: AudioActivation::GeluPytorchTanh,
            ..layer
        };
        let wrong = tanh.forward(&x).unwrap();
        assert_eq!(max_abs(&wrong, &bf(&[0.83984375, -1.0])), 0.0);
        assert!(max_abs(&exact, &wrong) > 0.0);
        assert!(max_abs(&wrong, &bf(&[0.84375, -1.0])) > 0.0);
    }

    #[test]
    fn swapped_swiglu_halves_change_the_projector() {
        let spec_hidden = 8;
        let text = 4;
        let channels = 4;
        let stack = 2;
        let din = channels * stack;
        let proj = AudioProjector {
            stack,
            ln_pre: fill(din),
            linear_1: fill(spec_hidden * din),
            ln_mid: fill(spec_hidden / 2),
            linear_2: fill(text * (spec_hidden / 2)),
        };
        let frames = fill(3 * channels);
        let got = proj.forward(&frames, 1, 3, channels, false).unwrap();
        let expect = [
            -0.58203125,
            -0.25,
            0.079_101_56,
            0.408_203_13,
            0.4453125,
            0.232_421_88,
            0.018_432_617,
            -0.1953125,
        ];
        assert_eq!(got.len(), 8);
        assert_eq!(max_abs(&got, &bf(&expect)), 0.0);
        let swapped = proj.forward(&frames, 1, 3, channels, true).unwrap();
        let swap_expect = [
            -0.57421875,
            -0.23828125,
            0.09765625,
            0.43359375,
            0.427_734_38,
            0.225_585_94,
            0.022_460_938,
            -0.180_664_06,
        ];
        assert_eq!(max_abs(&swapped, &bf(&swap_expect)), 0.0);
        assert!(max_abs(&got, &swapped) > PROJECTOR_BF16_F32_MAX_ABS);
    }

    fn fill(len: usize) -> Vec<bf16> {
        (0..len)
            .map(|i| bf16::from_f32(((i % 17) as i32 - 8) as f32 / 16.0))
            .collect()
    }

    #[test]
    #[ignore = "requires FF_SOPHON_M1_REF"]
    fn sophon_audio_layer_matches_publisher_bf16() {
        let path =
            std::env::var_os("FF_SOPHON_M1_REF").unwrap_or_else(|| panic!("FF_SOPHON_M1_REF"));
        let bytes = std::fs::read(path).unwrap();
        let file = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let layer = AudioEncoderLayer {
            activation: AudioActivation::GeluExact,
            heads: 14,
            norm1_w: tensor(&file, "enc.self_attn_layer_norm.weight"),
            norm1_b: tensor(&file, "enc.self_attn_layer_norm.bias"),
            q_w: tensor(&file, "enc.self_attn.q_proj.weight"),
            q_b: tensor(&file, "enc.self_attn.q_proj.bias"),
            k_w: tensor(&file, "enc.self_attn.k_proj.weight"),
            k_b: tensor(&file, "enc.self_attn.k_proj.bias"),
            v_w: tensor(&file, "enc.self_attn.v_proj.weight"),
            v_b: tensor(&file, "enc.self_attn.v_proj.bias"),
            o_w: tensor(&file, "enc.self_attn.out_proj.weight"),
            o_b: tensor(&file, "enc.self_attn.out_proj.bias"),
            norm2_w: tensor(&file, "enc.final_layer_norm.weight"),
            norm2_b: tensor(&file, "enc.final_layer_norm.bias"),
            fc1_w: tensor(&file, "enc.fc1.weight"),
            fc1_b: tensor(&file, "enc.fc1.bias"),
            fc2_w: tensor(&file, "enc.fc2.weight"),
            fc2_b: tensor(&file, "enc.fc2.bias"),
        };
        let x = tensor(&file, "encoder_x");
        assert_eq!(x.len(), 37 * 896);
        let got = layer.forward(&x).unwrap();
        let expect = tensor(&file, "encoder_y_bf16");
        let tanh = tensor(&file, "encoder_y_tanh");
        let exact_err = max_abs(&got, &expect);
        let tanh_err = max_abs(&got, &tanh);
        assert!(
            exact_err <= ENCODER_BF16_F32_MAX_ABS,
            "encoder max_abs {exact_err}"
        );
        assert!(tanh_err > exact_err, "tanh gelu max_abs {tanh_err}");
        let proj = AudioProjector {
            stack: 2,
            ln_pre: tensor(&file, "proj.ln_pre.weight"),
            linear_1: tensor(&file, "proj.linear_1.weight"),
            ln_mid: tensor(&file, "proj.ln_mid.weight"),
            linear_2: tensor(&file, "proj.linear_2.weight"),
        };
        let frames = tensor(&file, "projector_x");
        assert_eq!(frames.len(), 37 * 896);
        let projected = proj.forward(&frames, 1, 37, 896, false).unwrap();
        assert_eq!(projected.len(), 19 * 5120);
        let pref = tensor(&file, "projector_y_bf16");
        let pswap = tensor(&file, "projector_y_swap");
        let proj_err = max_abs(&projected, &pref);
        let swap_err = max_abs(&projected, &pswap);
        assert!(
            proj_err <= PROJECTOR_BF16_F32_MAX_ABS,
            "projector max_abs {proj_err}"
        );
        assert!(
            swap_err > PROJECTOR_BF16_F32_MAX_ABS,
            "swapped halves max_abs {swap_err}"
        );
    }

    fn tensor(file: &safetensors::SafeTensors<'_>, name: &str) -> Vec<bf16> {
        let view = file.tensor(name).unwrap();
        assert_eq!(view.dtype(), safetensors::Dtype::BF16, "{name}");
        let elems: usize = view.shape().iter().product();
        assert_eq!(view.data().len(), elems * 2, "{name}");
        view.data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| bf16::from_le_bytes([chunk[0], chunk[1]]))
            .collect()
    }
}
