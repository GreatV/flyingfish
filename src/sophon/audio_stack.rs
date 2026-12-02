//! One qwen3_asr chunk: three stride-2 convs, 18 encoder layers, Ultravox projector.
//! Batch is 1. Mel length is `num_mel_bins * n_window * 2`. Storage between ops is BF16.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use half::bf16;

use super::audio::{AudioActivation, AudioEncoderLayer, AudioProjector, add, layer_norm, linear};
use super::{CopiedTensor, HeaderDtype, MappedSafetensors, copied_bf16};

const MEL_BINS: usize = 128;
const CONV_HIDDEN: usize = 480;
const D_MODEL: usize = 896;
const N_WINDOW: usize = 50;
const N_WINDOW_INFER: usize = 800;
const MAX_POSITIONS: usize = 13;
const LAYERS: usize = 18;
const HEADS: usize = 14;
const FFN: usize = 3584;
const KERNEL: usize = 3;

/// Audio-stack BF16-vs-F32 max abs. Output shape `[1, 7, 5120]`.
pub const AUDIO_STACK_BF16_F32_MAX_ABS: f32 = 0.033_326_894;

pub struct AudioStack {
    pub mel_bins: usize,
    pub conv_hidden: usize,
    pub d_model: usize,
    pub n_window: usize,
    pub n_window_infer: usize,
    pub max_positions: usize,
    pub conv1_w: Vec<bf16>,
    pub conv1_b: Vec<bf16>,
    pub conv2_w: Vec<bf16>,
    pub conv2_b: Vec<bf16>,
    pub conv3_w: Vec<bf16>,
    pub conv3_b: Vec<bf16>,
    pub conv_out_w: Vec<bf16>,
    pub layers: Vec<AudioEncoderLayer>,
    pub ln_post_w: Vec<bf16>,
    pub ln_post_b: Vec<bf16>,
    pub projector: AudioProjector,
}

impl AudioStack {
    pub fn load(path: &Path) -> Result<Self> {
        let mapped = MappedSafetensors::open(path)?;
        let mut layers = Vec::with_capacity(LAYERS);
        for index in 0..LAYERS {
            layers.push(load_layer(&mapped, index)?);
        }
        Ok(Self {
            mel_bins: MEL_BINS,
            conv_hidden: CONV_HIDDEN,
            d_model: D_MODEL,
            n_window: N_WINDOW,
            n_window_infer: N_WINDOW_INFER,
            max_positions: MAX_POSITIONS,
            conv1_w: bf16_named(&mapped, "audio_tower.conv2d1.weight", &[480, 1, 3, 3])?,
            conv1_b: bf16_named(&mapped, "audio_tower.conv2d1.bias", &[480])?,
            conv2_w: bf16_named(&mapped, "audio_tower.conv2d2.weight", &[480, 480, 3, 3])?,
            conv2_b: bf16_named(&mapped, "audio_tower.conv2d2.bias", &[480])?,
            conv3_w: bf16_named(&mapped, "audio_tower.conv2d3.weight", &[480, 480, 3, 3])?,
            conv3_b: bf16_named(&mapped, "audio_tower.conv2d3.bias", &[480])?,
            conv_out_w: bf16_named(&mapped, "audio_tower.conv_out.weight", &[896, 7680])?,
            layers,
            ln_post_w: bf16_named(&mapped, "audio_tower.ln_post.weight", &[896])?,
            ln_post_b: bf16_named(&mapped, "audio_tower.ln_post.bias", &[896])?,
            projector: AudioProjector {
                stack: 2,
                ln_pre: bf16_named(&mapped, "multi_modal_projector.ln_pre.weight", &[1792])?,
                linear_1: bf16_named(
                    &mapped,
                    "multi_modal_projector.linear_1.weight",
                    &[4096, 1792],
                )?,
                ln_mid: bf16_named(&mapped, "multi_modal_projector.ln_mid.weight", &[2048])?,
                linear_2: bf16_named(
                    &mapped,
                    "multi_modal_projector.linear_2.weight",
                    &[5120, 2048],
                )?,
            },
        })
    }

    /// `split_last` uses cu `[0, time - 1, time]` instead of `[0, time]`.
    pub fn forward_chunk(
        &self,
        mel: &[bf16],
        conv_act: AudioActivation,
        split_last: bool,
    ) -> Result<Vec<bf16>> {
        let chunk = self.n_window * 2;
        ensure!(
            self.mel_bins == MEL_BINS
                && self.conv_hidden == CONV_HIDDEN
                && self.d_model == D_MODEL
                && self.max_positions == MAX_POSITIONS
                && self.layers.len() == LAYERS,
            "audio stack shape"
        );
        ensure!(mel.len() == self.mel_bins * chunk, "audio chunk length");
        let freq1 = stride2_out(self.mel_bins);
        let time1 = stride2_out(chunk);
        let conv1 = conv2d(ConvIn {
            x: mel,
            batch: 1,
            in_channels: 1,
            height: self.mel_bins,
            width: chunk,
            weight: &self.conv1_w,
            bias: &self.conv1_b,
            out_channels: self.conv_hidden,
            activation: conv_act,
        })?;
        ensure!(
            conv1.len() == freq1 * time1 * self.conv_hidden,
            "conv1 length"
        );
        let freq2 = stride2_out(freq1);
        let time2 = stride2_out(time1);
        let conv2 = conv2d(ConvIn {
            x: &conv1,
            batch: 1,
            in_channels: self.conv_hidden,
            height: freq1,
            width: time1,
            weight: &self.conv2_w,
            bias: &self.conv2_b,
            out_channels: self.conv_hidden,
            activation: conv_act,
        })?;
        let freq = stride2_out(freq2);
        let time = stride2_out(time2);
        let conv3 = conv2d(ConvIn {
            x: &conv2,
            batch: 1,
            in_channels: self.conv_hidden,
            height: freq2,
            width: time2,
            weight: &self.conv3_w,
            bias: &self.conv3_b,
            out_channels: self.conv_hidden,
            activation: conv_act,
        })?;
        ensure!(
            time > 0 && time <= self.max_positions,
            "audio positions {time}"
        );
        ensure!(freq * self.conv_hidden == 7680, "conv_out width");
        let flat = permute_time(&conv3, self.conv_hidden, freq, time)?;
        let projected = linear(
            &flat,
            &self.conv_out_w,
            None,
            time,
            self.d_model,
            self.conv_hidden * freq,
        )?;
        let mut hidden = add(&projected, &sinusoid(time, self.d_model)?)?;
        let cu = if split_last {
            ensure!(time > 1, "split cu");
            vec![0, time - 1, time]
        } else {
            vec![0, time]
        };
        for layer in &self.layers {
            hidden = layer.forward_cu(&hidden, &cu)?;
        }
        let posted = layer_norm(
            &hidden,
            &self.ln_post_w,
            &self.ln_post_b,
            time,
            self.d_model,
        )?;
        self.projector
            .forward(&posted, 1, time, self.d_model, false)
    }
}

struct ConvIn<'a> {
    x: &'a [bf16],
    batch: usize,
    in_channels: usize,
    height: usize,
    width: usize,
    weight: &'a [bf16],
    bias: &'a [bf16],
    out_channels: usize,
    activation: AudioActivation,
}

fn conv2d(input: ConvIn<'_>) -> Result<Vec<bf16>> {
    let ConvIn {
        x,
        batch,
        in_channels,
        height,
        width,
        weight,
        bias,
        out_channels,
        activation,
    } = input;
    ensure!(
        batch > 0 && in_channels > 0 && out_channels > 0,
        "conv shape"
    );
    ensure!(height > 0 && width > 0, "conv spatial");
    let kernel = KERNEL * KERNEL;
    ensure!(
        weight.len() == out_channels * in_channels * kernel,
        "conv weight"
    );
    ensure!(bias.len() == out_channels, "conv bias");
    ensure!(
        x.len() == batch * in_channels * height * width,
        "conv input"
    );
    let out_h = stride2_out(height);
    let out_w = stride2_out(width);
    let mut out = vec![bf16::ZERO; batch * out_channels * out_h * out_w];
    for n in 0..batch {
        for (oc, &bias_oc) in bias.iter().enumerate().take(out_channels) {
            for oh in 0..out_h {
                for ow in 0..out_w {
                    let mut acc = bias_oc.to_f32();
                    for ic in 0..in_channels {
                        for ky in 0..KERNEL {
                            let ih = isize::try_from(oh * 2 + ky).context("conv row")?;
                            let ih = ih - 1;
                            if ih < 0 || ih >= isize::try_from(height).context("conv height")? {
                                continue;
                            }
                            for kx in 0..KERNEL {
                                let iw = isize::try_from(ow * 2 + kx).context("conv col")?;
                                let iw = iw - 1;
                                if iw < 0 || iw >= isize::try_from(width).context("conv width")? {
                                    continue;
                                }
                                let ih = usize::try_from(ih).context("conv row")?;
                                let iw = usize::try_from(iw).context("conv col")?;
                                let src = ((n * in_channels + ic) * height + ih) * width + iw;
                                let tap = ((oc * in_channels + ic) * KERNEL + ky) * KERNEL + kx;
                                acc += x[src].to_f32() * weight[tap].to_f32();
                            }
                        }
                    }
                    let dst = ((n * out_channels + oc) * out_h + oh) * out_w + ow;
                    out[dst] = activation.apply(bf16::from_f32(acc));
                }
            }
        }
    }
    Ok(out)
}

fn permute_time(x: &[bf16], channels: usize, freq: usize, time: usize) -> Result<Vec<bf16>> {
    let width = channels * freq;
    ensure!(x.len() == width * time, "conv permute");
    let mut out = vec![bf16::ZERO; time * width];
    for channel in 0..channels {
        for bin in 0..freq {
            for step in 0..time {
                let src = (channel * freq + bin) * time + step;
                let dst = step * width + channel * freq + bin;
                out[dst] = x[src];
            }
        }
    }
    Ok(out)
}

pub(crate) fn sinusoid(length: usize, channels: usize) -> Result<Vec<bf16>> {
    ensure!(
        channels.is_multiple_of(2) && channels >= 4,
        "sinusoid channels"
    );
    let half = channels / 2;
    let increment = 10000f32.ln() / (half - 1) as f32;
    let mut table = vec![bf16::ZERO; length * channels];
    for pos in 0..length {
        for channel in 0..half {
            let inv = (-increment * channel as f32).exp();
            let scaled = pos as f32 * inv;
            table[pos * channels + channel] = bf16::from_f32(scaled.sin());
            table[pos * channels + half + channel] = bf16::from_f32(scaled.cos());
        }
    }
    Ok(table)
}

fn stride2_out(len: usize) -> usize {
    len.div_ceil(2)
}

#[cfg(test)]
fn window_after_cnn(max_positions: usize, n_window: usize, n_window_infer: usize) -> usize {
    max_positions * (n_window_infer / (n_window * 2))
}

fn load_layer(mapped: &MappedSafetensors, index: usize) -> Result<AudioEncoderLayer> {
    let prefix = format!("audio_tower.layers.{index}.");
    let named = |stem: &str, shape: &[u64]| bf16_named(mapped, &format!("{prefix}{stem}"), shape);
    Ok(AudioEncoderLayer {
        activation: AudioActivation::GeluExact,
        heads: HEADS,
        norm1_w: named("self_attn_layer_norm.weight", &[D_MODEL as u64])?,
        norm1_b: named("self_attn_layer_norm.bias", &[D_MODEL as u64])?,
        q_w: named("self_attn.q_proj.weight", &[D_MODEL as u64, D_MODEL as u64])?,
        q_b: named("self_attn.q_proj.bias", &[D_MODEL as u64])?,
        k_w: named("self_attn.k_proj.weight", &[D_MODEL as u64, D_MODEL as u64])?,
        k_b: named("self_attn.k_proj.bias", &[D_MODEL as u64])?,
        v_w: named("self_attn.v_proj.weight", &[D_MODEL as u64, D_MODEL as u64])?,
        v_b: named("self_attn.v_proj.bias", &[D_MODEL as u64])?,
        o_w: named(
            "self_attn.out_proj.weight",
            &[D_MODEL as u64, D_MODEL as u64],
        )?,
        o_b: named("self_attn.out_proj.bias", &[D_MODEL as u64])?,
        norm2_w: named("final_layer_norm.weight", &[D_MODEL as u64])?,
        norm2_b: named("final_layer_norm.bias", &[D_MODEL as u64])?,
        fc1_w: named("fc1.weight", &[FFN as u64, D_MODEL as u64])?,
        fc1_b: named("fc1.bias", &[FFN as u64])?,
        fc2_w: named("fc2.weight", &[D_MODEL as u64, FFN as u64])?,
        fc2_b: named("fc2.bias", &[D_MODEL as u64])?,
    })
}

fn bf16_named(mapped: &MappedSafetensors, name: &str, shape: &[u64]) -> Result<Vec<bf16>> {
    let copied = mapped.copy(name)?;
    ensure!(
        copied.dtype == HeaderDtype::Bf16 && copied.shape == shape,
        "{name} header"
    );
    finite_bf16(&copied, name)
}

fn finite_bf16(copied: &CopiedTensor, name: &str) -> Result<Vec<bf16>> {
    let values = copied_bf16(copied)?;
    if let Some(index) = values.iter().position(|value| !value.is_finite()) {
        bail!("non-finite {name} index {index}");
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::{
        AUDIO_STACK_BF16_F32_MAX_ABS, AudioActivation, AudioStack, ConvIn, conv2d, stride2_out,
        window_after_cnn,
    };
    use half::bf16;

    #[test]
    fn conv_lengths_match_three_stride2_layers() {
        let mut freq = 128;
        let mut time = 100;
        for _ in 0..3 {
            freq = stride2_out(freq);
            time = stride2_out(time);
        }
        assert_eq!(freq, 16);
        assert_eq!(time, 13);
        assert_eq!(window_after_cnn(13, 50, 800), 104);
    }

    #[test]
    fn tiny_conv_matches_the_publisher_bf16_bits() {
        let got = conv2d(ConvIn {
            x: &fill(24),
            batch: 1,
            in_channels: 1,
            height: 4,
            width: 6,
            weight: &fill(18),
            bias: &fill(2),
            out_channels: 2,
            activation: AudioActivation::GeluExact,
        })
        .unwrap();
        let expect = [
            0xBDE2u16, 0xBDAF, 0xBDF6, 0xBE20, 0xBE2D, 0xBE2E, 0xBE2E, 0xBE2C, 0xBE2C, 0xBDEB,
            0xBDD7, 0xBE16,
        ]
        .map(bf16::from_bits);
        assert_eq!(got, expect);
    }

    #[test]
    #[ignore = "requires FF_SOPHON_ROOT and FF_SOPHON_M2_AUDIO"]
    fn sophon_audio_stack_matches_publisher_bf16() {
        let root = std::env::var_os("FF_SOPHON_ROOT").unwrap_or_else(|| panic!("FF_SOPHON_ROOT"));
        let reference =
            std::env::var_os("FF_SOPHON_M2_AUDIO").unwrap_or_else(|| panic!("FF_SOPHON_M2_AUDIO"));
        let audio = std::path::Path::new(&root)
            .join("Sophon-Realtime-32B-Tag/thinker/audio/model.safetensors");
        let stack = AudioStack::load(&audio).unwrap();
        let bytes = std::fs::read(&reference).unwrap();
        let file = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let mel = bf16_tensor(&file, "mel");
        assert_eq!(mel.len(), 128 * 100);
        assert_eq!(mel, fill(128 * 100));
        let got = stack
            .forward_chunk(&mel, AudioActivation::GeluExact, false)
            .unwrap();
        assert_eq!(got.len(), 7 * 5120);
        assert!(
            got.iter().all(|value| value.is_finite()),
            "non-finite audio"
        );
        let exact_err = max_abs(&got, &bf16_tensor(&file, "y_bf16"));
        assert!(
            exact_err <= AUDIO_STACK_BF16_F32_MAX_ABS,
            "audio stack max_abs {exact_err}"
        );
        let tanh = stack
            .forward_chunk(&mel, AudioActivation::GeluPytorchTanh, false)
            .unwrap();
        let tanh_err = max_abs(&tanh, &bf16_tensor(&file, "y_tanh"));
        assert!(
            tanh_err <= AUDIO_STACK_BF16_F32_MAX_ABS,
            "tanh conv max_abs {tanh_err}"
        );
        let short = stack
            .forward_chunk(&mel, AudioActivation::GeluExact, true)
            .unwrap();
        let short_err = max_abs(&short, &bf16_tensor(&file, "y_short"));
        assert!(
            short_err <= AUDIO_STACK_BF16_F32_MAX_ABS,
            "short cu max_abs {short_err}"
        );
        let separated = max_abs(&got, &bf16_tensor(&file, "y_short"));
        assert!(
            separated > AUDIO_STACK_BF16_F32_MAX_ABS,
            "short control {separated}"
        );
        assert_ne!(got, tanh);
        assert_ne!(got, short);
    }

    fn fill(len: usize) -> Vec<bf16> {
        (0..len)
            .map(|i| bf16::from_f32(((i % 17) as i32 - 8) as f32 / 16.0))
            .collect()
    }

    fn max_abs(a: &[bf16], b: &[bf16]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
            .fold(0.0, f32::max)
    }

    fn bf16_tensor(file: &safetensors::SafeTensors<'_>, name: &str) -> Vec<bf16> {
        let view = file.tensor(name).unwrap();
        assert_eq!(view.dtype(), safetensors::Dtype::BF16, "{name}");
        view.data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|chunk| bf16::from_le_bytes([chunk[0], chunk[1]]))
            .collect()
    }
}
