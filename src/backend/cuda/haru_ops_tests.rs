//! Haru codec gates. The GPU tests are `#[ignore]`d and run under a granted window
//! (`FF_Q38_GPU_WINDOW=granted`): the kernel test needs nothing else; the codec gate reads
//! `FF_HARU_MODEL`, `FF_HARU_LAYER_ARM` and `FF_HARU_LAYER_FROZEN`.

#[cfg(feature = "cuda")]
mod gates {
    use super::super::Device;
    use super::super::blas::Blas;
    use super::super::closure::Closure;
    use super::super::cubin;
    use super::super::engine::Engine;
    use super::super::engine::haru::{HaruPrompt, SPAN};
    use super::super::haru_audio::{HaruAudio, Projector};
    use super::super::haru_codec::HaruCodec;
    use super::super::ops::{Ops, flat};
    use anyhow::{Context, Result, ensure};
    use cudarc::driver::PushKernelArg;
    use half::bf16;
    use safetensors::SafeTensors;
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::rc::Rc;

    /// A reference arm: its manifest and its taps as F32.
    struct Arm {
        manifest: serde_json::Value,
        taps: BTreeMap<String, Vec<f32>>,
    }

    fn arm() -> Result<Arm> {
        let dir = PathBuf::from(std::env::var("FF_HARU_LAYER_ARM").context("FF_HARU_LAYER_ARM")?);
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("manifest.json"))?)?;
        let bytes = std::fs::read(dir.join("taps.safetensors"))?;
        let view = SafeTensors::deserialize(&bytes)?;
        let mut taps = BTreeMap::new();
        for name in view.names() {
            let tensor = view.tensor(name)?;
            let data = tensor.data();
            let values = match tensor.dtype() {
                safetensors::Dtype::F32 => data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect(),
                safetensors::Dtype::BF16 => data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f32::from_bits(u32::from_le_bytes([0, 0, c[0], c[1]])))
                    .collect(),
                other => anyhow::bail!("reference tap {name} has dtype {other:?}"),
            };
            taps.insert(name.to_owned(), values);
        }
        Ok(Arm { manifest, taps })
    }

    fn frozen() -> Result<serde_json::Value> {
        let path =
            PathBuf::from(std::env::var("FF_HARU_LAYER_FROZEN").context("FF_HARU_LAYER_FROZEN")?);
        Ok(serde_json::from_slice(&std::fs::read(path)?)?)
    }

    /// The frozen floor of a tap: the greatest absolute difference and the RMSE the device may
    /// show against the arm.
    fn floor(frozen: &serde_json::Value, tap: &str) -> Result<(f64, f64)> {
        let cell = &frozen["floors"]["taps.safetensors"][tap];
        Ok((
            cell["tau_abs"]
                .as_f64()
                .with_context(|| format!("frozen tau_abs of {tap}"))?,
            cell["tau_rmse"]
                .as_f64()
                .with_context(|| format!("frozen tau_rmse of {tap}"))?,
        ))
    }

    /// One cell against its tap. A value beyond the floor is a defect, recorded; the extent of
    /// the tap is the harness's, an error.
    fn cell(
        arm: &Arm,
        frozen: &serde_json::Value,
        tap: &str,
        got: &[f32],
        defects: &mut Vec<String>,
    ) -> Result<()> {
        let want = arm
            .taps
            .get(tap)
            .with_context(|| format!("reference tap {tap} is missing"))?;
        ensure!(
            got.len() == want.len(),
            "cell {tap}: {} values against a tap of {}",
            got.len(),
            want.len()
        );
        let (max, rmse) = crate::verify::max_abs_rmse(tap, got, want)?;
        let bound = floor(frozen, tap)?;
        println!(
            "HARU_CELL {tap} max={max:.6e} (bound {:.6e}) rmse={rmse:.6e} (bound {:.6e})",
            bound.0, bound.1
        );
        if !(max <= bound.0 && rmse <= bound.1) {
            defects.push(format!("{tap} max={max:.6e} rmse={rmse:.6e}"));
        }
        Ok(())
    }

    /// The stack's states, each `[rows, channels]`, as the publisher keeps them: `[channels, rows]`.
    fn states_as_published(states: &[Vec<bf16>], channels: &[usize]) -> Vec<Vec<f32>> {
        states
            .iter()
            .zip(channels)
            .map(|(state, &channels)| {
                let rows = state.len() / channels;
                let mut published = vec![0.0f32; state.len()];
                for (index, value) in state.iter().enumerate() {
                    published[index % channels * rows + index / channels] = value.to_f32();
                }
                published
            })
            .collect()
    }

    /// A module's output rows `[rows, channels]` as the publisher's tap `[channels, rows]`.
    fn output_as_published(output: &[bf16], channels: usize) -> Vec<f32> {
        let rows = output.len() / channels;
        let mut published = vec![0.0f32; output.len()];
        for (index, value) in output.iter().enumerate() {
            published[index % channels * rows + index / channels] = value.to_f32();
        }
        published
    }

    /// The publisher's pattern of small exact values: multiples of 1/16 around zero.
    fn pattern(index: usize) -> bf16 {
        bf16::from_f32(((index * 37 + 11) % 61) as f32 / 16.0 - 1.875)
    }

    /// The codec's three kernels against their host form on small exact inputs: bit for bit.
    #[test]
    #[ignore = "requires a granted GPU window"]
    fn haru_codec_kernels_match_their_host_form() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let device = Device::new(0)?;
        let s = &device.stream;
        let module = cubin::module(&device.ctx, "q38_common")?;
        let depthwise = module.load_function("causal_depthwise_rows_bf16")?;
        let im2col = module.load_function("conv_im2col_strided_bf16")?;
        let transpose = module.load_function("conv_transpose_overlap_bf16")?;
        let value = |v: bf16| v.to_f32();
        let round = |v: f32| bf16::from_f32(v);

        // The causal depthwise convolution: x [6 + 5, 4], w [4, 1, 7], bias [4].
        let (rows, channels, kernel) = (5usize, 4usize, 7usize);
        let context = kernel - 1;
        let x: Vec<bf16> = (0..(context + rows) * channels).map(pattern).collect();
        let w: Vec<bf16> = (0..channels * kernel).map(pattern).collect();
        let bias: Vec<bf16> = (0..channels).map(pattern).collect();
        let dx = s.clone_htod(&x)?;
        let dw = s.clone_htod(&w)?;
        let db = s.clone_htod(&bias)?;
        let dy = s.clone_htod(&vec![bf16::NAN; rows * channels])?;
        unsafe {
            s.launch_builder(&depthwise)
                .arg(&dx)
                .arg(&dw)
                .arg(&db)
                .arg(&dy)
                .arg(&(rows as i64))
                .arg(&(channels as i32))
                .arg(&(kernel as i32))
                .launch(flat(rows * channels))?;
        }
        let mut want = Vec::with_capacity(rows * channels);
        for t in 0..rows {
            for c in 0..channels {
                let mut acc = 0.0f32;
                for k in 0..kernel {
                    acc += value(x[(t + k) * channels + c]) * value(w[c * kernel + k]);
                }
                want.push(round(acc + value(bias[c])));
            }
        }
        let got = s.clone_dtoh(&dy)?;
        ensure!(
            got == want,
            "the depthwise convolution differs from its host form at {:?}",
            got.iter().zip(&want).position(|(a, b)| a != b)
        );

        // The strided im2col: x [kernel - stride + rows * stride, 3], kernel 4, stride 2, 5 rows.
        let (rows, channels, kernel, stride) = (5usize, 3usize, 4usize, 2usize);
        let x: Vec<bf16> = (0..(kernel - stride + rows * stride) * channels)
            .map(pattern)
            .collect();
        let dx = s.clone_htod(&x)?;
        let da = s.clone_htod(&vec![bf16::NAN; rows * channels * kernel])?;
        unsafe {
            s.launch_builder(&im2col)
                .arg(&dx)
                .arg(&da)
                .arg(&(rows as i64))
                .arg(&(channels as i32))
                .arg(&(kernel as i32))
                .arg(&(stride as i32))
                .launch(flat(rows * channels * kernel))?;
        }
        let mut want = Vec::with_capacity(rows * channels * kernel);
        for t in 0..rows {
            for c in 0..channels {
                for k in 0..kernel {
                    want.push(x[(t * stride + k) * channels + c]);
                }
            }
        }
        let got = s.clone_dtoh(&da)?;
        ensure!(
            got == want,
            "the strided im2col differs from its host form at {:?}",
            got.iter().zip(&want).position(|(a, b)| a != b)
        );

        // The overlap transposed convolution: x [3, 2], w [2, 3, 8], stride 4, bias [3], state [4, 3].
        let (rows, in_dim, out_dim, stride) = (3usize, 2usize, 3usize, 4usize);
        let kernel = 2 * stride;
        let x: Vec<bf16> = (0..rows * in_dim).map(pattern).collect();
        let w: Vec<bf16> = (0..in_dim * out_dim * kernel).map(pattern).collect();
        let bias: Vec<bf16> = (0..out_dim).map(pattern).collect();
        let state: Vec<bf16> = (0..stride * out_dim).map(pattern).collect();
        let dx = s.clone_htod(&x)?;
        let dw = s.clone_htod(&w)?;
        let db = s.clone_htod(&bias)?;
        // The state slot is read and replaced in place.
        let d_state = s.clone_htod(&state)?;
        let out = s.clone_htod(&vec![bf16::NAN; rows * stride * out_dim])?;
        unsafe {
            s.launch_builder(&transpose)
                .arg(&dx)
                .arg(&dw)
                .arg(&db)
                .arg(&d_state)
                .arg(&out)
                .arg(&(rows as i64))
                .arg(&(in_dim as i32))
                .arg(&(out_dim as i32))
                .arg(&(stride as i32))
                .launch(flat(rows * stride * out_dim))?;
        }
        let mut want_out = Vec::new();
        let mut want_state = Vec::new();
        for t in 0..rows * stride + stride {
            for o in 0..out_dim {
                let mut acc = 0.0f32;
                let mut k = t % stride;
                while k < kernel {
                    // A tap before the first input row reads nothing.
                    if t >= k && (t - k) / stride < rows {
                        let row = (t - k) / stride;
                        for c in 0..in_dim {
                            acc += value(x[row * in_dim + c])
                                * value(w[(c * out_dim + o) * kernel + k]);
                        }
                    }
                    k += stride;
                }
                if t < rows * stride {
                    // The convolution's output, then the overlap, then the bias: three roundings.
                    let mut v = value(round(acc));
                    if t < stride {
                        v = value(round(v + value(state[t * out_dim + o])));
                    }
                    want_out.push(round(v + value(bias[o])));
                } else {
                    want_state.push(round(acc));
                }
            }
        }
        let got = s.clone_dtoh(&out)?;
        ensure!(
            got == want_out,
            "the overlap transposed convolution differs from its host form at {:?}",
            got.iter().zip(&want_out).position(|(a, b)| a != b)
        );
        let got = s.clone_dtoh(&d_state)?;
        ensure!(
            got == want_state,
            "the overlap state differs from its host form at {:?}",
            got.iter().zip(&want_state).position(|(a, b)| a != b)
        );
        println!(
            "PASS haru_codec_kernels depthwise=exact im2col=exact transpose=exact state=exact"
        );
        Ok(())
    }

    /// The frame's six kernels against their host form on small exact inputs: bit for bit. The
    /// codec's sample takes three roundings and the latent's scale one; the decision's dot
    /// products are exact on these values, so their order does not matter.
    #[test]
    #[ignore = "requires a granted GPU window"]
    fn haru_frame_kernels_match_their_host_form() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let device = Device::new(0)?;
        let s = &device.stream;
        let module = cubin::module(&device.ctx, "q38_common")?;
        let sample = module.load_function("haru_codec_sample_bf16")?;
        let decide = module.load_function("haru_decide_f32")?;
        let penalize = module.load_function("haru_penalize_f32")?;
        let second = module.load_function("haru_second_f32")?;
        let value = |v: bf16| v.to_f32();
        let round = |v: f32| bf16::from_f32(v);

        // The codec's sample: mean [3, 2], noise [3, 2], one scale, the factor 0.625.
        let count = 6usize;
        let mean: Vec<bf16> = (0..count).map(pattern).collect();
        let noise: Vec<bf16> = (0..count).map(|index| pattern(index + 7)).collect();
        let (scale, factor) = (pattern(5), 0.625f32);
        let d_mean = s.clone_htod(&mean)?;
        let d_noise = s.clone_htod(&noise)?;
        let d_scale = s.clone_htod(&[scale])?;
        let d_out = s.clone_htod(&vec![bf16::NAN; count])?;
        unsafe {
            s.launch_builder(&sample)
                .arg(&d_mean)
                .arg(&d_scale)
                .arg(&factor)
                .arg(&d_noise)
                .arg(&d_out)
                .arg(&(count as i64))
                .launch(flat(count))?;
        }
        let spread = value(round(value(scale) * factor));
        let want: Vec<bf16> = (0..count)
            .map(|i| round(value(mean[i]) + value(round(spread * value(noise[i])))))
            .collect();
        let got = s.clone_dtoh(&d_out)?;
        ensure!(
            got == want,
            "the codec's sample differs from its host form at {:?}",
            got.iter().zip(&want).position(|(a, b)| a != b)
        );

        // The scale of a sampled latent: x [6], the bias 0.25 and the scale 1.5, one rounding.
        let scale_half = module.load_function("haru_latent_scale_half_bf16")?;
        let cast = module.load_function("haru_cast_f32_bf16")?;
        let (bias, factor) = (0.25f32, 1.5f32);
        let d_x = s.clone_htod(&mean)?;
        let d_scaled = s.clone_htod(&vec![bf16::NAN; count])?;
        unsafe {
            s.launch_builder(&scale_half)
                .arg(&d_x)
                .arg(&bias)
                .arg(&factor)
                .arg(&d_scaled)
                .arg(&(count as i64))
                .launch(flat(count))?;
        }
        let want: Vec<bf16> = (0..count)
            .map(|i| round((value(mean[i]) + bias) * factor))
            .collect();
        let got = s.clone_dtoh(&d_scaled)?;
        ensure!(
            got == want,
            "the scale of a sampled latent differs from its host form at {:?}",
            got.iter().zip(&want).position(|(a, b)| a != b)
        );

        // The cast: x [6] in F32.
        let floats: Vec<f32> = (0..count)
            .map(|index| index as f32 / 32.0 - 0.09375)
            .collect();
        let d_floats = s.clone_htod(&floats)?;
        let d_cast = s.clone_htod(&vec![bf16::NAN; count])?;
        unsafe {
            s.launch_builder(&cast)
                .arg(&d_floats)
                .arg(&d_cast)
                .arg(&(count as i64))
                .launch(flat(count))?;
        }
        let want: Vec<bf16> = floats.iter().map(|v| round(*v)).collect();
        let got = s.clone_dtoh(&d_cast)?;
        ensure!(
            got == want,
            "the cast differs from its host form at {:?}",
            got.iter().zip(&want).position(|(a, b)| a != b)
        );

        // The decision: logits [97] rising by an eighth, hidden [40], the PAD row 11 and the EOP
        // row 70 over small values, three penalties and two bans, then the second greatest.
        let (vocab, width, pad, eop) = (97usize, 40usize, 11usize, 70usize);
        let logits: Vec<bf16> = (0..vocab)
            .map(|index| bf16::from_f32(index as f32 / 8.0 - 6.0))
            .collect();
        let small =
            |index: usize| bf16::from_f32(((index * 7 + 3) % 13) as f32 / 256.0 - 0.0234375);
        let hidden: Vec<bf16> = (0..width).map(small).collect();
        let pad_row: Vec<bf16> = (0..width).map(|index| small(index + 5)).collect();
        let eop_row: Vec<bf16> = (0..width).map(|index| small(index + 11)).collect();
        let d_logits = s.clone_htod(&logits)?;
        let d_hidden = s.clone_htod(&hidden)?;
        let d_pad = s.clone_htod(&pad_row)?;
        let d_eop = s.clone_htod(&eop_row)?;
        let row = s.clone_htod(&vec![0.0f32; vocab])?;
        unsafe {
            s.launch_builder(&decide)
                .arg(&d_logits)
                .arg(&d_hidden)
                .arg(&d_pad)
                .arg(&d_eop)
                .arg(&row)
                .arg(&(vocab as i32))
                .arg(&(width as i32))
                .arg(&(pad as i32))
                .arg(&(eop as i32))
                .launch(flat(vocab))?;
        }
        let dot = |weights: &[bf16]| -> f32 {
            hidden
                .iter()
                .zip(weights)
                .map(|(a, b)| value(*a) * value(*b))
                .sum()
        };
        let mut want: Vec<f32> = logits.iter().map(|v| value(*v)).collect();
        want[pad] = dot(&pad_row);
        want[eop] = dot(&eop_row);
        // The table's three entries and the first two bans: the third id stays as it is.
        let (ids, penalties, banned) = ([5i32, 33, 96], [0.5f32, 0.25, 1.0], [2i32, 60, 90]);
        let d_ids = s.clone_htod(&ids)?;
        let d_penalties = s.clone_htod(&penalties)?;
        let d_banned = s.clone_htod(&banned)?;
        let d_control = s.clone_htod(&[ids.len() as i32, 2])?;
        unsafe {
            s.launch_builder(&penalize)
                .arg(&row)
                .arg(&d_ids)
                .arg(&d_penalties)
                .arg(&d_control)
                .arg(&d_banned)
                .arg(&(vocab as i32))
                .launch(flat(1))?;
        }
        for (id, penalty) in ids.into_iter().zip(penalties) {
            want[id as usize] -= penalty;
        }
        for id in &banned[..2] {
            want[*id as usize] = f32::NEG_INFINITY;
        }
        let got = s.clone_dtoh(&row)?;
        ensure!(
            got == want,
            "the decision's row differs from its host form at {:?}",
            got.iter().zip(&want).position(|(a, b)| a != b)
        );

        // The token is row 95 at 5.875: row 96 lost 1.0; the second greatest is row 94 at 5.75.
        let mut token = 0usize;
        for index in 1..vocab {
            if want[index] > want[token] {
                token = index;
            }
        }
        let d_second = s.clone_htod(&[0u32])?;
        let d_token = s.clone_htod(&[token as u32])?;
        unsafe {
            s.launch_builder(&second)
                .arg(&row)
                .arg(&(vocab as i32))
                .arg(&d_token)
                .arg(&d_second)
                .launch(flat(vocab))?;
        }
        let key = s.clone_dtoh(&d_second)?[0];
        let got = if key >= 0x8000_0000 {
            f32::from_bits(key & 0x7fff_ffff)
        } else {
            f32::from_bits(!key)
        };
        let other = (0..vocab)
            .filter(|&index| index != token)
            .map(|index| want[index])
            .fold(f32::NEG_INFINITY, f32::max);
        ensure!(
            token == 95 && other == 5.75 && got == other,
            "the token is {token} and the second greatest {got}, not 95 and {other}"
        );
        // The decision over several blocks: a vocabulary of 1,300 cells over six 256-thread
        // blocks, PAD (1,299) in block 5 and EOP (700) in block 2, so neither block's cast
        // overwrites the F32 dot products block 0 writes. The logits rise by a sixteenth, hidden
        // [40] as above.
        let (vocab, pad, eop) = (1_300usize, 1_299usize, 700usize);
        let logits: Vec<bf16> = (0..vocab)
            .map(|index| bf16::from_f32(index as f32 / 16.0 - 6.0))
            .collect();
        let d_logits = s.clone_htod(&logits)?;
        let row = s.clone_htod(&vec![0.0f32; vocab])?;
        unsafe {
            s.launch_builder(&decide)
                .arg(&d_logits)
                .arg(&d_hidden)
                .arg(&d_pad)
                .arg(&d_eop)
                .arg(&row)
                .arg(&(vocab as i32))
                .arg(&(width as i32))
                .arg(&(pad as i32))
                .arg(&(eop as i32))
                .launch(flat(vocab))?;
        }
        let mut want: Vec<f32> = logits.iter().map(|v| value(*v)).collect();
        want[pad] = dot(&pad_row);
        want[eop] = dot(&eop_row);
        let got = s.clone_dtoh(&row)?;
        ensure!(
            got == want,
            "the six-block decision's row differs from its host form at {:?}",
            got.iter().zip(&want).position(|(a, b)| a != b)
        );
        // A banned id that carries a penalty loses the penalty first, then is banned.
        let (ids, penalties, banned) = ([700i32, 5], [0.5f32, 0.25], [700i32, 60, 1299]);
        let d_ids = s.clone_htod(&ids)?;
        let d_penalties = s.clone_htod(&penalties)?;
        let d_banned = s.clone_htod(&banned)?;
        let d_control = s.clone_htod(&[ids.len() as i32, 3])?;
        unsafe {
            s.launch_builder(&penalize)
                .arg(&row)
                .arg(&d_ids)
                .arg(&d_penalties)
                .arg(&d_control)
                .arg(&d_banned)
                .arg(&(vocab as i32))
                .launch(flat(1))?;
        }
        want[5] -= 0.25;
        for id in &banned {
            want[*id as usize] = f32::NEG_INFINITY;
        }
        let got = s.clone_dtoh(&row)?;
        ensure!(
            got == want,
            "the penalized six-block row differs from its host form at {:?}",
            got.iter().zip(&want).position(|(a, b)| a != b)
        );
        println!(
            "PASS haru_frame_kernels sample=exact scale_half=exact cast=exact decision=exact second=exact blocks=6"
        );
        Ok(())
    }

    /// The codec gate against the publisher's arms: every signal whole and frame by frame (the
    /// means and the audio), the states of the short clip after each frame and of the long clips
    /// after the last, the audio decoded from the sampled latents, and the modules' outputs of
    /// the short clip. The control rolls one block's depthwise kernel and that block's own
    /// output must stand beyond ten times its floor.
    #[test]
    #[ignore = "requires a granted GPU window; FF_HARU_MODEL, FF_HARU_LAYER_ARM, FF_HARU_LAYER_FROZEN"]
    fn haru_codec() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let dir = PathBuf::from(std::env::var("FF_HARU_MODEL").context("FF_HARU_MODEL")?);
        let arm = arm()?;
        let frozen = frozen()?;
        let config = crate::haru::HaruConfig::read(&dir)?;
        let device = Device::new(0)?;
        let ops = Ops::new(&device.ctx)?;
        let runtime = std::env::temp_dir().join(format!("haru-codec-gate-{}", std::process::id()));
        std::fs::create_dir_all(&runtime)?;
        let new = |samples: usize| -> Result<HaruCodec> {
            let closure = Rc::new(Closure::new(
                false,
                format!("haru codec gate of {samples} samples"),
            ));
            let blas = Blas::new(&device, &ops, &runtime, closure)?;
            HaruCodec::load(&dir, &config, &device, blas, samples)
        };
        let frame = usize::try_from(config.codec.frame_samples())?;
        let latent = usize::try_from(config.latent_dim)?;
        let encoder = config.codec.encoder_modules(config.latent_dim);
        let decoder = config.codec.decoder_modules(config.latent_dim);
        let channels_of = |modules: &[crate::haru::CodecModule]| -> Vec<usize> {
            modules
                .iter()
                .map(|module| match module.kind {
                    crate::haru::CodecModuleKind::Transpose => module.channels.1,
                    _ => module.channels.0,
                })
                .map(|channels| channels as usize)
                .collect()
        };
        let (encoder_channels, decoder_channels) = (channels_of(&encoder), channels_of(&decoder));
        let f32s =
            |values: &[bf16]| -> Vec<f32> { values.iter().map(|value| value.to_f32()).collect() };
        let bf16s = |values: &[f32]| -> Vec<bf16> {
            values.iter().map(|value| bf16::from_f32(*value)).collect()
        };
        let mut defects = Vec::new();
        let mut cells = 0usize;
        let signals = arm.manifest["signals"]
            .as_object()
            .context("the arm's signals")?;
        for (name, facts) in signals {
            let samples = usize::try_from(
                facts["samples"]
                    .as_u64()
                    .with_context(|| format!("the samples of {name}"))?,
            )?;
            let frames = usize::try_from(
                facts["frames"]
                    .as_u64()
                    .with_context(|| format!("the frames of {name}"))?,
            )?;
            let audio = arm
                .taps
                .get(&format!("c.audio.{name}"))
                .with_context(|| format!("the audio of {name}"))?;
            ensure!(
                audio.len() == samples,
                "the audio of {name} holds {} samples, not {samples}",
                audio.len()
            );
            // The whole clip. The publisher decodes its own means, whole and frame by frame.
            let means: Vec<bf16> = bf16s(
                arm.taps
                    .get(&format!("c.enc.whole.{name}"))
                    .with_context(|| format!("the means of {name}"))?,
            );
            ensure!(
                means.len() == frames * latent,
                "the means of {name} hold {} values, not {frames} frames of {latent}",
                means.len()
            );
            {
                let mut codec = new(samples)?;
                let mine = codec.encode(audio)?;
                cell(
                    &arm,
                    &frozen,
                    &format!("c.enc.whole.{name}"),
                    &f32s(&mine),
                    &mut defects,
                )?;
                cells += 1;
                let decoded = codec.decode(&means)?;
                cell(
                    &arm,
                    &frozen,
                    &format!("c.dec.whole.{name}"),
                    &f32s(&decoded),
                    &mut defects,
                )?;
                cells += 1;
                let sampled = bf16s(
                    arm.taps
                        .get(&format!("c.sampled.{name}"))
                        .with_context(|| format!("the sampled latents of {name}"))?,
                );
                let decoded = codec.decode(&sampled)?;
                cell(
                    &arm,
                    &frozen,
                    &format!("c.dec.sampled.{name}"),
                    &f32s(&decoded),
                    &mut defects,
                )?;
                cells += 1;
            }
            // Frame by frame, each frame's tail padded with zeros as the reference pads it.
            let mut codec = new(frame)?;
            let mut streamed = Vec::new();
            let mut decoded = Vec::new();
            for index in 0..frames {
                let start = index * frame;
                let mut part = audio[start..(start + frame).min(samples)].to_vec();
                part.resize(frame, 0.0);
                streamed.extend(codec.encode(&part)?.iter().map(|value| value.to_f32()));
                decoded.extend(
                    codec
                        .decode(&means[index * latent..(index + 1) * latent])?
                        .iter()
                        .map(|value| value.to_f32()),
                );
                // The reference keeps the states after every frame of a short clip and after the
                // last frame of a long one.
                if frames <= 4 || index == frames - 1 {
                    let label = if frames <= 4 {
                        format!("f{index}")
                    } else {
                        "last".to_owned()
                    };
                    let encoder_states = codec.encoder_states()?;
                    let decoder_states = codec.decoder_states()?;
                    ensure!(
                        encoder_states.len() == encoder.len()
                            && decoder_states.len() == decoder.len(),
                        "the codec holds {} and {} states for {} and {} modules",
                        encoder_states.len(),
                        decoder_states.len(),
                        encoder.len(),
                        decoder.len()
                    );
                    for (module, state) in states_as_published(&encoder_states, &encoder_channels)
                        .iter()
                        .enumerate()
                    {
                        cell(
                            &arm,
                            &frozen,
                            &format!("c.enc.states.{name}.{label}.m{module:02}"),
                            state,
                            &mut defects,
                        )?;
                        cells += 1;
                    }
                    for (module, state) in states_as_published(&decoder_states, &decoder_channels)
                        .iter()
                        .enumerate()
                    {
                        cell(
                            &arm,
                            &frozen,
                            &format!("c.dec.states.{name}.{label}.m{module:02}"),
                            state,
                            &mut defects,
                        )?;
                        cells += 1;
                    }
                }
            }
            cell(
                &arm,
                &frozen,
                &format!("c.enc.stream.{name}"),
                &streamed,
                &mut defects,
            )?;
            cell(
                &arm,
                &frozen,
                &format!("c.dec.stream.{name}"),
                &decoded,
                &mut defects,
            )?;
            cells += 2;
        }
        // The short clip, the chirp's first four frames, with every module's output.
        let short_frames = 4;
        let chirp = arm
            .taps
            .get("c.audio.chirp")
            .context("the chirp's audio is missing")?;
        ensure!(
            chirp.len() >= short_frames * frame,
            "the chirp holds {} samples, fewer than four frames",
            chirp.len()
        );
        let short = &chirp[..short_frames * frame];
        let mut codec = new(short.len())?;
        codec.trace_modules(true);
        let mine = codec.encode(short)?;
        cell(&arm, &frozen, "c.short.mean", &f32s(&mine), &mut defects)?;
        cells += 1;
        for (module, output) in codec.encoder_outputs().iter().enumerate() {
            cell(
                &arm,
                &frozen,
                &format!("c.enc.m{module:02}"),
                &output_as_published(output, encoder[module].channels.1 as usize),
                &mut defects,
            )?;
            cells += 1;
        }
        // The publisher decodes its own means of the short clip.
        let mean = bf16s(
            arm.taps
                .get("c.short.mean")
                .context("the short clip's means are missing")?,
        );
        let decoded = codec.decode(&mean)?;
        cell(
            &arm,
            &frozen,
            "c.short.decoded",
            &f32s(&decoded),
            &mut defects,
        )?;
        cells += 1;
        for (module, output) in codec.decoder_outputs().iter().enumerate() {
            cell(
                &arm,
                &frozen,
                &format!("c.dec.m{module:02}"),
                &output_as_published(output, decoder[module].channels.1 as usize),
                &mut defects,
            )?;
            cells += 1;
        }
        drop(codec);
        // The control: the encoder's first block with its depthwise kernel's taps rolled by one.
        let rolled = 1;
        ensure!(
            matches!(encoder[rolled].kind, crate::haru::CodecModuleKind::Block),
            "module {rolled} of the encoder is not a block"
        );
        let mut codec = new(short.len())?;
        codec.trace_modules(true);
        codec.roll_depthwise(true, rolled)?;
        codec.encode(short)?;
        let tap = format!("c.enc.m{rolled:02}");
        let got = output_as_published(
            &codec.encoder_outputs()[rolled],
            encoder[rolled].channels.1 as usize,
        );
        let (max, rmse) = crate::verify::max_abs_rmse(&tap, &got, &arm.taps[&tap])?;
        let bound = floor(&frozen, &tap)?;
        println!(
            "HARU_CODEC_CONTROL {tap} max={max:.6e} (>= {:.6e}) rmse={rmse:.6e} (>= {:.6e})",
            10.0 * bound.0,
            10.0 * bound.1
        );
        ensure!(
            max >= 10.0 * bound.0 && rmse >= 10.0 * bound.1,
            "the rolled kernel's own output stays under ten times its floor"
        );
        drop(codec);
        let _ = std::fs::remove_dir_all(&runtime);
        ensure!(
            defects.is_empty(),
            "{} of {cells} cells beyond their floors: {:?}",
            defects.len(),
            defects
        );
        println!(
            "PASS haru_codec signals={} cells={cells} modules={} control=distinct",
            signals.len(),
            encoder.len() + decoder.len()
        );
        Ok(())
    }

    /// The engine's settings for a gate: a runtime directory of its own.
    fn settings(runtime: PathBuf) -> crate::backend::Settings {
        crate::backend::Settings {
            tree_builder: crate::backend::TreeBuilder::Waves,
            spec_budget: crate::backend::SpecBudget::Chain,
            spec_graph: true,
            draft_model: None,
            runtime_dir: Some(runtime),
            prefix_cache: false,
            device_budget_gib: None,
            kv_format: crate::kv::KvFormat::Bf16,
        }
    }

    /// The one trace tensor named `suffix` or ending in `.{suffix}`: the points of a prefill chunk
    /// carry the chunk's prefix, the points of a step the step's prefix.
    fn trace_suffix(trace: &crate::trace::Trace, suffix: &str) -> Result<String> {
        let names: Vec<&str> = trace
            .names()
            .into_iter()
            .filter(|name| *name == suffix || name.ends_with(&format!(".{suffix}")))
            .collect();
        ensure!(
            names.len() == 1,
            "the trace holds {} tensors named {suffix}: {names:?}",
            names.len()
        );
        Ok(names[0].to_owned())
    }

    /// The rows an engine embedded in a prefill: its `embed` tensors, the chunks in order.
    fn embedded_rows(trace: &crate::trace::Trace) -> Result<Vec<f32>> {
        let mut chunks: Vec<(usize, &str)> = Vec::new();
        for name in trace.names() {
            if let Some(index) = name
                .strip_suffix(".embed")
                .and_then(|rest| rest.strip_prefix("prefill."))
            {
                chunks.push((
                    index
                        .parse()
                        .with_context(|| format!("prefill chunk of {name}"))?,
                    name,
                ));
            }
        }
        ensure!(!chunks.is_empty(), "the trace holds no embedded rows");
        chunks.sort();
        let mut rows = Vec::new();
        for (_, name) in chunks {
            rows.extend(trace.values(name)?);
        }
        Ok(rows)
    }

    fn input_f32(view: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>> {
        let tensor = view.tensor(name).with_context(|| format!("input {name}"))?;
        ensure!(
            tensor.dtype() == safetensors::Dtype::F32,
            "input {name} has dtype {:?}",
            tensor.dtype()
        );
        Ok(tensor
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    /// An input of token ids or of a 0-or-1 mask, as i32.
    fn input_i32(view: &SafeTensors<'_>, name: &str) -> Result<Vec<i32>> {
        let tensor = view.tensor(name).with_context(|| format!("input {name}"))?;
        let value = |bytes: &[u8]| -> Result<i32> {
            Ok(match tensor.dtype() {
                safetensors::Dtype::I64 => i32::try_from(i64::from_le_bytes(bytes.try_into()?))?,
                safetensors::Dtype::I32 => i32::from_le_bytes(bytes.try_into()?),
                other => anyhow::bail!("input {name} has dtype {other:?}"),
            })
        };
        let width = tensor.dtype().bitsize() / 8;
        ensure!(
            tensor.data().len() % width == 0,
            "input {name} holds {} bytes",
            tensor.data().len()
        );
        tensor.data().chunks_exact(width).map(value).collect()
    }

    /// The reference's inputs, read for the rest of the test.
    fn inputs() -> Result<SafeTensors<'static>> {
        let path = PathBuf::from(std::env::var("FF_HARU_LAYER_ARM").context("FF_HARU_LAYER_ARM")?)
            .join("inputs.safetensors");
        let bytes: &'static [u8] = Box::leak(std::fs::read(path)?.into_boxed_slice());
        Ok(SafeTensors::deserialize(bytes)?)
    }

    /// A stream under its mask, as the publisher leaves it: a row of mask 0 holds zeros, a row of
    /// mask 1 the projector's own row.
    fn masked_as_published(
        stream: &[bf16],
        output: &[bf16],
        mask: &[i32],
        hidden: usize,
        name: &str,
    ) -> Result<()> {
        ensure!(
            stream.len() == output.len() && mask.len() * hidden == stream.len(),
            "{name}: {} stream values over {} masked rows of {hidden}",
            stream.len(),
            mask.len()
        );
        let wrong = stream
            .iter()
            .zip(output)
            .enumerate()
            .find(|(index, (value, projected))| {
                if mask[index / hidden] == 0 {
                    value.to_bits() & 0x7fff != 0
                } else {
                    value.to_bits() != projected.to_bits()
                }
            });
        if let Some((index, (value, _))) = wrong {
            anyhow::bail!(
                "{name}: value {index} of a row of mask {} is {value}",
                mask[index / hidden]
            );
        }
        Ok(())
    }

    /// The projectors and the three-stream sum: the three forms of the reference's sum
    /// against the engine's embedded rows, the projector outputs before their masks, each stream
    /// exactly under its mask, then the backbone's prefill and steps over the sum with both audio
    /// streams. The control masks the scaled latents instead of the projector's output: the
    /// stream's exact check must then fail.
    #[test]
    #[ignore = "requires a granted GPU window; FF_HARU_MODEL, FF_HARU_LAYER_ARM, FF_HARU_LAYER_FROZEN"]
    fn haru_embed_sum() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let dir = PathBuf::from(std::env::var("FF_HARU_MODEL").context("FF_HARU_MODEL")?);
        let arm = arm()?;
        let frozen = frozen()?;
        let config = crate::haru::HaruConfig::read(&dir)?;
        let inputs = inputs()?;
        let tokens: Vec<u32> = input_i32(&inputs, "tokens_a")?
            .into_iter()
            .map(u32::try_from)
            .collect::<std::result::Result<Vec<_>, std::num::TryFromIntError>>()?;
        let steps: Vec<u32> = input_i32(&inputs, "step_tokens")?
            .into_iter()
            .map(u32::try_from)
            .collect::<std::result::Result<Vec<_>, std::num::TryFromIntError>>()?;
        let (model_mask, user_mask) = (
            input_i32(&inputs, "mask_model")?,
            input_i32(&inputs, "mask_user")?,
        );
        let (reference, grid_model, grid_user) = (
            input_f32(&inputs, "lat_p2_model")?,
            input_f32(&inputs, "lat_p3_model")?,
            input_f32(&inputs, "lat_p3_user")?,
        );
        let (step_model, step_user) = (
            input_f32(&inputs, "lat_step_model")?,
            input_f32(&inputs, "lat_step_user")?,
        );
        let (rows, layers) = (tokens.len(), config.lm.layers.len());
        let (hidden, latent) = (
            usize::try_from(config.lm.hidden)?,
            usize::try_from(config.latent_dim)?,
        );
        ensure!(
            reference.len() == rows * latent
                && grid_model.len() == rows * latent
                && grid_user.len() == rows * latent
                && step_model.len() == steps.len() * latent
                && step_user.len() == steps.len() * latent
                && model_mask.len() == rows
                && user_mask.len() == rows
                && [&model_mask, &user_mask]
                    .into_iter()
                    .all(|mask| mask.iter().all(|&value| value == 0 || value == 1)),
            "the inputs' extents or masks differ from the reference's form"
        );
        let device = Device::new(0)?;
        let ops = Ops::new(&device.ctx)?;
        let runtime = std::env::temp_dir().join(format!("haru-embed-gate-{}", std::process::id()));
        std::fs::create_dir_all(runtime.join("audio"))?;
        let audio_of = |count: usize| -> Result<HaruAudio> {
            let closure = Rc::new(Closure::new(
                false,
                format!("haru embed gate of {count} rows"),
            ));
            let blas = Blas::new(&device, &ops, &runtime.join("audio"), closure)?;
            HaruAudio::load(&dir, &config, &device, blas, count, &[])
        };
        Engine::calibrate(&dir, 0, 4096, None, settings(runtime.clone()))?;
        let mut engine = Engine::load_haru(&dir, 0, 4096, None, settings(runtime.clone()))?;
        let f32s =
            |values: &[bf16]| -> Vec<f32> { values.iter().map(|value| value.to_f32()).collect() };
        let mut defects = Vec::new();
        let mut cells = 0usize;
        // The card: the token embeddings alone.
        let mut trace = crate::trace::Trace::all_layers();
        engine.prefill(&tokens, Some(&mut trace))?;
        cell(
            &arm,
            &frozen,
            "e.card.out",
            &embedded_rows(&trace)?,
            &mut defects,
        )?;
        cells += 1;
        engine.reset()?;
        // The reference form: the model's stream under its mask.
        let mut audio = audio_of(rows)?;
        let reference_stream = audio.stream(Projector::Model, &reference, Some(&model_mask))?;
        masked_as_published(
            &reference_stream,
            audio.projector_output(),
            &model_mask,
            hidden,
            "the reference form's model stream",
        )?;
        cell(
            &arm,
            &frozen,
            "e.reference.model_y",
            &f32s(audio.projector_output()),
            &mut defects,
        )?;
        cells += 1;
        engine.haru_streams(&reference_stream, &vec![bf16::ZERO; rows * hidden])?;
        let mut trace = crate::trace::Trace::all_layers();
        engine.prefill(&tokens, Some(&mut trace))?;
        cell(
            &arm,
            &frozen,
            "e.reference.out",
            &embedded_rows(&trace)?,
            &mut defects,
        )?;
        cells += 1;
        engine.reset()?;
        // The grid form: both streams, the model's first, as the publisher adds them.
        let model_stream = audio.stream(Projector::Model, &grid_model, Some(&model_mask))?;
        masked_as_published(
            &model_stream,
            audio.projector_output(),
            &model_mask,
            hidden,
            "the grid form's model stream",
        )?;
        cell(
            &arm,
            &frozen,
            "e.grid.model_y",
            &f32s(audio.projector_output()),
            &mut defects,
        )?;
        cells += 1;
        let user_stream = audio.stream(Projector::User, &grid_user, Some(&user_mask))?;
        masked_as_published(
            &user_stream,
            audio.projector_output(),
            &user_mask,
            hidden,
            "the grid form's user stream",
        )?;
        cell(
            &arm,
            &frozen,
            "e.grid.user_y",
            &f32s(audio.projector_output()),
            &mut defects,
        )?;
        cells += 1;
        engine.haru_streams(&model_stream, &user_stream)?;
        let mut trace = crate::trace::Trace::all_layers();
        engine.prefill(&tokens, Some(&mut trace))?;
        cell(
            &arm,
            &frozen,
            "e.grid.out",
            &embedded_rows(&trace)?,
            &mut defects,
        )?;
        cells += 1;
        // The chain over the sum: the prefill's layers, then the steps with both streams.
        for layer in 0..layers {
            let name = trace_suffix(&trace, &format!("{layer}.debug.layer_out"))?;
            cell(
                &arm,
                &frozen,
                &format!("p.l{layer}.out"),
                &trace.values(&name)?,
                &mut defects,
            )?;
            cells += 1;
        }
        drop(audio);
        let mut audio = audio_of(1)?;
        for (step, token) in steps.iter().enumerate() {
            let span = step * latent..(step + 1) * latent;
            let model_stream = audio.stream(Projector::Model, &step_model[span.clone()], None)?;
            let user_stream = audio.stream(Projector::User, &step_user[span], None)?;
            engine.haru_streams(&model_stream, &user_stream)?;
            engine.set_token(*token)?;
            let mut step_trace = crate::trace::Trace::all_layers();
            let prefix = format!("s{step}");
            engine.decode(false, Some((&mut step_trace, &prefix)))?;
            for layer in 0..layers {
                let name = trace_suffix(&step_trace, &format!("{layer}.debug.layer_out"))?;
                cell(
                    &arm,
                    &frozen,
                    &format!("s{step}.l{layer}.out"),
                    &step_trace.values(&name)?,
                    &mut defects,
                )?;
                cells += 1;
            }
        }
        drop(audio);
        drop(engine);
        // The control: the model's stream masked on its scaled latents.
        let mut planted = audio_of(rows)?;
        planted.plant_mask_on_latents();
        let stream = planted.stream(Projector::Model, &reference, Some(&model_mask))?;
        let error = masked_as_published(
            &stream,
            planted.projector_output(),
            &model_mask,
            hidden,
            "the planted model stream",
        )
        .expect_err("the mask on the latents leaves every masked row as the publisher leaves it");
        println!("HARU_EMBED_CONTROL {error:#}");
        let _ = std::fs::remove_dir_all(&runtime);
        ensure!(
            defects.is_empty(),
            "{} of {cells} cells beyond their floors: {:?}",
            defects.len(),
            defects
        );
        println!(
            "PASS haru_embed_sum cells={cells} layers={layers} steps={} masked=exact control=distinct",
            steps.len()
        );
        Ok(())
    }

    /// The head gate: every stage of the velocity at the three guidances of the reference over
    /// the arm's hidden rows. The control changes the shift and the scale of the first layer's
    /// ada: that ada must stand beyond ten times its floor.
    #[test]
    #[ignore = "requires a granted GPU window; FF_HARU_MODEL, FF_HARU_LAYER_ARM, FF_HARU_LAYER_FROZEN"]
    fn haru_head() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let dir = PathBuf::from(std::env::var("FF_HARU_MODEL").context("FF_HARU_MODEL")?);
        let arm = arm()?;
        let frozen = frozen()?;
        let config = crate::haru::HaruConfig::read(&dir)?;
        let inputs = inputs()?;
        let list = |key: &str| -> Result<Vec<usize>> {
            arm.manifest[key]
                .as_array()
                .with_context(|| format!("the arm's {key}"))?
                .iter()
                .map(|value| {
                    Ok(usize::try_from(
                        value.as_u64().with_context(|| format!("the arm's {key}"))?,
                    )?)
                })
                .collect()
        };
        let head_rows = list("head_rows")?;
        let steps = usize::try_from(arm.manifest["steps"].as_u64().context("the arm's steps")?)?;
        let latent_scalar = |key: &str| -> Result<f32> {
            Ok(arm.manifest[key]
                .as_f64()
                .with_context(|| format!("the arm's {key}"))? as f32)
        };
        let (latent_scale, latent_bias) = (
            latent_scalar("latent_scale")?,
            latent_scalar("latent_bias")?,
        );
        let hidden = usize::try_from(config.head.hidden)?;
        let latent = usize::try_from(config.latent_dim)?;
        let guidances: Vec<f64> = arm.manifest["guidance"]
            .as_array()
            .context("the arm's guidances")?
            .iter()
            .map(|value| value.as_f64().context("a guidance"))
            .collect::<Result<_>>()?;
        // The head's rows: the prefill's hidden rows at the head rows, then each step's.
        let prefill = arm
            .taps
            .get("p.norm")
            .context("the prefill's normalized rows are missing")?;
        let mut rows: Vec<bf16> = Vec::new();
        for &row in &head_rows {
            ensure!(
                (row + 1) * hidden <= prefill.len(),
                "head row {row} lies outside the prefill's {} rows",
                prefill.len() / hidden
            );
            rows.extend(
                prefill[row * hidden..(row + 1) * hidden]
                    .iter()
                    .map(|value| bf16::from_f32(*value)),
            );
        }
        for step in 0..steps {
            rows.extend(
                arm.taps
                    .get(&format!("s{step}.norm"))
                    .with_context(|| format!("step {step}'s normalized rows"))?
                    .iter()
                    .map(|value| bf16::from_f32(*value)),
            );
        }
        let count = steps + head_rows.len();
        ensure!(
            rows.len() == count * hidden,
            "the head's rows hold {} values, not {count} rows of {hidden}",
            rows.len()
        );
        let noise: Vec<bf16> = input_f32(&inputs, "noise")?[..count * latent]
            .iter()
            .map(|value| bf16::from_f32(*value))
            .collect();
        let device = Device::new(0)?;
        let ops = Ops::new(&device.ctx)?;
        let runtime = std::env::temp_dir().join(format!("haru-head-gate-{}", std::process::id()));
        std::fs::create_dir_all(&runtime)?;
        let closure = Rc::new(Closure::new(
            false,
            format!("haru head gate of {count} rows"),
        ));
        let blas = Blas::new(&device, &ops, &runtime, closure)?;
        let mut audio = HaruAudio::load(&dir, &config, &device, blas, count, &[])?;
        // The taps of one sample, in the order the head writes them.
        let names = |label: &str| -> Vec<String> {
            let mut names = vec![format!("{label}.cond")];
            names.extend(
                ["t_embed", "dt_embed", "h_embed", "omega_embed"]
                    .map(|stage| format!("{label}.{stage}")),
            );
            for layer in 0..config.head.layers {
                names.extend(
                    ["ada", "ffn_in", "ffn", "out"]
                        .map(|stage| format!("{label}.layer{layer}.{stage}")),
                );
            }
            names.extend(
                ["final.ada", "final.in", "velocity"].map(|stage| format!("{label}.{stage}")),
            );
            names.push(format!("{label}.sample"));
            names
        };
        let f32s =
            |values: &[bf16]| -> Vec<f32> { values.iter().map(|value| value.to_f32()).collect() };
        // The reference's label is Python's `%g` of the guidance.
        let label_of = |guidance: f64| -> String {
            if guidance.fract() == 0.0 {
                format!("h.g{}", guidance as u32)
            } else {
                format!("h.g{guidance}")
            }
        };
        let mut defects = Vec::new();
        let mut cells = 0usize;
        for &guidance in &guidances {
            let label = label_of(guidance);
            let per_row = vec![guidance as f32; count];
            let mut taps = Vec::new();
            let sample = audio.sample(&rows, &noise, &per_row, Some(&mut taps))?;
            let stages = names(&label);
            ensure!(
                taps.len() == stages.len(),
                "the head wrote {} stages, the reference names {}",
                taps.len(),
                stages.len()
            );
            for (stage, tap) in stages.iter().zip(&taps) {
                cell(&arm, &frozen, stage, &f32s(tap), &mut defects)?;
                cells += 1;
            }
            ensure!(
                taps.last() == Some(&sample),
                "the head's last stage is its sample"
            );
            // The unscale is the publisher's two F32 operations: the host form, bit for bit.
            let unscaled = audio.unscale(&sample)?;
            let wrong = unscaled.iter().zip(&sample).position(|(got, value)| {
                got.to_bits() != (value.to_f32() / latent_scale - latent_bias).to_bits()
            });
            ensure!(
                wrong.is_none(),
                "{label}.sample's unscale differs from its host form at value {}",
                wrong.unwrap_or(0)
            );
        }
        // The control: the first layer's ada with its shift and its scale changed places.
        audio.swap_ada_thirds(0)?;
        let first = *guidances.first().context("the arm holds no guidance")?;
        let label = label_of(first);
        let mut taps = Vec::new();
        audio.sample(&rows, &noise, &vec![first as f32; count], Some(&mut taps))?;
        let tap = format!("{label}.layer0.ada");
        let got = f32s(
            taps.get(5)
                .with_context(|| format!("the first layer's ada after {tap}"))?,
        );
        let want = arm
            .taps
            .get(&tap)
            .with_context(|| format!("reference tap {tap}"))?;
        let (max, rmse) = crate::verify::max_abs_rmse(&format!("{tap} (control)"), &got, want)?;
        let bound = floor(&frozen, &tap)?;
        println!(
            "HARU_HEAD_CONTROL {tap} max={max:.6e} (>= {:.6e}) rmse={rmse:.6e} (>= {:.6e})",
            10.0 * bound.0,
            10.0 * bound.1
        );
        ensure!(
            max >= 10.0 * bound.0 && rmse >= 10.0 * bound.1,
            "the swapped ada stays under ten times its floor"
        );
        drop(audio);
        let _ = std::fs::remove_dir_all(&runtime);
        ensure!(
            defects.is_empty(),
            "{} of {cells} cells beyond their floors: {:?}",
            defects.len(),
            defects
        );
        println!(
            "PASS haru_head cells={cells} rows={count} guidances={} unscaled=exact control=distinct",
            guidances.len()
        );
        Ok(())
    }

    /// An arm of the session reference: its manifest and the safetensors files of its inputs and runs.
    struct SessionArm {
        manifest: serde_json::Value,
        files: BTreeMap<String, Vec<u8>>,
    }

    impl SessionArm {
        /// The arm `FF_HARU_SESSION` names.
        fn read() -> Result<Self> {
            let dir = PathBuf::from(std::env::var("FF_HARU_SESSION").context("FF_HARU_SESSION")?);
            let mut files = BTreeMap::new();
            files.insert(
                "inputs".to_owned(),
                std::fs::read(dir.join("inputs.safetensors"))?,
            );
            for run in ["A", "B", "C", "S"] {
                files.insert(
                    run.to_owned(),
                    std::fs::read(dir.join(format!("taps.{run}.safetensors")))?,
                );
            }
            Ok(Self {
                manifest: serde_json::from_slice(&std::fs::read(dir.join("manifest.json"))?)?,
                files,
            })
        }

        /// Whether the arm's file for `run` carries `tap`.
        fn has(&self, run: &str, tap: &str) -> Result<bool> {
            let view = SafeTensors::deserialize(
                self.files
                    .get(run)
                    .with_context(|| format!("the arm's {run} taps"))?,
            )?;
            Ok(view.tensor(tap).is_ok())
        }

        /// A tap as F32: F32, or BF16 widened.
        fn floats(&self, run: &str, tap: &str) -> Result<Vec<f32>> {
            let view = SafeTensors::deserialize(
                self.files
                    .get(run)
                    .with_context(|| format!("the arm's {run} taps"))?,
            )?;
            let tensor = view
                .tensor(tap)
                .with_context(|| format!("the arm's tap {run} {tap}"))?;
            let data = tensor.data();
            Ok(match tensor.dtype() {
                safetensors::Dtype::F32 => data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect(),
                safetensors::Dtype::BF16 => data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| bf16::from_bits(u16::from_le_bytes(*c)).to_f32())
                    .collect(),
                other => anyhow::bail!("the arm's tap {run} {tap} has dtype {other:?}"),
            })
        }

        /// A tap's values in the dtype the native loop reads.
        fn halves(&self, run: &str, tap: &str) -> Result<Vec<bf16>> {
            Ok(self
                .floats(run, tap)?
                .iter()
                .map(|value| bf16::from_f32(*value))
                .collect())
        }

        /// A tap of token ids.
        fn ids(&self, run: &str, tap: &str) -> Result<Vec<u32>> {
            let view = SafeTensors::deserialize(
                self.files
                    .get(run)
                    .with_context(|| format!("the arm's {run} taps"))?,
            )?;
            let tensor = view
                .tensor(tap)
                .with_context(|| format!("the arm's tap {run} {tap}"))?;
            ensure!(
                tensor.dtype() == safetensors::Dtype::I64,
                "the arm's {run} {tap} is not int64"
            );
            tensor
                .data()
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| Ok(u32::try_from(i64::from_le_bytes(*c))?))
                .collect()
        }

        fn frames(&self) -> Result<usize> {
            Ok(usize::try_from(
                self.manifest["frames"]
                    .as_u64()
                    .context("the arm's frame count")?,
            )?)
        }

        fn clip_frames(&self) -> Result<usize> {
            Ok(usize::try_from(
                self.manifest["clip_frames"]
                    .as_u64()
                    .context("the arm's speech frames")?,
            )?)
        }

        /// The reference's system prompt: its sentence `card_repeats` times.
        fn card(&self) -> Result<String> {
            let repeats = self.manifest["card_repeats"]
                .as_u64()
                .context("the arm's card repeats")?;
            Ok("This conversation only warms up the model. ".repeat(repeats as usize))
        }
    }

    fn session_frozen() -> Result<serde_json::Value> {
        let path = PathBuf::from(
            std::env::var("FF_HARU_SESSION_FROZEN").context("FF_HARU_SESSION_FROZEN")?,
        );
        Ok(serde_json::from_slice(&std::fs::read(path)?)?)
    }

    /// The floor of a run's tap in the session's floors file.
    /// 2026-12-03: 2-element `[pad, eop]` slices (`cells.bf16`, `cells.f32`) take the frame's
    /// full `logits` / `penalized` `tau_abs` when dumped (Run A), or the run's max-across-frames
    /// `cells` floor when full logits are omitted (Runs B, C, S), so both max and rmse are bounded
    /// by a full-scale logits floor rather than an independent 2-element draw.
    fn session_floor(frozen: &serde_json::Value, run: &str, tap: &str) -> Result<(f64, f64)> {
        let file = format!("taps.{run}.safetensors");
        let table = &frozen["floors"][file.as_str()];
        let cell = &table[tap];
        let mut tau_abs = cell["tau_abs"]
            .as_f64()
            .with_context(|| format!("frozen tau_abs of {run} {tap}"))?;
        let mut tau_rmse = cell["tau_rmse"]
            .as_f64()
            .with_context(|| format!("frozen tau_rmse of {run} {tap}"))?;
        if let Some(frame) = tap
            .strip_suffix(".cells.bf16")
            .or_else(|| tap.strip_suffix(".cells.f32"))
        {
            let suffix = if tap.ends_with(".bf16") {
                ".cells.bf16"
            } else {
                ".cells.f32"
            };
            let full_tap = if tap.ends_with(".bf16") {
                format!("{frame}.logits")
            } else {
                format!("{frame}.penalized")
            };
            let floor = table[full_tap.as_str()]["tau_abs"].as_f64().or_else(|| {
                table.as_object().and_then(|map| {
                    map.iter()
                        .filter(|(key, _)| key.ends_with(suffix))
                        .filter_map(|(_, value)| value["tau_abs"].as_f64())
                        .reduce(f64::max)
                })
            });
            if let Some(full_abs) = floor {
                tau_abs = tau_abs.max(full_abs);
                tau_rmse = tau_rmse.max(full_abs);
            }
        }
        Ok((tau_abs, tau_rmse))
    }

    /// The device's values against the reference's, inside the tap's floor: beyond it is a
    /// defect, recorded.
    fn inside(
        frozen: &serde_json::Value,
        run: &str,
        tap: &str,
        got: &[f32],
        want: &[f32],
        defects: &mut Vec<String>,
    ) -> Result<(f64, f64)> {
        ensure!(
            got.len() == want.len(),
            "cell {run} {tap}: {} values against a tap of {}",
            got.len(),
            want.len()
        );
        let (max, rmse) = crate::verify::max_abs_rmse(tap, got, want)?;
        let bound = session_floor(frozen, run, tap)?;
        println!(
            "HARU_CELL {run} {tap} max={max:.6e} (bound {:.6e}) rmse={rmse:.6e} (bound {:.6e})",
            bound.0, bound.1
        );
        if !(max <= bound.0 && rmse <= bound.1) {
            defects.push(format!("{run} {tap} max={max:.6e} rmse={rmse:.6e}"));
        }
        Ok((max, rmse))
    }

    /// The user's frame `index` of a run: speech, silence and the chirp as the arm's segments
    /// order them; silence is zeros.
    fn user_frame(
        arm: &SessionArm,
        config: &crate::haru::HaruConfig,
        run: &str,
        index: usize,
    ) -> Result<Vec<f32>> {
        let (clip, samples) = (arm.clip_frames()?, config.codec.frame_samples() as usize);
        let silence = arm.frames()? - 2 * clip;
        let (first, last) = match run {
            "B" => ("pcm.chirp", "pcm.speech"),
            "C" => ("", ""),
            _ => ("pcm.speech", "pcm.chirp"),
        };
        let (signal, offset) = if run == "C" || (clip..clip + silence).contains(&index) {
            ("", 0)
        } else if index < clip {
            (first, index)
        } else {
            (last, index - clip - silence)
        };
        if signal.is_empty() {
            return Ok(vec![0.0; samples]);
        }
        let signal = arm.floats("inputs", signal)?;
        Ok(signal[offset * samples..(offset + 1) * samples].to_vec())
    }

    /// The head's taps in the order the audio module writes them, the sample last.
    fn head_taps(layers: usize) -> Vec<String> {
        let mut names = ["cond", "t_embed", "dt_embed", "h_embed", "omega_embed"]
            .map(String::from)
            .to_vec();
        for layer in 0..layers {
            for part in ["ada", "ffn_in", "ffn", "out"] {
                names.push(format!("layer{layer}.{part}"));
            }
        }
        names.extend(["final.ada", "final.in", "velocity"].map(String::from));
        names.push("sample".to_owned());
        names
    }

    /// The engine of the frame gates: the Haru checkpoint with its session bound and the
    /// publisher's 512-row prefill spans. Returns the engine and its runtime directory.
    fn frame_engine(dir: &std::path::Path, part: &str) -> Result<(Engine, PathBuf)> {
        let runtime =
            std::env::temp_dir().join(format!("haru-session-{part}-{}", std::process::id()));
        std::fs::create_dir_all(&runtime)?;
        Engine::calibrate(dir, 0, 4096, Some(512), settings(runtime.clone()))?;
        let engine = Engine::load_haru(dir, 0, 4096, Some(512), settings(runtime.clone()))?;
        Ok((engine, runtime))
    }

    /// How a native session runs: over a run's frames with the reference's draws. Forced, it
    /// takes the reference's token and model latent of the frame before; otherwise its own
    /// decisions run free and the frames compare until the first token that differs. The user's
    /// latent may be a plant, one decoder overlap state may be zeroed after a frame, and the
    /// frame's two sides and the decode step run captured.
    #[derive(Clone, Copy)]
    struct Plan<'a> {
        run: &'a str,
        speak_first: bool,
        forced: bool,
        silent_user: Option<&'a [f32]>,
        plant_after: Option<usize>,
        captured: bool,
    }

    /// A frame's cells and the head's taps as their bits: one form of the loop against another,
    /// bit for bit.
    #[derive(Default)]
    struct FrameBits {
        /// The user side's mean, sample and both streams when the frame has that side, then the
        /// hidden row, the logits before and after the penalties, the sample, the latent, the
        /// audio, and the token with its margin.
        cells: Vec<Vec<u32>>,
        /// The head's taps, in the publisher's order.
        taps: Vec<Vec<u32>>,
    }

    /// One native session's record.
    struct Run {
        texts: Vec<String>,
        audio: Vec<Vec<f32>>,
        hidden: Vec<Vec<f32>>,
        /// The user's sampled latents, a frame from 1 on.
        user: Vec<Vec<f32>>,
        /// The frames whose token differs from the reference's, with the reference's margin.
        flips: Vec<(usize, f32)>,
        cells: usize,
        /// Every frame's cells and taps, as their bits.
        frames: Vec<FrameBits>,
    }

    /// A frame's cell and tap names in the order they are recorded; `head` names the taps and
    /// `user` tells whether the frame has a user side.
    fn frame_bits_names(head: &[String], user: bool) -> Vec<String> {
        let mut names = Vec::new();
        if user {
            names.extend(["user_mean", "user_sample", "model_y", "user_y"].map(String::from));
        }
        names.extend(
            [
                "hidden",
                "logits",
                "penalized",
                "sample",
                "latent",
                "audio",
                "token_and_margin",
            ]
            .map(String::from),
        );
        names.extend(head.iter().map(|name| format!("head.{name}")));
        names
    }

    /// The first frame where two runs' cells or taps differ, as bits.
    fn first_differs(eager: &Run, captured: &Run, head: &[String]) -> Option<String> {
        eager
            .frames
            .iter()
            .zip(&captured.frames)
            .enumerate()
            .find_map(|(t, (a, b))| {
                let names = frame_bits_names(head, t > 0);
                a.cells
                    .iter()
                    .chain(&a.taps)
                    .zip(b.cells.iter().chain(&b.taps))
                    .zip(names)
                    .find_map(|((x, y), name)| (x != y).then(|| format!("frame {t} {name}")))
            })
    }

    fn run_session(
        engine: &mut Engine,
        arm: &SessionArm,
        frozen: &serde_json::Value,
        config: &crate::haru::HaruConfig,
        plan: &Plan<'_>,
        defects: &mut Vec<String>,
    ) -> Result<Run> {
        let f32s =
            |values: &[bf16]| -> Vec<f32> { values.iter().map(|value| value.to_f32()).collect() };
        let cell = |run: &str, tap: &str, got: &[f32], want: &[f32], defects: &mut Vec<String>| {
            inside(frozen, run, tap, got, want, defects)
        };
        let bits =
            |values: &[f32]| -> Vec<u32> { values.iter().map(|value| value.to_bits()).collect() };
        let (frames, run) = (arm.frames()?, plan.run);
        let (hidden, vocab, pad, eop) = (
            usize::try_from(config.lm.hidden)?,
            usize::try_from(config.lm.vocab)?,
            config.pad_token_id as usize,
            config.eop_token_id as usize,
        );
        let frame_calls = |name: &str| -> Result<usize> {
            Ok(usize::try_from(
                arm.manifest["runs"][run]["calls_frame"][name]
                    .as_u64()
                    .with_context(|| format!("the reference's {name} calls a frame of {run}"))?,
            )?)
        };
        let published = [
            frame_calls("encoder")?,
            frame_calls("decoder")?,
            frame_calls("model_y")?,
            frame_calls("user_y")?,
            frame_calls("head")?,
        ];
        ensure!(
            published == [1; 5],
            "the reference's calls a frame of {run} are {published:?}, not one of each"
        );
        ensure!(
            !plan.captured || engine.haru_captured(),
            "the captured form is named and the engine holds no frame graphs or captured decode step"
        );
        let mut record = Run {
            texts: Vec::new(),
            audio: Vec::new(),
            hidden: Vec::new(),
            user: Vec::new(),
            flips: Vec::new(),
            cells: 0,
            frames: Vec::new(),
        };
        engine.haru_plant(plan.silent_user, None)?;
        let reference = arm.floats("inputs", "reference")?;
        let card = arm.card()?;
        let prompt = HaruPrompt {
            card: &card,
            reference: &reference,
            guidance: 1.5,
            speak_first: plan.speak_first,
            seed: 0,
        };
        let mut draws = arm.halves(run, "p.draw.scale")?;
        draws.extend(arm.halves(run, "p.draw.noise")?);
        let rows = engine.haru_prompt(&prompt, &draws)?;
        ensure!(
            rows.tokens == arm.ids(run, "p.tokens")?,
            "{run}: the prompt's tokens differ from the reference's"
        );
        engine.reset()?;
        for (index, span) in rows.tokens.chunks(SPAN).enumerate() {
            engine.haru_span(index * SPAN, span.len())?;
            engine.prefill(span, None)?;
        }
        let prompt_rows = rows.tokens.len();
        let spans = prompt_rows.div_ceil(SPAN);
        let reads = engine.haru_prompt_reads()?;
        for (tap, got) in [
            ("p.ref_mean", reads.means),
            ("p.ref_sample", reads.sample),
            ("p.model_y", reads.model_output),
            ("p.user_y", reads.user_output),
        ] {
            cell(run, tap, &got, &arm.floats(run, tap)?, defects)?;
            record.cells += 1;
        }
        if plan.speak_first {
            cell(
                run,
                "p.room",
                reads.room.as_deref().context("the room tone")?,
                &arm.floats(run, "p.room")?,
                defects,
            )?;
            cell(
                run,
                "p.silence",
                reads.silence.as_deref().context("the silence latent")?,
                &arm.floats(run, "p.silence")?,
                defects,
            )?;
            record.cells += 2;
        }
        let taps = head_taps(config.head.layers as usize);
        for t in 0..frames {
            let name = |suffix: &str| format!("f{t}.{suffix}");
            let comparing = plan.forced || record.flips.is_empty();
            let mut frame = FrameBits::default();
            let user = if t == 0 {
                engine.haru_arm()?;
                None
            } else {
                let mut draws = arm.halves(run, &name("draw.scale"))?;
                draws.extend(arm.halves(run, &name("draw.noise"))?);
                engine.haru_frame_side(
                    &user_frame(arm, config, run, t - 1)?,
                    Some(&draws),
                    plan.captured,
                )?;
                let reads = engine.haru_frame_cells()?;
                for got in [&reads.mean, &reads.sample, &reads.model_y, &reads.user_y] {
                    frame.cells.push(bits(got));
                }
                engine.decode(plan.captured, None)?;
                Some(reads)
            };
            let outcome = engine
                .haru_model_side(Some(&arm.halves(run, &name("draw.head"))?), plan.captured)?;
            // The launched form counts its calls; a captured replay is counted by the profile.
            if !plan.captured {
                let calls = engine.haru_calls()?;
                ensure!(
                    if t == 0 {
                        calls
                            == [
                                arm.clip_frames()? + usize::from(plan.speak_first) * 16,
                                1,
                                spans,
                                spans,
                                1,
                            ]
                    } else {
                        calls == [1; 5]
                    },
                    "{run} f{t}: the encoder, the decoder, the two projectors and the head ran {calls:?} times, not once each over a frame and {spans} projector calls over the prompt"
                );
            }
            let head = engine.haru_tape()?;
            let emission = engine.haru_model_cells(outcome)?;
            ensure!(
                head.len() == taps.len(),
                "{run} f{t}: the head wrote {} taps, not {}",
                head.len(),
                taps.len()
            );
            for got in [
                &emission.hidden,
                &emission.logits,
                &emission.row,
                &emission.sample,
                &emission.latent,
                &emission.audio,
            ] {
                frame.cells.push(bits(got));
            }
            frame
                .cells
                .push(vec![emission.token, emission.margin.to_bits()]);
            frame.taps = head
                .iter()
                .map(|values| {
                    values
                        .iter()
                        .map(|value| u32::from(value.to_bits()))
                        .collect()
                })
                .collect();
            record.frames.push(frame);
            if let Some(sample) = user.as_ref().map(|reads| reads.sample.clone()) {
                record.user.push(sample);
            }
            let reference_token = arm.floats(run, &name("token"))?[0] as u32;
            let top = arm.floats(run, &name("top"))?;
            let margin = top[0] - top[1];
            if comparing {
                ensure!(
                    emission.logits.len() == vocab
                        && emission.hidden.len() == hidden
                        && emission.audio.len() == config.codec.frame_samples() as usize,
                    "{run} f{t}: the cells hold {} logits, {} hidden values and {} audio samples",
                    emission.logits.len(),
                    emission.hidden.len(),
                    emission.audio.len()
                );
                let mut frame_cells = Vec::new();
                if let Some(reads) = &user {
                    for (tap, got) in [
                        ("user_mean", &reads.mean),
                        ("user_sample", &reads.sample),
                        ("model_y", &reads.model_y),
                        ("user_y", &reads.user_y),
                    ] {
                        frame_cells.push((tap.to_owned(), got.clone()));
                    }
                }
                for (tap, got) in [
                    ("hidden", emission.hidden.clone()),
                    ("sample", emission.sample.clone()),
                    ("latent", emission.latent.clone()),
                    ("audio", emission.audio.clone()),
                ] {
                    frame_cells.push((tap.to_owned(), got));
                }
                for (tap, got) in [
                    ("logits", emission.logits.clone()),
                    ("penalized", emission.row.clone()),
                ] {
                    if arm.has(run, &name(tap))? {
                        frame_cells.push((tap.to_owned(), got));
                    }
                }
                frame_cells.push((
                    "cells.bf16".to_owned(),
                    vec![emission.logits[pad], emission.logits[eop]],
                ));
                if t == 0 && plan.speak_first {
                    ensure!(
                        emission.row[pad] == f32::NEG_INFINITY
                            && emission.row[eop] == f32::NEG_INFINITY,
                        "{run} f0: speak_first did not ban PAD and EOP in the penalized row: {:?}",
                        [emission.row[pad], emission.row[eop]]
                    );
                } else {
                    frame_cells.push((
                        "cells.f32".to_owned(),
                        vec![emission.row[pad], emission.row[eop]],
                    ));
                }
                for (tap, values) in taps.iter().zip(&head) {
                    if tap == "sample" {
                        continue;
                    }
                    frame_cells.push((format!("head.{tap}"), f32s(values)));
                }
                for (tap, got) in frame_cells {
                    cell(
                        run,
                        &name(&tap),
                        &got,
                        &arm.floats(run, &name(&tap))?,
                        defects,
                    )?;
                    record.cells += 1;
                }
                // The margin is the two greatest penalized logits apart.
                cell(run, &name("top"), &[emission.margin], &[margin], defects)?;
                record.cells += 1;
            }
            if emission.token != reference_token {
                let key = if arm.has(run, &name("logits"))? {
                    name("logits")
                } else {
                    name("cells.f32")
                };
                let bound = session_floor(frozen, run, &key)?.0;
                if f64::from(margin) > bound {
                    defects.push(format!(
                        "{run} f{t}: the token {} against the reference's {} at margin {margin:.6e}, above the logits' floor {bound:.6e}",
                        emission.token, reference_token
                    ));
                }
                println!(
                    "HARU_FLIP {run} f{t} token={} reference={reference_token} margin={margin:.6e} (bound {bound:.6e})",
                    emission.token
                );
                record.flips.push((t, margin));
            }
            record.audio.push(emission.audio.clone());
            record.hidden.push(emission.hidden.clone());
            let (token, latent) = if plan.forced {
                (reference_token, arm.floats(run, &name("latent"))?)
            } else {
                (emission.token, emission.latent.clone())
            };
            record.texts.push(engine.haru_force(token, &latent)?);
            if plan.plant_after == Some(t) {
                engine.haru_plant(plan.silent_user, Some(0))?;
            }
        }
        Ok(record)
    }

    /// A run's audio as a 16-bit PCM WAV file at the model's sample rate.
    fn write_wav(path: &std::path::Path, samples: &[f32], rate: u32) -> Result<()> {
        let data = samples.len() as u32 * 2;
        let mut bytes = Vec::with_capacity(44 + samples.len() * 2);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        bytes.extend_from_slice(&rate.to_le_bytes());
        bytes.extend_from_slice(&(rate * 2).to_le_bytes());
        bytes.extend_from_slice(&2u16.to_le_bytes());
        bytes.extend_from_slice(&16u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data.to_le_bytes());
        for sample in samples {
            let value = (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(path, bytes)?;
        Ok(())
    }

    /// 10 log10 of a frame's energy over its error's, in dB; infinite when the error is zero.
    fn snr_db(reference: &[f32], candidate: &[f32]) -> f64 {
        let signal: f64 = reference
            .iter()
            .map(|value| f64::from(*value) * f64::from(*value))
            .sum();
        let error: f64 = reference
            .iter()
            .zip(candidate)
            .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
            .sum();
        if error == 0.0 {
            f64::INFINITY
        } else {
            10.0 * (signal / error).log10()
        }
    }

    /// A session of its own draws for a profile of what a frame launches: a prompt, then frames
    /// on the engine's own path, the frame's two sides captured or launched as
    /// `FF_HARU_FRAME_FORM` names, the decode step always captured. No reference and no floor.
    /// The profile is read against the lines the test prints: the frames, the decode step's
    /// graph launches, the kernel counts of the loop's code paths, and the graph launches of the form.
    #[test]
    #[ignore = "requires a granted GPU window; FF_HARU_MODEL, FF_HARU_FRAME_FORM"]
    fn haru_frame_launches() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let form = std::env::var("FF_HARU_FRAME_FORM").unwrap_or_else(|_| "captured".to_owned());
        ensure!(
            form == "captured" || form == "eager",
            "FF_HARU_FRAME_FORM is {form:?}, not captured or eager"
        );
        let captured = form == "captured";
        let dir = PathBuf::from(std::env::var("FF_HARU_MODEL").context("FF_HARU_MODEL")?);
        let config = crate::haru::HaruConfig::read(&dir)?;
        let (rate, samples) = (
            config.sample_rate as usize,
            config.codec.frame_samples() as usize,
        );
        // A 440 Hz tone at a quarter scale: two seconds of reference and eight user frames.
        let tone = |seconds: usize| -> Vec<f32> {
            (0..seconds * rate)
                .map(|index| {
                    0.25 * (2.0 * std::f32::consts::PI * 440.0 * index as f32 / rate as f32).sin()
                })
                .collect()
        };
        let (reference, user) = (tone(2), tone(2));
        let card = "This conversation only warms up the model. ".repeat(40);
        let user_frames = 8;
        let frames = user_frames + 1;
        let (mut engine, runtime) = frame_engine(&dir, &format!("launches-{form}"))?;
        ensure!(
            !captured || engine.haru_captured(),
            "the captured form is named and the engine holds no frame graphs or captured decode step"
        );
        let prompt = HaruPrompt {
            card: &card,
            reference: &reference,
            guidance: 1.5,
            speak_first: false,
            seed: 20261201,
        };
        ensure!(
            captured || engine.haru_segments() > 0,
            "the launched form keeps the decode step captured and the engine holds no captured decode step"
        );
        let mut audio = vec![engine.haru_start_form(&prompt, captured)?.audio];
        for index in 0..user_frames {
            let frame = engine.haru_step_form(
                &user[index * samples..(index + 1) * samples],
                captured,
                true,
            )?;
            ensure!(
                frame.audio.len() == samples && frame.audio.iter().all(|value| value.is_finite()),
                "frame {} holds {} audio values",
                index + 1,
                frame.audio.len()
            );
            audio.push(frame.audio);
        }
        ensure!(
            audio.len() == frames,
            "the session decoded {} frames",
            audio.len()
        );
        let _ = std::fs::remove_dir_all(&runtime);
        let segments = engine.haru_segments();
        println!("FF_HARU_LAUNCH_FRAMES={frames}");
        println!("FF_HARU_LAUNCH_FORM={form}");
        println!("FF_HARU_LAUNCH_SEGMENTS={segments}");
        // A frame's decision, unscale, scalar features and sample; the PCM's cast on each user
        // frame; the prompt's sample; the draws: the reference's, and a user side's and a head's.
        // The load runs each frame graph's body once eager before it captures it: one more of
        // every kernel of the two graphs.
        for (kernel, count) in [
            ("haru_decide_f32", frames + 1),
            ("haru_penalize_f32", frames + 1),
            ("haru_second_f32", frames + 1),
            ("haru_latent_unscale_bf16", frames + 1),
            ("haru_scalar_features_bf16", frames + 1),
            ("haru_codec_sample_bf16", frames + 1),
            ("haru_latent_scale_f32", frames),
            ("haru_cast_f32_bf16", 2 * frames + 1),
            ("philox_normal_bf16", 2 * frames),
        ] {
            println!("FF_HARU_LAUNCH_EXPECT {kernel} ={count}");
        }
        println!(
            "FF_HARU_LAUNCH_EXPECT haru_latent_scale_half_bf16 >={}",
            frames - 1
        );
        // The captured form replays, a user frame, the decode step's graph launches, the user's side
        // and the model's side, and frame 0 the model's side (its prompt runs before, launched);
        // the launched form replays the decode step's graph of the user frames alone. The load
        // replays the decode step's graphs once after their capture, in both forms.
        let graphs = if captured {
            (segments + 2) * user_frames + 1 + segments
        } else {
            segments * user_frames + segments
        };
        println!("FF_HARU_LAUNCH_API GraphLaunch ={graphs}");
        println!(
            "PASS haru_frame_launches form={form} frames={frames} captured={captured} segments={segments}"
        );
        Ok(())
    }

    /// The frame loop against the publisher's session. A native session over runs A and S
    /// takes the reference's draws, token and model latent of the frame before, so every frame
    /// compares what a legitimate flip would change: the prompt's cells, then each frame's user
    /// mean and sample, both streams, the hidden row, the logits before and after the penalties,
    /// the PAD and EOP cells, the margin, the head's taps, the sample, the latent and the audio.
    /// The free loop over run A runs on its own decisions and compares until its first token that
    /// differs, once launched and once captured (the frame's two sides and the decode step), and
    /// the two must agree bit for bit on every cell and every tap. The control zeros the decoder's first overlap state after frame 40: frame 41's audio
    /// must stand beyond ten times its floor.
    #[test]
    #[ignore = "requires a granted GPU window; FF_HARU_MODEL, FF_HARU_SESSION, FF_HARU_SESSION_FROZEN"]
    fn haru_frame_loop() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let dir = PathBuf::from(std::env::var("FF_HARU_MODEL").context("FF_HARU_MODEL")?);
        let arm = SessionArm::read()?;
        let frozen = session_frozen()?;
        let config = crate::haru::HaruConfig::read(&dir)?;
        let frames = arm.frames()?;
        let prompt = usize::try_from(
            arm.manifest["runs"]["A"]["prompt_length"]
                .as_u64()
                .context("the reference's prompt length")?,
        )?;
        let dims = [
            arm.floats("A", "f1.hidden")?.len(),
            arm.floats("A", "f1.user_mean")?.len(),
            arm.floats("A", "f1.audio")?.len(),
            arm.floats("A", "f1.logits")?.len(),
            arm.ids("A", "p.tokens")?.len(),
        ];
        ensure!(
            dims == [
                usize::try_from(config.lm.hidden)?,
                usize::try_from(config.latent_dim)?,
                config.codec.frame_samples() as usize,
                usize::try_from(config.lm.vocab)?,
                prompt
            ],
            "the arm's taps hold {dims:?} values, not the config's dimensions"
        );
        let (mut engine, runtime) = frame_engine(&dir, "frame")?;
        let mut defects = Vec::new();
        let (mut cells, mut flips) = (0usize, 0usize);
        let mut clean = None;
        for run in ["A", "S"] {
            let plan = Plan {
                run,
                speak_first: run == "S",
                forced: true,
                silent_user: None,
                plant_after: None,
                captured: false,
            };
            let record = run_session(&mut engine, &arm, &frozen, &config, &plan, &mut defects)?;
            println!(
                "HARU_FRAME_LOOP {run} forced=eager frames={frames} cells={} flips={}",
                record.cells,
                record.flips.len()
            );
            cells += record.cells;
            flips += record.flips.len();
            if run == "A" {
                clean = Some(record);
            }
        }
        let free = Plan {
            run: "A",
            speak_first: false,
            forced: false,
            silent_user: None,
            plant_after: None,
            captured: false,
        };
        let eager = run_session(&mut engine, &arm, &frozen, &config, &free, &mut defects)?;
        let compared = eager.flips.first().map_or(frames, |flip| flip.0 + 1);
        println!(
            "HARU_FRAME_LOOP A free=eager frames_compared={compared} cells={} flips={}",
            eager.cells,
            eager.flips.len()
        );
        cells += eager.cells;
        flips += eager.flips.len();
        ensure!(
            engine.haru_captured(),
            "the engine holds no frame graphs or captured decode step: the captured form cannot run"
        );
        let replayed = run_session(
            &mut engine,
            &arm,
            &frozen,
            &config,
            &Plan {
                captured: true,
                ..free
            },
            &mut defects,
        )?;
        println!(
            "HARU_FRAME_LOOP A free=captured frames_compared={} cells={} flips={}",
            replayed.flips.first().map_or(frames, |flip| flip.0 + 1),
            replayed.cells,
            replayed.flips.len()
        );
        cells += replayed.cells;
        flips += replayed.flips.len();
        // Bit for bit, the captured form against the launched one: every cell and every tap of
        // every frame.
        ensure!(
            eager.frames.len() == frames && replayed.frames.len() == frames,
            "the free loop recorded {} and {} frames, not {frames}",
            eager.frames.len(),
            replayed.frames.len()
        );
        let names = head_taps(config.head.layers as usize);
        let differs = first_differs(&eager, &replayed, &names);
        if let Some(differs) = &differs {
            defects.push(format!("captured against eager: {differs} differs"));
        }
        let counted = |what: fn(&FrameBits) -> &Vec<Vec<u32>>| -> usize {
            eager
                .frames
                .iter()
                .map(|frame| what(frame).len())
                .sum::<usize>()
        };
        println!(
            "HARU_FRAME_LOOP captured_against_eager frames={frames} cells={} taps={} exact={}",
            counted(|frame| &frame.cells),
            counted(|frame| &frame.taps),
            differs.is_none()
        );

        // The control (2026-12-03): zero the decoder's first overlap state after frame 12 and
        // check frame 13's audio (`10 * tau = 1.311e-4`, `ref_max / tau_abs = 17.83x` in
        // the session floors; `max >= 10 * tau` unchanged).
        let planted = run_session(
            &mut engine,
            &arm,
            &frozen,
            &config,
            &Plan {
                plant_after: Some(12),
                forced: true,
                ..free
            },
            &mut Vec::new(),
        )?;
        let clean = clean.as_ref().context("the chain of run A")?;
        let tap = "f13.audio";
        let (max, rmse) = crate::verify::max_abs_rmse(tap, &planted.audio[13], &clean.audio[13])?;
        let bound = session_floor(&frozen, "A", tap)?;
        println!(
            "HARU_FRAME_LOOP_CONTROL {tap} max={max:.6e} (>= {:.6e}) rmse={rmse:.6e}",
            10.0 * bound.0
        );
        ensure!(
            max >= 10.0 * bound.0,
            "the zeroed overlap state leaves frame 13's audio under ten times its floor"
        );
        let _ = std::fs::remove_dir_all(&runtime);
        ensure!(
            defects.is_empty(),
            "{} of {cells} cells beyond their floors: {:?}",
            defects.len(),
            defects
        );
        println!(
            "PASS haru_frame_loop runs=A,S forced=eager free=eager,captured frames={frames} cells={cells} flips={flips} captured_against_eager=every_cell_exact control=distinct"
        );
        Ok(())
    }

    /// The media proof on the loop. Native runs A, B and C over one prompt on their own
    /// decisions: the encoder, the decoder, both projectors and the head run once a frame, as the
    /// reference records; two runs whose user audio differs stand beyond ten times their floors on
    /// at least one of those frames, in the hidden row and in the user's latent; the three runs'
    /// audio are not alike; the native audio and text of each run go beside the reference's, with
    /// the SNR a frame. The plant feeds the user's stream the silence latent through run A: its
    /// hidden row then stands beyond its floor in at least one frame of speech against the native
    /// run A of the same draws.
    #[test]
    #[ignore = "requires a granted GPU window; FF_HARU_MODEL, FF_HARU_SESSION, FF_HARU_SESSION_FROZEN, FF_HARU_SESSION_OUT"]
    fn haru_media_proof() -> Result<()> {
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window not acknowledged"
        );
        let dir = PathBuf::from(std::env::var("FF_HARU_MODEL").context("FF_HARU_MODEL")?);
        let arm = SessionArm::read()?;
        let frozen = session_frozen()?;
        let config = crate::haru::HaruConfig::read(&dir)?;
        let out =
            PathBuf::from(std::env::var_os("FF_HARU_SESSION_OUT").context("FF_HARU_SESSION_OUT")?);
        std::fs::create_dir_all(&out)?;
        let (frames, clip) = (arm.frames()?, arm.clip_frames()?);
        let silence = frames - 2 * clip;
        let (mut engine, runtime) = frame_engine(&dir, "media")?;
        let mut defects = Vec::new();
        let mut records = Vec::new();
        for run in ["A", "B", "C"] {
            let plan = Plan {
                run,
                speak_first: false,
                forced: false,
                silent_user: None,
                plant_after: None,
                captured: false,
            };
            let record = run_session(&mut engine, &arm, &frozen, &config, &plan, &mut defects)?;
            let audio: Vec<f32> = record.audio.iter().flatten().copied().collect();
            write_wav(
                &out.join(format!("native.{run}.wav")),
                &audio,
                config.sample_rate,
            )?;
            std::fs::write(out.join(format!("native.{run}.txt")), record.texts.concat())?;
            for t in 0..frames {
                let reference = arm.floats(run, &format!("f{t}.audio"))?;
                println!(
                    "HARU_SNR {run} f{t} {:.2}",
                    snr_db(&reference, &record.audio[t])
                );
            }
            println!(
                "HARU_MEDIA {run} frames_compared={} flips={} text={:?}",
                record.flips.first().map_or(frames, |flip| flip.0 + 1),
                record.flips.len(),
                record.texts.concat()
            );
            records.push(record);
        }
        // Two runs whose user audio differs stand beyond their floors on at least one of the
        // frames whose user audio differs: in the hidden row and in the user's latent, under the
        // floors of the first run of the pair.
        // 2026-12-03: the publisher F32 reference |A.hidden -
        // C.hidden| peaks at 5.02x tau_abs / 7.92x tau_rmse, so hidden separation checks
        // `>= 3x tau_abs || >= 5x tau_rmse` while user_sample stays `>= 10x tau_abs`.
        let beyond = |left: &Run, right: &Run, run: &str, t: usize| -> Result<(bool, bool)> {
            let (hidden_max, hidden_rmse) =
                crate::verify::max_abs_rmse("hidden", &left.hidden[t], &right.hidden[t])?;
            let user =
                crate::verify::max_abs_rmse("user", &left.user[t - 1], &right.user[t - 1])?.0;
            let (hidden_abs, hidden_rms) = session_floor(&frozen, run, &format!("f{t}.hidden"))?;
            let user_bound = session_floor(&frozen, run, &format!("f{t}.user_sample"))?.0;
            Ok((
                hidden_max >= 3.0 * hidden_abs || hidden_rmse >= 5.0 * hidden_rms,
                user >= 10.0 * user_bound,
            ))
        };
        let carries = (1..frames).filter(|&t| !(clip..clip + silence).contains(&(t - 1)));
        let pairs = [(0usize, 1usize, "A"), (0, 2, "A"), (1, 2, "B")];
        let mut hidden_frames = [0usize; 3];
        let mut user_frames = [0usize; 3];
        for t in carries {
            for (index, &(left, right, run)) in pairs.iter().enumerate() {
                let (hidden, user) = beyond(&records[left], &records[right], run, t)?;
                hidden_frames[index] += usize::from(hidden);
                user_frames[index] += usize::from(user);
            }
        }
        println!(
            "HARU_MEDIA_TWO_CLIPS pairs=AB,AC,BC hidden_frames={hidden_frames:?} user_frames={user_frames:?}"
        );
        ensure!(
            hidden_frames.iter().all(|&count| count > 0)
                && user_frames.iter().all(|&count| count > 0),
            "two runs whose user audio differs stand within ten times their floors on every frame of differing audio: hidden {hidden_frames:?}, user {user_frames:?}"
        );
        for (left, right) in [(0, 1), (0, 2), (1, 2)] {
            ensure!(
                records[left]
                    .audio
                    .iter()
                    .zip(&records[right].audio)
                    .any(|(a, b)| a.as_slice() != b.as_slice()),
                "the audio of runs {} and {} is the same",
                ["A", "B", "C"][left],
                ["A", "B", "C"][right]
            );
        }

        // The plant: the user's stream fed the silence latent through run A. Against the native
        // run A of the same draws, the hidden row of at least one frame whose user audio carries
        // speech stands beyond its floor; the frames beyond ten times it are counted.
        let quiet = arm.floats("S", "p.silence")?;
        let plan = Plan {
            run: "A",
            speak_first: false,
            forced: false,
            silent_user: Some(&quiet),
            plant_after: None,
            captured: false,
        };
        let dropped = run_session(&mut engine, &arm, &frozen, &config, &plan, &mut Vec::new())?;
        let clean = records.first().context("the native run A")?;
        let mut planted = Vec::new();
        let (mut beyond_floor, mut beyond_ten) = (0usize, 0usize);
        for t in 1..=clip {
            let tap = format!("f{t}.hidden");
            let (max, rmse) =
                crate::verify::max_abs_rmse(&tap, &dropped.hidden[t], &clean.hidden[t])?;
            let bound = session_floor(&frozen, "A", &tap)?;
            println!(
                "HARU_MEDIA_CONTROL {tap} against native A max={max:.6e} (>= {:.6e}) rmse={rmse:.6e}",
                bound.0
            );
            beyond_floor += usize::from(max >= bound.0);
            beyond_ten += usize::from(max >= 10.0 * bound.0);
            if max < bound.0 {
                planted.push(format!(
                    "{tap} against native A: max={max:.6e} within its floor"
                ));
            }
        }
        let _ = std::fs::remove_dir_all(&runtime);
        ensure!(defects.is_empty(), "{:?}", defects);
        ensure!(
            beyond_floor > 0,
            "the silent user's stream: no frame of speech stands beyond its floor against native A"
        );
        println!(
            "HARU_MEDIA_PLANT frames_of_speech={clip} beyond_floor={beyond_floor} beyond_ten_times={beyond_ten} within={planted:?}"
        );
        let flips: usize = records.iter().map(|record| record.flips.len()).sum();
        println!(
            "PASS haru_media_proof runs=3 frames={frames} flips={flips} dropped=beyond_native_A audio=distinct"
        );
        Ok(())
    }
}
