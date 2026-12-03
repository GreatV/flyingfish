//! Haru codec gates. The GPU tests are `#[ignore]`d and run under a granted window
//! (`FF_Q38_GPU_WINDOW=granted`): the kernel test needs nothing else; the codec gate reads
//! `FF_HARU_MODEL`, `FF_HARU_M1_ARM` and `FF_HARU_M1_FROZEN`.

#[cfg(feature = "cuda")]
mod gates {
    use super::super::Device;
    use super::super::blas::Blas;
    use super::super::closure::Closure;
    use super::super::cubin;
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
        let dir = PathBuf::from(std::env::var("FF_HARU_M1_ARM").context("FF_HARU_M1_ARM")?);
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
        let path = PathBuf::from(std::env::var("FF_HARU_M1_FROZEN").context("FF_HARU_M1_FROZEN")?);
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
            "HARU_CODEC {tap} max={max:.6e} (bound {:.6e}) rmse={rmse:.6e} (bound {:.6e})",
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
        let state_in = s.clone_htod(&state)?;
        let out = s.clone_htod(&vec![bf16::NAN; rows * stride * out_dim])?;
        let state_out = s.clone_htod(&vec![bf16::NAN; stride * out_dim])?;
        unsafe {
            s.launch_builder(&transpose)
                .arg(&dx)
                .arg(&dw)
                .arg(&db)
                .arg(&state_in)
                .arg(&out)
                .arg(&state_out)
                .arg(&(rows as i64))
                .arg(&(in_dim as i32))
                .arg(&(out_dim as i32))
                .arg(&(stride as i32))
                .launch(flat((rows * stride + stride) * out_dim))?;
        }
        let mut want_out = Vec::new();
        let mut want_state = Vec::new();
        for t in 0..rows * stride + stride {
            for o in 0..out_dim {
                let mut acc = 0.0f32;
                let mut k = t % stride;
                while k < kernel {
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
        let got = s.clone_dtoh(&state_out)?;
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

    /// G4, the codec against the publisher's arms: every signal whole and frame by frame (the
    /// means and the audio), the states of the short clip after each frame and of the long clips
    /// after the last, the audio decoded from the sampled latents, and the modules' outputs of
    /// the short clip. The control rolls one block's depthwise kernel and that block's own
    /// output must stand beyond ten times its floor.
    #[test]
    #[ignore = "requires a granted GPU window; FF_HARU_MODEL, FF_HARU_M1_ARM, FF_HARU_M1_FROZEN"]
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
        let runtime = std::env::temp_dir().join(format!("haru-m1-codec-{}", std::process::id()));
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
}
