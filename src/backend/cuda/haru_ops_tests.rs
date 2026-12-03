//! Haru codec gates. The GPU tests are `#[ignore]`d and run under a granted window
//! (`FF_Q38_GPU_WINDOW=granted`): the kernel test needs nothing else; the codec gate reads
//! `FF_HARU_MODEL`, `FF_HARU_M1_ARM` and `FF_HARU_M1_FROZEN`.

#[cfg(feature = "cuda")]
mod gates {
    use super::super::Device;
    use super::super::blas::Blas;
    use super::super::closure::Closure;
    use super::super::cubin;
    use super::super::engine::Engine;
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
        let path = PathBuf::from(std::env::var("FF_HARU_M1_ARM").context("FF_HARU_M1_ARM")?)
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

    /// G3, the projectors and the three-stream sum: the three forms of the reference's sum
    /// against the engine's embedded rows, the projector outputs before their masks, each stream
    /// exactly under its mask, then the backbone's prefill and steps over the sum with both audio
    /// streams. The control masks the scaled latents instead of the projector's output: the
    /// stream's exact check must then fail.
    #[test]
    #[ignore = "requires a granted GPU window; FF_HARU_MODEL, FF_HARU_M1_ARM, FF_HARU_M1_FROZEN"]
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
        let runtime = std::env::temp_dir().join(format!("haru-m1-embed-{}", std::process::id()));
        std::fs::create_dir_all(runtime.join("audio"))?;
        let audio_of = |count: usize| -> Result<HaruAudio> {
            let closure = Rc::new(Closure::new(
                false,
                format!("haru embed gate of {count} rows"),
            ));
            let blas = Blas::new(&device, &ops, &runtime.join("audio"), closure)?;
            HaruAudio::load(&dir, &config, &device, blas, count)
        };
        Engine::calibrate(&dir, 0, 4096, None, settings(runtime.clone()))?;
        let mut engine = Engine::load(&dir, 0, 4096, None, settings(runtime.clone()))?;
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
        engine.set_added_embeddings(&reference_stream)?;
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
        engine.set_added_embeddings(&model_stream)?;
        engine.set_added_embeddings(&user_stream)?;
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
            engine.set_added_embeddings(&model_stream)?;
            engine.set_added_embeddings(&user_stream)?;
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

    /// G5, the head: every stage of the velocity at the three guidances of the reference over
    /// the arm's hidden rows. The control changes the shift and the scale of the first layer's
    /// ada: that ada must stand beyond ten times its floor.
    #[test]
    #[ignore = "requires a granted GPU window; FF_HARU_MODEL, FF_HARU_M1_ARM, FF_HARU_M1_FROZEN"]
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
        let runtime = std::env::temp_dir().join(format!("haru-m1-head-{}", std::process::id()));
        std::fs::create_dir_all(&runtime)?;
        let closure = Rc::new(Closure::new(
            false,
            format!("haru head gate of {count} rows"),
        ));
        let blas = Blas::new(&device, &ops, &runtime, closure)?;
        let mut audio = HaruAudio::load(&dir, &config, &device, blas, count)?;
        // The taps of one sample, in the order the head writes them.
        let names = |label: &str| -> Vec<String> {
            let mut names = ["cond", "t_embed", "dt_embed", "h_embed", "omega_embed"]
                .map(|stage| format!("{label}.{stage}"))
                .to_vec();
            for layer in 0..config.head.layers {
                names.extend(
                    ["ada", "ffn_in", "ffn", "out"]
                        .map(|stage| format!("{label}.layer{layer}.{stage}")),
                );
            }
            names.extend(
                ["final.ada", "final.in", "velocity"].map(|stage| format!("{label}.{stage}")),
            );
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
            cell(
                &arm,
                &frozen,
                &format!("{label}.sample"),
                &f32s(&sample),
                &mut defects,
            )?;
            cells += 1;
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
}
