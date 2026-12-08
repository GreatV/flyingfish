//! Music3 synthesis engine gates. GPU gates are `#[ignore]`d and run under
//! a coordinator-granted window with `FF_MUSIC3_MODEL` naming the official
//! weights directory and `FF_MUSIC3_FROZEN*` the frozen bound files.

#[test]
#[ignore = "requires a CUDA or HIP device"]
fn transpose_word_tile_gpu() -> anyhow::Result<()> {
    use crate::backend::gpu::{DevicePtr, PushKernelArg};
    use anyhow::ensure;
    const CHANNELS: usize = 64;
    const PAD: usize = 16;
    const GUARD: u16 = 0xa55a;
    let ctx = crate::backend::cuda::cubin::test_context(0)?;
    let s = ctx.new_stream()?;
    let module = super::cubin::module(&ctx, "q38_common")?;
    let flat = module.load_function("transpose_bf16")?;
    let tiled = module.load_function("transpose_bf16_tile16")?;
    let mut controls = 0;
    for length in [1usize, 15, 16, 17, 86] {
        let count = CHANNELS * length;
        let mut input = vec![GUARD; PAD + 2 * count + PAD];
        let mut expected = input.clone();
        for half in 0..2 {
            let start = PAD + half * count;
            for c in 0..CHANNELS {
                for t in 0..length {
                    let index = c * length + t;
                    let raw = match index {
                        0 => 0,
                        1 => 0x8000,
                        2 => 0x7fc1,
                        3 => 0xffd5,
                        _ => ((half * count + index) as u16)
                            .wrapping_mul(251)
                            .wrapping_add(4093),
                    };
                    input[start + index] = raw;
                    expected[start + t * CHANNELS + c] = raw;
                }
            }
        }
        let source = s.clone_htod(&input)?;
        let mut dest = s.clone_htod(&vec![GUARD; input.len()])?;
        let base_in = source.device_ptr(&s).0;
        let base_out = dest.device_ptr(&s).0;
        let launch = |kernel, reversed| -> anyhow::Result<()> {
            let (c, t) = if reversed {
                (length, CHANNELS)
            } else {
                (CHANNELS, length)
            };
            for half in 0..2 {
                let bytes = ((PAD + half * count) * 2) as u64;
                unsafe {
                    s.launch_builder(kernel)
                        .arg(&(base_in + bytes))
                        .arg(&(base_out + bytes))
                        .arg(&(c as i64))
                        .arg(&(t as i64))
                        .launch(super::ops::flat(count))?;
                }
            }
            Ok(())
        };
        for kernel in [&flat, &tiled] {
            for graph in [false, true] {
                s.memcpy_htod(&vec![GUARD; input.len()], &mut dest)?;
                if graph {
                    super::moe::testing::capture(&s, || launch(kernel, false))?.launch()?;
                } else {
                    launch(kernel, false)?;
                }
                ensure!(
                    s.clone_dtoh(&dest)? == expected,
                    "raw transpose mismatch length={length} graph={graph}"
                );
            }
        }
        if length > 1 {
            launch(&flat, true)?;
            ensure!(
                s.clone_dtoh(&dest)? != expected,
                "swapped-axis control escaped length={length}"
            );
            controls += 1;
        }
        ensure!(s.clone_dtoh(&source)? == input, "input guard changed");
    }
    ensure!(controls == 4, "transpose control coverage");
    println!(
        "PASS TRANSPOSE_WORD_TILE lengths=5 stereo=true cases=20 bit_diffs=0 swapped_axes=4 guards=true"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn transpose_symbol_qualifies_sm121_and_declines_sm89_or_other_streams() {
    use super::engine_music3_syn::Music3Syn;
    use crate::backend::setup::DeviceArchitecture::{Cuda, Hip};
    for sm in [75u32, 80, 86, 90, 120, 121] {
        assert_eq!(
            Music3Syn::transpose_symbol(&Cuda(sm), 64),
            "transpose_bf16_tile16",
            "sm_{sm} streams=64"
        );
        assert_eq!(
            Music3Syn::transpose_symbol(&Cuda(sm), 32),
            "transpose_bf16",
            "sm_{sm} streams=32"
        );
    }
    assert_eq!(Music3Syn::transpose_symbol(&Cuda(89), 64), "transpose_bf16");
    assert_eq!(
        Music3Syn::transpose_symbol(&Hip("gfx1100".into()), 64),
        "transpose_bf16"
    );
}

#[cfg(feature = "cuda")]
#[test]
fn transpose_tile16_sm121_cubin_is_spill_free() -> anyhow::Result<()> {
    use crate::test_support::sass::{cuobjdump_bin, function_resources, function_sass, sass_ops};
    use anyhow::{Context, ensure};
    let Some(bytes) = super::cubin::bytes("q38_common", 121) else {
        return Ok(());
    };
    let path = std::env::temp_dir().join(format!(
        "q38-common-transpose-sm121-{}.cubin",
        std::process::id()
    ));
    std::fs::write(&path, bytes).context("write q38_common sm_121 cubin")?;
    let sass_out = std::process::Command::new(cuobjdump_bin())
        .arg("-sass")
        .arg(&path)
        .output()
        .context("cuobjdump -sass")?;
    let res_out = std::process::Command::new(cuobjdump_bin())
        .arg("-res-usage")
        .arg(&path)
        .output()
        .context("cuobjdump -res-usage")?;
    let _ = std::fs::remove_file(&path);
    ensure!(
        sass_out.status.success() && res_out.status.success(),
        "cuobjdump failed on q38_common sm_121"
    );
    let sass = String::from_utf8_lossy(&sass_out.stdout);
    let res = String::from_utf8_lossy(&res_out.stdout);
    let symbol = "transpose_bf16_tile16";
    let body = function_sass(&sass, symbol).context("sm_121 missing transpose_bf16_tile16")?;
    let ops = sass_ops(body);
    let barriers = ops.iter().filter(|op| op.starts_with("BAR.SYNC")).count();
    let spills = ops
        .iter()
        .filter(|op| {
            **op == "STL" || op.starts_with("STL.") || **op == "LDL" || op.starts_with("LDL.")
        })
        .count();
    let (reg, stack, local) = function_resources(&res, symbol)?;
    println!(
        "TRANSPOSE_TILE16_SASS sm=121 {symbol} REG={reg} BAR={barriers} STACK={stack} LOCAL={local} SPILLS={spills}"
    );
    ensure!(
        barriers >= 1 && stack == 0 && local == 0 && spills == 0,
        "sm_121 {symbol} REG={reg} BAR={barriers} STACK={stack} LOCAL={local} SPILLS={spills}"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
mod gates {
    use super::super::Device;
    use super::super::engine_music3_syn::Music3Syn;
    use anyhow::Context;
    use cudarc::driver::PushKernelArg;
    fn model_dir() -> anyhow::Result<std::path::PathBuf> {
        let dir = std::env::var("FF_MUSIC3_MODEL").context("FF_MUSIC3_MODEL not set")?;
        Ok(std::path::PathBuf::from(dir))
    }

    /// FP16 stored half (sm75) is refused before the checkpoint is read; sm80 and sm89 pass the
    /// architecture check and fail on the missing checkpoint instead.
    #[test]
    #[ignore = "requires coordinator-granted GPU window"]
    fn music3_syn_refuses_fp16_stored_half_before_reading_the_checkpoint_gpu() -> anyhow::Result<()>
    {
        use crate::backend::setup::DeviceArchitecture;
        std::env::var("FF_Q38_GPU_WINDOW").context("GPU window not granted")?;
        let device = Device::new(0)?;
        let missing =
            std::env::temp_dir().join(format!("ff-music3-syn-absent-{}", std::process::id()));
        anyhow::ensure!(!missing.exists(), "{} exists", missing.display());
        for (sm, refused) in [(75, true), (80, false), (89, false)] {
            let mut d = device.clone();
            d.info.arch = DeviceArchitecture::Cuda(sm);
            let error = match Music3Syn::load(&missing, &d, 86) {
                Ok(_) => anyhow::bail!("sm{sm} loaded from a missing directory"),
                Err(error) => format!("{error:#}"),
            };
            anyhow::ensure!(
                error.contains("requires native BF16 support") == refused,
                "sm{sm}: {error}"
            );
        }
        println!("MUSIC3_SYN_SM75_REFUSAL PASS sm75=refused sm80=passed sm89=passed");
        Ok(())
    }

    #[test]
    #[ignore = "requires coordinator-granted GPU window; FF_MUSIC3_MODEL, FF_MUSIC3_CAPTURE"]
    fn music3_syn_real_load_gpu() -> anyhow::Result<()> {
        std::env::var("FF_Q38_GPU_WINDOW").context("GPU window not granted")?;
        let device = Device::new(0)?;
        let engine = Music3Syn::load(&model_dir()?, &device, 86)?;
        let capture = std::fs::read(std::path::PathBuf::from(std::env::var(
            "FF_MUSIC3_CAPTURE",
        )?))?;
        let view = safetensors::SafeTensors::deserialize(&capture)?;
        let bias_input = super::tensor_bf16(&view, "bias_input")?;
        let bias_want = super::tensor_bf16(&view, "bias_output")?;
        let d_input = device.stream.clone_htod(&bias_input)?;
        let dim = engine.spec.flow_dim() as usize;
        let fourier_dim = engine.spec.fourier_dim as usize;
        let mut d_output = device.stream.alloc_zeros::<half::bf16>(dim)?;
        engine.linear_biased(
            &engine.weights.flow.time_l1_w,
            [dim, fourier_dim],
            &d_input.slice(0..fourier_dim),
            1,
            &mut d_output.slice_mut(0..dim),
            &engine.weights.flow.time_l1_b,
        )?;
        let bias_got = device.stream.clone_dtoh(&d_output)?;
        anyhow::ensure!(bias_got == bias_want, "biased linear is not bit-exact");
        println!("MUSIC3_BIAS bit_identical=true count={}", bias_got.len());
        let rotary_input = super::tensor_bf16(&view, "rotary_input")?;
        let rotary_want = super::tensor_bf16(&view, "rotary_output")?;
        let rotary_cos = super::tensor_bf16(&view, "rotary_cos")?;
        let rotary_sin = super::tensor_bf16(&view, "rotary_sin")?;
        let rows = 87usize;
        let heads = engine.spec.flow_heads as usize;
        let head_dim = engine.spec.flow_head_dim as usize;
        let rotary_dim = engine.spec.rotary_dim as usize;
        anyhow::ensure!(
            rotary_input.len() == rows * heads * head_dim
                && rotary_want != rotary_input
                && rotary_cos.len() == rows * rotary_dim
                && rotary_sin.len() == rows * rotary_dim,
            "rotary fixture extent or negative control"
        );
        let rope_module = super::super::cubin::module(&device.ctx, "rope")?;
        let rope = rope_module.load_function("partial_rotary_bf16")?;
        let mut d_query = device.stream.clone_htod(&rotary_input)?;
        let d_cos = device.stream.clone_htod(&rotary_cos)?;
        let d_sin = device.stream.clone_htod(&rotary_sin)?;
        unsafe {
            device
                .stream
                .launch_builder(&rope)
                .arg(&mut d_query)
                .arg(&d_cos)
                .arg(&d_sin)
                .arg(&(rows as i32))
                .arg(&(heads as i32))
                .arg(&(head_dim as i32))
                .arg(&(rotary_dim as i32))
                .launch(super::super::ops::flat(rows * heads * rotary_dim))?;
        }
        let rotary_got = device.stream.clone_dtoh(&d_query)?;
        anyhow::ensure!(rotary_got != rotary_input, "rotary negative control");
        anyhow::ensure!(rotary_got == rotary_want, "rotary output is not bit-exact");
        println!("MUSIC3_ROPE bit_identical=true count={}", rotary_got.len());
        assert_eq!(
            engine.weights.flow.blocks.len(),
            engine.spec.flow_layers as usize
        );
        assert_eq!(
            engine.weights.vocoder.blocks.len(),
            engine.spec.upsampling.len()
        );
        println!(
            "MUSIC3_SYN_LOAD ok flow={}x{}x{} cond={} vocoder_stages={} dtype=BF16 accumulation=F32",
            engine.spec.flow_layers,
            engine.spec.flow_heads,
            engine.spec.flow_head_dim,
            engine.spec.cond_layers,
            engine.spec.upsampling.len()
        );
        Ok(())
    }
}

#[cfg(feature = "cuda")]
fn tensor_bf16(view: &safetensors::SafeTensors, name: &str) -> anyhow::Result<Vec<half::bf16>> {
    let t = view.tensor(name)?;
    anyhow::ensure!(t.dtype() == safetensors::Dtype::F32, "{name} not F32");
    let bytes = t.data();
    anyhow::ensure!(bytes.len() % 4 == 0, "{name} unaligned F32 bytes");
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| half::bf16::from_f32(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
        .collect())
}

#[cfg(feature = "cuda")]
fn to_f32(values: Vec<half::bf16>) -> Vec<f32> {
    values.into_iter().map(|v| v.to_f32()).collect()
}

#[cfg(feature = "cuda")]
mod velocity {
    use super::super::Device;
    use super::super::engine_music3_syn::Music3Syn;
    use anyhow::{Context, Result, ensure};
    use safetensors::SafeTensors;

    fn env_path(name: &str) -> Result<std::path::PathBuf> {
        std::env::var(name)
            .with_context(|| format!("{name} not set"))
            .map(std::path::PathBuf::from)
    }

    fn frozen_bound(root: &serde_json::Value, cell: &str) -> Result<f64> {
        root.get("cells")
            .and_then(|c| c.get(cell))
            .and_then(|c| c.get("bound"))
            .and_then(serde_json::Value::as_f64)
            .with_context(|| format!("frozen cell {cell} missing"))
    }

    fn tensor_f32<'a>(view: &'a SafeTensors<'a>, name: &str) -> Result<Vec<f32>> {
        let t = view
            .tensor(name)
            .with_context(|| format!("tensor {name}"))?;
        ensure!(t.dtype() == safetensors::Dtype::F32, "{name} not F32");
        let bytes = t.data();
        ensure!(bytes.len() % 4 == 0, "{name} unaligned F32 bytes");
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    #[test]
    #[ignore = "requires coordinator-granted GPU window; FF_MUSIC3_MODEL, FF_MUSIC3_CAPTURE, FF_MUSIC3_FROZEN"]
    fn music3_syn_flow_velocity_gpu() -> Result<()> {
        std::env::var("FF_Q38_GPU_WINDOW").context("GPU window not granted")?;
        let device = Device::new(0)?;
        let mut engine = Music3Syn::load(&env_path("FF_MUSIC3_MODEL")?, &device, 86)?;
        let mut workspace = Music3Syn::workspace(&engine.spec, &device, 86)?;
        let capture = std::fs::read(env_path("FF_MUSIC3_CAPTURE")?)?;
        let view = SafeTensors::deserialize(&capture)?;
        let frozen: serde_json::Value =
            serde_json::from_slice(&std::fs::read(env_path("FF_MUSIC3_FROZEN")?)?)?;
        let bound_cond = frozen_bound(&frozen, "flow_velocity_cond")?;
        let bound_uncond = frozen_bound(&frozen, "flow_velocity_uncond")?;
        let bound_guided = frozen_bound(&frozen, "flow_velocity_guided")?;

        let length: usize = view
            .tensor("syn_x_t_000")?
            .shape()
            .last()
            .copied()
            .context("empty x_t shape")?;
        let timesteps = tensor_f32(&view, "syn_timesteps")?;
        let s = engine.stream.clone();

        let mut max_cond = 0.0f64;
        let mut max_uncond = 0.0f64;
        let mut engine_cond = Vec::new();
        let mut engine_uncond = Vec::new();
        let mut velocity =
            unsafe { s.alloc::<half::bf16>(engine.spec.in_channels as usize * length)? };
        for (index, t) in (0..60).zip(&timesteps) {
            let x_t = super::tensor_bf16(&view, &format!("syn_x_t_{index:03}"))?;
            let cond = super::tensor_bf16(&view, &format!("syn_cond_{index:03}"))?;
            let d_x = s.clone_htod(&x_t)?;
            let d_cond = s.clone_htod(&cond)?;
            engine.flow_velocity(&mut workspace, &d_x, *t, &d_cond, length, &mut velocity)?;
            let got = super::to_f32(s.clone_dtoh(&velocity)?);
            let want = tensor_f32(&view, &format!("syn_velocity_{index:03}"))?;
            let delta = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs() as f64)
                .fold(0.0f64, f64::max);
            if index % 2 == 0 {
                engine_cond.push(got);
                max_cond = max_cond.max(delta);
            } else {
                engine_uncond.push(got);
                max_uncond = max_uncond.max(delta);
            }
        }
        println!(
            "MUSIC3_FLOW_VELOCITY cond={max_cond:.6e} (bound {bound_cond:.6e}) uncond={max_uncond:.6e} (bound {bound_uncond:.6e})"
        );
        ensure!(max_cond <= bound_cond, "cond cell exceeds frozen bound");
        ensure!(
            max_uncond <= bound_uncond,
            "uncond cell exceeds frozen bound"
        );

        let mut max_guided = 0.0f64;
        for step in 0..30 {
            let want = tensor_f32(&view, &format!("syn_velocity_guided_{step:03}"))?;
            let (c, u) = (&engine_cond[step], &engine_uncond[step]);
            let delta = c
                .iter()
                .zip(u)
                .zip(&want)
                .map(|((a, b), w)| {
                    let shift = half::bf16::from_f32(a - b);
                    let scaled = half::bf16::from_f32(1.7 * shift.to_f32());
                    let guided = half::bf16::from_f32(b + scaled.to_f32()).to_f32();
                    (guided - w).abs() as f64
                })
                .fold(0.0f64, f64::max);
            max_guided = max_guided.max(delta);
        }
        println!("MUSIC3_FLOW_GUIDED max_abs={max_guided:.6e} (bound {bound_guided:.6e})");
        ensure!(
            max_guided <= bound_guided,
            "guided cell exceeds frozen bound"
        );

        // Control: dropping the condition on a cond call must exceed the
        // frozen bound (the gate discriminates a silent condition loss).
        let x_t = super::tensor_bf16(&view, "syn_x_t_010")?;
        let zeros = vec![half::bf16::ZERO; length * engine.spec.condition_dim as usize];
        let d_x = s.clone_htod(&x_t)?;
        let d_zero = s.clone_htod(&zeros)?;
        engine.flow_velocity(
            &mut workspace,
            &d_x,
            timesteps[10],
            &d_zero,
            length,
            &mut velocity,
        )?;
        let got = super::to_f32(s.clone_dtoh(&velocity)?);
        let want = tensor_f32(&view, "syn_velocity_010")?;
        let control = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs() as f64)
            .fold(0.0f64, f64::max);
        ensure!(
            control > bound_cond,
            "dropped-condition control did not exceed the bound"
        );
        println!("MUSIC3_FLOW_CONTROL dropped_condition={control:.6e} > bound");
        Ok(())
    }
}

#[cfg(feature = "cuda")]
mod encoder {
    use super::super::Device;
    use super::super::engine_music3_syn::Music3Syn;
    use anyhow::{Context, Result, ensure};
    use safetensors::SafeTensors;

    fn tensor_f32<'a>(view: &'a SafeTensors<'a>, name: &str) -> Result<Vec<f32>> {
        let t = view
            .tensor(name)
            .with_context(|| format!("tensor {name}"))?;
        let bytes = t.data();
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Condition encoder against the frozen BF16 reference cell;
    /// layer-swap control must exceed the bound.
    #[test]
    #[ignore = "requires coordinator-granted GPU window; FF_MUSIC3_MODEL, FF_MUSIC3_CONDITION, FF_MUSIC3_FROZEN_SYN_OPS"]
    fn music3_syn_cond_encoder_gpu() -> Result<()> {
        std::env::var("FF_Q38_GPU_WINDOW").context("GPU window not granted")?;
        let device = Device::new(0)?;
        let engine = Music3Syn::load(
            &std::path::PathBuf::from(std::env::var("FF_MUSIC3_MODEL")?),
            &device,
            86,
        )?;
        let capture_bytes = std::fs::read(std::path::PathBuf::from(std::env::var(
            "FF_MUSIC3_CONDITION",
        )?))?;
        let view = SafeTensors::deserialize(&capture_bytes)?;
        let frozen: serde_json::Value = serde_json::from_slice(&std::fs::read(
            std::path::PathBuf::from(std::env::var("FF_MUSIC3_FROZEN_SYN_OPS")?),
        )?)?;
        let bound_max = frozen["cells"]["condition_encoder"]["bound"]["max"]
            .as_f64()
            .context("frozen condition_encoder max bound missing")?;
        let bound_rmse = frozen["cells"]["condition_encoder"]["bound"]["rmse"]
            .as_f64()
            .context("frozen condition_encoder rmse bound missing")?;

        let frames = 25usize;
        let length = engine.spec.latent_length(frames)?;
        ensure!(length == 86, "unexpected latent length {length}");
        let cond_out = engine.spec.cond_out as usize;
        let want = tensor_f32(&view, "condition_encoder")?;
        ensure!(want.len() == length * cond_out, "condition_encoder extent");

        let input = super::tensor_bf16(&view, "condition_input")?;
        let s = engine.stream.clone();
        let d_in = s.clone_htod(&input)?;
        let mut workspace = Music3Syn::workspace(&engine.spec, &device, 86)?;
        engine.condition_encode(&mut workspace, &d_in, frames)?;
        let got = super::to_f32(s.clone_dtoh(&workspace.cond.slice(0..length * cond_out))?);
        let max_abs = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs() as f64)
            .fold(0.0, f64::max);
        let rmse = (got
            .iter()
            .zip(&want)
            .map(|(a, b)| (*a as f64 - *b as f64) * (*a as f64 - *b as f64))
            .sum::<f64>()
            / got.len() as f64)
            .sqrt();
        println!(
            "MUSIC3_COND_ENCODER max_abs={max_abs:.6e} (bound {bound_max:.6e}) rmse={rmse:.6e} (bound {bound_rmse:.6e})"
        );
        ensure!(
            max_abs <= bound_max,
            "condition encoder max exceeds frozen bound"
        );
        ensure!(
            rmse <= bound_rmse,
            "condition encoder rmse exceeds frozen bound"
        );

        let layers = engine.spec.cond_layers as usize;
        let hidden = engine.spec.cond_hidden as usize;
        let mut swapped = input.clone();
        for t in 0..frames {
            for h in 0..hidden {
                let a = t * layers * hidden + h;
                let b = t * layers * hidden + (layers - 1) * hidden + h;
                swapped.swap(a, b);
            }
        }
        let d_swapped = s.clone_htod(&swapped)?;
        engine.condition_encode(&mut workspace, &d_swapped, frames)?;
        let control = super::to_f32(s.clone_dtoh(&workspace.cond.slice(0..length * cond_out))?)
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs() as f64)
            .fold(0.0, f64::max);
        ensure!(
            control > bound_max,
            "layer-swap control did not exceed the bound"
        );
        println!("MUSIC3_COND_CONTROL layer_swap={control:.6e} > bound");
        Ok(())
    }
}

#[cfg(feature = "cuda")]
mod vocoder_gate {
    use super::super::Device;
    use super::super::engine_music3_syn::Music3Syn;
    use anyhow::{Context, Result, ensure};
    use cudarc::driver::PushKernelArg;
    use safetensors::SafeTensors;

    fn tensor_f32<'a>(view: &'a SafeTensors<'a>, name: &str) -> Result<Vec<f32>> {
        let t = view
            .tensor(name)
            .with_context(|| format!("tensor {name}"))?;
        let bytes = t.data();
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Vocoder against the frozen BF16 reference vocoder cell; negated-latent
    /// control must exceed the bound.
    #[test]
    #[ignore = "requires coordinator-granted GPU window; FF_MUSIC3_MODEL, FF_MUSIC3_CAPTURE, FF_MUSIC3_FROZEN_SYN_OPS"]
    fn music3_syn_vocoder_gpu() -> Result<()> {
        std::env::var("FF_Q38_GPU_WINDOW").context("GPU window not granted")?;
        let device = Device::new(0)?;
        let engine = Music3Syn::load(
            &std::path::PathBuf::from(std::env::var("FF_MUSIC3_MODEL")?),
            &device,
            86,
        )?;
        let capture_bytes = std::fs::read(std::path::PathBuf::from(std::env::var(
            "FF_MUSIC3_CAPTURE",
        )?))?;
        let view = SafeTensors::deserialize(&capture_bytes)?;
        let snake_input = super::tensor_bf16(&view, "snake_input")?;
        let snake_alpha = super::tensor_bf16(&view, "snake_alpha")?;
        let snake_want = tensor_f32(&view, "snake_output")?;
        ensure!(
            snake_input.len() == snake_want.len() && snake_input.len() % snake_alpha.len() == 0,
            "Snake fixture extent"
        );
        let snake_module = super::super::cubin::module(&device.ctx, "q38_common")?;
        let snake = snake_module.load_function("snake_rows_bf16")?;
        let d_snake_input = device.stream.clone_htod(&snake_input)?;
        let d_snake_alpha = device.stream.clone_htod(&snake_alpha)?;
        let mut d_snake_out = device.stream.alloc_zeros::<half::bf16>(snake_input.len())?;
        unsafe {
            device
                .stream
                .launch_builder(&snake)
                .arg(&d_snake_input)
                .arg(&d_snake_alpha)
                .arg(&mut d_snake_out)
                .arg(&(snake_input.len() as i64))
                .arg(&(snake_alpha.len() as i32))
                .launch(super::super::ops::flat(snake_input.len()))?;
        }
        let snake_got = super::to_f32(device.stream.clone_dtoh(&d_snake_out)?);
        ensure!(snake_got == snake_want, "Snake output is not bit-exact");
        println!("MUSIC3_SNAKE bit_identical=true count={}", snake_got.len());
        let frozen: serde_json::Value = serde_json::from_slice(&std::fs::read(
            std::path::PathBuf::from(std::env::var("FF_MUSIC3_FROZEN_SYN_OPS")?),
        )?)?;
        let bound_max = frozen["cells"]["vocoder"]["bound"]["max"]
            .as_f64()
            .context("vocoder max bound missing")?;
        let bound_rmse = frozen["cells"]["vocoder"]["bound"]["rmse"]
            .as_f64()
            .context("vocoder rmse bound missing")?;

        let length = engine.spec.latent_length(25)?;
        let channels = engine.spec.in_channels as usize;
        let total: usize = engine.spec.upsampling.iter().map(|r| *r as usize).product();
        let latent = super::tensor_bf16(&view, "syn_vocoder_latent")?;
        ensure!(latent.len() == channels * length, "latent extent");
        let want = tensor_f32(&view, "final_audio")?;
        ensure!(want.len() == 2 * length * total, "final_audio extent");

        let s = engine.stream.clone();
        let mut workspace = Music3Syn::workspace(&engine.spec, &device, 86)?;
        let d_latent = s.clone_htod(&latent)?;
        let mut out = unsafe { s.alloc::<half::bf16>(2 * length * total)? };
        s.memcpy_dtod(&d_latent, &mut workspace.x.slice_mut(0..channels * length))?;
        engine.vocoder(&mut workspace, length, &mut out)?;
        let got = super::to_f32(s.clone_dtoh(&out)?);
        let max_abs = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs() as f64)
            .fold(0.0, f64::max);
        let rmse = (got
            .iter()
            .zip(&want)
            .map(|(a, b)| (*a as f64 - *b as f64) * (*a as f64 - *b as f64))
            .sum::<f64>()
            / got.len() as f64)
            .sqrt();
        println!(
            "MUSIC3_VOCODER max_abs={max_abs:.6e} (bound {bound_max:.6e}) rmse={rmse:.6e} (bound {bound_rmse:.6e})"
        );
        ensure!(max_abs <= bound_max, "vocoder max exceeds frozen bound");
        ensure!(rmse <= bound_rmse, "vocoder rmse exceeds frozen bound");

        let negated: Vec<half::bf16> = latent.iter().map(|v| -v).collect();
        let d_neg = s.clone_htod(&negated)?;
        s.memcpy_dtod(&d_neg, &mut workspace.x.slice_mut(0..channels * length))?;
        engine.vocoder(&mut workspace, length, &mut out)?;
        let control = super::to_f32(s.clone_dtoh(&out)?)
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs() as f64)
            .fold(0.0, f64::max);
        ensure!(
            control > bound_max,
            "negated-latent control did not exceed the bound"
        );
        println!("MUSIC3_VOCODER_CONTROL negated={control:.6e} > bound");
        Ok(())
    }
}

#[cfg(feature = "cuda")]
mod euler {
    use super::super::Device;
    use super::super::engine_music3_syn::Music3Syn;
    use anyhow::{Context, Result, ensure};
    use safetensors::SafeTensors;

    fn tensor_f32<'a>(view: &'a SafeTensors<'a>, name: &str) -> Result<Vec<f32>> {
        let t = view
            .tensor(name)
            .with_context(|| format!("tensor {name}"))?;
        let bytes = t.data();
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Euler scheduler gate: derived sigma schedule within 2 ULP, and the
    /// fused guided update chained over 30 teacher-forced BF16 transitions.
    #[test]
    #[ignore = "requires coordinator-granted GPU window; FF_MUSIC3_MODEL, FF_MUSIC3_CAPTURE, FF_MUSIC3_FROZEN"]
    fn music3_syn_euler_gpu() -> Result<()> {
        std::env::var("FF_Q38_GPU_WINDOW").context("GPU window not granted")?;
        let device = Device::new(0)?;
        let engine = Music3Syn::load(
            &std::path::PathBuf::from(std::env::var("FF_MUSIC3_MODEL")?),
            &device,
            86,
        )?;
        let capture_bytes = std::fs::read(std::path::PathBuf::from(std::env::var(
            "FF_MUSIC3_CAPTURE",
        )?))?;
        let view = SafeTensors::deserialize(&capture_bytes)?;
        let frozen: serde_json::Value = serde_json::from_slice(&std::fs::read(
            std::path::PathBuf::from(std::env::var("FF_MUSIC3_FROZEN")?),
        )?)?;
        let bound_update = frozen["cells"]["euler_update"]["bound"]
            .as_f64()
            .context("frozen euler_update bound missing")?;
        let want_sigma = tensor_f32(&view, "syn_sigma_schedule")?;
        let derived = Music3Syn::sigma_schedule(30);
        ensure!(want_sigma.len() == 31 && derived.len() == 31);
        let (sigma_max, _) =
            crate::verify::max_abs_rmse("music3.syn.sigma", &derived, &want_sigma)?;
        println!("MUSIC3_EULER sigma max_abs={sigma_max:.6e} (bound 2.4e-07)");
        ensure!(
            sigma_max <= 2.4e-7,
            "sigma schedule exceeds the 2-ULP bound"
        );

        let s = engine.stream.clone();
        // Per-step guided update with the engine kernel on the captured
        // branch velocities.
        let mut max_update = 0.0f64;
        let mut x: cudarc::driver::CudaSlice<half::bf16> =
            s.clone_htod(&super::tensor_bf16(&view, "syn_x_t_000")?)?;
        for step in 0..30 {
            let want_next = tensor_f32(&view, &format!("syn_euler_x_next_{step:03}"))?;
            let c = super::tensor_bf16(&view, &format!("syn_velocity_cond_{step:03}"))?;
            let u = super::tensor_bf16(&view, &format!("syn_velocity_uncond_{step:03}"))?;
            let d_c = s.clone_htod(&c)?;
            let d_u = s.clone_htod(&u)?;
            let count = x.len();
            engine.guided_euler_update(
                &mut x,
                &d_c,
                &d_u,
                want_sigma[step + 1] - want_sigma[step],
                count,
            )?;
            let got = super::to_f32(s.clone_dtoh(&x)?);
            let (delta, _) = crate::verify::max_abs_rmse(
                &format!("music3.syn.euler.s{step}"),
                &got,
                &want_next,
            )?;
            max_update = max_update.max(delta);
        }
        println!("MUSIC3_EULER update max_abs={max_update:.6e} (frozen bound {bound_update:.6e})");
        ensure!(
            max_update <= bound_update,
            "euler update exceeds the frozen bound"
        );
        Ok(())
    }
}

#[cfg(feature = "cuda")]
mod end_to_end {
    use super::super::Device;
    use super::super::engine_music3_syn::Music3Syn;
    use anyhow::{Context, Result, ensure};
    use safetensors::SafeTensors;

    fn tensor_f32<'a>(view: &'a SafeTensors<'a>, name: &str) -> Result<Vec<f32>> {
        let t = view
            .tensor(name)
            .with_context(|| format!("tensor {name}"))?;
        let bytes = t.data();
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Free-running synthesis end to end against the frozen BF16 chain_audio
    /// cell: initial latent = captured step-0 noise, condition from the
    /// frozen capture, 30 CFG Euler steps, vocoder. Controls: the negated
    /// initial latent must exceed the bound; the zero condition input
    /// must exceed 10x the max bound.
    #[test]
    #[ignore = "requires coordinator-granted GPU window; FF_MUSIC3_MODEL, FF_MUSIC3_CAPTURE, FF_MUSIC3_FROZEN_SYN_OPS"]
    fn music3_syn_end_to_end_gpu() -> Result<()> {
        std::env::var("FF_Q38_GPU_WINDOW").context("GPU window not granted")?;
        let device = Device::new(0)?;
        let mut engine = Music3Syn::load(
            &std::path::PathBuf::from(std::env::var("FF_MUSIC3_MODEL")?),
            &device,
            86,
        )?;
        // max_length above the synthesis length: the whole path runs
        // with short windows.
        let mut workspace = Music3Syn::workspace(&engine.spec, &device, 120)?;
        let capture_bytes = std::fs::read(std::path::PathBuf::from(std::env::var(
            "FF_MUSIC3_CAPTURE",
        )?))?;
        let view = SafeTensors::deserialize(&capture_bytes)?;
        let frozen: serde_json::Value = serde_json::from_slice(&std::fs::read(
            std::path::PathBuf::from(std::env::var("FF_MUSIC3_FROZEN_SYN_OPS")?),
        )?)?;
        let bound_max = frozen["cells"]["final_audio"]["bound"]["max"]
            .as_f64()
            .context("final_audio max bound missing")?;
        let bound_rmse = frozen["cells"]["final_audio"]["bound"]["rmse"]
            .as_f64()
            .context("final_audio rmse bound missing")?;

        let length = engine.spec.latent_length(25)?;
        let total: usize = engine.spec.upsampling.iter().map(|r| *r as usize).product();
        let initial = super::tensor_bf16(&view, "syn_x_t_000")?;
        let cond_input = super::tensor_bf16(&view, "condition_input")?;
        let want = tensor_f32(&view, "chain_audio")?;
        let s = engine.stream.clone();
        let d_init = s.clone_htod(&initial)?;
        let d_cond = s.clone_htod(&cond_input)?;
        let mut audio = unsafe { s.alloc::<half::bf16>(2 * length * total)? };
        engine.synthesize(&mut workspace, &d_cond, 25, &d_init, &mut audio)?;
        let got = super::to_f32(s.clone_dtoh(&audio)?);
        ensure!(got.iter().all(|v| v.is_finite()), "non-finite final audio");
        let max_abs = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs() as f64)
            .fold(0.0, f64::max);
        let rmse = (got
            .iter()
            .zip(&want)
            .map(|(a, b)| (*a as f64 - *b as f64) * (*a as f64 - *b as f64))
            .sum::<f64>()
            / got.len() as f64)
            .sqrt();
        println!(
            "MUSIC3_END_TO_END max_abs={max_abs:.6e} (bound {bound_max:.6e}) rmse={rmse:.6e} (bound {bound_rmse:.6e})"
        );
        ensure!(max_abs <= bound_max, "end-to-end max exceeds frozen bound");
        ensure!(rmse <= bound_rmse, "end-to-end rmse exceeds frozen bound");

        let negated: Vec<half::bf16> = initial.iter().map(|v| -v).collect();
        let d_neg = s.clone_htod(&negated)?;
        engine.synthesize(&mut workspace, &d_cond, 25, &d_neg, &mut audio)?;
        let control_audio = super::to_f32(s.clone_dtoh(&audio)?);
        ensure!(
            control_audio.iter().all(|v| v.is_finite()),
            "non-finite negated-input audio"
        );
        ensure!(
            control_audio != got,
            "distinct inputs produced identical audio"
        );
        let control = control_audio
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs() as f64)
            .fold(0.0, f64::max);
        ensure!(
            control > bound_max,
            "negated-initial control did not exceed the bound"
        );
        let control_ratio = control / bound_max;
        println!("MUSIC3_E2E_CONTROL negated_initial={control:.6e} ratio={control_ratio:.1}");

        // Dropped condition: the zero condition input must move the output
        // by at least 10x the frozen max bound.
        let dropped: Vec<half::bf16> = vec![half::bf16::ZERO; cond_input.len()];
        let d_zero = s.clone_htod(&dropped)?;
        engine.synthesize(&mut workspace, &d_zero, 25, &d_init, &mut audio)?;
        let dropped_err = super::to_f32(s.clone_dtoh(&audio)?)
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs() as f64)
            .fold(0.0, f64::max);
        let dropped_ratio = dropped_err / bound_max;
        ensure!(
            dropped_ratio >= 10.0,
            "dropped-condition control under 10x the bound"
        );
        println!("MUSIC3_E2E_CONTROL dropped_condition={dropped_err:.6e} ratio={dropped_ratio:.1}");
        Ok(())
    }
}

#[cfg(feature = "cuda")]
mod e2e {
    use super::super::Device;
    use super::super::engine_music3_syn::Music3Syn;
    use super::super::music3::{MUSIC3_NORMAL_STREAM, generate_inner};
    use crate::music3::Music3Request;
    use anyhow::{Context, Result, ensure};
    use cudarc::driver::PushKernelArg;
    use safetensors::SafeTensors;

    fn tensor_f32<'a>(view: &'a SafeTensors<'a>, name: &str) -> Result<Vec<f32>> {
        let t = view
            .tensor(name)
            .with_context(|| format!("tensor {name}"))?;
        let bytes = t.data();
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    struct E2EInputs {
        request: Music3Request,
        codes: Vec<u32>,
        initial: Vec<f32>,
        condition_input: Vec<f32>,
        handoff_bound: (f64, f64),
    }

    fn load_inputs() -> Result<E2EInputs> {
        let capture_bytes =
            std::fs::read(std::path::PathBuf::from(std::env::var("FF_MUSIC3_E2E")?))?;
        let view = SafeTensors::deserialize(&capture_bytes)?;
        let ids_t = view.tensor("ar_prompt_ids").context("ar_prompt_ids")?;
        ensure!(ids_t.dtype() == safetensors::Dtype::I64, "prompt id dtype");
        let ids = ids_t
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u32::try_from(i64::from_le_bytes(*c)))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let codes: Vec<u32> = serde_json::from_str(&std::fs::read_to_string(
            std::path::PathBuf::from(std::env::var("FF_MUSIC3_E2E_CODES")?),
        )?)?;
        let frozen: serde_json::Value = serde_json::from_slice(&std::fs::read(
            std::path::PathBuf::from(std::env::var("FF_MUSIC3_FROZEN_E2E_HANDOFF")?),
        )?)?;
        let c = &frozen["cells"]["condition_input"]["bound"];
        let handoff_bound = (
            c["max"].as_f64().context("bound max")?,
            c["rmse"].as_f64().context("bound rmse")?,
        );
        let spec = crate::music3::SynSpec::read(&std::path::PathBuf::from(
            std::env::var("FF_MUSIC3_MODEL").context("model dir")?,
        ))?;
        let frames = 25usize;
        let length = spec.latent_length(frames)?;
        let channels = spec.in_channels as usize;
        let initial = tensor_f32(&view, "syn_x_t_000")?;
        ensure!(
            initial.len() == channels * length,
            "captured initial latent extent"
        );
        Ok(E2EInputs {
            request: Music3Request {
                prompt_ids: ids,
                frames,
                seed: 7,
                device: 0,
            },
            codes,
            initial,
            condition_input: tensor_f32(&view, "condition_input")?,
            handoff_bound,
        })
    }

    /// Teacher-forced handoff cell (frozen bounds) plus the draw-wiring
    /// gate: a native-draw run's latent must be bit-identical to a direct
    /// philox_normal_bf16(seed, stream, count) launch, and the seed+1
    /// control must differ.
    #[test]
    #[ignore = "requires coordinator-granted GPU window; FF_MUSIC3_MODEL, FF_MUSIC3_E2E, FF_MUSIC3_E2E_CODES, FF_MUSIC3_FROZEN_E2E_HANDOFF"]
    fn music3_e2e_handoff_gpu() -> Result<()> {
        std::env::var("FF_Q38_GPU_WINDOW").context("GPU window not granted")?;
        let model =
            std::path::PathBuf::from(std::env::var("FF_MUSIC3_MODEL").context("model dir")?);
        let input = load_inputs()?;
        let scratch = std::env::temp_dir().join(format!("ff-m3e2e-{}", std::process::id()));
        std::fs::create_dir(&scratch)?;

        // Teacher-forced handoff cell.
        let (_codes, _latent, features, _out) = generate_inner(
            &model,
            &input.request,
            &scratch,
            Some(&input.codes),
            Some(&input.initial),
            None,
        )?;
        let max_abs = features
            .iter()
            .zip(&input.condition_input)
            .map(|(a, b)| (a - b).abs() as f64)
            .fold(0.0, f64::max);
        let rmse = (features
            .iter()
            .zip(&input.condition_input)
            .map(|(a, b)| (*a as f64 - *b as f64) * (*a as f64 - *b as f64))
            .sum::<f64>()
            / features.len() as f64)
            .sqrt();
        println!(
            "M3E2E_HANDOFF max_abs={max_abs:.6e} (bound {:.6e}) rmse={rmse:.6e} (bound {:.6e})",
            input.handoff_bound.0, input.handoff_bound.1
        );
        ensure!(
            max_abs <= input.handoff_bound.0 && rmse <= input.handoff_bound.1,
            "AR feature handoff exceeds the frozen cell"
        );

        // Native draw: wiring against a direct kernel launch.
        let mut margins = Vec::new();
        let (free_codes, drawn_latent, _features, _out) = generate_inner(
            &model,
            &input.request,
            &scratch,
            None,
            None,
            Some(&mut margins),
        )?;
        std::fs::remove_dir_all(&scratch)?;
        ensure!(!free_codes.is_empty(), "empty free-run codes");

        let device = Device::new(0)?;
        let spec = crate::music3::SynSpec::read(&model)?;
        let count = spec.in_channels as usize * spec.latent_length(25)?;
        ensure!(drawn_latent.len() == count, "drawn latent extent");
        let module = super::super::cubin::module(&device.ctx, "sample")?;
        let philox = module.load_function("philox_normal_bf16")?;
        let s = &device.stream;
        let direct = unsafe { s.alloc::<half::bf16>(count)? };
        unsafe {
            s.launch_builder(&philox)
                .arg(&input.request.seed)
                .arg(&MUSIC3_NORMAL_STREAM)
                .arg(&direct)
                .arg(&(count as i64))
                .launch(super::super::ops::grid(
                    (count.div_ceil(4)).div_ceil(256).max(1),
                    256,
                ))?;
        }
        let got_direct = super::to_f32(s.clone_dtoh(&direct)?);
        ensure!(
            got_direct == drawn_latent,
            "drawn latent differs from a direct philox_normal_bf16 launch"
        );
        println!("M3E2E_DRAW_WIRING bit_identical=true count={count}");
        let control = unsafe { s.alloc::<half::bf16>(count)? };
        unsafe {
            s.launch_builder(&philox)
                .arg(&(input.request.seed + 1))
                .arg(&MUSIC3_NORMAL_STREAM)
                .arg(&control)
                .arg(&(count as i64))
                .launch(super::super::ops::grid(
                    (count.div_ceil(4)).div_ceil(256).max(1),
                    256,
                ))?;
        }
        let got_control = super::to_f32(s.clone_dtoh(&control)?);
        let differ = got_direct
            .iter()
            .zip(&got_control)
            .filter(|(a, b)| a != b)
            .count();
        println!("M3E2E_DRAW_CONTROL seed_plus_1_differing={differ}/{count} (must be > 0)");
        ensure!(differ > 0, "seed+1 control did not change the draw");

        Ok(())
    }

    /// Free-running cell: the engine runs with its own codes and its own
    /// drawn latent at the request seed; same-seed repeat must be
    /// bit-identical; the PCM is scored against the drawn-chain freeze
    /// consumed by a definition run of the same draws.
    #[test]
    #[ignore = "requires coordinator-granted GPU window; FF_MUSIC3_MODEL, FF_MUSIC3_E2E, FF_MUSIC3_E2E_CODES, FF_MUSIC3_FROZEN_FREE_RUN"]
    fn music3_e2e_free_run_gpu() -> Result<()> {
        std::env::var("FF_Q38_GPU_WINDOW").context("GPU window not granted")?;
        let model =
            std::path::PathBuf::from(std::env::var("FF_MUSIC3_MODEL").context("model dir")?);
        let input = load_inputs()?;
        let scratch = std::env::temp_dir().join(format!("ff-m3e2e-{}", std::process::id()));
        std::fs::create_dir(&scratch)?;
        let mut margins = Vec::new();
        let (codes, latent, _features, output) = generate_inner(
            &model,
            &input.request,
            &scratch,
            None,
            None,
            Some(&mut margins),
        )?;
        let mut margins2 = Vec::new();
        let (codes2, latent2, _features2, output2) = generate_inner(
            &model,
            &input.request,
            &scratch,
            None,
            None,
            Some(&mut margins2),
        )?;
        std::fs::remove_dir_all(&scratch)?;
        ensure!(codes == codes2, "same-seed codes not bit-identical");
        ensure!(latent == latent2, "same-seed latent not bit-identical");
        ensure!(output.pcm == output2.pcm, "same-seed PCM not bit-identical");
        println!(
            "M3E2E_FREE_RUN determinism=true codes={} margins_mean={:.3e} margins_median={:.3e} margins_max={:.3e}",
            codes.len(),
            statistical_median(&margins, true),
            statistical_median(&margins, false),
            margins.iter().copied().fold(0.0f32, f32::max)
        );

        // Phase 1 always dumps the engine draws for the definition arms;
        // phase 2 scores when the drawn-chain freeze is present.
        if let Ok(out_dir) = std::env::var("FF_MUSIC3_E2E_DRAW_OUT") {
            use safetensors::tensor::TensorView;
            let out = std::path::PathBuf::from(out_dir);
            std::fs::create_dir_all(&out)?;
            let latent_bytes: Vec<u8> = latent.iter().flat_map(|v| v.to_le_bytes()).collect();
            let ids_bytes: Vec<u8> = input
                .request
                .prompt_ids
                .iter()
                .map(|v| i64::from(*v))
                .collect::<Vec<_>>()
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let latent_shape = {
                let spec = crate::music3::SynSpec::read(&std::path::PathBuf::from(
                    std::env::var("FF_MUSIC3_MODEL").context("model dir")?,
                ))?;
                vec![
                    1usize,
                    spec.latent_channels as usize,
                    spec.latent_length(input.request.frames)?,
                ]
            };
            let latent_view =
                TensorView::new(safetensors::Dtype::F32, latent_shape, &latent_bytes)?;
            let ids_view = TensorView::new(
                safetensors::Dtype::I64,
                vec![input.request.prompt_ids.len()],
                &ids_bytes,
            )?;
            let views: Vec<(&str, TensorView)> =
                vec![("syn_x_t_000", latent_view), ("ar_prompt_ids", ids_view)];
            safetensors::serialize_to_file(views, None, &out.join("draw.safetensors")).map_err(
                |e: safetensors::SafeTensorError| anyhow::anyhow!("serialize draws: {e}"),
            )?;
            std::fs::write(
                out.join("CODES.json"),
                serde_json::to_string(&codes)? + "\n",
            )?;
            println!("M3E2E_DRAW_OUT dumped to {}", out.display());
        }
        let frozen: serde_json::Value = match std::env::var("FF_MUSIC3_FROZEN_FREE_RUN") {
            Ok(path) => serde_json::from_slice(&std::fs::read(path)?)?,
            Err(_) => {
                println!("M3E2E_DRAW_AUDIO phase=dump (no drawn-chain freeze set)");
                return Ok(());
            }
        };
        let arm_file = std::path::PathBuf::from(
            std::env::var("FF_MUSIC3_E2E_DRAW_ARM").context("drawn-chain arm capture")?,
        );
        let arm_bytes = std::fs::read(&arm_file)?;
        let view = SafeTensors::deserialize(&arm_bytes)?;
        let want = tensor_f32(&view, "chain_audio")?;
        let got = &output.pcm;
        let c = &frozen["cells"]["final_audio"]["bound"];
        let bound = (
            c["max"].as_f64().context("audio bound max")?,
            c["rmse"].as_f64().context("audio bound rmse")?,
        );
        let max_abs = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs() as f64)
            .fold(0.0, f64::max);
        let rmse = (got
            .iter()
            .zip(&want)
            .map(|(a, b)| (*a as f64 - *b as f64) * (*a as f64 - *b as f64))
            .sum::<f64>()
            / got.len() as f64)
            .sqrt();
        println!(
            "M3E2E_DRAW_AUDIO max_abs={max_abs:.6e} (bound {:.6e}) rmse={rmse:.6e} (bound {:.6e})",
            bound.0, bound.1
        );
        ensure!(
            max_abs <= bound.0 && rmse <= bound.1,
            "free-running PCM exceeds the drawn-chain cell"
        );

        // Zero-condition control on the synthesis stage with the drawn
        // latent as the stage input.
        let device = Device::new(0)?;
        let spec = crate::music3::SynSpec::read(&model)?;
        let length = spec.latent_length(25)?;
        let total: usize = spec.upsampling.iter().map(|r| *r as usize).product();
        let mut engine = Music3Syn::load(&model, &device, length)?;
        let mut ws = Music3Syn::workspace(&engine.spec, &device, length)?;
        let s = &device.stream;
        let zero_features = vec![half::bf16::ZERO; input.condition_input.len()];
        let d_zero = s.clone_htod(&zero_features)?;
        let d_latent = s.clone_htod(
            &latent
                .iter()
                .map(|v| half::bf16::from_f32(*v))
                .collect::<Vec<_>>(),
        )?;
        let mut audio = unsafe { s.alloc::<half::bf16>(2 * length * total)? };
        engine.synthesize(&mut ws, &d_zero, 25, &d_latent, &mut audio)?;
        let control = super::to_f32(s.clone_dtoh(&audio)?)
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs() as f64)
            .fold(0.0, f64::max);
        let control_threshold = 10.0 * bound.0;
        println!("M3E2E_DRAW_CONTROL zero_condition={control:.6e} >= {control_threshold:.6e}");
        ensure!(
            control >= control_threshold,
            "zero-condition control under 10x the drawn-chain bound"
        );
        Ok(())
    }

    /// Generated stereo output is compared with the raw planar channels after PCM16 quantization.
    #[test]
    #[ignore = "requires coordinator-granted GPU window; FF_MUSIC3_MODEL, FF_MUSIC3_E2E, FF_MUSIC3_E2E_CODES, FF_MUSIC3_CHANNEL_OUTPUT"]
    fn music3_interleaved_wav_gpu() -> Result<()> {
        std::env::var("FF_Q38_GPU_WINDOW").context("GPU window not granted")?;
        let model =
            std::path::PathBuf::from(std::env::var("FF_MUSIC3_MODEL").context("model dir")?);
        let input = load_inputs()?;
        let out_dir = std::path::PathBuf::from(
            std::env::var_os("FF_MUSIC3_CHANNEL_OUTPUT").context("channel output missing")?,
        );
        std::fs::create_dir(&out_dir)?;
        let scratch = std::env::temp_dir().join(format!("ff-m3channels-{}", std::process::id()));
        std::fs::create_dir(&scratch)?;
        let (_codes, _latent, _features, output) = generate_inner(
            &model,
            &input.request,
            &scratch,
            Some(&input.codes),
            Some(&input.initial),
            None,
        )?;
        std::fs::remove_dir_all(&scratch)?;
        let spec = crate::music3::SynSpec::read(&model)?;
        let pcm = output.interleaved()?;
        crate::media::write_wav(
            std::fs::File::create(out_dir.join("stereo.wav"))?,
            spec.output_rate as usize,
            2,
            &pcm,
        )?;
        let planar: Vec<u8> = output
            .pcm
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        std::fs::write(out_dir.join("planar.f32"), planar)?;
        println!(
            "MUSIC3_CHANNEL_WAV path={} frames={}",
            out_dir.join("stereo.wav").display(),
            output.pcm.len() / 2
        );
        Ok(())
    }

    fn statistical_median(values: &[f32], mean: bool) -> f32 {
        if values.is_empty() {
            return 0.0;
        }
        if mean {
            return values.iter().sum::<f32>() / values.len() as f32;
        }
        let mut sorted = values.to_vec();
        sorted.sort_by(f32::total_cmp);
        sorted[sorted.len() / 2]
    }
}

#[cfg(feature = "cuda")]
mod pair_flow {
    use super::super::Device;
    use super::super::engine_music3_syn::Music3Syn;
    use anyhow::{Context, Result, ensure};
    use safetensors::SafeTensors;

    fn tensor_f32<'a>(view: &'a SafeTensors<'a>, name: &str) -> Result<Vec<f32>> {
        let t = view
            .tensor(name)
            .with_context(|| format!("tensor {name}"))?;
        let bytes = t.data();
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Pair flow, teacher-forced: one batched call on captured x_t/cond must
    /// reproduce both captured branch velocities within the BF16 frozen cells.
    #[test]
    #[ignore = "requires coordinator-granted GPU window; FF_MUSIC3_MODEL, FF_MUSIC3_CAPTURE, FF_MUSIC3_FROZEN"]
    fn music3_syn_pair_flow_gpu() -> Result<()> {
        std::env::var("FF_Q38_GPU_WINDOW").context("GPU window not granted")?;
        let device = Device::new(0)?;
        let mut engine = Music3Syn::load(
            &std::path::PathBuf::from(std::env::var("FF_MUSIC3_MODEL")?),
            &device,
            86,
        )?;
        // max_length above the capture length: the pair windows must
        // rotate on their own rows, not the packed-table positions.
        let mut workspace = Music3Syn::workspace(&engine.spec, &device, 120)?;
        let capture_bytes = std::fs::read(std::path::PathBuf::from(std::env::var(
            "FF_MUSIC3_CAPTURE",
        )?))?;
        let view = SafeTensors::deserialize(&capture_bytes)?;
        let frozen: serde_json::Value = serde_json::from_slice(&std::fs::read(
            std::path::PathBuf::from(std::env::var("FF_MUSIC3_FROZEN")?),
        )?)?;
        let bound_c = frozen["cells"]["flow_velocity_cond"]["bound"]
            .as_f64()
            .context("pair cond bound missing")?;
        let bound_u = frozen["cells"]["flow_velocity_uncond"]["bound"]
            .as_f64()
            .context("pair uncond bound missing")?;
        let s = engine.stream.clone();
        let channels = engine.spec.in_channels as usize;
        let cond_dim = engine.spec.cond_out as usize;
        let length = engine.spec.latent_length(25)?;
        let timesteps = tensor_f32(&view, "syn_timesteps")?;

        // Pair call on step 0 inputs: x_t_000 + cond_000, t = timesteps[0].
        let x_t = super::tensor_bf16(&view, "syn_x_t_000")?;
        let cond = super::tensor_bf16(&view, "syn_cond_000")?;
        let d_x = s.clone_htod(&x_t)?;
        let d_cond = s.clone_htod(&cond)?;
        let want_c = tensor_f32(&view, "syn_velocity_000")?;
        let want_u = tensor_f32(&view, "syn_velocity_001")?;
        s.memcpy_dtod(&d_x, &mut workspace.x.slice_mut(0..channels * length))?;
        s.memcpy_dtod(&d_cond, &mut workspace.cond.slice_mut(0..length * cond_dim))?;
        engine.flow_velocity_pair(&mut workspace, timesteps[0], length)?;
        let got_c = super::to_f32(s.clone_dtoh(&workspace.pair_v_c.slice(0..channels * length))?);
        let got_u = super::to_f32(s.clone_dtoh(&workspace.pair_v_u.slice(0..channels * length))?);
        let dc = got_c
            .iter()
            .zip(&want_c)
            .map(|(a, b)| (a - b).abs() as f64)
            .fold(0.0, f64::max);
        let du = got_u
            .iter()
            .zip(&want_u)
            .map(|(a, b)| (a - b).abs() as f64)
            .fold(0.0, f64::max);
        println!(
            "PAIR_FLOW cond max_abs={dc:.6e} (bound {bound_c:.6e}) uncond max_abs={du:.6e} (bound {bound_u:.6e})"
        );
        ensure!(
            dc <= bound_c,
            "pair cond velocity exceeds the FF_MUSIC3_FROZEN cell"
        );
        ensure!(
            du <= bound_u,
            "pair uncond velocity exceeds the FF_MUSIC3_FROZEN cell"
        );
        Ok(())
    }
}
