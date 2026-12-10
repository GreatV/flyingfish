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
    let ctx = crate::backend::cuda::engine::cubin::test_context(0)?;
    let s = ctx.new_stream()?;
    let module = super::super::engine::cubin::module(&ctx, "q38_common")?;
    let flat = module.load_function("transpose_bf16")?;
    let tiled = module.load_function("transpose_bf16_tile16")?;
    let mut controls = 0;
    for length in [17usize, 86] {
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
                        .launch(super::super::ops::common::flat(count))?;
                }
            }
            Ok(())
        };
        for kernel in [&flat, &tiled] {
            for graph in [false, true] {
                s.memcpy_htod(&vec![GUARD; input.len()], &mut dest)?;
                if graph {
                    super::super::moe::testing::capture(&s, || launch(kernel, false))?.launch()?;
                } else {
                    launch(kernel, false)?;
                }
                ensure!(
                    s.clone_dtoh(&dest)? == expected,
                    "raw transpose mismatch length={length} graph={graph}"
                );
            }
        }
        launch(&flat, true)?;
        ensure!(
            s.clone_dtoh(&dest)? != expected,
            "swapped-axis control escaped length={length}"
        );
        controls += 1;
        ensure!(s.clone_dtoh(&source)? == input, "input guard changed");
    }
    ensure!(controls == 2, "transpose control coverage");
    #[cfg(feature = "cuda")]
    {
        use super::super::Device;
        use super::super::engine::models::music3::syn::Music3Syn;
        use crate::backend::setup::DeviceArchitecture;
        let device = Device::new(0)?;
        let missing =
            std::env::temp_dir().join(format!("ff-music3-syn-absent-{}", std::process::id()));
        for (sm, refused) in [(75, true), (89, false)] {
            let mut d = device.clone();
            d.info.arch = DeviceArchitecture::Cuda(sm);
            let error = format!(
                "{:#}",
                Music3Syn::load(&missing, &d, 86)
                    .err()
                    .ok_or_else(|| anyhow::anyhow!("sm{sm} loaded from missing dir"))?
            );
            ensure!(
                error.contains("requires native BF16 support") == refused,
                "sm{sm}: {error}"
            );
        }
    }
    println!(
        "PASS TRANSPOSE_WORD_TILE lengths=2 stereo=true cases=8 bit_diffs=0 swapped_axes=2 guards=true"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn transpose_tile16_sm121_cubin_is_spill_free() -> anyhow::Result<()> {
    use super::super::engine::models::music3::syn::Music3Syn;
    use crate::backend::setup::DeviceArchitecture::{Cuda, Hip};
    use crate::test_support::sass::{cuobjdump_bin, function_resources, function_sass, sass_ops};
    use anyhow::{Context, ensure};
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
    let Some(bytes) = super::super::engine::cubin::bytes("q38_common", 121) else {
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
fn tensor_bf16(view: &safetensors::SafeTensors, name: &str) -> anyhow::Result<Vec<half::bf16>> {
    Ok(crate::test_support::read_f32(view, name)?
        .into_iter()
        .map(half::bf16::from_f32)
        .collect())
}

#[cfg(feature = "cuda")]
fn to_f32(values: Vec<half::bf16>) -> Vec<f32> {
    values.into_iter().map(|v| v.to_f32()).collect()
}

#[cfg(feature = "cuda")]
mod end_to_end {
    use super::super::super::Device;
    use super::super::super::engine::models::music3::syn::Music3Syn;
    use crate::numerics::verify::max_abs_rmse;
    use crate::test_support::read_f32;
    use anyhow::{Context, Result, ensure};
    use safetensors::SafeTensors;

    /// Synthesis end-to-end gate with tight intermediate stage taps (condition encoder,
    /// step-0 pair flow + Euler schedule/update, teacher-forced vocoder) and negated-initial /
    /// zero-condition controls.
    #[test]
    #[ignore = "requires coordinator-granted GPU window; FF_MUSIC3_MODEL, FF_MUSIC3_CAPTURE, FF_MUSIC3_FROZEN_SYN_OPS, FF_MUSIC3_CONDITION, FF_MUSIC3_FROZEN"]
    fn music3_syn_end_to_end_gpu() -> Result<()> {
        crate::test_support::gpu_window("GPU window not granted")?;
        let model_path = std::path::PathBuf::from(
            std::env::var("FF_MUSIC3_MODEL").context("FF_MUSIC3_MODEL missing")?,
        );
        let capture_path = std::path::PathBuf::from(
            std::env::var("FF_MUSIC3_CAPTURE").context("FF_MUSIC3_CAPTURE missing")?,
        );
        let frozen_syn_ops_path = std::path::PathBuf::from(
            std::env::var("FF_MUSIC3_FROZEN_SYN_OPS")
                .context("FF_MUSIC3_FROZEN_SYN_OPS missing")?,
        );
        let cond_path = std::path::PathBuf::from(
            std::env::var("FF_MUSIC3_CONDITION").context("FF_MUSIC3_CONDITION missing")?,
        );
        let frozen_flow_path = std::path::PathBuf::from(
            std::env::var("FF_MUSIC3_FROZEN").context("FF_MUSIC3_FROZEN missing")?,
        );
        let device = Device::new(0)?;
        let mut engine = Music3Syn::load(&model_path, &device, 86)?;
        let mut workspace = Music3Syn::workspace(&engine.spec, &device, 120)?;
        let capture_bytes = std::fs::read(capture_path)?;
        let view = SafeTensors::deserialize(&capture_bytes)?;
        let frozen: serde_json::Value =
            serde_json::from_slice(&std::fs::read(frozen_syn_ops_path)?)?;
        let length = engine.spec.latent_length(25)?;
        let channels = engine.spec.in_channels as usize;
        let cond_dim = engine.spec.cond_out as usize;
        let total: usize = engine.spec.upsampling.iter().map(|r| *r as usize).product();
        let s = engine.stream.clone();

        // Stage tap 1: condition encoder against its own frozen bound + layer-swap control.
        {
            let cond_bytes = std::fs::read(cond_path)?;
            let cond_view = SafeTensors::deserialize(&cond_bytes)?;
            let want = read_f32(&cond_view, "condition_encoder")?;
            let input = super::tensor_bf16(&cond_view, "condition_input")?;
            let bmax = frozen["cells"]["condition_encoder"]["bound"]["max"]
                .as_f64()
                .context("condition_encoder max bound")?;
            let brmse = frozen["cells"]["condition_encoder"]["bound"]["rmse"]
                .as_f64()
                .context("condition_encoder rmse bound")?;
            let d_in = s.clone_htod(&input)?;
            engine.condition_encode(&mut workspace, &d_in, 25)?;
            let got = super::to_f32(s.clone_dtoh(&workspace.cond.slice(0..length * cond_dim))?);
            let (max_abs, rmse) = max_abs_rmse("music3.syn.cond_encoder", &got, &want)?;
            ensure!(
                max_abs <= bmax && rmse <= brmse,
                "condition encoder exceeds bound: max={max_abs:e}/{bmax:e} rmse={rmse:e}/{brmse:e}"
            );
            let (layers, hidden) = (
                engine.spec.cond_layers as usize,
                engine.spec.cond_hidden as usize,
            );
            let mut swapped = input;
            for t in 0..25 {
                for h in 0..hidden {
                    swapped.swap(
                        t * layers * hidden + h,
                        t * layers * hidden + (layers - 1) * hidden + h,
                    );
                }
            }
            let d_swapped = s.clone_htod(&swapped)?;
            engine.condition_encode(&mut workspace, &d_swapped, 25)?;
            let (ctrl, _) = max_abs_rmse(
                "music3.syn.cond_ctrl",
                &super::to_f32(s.clone_dtoh(&workspace.cond.slice(0..length * cond_dim))?),
                &want,
            )?;
            ensure!(ctrl > bmax, "condition layer-swap control under bound");
            println!(
                "MUSIC3_COND_ENCODER max_abs={max_abs:.6e} (bound {bmax:.6e}) rmse={rmse:.6e} (bound {brmse:.6e}) ctrl={ctrl:.6e}"
            );
        }

        // Stage tap 2: sigma schedule (2 ULP), step-0 pair flow, and guided Euler update.
        {
            let ff: serde_json::Value = serde_json::from_slice(&std::fs::read(frozen_flow_path)?)?;
            let want_sigma = read_f32(&view, "syn_sigma_schedule")?;
            let (sigma_max, _) = max_abs_rmse(
                "music3.syn.sigma",
                &Music3Syn::sigma_schedule(30),
                &want_sigma,
            )?;
            ensure!(sigma_max <= 2.4e-7, "sigma schedule {sigma_max:e} > 2.4e-7");
            let timesteps = read_f32(&view, "syn_timesteps")?;
            let d_x = s.clone_htod(&super::tensor_bf16(&view, "syn_x_t_000")?)?;
            let d_c0 = s.clone_htod(&super::tensor_bf16(&view, "syn_cond_000")?)?;
            s.memcpy_dtod(&d_x, &mut workspace.x.slice_mut(0..channels * length))?;
            s.memcpy_dtod(&d_c0, &mut workspace.cond.slice_mut(0..length * cond_dim))?;
            engine.flow_velocity_pair(&mut workspace, timesteps[0], length)?;
            let got_c =
                super::to_f32(s.clone_dtoh(&workspace.pair_v_c.slice(0..channels * length))?);
            let got_u =
                super::to_f32(s.clone_dtoh(&workspace.pair_v_u.slice(0..channels * length))?);
            let (dc, _) = max_abs_rmse(
                "music3.syn.pair_c",
                &got_c,
                &read_f32(&view, "syn_velocity_000")?,
            )?;
            let (du, _) = max_abs_rmse(
                "music3.syn.pair_u",
                &got_u,
                &read_f32(&view, "syn_velocity_001")?,
            )?;
            let bc = ff["cells"]["flow_velocity_cond"]["bound"]
                .as_f64()
                .context("cond bound")?;
            let bu = ff["cells"]["flow_velocity_uncond"]["bound"]
                .as_f64()
                .context("uncond bound")?;
            ensure!(
                dc <= bc && du <= bu,
                "pair flow dc={dc:e}/{bc:e} du={du:e}/{bu:e}"
            );
            let mut x_step = s.clone_htod(&super::tensor_bf16(&view, "syn_x_t_000")?)?;
            let dc_t = s.clone_htod(&super::tensor_bf16(&view, "syn_velocity_cond_000")?)?;
            let du_t = s.clone_htod(&super::tensor_bf16(&view, "syn_velocity_uncond_000")?)?;
            let count = x_step.len();
            engine.guided_euler_update(
                &mut x_step,
                &dc_t,
                &du_t,
                want_sigma[1] - want_sigma[0],
                count,
            )?;
            let (de, _) = max_abs_rmse(
                "music3.syn.euler0",
                &super::to_f32(s.clone_dtoh(&x_step)?),
                &read_f32(&view, "syn_euler_x_next_000")?,
            )?;
            let be = ff["cells"]["euler_update"]["bound"]
                .as_f64()
                .context("euler bound")?;
            ensure!(de <= be, "euler step 0 {de:e} > {be:e}");
            println!(
                "MUSIC3_PAIR_FLOW cond={dc:.6e} (bound {bc:.6e}) uncond={du:.6e} (bound {bu:.6e}) sigma={sigma_max:.6e} euler0={de:.6e} (bound {be:.6e})"
            );
        }

        // Stage tap 3: teacher-forced vocoder against its own frozen bound.
        let mut audio = unsafe { s.alloc::<half::bf16>(2 * length * total)? };
        {
            let vmax = frozen["cells"]["vocoder"]["bound"]["max"]
                .as_f64()
                .context("vocoder max bound")?;
            let vrmse = frozen["cells"]["vocoder"]["bound"]["rmse"]
                .as_f64()
                .context("vocoder rmse bound")?;
            let d_lat = s.clone_htod(&super::tensor_bf16(&view, "syn_vocoder_latent")?)?;
            s.memcpy_dtod(&d_lat, &mut workspace.x.slice_mut(0..channels * length))?;
            engine.vocoder(&mut workspace, length, &mut audio)?;
            let (m, r) = max_abs_rmse(
                "music3.syn.vocoder",
                &super::to_f32(s.clone_dtoh(&audio)?),
                &read_f32(&view, "final_audio")?,
            )?;
            ensure!(
                m <= vmax && r <= vrmse,
                "vocoder exceeds bound: max={m:e}/{vmax:e} rmse={r:e}/{vrmse:e}"
            );
            println!(
                "MUSIC3_VOCODER max_abs={m:.6e} (bound {vmax:.6e}) rmse={r:.6e} (bound {vrmse:.6e})"
            );
        }

        // End-to-end free-running synthesis + negated-initial and dropped-condition controls.
        let bound_max = frozen["cells"]["final_audio"]["bound"]["max"]
            .as_f64()
            .context("final_audio max bound missing")?;
        let bound_rmse = frozen["cells"]["final_audio"]["bound"]["rmse"]
            .as_f64()
            .context("final_audio rmse bound missing")?;
        let initial = super::tensor_bf16(&view, "syn_x_t_000")?;
        let cond_input = super::tensor_bf16(&view, "condition_input")?;
        let want = read_f32(&view, "chain_audio")?;
        let d_init = s.clone_htod(&initial)?;
        let d_cond = s.clone_htod(&cond_input)?;
        engine.synthesize(&mut workspace, &d_cond, 25, &d_init, &mut audio)?;
        let got = super::to_f32(s.clone_dtoh(&audio)?);
        let (max_abs, rmse) = max_abs_rmse("music3.syn.e2e", &got, &want)?;
        println!(
            "MUSIC3_END_TO_END max_abs={max_abs:.6e} (bound {bound_max:.6e}) rmse={rmse:.6e} (bound {bound_rmse:.6e})"
        );
        ensure!(
            max_abs <= bound_max && rmse <= bound_rmse,
            "end-to-end exceeds frozen bound"
        );

        let negated: Vec<half::bf16> = initial.iter().map(|v| -v).collect();
        let d_neg = s.clone_htod(&negated)?;
        engine.synthesize(&mut workspace, &d_cond, 25, &d_neg, &mut audio)?;
        let control_audio = super::to_f32(s.clone_dtoh(&audio)?);
        ensure!(
            control_audio != got,
            "distinct inputs produced identical audio"
        );
        let (control, _) = max_abs_rmse("music3.syn.neg", &control_audio, &want)?;
        ensure!(
            control > bound_max,
            "negated-initial control did not exceed the bound"
        );
        println!(
            "MUSIC3_E2E_CONTROL negated_initial={control:.6e} ratio={:.1}",
            control / bound_max
        );

        let d_zero = s.clone_htod(&vec![half::bf16::ZERO; cond_input.len()])?;
        engine.synthesize(&mut workspace, &d_zero, 25, &d_init, &mut audio)?;
        let (dropped_err, _) = max_abs_rmse(
            "music3.syn.drop",
            &super::to_f32(s.clone_dtoh(&audio)?),
            &want,
        )?;
        let dropped_ratio = dropped_err / bound_max;
        ensure!(
            dropped_ratio >= 10.0,
            "dropped-condition control under 10x the bound"
        );
        println!("MUSIC3_E2E_CONTROL dropped_condition={dropped_err:.6e} ratio={dropped_ratio:.1}");
        println!("MUSIC3_SYN_END_TO_END PASS");
        Ok(())
    }
}

#[cfg(feature = "cuda")]
mod e2e {
    use super::super::super::Device;
    use super::super::super::engine::models::music3::generate_inner;
    use super::super::super::engine::models::music3::syn::Music3Syn;
    use crate::models::music3::Music3Request;
    use crate::numerics::verify::max_abs_rmse;
    use crate::test_support::{read_f32, read_i64};
    use anyhow::{Context, Result, ensure};
    use safetensors::SafeTensors;

    /// Free-running AR + synthesis gate with same-seed determinism, teacher-forced AR->Syn
    /// handoff tap, drawn-chain PCM scoring, and zero-condition control.
    #[test]
    #[ignore = "requires coordinator-granted GPU window; FF_MUSIC3_MODEL, FF_MUSIC3_E2E, FF_MUSIC3_E2E_CODES, FF_MUSIC3_FROZEN_E2E_HANDOFF, FF_MUSIC3_FROZEN_FREE_RUN, FF_MUSIC3_E2E_DRAW_ARM"]
    fn music3_e2e_free_run_gpu() -> Result<()> {
        crate::test_support::gpu_window("GPU window not granted")?;
        let model = std::path::PathBuf::from(
            std::env::var("FF_MUSIC3_MODEL").context("FF_MUSIC3_MODEL missing")?,
        );
        let e2e_path = std::path::PathBuf::from(
            std::env::var("FF_MUSIC3_E2E").context("FF_MUSIC3_E2E missing")?,
        );
        let codes_path = std::path::PathBuf::from(
            std::env::var("FF_MUSIC3_E2E_CODES").context("FF_MUSIC3_E2E_CODES missing")?,
        );
        let handoff_path = std::path::PathBuf::from(
            std::env::var("FF_MUSIC3_FROZEN_E2E_HANDOFF")
                .context("FF_MUSIC3_FROZEN_E2E_HANDOFF missing")?,
        );
        let frozen_path = std::path::PathBuf::from(
            std::env::var("FF_MUSIC3_FROZEN_FREE_RUN")
                .context("FF_MUSIC3_FROZEN_FREE_RUN missing")?,
        );
        let arm_path = std::path::PathBuf::from(
            std::env::var("FF_MUSIC3_E2E_DRAW_ARM").context("FF_MUSIC3_E2E_DRAW_ARM missing")?,
        );
        let capture_bytes = std::fs::read(e2e_path)?;
        let view = SafeTensors::deserialize(&capture_bytes)?;
        let ids: Vec<u32> = read_i64(&view, "ar_prompt_ids")?
            .into_iter()
            .map(u32::try_from)
            .collect::<std::result::Result<_, _>>()?;
        let condition_input = read_f32(&view, "condition_input")?;
        let request = Music3Request {
            prompt_ids: ids,
            frames: 25,
            seed: 7,
            device: 0,
        };
        let scratch = std::env::temp_dir().join(format!("ff-m3e2e-{}", std::process::id()));
        std::fs::create_dir(&scratch)?;
        {
            let codes: Vec<u32> = serde_json::from_str(&std::fs::read_to_string(codes_path)?)?;
            let initial = read_f32(&view, "syn_x_t_000")?;
            let hf: serde_json::Value = serde_json::from_slice(&std::fs::read(handoff_path)?)?;
            let c = &hf["cells"]["condition_input"]["bound"];
            let (bmax, brmse) = (
                c["max"].as_f64().context("bound max")?,
                c["rmse"].as_f64().context("bound rmse")?,
            );
            let (_, _, features, _) = generate_inner(
                &model,
                &request,
                &scratch,
                Some(&codes),
                Some(&initial),
                None,
            )?;
            let (m, r) = max_abs_rmse("music3.e2e.handoff", &features, &condition_input)?;
            ensure!(
                m <= bmax && r <= brmse,
                "AR feature handoff {m:e}/{bmax:e} {r:e}/{brmse:e}"
            );
        }
        let mut margins = Vec::new();
        let (codes, latent, _features, output) =
            generate_inner(&model, &request, &scratch, None, None, Some(&mut margins))?;
        let mut margins2 = Vec::new();
        let (codes2, latent2, _features2, output2) =
            generate_inner(&model, &request, &scratch, None, None, Some(&mut margins2))?;
        std::fs::remove_dir_all(&scratch)?;
        ensure!(codes == codes2, "same-seed codes not bit-identical");
        ensure!(latent == latent2, "same-seed latent not bit-identical");
        ensure!(output.pcm == output2.pcm, "same-seed PCM not bit-identical");
        println!(
            "M3E2E_FREE_RUN determinism=true codes={} margins_max={:.3e}",
            codes.len(),
            margins.iter().copied().fold(0.0f32, f32::max)
        );
        let frozen: serde_json::Value = serde_json::from_slice(&std::fs::read(frozen_path)?)?;
        let arm_bytes = std::fs::read(arm_path)?;
        let want = read_f32(&SafeTensors::deserialize(&arm_bytes)?, "chain_audio")?;
        let c = &frozen["cells"]["final_audio"]["bound"];
        let (bmax, brmse) = (
            c["max"].as_f64().context("audio bound max")?,
            c["rmse"].as_f64().context("audio bound rmse")?,
        );
        let (max_abs, rmse) = max_abs_rmse("music3.e2e.pcm", &output.pcm, &want)?;
        println!(
            "M3E2E_DRAW_AUDIO max_abs={max_abs:.6e} (bound {bmax:.6e}) rmse={rmse:.6e} (bound {brmse:.6e})"
        );
        ensure!(
            max_abs <= bmax && rmse <= brmse,
            "free-running PCM exceeds drawn-chain cell"
        );

        let device = Device::new(0)?;
        let spec = crate::models::music3::SynSpec::read(&model)?;
        let length = spec.latent_length(25)?;
        let total: usize = spec.upsampling.iter().map(|r| *r as usize).product();
        let mut engine = Music3Syn::load(&model, &device, length)?;
        let mut ws = Music3Syn::workspace(&engine.spec, &device, length)?;
        let s = &device.stream;
        let d_zero = s.clone_htod(&vec![half::bf16::ZERO; condition_input.len()])?;
        let d_latent = s.clone_htod(
            &latent
                .iter()
                .map(|v| half::bf16::from_f32(*v))
                .collect::<Vec<_>>(),
        )?;
        let mut audio = unsafe { s.alloc::<half::bf16>(2 * length * total)? };
        engine.synthesize(&mut ws, &d_zero, 25, &d_latent, &mut audio)?;
        let (control, _) = max_abs_rmse(
            "music3.e2e.zero_cond",
            &super::to_f32(s.clone_dtoh(&audio)?),
            &want,
        )?;
        ensure!(
            control >= 10.0 * bmax,
            "zero-condition control {control:.6e} under 10x drawn-chain bound"
        );
        Ok(())
    }
}
