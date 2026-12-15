use super::*;

#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
#[test]
#[ignore = "GPU window and published Clover checkpoint"]
fn clover_canvas_logits_readback_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;

    fn state(runtime: &Runtime) -> &CloverState {
        match &runtime.program {
            Program::Clover(state) => state,
            Program::Gemma(_) => panic!("expected Clover"),
        }
    }
    fn state_mut(runtime: &mut Runtime) -> &mut CloverState {
        match &mut runtime.program {
            Program::Clover(state) => state,
            Program::Gemma(_) => panic!("expected Clover"),
        }
    }
    let directory =
        std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let settings = Settings {
        tree_builder: crate::backend::TreeBuilder::Waves,
        spec_budget: crate::backend::SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        prefix_cache: false,
        kv_format: crate::generate::kv::KvFormat::Bf16,
        device_budget_gib: Some(14),
        runtime_dir: Some(std::path::PathBuf::from(
            std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
        )),
    };
    let mut engine = Engine::load(&directory, 0, 97, None, settings)?;
    ensure!(engine.check_logits().is_err(), "reset logits accepted");
    engine.generation_request(64, false, false)?;
    engine.diffusion_encoder_chunk(&[17; 32])?;
    ensure!(engine.check_logits().is_err(), "state-only logits accepted");
    let s = engine.device.stream.clone();
    let width = engine.model_spec.vocab as usize;
    s.memcpy_htod(
        &vec![bf16::from_f32(f32::NAN); width],
        &mut engine.work.logits,
    )?;
    state_mut(engine.diffusion.as_mut().unwrap())
        .sampler
        .begin_block()?;
    engine.canvas_forward()?;
    engine.check_logits()?;
    let raw = &mut state_mut(engine.diffusion.as_mut().unwrap()).forward.logits;
    s.memcpy_htod(&[bf16::from_f32(-42.0)], &mut raw.slice_mut(17..18))?;
    s.memcpy_htod(
        &[bf16::from_f32(42.0)],
        &mut raw.slice_mut(31 * width + 17..31 * width + 18),
    )?;
    let expected = s.clone_dtoh(
        &state(engine.diffusion.as_ref().unwrap())
            .forward
            .logits
            .slice(31 * width..32 * width),
    )?;
    let actual = engine.decode_logits()?;
    ensure!(
        actual.len() == width
            && actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_f32().to_bits()),
        "canvas readback differs from raw final preview row"
    );
    let mut sample = engine.sample_buffer(1)?;
    engine.copy_logits(&mut sample, 0)?;
    ensure!(s.clone_dtoh(&sample.0)? == expected, "canvas copy differs");
    let runtime = state_mut(engine.diffusion.as_mut().unwrap());
    runtime.sampler.apply_history(&mut runtime.logits)?;
    let mask = 31 * width + 151669;
    ensure!(
        s.clone_dtoh(&runtime.logits.slice(mask..mask + 1))?[0] == f32::NEG_INFINITY,
        "mask infinity control absent"
    );
    engine.check_logits()?;
    engine.diffusion_encoder_chunk(&[17; 32])?;
    engine.check_logits()?;
    let runtime = engine.diffusion.as_mut().unwrap();
    runtime.pending.extend([17, 19]);
    runtime.terminal = true;
    ensure!(engine.decode(false, None)? == 17, "first queued token");
    ensure!(engine.decode(false, None)? == 19, "last queued token");
    engine.check_logits()?;
    s.memcpy_htod(
        &[bf16::from_f32(f32::NAN)],
        &mut state_mut(engine.diffusion.as_mut().unwrap())
            .forward
            .logits
            .slice_mut(31 * width + 17..31 * width + 18),
    )?;
    ensure!(engine.check_logits().is_err(), "raw NaN control accepted");
    engine.reset()?;
    ensure!(
        engine.decode_logits().is_err() && engine.copy_logits(&mut sample, 0).is_err(),
        "reset preserved stale canvas logits"
    );
    println!(
        "CLOVER_SERVING_LOGITS PASS raw_row_bits_exact=true copy_bits_exact=true stale_work_ignored=true masked_fp32_ignored=true state_only_and_queue_preserved=true raw_nan_rejected=true reset_invalid=true"
    );
    Ok(())
}

#[cfg(test)]
#[test]
fn diffusion_resident_cohort_skips_route_ids() -> Result<()> {
    ensure!(!layer_needs_route_ids(&[0, 3, 7]));
    ensure!(layer_needs_route_ids(&[0, HOST_MARK]));
    ensure!(layer_needs_route_ids(&[DISK_MARK]));
    let tiers = [0u32, HOST_MARK, DISK_MARK | 1, HOST_MARK | 4];
    let selected = staged_expert_ids(&tiers, &[2, 1, 9])?;
    ensure!(selected == [1_usize, 2]);
    let host_only = staged_expert_ids(&tiers, &[3])?;
    ensure!(host_only == [3_usize]);
    let resident_only = staged_expert_ids(&tiers, &[0])?;
    ensure!(resident_only.is_empty());
    let err = staged_expert_ids(&tiers, &[-1])
        .err()
        .context("negative id accepted")?;
    ensure!(format!("{err:#}").contains("tiered route id negative"));
    Ok(())
}

#[test]
fn diffusion_gemma_rejects_fp16_stored_half_arch() -> Result<()> {
    use crate::backend::setup::DeviceArchitecture;
    let arch = DeviceArchitecture::Cuda(75);
    let err = load::check_diffusion_gemma_arch(&arch)
        .expect_err("sm75 must be rejected for DiffusionGemma");
    let msg = format!("{err:#}");
    ensure!(
        msg.contains("DiffusionGemma") && msg.contains(&arch.to_string()),
        "unexpected DiffusionGemma arch error: {msg}"
    );
    load::check_diffusion_gemma_arch(&DeviceArchitecture::Cuda(80))?;
    load::check_diffusion_gemma_arch(&DeviceArchitecture::Cuda(89))?;
    load::check_diffusion_gemma_arch(&DeviceArchitecture::Hip("gfx1100".into()))?;
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
mod ops;
