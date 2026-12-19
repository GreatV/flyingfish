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

#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
#[test]
#[ignore = "GPU window; published Clover checkpoint and L6b_512 prompt file"]
fn clover_residency_bitwise_equality_gpu() -> Result<()> {
    use crate::backend::gpu::engine::models::diffusion::block::MoeOutputTap;
    use crate::backend::gpu::weights::CohortTestMode;
    use sha2::{Digest, Sha256};

    crate::test_support::gpu_window("GPU window required")?;
    let directory =
        std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let runtime_dir = std::path::PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
    );
    let prompt_path = std::path::PathBuf::from(
        std::env::var_os("FF_CLOVER_PROMPT_FILE").context("FF_CLOVER_PROMPT_FILE missing")?,
    );
    let prompt_json: serde_json::Value = serde_json::from_slice(&std::fs::read(&prompt_path)?)?;
    let prompt_ids: Vec<u32> = prompt_json["input_ids"]
        .as_array()
        .context("Runner FAIL prompt JSON missing input_ids array")?
        .iter()
        .map(|v| {
            v.as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .context("Runner FAIL invalid prompt token id")
        })
        .collect::<Result<_>>()?;
    ensure!(
        prompt_ids.len() == 512,
        "Runner FAIL expected 512-token L6b_512 prompt, got {}",
        prompt_ids.len()
    );

    let run_arm = |mode: CohortTestMode,
                   budget_gib: Option<u64>,
                   check_tiers: bool,
                   max_new: usize|
     -> Result<(Vec<u32>, MoeOutputTap)> {
        let settings = Settings {
            tree_builder: crate::backend::TreeBuilder::Waves,
            spec_budget: crate::backend::SpecBudget::Chain,
            spec_graph: false,
            draft_model: None,
            prefix_cache: false,
            kv_format: crate::generate::kv::KvFormat::Bf16,
            device_budget_gib: budget_gib,
            runtime_dir: Some(runtime_dir.clone()),
        };
        let mut engine = Engine::load(&directory, 0, 2048, None, settings)?;
        {
            let Program::Clover(state) = &mut engine
                .diffusion
                .as_mut()
                .context("Clover runtime missing")?
                .program
            else {
                anyhow::bail!("Runner FAIL expected Clover model");
            };
            if check_tiers {
                state.forward.verify_tiers(&engine.device)?;
            }
            state.forward.set_cohort_test_mode(mode);
            state.forward.set_moe_tap(Some(MoeOutputTap::new()));
        }
        engine.generation_request(max_new, false, false)?;
        let first = engine.prefill(&prompt_ids, None)?;
        let mut ids = Vec::with_capacity(max_new);
        ids.push(first);
        let eos = engine.model_spec.eos.clone();
        while ids.len() < max_new && !eos.contains(ids.last().unwrap()) {
            let next = engine.decode(false, None)?;
            ids.push(next);
            if engine
                .diffusion
                .as_ref()
                .is_some_and(|r| r.terminal && r.pending.is_empty())
            {
                break;
            }
        }
        let Program::Clover(state) = &mut engine
            .diffusion
            .as_mut()
            .context("Clover runtime missing")?
            .program
        else {
            unreachable!();
        };
        let tap = state
            .forward
            .take_moe_tap()
            .context("Runner FAIL MoE output tap missing")?;
        Ok((ids, tap))
    };

    let (static_ids, static_tap) = run_arm(CohortTestMode::Static, None, false, 256)?;
    let (dyn_ids, dyn_tap) = run_arm(CohortTestMode::Dynamic, None, true, 256)?;
    let (ovf_ids, ovf_tap) = run_arm(CohortTestMode::Dynamic, Some(14), true, 256)?;

    ensure!(
        static_ids.len() == 256 && dyn_ids.len() == 256 && ovf_ids.len() == 256,
        "Runner FAIL expected 256 generated tokens, got static={} dyn={} ovf14g={}",
        static_ids.len(),
        dyn_ids.len(),
        ovf_ids.len()
    );
    ensure!(
        static_tap.block_idx == 7 && dyn_tap.block_idx == 7 && ovf_tap.block_idx == 7,
        "Runner FAIL expected 8 decode blocks (0..=7), got static={} dyn={} ovf14g={}",
        static_tap.block_idx + 1,
        dyn_tap.block_idx + 1,
        ovf_tap.block_idx + 1
    );
    ensure!(
        static_tap.layer_digests.len() == dyn_tap.layer_digests.len()
            && static_tap.layer_digests.len() == ovf_tap.layer_digests.len()
            && !static_tap.layer_digests.is_empty(),
        "Clover DEFECT layer-step count mismatch static={} dyn={} ovf14g={}",
        static_tap.layer_digests.len(),
        dyn_tap.layer_digests.len(),
        ovf_tap.layer_digests.len()
    );
    let compare_tap = |cand: &MoeOutputTap| -> Result<(usize, u64)> {
        let d_mis = static_tap
            .layer_digests
            .iter()
            .zip(&cand.layer_digests)
            .filter(|(a, b)| a != b)
            .count();
        let mut b_diff = 0u64;
        for (a, b) in static_tap.block_first_raw.iter().zip(&cand.block_first_raw) {
            ensure!(
                a.len() == b.len(),
                "Clover DEFECT raw tensor length mismatch"
            );
            b_diff += a.iter().zip(b).filter(|(x, y)| x != y).count() as u64;
        }
        Ok((d_mis, b_diff))
    };
    let (digest_mismatches, first_raw_bit_diffs) = compare_tap(&dyn_tap)?;
    let (ovf_digest_mismatches, ovf_raw_bit_diffs) = compare_tap(&ovf_tap)?;
    let id_mismatches = static_ids
        .iter()
        .zip(&dyn_ids)
        .filter(|(a, b)| a != b)
        .count();
    let ovf_id_mismatches = static_ids
        .iter()
        .zip(&ovf_ids)
        .filter(|(a, b)| a != b)
        .count();

    let mut margins = dyn_tap.accepted_margins.clone();
    ensure!(
        margins.len() == 256 && margins.iter().all(|m| m.is_finite()),
        "Runner FAIL accepted margin count/finiteness len={}",
        margins.len()
    );
    margins.sort_by(f32::total_cmp);
    let min_margin = margins[0];
    let p10_margin = margins[margins.len() / 10];
    let med_margin = margins[margins.len() / 2];

    let csv: String = dyn_ids
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let csv_sha = format!("{:x}", Sha256::digest(csv.as_bytes()));

    // Planted discriminating control: swapping two admitted experts' slot mapping must fail tensor check.
    let (_ctrl_ids, ctrl_tap) = run_arm(CohortTestMode::SwapFirstTwoAdmits, None, false, 32)?;
    let ctrl_len = ctrl_tap
        .layer_digests
        .len()
        .min(static_tap.layer_digests.len());
    let ctrl_mismatches = ctrl_tap.layer_digests[..ctrl_len]
        .iter()
        .zip(&static_tap.layer_digests[..ctrl_len])
        .filter(|(a, b)| a != b)
        .count();

    let static_h2d = static_tap.decode_counts[2] + static_tap.decode_counts[3];
    let dyn_h2d = dyn_tap.decode_counts[2] + dyn_tap.decode_counts[3];
    let ovf_h2d = ovf_tap.decode_counts[2] + ovf_tap.decode_counts[3];
    println!(
        "CLOVER_RESIDENCY_BITWISE blocks={} layer_steps={} digest_mismatches={} first_raw_tensors={} first_raw_bit_diffs={} id_mismatches={} ovf14g_digest_mismatches={} ovf14g_raw_bit_diffs={} ovf14g_id_mismatches={} csv_sha={} margin_min={:.6} margin_p10={:.6} margin_p50={:.6} static_hits={} dyn_hits={} ovf14g_hits={} static_h2d_bytes={} dyn_h2d_bytes={} dyn_disk_bytes={} ovf14g_h2d_bytes={} ovf14g_disk_bytes={} ctrl_mismatches={}",
        dyn_tap.block_idx + 1,
        dyn_tap.layer_digests.len(),
        digest_mismatches,
        dyn_tap.block_first_raw.len(),
        first_raw_bit_diffs,
        id_mismatches,
        ovf_digest_mismatches,
        ovf_raw_bit_diffs,
        ovf_id_mismatches,
        &csv_sha[..12],
        min_margin,
        p10_margin,
        med_margin,
        static_tap.decode_counts[1],
        dyn_tap.decode_counts[1],
        ovf_tap.decode_counts[1],
        static_h2d,
        dyn_h2d,
        dyn_tap.decode_counts[3],
        ovf_h2d,
        ovf_tap.decode_counts[3],
        ctrl_mismatches
    );
    ensure!(
        digest_mismatches == 0
            && first_raw_bit_diffs == 0
            && id_mismatches == 0
            && ovf_digest_mismatches == 0
            && ovf_raw_bit_diffs == 0
            && ovf_id_mismatches == 0,
        "Clover DEFECT dynamic residency diverged from static policy"
    );
    ensure!(
        ctrl_mismatches > 0,
        "Runner FAIL swapped-slot discriminating control was not detected"
    );
    ensure!(
        dyn_tap.decode_counts[1] > static_tap.decode_counts[1] * 2 && dyn_h2d * 4 < static_h2d,
        "Clover DEFECT dynamic residency did not reduce H2D as proved"
    );
    Ok(())
}

#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
#[test]
#[ignore = "GPU window and published DiffusionGemma checkpoint"]
fn gemma_fused_canvas_logits_readback_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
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
    let mut engine = Engine::load(&directory, 0, 512, None, settings)?;
    let mut sample = engine.sample_buffer(1)?;
    ensure!(
        engine.check_logits().is_err()
            && engine.decode_logits().is_err()
            && engine.copy_logits(&mut sample, 0).is_err(),
        "reset logits accepted"
    );
    engine.diffusion_encoder_chunk(&[17, 19, 23, 29])?;
    ensure!(
        engine.check_logits().is_err() && engine.copy_logits(&mut sample, 0).is_err(),
        "state-only logits accepted"
    );
    let s = engine.device.stream.clone();
    let (canvas, width) = {
        let rt = engine
            .diffusion
            .as_mut()
            .context("canvas runtime missing")?;
        let canvas = rt.canvas;
        let width = engine.model_spec.vocab as usize;
        let g = rt.gemma_mut()?;
        let ids: Vec<u32> = (0..canvas).map(|i| ((i * 17) % 1000) as u32 + 10).collect();
        s.memcpy_htod(&ids, &mut g.canvas_ids)?;
        s.memset_zeros(&mut g.soft)?;
        (canvas, width)
    };
    engine.canvas_forward_inner(true)?;
    engine.check_logits()?;
    let expected_f32 = engine.decode_logits()?;
    engine.copy_logits(&mut sample, 0)?;
    let expected_bf16 = s.clone_dtoh(&sample.0)?;
    {
        let g = engine
            .diffusion
            .as_mut()
            .context("canvas runtime missing")?
            .gemma_mut()?;
        let start = (canvas - 1) * width;
        s.memcpy_htod(
            &vec![f32::NAN; width],
            &mut g.logits.slice_mut(start..start + width),
        )?;
    }
    engine.canvas_forward_inner(false)?;
    engine.check_logits()?;
    let actual_f32 = engine.decode_logits()?;
    ensure!(
        actual_f32.len() == width
            && actual_f32
                .iter()
                .zip(&expected_f32)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
        "fused canvas decode_logits differed from unfused FP32 logits"
    );
    engine.copy_logits(&mut sample, 0)?;
    ensure!(
        s.clone_dtoh(&sample.0)? == expected_bf16,
        "fused canvas copy_logits differed from unfused BF16 head"
    );
    {
        let g = engine
            .diffusion
            .as_mut()
            .context("canvas runtime missing")?
            .gemma_mut()?;
        let start = (canvas - 1) * width;
        s.memcpy_htod(
            &[bf16::from_f32(f32::NAN)],
            &mut g.head_bf16.slice_mut(start + 17..start + 18),
        )?;
    }
    ensure!(
        engine.check_logits().is_err(),
        "corrupted BF16 head NaN accepted"
    );
    engine.reset()?;
    ensure!(
        engine.check_logits().is_err()
            && engine.decode_logits().is_err()
            && engine.copy_logits(&mut sample, 0).is_err(),
        "reset preserved stale fused canvas logits"
    );
    println!(
        "GEMMA_FUSED_LOGITS PASS fp32_bits_exact=true copy_bits_exact=true stale_fp32_ignored=true head_nan_rejected=true reset_invalid=true"
    );
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
mod ops;
