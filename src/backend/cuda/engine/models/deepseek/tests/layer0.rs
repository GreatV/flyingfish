use super::*;

const ADMIT_PREFILL: usize = 536;
const ADMIT_STEPS: usize = 64;
const ADMIT_DOMAIN2_SHA: &str = "a644644c43749c97f885e84c72e13fab789e047892cd7b8953d33bbd1285b79a";
const ADMIT_F6_SHA: &str = "415cef2b082e6799de008c505e282a8b253984330a244fa4e74e736377908eba";

fn admit_d1_tokens(path: &std::path::Path, sha: &str) -> Result<Vec<u32>> {
    use sha2::{Digest, Sha256};
    let bytes = std::fs::read(path)?;
    ensure!(
        format!("{:x}", Sha256::digest(&bytes)) == sha,
        "Runner FAIL frozen token integrity"
    );
    let ids: Vec<u32> = serde_json::from_slice(&bytes)?;
    ensure!(
        ids.len() == ADMIT_PREFILL + ADMIT_STEPS && ids.iter().all(|&id| id < 129280),
        "Runner FAIL census token shape len={}",
        ids.len()
    );
    Ok(ids)
}

fn verify_admit_budget(
    geometry: &crate::experts::catalogue::ExpertGeometry,
    format: crate::model_spec::ExpertFormat,
    budget: &crate::experts::plan::Capacity,
    tiered: bool,
) -> Result<()> {
    let expected_slot_bytes =
        crate::experts::catalogue::ExpertLayout::new(format, geometry)?.slot_bytes();
    let total_experts = u64::from(geometry.layers) * u64::from(geometry.experts);
    let resident_and_host = u64::from(budget.slots_total()) + u64::from(budget.host_blocks);
    ensure!(
        geometry.layers == 40
            && geometry.experts == 384
            && geometry.top_k == 6
            && tiered
            && budget.slot_bytes() == expected_slot_bytes
            && budget.slots_per_layer.len() == geometry.layers as usize
            && budget
                .slots_per_layer
                .iter()
                .all(|&s| s <= geometry.experts)
            && budget.slots_per_layer.contains(&0)
            && budget.prefill_staging_slots > 0
            && budget.host_blocks > 0
            && budget.spare_blocks >= 1
            && !budget.host_backed(geometry)
            && resident_and_host < total_experts,
        "Runner FAIL live budget host_blocks={} gpu_slots={} spare={} pool={} pinned={} slot_bytes={} total_experts={total_experts}",
        budget.host_blocks,
        budget.slots_total(),
        budget.spare_blocks,
        budget.prefill_staging_slots,
        budget.pinned,
        budget.slot_bytes()
    );
    Ok(())
}

fn verify_admit_replay(
    geometry: &crate::experts::catalogue::ExpertGeometry,
    budget: &crate::experts::plan::Capacity,
    replay: &crate::experts::runtime::AdmitReplay,
    live_copies: u64,
    off_copies: u64,
    decode_steps: usize,
) -> Result<()> {
    ensure!(
        off_copies == 0,
        "DEFECT host admission ran with the test switch off: copies={off_copies}"
    );
    let expected_choices =
        u64::try_from(decode_steps)? * u64::from(geometry.layers) * u64::from(geometry.top_k);
    ensure!(
        replay.gpu_hits + replay.host_hits + replay.file_hits == expected_choices,
        "DEFECT admit replay tier sum {} != expected {expected_choices}",
        replay.gpu_hits + replay.host_hits + replay.file_hits
    );
    ensure!(
        replay.admissions > 0,
        "Runner FAIL sensed budget produced zero decode admissions"
    );
    ensure!(
        live_copies == replay.admissions,
        "DEFECT live admissions {live_copies} != plan replay {}",
        replay.admissions
    );
    ensure!(
        replay.copy_bytes == replay.admissions * budget.slot_bytes()
            && replay.file_bytes == replay.file_hits * budget.slot_bytes()
            && replay.file_hits <= replay.id_file,
        "DEFECT admit replay accounting copy_bytes={} file_bytes={} file_hits={} id_file={}",
        replay.copy_bytes,
        replay.file_bytes,
        replay.file_hits,
        replay.id_file
    );
    Ok(())
}

fn admit_d1_engine() -> Result<Engine> {
    ensure!(
        std::env::var("FF_DS41_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
    let model = PathBuf::from(std::env::var_os("F3_MODEL").context("F3_MODEL missing")?);
    let settings = crate::backend::Settings {
        tree_builder: crate::backend::TreeBuilder::Waves,
        spec_budget: crate::backend::SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::generate::kv::KvFormat::Bf16,
        runtime_dir: Some(PathBuf::from(
            std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("runtime missing")?,
        )),
    };
    crate::experts::plan::FORCED_WAVES.set(None);
    let engine = Engine::load(&model, 0, 640, None, settings)?;
    let geometry = crate::experts::catalogue::ExpertGeometry::from_model(&engine.model_spec)?;
    let budget = engine
        .moe_slots
        .as_ref()
        .context("native slots missing")?
        .budget();
    ensure!(
        engine.config.num_hidden_layers == 40 && engine.config.vocab_size == 129280,
        "Runner FAIL model shape layers={} vocab={}",
        engine.config.num_hidden_layers,
        engine.config.vocab_size
    );
    let format = engine
        .model_spec
        .expert_format
        .context("expert format missing")?;
    verify_admit_budget(
        &geometry,
        format,
        budget,
        engine.deepseek_ffn.as_ref().is_some_and(|ffn| ffn.tiered),
    )?;
    Ok(engine)
}

use crate::test_support::admit_logit_bits;

use crate::test_support::admit_same_bits;

fn admit_d1_prompt(engine: &mut Engine, tokens: &[u32], prompt: &str) -> Result<()> {
    let geometry = crate::experts::catalogue::ExpertGeometry::from_model(&engine.model_spec)?;
    let budget = engine
        .moe_slots
        .as_ref()
        .context("native slots missing")?
        .budget()
        .clone();
    engine.reset()?;
    engine
        .moe_slots
        .as_mut()
        .context("native slots missing")?
        .set_host_admit(false);
    engine.prefill(&tokens[..ADMIT_PREFILL], None)?;
    let mut off = Vec::with_capacity(ADMIT_STEPS + 1);
    off.push(admit_logit_bits(engine)?);
    for step in 0..ADMIT_STEPS {
        engine.set_token(tokens[ADMIT_PREFILL + step])?;
        engine.decode(false, None)?;
        off.push(admit_logit_bits(engine)?);
        if (step + 1).is_multiple_of(16) {
            println!("ADMIT_ON_MISS prompt={prompt} phase=off step={}", step + 1);
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
    }
    let off_copies = engine
        .moe_slots
        .as_ref()
        .context("native slots missing")?
        .admit_copies();
    ensure!(
        off_copies == 0,
        "DEFECT host admission ran with the test switch off"
    );
    engine.reset()?;
    {
        let slots = engine.moe_slots.as_mut().context("native slots missing")?;
        slots.set_host_admit(true);
        slots.arm_route_tape();
    }
    engine.prefill(&tokens[..ADMIT_PREFILL], None)?;
    admit_same_bits(0, &off[0], &admit_logit_bits(engine)?)?;
    for step in 0..ADMIT_STEPS {
        engine.set_token(tokens[ADMIT_PREFILL + step])?;
        engine.decode(false, None)?;
        admit_same_bits(step + 1, &off[step + 1], &admit_logit_bits(engine)?)?;
        if (step + 1).is_multiple_of(16) {
            println!("ADMIT_ON_MISS prompt={prompt} phase=on step={}", step + 1);
            let _ = std::io::Write::flush(&mut std::io::stdout());
        }
    }
    let tape = engine
        .moe_slots
        .as_mut()
        .context("native slots missing")?
        .take_route_tape();
    let grouped = crate::backend::cuda::engine::moe::group_route_stamps(
        &tape,
        geometry.layers,
        geometry.experts,
        geometry.top_k,
    )?;
    ensure!(
        grouped.len() == ADMIT_PREFILL + ADMIT_STEPS,
        "Runner FAIL route tape tokens {}",
        grouped.len()
    );
    let replay = crate::experts::runtime::replay_admit_on_miss(
        &geometry,
        &budget,
        &grouped[..ADMIT_PREFILL],
        &grouped[ADMIT_PREFILL..],
    )?;
    let copies = engine
        .moe_slots
        .as_ref()
        .context("native slots missing")?
        .admit_copies();
    verify_admit_replay(&geometry, &budget, &replay, copies, off_copies, ADMIT_STEPS)?;
    println!(
        "PASS ADMIT_ON_MISS prompt={prompt} host_blocks={} gpu_slots={} gpu={} host={} file={} admissions={} copy_bytes={} file_bytes={} file_per_token={} max_layer_admits={} live_copies={copies}",
        budget.host_blocks,
        budget.slots_total(),
        replay.gpu_hits,
        replay.host_hits,
        replay.file_hits,
        replay.admissions,
        replay.copy_bytes,
        replay.file_bytes,
        replay.file_per_token,
        replay.max_layer_admits,
    );
    Ok(())
}

#[test]
fn deepseek_admit_verifier_derives_expectations_from_sensed_budget() -> Result<()> {
    use crate::experts::{
        catalogue::{ExpertGeometry, ExpertLayout},
        plan::Capacity,
        runtime::replay_admit_on_miss,
    };
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 40,
        experts: 384,
        top_k: 6,
        hidden: 6144,
        intermediate: 2048,
    };
    let format = crate::model_spec::ExpertFormat::Fp4E2m1Block {
        block: [1, 32],
        scale_dtype: safetensors::Dtype::F8_E8M0,
    };
    let layout = ExpertLayout::new(format, &geometry)?;
    // Non-4090 sensed budget (e.g. 1280 GPU slots across 20 layers + 1024 host blocks).
    let mut slots_per_layer = vec![0u32; 40];
    for s in slots_per_layer.iter_mut().take(20) {
        *s = 64;
    }
    let sensed = Capacity {
        layout: layout.clone(),
        span_rows: 16,
        wave_rows: 16,
        device_expert_bytes: 1280 * layout.slot_bytes(),
        peer_expert_bytes: 0,
        host_expert_bytes: 1024 * layout.slot_bytes(),
        gpu0_layers: 40,
        slots_per_layer,
        host_blocks: 1024,
        spare_blocks: 6,
        disk_bytes: 0,
        worker_count: 8,
        disk_workers: 4,
        prefill_staging_slots: 32,
        pinned: false,
    };
    verify_admit_budget(&geometry, format, &sensed, true)?;
    let make_step = |experts: [u32; 6]| -> Vec<(u32, u32)> {
        (0..40u32)
            .flat_map(|layer| experts.into_iter().map(move |e| (layer, e)))
            .collect()
    };
    // Prefill favours experts 200..205 over initial id-ordered host experts (64..89 / 0..25).
    let prefill = vec![make_step([200, 201, 202, 203, 204, 205]); 4];
    let decode = vec![make_step([200, 201, 202, 203, 204, 205]); 2];
    let replay = replay_admit_on_miss(&geometry, &sensed, &prefill, &decode)?;
    // Only the 20 streamed layers (slots_per_layer == 0) admit (20 * 6 = 120); the 20 partially resident layers admit 0.
    ensure!(
        replay.admissions == 20 * 6,
        "partially resident layers must not admit: expected 120 streamed admissions, got {}",
        replay.admissions
    );
    verify_admit_replay(
        &geometry,
        &sensed,
        &replay,
        replay.admissions,
        0,
        decode.len(),
    )?;
    // Discriminating controls: mismatched live copies (even > 0), non-zero off copies, full host backing, and zero streamed layers.
    ensure!(
        replay.admissions > 1
            && verify_admit_replay(&geometry, &sensed, &replay, 1, 0, decode.len()).is_err()
            && verify_admit_replay(
                &geometry,
                &sensed,
                &replay,
                replay.admissions,
                1,
                decode.len()
            )
            .is_err()
    );
    let mut full_host = sensed.clone();
    full_host.host_blocks = geometry.layers * geometry.experts;
    ensure!(verify_admit_budget(&geometry, format, &full_host, true).is_err());
    let mut all_partial = sensed.clone();
    all_partial.slots_per_layer = vec![64u32; 40];
    ensure!(verify_admit_budget(&geometry, format, &all_partial, true).is_err());
    let partial_replay = replay_admit_on_miss(&geometry, &all_partial, &prefill, &decode)?;
    ensure!(partial_replay.admissions == 0);
    Ok(())
}

#[test]
#[ignore = "official DeepSeek weights; FF_DS41_GPU_WINDOW=granted, F3_MODEL, FLYINGFISH_RUNTIME_DIR, D1_CENSUS_DOMAIN2, D1_CENSUS_F6"]
fn deepseek_admit_on_miss_gpu() -> Result<()> {
    let domain2 = admit_d1_tokens(
        &PathBuf::from(std::env::var_os("D1_CENSUS_DOMAIN2").context("domain2 tokens missing")?),
        ADMIT_DOMAIN2_SHA,
    )?;
    let f6 = admit_d1_tokens(
        &PathBuf::from(std::env::var_os("D1_CENSUS_F6").context("f6 tokens missing")?),
        ADMIT_F6_SHA,
    )?;
    let mut last_budget = None;
    for (prompt, tokens) in [("domain2", &domain2), ("f6", &f6)] {
        let mut engine = admit_d1_engine()?;
        let budget = engine
            .moe_slots
            .as_ref()
            .context("native slots missing")?
            .budget();
        last_budget = Some((budget.host_blocks, budget.slots_total()));
        admit_d1_prompt(&mut engine, tokens, prompt)?;
    }
    let (host_blocks, gpu_slots) = last_budget.context("admit engine budget missing")?;
    println!(
        "PASS ADMIT_ON_MISS model=deepseek prompts=2 host_blocks={host_blocks} gpu_slots={gpu_slots}"
    );
    Ok(())
}
