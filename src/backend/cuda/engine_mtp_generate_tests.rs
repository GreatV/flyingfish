use super::*;

#[test]
#[ignore = "requires an admitted CUDA device"]
fn glm_final_token_dispatches_requested_graph() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let kernel =
        crate::backend::cuda::cubin::module(&device.ctx, "sample")?.load_function("argmax_f32")?;
    let eager_scores = s.clone_htod(&[2.0f32, 1.0, -1.0])?;
    let graph_scores = s.clone_htod(&[-1.0f32, 1.0, 2.0])?;
    let mut token = s.alloc_zeros::<u32>(1)?;
    let launch = |scores: &CudaSlice<f32>, token: &mut CudaSlice<u32>| -> Result<()> {
        unsafe {
            s.launch_builder(&kernel)
                .arg(scores)
                .arg(token)
                .arg(&3i32)
                .launch(crate::backend::cuda::ops::grid(1, 256))?;
        }
        Ok(())
    };
    device.finish_upload()?;
    s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    let launched = launch(&graph_scores, &mut token);
    let captured = s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
    launched?;
    let replay = captured?.context("empty GLM tail graph")?;
    replay.upload()?;
    for (requested, expected) in [(false, 0), (true, 2), (false, 0)] {
        let marker = if requested {
            c"GLM_MTP_GRAPH_TAIL"
        } else {
            c"GLM_MTP_EAGER_TAIL"
        };
        let range = crate::backend::cuda::profile::Range::new(true, marker);
        let round = glm_final_token(requested, |graph| {
            if graph {
                replay.launch()?;
            } else {
                launch(&eager_scores, &mut token)?;
            }
            Ok(s.clone_dtoh(&token)?[0])
        })?;
        drop(range);
        ensure!(
            round.tokens == [expected] && round.consumed == 1 && round.accepted == 0,
            "GLM final-token graph dispatch mismatch"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires an admitted CUDA device and a GLM checkpoint"]
fn glm_mtp_final_token_matches_eager() -> Result<()> {
    let dir = PathBuf::from(std::env::var("FF_GLM_MODEL")?);
    let options = crate::spec::Options {
        device: 0,
        capacity: 640,
        chunk: None,
        count: 2,
        ignore_eos: true,
        backend: Settings {
            tree_builder: crate::backend::TreeBuilder::Waves,
            spec_budget: SpecBudget::Chain,
            spec_graph: false,
            draft_model: None,
            prefix_cache: false,
            device_budget_gib: None,
            kv_format: crate::kv::KvFormat::Bf16,
            runtime_dir: Some(PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?)),
        },
    };
    let tokens: serde_json::Value =
        serde_json::from_slice(&std::fs::read(std::env::var("G1_MTP_TOKENS")?)?)?;
    let ids: Vec<u32> = serde_json::from_value(tokens["input_ids"].clone())?;
    let prompt = ids.get(..32).context("GLM prompt needs 32 tokens")?;
    let mut expected = None;
    for graph in [false, true] {
        let mut engine = Engine::load_mtp(&dir, &options, 1, graph)?;
        ensure!(
            engine.model_spec.architecture == crate::model_spec::Architecture::Glm5Next,
            "expected GLM MTP"
        );
        let mut calls = Vec::new();
        let mut range = None;
        let marker = if graph {
            c"GLM_MTP_GRAPH_TAIL"
        } else {
            c"GLM_MTP_EAGER_TAIL"
        };
        let got = engine.generate_mtp_prepared(
            prompt,
            2,
            true,
            VerifyPolicy::Batched,
            graph,
            &mut |tokens, accepted| {
                calls.push((tokens.to_vec(), accepted));
                if calls.len() == 1 {
                    range = Some(crate::backend::cuda::profile::Range::new(true, marker));
                } else {
                    drop(range.take());
                }
                true
            },
        )?;
        drop(range);
        let eager_heads = engine
            .qwen
            .as_ref()
            .and_then(|qwen| qwen.glm_calls.as_ref())
            .context("GLM execution counters missing")?
            .borrow()[0][9];
        assert_eq!(eager_heads, if graph { 1 } else { 2 });
        ensure!(
            got.ids.len() == 2
                && calls == [(vec![got.ids[0]], 0), (vec![got.ids[1]], 0)]
                && engine.position == prompt.len() + 1,
            "GLM tail publication mismatch"
        );
        let logits = engine.decode_logits()?;
        let (winner, gap) = crate::verify::top_two("glm.mtp.final", &logits)?;
        ensure!(
            winner == got.ids[1] && gap > 0.0,
            "GLM final logit winner or margin mismatch"
        );
        if let Some(ids) = &expected {
            ensure!(&got.ids == ids, "eager and graph IDs differ");
        } else {
            expected = Some(got.ids.clone());
        }
        engine.model_spec.eos = vec![got.ids[0]];
        let mut calls = 0;
        let eos = engine.generate_mtp_prepared(
            prompt,
            2,
            false,
            VerifyPolicy::Batched,
            graph,
            &mut |_, _| {
                calls += 1;
                true
            },
        )?;
        ensure!(
            eos.ids == got.ids[..1] && calls == 1 && engine.position == prompt.len(),
            "GLM EOS tail mismatch"
        );
    }
    Ok(())
}
