use super::*;

#[test]
#[ignore = "requires an admitted CUDA device and a GLM checkpoint"]
fn glm_mtp_final_token_matches_eager() -> Result<()> {
    let dir = PathBuf::from(std::env::var("FF_GLM_MODEL")?);
    let options = crate::generate::speculative::Options {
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
            kv_format: crate::generate::kv::KvFormat::Bf16,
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
                    range = Some(crate::backend::cuda::engine::profile::Range::new(
                        true, marker,
                    ));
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
        let (winner, gap) = crate::numerics::verify::top_two("glm.mtp.final", &logits)?;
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
