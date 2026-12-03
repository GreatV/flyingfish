use super::*;

#[test]
fn media_feature_trace_decodes_physical_words() {
    let words = [0x3c00, 0x3f80, 0xbc00].map(bf16::from_bits);
    assert_eq!(media_feature_values(&words, true), [1.0, 1.875, -1.0]);
    assert_eq!(
        media_feature_values(&words, false),
        [0.0078125, 1.0, -0.0078125]
    );
}

#[test]
fn llama_rejects_unsupported_draft_blocks_before_device_setup() -> Result<()> {
    let root = std::env::temp_dir().join(format!(
        "flyingfish-draft-block-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    std::fs::create_dir(&root)?;
    let result = (|| -> Result<()> {
        let target = root.join("target");
        let draft = root.join("draft");
        std::fs::create_dir(&target)?;
        std::fs::create_dir(&draft)?;
        let value = serde_json::json!({
            "model_type":"llama", "hidden_size":2048, "intermediate_size":6144,
            "num_hidden_layers":42, "num_attention_heads":16, "num_key_value_heads":2,
            "head_dim":128, "vocab_size":130560, "max_position_embeddings":131072,
            "rms_norm_eps":1e-6, "rope_theta":5000000.0, "hidden_act":"silu",
            "tie_word_embeddings":false, "torch_dtype":"bfloat16", "eos_token_id":[2]
        });
        std::fs::write(target.join("config.json"), serde_json::to_vec(&value)?)?;
        let target_config: Config = serde_json::from_value(value)?;
        let mut value = serde_json::json!({
            "model_type":"qwen3", "architectures":["Qwen3DSparkModel"], "dtype":"bfloat16",
            "hidden_size":2048, "intermediate_size":6144, "num_hidden_layers":5,
            "num_attention_heads":16, "num_key_value_heads":2, "head_dim":128,
            "vocab_size":130560, "draft_vocab_size":130560, "rms_norm_eps":1e-6,
            "block_size":7, "mask_token_id":75982, "target_layer_ids":[1,10,20,30,39],
            "num_target_layers":42, "markov_rank":256, "markov_head_type":"vanilla",
            "projector_type":"dspark", "rope_parameters":{"rope_theta":5000000.0,"rope_type":"default"}
        });
        let runtime = root.join("blocked-runtime");
        std::fs::write(&runtime, b"not a directory")?;
        let mut rejected = 0;
        for (heads, head_dim, limit) in [(16, 128, 8), (8, 256, 16)] {
            value["num_attention_heads"] = heads.into();
            value["head_dim"] = head_dim.into();
            value["rope_parameters"]["rope_theta"] = if head_dim == 256 { 1e7 } else { 5e6 }.into();
            for block in 1..=limit {
                value["block_size"] = block.into();
                std::fs::write(draft.join("config.json"), serde_json::to_vec(&value)?)?;
                assert_eq!(
                    crate::dspark::DraftConfig::read(&draft, &target_config)?.block_size,
                    block
                );
                if block == 7 {
                    continue;
                }
                for budget in [SpecBudget::Chain, SpecBudget::Tree16] {
                    for write in [false, true] {
                        let settings = Settings {
                            tree_builder: TreeBuilder::Waves,
                            spec_budget: budget,
                            spec_graph: true,
                            draft_model: Some(draft.clone()),
                            runtime_dir: Some(runtime.clone()),
                            prefix_cache: false,
                            device_budget_gib: None,
                            kv_format: crate::kv::KvFormat::Bf16,
                        };
                        let error = if write {
                            Engine::calibrate(&target, 0, 32, Some(16), settings).err()
                        } else {
                            Engine::load(&target, 0, 32, Some(16), settings).err()
                        }
                        .context("unsupported draft block reached device setup")?;
                        ensure!(
                            error
                                .to_string()
                                .starts_with("unsupported Llama DSpark block_size="),
                            "draft block {block} reached runtime/device setup: {error:#}"
                        );
                        rejected += 1;
                    }
                }
            }
        }
        println!(
            "PASS llama_draft_block pre_device_rejections={rejected} block7_config_valid=true"
        );
        Ok(())
    })();
    std::fs::remove_dir_all(&root)?;
    result
}

#[test]
fn load_dispatch_selects_shared_hybrid_and_llama() -> Result<()> {
    assert_eq!(
        super::load_dispatch(crate::model_spec::Architecture::Qwen35Text)?,
        super::LoadDispatch::Qwen
    );
    assert_eq!(
        super::load_dispatch(crate::model_spec::Architecture::Llama)?,
        super::LoadDispatch::Llama
    );
    assert_eq!(
        super::load_dispatch(crate::model_spec::Architecture::MiniCpmV47)?,
        super::LoadDispatch::Qwen
    );
    Ok(())
}

#[test]
#[ignore = "requires a reserved GPU window and FF_ARGMAX_MODEL/FF_ARGMAX_DRAFT/FLYINGFISH_RUNTIME_DIR"]
fn closure_graphs_restore_state_and_match_eager() -> Result<()> {
    let target = PathBuf::from(std::env::var("FF_ARGMAX_MODEL")?);
    let runtime = PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?);
    let settings = Settings {
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: true,
        draft_model: None,
        runtime_dir: Some(runtime),
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::kv::KvFormat::Bf16,
    };
    Engine::calibrate(&target, 0, 33824, Some(16), settings.clone())?;
    let mut model = Engine::load(&target, 0, 33824, Some(1024), settings)?;
    model.check_ready()?;
    for kv in &model.state.kv {
        for head in 0..model.config.num_key_value_heads {
            let lo = head * model.capacity * model.config.head_dim;
            for values in [&kv.k, &kv.v] {
                ensure!(
                    model
                        .device
                        .stream
                        .clone_dtoh(&values.slice(lo..lo + model.config.head_dim))?
                        .iter()
                        .all(|v| v.to_bits() == 0),
                    "setup left target KV data"
                );
            }
        }
    }
    for rows in (1..=17).chain([1024, 8192, 32768]) {
        let ids = vec![1; rows];
        model.reset()?;
        let first = model.prefill(&ids, None)?;
        let mut eager = Vec::new();
        for _ in 0..8 {
            let token = model.decode(false, None)?;
            eager.push((
                token,
                model
                    .decode_logits()?
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>(),
            ));
        }
        let kv = model.kv_snapshot(rows, 8)?;
        model.reset()?;
        ensure!(model.prefill(&ids, None)? == first, "prefill token changed");
        let poison = vec![bf16::from_bits(0x7fc0); 8 * model.config.head_dim];
        for cache in &mut model.state.kv {
            for head in 0..model.config.num_key_value_heads {
                let lo = (head * model.capacity + rows) * model.config.head_dim;
                model
                    .device
                    .stream
                    .memcpy_htod(&poison, &mut cache.k.slice_mut(lo..lo + poison.len()))?;
                model
                    .device
                    .stream
                    .memcpy_htod(&poison, &mut cache.v.slice_mut(lo..lo + poison.len()))?;
            }
        }
        model.capture()?;
        for (token, logits) in eager {
            ensure!(
                model.decode(true, None)? == token,
                "Graph token changed at prefill rows {rows}"
            );
            ensure!(
                model
                    .decode_logits()?
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
                    == logits,
                "Graph logits changed at prefill rows {rows}"
            );
        }
        ensure!(
            model.kv_snapshot(rows, 8)? == kv,
            "Graph KV changed at prefill rows {rows}"
        );
        model.check_ready()?;
        model.closure.expect_captures(model.graphs.len())?;
    }
    println!(
        "closure_target_graph rows1..17/1k/8k/32k token/logits/KV bitwise PASS; unwritten KV poisoned"
    );
    drop(model);
    let draft = PathBuf::from(std::env::var("FF_ARGMAX_DRAFT")?);
    let settings = Settings {
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Tree16,
        spec_graph: true,
        draft_model: Some(draft),
        runtime_dir: Some(PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?)),
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::kv::KvFormat::Bf16,
    };
    Engine::calibrate(&target, 0, 33824, Some(1024), settings.clone())?;
    let mut model = Engine::load(&target, 0, 33824, Some(1024), settings)?;
    let spec = model.spec.as_ref().context("draft missing")?;
    let state = spec.tree.as_ref().context("tree missing")?;
    ensure!(
        state.rows() == 0 && state.keep() == 0 && spec.active_rows == 0,
        "setup left active tree metadata"
    );
    let mut cleared = Vec::new();
    spec.draft.state_bits(0, 8, &mut cleared)?;
    ensure!(
        cleared.iter().all(|&v| v == 0),
        "setup left draft state or KV data"
    );
    for kv in &model.state.kv {
        for head in 0..model.config.num_key_value_heads {
            let lo = head * model.capacity * model.config.head_dim;
            for values in [&kv.k, &kv.v] {
                ensure!(
                    model
                        .device
                        .stream
                        .clone_dtoh(&values.slice(lo..lo + 16 * model.config.head_dim))?
                        .iter()
                        .all(|v| v.to_bits() == 0),
                    "setup left tree KV/padding data"
                );
            }
        }
    }
    model.prefill(&[1], None)?;
    let token = model.decode(false, None)?;
    model.step(false)?;
    model.check_logits()?;
    assert!(model.capture().is_err());
    model.check_ready()?;
    println!("draft_profile_eager_decode tree16 decode/step PASS token={token}");
    model.reset()?;
    model.prefill(&[1], None)?;
    let start = model.position();
    let tokens: Vec<_> = (0..16).map(|r| if r < 8 { 0 } else { r }).collect();
    let parents: Vec<_> = (0..16)
        .map(|r| {
            if r == 0 {
                -1
            } else if r < 8 {
                r - 1
            } else {
                0
            }
        })
        .collect();
    let tree = crate::tree::Tree::edges(&tokens, &parents, start, model.capacity)?;
    model.verify_tree(&tree, None)?;
    for rows in 1..=8 {
        let plan = tree.select(&[0; 16], rows, &[])?;
        model
            .spec
            .as_mut()
            .context("draft missing")?
            .tree
            .as_mut()
            .context("tree missing")?
            .load_commit(&plan)?;
        model.tree_gather_scatter()?;
        model.tree_inject(start)?;
        let mut expected = Vec::new();
        model
            .spec
            .as_ref()
            .context("draft missing")?
            .draft
            .state_bits(start, rows, &mut expected)?;
        ensure!(
            expected.iter().any(|&v| v != 0),
            "inject control has no nonzero signal"
        );
        let zero = model.device.stream.alloc_zeros::<bf16>(rows * 10240)?;
        model.spec.as_mut().context("draft missing")?.draft.inject(
            &zero,
            rows,
            start,
            super::super::draft::Compute {
                ops: &model.ops,
                blas: &mut model.blas,
            },
            None,
        )?;
        model.spec.as_ref().context("draft missing")?.inject_graphs[rows - 1]
            .as_ref()
            .context("inject Graph missing")?
            .launch()?;
        let mut actual = Vec::new();
        model
            .spec
            .as_ref()
            .context("draft missing")?
            .draft
            .state_bits(start, rows, &mut actual)?;
        ensure!(
            actual == expected,
            "inject M{rows} Graph differs from eager"
        );
    }
    let removed = model.spec.as_mut().context("draft missing")?.inject_graphs[2].take();
    ensure!(
        model.check_ready().is_err(),
        "missing inject Graph passed Ready validation"
    );
    model.spec.as_mut().context("draft missing")?.inject_graphs[2] = removed;
    model.check_ready()?;
    model.closure.expect_captures(model.graphs.len())?;
    drop(model);
    let settings = Settings {
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Tree16,
        spec_graph: true,
        draft_model: Some(PathBuf::from(std::env::var("FF_ARGMAX_DRAFT")?)),
        runtime_dir: Some(PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?)),
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::kv::KvFormat::Bf16,
    };
    Engine::calibrate(&target, 0, 33824, Some(8), settings.clone())?;
    let mut model = Engine::load(&target, 0, 33824, Some(8), settings.clone())?;
    model.prefill(&[1; 8], None)?;
    let before = model.device.stream.clone_dtoh(&model.work.x)?;
    for rows in 9..16 {
        let step = crate::backend::Step {
            rows,
            input: crate::backend::Input::Ids,
            head: Head::Last,
            mask: crate::backend::Mask::Causal,
        };
        ensure!(
            model.run_step(step, None).is_err(),
            "undeclared forward rows passed admission"
        );
    }
    ensure!(
        model.device.stream.clone_dtoh(&model.work.x)? == before,
        "rejected rows mutated workspace"
    );
    model.run_step(
        crate::backend::Step {
            rows: 16,
            input: crate::backend::Input::Ids,
            head: Head::Last,
            mask: crate::backend::Mask::Causal,
        },
        None,
    )?;
    model.check_logits()?;
    model.check_ready()?;
    println!("small_chunk_forward tree16/chunk8 rejects9..15 without writes; declared16 PASS");
    drop(model);
    let settings = Settings {
        spec_budget: SpecBudget::Tree64,
        ..settings
    };
    Engine::calibrate(&target, 0, 33824, Some(8), settings.clone())?;
    let mut model = Engine::load(&target, 0, 33824, Some(8), settings)?;
    model.prefill(&[1; 8], None)?;
    model.run_step(
        crate::backend::Step {
            rows: 17,
            input: crate::backend::Input::Ids,
            head: Head::Last,
            mask: crate::backend::Mask::Causal,
        },
        None,
    )?;
    model.check_logits()?;
    model.check_ready()?;
    println!("small_chunk_forward tree64/chunk8 CublasOnly17 PASS");
    Ok(())
}

#[test]
#[ignore = "requires a reserved GPU window and FF_ARGMAX_MODEL/FF_ARGMAX_DRAFT/FF_ARGMAX_INPUTS/FLYINGFISH_RUNTIME_DIR"]
fn chain_argmax_matches_single_on_real_logits() -> Result<()> {
    let target =
        PathBuf::from(std::env::var("FF_ARGMAX_MODEL").context("FF_ARGMAX_MODEL missing")?);
    let draft = PathBuf::from(std::env::var("FF_ARGMAX_DRAFT").context("FF_ARGMAX_DRAFT missing")?);
    let inputs =
        PathBuf::from(std::env::var("FF_ARGMAX_INPUTS").context("FF_ARGMAX_INPUTS missing")?);
    let runtime = PathBuf::from(
        std::env::var("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
    );
    println!(
        "argmax_target={} draft={}",
        target.display(),
        draft.display()
    );
    let mut compared = 0;
    let mut rounds = 0;
    for prompt in [
        "p1", "p2", "p3", "p4", "math1", "math2", "math3", "code1", "code2", "code3", "gen1",
        "gen2", "gen3",
    ] {
        #[derive(serde::Deserialize)]
        struct Input {
            input_ids: Vec<u32>,
        }
        let ids: Input =
            serde_json::from_slice(&std::fs::read(inputs.join(format!("{prompt}.json")))?)?;
        let settings = Settings {
            tree_builder: TreeBuilder::Waves,
            spec_budget: SpecBudget::Chain,
            spec_graph: true,
            draft_model: None,
            runtime_dir: Some(runtime.clone()),
            prefix_cache: false,
            device_budget_gib: None,
            kv_format: crate::kv::KvFormat::Bf16,
        };
        let mut model = Engine::load(
            &target,
            0,
            (ids.input_ids.len() + 512).max(4096),
            None,
            settings.with_draft(&draft),
        )?;

        let first = model.prefill(&ids.input_ids, None)?;
        let mut actual_ids = vec![first];
        let mut old_ids = vec![first];
        let s = model.device.stream.clone();
        let mut old = s.alloc_zeros::<u32>(8)?;
        let mut generated = 1;
        let first_round = rounds;
        while generated < 256 {
            let round = model.spec_round(256 - generated, None, "")?;
            let spec = model.spec.as_ref().context("missing draft state")?;
            let vocab = model.config.vocab_size;
            ensure!(
                spec.active_rows == 8,
                "chain verification must have eight rows"
            );
            for row in 0..8 {
                unsafe {
                    s.launch_builder(&model.ops.argmax)
                        .arg(&spec.logits.slice(row * vocab..(row + 1) * vocab))
                        .arg(&mut old.slice_mut(row..row + 1))
                        .arg(&(vocab as i32))
                        .launch(grid(1, 1024))?;
                }
            }
            let expected = s.clone_dtoh(&old)?;
            let actual = s.clone_dtoh(&spec.predictions)?;
            ensure!(
                actual == expected,
                "chain argmax differs prompt={prompt} round={rounds}: actual={actual:?} expected={expected:?}"
            );
            let accepted = crate::dspark::accept(&round.proposals, &expected)?;
            let mut old_output = round.proposals[..accepted.proposals].to_vec();
            old_output.push(accepted.bonus);
            old_output.truncate(256 - generated);
            ensure!(
                round.accepted == accepted.proposals && round.output == old_output,
                "chain acceptance/output differs from single-row sampler"
            );
            actual_ids.extend(&round.output);
            old_ids.extend(old_output);
            compared += actual.len();
            generated += round.committed;
            rounds += 1;
        }
        ensure!(
            generated == 256 && actual_ids == old_ids,
            "chain output count mismatch"
        );
        println!(
            "{}",
            serde_json::json!({"chain_argmax_equivalence":{"prompt":prompt,"output_tokens":generated,"rounds":rounds-first_round,"prediction_bits_equal":true,"output_ids_equal":true,"actual_ids":actual_ids,"single_sampler_ids":old_ids,"scope":"same actual BF16 logits; batched production predictions vs eight original single-row launches; reconstruct original sampler acceptance and committed outputs"}})
        );
    }
    println!(
        "{}",
        serde_json::json!({"chain_argmax_equivalence_summary":{"prompts":13,"rounds":rounds,"predictions_compared":compared,"pass":true}})
    );
    Ok(())
}

#[test]
#[ignore = "requires a GPU window and the MiniCPM5 target and draft"]
fn tree_commit_requires_the_verified_tree_gpu() -> Result<()> {
    let target = PathBuf::from(std::env::var("FF_ARGMAX_MODEL")?);
    let settings = Settings {
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Tree16,
        spec_graph: true,
        draft_model: Some(PathBuf::from(std::env::var("FF_ARGMAX_DRAFT")?)),
        runtime_dir: Some(PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?)),
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::kv::KvFormat::Bf16,
    };
    Engine::calibrate(&target, 0, 64, Some(16), settings.clone())?;
    let mut model = Engine::load(&target, 0, 64, Some(16), settings)?;
    let ids = [19, 31, 131];
    let mut reference = None;
    for graph in [false, true] {
        model.reset()?;
        model.set_spec_graph(graph)?;
        let root = model.prefill(&ids, None)?;
        let prefix = model.position();
        let tree = crate::tree::Tree::edges(&[root], &[-1], prefix, model.capacity)?;
        let other = crate::tree::Tree::edges(
            &[(root + 1) % model.config.vocab_size as u32],
            &[-1],
            prefix,
            model.capacity,
        )?;
        let predictions = model.verify_tree(&tree, None)?;
        let plan = tree.select(&predictions, 1, &[])?;
        model.verify_tree(&other, None)?;
        let before = (
            model.kv_snapshot(0, prefix)?,
            model.tree_kv_path(&[0])?,
            model.token()?,
            model.position(),
        );
        ensure!(
            model
                .commit_tree_fixture(&tree, &plan, &[], &predictions)
                .is_err(),
            "accepted a foreign verified root"
        );
        ensure!(
            before
                == (
                    model.kv_snapshot(0, prefix)?,
                    model.tree_kv_path(&[0])?,
                    model.token()?,
                    model.position()
                ),
            "foreign commit changed state"
        );
        let mut parents = vec![0; 17];
        parents[0] = -1;
        let tokens: [u32; 17] =
            std::array::from_fn(|i| (root + i as u32) % model.config.vocab_size as u32);
        let oversized = crate::tree::Tree::edges(&tokens, &parents, prefix, model.capacity)?;
        ensure!(
            model.commit_tree(&oversized, &plan, &[]).is_err(),
            "oversized commit accepted"
        );
        model.verify_tree(&tree, None)?;
        ensure!(
            model.verify_tree(&oversized, None).is_err()
                && model.commit_tree(&tree, &plan, &[]).is_err(),
            "failed verification retained authority"
        );
        model.verify_tree(&tree, None)?;
        model.reset()?;
        model.prefill(&ids, None)?;
        ensure!(
            model.commit_tree(&tree, &plan, &[]).is_err(),
            "reset retained verification"
        );
        model.verify_tree(&tree, None)?;
        model.rewind(prefix, root)?;
        ensure!(
            model.commit_tree(&tree, &plan, &[]).is_err(),
            "rewind retained verification"
        );
        let actual = model.verify_tree(&tree, None)?;
        ensure!(actual == predictions, "reset changed verification");
        model.commit_tree(&tree, &plan, &[])?;
        ensure!(
            model.commit_tree(&tree, &plan, &[]).is_err(),
            "committed twice"
        );
        let result = (
            model.decode_logits()?,
            model.kv_snapshot(0, model.position())?,
            model.decode(false, None)?,
        );
        if let Some(expected) = &reference {
            ensure!(
                expected == &result,
                "graph commit changed logits, KV or continuation"
            );
        } else {
            reference = Some(result);
        }
    }
    println!(
        "PASS tree verification identity, failed verification, reset, single commit and eager/graph continuation"
    );
    Ok(())
}

#[test]
#[ignore = "requires a GPU window and FF_Q38_GPU_WINDOW=granted"]
fn target_capture_wave_offsets_gpu() -> Result<()> {
    use super::super::{
        contracts::{RowDomain, SeqRef, TensorMut},
        ops::{CommonOpsRef, ResidualRmsInput, RmsMode, RmsOptions},
    };
    use cudarc::driver::DevicePtr;
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let config: Config = serde_json::from_value(serde_json::json!({
        "model_type":"llama", "hidden_size":2048, "intermediate_size":6144,
        "num_hidden_layers":42, "num_attention_heads":16, "num_key_value_heads":2,
        "head_dim":128, "vocab_size":130560, "max_position_embeddings":32768,
        "rms_norm_eps":1e-6, "rope_theta":5000000.0, "rope_scaling":null,
        "hidden_act":"silu", "tie_word_embeddings":false,
        "torch_dtype":"bfloat16", "eos_token_id":[2]
    }))?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let ops = Ops::new(&device.ctx)?;
    let common = CommonOpsRef::new(&device.ctx)?;
    let rows = 263;
    let hidden = config.hidden_size;
    let poison = bf16::from_f32(-17.0);
    let x_host: Vec<_> = (0..rows * hidden)
        .map(|i| bf16::from_f32(((i % 257) as f32 - 128.0) / 128.0))
        .collect();
    let add_host: Vec<_> = (0..rows * hidden)
        .map(|i| bf16::from_f32(((i % 263) as f32 - 131.0) / 256.0))
        .collect();
    let weights_host: Vec<_> = (0..hidden)
        .map(|i| bf16::from_f32((i % 251) as f32 / 256.0 + 0.5))
        .collect();
    let add = s.clone_htod(&add_host)?;
    let weights = s.clone_htod(&weights_host)?;
    let baseline = s.clone_htod(&x_host)?;
    let baseline_norm = s.alloc_zeros::<bf16>(rows * hidden)?;
    let mut metadata = s.clone_htod(&[0i32, rows as i32, rows as i32, rows as i32, 1, 0, 0, 0])?;
    let seq = SeqRef {
        ptr: metadata.device_ptr(s).0,
    };
    let options = RmsOptions {
        mode: RmsMode::ZeroCentered,
        eps: config.rms_norm_eps,
    };
    common.norm.rms_add_with(
        s,
        RowDomain {
            meta: seq,
            row_base: 0,
            row_capacity: rows as u32,
        },
        ResidualRmsInput {
            x: &mut TensorMut(qwen::heads(&baseline, s, 0, rows, 1, hidden as u32)?),
            residual: qwen::heads(&add, s, 0, rows, 1, hidden as u32)?,
            weight: qwen::vector(&weights, s)?,
        },
        &mut TensorMut(qwen::heads(&baseline_norm, s, 0, rows, 1, hidden as u32)?),
        options,
    )?;
    let expected_x = s.clone_dtoh(&baseline)?;
    let expected_norm = s.clone_dtoh(&baseline_norm)?;
    ensure!(
        expected_x
            .iter()
            .chain(&expected_norm)
            .all(|v| v.to_f32().is_finite()),
        "non-finite wave reference"
    );
    let unequal = |a: &[bf16], b: &[bf16]| {
        a.iter()
            .zip(b)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count()
    };
    let mut expected_capture = vec![poison; rows * 5 * hidden];
    for row in 0..rows {
        expected_capture[row * 5 * hidden + 2 * hidden..row * 5 * hidden + 3 * hidden]
            .copy_from_slice(&expected_x[row * hidden..(row + 1) * hidden]);
    }
    let mut defects = 0;
    let mut control_mismatch = 0;
    for wrong in [false, true] {
        let mut capture = HiddenCapture::new(&[1, 10, 20, 30, 39], &config, rows, s)?;
        s.memcpy_htod(&vec![poison; capture.values.len()], &mut capture.values)?;
        let mut x = s.clone_htod(&x_host)?;
        let normalized = s.alloc_zeros::<bf16>(rows * hidden)?;
        for base in [0, 256] {
            let count = (rows - base).min(256);
            let meta = crate::op_contract::SequenceMeta {
                prefix: base as i32,
                valid_rows: count as i32,
                key_count: (base + count) as i32,
                capacity: rows as i32,
                causal: 1,
                reserved: [0; 3],
            };
            meta.validate(rows as u32, count as u32)?;
            s.memcpy_htod(
                &[
                    meta.prefix,
                    meta.valid_rows,
                    meta.key_count,
                    meta.capacity,
                    1,
                    0,
                    0,
                    0,
                ],
                &mut metadata,
            )?;
            // SAFETY: each wave covers count*hidden values in the owned row buffers.
            unsafe {
                s.launch_builder(&ops.residual)
                    .arg(&mut x.slice_mut(base * hidden..(base + count) * hidden))
                    .arg(&add.slice(base * hidden..(base + count) * hidden))
                    .arg(&i32::try_from(count * hidden)?)
                    .launch(crate::backend::cuda::ops::flat(count * hidden))?;
            }
            copy::columns(
                s,
                &x.slice(base * hidden..(base + count) * hidden),
                &mut capture
                    .values
                    .slice_mut(if wrong { 0 } else { base * capture.width }..),
                copy::Rect {
                    rows: count,
                    width: hidden,
                    src_pitch: hidden,
                    src_col: 0,
                    dst_pitch: capture.width,
                    dst_col: 2 * hidden,
                },
            )?;
            common.norm.rms_with(
                s,
                RowDomain {
                    meta: seq,
                    row_base: 0,
                    row_capacity: count as u32,
                },
                qwen::heads(&x, s, base * hidden, count, 1, hidden as u32)?,
                qwen::vector(&weights, s)?,
                &mut TensorMut(qwen::heads(
                    &normalized,
                    s,
                    base * hidden,
                    count,
                    1,
                    hidden as u32,
                )?),
                options,
            )?;
        }
        let actual_x = s.clone_dtoh(&x)?;
        let actual_norm = s.clone_dtoh(&normalized)?;
        let actual_capture = s.clone_dtoh(&capture.values)?;
        ensure!(
            actual_x
                .iter()
                .chain(&actual_norm)
                .chain(&actual_capture)
                .all(|x| x.to_f32().is_finite()),
            "non-finite capture waves"
        );
        let mismatch = unequal(&actual_capture, &expected_capture);
        if wrong {
            control_mismatch = mismatch;
            defects += usize::from(mismatch == 0);
        } else {
            defects += usize::from(mismatch != 0);
        }
        let residual_mismatch = unequal(&actual_x, &expected_x);
        let norm_mismatch = unequal(&actual_norm, &expected_norm);
        defects += usize::from(residual_mismatch != 0 || norm_mismatch != 0);
        println!(
            "CAPTURE_WAVE_ARM wrong_base={wrong} residual_bit_mismatches={residual_mismatch} norm_bit_mismatches={norm_mismatch} capture_bit_mismatches={mismatch} defects={defects}"
        );
    }
    println!(
        "CAPTURE_WAVES rows=263 hidden=2048 waves=256,7 writer=residual_then_columns wrong_base_bit_mismatches={control_mismatch} defects={defects} {}",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(
        defects == 0,
        "capture wave copy has {defects} finite defects"
    );
    Ok(())
}

#[test]
#[ignore = "requires a GPU window and the MiniCPM5 target"]
fn rewind_preserves_the_committed_cursor_gpu() -> Result<()> {
    let target = PathBuf::from(std::env::var("FF_ARGMAX_MODEL")?);
    let settings = Settings {
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: true,
        draft_model: None,
        runtime_dir: Some(PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?)),
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::kv::KvFormat::Bf16,
    };
    Engine::calibrate(&target, 0, 64, Some(16), settings.clone())?;
    let mut model = Engine::load(&target, 0, 64, Some(16), settings)?;
    let prompt = [17, 131, 31];
    let pending = model.prefill(&prompt, None)?;
    let expected_id = model.decode(false, None)?;
    let expected_logits = model.decode_logits()?;
    let expected_kv = model.kv_snapshot(0, model.position())?;
    let boundary = |engine: &Engine| -> Result<_> {
        let stream = &engine.device.stream;
        Ok((
            engine.position(),
            engine.committed_prefix_ids.clone(),
            engine.pending_token,
            stream.clone_dtoh(&engine.work.position)?,
            stream.clone_dtoh(&engine.work.length)?,
            engine.token()?,
            engine.decode_logits()?,
            engine.kv_snapshot(0, engine.position())?,
        ))
    };
    let before = boundary(&model)?;
    ensure!(
        model.rewind(1, model.config.vocab_size as u32).is_err(),
        "invalid rewind token accepted"
    );
    ensure!(
        before == boundary(&model)?,
        "failed rewind changed the cursor, KV or logits"
    );
    model.rewind(prompt.len(), pending)?;
    ensure!(
        model.decode_logits().is_err(),
        "rewind published suffix logits"
    );
    ensure!(
        model.decode(false, None)? == expected_id
            && model.decode_logits()? == expected_logits
            && model.kv_snapshot(0, model.position())? == expected_kv,
        "rewind continuation differs"
    );
    println!(
        "PASS rewind invalid input preserved state and successful rewind reproduced continuation"
    );
    Ok(())
}

#[test]
#[ignore = "requires a GPU window and FF_Q38_GPU_WINDOW=granted"]
fn rms_add_fp32_boundary_gpu() -> Result<()> {
    use super::super::contracts::{RowDomain, SeqRef, TensorMut};
    use super::super::ops::ResidualRmsInput;
    use cudarc::driver::DevicePtr;

    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let rows = 2usize;
    let hidden = 2048usize;
    let device = Device::new(0)?;
    let s = &device.stream;
    let ops = Ops::new(&device.ctx)?;
    let x_host = (0..rows * hidden)
        .map(|index| {
            let row = index / hidden;
            bf16::from_f32(1.0 + row as f32)
        })
        .collect::<Vec<_>>();
    let residual_host = (0..rows * hidden)
        .map(|index| {
            let row = index / hidden;
            let column = index % hidden;
            bf16::from_f32(if row == 0 {
                2.0
            } else {
                0.01 * (column % 8) as f32
            })
        })
        .collect::<Vec<_>>();
    let weight_host = vec![bf16::from_f32(64.0); hidden];
    let x = s.clone_htod(&x_host)?;
    let residual = s.clone_htod(&residual_host)?;
    let weight = s.clone_htod(&weight_host)?;
    let normalized = s.alloc_zeros::<bf16>(rows * hidden)?;
    let metadata = s.clone_htod(&[0i32, rows as i32, rows as i32, rows as i32, 1, 0, 0, 0])?;
    let seq = SeqRef {
        ptr: metadata.device_ptr(s).0,
    };
    ops.rms_add_fp32_with(
        s,
        RowDomain {
            meta: seq,
            row_base: 0,
            row_capacity: rows as u32,
        },
        ResidualRmsInput {
            x: &mut TensorMut(qwen::heads(&x, s, 0, rows, 1, hidden as u32)?),
            residual: qwen::heads(&residual, s, 0, rows, 1, hidden as u32)?,
            weight: qwen::vector(&weight, s)?,
        },
        &mut TensorMut(qwen::heads(&normalized, s, 0, rows, 1, hidden as u32)?),
        1e-6,
    )?;
    let residual_out = s.clone_dtoh(&x)?;
    let normalized_out = s.clone_dtoh(&normalized)?;
    let scales = (0..rows)
        .map(|row| {
            let variance = (0..hidden)
                .map(|column| {
                    let index = row * hidden + column;
                    (x_host[index].to_f32() + residual_host[index].to_f32()).powi(2)
                })
                .sum::<f32>()
                / hidden as f32;
            (variance + 1e-6).recip().sqrt()
        })
        .collect::<Vec<_>>();
    let mut norm_defects = 0usize;
    let mut residual_defects = 0usize;
    let mut rounded_control_differences = 0usize;
    for index in 0..rows * hidden {
        let row = index / hidden;
        let summed = x_host[index].to_f32() + residual_host[index].to_f32();
        let expected_residual = bf16::from_f32(summed);
        let scale = scales[row];
        let weight = weight_host[index % hidden].to_f32();
        let expected_norm = bf16::from_f32(summed * scale * weight);
        let rounded_norm = bf16::from_f32(expected_residual.to_f32() * scale * weight);
        if residual_out[index].to_bits() != expected_residual.to_bits() {
            residual_defects += 1;
        }
        if normalized_out[index].to_bits() != expected_norm.to_bits() {
            norm_defects += 1;
        }
        if rounded_norm.to_bits() == expected_norm.to_bits() {
            rounded_control_differences += 1;
        }
    }
    ensure!(
        residual_defects == 0 && norm_defects == 0 && rounded_control_differences < rows * hidden,
        "FP32 residual/RMS boundary differs: residual={residual_defects} norm={norm_defects} rounded_control_differences={rounded_control_differences}"
    );
    println!(
        "RMS_ADD_FP32 rows={rows} hidden={hidden} residual_bits=0 norm_bits=0 rounded_control_discriminates=true PASS"
    );
    Ok(())
}

#[test]
#[ignore = "requires a GPU"]
fn kv_snapshot_reads_each_physical_publisher_gpu() -> Result<()> {
    use crate::backend::cuda::state::StateStore;
    use crate::model_spec::{Mixer, ModelSpec};
    let d = Device::new(0)?;
    let s = &d.stream;
    let cfg = serde_json::from_str(include_str!("../../../tests/data/gemma4-e2b-config.json"))?;
    let gemma = ModelSpec::gemma4(&cfg, &serde_json::json!({"eos_token_id":1}))?;
    let mut state = StateStore::new(&gemma, 768, s)?;
    let mut expected = Vec::new();
    for (index, plan) in gemma.layers.iter().enumerate() {
        let geometry = plan.geometry.as_ref().unwrap();
        if geometry.kv_reader {
            continue;
        }
        let dim = geometry.head_dim as usize;
        let ring = state.kv_ring(index)?;
        let kv = &mut state.kv[index];
        for (component, buffer) in [&mut kv.k, &mut kv.v].into_iter().enumerate() {
            for pos in [511usize, 512] {
                let raw: Vec<_> = (0..dim)
                    .map(|lane| {
                        bf16::from_bits(
                            0x3c00
                                + ((index * 37 + component * 17 + pos * 13 + lane * 7) % 257)
                                    as u16,
                        )
                    })
                    .collect();
                let lo = (pos % ring) * dim;
                s.memcpy_htod(&raw, &mut buffer.slice_mut(lo..lo + dim))?;
                expected.extend(raw);
            }
        }
    }
    assert_eq!(expected.len(), 2 * 9216);
    assert!(snapshot_attention_kv(s, &state, &gemma, 513, 0..1, false).is_err());
    for fp16 in [false, true] {
        let exact: Vec<_> = expected
            .iter()
            .map(|v| {
                if fp16 {
                    half::f16::from_bits(v.to_bits()).to_f32()
                } else {
                    v.to_f32()
                }
            })
            .collect();
        assert_eq!(
            snapshot_attention_kv(s, &state, &gemma, 513, 511..513, fp16)?,
            exact
        );
    }
    let cfg = serde_json::from_str(include_str!("../../../tests/data/q38-config.json"))?;
    let mut q = ModelSpec::qwen(&cfg, &serde_json::Value::Null)?;
    q.layers
        .retain(|layer| layer.mixer == Mixer::FullAttention && layer.state_index == 0);
    let mut compact = StateStore::new_with_format(&q, 2305, crate::kv::KvFormat::Affine8, s)?;
    let kv = &mut compact.kv[0];
    let c = kv.compact.as_mut().unwrap();
    s.memcpy_htod(&[2177, 128, 0, 0], &mut c.cursor)?;
    let value = 1.0 + 1.0 / 256.0;
    s.memcpy_htod(&[value, 0.0], &mut c.k_stats.slice_mut(..2))?;
    s.memcpy_htod(
        &[bf16::from_bits(0x3c00)],
        &mut kv.k.slice_mut(128 * 256..128 * 256 + 1),
    )?;
    for fp16 in [false, true] {
        let v = snapshot_attention_kv(s, &compact, &q, 2177, 127..129, fp16)?;
        assert_eq!(v[0], if fp16 { value } else { 1.0 });
        assert_eq!(v[256], if fp16 { 1.0 } else { 1.0 / 128.0 });
    }
    let llama = ModelSpec::read(&PathBuf::from(std::env::var("FF_ARGMAX_MODEL")?))?;
    let mut state = StateStore::new(&llama, 16, s)?;
    s.memcpy_htod(
        &[bf16::from_f32(-3.0)],
        &mut state.kv[0].k.slice_mut(17 * 128..17 * 128 + 1),
    )?;
    let got = snapshot_attention_kv(s, &state, &llama, 3, 1..3, false)?;
    assert_eq!(got.len(), 42 * 2 * 2 * 2 * 128);
    assert_eq!(got[256], -3.0);
    println!(
        "PASS KV snapshot 15 publishers, 20 readers, two wrap rows, D512 lanes, homogeneous Llama and compact sealed/live"
    );
    Ok(())
}

fn captured_trace_bits(
    actual: &[bf16],
    shape: (usize, usize),
    layers: &[usize],
    trace: &Trace,
    prefix: &str,
    poison: bf16,
) -> Result<(usize, usize)> {
    let (rows, hidden) = shape;
    let width = layers
        .len()
        .checked_mul(hidden)
        .context("capture trace width overflow")?;
    ensure!(
        rows.checked_mul(width) == Some(actual.len())
            && actual.iter().all(|x| x.to_f32().is_finite()),
        "capture trace shape/finiteness"
    );
    let mut mismatch = 0;
    let mut old_noop = 0;
    for (slot, layer) in layers.iter().enumerate() {
        let expected = trace.values(&format!("{prefix}.layer.{layer}"))?;
        ensure!(
            expected.len() == rows * hidden && expected.iter().all(|x| x.is_finite()),
            "layer trace shape/finiteness"
        );
        for row in 0..rows {
            for d in 0..hidden {
                let expected = bf16::from_f32(expected[row * hidden + d]).to_bits();
                mismatch +=
                    usize::from(actual[row * width + slot * hidden + d].to_bits() != expected);
                old_noop += usize::from(poison.to_bits() != expected);
            }
        }
    }
    Ok((mismatch, old_noop))
}

#[test]
#[ignore = "requires a MiniCPM BF16 full-model window and FF_ARGMAX_MODEL/FF_ARGMAX_DRAFT/FLYINGFISH_RUNTIME_DIR"]
fn qwen_target_hidden_capture_gpu() -> Result<()> {
    use crate::experts::plan::Tier;
    use cudarc::driver::DevicePtr;
    ensure!(
        std::env::var("FF_Q38_FULL_MODEL_WINDOW").as_deref() == Ok("granted"),
        "full-model GPU window not acknowledged"
    );
    let target = PathBuf::from(std::env::var("FF_ARGMAX_MODEL")?);
    let draft = PathBuf::from(std::env::var("FF_ARGMAX_DRAFT")?);
    let spec = crate::model_spec::ModelSpec::read(&target)?;
    ensure!(
        spec.architecture == crate::model_spec::Architecture::MiniCpmV47
            && spec.linear_format == crate::model_spec::LinearFormat::Bf16,
        "capture gate requires MiniCPM-V BF16"
    );
    let settings = Settings {
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: true,
        draft_model: Some(draft.clone()),
        runtime_dir: Some(PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?)),
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::kv::KvFormat::Bf16,
    };
    let started = Instant::now();
    let mut model = Engine::load_kind(&target, 0, 512, Some(17), settings, true)?;
    ensure!(
        model.qwen.is_some() && model.moe_prefill.is_some() && model.spec.is_some(),
        "draft-attached Qwen capture binding missing"
    );
    ensure!(
        !model.graphs.is_empty(),
        "capture parity gate requires declared target graphs"
    );
    model.reset()?;
    model.prepare_graphs()?;
    model.closure.expect_captures(model.graphs.len())?;
    model.check_graphs()?;
    model.reset()?;
    model.closure.ready(started)?;
    let mut draft_state = model.spec.take();
    let layers = crate::dspark::read_capture_layers(&draft, &model.config)?;
    let mut capture = Some(
        model
            .hidden_capture
            .take()
            .context("target capture missing")?,
    );
    let s = model.device.stream.clone();
    let hidden = model.config.hidden_size;
    let width = capture.as_ref().context("target capture missing")?.width;
    let pointer = capture
        .as_ref()
        .context("target capture missing")?
        .values
        .device_ptr(&s)
        .0;
    let span_rows = model
        .moe_prefill
        .as_ref()
        .context("prefill missing")?
        .reference_geometry()[0];
    let poison = bf16::from_f32(-17.0);
    let signature = |model: &Engine, rows: usize| -> Result<[Vec<u8>; 4]> {
        let logits = s.clone_dtoh(&model.work.logits)?;
        ensure!(
            logits.iter().all(|value| value.to_f32().is_finite()),
            "non-finite capture signature logits"
        );
        let mut bits = [qwen_state_bits(model)?, Vec::new(), Vec::new(), Vec::new()];
        for (index, value) in [&model.work.x, &model.work.n].into_iter().enumerate() {
            copy::bits(&s, &value.slice(..rows * hidden), &mut bits[index + 1])?;
        }
        copy::bits(&s, &model.work.logits, &mut bits[3])?;
        Ok(bits)
    };
    let prefill = |model: &mut Engine,
                   ids: &[u32],
                   trace: Option<&mut Trace>,
                   observe: bool|
     -> Result<Vec<(usize, Vec<bf16>)>> {
        let start = model.position;
        let mut observed = Vec::new();
        model.prefill_moe_chunks(ids, trace, ids.len(), &mut |engine, part| {
            if observe {
                let base = (engine.position - start) % span_rows;
                let binding = engine
                    .hidden_capture
                    .as_ref()
                    .context("target capture missing")?;
                observed.push((
                    part.len(),
                    s.clone_dtoh(
                        &binding
                            .values
                            .slice(base * width..(base + part.len()) * width),
                    )?,
                ));
            }
            Ok(())
        })?;
        Ok(observed)
    };
    let poison_capture = |model: &mut Engine| -> Result<()> {
        let binding = model
            .hidden_capture
            .as_mut()
            .context("target capture missing")?;
        ensure!(
            binding.values.device_ptr(&s).0 == pointer,
            "capture graph pointer moved"
        );
        s.memcpy_htod(&vec![poison; binding.values.len()], &mut binding.values)?;
        Ok(())
    };
    let mut defects = 0;
    let mut old_noop = 0;
    let seed: Vec<_> = (0..17).map(|i| (i * 263 + 17) as u32).collect();
    prefill(&mut model, &seed, None, false)?;
    let frequency = model
        .moe_prefill
        .as_ref()
        .context("prefill missing")?
        .capture_frequency();
    ensure!(
        frequency
            .iter()
            .all(|layer| layer.iter().all(|x| x.is_finite() && *x >= 0.0)
                && layer.iter().sum::<f64>() > 0.0),
        "capture seed frequency is invalid"
    );
    println!(
        "QWEN_CAPTURE_SEED rows=17 layers={} frequency=frozen_actual_prefill",
        frequency.len()
    );
    let pin = |model: &mut Engine| -> Result<_> {
        let slots = model.moe_slots.as_mut().context("expert slots missing")?;
        slots.pin_capture_request(&frequency)
    };
    let resident_limits = [2usize, 5, 17, 18, 35, 263]
        .into_iter()
        .map(|rows| {
            Ok((
                rows,
                model
                    .moe_prefill
                    .as_ref()
                    .context("prefill missing")?
                    .capture_resident_limit(rows)?,
            ))
        })
        .collect::<Result<std::collections::BTreeMap<_, _>>>()?;
    let placement_matches = |actual: Vec<(Tier, Option<u32>)>,
                             expected: &[(Tier, Option<u32>)],
                             phase: &str,
                             prefill_rows: Option<usize>,
                             routed: Option<&[Vec<f64>]>|
     -> Result<bool> {
        ensure!(
            actual.len() == expected.len(),
            "Runner FAIL capture placement geometry differs"
        );
        ensure!(
            prefill_rows.is_some() == routed.is_some(),
            "Runner FAIL capture activity geometry differs"
        );
        let routed = routed.map(|layers| layers.iter().flatten().copied().collect::<Vec<_>>());
        ensure!(
            routed
                .as_ref()
                .is_none_or(|counts| counts.len() == actual.len()
                    && counts
                        .iter()
                        .all(|count| count.is_finite() && *count >= 0.0)),
            "Runner FAIL capture activity is invalid"
        );
        let gpu_cpu = actual
            .iter()
            .zip(expected)
            .filter(|(a, b)| (a.0 == Tier::Gpu) != (b.0 == Tier::Gpu))
            .count();
        let storage = actual
            .iter()
            .zip(expected)
            .filter(|(a, b)| a.0 != b.0)
            .count();
        let slots = actual
            .iter()
            .zip(expected)
            .filter(|(a, b)| a.0 == Tier::Gpu && b.0 == Tier::Gpu && a.1 != b.1)
            .count();
        let limit = prefill_rows
            .map(|rows| {
                resident_limits
                    .get(&rows)
                    .copied()
                    .context("capture row count missing")
            })
            .transpose()?
            .unwrap_or(u32::MAX);
        let resident = |entry: &(Tier, Option<u32>)| {
            entry.0 == Tier::Gpu && entry.1.is_some_and(|slot| slot < limit)
        };
        let borrowed = actual
            .iter()
            .zip(expected)
            .filter(|(a, b)| resident(a) != resident(b))
            .count();
        let executed = actual
            .iter()
            .zip(expected)
            .enumerate()
            .filter(|(index, (a, b))| {
                resident(a) != resident(b)
                    && routed.as_ref().is_none_or(|counts| counts[*index] > 0.0)
            })
            .count();
        println!(
            "QWEN_CAPTURE_PLACEMENT phase={phase} gpu_cpu_mismatches={gpu_cpu} post_borrow_gpu_cpu_mismatches={borrowed} executed_post_borrow_gpu_cpu_mismatches={executed} resident_slot_limit={limit} storage_tier_changes={storage} physical_gpu_slot_changes={slots}"
        );
        Ok(gpu_cpu == 0 && executed == 0)
    };
    for rows in [18usize, 35, 263] {
        let ids: Vec<_> = (0..rows).map(|i| (i * 263 + 17) as u32).collect();
        model.reset()?;
        pin(&mut model)?;
        prefill(&mut model, &ids, None, false)?;
        model.reset()?;
        let placement = pin(&mut model)?;
        prefill(&mut model, &ids, None, false)?;
        let tail = rows % model.chunk;
        let active = if tail == 0 { model.chunk } else { tail };
        let expected = signature(&model, active)?;
        let routed = model
            .moe_prefill
            .as_ref()
            .context("prefill missing")?
            .capture_frequency();
        model.reset()?;
        ensure!(
            placement_matches(
                pin(&mut model)?,
                &placement,
                "prefill_seed",
                Some(rows),
                Some(&routed)
            )?,
            "Runner FAIL native placement differs before capture pair"
        );
        model.spec = draft_state.take();
        model.hidden_capture = capture.take();
        poison_capture(&mut model)?;
        let mut trace = Trace::default();
        let observed = prefill(&mut model, &ids, Some(&mut trace), true)?;
        let mut mismatch = 0;
        for (part, (count, values)) in observed.iter().enumerate() {
            let result = captured_trace_bits(
                values,
                (*count, hidden),
                &layers,
                &trace,
                &format!("prefill.{part}"),
                poison,
            )?;
            mismatch += result.0;
            old_noop += result.1;
        }
        let state_equal = signature(&model, active)? == expected;
        defects += usize::from(mismatch != 0 || !state_equal);
        println!(
            "QWEN_CAPTURE_PREFILL rows={rows} mixer_rows={} span_rows={span_rows} trace_bit_mismatches={mismatch} residual_norm_logits_state_bits_equal={state_equal} defects={defects}",
            model.chunk
        );
        draft_state = model.spec.take();
        capture = model.hidden_capture.take();
    }
    let prefix: Vec<_> = (0..17).map(|i| (i * 263 + 17) as u32).collect();
    for rows in [2usize, 5] {
        let ids: Vec<_> = (0..rows).map(|i| (i * 269 + 23) as u32).collect();
        let causal = |model: &mut Engine, trace: Option<&mut Trace>| -> Result<()> {
            model
                .moe_slots
                .as_mut()
                .context("expert slots missing")?
                .end_request()?;
            model.prefill_moe_chunks(&ids, trace, ids.len(), &mut |_, _| Ok(()))?;
            Ok(())
        };
        model.reset()?;
        pin(&mut model)?;
        prefill(&mut model, &prefix, None, false)?;
        causal(&mut model, None)?;
        model.reset()?;
        let placement = pin(&mut model)?;
        prefill(&mut model, &prefix, None, false)?;
        let prefix_routed = model
            .moe_prefill
            .as_ref()
            .context("prefill missing")?
            .capture_frequency();
        let before = model
            .moe_slots
            .as_ref()
            .context("expert slots missing")?
            .capture_placement()?;
        causal(&mut model, None)?;
        let expected = signature(&model, rows)?;
        let append_routed = model
            .moe_prefill
            .as_ref()
            .context("prefill missing")?
            .capture_frequency();
        model.reset()?;
        ensure!(
            placement_matches(
                pin(&mut model)?,
                &placement,
                "causal_seed",
                Some(prefix.len()),
                Some(&prefix_routed)
            )?,
            "Runner FAIL native causal placement differs"
        );
        model.spec = draft_state.take();
        model.hidden_capture = capture.take();
        prefill(&mut model, &prefix, None, false)?;
        defects += usize::from(!placement_matches(
            model
                .moe_slots
                .as_ref()
                .context("expert slots missing")?
                .capture_placement()?,
            &before,
            "causal_prefix",
            Some(rows),
            Some(&append_routed),
        )?);
        poison_capture(&mut model)?;
        let mut trace = Trace::default();
        causal(&mut model, Some(&mut trace))?;
        let binding = model
            .hidden_capture
            .as_ref()
            .context("target capture missing")?;
        let values = s.clone_dtoh(&binding.values)?;
        let result = captured_trace_bits(
            &values[..rows * width],
            (rows, hidden),
            &layers,
            &trace,
            "prefill.0",
            poison,
        )?;
        let inactive = values[rows * width..]
            .iter()
            .filter(|x| x.to_bits() != poison.to_bits())
            .count();
        old_noop += result.1;
        let state_equal = signature(&model, rows)? == expected;
        defects += usize::from(result.0 != 0 || inactive != 0 || !state_equal);
        println!(
            "QWEN_CAPTURE_CAUSAL_APPEND prefix=17 rows={rows} trace_bit_mismatches={} inactive_bit_mismatches={inactive} residual_norm_logits_state_bits_equal={state_equal} defects={defects}",
            result.0
        );
        draft_state = model.spec.take();
        capture = model.hidden_capture.take();
    }
    model.reset()?;
    pin(&mut model)?;
    prefill(&mut model, &prefix, None, false)?;
    let disabled_placement = model
        .moe_slots
        .as_ref()
        .context("expert slots missing")?
        .capture_placement()?;
    model.decode(false, None)?;
    let disabled_state = signature(&model, 1)?;
    model.spec = draft_state.take();
    model.hidden_capture = capture.take();
    model.reset()?;
    pin(&mut model)?;
    prefill(&mut model, &prefix, None, false)?;
    model.reset()?;
    pin(&mut model)?;
    prefill(&mut model, &prefix, None, false)?;
    let decode_placement = model
        .moe_slots
        .as_ref()
        .context("expert slots missing")?
        .capture_placement()?;
    defects += usize::from(!placement_matches(
        decode_placement.clone(),
        &disabled_placement,
        "decode_prefix",
        None,
        None,
    )?);
    poison_capture(&mut model)?;
    let mut trace = Trace::default();
    model.profiler_start()?;
    model.decode(false, Some((&mut trace, "decode")))?;
    let expected = signature(&model, 1)?;
    let disabled_equal = expected == disabled_state;
    defects += usize::from(!disabled_equal);
    println!(
        "QWEN_CAPTURE_DECODE rows=1 capture_off_state_bits_equal={disabled_equal} defects={defects}"
    );
    let expected_capture = s.clone_dtoh(
        &model
            .hidden_capture
            .as_ref()
            .context("target capture missing")?
            .values,
    )?;
    let result = captured_trace_bits(
        &expected_capture[..width],
        (1, hidden),
        &layers,
        &trace,
        "decode",
        poison,
    )?;
    defects += usize::from(result.0 != 0);
    old_noop += result.1;
    let graph_rows = model
        .spec
        .as_ref()
        .context("draft state missing")?
        .draft
        .config
        .verify_rows()?;
    let graph_ids: Vec<_> = (0..graph_rows).map(|row| (row * 269 + 23) as u32).collect();
    model.reset()?;
    let graph_seed = pin(&mut model)?;
    prefill(&mut model, &prefix, None, false)?;
    let graph_placement = model
        .moe_slots
        .as_ref()
        .context("expert slots missing")?
        .capture_placement()?;
    let graph_routed = model
        .moe_prefill
        .as_ref()
        .context("prefill missing")?
        .capture_frequency();
    poison_capture(&mut model)?;
    s.memcpy_htod(&graph_ids, &mut model.work.ids.slice_mut(..graph_rows))?;
    let mut verify_trace = Trace::default();
    model.run_step(
        crate::backend::Step {
            rows: graph_rows,
            input: crate::backend::Input::Ids,
            head: Head::All,
            mask: crate::backend::Mask::Causal,
        },
        Some(Target {
            trace: &mut verify_trace,
            prefix: "verify",
            skip: 0,
        }),
    )?;
    let graph_expected = signature(&model, graph_rows)?;
    let graph_capture = s.clone_dtoh(
        &model
            .hidden_capture
            .as_ref()
            .context("target capture missing")?
            .values,
    )?;
    let spec = model.spec.as_ref().context("draft state missing")?;
    let graph_logits = s.clone_dtoh(&spec.logits)?;
    let graph_predictions = s.clone_dtoh(&spec.predictions)?;
    ensure!(
        graph_logits.iter().all(|x| x.to_f32().is_finite()),
        "non-finite verify capture reference logits"
    );
    let result = captured_trace_bits(
        &graph_capture[..graph_rows * width],
        (graph_rows, hidden),
        &layers,
        &verify_trace,
        "verify",
        poison,
    )?;
    defects += usize::from(result.0 != 0);
    old_noop += result.1;
    for _ in 0..2 {
        model.reset()?;
        ensure!(
            placement_matches(
                pin(&mut model)?,
                &graph_seed,
                "graph_seed",
                Some(prefix.len()),
                Some(&graph_routed)
            )?,
            "Runner FAIL graph seed placement differs"
        );
        prefill(&mut model, &prefix, None, false)?;
        defects += usize::from(!placement_matches(
            model
                .moe_slots
                .as_ref()
                .context("expert slots missing")?
                .capture_placement()?,
            &graph_placement,
            "graph_prefix",
            None,
            None,
        )?);
        poison_capture(&mut model)?;
        s.memcpy_htod(&graph_ids, &mut model.work.ids.slice_mut(..graph_rows))?;
        model.launch_spec_graph(SpecPhase::Verify(graph_rows))?;
        let actual = s.clone_dtoh(
            &model
                .hidden_capture
                .as_ref()
                .context("target capture missing")?
                .values,
        )?;
        let spec = model.spec.as_ref().context("draft state missing")?;
        let logits = s.clone_dtoh(&spec.logits)?;
        ensure!(
            actual.iter().chain(&logits).all(|x| x.to_f32().is_finite()),
            "non-finite verify capture replay"
        );
        let equal = actual
            .iter()
            .zip(&graph_capture)
            .all(|(a, b)| a.to_bits() == b.to_bits())
            && logits
                .iter()
                .zip(&graph_logits)
                .all(|(a, b)| a.to_bits() == b.to_bits())
            && s.clone_dtoh(&spec.predictions)? == graph_predictions
            && signature(&model, graph_rows)? == graph_expected;
        defects += usize::from(!equal);
        println!(
            "QWEN_CAPTURE_GRAPH prefix=17 rows={graph_rows} phase=verify bitwise_equal={equal} defects={defects}"
        );
    }
    let original = model
        .hidden_capture
        .as_ref()
        .context("target capture missing")?
        .layer_slots
        .clone();
    draft_state = model.spec.take();
    capture = model.hidden_capture.take();
    let final_ids: Vec<_> = (0..35).map(|i| (i * 263 + 17) as u32).collect();
    model.reset()?;
    pin(&mut model)?;
    prefill(&mut model, &final_ids, None, false)?;
    model.reset()?;
    let final_placement = pin(&mut model)?;
    prefill(&mut model, &final_ids, None, false)?;
    let final_expected = signature(&model, 1)?;
    let final_routed = model
        .moe_prefill
        .as_ref()
        .context("prefill missing")?
        .capture_frequency();
    model.reset()?;
    ensure!(
        placement_matches(
            pin(&mut model)?,
            &final_placement,
            "final_seed",
            Some(final_ids.len()),
            Some(&final_routed)
        )?,
        "Runner FAIL final-tap seed placement differs"
    );
    model.spec = draft_state.take();
    model.hidden_capture = capture.take();
    let mut final_layers = layers.clone();
    let slot = final_layers.len() - 1;
    let last = model.config.num_hidden_layers - 1;
    {
        let binding = model
            .hidden_capture
            .as_mut()
            .context("target capture missing")?;
        binding.layer_slots[final_layers[slot]] = None;
        binding.layer_slots[last] = Some(u32::try_from(slot)?);
        final_layers[slot] = last;
    }
    poison_capture(&mut model)?;
    let mut final_trace = Trace::default();
    let observed = prefill(&mut model, &final_ids, Some(&mut final_trace), true)?;
    let mut final_mismatches = 0;
    for (part, (count, values)) in observed.iter().enumerate() {
        final_mismatches += captured_trace_bits(
            values,
            (*count, hidden),
            &final_layers,
            &final_trace,
            &format!("prefill.{part}"),
            poison,
        )?
        .0;
    }
    let final_actual = signature(&model, 1)?;
    for ((name, actual), expected) in ["state", "residual", "norm", "logits"]
        .into_iter()
        .zip(&final_actual)
        .zip(&final_expected)
    {
        ensure!(
            actual.len() == expected.len(),
            "final-tap signature extent differs"
        );
        let mismatch = actual.iter().zip(expected).filter(|(a, b)| a != b).count();
        println!("QWEN_CAPTURE_FINAL_COMPONENT component={name} byte_mismatches={mismatch}");
    }
    let final_equal = final_actual == final_expected;
    defects += usize::from(final_mismatches != 0 || !final_equal);
    println!(
        "QWEN_CAPTURE_FINAL_TAP layer={last} trace_bit_mismatches={final_mismatches} capture_off_state_bits_equal={final_equal} defects={defects}"
    );
    model
        .hidden_capture
        .as_mut()
        .context("target capture missing")?
        .layer_slots = original.clone();
    {
        let binding = model
            .hidden_capture
            .as_mut()
            .context("target capture missing")?;
        binding.layer_slots[layers[0]] = None;
        binding.layer_slots[layers[0] + 1] = Some(0);
    }
    model.reset()?;
    pin(&mut model)?;
    poison_capture(&mut model)?;
    let ids: Vec<_> = (0..35).map(|i| (i * 263 + 17) as u32).collect();
    let mut trace = Trace::default();
    let observed = prefill(&mut model, &ids, Some(&mut trace), true)?;
    let mut wrong = 0;
    for (part, (count, values)) in observed.iter().enumerate() {
        wrong += captured_trace_bits(
            values,
            (*count, hidden),
            &layers,
            &trace,
            &format!("prefill.{part}"),
            poison,
        )?
        .0;
    }
    model
        .hidden_capture
        .as_mut()
        .context("target capture missing")?
        .layer_slots = original;
    defects += usize::from(wrong == 0 || old_noop == 0);
    model.profiler_stop()?;
    println!(
        "QWEN_TARGET_CAPTURE prefill_cells=3 causal_append_cells=2 final_tap_cells=1 graph_replays=2 wrong_layer_bit_mismatches={wrong} old_noop_bit_mismatches={old_noop} defects={defects} {}",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "Qwen capture has {defects} finite defects");
    Ok(())
}

#[test]
#[ignore = "requires a GPU window and the MiniCPM5 target"]
fn ordinary_llama_steps_keep_tokens_on_device_gpu() -> Result<()> {
    let target = PathBuf::from(std::env::var("FF_ARGMAX_MODEL")?);
    let settings = Settings {
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: true,
        draft_model: None,
        runtime_dir: Some(PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?)),
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::kv::KvFormat::Bf16,
    };
    Engine::calibrate(&target, 0, 256, Some(16), settings.clone())?;
    let mut model = Engine::load(&target, 0, 256, Some(16), settings)?;
    let ids = [11, 7, 19];
    let first = model.prefill(&ids, None)?;
    for _ in 0..200 {
        model.decode(false, None)?;
    }
    let reference = (
        model.token()?,
        model.decode_logits()?,
        model.kv_snapshot(0, model.position())?,
    );
    for graph in [false, true] {
        model.reset()?;
        assert_eq!(model.prefill(&ids, None)?, first);
        {
            let _range = crate::backend::cuda::profile::Range::new(
                true,
                if graph {
                    c"llama_device_steps_graph"
                } else {
                    c"llama_device_steps_eager"
                },
            );
            for _ in 0..200 {
                model.step(graph)?;
            }
            model.synchronize()?;
        }
        assert_eq!(
            (
                model.token()?,
                model.decode_logits()?,
                model.kv_snapshot(0, model.position())?
            ),
            reference
        );
        model.rewind(ids.len(), first)?;
        model.step(graph)?;
        model.set_token(113)?;
        let mixed = (model.decode(graph, None)?, model.decode_logits()?);
        model.reset()?;
        model.prefill(&ids, None)?;
        model.decode(false, None)?;
        model.set_token(113)?;
        assert_eq!(mixed, (model.decode(false, None)?, model.decode_logits()?));
    }
    println!(
        "PASS 200 ordinary eager and graph device-token steps with exact KV/logits and mixed cursor operations"
    );
    Ok(())
}

fn qwen_state_bits(engine: &Engine) -> Result<Vec<u8>> {
    let s = &engine.device.stream;
    let mut bits = Vec::with_capacity(engine.state.bytes() + 32);
    for state in &engine.state.gdn {
        for buffer in [&state.s, &state.history] {
            for value in s.clone_dtoh(buffer)? {
                bits.extend_from_slice(&value.to_bits().to_le_bytes());
            }
        }
    }
    for kv in &engine.state.kv {
        for buffer in [&kv.k, &kv.v] {
            for value in s.clone_dtoh(buffer)? {
                bits.extend_from_slice(&value.to_bits().to_le_bytes());
            }
        }
    }
    for value in s.clone_dtoh(engine.state.sequence.as_ref().context("metadata missing")?)? {
        bits.extend_from_slice(&value.to_le_bytes());
    }
    for value in engine
        .qwen
        .as_ref()
        .context("Q38 runtime missing")?
        .position_values(s)?
    {
        bits.extend_from_slice(&value.to_le_bytes());
    }
    for value in s.clone_dtoh(&engine.work.token)? {
        bits.extend_from_slice(&value.to_le_bytes());
    }
    for buffer in [&engine.work.position, &engine.work.length] {
        for value in s.clone_dtoh(buffer)? {
            bits.extend_from_slice(&value.to_le_bytes());
        }
    }
    bits.extend_from_slice(&engine.position.to_le_bytes());
    Ok(bits)
}

#[test]
#[ignore = "requires a GPU window and the MiniCPM5 target"]
fn sampled_logits_use_physical_precision_gpu() -> Result<()> {
    let target = PathBuf::from(std::env::var("FF_ARGMAX_MODEL")?);
    let settings = Settings {
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: true,
        draft_model: None,
        runtime_dir: Some(PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?)),
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::kv::KvFormat::Bf16,
    };
    Engine::calibrate(&target, 0, 64, Some(16), settings.clone())?;
    let mut model = Engine::load(&target, 0, 64, Some(16), settings)?;
    model.prefill(&[3, 11, 71], None)?;
    let mut public = model.sample_buffer(200)?;
    for step in 0..200 {
        model.copy_logits(&mut public, step)?;
    }
    assert_eq!(model.check_samples(&public)?, 26_112_000);
    let stream = &model.device.stream;
    let mut sample = Logits(stream.alloc_zeros(3)?);
    for (bits, half_ok, bf16_ok) in [
        (0x7c00, false, true),
        (0xfc00, false, true),
        (0x7bff, true, true),
        (0x7f80, false, false),
        (0x3c00, true, true),
    ] {
        stream.memcpy_htod(&[bf16::from_bits(bits)], &mut sample.0.slice_mut(1..2))?;
        let words = stream.clone_dtoh(&sample.0)?;
        assert_eq!(finite_sample_words(&words, true).is_ok(), half_ok);
        assert_eq!(finite_sample_words(&words, false).is_ok(), bf16_ok);
        assert_eq!(
            model.check_samples(&sample).is_ok(),
            if model.device.info.arch.fp16_stored_half() {
                half_ok
            } else {
                bf16_ok
            }
        );
    }
    println!("PASS sampled logits 26112000 values and five raw-word controls");
    Ok(())
}

#[test]
#[ignore = "requires a GPU window and FF_ARGMAX_MODEL/FF_ARGMAX_DRAFT/FLYINGFISH_RUNTIME_DIR"]
fn target_hidden_capture_gpu() -> Result<()> {
    use cudarc::driver::DevicePtr;
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window not acknowledged"
    );
    let target = PathBuf::from(std::env::var("FF_ARGMAX_MODEL")?);
    let draft = PathBuf::from(std::env::var("FF_ARGMAX_DRAFT")?);
    let settings = Settings {
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        runtime_dir: Some(PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?)),
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::kv::KvFormat::Bf16,
    };
    let mut model = Engine::load_kind(&target, 0, 128, Some(17), settings, true)?;
    ensure!(
        model.qwen.is_none(),
        "Llama operator capture fixture required"
    );
    let layers = crate::dspark::read_capture_layers(&draft, &model.config)?;
    let mut capture = Some(HiddenCapture::new(
        &layers,
        &model.config,
        model.workspace_rows,
        &model.device.stream,
    )?);
    let s = model.device.stream.clone();
    let h = model.config.hidden_size;
    let width = capture.as_ref().context("capture missing")?.width;
    let poison = bf16::from_f32(-17.0);
    let prepare = |model: &mut Engine, start: usize, ids: &[u32]| -> Result<()> {
        model.position = start;
        model
            .device
            .stream
            .memcpy_htod(ids, &mut model.work.ids.slice_mut(..ids.len()))?;
        model
            .device
            .stream
            .memcpy_htod(&[start as i32], &mut model.work.position)?;
        model
            .device
            .stream
            .memcpy_htod(&[(start + ids.len()) as i32], &mut model.work.length)?;
        Ok(())
    };
    let run =
        |model: &mut Engine, start: usize, ids: &[u32], trace: Option<&mut Trace>| -> Result<()> {
            prepare(model, start, ids)?;
            model.forward(
                ids.len(),
                false,
                true,
                trace.map(|trace| Target {
                    trace,
                    prefix: "tap",
                    skip: 0,
                }),
            )
        };
    let state = |model: &Engine| -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for layer in &model.state.kv {
            for value in [&layer.k, &layer.v] {
                copy::bits(&s, value, &mut out)?;
            }
        }
        for value in [&model.work.x, &model.work.n, &model.work.logits] {
            copy::bits(&s, value, &mut out)?;
        }
        Ok(out)
    };
    let mut defects = 0;
    let mut cells = 0;
    let mut graph_replays = 0;
    let mut wrong_mismatches = 0;
    for prefix in [0usize, 7, 17] {
        for rows in [1usize, 2, 5, 17] {
            let ids: Vec<_> = (0..prefix + rows).map(|i| (i * 263 + 17) as u32).collect();
            model.hidden_capture = None;
            model.reset()?;
            if prefix > 0 {
                run(&mut model, 0, &ids[..prefix], None)?;
            }
            let mut baseline_trace = Trace::default();
            run(
                &mut model,
                prefix,
                &ids[prefix..],
                Some(&mut baseline_trace),
            )?;
            model.check_logits()?;
            let baseline = state(&model)?;
            model.hidden_capture = capture.take();
            model.reset()?;
            if prefix > 0 {
                run(&mut model, 0, &ids[..prefix], None)?;
            }
            let binding = model.hidden_capture.as_mut().context("capture missing")?;
            let pointer = binding.values.device_ptr(&s).0;
            s.memcpy_htod(&vec![poison; binding.values.len()], &mut binding.values)?;
            let mut trace = Trace::default();
            run(&mut model, prefix, &ids[prefix..], Some(&mut trace))?;
            model.check_logits()?;
            let binding = model.hidden_capture.as_ref().context("capture missing")?;
            let actual = s.clone_dtoh(&binding.values)?;
            ensure!(
                actual.iter().all(|x| x.to_f32().is_finite()),
                "non-finite target capture"
            );
            let mut expected = vec![poison; actual.len()];
            let mut mismatches = 0;
            for (slot, layer) in layers.iter().enumerate() {
                let name = format!("tap.layer.{layer}");
                let values = baseline_trace.values(&name)?;
                ensure!(
                    values.len() == rows * h && values.iter().all(|x| x.is_finite()),
                    "target trace shape/finiteness"
                );
                let enabled = trace.values(&name)?;
                ensure!(
                    enabled.len() == values.len() && enabled.iter().all(|x| x.is_finite()),
                    "enabled target trace shape/finiteness"
                );
                mismatches += values
                    .iter()
                    .zip(enabled)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                for row in 0..rows {
                    for d in 0..h {
                        expected[row * width + slot * h + d] = bf16::from_f32(values[row * h + d]);
                    }
                }
            }
            mismatches += actual
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            defects += usize::from(mismatches != 0 || state(&model)? != baseline);
            prepare(&mut model, prefix, &ids[prefix..])?;
            s.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let launched = model.forward(rows, false, true, None);
            let graph = s.end_capture(sys::CUgraphInstantiate_flags(0))?;
            launched?;
            let graph = graph.context("target capture graph missing")?;
            for _ in 0..2 {
                model.reset()?;
                if prefix > 0 {
                    run(&mut model, 0, &ids[..prefix], None)?;
                }
                prepare(&mut model, prefix, &ids[prefix..])?;
                let binding = model.hidden_capture.as_mut().context("capture missing")?;
                s.memcpy_htod(&vec![poison; binding.values.len()], &mut binding.values)?;
                ensure!(
                    binding.values.device_ptr(&s).0 == pointer,
                    "capture graph pointer moved"
                );
                graph.launch()?;
                s.synchronize()?;
                let values = s.clone_dtoh(
                    &model
                        .hidden_capture
                        .as_ref()
                        .context("capture missing")?
                        .values,
                )?;
                ensure!(
                    values.iter().all(|x| x.to_f32().is_finite()),
                    "non-finite graph target capture"
                );
                let mismatch = values
                    .iter()
                    .zip(&expected)
                    .any(|(a, b)| a.to_bits() != b.to_bits());
                defects += usize::from(mismatch || state(&model)? != baseline);
                graph_replays += 1;
            }
            if prefix == 7 && rows == 17 {
                let mut wrong = layers.clone();
                wrong[0] += 1;
                let mut binding =
                    HiddenCapture::new(&wrong, &model.config, model.workspace_rows, &s)?;
                s.memcpy_htod(&vec![poison; binding.values.len()], &mut binding.values)?;
                let healthy = model.hidden_capture.replace(binding);
                model.reset()?;
                run(&mut model, 0, &ids[..prefix], None)?;
                run(&mut model, prefix, &ids[prefix..], None)?;
                let values = s.clone_dtoh(
                    &model
                        .hidden_capture
                        .as_ref()
                        .context("capture missing")?
                        .values,
                )?;
                for row in 0..rows {
                    wrong_mismatches += values[row * width..row * width + h]
                        .iter()
                        .zip(&expected[row * width..row * width + h])
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                }
                defects += usize::from(wrong_mismatches == 0);
                model.hidden_capture = healthy;
            }
            println!(
                "TARGET_CAPTURE operator=Llama prefix={prefix} rows={rows} taps={layers:?} bit_mismatches={mismatches} defects={defects}"
            );
            capture = model.hidden_capture.take();
            cells += 1;
        }
    }
    println!(
        "TARGET_HIDDEN_CAPTURE operator=Llama cells={cells} graph_replays={graph_replays} wrong_layer_bit_mismatches={wrong_mismatches} defects={defects} {}",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "target capture has {defects} finite defects");
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a GPU window and the MiniCPM5 target and draft"]
fn tree_round_reuses_verified_predictions_gpu() -> Result<()> {
    for budget in [SpecBudget::Tree16, SpecBudget::Tree32, SpecBudget::Tree64] {
        let target = PathBuf::from(std::env::var("FF_ARGMAX_MODEL")?);
        let settings = Settings {
            tree_builder: TreeBuilder::Waves,
            spec_budget: budget,
            spec_graph: true,
            draft_model: Some(PathBuf::from(std::env::var("FF_ARGMAX_DRAFT")?)),
            runtime_dir: Some(PathBuf::from(std::env::var("FLYINGFISH_RUNTIME_DIR")?)),
            prefix_cache: false,
            device_budget_gib: None,
            kv_format: crate::kv::KvFormat::Bf16,
        };
        Engine::calibrate(&target, 0, 128, Some(16), settings.clone())?;
        let mut model = Engine::load(&target, 0, 128, Some(16), settings)?;
        let mut ids = vec![19, 31, 131];
        model.set_spec_graph(false)?;
        let first = loop {
            model.reset()?;
            let anchor = model.prefill(&ids, None)?;
            let round = model.spec_round(8, None, "")?;
            println!("TREE_ROUND_VERIFY_BYTES {}", round.predictions.len() * 4);
            if round.output.len() > 1 {
                break round.output[0];
            }
            ensure!(
                ids.len() < 32,
                "no accepted edge for the truncation control"
            );
            ids.push(anchor);
        };
        for graph in [false, true] {
            model.set_spec_graph(graph)?;
            for builder in [TreeBuilder::Serial, TreeBuilder::Waves] {
                model.tree_builder = builder;
                for (limit, eos) in [
                    (8, &[][..]),
                    (1, &[][..]),
                    (8, std::slice::from_ref(&first)),
                ] {
                    model.reset()?;
                    model.prefill(&ids, None)?;
                    model.set_spec_eos(eos)?;
                    let round = model.spec_round(limit, None, "")?;
                    let rows = round.predictions.len();
                    println!("TREE_ROUND_VERIFY_BYTES {}", rows * 4);
                    ensure!(
                        rows == budget.rows(),
                        "tree did not fill its production budget"
                    );
                    let state = model
                        .spec
                        .as_ref()
                        .and_then(|spec| spec.tree.as_ref())
                        .context("tree state missing")?;
                    let stream = &model.device.stream;
                    let tokens = stream.clone_dtoh(&state.ids().slice(..rows))?;
                    let ancestors = stream.clone_dtoh(&state.ancestors().slice(..rows))?;
                    let mut parents = vec![-1];
                    for (row, &mask) in ancestors.iter().enumerate().skip(1) {
                        let earlier = mask & ((1u64 << row) - 1);
                        ensure!(earlier > 0, "verified node has no parent");
                        parents.push(earlier.ilog2() as i32);
                    }
                    let tree =
                        crate::tree::Tree::edges(&tokens, &parents, ids.len(), model.capacity)?;
                    let logits = model.decode_logits()?;
                    let kv = model.kv_snapshot(0, model.position())?;
                    let continuation = model.decode(false, None)?;
                    model.reset()?;
                    model.prefill(&ids, None)?;
                    let predictions = model.verify_tree(&tree, None)?;
                    let plan = tree.select(&predictions, limit, eos)?;
                    ensure!(
                        predictions == round.predictions
                            && plan.output == round.output
                            && plan.rows == round.logits_rows
                            && plan.position == round.position,
                        "round differs from independent verification"
                    );
                    ensure!(
                        round.output[0] == first
                            && if limit == 1 || !eos.is_empty() {
                                round.output.len() == 1
                            } else {
                                round.output.len() > 1
                            },
                        "EOS/limit control did not distinguish the accepted edge"
                    );
                    ensure!(
                        model.verification_logits(plan.logits_row)? == logits,
                        "selected verification logits differ"
                    );
                    model.commit_tree(&tree, &plan, eos)?;
                    ensure!(
                        model.decode_logits()? == logits
                            && model.kv_snapshot(0, model.position())? == kv
                            && model.decode(false, None)? == continuation,
                        "public commit changed logits, committed KV or continuation"
                    );
                }
            }
        }
    }
    println!(
        "PASS tree round predictions, selected logits, committed KV and continuation for Tree16/32/64, both builders, eager and graph, limit and EOS"
    );
    Ok(())
}

#[test]
#[ignore = "requires a full-model GPU window, FF_Q38_MODEL and a calibrated FLYINGFISH_RUNTIME_DIR"]
fn q38_tail_prefill_after_ready_uses_bound_linear_bucket() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_FULL_MODEL_WINDOW").as_deref() == Ok("granted"),
        "full-model GPU window not acknowledged"
    );
    let dir = PathBuf::from(std::env::var_os("FF_Q38_MODEL").context("FF_Q38_MODEL missing")?);
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("runtime directory missing")?,
    );
    let settings = Settings {
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Tree16,
        spec_graph: false,
        draft_model: None,
        runtime_dir: Some(runtime),
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::kv::KvFormat::Bf16,
    };
    let mut engine = Engine::load_kind(&dir, 0, 128, Some(64), settings, false)?;
    engine.check_ready()?;
    let plans_before = engine.blas.fixed_plan_count();
    ensure!(
        engine.blas.has_fixed_plan(32) && !engine.blas.has_fixed_plan(31),
        "chunk64 setup did not bind the intermediate 32-row bucket"
    );
    let ids = vec![1u32; 95];
    let token = engine.prefill(&ids, None)?;
    engine.check_logits()?;
    let plans_after = engine.blas.fixed_plan_count();
    ensure!(
        plans_before == plans_after,
        "tail prefill created Lt plans after Ready: {plans_before} -> {plans_after}"
    );
    ensure!(
        token < engine.config.vocab_size as u32,
        "invalid tail token"
    );
    ensure!(!engine.poisoned, "tail prefill poisoned Ready engine");
    engine.check_ready()?;
    eprintln!(
        "Q38_TAIL_SINGLE_ARM tail31_bucket32 token={token} finite_logits=true plans_before={plans_before} plans_after={plans_after} PASS"
    );
    Ok(())
}

#[test]
fn stored_half_rows_read_as_their_bf16_values() {
    let values = [1.0f32, -2.5, 0.375];
    let mut rows = values.map(|v| half::bf16::from_bits(half::f16::from_f32(v).to_bits()));
    assert_ne!(rows[0].to_f32(), 1.0);
    super::qwen::stored_half_rows_as_bf16(&mut rows);
    assert_eq!(rows.map(half::bf16::to_f32), values);
}
