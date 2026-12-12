use super::*;

fn config_value() -> serde_json::Value {
    serde_json::json!({
        "model_type":"llama", "hidden_size":2048, "intermediate_size":6144,
        "num_hidden_layers":42,"num_attention_heads":16,"num_key_value_heads":2,
        "head_dim":128,"vocab_size":130560,"max_position_embeddings":131072,
        "rms_norm_eps":0.00001,"rope_theta":10000.0,"hidden_act":"silu",
        "tie_word_embeddings":false,"torch_dtype":"bfloat16","eos_token_id":[2]
    })
}

fn config() -> Result<Config> {
    Ok(serde_json::from_value(config_value())?)
}

fn draft_value() -> serde_json::Value {
    serde_json::json!({
        "model_type":"qwen3", "architectures":["Qwen3DSparkModel"], "dtype":"bfloat16",
        "hidden_size":2048, "intermediate_size":6144, "num_hidden_layers":5,
        "num_attention_heads":16, "num_key_value_heads":2, "head_dim":128,
        "vocab_size":130560, "draft_vocab_size":130560, "rms_norm_eps":1e-6,
        "block_size":7, "mask_token_id":75982, "target_layer_ids":[1,10,20,30,39],
        "num_target_layers":42, "markov_rank":256, "markov_head_type":"vanilla",
        "projector_type":"dspark", "rope_parameters":{"rope_theta":5000000.0,"rope_type":"default"}
    })
}

#[test]
#[cfg(feature = "rocm")]
fn hip_workspace_covers_every_linear_family() -> Result<()> {
    let root = test_dir("hip-profile")?;
    let result = (|| -> Result<()> {
        let model = root.join("target");
        let draft = root.join("draft");
        fs::create_dir(&model)?;
        fs::create_dir(&draft)?;
        fs::write(
            model.join("config.json"),
            serde_json::to_vec(&config_value())?,
        )?;
        fs::write(
            draft.join("config.json"),
            serde_json::to_vec(&draft_value())?,
        )?;
        let c = config()?;
        let mut missing = 0;
        for (budget, chunk, boundary, verify) in [
            (SpecBudget::Tree32, 9, 16, 32),
            (SpecBudget::Tree64, 17, 32, 64),
            (SpecBudget::Chain, 1, 8, 8),
        ] {
            let profile = Profile::hip(&c, 256, chunk, &model, Some(budget), Some(&draft))?;
            for (name, row, output, input) in [
                ("target.prefill.qkv", boundary, 2560, 2048),
                ("target.prefill.o", boundary, 2048, 2048),
                ("target.prefill.gate_up", boundary, 12288, 2048),
                ("target.prefill.down", boundary, 2048, 6144),
                ("target.decode.qkv", 1, 2560, 2048),
                ("target.decode.head", 1, 130560, 2048),
                ("target.verify.qkv", verify, 2560, 2048),
                ("target.verify.head", verify, 130560, 2048),
                ("draft.inject.fc", boundary, 2048, 10240),
                ("draft.inject.kv", boundary, 256, 2048),
                ("draft.forward.qkv", 7, 2560, 2048),
                ("draft.forward.o", 7, 2048, 2048),
                ("draft.forward.gate_up", 7, 12288, 2048),
                ("draft.forward.down", 7, 2048, 6144),
                ("draft.forward.head", 7, 130560, 2048),
                ("markov.rank", 1, 130560, 256),
            ] {
                let present = profile.linear.contains(&LinearShape {
                    rows: row,
                    output,
                    input,
                });
                println!(
                    "HIP_PROFILE_FAMILY budget={budget:?} chunk={chunk} name={name} row={row} present={present}"
                );
                missing += usize::from(!present);
            }
            let workspace = if budget == SpecBudget::Chain {
                8
            } else {
                budget.rows()
            };
            ensure!(
                profile.linear.iter().all(|s| s.rows <= workspace),
                "profile exceeds allocation"
            );
        }
        ensure!(missing == 0, "HIP profile missing family cells={missing}");
        println!("HIP_PROFILE_FAMILIES cells=48 missing=0 PASS");
        Ok(())
    })();
    fs::remove_dir_all(&root)?;
    result
}

fn test_dir(tag: &str) -> Result<std::path::PathBuf> {
    let dir = std::env::temp_dir().join(format!(
        "ff-closure-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    fs::create_dir(&dir)?;
    Ok(dir)
}

#[cfg(feature = "cuda")]
fn test_key() -> CacheKey {
    CacheKey {
        device_uuid: "test".into(),
        driver_version: "test".into(),
        binary_version: "test".into(),
        cublaslt_version: 130201,
    }
}

#[test]
#[cfg(feature = "cuda")]
fn shape_closure_covers_prefill_and_all_commits() -> Result<()> {
    let c = config()?;
    let draft_json = draft_value();
    let draft: crate::models::dspark::DraftConfig = serde_json::from_value(draft_json.clone())?;
    assert_eq!(draft.num_target_layers, 42);
    assert_eq!(draft.capture_width(), 10240);
    let draft_config = Some(&draft);
    let root = test_dir("profile")?;
    let identity = (|| -> Result<()> {
        let model = root.join("target");
        let draft_dir = root.join("draft");
        fs::create_dir(&model)?;
        fs::create_dir(&draft_dir)?;
        fs::write(
            model.join("config.json"),
            serde_json::to_vec(&config_value())?,
        )?;
        fs::write(
            draft_dir.join("config.json"),
            serde_json::to_vec(&draft_json)?,
        )?;
        let key = test_key();
        for budget in [None, Some(SpecBudget::Chain), Some(SpecBudget::Tree64)] {
            let make = |chunk| {
                Profile::new(
                    &c,
                    33824,
                    chunk,
                    budget,
                    &model,
                    budget.map(|_| draft_dir.as_path()),
                    budget.map(|_| &draft),
                )
            };
            let p16 = make(16)?;
            for chunk in [256, 32768] {
                let other = make(chunk)?;
                assert_eq!(p16, other);
                assert_eq!(p16.path(&root, &key)?, other.path(&root, &key)?);
            }
            let p8 = make(8)?;
            assert_ne!(p8, p16);
            assert_ne!(p8.path(&root, &key)?, p16.path(&root, &key)?);
        }
        // Distinct target_kv=4 / draft_kv=2 / draft_intermediate=8192 covers all 9 draft sites.
        let mut target_alt = config_value();
        target_alt["num_key_value_heads"] = 4.into();
        let c_alt: Config = serde_json::from_value(target_alt.clone())?;
        let mut draft_alt = draft_json.clone();
        draft_alt["intermediate_size"] = 8192.into();
        fs::write(model.join("config.json"), serde_json::to_vec(&target_alt)?)?;
        fs::write(
            draft_dir.join("config.json"),
            serde_json::to_vec(&draft_alt)?,
        )?;
        let d_alt = crate::models::dspark::DraftConfig::read(&draft_dir, &c_alt)?;
        let (h, f, kv, rows) = (
            d_alt.hidden_size,
            d_alt.intermediate_size,
            d_alt.num_key_value_heads * d_alt.head_dim,
            d_alt.block_size,
        );
        for budget in [SpecBudget::Chain, SpecBudget::Tree64] {
            let profile = Profile::new(
                &c_alt,
                4096,
                16,
                Some(budget),
                &model,
                Some(&draft_dir),
                Some(&d_alt),
            )?;
            for injected in 1..=injection_limit(small_rows(16, 4096), d_alt.verify_rows()?) {
                for (r, output, input) in [
                    (injected, h, d_alt.target_layer_ids.len() * h),
                    (injected, kv, h),
                    (
                        rows,
                        (d_alt.num_attention_heads + 2 * d_alt.num_key_value_heads)
                            * d_alt.head_dim,
                        h,
                    ),
                    (rows, h, h),
                    (rows, 2 * f, h),
                    (rows, h, f),
                    (rows, d_alt.vocab_size, h),
                    (1, d_alt.vocab_size, d_alt.markov_rank),
                ] {
                    assert!(profile.linear.contains(&LinearShape {
                        rows: r,
                        output,
                        input
                    }));
                    assert!(profile.pairs.contains(&(output, input)));
                }
            }
        }
        Ok(())
    })();
    fs::remove_dir_all(&root)?;
    identity?;

    assert_eq!(
        shapes(&c, small_rows(32768, 33824), None, None)?.0.len(),
        65
    );
    assert_eq!(
        shapes(
            &c,
            small_rows(32768, 33824),
            Some(SpecBudget::Chain),
            draft_config
        )?
        .0
        .len(),
        100
    );
    for budget in [SpecBudget::Chain, SpecBudget::Tree16, SpecBudget::Tree64] {
        let (linear, pairs) = shapes(&c, small_rows(32768, 33824), Some(budget), draft_config)?;
        assert!(linear.contains(&LinearShape {
            rows: 1,
            output: c.vocab_size,
            input: draft.markov_rank
        }));
        assert!(pairs.contains(&(c.vocab_size, draft.markov_rank)));
        let kinds = attention(Some(budget));
        assert_eq!(kinds.contains(&Attention::Verify), !budget.is_tree());
        assert_eq!(
            kinds,
            vec![
                Attention::Decode,
                Attention::Draft,
                if budget.is_tree() {
                    Attention::Tree
                } else {
                    Attention::Verify
                }
            ]
        );
    }
    assert_eq!(attention(None), vec![Attention::Decode]);
    for budget in [SpecBudget::Chain, SpecBudget::Tree64] {
        for chunk in [1, 16] {
            let limit = injection_limit(small_rows(chunk, 4096), draft.verify_rows()?);
            let (linear, pairs) = shapes(&c, small_rows(chunk, 4096), Some(budget), draft_config)?;
            let allowed = forward_rows(small_rows(chunk, 4096), Some(budget), draft_config)?;
            let workspace = budget.workspace_rows(chunk);
            for rows in 1..=workspace {
                let step = crate::backend::Step {
                    rows,
                    input: crate::backend::Input::Ids,
                    head: crate::backend::Head::Last,
                    mask: crate::backend::Mask::Causal,
                };
                let declared = rows > 16
                    || linear.contains(&LinearShape {
                        rows,
                        output: c.qkv_dim(),
                        input: c.hidden_size,
                    });
                assert_eq!(step.check(workspace, rows, &allowed).is_ok(), declared);
                assert_eq!(rows > 16 || allowed.contains(&rows), declared);
            }
            if budget.is_tree() {
                let rows = budget.rows();
                let parents: Vec<_> = (0..rows).map(|r| if r == 0 { -1 } else { 0 }).collect();
                let positions: Vec<_> = (0..rows).map(|r| usize::from(r != 0)).collect();
                let step = crate::backend::Step {
                    rows,
                    input: crate::backend::Input::Ids,
                    head: crate::backend::Head::All,
                    mask: crate::backend::Mask::Tree {
                        parents: &parents,
                        positions: &positions,
                    },
                };
                assert!(step.check(workspace, rows, &allowed).is_ok());
            }
            for rows in 1..=16 {
                assert_eq!(
                    linear.contains(&LinearShape {
                        rows,
                        output: 2048,
                        input: 10240
                    }),
                    rows <= limit
                );
                assert_eq!(
                    linear.contains(&LinearShape {
                        rows,
                        output: 256,
                        input: 2048
                    }),
                    rows <= limit
                );
            }
            assert!(pairs.contains(&(2048, 10240)) && pairs.contains(&(256, 2048)));
        }
    }
    let (wide, _) = shapes(
        &c,
        small_rows(32768, 33824),
        Some(SpecBudget::Tree64),
        draft_config,
    )?;
    assert!(wide.iter().all(|s| s.rows <= 16));
    let mut full = draft;
    full.block_size = 15;
    full.head_dim = 256;
    full.num_attention_heads = 8;
    full.num_key_value_heads = 2;
    let allowed = forward_rows(1, Some(SpecBudget::Chain), Some(&full))?;
    assert_eq!(allowed, BTreeSet::from([1, 15, 16]));
    let step = crate::backend::Step {
        rows: 16,
        input: crate::backend::Input::Ids,
        head: crate::backend::Head::All,
        mask: crate::backend::Mask::Causal,
    };
    assert!(step.check(16, 16, &allowed).is_ok());
    assert!(step.check(16, 16, &BTreeSet::from([1, 7, 8])).is_err());
    let (linear, _) = shapes(&c, 1, Some(SpecBudget::Chain), Some(&full))?;
    let (draft_linear, draft_pairs) = draft_shapes(&full, full.verify_rows()?);
    for rows in 1..=full.verify_rows()? {
        for shape in [
            LinearShape {
                rows,
                output: full.hidden_size,
                input: full.capture_width(),
            },
            LinearShape {
                rows,
                output: full.kv_dim(),
                input: full.hidden_size,
            },
        ] {
            assert!(linear.contains(&shape) && draft_linear.contains(&shape));
            assert!(draft_pairs.contains(&(shape.output, shape.input)));
        }
    }
    assert_eq!(draft_linear.len(), 6 + 2 * full.verify_rows()?);
    assert!(linear.contains(&LinearShape {
        rows: 16,
        output: c.vocab_size,
        input: c.hidden_size
    }));
    assert!(forward_rows(1, Some(SpecBudget::Chain), None).is_err());
    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
fn calibration_excludes_unaligned_inputs() -> Result<()> {
    let mut c = config()?;
    for (hidden, intermediate, expect_empty) in
        [(384, 768, false), (512, 640, false), (384, 640, true)]
    {
        c.hidden_size = hidden;
        c.intermediate_size = intermediate;
        c.num_attention_heads = hidden / c.head_dim;
        c.num_key_value_heads = 1;
        let mut draft: crate::models::dspark::DraftConfig = serde_json::from_value(draft_value())?;
        draft.hidden_size = hidden;
        draft.intermediate_size = intermediate;
        draft.num_attention_heads = c.num_attention_heads;
        draft.num_key_value_heads = c.num_key_value_heads;
        draft.markov_rank = 128;
        let base_pairs = BTreeSet::from([
            (c.qkv_dim(), 384),
            (384, 384),
            (1280, 384),
            (384, 640),
            (c.vocab_size, 384),
        ]);
        for budget in [None, Some(SpecBudget::Chain), Some(SpecBudget::Tree64)] {
            let (linear, pairs) = shapes(&c, small_rows(32768, 33824), budget, Some(&draft))?;
            assert_eq!(linear.is_empty(), expect_empty);
            for &shape in &linear {
                crate::backend::cuda::ops::linear::calibrate::check_extent(
                    shape,
                    shape.output * shape.input,
                    shape.rows * shape.input,
                )?;
            }
            if !hidden.is_multiple_of(256) {
                assert!(linear.iter().all(|s| s.output != c.vocab_size));
            }
            if !intermediate.is_multiple_of(256) {
                assert!(
                    !linear
                        .iter()
                        .any(|s| s.output == hidden && s.input == intermediate)
                );
            }
            assert!(!linear.iter().any(|s| s.input == 128));
            if expect_empty {
                let mut expected = base_pairs.clone();
                if budget.is_some() {
                    expected.extend([(384, 1920), (128, 384), (c.vocab_size, 128)]);
                }
                assert_eq!(pairs, expected);
            }
        }
    }
    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
fn complete_manifest_rejects_changed_cache() -> Result<()> {
    let ro = Closure::new(false, "flyingfish calibrate".into());
    let missing = std::env::current_exe()?.join("missing-choice.json");
    assert!(ro.preflight(std::slice::from_ref(&missing)).is_err());
    assert!(ro.access(&missing).is_err());
    assert_eq!(ro.measurements.get(), 0);
    assert!(!missing.exists());

    let root = test_dir("manifest")?;
    let result = (|| -> Result<()> {
        let path = root.join("choice.json");
        let published = root.join("atomic.json");
        let value = serde_json::json!({"shape":[3,5],"choice":"complete"});
        write_cache(&published, &value)?;
        let original = fs::read(&published)?;
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&original)?,
            value
        );
        let temporary = published.with_extension(format!("tmp-{}", std::process::id()));
        let invalid = std::collections::BTreeMap::from([(vec![1u8], 0u8)]);
        assert!(write_cache(&published, &invalid).is_err());
        assert_eq!(fs::read(&published)?, original);
        assert!(!temporary.exists());
        fs::write(&temporary, b"another writer")?;
        assert!(write_cache(&published, &value).is_err());
        assert_eq!(fs::read(&temporary)?, b"another writer");
        assert_eq!(fs::read(&published)?, original);
        fs::remove_file(&temporary)?;
        let directory = root.join("directory.json");
        fs::create_dir(&directory)?;
        assert!(write_cache(&directory, &value).is_err());
        assert!(directory.is_dir());
        fs::write(&path, b"original")?;
        let key = test_key();
        let profile = || Profile {
            linear: BTreeSet::new(),
            pairs: BTreeSet::new(),
            attention: attention(Some(SpecBudget::Tree16)),
            capacity: 16,
            small_rows: 16,
            budget: Some(16),
            model: "test".into(),
            draft: Some("test".into()),
        };
        let writer = Closure::new(true, "calibrate".into());
        assert!(writer.access(&path)?);
        writer.finish(profile(), &root, key.clone())?;
        let reader = Closure::new(false, "calibrate".into());
        assert!(reader.access(&path)?);
        reader.finish(profile(), &root, key.clone())?;
        fs::write(&path, b"changed")?;
        let reader = Closure::new(false, "calibrate".into());
        assert!(reader.access(&path)?);
        assert!(reader.finish(profile(), &root, key).is_err());
        assert_eq!(reader.measurements.get(), 0);
        Ok(())
    })();
    fs::remove_dir_all(root)?;
    result
}

#[test]
#[cfg(feature = "cuda")]
fn frozen_and_ready_reject_setup() -> Result<()> {
    let closure = Closure::new(false, "calibrate".into());
    assert!(closure.measurement().is_err());
    assert!(closure.capture().is_err());
    closure.stage.set(Stage::Frozen);
    closure.capture()?;
    assert!(closure.measurement().is_err());
    closure.ready(Instant::now())?;
    assert!(closure.capture().is_err());
    assert!(closure.assert_ready().is_err());

    let fixed = Closure::new(false, "fixed setup".into());
    fixed.bind_fixed()?;
    fixed.freeze_fixed()?;
    fixed.bind_fixed()?;
    fixed.expect_captures(0)?;
    fixed.ready(Instant::now())?;
    assert!(fixed.bind_fixed().is_err());
    assert!(fixed.assert_ready().is_err());
    fixed.expect_captures(0)?;
    Ok(())
}
