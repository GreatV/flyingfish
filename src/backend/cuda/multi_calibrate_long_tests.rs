use super::*;

#[test]
fn native_draft_calibration_words_match_the_selected_storage() -> Result<()> {
    let turing = DeviceArchitecture::Cuda(75);
    assert!(native_draft_half(&turing, false, false));
    assert!(!native_draft_half(&turing, true, false));
    assert!(!native_draft_half(&turing, false, true));
    assert!(!native_draft_half(
        &DeviceArchitecture::Cuda(89),
        false,
        false
    ));
    let source = vec![bf16::ONE, bf16::from_f32(2.0_f32.powi(-25))];
    assert_eq!(fixture_words(source.clone(), false)?, source);
    let words = fixture_words(source, true)?;
    assert_eq!([words[0].to_bits(), words[1].to_bits()], [0x3c00, 0]);
    let fine = bf16::from_bits(0x3c01);
    assert_eq!(fixture_value(fine, true), 1.0 + 1.0 / 1024.0);
    assert_eq!(fixture_value(fine, false), fine.to_f32());
    for value in [65_536.0, f32::NAN] {
        assert!(fixture_words(vec![bf16::from_f32(value)], true).is_err());
    }
    Ok(())
}

#[test]
fn uniform_scores_fail_nonuniform_gate() -> Result<()> {
    let shape = MultiShape {
        rows: 9,
        capacity: 257,
        causal: false,
    };
    let masks: Vec<_> = (0..9).map(|row| 1 | (1u64 << row)).collect();
    for (causal, ancestors) in [(true, None), (false, None), (false, Some(masks.as_slice()))] {
        let shape = MultiShape { causal, ..shape };
        let prefix = 3;
        let mut actual = Vec::new();
        let mut uniform = Vec::new();
        for row in 0..shape.rows {
            let positions: Vec<_> = (0..prefix + shape.rows)
                .filter(|&p| {
                    p < prefix
                        || (p - prefix <= row || !causal)
                            && ancestors.is_none_or(|a| a[row] & (1 << (p - prefix)) != 0)
                })
                .collect();
            for qh in 0..16 {
                let mut weighted = 0.0;
                let mut mass = 0.0;
                let mut unweighted = 0.0;
                for &pos in &positions {
                    let k = if pos.is_multiple_of(2) { 4.0 } else { -4.0 };
                    let q = if (row + qh).is_multiple_of(2) {
                        4.0
                    } else {
                        -4.0
                    };
                    let e = f64::exp(q * k / f64::sqrt(128.0));
                    weighted += e * k / 4.0;
                    unweighted += k / 4.0;
                    mass += e;
                }
                for dim in 0..128 {
                    let a = group_amplitude(qh / 8, dim);
                    actual.push((a * weighted / mass) as f32);
                    uniform.push((a * unweighted / positions.len() as f64) as f32);
                }
            }
        }
        for native_half in [false, true] {
            let encode = |value: f32| {
                if native_half {
                    bf16::from_bits(f16::from_f32(value).to_bits())
                } else {
                    bf16::from_f32(value)
                }
            };
            let mut stored: Vec<_> = actual.iter().copied().map(encode).collect();
            let uniform: Vec<_> = uniform.iter().copied().map(encode).collect();
            check_nonuniform(shape, ancestors, prefix, 64, native_half, &stored)?;
            assert!(check_nonuniform(shape, ancestors, prefix, 64, !native_half, &stored).is_err());
            assert!(check_nonuniform(shape, ancestors, prefix, 64, native_half, &uniform).is_err());
            stored[0] = encode(f32::NAN);
            assert!(check_nonuniform(shape, ancestors, prefix, 64, native_half, &stored).is_err());
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn multi_calibration_qk_gpu() -> Result<()> {
    let d = Device::new(0)?;
    let c = Config {
        model_type: "llama".into(),
        hidden_size: 2048,
        intermediate_size: 8192,
        num_hidden_layers: 1,
        num_attention_heads: 16,
        num_key_value_heads: 2,
        head_dim: 128,
        vocab_size: 128,
        max_position_embeddings: 2049,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        rope_scaling: None,
        hidden_act: "silu".into(),
        tie_word_embeddings: false,
        torch_dtype: "bfloat16".into(),
        eos_token_id: vec![1],
        attention_bias: false,
        mlp_bias: false,
    };
    d.finish_upload()?;
    for (rows, capacity, causal, tree) in [
        (1, 257, true, false),
        (8, 2048, false, false),
        (9, 2049, true, false),
        (16, 257, false, true),
    ] {
        let shape = MultiShape {
            rows,
            capacity,
            causal,
        };
        let mut masks = vec![1u64; rows];
        for r in 1..rows {
            masks[r] = masks[(r - 1) / 4] | (1 << r);
        }
        let anc = if tree {
            Some(d.stream.clone_htod(&masks)?)
        } else {
            None
        };
        let mut kinds = Vec::new();
        let mut plans = candidates(shape, tree, budget(&d, &c, shape, tree)?)?;
        plans.retain(|p| {
            if kinds.contains(&p.implementation) {
                false
            } else {
                kinds.push(p.implementation);
                true
            }
        });
        qualify_nonuniform(
            &d,
            &c,
            shape,
            anc.as_ref().map(|g| (masks.as_slice(), g)),
            &plans,
            native_draft_half(&d.info.arch, causal, tree),
        )?;
        println!(
            "PASS multi_calibration_qk rows={rows} capacity={capacity} causal={causal} tree={tree} implementations={kinds:?}"
        );
    }
    Ok(())
}

#[test]
fn measured_bucket_has_complete_candidates_and_valid_launches() -> Result<()> {
    let heads = [16, 2, 256];
    let budget = Budget {
        kv_bytes_per_token: 2 * 128 * size_of::<bf16>() * 2,
        l2_bytes: 4 << 20,
        sms: 48,
        phase1_resident: [0, 2, 1, 2],
        kv_heads: 2,
        warp: 32,
    };
    for (rows, causal, tree) in [
        (7, false, false),
        (8, true, false),
        (16, false, true),
        (64, false, true),
    ] {
        for (bucket, &capacity) in crate::backend::setup::ATTENTION_CAPACITIES
            .iter()
            .enumerate()
        {
            let shape = MultiShape {
                capacity,
                rows,
                causal,
            };
            let key = CacheKey {
                device_uuid: "test".into(),
                driver_version: "test".into(),
                binary_version: "test".into(),
                cublaslt_version: 130201,
            };
            let plans = candidates(shape, tree, budget)?;
            assert_eq!(
                plans.iter().any(|p| p.implementation.short_merge()),
                bucket < 2
            );
            let mut union = baseline_chunks(bucket, rows).to_vec();
            for variant in [MultiImpl::Tcmqa, MultiImpl::TcmqaW, MultiImpl::TcmqaWs] {
                union.extend(wave_chunks(
                    capacity,
                    rows,
                    budget.kv_heads,
                    budget,
                    variant,
                ));
            }
            union.sort_unstable();
            union.dedup();
            for variant in [MultiImpl::Tcmqa, MultiImpl::TcmqaW, MultiImpl::TcmqaWs] {
                let mut offered: Vec<_> = plans
                    .iter()
                    .filter(|p| p.implementation == variant)
                    .map(|p| p.launch.chunk)
                    .collect();
                offered.sort_unstable();
                offered.dedup();
                assert!(offered.is_empty() || offered == union);
            }
            let mut trials = Vec::new();
            for (i, plan) in plans.into_iter().enumerate() {
                assert!(
                    (2 * capacity.div_ceil(plan.launch.chunk) + plan.launch.merge_threads as usize)
                        * 4
                        <= 49152
                );
                if plan.implementation.short_merge() {
                    assert!(bucket < 2 && capacity.div_ceil(plan.launch.chunk) <= 2 * budget.warp);
                    assert!(matches!(plan.launch.merge_threads, 256 | 512));
                }
                let median_us = (i + 1) as f64;
                trials.push(Trial {
                    bucket,
                    plan,
                    samples: 1,
                    median_us,
                    p90_us: median_us,
                    p10_us: median_us,
                    max_abs_error: 0.0,
                });
            }
            let mut cache = Cache {
                key,
                heads,
                rows,
                causal,
                tree,
                winner: trials[0].plan,
                bucket,
                capacity,
                evaluation_lengths: attention_lengths(capacity, rows)?,
                schema: 5,
                lengths: LENGTHS,
                trials,
                wall_ms: 1.0,
            };
            check(&cache, &cache.key, shape, tree, budget, heads)?;
            assert!(
                check(
                    &cache,
                    &cache.key,
                    MultiShape {
                        capacity: capacity - 1,
                        ..shape
                    },
                    tree,
                    budget,
                    heads
                )
                .is_err()
            );
            cache.schema = 4;
            assert!(check(&cache, &cache.key, shape, tree, budget, heads).is_err());
            cache.schema = 5;
            for other in [[32, 2, 256], [16, 4, 512], [16, 2, 128]] {
                assert!(check(&cache, &cache.key, shape, tree, budget, other).is_err());
                assert_ne!(
                    cache_path(Path::new(""), &cache.key, bucket, shape, tree, heads),
                    cache_path(Path::new(""), &cache.key, bucket, shape, tree, other)
                );
            }
            // Stored and requested alike: degenerate geometries, then KV heads and KV bytes the budget does not hold.
            for bad in [
                [0, 2, 256],
                [16, 0, 256],
                [17, 2, 256],
                [16, 2, 0],
                [16, 2, 255],
                [16, 4, 256],
                [16, 2, 512],
            ] {
                cache.heads = bad;
                assert!(
                    check(&cache, &cache.key, shape, tree, budget, bad).is_err(),
                    "{bad:?}"
                );
            }
            cache.heads = heads;
            cache.evaluation_lengths[3] = capacity;
            assert!(check(&cache, &cache.key, shape, tree, budget, heads).is_err());
            cache.evaluation_lengths = attention_lengths(capacity, rows)?;
            cache.winner = cache.trials[1].plan;
            assert!(check(&cache, &cache.key, shape, tree, budget, heads).is_err());
            cache.winner = cache.trials[0].plan;
            cache.trials.pop();
            assert!(check(&cache, &cache.key, shape, tree, budget, heads).is_err());
        }
        assert!(
            candidates(
                MultiShape {
                    capacity: rows - 1,
                    rows,
                    causal
                },
                tree,
                budget
            )
            .is_err()
        );
    }
    Ok(())
}

#[test]
fn residency_bounds_config_timing_poison_and_length_dedup_contracts() -> Result<()> {
    let partial_budget = Budget {
        kv_bytes_per_token: 2 * 128 * size_of::<bf16>() * 2,
        l2_bytes: 4 << 20,
        sms: 48,
        phase1_resident: [0, 2, 0, 2],
        kv_heads: 2,
        warp: 32,
    };
    let plans = candidates(
        MultiShape {
            capacity: 131_072,
            rows: 16,
            causal: false,
        },
        false,
        partial_budget,
    )?;
    assert!(plans.iter().any(|p| p.implementation == MultiImpl::Tcmqa));
    assert!(plans.iter().any(|p| p.implementation == MultiImpl::TcmqaWs));
    assert!(
        !plans
            .iter()
            .any(|p| matches!(p.implementation, MultiImpl::TcmqaW | MultiImpl::TcmqaWShort))
    );

    let v1_only_budget = Budget {
        phase1_resident: [0, 0, 0, 0],
        ..partial_budget
    };
    let v1_plans = candidates(
        MultiShape {
            capacity: 16_384,
            rows: 8,
            causal: true,
        },
        false,
        v1_only_budget,
    )?;
    assert!(!v1_plans.is_empty());
    assert!(v1_plans.iter().all(|p| p.implementation == MultiImpl::V1));
    assert!(
        candidates(
            MultiShape {
                capacity: 16_384,
                rows: 7,
                causal: false,
            },
            false,
            v1_only_budget,
        )
        .is_err()
    );
    assert!(
        candidates(
            MultiShape {
                capacity: 16_384,
                rows: 17,
                causal: true,
            },
            false,
            v1_only_budget,
        )
        .is_err()
    );
    assert!(
        candidates(
            MultiShape {
                capacity: 16_384,
                rows: 0,
                causal: true,
            },
            false,
            partial_budget,
        )
        .is_err()
    );
    assert!(
        candidates(
            MultiShape {
                capacity: 16_384,
                rows: 65,
                causal: false,
            },
            false,
            partial_budget,
        )
        .is_err()
    );
    assert!(
        candidates(
            MultiShape {
                capacity: 16_384,
                rows: 16,
                causal: true,
            },
            true,
            partial_budget,
        )
        .is_err()
    );
    assert!(
        candidates(
            MultiShape {
                capacity: 16_384,
                rows: 8,
                causal: true,
            },
            false,
            Budget {
                kv_heads: 0,
                ..partial_budget
            },
        )
        .is_err()
    );

    let mut cfg = Config {
        model_type: "qwen3".into(),
        hidden_size: 2048,
        intermediate_size: 6144,
        num_hidden_layers: 1,
        num_attention_heads: 16,
        num_key_value_heads: 2,
        head_dim: 128,
        vocab_size: 151_936,
        max_position_embeddings: 131_072,
        rms_norm_eps: 1e-6,
        rope_theta: 1e6,
        rope_scaling: None,
        hidden_act: "silu".into(),
        tie_word_embeddings: false,
        torch_dtype: "bfloat16".into(),
        eos_token_id: vec![1],
        attention_bias: false,
        mlp_bias: false,
    };
    check_config(&cfg)?;
    cfg.num_attention_heads = 32;
    assert!(check_config(&cfg).is_err());
    cfg.num_attention_heads = 16;
    cfg.num_key_value_heads = 0;
    assert!(check_config(&cfg).is_err());
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 256;
    assert!(check_config(&cfg).is_err());
    cfg.head_dim = 128;
    cfg.hidden_size = 4096;
    assert!(check_config(&cfg).is_err());

    let shape = MultiShape {
        capacity: 16_384,
        rows: 8,
        causal: true,
    };
    let key = CacheKey {
        device_uuid: "test".into(),
        driver_version: "test".into(),
        binary_version: "test".into(),
        cublaslt_version: 130201,
    };
    let full_budget = Budget {
        phase1_resident: [0, 2, 1, 2],
        ..partial_budget
    };
    let bucket = attention_bucket(shape.capacity)?;
    let trials: Vec<_> = candidates(shape, false, full_budget)?
        .into_iter()
        .enumerate()
        .map(|(i, plan)| {
            let m = (i + 1) as f64;
            Trial {
                bucket,
                plan,
                samples: 4,
                median_us: m,
                p90_us: m,
                p10_us: m,
                max_abs_error: 0.0,
            }
        })
        .collect();
    let heads = [16, 2, 256];
    let mut cache = Cache {
        key: key.clone(),
        rows: shape.rows,
        causal: shape.causal,
        tree: false,
        winner: trials[0].plan,
        bucket,
        capacity: shape.capacity,
        evaluation_lengths: attention_lengths(shape.capacity, shape.rows)?,
        schema: 5,
        heads,
        lengths: LENGTHS,
        trials,
        wall_ms: 1.0,
    };
    check(&cache, &key, shape, false, full_budget, heads)?;
    let saved_m = cache.trials[0].median_us;
    cache.trials[0].p90_us = -1.0;
    assert!(check(&cache, &key, shape, false, full_budget, heads).is_err());
    cache.trials[0].p90_us = saved_m - 0.5;
    assert!(check(&cache, &key, shape, false, full_budget, heads).is_err());
    cache.trials[0].p90_us = saved_m;
    cache.trials[0].p10_us = 0.0;
    assert!(check(&cache, &key, shape, false, full_budget, heads).is_err());
    cache.trials[0].p10_us = saved_m + 0.5;
    assert!(check(&cache, &key, shape, false, full_budget, heads).is_err());
    cache.trials[0].p10_us = saved_m;
    cache.trials[0].max_abs_error = -1e-6;
    assert!(check(&cache, &key, shape, false, full_budget, heads).is_err());
    cache.trials[0].max_abs_error = 0.0;
    cache.wall_ms = -1.0;
    assert!(check(&cache, &key, shape, false, full_budget, heads).is_err());
    cache.wall_ms = 1.0;
    check(&cache, &key, shape, false, full_budget, heads)?;

    assert!(should_continue_timing(0, Duration::from_millis(100), 10));
    assert!(!should_continue_timing(4, Duration::from_millis(10), 10));
    assert!(should_continue_timing(4, Duration::from_millis(9), 10));

    let mut cur = None;
    let same_lens = attention_lengths(1024, 16)?;
    let updates: usize = same_lens
        .iter()
        .filter(|&&len| needs_length_update(&mut cur, len))
        .count();
    assert_eq!(updates, 1);
    let mut cur_distinct = None;
    let distinct_lens = attention_lengths(16_384, 8)?;
    let distinct_updates: usize = distinct_lens
        .iter()
        .filter(|&&len| needs_length_update(&mut cur_distinct, len))
        .count();
    assert_eq!(distinct_updates, 4);

    // Stale zero masks unwritten element when |expected| < uniform bound; NaN poison catches it.
    cfg.hidden_size = 2048;
    let expected = vec![5e-5f64; 2 * 128];
    let stale_zero = vec![bf16::ZERO; 16 * 128];
    let (_, ratio) = calibrate::uniform_attention_error(
        &cfg,
        stale_zero.iter().map(|v| v.to_f32()),
        &expected,
        4096,
        130_752,
        0.5,
    );
    assert!(ratio <= 1.0 && stale_zero.iter().all(|v| v.is_finite()));
    let mut poisoned = stale_zero;
    poisoned[17] = bf16::NAN;
    assert!(!poisoned.iter().all(|v| v.is_finite()));
    Ok(())
}
