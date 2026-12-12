use super::super::*;

#[test]
fn uniform_scores_fail_nonuniform_gate() -> Result<()> {
    assert!(native_draft_half(
        &DeviceArchitecture::Cuda(75),
        false,
        false
    ));
    assert!(!native_draft_half(
        &DeviceArchitecture::Cuda(75),
        true,
        false
    ));
    assert!(!native_draft_half(
        &DeviceArchitecture::Cuda(89),
        false,
        false
    ));
    for overflow in [65_536.0, f32::NAN] {
        assert!(fixture_words(vec![bf16::from_f32(overflow)], true).is_err());
    }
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
    let key = CacheKey {
        device_uuid: "test".into(),
        driver_version: "test".into(),
        binary_version: "test".into(),
        cublaslt_version: 130201,
    };
    for (rows, causal, tree) in [(7, false, false), (8, true, false), (64, false, true)] {
        for bucket in [
            0usize,
            crate::backend::setup::ATTENTION_CAPACITIES.len() - 1,
        ] {
            let capacity = crate::backend::setup::ATTENTION_CAPACITIES[bucket];
            let shape = MultiShape {
                capacity,
                rows,
                causal,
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
            let trials: Vec<_> = plans
                .into_iter()
                .enumerate()
                .map(|(i, plan)| {
                    assert!(
                        (2 * capacity.div_ceil(plan.launch.chunk)
                            + plan.launch.merge_threads as usize)
                            * 4
                            <= 49152
                    );
                    if plan.implementation.short_merge() {
                        assert!(
                            bucket < 2 && capacity.div_ceil(plan.launch.chunk) <= 2 * budget.warp
                        );
                        assert!(matches!(plan.launch.merge_threads, 256 | 512));
                    }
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
            let mut cache = Cache {
                key: key.clone(),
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
            check(&cache, &key, shape, tree, budget, heads)?;
            assert!(
                check(
                    &cache,
                    &key,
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
            for other in [[32, 2, 256], [16, 4, 512], [16, 2, 128]] {
                assert!(check(&cache, &key, shape, tree, budget, other).is_err());
                assert_ne!(
                    cache_path(Path::new(""), &key, bucket, shape, tree, heads),
                    cache_path(Path::new(""), &key, bucket, shape, tree, other)
                );
            }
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
                    check(&cache, &key, shape, tree, budget, bad).is_err(),
                    "{bad:?}"
                );
            }
            cache.heads = heads;
            let base = serde_json::to_vec(&cache)?;
            let reject = |mutate: &dyn Fn(&mut Cache)| -> Result<()> {
                let mut c: Cache = serde_json::from_slice(&base)?;
                mutate(&mut c);
                assert!(check(&c, &key, shape, tree, budget, heads).is_err());
                Ok(())
            };
            reject(&|c| c.schema = 4)?;
            reject(&|c| c.evaluation_lengths[3] = capacity)?;
            reject(&|c| c.winner = c.trials[1].plan)?;
            reject(&|c| c.trials[0].p90_us = c.trials[0].median_us - 0.5)?;
            reject(&|c| c.trials[0].p10_us = 0.0)?;
            reject(&|c| c.trials[0].p10_us = c.trials[0].median_us + 0.5)?;
            reject(&|c| c.trials[0].max_abs_error = -1e-6)?;
            reject(&|c| c.wall_ms = -1.0)?;
            reject(&|c| {
                c.trials.pop();
            })?;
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
    let partial = Budget {
        phase1_resident: [0, 2, 0, 2],
        ..budget
    };
    let partial_plans = candidates(
        MultiShape {
            capacity: 131_072,
            rows: 16,
            causal: false,
        },
        false,
        partial,
    )?;
    assert!(
        partial_plans
            .iter()
            .any(|p| p.implementation == MultiImpl::Tcmqa)
            && partial_plans
                .iter()
                .any(|p| p.implementation == MultiImpl::TcmqaWs)
            && !partial_plans
                .iter()
                .any(|p| matches!(p.implementation, MultiImpl::TcmqaW | MultiImpl::TcmqaWShort))
    );
    let v1_only = Budget {
        phase1_resident: [0, 0, 0, 0],
        ..budget
    };
    let v1_plans = candidates(
        MultiShape {
            capacity: 16_384,
            rows: 8,
            causal: true,
        },
        false,
        v1_only,
    )?;
    assert!(!v1_plans.is_empty() && v1_plans.iter().all(|p| p.implementation == MultiImpl::V1));
    for (rows, causal, tree, b) in [
        (7, false, false, v1_only),
        (17, true, false, v1_only),
        (0, true, false, partial),
        (65, false, false, partial),
        (16, true, true, partial),
        (
            8,
            true,
            false,
            Budget {
                kv_heads: 0,
                ..partial
            },
        ),
    ] {
        assert!(
            candidates(
                MultiShape {
                    capacity: 16_384,
                    rows,
                    causal
                },
                tree,
                b
            )
            .is_err()
        );
    }
    let cfg = Config {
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
    for bad_cfg in [
        Config {
            num_attention_heads: 32,
            ..cfg.clone()
        },
        Config {
            num_key_value_heads: 0,
            ..cfg.clone()
        },
        Config {
            head_dim: 256,
            ..cfg.clone()
        },
        Config {
            hidden_size: 4096,
            ..cfg.clone()
        },
    ] {
        assert!(check_config(&bad_cfg).is_err());
    }
    assert!(should_continue_timing(0, Duration::from_millis(100), 10));
    assert!(!should_continue_timing(4, Duration::from_millis(10), 10));
    assert!(should_continue_timing(4, Duration::from_millis(9), 10));
    let mut cur = None;
    assert_eq!(
        attention_lengths(1024, 16)?
            .iter()
            .filter(|&&len| needs_length_update(&mut cur, len))
            .count(),
        1
    );
    let mut cur_distinct = None;
    assert_eq!(
        attention_lengths(16_384, 8)?
            .iter()
            .filter(|&&len| needs_length_update(&mut cur_distinct, len))
            .count(),
        4
    );
    Ok(())
}
