use super::*;

#[test]
#[cfg(feature = "cuda")]
fn driver_release_accepts_two_and_three_component_versions() -> Result<()> {
    assert_eq!(
        driver_release(
            "NVRM version: NVIDIA UNIX x86_64 Kernel Module  550.67  Tue Mar 12 23:54:15 UTC 2024"
        )?,
        "550.67"
    );
    assert_eq!(
        driver_release(
            "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64 570.133 Release Build"
        )?,
        "570.133"
    );
    assert_eq!(
        driver_release(
            "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64 595.99.02 Release Build"
        )?,
        "595.99.02"
    );
    assert!(driver_release("NVRM version: 550 Release").is_err());
    assert!(driver_release("NVRM version: 550.67.1.2 Release").is_err());
    assert!(driver_release("NVRM version: 550..67 Release").is_err());
    assert!(driver_release("NVRM version: 550.67a Release").is_err());
    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
fn multiwave_occupancy_preserves_4090_and_enables_t4_a4000() -> Result<()> {
    let key = CacheKey {
        device_uuid: "test".into(),
        driver_version: "550.67".into(),
        binary_version: "hash64-0000000000000001".into(),
        cublaslt_version: 130201,
    };
    let overflow_probe = Occupancy {
        plan: AttentionPlan {
            chunk: 256,
            qpack: 1,
            threads: 128,
            merge_threads: 256,
        },
        blocks: 1024,
        active_per_sm: usize::MAX,
    };
    assert!(overflow_probe.fits(2));
    assert_eq!(overflow_probe.waves(2), 1);

    // T4 (40 SMs, Qwen GQA=7, q_heads=28) and A4000 (48 SMs, GQA=4, q_heads=32) at bucket >= 3
    // where no candidate fits in 1 wave at active_per_sm=2.
    for (sms, q_heads, gqa, bucket, active_per_sm, expected_min_waves) in [
        (40usize, 28usize, 7usize, 3usize, 2usize, true),
        (48usize, 32usize, 4usize, 4usize, 2usize, true),
        (128usize, 16usize, 8usize, 3usize, 8usize, false),
    ] {
        let capacity = crate::backend::setup::ATTENTION_CAPACITIES[bucket];
        let lengths = attention_lengths(capacity, 0)?;
        let length = lengths[0];
        let all_plans = plans(bucket, gqa);
        let phase1: Vec<_> = all_plans
            .iter()
            .map(|&plan| Occupancy {
                plan,
                blocks: capacity.div_ceil(plan.chunk) * (q_heads / plan.qpack),
                active_per_sm,
            })
            .collect();
        let wave_limit = eligible_wave_limit(&phase1, sms);
        if expected_min_waves {
            assert!(
                wave_limit > 1,
                "expected multi-wave tier for sms={sms} q_heads={q_heads} bucket={bucket}"
            );
            assert!(phase1.iter().all(|o| !o.fits(sms)));
        } else {
            assert_eq!(wave_limit, 1, "4090 must stay strictly 1-wave");
        }
        let mut trials = Vec::new();
        for o in &phase1 {
            if o.waves(sms) <= wave_limit {
                let median_us = (trials.len() + 1) as f64;
                trials.push(Trial {
                    length,
                    plan: o.plan,
                    samples: 8,
                    median_us,
                    p10_us: median_us * 0.9,
                    p90_us: median_us * 1.1,
                    wall_ms: 1.0,
                    max_abs_error: 0.0,
                    evaluation_lengths: lengths,
                });
            }
        }
        assert!(!trials.is_empty());
        let heads = [q_heads, q_heads / gqa, 128 * (q_heads / gqa)];
        let mut cache = Cache {
            schema: 4,
            heads,
            key: key.clone(),
            winner: trials[0].plan,
            bucket,
            capacity,
            lengths: LENGTHS,
            trials,
            sms,
            phase1,
            wall_ms: 1.0,
        };
        check(&cache, &key, capacity, heads)?;
        // Stored and requested alike: no KV heads, no query heads, no KV width, and (with more than one KV head) query
        // heads or KV width that the KV heads do not divide.
        let [_, kv_heads, kv_dim] = heads;
        let mut bad = vec![
            [q_heads, 0, kv_dim],
            [0, kv_heads, kv_dim],
            [q_heads, kv_heads, 0],
        ];
        if kv_heads > 1 {
            bad.push([q_heads + 1, kv_heads, kv_dim]);
            bad.push([q_heads, kv_heads, kv_heads + 1]);
        }
        for geometry in bad {
            cache.heads = geometry;
            assert!(
                check(&cache, &key, capacity, geometry).is_err(),
                "{geometry:?}"
            );
        }
        cache.heads = heads;

        let orig_p90 = cache.trials[0].p90_us;
        cache.trials[0].p90_us = f64::NAN;
        assert!(check(&cache, &key, capacity, heads).is_err());
        cache.trials[0].p90_us = 0.0;
        assert!(check(&cache, &key, capacity, heads).is_err());
        cache.trials[0].p90_us = orig_p90;

        let orig_p10 = cache.trials[0].p10_us;
        cache.trials[0].p10_us = f64::NAN;
        assert!(check(&cache, &key, capacity, heads).is_err());
        cache.trials[0].p10_us = 0.0;
        assert!(check(&cache, &key, capacity, heads).is_err());
        cache.trials[0].p10_us = orig_p10;
    }
    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
fn sorted_percentile_matches_verify_percentile() -> Result<()> {
    for raw in [
        vec![42.5],
        vec![12.0, 3.0, 9.5, 1.25, 18.75],
        vec![7.0, 2.0, 10.0, 4.0, 8.0, 1.0, 6.0, 5.0],
    ] {
        let mut sorted = raw.clone();
        sorted.sort_by(f64::total_cmp);
        for q in [0.1, 0.5, 0.9] {
            let expected = percentile("p9.ref", &raw, q)?;
            let actual = sorted_percentile("p9.sorted", &sorted, q)?;
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
    Ok(())
}

#[test]
fn expert_cache_rejects_same_slot_bytes_different_format() -> Result<()> {
    use crate::experts::{catalogue::ExpertGeometry, plan::ServiceCell};
    use crate::model_spec::ExpertFormat;
    let key = CacheKey {
        device_uuid: "fixture".into(),
        driver_version: "fixture".into(),
        binary_version: "fixture".into(),
        cublaslt_version: 130201,
    };
    let host = ExpertHost {
        cpu: "fixture".into(),
        isa: "fixture".into(),
        affinity: "0-1".into(),
        threads: 2,
        llc_bytes: 128,
    };
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 2,
        experts: 8,
        hidden: 16,
        intermediate: 8,
        top_k: 2,
    };
    let bf16_slot =
        crate::experts::catalogue::ExpertLayout::new(ExpertFormat::Bf16, &geometry)?.slot_bytes();
    let sep_slot =
        crate::experts::catalogue::ExpertLayout::new(ExpertFormat::Bf16Separate, &geometry)?
            .slot_bytes();
    assert_eq!(bf16_slot, sep_slot);
    let cache = ExpertCache {
        schema: 4,
        form: Form::Lane16,
        expert_format: ExpertFormat::Bf16Separate,
        slot_bytes: sep_slot,
        key: key.clone(),
        peer_key: None,
        host: host.clone(),
        geometry,
        copy_engines: 2,
        ring_experts: host.ring_experts(&geometry, sep_slot)?,
        host_registration_bytes: 0,
        host_registration_seconds: [0.001, 0.0, 0.0],
        transfers: [bf16_slot, 2 * bf16_slot]
            .map(|bytes| ExpertTransfer {
                bytes,
                h2d_seconds: [0.001; 5],
                d2h_seconds: [0.002; 5],
            })
            .into(),
        peer_transfers: Vec::new(),
        service: [1, 2]
            .into_iter()
            .flat_map(|workers| {
                EXPERT_SERVICE_ROWS.into_iter().flat_map(move |rows| {
                    [1, 2].into_iter().map(move |experts| ServiceCell {
                        workers,
                        rows,
                        experts,
                        seconds: 0.001,
                    })
                })
            })
            .collect(),
    };
    cache.check(
        &key,
        None,
        &host,
        &geometry,
        ExpertFormat::Bf16Separate,
        Form::Lane16,
    )?;
    let err = cache
        .check(
            &key,
            None,
            &host,
            &geometry,
            ExpertFormat::Bf16,
            Form::Lane16,
        )
        .err()
        .context("Bf16Separate cache accepted for Bf16 request")?;
    assert!(format!("{err:#}").contains("expert calibration format"));
    Ok(())
}

#[test]
fn expert_transfer_tile_fill_and_check_match_mod251() -> Result<()> {
    for len in [0usize, 1, 250, 251, 252, 502, 4096] {
        let mut buf = vec![0xA5u8; len];
        fill_expert_transfer_pattern(&mut buf);
        for (i, &b) in buf.iter().enumerate() {
            assert_eq!(b, (i % 251) as u8);
        }
        check_expert_transfer(&buf)?;
        if len > 0 {
            for idx in [0, len / 2, len - 1] {
                buf[idx] ^= 1;
                let err = check_expert_transfer(&buf)
                    .err()
                    .context("corrupted transfer accepted")?;
                assert!(
                    format!("{err:#}").contains(&format!("expert transfer byte {idx}:")),
                    "unexpected mismatch message: {err:#}"
                );
                buf[idx] ^= 1;
            }
        }
    }
    Ok(())
}

#[test]
fn parse_cpu_list_handles_ranges_singles_and_rejects_reversed() -> Result<()> {
    let mut allowed = parse_cpu_list("0-3,8,10-12")?;
    let online = parse_cpu_list("0-1,8,11-15")?;
    allowed.retain(|cpu| online.contains(cpu));
    assert_eq!(
        allowed.into_iter().collect::<Vec<_>>(),
        vec![0, 1, 8, 11, 12]
    );
    assert!(parse_cpu_list("4-2").is_err());
    assert!(parse_cpu_list("x").is_err());
    Ok(())
}

#[test]
fn cpu_identity_names_every_distinct_processor_block() -> Result<()> {
    let x86_block = |n: usize| {
        format!(
            "processor\t: {n}\nvendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 183\nmodel name\t: fixture\nstepping\t: 1\nflags\t\t: fpu vme\n"
        )
    };
    let x86 = format!("{}\n{}", x86_block(0), x86_block(1));
    assert_eq!(
        cpu_identity(&x86)?,
        "vendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 183\nmodel name\t: fixture\nstepping\t: 1\nflags\t\t: fpu vme"
    );
    let arm64_block = |n: usize, part: &str| {
        format!(
            "processor\t: {n}\nBogoMIPS\t: 2000.00\nFeatures\t: fp asimd sve2\nCPU implementer\t: 0x41\nCPU architecture: 8\nCPU variant\t: 0x0\nCPU part\t: {part}\nCPU revision\t: 1\n"
        )
    };
    let little = "0xd87";
    let big = "0xd85";
    let mut arm64 = String::new();
    for n in 0..20 {
        let part = match n {
            5..=9 | 15..=19 => big,
            _ => little,
        };
        arm64.push_str(&arm64_block(n, part));
        arm64.push('\n');
    }
    let little_lines = "Features\t: fp asimd sve2\nCPU implementer\t: 0x41\nCPU architecture: 8\nCPU variant\t: 0x0\nCPU part\t: 0xd87\nCPU revision\t: 1";
    let big_lines = "Features\t: fp asimd sve2\nCPU implementer\t: 0x41\nCPU architecture: 8\nCPU variant\t: 0x0\nCPU part\t: 0xd85\nCPU revision\t: 1";
    let identity = cpu_identity(&arm64)?;
    assert_eq!(identity, format!("{little_lines}\n{big_lines}"));
    let other = arm64.replace("CPU part\t: 0xd85", "CPU part\t: 0xd86");
    assert_eq!(other.matches("0xd86").count(), 10);
    assert_ne!(cpu_identity(&other)?, identity);
    let error = cpu_identity("processor\t: 0\nBogoMIPS\t: 50.00\n").unwrap_err();
    assert!(format!("{error:#}").contains("host CPU identity has no hardware fields"));
    Ok(())
}
