use super::*;

const RATE: f64 = 0.005;
const ALPHA: f64 = 0.01;

/// Rules with uniform (mean, max) step limits, (mean, max) probes and (median, p90) ratio gates.
fn rules(steps: usize, limits: (f64, f64), probes: (f64, f64), ratios: (f64, f64)) -> Rules {
    Rules {
        hidden: None,
        logits_mean: vec![limits.0; steps],
        logits_max: vec![limits.1; steps],
        logits_source: "test".into(),
        systematic: SystemRule {
            gates: Gates {
                ratio_median_max: ratios.0,
                ratio_p90_max: ratios.1,
                outlier_binomial: Binomial {
                    p: RATE,
                    alpha: ALPHA,
                },
            },
            mean: vec![probes.0; steps],
            max: vec![probes.1; steps],
        },
    }
}

#[test]
fn reference_byte_decoding_preserves_bits_and_id_bounds() -> Result<()> {
    let bits = [
        0u32, 0x80000000, 1, 0x3f800000, 0xbf800000, 0x7f800000, 0xff800000, 0x7fc12345,
    ];
    let bytes: Vec<_> = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tensor = TensorView::new(Dtype::F32, vec![bits.len()], &bytes)?;
    assert_eq!(
        floats(tensor)?
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        bits
    );
    let bits = [0u16, 0x8000, 1, 0x3f80, 0xbf80, 0x7f80, 0xff80, 0x7fc1];
    let bytes: Vec<_> = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tensor = TensorView::new(Dtype::BF16, vec![bits.len()], &bytes)?;
    assert_eq!(
        floats(tensor)?
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        bits.map(|v| u32::from(v) << 16)
    );
    let values = [0i64, 130559, i64::from(u32::MAX)];
    let bytes: Vec<_> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tensor = TensorView::new(Dtype::I64, vec![values.len()], &bytes)?;
    assert_eq!(ids(tensor)?, [0, 130559, u32::MAX]);
    for value in [-1i64, i64::from(u32::MAX) + 1] {
        let bytes = value.to_le_bytes();
        assert!(ids(TensorView::new(Dtype::I64, vec![1], &bytes)?).is_err());
    }
    Ok(())
}

#[test]
fn systematic_gates_detect_small_but_persistent_errors() -> Result<()> {
    let rules = rules(STEPS, (0.1, 1.5), (0.01, 0.2), (1.5, 2.5));
    let make = |ratio: f64| Metrics {
        max_abs: 0.2 * ratio,
        mean_abs: 0.01 * ratio,
        rmse: 0.0,
        rel_rmse: 0.0,
        cosine: 1.0,
        peak_ref: 0.0,
        exact: false,
    };
    let mut values: Vec<_> = (0..STEPS).map(|_| make(1.25)).collect();
    assert!(rules.systematic(&values)?);
    values[0] = make(5.0);
    assert!(rules.systematic(&values)?);
    for item in &mut values[..8] {
        *item = make(3.0);
    }
    assert!(!rules.systematic(&values)?);
    let values: Vec<_> = (0..STEPS).map(|_| make(2.0)).collect();
    assert!(!rules.systematic(&values)?);
    Ok(())
}

#[test]
fn per_layer_cosine_schema_controls_acceptance() -> Result<()> {
    let limit: LayerLimit = serde_json::from_str(r#"{"rel":0.2,"cos_min":0.99}"#)?;
    let strict: LayerLimit = serde_json::from_str(r#"{"rel":0.2,"cos_min":0.999}"#)?;
    let m = metrics("test.layer", &[1.0, 0.1], &[1.0, 0.0])?;
    assert!(limit.accepts(&m));
    assert!(!strict.accepts(&m));
    assert!(serde_json::from_str::<LayerLimit>("0.2").is_err());
    assert!(serde_json::from_str::<LayerLimit>(r#"{"rel":0.2}"#).is_err());
    Ok(())
}

#[test]
fn outlier_scale_and_localized_error() -> Result<()> {
    let reference = [10000.0, 1.0, -1.0];
    let got = [10098.0, 1.0, -1.0];
    let m = metrics("test.localized", &got, &reference)?;
    assert_eq!(m.max_abs, 98.0);
    assert!(m.rel_rmse < 0.05 && m.cosine >= 0.999);
    let m = metrics("test.localized.control", &[0.0, 10.0, -1.0], &reference)?;
    assert!(m.rel_rmse > 0.05 || m.cosine < 0.999);
    Ok(())
}

#[test]
fn near_tie_and_single_step_warnings_do_not_excuse_wrong_tokens() -> Result<()> {
    let rules = rules(64, (0.1, 1.5), (0.1, 1.5), (f64::INFINITY, f64::INFINITY));
    let r = Reference {
        input: vec![0],
        greedy: vec![0],
        margins: vec![0.05],
        logits: vec![1.0, 0.95],
    };
    assert!(logits_compare(&[0.96, 0.99], &r, 0, 2, 1, &rules)?.0);
    assert!(logits_compare(&[1.0, 3.0], &r, 0, 2, 1, &rules)?.0);
    let mut r = Reference {
        input: vec![0],
        greedy: vec![0],
        margins: vec![1.5],
        logits: vec![2.0, 0.5],
    };
    r.logits.resize(64, 0.0);
    let mut got = vec![0.0; 64];
    got[..2].copy_from_slice(&[1.2, 1.3]);
    assert!(!logits_compare(&got, &r, 0, 64, 1, &rules)?.0);
    Ok(())
}

#[test]
fn outlier_counts_are_independent_per_metric_and_use_binomial_significance() -> Result<()> {
    let rules = rules(256, (0.1, 1.5), (0.1, 1.5), (f64::INFINITY, f64::INFINITY));
    let mut values: Vec<_> = (0..256)
        .map(|_| Metrics {
            max_abs: 1.0,
            mean_abs: 0.05,
            rmse: 0.0,
            rel_rmse: 0.0,
            cosine: 1.0,
            peak_ref: 0.0,
            exact: false,
        })
        .collect();
    for value in &mut values[..4] {
        value.mean_abs = 0.11;
    }
    for value in &mut values[4..8] {
        value.max_abs = 1.6;
    }
    assert!(rules.systematic(&values)?);
    values[8].mean_abs = 0.11;
    assert!(!rules.systematic(&values)?);
    values[8].mean_abs = 0.05;
    values[8].max_abs = 1.6;
    assert!(!rules.systematic(&values)?);
    Ok(())
}

#[test]
fn binomial_count_cutoffs_match_the_approved_64_and_256_step_cases() -> Result<()> {
    assert!(outlier_p_value(64, 2, RATE)? > ALPHA);
    assert!(outlier_p_value(64, 3, RATE)? < ALPHA);
    assert!(outlier_p_value(256, 4, RATE)? > ALPHA);
    assert!(outlier_p_value(256, 5, RATE)? < ALPHA);
    assert_eq!(outlier_p_value(256, 0, RATE)?, 1.0);
    assert!(outlier_p_value(64, 65, RATE).is_err());
    Ok(())
}

#[test]
fn ties_select_smallest_id_and_positive_margin() -> Result<()> {
    assert_eq!(top_two("test.ties", &[-2.0, -2.0, -3.0])?, (0, 0.0));
    assert_eq!(top_two("test.margin", &[-3.0, -1.0, -2.0])?, (1, 1.0));
    Ok(())
}

#[test]
fn saved_metrics_keep_the_main_schema_and_compare_saved_rechecks_them() -> Result<()> {
    use std::collections::BTreeSet;
    use std::fmt::Write as _;

    let metric = Metrics {
        max_abs: 0.2,
        mean_abs: 0.01,
        rmse: 0.2,
        rel_rmse: 0.0,
        cosine: 1.0,
        peak_ref: 1.0,
        exact: true,
    };
    let record = serde_json::to_string(&metric)?;
    let fields: BTreeSet<_> = serde_json::from_str::<serde_json::Value>(&record)?
        .as_object()
        .context("serialized metrics are not an object")?
        .keys()
        .cloned()
        .collect();
    let expected: BTreeSet<_> = ["cosine", "exact", "max_abs", "mean_abs", "rel_rmse"]
        .into_iter()
        .map(str::to_string)
        .collect();
    assert_eq!(fields, expected);

    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let directory = std::env::temp_dir().join(format!(
        "flyingfish-verify-saved-{}-{unique}",
        std::process::id()
    ));
    std::fs::create_dir(&directory)?;
    let fixture = directory.join("fixture.safetensors");
    let log_path = directory.join("saved.jsonl");
    std::fs::write(&fixture, [])?;
    let mut log = String::new();
    writeln!(
        log,
        "{{\"tensor\":\"hidden_states.0\",\"metrics\":{record}}}"
    )?;
    for step in 0..STEPS {
        writeln!(
            log,
            "{{\"step\":{step},\"logits\":{record},\"actual_token\":0,\"expected_token\":0,\"reference_margin\":1.0}}"
        )?;
    }
    writeln!(
        log,
        "{{\"teacher_forced\":true,\"fixture\":{}}}",
        serde_json::to_string(&fixture.to_string_lossy())?
    )?;
    std::fs::write(&log_path, log)?;
    let mut rules = rules(STEPS, (0.1, 1.5), (0.01, 0.2), (1.5, 2.5));
    rules.hidden = Some(HiddenRules {
        limits: vec![LayerLimit {
            rel: 0.2,
            cos_min: 0.99,
        }],
        source: "test".into(),
    });
    compare_saved(&fixture, &log_path, &rules)?;
    std::fs::remove_dir_all(directory)?;
    Ok(())
}

#[test]
fn full_metrics_guard_large_f64_intermediates() -> Result<()> {
    let m = metrics("test.large.finite", &[1e100], &[1e100])?;
    assert_eq!(m.cosine, 1.0);
    assert_eq!(m.rel_rmse, 0.0);
    let error = metrics("test.large.overflow", &[1e200], &[1e200])
        .map(|_| ())
        .expect_err("squared f64 norms must not overflow silently")
        .to_string();
    assert!(
        error.contains("test.large.overflow")
            && error.contains("overflow")
            && error.contains("[0]"),
        "{error}"
    );
    Ok(())
}

#[test]
fn systematic_percentile_preserves_the_zero_probe_sentinel() -> Result<()> {
    let mut ratios = vec![1.0; 63];
    ratios.push(f64::INFINITY);
    assert_eq!(systematic_percentile("test.sentinel", &ratios, 0.5)?, 1.0);
    assert_eq!(systematic_percentile("test.sentinel", &ratios, 0.9)?, 1.0);
    assert!(systematic_percentile("test.sentinel", &[f64::NAN], 0.5).is_err());
    assert!(systematic_percentile("test.sentinel", &[], 0.5).is_err());
    assert!(percentile("test.raw", &[f64::INFINITY], 0.5).is_err());
    Ok(())
}

#[test]
fn shared_comparisons_reject_nonfinite_candidate_and_reference_with_cell_and_index() {
    let cell = "shared.probe";
    let check_f32 = |candidate: &[f32], reference: &[f32], side: &str, index: usize| {
        let results = [
            max_abs_rmse(cell, candidate, reference).map(|_| ()),
            metrics(cell, candidate, reference).map(|_| ()),
            half_ulp_ratio(cell, candidate, reference, 0.0).map(|_| ()),
            bit_mismatches(cell, candidate, reference).map(|_| ()),
        ];
        for result in results {
            let message = result.expect_err("non-finite input passed").to_string();
            assert!(
                message.contains("Runner FAIL shared.probe")
                    && message.contains(&format!("{side}[{index}]")),
                "{message}"
            );
        }
    };
    check_f32(&[0.0, f32::NAN, 0.0], &[0.0, 1.0, 0.0], "candidate", 1);
    check_f32(&[0.0, 1.0, 0.0], &[0.0, 1.0, f32::INFINITY], "reference", 2);
    check_f32(
        &[0.0, 1.0, 0.0],
        &[0.0, 1.0, f32::NEG_INFINITY],
        "reference",
        2,
    );
    for (values, index) in [
        (&[0.0, f32::NAN, 0.0][..], 1),
        (&[0.0, 1.0, f32::INFINITY][..], 2),
        (&[0.0, 1.0, f32::NEG_INFINITY][..], 2),
    ] {
        let message = top_two(cell, values)
            .map(|_| ())
            .expect_err("non-finite top-two input passed")
            .to_string();
        assert!(
            message.contains("shared.probe") && message.contains(&format!("value[{index}]")),
            "{message}"
        );
    }
    let all_nan = max_abs_rmse(cell, &[f32::NAN; 2], &[0.0; 2])
        .map(|_| ())
        .expect_err("all-NaN candidate passed")
        .to_string();
    assert!(all_nan.contains("shared.probe") && all_nan.contains("candidate[0]"));

    let bf16_results = [
        bf16_ulp_max(
            cell,
            &[bf16::ZERO, bf16::NAN],
            &[bf16::ZERO, bf16::ONE],
            None,
        )
        .map(|_| ()),
        bit_mismatches(cell, &[bf16::ZERO, bf16::NAN], &[bf16::ZERO, bf16::ONE]).map(|_| ()),
    ];
    for result in bf16_results {
        let message = result.expect_err("BF16 NaN passed").to_string();
        assert!(message.contains("shared.probe") && message.contains("candidate[1]"));
    }
    let infinite = bf16_ulp_max(
        cell,
        &[bf16::MAX, bf16::MAX],
        &[bf16::MAX, bf16::INFINITY],
        None,
    )
    .map(|_| ())
    .expect_err("BF16 infinity compared as one ULP")
    .to_string();
    assert!(infinite.contains("shared.probe") && infinite.contains("reference[1]"));

    for result in [
        max_abs_rmse("shared.empty", &[] as &[f32], &[] as &[f32]).map(|_| ()),
        max_abs_rmse("shared.length", &[0.0], &[0.0, 1.0]).map(|_| ()),
        percentile("shared.percentile", &[0.0, f64::NAN], 0.5).map(|_| ()),
    ] {
        let message = result.expect_err("invalid comparison passed").to_string();
        assert!(message.contains("Runner FAIL shared."), "{message}");
    }

    let (max_abs, rmse) =
        max_abs_rmse(cell, &[1.0, 3.0], &[1.0, 1.0]).expect("finite comparison failed");
    assert_eq!((max_abs, rmse), (2.0, 2f64.sqrt()));
    let m = metrics(cell, &[1.0, 3.0], &[1.0, 1.0]).expect("finite metrics failed");
    assert_eq!(m.max_abs, 2.0);
    assert_eq!(m.mean_abs, 1.0);
    assert_eq!(m.rmse, 2f64.sqrt());
    assert_eq!(m.rel_rmse, 2f64.sqrt());
    assert_eq!(m.cosine, 4.0 / 20f64.sqrt());
    assert_eq!(m.peak_ref, 1.0);
    assert!(!m.exact);
    let (ulp, max_abs, mismatches) = bf16_ulp_max(
        cell,
        &[bf16::ONE, bf16::from_f32(2.0)],
        &[bf16::ONE, bf16::ONE],
        Some(&[0.0, 0.0]),
    )
    .expect("finite BF16 comparison failed");
    assert_eq!((ulp, max_abs, mismatches), (128, 1.0, 1));
    let (mixed, _) = max_abs_rmse(cell, &[f16::from_f32(2.0)], &[bf16::ONE])
        .expect("mixed half comparison failed");
    assert_eq!(mixed, 1.0);
}

#[test]
fn variable_length_reference_validates_ids_and_margins() -> Result<()> {
    let input = 0i64.to_le_bytes();
    let logits: Vec<u8> = [1f32, 2.0, 2.0, -1.0, 0.0, 3.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let make = |tokens: [i64; 2], margins: [f32; 2]| -> Result<Vec<u8>> {
        let tokens: Vec<u8> = tokens.into_iter().flat_map(i64::to_le_bytes).collect();
        let margins: Vec<u8> = margins.into_iter().flat_map(f32::to_le_bytes).collect();
        Ok(safetensors::tensor::serialize(
            [
                ("input_ids", TensorView::new(Dtype::I64, vec![1], &input)?),
                ("greedy_ids", TensorView::new(Dtype::I64, vec![2], &tokens)?),
                ("margins", TensorView::new(Dtype::F32, vec![2], &margins)?),
                (
                    "logits_per_step",
                    TensorView::new(Dtype::F32, vec![2, 3], &logits)?,
                ),
            ],
            None,
        )?)
    };
    let data = make([1, 2], [0.0, 3.0])?;
    let tensors = SafeTensors::deserialize(&data)?;
    assert_eq!(Reference::read_steps(&tensors, 3, 2)?.greedy, [1, 2]);
    assert!(Reference::read_steps(&tensors, 3, 64).is_err());
    let data = make([2, 2], [0.0, 3.0])?;
    assert!(Reference::read_steps(&SafeTensors::deserialize(&data)?, 3, 2).is_err());
    let data = make([1, 2], [1.0, 3.0])?;
    assert!(Reference::read_steps(&SafeTensors::deserialize(&data)?, 3, 2).is_err());
    Ok(())
}

#[test]
fn outlier_p_value_handles_long_runs_without_underflow_and_edge_metrics_are_exact() -> Result<()> {
    // Long run where (1 - rate).powi(steps) underflows f64 to 0.0 must still reject 100% outliers.
    assert!(outlier_p_value(200_000, 200_000, RATE)? < 1e-100);
    assert!(outlier_p_value(200_000, 2_000, RATE)? < 1e-100);
    assert!(outlier_p_value(200_000, 500, RATE)? > 0.99);
    assert!((outlier_p_value(4, 2, 0.5)? - 11.0 / 16.0).abs() < 1e-14);
    assert!((outlier_p_value(4, 3, 0.5)? - 5.0 / 16.0).abs() < 1e-14);

    // Overflow-safe percentile across full f64 range.
    assert_eq!(percentile("test.wide", &[-1e308, 1e308], 0.5)?, 0.0);

    // Signed-zero vectors have rel_rmse == 0 and cosine == 1.0 (not 0.0), while exact tracks bits.
    let m = metrics("test.signed_zero", &[-0.0f32, 0.0], &[0.0f32, -0.0])?;
    assert_eq!(m.max_abs, 0.0);
    assert_eq!(m.rel_rmse, 0.0);
    assert_eq!(m.cosine, 1.0);
    assert!(!m.exact);

    // BF16 -0.0 and +0.0 are 0 ULP apart; +/- min_subnormal are 2 ULP apart.
    let (ulp, max_abs, mismatches) = bf16_ulp_max(
        "test.bf16.zero",
        &[bf16::from_bits(0x8000)],
        &[bf16::ZERO],
        None,
    )?;
    assert_eq!((ulp, max_abs, mismatches), (0, 0.0, 1));
    let (ulp_sub, _, _) = bf16_ulp_max(
        "test.bf16.sub",
        &[bf16::from_bits(0x8001)],
        &[bf16::from_bits(0x0001)],
        None,
    )?;
    assert_eq!(ulp_sub, 2);

    // Fast exponent bf16_half_ulp matches 2^(floor(log2(x)) - 8) across normal and subnormal ranges.
    for x in [
        f64::from_bits(1),
        2f64.powi(-1022),
        2f64.powi(-1015),
        2f64.powi(-1014),
        2f64.powi(-30),
        0.75,
        1.0,
        1.99999,
        2.0,
        1e300,
    ] {
        assert_eq!(
            bf16_half_ulp(x),
            f64::exp2((x.log2().floor() as i32 - 8) as f64)
        );
    }
    assert_eq!(bf16_half_ulp(0.0), 0.0);
    assert_eq!(bf16_half_ulp(-1.0), 0.0);

    // logits_compare returns Err instead of panicking when step >= rules.logits_max.len().
    let short_rules = rules(1, (0.1, 1.5), (0.1, 1.5), (1.5, 2.5));
    let r = Reference {
        input: vec![0],
        greedy: vec![0, 0],
        margins: vec![1.0, 1.0],
        logits: vec![2.0, 1.0, 2.0, 1.0],
    };
    assert!(logits_compare(&[2.0, 1.0], &r, 1, 2, 0, &short_rules).is_err());
    Ok(())
}
