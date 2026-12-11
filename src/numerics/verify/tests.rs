use super::*;
use half::{bf16, f16};

#[test]
fn shared_comparisons_reject_nonfinite_candidate_and_reference_with_cell_and_index() -> Result<()> {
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
    for (values, index) in [
        (&[0.0, f32::NAN, 0.0][..], 1),
        (&[0.0, 1.0, f32::INFINITY][..], 2),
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
    assert_eq!(top_two("test.ties", &[-2.0, -2.0, -3.0])?, (0, 0.0));
    assert_eq!(top_two("test.margin", &[-3.0, -1.0, -2.0])?, (1, 1.0));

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

    assert!(max_abs_rmse("shared.empty", &[] as &[f32], &[] as &[f32]).is_err());
    assert!(max_abs_rmse("shared.length", &[0.0], &[0.0, 1.0]).is_err());
    assert!(percentile("shared.percentile", &[0.0, f64::NAN], 0.5).is_err());

    let (max_abs, rmse) = max_abs_rmse(cell, &[1.0, 3.0], &[1.0, 1.0])?;
    assert_eq!((max_abs, rmse), (2.0, 2f64.sqrt()));
    let m = metrics(cell, &[1.0, 3.0], &[1.0, 1.0])?;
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
    )?;
    assert_eq!((ulp, max_abs, mismatches), (128, 1.0, 1));
    let (mixed, _) = max_abs_rmse(cell, &[f16::from_f32(2.0)], &[bf16::ONE])?;
    assert_eq!(mixed, 1.0);
    Ok(())
}
