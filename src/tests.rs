use super::*;

#[test]
fn image_parse_covers_size_expander_edits_and_png_output() -> Result<()> {
    assert_eq!(parse_image_size("1536x1024")?, (1536, 1024));
    for invalid in ["0x1024", "1024", "1024X1024", "-1x2"] {
        assert!(parse_image_size(invalid).is_err(), "accepted {invalid}");
    }
    png_output(Path::new("out.png"))?;
    assert!(png_output(Path::new("out.jpg")).is_err());
    assert!(mp4_output(Path::new("out.mp4"))?);
    assert!(!mp4_output(Path::new("out.y4m"))?);
    assert!(mp4_output(Path::new("out.avi")).is_err());
    check_rocm_video(false, false, false)?;
    for (hyperflow, gguf, multi) in [
        (true, false, false),
        (false, true, false),
        (false, false, true),
    ] {
        assert!(check_rocm_video(hyperflow, gguf, multi).is_err());
    }
    Ok(())
}

#[test]
fn mtp_default_resolves_from_checkpoint_and_explicit_plain_modes() -> Result<()> {
    assert_eq!(resolve_mtp(None, true, false)?, Some(4));
    assert_eq!(resolve_mtp(None, false, false)?, None);
    for component in [false, true] {
        assert_eq!(resolve_mtp(Some(0), component, false)?, None);
        assert_eq!(resolve_mtp(Some(0), component, true)?, None);
        assert_eq!(resolve_mtp(None, component, true)?, None);
    }
    assert_eq!(resolve_mtp(Some(2), true, false)?, Some(2));
    assert!(resolve_mtp(Some(2), false, false).is_err());
    assert!(resolve_mtp(Some(2), true, true).is_err());
    assert!(resolve_mtp(Some(5), true, false).is_err());
    Ok(())
}

#[test]
fn generate_graph_json_records_the_resolved_plain_mode() {
    let output = flyingfish::generate::model::GenerationOutput {
        ids: vec![7, 8, 9],
        prefill_ms: 2.0,
        capture_ms: 1.25,
        decode_ms: 4.0,
    };
    let report = generation_report(&[1, 2], &output, "answer".into(), 5.0, true, &None, None);
    assert_eq!(report["decode_steps"], 2);
    assert_eq!(report["decode_tok_s"], serde_json::json!(500.0));
    assert_eq!(report["mode"], "plain");
    let first_only = flyingfish::generate::model::GenerationOutput {
        ids: vec![7],
        ..output
    };
    let first_report = generation_report(
        &[1, 2],
        &first_only,
        "answer".into(),
        5.0,
        true,
        &None,
        None,
    );
    assert_eq!(first_report["decode_steps"], 0);
    assert_eq!(first_report["decode_tok_s"], serde_json::Value::Null);
}

#[test]
fn generation_capacity_accounts_for_prefill_token_and_capture_slot() -> Result<()> {
    for (count, required) in [(1, 4), (2, 4), (5, 7)] {
        check_generation_capacity(3, count, required)?;
        assert!(check_generation_capacity(3, count, required - 1).is_err());
    }
    assert!(check_generation_capacity(3, 0, 4).is_err());
    assert!(check_generation_capacity(usize::MAX, 1, usize::MAX).is_err());
    Ok(())
}
