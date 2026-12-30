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
    check_rocm_video(false)?;
    assert!(check_rocm_video(true).is_err());
    // 12.5 fps Y4M header uses rational F25:2.
    let mut y4m = Vec::new();
    flyingfish::media::write_y4m(
        &mut y4m,
        2,
        2,
        flyingfish::models::magi2::rational_fps(12.5)?,
        1,
        &[0u8; 12],
    )?;
    assert!(
        std::str::from_utf8(&y4m[..40])
            .unwrap_or("")
            .contains("F25:2")
    );
    Ok(())
}

#[test]
fn video_model_detection_covers_magi2_h3_missing_and_unknown() -> Result<()> {
    let base = std::env::temp_dir().join(format!("ff-video-detect-{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base)?;
    let result = (|| -> Result<()> {
        // Unknown empty dir names expected layouts.
        let empty = base.join("empty");
        fs::create_dir_all(&empty)?;
        let msg = detect_video_model(&empty).unwrap_err().to_string();
        assert!(msg.contains("transformer/config.json") && msg.contains("base/config.json"));

        // MiniMax-H3 detected cleanly.
        let h3 = base.join("h3");
        fs::create_dir_all(h3.join("transformer"))?;
        fs::write(
            h3.join("transformer/config.json"),
            br#"{
                "_class_name": "MiniMaxH3Transformer3DModel",
                "_diffusers_version": "0.36.0.dev0",
                "num_attention_heads": 56,
                "attention_head_dim": 128,
                "hidden_size": 5376,
                "num_layers": 50,
                "num_refiner_layers": 2,
                "ffn_dim": 14336,
                "in_channels": 24,
                "audio_in_channels": 32,
                "patch_size": [1, 2, 2],
                "text_dim": 5120,
                "freq_dim": 256,
                "time_embed_hidden_dim": 5376,
                "time_embed_dim": 2688,
                "rope_freq_dim": 16,
                "rope_theta": 10000.0,
                "norm_eps": 1e-5,
                "qk_norm_eps": 1e-5,
                "final_norm_eps": 1e-5
            }"#,
        )?;
        assert_eq!(detect_video_model(&h3)?, VideoModel::MiniMaxH3);

        // MAGI-2 incomplete dir names missing components.
        let magi = base.join("magi2");
        fs::create_dir_all(magi.join("base"))?;
        let missing = detect_video_model(&magi).unwrap_err().to_string();
        assert!(
            missing.contains("base/config.json")
                && missing.contains("turbo_vae/model.safetensors")
                && missing.contains("vae/Wan2.2_VAE.pth")
                && missing.contains("ear_vae/pretrained_weight/ear_vae_44k.pyt")
        );
        Ok(())
    })();
    let _ = fs::remove_dir_all(&base);
    result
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
