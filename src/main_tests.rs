use super::*;

#[test]
fn image_parse_covers_size_expander_edits_and_png_output() -> Result<()> {
    let cli = Cli::try_parse_from([
        "flyingfish",
        "--model",
        "model",
        "--runtime-dir",
        "runtime",
        "--device",
        "1",
        "image",
        "--prompt",
        "a red cube",
        "--size",
        "1536x1024",
        "--seed",
        "42",
        "--expand",
        "pe",
        "--edit",
        "first.png",
        "--edit",
        "second.png",
        "-o",
        "out.png",
        "--json",
    ])?;
    assert_eq!(cli.device, 1);
    match cli.command {
        Command::Image {
            prompt,
            size,
            seed,
            expand,
            edit,
            output,
            requests,
            json,
            low_precision_attention: _,
        } => {
            assert_eq!(prompt.as_deref(), Some("a red cube"));
            assert!(requests.is_none());
            assert_eq!(size, (1536, 1024));
            assert_eq!(seed, Some(42));
            assert_eq!(expand, Some(PathBuf::from("pe")));
            assert_eq!(
                edit,
                [PathBuf::from("first.png"), PathBuf::from("second.png")]
            );
            assert_eq!(output, Some(PathBuf::from("out.png")));
            assert!(json);
        }
        _ => panic!("image subcommand was not selected"),
    }
    let help = {
        use clap::CommandFactory;
        Cli::command()
            .find_subcommand_mut("image")
            .expect("image subcommand")
            .render_help()
            .to_string()
    };
    assert!(help.contains("WIDTHxHEIGHT"), "{help}");
    assert!(help.contains("required; no documented default"), "{help}");
    assert!(help.contains("replaces the input prompt"), "{help}");
    assert!(help.contains("repeat for multiple images"), "{help}");
    assert!(help.contains("Output .png"), "{help}");
    assert!(help.contains("reference count as JSON"), "{help}");
    for invalid in ["0x1024", "1024", "1024X1024", "-1x2"] {
        assert!(parse_image_size(invalid).is_err(), "accepted {invalid}");
    }
    assert!(png_output(Path::new("out.jpg")).is_err());
    assert!(
        Cli::try_parse_from([
            "flyingfish",
            "--model",
            "model",
            "image",
            "--prompt",
            "a red cube"
        ])
        .is_err()
    );
    Ok(())
}

#[test]
fn low_precision_attention_flag_parses_without_a_value() -> Result<()> {
    let image = Cli::try_parse_from([
        "flyingfish",
        "--model",
        "model",
        "image",
        "--prompt",
        "a red cube",
        "--size",
        "1024x1024",
        "--seed",
        "1",
        "-o",
        "out.png",
        "--low-precision-attention",
    ])?;
    match image.command {
        Command::Image {
            low_precision_attention,
            ..
        } => assert!(low_precision_attention),
        _ => panic!("image subcommand was not selected"),
    }
    let image_off = Cli::try_parse_from([
        "flyingfish",
        "--model",
        "model",
        "image",
        "--prompt",
        "a red cube",
        "--size",
        "1024x1024",
        "--seed",
        "1",
        "-o",
        "out.png",
    ])?;
    match image_off.command {
        Command::Image {
            low_precision_attention,
            ..
        } => assert!(!low_precision_attention),
        _ => panic!("image subcommand was not selected"),
    }
    let video = Cli::try_parse_from([
        "flyingfish",
        "--model",
        "model",
        "video",
        "--prompt",
        "a boat",
        "--frames",
        "121",
        "--seed",
        "1",
        "-o",
        "out.y4m",
        "--low-precision-attention",
    ])?;
    match video.command {
        Command::Video {
            low_precision_attention,
            ..
        } => assert!(low_precision_attention),
        _ => panic!("video subcommand was not selected"),
    }
    let video_off = Cli::try_parse_from([
        "flyingfish",
        "--model",
        "model",
        "video",
        "--prompt",
        "a boat",
        "--frames",
        "121",
        "--seed",
        "1",
        "-o",
        "out.y4m",
    ])?;
    match video_off.command {
        Command::Video {
            low_precision_attention,
            ..
        } => assert!(!low_precision_attention),
        _ => panic!("video subcommand was not selected"),
    }
    Ok(())
}

#[test]
fn video_help_documents_required_keyframe_and_frame_rounding() {
    use clap::CommandFactory;

    let mut command = Cli::command();
    let help = command
        .find_subcommand_mut("video")
        .expect("video subcommand")
        .render_help()
        .to_string();
    assert!(help.contains("required for MiniMax-H3"), "{help}");
    assert!(help.contains("17n+5"), "{help}");
    assert!(help.contains("5-15 s at 24 fps"), "{help}");
    assert!(help.contains("requires ffmpeg on PATH"), "{help}");
    assert!(help.contains("sibling .wav"), "{help}");
}

#[test]
fn phase_one_commands_parse_audio_text_and_output_options() -> Result<()> {
    let cli = Cli::try_parse_from([
        "flyingfish",
        "--model",
        "model",
        "--runtime-dir",
        "runtime",
        "transcribe",
        "clip.wav",
        "--format",
        "json",
        "--stream",
        "--source-lang",
        "en",
        "--target-lang",
        "de",
        "--no-pnc",
        "-o",
        "transcript.json",
    ])?;
    match cli.command {
        Command::Transcribe(args) => {
            assert_eq!(args.input, PathBuf::from("clip.wav"));
            assert!(matches!(args.format, TranscriptionFormat::Json));
            assert!(args.stream);
            assert_eq!(args.source_lang, "en");
            assert_eq!(args.target_lang, "de");
            assert!(args.no_pnc);
            assert_eq!(args.output, Some(PathBuf::from("transcript.json")));
        }
        _ => panic!("transcribe subcommand was not selected"),
    }
    let cli = Cli::try_parse_from([
        "flyingfish",
        "--model",
        "model",
        "diarize",
        "meeting.wav",
        "--stream",
        "--threshold",
        "0.5",
        "-o",
        "meeting.rttm",
    ])?;
    match cli.command {
        Command::Diarize(args) => {
            assert_eq!(args.input, PathBuf::from("meeting.wav"));
            assert!(args.stream);
            assert_eq!(args.threshold, 0.5);
            assert_eq!(args.output, Some(PathBuf::from("meeting.rttm")));
        }
        _ => panic!("diarize subcommand was not selected"),
    }
    let cli = Cli::try_parse_from([
        "flyingfish",
        "--model",
        "model",
        "embed",
        "--text",
        "a red cube",
        "-o",
        "embedding.json",
    ])?;
    match cli.command {
        Command::Embed(args) => {
            assert_eq!(args.input.text.as_deref(), Some("a red cube"));
            assert_eq!(args.output, Some(PathBuf::from("embedding.json")));
        }
        _ => panic!("embed subcommand was not selected"),
    }
    Ok(())
}

#[test]
fn video_parse_covers_i2va_media_and_output_options() -> Result<()> {
    let cli = Cli::try_parse_from([
        "flyingfish",
        "--model",
        "model",
        "--runtime-dir",
        "runtime",
        "--device",
        "1",
        "video",
        "--prompt",
        "a boat",
        "--image",
        "keyframe.png",
        "--frames",
        "121",
        "--seed",
        "42",
        "--lora",
        "turbo.safetensors",
        "--gguf",
        "transformer.gguf",
        "-o",
        "out.y4m",
        "--json",
    ])?;
    assert_eq!(cli.device, 1);
    assert_eq!(cli.kernels.runtime_dir, Some(PathBuf::from("runtime")));
    match cli.command {
        Command::To3d { .. } => {}
        Command::Video {
            prompt,
            image,
            last_image,
            base_model,
            frames,
            seed,
            lora,
            gguf,
            output,
            requests,
            json,
            low_precision_attention: _,
        } => {
            assert_eq!(prompt.as_deref(), Some("a boat"));
            assert_eq!(image, Some(PathBuf::from("keyframe.png")));
            assert_eq!(frames, 121);
            assert_eq!(seed, Some(42));
            assert_eq!(lora, Some(PathBuf::from("turbo.safetensors")));
            assert!(last_image.is_none() && base_model.is_none());
            assert_eq!(gguf, Some(PathBuf::from("transformer.gguf")));
            assert_eq!(output, Some(PathBuf::from("out.y4m")));
            assert!(requests.is_none());
            assert!(json);
        }
        _ => panic!("video subcommand was not selected"),
    }
    assert!(mp4_output(Path::new("out.mp4"))?);
    assert!(!mp4_output(Path::new("out.y4m"))?);
    assert!(mp4_output(Path::new("out.avi")).is_err());
    check_rocm_video(false, false, false)?;
    for (hyperflow, gguf, multi) in [
        (true, false, false),
        (false, true, false),
        (false, false, true),
    ] {
        let error = check_rocm_video(hyperflow, gguf, multi)
            .expect_err("CUDA-only video mode must fail on ROCm")
            .to_string();
        assert!(error.contains("CUDA"), "{error}");
    }
    assert!(
        Cli::try_parse_from([
            "flyingfish",
            "--model",
            "model",
            "video",
            "--prompt",
            "a boat"
        ])
        .is_err()
    );
    Ok(())
}

#[test]
fn speak_parse_covers_text_stdin_seed_and_wav_output() -> Result<()> {
    let cli = Cli::try_parse_from([
        "flyingfish",
        "--model",
        "model",
        "--runtime-dir",
        "runtime",
        "speak",
        "-",
        "--seed",
        "7",
        "-o",
        "speech.wav",
    ])?;
    match cli.command {
        Command::Speak { text, seed, output } => {
            assert_eq!(text, "-");
            assert_eq!(seed, 7);
            assert_eq!(output, Some(PathBuf::from("speech.wav")));
        }
        _ => panic!("speak subcommand was not selected"),
    }
    let default = Cli::try_parse_from(["flyingfish", "--model", "model", "speak", "Hello"])?;
    assert!(matches!(
        default.command,
        Command::Speak {
            seed: 42,
            output: None,
            ..
        }
    ));
    Ok(())
}

#[test]
fn mtp_default_resolves_from_checkpoint_and_explicit_plain_modes() -> Result<()> {
    let args = [
        "flyingfish",
        "--model",
        "model",
        "generate",
        "--tokens",
        "1",
    ];
    assert!(matches!(
        Cli::try_parse_from(args)?.command,
        Command::Generate { mtp: None, .. }
    ));
    for depth in ["0", "1", "2", "3", "4"] {
        let cli = Cli::try_parse_from(args.into_iter().chain(["--mtp", depth]))?;
        assert!(
            matches!(cli.command, Command::Generate { mtp: Some(k), .. } if k.to_string() == depth)
        );
    }
    assert!(Cli::try_parse_from(args.into_iter().chain(["--mtp", "5"])).is_err());
    assert_eq!(resolve_mtp(None, true, false)?, Some(4));
    assert_eq!(resolve_mtp(None, false, false)?, None);
    for component in [false, true] {
        assert_eq!(resolve_mtp(Some(0), component, false)?, None);
        assert_eq!(resolve_mtp(Some(0), component, true)?, None);
        assert_eq!(resolve_mtp(None, component, true)?, None);
    }
    for depth in 1..=4 {
        assert_eq!(resolve_mtp(Some(depth), true, false)?, Some(depth));
        assert!(resolve_mtp(Some(depth), false, false).is_err());
        assert!(resolve_mtp(Some(depth), true, true).is_err());
    }
    Ok(())
}

#[test]
fn generate_graph_json_records_the_resolved_plain_mode() {
    let output = flyingfish::model::GenerationOutput {
        ids: vec![7, 8, 9],
        prefill_ms: 2.0,
        capture_ms: 1.25,
        decode_ms: 4.0,
    };
    let report = generation_report(&[1, 2], &output, "answer".into(), 5.0, true, &None, None);
    assert_eq!(
        report,
        serde_json::json!({
            "input_ids": [1, 2], "generated_ids": [7, 8, 9], "text": "answer",
            "load_ms": 5.0, "prefill_ms": 2.0, "capture_ms": 1.25,
            "decode_ms": 4.0, "decode_steps": 2, "decode_tok_s": 500.0,
            "graph": true, "dump": null, "trace_layer": 0, "mode": "plain"
        })
    );
    let first_only = flyingfish::model::GenerationOutput {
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
    assert_eq!(
        first_report.as_object().unwrap().keys().collect::<Vec<_>>(),
        report.as_object().unwrap().keys().collect::<Vec<_>>()
    );
}

#[test]
fn generation_capacity_accounts_for_prefill_token_and_capture_slot() -> Result<()> {
    for (count, required) in [(1, 4), (2, 4), (5, 7)] {
        check_generation_capacity(3, count, required)?;
        let error = check_generation_capacity(3, count, required - 1)
            .expect_err("one-row-short generation capacity must fail")
            .to_string();
        assert!(error.contains(&format!("require KV capacity {required}")));
    }
    assert!(check_generation_capacity(3, 0, 4).is_err());
    assert!(check_generation_capacity(usize::MAX, 1, usize::MAX).is_err());
    Ok(())
}
