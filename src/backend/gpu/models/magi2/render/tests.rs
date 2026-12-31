use super::*;

/// Dual-shift 16-step Euler denoising without CFG: verifies exact per-step video/audio schedules,
/// T2V updates of every frame, and I2V pinning of frame 0 to `first_frame` at `t = 0.0` before
/// and after every step (with T2V as the discriminating control).
#[test]
fn denoise_euler_t2v_and_i2v_pin_first_frame_and_separate_shifts() -> Result<()> {
    let shape = [2, 3, 2, 2]; // z=2, T=3, H=2, W=2 -> plane=4, positions=12
    let [z, t, h, w] = shape;
    let plane = h * w;
    let positions = t * plane;
    let audio_rows = 3usize;
    let text_rows = 5usize;
    let video_init: Vec<f32> = (0..z * positions).map(|i| 0.1 * i as f32).collect();
    let audio_init: Vec<f32> = (0..audio_rows * AUDIO_LATENT)
        .map(|i| -0.05 * i as f32)
        .collect();
    let first_frame: Vec<f32> = (0..z * plane).map(|i| 10.0 + i as f32).collect();

    let mut seen_times_t2v = Vec::new();
    let (v_t2v, a_t2v) = denoise_euler_raw(
        (video_init.clone(), audio_init.clone()),
        shape,
        None,
        (text_rows, 0, 16),
        (7.0, 3.0),
        |v_tok, a_lat, time| {
            seen_times_t2v.push(time.to_vec());
            // Constant unit velocity integrates exactly to init - 1.0 over t: 1.0 -> 0.0.
            Ok((vec![1.0; v_tok.len()], vec![2.0; a_lat.len()]))
        },
    )?;
    assert_eq!(seen_times_t2v.len(), 16);
    // Midpoint step 8 has video_t = 7/8 != audio_t = 3/4, text_t = 0.0.
    assert!((seen_times_t2v[8][0] - 7.0 / 8.0).abs() < 1e-6);
    assert!((seen_times_t2v[8][positions] - 3.0 / 4.0).abs() < 1e-6);
    assert!(
        seen_times_t2v[8][positions + audio_rows..]
            .iter()
            .all(|&x| x == 0.0)
    );
    for (&out, &init) in v_t2v.iter().zip(&video_init) {
        assert!((out - (init - 1.0)).abs() < 1e-5);
    }
    for (&out, &init) in a_t2v.iter().zip(&audio_init) {
        assert!((out - (init - 2.0)).abs() < 1e-5);
    }

    let mut seen_times_i2v = Vec::new();
    let (v_i2v, a_i2v) = denoise_euler_raw(
        (video_init.clone(), audio_init.clone()),
        shape,
        Some(&first_frame),
        (text_rows, 0, 16),
        (7.0, 3.0),
        |v_tok, a_lat, time| {
            seen_times_i2v.push(time.to_vec());
            // Verify frame 0 arrived clean before the forward on every single step.
            for p in 0..plane {
                for c in 0..z {
                    assert_eq!(v_tok[p * z + c], first_frame[c * plane + p]);
                }
            }
            // Return large velocity on frame 0 to prove post-step hold pins it back.
            Ok((vec![99.0; v_tok.len()], vec![2.0; a_lat.len()]))
        },
    )?;
    assert_eq!(seen_times_i2v.len(), 16);
    for step_t in &seen_times_i2v {
        assert!(step_t[..plane].iter().all(|&x| x == 0.0));
        assert!(step_t[plane..positions].iter().all(|&x| x > 0.0));
    }
    for c in 0..z {
        assert_eq!(
            &v_i2v[c * positions..c * positions + plane],
            &first_frame[c * plane..(c + 1) * plane]
        );
        for p in plane..positions {
            let expected = video_init[c * positions + p] - 99.0;
            assert!((v_i2v[c * positions + p] - expected).abs() < 1e-3);
        }
    }
    assert_eq!(a_i2v, a_t2v);
    // Discriminating control: T2V did not pin frame 0 to first_frame.
    assert_ne!(v_t2v[..plane], first_frame[..plane]);
    Ok(())
}

#[test]
fn check_fit_budget_pins_exact_and_minus_one_byte_boundaries() -> Result<()> {
    let spec = crate::models::magi2::Magi2Spec::parse(&serde_json::json!({
        "num_layers": 40, "hidden_size": 6144, "head_dim": 128,
        "num_heads_q": 64, "num_heads_kv": 8,
        "video_in_channels": 48, "audio_in_channels": 64, "text_in_channels": 5120,
        "intermediate_size": 16384, "mm_layers": [0, 1, 38, 39],
        "use_multimodal_rope": true,
        "mhc_config": {"num_stream": 4},
        "moe_config": {
            "num_experts": 256, "top_k": 8, "route_scale": 5.16, "num_heads": 16,
            "moe_layers": (2..38).collect::<Vec<_>>(),
            "expert_intermediate_size": 2048,
            "shared_expert_intermediate_size": 2048,
            "modality_specific_expert_intermediate_size": 2048,
            "split_merge_intermediate_size": 8192
        }
    }))?;
    let c = &SamplerConfig::OFFICIAL;
    let budget = SupplyBudget {
        page: 2 << 20,
        segment: 32 << 20,
        device_reserve: crate::generate::prefill::device_reserve(24 << 30),
        host_reserve: crate::generate::prefill::host_reserve(44 << 30),
        alignment: 4096,
        unified: false,
    };
    let dir = crate::test_support::TempDir::new("magi2-video-fit")?;
    let cfg = serde_json::json!({
        "decoder_causal": false, "use_unpatchify": true, "patch_size_t": 1,
        "decoder_is_dw_conv":[false,false,false,false,false], "decoder_block_out_channels":[64,128,256,512],
        "decoder_layers_per_block":[2,2,2,3,3],
        "decoder_spatio_temporal_scaling":[false,true,true,true],
        "decoder_spatio_only":[false,true,false,false],
        "out_channels":3,"latent_channels":48,"patch_size":2,"resnet_norm_eps":1e-6,
        "first_chunk_size":7,"step_size":7,"temporal_compression_ratio":4
    });
    let config = dir.path().join("config.json");
    std::fs::write(&config, serde_json::to_vec(&cfg)?)?;
    let decoder = VideoConfig::read(dir.path())?;
    let (video_work, video_host) = decoder.peak(63, 45, 80, 8);
    assert_eq!(video_host, 36 * 1280 * 720 * 3 * 10 + 4 * 9 * 45 * 80 * 48);
    assert_eq!(video_work, 6 * 9 * 36 * 40 * 32768 * 2 + 128 * 1024 * 1024);
    let no_refs = (&EncoderPeaks::default(), &decoder);
    let adapters = 525_631_488usize.next_multiple_of(budget.segment);
    let streamed = super::super::streamed_pair_bytes(&spec, &vec![true; spec.layers]);
    let slot = 6 * (spec.moe_mid() / spec.moe.heads) * spec.moe.expert_ffn;
    for (height, width) in [(512, 896), (720, 1280)] {
        for seconds in [5.0, 10.0] {
            for fps in [25.0, 12.5] {
                let (vram, host) = Pipeline::fit_requirements(
                    (&budget, 4 << 20),
                    &spec,
                    (height, width),
                    (seconds, fps),
                    256,
                    (0, 0),
                    no_refs,
                )?;
                let (frames, audio_rows) = c.latent_lengths(seconds, fps)?;
                let rows = [
                    frames * (height / c.vae_stride[1]) * (width / c.vae_stride[2]),
                    audio_rows,
                    256,
                ];
                let expected_vram =
                    super::super::forward_reservation_bytes(&spec, budget.page, rows, streamed, 1)?
                        + (34 << 20)
                        + crate::generate::prefill::pinned_mapping_bytes(
                            2,
                            budget.largest(&spec),
                            budget.page,
                            false,
                        )
                        + adapters
                        + budget.device_reserve;
                assert_eq!(vram, expected_vram);
                let ring = slot + 2 * budget.alignment;
                let future = 4
                    * ((2 + 96 + 64) * rows.iter().sum::<usize>()
                        + 3 * (48 * rows[0] + 64 * rows[1]));
                let min_host = 3 * (ring + crate::generate::prefill::pinned_host_overhead(ring))
                    + 2 * (budget.largest(&spec)
                        + crate::generate::prefill::pinned_host_overhead(budget.largest(&spec)))
                    + future
                    + budget.host_reserve;
                let available = (vram - adapters, min_host);
                assert_eq!(budget.minimum(&spec, rows, 1)?, available);
                assert_eq!(budget.select(&spec, rows, available)?.0, 1);
                assert!(
                    budget
                        .select(&spec, rows, (available.0, min_host - 1))
                        .is_err()
                );
                let pixels = height * width * 3 * (4 * frames - 3 + tail_frames(fps)?);
                let (_, video_host) = decoder.peak(frames, height / 16, width / 16, 8);
                assert!(host >= pixels + video_host + budget.host_reserve);
                assert!(host > min_host);
                println!(
                    "MAGI2_CHECK_FIT size={width}x{height} seconds={seconds} fps={fps} text_rows=256 vram={vram} host={host}"
                );
                // Exact fit passes; 1 B short on either device or host fails.
                Pipeline::verify_fit_budget(
                    (width, height),
                    (seconds, fps),
                    (vram, host),
                    (vram, host),
                )?;
                let vram_err = Pipeline::verify_fit_budget(
                    (width, height),
                    (seconds, fps),
                    (vram, host),
                    (vram - 1, host),
                )
                .unwrap_err()
                .to_string();
                assert!(vram_err.contains("device memory"));
                let host_err = Pipeline::verify_fit_budget(
                    (width, height),
                    (seconds, fps),
                    (vram, host),
                    (vram, host - 1),
                )
                .unwrap_err()
                .to_string();
                assert!(host_err.contains("host memory"));
            }
        }
    }
    // Reference encoder peak VRAM enters fit_requirements and fails at -1 B.
    let (dit_vram, _) = Pipeline::fit_requirements(
        (&budget, 4 << 20),
        &spec,
        (512, 896),
        (1.0, 12.5),
        64,
        (0, 0),
        no_refs,
    )?;
    for (label, peak, must_exceed_dit) in [
        ("img_512x2048", encoder_peak_bytes(1, 512, 2048), false),
        ("vid_4x512x896", encoder_peak_bytes(4, 512, 896), false),
        ("vid_4x720x1280", encoder_peak_bytes(4, 720, 1280), true),
        ("aud_30s", audio_encoder_peak_bytes(1_323_000), false),
        (
            "aud_boundary",
            dit_vram - adapters - budget.device_reserve + 1,
            true,
        ),
    ] {
        let mut enc = EncoderPeaks::default();
        if label.starts_with("aud_") {
            enc.audio = peak;
        } else {
            enc.image = peak;
        }
        let (vram, host) = Pipeline::fit_requirements(
            (&budget, 4 << 20),
            &spec,
            (512, 896),
            (1.0, 12.5),
            64,
            (0, 0),
            (&enc, &decoder),
        )?;
        let expected_enc = adapters + peak.next_multiple_of(budget.segment) + budget.device_reserve;
        assert_eq!(vram, dit_vram.max(expected_enc), "{label}");
        if must_exceed_dit {
            assert!(vram > dit_vram, "{label}: {vram} <= {dit_vram}");
        }
        Pipeline::verify_fit_budget((896, 512), (1.0, 12.5), (vram, host), (vram, host))?;
        let err =
            Pipeline::verify_fit_budget((896, 512), (1.0, 12.5), (vram, host), (vram - 1, host))
                .unwrap_err()
                .to_string();
        assert!(err.contains("device memory"), "{label}: {err}");
    }
    let (vram_a, host_a) = Pipeline::fit_requirements(
        (&budget, 4 << 20),
        &spec,
        (512, 896),
        (1.0, 12.5),
        64,
        (0, 1291),
        (
            &EncoderPeaks {
                audio: audio_encoder_peak_bytes(1_323_000),
                ..Default::default()
            },
            &decoder,
        ),
    )?;
    let (_, host_0) = Pipeline::fit_requirements(
        (&budget, 4 << 20),
        &spec,
        (512, 896),
        (1.0, 12.5),
        64,
        (0, 0),
        no_refs,
    )?;
    assert!(vram_a >= dit_vram && host_a > host_0);
    let ref_pixels = 377 * 512 * 896;
    let mut enc = EncoderPeaks::default();
    enc.visual(377, 512, 896);
    enc.visual(1, 1024, 1024);
    assert_eq!(enc.image_host, 15 * ref_pixels);
    assert_eq!(enc.image, encoder_peak_bytes(4, 512, 896));
    let (vr, ram) = Pipeline::fit_requirements(
        (&budget, 4 << 20),
        &spec,
        (512, 896),
        (1., 12.5),
        64,
        (95 * 32 * 56, 0),
        (&enc, &decoder),
    )?;
    assert!(ram >= 15 * ref_pixels + budget.host_reserve);
    assert!(Pipeline::verify_fit_budget((896, 512), (1., 12.5), (vr, ram), (vr, ram - 1)).is_err());
    let mut unified = budget;
    unified.unified = true;
    let (uv, uh) = Pipeline::fit_requirements(
        (&unified, 4 << 20),
        &spec,
        (720, 1280),
        (10., 25.),
        256,
        (0, 0),
        no_refs,
    )?;
    assert!(uh > uv - unified.device_reserve + unified.host_reserve);
    Ok(())
}

#[test]
fn rgb8_keeps_the_pixel_order_and_rejects_nonfinite_values() -> Result<()> {
    let mut out = [0u8; 36];
    for ch in 0..3 {
        quantize(&mut out, 3, 1, ch, &[-2., -1., 0., 0.5, 1., 2.])?;
    }
    assert_eq!(
        out[18..],
        [
            0, 0, 0, 0, 0, 0, 127, 127, 127, 191, 191, 191, 255, 255, 255, 255, 255, 255
        ]
    );
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let err = quantize(&mut out, 3, 1, 2, &[0., 0., 0., 0., bad, 0.]).unwrap_err();
        assert!(err.to_string().contains("frame=1 channel=2 row=1 column=1"));
    }
    Ok(())
}

/// Verifies `preflight_refs` computes exact decoded visual/audio row counts on
/// `vid_delayed_audio.mp4` and a 2 s AAC file (where `format.duration` estimation differed),
/// and rejects audio-less or `< 1024`-sample files before Qwen loads.
#[test]
#[ignore = "requires FF_MAGI2_R2V2B_CLIPS and ffmpeg"]
fn preflight_refs_matches_actual_rows_and_rejects_bad_audio_before_qwen() -> Result<()> {
    let clips = crate::test_support::env("FF_MAGI2_R2V2B_CLIPS")?;
    let dv = clips.join("vid_delayed_audio.mp4");
    let [st, sh, sw] = SamplerConfig::OFFICIAL.vae_stride;
    let (_, [vf, vh, vw]) = prepare_reference_video(&dv)?;
    let dv_pcm = load_reference_audio(&dv, true)?;
    let exp_vis = (1 + (vf - 1) / st) * (vh / sh) * (vw / sw);
    let exp_aud = (dv_pcm.len() / 2) / 1024;
    let groups = [ReferenceGroup::Video {
        video: dv.clone(),
        audio: Some(dv.clone()),
    }];
    let ((_, _, audios), (vis_rows, aud_rows), peak) =
        Pipeline::preflight_refs(&groups, None, (512, 896))?;
    assert_eq!(peak.image_host, 15 * vf * vh * vw);
    assert_eq!(vis_rows, exp_vis);
    assert_eq!(aud_rows, exp_aud);
    assert_eq!(audios.len(), 1);
    assert_eq!(audios[0].0.len(), dv_pcm.len());
    assert_eq!(audios[0].1, Some(0));
    // Prove old format.duration estimation disagreed on both video and audio for vid_delayed_audio.
    let pr = crate::models::magi2::probe_media(&dv)?;
    let dur = pr.duration.context("vid_delayed_audio duration")?;
    let old_aud = ((dur * SAMPLE_RATE).ceil() as usize) / 1024;
    let old_raw_f = ((dur * crate::models::magi2::REFERENCE_VIDEO_FPS).ceil() as usize).max(1);
    let old_pad_f = old_raw_f + (5 - old_raw_f % 4) % 4;
    let old_vis = (1 + (old_pad_f - 1) / st) * (vh / sh) * (vw / sw);
    assert_ne!(
        old_aud, aud_rows,
        "expected old duration audio est to differ"
    );
    assert_ne!(
        old_vis, vis_rows,
        "expected old duration video est to differ"
    );

    // 2.0 s AAC: duration estimation gives 86, actual decoded PCM gives 87.
    let tmp = crate::test_support::TempDir::new("magi2-preflight")?;
    let aac = tmp.path().join("two_sec.m4a");
    let silent = tmp.path().join("silent.mp4");
    let tiny = tmp.path().join("tiny.wav");
    for args in [
        vec![
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=2.0",
            "-ac",
            "2",
            "-c:a",
            "aac",
            aac.to_str().unwrap(),
        ],
        vec![
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x128:rate=25:duration=2.0",
            "-an",
            "-c:v",
            "libx264",
            silent.to_str().unwrap(),
        ],
        vec![
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=44100:duration=0.01",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-c:a",
            "pcm_f32le",
            tiny.to_str().unwrap(),
        ],
    ] {
        let st = std::process::Command::new("ffmpeg").args(&args).status()?;
        ensure!(st.success(), "ffmpeg failed for {args:?}");
    }
    let aac_pcm = load_reference_audio(&aac, false)?;
    let ((_, _, aac_auds), (_, aac_rows), _) =
        Pipeline::preflight_refs(&[ReferenceGroup::Audio(aac.clone())], None, (512, 896))?;
    assert_eq!(aac_rows, (aac_pcm.len() / 2) / 1024);
    assert_eq!(aac_auds[0].0.len(), aac_pcm.len());
    let aac_dur = crate::models::magi2::probe_media(&aac)?
        .duration
        .context("aac duration")?;
    let old_aac = ((aac_dur * SAMPLE_RATE).ceil() as usize) / 1024;
    println!(
        "MAGI2_PREFLIGHT dv_vis={vis_rows}(old={old_vis}) dv_aud={aud_rows}(old={old_aud}) aac_aud={aac_rows}(old={old_aac})"
    );
    assert_ne!(old_aac, aac_rows, "expected 2s AAC duration est to differ");

    // Audio-less file and <1024-sample file fail in preflight_refs before Qwen.
    assert!(
        Pipeline::preflight_refs(&[ReferenceGroup::Audio(silent.clone())], None, (512, 896))
            .is_err()
    );
    assert!(
        Pipeline::preflight_refs(
            &[ReferenceGroup::Video {
                video: dv,
                audio: Some(silent)
            }],
            None,
            (512, 896)
        )
        .is_err()
    );
    let tiny_err = Pipeline::preflight_refs(&[ReferenceGroup::Audio(tiny)], None, (512, 896))
        .unwrap_err()
        .to_string();
    assert!(
        tiny_err.contains("tiny.wav") && tiny_err.contains("1024"),
        "{tiny_err}"
    );
    Ok(())
}
