use super::super::*;
use crate::media::vision_input::ImageGrid;

#[test]
fn raw_half_waveform_range_and_storage() -> Result<()> {
    let words = raw_half_samples(&[1.0, 0.5, -0.0, -65504.0, 65504.0])?;
    assert_eq!(
        words.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [0x3c00, 0x3800, 0x8000, 0xfbff, 0x7bff]
    );
    assert_eq!(words[0].to_f32() / words[1].to_f32(), 256.0);
    for value in [
        65505.0,
        -65505.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ] {
        assert!(raw_half_samples(&[1.0, value]).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "requires an admitted GPU for raw waveform normalization, projection and splice"]
fn raw_audio_norm_projection_and_splice_gpu() -> Result<()> {
    use crate::backend::gpu::calibrate::closure::Closure;
    use crate::backend::gpu::ops::common::Ops;
    let spec = ModelSpec::gemma4(
        &serde_json::from_str(include_str!(
            "../../../../../../tests/data/gemma4-12b-config.json"
        ))?,
        &serde_json::Value::Null,
    )?;
    let Some(AudioConfig::Raw(cfg)) = spec.audio.as_ref() else {
        anyhow::bail!("unified raw audio config missing")
    };
    let (frame, width) = (cfg.frame as usize, cfg.output as usize);
    assert_eq!((frame, width), (640, 3840));
    let device = Device::new(0)?;
    let s = &device.stream;
    let fp16 = device.info.arch.fp16_stored_half();
    let common = CommonOpsRef::new(&device.ctx)?;
    let mut blas = Blas::new(
        &device,
        &Ops::new(&device.ctx)?,
        &std::env::temp_dir(),
        std::rc::Rc::new(Closure::new(false, "raw audio gate".into())),
    )?;
    let mut weight = vec![bf16::ZERO; width * frame];
    for (out, row) in weight.chunks_exact_mut(frame).enumerate() {
        row[out * 37 % frame] = bf16::from_f32(if out % 2 == 0 { 1.0 } else { -0.5 });
    }
    let runtime = RawAudioEmbedder::new(cfg, &device, common.clone(), s.clone_htod(&weight)?)?;
    let physical = |v: f32| {
        if fp16 {
            half::f16::from_f32(v).to_f32()
        } else {
            bf16::from_f32(v).to_f32()
        }
    };
    let palette = [1.0, 0.5, -0.25, 2.0, -0.125, 0.125, -1.0];
    let samples: Vec<_> = (0..4 * frame)
        .map(|i| palette[(i * 37 + i / frame * 31) % 7])
        .collect();
    let clips = [
        AudioClip {
            features: &samples[..3 * frame],
            mask: &[true, false, true],
        },
        AudioClip {
            features: &samples[3 * frame..],
            mask: &[true],
        },
    ];
    let pixels = vec![0.5; 6912];
    let grids = [ImageGrid { t: 1, h: 1, w: 1 }];
    let mut expected_norm = Vec::new();
    let mut expected_features = Vec::new();
    for index in [0, 2, 3] {
        let x = &samples[index * frame..(index + 1) * frame];
        let second_moment = x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / frame as f64;
        let rms = (second_moment + f64::from(cfg.rms_eps)).sqrt();
        let row: Vec<_> = x
            .iter()
            .map(|&v| physical((f64::from(v) / rms) as f32))
            .collect();
        expected_features
            .extend((0..width).map(|out| {
                physical(row[out * 37 % frame] * if out % 2 == 0 { 1.0 } else { -0.5 })
            }));
        expected_norm.extend(row);
    }
    assert_ne!(&expected_features[..width], &expected_features[2 * width..]);
    for mixed in [false, true] {
        let mut ids = vec![2, cfg.start_token, cfg.token, cfg.token, cfg.end_token];
        let mut modalities = vec![0, 0, 3, 3, 0];
        if mixed {
            ids.extend([255999, 258880, 258882]);
            modalities.extend([0, 1, 0]);
        }
        ids.extend([cfg.start_token, cfg.token, cfg.end_token, 5]);
        modalities.extend([0, 3, 0, 0]);
        let input = MultimodalInput {
            input_ids: &ids,
            modality_ids: &modalities,
            pixel_values: if mixed { &pixels } else { &[] },
            grids: if mixed { &grids } else { &[] },
            audio: &clips,
        };
        let plan = input.validate(&spec, 32)?;
        let projected = usize::from(mixed) * 2 * 3 * width;
        assert_eq!(
            RawAudioEmbedder::request_bytes(&spec, &plan)?,
            [
                6 * 3 * frame + projected + 32,
                4 * 3 * frame + 4 * 3 * width + projected
            ]
        );
        let guard = bf16::from_bits(0x4a37);
        let features = s.clone_htod(&vec![guard; plan.feature_rows() * width])?;
        let request = runtime.prepare(&device, &mut blas, &input, &plan)?;
        let mut trace = crate::format::trace::Trace::default();
        runtime.encode(s, &blas, request, &features, Some(&mut trace))?;
        assert_eq!(trace.values("audio.raw_norm")?, expected_norm);
        assert_eq!(trace.values("audio.features")?, expected_features);
        let actual = s.clone_dtoh(&features)?;
        let mut expected = Vec::new();
        for chunk in expected_features.chunks_exact(width) {
            expected.extend(chunk.iter().map(|&v| {
                if fp16 {
                    half::f16::from_f32(v).to_bits()
                } else {
                    bf16::from_f32(v).to_bits()
                }
            }));
        }
        if mixed {
            expected.splice(
                2 * width..2 * width,
                std::iter::repeat_n(guard.to_bits(), width),
            );
        }
        assert_eq!(
            actual.into_iter().map(bf16::to_bits).collect::<Vec<_>>(),
            expected
        );
    }
    if fp16 {
        weight[0] = bf16::from_f32(65536.0);
        let err = RawAudioEmbedder::new(cfg, &device, common.clone(), s.clone_htod(&weight)?)
            .err()
            .context("accepted an overflowing projection weight")?;
        assert!(err.to_string().contains(RawAudioEmbedder::PROJECTION));
        weight.fill(bf16::ZERO);
        weight[0] = bf16::from_f32(65280.0);
        weight[1] = bf16::from_f32(225.0);
        let runtime = RawAudioEmbedder::new(cfg, &device, common, s.clone_htod(&weight)?)?;
        let full = vec![1.0; frame];
        let input = MultimodalInput {
            input_ids: &[cfg.start_token, cfg.token, cfg.end_token],
            modality_ids: &[0, 3, 0],
            pixel_values: &[],
            grids: &[],
            audio: &[AudioClip {
                features: &full,
                mask: &[true],
            }],
        };
        let plan = input.validate(&spec, 32)?;
        let request = runtime.prepare(&device, &mut blas, &input, &plan)?;
        let features = s.alloc_zeros(width)?;
        let err = runtime
            .encode(s, &blas, request, &features, None)
            .expect_err("65505 rounded to finite FP16");
        assert!(format!("{err:#}").contains("65504"));

        weight.fill(bf16::ZERO);
        let mut norm_runtime = RawAudioEmbedder::new(
            cfg,
            &device,
            CommonOpsRef::new(&device.ctx)?,
            s.clone_htod(&weight)?,
        )?;
        let mut spike = vec![0.0f32; frame];
        spike[0] = 1.0;
        let spike_input = MultimodalInput {
            input_ids: &[cfg.start_token, cfg.token, cfg.end_token],
            modality_ids: &[0, 3, 0],
            pixel_values: &[],
            grids: &[],
            audio: &[AudioClip {
                features: &spike,
                mask: &[true],
            }],
        };
        let spike_plan = spike_input.validate(&spec, 32)?;
        let ov_ones = vec![bf16::from_bits(half::f16::from_f32(65504.0).to_bits()); frame];
        s.memcpy_htod(&ov_ones, &mut norm_runtime.ones)?;
        let req_ov = norm_runtime.prepare(&device, &mut blas, &spike_input, &spike_plan)?;
        let err = norm_runtime
            .encode(s, &blas, req_ov, &features, None)
            .expect_err("raw audio rms_norm overflow escaped");
        ensure!(
            format!("{err:#}").contains("audio.raw_norm"),
            "raw audio norm overflow error missing audio.raw_norm: {err:#}"
        );
        let unit_ones = vec![bf16::from_bits(half::f16::ONE.to_bits()); frame];
        s.memcpy_htod(&unit_ones, &mut norm_runtime.ones)?;
        let mut req_nan = norm_runtime.prepare(&device, &mut blas, &spike_input, &spike_plan)?;
        if let RawAudioInput::Fp16 { samples, .. } = &mut req_nan.input {
            let mut bad = vec![bf16::from_bits(half::f16::ZERO.to_bits()); frame];
            bad[0] = bf16::from_bits(half::f16::NAN.to_bits());
            s.memcpy_htod(&bad, samples)?;
        }
        let err = norm_runtime
            .encode(s, &blas, req_nan, &features, None)
            .expect_err("raw audio rms_norm NaN escaped");
        ensure!(
            format!("{err:#}").contains("audio.raw_norm"),
            "raw audio norm NaN error missing audio.raw_norm: {err:#}"
        );
        let req_ok = norm_runtime.prepare(&device, &mut blas, &spike_input, &spike_plan)?;
        norm_runtime.encode(s, &blas, req_ok, &features, None)?;
    }
    println!(
        "PASS RAW_AUDIO_PHYSICAL frame={frame} output={width} physical_fp16={fp16} rows=3 clips=2 direct=true mixed=true"
    );
    Ok(())
}

#[test]
#[ignore = "requires an admitted GPU for the Turing encoder audio refusal"]
fn encoder_audio_refuses_fp16_stored_half_before_binding_weights_gpu() -> Result<()> {
    use crate::backend::gpu::calibrate::closure::Closure;
    use crate::backend::gpu::ops::common::Ops;
    use crate::backend::setup::DeviceArchitecture;
    let spec = ModelSpec::gemma4(
        &serde_json::from_str(include_str!(
            "../../../../../../tests/data/gemma4-e2b-config.json"
        ))?,
        &serde_json::Value::Null,
    )?;
    ensure!(
        matches!(spec.audio, Some(AudioConfig::Encoder(_))),
        "encoder audio config missing"
    );
    let device = Device::new(0)?;
    let mut blas = Blas::new(
        &device,
        &Ops::new(&device.ctx)?,
        &std::env::temp_dir(),
        std::rc::Rc::new(Closure::new(false, "encoder audio refusal".into())),
    )?;
    for (sm, refused) in [(75, true), (80, false), (89, false)] {
        let mut d = device.clone();
        d.info.arch = DeviceArchitecture::Cuda(sm);
        let mut catalog = WeightCatalog {
            dense: None,
            classic: None,
            linear_format: crate::model_spec::LinearFormat::Bf16,
            tensors: Default::default(),
            manifest: crate::format::checkpoint::TensorManifest {
                entries: Default::default(),
                resident_bytes: 0,
            },
            bytes: 0,
            upload_content_sha256: None,
            upload_hashed_bytes: None,
            load_wall_ms: 0.0,
        };
        let common = CommonOpsRef::new(&d.ctx)?;
        let error = match AudioRuntime::from_catalog(&spec, &mut catalog, &d, &mut blas, common) {
            Ok(_) => anyhow::bail!("sm{sm} bound encoder audio from an empty catalog"),
            Err(error) => format!("{error:#}"),
        };
        ensure!(
            error.contains("requires native BF16 support") == refused,
            "sm{sm}: {error}"
        );
    }
    println!("PASS ENCODER_AUDIO_SM75_REFUSAL sm75=refused sm80=passed sm89=passed");
    Ok(())
}
