use super::*;
use crate::format::checkpoint::TensorScope;
use crate::models::magi2::manifest::magi2_expected;

/// `arch_config` of `configs/magi2.json`.
fn release_arch() -> Value {
    serde_json::json!({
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
    })
}

fn bytes(spec: &Magi2Spec) -> Result<(usize, usize, usize)> {
    let expected = magi2_expected(spec)?;
    let mut sums = (expected.len(), 0, 0);
    for (dtype, shape, scope) in expected.values() {
        let n = shape.iter().product::<usize>() * dtype.bitsize() / 8;
        if *scope == TensorScope::Dormant {
            sums.2 += n;
        } else {
            sums.1 += n;
        }
    }
    Ok(sums)
}

/// Published index: 856 tensors, `total_size` 965,086,119,424 bytes.
#[test]
fn release_contract_matches_the_published_index_totals() -> Result<()> {
    let spec = Magi2Spec::parse(&release_arch())?;
    assert_eq!(
        (
            spec.heads,
            spec.kv_heads,
            spec.dense_ffn,
            spec.moe_mid(),
            spec.rope_bands(),
            spec.rotary_dim()
        ),
        (64, 8, 16384, 8192, 12, 96)
    );
    assert_eq!(bytes(&spec)?, (856, 965_086_119_424, 0));
    let mut arch = release_arch();
    arch["mm_layers"] = serde_json::json!([0, 1, 38]);
    let narrowed = Magi2Spec::parse(&arch)?;
    assert_ne!(bytes(&narrowed)?, bytes(&spec)?);
    let mut arch = release_arch();
    arch["extra_unknown_key"] = serde_json::json!(1);
    assert!(Magi2Spec::parse(&arch).is_err());
    Ok(())
}

#[test]
fn rope_table_handles_four_axes_and_raw_text_position() -> Result<()> {
    let bands = freq_bands(12);
    assert_eq!(bands.len(), 12);
    assert!((bands[0] - 1.0).abs() < 1e-7);
    // text_pos=3.0 (raw), t=2.0 (T=3, ref_T=5 -> scale 2.0, center 0 -> 4.0),
    // h=2.0 (H=3, ref_H=3 -> center 1.0, scale 1.0 -> 1.0), w=0.0 (W=1, ref_W=1 -> 0.0)
    let coords = [3.0f32, 2.0, 2.0, 0.0, 3.0, 3.0, 1.0, 5.0, 3.0, 1.0];
    let table = rope_table(&coords, &bands)?;
    assert_eq!(table.len(), 96);
    for (axis, expected) in [(0, 3.0f32), (1, 4.0), (2, 1.0), (3, 0.0)] {
        for (i, &b) in bands.iter().enumerate() {
            assert!((table[axis * 12 + i] - (expected * b).sin()).abs() < 1e-6);
            assert!((table[48 + axis * 12 + i] - (expected * b).cos()).abs() < 1e-6);
        }
    }
    assert!(rope_table(&[0.0; 9], &bands).is_err());
    Ok(())
}

#[test]
#[ignore = "weights; FF_MAGI2_DIR (checkpoint base/ dir holding config.json)"]
fn release_manifest_matches_checkpoint() -> Result<()> {
    let dir = std::env::var_os("FF_MAGI2_DIR").context("FF_MAGI2_DIR missing")?;
    let spec = Magi2Spec::read(Path::new(&dir))?;
    let manifest = crate::format::checkpoint::MappedCheckpoint::open(Path::new(&dir))?
        .magi2_manifest(&spec)?;
    let expected = magi2_expected(&spec)?;
    assert_eq!(manifest.entries.len(), expected.len());
    Ok(())
}

#[test]
fn sampler_config_and_lengths_match_release_spec() -> Result<()> {
    // Publisher configs/magi2.json evaluation_config values compared against SamplerConfig::OFFICIAL.
    let publisher = serde_json::json!({
        "arch_config": release_arch(),
        "evaluation_config": {
            "vae_stride": [4, 16, 16],
            "z_dim": 48,
            "num_inference_steps": 16,
            "shift": 7.0,
            "audio_shift": 3.0,
            "data_proxy_config": {
                "time_channel_dim": 64,
                "audio_latent_fps": 43.066,
                "time_pos_fps": 5.0
            },
            "seed": 42,
            "video_decoder": "turbo"
        }
    });
    let cfg = SamplerConfig::OFFICIAL;
    let ec = &publisher["evaluation_config"];
    let dp = &ec["data_proxy_config"];
    assert_eq!(
        cfg.steps as u64,
        ec["num_inference_steps"].as_u64().unwrap()
    );
    assert_eq!(cfg.shift, ec["shift"].as_f64().unwrap());
    assert_eq!(cfg.audio_shift, ec["audio_shift"].as_f64().unwrap());
    assert_eq!(
        cfg.vae_stride,
        [
            ec["vae_stride"][0].as_u64().unwrap() as usize,
            ec["vae_stride"][1].as_u64().unwrap() as usize,
            ec["vae_stride"][2].as_u64().unwrap() as usize,
        ]
    );
    assert_eq!(cfg.z_dim as u64, ec["z_dim"].as_u64().unwrap());
    assert_eq!(
        cfg.time_channels as u64,
        dp["time_channel_dim"].as_u64().unwrap()
    );
    assert_eq!(
        cfg.audio_latent_fps,
        dp["audio_latent_fps"].as_f64().unwrap()
    );
    assert_eq!(cfg.time_pos_fps, dp["time_pos_fps"].as_f64().unwrap());
    assert_eq!(cfg.seed, ec["seed"].as_u64().unwrap());

    assert_eq!(cfg.latent_lengths(10.0, 25.0)?, (63, 431));
    assert_eq!(cfg.latent_lengths(10.0, 12.5)?, (32, 431));
    assert!(cfg.latent_lengths(0.0, 25.0).is_err());
    assert!(cfg.latent_lengths(-1.0, 25.0).is_err());
    assert!(cfg.latent_lengths(f64::NAN, 25.0).is_err());
    assert!(cfg.latent_lengths(f64::INFINITY, 25.0).is_err());
    assert_eq!(tail_frames(25.0)?, 1);
    assert_eq!(tail_frames(12.5)?, 0);
    assert!(tail_frames(24.0).is_err());
    assert_eq!(rational_fps(25.0)?, (25, 1));
    assert_eq!(rational_fps(12.5)?, (25, 2));
    assert!(rational_fps(24.0).is_err());
    assert_eq!(ALLOWED_SIZES.len(), 12);
    for (w, h) in ALLOWED_SIZES {
        validate_size(w, h)?;
    }
    assert!(validate_size(1920, 1080).is_err());
    let bad_size = validate_size(640, 480).unwrap_err().to_string();
    assert!(bad_size.contains("1280x720") && bad_size.contains("896x512"));

    // Direct base/config.json read (no arch_config wrapper) + layout validation and missing items.
    let tmp = crate::test_support::TempDir::new("magi2-layout")?;
    let root = tmp.path();
    let touch = |rel: &str, body: &[u8]| -> Result<()> {
        let p = root.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(p, body)?;
        Ok(())
    };
    let arch_bytes = serde_json::to_vec(&release_arch())?;
    for (rel, body) in [
        ("base/config.json", arch_bytes.as_slice()),
        ("base/model.safetensors.index.json", b"{}" as &[u8]),
        ("base/audio_latent_stats.safetensors", b"" as &[u8]),
        ("turbo_vae/config.json", b"{}" as &[u8]),
        ("turbo_vae/model.safetensors", b"" as &[u8]),
        ("text_encoder/config.json", b"{}" as &[u8]),
        ("vae/Wan2.2_VAE.pth", b"" as &[u8]),
        ("ear_vae/pretrained_weight/ear_vae_44k.pyt", b"" as &[u8]),
    ] {
        touch(rel, body)?;
    }
    assert!(is_magi2_dir(root));
    assert_eq!(validate_layout(root)?, Magi2Spec::parse(&release_arch())?);
    // Wrapped arch_config in base/config.json is rejected (no dual path).
    fs::write(
        root.join("base/config.json"),
        serde_json::to_vec(&publisher)?,
    )?;
    assert!(Magi2Spec::read(&root.join("base")).is_err());
    fs::write(root.join("base/config.json"), &arch_bytes)?;
    // Deleting each required component reports its relative path.
    for rel in [
        "base/audio_latent_stats.safetensors",
        "turbo_vae/model.safetensors",
        "text_encoder/config.json",
        "vae/Wan2.2_VAE.pth",
        "ear_vae/pretrained_weight/ear_vae_44k.pyt",
    ] {
        let saved = fs::read(root.join(rel))?;
        fs::remove_file(root.join(rel))?;
        let msg = validate_layout(root).unwrap_err().to_string();
        assert!(msg.contains(rel), "error {msg:?} omitted missing {rel}");
        fs::write(root.join(rel), saved)?;
    }

    let vt = euler_schedule(16, cfg.shift)?;
    let at = euler_schedule(16, cfg.audio_shift)?;
    assert_eq!(vt.len(), 17);
    assert_eq!(vt[0], 1.0);
    assert_eq!(vt[16], 0.0);
    assert_eq!(at[0], 1.0);
    assert_eq!(at[16], 0.0);
    assert!(vt.windows(2).all(|w| w[0] > w[1]));
    assert!(at.windows(2).all(|w| w[0] > w[1]));
    assert!((vt[8] - 7.0 / 8.0).abs() < 1e-6);
    assert!((at[8] - 3.0 / 4.0).abs() < 1e-6);
    assert!(vt[8] > at[8]);

    let sv = noise_seed(42, "base_video");
    let sa = noise_seed(42, "base_audio");
    assert_ne!(sv, sa);
    assert_eq!(sv >> 63, 0);
    assert_eq!(sa >> 63, 0);
    Ok(())
}

#[test]
fn sequence_coords_and_step_time_match_release_clock() -> Result<()> {
    let cfg = SamplerConfig {
        steps: 16,
        shift: 7.0,
        audio_shift: 3.0,
        vae_stride: [4, 16, 16],
        z_dim: 48,
        time_channels: 64,
        audio_latent_fps: 43.066,
        time_pos_fps: 5.0,
        seed: 42,
    };
    let latent: Vec<f32> = (0..12).map(|v| v as f32).collect();
    let v_tok = video_tokens(&latent, [2, 1, 2, 3])?;
    ensure!(
        v_tok == [0.0, 6.0, 1.0, 7.0, 2.0, 8.0, 3.0, 9.0, 4.0, 10.0, 5.0, 11.0],
        "video tokens {v_tok:?}"
    );
    ensure!(
        video_latent(&v_tok, 2)? == latent,
        "video_latent is not the inverse"
    );

    let (t, h, w, a, l) = (3usize, 2usize, 5usize, 11usize, 7usize);
    let v = t * h * w;
    let coords = cfg.sequence_coords([t, h, w], 25.0, a, l)?;
    assert_eq!(coords.len(), (v + a + l) * 10);
    let row = |idx: usize| &coords[idx * 10..(idx + 1) * 10];
    // Frame 0 sits at t=0, text_pos=0.
    assert_eq!(row(0), &[0.0, 0.0, 0.0, 0.0, 3.0, 2.0, 5.0, 3.0, 2.0, 5.0]);
    // Frame 1 and frame 2 sit at equal-share centers over max(9/25, 11/43.066) = 0.36 s.
    let seconds = (9.0f64 / 25.0).max(11.0 / 43.066);
    let chunk = ((seconds - 1.0 / 25.0) / 2.0) as f32;
    let t1 = (1.0f32 / 25.0 + chunk * 0.5) * 5.0;
    let t2 = (1.0f32 / 25.0 + chunk * 1.5) * 5.0;
    assert!((row(h * w)[1] - t1).abs() < 1e-6);
    assert!((row(2 * h * w + 9)[1] - t2).abs() < 1e-6);
    assert_eq!(row(2 * h * w + 9)[2..4], [1.0, 4.0]);
    // Audio group sits at text_pos=1.
    let a0 = 0.5f32 * (seconds / a as f64) as f32 * 5.0;
    assert_eq!(row(v)[0], 1.0);
    assert!((row(v)[1] - a0).abs() < 1e-6);
    assert_eq!(row(v)[4..10], [11.0, 1.0, 1.0, 11.0, 1.0, 1.0]);
    // Text tokens occupy text_pos=2..9 with zeroed (t,h,w) and ref=(1,1,1).
    assert_eq!(
        row(v + a),
        &[2.0, 0.0, 0.0, 0.0, 7.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    );
    assert_eq!(
        row(v + a + l - 1),
        &[8.0, 0.0, 0.0, 0.0, 7.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    );

    let t2v = step_time([t, h, w], a, l, 0.75, 0.5, false);
    assert!(t2v[..v].iter().all(|&x| x == 0.75));
    assert!(t2v[v..v + a].iter().all(|&x| x == 0.5));
    assert!(t2v[v + a..].iter().all(|&x| x == 0.0));
    let i2v = step_time([t, h, w], a, l, 0.75, 0.5, true);
    assert!(i2v[..h * w].iter().all(|&x| x == 0.0));
    assert!(i2v[h * w..v].iter().all(|&x| x == 0.75));
    assert!(i2v[v..v + a].iter().all(|&x| x == 0.5));
    assert!(i2v[v + a..].iter().all(|&x| x == 0.0));
    Ok(())
}

#[test]
fn first_frame_pixels_applies_exif_orientation_and_resizecrop() -> Result<()> {
    fn encode_png_with_exif(
        w: u32,
        h: u32,
        rgb: &[u8],
        orientation: Option<(bool, u16)>,
    ) -> Vec<u8> {
        let mut raw = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut raw, w, h);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().unwrap();
            writer.write_image_data(rgb).unwrap();
        }
        let Some((le, orient)) = orientation else {
            return raw;
        };
        let mut tiff = Vec::new();
        if le {
            tiff.extend_from_slice(b"II");
            tiff.extend_from_slice(&42u16.to_le_bytes());
            tiff.extend_from_slice(&8u32.to_le_bytes());
            tiff.extend_from_slice(&1u16.to_le_bytes());
            tiff.extend_from_slice(&0x0112u16.to_le_bytes());
            tiff.extend_from_slice(&3u16.to_le_bytes());
            tiff.extend_from_slice(&1u32.to_le_bytes());
            tiff.extend_from_slice(&orient.to_le_bytes());
            tiff.extend_from_slice(&0u16.to_le_bytes());
            tiff.extend_from_slice(&0u32.to_le_bytes());
        } else {
            tiff.extend_from_slice(b"MM");
            tiff.extend_from_slice(&42u16.to_be_bytes());
            tiff.extend_from_slice(&8u32.to_be_bytes());
            tiff.extend_from_slice(&1u16.to_be_bytes());
            tiff.extend_from_slice(&0x0112u16.to_be_bytes());
            tiff.extend_from_slice(&3u16.to_be_bytes());
            tiff.extend_from_slice(&1u32.to_be_bytes());
            tiff.extend_from_slice(&orient.to_be_bytes());
            tiff.extend_from_slice(&0u16.to_be_bytes());
            tiff.extend_from_slice(&0u32.to_be_bytes());
        }
        let mut chunk = Vec::new();
        chunk.extend_from_slice(&(tiff.len() as u32).to_be_bytes());
        chunk.extend_from_slice(b"eXIf");
        chunk.extend_from_slice(&tiff);
        chunk.extend_from_slice(&0u32.to_be_bytes());
        let insert_at = 8 + 4 + 4 + 13 + 4;
        let mut out = Vec::with_capacity(raw.len() + chunk.len());
        out.extend_from_slice(&raw[..insert_at]);
        out.extend_from_slice(&chunk);
        out.extend_from_slice(&raw[insert_at..]);
        out
    }

    // 4x8 RGB image whose bottom-left (0, 7) is red (255, 0, 0), rest black.
    // Under EXIF orientation 6 (90 CW), it becomes 8x4 with red at top-left (0, 0).
    let mut rgb = vec![0u8; 4 * 8 * 3];
    rgb[(7 * 4) * 3] = 255;
    let png_rot6 = encode_png_with_exif(4, 8, &rgb, Some((true, 6)));
    let png_rot8 = encode_png_with_exif(4, 8, &rgb, Some((false, 8)));
    assert_eq!(exif_orientation(&png_rot6)?, 6);
    assert_eq!(exif_orientation(&png_rot8)?, 8);
    let pix6 = first_frame_pixels(&png_rot6, (4, 8))?;
    let pix_plain = first_frame_pixels(&encode_png_with_exif(4, 8, &rgb, None), (4, 8))?;
    // Top-left red pixel = +1.0 in channel 0, -1.0 in channels 1 and 2.
    assert_eq!(pix6[0], 1.0);
    assert_eq!(pix6[32], -1.0);
    assert_eq!(pix6[64], -1.0);
    assert_ne!(pix6, pix_plain);
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn text_encoder_capacity_meets_the_q38_binding_minimum() -> Result<()> {
    let minimum = crate::backend::gpu::engine::MIN_CAPACITY;
    assert_eq!(text_encoder_capacity(minimum - 1), minimum);
    assert_eq!(
        text_encoder_capacity(MAX_TEXT_TOKENS),
        MAX_TEXT_TOKENS.max(minimum)
    );
    Ok(())
}

#[test]
fn sample_noise_handles_short_and_unaligned_counts() {
    for n in [0, 1, 15, 16, 17, 33] {
        let a = sample_noise(42, "base_video", n);
        let b = sample_noise(42, "base_video", n);
        assert_eq!(a.len(), n);
        assert_eq!(a, b);
        assert!(a.iter().all(|v| v.is_finite()));
    }
    assert_ne!(
        sample_noise(42, "base_video", 33),
        sample_noise(42, "base_audio", 33)
    );
}

/// Dual gate against `torch.randn` CPU fixtures (`FF_MAGI2_NOISE_REF`):
/// 0 bit diffs vs `ATEN_CPU_CAPABILITY=default`, `rel_l2 <= 1e-6` vs default AVX2 `torch.randn`,
/// and Philox negative control `rel_l2 > 1.0`.
#[test]
#[ignore = "requires FF_MAGI2_NOISE_REF"]
fn sample_noise_matches_torch_cpu_randn() -> Result<()> {
    let path = std::path::PathBuf::from(
        std::env::var_os("FF_MAGI2_NOISE_REF").context("FF_MAGI2_NOISE_REF missing")?,
    );
    let bytes = std::fs::read(&path)?;
    let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
    let rel_l2 = |a: &[f32], b: &[f32]| -> f64 {
        let (d, n) = a.iter().zip(b).fold((0.0f64, 0.0f64), |(d, n), (&x, &y)| {
            (
                d + (f64::from(x) - f64::from(y)).powi(2),
                n + f64::from(y).powi(2),
            )
        });
        (d / n).sqrt()
    };
    let cases = [
        ("video_5043", "base_video", 5043usize),
        ("audio_1093", "base_audio", 1093),
        ("video_16", "base_video", 16),
        ("audio_17", "base_audio", 17),
        ("small_15", "base_video", 15),
    ];
    for (tag, stream, n) in cases {
        let scalar = crate::test_support::read_f32(&tensors, &format!("scalar_{tag}"))?;
        let avx2 = crate::test_support::read_f32(&tensors, &format!("avx2_{tag}"))?;
        ensure!(scalar.len() == n && avx2.len() == n, "{tag} shape mismatch");
        let got = sample_noise(42, stream, n);
        let bit_diffs = got
            .iter()
            .zip(&scalar)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let avx2_rel = rel_l2(&got, &avx2);
        let avx2_max_abs = got
            .iter()
            .zip(&avx2)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let philox = crate::models::minimax_h3::philox_normal_f32(noise_seed(42, stream), 0, n);
        let ctrl_scalar = rel_l2(&philox, &scalar);
        let ctrl_avx2 = rel_l2(&philox, &avx2);
        let ok = bit_diffs == 0 && avx2_rel <= 1e-6 && ctrl_scalar > 1.0 && ctrl_avx2 > 1.0;
        println!(
            "MAGI2_NOISE_REF {tag} n={n} stream={stream} scalar_bit_diffs={bit_diffs} avx2_rel_l2={avx2_rel:.4e} avx2_max_abs={avx2_max_abs:.4e} philox_ctrl={ctrl_scalar:.4e}/{ctrl_avx2:.4e} {}",
            if ok { "PASS" } else { "FAIL" }
        );
        ensure!(
            ok,
            "{tag}: bit_diffs={bit_diffs} avx2_rel={avx2_rel:.4e} philox_ctrl={ctrl_scalar:.4e}/{ctrl_avx2:.4e}"
        );
    }
    Ok(())
}

#[test]
fn non_exif_orientation_rejects_non_one_and_allows_one_or_exif_override() -> Result<()> {
    let make_tiff = |orient: u16| -> Vec<u8> {
        let mut t = Vec::new();
        t.extend_from_slice(b"II");
        t.extend_from_slice(&42u16.to_le_bytes());
        t.extend_from_slice(&8u32.to_le_bytes());
        t.extend_from_slice(&1u16.to_le_bytes());
        t.extend_from_slice(&0x0112u16.to_le_bytes());
        t.extend_from_slice(&3u16.to_le_bytes());
        t.extend_from_slice(&1u32.to_le_bytes());
        t.extend_from_slice(&orient.to_le_bytes());
        t.extend_from_slice(&0u16.to_le_bytes());
        t.extend_from_slice(&0u32.to_le_bytes());
        t
    };
    let make_png = |chunks: &[(&[u8; 4], &[u8])]| -> Vec<u8> {
        let mut raw = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut raw, 2, 2);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().unwrap();
            writer.write_image_data(&[0u8; 12]).unwrap();
        }
        let insert_at = 8 + 4 + 4 + 13 + 4;
        let mut out = Vec::with_capacity(raw.len() + 256);
        out.extend_from_slice(&raw[..insert_at]);
        for (kind, data) in chunks {
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            out.extend_from_slice(*kind);
            out.extend_from_slice(data);
            // Compute IEEE CRC-32 so png::Decoder accepts the chunk.
            let mut crc = 0xFFFF_FFFFu32;
            for &b in kind.iter().chain(data.iter()) {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    crc = if (crc & 1) != 0 {
                        (crc >> 1) ^ 0xEDB8_8320
                    } else {
                        crc >> 1
                    };
                }
            }
            out.extend_from_slice(&(!crc).to_be_bytes());
        }
        out.extend_from_slice(&raw[insert_at..]);
        out
    };
    let raw_profile_chunk = |orient: u16| -> Vec<u8> {
        let mut payload = b"Exif\0\0".to_vec();
        payload.extend_from_slice(&make_tiff(orient));
        let hex: String = payload.iter().map(|b| format!("{b:02x}")).collect();
        let text = format!("\nexif\n{}\n{hex}\n", payload.len());
        let mut chunk = b"Raw profile type exif\0".to_vec();
        chunk.extend_from_slice(text.as_bytes());
        chunk
    };
    let itxt_xmp_chunk = |body: &str| -> Vec<u8> {
        let mut chunk = b"XML:com.adobe.xmp\0\0\0\0\0".to_vec();
        chunk.extend_from_slice(body.as_bytes());
        chunk
    };
    let make_jpeg_app1 = |segments: &[Vec<u8>]| -> Vec<u8> {
        let mut out = vec![0xFF, 0xD8];
        for seg in segments {
            out.extend_from_slice(&[0xFF, 0xE1]);
            out.extend_from_slice(&((seg.len() + 2) as u16).to_be_bytes());
            out.extend_from_slice(seg);
        }
        out.extend_from_slice(&[0xFF, 0xD9]);
        out
    };

    // PNG Raw profile type exif: orientation 6 errors, orientation 1 passes.
    let png_raw6 = make_png(&[(b"tEXt", &raw_profile_chunk(6))]);
    let png_raw1 = make_png(&[(b"tEXt", &raw_profile_chunk(1))]);
    assert!(exif_orientation(&png_raw6).is_err());
    assert_eq!(exif_orientation(&png_raw1)?, 1);
    assert!(exif_orientation(&png_raw1[..png_raw1.len() - 12]).is_err());

    // PNG iTXt XMP: orientation 6 (attr & elem) errors, orientation 1 and absent pass.
    let xmp6_attr = r#"<x:xmpmeta><rdf:Description tiff:Orientation="6"/></x:xmpmeta>"#;
    let xmp6_elem = "<x:xmpmeta><tiff:Orientation>6</tiff:Orientation></x:xmpmeta>";
    let xmp1 = r#"<x:xmpmeta><rdf:Description tiff:Orientation="1"/></x:xmpmeta>"#;
    let xmp_none = "<x:xmpmeta><rdf:Description/></x:xmpmeta>";
    assert!(exif_orientation(&make_png(&[(b"iTXt", &itxt_xmp_chunk(xmp6_attr))])).is_err());
    assert!(exif_orientation(&make_png(&[(b"iTXt", &itxt_xmp_chunk(xmp6_elem))])).is_err());
    assert_eq!(
        exif_orientation(&make_png(&[(b"iTXt", &itxt_xmp_chunk(xmp1))]))?,
        1
    );
    assert_eq!(
        exif_orientation(&make_png(&[(b"iTXt", &itxt_xmp_chunk(xmp_none))]))?,
        1
    );

    // PNG eXIf takes precedence over non-1 XMP/Raw profile.
    let tiff3 = make_tiff(3);
    let png_both = make_png(&[(b"eXIf", &tiff3), (b"iTXt", &itxt_xmp_chunk(xmp6_attr))]);
    assert_eq!(exif_orientation(&png_both)?, 3);

    // JPEG APP1 XMP: orientation 6 errors, orientation 1 passes, EXIF takes precedence.
    let xmp_seg = |body: &str| {
        let mut s = b"http://ns.adobe.com/xap/1.0/\0".to_vec();
        s.extend_from_slice(body.as_bytes());
        s
    };
    let mut exif_seg = b"Exif\0\0".to_vec();
    exif_seg.extend_from_slice(&tiff3);
    assert!(exif_orientation(&make_jpeg_app1(&[xmp_seg(xmp6_attr)])).is_err());
    assert!(exif_orientation(&make_jpeg_app1(&[xmp_seg(xmp6_elem)])).is_err());
    assert_eq!(exif_orientation(&make_jpeg_app1(&[xmp_seg(xmp1)]))?, 1);
    assert_eq!(
        exif_orientation(&make_jpeg_app1(&[xmp_seg(xmp6_attr), exif_seg]))?,
        3
    );
    Ok(())
}

/// Bit-exact comparison of `sequence_coords` against a frozen publisher `_coords` fixture
/// (`FF_MAGI2_COORDS_REF`, 540p 5 s 25 fps: `T=32, H=32, W=56, A=218, L=16`), with a 12.5 fps
/// negative control.
#[test]
#[ignore = "requires FF_MAGI2_COORDS_REF"]
fn sequence_coords_matches_publisher_fixture() -> Result<()> {
    let path = std::path::PathBuf::from(
        std::env::var_os("FF_MAGI2_COORDS_REF").context("FF_MAGI2_COORDS_REF missing")?,
    );
    let bytes = std::fs::read(&path)?;
    let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
    let expected = crate::test_support::read_f32(&tensors, "coords")?;
    let cfg = SamplerConfig {
        steps: 16,
        shift: 7.0,
        audio_shift: 3.0,
        vae_stride: [4, 16, 16],
        z_dim: 48,
        time_channels: 64,
        audio_latent_fps: 43.066,
        time_pos_fps: 5.0,
        seed: 42,
    };
    let (frames, audio_len) = cfg.latent_lengths(5.0, 25.0)?;
    let (w, h) = ALLOWED_SIZES[0];
    validate_size(w, h)?;
    let (lh, lw) = (h / cfg.vae_stride[1], w / cfg.vae_stride[2]);
    ensure!(
        (frames, lh, lw, audio_len) == (32, 32, 56, 218),
        "unexpected 540p 5s 25fps geometry ({frames}, {lh}, {lw}, {audio_len})"
    );
    let got = cfg.sequence_coords([frames, lh, lw], 25.0, audio_len, 16)?;
    ensure!(
        got.len() == expected.len(),
        "coords len {} != {}",
        got.len(),
        expected.len()
    );
    let bit_diffs = got
        .iter()
        .zip(&expected)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let ctrl = cfg.sequence_coords([frames, lh, lw], 12.5, audio_len, 16)?;
    let ctrl_diffs = ctrl
        .iter()
        .zip(&expected)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let ok = bit_diffs == 0 && ctrl_diffs > 0;
    println!(
        "MAGI2_COORDS_REF rows={} cols=10 bit_diffs={bit_diffs} ctrl_12p5_diffs={ctrl_diffs} {}",
        got.len() / 10,
        if ok { "PASS" } else { "FAIL" }
    );
    ensure!(ok, "coords bit_diffs={bit_diffs} ctrl_diffs={ctrl_diffs}");
    Ok(())
}

#[test]
fn parse_reference_groups_enforces_shapes_and_publisher_limits() -> Result<()> {
    assert!(parse_reference_groups("")?.is_empty());
    let groups = parse_reference_groups(
        r#"[{"image_path":"a.png"},{"video_path":"b.mp4","audio_path":"b.mp4"},{"audio_path":"c.wav"}]"#,
    )?;
    assert_eq!(groups.len(), 3);
    assert!(matches!(groups[0], ReferenceGroup::Image(_)));
    assert!(matches!(
        groups[1],
        ReferenceGroup::Video { audio: Some(_), .. }
    ));
    assert!(matches!(groups[2], ReferenceGroup::Audio(_)));
    // Invalid combos and non-string paths error explicitly.
    assert!(parse_reference_groups(r#"[{"image_path":"a.png","audio_path":"c.wav"}]"#).is_err());
    assert!(parse_reference_groups(r#"[{}]"#).is_err());
    assert!(parse_reference_groups(r#"[{"image_path":123}]"#).is_err());
    // Hard count limits match publisher (50 images, 10 videos, 10 standalone audios).
    let fifty = format!("[{}]", [r#"{"image_path":"a.png"}"#; 50].join(","));
    assert_eq!(parse_reference_groups(&fifty)?.len(), 50);
    let fifty_one = format!("[{}]", [r#"{"image_path":"a.png"}"#; 51].join(","));
    assert!(
        parse_reference_groups(&fifty_one)
            .unwrap_err()
            .to_string()
            .contains("50 reference images")
    );
    let eleven_vids = format!("[{}]", [r#"{"video_path":"v.mp4"}"#; 11].join(","));
    assert!(
        parse_reference_groups(&eleven_vids)
            .unwrap_err()
            .to_string()
            .contains("10 reference videos")
    );
    let eleven_auds = format!("[{}]", [r#"{"audio_path":"a.wav"}"#; 11].join(","));
    assert!(
        parse_reference_groups(&eleven_auds)
            .unwrap_err()
            .to_string()
            .contains("10 reference standalone audios")
    );
    // Bucket selection picks nearest log-aspect from 14 official buckets.
    assert_eq!(select_image_bucket(137, 137), (1024, 1024));
    assert_eq!(select_image_bucket(251, 119), (1440, 720));
    assert_eq!(select_image_bucket(119, 173), (832, 1248));
    Ok(())
}

/// Bit-exact comparison of R2V `sequence_coords_with_refs` and 14-bucket `prepare_reference_image_rgb`
/// against frozen publisher fixtures (`FF_MAGI2_R2V_REFS` dir).
#[test]
#[ignore = "requires FF_MAGI2_R2V_REFS"]
fn r2v_coords_and_ref_images_match_publisher_fixtures() -> Result<()> {
    let dir = std::path::PathBuf::from(
        std::env::var_os("FF_MAGI2_R2V_REFS").context("FF_MAGI2_R2V_REFS missing")?,
    );
    let bytes = std::fs::read(dir.join("r2v_coords_ref.safetensors"))?;
    let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
    let expected = crate::test_support::read_f32(&tensors, "coords")?;
    let refs = ReferenceShapes {
        audio_lens: vec![12, 19],
        audio_parents: vec![None, Some(0)],
        image_grids: vec![[4, 6]],
        video_grids: vec![[3, 4, 6]],
    };
    let cfg = SamplerConfig::OFFICIAL;
    let got = cfg.sequence_coords_with_refs([5, 4, 6], 25.0, 29, 11, &refs)?;
    ensure!(
        got.len() == expected.len(),
        "r2v coords len {} != {}",
        got.len(),
        expected.len()
    );
    let bit_diffs = got
        .iter()
        .zip(&expected)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let mut ctrl_refs = refs.clone();
    ctrl_refs.audio_parents = vec![None, None];
    let ctrl = cfg.sequence_coords_with_refs([5, 4, 6], 25.0, 29, 11, &ctrl_refs)?;
    let ctrl_diffs = ctrl
        .iter()
        .zip(&expected)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!(
        "MAGI2_R2V_COORDS rows={} bit_diffs={bit_diffs} ctrl_unpaired_diffs={ctrl_diffs} {}",
        got.len() / 10,
        if bit_diffs == 0 && ctrl_diffs > 0 {
            "PASS"
        } else {
            "FAIL"
        }
    );
    ensure!(
        bit_diffs == 0 && ctrl_diffs > 0,
        "r2v coords bit_diffs={bit_diffs} ctrl_diffs={ctrl_diffs}"
    );

    let img_bytes = std::fs::read(dir.join("ref_images_ref.safetensors"))?;
    let img_tensors = safetensors::SafeTensors::deserialize(&img_bytes)?;
    for name in ["landscape_wide", "portrait_exif6", "square_small"] {
        let png = std::fs::read(dir.join("ref_images").join(format!("{name}.png")))?;
        let (got_rgb, h, w) = prepare_reference_image_rgb(&png)?;
        let t = img_tensors.tensor(name)?;
        let exp = t.data();
        ensure!(
            t.shape() == [h, w, 3],
            "{name}: shape {:?} != [{h}, {w}, 3]",
            t.shape()
        );
        let max_diff = got_rgb
            .iter()
            .zip(exp)
            .map(|(&a, &b)| a.abs_diff(b))
            .max()
            .unwrap_or(0);
        println!("MAGI2_REF_IMAGE name={name} shape={h}x{w} max_u8_diff={max_diff}");
        ensure!(max_diff == 0, "{name}: max_u8_diff={max_diff} != 0");
    }
    Ok(())
}

/// Fixed `ffprobe` JSON samples covering rotation 90/180/-90, non-1:1 SAR, cover art
/// (`attached_pic=1`), no audio stream, non-zero `start_time`, and `Duration: N/A`.
#[test]
fn parse_ffprobe_json_handles_all_six_container_cases() -> Result<()> {
    // 1. Rotations 90 / 180 / -90 via side_data_list and legacy tags.rotate
    for (rot_json, exp_size) in [
        (r#""side_data_list":[{"rotation":90}]"#, (160, 240)),
        (r#""side_data_list":[{"rotation":-90}]"#, (160, 240)),
        (r#""side_data_list":[{"rotation":180}]"#, (240, 160)),
        (r#""tags":{"rotate":"-90"}"#, (160, 240)),
    ] {
        let j = format!(
            r#"{{"format":{{"duration":"2.5"}},"streams":[{{"codec_type":"video","width":240,"height":160,{rot_json}}}]}}"#
        );
        let pr = parse_ffprobe_json(j.as_bytes())?;
        assert_eq!(pr.video_size, Some(exp_size), "{rot_json}");
        assert_eq!(pr.duration, Some(2.5));
        assert!(!pr.has_audio);
    }
    // 2. SAR 4:3 (320x200 -> round_ties_even(426.6667) = 427x200) + audio stream
    let sar = r#"{"format":{"duration":"3.0"},"streams":[
        {"codec_type":"video","width":320,"height":200,"sample_aspect_ratio":"4:3"},
        {"codec_type":"audio","codec_name":"aac"}
    ]}"#;
    assert_eq!(
        parse_ffprobe_json(sar.as_bytes())?,
        MediaProbe {
            video_size: Some((427, 200)),
            duration: Some(3.0),
            has_audio: true,
        }
    );
    // 3. Cover art (attached_pic=1) skipped in favor of real video stream; 4. no audio stream
    let cover = r#"{"format":{"duration":"4.0"},"streams":[
        {"codec_type":"video","width":600,"height":600,"disposition":{"attached_pic":1}},
        {"codec_type":"video","width":320,"height":180,"disposition":{"attached_pic":0}}
    ]}"#;
    assert_eq!(
        parse_ffprobe_json(cover.as_bytes())?,
        MediaProbe {
            video_size: Some((320, 180)),
            duration: Some(4.0),
            has_audio: false,
        }
    );
    // 5. Non-zero start_time does not corrupt duration; 6. Duration: N/A yields None
    let nonzero_start = r#"{"format":{"start_time":"1.250000","duration":"5.750000"},"streams":[{"codec_type":"audio"}]}"#;
    assert_eq!(
        parse_ffprobe_json(nonzero_start.as_bytes())?,
        MediaProbe {
            video_size: None,
            duration: Some(5.75),
            has_audio: true,
        }
    );
    let na_dur = r#"{"format":{"duration":"N/A"},"streams":[{"codec_type":"video","width":64,"height":64}]}"#;
    assert_eq!(
        parse_ffprobe_json(na_dur.as_bytes())?,
        MediaProbe {
            video_size: Some((64, 64)),
            duration: None,
            has_audio: false,
        }
    );
    // Case-insensitive ROTATE tag and string-valued side_data rotation both swap (w, h).
    let upper_rot = r#"{"format":{"duration":"2.0"},"streams":[{"codec_type":"video","width":320,"height":180,"tags":{"ROTATE":"90"}}]}"#;
    assert_eq!(
        parse_ffprobe_json(upper_rot.as_bytes())?.video_size,
        Some((180, 320))
    );
    let str_rot = r#"{"format":{"duration":"2.0"},"streams":[{"codec_type":"video","width":320,"height":180,"side_data_list":[{"rotation":"-90"}]}]}"#;
    assert_eq!(
        parse_ffprobe_json(str_rot.as_bytes())?.video_size,
        Some((180, 320))
    );
    Ok(())
}

#[test]
fn area_resize_and_video_smart_resize_match_reference_shapes() -> Result<()> {
    assert_eq!(
        area_resize(427, 200, REFERENCE_VIDEO_PIXELS, 16)?,
        (416, 192)
    );
    assert_eq!(
        area_resize(160, 240, REFERENCE_VIDEO_PIXELS, 16)?,
        (160, 240)
    );
    assert_eq!(
        area_resize(1920, 1080, REFERENCE_VIDEO_PIXELS, 16)?,
        (896, 512)
    );
    assert_eq!(
        area_resize(320, 200, REFERENCE_VIDEO_PIXELS, 16)?,
        (320, 192)
    );
    assert!(area_resize(8, 8, REFERENCE_VIDEO_PIXELS, 16).is_err());
    assert_eq!(
        crate::media::image::video_smart_resize((6, 200, 427), (4096, 25_165_824))?,
        (192, 416)
    );
    assert_eq!(
        crate::media::image::video_smart_resize((2, 16, 16), (4096, 25_165_824))?,
        (64, 64)
    );
    // Secondary Qwen resize check operates on the already-scaled (oh, ow):
    // n < est under a tight budget passes, while n > est exceeding the budget fails naming both.
    let budget = (4096, 6 * 192 * 320);
    let (oh, ow) = crate::media::image::video_smart_resize((8, 192, 320), budget)?;
    check_qwen_resize(Path::new("longer_audio.mp4"), (5, oh, ow), budget)?;
    let err = check_qwen_resize(Path::new("more_frames.mp4"), (12, oh, ow), budget)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("decoded 12 frames requiring")
            && err.contains(&format!("decoded at {ow}x{oh}")),
        "{err}"
    );
    Ok(())
}

/// CPU gate: same-ffmpeg decoded video frames (0 byte diff across 4 clips), duration and
/// same-path no-audio validation, and joint `1 image + 1 video + 1 audio` Qwen input ids,
/// modalities, grids, and video pixels (0.0 max diff).
#[test]
#[ignore = "requires FF_MAGI2_R2V2A_REFS, FF_MAGI2_R2V2A_CLIPS, FF_MAGI2_R2V_REFS, FF_MAGI2_TEXT_ENCODER"]
fn r2v2a_video_and_qwen_inputs_match_publisher_fixture() -> Result<()> {
    let refs_dir = crate::test_support::env("FF_MAGI2_R2V2A_REFS")?;
    let clips_dir = crate::test_support::env("FF_MAGI2_R2V2A_CLIPS")?;
    let r2v_dir = crate::test_support::env("FF_MAGI2_R2V_REFS")?;
    let encoder = crate::test_support::env("FF_MAGI2_TEXT_ENCODER")?;

    // Validation: strip same-path no-audio, keep audio-bearing video, reject < 2s clip.
    let mut gs = vec![
        ReferenceGroup::Video {
            video: clips_dir.join("clip_main.mp4"),
            audio: Some(clips_dir.join("clip_main.mp4")),
        },
        ReferenceGroup::Video {
            video: clips_dir.join("clip_rot90.mp4"),
            audio: Some(clips_dir.join("clip_rot90.mp4")),
        },
    ];
    validate_reference_media(&mut gs)?;
    assert!(matches!(
        &gs[0],
        ReferenceGroup::Video { audio: Some(_), .. }
    ));
    assert!(matches!(&gs[1], ReferenceGroup::Video { audio: None, .. }));
    let mut short = vec![ReferenceGroup::Video {
        video: clips_dir.join("clip_9f.mp4"),
        audio: None,
    }];
    assert!(validate_reference_media(&mut short).is_err());

    let bytes = std::fs::read(refs_dir.join("r2v2a_cpu_ref.safetensors"))?;
    let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
    for (clip, key) in [
        ("clip_main.mp4", "main_frames_u8"),
        ("clip_rot90.mp4", "rot90_frames_u8"),
        ("clip_9f.mp4", "clip9f_frames_u8"),
        ("clip_5f.mp4", "clip5f_frames_u8"),
    ] {
        let (got, [t, h, w]) = prepare_reference_video_rgb(&clips_dir.join(clip))?;
        let exp = tensors.tensor(key)?;
        ensure!(
            exp.shape() == [t, h, w, 3],
            "{clip}: {:?} != [{t},{h},{w},3]",
            exp.shape()
        );
        let diff = got.iter().zip(exp.data()).filter(|(a, b)| a != b).count();
        println!("MAGI2_R2V2A_VIDEO clip={clip} shape={t}x{h}x{w} diff_bytes={diff}");
        ensure!(
            diff == 0,
            "{clip}: {diff} byte diffs against same-ffmpeg reference"
        );
    }

    let prompt = "A wide shot combining ref_1 / figure_1, ref_2 / video_1, and ref_3 / audio_1.";
    let groups = [
        ReferenceGroup::Image(r2v_dir.join("ref_images/landscape_wide.png")),
        ReferenceGroup::Video {
            video: clips_dir.join("clip_main.mp4"),
            audio: None,
        },
        ReferenceGroup::Audio(clips_dir.join("clip_main.mp4")),
    ];
    let got = text_multimodal_input(&encoder, prompt, &groups)?;
    let exp_ids: Vec<u32> = crate::test_support::read_i64(&tensors, "qwen_input_ids")?
        .into_iter()
        .map(u32::try_from)
        .collect::<Result<_, _>>()?;
    let exp_mm: Vec<u8> = crate::test_support::read_i64(&tensors, "qwen_mm_types")?
        .into_iter()
        .map(u8::try_from)
        .collect::<Result<_, _>>()?;
    let exp_start =
        usize::try_from(crate::test_support::read_i64(&tensors, "qwen_prompt_start")?[0])?;
    ensure!(got.input_ids == exp_ids, "qwen_input_ids mismatch");
    ensure!(got.modality_ids == exp_mm, "qwen_mm_types mismatch");
    ensure!(got.prompt_start == exp_start, "qwen_prompt_start mismatch");
    let exp_vpix = crate::test_support::read_f32(&tensors, "qwen_pixel_values_videos")?;
    let vid_off = got.pixel_values.len() - exp_vpix.len();
    let vid_max = got.pixel_values[vid_off..]
        .iter()
        .zip(&exp_vpix)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    println!(
        "MAGI2_R2V2A_QWEN_CPU tokens={} start={} grids={} vid_pix_max_abs={vid_max:.4e}",
        got.input_ids.len(),
        got.prompt_start,
        got.grids.len()
    );
    ensure!(
        vid_max == 0.0,
        "video pixel_values max_abs={vid_max:.4e} != 0"
    );
    Ok(())
}

#[test]
fn parse_reference_groups_excludes_paired_video_audio_from_standalone_count() -> Result<()> {
    let mut entries: Vec<serde_json::Value> = (0..MAX_REFERENCE_AUDIOS)
        .map(|i| serde_json::json!({"audio_path": format!("sa_{i}.wav")}))
        .collect();
    for i in 0..2 {
        entries.push(serde_json::json!({
            "video_path": format!("v_{i}.mp4"),
            "audio_path": format!("va_{i}.wav")
        }));
    }
    let parsed = parse_reference_groups(&serde_json::to_string(&entries)?)?;
    assert_eq!(parsed.len(), MAX_REFERENCE_AUDIOS + 2);
    entries.push(serde_json::json!({"audio_path": "sa_over.wav"}));
    assert!(parse_reference_groups(&serde_json::to_string(&entries)?).is_err());
    Ok(())
}

#[test]
#[ignore = "requires FF_MAGI2_R2V2B_REFS, FF_MAGI2_R2V2B_CLIPS"]
fn r2v2b_audio_decode_and_mixed_coords_match_publisher_fixtures() -> Result<()> {
    let refs_dir = crate::test_support::env("FF_MAGI2_R2V2B_REFS")?;
    let clips_dir = crate::test_support::env("FF_MAGI2_R2V2B_CLIPS")?;
    let bytes = std::fs::read(refs_dir.join("r2v2b_cpu_ref.safetensors"))?;
    let tensors = safetensors::SafeTensors::deserialize(&bytes)?;

    let to_interleaved = |key: &str| -> Result<Vec<f32>> {
        let t = tensors.tensor(key)?;
        ensure!(
            t.shape().len() == 2 && t.shape()[0] == 2,
            "{key}: {:?}",
            t.shape()
        );
        let s = t.shape()[1];
        let src = crate::test_support::read_f32(&tensors, key)?;
        let mut out = vec![0.0f32; 2 * s];
        for i in 0..s {
            out[2 * i] = src[i];
            out[2 * i + 1] = src[s + i];
        }
        Ok(out)
    };

    // Raw ffmpeg PCM: 0 bit diffs against same-binary reference; own_track aresample control.
    for (clip, own, key) in [
        ("aud_standalone.wav", false, "raw_standalone"),
        ("aud_quiet.wav", false, "raw_quiet"),
        ("vid_delayed_audio.mp4", true, "raw_own_track"),
        ("vid_delayed_audio.mp4", false, "raw_no_own_track"),
    ] {
        let got = extract_reference_audio_raw(&clips_dir.join(clip), own)?;
        let exp = to_interleaved(key)?;
        ensure!(
            got.len() == exp.len(),
            "{key}: len {} != {}",
            got.len(),
            exp.len()
        );
        let diffs = got
            .iter()
            .zip(&exp)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!(
            "MAGI2_R2V2B_RAW key={key} samples={} bit_diffs={diffs}",
            got.len() / 2
        );
        ensure!(diffs == 0, "{key}: {diffs} bit diffs");
    }
    let own_raw = extract_reference_audio_raw(&clips_dir.join("vid_delayed_audio.mp4"), true)?;
    let no_own_raw = extract_reference_audio_raw(&clips_dir.join("vid_delayed_audio.mp4"), false)?;
    ensure!(
        own_raw.len() > no_own_raw.len(),
        "own_track aresample control: {} <= {}",
        own_raw.len(),
        no_own_raw.len()
    );

    // RMS-clamped waveform (F64 RMS vs publisher numpy F32 RMS): frozen limit 1e-6.
    const RMS_MAX_ABS_LIMIT: f32 = 1e-6;
    for (clip, own, key) in [
        ("aud_standalone.wav", false, "wav_standalone"),
        ("aud_quiet.wav", false, "wav_quiet"),
        ("vid_delayed_audio.mp4", true, "wav_own_track"),
    ] {
        let got = load_reference_audio(&clips_dir.join(clip), own)?;
        let exp = to_interleaved(key)?;
        ensure!(
            got.len() == exp.len(),
            "{key}: len {} != {}",
            got.len(),
            exp.len()
        );
        let max_abs = got
            .iter()
            .zip(&exp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "MAGI2_R2V2B_WAV key={key} samples={} max_abs={max_abs:.3e} limit={RMS_MAX_ABS_LIMIT:.1e}",
            got.len() / 2
        );
        ensure!(max_abs <= RMS_MAX_ABS_LIMIT, "{key}: max_abs={max_abs:.3e}");
    }
    // Control: unclamped raw standalone exceeds 1e-2 vs clamped reference.
    let unclamped_max = extract_reference_audio_raw(&clips_dir.join("aud_standalone.wav"), false)?
        .iter()
        .zip(&to_interleaved("wav_standalone")?)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    ensure!(
        unclamped_max > 1e-2,
        "RMS clamp control too small: {unclamped_max:.3e}"
    );

    // Mixed multi-reference _coords: standalone audio + image + video with longer audio + image.
    let c = SamplerConfig::OFFICIAL;
    let shapes = ReferenceShapes {
        audio_lens: vec![110, 150],
        audio_parents: vec![None, Some(0)],
        image_grids: vec![[16, 16], [8, 12]],
        video_grids: vec![[7, 12, 20]],
    };
    let got_coords = c.sequence_coords_with_refs([5, 4, 6], 25.0, 30, 12, &shapes)?;
    let exp_coords = crate::test_support::read_f32(&tensors, "mixed_coords")?;
    ensure!(got_coords.len() == exp_coords.len());
    let coord_diffs = got_coords
        .iter()
        .zip(&exp_coords)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let wrong_shapes = ReferenceShapes {
        audio_parents: vec![None, None],
        ..shapes
    };
    let got_wrong = c.sequence_coords_with_refs([5, 4, 6], 25.0, 30, 12, &wrong_shapes)?;
    let exp_wrong = crate::test_support::read_f32(&tensors, "mixed_coords_wrong_parent")?;
    let wrong_vs_ref = got_wrong
        .iter()
        .zip(&exp_wrong)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let wrong_rows = got_coords
        .as_chunks::<10>()
        .0
        .iter()
        .zip(got_wrong.as_chunks::<10>().0)
        .filter(|(a, b)| a != b)
        .count();
    println!(
        "MAGI2_R2V2B_COORDS rows={} bit_diffs={coord_diffs} wrong_parent_rows={wrong_rows} wrong_ref_diffs={wrong_vs_ref}",
        got_coords.len() / 10
    );
    ensure!(coord_diffs == 0 && wrong_vs_ref == 0 && wrong_rows > 0);

    // Limit check (references.py:92-110): paired video audio does not enter standalone 60 s total.
    let sa = clips_dir.join("aud_standalone.wav");
    let dv = clips_dir.join("vid_delayed_audio.mp4");
    let mut mixed_ok: Vec<ReferenceGroup> =
        (0..18).map(|_| ReferenceGroup::Audio(sa.clone())).collect();
    for _ in 0..2 {
        mixed_ok.push(ReferenceGroup::Video {
            video: dv.clone(),
            audio: Some(dv.clone()),
        });
    }
    validate_reference_media(&mut mixed_ok)?;
    let mut sa_over: Vec<ReferenceGroup> =
        (0..20).map(|_| ReferenceGroup::Audio(sa.clone())).collect();
    ensure!(validate_reference_media(&mut sa_over).is_err());

    // Qwen secondary smart_resize check on already-scaled (oh, ow): vid_delayed_audio.mp4 has
    // format.duration=3.9 s (est=8) vs 2.5 s video stream (actual n=5 < est); must PASS.
    let (_, q_grids, _) = prepare_qwen_video(&dv, (4096, 6 * 192 * 320))?;
    ensure!(
        !q_grids.is_empty(),
        "expected non-empty Qwen grids for vid_delayed_audio"
    );
    Ok(())
}

mod text;
