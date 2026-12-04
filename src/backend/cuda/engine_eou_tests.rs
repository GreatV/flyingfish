use super::*;
use anyhow::Context;
use safetensors::SafeTensors;

pub(crate) fn read_wave_public(path: &std::path::Path) -> Result<Vec<f32>> {
    read_wave(path)
}

#[test]
#[ignore = "requires an admitted CUDA device"]
fn joint_add_relu_matches_separate_ops() -> Result<()> {
    let device = Device::new(0)?;
    let stream = &device.stream;
    let speech = super::super::cubin::module(&device.ctx, "speech_ops")?;
    let fused = speech.load_function("speech_add_relu_f32")?;
    let residual = speech.load_function("speech_residual_f32")?;
    let activation =
        super::super::cubin::module(&device.ctx, "vision_ops")?.load_function("activation_f32")?;
    let cases = [
        (-3.0, 5.0),
        (3.0, -5.0),
        (-0.0, -0.0),
        (1.0, -1.0),
        (f32::INFINITY, f32::NEG_INFINITY),
        (f32::NAN, 4.0),
        (4.0, f32::NAN),
        (f32::MAX, f32::MAX),
        (f32::from_bits(1), 0.0),
    ];
    for width in [1usize, 255, 256, 257, 640] {
        let (left, right): (Vec<_>, Vec<_>) = (0..width).map(|i| cases[i % cases.len()]).unzip();
        let left = stream.clone_htod(&left)?;
        let right = stream.clone_htod(&right)?;
        let mut sum = stream.alloc_zeros::<f32>(width)?;
        let mut reference = stream.alloc_zeros::<f32>(width)?;
        let guard = -12345.0f32;
        let mut guarded = stream.clone_htod(&vec![guard; width + 2])?;
        let grid = super::super::ops::flat(width);
        let count = width as u64;
        unsafe {
            stream
                .launch_builder(&residual)
                .arg(&left)
                .arg(&right)
                .arg(&mut sum)
                .arg(&count)
                .arg(&1.0f32)
                .launch(grid)?;
            stream
                .launch_builder(&activation)
                .arg(&sum)
                .arg(&mut reference)
                .arg(&1u32)
                .arg(&(width as u32))
                .arg(&0i32)
                .launch(grid)?;
            stream
                .launch_builder(&fused)
                .arg(&left)
                .arg(&right)
                .arg(&mut guarded.slice_mut(1..=width))
                .arg(&count)
                .launch(grid)?;
        }
        let got = stream.clone_dtoh(&guarded)?;
        let expected = stream.clone_dtoh(&reference)?;
        assert_eq!(got[0], guard);
        assert_eq!(got[width + 1], guard);
        for (a, b) in got[1..=width].iter().zip(expected) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let (left, right) = cases[0];
        assert_eq!(got[1], 2.0);
        assert_ne!(got[1], left.max(0.0) + right);
    }
    Ok(())
}

#[test]
#[ignore = "admitted CUDA, F32 joint reduction against the finite host oracle"]
fn eou_finite_joint_selection_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let kernel =
        super::super::cubin::module(&device.ctx, "topk")?.load_function("finite_top_two_f32")?;
    let mut record = s.alloc_zeros::<u32>(3)?;
    for n in [2usize, 255, 256, 257, 1027] {
        let mut host: Vec<_> = (0..n).map(|i| -((i * 31 % 101 + 1) as f32)).collect();
        for (a, b, top, next) in [
            (n - 1, 0, 7.0, -1.0),
            (0, n - 1, 0.0, -0.0),
            (n.saturating_sub(4), n - 1, -0.0, 0.0),
            (n - 1, 0, f32::from_bits(0x3f80_0001), 1.0),
        ] {
            host[a] = top;
            host[b] = next;
            let (expected, gap) = crate::verify::top_two("eou.joint", &host)?;
            let (id, actual_gap) = select_joint(s, &kernel, &s.clone_htod(&host)?, &mut record)?;
            assert_eq!(id, expected);
            assert_eq!(actual_gap.to_bits(), (gap as f32).to_bits());
            host[a] = -200.0;
            host[b] = -200.0;
        }
    }
    for winner in [0, 1026] {
        for (index, invalid) in [
            (7, f32::NAN),
            (1025, f32::INFINITY),
            (31, f32::NEG_INFINITY),
        ] {
            let mut host = vec![0.0; 1027];
            host[winner] = 1.0;
            host[index] = invalid;
            let error = select_joint(s, &kernel, &s.clone_htod(&host)?, &mut record).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains(&format!("non-finite eou.joint logit at index {index}"))
            );
        }
    }
    Ok(())
}

pub(crate) fn read_wave(path: &std::path::Path) -> Result<Vec<f32>> {
    crate::media::read_wav(std::fs::File::open(path)?, 16000)
}

fn read_f32(st: &SafeTensors, key: &str) -> Result<Vec<f32>> {
    let tensor = st.tensor(key)?;
    ensure!(
        tensor.dtype() == safetensors::Dtype::F32,
        "tensor {key} dtype"
    );
    let bytes = tensor.data();
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect())
}

fn read_i64(st: &SafeTensors, key: &str) -> Result<Vec<i64>> {
    let tensor = st.tensor(key)?;
    ensure!(
        tensor.dtype() == safetensors::Dtype::I64,
        "tensor {key} dtype"
    );
    let bytes = tensor.data();
    Ok(bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| {
            i64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ])
        })
        .collect())
}

fn metrics(candidate: &[f32], reference: &[f32]) -> Result<(f64, f64)> {
    crate::verify::max_abs_rmse("eou.metrics", candidate, reference)
}

#[test]
#[ignore = "requires GPU lease; set FF_EOU_NEMO, FF_EOU_FROZEN, FF_EOU_ARM"]
fn eou_offline_encoder_matches_frozen_reference() -> Result<()> {
    let nemo =
        std::path::PathBuf::from(std::env::var("FF_EOU_NEMO").context("FF_EOU_NEMO missing")?);
    let frozen =
        std::path::PathBuf::from(std::env::var("FF_EOU_FROZEN").context("FF_EOU_FROZEN missing")?);
    let arm = std::path::PathBuf::from(std::env::var("FF_EOU_ARM").context("FF_EOU_ARM missing")?);
    let floors: serde_json::Value = serde_json::from_slice(&std::fs::read(&frozen)?)?;
    ensure!(floors["status"] == "FROZEN", "reference floors not frozen");
    let device = Device::new(0)?;
    let engine = Eou::load(&nemo, &device)?;
    let mel_bins = engine.spec.features as usize;
    for clip in ["clipA", "clipB", "prod120"] {
        let wave = read_wave(&arm.join(format!("inputs/{clip}.wav")))?;
        let features = engine.features(&wave)?;
        let rows = features.len() / mel_bins;
        let encoded = engine.encode(&features, rows)?;
        let bytes = std::fs::read(arm.join(format!("CPU-r1/media/{clip}.safetensors")))?;
        let st = SafeTensors::deserialize(&bytes)?;
        let reference_features = read_f32(&st, "features")?;
        let reference_encoded = read_f32(&st, "encoder_out")?;
        assert_eq!(features.len(), reference_features.len());
        assert_eq!(encoded.len(), reference_encoded.len());
        let (feature_abs, feature_rmse) = metrics(&features, &reference_features)?;
        let (encode_abs, encode_rmse) = metrics(&encoded, &reference_encoded)?;
        let feature_tau = &floors["metrics"][format!("media/{clip}.safetensors/features")]["tau"];
        let encode_tau = &floors["metrics"][format!("media/{clip}.safetensors/encoder_out")]["tau"];
        ensure!(
            feature_abs <= feature_tau["max_abs"].as_f64().context("feature tau")?
                && feature_rmse <= feature_tau["rmse"].as_f64().context("feature tau")?,
            "EOU features {clip} max_abs {feature_abs:e} rmse {feature_rmse:e} outside tau"
        );
        ensure!(
            encode_abs <= encode_tau["max_abs"].as_f64().context("encoder tau")?
                && encode_rmse <= encode_tau["rmse"].as_f64().context("encoder tau")?,
            "EOU encoder {clip} max_abs {encode_abs:e} rmse {encode_rmse:e} outside tau"
        );
        println!(
            "EOU_S1_CELL clip={clip} features max_abs={feature_abs:e} rmse={feature_rmse:e} tau=<{:.3e},{:.3e}> encoder max_abs={encode_abs:e} rmse={encode_rmse:e} tau=<{:.3e},{:.3e}> PASS",
            feature_tau["max_abs"].as_f64().unwrap(),
            feature_tau["rmse"].as_f64().unwrap(),
            encode_tau["max_abs"].as_f64().unwrap(),
            encode_tau["rmse"].as_f64().unwrap()
        );
    }
    println!("EOU_S1_ENCODER_GATE PASS clips=3 within_tau=true");
    Ok(())
}

#[test]
#[ignore = "requires GPU lease; set FF_EOU_NEMO, FF_EOU_FROZEN, FF_EOU_ARM"]
fn eou_offline_decode_matches_frozen_tokens() -> Result<()> {
    let nemo =
        std::path::PathBuf::from(std::env::var("FF_EOU_NEMO").context("FF_EOU_NEMO missing")?);
    let frozen =
        std::path::PathBuf::from(std::env::var("FF_EOU_FROZEN").context("FF_EOU_FROZEN missing")?);
    let arm = std::path::PathBuf::from(std::env::var("FF_EOU_ARM").context("FF_EOU_ARM missing")?);
    let _floors: serde_json::Value = serde_json::from_slice(&std::fs::read(&frozen)?)?;
    let device = Device::new(0)?;
    let mut engine = Eou::load(&nemo, &device)?;
    let mel_bins = engine.spec.features as usize;
    let eou = engine.spec.vocab_size as u32 - 2;
    for clip in ["clipA", "clipB", "prod120"] {
        let wave = read_wave(&arm.join(format!("inputs/{clip}.wav")))?;
        let features = engine.features(&wave)?;
        let tokens = engine.decode(&features, features.len() / mel_bins)?;
        let bytes = std::fs::read(arm.join(format!("CPU-r1/media/{clip}.safetensors")))?;
        let st = SafeTensors::deserialize(&bytes)?;
        let reference = read_i64(&st, "token_ids")?;
        let reference_eou = read_i64(&st, "eou_positions")?;
        ensure!(
            tokens.len() == reference.len(),
            "EOU decode {clip} token count {} against reference {}",
            tokens.len(),
            reference.len()
        );
        for (index, (left, right)) in tokens.iter().zip(&reference).enumerate() {
            ensure!(
                i64::from(*left) == *right,
                "EOU decode {clip} token {index} = {left} against {right}"
            );
        }
        let emitted: Vec<i64> = tokens
            .iter()
            .enumerate()
            .filter(|(_, token)| **token as i64 == i64::from(eou))
            .map(|(index, _)| index as i64)
            .collect();
        ensure!(
            emitted == reference_eou,
            "EOU decode {clip} eou positions {emitted:?} against {reference_eou:?}"
        );
        println!(
            "EOU_S2_CELL clip={clip} tokens={} eou_positions={} exact=true PASS",
            tokens.len(),
            emitted.len()
        );
    }
    println!("EOU_S2_DECODE_GATE PASS clips=3 token_ids_exact=true");
    Ok(())
}
