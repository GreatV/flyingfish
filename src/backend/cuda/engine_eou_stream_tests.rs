use super::*;
use anyhow::Context;
use safetensors::SafeTensors;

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
fn eou_streaming_matches_frozen_reference() -> Result<()> {
    let nemo =
        std::path::PathBuf::from(std::env::var("FF_EOU_NEMO").context("FF_EOU_NEMO missing")?);
    let frozen =
        std::path::PathBuf::from(std::env::var("FF_EOU_FROZEN").context("FF_EOU_FROZEN missing")?);
    let arm = std::path::PathBuf::from(std::env::var("FF_EOU_ARM").context("FF_EOU_ARM missing")?);
    let floors: serde_json::Value = serde_json::from_slice(&std::fs::read(&frozen)?)?;
    ensure!(floors["status"] == "FROZEN", "reference floors not frozen");
    let device = Device::new(0)?;
    let mut engine = Eou::load(&nemo, &device)?;
    let wave =
        crate::backend::cuda::engine_eou::tests::read_wave_public(&arm.join("inputs/clipA.wav"))?;
    let features = engine.features(&wave)?;
    {
        // step-1 enc rows against the frozen cell (post table reversal)
        let mel_bins = engine.spec.features as usize;
        let mut session = engine.encoder.eou_stream()?;
        let mut window = vec![0f32; 25 * mel_bins];
        window[..9 * mel_bins].copy_from_slice(&features[..9 * mel_bins]);
        let s0 = engine
            .encoder
            .eou_encode_step(&mut session, &window[..9 * mel_bins], 2)?;
        window[..8 * mel_bins].fill(0.0);
        window[8 * mel_bins..].copy_from_slice(&features[..17 * mel_bins]);
        let s1 = engine.encoder.eou_encode_step(&mut session, &window, 2)?;
        let cell_bytes = std::fs::read(arm.join("CPU-r1/media/clipA.safetensors"))?;
        let cell_st = SafeTensors::deserialize(&cell_bytes)?;
        let ref0 = read_f32(&cell_st, "stream_step0_enc_out")?;
        let ref1 = read_f32(&cell_st, "stream_step1_enc_out")?;
        let (m0, r0) = metrics(&s0.rows, &ref0)?;
        let (m1, r1) = metrics(&s1.rows, &ref1)?;
        println!(
            "EOU_S3_STEP step0 max_abs={m0:e} rmse={r0:e} step1 max_abs={m1:e} rmse={r1:e} s1_head={:?} ref1_head={:?}",
            &s1.rows[..4],
            &ref1[..4]
        );
    }
    for clip in ["clipA", "clipB"] {
        let wave = crate::backend::cuda::engine_eou::tests::read_wave_public(
            &arm.join(format!("inputs/{clip}.wav")),
        )?;
        let clip_features = engine.features(&wave)?;
        let (utterances, min_margin) = engine.stream_decode(&clip_features)?;
        let bytes = std::fs::read(arm.join(format!("CPU-r1/media/{clip}.safetensors")))?;
        let st = SafeTensors::deserialize(&bytes)?;
        let report: serde_json::Value =
            serde_json::from_slice(&std::fs::read(arm.join("CPU-r1/stream-report.json"))?)?;
        let expected_counts: Vec<usize> = report[clip]["utterance_token_counts"]
            .as_array()
            .context("utterance counts")?
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        ensure!(
            utterances.len() == expected_counts.len(),
            "EOU stream utterances {} against {}",
            utterances.len(),
            expected_counts.len()
        );
        for (index, tokens) in utterances.iter().enumerate() {
            let key = format!("stream_utt{index}_token_ids");
            let reference = read_i64(&st, &key)?;
            ensure!(
                tokens.len() == reference.len(),
                "EOU stream utterance {index} tokens {} against {}",
                tokens.len(),
                reference.len()
            );
            for (position, (left, right)) in tokens.iter().zip(&reference).enumerate() {
                ensure!(
                    i64::from(*left) == *right,
                    "EOU stream utterance {index} token {position} = {left} against {right}"
                );
            }
            println!(
                "EOU_S3_UTT clip={clip} index={index} tokens={} exact=true PASS",
                tokens.len()
            );
        }
        println!(
            "EOU_S3_STREAM_GATE PASS clip={clip} utterances={} min_top1_top2_gap={min_margin:e}",
            utterances.len()
        );
    }
    Ok(())
}

#[test]
fn streaming_windows_match_frame_indices_and_borrow_full_spans() {
    let bins = 128;
    for frames in [1, 8, 9, 16, 17, 24, 25, 32, 33, 2_001] {
        let features: Vec<_> = (0..frames * bins)
            .map(|i| if i % 251 == 0 { -0.0 } else { i as f32 })
            .collect();
        let mut scratch = vec![f32::NAN; 25 * bins];
        for step in 0..=frames / 8 {
            let window = stream_window(&features, bins, step, &mut scratch);
            let rows = if step == 0 { 9 } else { 25 };
            assert_eq!(window.len(), rows * bins);
            for (i, value) in window.iter().enumerate() {
                let row = (i / bins) as isize;
                let frame = match step {
                    0 => row,
                    1 => row - 8,
                    _ => 8 * step as isize - 16 + row,
                };
                let expected = if (0..frames as isize).contains(&frame) {
                    features[frame as usize * bins + i % bins]
                } else {
                    0.0
                };
                assert_eq!(value.to_bits(), expected.to_bits());
            }
            if step >= 2 {
                let start = (8 * step - 16) * bins;
                if start + window.len() <= features.len() {
                    assert_eq!(window.as_ptr(), features[start..].as_ptr());
                    assert_ne!(window[0].to_bits(), features[start + bins].to_bits());
                }
            }
        }
    }
}

#[test]
fn eou_step_closes_utterance_on_mid_row_eou() {
    let mid = vec![4u32, 1019, 1024, 30];
    assert!(step_closes_utterance(&mid, 1024));
    let tail = vec![4u32, 1019, 1024];
    assert!(step_closes_utterance(&tail, 1024));
    let none = vec![4u32, 1019, 30];
    assert!(!step_closes_utterance(&none, 1024));
}

#[test]
#[ignore = "GPU; set FF_EOU_NEMO to the published .nemo"]
fn eou_encode_step_without_valid_rows_or_cache_errors() -> Result<()> {
    let nemo =
        std::path::PathBuf::from(std::env::var("FF_EOU_NEMO").context("FF_EOU_NEMO missing")?);
    let device = Device::new(0)?;
    let engine = Eou::load(&nemo, &device)?;
    let mut session = engine.encoder.eou_stream()?;
    let mel_bins = engine.spec.features as usize;
    let window = vec![0f32; 25 * mel_bins];
    let err = match engine.encoder.eou_encode_step(&mut session, &window, 0) {
        Ok(_) => panic!("a fully invalid window on an empty cache must error"),
        Err(err) => err,
    };
    assert!(
        err.to_string().contains("no valid rows"),
        "unexpected error: {err}"
    );
    Ok(())
}
