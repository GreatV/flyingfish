use super::*;
use std::io::Write;

#[test]
fn pooled_masks_reject_invalid_logits_and_keep_threshold_ties() -> Result<()> {
    for threshold in [f64::NAN, f64::INFINITY, -0.001, 1.001] {
        assert!(validate_threshold(threshold).is_err());
    }
    for threshold in [0.0, 0.5, 1.0] {
        validate_threshold(threshold)?;
    }
    let frames = |bad: f32| {
        let mut logits = vec![0.0; 16 * 8];
        for row in 0..8 {
            logits[row * 8 + 1] = 2.0;
            logits[row * 8 + 2] = 1.0;
        }
        logits[7 * 8 + 7] = bad;
        let mut valid = vec![true; 16];
        valid[8] = false;
        DiarizationFrames {
            logits,
            valid,
            speakers: 8,
            factor: 8,
            frame_seconds: 0.01,
        }
    };
    let masks = pool_frames(frames(0.0), 0.5)?;
    assert_eq!(
        (masks.frames, masks.speakers, masks.frame_seconds),
        (2, 8, 0.08)
    );
    assert_eq!(&masks.active[..4], &[false, true, true, false]);
    assert_eq!(masks.pooled[0], 0.5);
    assert!(masks.active[8..].iter().all(|&v| !v));
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(pool_frames(frames(invalid), 0.5).is_err());
    }
    Ok(())
}

#[test]
fn speaker_segments_preserve_overlap_mask_and_default_threshold() -> Result<()> {
    let logits = [10.0, -10.0, 10.0, 10.0, -10.0, 10.0, -10.0, 10.0];
    let mask = [true, true, true, false];
    let segments = speaker_segments(&logits, 2, Some(&mask), DIARIZATION_THRESHOLD, 0.01)?;
    assert_eq!(segments.len(), 2);
    assert_eq!((segments[0].start, segments[0].end), (0.0, 0.02));
    assert_eq!((segments[1].start, segments[1].end), (0.01, 0.03));
    assert_eq!(segments[0].text, "speaker_0");
    assert_eq!(segments[1].text, "speaker_1");
    let mut rttm = Vec::new();
    crate::media::write_rttm(&mut rttm, "clip", &segments)?;
    assert_eq!(
        String::from_utf8(rttm)?,
        "SPEAKER clip 1 0.000 0.020 <NA> <NA> speaker_0 <NA> <NA>\nSPEAKER clip 1 0.010 0.020 <NA> <NA> speaker_1 <NA> <NA>\n"
    );
    assert_eq!(DIARIZATION_THRESHOLD, 0.5);
    assert!(speaker_segments(&[0.0], 1, None, DIARIZATION_THRESHOLD, 0.01)?.is_empty());
    Ok(())
}

#[test]
fn streaming_first_last_chunk_keeps_centered_frontend() {
    assert!(!streaming_final_right_pad(0, true));
    assert!(streaming_final_right_pad(1, true));
    assert!(!streaming_final_right_pad(1, false));
}

#[test]
fn streaming_mask_tracks_emitted_frames_without_right_context() -> Result<()> {
    let mask = [true; 104];
    let emitted = vec![0.0; 72 * 8];
    assert_eq!(emitted_stream_mask(&mask, &emitted, 8)?.len(), 72);
    let final_logits = vec![0.0; 32 * 8];
    let mut accumulated = emitted_stream_mask(&mask, &emitted, 8)?.to_vec();
    accumulated.extend_from_slice(emitted_stream_mask(&mask[72..], &final_logits, 8)?);
    assert_eq!(accumulated.len(), 104);
    let too_many = vec![0.0; 105 * 8];
    assert!(emitted_stream_mask(&mask, &too_many, 8).is_err());
    Ok(())
}

#[test]
fn published_layout_rejects_same_size_convolution_axis_swap() -> Result<()> {
    let config = json!({
        "architectures":["Nemotron3DiarizationForAudioFrameClassification"],
        "audio_config":{
            "attention_dropout":0.0,"hidden_act":"gelu","hidden_size":512,
            "initializer_range":0.02,"intermediate_size":2048,"max_position_embeddings":5000,
            "model_type":"nemotron3_diarization_audio","num_attention_heads":8,
            "num_hidden_layers":31,"num_key_value_heads":8,"num_mel_bins":128,
            "partial_rotary_factor":1.0,"rope_parameters":{
                "partial_rotary_factor":1.0,"rope_theta":10000.0,"rope_type":"default"
            },"subsampling_factor":8
        },
        "chunk_length":340,"chunk_right_context":40,"dtype":"float32","fifo_length":40,
        "head_config":{"audio_hidden_size":512,"hidden_size":192,"model_type":"",
            "num_speakers":8,"subsampling_factor":8},
        "initializer_range":0.02,"model_type":"nemotron3_diarization",
        "speaker_cache_update_period":300,
        "streaming_config":{"fifo_length":264,"latest_frames_score_boost":0.05,
            "min_positive_scores_rate":0.5,"model_type":"","num_speakers":8,
            "prediction_score_threshold":0.25,"speaker_cache_length":264,
            "speaker_cache_silence_frames_per_speaker":1,"speaker_cache_update_period":222,
            "strong_boost_rate":0.75,"subsampling_factor":8,"weak_boost_rate":1.5},
        "transformers_version":"5.18.0.dev0"
    });
    let processor = json!({
        "feature_extractor":{"feature_extractor_type":"NemotronAsrStreamingFeatureExtractor",
            "feature_size":128,"hop_length":160,"n_fft":512,"padding_side":"right",
            "padding_value":0.0,"preemphasis":0.97,"return_attention_mask":true,
            "sampling_rate":16000,"win_length":400},
        "processor_class":"Nemotron3DiarizationProcessor","streaming_mode":"low_latency",
        "streaming_modes":{"low_latency":[9,4],"ultra_low_latency":[3,1],"very_low_latency":[6,2]},
        "subsampling_factor":8
    });
    let spec = DiarizationSpec::from_json(&config, &processor)?;
    let directory = std::env::temp_dir().join(format!(
        "flyingfish-diarization-layout-{}",
        std::process::id()
    ));
    std::fs::create_dir(&directory)?;
    let write = |swapped: bool| -> Result<()> {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, (_, mut shape)) in spec.expected_tensors() {
            if swapped && name == "model.upsampler.conv.weight" {
                shape.swap(1, 2);
            }
            let bytes = shape.iter().product::<usize>() * 4;
            header.insert(
                name,
                json!({"dtype":"F32","shape":shape,"data_offsets":[offset,offset+bytes]}),
            );
            offset += bytes;
        }
        let mut header = serde_json::to_vec(&header)?;
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut file = std::fs::File::create(directory.join("model.safetensors"))?;
        file.write_all(&(header.len() as u64).to_le_bytes())?;
        file.write_all(&header)?;
        file.set_len((8 + header.len() + offset) as u64)?;
        Ok(())
    };
    write(false)?;
    let checkpoint = MappedCheckpoint::open(&directory)?;
    assert_eq!(spec.validate_checkpoint(&checkpoint)?, 417);
    drop(checkpoint);
    write(true)?;
    let checkpoint = MappedCheckpoint::open(&directory)?;
    assert!(spec.validate_checkpoint(&checkpoint).is_err());
    drop(checkpoint);
    std::fs::remove_file(directory.join("model.safetensors"))?;
    std::fs::remove_dir(directory)?;
    Ok(())
}
