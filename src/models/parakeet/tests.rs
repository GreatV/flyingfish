use super::*;

#[test]
#[ignore = "requires the published Parakeet tokenizer"]
fn tdt_boundary_uses_only_base_model_pieces() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var("FF_PARAKEET_MODEL")?);
    let mut tokenizer = crate::format::tokenizer::load(&dir)?;
    let vocabulary = tokenizer.get_vocab(false);
    assert_eq!(vocabulary.len(), 8192);
    for (piece, id) in vocabulary {
        assert_eq!(token_starts_word(&tokenizer, id), piece.starts_with('▁'));
    }
    let added = "▁boundary-control-only";
    tokenizer.add_tokens(&[tokenizers::AddedToken::from(added, false)]);
    assert!(!token_starts_word(
        &tokenizer,
        tokenizer.token_to_id(added).unwrap()
    ));
    assert!(!token_starts_word(&tokenizer, u32::MAX));
    Ok(())
}

#[test]
fn tdt_cues_use_durations_and_previous_token_punctuation() -> Result<()> {
    let tokens = [8192, 10, 11, 12, 2, 13, 14, 15, 16, 17, 18];
    let durations = [0, 2, 1, 1, 0, 1, 1, 1, 2, 1, 1];
    let decode_calls = std::cell::Cell::new(0usize);
    let decode = |_: &Path, ids: &[u32]| -> Result<String> {
        decode_calls.set(decode_calls.get() + 1);
        Ok(match ids {
            [8192, 10, 11, 12, 2, 13, 14, 15, 16, 17, 18] => {
                "hello world. Next sentence!'cause".into()
            }
            [10] => "hello".into(),
            [11] => " wo".into(),
            [12] => "rld".into(),
            [13] => ".".into(),
            [14] => " Next".into(),
            [15] => " sentence".into(),
            [16] => "!".into(),
            [17] => "'".into(),
            [18] => "cause".into(),
            _ => String::new(),
        })
    };
    let result = tdt_cues_with(
        Path::new("model"),
        &tokens,
        &durations,
        8192,
        decode,
        |token| token == 17,
    )?;
    assert_eq!(result.text, "hello world. Next sentence!'cause");
    assert_eq!(decode_calls.get(), 10);
    assert_eq!(result.words.len(), 5, "{:?}", result.words);
    assert_eq!(result.words[0].text, "hello");
    assert_eq!((result.words[0].start, result.words[0].end), (0.0, 0.16));
    assert_eq!(result.words[1].text, "world.");
    assert_eq!((result.words[1].start, result.words[1].end), (0.16, 0.32));
    assert_eq!(result.words[2].text, "Next");
    assert_eq!((result.words[2].start, result.words[2].end), (0.4, 0.48));
    assert_eq!(result.words[3].text, "sentence!");
    assert_eq!((result.words[3].start, result.words[3].end), (0.48, 0.56));
    assert_eq!(result.words[4].text, "'cause");
    assert_eq!((result.words[4].start, result.words[4].end), (0.72, 0.88));
    assert!(
        result
            .words
            .iter()
            .all(|word| word.text == word.text.trim())
    );
    assert_eq!(result.segments.len(), 3);
    assert_eq!(result.segments[0].text, "hello world.");
    assert_eq!(
        (result.segments[0].start, result.segments[0].end),
        (0.0, 0.32)
    );
    assert_eq!(result.segments[1].text, "Next sentence!");
    assert_eq!(
        (result.segments[1].start, result.segments[1].end),
        (0.4, 0.56)
    );
    assert_eq!(result.segments[2].text, "'cause");
    assert_eq!(
        (result.segments[2].start, result.segments[2].end),
        (0.72, 0.88)
    );
    let (_, undelimited) = tdt_word_segments(vec![
        (
            false,
            crate::media::TextSegment {
                start: 0.0,
                end: 0.08,
                text: "hello".into(),
            },
        ),
        (
            false,
            crate::media::TextSegment {
                start: 0.08,
                end: 0.16,
                text: " world".into(),
            },
        ),
    ]);
    assert_eq!(undelimited.len(), 1);
    assert_eq!(undelimited[0].text, "hello world");
    assert_eq!((undelimited[0].start, undelimited[0].end), (0.0, 0.16));
    let boundary_calls = std::cell::Cell::new(0usize);
    let boundary_decode = |_: &Path, ids: &[u32]| -> Result<String> {
        boundary_calls.set(boundary_calls.get() + 1);
        Ok(match ids {
            [8192, 20, 21, 22] => "hello world".into(),
            [20] => "hello".into(),
            [21] => " ".into(),
            [22] => "world".into(),
            _ => String::new(),
        })
    };
    let boundary_only = tdt_cues_with(
        Path::new("model"),
        &[8192, 20, 21, 22],
        &[0, 1, 1, 1],
        8192,
        boundary_decode,
        |token| token == 21,
    )?;
    assert_eq!(boundary_calls.get(), 4);
    assert_eq!(boundary_only.text, "hello world");
    assert_eq!(boundary_only.words.len(), 2);
    assert_eq!(boundary_only.words[0].text, "hello");
    assert_eq!(boundary_only.words[1].text, "world");
    assert_eq!(
        (boundary_only.words[1].start, boundary_only.words[1].end),
        (0.16, 0.24)
    );
    assert_eq!(boundary_only.segments.len(), 1);
    assert_eq!(boundary_only.segments[0].text, "hello world");
    Ok(())
}
#[test]
#[ignore = "requires four published speech checkpoints"]
fn published_speech_manifests_match_four_headers() -> Result<()> {
    let root = std::path::PathBuf::from(std::env::var("FF_SPEECH_MODELS")?);
    for (name, count) in [
        ("parakeet-tdt-0.6b-v3", 723),
        ("nemotron-3.5-asr-streaming-0.6b", 655),
        ("canary-1b-v2", 1507),
        ("Nemotron-3-Diarization", 417),
    ] {
        let dir = root.join(name);
        match name {
            "parakeet-tdt-0.6b-v3" => {
                ParakeetSpec::read(&dir)?;
            }
            "nemotron-3.5-asr-streaming-0.6b" => {
                crate::models::nemotron::NemotronSpec::read(&dir)?;
            }
            "canary-1b-v2" => {
                crate::models::canary::CanarySpec::read(&dir)?;
            }
            _ => {
                crate::models::diarization::DiarizationSpec::read(&dir)?;
            }
        }
        assert_eq!(
            MappedCheckpoint::open(&dir)?
                .typed_headers()?
                .values()
                .map(|h| h.entries().count())
                .sum::<usize>(),
            count
        );
    }
    Ok(())
}
