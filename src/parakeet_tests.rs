use super::*;

fn fill(time: usize, frequency: usize, channels: usize, salt: usize) -> Vec<f32> {
    let mut values = vec![0f32; time * frequency * channels];
    for t in 0..time {
        for f in 0..frequency {
            for c in 0..channels {
                let n = t * 17 + f * 19 + c * 23 + salt;
                values[(t * frequency + f) * channels + c] = (n % 29) as f32;
            }
        }
    }
    values
}

fn freq_pad_explicit(
    input: &[f32],
    time: usize,
    frequency: usize,
    channels: usize,
    left: usize,
    right: usize,
) -> Vec<f32> {
    let padded = frequency + left + right;
    let mut out = vec![0f32; time * padded * channels];
    let row = frequency * channels;
    let dest_row = padded * channels;
    for frame in 0..time {
        let src = frame * row;
        let dst = frame * dest_row + left * channels;
        out[dst..dst + row].copy_from_slice(&input[src..src + row]);
    }
    out
}

fn prepend(frames: &[f32], input: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(frames.len() + input.len());
    out.extend_from_slice(frames);
    out.extend_from_slice(input);
    out
}

struct HostConv<'a> {
    input: &'a [f32],
    time: usize,
    frequency: usize,
    in_channels: usize,
    out_channels: usize,
    groups: usize,
    weight: &'a [f32],
    bias: &'a [f32],
    pads: [u32; 4],
}

fn host_conv(spec: HostConv<'_>) -> Result<Vec<f32>> {
    let [time_left, time_right, freq_left, freq_right] = spec.pads;
    let out_time = conv_out(spec.time, time_left, time_right)?;
    let out_frequency = conv_out(spec.frequency, freq_left, freq_right)?;
    let group_width = spec.in_channels / spec.groups;
    let group_count = spec.out_channels / spec.groups;
    let mut output = vec![0f32; out_time * out_frequency * spec.out_channels];
    for ot in 0..out_time {
        for of in 0..out_frequency {
            for channel in 0..spec.out_channels {
                let first = channel / group_count * group_width;
                let mut sum = 0f32;
                for ic in 0..group_width {
                    for ky in 0..3usize {
                        for kx in 0..3usize {
                            let it = ot as isize * 2 - time_left as isize + ky as isize;
                            let iff = of as isize * 2 - freq_left as isize + kx as isize;
                            if it >= 0
                                && it < spec.time as isize
                                && iff >= 0
                                && iff < spec.frequency as isize
                            {
                                let source = ((it as usize) * spec.frequency + iff as usize)
                                    * spec.in_channels
                                    + first
                                    + ic;
                                let tap = ((channel * group_width + ic) * 3 + ky) * 3 + kx;
                                sum += spec.input[source] * spec.weight[tap];
                            }
                        }
                    }
                }
                output[(ot * out_frequency + of) * spec.out_channels + channel] =
                    sum + spec.bias[channel];
            }
        }
    }
    Ok(output)
}

fn weights(out_channels: usize, group_width: usize) -> (Vec<f32>, Vec<f32>) {
    let mut weight = vec![0f32; out_channels * group_width * 9];
    for (index, value) in weight.iter_mut().enumerate() {
        *value = ((index * 7 + 3) % 19) as f32;
    }
    let bias = (0..out_channels).map(|channel| channel as f32).collect();
    (weight, bias)
}

fn explicit_matches(
    time: usize,
    frequency: usize,
    channels: usize,
    groups: usize,
    prepend_frames: usize,
    cache: Option<&[f32]>,
) -> Result<()> {
    let input = fill(time, frequency, channels, 1);
    let (weight, bias) = weights(channels, channels / groups);
    let left = 2usize;
    let right = 1usize;
    let padded = freq_pad_explicit(&input, time, frequency, channels, left, right);
    let old_prefix = if let Some(cache) = cache {
        freq_pad_explicit(cache, 1, frequency, channels, left, right)
    } else {
        vec![0f32; prepend_frames * (frequency + left + right) * channels]
    };
    let old_in = prepend(&old_prefix, &padded);
    let old_time = time + if cache.is_some() { 1 } else { prepend_frames };
    let old = host_conv(HostConv {
        input: &old_in,
        time: old_time,
        frequency: frequency + left + right,
        in_channels: channels,
        out_channels: channels,
        groups,
        weight: &weight,
        bias: &bias,
        pads: [0, 0, 0, 0],
    })?;
    let new_prefix = if let Some(cache) = cache {
        cache.to_vec()
    } else {
        vec![0f32; prepend_frames * frequency * channels]
    };
    let new_in = prepend(&new_prefix, &input);
    let pads = stream_conv_pads(left as u32, right as u32);
    assert_eq!(pads, [0, 0, 2, 1]);
    let new = host_conv(HostConv {
        input: &new_in,
        time: old_time,
        frequency,
        in_channels: channels,
        out_channels: channels,
        groups,
        weight: &weight,
        bias: &bias,
        pads,
    })?;
    assert_eq!(new, old);
    if cache.is_none() {
        let mut direct = pads;
        direct[0] = u32::try_from(prepend_frames)?;
        let direct = host_conv(HostConv {
            input: &input,
            time,
            frequency,
            in_channels: channels,
            out_channels: channels,
            groups,
            weight: &weight,
            bias: &bias,
            pads: direct,
        })?;
        assert_eq!(direct, old);
    }
    let swapped = host_conv(HostConv {
        input: &new_in,
        time: old_time,
        frequency,
        in_channels: channels,
        out_channels: channels,
        groups,
        weight: &weight,
        bias: &bias,
        pads: [0, 0, 1, 2],
    })?;
    assert_eq!(swapped.len(), old.len());
    assert_ne!(swapped, old);
    Ok(())
}

#[test]
fn stream_subsample_conv_matches_explicit_frequency_pad() -> Result<()> {
    explicit_matches(25, 128, 1, 1, 2, None)?;
    let cache = fill(1, 128, 1, 9);
    explicit_matches(32, 128, 1, 1, 0, Some(&cache))?;
    let wide = fill(1, 65, 256, 11);
    explicit_matches(16, 65, 256, 256, 0, Some(&wide))?;
    Ok(())
}

#[test]
#[ignore = "requires the published Parakeet tokenizer"]
fn tdt_boundary_uses_only_base_model_pieces() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var("FF_PARAKEET_MODEL")?);
    let mut tokenizer = crate::tokenizer::load(&dir)?;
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
                crate::nemotron::NemotronSpec::read(&dir)?;
            }
            "canary-1b-v2" => {
                crate::canary::CanarySpec::read(&dir)?;
            }
            _ => {
                crate::diarization::DiarizationSpec::read(&dir)?;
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
