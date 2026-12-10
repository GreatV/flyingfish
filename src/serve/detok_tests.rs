use super::*;

fn byte_level_bpe() -> Result<tokenizers::models::bpe::BPE> {
    let mut alphabet = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .collect::<Vec<_>>();
    alphabet.sort_unstable();
    let vocab: tokenizers::models::bpe::Vocab = alphabet
        .into_iter()
        .enumerate()
        .map(|(id, character)| (character.to_string(), id as u32))
        .chain([("[UNK]".into(), 256)])
        .collect();
    tokenizers::models::bpe::BPE::builder()
        .vocab_and_merges(vocab, Vec::new())
        .unk_token("[UNK]".into())
        .build()
        .map_err(|error| anyhow::anyhow!("fixture model: {error}"))
}

fn streaming_fixture(byte_fallback: bool) -> Result<Shared> {
    let mut tokenizer = if byte_fallback {
        let vocab = (0..256)
            .map(|byte| (format!("<0x{byte:02X}>"), byte))
            .chain([
                ("a".into(), 256),
                ("b".into(), 257),
                (" ".into(), 258),
                ("[UNK]".into(), 259),
            ])
            .collect();
        let model = tokenizers::models::wordlevel::WordLevel::builder()
            .vocab(vocab)
            .unk_token("[UNK]".into())
            .build()
            .map_err(|error| anyhow::anyhow!("fixture model: {error}"))?;
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_decoder(Some(tokenizers::decoders::sequence::Sequence::new(vec![
            tokenizers::decoders::byte_fallback::ByteFallback::new().into(),
            tokenizers::decoders::fuse::Fuse::new().into(),
        ])));
        tokenizer
    } else {
        let mut tokenizer = Tokenizer::new(byte_level_bpe()?);
        tokenizer.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, false, false),
        ));
        tokenizer.with_decoder(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::default(),
        ));
        tokenizer
    };
    tokenizer.add_special_tokens(&[tokenizers::AddedToken::from("<end>", true)]);
    Ok(Shared::new(tokenizer))
}

fn check_stream(shared: &Shared, ids: &[u32], grouped: bool) -> Result<usize> {
    let expected = shared
        .tokenizer
        .decode(ids, true)
        .map_err(|error| anyhow::anyhow!("fixture decode: {error}"))?;
    let mut detok = shared.detok();
    let mut emitted = String::new();
    let mut first = 0;
    let mut turn = 0;
    while first < ids.len() {
        let count = if grouped { [1, 5, 2, 13][turn % 4] } else { 1 };
        let last = (first + count).min(ids.len());
        emitted.push_str(&detok.push(&ids[first..last])?);
        first = last;
        turn += 1;
    }
    emitted.push_str(&detok.finish()?);
    assert_eq!(emitted, expected);
    assert_eq!(detok.text(), expected);
    assert_eq!(detok.ids(), ids);
    let visits = detok.decode_visits.get();
    assert!(
        visits <= 16 * ids.len(),
        "visits={visits} tokens={}",
        ids.len()
    );
    Ok(visits)
}

#[test]
fn streaming_detok_matches_batch_with_linear_work() -> Result<()> {
    let count = 8192;
    for byte_fallback in [false, true] {
        let shared = streaming_fixture(byte_fallback)?;
        let special = shared.token_id("<end>")?;
        let pattern = if byte_fallback {
            vec![256, 0xC3, 0xA9, 257, 0xF0, 0x9F, 0x8C, 0x8D, 258, special]
        } else {
            shared.encode("ab é 中🌍 ")?
        };
        let ids = pattern
            .iter()
            .copied()
            .cycle()
            .take(count)
            .collect::<Vec<_>>();
        for grouped in [false, true] {
            let visits = check_stream(&shared, &ids, grouped)?;
            eprintln!(
                "PASS detok_linear fallback={byte_fallback} grouped={grouped} tokens={count} visits={visits} bound={}",
                16 * count
            );
        }
        let visits = check_stream(&shared, &vec![special; count], false)?;
        eprintln!("PASS detok_specials fallback={byte_fallback} tokens={count} visits={visits}");
        let invalid = if byte_fallback {
            255
        } else {
            shared.token_id("ÿ")?
        };
        let mut tail = vec![invalid; count];
        tail.push(if byte_fallback {
            0xC3
        } else {
            shared.token_id("Ã")?
        });
        let visits = check_stream(&shared, &tail, false)?;
        eprintln!(
            "PASS detok_replacements fallback={byte_fallback} tokens={} visits={visits}",
            tail.len()
        );
        if !byte_fallback {
            let mixed = (0..count)
                .map(|i| ((i * 197 + i / 17) % 256) as u32)
                .collect::<Vec<_>>();
            check_stream(&shared, &mixed, false)?;
            check_stream(&shared, &mixed, true)?;
            let ordinary = shared.token_id("a")?;
            let cycles = [invalid; 8]
                .into_iter()
                .chain([ordinary])
                .cycle()
                .take(count)
                .collect::<Vec<_>>();
            for grouped in [false, true] {
                check_stream(&shared, &cycles, grouped)?;
            }
        }
        let mut detok = shared.detok();
        assert!(detok.push(&[u32::MAX]).is_err());
        assert!(detok.ids().is_empty());
        if !byte_fallback {
            let ids = shared.encode("é")?;
            assert_eq!(ids.len(), 2);
            assert_eq!(detok.push(&ids[..1])?, "");
            assert_eq!(detok.push(&ids[1..])?, "é");
            assert_eq!(detok.finish()?, "");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires FF_DETOK_MODEL pointing at a model directory with tokenizer.json"]
fn push_holds_back_and_releases_multibyte() {
    let dir = std::env::var("FF_DETOK_MODEL").expect("FF_DETOK_MODEL");
    let shared = Shared::load(Path::new(&dir)).expect("load");
    let text = "你好，世界！ emoji 🌍 test";
    let ids = shared.encode(text).expect("encode");
    let mut detok = shared.detok();
    let mut emitted = String::new();
    for id in &ids {
        emitted.push_str(&detok.push(std::slice::from_ref(id)).expect("push"));
    }
    emitted.push_str(&detok.finish().expect("finish"));
    assert_eq!(detok.ids(), ids.as_slice());
    assert_eq!(detok.text(), text);
    assert_eq!(emitted, text);
}

#[test]
fn byte_fallback_matches_atomic_run_semantics_for_valid_and_invalid_runs() -> Result<()> {
    let shared = streaming_fixture(true)?;
    let bytes = [
        0xE4u32, 0xBD, 0xA0, 0xE5, 0xA5, 0xBD, 0xF0, 0x9F, 0x8C, 0x8D,
    ];
    check_stream(&shared, &bytes, false)?;
    check_stream(&shared, &bytes, true)?;

    let mut sep = shared.detok();
    assert_eq!(sep.push(&[0xE4, 0xBD, 0xA0])?, "");
    assert_eq!(sep.push(&[256])?, "你a");
    assert_eq!(sep.push(&[0xE5, 0xA5, 0xBD])?, "");
    assert_eq!(sep.push(&[257])?, "好b");
    assert_eq!(sep.push(&[0xF0, 0x9F, 0x8C, 0x8D])?, "");
    assert_eq!(sep.finish()?, "🌍");
    assert_eq!(sep.text(), "你a好b🌍");

    for ids in [
        &[0xE4u32, 0xBD, 0xA0, 0xE5][..],
        &[256, 0xE4, 0xBD, 0xA0, 0xFF, 257][..],
    ] {
        for grouped in [false, true] {
            check_stream(&shared, ids, grouped)?;
        }
    }
    assert_eq!(
        shared.decode_ids(&[0xE4, 0xBD, 0xA0, 0xE5])?,
        "\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}"
    );
    assert_eq!(
        shared.decode_ids(&[0xE4, 0xBD, 0xA0, 0xE5, 256])?,
        "\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}a"
    );
    Ok(())
}

#[test]
fn sequence_wrapped_byte_level_and_literal_fffd_stream_in_linear_work() -> Result<()> {
    let mut tok = Tokenizer::new(byte_level_bpe()?);
    tok.with_decoder(Some(tokenizers::decoders::sequence::Sequence::new(vec![
        tokenizers::pre_tokenizers::byte_level::ByteLevel::default().into(),
        tokenizers::decoders::strip::Strip::new(' ', 0, 0).into(),
    ])));
    let wrapped = Shared::new(tok);
    assert!(wrapped.byte_level);
    assert!(!wrapped.pure_byte_level);
    let invalid = wrapped.token_id("ÿ")?;
    let ordinary = wrapped.token_id("a")?;
    let mut seq_ids = vec![invalid; 2048];
    seq_ids.push(ordinary);
    check_stream(&wrapped, &seq_ids, false)?;

    let wl_vocab = [
        ("\u{FFFD}".into(), 0u32),
        ("a".into(), 1),
        ("[UNK]".into(), 2),
    ]
    .into_iter()
    .collect();
    let wl = tokenizers::models::wordlevel::WordLevel::builder()
        .vocab(wl_vocab)
        .unk_token("[UNK]".into())
        .build()
        .map_err(|e| anyhow::anyhow!("wl: {e}"))?;
    let mut wl_tok = Tokenizer::new(wl);
    wl_tok.with_decoder(Some(tokenizers::decoders::fuse::Fuse::new()));
    let wl_shared = Shared::new(wl_tok);
    let mut fffd_ids = vec![0u32; 2048];
    fffd_ids.push(1);
    let mut d = wl_shared.detok();
    assert_eq!(d.push(&[0])?, "\u{FFFD}");
    check_stream(&wl_shared, &fffd_ids, false)?;

    assert_eq!(wl_shared.decode_ids(&[0, 1])?, "\u{FFFD}a");
    assert!(wl_shared.decode_ids(&[u32::MAX]).is_err());
    Ok(())
}

#[test]
fn byte_fallback_strip_and_downstream_decoders_match_batch() -> Result<()> {
    let make_bf = |decoders: Vec<DecoderWrapper>| -> Result<Shared> {
        let vocab = (0..256)
            .map(|byte| (format!("<0x{byte:02X}>"), byte))
            .chain([
                (String::new(), 256),
                ("a".into(), 257),
                ("[UNK]".into(), 258),
                (" ".into(), 259),
                (" b".into(), 260),
                (" a".into(), 261),
                ("\u{FFFD}".into(), 262),
            ])
            .collect();
        let model = tokenizers::models::wordlevel::WordLevel::builder()
            .vocab(vocab)
            .unk_token("[UNK]".into())
            .build()
            .map_err(|e| anyhow::anyhow!("wl: {e}"))?;
        let mut tok = Tokenizer::new(model);
        tok.with_decoder(Some(tokenizers::decoders::sequence::Sequence::new(
            decoders,
        )));
        Ok(Shared::new(tok))
    };

    let strip2 = make_bf(vec![
        tokenizers::decoders::byte_fallback::ByteFallback::new().into(),
        tokenizers::decoders::fuse::Fuse::new().into(),
        tokenizers::decoders::strip::Strip::new(' ', 2, 0).into(),
    ])?;
    assert!(strip2.byte_fallback);
    assert!(strip2.hold_back_fffd);
    assert!(strip2.has_strip);
    for ids in [
        &[256u32, 0x20, 0x20, 0x61][..],
        &[0x20, 0x20, 0x20, 261][..],
        &[257, 259, 259, 259, 260][..],
        &[0x20, 0x20, 0xE4, 0xBD, 0xA0, 0xE5][..],
        &[259, 262, 0x20, 0x61][..],
    ] {
        for grouped in [false, true] {
            check_stream(&strip2, ids, grouped)?;
        }
    }

    let plain_bf = make_bf(vec![
        tokenizers::decoders::byte_fallback::ByteFallback::new().into(),
        tokenizers::decoders::fuse::Fuse::new().into(),
    ])?;
    assert!(plain_bf.byte_fallback);
    assert!(!plain_bf.has_strip);
    for ids in [
        &[262u32, 0x61][..],
        &[257, 262, 0xE4, 0xBD, 0xA0, 0xE5, 260][..],
    ] {
        for grouped in [false, true] {
            check_stream(&plain_bf, ids, grouped)?;
        }
    }

    let plain_strip2 = make_bf(vec![
        tokenizers::decoders::fuse::Fuse::new().into(),
        tokenizers::decoders::strip::Strip::new(' ', 2, 0).into(),
    ])?;
    assert!(!plain_strip2.byte_fallback);
    assert!(plain_strip2.has_strip);
    for grouped in [false, true] {
        check_stream(&plain_strip2, &[257, 259, 259, 259, 260], grouped)?;
    }

    let strip_fffd = make_bf(vec![
        tokenizers::decoders::byte_fallback::ByteFallback::new().into(),
        tokenizers::decoders::fuse::Fuse::new().into(),
        tokenizers::decoders::strip::Strip::new('\u{FFFD}', 1, 0).into(),
    ])?;
    check_stream(&strip_fffd, &[0xE5], false)?;

    let downstream_replace = make_bf(vec![
        tokenizers::decoders::byte_fallback::ByteFallback::new().into(),
        tokenizers::decoders::fuse::Fuse::new().into(),
        tokenizers::normalizers::replace::Replace::new("a", "b")
            .map_err(|e| anyhow::anyhow!("replace: {e}"))?
            .into(),
    ])?;
    assert!(!downstream_replace.byte_fallback);
    assert!(downstream_replace.hold_back_fffd);
    for grouped in [false, true] {
        check_stream(
            &downstream_replace,
            &[0x61, 0xC3, 0xA9, 257, 0xE4, 0xBD, 0xA0],
            grouped,
        )?;
    }

    let trailing_strip = make_bf(vec![
        tokenizers::decoders::byte_fallback::ByteFallback::new().into(),
        tokenizers::decoders::fuse::Fuse::new().into(),
        tokenizers::decoders::strip::Strip::new(' ', 0, 1).into(),
    ])?;
    assert!(!trailing_strip.byte_fallback);
    assert!(trailing_strip.hold_back_fffd);
    check_stream(&trailing_strip, &[0xC3, 0xA9, 0x20], false)?;
    Ok(())
}
