use anyhow::{Context, Result, ensure};
use std::path::Path;
use std::sync::Arc;
use tokenizers::{Tokenizer, decoders::DecoderWrapper};

/// Oniguruma pattern of the MAGI-2-preview text encoder's CJK split, as the publisher passes it.
const CJK_ISOLATE: &str = r"([ᄀ-ᇿ⺀-꓏ꡀ-힯豈-﫿︰-﹏･-ￜ\U00020000-\U0002FFFF])";

/// One tokenizer shared by all requests.
pub struct Shared {
    tokenizer: Arc<Tokenizer>,
    byte_level: bool,
    pure_byte_level: bool,
    byte_fallback: bool,
    hold_back_fffd: bool,
    has_strip: bool,
}

pub struct Detok {
    tokenizer: Arc<Tokenizer>,
    full: String,
    ids: Vec<u32>,
    context: Vec<u32>,
    prefix: String,
    prefix_index: usize,
    deferred: Vec<u32>,
    pending_bytes: Vec<u8>,
    pending_byte_ids: Vec<u32>,
    byte_level: bool,
    pure_byte_level: bool,
    byte_fallback: bool,
    hold_back_fffd: bool,
    has_strip: bool,
    #[cfg(test)]
    decode_visits: std::cell::Cell<usize>,
}

const BYTE_LEVEL_CHAR_TO_BYTE: [i16; 324] = {
    let mut table = [-1i16; 324];
    let mut next = 256usize;
    let mut b = 0usize;
    while b < 256 {
        let direct = matches!(b, 33..=126 | 161..=172 | 174..=255);
        if direct {
            table[b] = b as i16;
        } else {
            table[next] = b as i16;
            next += 1;
        }
        b += 1;
    }
    table
};

fn has_byte_level(decoder: &DecoderWrapper) -> bool {
    match decoder {
        DecoderWrapper::ByteLevel(_) => true,
        DecoderWrapper::Sequence(sequence) => sequence.get_decoders().iter().any(has_byte_level),
        _ => false,
    }
}

fn has_byte_fallback(decoder: &DecoderWrapper) -> bool {
    match decoder {
        DecoderWrapper::ByteFallback(_) => true,
        DecoderWrapper::Sequence(sequence) => sequence.get_decoders().iter().any(has_byte_fallback),
        _ => false,
    }
}

fn is_pure_byte_level(decoder: &DecoderWrapper) -> bool {
    match decoder {
        DecoderWrapper::ByteLevel(_) => true,
        DecoderWrapper::Sequence(sequence) => {
            let decoders = sequence.get_decoders();
            decoders.len() == 1 && is_pure_byte_level(&decoders[0])
        }
        _ => false,
    }
}

fn has_strip(decoder: &DecoderWrapper) -> bool {
    match decoder {
        DecoderWrapper::Strip(_) => true,
        DecoderWrapper::Sequence(sequence) => sequence.get_decoders().iter().any(has_strip),
        _ => false,
    }
}

fn replace_preserves_byte_tokens(replace: &tokenizers::normalizers::Replace) -> bool {
    use tokenizers::Decoder;
    let probes = (0u8..=255)
        .map(|b| format!("<0x{b:02X}>"))
        .chain((0u8..=255).map(|b| format!("<0x{b:02x}>")))
        .collect::<Vec<_>>();
    replace
        .decode_chain(probes.clone())
        .is_ok_and(|out| out == probes)
}

fn is_streaming_byte_fallback(decoder: &DecoderWrapper) -> bool {
    match decoder {
        DecoderWrapper::ByteFallback(_) => true,
        DecoderWrapper::Sequence(sequence) => {
            let mut saw_bf = false;
            let mut saw_fuse = false;
            let mut saw_strip = false;
            for step in sequence.get_decoders() {
                match step {
                    DecoderWrapper::Replace(replace)
                        if !saw_bf && replace_preserves_byte_tokens(replace) => {}
                    DecoderWrapper::ByteFallback(_) if !saw_bf => saw_bf = true,
                    DecoderWrapper::Fuse(_) if saw_bf && !saw_fuse && !saw_strip => {
                        saw_fuse = true;
                    }
                    DecoderWrapper::Strip(strip)
                        if saw_bf && saw_fuse && !saw_strip && strip.stop == 0 =>
                    {
                        saw_strip = true;
                    }
                    _ => return false,
                }
            }
            saw_bf
        }
        _ => false,
    }
}

fn parse_byte_fallback_token(token: &str) -> Option<u8> {
    let bytes = token.as_bytes();
    if bytes.len() == 6 && bytes.starts_with(b"<0x") && bytes[5] == b'>' {
        u8::from_str_radix(&token[3..5], 16).ok()
    } else {
        None
    }
}

fn append_byte_level_token(token: &str, pending: &mut Vec<u8>) {
    let start = pending.len();
    for ch in token.chars() {
        let code = ch as usize;
        if code < BYTE_LEVEL_CHAR_TO_BYTE.len() && BYTE_LEVEL_CHAR_TO_BYTE[code] >= 0 {
            pending.push(BYTE_LEVEL_CHAR_TO_BYTE[code] as u8);
        } else {
            pending.truncate(start);
            pending.extend_from_slice(token.as_bytes());
            return;
        }
    }
}

fn drain_utf8_bytes(pending: &mut Vec<u8>, out: &mut String, flush_all: bool) {
    let mut consumed = 0usize;
    while consumed < pending.len() {
        match std::str::from_utf8(&pending[consumed..]) {
            Ok(valid) => {
                out.push_str(valid);
                consumed = pending.len();
                break;
            }
            Err(err) => {
                let valid_len = err.valid_up_to();
                if valid_len > 0 {
                    let valid = std::str::from_utf8(&pending[consumed..consumed + valid_len])
                        .expect("valid UTF-8 prefix");
                    out.push_str(valid);
                    consumed += valid_len;
                }
                if let Some(bad_len) = err.error_len() {
                    out.push('\u{FFFD}');
                    consumed += bad_len;
                } else if flush_all {
                    out.push('\u{FFFD}');
                    consumed = pending.len();
                    break;
                } else {
                    break;
                }
            }
        }
    }
    if consumed > 0 {
        pending.drain(..consumed);
    }
}

fn flush_byte_fallback_run(pending: &mut Vec<u8>, pending_ids: &mut Vec<u32>, out: &mut String) {
    match std::str::from_utf8(pending) {
        Ok(valid) => out.push_str(valid),
        Err(_) => out.extend(std::iter::repeat_n('\u{FFFD}', pending.len())),
    }
    pending.clear();
    pending_ids.clear();
}

impl Shared {
    pub fn load(dir: &Path) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("tokenizer load: {e}"))
            .context("detok init")?;
        Ok(Self::new(tokenizer))
    }

    /// `tokenizer.json` with the MAGI-2-preview text encoder's extra pre-tokenizer ahead of its own: a split
    /// isolating each code point of `CJK_ISOLATE` (the publisher's `Qwen35TextEncoder`, inference/model/qwen35.py).
    pub fn load_cjk_isolated(dir: &Path) -> Result<Self> {
        use tokenizers::pre_tokenizers::{
            PreTokenizerWrapper,
            sequence::Sequence,
            split::{Split, SplitPattern},
        };
        let mut tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("tokenizer load: {e}"))
            .context("detok init")?;
        let original = tokenizer
            .get_pre_tokenizer()
            .cloned()
            .context("tokenizer.json has no pre-tokenizer to follow the CJK split")?;
        let split = Split::new(
            SplitPattern::Regex(CJK_ISOLATE.into()),
            tokenizers::SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(|e| anyhow::anyhow!("CJK split pattern: {e}"))?;
        tokenizer.with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(Sequence::new(vec![
            PreTokenizerWrapper::Split(split),
            original,
        ]))));
        Ok(Self::new(tokenizer))
    }

    pub(super) fn new(tokenizer: Tokenizer) -> Self {
        let byte_level = tokenizer.get_decoder().is_some_and(has_byte_level);
        let hold_back_fffd = byte_level || tokenizer.get_decoder().is_some_and(has_byte_fallback);
        Self {
            byte_level,
            pure_byte_level: tokenizer.get_decoder().is_some_and(is_pure_byte_level),
            byte_fallback: tokenizer
                .get_decoder()
                .is_some_and(is_streaming_byte_fallback),
            hold_back_fffd,
            has_strip: tokenizer.get_decoder().is_some_and(has_strip),
            tokenizer: Arc::new(tokenizer),
        }
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        self.encode_with(text, true)
    }

    /// Encodes rendered chat template output, which already contains
    /// bos_token, without adding special tokens.
    pub fn encode_chat(&self, text: &str) -> Result<Vec<u32>> {
        self.encode_with(text, false)
    }

    /// `(start, end)` character offsets of each token of `text` with special tokens added.
    pub fn encode_char_offsets(&self, text: &str) -> Result<Vec<(usize, usize)>> {
        self.tokenizer
            .encode_char_offsets(text, true)
            .map(|e| e.get_offsets().to_vec())
            .map_err(|e| anyhow::anyhow!("tokenize: {e}"))
    }

    fn encode_with(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        self.tokenizer
            .encode(text, add_special_tokens)
            .map(|e| e.get_ids().to_vec())
            .map_err(|e| anyhow::anyhow!("tokenizer encode: {e}"))
    }

    pub fn token_id(&self, token: &str) -> Result<u32> {
        self.tokenizer
            .token_to_id(token)
            .with_context(|| format!("tokenizer lacks token {token:?}"))
    }

    pub fn detok(&self) -> Detok {
        Detok {
            tokenizer: self.tokenizer.clone(),
            full: String::new(),
            ids: Vec::new(),
            context: Vec::new(),
            prefix: String::new(),
            prefix_index: 0,
            deferred: Vec::new(),
            pending_bytes: Vec::new(),
            pending_byte_ids: Vec::new(),
            byte_level: self.byte_level,
            pure_byte_level: self.pure_byte_level,
            byte_fallback: self.byte_fallback,
            hold_back_fffd: self.hold_back_fffd,
            has_strip: self.has_strip,
            #[cfg(test)]
            decode_visits: std::cell::Cell::new(0),
        }
    }

    pub fn decode_ids(&self, ids: &[u32]) -> Result<String> {
        for &id in ids {
            self.tokenizer
                .id_to_token(id)
                .with_context(|| format!("token id {id} outside vocabulary"))?;
        }
        self.tokenizer
            .decode(ids, true)
            .map_err(|e| anyhow::anyhow!("tokenizer decode: {e}"))
    }
}

impl Detok {
    /// Returns stable text from the new IDs; incomplete UTF-8 stays in context.
    pub fn push(&mut self, ids: &[u32]) -> Result<String> {
        if ids.is_empty() {
            return Ok(String::new());
        }
        if self.pure_byte_level && ids.len() == 1 {
            let id = ids[0];
            let token = self
                .tokenizer
                .id_to_token(id)
                .with_context(|| format!("token id {id} outside vocabulary"))?;
            self.ids.push(id);
            let mut suffix = String::new();
            if !self
                .tokenizer
                .get_added_vocabulary()
                .is_special_token(&token)
                && !token.is_empty()
            {
                append_byte_level_token(&token, &mut self.pending_bytes);
                drain_utf8_bytes(&mut self.pending_bytes, &mut suffix, false);
            }
            self.full.push_str(&suffix);
            return Ok(suffix);
        }
        let tokens = ids
            .iter()
            .map(|&id| {
                self.tokenizer
                    .id_to_token(id)
                    .with_context(|| format!("token id {id} outside vocabulary"))
            })
            .collect::<Result<Vec<_>>>()?;
        self.ids.extend_from_slice(ids);
        let mut suffix = String::new();
        if self.pure_byte_level {
            for token in tokens {
                if self
                    .tokenizer
                    .get_added_vocabulary()
                    .is_special_token(&token)
                    || token.is_empty()
                {
                    continue;
                }
                append_byte_level_token(&token, &mut self.pending_bytes);
            }
            drain_utf8_bytes(&mut self.pending_bytes, &mut suffix, false);
            self.full.push_str(&suffix);
            return Ok(suffix);
        }
        for (&id, token) in ids.iter().zip(tokens) {
            if self
                .tokenizer
                .get_added_vocabulary()
                .is_special_token(&token)
                || (self.byte_level && token.is_empty())
            {
                continue;
            }
            if self.byte_fallback
                && let Some(byte) = parse_byte_fallback_token(&token)
            {
                if !self.deferred.is_empty() {
                    self.step_stream(&mut suffix)?;
                }
                self.flush_held_context(&mut suffix)?;
                self.pending_bytes.push(byte);
                if self.has_strip && self.full.is_empty() && suffix.is_empty() {
                    self.pending_byte_ids.push(id);
                } else {
                    self.pending_byte_ids.clear();
                }
                continue;
            }
            if !self.pending_bytes.is_empty() {
                if self.has_strip
                    && self.full.is_empty()
                    && suffix.is_empty()
                    && !self.pending_byte_ids.is_empty()
                {
                    self.deferred.append(&mut self.pending_byte_ids);
                    self.pending_bytes.clear();
                } else {
                    flush_byte_fallback_run(
                        &mut self.pending_bytes,
                        &mut self.pending_byte_ids,
                        &mut suffix,
                    );
                }
            }
            self.deferred.push(id);
        }
        if !self.deferred.is_empty() {
            self.step_stream(&mut suffix)?;
        }
        self.full.push_str(&suffix);
        Ok(suffix)
    }

    /// Flush everything held back; call once when generation is complete.
    pub fn finish(&mut self) -> Result<String> {
        let mut suffix = String::new();
        if !self.pending_bytes.is_empty() {
            if self.pure_byte_level {
                drain_utf8_bytes(&mut self.pending_bytes, &mut suffix, true);
            } else if self.has_strip && self.full.is_empty() && !self.pending_byte_ids.is_empty() {
                self.deferred.append(&mut self.pending_byte_ids);
                self.pending_bytes.clear();
            } else {
                flush_byte_fallback_run(
                    &mut self.pending_bytes,
                    &mut self.pending_byte_ids,
                    &mut suffix,
                );
            }
        }
        if !self.deferred.is_empty() {
            self.context.extend_from_slice(&self.deferred);
            self.deferred.clear();
        }
        if self.context.len() > self.prefix_index {
            let decoded = self.decode(&self.context)?;
            ensure!(
                decoded.starts_with(&self.prefix),
                "tokenizer changed the committed streaming prefix"
            );
            suffix.push_str(&decoded[self.prefix.len()..]);
        }
        self.full.push_str(&suffix);
        self.context.clear();
        self.deferred.clear();
        self.prefix.clear();
        self.prefix_index = 0;
        Ok(suffix)
    }

    fn decode(&self, ids: &[u32]) -> Result<String> {
        #[cfg(test)]
        self.decode_visits.set(self.decode_visits.get() + ids.len());
        self.tokenizer
            .decode(ids, true)
            .map_err(|e| anyhow::anyhow!("tokenizer decode: {e}"))
    }

    fn commit_context(&mut self, decoded: String, out: &mut String) -> Result<()> {
        ensure!(
            decoded.starts_with(&self.prefix),
            "tokenizer changed the rolling streaming prefix"
        );
        out.push_str(&decoded[self.prefix.len()..]);
        if self.has_strip {
            let mut drop_n = self.prefix_index;
            let mut next_prefix = None;
            while drop_n > 0 {
                let candidate = self.decode(&self.context[drop_n..])?;
                if !candidate.is_empty() {
                    next_prefix = Some(candidate);
                    break;
                }
                drop_n -= 1;
            }
            if let Some(candidate) = next_prefix {
                self.context.drain(..drop_n);
                self.prefix = candidate;
            } else {
                self.prefix = decoded;
            }
        } else if self.prefix_index > 0 {
            self.context.drain(..self.prefix_index);
            self.prefix = self.decode(&self.context)?;
        } else {
            self.prefix = decoded;
        }
        self.prefix_index = self.context.len();
        Ok(())
    }

    fn flush_held_context(&mut self, out: &mut String) -> Result<()> {
        if self.context.len() <= self.prefix_index {
            return Ok(());
        }
        let decoded = self.decode(&self.context)?;
        self.commit_context(decoded, out)
    }

    fn step_stream(&mut self, out: &mut String) -> Result<()> {
        if self.prefix.is_empty() && !self.context.is_empty() {
            let new_prefix = self.decode(&self.context)?;
            if !self.hold_back_fffd || !new_prefix.ends_with('\u{FFFD}') {
                self.prefix = new_prefix;
                self.prefix_index = self.context.len();
            }
        }
        self.context.extend_from_slice(&self.deferred);
        self.deferred.clear();
        let decoded = self.decode(&self.context)?;
        let hold_back = self.hold_back_fffd && decoded.ends_with('\u{FFFD}');
        if decoded.len() > self.prefix.len() && !hold_back {
            return self.commit_context(decoded, out);
        }
        if hold_back {
            self.compact_replacements(out)?;
        }
        Ok(())
    }

    fn compact_replacements(&mut self, out: &mut String) -> Result<()> {
        if !self.hold_back_fffd || self.context.len() - self.prefix_index <= 8 {
            return Ok(());
        }
        let decoded = self.decode(&self.context)?;
        ensure!(
            decoded.starts_with(&self.prefix),
            "tokenizer changed the rolling streaming prefix"
        );
        for first in (1..=self.context.len() - 3).rev() {
            let tail = self.decode(&self.context[first..])?;
            let stable = decoded.len().saturating_sub(tail.len());
            if decoded.ends_with(&tail) && stable >= self.prefix.len() {
                out.push_str(&decoded[self.prefix.len()..stable]);
                self.context.drain(..first);
                self.prefix.clear();
                self.prefix_index = 0;
                return Ok(());
            }
        }
        anyhow::bail!("byte-level tokenizer has no stable UTF-8 streaming boundary")
    }

    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    pub fn text(&self) -> &str {
        &self.full
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
            let model = tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocab, Vec::new())
                .unk_token("[UNK]".into())
                .build()
                .map_err(|error| anyhow::anyhow!("fixture model: {error}"))?;
            let mut tokenizer = Tokenizer::new(model);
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
    fn replacement_tail_followed_by_text_matches_batch() -> Result<()> {
        let shared = streaming_fixture(false)?;
        let invalid = shared.token_id("ÿ")?;
        let ordinary = shared.token_id("a")?;
        for count in [8, 9, 16, 31, 4096, 8192] {
            let mut ids = vec![invalid; count];
            ids.push(ordinary);
            for grouped in [false, true] {
                let visits = check_stream(&shared, &ids, grouped)?;
                eprintln!(
                    "PASS detok_replacement_then_text grouped={grouped} tokens={} visits={visits}",
                    ids.len()
                );
            }
        }
        let pattern = [invalid; 8]
            .into_iter()
            .chain([ordinary])
            .cycle()
            .take(8192)
            .collect::<Vec<_>>();
        for grouped in [false, true] {
            let visits = check_stream(&shared, &pattern, grouped)?;
            eprintln!(
                "PASS detok_replacement_text_cycles grouped={grouped} tokens={} visits={visits}",
                pattern.len()
            );
        }
        Ok(())
    }

    #[test]
    fn streaming_detok_matches_batch_with_linear_work() -> Result<()> {
        for byte_fallback in [false, true] {
            let shared = streaming_fixture(byte_fallback)?;
            let special = shared.token_id("<end>")?;
            let pattern = if byte_fallback {
                vec![256, 0xC3, 0xA9, 257, 0xF0, 0x9F, 0x8C, 0x8D, 258, special]
            } else {
                shared.encode("ab é 中🌍 ")?
            };
            for count in [4096, 8192] {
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
                eprintln!(
                    "PASS detok_specials fallback={byte_fallback} tokens={count} visits={visits}"
                );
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
        // Consecutive valid UTF-8 byte run "你好🌍" = [E4 BD A0, E5 A5 BD, F0 9F 8C 8D].
        let bytes = [
            0xE4u32, 0xBD, 0xA0, 0xE5, 0xA5, 0xBD, 0xF0, 0x9F, 0x8C, 0x8D,
        ];
        check_stream(&shared, &bytes, false)?;
        check_stream(&shared, &bytes, true)?;

        // Valid runs separated by ordinary tokens flush at each non-byte token boundary.
        let mut sep = shared.detok();
        assert_eq!(sep.push(&[0xE4, 0xBD, 0xA0])?, "");
        assert_eq!(sep.push(&[256])?, "你a");
        assert_eq!(sep.push(&[0xE5, 0xA5, 0xBD])?, "");
        assert_eq!(sep.push(&[257])?, "好b");
        assert_eq!(sep.push(&[0xF0, 0x9F, 0x8C, 0x8D])?, "");
        assert_eq!(sep.finish()?, "🌍");
        assert_eq!(sep.text(), "你a好b🌍");

        // Invalid/truncated byte inside a consecutive run replaces every byte in that run with U+FFFD.
        for ids in [
            vec![0xE4u32, 0xBD, 0xA0, 0xE5],
            vec![0xE4, 0xBD, 0xA0, 0xE5, 256],
            vec![0xE4, 0xBD, 0xA0, 0xFF, 256],
            vec![256, 0xE4, 0xBD, 0xA0, 0xE5, 257],
        ] {
            for grouped in [false, true] {
                check_stream(&shared, &ids, grouped)?;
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
        // Sequence([ByteLevel, Strip]) must detect recursive byte_level and stay O(N).
        let mut alphabet = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
            .into_iter()
            .collect::<Vec<_>>();
        alphabet.sort_unstable();
        let vocab: tokenizers::models::bpe::Vocab = alphabet
            .into_iter()
            .enumerate()
            .map(|(id, ch)| (ch.to_string(), id as u32))
            .chain([("[UNK]".into(), 256)])
            .collect();
        let model = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, Vec::new())
            .unk_token("[UNK]".into())
            .build()
            .map_err(|e| anyhow::anyhow!("bpe: {e}"))?;
        let mut tok = Tokenizer::new(model);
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

        // Literal U+FFFD in non-ByteLevel WordLevel must stream immediately in O(N), not O(N^2).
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

        // decode_ids matches batch decode and rejects out-of-vocab IDs.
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

        // Leading Strip(' ', 2, 0) must strip multiple leading <0x20> tokens and preserve interior spaces.
        let strip2 = make_bf(vec![
            tokenizers::decoders::byte_fallback::ByteFallback::new().into(),
            tokenizers::decoders::fuse::Fuse::new().into(),
            tokenizers::decoders::strip::Strip::new(' ', 2, 0).into(),
        ])?;
        assert!(strip2.byte_fallback);
        assert!(strip2.hold_back_fffd);
        assert!(strip2.has_strip);
        for ids in [
            vec![0x20, 0x20, 0x61, 0x20],
            vec![256, 0x20, 0x20, 0x61],
            vec![0x20, 0x20, 257, 0x20],
            vec![257, 259, 260],
            vec![0x20, 0x20, 0x20, 261],
            vec![257, 259, 259, 259, 260],
            vec![0x20, 0x20, 0xE4, 0xBD, 0xA0, 0xE5],
            vec![0x20, 0x20, 0xE4, 0xBD, 0xA0, 0xE5, 257],
            vec![257, 262, 0x61],
            vec![257, 262, 0x61, 260],
            vec![259, 262, 0x20, 0x61],
            vec![259, 0x20, 0x20, 260],
        ] {
            for grouped in [false, true] {
                check_stream(&strip2, &ids, grouped)?;
            }
        }

        // Literal U+FFFD ordinary token followed by ByteFallback run must preserve token order.
        let plain_bf = make_bf(vec![
            tokenizers::decoders::byte_fallback::ByteFallback::new().into(),
            tokenizers::decoders::fuse::Fuse::new().into(),
        ])?;
        assert!(plain_bf.byte_fallback);
        assert!(!plain_bf.has_strip);
        for ids in [
            vec![257, 262, 0x61],
            vec![257, 262, 0x61, 260],
            vec![262, 0x61],
            vec![257, 262, 0xE4, 0xBD, 0xA0, 0xE5, 260],
        ] {
            for grouped in [false, true] {
                check_stream(&plain_bf, &ids, grouped)?;
            }
        }

        // Non-byte-fallback Strip(' ', 2, 0) must retain non-empty decoded suffix on drain.
        let plain_strip2 = make_bf(vec![
            tokenizers::decoders::fuse::Fuse::new().into(),
            tokenizers::decoders::strip::Strip::new(' ', 2, 0).into(),
        ])?;
        assert!(!plain_strip2.byte_fallback);
        assert!(plain_strip2.has_strip);
        for ids in [vec![257, 259, 260], vec![257, 259, 259, 259, 260]] {
            for grouped in [false, true] {
                check_stream(&plain_strip2, &ids, grouped)?;
            }
        }

        // Trailing truncated byte on finish() must still pass through Strip when prefix is empty.
        let strip_fffd = make_bf(vec![
            tokenizers::decoders::byte_fallback::ByteFallback::new().into(),
            tokenizers::decoders::fuse::Fuse::new().into(),
            tokenizers::decoders::strip::Strip::new('\u{FFFD}', 1, 0).into(),
        ])?;
        check_stream(&strip_fffd, &[0xE5], false)?;

        // Downstream Replace after ByteFallback disables the fast path but still holds back FFFD for multi-byte UTF-8.
        let downstream_replace = make_bf(vec![
            tokenizers::decoders::byte_fallback::ByteFallback::new().into(),
            tokenizers::decoders::fuse::Fuse::new().into(),
            tokenizers::normalizers::replace::Replace::new("a", "b")
                .map_err(|e| anyhow::anyhow!("replace: {e}"))?
                .into(),
        ])?;
        assert!(!downstream_replace.byte_fallback);
        assert!(downstream_replace.hold_back_fffd);
        for ids in [
            vec![0x61, 257],
            vec![0xC3, 0xA9],
            vec![0xE4, 0xBD, 0xA0],
            vec![0x61, 0xC3, 0xA9, 257, 0xE4, 0xBD, 0xA0],
        ] {
            for grouped in [false, true] {
                check_stream(&downstream_replace, &ids, grouped)?;
            }
        }

        // Strip with stop > 0 disables the fast path but still holds back FFFD for multi-byte UTF-8.
        let trailing_strip = make_bf(vec![
            tokenizers::decoders::byte_fallback::ByteFallback::new().into(),
            tokenizers::decoders::fuse::Fuse::new().into(),
            tokenizers::decoders::strip::Strip::new(' ', 0, 1).into(),
        ])?;
        assert!(!trailing_strip.byte_fallback);
        assert!(trailing_strip.hold_back_fffd);
        for ids in [vec![0x61, 0x20], vec![0xC3, 0xA9, 0x20]] {
            check_stream(&trailing_strip, &ids, false)?;
        }
        Ok(())
    }
}
