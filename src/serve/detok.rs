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
#[path = "detok_tests.rs"]
mod tests;
