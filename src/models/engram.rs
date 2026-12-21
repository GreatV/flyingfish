//! Engram n-gram hashing and native table-row service.

mod cache;
mod layout;
mod service;

#[cfg(test)]
use crate::experts::disk::{AlignedBytes, SpanReader};
#[cfg(test)]
use crate::format::checkpoint::TensorEntry;
use anyhow::{Context, Result, ensure};
pub use cache::NativeLfu;
#[cfg(test)]
use cache::{CacheKey, LFU_NONE};
pub use layout::NativeTableLayout;
#[cfg(test)]
use layout::{DIRECT_SPAN_MAX, NativeTensorLayout};
#[cfg(test)]
use safetensors::Dtype;
use serde::{Deserialize, Serialize};
#[cfg(any(feature = "cuda", test))]
pub(crate) use service::HistoryCheckpoint;
pub use service::{EngramNativeRows, EngramService, EngramTicket, PrepareReport};
use sha2::Digest;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;

pub const ENGRAM_HEAD_DIM: usize = 256;
pub const ENGRAM_SCALES: usize = 8;
pub const ENGRAM_NATIVE_ROW_BYTES: usize = ENGRAM_HEAD_DIM + ENGRAM_SCALES;

const HASH_SCHEMA: u32 = 1;
const DEAD_TOKEN: i64 = -1;
const MAX_NGRAM: usize = 16;

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct EngramHashSetup {
    pub schema: u32,
    pub layer_ids: Vec<u32>,
    pub config_sha256: String,
    pub tokenizer_sha256: String,
    pub tokenizer_vocab: u32,
    pub compressed_vocab: u32,
    pub pad_id: u32,
    pub token_map: Vec<u32>,
    pub multipliers: Vec<Vec<i64>>,
    pub primes: Vec<Vec<Vec<u64>>>,
    pub samples: Vec<EngramHashSample>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct EngramHashSample {
    pub input_ids: Vec<u32>,
    pub start_position: u32,
    pub text_mask: Option<Vec<bool>>,
    pub hashes: Vec<Vec<u64>>,
}

impl EngramHashSetup {
    pub fn derive(model: &Path) -> Result<Self> {
        let config: serde_json::Value = serde_json::from_slice(
            &std::fs::read(model.join("inference/config.json"))
                .context("read Engram inference/config.json")?,
        )
        .context("decode Engram inference/config.json")?;
        let root: serde_json::Value = serde_json::from_slice(
            &std::fs::read(model.join("config.json")).context("read Engram config.json")?,
        )?;
        let text = root
            .get("text_config")
            .context("Engram config.json text_config missing")?;
        for (inference, published) in [
            ("vocab_size", "vocab_size"),
            ("engram_layer_ids", "engram_layer_ids"),
            ("engram_num_embeddings", "engram_num_embeddings"),
            ("engram_vocab_size", "engram_vocab_size"),
            (
                "engram_compressed_vocab_size",
                "engram_compressed_vocab_size",
            ),
            ("engram_max_ngram_size", "engram_max_ngram_size"),
            ("engram_n_heads", "engram_n_heads"),
            ("engram_head_dim", "engram_head_dim"),
            ("engram_pad_id", "engram_pad_token_id"),
        ] {
            ensure!(
                config
                    .get(inference)
                    .is_some_and(|v| !v.is_null() && text.get(published) == Some(v)),
                "Engram inference/config.json {inference} differs from config.json text_config.{published}"
            );
        }
        let number = |name: &str| -> Result<u32> {
            u32::try_from(
                config[name]
                    .as_u64()
                    .with_context(|| format!("Engram {name} missing or not unsigned"))?,
            )
            .with_context(|| format!("Engram {name} exceeds u32"))
        };
        let layer_ids: Vec<u32> = serde_json::from_value(config["engram_layer_ids"].clone())?;
        let expected_rows: Vec<u32> =
            serde_json::from_value(config["engram_num_embeddings"].clone())?;
        let ngram = number("engram_max_ngram_size")? as usize;
        let heads = number("engram_n_heads")? as usize;
        let base = u64::from(number("engram_vocab_size")?);
        ensure!(
            (2..=MAX_NGRAM).contains(&ngram) && heads > 0 && base > 1,
            "invalid Engram hash dimensions"
        );
        ensure!(
            number("engram_head_dim")? as usize == ENGRAM_HEAD_DIM,
            "Engram head dimension differs"
        );
        let (token_map, compressed_vocab) = compressed_token_map(model)?;
        ensure!(
            token_map.len() == number("vocab_size")? as usize,
            "Engram tokenizer vocabulary differs"
        );
        ensure!(
            compressed_vocab == number("engram_compressed_vocab_size")?,
            "Engram compressed vocabulary differs"
        );
        let pad_id = *token_map
            .get(number("engram_pad_id")? as usize)
            .context("Engram padding token outside vocabulary")?;
        let mut seen = BTreeSet::new();
        let mut primes = Vec::with_capacity(layer_ids.len());
        let mut multipliers = Vec::with_capacity(layer_ids.len());
        let bound = ((i64::MAX as u64 / u64::from(compressed_vocab)) / 2).max(1);
        for &layer in &layer_ids {
            let mut sizes = Vec::with_capacity(ngram - 1);
            for _ in 1..ngram {
                let mut prime = base - 1;
                let mut row = Vec::with_capacity(heads);
                for _ in 0..heads {
                    loop {
                        prime = prime
                            .checked_add(1)
                            .context("Engram prime search overflow")?;
                        if !seen.contains(&prime) && is_prime(prime) {
                            break;
                        }
                    }
                    seen.insert(prime);
                    row.push(prime);
                }
                sizes.push(row);
            }
            primes.push(sizes);
            let mut stream = EngramMultiplierStream::new(10007 * u64::from(layer));
            multipliers.push(
                (0..ngram)
                    .map(|_| (2 * stream.bounded(bound) + 1) as i64)
                    .collect(),
            );
        }
        let (config_sha256, tokenizer_sha256) = Self::model_fingerprints(model)?;
        let setup = Self {
            schema: HASH_SCHEMA,
            layer_ids,
            config_sha256,
            tokenizer_sha256,
            tokenizer_vocab: u32::try_from(token_map.len())?,
            compressed_vocab,
            pad_id,
            token_map,
            multipliers,
            primes,
            samples: Vec::new(),
        };
        setup.validate(&setup.config_sha256, &setup.tokenizer_sha256)?;
        ensure!(
            setup.layer_rows()? == expected_rows,
            "Engram derived table row counts differ"
        );
        Ok(setup)
    }

    #[cfg(test)]
    fn read(path: &Path, config_sha256: &str, tokenizer_sha256: &str) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("read engram hash setup {}", path.display()))?;
        let setup: Self = serde_json::from_slice(&bytes)
            .with_context(|| format!("decode engram hash setup {}", path.display()))?;
        setup.validate(config_sha256, tokenizer_sha256)?;
        Ok(setup)
    }

    /// SHA-256 fingerprints of the loaded checkpoint's config and tokenizer files.
    pub fn model_fingerprints(model: &Path) -> Result<(String, String)> {
        let digest = |name: &str| -> Result<String> {
            let bytes = std::fs::read(model.join(name))
                .with_context(|| format!("read model {name} for Engram fingerprints"))?;
            let mut hash = sha2::Sha256::new();
            hash.update(bytes);
            Ok(format!("{:x}", hash.finalize()))
        };
        Ok((digest("config.json")?, digest("tokenizer.json")?))
    }

    /// Validates the record schema and its fingerprints against the loaded model files.
    pub fn validate_model(&self, model: &Path) -> Result<()> {
        let (config_sha256, tokenizer_sha256) = Self::model_fingerprints(model)?;
        self.validate(&config_sha256, &tokenizer_sha256)
    }

    pub fn validate(&self, config_sha256: &str, tokenizer_sha256: &str) -> Result<()> {
        ensure!(
            self.schema == HASH_SCHEMA,
            "engram hash schema {} differs from {HASH_SCHEMA}",
            self.schema
        );
        ensure!(
            config_sha256.len() == 64
                && tokenizer_sha256.len() == 64
                && self.config_sha256 == config_sha256
                && self.tokenizer_sha256 == tokenizer_sha256,
            "engram hash setup config/tokenizer fingerprint differs"
        );
        let layers = self.primes.len();
        ensure!(
            layers > 0
                && self.multipliers.len() == layers
                && self.layer_ids.len() == layers
                && self.layer_ids.iter().collect::<BTreeSet<_>>().len() == layers,
            "engram hash setup layer geometry differs"
        );
        let ngram = self.multipliers[0].len();
        let heads = self.primes[0]
            .first()
            .context("empty engram prime row")?
            .len();
        ensure!(
            (2..=MAX_NGRAM).contains(&ngram) && heads > 0,
            "engram hash ngram={ngram} heads={heads} is outside the model form"
        );
        ensure!(
            self.tokenizer_vocab > self.compressed_vocab
                && self.compressed_vocab > 1
                && self.pad_id < self.compressed_vocab,
            "engram tokenizer/compressed vocab or pad id is invalid"
        );
        ensure!(
            self.token_map.len() == self.tokenizer_vocab as usize,
            "engram token map holds {} of {} tokenizer ids",
            self.token_map.len(),
            self.tokenizer_vocab
        );
        for id in &self.token_map {
            ensure!(
                *id < self.compressed_vocab,
                "engram token map id {id} is out of bounds"
            );
        }
        let mut unique_primes = BTreeSet::new();
        for layer in &self.primes {
            ensure!(
                layer.len() + 1 == ngram,
                "engram prime n-gram count differs"
            );
            for size in layer {
                ensure!(size.len() == heads, "engram prime head count differs");
                for prime in size {
                    ensure!(
                        is_prime(*prime),
                        "engram bucket modulus {prime} is not prime"
                    );
                    ensure!(
                        unique_primes.insert(*prime),
                        "engram prime {prime} is reused"
                    );
                }
            }
        }
        self.layer_rows()?;
        let product_bound = i64::MAX / i64::from(self.compressed_vocab);
        for layer in &self.multipliers {
            ensure!(
                layer.len() == ngram,
                "engram multiplier n-gram count differs"
            );
            for multiplier in layer {
                ensure!(
                    *multiplier > 0 && *multiplier <= product_bound,
                    "engram multiplier {multiplier} is outside 1..={product_bound}"
                );
            }
        }
        let width = (ngram - 1)
            .checked_mul(heads)
            .context("engram hash width overflows")?;
        for sample in &self.samples {
            let expected_len = sample
                .input_ids
                .len()
                .checked_mul(width)
                .context("engram hash sample length overflows")?;
            ensure!(
                sample.hashes.len() == layers
                    && sample.hashes.iter().all(|rows| rows.len() == expected_len)
                    && sample
                        .text_mask
                        .as_ref()
                        .is_none_or(|mask| mask.len() == sample.input_ids.len()),
                "engram hash sample extent differs"
            );
        }
        Ok(())
    }

    pub fn layer_rows(&self) -> Result<Vec<u32>> {
        self.primes
            .iter()
            .map(|sizes| {
                sizes
                    .iter()
                    .flatten()
                    .try_fold(0u64, |sum, prime| {
                        sum.checked_add(*prime)
                            .context("engram table rows overflow")
                    })
                    .and_then(|rows| u32::try_from(rows).context("engram table rows exceed u32"))
            })
            .collect()
    }

    pub fn ngram(&self) -> usize {
        self.multipliers.first().map_or(0, Vec::len)
    }

    pub fn heads(&self) -> usize {
        self.primes
            .first()
            .and_then(|row| row.first())
            .map_or(0, Vec::len)
    }

    pub fn hash_width(&self) -> usize {
        self.ngram().saturating_sub(1) * self.heads()
    }

    fn offsets(&self) -> Result<Vec<Vec<u64>>> {
        // One disjoint range per (n-gram size, head), in the definition's flattened order.
        self.primes
            .iter()
            .map(|sizes| {
                let cap: usize = sizes.iter().map(Vec::len).sum();
                let mut offsets = Vec::with_capacity(cap);
                let mut sum = 0u64;
                for primes in sizes {
                    for &prime in primes {
                        offsets.push(sum);
                        sum = sum
                            .checked_add(prime)
                            .context("engram hash offset overflows")?;
                    }
                }
                Ok(offsets)
            })
            .collect()
    }

    pub fn validate_samples(&self, model: &Path) -> Result<()> {
        self.validate_model(model)?;
        if self.samples.is_empty() {
            return Ok(());
        }
        let mut capacity = 0usize;
        for sample in &self.samples {
            let start = usize::try_from(sample.start_position)
                .context("engram sample position exceeds usize")?;
            let end = start
                .checked_add(sample.input_ids.len())
                .context("engram sample extent overflows")?;
            capacity = capacity.max(end);
        }
        let mut hasher = NgramHistory::new(self.clone(), capacity)?;
        for (index, sample) in self.samples.iter().enumerate() {
            if sample.start_position == 0 {
                hasher.reset();
            }
            let observed = hasher.prepare(
                &sample.input_ids,
                sample.start_position,
                sample.text_mask.as_deref(),
            )?;
            ensure!(
                observed == sample.hashes,
                "engram hash sample {index} differs"
            );
        }
        Ok(())
    }
}

fn normalize_ascii(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_space = false;
    for b in text.bytes() {
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            if !in_space {
                out.push(' ');
                in_space = true;
            }
        } else {
            out.push(b.to_ascii_lowercase() as char);
            in_space = false;
        }
    }
    if out == " " {
        return out;
    }
    let trimmed = out.trim_matches(' ');
    if trimmed.len() == out.len() {
        out
    } else {
        trimmed.to_owned()
    }
}

fn compressed_token_map(model: &Path) -> Result<(Vec<u32>, u32)> {
    use tokenizers::{NormalizedString, Normalizer, Tokenizer};
    let tokenizer = Tokenizer::from_file(model.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("Engram tokenizer load: {e}"))?;
    let normalizer: tokenizers::normalizers::NormalizerWrapper =
        serde_json::from_value(serde_json::json!({
            "type": "Sequence", "normalizers": [
                {"type":"NFKC"}, {"type":"NFD"}, {"type":"StripAccents"}, {"type":"Lowercase"},
                {"type":"Replace", "pattern":{"Regex":"[ \\t\\r\\n]+"}, "content":" "},
                {"type":"Replace", "pattern":{"Regex":"^ $"}, "content":"\u{e000}"},
                {"type":"Strip", "strip_left":true, "strip_right":true},
                {"type":"Replace", "pattern":{"String":"\u{e000}"}, "content":" "}
            ]
        }))?;
    let vocab_size = tokenizer.get_vocab_size(true);
    let mut keys = HashMap::with_capacity(vocab_size);
    let mut map = Vec::with_capacity(vocab_size);
    for id in 0..u32::try_from(vocab_size)? {
        let text = tokenizer
            .decode(&[id], false)
            .map_err(|e| anyhow::anyhow!("Engram token {id} decode: {e}"))?;
        let key = if text.contains('\u{fffd}') {
            tokenizer
                .id_to_token(id)
                .with_context(|| format!("Engram token {id} has no raw form"))?
        } else if text.is_ascii() && !text.bytes().any(|b| b == 0x0b || b == 0x0c) {
            let normalized = normalize_ascii(&text);
            if normalized.is_empty() {
                text
            } else {
                normalized
            }
        } else {
            let mut normalized = NormalizedString::from(text.as_str());
            normalizer
                .normalize(&mut normalized)
                .map_err(|e| anyhow::anyhow!("Engram token {id} normalization: {e}"))?;
            if normalized.get().is_empty() {
                text
            } else {
                normalized.get().to_owned()
            }
        };
        let next = u32::try_from(keys.len())?;
        map.push(*keys.entry(key).or_insert(next));
    }
    Ok((map, u32::try_from(keys.len())?))
}

fn engram_seed_words(seed: u64) -> ([u32; 4], [u64; 4]) {
    let mut factor = 0x43b0_d7e5u32;
    let mut mix = |value: u32| {
        let input = value ^ factor;
        factor = factor.wrapping_mul(0x931e_8875);
        let product = input.wrapping_mul(factor);
        product ^ (product >> 16)
    };
    let mut pool = [mix(seed as u32), mix((seed >> 32) as u32), mix(0), mix(0)];
    for source in 0..4 {
        for destination in 0..4 {
            if source != destination {
                let product = pool[destination]
                    .wrapping_mul(0xca01_f9dd)
                    .wrapping_sub(mix(pool[source]).wrapping_mul(0x4973_f715));
                pool[destination] = product ^ (product >> 16);
            }
        }
    }
    let mut output_factor = 0x8b51_f9ddu32;
    let mut words = [0u64; 4];
    for index in 0..8 {
        let input = pool[index % 4] ^ output_factor;
        output_factor = output_factor.wrapping_mul(0x58f3_8ded);
        let product = input.wrapping_mul(output_factor);
        words[index / 2] |= u64::from(product ^ (product >> 16)) << (32 * (index % 2));
    }
    (pool, words)
}

struct EngramMultiplierStream {
    state: u128,
    increment: u128,
}

impl EngramMultiplierStream {
    fn new(seed: u64) -> Self {
        let (_, words) = engram_seed_words(seed);
        let initial = (u128::from(words[0]) << 64) | u128::from(words[1]);
        let stream = (u128::from(words[2]) << 64) | u128::from(words[3]);
        let increment = (stream << 1) | 1;
        let mut result = Self {
            state: increment.wrapping_add(initial),
            increment,
        };
        result.advance();
        result
    }

    fn advance(&mut self) {
        self.state = self
            .state
            .wrapping_mul(0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645)
            .wrapping_add(self.increment);
    }

    fn next_word(&mut self) -> u64 {
        self.advance();
        ((self.state >> 64) as u64 ^ self.state as u64).rotate_right((self.state >> 122) as u32)
    }

    fn bounded(&mut self, bound: u64) -> u64 {
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let product = u128::from(self.next_word()) * u128::from(bound);
            if product as u64 >= threshold {
                return (product >> 64) as u64;
            }
        }
    }
}

fn mul_mod(a: u64, b: u64, m: u64) -> u64 {
    ((u128::from(a) * u128::from(b)) % u128::from(m)) as u64
}

fn pow_mod(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut acc = 1u64;
    base %= m;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = mul_mod(acc, base, m);
        }
        base = mul_mod(base, base, m);
        exp >>= 1;
    }
    acc
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    const SMALL: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for p in SMALL {
        if value == p {
            return true;
        }
        if value.is_multiple_of(p) {
            return false;
        }
    }
    let d_minus_1 = value - 1;
    let s = d_minus_1.trailing_zeros();
    let d = d_minus_1 >> s;
    const BASES: [u64; 7] = [2, 325, 9375, 28178, 450775, 9780504, 1_795_265_022];
    for a in BASES {
        if a.is_multiple_of(value) {
            continue;
        }
        let mut x = pow_mod(a, d, value);
        if x == 1 || x == d_minus_1 {
            continue;
        }
        let mut composite = true;
        for _ in 1..s {
            x = mul_mod(x, x, value);
            if x == d_minus_1 {
                composite = false;
                break;
            }
        }
        if composite {
            return false;
        }
    }
    true
}

#[derive(Clone, Copy, Debug)]
struct BucketMod {
    prime: u64,
    recip: u64,
    offset: u64,
}

impl BucketMod {
    fn new(prime: u64, offset: u64) -> Result<Self> {
        ensure!(prime >= 2, "engram bucket modulus {prime} must be >= 2");
        offset
            .checked_add(prime)
            .context("engram hash offset overflows")?;
        let recip = ((1u128 << 64) / u128::from(prime)) as u64;
        Ok(Self {
            prime,
            recip,
            offset,
        })
    }

    #[inline]
    fn hash(self, x: u64) -> u64 {
        let q = ((u128::from(x) * u128::from(self.recip)) >> 64) as u64;
        let r = x.wrapping_sub(q.wrapping_mul(self.prime));
        let bucket = if r >= self.prime { r - self.prime } else { r };
        self.offset + bucket
    }
}

pub struct NgramHistory {
    compressed: Vec<i64>,
    initialized: Vec<bool>,
    high_water: usize,
    setup: EngramHashSetup,
    layers: usize,
    ngram: usize,
    heads: usize,
    width: usize,
    flat_multipliers: Vec<i64>,
    buckets: Vec<BucketMod>,
}

impl NgramHistory {
    pub fn new(setup: EngramHashSetup, capacity: usize) -> Result<Self> {
        ensure!(capacity > 0, "engram history capacity is zero");
        let layers = setup.primes.len();
        let ngram = setup.ngram();
        let heads = setup.heads();
        ensure!(
            layers > 0
                && setup.multipliers.len() == layers
                && (2..=MAX_NGRAM).contains(&ngram)
                && heads > 0,
            "engram hash setup geometry is invalid"
        );
        let width = (ngram - 1)
            .checked_mul(heads)
            .context("engram hash width overflows")?;
        for (mults, prime_sizes) in setup.multipliers.iter().zip(&setup.primes) {
            ensure!(
                mults.len() == ngram,
                "engram multiplier n-gram count differs"
            );
            ensure!(
                prime_sizes.len() + 1 == ngram,
                "engram prime n-gram count differs"
            );
            for size in prime_sizes {
                ensure!(size.len() == heads, "engram prime head count differs");
            }
        }
        let mult_cap = layers
            .checked_mul(ngram)
            .context("engram multiplier table overflows")?;
        let bucket_cap = layers
            .checked_mul(width)
            .context("engram bucket table overflows")?;
        let offsets = setup.offsets()?;
        let max_token = setup
            .token_map
            .iter()
            .copied()
            .chain([setup.pad_id])
            .max()
            .unwrap_or(0);
        let mut flat_multipliers = Vec::with_capacity(mult_cap);
        let mut buckets = Vec::with_capacity(bucket_cap);
        for ((mults, prime_sizes), layer_offsets) in
            setup.multipliers.iter().zip(&setup.primes).zip(&offsets)
        {
            for &m in mults {
                ensure!(
                    m > 0 && i64::from(max_token).checked_mul(m).is_some(),
                    "engram multiplier {m} is invalid"
                );
                flat_multipliers.push(m);
            }
            ensure!(layer_offsets.len() == width, "engram offset extent differs");
            let mut col = 0usize;
            for size in prime_sizes {
                for &prime in size {
                    buckets.push(BucketMod::new(prime, layer_offsets[col])?);
                    col += 1;
                }
            }
        }
        Ok(Self {
            compressed: vec![0; capacity],
            initialized: vec![false; capacity],
            high_water: 0,
            setup,
            layers,
            ngram,
            heads,
            width,
            flat_multipliers,
            buckets,
        })
    }

    pub fn new_for_model(setup: EngramHashSetup, capacity: usize, model: &Path) -> Result<Self> {
        setup.validate_model(model)?;
        Self::new(setup, capacity)
    }

    pub fn reset(&mut self) {
        self.compressed[..self.high_water].fill(0);
        self.initialized[..self.high_water].fill(false);
        self.high_water = 0;
    }

    pub fn prepare(
        &mut self,
        input_ids: &[u32],
        start_position: u32,
        text_mask: Option<&[bool]>,
    ) -> Result<Vec<Vec<u64>>> {
        ensure!(!input_ids.is_empty(), "engram request has no tokens");
        ensure!(
            text_mask.is_none_or(|mask| mask.len() == input_ids.len()),
            "engram text mask extent differs"
        );
        let start = usize::try_from(start_position).context("engram position exceeds usize")?;
        let end = start
            .checked_add(input_ids.len())
            .context("engram request extent overflows")?;
        ensure!(
            end <= self.compressed.len(),
            "engram request {}..{end} exceeds capacity {}",
            start,
            self.compressed.len()
        );
        let vocab = self.setup.token_map.len();
        for (offset, id) in input_ids.iter().enumerate() {
            ensure!(
                usize::try_from(*id).is_ok_and(|id| id < vocab),
                "engram token id {id} at position {} is outside the token map",
                start + offset
            );
        }
        let prior_start = start.saturating_sub(self.ngram - 1);
        for source_position in prior_start..start {
            ensure!(
                self.initialized[source_position],
                "engram history position {source_position} is missing"
            );
        }
        let out_len = input_ids
            .len()
            .checked_mul(self.width)
            .context("engram output length overflows")?;

        for (offset, &id) in input_ids.iter().enumerate() {
            let compressed = if text_mask.is_some_and(|mask| !mask[offset]) {
                DEAD_TOKEN
            } else {
                i64::from(self.setup.token_map[id as usize])
            };
            self.compressed[start + offset] = compressed;
            self.initialized[start + offset] = true;
        }
        self.high_water = self.high_water.max(end);

        let mut result = vec![Vec::with_capacity(out_len); self.layers];
        for position in start..end {
            let mut tokens = [0u32; MAX_NGRAM];
            let mut blocked = false;
            for (shift, token) in tokens.iter_mut().enumerate().take(self.ngram) {
                if shift > position || self.compressed[position - shift] == DEAD_TOKEN {
                    blocked = true;
                }
                *token = if blocked {
                    self.setup.pad_id
                } else {
                    self.compressed[position - shift] as u32
                };
            }
            for (layer, layer_out) in result.iter_mut().enumerate() {
                let mults = &self.flat_multipliers[layer * self.ngram..(layer + 1) * self.ngram];
                let layer_buckets = &self.buckets[layer * self.width..(layer + 1) * self.width];
                let mut rolling = i64::from(tokens[0]) * mults[0];
                for ngram_size in 1..self.ngram {
                    rolling ^= i64::from(tokens[ngram_size]) * mults[ngram_size];
                    let unsigned = rolling as u64;
                    let base = (ngram_size - 1) * self.heads;
                    for bucket in &layer_buckets[base..base + self.heads] {
                        layer_out.push(bucket.hash(unsigned));
                    }
                }
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests;
