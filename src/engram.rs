//! Engram n-gram hashing and native table-row service.
use crate::checkpoint::{TensorEntry, TensorManifest};
use crate::experts::disk::{AlignedBytes, SpanReader};
use anyhow::{Context, Result, ensure};
use safetensors::Dtype;
use serde::{Deserialize, Serialize};
use sha2::Digest;
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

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

#[derive(Clone, Debug, Eq, PartialEq)]
struct NativeTensorLayout {
    shard: PathBuf,
    offset: u64,
    bytes: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeTableLayout {
    pub layer_id: u32,
    pub layer_index: usize,
    pub rows: u64,
    pub head_dim: usize,
    pub scales: usize,
    weight: NativeTensorLayout,
    scale: NativeTensorLayout,
}

impl NativeTableLayout {
    pub fn from_manifest(
        manifest: &TensorManifest,
        layer_ids: &[u32],
        layer_index: usize,
        head_dim: usize,
        scales: usize,
    ) -> Result<Self> {
        ensure!(
            head_dim == ENGRAM_HEAD_DIM && scales == ENGRAM_SCALES,
            "engram native table requires head_dim={ENGRAM_HEAD_DIM} scales={ENGRAM_SCALES}, got {head_dim}/{scales}"
        );
        let layer_id = *layer_ids
            .get(layer_index)
            .context("engram layer id is missing")?;
        let prefix = format!("layers.{layer_id}.engram.embed");
        let weight = manifest
            .entries
            .get(&format!("{prefix}.weight"))
            .with_context(|| format!("manifest tensor {prefix}.weight is missing"))?;
        let scale = manifest
            .entries
            .get(&format!("{prefix}.scale"))
            .with_context(|| format!("manifest tensor {prefix}.scale is missing"))?;
        let rows = Self::rows(weight, scale, head_dim, scales)?;
        Self::validate_tensor(weight, Dtype::F8_E4M3, &[rows as usize, head_dim])?;
        Self::validate_tensor(scale, Dtype::F8_E8M0, &[rows as usize, scales])?;
        Ok(Self {
            layer_id,
            layer_index,
            rows,
            head_dim,
            scales,
            weight: NativeTensorLayout {
                shard: PathBuf::from(&weight.shard),
                offset: weight
                    .data_start
                    .checked_add(weight.data_offsets[0])
                    .context("engram weight disk offset overflows")?,
                bytes: weight.bytes as u64,
            },
            scale: NativeTensorLayout {
                shard: PathBuf::from(&scale.shard),
                offset: scale
                    .data_start
                    .checked_add(scale.data_offsets[0])
                    .context("engram scale disk offset overflows")?,
                bytes: scale.bytes as u64,
            },
        })
    }

    fn rows(
        weight: &TensorEntry,
        scale: &TensorEntry,
        head_dim: usize,
        scales: usize,
    ) -> Result<u64> {
        let weight_rows = weight
            .shape
            .first()
            .copied()
            .context("engram weight shape has no rows")?;
        let scale_rows = scale
            .shape
            .first()
            .copied()
            .context("engram scale shape has no rows")?;
        ensure!(
            weight.shape.len() == 2
                && scale.shape.len() == 2
                && weight.shape[1] == head_dim
                && scale.shape[1] == scales
                && weight_rows > 0
                && weight_rows == scale_rows,
            "engram table shapes differ: weight={:?} scale={:?}",
            weight.shape,
            scale.shape
        );
        u64::try_from(weight_rows).context("engram table rows exceed u64")
    }

    fn validate_tensor(entry: &TensorEntry, dtype: Dtype, shape: &[usize]) -> Result<()> {
        ensure!(
            entry.dtype == dtype && entry.shape == shape,
            "engram tensor dtype/shape differs: expected {dtype:?} {shape:?}, got {:?} {:?}",
            entry.dtype,
            entry.shape
        );
        let expected_bytes = shape
            .iter()
            .try_fold(1u64, |acc, &dim| acc.checked_mul(dim as u64))
            .context("engram tensor shape byte extent overflows")?;
        ensure!(
            expected_bytes == entry.bytes as u64,
            "engram tensor shape extent {expected_bytes} differs from {} bytes",
            entry.bytes
        );
        let extent = entry.data_offsets[1]
            .checked_sub(entry.data_offsets[0])
            .context("engram tensor data extent underflows")?;
        ensure!(
            extent == entry.bytes as u64,
            "engram tensor extent {extent} differs from {} bytes",
            entry.bytes
        );
        Ok(())
    }

    fn native_offset(&self, row: u64) -> Result<(u64, u64)> {
        ensure!(row < self.rows, "engram row {row} is outside {}", self.rows);
        let weight = self
            .weight
            .offset
            .checked_add(
                row.checked_mul(self.head_dim as u64)
                    .context("engram weight row offset overflows")?,
            )
            .context("engram weight offset overflows")?;
        let scale = self
            .scale
            .offset
            .checked_add(
                row.checked_mul(self.scales as u64)
                    .context("engram scale row offset overflows")?,
            )
            .context("engram scale offset overflows")?;
        Ok((weight, scale))
    }
}

/// Largest single direct read; longer merged spans are split.
const DIRECT_SPAN_MAX: u64 = 64 << 10;

impl NativeTableLayout {
    /// Reads native records (256 weight bytes then 8 scale bytes each) into a flat buffer.
    fn read_rows_into(
        &self,
        reader: &SpanReader,
        rows: &[u64],
        buffer: &mut AlignedBytes,
        output: &mut Vec<u8>,
    ) -> Result<usize> {
        let total_bytes = rows
            .len()
            .checked_mul(ENGRAM_NATIVE_ROW_BYTES)
            .context("engram read buffer extent overflows")?;
        output.clear();
        output.resize(total_bytes, 0);
        if rows.is_empty() {
            return Ok(0);
        }
        let mut weight_pairs = Vec::with_capacity(rows.len());
        let mut scale_pairs = Vec::with_capacity(rows.len());
        let weight_item = self.head_dim as u64;
        let scale_item = self.scales as u64;
        let weight_end = self
            .weight
            .offset
            .checked_add(self.weight.bytes)
            .context("engram weight source overflow")?;
        let scale_end = self
            .scale
            .offset
            .checked_add(self.scale.bytes)
            .context("engram scale source overflow")?;
        for &row in rows {
            let (weight_offset, scale_offset) = self.native_offset(row)?;
            ensure!(
                weight_offset >= self.weight.offset
                    && weight_offset
                        .checked_add(weight_item)
                        .is_some_and(|end| end <= weight_end),
                "engram request outside native tensor"
            );
            ensure!(
                scale_offset >= self.scale.offset
                    && scale_offset
                        .checked_add(scale_item)
                        .is_some_and(|end| end <= scale_end),
                "engram request outside native tensor"
            );
            weight_pairs.push((weight_offset, weight_item));
            scale_pairs.push((scale_offset, scale_item));
        }
        let mut spans = 0;
        for (pairs, destination) in [
            (weight_pairs.as_slice(), 0usize),
            (scale_pairs.as_slice(), ENGRAM_HEAD_DIM),
        ] {
            spans += reader.read_spans(pairs, DIRECT_SPAN_MAX, buffer, |index, bytes| {
                let record_start = index * ENGRAM_NATIVE_ROW_BYTES;
                let dst_start = record_start + destination;
                let dst_end = dst_start
                    .checked_add(bytes.len())
                    .context("engram destination overflow")?;
                ensure!(
                    dst_end <= record_start + ENGRAM_NATIVE_ROW_BYTES,
                    "engram record extent differs"
                );
                output[dst_start..dst_end].copy_from_slice(bytes);
                Ok(())
            })?;
        }
        Ok(spans)
    }

    #[cfg(test)]
    fn read_rows(
        &self,
        reader: &SpanReader,
        rows: &[u64],
        buffer: &mut AlignedBytes,
    ) -> Result<(Vec<Vec<u8>>, usize)> {
        let mut flat = Vec::new();
        let spans = self.read_rows_into(reader, rows, buffer, &mut flat)?;
        let out = flat
            .as_chunks::<ENGRAM_NATIVE_ROW_BYTES>()
            .0
            .iter()
            .map(|row| row.to_vec())
            .collect();
        Ok((out, spans))
    }
}

#[derive(Clone, Copy, Debug, Hash, Eq, Ord, PartialEq, PartialOrd)]
struct CacheKey {
    layer: usize,
    row: u64,
}

#[derive(Default)]
struct FastCacheHasher(u64);

impl std::hash::Hasher for FastCacheHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0 ^ i).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

type FastBuildHasher = std::hash::BuildHasherDefault<FastCacheHasher>;

const LFU_NONE: u32 = u32::MAX;
const LFU_MAX_CAPACITY: usize = (LFU_NONE as usize) - 2;

struct LfuSlot {
    key: CacheKey,
    bucket: u32,
    prev: u32,
    next: u32,
}

struct FreqBucket {
    freq: u64,
    head: u32,
    tail: u32,
    prev: u32,
    next: u32,
}

pub struct NativeLfu {
    capacity: usize,
    entries: HashMap<CacheKey, u32, FastBuildHasher>,
    slab: Vec<u8>,
    slots: Vec<LfuSlot>,
    buckets: Vec<FreqBucket>,
    free_buckets: Vec<u32>,
    min_bucket: u32,
}

impl NativeLfu {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: HashMap::with_hasher(FastBuildHasher::default()),
            slab: Vec::new(),
            slots: Vec::new(),
            buckets: Vec::new(),
            free_buckets: Vec::new(),
            min_bucket: LFU_NONE,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn native_bytes(&self) -> usize {
        self.entries.len() * ENGRAM_NATIVE_ROW_BYTES
    }

    fn alloc_bucket(&mut self, freq: u64, prev: u32, next: u32) -> Result<u32> {
        let bucket = FreqBucket {
            freq,
            head: LFU_NONE,
            tail: LFU_NONE,
            prev,
            next,
        };
        let idx = if let Some(reused) = self.free_buckets.pop() {
            self.buckets[reused as usize] = bucket;
            reused
        } else {
            ensure!(
                self.buckets.len() < LFU_NONE as usize,
                "engram LFU bucket count reached u32 sentinel"
            );
            let idx = self.buckets.len() as u32;
            self.buckets.push(bucket);
            idx
        };
        if prev != LFU_NONE {
            self.buckets[prev as usize].next = idx;
        } else {
            self.min_bucket = idx;
        }
        if next != LFU_NONE {
            self.buckets[next as usize].prev = idx;
        }
        Ok(idx)
    }

    fn free_bucket(&mut self, idx: u32) {
        let prev = self.buckets[idx as usize].prev;
        let next = self.buckets[idx as usize].next;
        if prev != LFU_NONE {
            self.buckets[prev as usize].next = next;
        } else {
            self.min_bucket = next;
        }
        if next != LFU_NONE {
            self.buckets[next as usize].prev = prev;
        }
        self.free_buckets.push(idx);
    }

    fn push_tail(&mut self, bucket: u32, slot: u32) {
        let tail = self.buckets[bucket as usize].tail;
        let s = &mut self.slots[slot as usize];
        s.bucket = bucket;
        s.prev = tail;
        s.next = LFU_NONE;
        if tail != LFU_NONE {
            self.slots[tail as usize].next = slot;
        } else {
            self.buckets[bucket as usize].head = slot;
        }
        self.buckets[bucket as usize].tail = slot;
    }

    fn unlink_slot(&mut self, slot: u32) -> u32 {
        let (bucket, prev, next) = {
            let s = &self.slots[slot as usize];
            (s.bucket, s.prev, s.next)
        };
        if prev != LFU_NONE {
            self.slots[prev as usize].next = next;
        } else {
            self.buckets[bucket as usize].head = next;
        }
        if next != LFU_NONE {
            self.slots[next as usize].prev = prev;
        } else {
            self.buckets[bucket as usize].tail = prev;
        }
        let s = &mut self.slots[slot as usize];
        s.prev = LFU_NONE;
        s.next = LFU_NONE;
        bucket
    }

    fn touch_slot(&mut self, slot: u32) -> Result<()> {
        let old_b = self.unlink_slot(slot);
        let old_freq = self.buckets[old_b as usize].freq;
        let new_freq = old_freq.saturating_add(1);
        if new_freq == old_freq {
            self.push_tail(old_b, slot);
            return Ok(());
        }
        let next_b = self.buckets[old_b as usize].next;
        let target_b = if next_b != LFU_NONE && self.buckets[next_b as usize].freq == new_freq {
            next_b
        } else {
            self.alloc_bucket(new_freq, old_b, next_b)?
        };
        self.push_tail(target_b, slot);
        if self.buckets[old_b as usize].head == LFU_NONE {
            self.free_bucket(old_b);
        }
        Ok(())
    }

    fn evict_one(&mut self) -> u32 {
        let b = self.min_bucket;
        debug_assert_ne!(b, LFU_NONE);
        let victim = self.buckets[b as usize].head;
        debug_assert_ne!(victim, LFU_NONE);
        self.unlink_slot(victim);
        if self.buckets[b as usize].head == LFU_NONE {
            self.free_bucket(b);
        }
        let key = self.slots[victim as usize].key;
        self.entries.remove(&key);
        victim
    }

    fn get(&mut self, key: CacheKey) -> Result<Option<&[u8]>> {
        let Some(&slot) = self.entries.get(&key) else {
            return Ok(None);
        };
        self.touch_slot(slot)?;
        let start = slot as usize * ENGRAM_NATIVE_ROW_BYTES;
        Ok(Some(&self.slab[start..start + ENGRAM_NATIVE_ROW_BYTES]))
    }

    fn insert_slice(&mut self, key: CacheKey, native: &[u8]) -> Result<()> {
        ensure!(
            native.len() == ENGRAM_NATIVE_ROW_BYTES,
            "engram native row holds {} bytes",
            native.len()
        );
        if let Some(&slot) = self.entries.get(&key) {
            self.touch_slot(slot)?;
            return Ok(());
        }
        if self.capacity == 0 {
            return Ok(());
        }
        ensure!(
            self.capacity <= LFU_MAX_CAPACITY,
            "engram LFU capacity {} exceeds u32 sentinel bound {LFU_MAX_CAPACITY}",
            self.capacity
        );
        let slot = if self.entries.len() >= self.capacity {
            self.evict_one()
        } else {
            ensure!(
                self.slots.len() < LFU_MAX_CAPACITY,
                "engram LFU slot count reached u32 sentinel bound"
            );
            let slot = self.slots.len() as u32;
            self.slots.push(LfuSlot {
                key,
                bucket: LFU_NONE,
                prev: LFU_NONE,
                next: LFU_NONE,
            });
            self.slab
                .resize(self.slab.len() + ENGRAM_NATIVE_ROW_BYTES, 0);
            slot
        };
        self.slots[slot as usize].key = key;
        let start = slot as usize * ENGRAM_NATIVE_ROW_BYTES;
        self.slab[start..start + ENGRAM_NATIVE_ROW_BYTES].copy_from_slice(native);
        let target_b =
            if self.min_bucket != LFU_NONE && self.buckets[self.min_bucket as usize].freq == 1 {
                self.min_bucket
            } else {
                self.alloc_bucket(1, LFU_NONE, self.min_bucket)?
            };
        self.push_tail(target_b, slot);
        self.entries.insert(key, slot);
        Ok(())
    }

    #[cfg(test)]
    fn insert(&mut self, key: CacheKey, native: Vec<u8>) -> Result<()> {
        self.insert_slice(key, &native)
    }
}

#[derive(Debug, Serialize)]
pub struct PrepareReport {
    pub generation: u64,
    pub start_position: u32,
    pub rows: usize,
    pub requested_lookup_rows: usize,
    pub unique_table_rows: usize,
    pub cache_hits: usize,
    pub misses: usize,
    pub direct_row_reads: usize,
    pub direct_spans: usize,
}

pub struct EngramTicket {
    generation: u64,
    layer_ids: Vec<u32>,
    start_position: u32,
    rows: usize,
    text_mask: Vec<bool>,
    hashes: Vec<Vec<u64>>,
    records: Vec<Vec<u8>>,
    active_generation: Arc<AtomicU64>,
}

pub struct EngramNativeRows<'a> {
    pub generation: u64,
    pub layer_id: u32,
    pub start_position: u32,
    pub rows: usize,
    pub width: usize,
    pub text_mask: &'a [bool],
    pub hashes: &'a [u64],
    pub records: &'a [u8],
}

impl EngramTicket {
    pub fn take(&self, layer_id: u32) -> Result<EngramNativeRows<'_>> {
        let current = self.active_generation.load(Ordering::SeqCst);
        ensure!(
            current == self.generation,
            "engram ticket generation {current} supersedes request generation {}",
            self.generation
        );
        let layer = self
            .layer_ids
            .iter()
            .position(|id| *id == layer_id)
            .with_context(|| format!("engram layer {layer_id} is not in the ticket"))?;
        let width = self.hashes[layer]
            .len()
            .checked_div(self.rows)
            .context("engram ticket has no rows")?;
        Ok(EngramNativeRows {
            generation: self.generation,
            layer_id,
            start_position: self.start_position,
            rows: self.rows,
            width,
            text_mask: &self.text_mask,
            hashes: &self.hashes[layer],
            records: &self.records[layer],
        })
    }
}

impl EngramNativeRows<'_> {
    pub fn record(&self, row: usize, hash_column: usize) -> Result<&[u8]> {
        ensure!(
            row < self.rows,
            "engram output row {row} is outside {}",
            self.rows
        );
        ensure!(
            hash_column < self.width,
            "engram hash column {hash_column} is outside {}",
            self.width
        );
        let start = row
            .checked_mul(self.width)
            .and_then(|offset| offset.checked_add(hash_column))
            .and_then(|index| index.checked_mul(ENGRAM_NATIVE_ROW_BYTES))
            .context("engram record offset overflows")?;
        let end = start
            .checked_add(ENGRAM_NATIVE_ROW_BYTES)
            .context("engram record extent overflows")?;
        self.records
            .get(start..end)
            .context("engram record slice out of bounds")
    }
}

pub struct EngramService {
    history: NgramHistory,
    tables: Vec<NativeTableLayout>,
    direct: Vec<SpanReader>,
    buffers: Vec<AlignedBytes>,
    cache: NativeLfu,
    generation: Arc<AtomicU64>,
    scratch_order: Vec<(u64, u32)>,
    scratch_miss_rows: Vec<Vec<u64>>,
    scratch_miss_targets: Vec<Vec<u32>>,
    scratch_miss_spans: Vec<Vec<(u32, u32)>>,
    scratch_read: Vec<u8>,
    scratch_saved: Vec<(i64, bool)>,
}

#[cfg(any(feature = "cuda", test))]
pub(crate) struct HistoryCheckpoint {
    values: Vec<(i64, bool)>,
    start: usize,
    rows: usize,
    #[cfg(feature = "cuda")]
    generation: u64,
    valid: bool,
}

#[cfg(any(feature = "cuda", test))]
impl HistoryCheckpoint {
    pub(crate) fn new(rows: usize) -> Result<Self> {
        ensure!((1..=4).contains(&rows), "engram checkpoint row capacity");
        Ok(Self {
            values: vec![(0, false); rows],
            start: 0,
            rows: 0,
            #[cfg(feature = "cuda")]
            generation: 0,
            valid: false,
        })
    }

    fn save(&mut self, history: &NgramHistory, start: usize, rows: usize) -> Result<()> {
        self.valid = false;
        ensure!(
            rows > 0
                && rows <= self.values.len()
                && start
                    .checked_add(rows)
                    .is_some_and(|end| end <= history.compressed.len()),
            "engram checkpoint range"
        );
        for i in 0..rows {
            self.values[i] = (
                history.compressed[start + i],
                history.initialized[start + i],
            );
        }
        self.start = start;
        self.rows = rows;
        self.valid = true;
        Ok(())
    }

    fn select(&mut self, history: &mut NgramHistory, accepted: usize) -> Result<()> {
        ensure!(
            self.valid
                && accepted <= self.rows
                && self
                    .start
                    .checked_add(self.rows)
                    .is_some_and(|end| end <= history.compressed.len()),
            "engram checkpoint prefix"
        );
        for i in accepted..self.rows {
            (
                history.compressed[self.start + i],
                history.initialized[self.start + i],
            ) = self.values[i];
        }
        history.high_water = history.high_water.max(self.start + self.rows);
        self.rows = accepted;
        Ok(())
    }
}

impl EngramService {
    #[cfg(feature = "cuda")]
    pub(crate) fn save_history(
        &self,
        checkpoint: &mut HistoryCheckpoint,
        start: usize,
        rows: usize,
    ) -> Result<()> {
        checkpoint.save(&self.history, start, rows)?;
        checkpoint.generation = self.generation.load(Ordering::SeqCst);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn select_history(
        &mut self,
        checkpoint: &mut HistoryCheckpoint,
        accepted: usize,
    ) -> Result<()> {
        let current = self.generation.load(Ordering::SeqCst);
        ensure!(
            checkpoint.generation == current,
            "stale engram checkpoint generation"
        );
        let next = current
            .checked_add(1)
            .context("engram request generation exhausted")?;
        checkpoint.select(&mut self.history, accepted)?;
        self.generation.store(next, Ordering::SeqCst);
        checkpoint.generation = next;
        Ok(())
    }

    #[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
    pub(crate) fn write_history(&self, output: &mut impl std::io::Write) -> Result<()> {
        for (&value, &initialized) in self
            .history
            .compressed
            .iter()
            .zip(&self.history.initialized)
        {
            output.write_all(&value.to_le_bytes())?;
            output.write_all(&[u8::from(initialized)])?;
        }
        Ok(())
    }

    pub fn open(
        model_dir: &Path,
        manifest: &TensorManifest,
        setup: EngramHashSetup,
        capacity_rows: usize,
        history_capacity: usize,
    ) -> Result<Self> {
        Self::open_with_direct(
            model_dir,
            manifest,
            setup,
            capacity_rows,
            history_capacity,
            true,
        )
    }

    fn open_with_direct(
        model_dir: &Path,
        manifest: &TensorManifest,
        setup: EngramHashSetup,
        capacity_rows: usize,
        history_capacity: usize,
        use_direct: bool,
    ) -> Result<Self> {
        setup.validate_model(model_dir)?;
        ensure!(
            capacity_rows > 0 && capacity_rows <= LFU_MAX_CAPACITY,
            "engram LFU capacity {capacity_rows} outside 1..={LFU_MAX_CAPACITY}"
        );
        let layer_ids = setup.layer_ids.clone();
        let layer_rows = setup.layer_rows()?;
        let layer_count = layer_ids.len();
        let mut tables = Vec::with_capacity(layer_count);
        let mut direct = Vec::with_capacity(layer_count);
        let mut buffers = Vec::with_capacity(layer_count);
        let mut probe = Vec::with_capacity(ENGRAM_NATIVE_ROW_BYTES);
        for layer_index in 0..layer_count {
            let table = NativeTableLayout::from_manifest(
                manifest,
                &layer_ids,
                layer_index,
                ENGRAM_HEAD_DIM,
                ENGRAM_SCALES,
            )?;
            ensure!(
                table.rows == u64::from(layer_rows[layer_index]),
                "engram layer {} manifest rows {} differ from hash buckets {}",
                layer_ids[layer_index],
                table.rows,
                layer_rows[layer_index]
            );
            ensure!(
                table.weight.shard == table.scale.shard,
                "engram layer {} weight and scale shards differ",
                layer_ids[layer_index]
            );
            let reader = SpanReader::open(&model_dir.join(&table.weight.shard), use_direct)?;
            let alignment =
                usize::try_from(reader.alignment).context("engram alignment exceeds usize")?;
            let span_bytes =
                usize::try_from(DIRECT_SPAN_MAX).context("engram span exceeds usize")?;
            let buffer_bytes = alignment
                .checked_mul(2)
                .and_then(|pad| span_bytes.checked_add(pad))
                .context("engram direct buffer size overflow")?;
            let mut buffer = AlignedBytes::new(buffer_bytes, alignment)?;
            table.read_rows_into(&reader, &[0], &mut buffer, &mut probe)?;
            ensure!(
                probe.len() == ENGRAM_NATIVE_ROW_BYTES,
                "engram row-0 probe differs"
            );
            tables.push(table);
            direct.push(reader);
            buffers.push(buffer);
        }
        let history = NgramHistory::new(setup, history_capacity)?;
        Ok(Self {
            history,
            tables,
            direct,
            buffers,
            cache: NativeLfu::new(capacity_rows),
            generation: Arc::new(AtomicU64::new(0)),
            scratch_order: Vec::new(),
            scratch_miss_rows: vec![Vec::new(); layer_count],
            scratch_miss_targets: vec![Vec::new(); layer_count],
            scratch_miss_spans: vec![Vec::new(); layer_count],
            scratch_read: Vec::new(),
            scratch_saved: Vec::new(),
        })
    }

    pub fn reset(&mut self) {
        self.generation.fetch_add(1, Ordering::SeqCst);
        self.history.reset();
    }

    pub fn prepare(
        &mut self,
        input_ids: &[u32],
        start_position: u32,
        text_mask: Option<&[bool]>,
    ) -> Result<(EngramTicket, PrepareReport)> {
        let generation = self.generation.load(Ordering::SeqCst);
        let rows = input_ids.len();
        let width = self.history.setup.hash_width();
        let expected_hashes = rows
            .checked_mul(width)
            .context("engram lookup count overflows")?;
        u32::try_from(expected_hashes).context("engram lookup count exceeds u32")?;
        let record_bytes = expected_hashes
            .checked_mul(ENGRAM_NATIVE_ROW_BYTES)
            .context("engram record buffer overflows")?;
        let start = usize::try_from(start_position).context("engram position exceeds usize")?;
        let end = start
            .checked_add(rows)
            .context("engram request extent overflows")?;
        let prev_high_water = self.history.high_water;
        self.scratch_saved.clear();
        if end <= self.history.compressed.len() {
            self.scratch_saved.reserve(rows);
            for pos in start..end {
                self.scratch_saved
                    .push((self.history.compressed[pos], self.history.initialized[pos]));
            }
        }
        let hashes = self.history.prepare(input_ids, start_position, text_mask)?;
        let layer_count = self.tables.len();
        let prepare_body = (|| -> Result<(Vec<Vec<u8>>, [usize; 4])> {
            let mut records = Vec::with_capacity(layer_count);
            for layer in &hashes {
                ensure!(layer.len() == expected_hashes, "engram hash extent differs");
                records.push(vec![0; record_bytes]);
            }
            for miss_rows in &mut self.scratch_miss_rows {
                miss_rows.clear();
            }
            for miss_targets in &mut self.scratch_miss_targets {
                miss_targets.clear();
            }
            for miss_spans in &mut self.scratch_miss_spans {
                miss_spans.clear();
            }
            let mut requested = 0usize;
            let mut hits = 0usize;
            for (layer, row_hashes) in hashes.iter().enumerate() {
                if rows == 1 {
                    requested += row_hashes.len();
                    for (col, &row) in row_hashes.iter().enumerate() {
                        let key = CacheKey { layer, row };
                        if let Some(native) = self.cache.get(key)? {
                            copy_record(&mut records[layer], col, native)?;
                            hits += 1;
                        } else {
                            let t_start = self.scratch_miss_targets[layer].len() as u32;
                            self.scratch_miss_rows[layer].push(row);
                            self.scratch_miss_targets[layer].push(col as u32);
                            self.scratch_miss_spans[layer].push((t_start, t_start + 1));
                        }
                    }
                } else {
                    self.scratch_order.clear();
                    self.scratch_order.extend(
                        row_hashes
                            .iter()
                            .enumerate()
                            .map(|(idx, &row)| (row, idx as u32)),
                    );
                    self.scratch_order.sort_unstable_by_key(|&(row, _)| row);
                    let mut cursor = 0usize;
                    while cursor < self.scratch_order.len() {
                        let row = self.scratch_order[cursor].0;
                        let mut next = cursor + 1;
                        while next < self.scratch_order.len() && self.scratch_order[next].0 == row {
                            next += 1;
                        }
                        requested += 1;
                        let key = CacheKey { layer, row };
                        if let Some(native) = self.cache.get(key)? {
                            for &(_, logical_index) in &self.scratch_order[cursor..next] {
                                copy_record(&mut records[layer], logical_index as usize, native)?;
                            }
                            hits += 1;
                        } else {
                            let t_start = self.scratch_miss_targets[layer].len() as u32;
                            self.scratch_miss_rows[layer].push(row);
                            for &(_, logical_index) in &self.scratch_order[cursor..next] {
                                self.scratch_miss_targets[layer].push(logical_index);
                            }
                            let t_end = self.scratch_miss_targets[layer].len() as u32;
                            self.scratch_miss_spans[layer].push((t_start, t_end));
                        }
                        cursor = next;
                    }
                }
            }
            let miss_count: usize = self.scratch_miss_rows.iter().map(Vec::len).sum();
            let mut spans = 0usize;
            for (layer, layer_records) in records.iter_mut().enumerate() {
                if self.scratch_miss_rows[layer].is_empty() {
                    continue;
                }
                let reads = self.tables[layer].read_rows_into(
                    &self.direct[layer],
                    &self.scratch_miss_rows[layer],
                    &mut self.buffers[layer],
                    &mut self.scratch_read,
                )?;
                spans += reads;
                for (miss_index, &(t_start, t_end)) in
                    self.scratch_miss_spans[layer].iter().enumerate()
                {
                    let rec_start = miss_index * ENGRAM_NATIVE_ROW_BYTES;
                    let native = &self.scratch_read[rec_start..rec_start + ENGRAM_NATIVE_ROW_BYTES];
                    for &logical_index in
                        &self.scratch_miss_targets[layer][t_start as usize..t_end as usize]
                    {
                        copy_record(layer_records, logical_index as usize, native)?;
                    }
                }
            }
            for (layer, layer_records) in records.iter().enumerate() {
                for (&row, &(t_start, _)) in self.scratch_miss_rows[layer]
                    .iter()
                    .zip(&self.scratch_miss_spans[layer])
                {
                    let first_target = self.scratch_miss_targets[layer][t_start as usize] as usize;
                    let rec_start = first_target * ENGRAM_NATIVE_ROW_BYTES;
                    let native = &layer_records[rec_start..rec_start + ENGRAM_NATIVE_ROW_BYTES];
                    self.cache.insert_slice(CacheKey { layer, row }, native)?;
                }
            }
            Ok((records, [requested, hits, miss_count, spans]))
        })();
        let (records, [requested, hits, miss_count, spans]) = match prepare_body {
            Ok(values) => values,
            Err(err) => {
                for (offset, &(compressed, initialized)) in self.scratch_saved.iter().enumerate() {
                    self.history.compressed[start + offset] = compressed;
                    self.history.initialized[start + offset] = initialized;
                }
                self.history.high_water = prev_high_water;
                return Err(err);
            }
        };
        let mask = text_mask.map_or_else(|| vec![true; rows], <[bool]>::to_vec);
        let ticket = EngramTicket {
            generation,
            layer_ids: self.tables.iter().map(|table| table.layer_id).collect(),
            start_position,
            rows,
            text_mask: mask,
            hashes,
            records,
            active_generation: Arc::clone(&self.generation),
        };
        let report = PrepareReport {
            generation,
            start_position,
            rows,
            requested_lookup_rows: expected_hashes * layer_count,
            unique_table_rows: requested,
            cache_hits: hits,
            misses: miss_count,
            direct_row_reads: miss_count,
            direct_spans: spans,
        };
        Ok((ticket, report))
    }
}

fn copy_record(output: &mut [u8], index: usize, native: &[u8]) -> Result<()> {
    let start = index
        .checked_mul(ENGRAM_NATIVE_ROW_BYTES)
        .context("engram output offset overflows")?;
    let end = start
        .checked_add(ENGRAM_NATIVE_ROW_BYTES)
        .context("engram output extent overflows")?;
    ensure!(
        end <= output.len() && native.len() == ENGRAM_NATIVE_ROW_BYTES,
        "engram output record extent differs"
    );
    output[start..end].copy_from_slice(native);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::{TensorManifest, TensorScope};
    use crate::experts::disk::plan_spans;
    use std::collections::BTreeMap;
    use std::fs::File;
    use std::os::unix::fs::FileExt;

    fn hash_setup() -> EngramHashSetup {
        EngramHashSetup {
            schema: 1,
            layer_ids: vec![1, 14],
            config_sha256: "a".repeat(64),
            tokenizer_sha256: "b".repeat(64),
            tokenizer_vocab: 11,
            compressed_vocab: 10,
            pad_id: 2,
            token_map: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0],
            multipliers: vec![vec![1, 3, 5, 7], vec![9, 11, 13, 15]],
            primes: vec![
                vec![vec![11, 13], vec![17, 19], vec![23, 29]],
                vec![vec![31, 37], vec![41, 43], vec![47, 53]],
            ],
            samples: Vec::new(),
        }
    }

    fn primes_from(start: u64, count: usize) -> Vec<u64> {
        let mut values = Vec::with_capacity(count);
        let mut candidate = (start + 1) | 1;
        while values.len() < count {
            if is_prime(candidate) {
                values.push(candidate);
            }
            candidate += 2;
        }
        values
    }

    fn wide_hash_setup() -> EngramHashSetup {
        let all = primes_from(15_999_999, 48);
        let mut setup = hash_setup();
        setup.tokenizer_vocab = 101;
        setup.compressed_vocab = 100;
        setup.pad_id = 2;
        setup.token_map = (0..100).chain([0]).collect();
        setup.multipliers = vec![vec![1, 3, 5, 7], vec![9, 11, 13, 15]];
        setup.primes = vec![
            (0..3)
                .map(|index| all[index * 8..(index + 1) * 8].to_vec())
                .collect(),
            (3..6)
                .map(|index| all[index * 8..(index + 1) * 8].to_vec())
                .collect(),
        ];
        setup
    }

    #[test]
    fn hash_history_blocks_boundary_and_image_span() -> Result<()> {
        let mut history = NgramHistory::new(hash_setup(), 8)?;
        let ids = [1u32, 2, 3, 4, 5, 6];
        let mask = [true, false, true, true, false, true];
        let hashes = history.prepare(&ids, 0, Some(&mask))?;
        let width = 6;
        let boundary = hashes[0][0..width].to_vec();
        let blocked_image = hashes[0][width..2 * width].to_vec();
        ensure!(
            hashes[0][4 * width..5 * width] == blocked_image,
            "image positions hash differently: {blocked_image:?} != {:?}",
            hashes[0][4 * width..5 * width].to_vec()
        );
        ensure!(
            blocked_image != boundary,
            "an image position hashes like a sequence boundary"
        );
        ensure!(hashes[0] != hashes[1], "engram layers did not separate");
        Ok(())
    }

    #[test]
    fn hash_history_continues_across_prepare_boundaries() -> Result<()> {
        let shared = hash_setup();
        let mut split = NgramHistory::new(shared.clone(), 4)?;
        let first = split.prepare(&[1, 2, 3], 0, None)?;
        let second = split.prepare(&[4], 3, None)?;
        let mut whole = NgramHistory::new(shared, 4)?;
        let reference = whole.prepare(&[1, 2, 3, 4], 0, None)?;
        ensure!(
            first[0][..12].to_vec() == reference[0][..12].to_vec()
                && first[1][..12].to_vec() == reference[1][..12].to_vec(),
            "split prefill prefix differs from whole prefill"
        );
        ensure!(
            reference[1][18..24] == second[1],
            "layer-14 split continuation differs from whole prefill: {:?} != {:?}",
            second[1].to_vec(),
            reference[1][18..24].to_vec()
        );
        ensure!(
            reference[0][18..24] == second[0],
            "split continuation differs from whole prefill: {:?} != {:?}",
            second[0].to_vec(),
            reference[0][18..24].to_vec()
        );
        let mut candidate = NgramHistory::new(hash_setup(), 8)?;
        candidate.prepare(&[1, 2], 0, None)?;
        let mut checkpoint = HistoryCheckpoint::new(4)?;
        checkpoint.save(&candidate, 2, 4)?;
        candidate.prepare(&[3, 4, 5, 6], 2, None)?;
        let mut expected = NgramHistory::new(hash_setup(), 8)?;
        expected.prepare(&[1, 2, 3, 4], 0, None)?;
        assert_ne!(candidate.initialized, expected.initialized);
        checkpoint.select(&mut candidate, 2)?;
        assert_eq!(candidate.compressed, expected.compressed);
        assert_eq!(candidate.initialized, expected.initialized);
        checkpoint.select(&mut candidate, 0)?;
        let mut original = NgramHistory::new(hash_setup(), 8)?;
        original.prepare(&[1, 2], 0, None)?;
        assert_eq!(candidate.compressed, original.compressed);
        assert_eq!(candidate.initialized, original.initialized);
        assert!(checkpoint.select(&mut candidate, 5).is_err());
        Ok(())
    }

    fn entry(dtype: Dtype, shape: Vec<usize>, offset: u64) -> TensorEntry {
        let bytes = shape.iter().product::<usize>();
        TensorEntry {
            dtype,
            shape,
            shard: "table.bin".into(),
            bytes,
            load: false,
            data_start: 8,
            data_offsets: [offset, offset + bytes as u64],
            scope: TensorScope::Text,
            layer: Some(1),
            role: "engram.embed.weight".into(),
            scale_name: None,
            quant: None,
            swap_halves: false,
        }
    }

    #[test]
    fn manifest_layout_keeps_published_native_extents() -> Result<()> {
        let mut manifest = TensorManifest {
            entries: BTreeMap::new(),
            resident_bytes: 0,
        };
        manifest.entries.insert(
            "layers.1.engram.embed.weight".into(),
            entry(Dtype::F8_E4M3, vec![384_006_168, 256], 17),
        );
        manifest.entries.insert(
            "layers.1.engram.embed.scale".into(),
            entry(Dtype::F8_E8M0, vec![384_006_168, 8], 98_305_579_025),
        );
        let layout = NativeTableLayout::from_manifest(&manifest, &[1, 14], 0, 256, 8)?;
        ensure!(layout.rows == 384_006_168);
        ensure!(layout.weight.offset == 25 && layout.scale.offset == 98_305_579_033);
        Ok(())
    }

    #[test]
    fn native_lfu_is_bounded_and_deterministic() -> Result<()> {
        let mut lfu = NativeLfu::new(2);
        let a = CacheKey { layer: 0, row: 1 };
        let b = CacheKey { layer: 0, row: 2 };
        let c = CacheKey { layer: 1, row: 3 };
        lfu.insert(a, vec![1; ENGRAM_NATIVE_ROW_BYTES])?;
        lfu.insert(b, vec![2; ENGRAM_NATIVE_ROW_BYTES])?;
        ensure!(lfu.get(a)?.is_some());
        ensure!(lfu.get(a)?.is_some());
        lfu.insert(c, vec![3; ENGRAM_NATIVE_ROW_BYTES])?;
        ensure!(lfu.get(a)?.is_some() && lfu.get(b)?.is_none());
        ensure!(lfu.len() == 2 && lfu.native_bytes() == 528);
        let mut oversize = NativeLfu::new(LFU_NONE as usize);
        ensure!(
            oversize
                .insert(a, vec![1; ENGRAM_NATIVE_ROW_BYTES])
                .is_err()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires a filesystem supporting O_DIRECT"]
    fn direct_service_returns_ordered_native_records() -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "flyingfish-engram-{}-{:?}",
            std::process::id(),
            std::time::SystemTime::now()
        ));
        std::fs::create_dir_all(&root)?;
        let result = (|| {
            let mut setup = wide_hash_setup();
            std::fs::write(root.join("config.json"), b"engram config")?;
            std::fs::write(root.join("tokenizer.json"), b"engram tokenizer")?;
            (setup.config_sha256, setup.tokenizer_sha256) =
                EngramHashSetup::model_fingerprints(&root)?;
            let layer_rows = setup.layer_rows()?;
            let ids = [1u32, 2, 3, 4];
            let mut hasher = NgramHistory::new(setup.clone(), ids.len())?;
            let selected = hasher.prepare(&ids, 0, None)?;
            let selected: Vec<BTreeSet<u64>> = selected
                .iter()
                .map(|rows| rows.iter().copied().chain([0]).collect())
                .collect();
            let mut manifest = TensorManifest {
                entries: BTreeMap::new(),
                resident_bytes: 0,
            };
            let mut expected = BTreeMap::new();
            let mut files = Vec::new();
            for (layer_index, layer_id) in [1u32, 14].into_iter().enumerate() {
                let name = format!("engram-{layer_id}.bin");
                let path = root.join(&name);
                let file = File::create(&path)?;
                let alignment = SpanReader::open(&path, true)?.alignment;
                let rows = u64::from(layer_rows[layer_index]);
                let weight_base = alignment - 8;
                let scale_base =
                    (alignment + rows * ENGRAM_HEAD_DIM as u64).div_ceil(alignment) * alignment;
                let file_len = scale_base + rows * ENGRAM_SCALES as u64 + alignment;
                file.set_len(file_len)?;
                for row in selected[layer_index].iter().copied() {
                    let native = native_record(row, layer_index as u8);
                    file.write_all_at(
                        &native[..ENGRAM_HEAD_DIM],
                        alignment + row * ENGRAM_HEAD_DIM as u64,
                    )?;
                    file.write_all_at(
                        &native[ENGRAM_HEAD_DIM..],
                        scale_base + row * ENGRAM_SCALES as u64,
                    )?;
                    expected.insert((layer_index, u32::try_from(row)?), native);
                }
                file.sync_all()?;
                files.push(file);
                let mut weight = entry(
                    Dtype::F8_E4M3,
                    vec![rows as usize, ENGRAM_HEAD_DIM],
                    weight_base,
                );
                weight.shard = name.clone();
                let mut scale = entry(
                    Dtype::F8_E8M0,
                    vec![rows as usize, ENGRAM_SCALES],
                    scale_base - 8,
                );
                scale.shard = name;
                manifest
                    .entries
                    .insert(format!("layers.{layer_id}.engram.embed.weight"), weight);
                manifest
                    .entries
                    .insert(format!("layers.{layer_id}.engram.embed.scale"), scale);
            }
            drop(files);
            let capacity: usize = layer_rows.iter().map(|rows| *rows as usize).sum();
            let mut service = EngramService::open(&root, &manifest, setup, capacity, 4)?;
            let (ticket, first) = service.prepare(&ids, 0, None)?;
            ensure!(first.misses > 0, "first request did not read native rows");
            ensure!(
                first.direct_spans <= 2 * first.direct_row_reads,
                "merged spans exceed the per-row read bound: {first:?}"
            );
            for (layer_index, layer_id) in [(0usize, 1u32), (1, 14)] {
                let rows = ticket.take(layer_id)?;
                ensure!(rows.records.len() == ids.len() * rows.width * ENGRAM_NATIVE_ROW_BYTES);
                for row in 0..ids.len() {
                    for column in 0..rows.width {
                        let hash = rows.hashes[row * rows.width + column];
                        let native = expected
                            .get(&(layer_index, hash as u32))
                            .with_context(|| format!("expected engram row {hash} is missing"))?;
                        let actual = rows.record(row, column)?.to_vec();
                        let difference = actual
                            .iter()
                            .zip(native)
                            .position(|(left, right)| left != right);
                        let offsets = service.tables[layer_index].native_offset(hash)?;
                        let mut disk_scale = [0u8; ENGRAM_SCALES];
                        File::open(root.join(format!("engram-{layer_id}.bin")))?
                            .read_exact_at(&mut disk_scale, offsets.1)?;
                        ensure!(
                            actual == native.as_slice(),
                            "native engram record layer={layer_id} row={row} column={column} hash={hash} offsets={offsets:?} differs at {difference:?}: actual={:?} disk_scale={disk_scale:?} expected={:?}",
                            &actual[248.min(actual.len())..],
                            &native[248.min(native.len())..]
                        );
                    }
                }
            }
            service.reset();
            ensure!(
                ticket.take(1).is_err(),
                "reset retained an old engram ticket"
            );
            let (_, second) = service.prepare(&ids, 0, None)?;
            ensure!(
                second.misses == 0
                    && second.cache_hits == second.unique_table_rows
                    && second.direct_row_reads == 0,
                "native LFU did not serve the repeated request: {second:?}"
            );
            service.cache = NativeLfu::new(1);
            service.reset();
            let (evicted, _) = service.prepare(&ids, 0, None)?;
            for (layer_index, layer_id) in [1u32, 14].into_iter().enumerate() {
                let rows = evicted.take(layer_id)?;
                for (index, &hash) in rows.hashes.iter().enumerate() {
                    ensure!(
                        rows.record(index / rows.width, index % rows.width)?
                            == expected[&(layer_index, hash as u32)],
                        "LFU eviction changed prepared native rows"
                    );
                }
            }
            ensure!(service.cache.len() == 1, "LFU exceeded one-row capacity");
            Ok(())
        })();
        std::fs::remove_dir_all(&root)?;
        result
    }

    fn native_record(row: u64, layer: u8) -> Vec<u8> {
        (0..ENGRAM_NATIVE_ROW_BYTES)
            .map(|index| ((row % 251) as u32 + u32::from(layer) + index as u32 % 251) & 0xff)
            .map(|value| value as u8)
            .collect()
    }

    fn fingerprint_model_dir(setup: &mut EngramHashSetup) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "flyingfish-engram-model-{}-{:?}",
            std::process::id(),
            std::time::SystemTime::now()
        ));
        std::fs::create_dir_all(&dir).expect("create fingerprint model");
        std::fs::write(dir.join("config.json"), b"engram config").expect("write config");
        std::fs::write(dir.join("tokenizer.json"), b"engram tokenizer").expect("write tokenizer");
        let (config_sha256, tokenizer_sha256) =
            EngramHashSetup::model_fingerprints(&dir).expect("fingerprints");
        setup.config_sha256 = config_sha256;
        setup.tokenizer_sha256 = tokenizer_sha256;
        dir
    }

    fn sampled_setup() -> EngramHashSetup {
        let mut setup = hash_setup();
        let mask = [true, false, true, true];
        let mut hasher = NgramHistory::new(setup.clone(), 8).expect("history");
        let hashes = hasher
            .prepare(&[3u32, 5, 7, 9], 0, Some(&mask))
            .expect("sample hashes");
        setup.samples = vec![EngramHashSample {
            input_ids: vec![3, 5, 7, 9],
            start_position: 0,
            text_mask: Some(mask.to_vec()),
            hashes,
        }];
        setup
    }

    #[test]
    fn hash_samples_catch_setup_mutants() -> Result<()> {
        let mut setup = sampled_setup();
        let model = fingerprint_model_dir(&mut setup);
        setup.validate_model(&model)?;
        setup.validate_samples(&model)?;
        let mut mapping = setup.clone();
        mapping.token_map[3] = 9;
        mapping.validate(&mapping.config_sha256, &mapping.tokenizer_sha256)?;
        assert!(
            mapping.validate_samples(&model).is_err(),
            "an altered compressed-token map escaped the recorded samples"
        );
        let mut multiplier = setup.clone();
        multiplier.multipliers[1][2] = 15;
        multiplier.validate(&multiplier.config_sha256, &multiplier.tokenizer_sha256)?;
        assert!(
            multiplier.validate_samples(&model).is_err(),
            "an altered layer multiplier escaped the recorded samples"
        );
        let mut primes = setup.clone();
        primes.primes[0][1][0] = 59;
        primes.validate(&primes.config_sha256, &primes.tokenizer_sha256)?;
        assert!(
            primes.validate_samples(&model).is_err(),
            "an altered prime escaped the recorded samples"
        );
        let mut offset = setup.clone();
        offset.primes[0][1][0] = 61;
        offset.validate(&offset.config_sha256, &offset.tokenizer_sha256)?;
        assert!(
            offset.validate_samples(&model).is_err(),
            "an altered bucket extent escaped the recorded samples"
        );
        Ok(())
    }

    #[test]
    fn hash_offsets_give_each_size_and_head_a_disjoint_range() -> Result<()> {
        let setup = hash_setup();
        let history = NgramHistory::new(setup.clone(), 8)?;
        let offsets = setup.offsets()?;
        let rows = setup.layer_rows()?;
        let heads = setup.heads();
        let width = setup.hash_width();
        for (layer, layer_offsets) in offsets.iter().enumerate() {
            assert_eq!(layer_offsets.len(), width);
            let mut expected = 0u64;
            for (index, offset) in layer_offsets.iter().enumerate() {
                assert_eq!(*offset, expected, "layer {layer} index {index}");
                assert_eq!(
                    history.buckets[layer * width + index].offset,
                    expected,
                    "flat bucket layer {layer} index {index}"
                );
                expected += setup.primes[layer][index / heads][index % heads];
            }
            assert_eq!(expected, u64::from(rows[layer]));
        }
        Ok(())
    }

    #[test]
    fn hash_depends_on_prior_tokens_and_the_mask() -> Result<()> {
        let setup = sampled_setup();
        let mut hasher = NgramHistory::new(setup, 8)?;
        let base = hasher.prepare(&[3u32, 5, 7, 9], 0, None)?;
        hasher.reset();
        let prior = hasher.prepare(&[4u32, 5, 7, 9], 0, None)?;
        assert_ne!(base, prior, "a prior token did not change the hashes");
        hasher.reset();
        let masked = hasher.prepare(&[3u32, 5, 7, 9], 0, Some(&[true, false, true, true]))?;
        assert_ne!(base, masked, "an image span did not change the hashes");
        hasher.reset();
        let repeat = hasher.prepare(&[3u32, 5, 7, 9], 0, None)?;
        assert_eq!(base, repeat, "identical inputs produced different hashes");
        assert_eq!(
            base[0].len(),
            4 * 6,
            "hash width differs from (ngram-1)*heads"
        );
        Ok(())
    }

    #[test]
    #[ignore = "publisher setup and RNG fixtures; set F3_HASH, F3_MODEL and F3_RNG"]
    fn hash_record_reproduces_the_publisher_samples() -> Result<()> {
        #[derive(Deserialize)]
        struct MultiplierVector {
            seed: u64,
            bound: u64,
            pool: [u32; 4],
            seed_words: [u64; 4],
            state: String,
            increment: String,
            raw: Vec<u64>,
            bounded: Vec<u64>,
            consumed: usize,
            rejected: usize,
        }
        let rng = PathBuf::from(std::env::var("F3_RNG").context("F3_RNG is not set")?);
        let rng: serde_json::Value = serde_json::from_slice(&std::fs::read(rng)?)?;
        let vectors: Vec<MultiplierVector> = serde_json::from_value(rng["cases"].clone())?;
        ensure!(!vectors.is_empty(), "no multiplier reference vectors");
        let mut rejections = 0;
        for vector in vectors {
            ensure!(vector.bound > 0, "zero reference bound");
            ensure!(
                engram_seed_words(vector.seed) == (vector.pool, vector.seed_words),
                "Engram seed expansion differs for {}",
                vector.seed
            );
            let mut raw = EngramMultiplierStream::new(vector.seed);
            ensure!(
                raw.state == vector.state.parse::<u128>()?
                    && raw.increment == vector.increment.parse::<u128>()?,
                "Engram initial multiplier state differs"
            );
            for word in &vector.raw {
                ensure!(
                    raw.next_word() == *word,
                    "Engram raw multiplier stream differs"
                );
            }
            let mut bounded = EngramMultiplierStream::new(vector.seed);
            for value in &vector.bounded {
                ensure!(
                    bounded.bounded(vector.bound) == *value,
                    "Engram bounded multiplier stream differs"
                );
            }
            let mut consumed = EngramMultiplierStream::new(vector.seed);
            for _ in 0..vector.consumed {
                consumed.next_word();
            }
            ensure!(
                bounded.state == consumed.state
                    && vector.consumed == vector.bounded.len() + vector.rejected,
                "Engram rejected-draw consumption differs"
            );
            rejections += vector.rejected;
        }
        ensure!(
            rejections > 0,
            "multiplier reference did not exercise rejection"
        );
        let path = PathBuf::from(std::env::var("F3_HASH").context("F3_HASH is not set")?);
        let model = PathBuf::from(std::env::var("F3_MODEL").context("F3_MODEL is not set")?);
        let document: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        let setup = EngramHashSetup::read(
            &path,
            document["config_sha256"].as_str().context("config sha")?,
            document["tokenizer_sha256"]
                .as_str()
                .context("tokenizer sha")?,
        )?;
        setup.validate_model(&model)?;
        setup.validate_samples(&model)?;
        let mut derived = EngramHashSetup::derive(&model)?;
        let mut history = NgramHistory::new_for_model(derived.clone(), 40, &model)?;
        for sample in &setup.samples {
            history.reset();
            let hashes = history.prepare(
                &sample.input_ids,
                sample.start_position,
                sample.text_mask.as_deref(),
            )?;
            derived.samples.push(EngramHashSample {
                input_ids: sample.input_ids.clone(),
                start_position: sample.start_position,
                text_mask: sample.text_mask.clone(),
                hashes,
            });
        }
        let observed = serde_json::to_value(&derived)?;
        let expected = serde_json::to_value(&setup)?;
        for (field, value) in expected.as_object().context("setup is not an object")? {
            ensure!(
                observed.get(field) == Some(value),
                "derived Engram field {field} differs"
            );
        }
        derived.validate_samples(&model)?;
        let mut wrong_prime = derived.clone();
        wrong_prime.primes[0][0][0] += 1;
        ensure!(
            wrong_prime != derived
                && wrong_prime.validate_model(&model).is_err()
                && wrong_prime.validate_samples(&model).is_err(),
            "prime+1 control escaped Engram validation"
        );
        let rows = setup.layer_rows()?;
        for sample in &setup.samples {
            for (layer, hashes) in sample.hashes.iter().enumerate() {
                ensure!(
                    hashes.iter().all(|hash| *hash < u64::from(rows[layer])),
                    "sample hash outside the layer {layer} table of {} rows",
                    rows[layer]
                );
            }
        }
        let mut mutant = setup.clone();
        mutant.samples[0].hashes[0][0] ^= 1;
        ensure!(
            mutant.validate_samples(&model).is_err(),
            "a mutated sample escaped validate_samples"
        );
        println!(
            "PASS ENGRAM_DERIVATION exact_fields=true token_map={} multipliers={} primes={} samples={} rejected_draws={rejections} prime_mutant_rejected=true",
            derived.token_map.len(),
            derived.multipliers.iter().map(Vec::len).sum::<usize>(),
            derived
                .primes
                .iter()
                .flat_map(|row| row.iter())
                .map(Vec::len)
                .sum::<usize>(),
            derived.samples.len()
        );
        Ok(())
    }

    #[test]
    fn model_fingerprints_reject_a_wrong_tokenizer() -> Result<()> {
        let mut setup = sampled_setup();
        let model = fingerprint_model_dir(&mut setup);
        setup.validate_model(&model)?;
        let path = model.join("tokenizer.json");
        let mut bytes = std::fs::read(&path)?;
        bytes.push(b' ');
        std::fs::write(&path, bytes)?;
        let error = setup
            .validate_model(&model)
            .expect_err("a changed tokenizer matched the Engram record");
        assert!(
            error.to_string().contains("config/tokenizer fingerprint"),
            "wrong tokenizer error was {error}"
        );
        let _ = std::fs::remove_dir_all(&model);
        Ok(())
    }

    #[test]
    #[ignore = "reads the official shards; set F3_MODEL and F3_FIXTURE"]
    fn official_shards_return_the_recorded_native_bytes() -> Result<()> {
        let model = PathBuf::from(std::env::var("F3_MODEL").context("F3_MODEL is not set")?);
        let fixture = PathBuf::from(std::env::var("F3_FIXTURE").context("F3_FIXTURE is not set")?);
        let document: serde_json::Value =
            serde_json::from_slice(&std::fs::read(fixture.join("fixture.json"))?)?;
        for layer_id in [1u32, 14] {
            let entry = &document["rows"][layer_id.to_string()];
            let rows = entry["table_rows"].as_u64().context("fixture table rows")?;
            let ids: Vec<u64> = entry["row_ids"]
                .as_array()
                .context("fixture row ids")?
                .iter()
                .map(|value| value.as_u64().context("fixture row id"))
                .collect::<Result<Vec<_>>>()?;
            let shard = entry["shard"].as_str().context("fixture shard")?;
            let layout = NativeTableLayout {
                layer_id,
                layer_index: 0,
                rows,
                head_dim: ENGRAM_HEAD_DIM,
                scales: ENGRAM_SCALES,
                weight: NativeTensorLayout {
                    shard: PathBuf::from(shard),
                    offset: entry["weight_offset"].as_u64().context("weight offset")?,
                    bytes: rows * ENGRAM_HEAD_DIM as u64,
                },
                scale: NativeTensorLayout {
                    shard: PathBuf::from(shard),
                    offset: entry["scale_offset"].as_u64().context("scale offset")?,
                    bytes: rows * ENGRAM_SCALES as u64,
                },
            };
            let reader = SpanReader::open(&model.join(shard), true)?;
            let alignment = usize::try_from(reader.alignment).context("alignment")?;
            let mut buffer =
                AlignedBytes::new(DIRECT_SPAN_MAX as usize + 2 * alignment, alignment)?;
            let (native, spans) = layout.read_rows(&reader, &ids, &mut buffer)?;
            let recorded = std::fs::read(fixture.join(format!("native-layer{layer_id}.bin")))?;
            ensure!(
                recorded.len() == ids.len() * ENGRAM_NATIVE_ROW_BYTES,
                "fixture extent differs"
            );
            for (index, bytes) in native.iter().enumerate() {
                ensure!(
                    bytes.as_slice()
                        == &recorded[index * ENGRAM_NATIVE_ROW_BYTES
                            ..(index + 1) * ENGRAM_NATIVE_ROW_BYTES],
                    "official row {} of layer {layer_id} differs from the recorded native bytes",
                    ids[index]
                );
            }
            ensure!(spans <= 2 * ids.len(), "spans exceed the per-row bound");
            eprintln!(
                "layer {layer_id} rows={} spans={spans} alignment={alignment}",
                ids.len()
            );
        }
        Ok(())
    }

    #[test]
    fn native_lfu_evicts_the_oldest_of_equal_frequency() -> Result<()> {
        let mut lfu = NativeLfu::new(2);
        let a = CacheKey { layer: 0, row: 1 };
        let b = CacheKey { layer: 0, row: 2 };
        let c = CacheKey { layer: 0, row: 3 };
        lfu.insert(a, vec![1; ENGRAM_NATIVE_ROW_BYTES])?;
        lfu.insert(b, vec![2; ENGRAM_NATIVE_ROW_BYTES])?;
        lfu.insert(c, vec![3; ENGRAM_NATIVE_ROW_BYTES])?;
        ensure!(
            lfu.get(a)?.is_none() && lfu.get(b)?.is_some() && lfu.get(c)?.is_some(),
            "the LFU did not evict the oldest entry of equal frequency"
        );
        Ok(())
    }

    #[test]
    fn ticket_records_survive_cache_eviction() -> Result<()> {
        let setup = sampled_setup();
        let mut hasher = NgramHistory::new(setup, 8)?;
        let hashes = hasher.prepare(&[3u32, 5, 7, 9], 0, None)?;
        let width = 6;
        let mut records = vec![vec![0u8; 4 * width * ENGRAM_NATIVE_ROW_BYTES]; 2];
        let mut lfu = NativeLfu::new(1);
        for (layer, row_hashes) in hashes.iter().enumerate() {
            for (index, row) in row_hashes.iter().enumerate() {
                let key = CacheKey { layer, row: *row };
                if !lfu.entries.contains_key(&key) {
                    lfu.insert(key, vec![layer as u8 + 1; ENGRAM_NATIVE_ROW_BYTES])?;
                }
                copy_record(&mut records[layer], index, lfu.get(key)?.context("row")?)?;
            }
        }
        let before = records.clone();
        for row in 0..8u64 {
            lfu.insert(
                CacheKey {
                    layer: 0,
                    row: 1000 + row,
                },
                vec![9; ENGRAM_NATIVE_ROW_BYTES],
            )?;
        }
        ensure!(lfu.len() == 1, "LFU capacity differs after eviction");
        ensure!(
            records == before,
            "ticket records changed when the cache evicted a row"
        );
        Ok(())
    }

    #[test]
    fn span_plan_merges_one_aligned_block_and_clamps_the_tail() -> Result<()> {
        let adjacent = [(4096u64, 256u64), (4352, 256), (8192, 256)];
        let spans = plan_spans(&adjacent, 4096, 1 << 20, DIRECT_SPAN_MAX)?;
        assert_eq!(spans.len(), 2);
        assert_eq!((spans[0].begin, spans[0].end), (4096, 8192));
        assert_eq!((spans[0].first, spans[0].last), (0, 2));
        assert_eq!((spans[1].begin, spans[1].end), (8192, 12288));
        assert_eq!((spans[1].first, spans[1].last), (2, 3));
        let dense: Vec<(u64, u64)> = (0..16).map(|index| (index * 256, 256)).collect();
        assert_eq!(plan_spans(&dense, 4096, 1 << 16, DIRECT_SPAN_MAX)?.len(), 1);
        let tail = plan_spans(&[(0u64, 256u64)], 4096, 300, DIRECT_SPAN_MAX)?;
        assert_eq!((tail[0].begin, tail[0].end), (0, 300));
        assert!(plan_spans(&[(0u64, 256u64)], 4096, 200, DIRECT_SPAN_MAX).is_err());
        assert!(plan_spans(&[(0u64, 256u64)], 1000, 1 << 16, DIRECT_SPAN_MAX).is_err());
        Ok(())
    }

    #[test]
    fn is_prime_handles_u64_extremes_and_carmichael_numbers() {
        assert!(!is_prime(0));
        assert!(!is_prime(1));
        assert!(is_prime(2));
        assert!(is_prime(3));
        assert!(!is_prime(4));
        assert!(is_prime(37));
        assert!(!is_prime(14_089));
        assert!(is_prime(1_000_000_007));
        assert!(!is_prime(561));
        assert!(!is_prime(1729));
        assert!(!is_prime(341_550_071_728_321));
        assert!(!is_prime(u64::MAX));
        assert!(is_prime(18_446_744_073_709_551_557));
        assert!(!is_prime(18_446_744_073_709_551_559));
    }

    #[test]
    fn validate_rejects_negative_multiplier_oversized_ngram_and_row_overflow() -> Result<()> {
        let mut neg = hash_setup();
        neg.multipliers[0][1] = -3;
        assert!(
            neg.validate(&neg.config_sha256, &neg.tokenizer_sha256)
                .is_err()
        );

        let mut big_ngram = hash_setup();
        let primes_16 = primes_from(100, 32);
        big_ngram.multipliers = vec![vec![1; MAX_NGRAM + 1], vec![3; MAX_NGRAM + 1]];
        big_ngram.primes = vec![
            (0..MAX_NGRAM).map(|i| vec![primes_16[i]]).collect(),
            (0..MAX_NGRAM)
                .map(|i| vec![primes_16[MAX_NGRAM + i]])
                .collect(),
        ];
        assert!(
            big_ngram
                .validate(&big_ngram.config_sha256, &big_ngram.tokenizer_sha256)
                .is_err()
        );

        let mut overflow = hash_setup();
        overflow.primes[0][0][0] = 18_446_744_073_709_551_557;
        assert!(overflow.offsets().is_err());
        assert!(
            overflow
                .validate(&overflow.config_sha256, &overflow.tokenizer_sha256)
                .is_err()
        );

        let mut empty = hash_setup();
        empty.multipliers.clear();
        assert_eq!(empty.hash_width(), 0);
        Ok(())
    }

    #[test]
    fn ngram_history_prepare_is_atomic_on_bad_token_and_missing_prior() -> Result<()> {
        let mut history = NgramHistory::new(hash_setup(), 8)?;
        history.prepare(&[1, 2], 0, None)?;
        let saved_c = history.compressed.clone();
        let saved_i = history.initialized.clone();
        assert!(history.prepare(&[3, 999, 4], 2, None).is_err());
        assert_eq!(history.compressed, saved_c);
        assert_eq!(history.initialized, saved_i);
        assert!(history.prepare(&[3, 4], 5, None).is_err());
        assert_eq!(history.compressed, saved_c);
        assert_eq!(history.initialized, saved_i);
        history.reset();
        assert!(history.initialized.iter().all(|&v| !v));
        assert!(history.compressed.iter().all(|&v| v == 0));
        Ok(())
    }

    #[test]
    fn validate_samples_handles_empty_and_continuation_samples() -> Result<()> {
        let mut empty_setup = hash_setup();
        let model = fingerprint_model_dir(&mut empty_setup);
        empty_setup.validate_samples(&model)?;
        let mut bad_empty = empty_setup.clone();
        bad_empty.config_sha256 = "0".repeat(64);
        assert!(bad_empty.validate_samples(&model).is_err());

        let mut cont = empty_setup.clone();
        let mut hasher = NgramHistory::new(cont.clone(), 8)?;
        let first = hasher.prepare(&[1, 2, 3], 0, None)?;
        let second = hasher.prepare(&[4, 5], 3, None)?;
        cont.samples = vec![
            EngramHashSample {
                input_ids: vec![1, 2, 3],
                start_position: 0,
                text_mask: None,
                hashes: first,
            },
            EngramHashSample {
                input_ids: vec![4, 5],
                start_position: 3,
                text_mask: None,
                hashes: second,
            },
        ];
        cont.validate_samples(&model)?;
        let _ = std::fs::remove_dir_all(&model);
        Ok(())
    }

    #[test]
    fn history_checkpoint_select_is_monotonic() -> Result<()> {
        let mut history = NgramHistory::new(hash_setup(), 8)?;
        history.prepare(&[1, 2], 0, None)?;
        let mut cp = HistoryCheckpoint::new(4)?;
        cp.save(&history, 2, 4)?;
        history.prepare(&[3, 4, 5, 6], 2, None)?;
        cp.select(&mut history, 2)?;
        assert!(cp.select(&mut history, 3).is_err());
        cp.select(&mut history, 1)?;
        assert!(cp.select(&mut history, 2).is_err());
        Ok(())
    }

    #[test]
    fn manifest_and_record_bounds_reject_corrupt_extents() -> Result<()> {
        let mut manifest = TensorManifest {
            entries: BTreeMap::new(),
            resident_bytes: 0,
        };
        let mut weight = entry(Dtype::F8_E4M3, vec![4, ENGRAM_HEAD_DIM], 0);
        weight.bytes = 128;
        weight.data_offsets = [0, 128];
        manifest
            .entries
            .insert("layers.1.engram.embed.weight".into(), weight);
        manifest.entries.insert(
            "layers.1.engram.embed.scale".into(),
            entry(Dtype::F8_E8M0, vec![4, ENGRAM_SCALES], 2048),
        );
        assert!(
            NativeTableLayout::from_manifest(&manifest, &[1], 0, ENGRAM_HEAD_DIM, ENGRAM_SCALES)
                .is_err()
        );
        assert!(NativeTableLayout::from_manifest(&manifest, &[1], 0, 128, 4).is_err());

        let short = EngramNativeRows {
            generation: 0,
            layer_id: 1,
            start_position: 0,
            rows: 2,
            width: 2,
            text_mask: &[true, true],
            hashes: &[0, 1, 2, 3],
            records: &[0u8; ENGRAM_NATIVE_ROW_BYTES],
        };
        assert!(short.record(0, 0).is_ok());
        assert!(short.record(0, 1).is_err());
        Ok(())
    }

    #[test]
    fn barrett_modulo_matches_exact_division_across_extremes() -> Result<()> {
        let primes = [
            2u64,
            3,
            11,
            251,
            65_537,
            16_000_057,
            (1u64 << 32) + 15,
            (1u64 << 63) + 29,
            18_446_744_073_709_551_557,
        ];
        for p in primes {
            let offset = if p < u64::MAX - 1000 { 1000 } else { 0 };
            let bm = BucketMod::new(p, offset)?;
            let mut xs = vec![0u64, 1, 2, p - 1, p, u64::MAX / 2, u64::MAX - 1, u64::MAX];
            if let Some(p1) = p.checked_add(1) {
                xs.push(p1);
            }
            if let Some(p2) = p.checked_mul(2) {
                xs.push(p2.saturating_sub(1));
                xs.push(p2);
            }
            let mut rng = 0x1234_5678_9abc_def0u64;
            for _ in 0..64 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                xs.push(rng);
            }
            for x in xs {
                assert_eq!(bm.hash(x), offset + (x % p), "p={p} x={x}");
            }
        }
        Ok(())
    }

    #[test]
    fn native_lfu_matches_btreeset_reference_under_randomized_workload() -> Result<()> {
        struct RefLfu {
            cap: usize,
            clock: u64,
            entries: HashMap<CacheKey, (Vec<u8>, u64, u64)>,
            order: BTreeSet<(u64, u64, CacheKey)>,
        }
        impl RefLfu {
            fn new(cap: usize) -> Self {
                Self {
                    cap,
                    clock: 0,
                    entries: HashMap::new(),
                    order: BTreeSet::new(),
                }
            }
            fn touch(&mut self, key: CacheKey) -> bool {
                let Some((_, freq, last)) = self.entries.get_mut(&key) else {
                    return false;
                };
                self.clock += 1;
                self.order.remove(&(*freq, *last, key));
                *freq = freq.saturating_add(1);
                *last = self.clock;
                self.order.insert((*freq, *last, key));
                true
            }
            fn get(&mut self, key: CacheKey) -> Option<&[u8]> {
                if !self.touch(key) {
                    return None;
                }
                self.entries.get(&key).map(|(v, _, _)| v.as_slice())
            }
            fn insert(&mut self, key: CacheKey, val: Vec<u8>) {
                if self.entries.contains_key(&key) {
                    self.touch(key);
                    return;
                }
                if self.cap == 0 {
                    return;
                }
                while self.entries.len() >= self.cap {
                    let victim = *self.order.iter().next().expect("nonempty");
                    self.order.remove(&victim);
                    self.entries.remove(&victim.2);
                }
                self.clock += 1;
                self.order.insert((1, self.clock, key));
                self.entries.insert(key, (val, 1, self.clock));
            }
        }

        for cap in [0usize, 1, 2, 7, 32] {
            let mut fast = NativeLfu::new(cap);
            let mut reference = RefLfu::new(cap);
            let mut state = 0xdead_beef_cafe_0001u64 ^ (cap as u64);
            for step in 0..2000u64 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let key = CacheKey {
                    layer: (state as usize) & 1,
                    row: (state >> 4) % 48,
                };
                if (state >> 16) & 3 != 0 {
                    let a = fast.get(key)?.map(<[u8]>::to_vec);
                    let b = reference.get(key).map(<[u8]>::to_vec);
                    assert_eq!(a, b, "cap={cap} step={step} get mismatch");
                } else {
                    let payload = vec![((step ^ key.row) & 0xff) as u8; ENGRAM_NATIVE_ROW_BYTES];
                    fast.insert_slice(key, &payload)?;
                    reference.insert(key, payload);
                }
                assert_eq!(fast.len(), reference.entries.len(), "cap={cap} step={step}");
            }
        }
        Ok(())
    }

    #[test]
    fn normalize_ascii_matches_tokenizers_normalizer() -> Result<()> {
        use tokenizers::{NormalizedString, Normalizer};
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
        let mut cases: Vec<String> = vec![
            "".into(),
            " ".into(),
            "   \t\r\n  ".into(),
            "  Hello \t WORLD\n ".into(),
            "FooBar123!@#".into(),
            "\tA  B\r\nC ".into(),
        ];
        for b in 0u8..128 {
            if b != 0x0b && b != 0x0c {
                cases.push((b as char).to_string());
            }
        }
        for case in &cases {
            let mut expected = NormalizedString::from(case.as_str());
            normalizer
                .normalize(&mut expected)
                .map_err(|e| anyhow::anyhow!("normalize: {e}"))?;
            assert_eq!(normalize_ascii(case), expected.get(), "case={case:?}");
        }
        Ok(())
    }

    #[test]
    fn service_prepare_single_row_rollback_and_ragged_setup() -> Result<()> {
        let mut ragged_mult = hash_setup();
        ragged_mult.multipliers[1].pop();
        assert!(NgramHistory::new(ragged_mult, 4).is_err());
        let mut ragged_ngram = hash_setup();
        ragged_ngram.primes[1].pop();
        assert!(NgramHistory::new(ragged_ngram, 4).is_err());
        let mut ragged_heads = hash_setup();
        ragged_heads.primes[1][0].pop();
        assert!(NgramHistory::new(ragged_heads, 4).is_err());

        let root = std::env::temp_dir().join(format!(
            "flyingfish-engram-single-{}-{:?}",
            std::process::id(),
            std::time::SystemTime::now()
        ));
        std::fs::create_dir_all(&root)?;
        let result = (|| -> Result<()> {
            std::fs::write(root.join("config.json"), b"engram config")?;
            std::fs::write(root.join("tokenizer.json"), b"engram tokenizer")?;
            let mut setup = hash_setup();
            (setup.config_sha256, setup.tokenizer_sha256) =
                EngramHashSetup::model_fingerprints(&root)?;
            let layer_rows = setup.layer_rows()?;
            let ids = [1u32, 2, 3, 4];
            let mut hasher = NgramHistory::new(setup.clone(), ids.len())?;
            let selected = hasher.prepare(&ids, 0, None)?;
            let selected: Vec<BTreeSet<u64>> = selected
                .iter()
                .map(|rows| rows.iter().copied().chain([0]).collect())
                .collect();
            let mut manifest = TensorManifest {
                entries: BTreeMap::new(),
                resident_bytes: 0,
            };
            let mut expected = BTreeMap::new();
            for (layer_index, layer_id) in [1u32, 14].into_iter().enumerate() {
                let name = format!("engram-{layer_id}.bin");
                let path = root.join(&name);
                let file = File::create(&path)?;
                let alignment = SpanReader::open(&path, false)?.alignment;
                let rows = u64::from(layer_rows[layer_index]);
                let weight_base = alignment - 8;
                let scale_base =
                    (alignment + rows * ENGRAM_HEAD_DIM as u64).div_ceil(alignment) * alignment;
                let file_len = scale_base + rows * ENGRAM_SCALES as u64 + alignment;
                file.set_len(file_len)?;
                for row in selected[layer_index].iter().copied() {
                    let native = native_record(row, layer_index as u8);
                    file.write_all_at(
                        &native[..ENGRAM_HEAD_DIM],
                        alignment + row * ENGRAM_HEAD_DIM as u64,
                    )?;
                    file.write_all_at(
                        &native[ENGRAM_HEAD_DIM..],
                        scale_base + row * ENGRAM_SCALES as u64,
                    )?;
                    expected.insert((layer_index, u32::try_from(row)?), native);
                }
                let mut weight = entry(
                    Dtype::F8_E4M3,
                    vec![rows as usize, ENGRAM_HEAD_DIM],
                    weight_base,
                );
                weight.shard = name.clone();
                let mut scale = entry(
                    Dtype::F8_E8M0,
                    vec![rows as usize, ENGRAM_SCALES],
                    scale_base - 8,
                );
                scale.shard = name;
                manifest
                    .entries
                    .insert(format!("layers.{layer_id}.engram.embed.weight"), weight);
                manifest
                    .entries
                    .insert(format!("layers.{layer_id}.engram.embed.scale"), scale);
            }
            let capacity: usize = layer_rows.iter().map(|rows| *rows as usize).sum();
            let mut service =
                EngramService::open_with_direct(&root, &manifest, setup, capacity, 4, false)?;
            let (single_cold, cold_report) = service.prepare(&ids[..1], 0, None)?;
            ensure!(
                cold_report.rows == 1 && cold_report.misses > 0 && cold_report.cache_hits == 0,
                "single-row cold prepare did not record misses: {cold_report:?}"
            );
            for (layer_index, layer_id) in [(0usize, 1u32), (1, 14)] {
                let rows = single_cold.take(layer_id)?;
                for column in 0..rows.width {
                    let hash = rows.hashes[column];
                    ensure!(
                        rows.record(0, column)? == expected[&(layer_index, hash as u32)].as_slice(),
                        "single-row cold prepare mismatch on layer {layer_id}"
                    );
                }
            }
            let (single_warm, warm_report) = service.prepare(&ids[..1], 0, None)?;
            ensure!(
                warm_report.rows == 1
                    && warm_report.misses == 0
                    && warm_report.cache_hits == warm_report.unique_table_rows
                    && warm_report.direct_row_reads == 0,
                "single-row warm prepare did not hit cache: {warm_report:?}"
            );
            for (layer_index, layer_id) in [(0usize, 1u32), (1, 14)] {
                let rows = single_warm.take(layer_id)?;
                for column in 0..rows.width {
                    let hash = rows.hashes[column];
                    ensure!(
                        rows.record(0, column)? == expected[&(layer_index, hash as u32)].as_slice(),
                        "single-row warm prepare mismatch on layer {layer_id}"
                    );
                }
            }
            service.cache = NativeLfu::new(capacity);
            let saved_compressed = service.history.compressed.clone();
            let saved_initialized = service.history.initialized.clone();
            let saved_high_water = service.history.high_water;
            let saved_rows = service.tables[0].rows;
            service.tables[0].rows = 0;
            ensure!(
                service.prepare(&ids[1..], 1, None).is_err(),
                "forced table bounds failure must fail prepare"
            );
            service.tables[0].rows = saved_rows;
            ensure!(
                service.history.compressed == saved_compressed
                    && service.history.initialized == saved_initialized
                    && service.history.high_water == saved_high_water,
                "failed prepare did not roll back history state"
            );
            Ok(())
        })();
        std::fs::remove_dir_all(&root)?;
        result
    }
}
