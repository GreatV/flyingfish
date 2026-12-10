//! Pure identity, coverage, and receipts for exact Qwen3.8 prefix snapshots; CPU-only.

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};

use crate::model_spec::Architecture;
use crate::model_spec::Mixer;
use crate::model_spec::ModelSpec;
use crate::plan::op_contract::GdnSpec;

pub const SCHEMA: &str = "qwen38-prefix-state-e1-v1";

pub fn sha256(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    encode_hex(&h.finalize())
}

fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[usize::from(b >> 4)] as char);
        out.push(HEX[usize::from(b & 15)] as char);
    }
    out
}

fn is_sha256_hex(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

struct Sha256Writer(Sha256);

impl Write for Sha256Writer {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn sha256_canonical<T: Serialize>(value: &T) -> Result<String> {
    let mut writer = Sha256Writer(Sha256::new());
    serde_json::to_writer(&mut writer, value)?;
    Ok(encode_hex(&writer.0.finalize()))
}

fn sha256_pair(left: &str, right: &str) -> String {
    let mut h = Sha256::new();
    h.update(left.as_bytes());
    h.update(right.as_bytes());
    encode_hex(&h.finalize())
}

fn hash_token_ids(prefix_ids: &[u32]) -> String {
    let mut h = Sha256::new();
    let mut buf = [0u8; 4096];
    for chunk in prefix_ids.chunks(buf.len() / 4) {
        for (slot, &token) in buf.as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
            *slot = token.to_le_bytes();
        }
        h.update(&buf[..chunk.len() * 4]);
    }
    encode_hex(&h.finalize())
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct PrefixIdentity {
    pub schema: String,
    pub model_id: String,
    pub model_revision: String,
    pub tokenizer: String,
    pub model_spec_sha256: String,
    pub hashed_weight_bytes: usize,
    pub attention_kv_dtype: String,
    pub gdn_dtype: String,
    pub layer_layout: String,
    pub rope: String,
    pub tensor_semantics: PrefixTensorSemantics,
}

pub fn validate_transfer_bytes(bytes: usize) -> Result<()> {
    ensure!(bytes > 0, "prefix transfer bytes must be nonzero");
    ensure!(
        bytes.is_multiple_of(16),
        "prefix transfer bytes must be 16-byte aligned"
    );
    Ok(())
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PrefixLogitsCache {
    valid: bool,
}

impl PrefixLogitsCache {
    pub fn mark_valid(&mut self) {
        self.valid = true;
    }

    pub fn invalidate(&mut self) {
        self.valid = false;
    }

    pub fn read(&self) -> Result<()> {
        ensure!(
            self.valid,
            "decode logits are invalid after prefix restore; run one step or prefill first"
        );
        Ok(())
    }
}

pub(crate) fn file_sha256(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path)
        .with_context(|| format!("open identity file {}", path.display()))?;
    let mut h = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let count = file
            .read(&mut buffer)
            .with_context(|| format!("read identity file {}", path.display()))?;
        if count == 0 {
            break;
        }
        h.update(&buffer[..count]);
    }
    Ok(encode_hex(&h.finalize()))
}

impl PrefixIdentity {
    pub fn new(
        model_id: impl Into<String>,
        model_revision: impl Into<String>,
        tokenizer: impl Into<String>,
        rope: impl Into<String>,
        spec: &ModelSpec,
    ) -> Result<Self> {
        ensure!(
            spec.architecture == Architecture::Qwen35Text,
            "prefix snapshots require Qwen3.8"
        );
        Ok(Self {
            schema: SCHEMA.into(),
            model_id: model_id.into(),
            model_revision: model_revision.into(),
            tokenizer: tokenizer.into(),
            model_spec_sha256: sha256_canonical(spec)?,
            hashed_weight_bytes: 0,
            attention_kv_dtype: "BF16".into(),
            gdn_dtype: "F32".into(),
            layer_layout: "layer-major natural engine layout".into(),
            rope: rope.into(),
            tensor_semantics: PrefixTensorSemantics::default(),
        })
    }

    /// Builds identity from the SHA-256 computed while the upload bytes were read; never re-reads weight files.
    pub fn from_prefix_cache(
        dir: &Path,
        rope: &str,
        spec: &ModelSpec,
        upload_content_sha256: &str,
        upload_hashed_bytes: usize,
    ) -> Result<Self> {
        let config = dir.join("config.json");
        let index = dir.join("model.safetensors.index.json");
        let tokenizer_json = dir.join("tokenizer.json");
        let tokenizer_config = dir.join("tokenizer_config.json");
        let config_sha = file_sha256(&config)?;
        let index_sha = if index.is_file() {
            file_sha256(&index)?
        } else {
            "single-file-model.safetensors".to_owned()
        };
        for path in [&tokenizer_json, &tokenizer_config] {
            ensure!(
                path.is_file(),
                "prefix-cache identity requires {}",
                path.display()
            );
        }
        let mut tokenizer = Sha256::new();
        for path in [tokenizer_json, tokenizer_config] {
            let digest = file_sha256(&path)?;
            tokenizer.update(
                path.file_name()
                    .and_then(std::ffi::OsStr::to_str)
                    .unwrap_or(""),
            );
            tokenizer.update([0]);
            tokenizer.update(digest.as_bytes());
            tokenizer.update([0]);
        }
        let mut revision = Sha256::new();
        for (name, digest) in [
            ("config.json", config_sha.clone()),
            ("model.safetensors.index.json", index_sha),
            ("uploaded-tensor-bytes", upload_content_sha256.to_owned()),
        ] {
            revision.update(name.as_bytes());
            revision.update([0]);
            revision.update(digest.as_bytes());
            revision.update([0]);
        }
        let identity = Self::new(
            format!("config-sha256:{config_sha}"),
            format!("uploaded-bytes-sha256:{:x}", revision.finalize()),
            format!("tokenizer-sha256:{:x}", tokenizer.finalize()),
            rope,
            spec,
        )?;
        ensure!(
            upload_hashed_bytes > 0 && identity.hashed_weight_bytes == 0,
            "invalid prefix-cache upload byte accounting"
        );
        Ok(Self {
            hashed_weight_bytes: upload_hashed_bytes,
            ..identity
        })
    }

    fn validate(&self) -> Result<()> {
        ensure!(!self.model_id.is_empty(), "prefix model id is empty");
        ensure!(
            !self.model_revision.is_empty(),
            "prefix model revision is empty"
        );
        ensure!(!self.tokenizer.is_empty(), "prefix tokenizer is empty");
        ensure!(!self.rope.is_empty(), "prefix rope context is empty");
        ensure!(self.schema == SCHEMA, "prefix schema mismatch");
        ensure!(
            is_sha256_hex(&self.model_spec_sha256),
            "prefix model spec SHA-256 is invalid"
        );
        ensure!(
            self.layer_layout == "layer-major natural engine layout",
            "prefix layer layout mismatch"
        );
        ensure!(
            crate::generate::kv::KvFormat::from_tag(&self.attention_kv_dtype).is_ok()
                && self.gdn_dtype == "F32",
            "prefix dtype identity mismatch"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct PrefixTensorSemantics {
    pub attention_k: String,
    pub attention_v: String,
    pub gdn_s: String,
    pub gdn_history: String,
}

impl Default for PrefixTensorSemantics {
    fn default() -> Self {
        Self {
            attention_k: "post-q/k RMSNorm + RoPE".into(),
            attention_v: "attention output projection input state".into(),
            gdn_s: "recurrent state at exact prefix boundary".into(),
            gdn_history: "causal-conv history oldest-to-newest at exact prefix boundary".into(),
        }
    }
}

impl PrefixTensorSemantics {
    fn validated(&self) -> Result<()> {
        ensure!(
            self.attention_k == "post-q/k RMSNorm + RoPE"
                && self.attention_v == "attention output projection input state"
                && self.gdn_s == "recurrent state at exact prefix boundary"
                && self.gdn_history
                    == "causal-conv history oldest-to-newest at exact prefix boundary",
            "prefix tensor semantics mismatch"
        );
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefixRecordKind {
    AttentionKvBlock,
    GdnS,
    GdnHistory,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct PrefixRecordKey {
    pub identity: PrefixIdentity,
    pub kind: PrefixRecordKind,
    pub layer: usize,
    pub token_start: usize,
    pub token_end: usize,
    pub valid_tokens: usize,
    pub axes: Vec<String>,
    pub payload_axes: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct PrefixRecordReceipt {
    pub key: PrefixRecordKey,
    pub key_sha256: String,
    pub bytes: usize,
    pub sha256: String,
    pub file: String,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct PrefixBoundary {
    pub prefix_tokens: usize,
    pub last_token: u32,
    pub last_input_kind: PrefixLastInputKind,
    pub pending_next_token: u32,
    pub token_ids_sha256: String,
    pub rope_context_sha256: String,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefixLastInputKind {
    PrefillChunk,
    DecodeToken,
}

impl PrefixBoundary {
    fn validate(&self) -> Result<()> {
        ensure!(self.last_token < u32::MAX, "invalid last token");
        ensure!(
            is_sha256_hex(&self.token_ids_sha256),
            "prefix token_ids SHA-256 is invalid"
        );
        ensure!(
            is_sha256_hex(&self.rope_context_sha256),
            "prefix rope context SHA-256 is invalid"
        );
        Ok(())
    }
}

fn compute_state_root(
    capacity: usize,
    block_tokens: usize,
    boundary: &PrefixBoundary,
    attention_merkle_root: &str,
    gdn_boundary_root: &str,
) -> String {
    let combined = merkle(&[
        sha256(attention_merkle_root.as_bytes()),
        sha256(gdn_boundary_root.as_bytes()),
    ]);
    let mut writer = Sha256Writer(Sha256::new());
    let _ = write!(
        writer,
        "capacity={capacity};block={block_tokens};prefix={};last_token={};token_ids={};last_input={};rope={};pending={};root={combined}",
        boundary.prefix_tokens,
        boundary.last_token,
        boundary.token_ids_sha256,
        last_input_tag(boundary.last_input_kind),
        boundary.rope_context_sha256,
        boundary.pending_next_token,
    );
    encode_hex(&writer.0.finalize())
}

fn last_input_tag(kind: PrefixLastInputKind) -> &'static str {
    match kind {
        PrefixLastInputKind::PrefillChunk => "prefill_chunk",
        PrefixLastInputKind::DecodeToken => "decode_token",
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct PrefixManifest {
    pub identity: PrefixIdentity,
    pub capacity: usize,
    pub block_tokens: usize,
    pub boundary: PrefixBoundary,
    pub attention_layer_count: usize,
    pub gdn_layer_count: usize,
    pub attention_merkle_root: String,
    pub gdn_boundary_root: String,
    pub state_root: String,
    pub total_state_bytes: usize,
    pub records: Vec<PrefixRecordReceipt>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct PrefixSaveReceipt {
    pub prefix_tokens: usize,
    pub state_root: String,
    pub total_state_bytes: usize,
    pub transfer_bytes: usize,
    pub identity_load_ms: f64,
    pub identity_hashed_bytes: usize,
    pub wall_ms: f64,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct PrefixRestoreReceipt {
    pub prefix_tokens: usize,
    pub state_root: String,
    pub total_state_bytes: usize,
    pub transfer_bytes: usize,
    pub identity_load_ms: f64,
    pub identity_hashed_bytes: usize,
    pub wall_ms: f64,
}

#[derive(Clone, Debug)]
pub struct PrefixGeometry {
    pub kv_format: crate::generate::kv::KvFormat,
    pub capacity: usize,
    pub prefix_tokens: usize,
    pub block_tokens: usize,
    pub attention_layers: Vec<usize>,
    pub gdn_layers: Vec<usize>,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub gdn_s_bytes: usize,
    pub gdn_history_bytes: usize,
    identity: PrefixIdentity,
    expected: BTreeMap<PrefixDescriptor, PrefixRecordKey>,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Ord, PartialEq, PartialOrd, Serialize)]
struct PrefixDescriptor {
    kind: PrefixRecordKind,
    layer: usize,
    block: usize,
}

impl PrefixGeometry {
    pub fn new(
        spec: &ModelSpec,
        capacity: usize,
        prefix_tokens: usize,
        block_tokens: usize,
        identity: &PrefixIdentity,
    ) -> Result<Self> {
        identity.validate()?;
        identity.tensor_semantics.validated()?;
        ensure!(
            spec.architecture == Architecture::Qwen35Text,
            "prefix geometry requires Qwen3.8"
        );
        ensure!(
            capacity > 0 && capacity <= spec.max_position as usize,
            "invalid prefix capacity"
        );
        ensure!(
            prefix_tokens > 0 && prefix_tokens < capacity,
            "prefix must leave a slot for the pending decode token"
        );
        ensure!(block_tokens > 0, "prefix block must be nonempty");
        let kv_format = crate::generate::kv::KvFormat::from_tag(&identity.attention_kv_dtype)?;
        ensure!(
            kv_format == crate::generate::kv::KvFormat::Bf16
                || block_tokens.is_multiple_of(crate::generate::kv::GROUP_TOKENS),
            "compact KV prefix block must be a multiple of {}",
            crate::generate::kv::GROUP_TOKENS
        );
        let kv_heads = spec.kv_heads as usize;
        let head_dim = spec.head_dim as usize;
        kv_format.layout(capacity, kv_heads, head_dim)?;
        let gdn = GdnSpec::from_model(spec)?;
        let s_bytes = gdn.state_bytes()?;
        let history_bytes = gdn.history_bytes()?;
        let mut attention = Vec::new();
        let mut gdn_layers = Vec::new();
        let mut attention_indices = BTreeSet::new();
        let mut gdn_indices = BTreeSet::new();
        for (physical, layer) in spec.layers.iter().enumerate() {
            match layer.mixer {
                Mixer::FullAttention => {
                    ensure!(
                        attention_indices.insert(layer.state_index as usize),
                        "duplicate full-attention state index"
                    );
                    attention.push(physical);
                }
                Mixer::Gdn => {
                    ensure!(
                        gdn_indices.insert(layer.state_index as usize),
                        "duplicate GDN state index"
                    );
                    gdn_layers.push(physical);
                }
            }
        }
        ensure!(!attention.is_empty(), "prefix has no attention layers");
        ensure!(!gdn_layers.is_empty(), "prefix has no GDN layers");
        ensure!(
            attention_indices == (0..attention.len()).collect::<BTreeSet<_>>(),
            "non-contiguous attention state mapping"
        );
        ensure!(
            gdn_indices == (0..gdn_layers.len()).collect::<BTreeSet<_>>(),
            "non-contiguous GDN state mapping"
        );
        let mut expected = BTreeMap::new();
        for &layer in &attention {
            for block in 0..prefix_tokens.div_ceil(block_tokens) {
                let start = block * block_tokens;
                let end = prefix_tokens.min(start + block_tokens);
                let key = PrefixRecordKey {
                    identity: identity.clone(),
                    kind: PrefixRecordKind::AttentionKvBlock,
                    layer,
                    token_start: start,
                    token_end: end,
                    valid_tokens: end - start,
                    axes: vec!["kv_head".into(), "token_in_block".into(), "channel".into()],
                    payload_axes: if kv_format == crate::generate::kv::KvFormat::Bf16 {
                        vec!["K".into(), "V".into()]
                    } else {
                        [
                            "K_u8",
                            "V_u8",
                            "K_stats_f32",
                            "V_stats_f32",
                            "K_live_bf16",
                            "V_live_bf16",
                        ]
                        .map(str::to_owned)
                        .to_vec()
                    },
                };
                expected.insert(
                    PrefixDescriptor {
                        kind: PrefixRecordKind::AttentionKvBlock,
                        layer,
                        block,
                    },
                    key,
                );
            }
        }
        for &layer in &gdn_layers {
            let s = PrefixRecordKey {
                identity: identity.clone(),
                kind: PrefixRecordKind::GdnS,
                layer,
                token_start: prefix_tokens,
                token_end: prefix_tokens,
                valid_tokens: 0,
                axes: vec!["head".into(), "key".into(), "value".into()],
                payload_axes: vec!["F32".into()],
            };
            let history = PrefixRecordKey {
                identity: identity.clone(),
                kind: PrefixRecordKind::GdnHistory,
                layer,
                token_start: prefix_tokens,
                token_end: prefix_tokens,
                valid_tokens: 0,
                axes: vec!["channel".into(), "oldest_to_newest".into()],
                payload_axes: vec!["F32".into()],
            };
            expected.insert(
                PrefixDescriptor {
                    kind: PrefixRecordKind::GdnS,
                    layer,
                    block: 0,
                },
                s,
            );
            expected.insert(
                PrefixDescriptor {
                    kind: PrefixRecordKind::GdnHistory,
                    layer,
                    block: 0,
                },
                history,
            );
        }
        Ok(Self {
            kv_format,
            capacity,
            prefix_tokens,
            block_tokens,
            attention_layers: attention,
            gdn_layers,
            kv_heads,
            head_dim,
            gdn_s_bytes: usize::try_from(s_bytes)?,
            gdn_history_bytes: usize::try_from(history_bytes)?,
            identity: identity.clone(),
            expected,
        })
    }

    pub fn attention_block_bytes(&self, valid_tokens: usize) -> Result<usize> {
        ensure!(
            self.kv_format == crate::generate::kv::KvFormat::Bf16,
            "compact KV block bytes depend on block start; use attention_block_bytes_at"
        );
        self.attention_block_bytes_at(0, valid_tokens)
    }
    pub fn attention_block_bytes_at(&self, start: usize, valid_tokens: usize) -> Result<usize> {
        ensure!(valid_tokens > 0 && valid_tokens <= self.block_tokens);
        self.kv_format.block_bytes(
            start,
            valid_tokens,
            self.prefix_tokens,
            self.kv_heads,
            self.head_dim,
        )
    }

    fn descriptor_bytes(&self, descriptor: PrefixDescriptor) -> Result<usize> {
        match descriptor.kind {
            PrefixRecordKind::AttentionKvBlock => {
                let valid = self
                    .prefix_tokens
                    .checked_sub(descriptor.block * self.block_tokens)
                    .context("bad attention block")?
                    .min(self.block_tokens);
                self.attention_block_bytes_at(descriptor.block * self.block_tokens, valid)
            }
            PrefixRecordKind::GdnS => Ok(self.gdn_s_bytes),
            PrefixRecordKind::GdnHistory => Ok(self.gdn_history_bytes),
        }
    }

    pub fn total_state_bytes(&self) -> Result<usize> {
        self.expected.keys().try_fold(0usize, |sum, descriptor| {
            sum.checked_add(self.descriptor_bytes(*descriptor)?)
                .context("prefix state byte overflow")
        })
    }

    pub fn verify_manifest(&self, manifest: &PrefixManifest) -> Result<()> {
        ensure!(
            manifest.identity == self.identity,
            "prefix manifest identity mismatch"
        );
        ensure!(
            manifest.capacity == self.capacity
                && manifest.block_tokens == self.block_tokens
                && manifest.boundary.prefix_tokens == self.prefix_tokens
                && manifest.attention_layer_count == self.attention_layers.len()
                && manifest.gdn_layer_count == self.gdn_layers.len(),
            "prefix manifest geometry mismatch"
        );
        ensure!(
            manifest.records.len() == self.expected.len(),
            "prefix manifest coverage mismatch"
        );
        let mut expected = BTreeMap::new();
        for (&descriptor, key) in &self.expected {
            let key_sha = sha256_canonical(key)?;
            let bytes = self.descriptor_bytes(descriptor)?;
            expected.insert(key_sha, (descriptor, key, bytes));
        }
        let mut seen = BTreeSet::new();
        let mut total = 0usize;
        for receipt in &manifest.records {
            ensure!(
                seen.insert(receipt.key_sha256.as_str()),
                "duplicate prefix receipt in manifest"
            );
            let &(descriptor, expected_key, expected_bytes) = expected
                .get(&receipt.key_sha256)
                .context("prefix manifest contains an unknown record")?;
            ensure!(
                receipt.key == *expected_key,
                "prefix manifest record key mismatch for {}",
                receipt.key_sha256
            );
            ensure!(
                receipt.file == record_path(descriptor.kind, descriptor.layer, descriptor.block),
                "prefix receipt path mismatch for {}",
                receipt.key_sha256
            );
            ensure!(
                receipt.bytes == expected_bytes,
                "prefix receipt byte extent mismatch for {}",
                receipt.key_sha256
            );
            total = total
                .checked_add(receipt.bytes)
                .context("prefix state byte overflow")?;
        }
        ensure!(
            seen.len() == expected.len(),
            "prefix manifest coverage mismatch"
        );
        ensure!(
            manifest.total_state_bytes == total,
            "prefix manifest byte total mismatch"
        );
        Ok(())
    }
}

fn record_path(kind: PrefixRecordKind, layer: usize, block: usize) -> String {
    match kind {
        PrefixRecordKind::AttentionKvBlock => {
            format!("attention/L{layer:02}/B{block:05}.bin")
        }
        PrefixRecordKind::GdnS => format!("gdn/L{layer:02}/S.f32"),
        PrefixRecordKind::GdnHistory => format!("gdn/L{layer:02}/history.f32"),
    }
}

#[derive(Debug)]
pub struct PrefixBuilder {
    pub geometry: PrefixGeometry,
    boundary: PrefixBoundary,
    records: BTreeMap<String, (PrefixRecordReceipt, Vec<u8>)>,
}

impl PrefixBuilder {
    pub fn new(geometry: PrefixGeometry, boundary: PrefixBoundary) -> Result<Self> {
        geometry.identity_check()?;
        boundary.validate()?;
        ensure!(
            boundary.prefix_tokens == geometry.prefix_tokens,
            "boundary/geometry prefix mismatch"
        );
        Ok(Self {
            geometry,
            boundary,
            records: BTreeMap::new(),
        })
    }

    pub fn add(
        &mut self,
        kind: PrefixRecordKind,
        layer: usize,
        block: usize,
        bytes: Vec<u8>,
    ) -> Result<()> {
        let descriptor = PrefixDescriptor { kind, layer, block };
        let key = self
            .geometry
            .expected
            .get(&descriptor)
            .cloned()
            .with_context(|| format!("unexpected prefix record {descriptor:?}"))?;
        let expected_bytes = self.geometry.descriptor_bytes(descriptor)?;
        ensure!(
            bytes.len() == expected_bytes,
            "prefix record byte count mismatch: got {}, expected {expected_bytes}",
            bytes.len()
        );
        let key_sha = sha256_canonical(&key)?;
        ensure!(
            self.records
                .insert(
                    key_sha.clone(),
                    (
                        PrefixRecordReceipt {
                            key,
                            key_sha256: key_sha,
                            bytes: bytes.len(),
                            sha256: sha256(&bytes),
                            file: record_path(kind, layer, block),
                        },
                        bytes,
                    ),
                )
                .is_none(),
            "duplicate prefix record"
        );
        Ok(())
    }

    pub fn finish(self) -> Result<PrefixSnapshot> {
        ensure!(
            self.records.len() == self.geometry.expected.len(),
            "prefix coverage mismatch: got {} records, expected {}",
            self.records.len(),
            self.geometry.expected.len()
        );
        let mut records = Vec::with_capacity(self.records.len());
        let mut payloads = Vec::with_capacity(self.records.len());
        let mut attention_hashes = Vec::new();
        let mut gdn_hashes = Vec::new();
        let mut total = 0usize;
        for (_, (receipt, payload)) in self.records {
            total = total
                .checked_add(payload.len())
                .context("prefix state byte overflow")?;
            let leaf = sha256_pair(&receipt.key_sha256, &receipt.sha256);
            match receipt.key.kind {
                PrefixRecordKind::AttentionKvBlock => attention_hashes.push(leaf),
                PrefixRecordKind::GdnS | PrefixRecordKind::GdnHistory => gdn_hashes.push(leaf),
            }
            records.push(receipt);
            payloads.push(payload);
        }
        let attention_root = merkle(&attention_hashes);
        let gdn_root = merkle(&gdn_hashes);
        let state_root = compute_state_root(
            self.geometry.capacity,
            self.geometry.block_tokens,
            &self.boundary,
            &attention_root,
            &gdn_root,
        );
        let manifest = PrefixManifest {
            identity: self.geometry.identity,
            capacity: self.geometry.capacity,
            block_tokens: self.geometry.block_tokens,
            boundary: self.boundary,
            attention_layer_count: self.geometry.attention_layers.len(),
            gdn_layer_count: self.geometry.gdn_layers.len(),
            attention_merkle_root: attention_root,
            gdn_boundary_root: gdn_root,
            state_root,
            total_state_bytes: total,
            records,
        };
        Ok(PrefixSnapshot { manifest, payloads })
    }
}

fn merkle(leaves: &[String]) -> String {
    let mut level = leaves.to_vec();
    if level.is_empty() {
        return sha256(b"empty");
    }
    while level.len() > 1 {
        if level.len() & 1 == 1 {
            let last = level.last().cloned().expect("nonempty");
            level.push(last);
        }
        level = level
            .chunks(2)
            .map(|pair| sha256_pair(&pair[0], &pair[1]))
            .collect();
    }
    level[0].clone()
}

#[derive(Clone, Debug)]
pub struct PrefixSnapshot {
    pub manifest: PrefixManifest,
    payloads: Vec<Vec<u8>>,
}

fn validate_manifest(manifest: &PrefixManifest) -> Result<()> {
    manifest.identity.validate()?;
    manifest.identity.tensor_semantics.validated()?;
    manifest.boundary.validate()?;
    ensure!(!manifest.records.is_empty(), "empty prefix snapshot");
    ensure!(
        manifest.block_tokens > 0,
        "prefix snapshot block must be nonempty"
    );
    ensure!(
        manifest.attention_layer_count > 0 && manifest.gdn_layer_count > 0,
        "prefix snapshot layer counts must be nonzero"
    );
    let kv_format = crate::generate::kv::KvFormat::from_tag(&manifest.identity.attention_kv_dtype)?;
    ensure!(
        kv_format == crate::generate::kv::KvFormat::Bf16
            || manifest
                .block_tokens
                .is_multiple_of(crate::generate::kv::GROUP_TOKENS),
        "compact prefix block_tokens {} must be a multiple of {}",
        manifest.block_tokens,
        crate::generate::kv::GROUP_TOKENS
    );
    ensure!(
        manifest.boundary.prefix_tokens > 0 && manifest.boundary.prefix_tokens < manifest.capacity,
        "prefix snapshot must leave a slot for the pending decode token"
    );
    let mut seen_keys = BTreeSet::new();
    let mut seen_files = BTreeSet::new();
    let mut attention_layer_blocks = std::collections::BTreeMap::<usize, usize>::new();
    let mut gdn_s_layers = BTreeSet::new();
    let mut gdn_history_layers = BTreeSet::new();
    let mut total = 0usize;
    for receipt in &manifest.records {
        ensure!(
            seen_keys.insert(receipt.key_sha256.as_str()),
            "duplicate prefix receipt"
        );
        ensure!(
            seen_files.insert(receipt.file.as_str()),
            "duplicate prefix receipt file path"
        );
        ensure!(
            receipt.key.identity == manifest.identity,
            "prefix record identity differs from manifest"
        );
        let block = match receipt.key.kind {
            PrefixRecordKind::AttentionKvBlock => {
                ensure!(
                    receipt
                        .key
                        .token_start
                        .is_multiple_of(manifest.block_tokens),
                    "unaligned prefix attention block start"
                );
                let expected_end = manifest.boundary.prefix_tokens.min(
                    receipt
                        .key
                        .token_start
                        .saturating_add(manifest.block_tokens),
                );
                ensure!(
                    receipt.key.token_start < manifest.boundary.prefix_tokens
                        && receipt.key.token_end == expected_end,
                    "prefix attention block token range out of bounds"
                );
                ensure!(
                    receipt.key.valid_tokens == receipt.key.token_end - receipt.key.token_start
                        && receipt.key.valid_tokens <= manifest.block_tokens,
                    "prefix attention block valid token count mismatch"
                );
                *attention_layer_blocks.entry(receipt.key.layer).or_insert(0) += 1;
                receipt.key.token_start / manifest.block_tokens
            }
            PrefixRecordKind::GdnS => {
                ensure!(
                    receipt.key.token_start == manifest.boundary.prefix_tokens
                        && receipt.key.token_end == manifest.boundary.prefix_tokens
                        && receipt.key.valid_tokens == 0,
                    "prefix GDN S record token bounds mismatch"
                );
                gdn_s_layers.insert(receipt.key.layer);
                0
            }
            PrefixRecordKind::GdnHistory => {
                ensure!(
                    receipt.key.token_start == manifest.boundary.prefix_tokens
                        && receipt.key.token_end == manifest.boundary.prefix_tokens
                        && receipt.key.valid_tokens == 0,
                    "prefix GDN history record token bounds mismatch"
                );
                gdn_history_layers.insert(receipt.key.layer);
                0
            }
        };
        ensure!(
            receipt.file == record_path(receipt.key.kind, receipt.key.layer, block),
            "prefix receipt path mismatch"
        );
        ensure!(
            receipt.key_sha256 == sha256_canonical(&receipt.key)?,
            "prefix key SHA mismatch"
        );
        total = total
            .checked_add(receipt.bytes)
            .context("prefix receipt byte total overflow")?;
    }
    ensure!(
        total == manifest.total_state_bytes,
        "prefix total byte mismatch"
    );
    ensure!(
        attention_layer_blocks.len() == manifest.attention_layer_count,
        "prefix attention layer count mismatch"
    );
    let expected_blocks = manifest
        .boundary
        .prefix_tokens
        .div_ceil(manifest.block_tokens);
    for (&layer, &count) in &attention_layer_blocks {
        ensure!(
            count == expected_blocks,
            "prefix attention layer {layer} has {count} blocks, expected {expected_blocks}"
        );
    }
    ensure!(
        gdn_s_layers.len() == manifest.gdn_layer_count && gdn_history_layers == gdn_s_layers,
        "prefix GDN layer count mismatch"
    );
    ensure!(
        attention_layer_blocks
            .keys()
            .all(|layer| !gdn_s_layers.contains(layer)),
        "prefix attention and GDN layer indices overlap"
    );
    Ok(())
}

impl PrefixSnapshot {
    fn validate_payloads(&self) -> Result<()> {
        ensure!(
            self.manifest.records.len() == self.payloads.len(),
            "prefix receipt/payload count mismatch"
        );
        let mut attention = Vec::new();
        let mut gdn = Vec::new();
        let mut total = 0usize;
        for (receipt, payload) in self.manifest.records.iter().zip(&self.payloads) {
            ensure!(
                receipt.bytes == payload.len(),
                "prefix payload size mismatch"
            );
            ensure!(
                receipt.sha256 == sha256(payload),
                "prefix payload SHA mismatch"
            );
            let leaf = sha256_pair(&receipt.key_sha256, &receipt.sha256);
            match receipt.key.kind {
                PrefixRecordKind::AttentionKvBlock => attention.push(leaf),
                PrefixRecordKind::GdnS | PrefixRecordKind::GdnHistory => gdn.push(leaf),
            }
            total = total
                .checked_add(payload.len())
                .context("prefix total byte overflow")?;
        }
        ensure!(
            total == self.manifest.total_state_bytes,
            "prefix total byte mismatch"
        );
        ensure!(
            self.manifest.attention_merkle_root == merkle(&attention),
            "attention Merkle root mismatch"
        );
        ensure!(
            self.manifest.gdn_boundary_root == merkle(&gdn),
            "GDN boundary root mismatch"
        );
        let state_root = compute_state_root(
            self.manifest.capacity,
            self.manifest.block_tokens,
            &self.manifest.boundary,
            &self.manifest.attention_merkle_root,
            &self.manifest.gdn_boundary_root,
        );
        ensure!(
            self.manifest.state_root == state_root,
            "prefix state root mismatch"
        );
        Ok(())
    }

    pub fn validate(&self) -> Result<()> {
        validate_manifest(&self.manifest)?;
        self.validate_payloads()
    }

    pub fn verify_prefix(&self, prefix_ids: &[u32]) -> Result<()> {
        self.validate()?;
        ensure!(
            prefix_ids.len() == self.manifest.boundary.prefix_tokens,
            "prefix token count mismatch"
        );
        ensure!(
            self.manifest.boundary.token_ids_sha256 == hash_token_ids(prefix_ids),
            "prefix token identity mismatch"
        );
        ensure!(
            prefix_ids.last().copied() == Some(self.manifest.boundary.last_token),
            "prefix last-token mismatch"
        );
        Ok(())
    }

    pub fn verify_prefix_and_pending(
        &self,
        prefix_ids: &[u32],
        pending_next_token: u32,
    ) -> Result<()> {
        self.verify_prefix(prefix_ids)?;
        ensure!(
            self.manifest.boundary.pending_next_token == pending_next_token,
            "prefix pending next-token mismatch"
        );
        Ok(())
    }

    pub fn verify_prefix_and_pending_within_vocab(
        &self,
        prefix_ids: &[u32],
        pending_next_token: u32,
        vocab: usize,
    ) -> Result<()> {
        self.verify_prefix_and_pending(prefix_ids, pending_next_token)?;
        ensure!(vocab > 0, "empty vocabulary");
        ensure!(
            prefix_ids.iter().all(|token| (*token as usize) < vocab),
            "prefix token outside vocabulary"
        );
        ensure!(
            (pending_next_token as usize) < vocab,
            "pending prefix token outside vocabulary"
        );
        Ok(())
    }

    pub fn records(&self) -> impl Iterator<Item = (&PrefixRecordReceipt, &[u8])> {
        self.manifest
            .records
            .iter()
            .zip(self.payloads.iter())
            .map(|(receipt, payload)| (receipt, payload.as_slice()))
    }

    pub fn write_package(&self, root: &Path) -> Result<()> {
        self.validate()?;
        ensure!(!root.exists(), "prefix package root already exists");
        std::fs::create_dir_all(root)?;
        let root = root.canonicalize()?;
        for (receipt, payload) in self.records() {
            let relative = Path::new(&receipt.file);
            ensure!(
                relative
                    .components()
                    .all(|c| matches!(c, Component::Normal(_))),
                "unsafe prefix package path {}",
                receipt.file
            );
            let path = root.join(relative);
            let parent = path.parent().context("prefix package path has no parent")?;
            std::fs::create_dir_all(parent)?;
            std::fs::write(&path, payload)?;
        }
        let manifest = serde_json::to_vec_pretty(&self.manifest)?;
        std::fs::write(root.join("MANIFEST.json"), manifest)?;
        Ok(())
    }

    pub fn read_package(root: &Path) -> Result<Self> {
        let root = root.canonicalize().context("prefix package root missing")?;
        let manifest: PrefixManifest =
            serde_json::from_slice(&std::fs::read(root.join("MANIFEST.json"))?)?;
        validate_manifest(&manifest)?;
        let mut payloads = Vec::with_capacity(manifest.records.len());
        for receipt in &manifest.records {
            let relative = Path::new(&receipt.file);
            ensure!(
                relative
                    .components()
                    .all(|c| matches!(c, Component::Normal(_))),
                "unsafe prefix package path {}",
                receipt.file
            );
            let path = root.join(relative);
            let canonical = path
                .canonicalize()
                .with_context(|| format!("prefix package payload missing: {}", path.display()))?;
            ensure!(
                canonical.starts_with(&root),
                "prefix package path escapes root: {}",
                receipt.file
            );
            ensure!(
                std::fs::metadata(&canonical)
                    .with_context(|| {
                        format!("stat prefix package payload: {}", canonical.display())
                    })?
                    .len()
                    == u64::try_from(receipt.bytes)
                        .context("prefix receipt byte count overflow")?,
                "prefix package payload length mismatch: {}",
                receipt.file
            );
            payloads.push(std::fs::read(&canonical)?);
        }
        let snapshot = Self { manifest, payloads };
        snapshot.validate_payloads()?;
        Ok(snapshot)
    }

    pub fn manifest_path(root: &Path) -> PathBuf {
        root.join("MANIFEST.json")
    }
}

pub fn token_ids_sha256(prefix_ids: &[u32]) -> Result<String> {
    ensure!(!prefix_ids.is_empty(), "prefix token ids are empty");
    Ok(hash_token_ids(prefix_ids))
}

impl PrefixGeometry {
    fn identity_check(&self) -> Result<()> {
        self.identity.validate()?;
        self.identity.tensor_semantics.validated()?;
        ensure!(!self.expected.is_empty(), "prefix geometry has no records");
        Ok(())
    }
}

#[cfg(test)]
mod tests;
