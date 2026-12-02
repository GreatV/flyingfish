//! Sophon-Realtime-32B header contract, DuplexJev config arm, one-layer audio forward, audio stack, and one thinker layer.
//! Safetensors census reads stop after the JSON header. Tensor copies read one span.

mod audio;
mod audio_cuda;
mod audio_stack;
mod census;
mod dequant;
mod published_config;
mod thinker_config;
mod thinker_layer;
mod tree_files;

pub use audio::{
    AudioActivation, AudioEncoderLayer, AudioProjector, AudioSpec, ENCODER_BF16_F32_MAX_ABS,
    PROJECTOR_BF16_F32_MAX_ABS, read_audio_spec,
};
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub use audio_cuda::forward_audio_chunk;
pub use audio_stack::{AUDIO_STACK_BF16_F32_MAX_ABS, AudioStack};
pub use dequant::channel_weight_bf16;
pub use thinker_config::{ThinkerArm, read_thinker};
pub use thinker_layer::{THINKER_LAYER0_BF16_F32_MAX_ABS, ThinkerLayer};

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use memmap2::{Mmap, MmapOptions};
use serde::Deserializer;
use serde::de::{DeserializeSeed, IgnoredAny, MapAccess, Visitor};
use serde_json::Value;

pub type Census = BTreeMap<String, TensorHeader>;

const HEADER_CAP: u64 = 64 * 1024 * 1024;
const THINKER_F8_BYTES: u64 = 31205621760;
const THINKER_BF16_BYTES: u64 = 3527145216;
const THINKER_SHARD_PAYLOAD: u64 = 34732766976;
const THINKER_V15_FILE_BYTES: u64 = 34732949272;
const VISUAL_PAYLOAD: u64 = 1190533600;
const AUDIO_PAYLOAD: u64 = 404967168;
const BASE_PAYLOAD: u64 = 65929213696;
const BASE_FILE_BYTES: u64 = 65929340192;
const BLANKEN_PAYLOAD: u64 = 988065536;
const FLASH_TALKER_PAYLOAD: u64 = 3857354880;
const TOKENIZER_PAYLOAD: u64 = 682229764;
const TALKER220_PAYLOAD: u64 = 1414642708;
const EMBED_PAYLOAD: u64 = 777912320;
const E2_PAYLOAD: u64 = 3173811844;
const HIFT_PAYLOAD: u64 = 83119548;
const LORA_PAYLOAD: u64 = 536870912;
const CHELSIE_PAYLOAD: u64 = 2198784;
const TAG_FLOW_PHRASE: &str = "distilled flow (4 steps, no CFG)";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeaderDtype {
    F8E4M3,
    Bf16,
    F32,
}

impl HeaderDtype {
    fn as_str(self) -> &'static str {
        match self {
            Self::F8E4M3 => "F8_E4M3",
            Self::Bf16 => "BF16",
            Self::F32 => "F32",
        }
    }

    const fn element_bytes(self) -> u64 {
        match self {
            Self::F8E4M3 => 1,
            Self::Bf16 => 2,
            Self::F32 => 4,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorHeader {
    pub dtype: HeaderDtype,
    pub shape: Vec<u64>,
}

impl TensorHeader {
    pub fn new(dtype: HeaderDtype, shape: &[u64]) -> Result<Self> {
        let header = Self {
            dtype,
            shape: shape.to_vec(),
        };
        header.nbytes()?;
        Ok(header)
    }

    pub fn nbytes(&self) -> Result<u64> {
        let mut bytes = self.dtype.element_bytes();
        for dim in &self.shape {
            bytes = bytes
                .checked_mul(*dim)
                .context("tensor byte size overflow")?;
        }
        Ok(bytes)
    }
}

pub struct SafetensorsHeader {
    pub tensors: Census,
    pub header_len: u64,
    pub data_end: u64,
    pub file_len: u64,
}

pub fn read_safetensors_header(path: &Path) -> Result<SafetensorsHeader> {
    let mut file = File::open(path).context("open safetensors")?;
    let file_len = file.metadata().context("stat safetensors")?.len();
    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix).context("safetensors length")?;
    let header_len = u64::from_le_bytes(prefix);
    ensure!(
        header_len <= HEADER_CAP,
        "safetensors header length {header_len}"
    );
    let header_bytes = usize::try_from(header_len).context("safetensors header length")?;
    let mut bytes = vec![0u8; header_bytes];
    file.read_exact(&mut bytes).context("safetensors header")?;
    parse_header(header_len, &bytes, file_len)
}

struct TensorFields {
    dtype: Value,
    shape: Value,
    data_offsets: Value,
}

struct FieldSeed<'a> {
    name: &'a str,
}

impl<'de, 'a> DeserializeSeed<'de> for FieldSeed<'a> {
    type Value = TensorFields;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_map(FieldVisitor { name: self.name })
    }
}

struct FieldVisitor<'a> {
    name: &'a str,
}

impl<'de, 'a> Visitor<'de> for FieldVisitor<'a> {
    type Value = TensorFields;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("tensor header")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<Self::Value, A::Error> {
        let tensor = self.name;
        let mut dtype = None;
        let mut shape = None;
        let mut data_offsets = None;
        while let Some(key) = access.next_key::<String>()? {
            let known = matches!(key.as_str(), "dtype" | "shape" | "data_offsets");
            if !known {
                let _: IgnoredAny = access.next_value()?;
                return Err(serde::de::Error::custom(format!("{tensor} field {key}")));
            }
            let present = match key.as_str() {
                "dtype" => dtype.is_some(),
                "shape" => shape.is_some(),
                "data_offsets" => data_offsets.is_some(),
                _ => false,
            };
            if present {
                let _: IgnoredAny = access.next_value()?;
                return Err(serde::de::Error::custom(format!(
                    "{tensor} duplicate key {key}"
                )));
            }
            match key.as_str() {
                "dtype" => dtype = Some(access.next_value()?),
                "shape" => shape = Some(access.next_value()?),
                _ => data_offsets = Some(access.next_value()?),
            }
        }
        Ok(TensorFields {
            dtype: dtype.ok_or_else(|| serde::de::Error::custom(format!("{tensor} dtype")))?,
            shape: shape.ok_or_else(|| serde::de::Error::custom(format!("{tensor} shape")))?,
            data_offsets: data_offsets
                .ok_or_else(|| serde::de::Error::custom(format!("{tensor} data_offsets")))?,
        })
    }
}

struct HeaderVisitor;

impl<'de> Visitor<'de> for HeaderVisitor {
    type Value = Vec<(String, TensorFields)>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("safetensors header object")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<Self::Value, A::Error> {
        let mut names = BTreeSet::new();
        let mut entries = Vec::new();
        while let Some(name) = access.next_key::<String>()? {
            if name == "__metadata__" {
                if names.contains("__metadata__") {
                    let _: IgnoredAny = access.next_value()?;
                    return Err(serde::de::Error::custom("duplicate key __metadata__"));
                }
                names.insert(name);
                let _: IgnoredAny = access.next_value()?;
                continue;
            }
            if names.contains(&name) {
                let _: IgnoredAny = access.next_value()?;
                return Err(serde::de::Error::custom(format!("duplicate tensor {name}")));
            }
            let fields = access.next_value_seed(FieldSeed { name: &name })?;
            names.insert(name.clone());
            entries.push((name, fields));
        }
        Ok(entries)
    }
}

fn parse_header(header_len: u64, bytes: &[u8], file_len: u64) -> Result<SafetensorsHeader> {
    let mut decoder = serde_json::Deserializer::from_slice(bytes);
    let entries =
        Deserializer::deserialize_map(&mut decoder, HeaderVisitor).context("safetensors json")?;
    decoder.end().context("safetensors json")?;
    let mut tensors = Census::new();
    let mut spans = Vec::new();
    for (name, entry) in entries {
        let dtype = parse_dtype(&entry.dtype, &name)?;
        let shape = parse_shape(&entry.shape, &name)?;
        let header = TensorHeader::new(dtype, &shape).with_context(|| name.to_string())?;
        let (start, end) = parse_offsets(&entry.data_offsets, &name)?;
        ensure!(end >= start, "{name} offset order");
        let nbytes = header.nbytes()?;
        ensure!(
            end - start == nbytes,
            "{name} span {} != {nbytes}",
            end - start
        );
        ensure!(
            tensors.insert(name.clone(), header).is_none(),
            "duplicate tensor {name}"
        );
        spans.push((start, end, name.clone()));
    }
    spans.sort_unstable_by_key(|(start, end, _)| (*start, *end));
    let mut cursor = 0u64;
    for (start, end, name) in &spans {
        ensure!(*start == cursor, "gap or overlap at {name}");
        cursor = *end;
    }
    let prefix = 8u64.checked_add(header_len).context("header prefix")?;
    let want = prefix
        .checked_add(cursor)
        .context("safetensors file length")?;
    ensure!(file_len == want, "file length {file_len} != {want}");
    Ok(SafetensorsHeader {
        tensors,
        header_len,
        data_end: cursor,
        file_len,
    })
}

fn parse_dtype(value: &Value, name: &str) -> Result<HeaderDtype> {
    let text = value.as_str().with_context(|| format!("{name} dtype"))?;
    match text {
        "F8_E4M3" => Ok(HeaderDtype::F8E4M3),
        "BF16" => Ok(HeaderDtype::Bf16),
        "F32" => Ok(HeaderDtype::F32),
        other => bail!("unknown dtype {other} for {name}"),
    }
}

fn parse_shape(value: &Value, name: &str) -> Result<Vec<u64>> {
    let items = value.as_array().with_context(|| format!("{name} shape"))?;
    let mut shape = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        shape.push(json_u64(item, &format!("{name} shape[{index}]"))?);
    }
    Ok(shape)
}

fn parse_offsets(value: &Value, name: &str) -> Result<(u64, u64)> {
    let items = value
        .as_array()
        .with_context(|| format!("{name} data_offsets"))?;
    ensure!(items.len() == 2, "{name} data_offsets");
    let start = json_u64(&items[0], &format!("{name} data_offsets[0]"))?;
    let end = json_u64(&items[1], &format!("{name} data_offsets[1]"))?;
    Ok((start, end))
}

fn json_u64(value: &Value, label: &str) -> Result<u64> {
    value.as_u64().with_context(|| label.to_string())
}

struct Mismatch {
    total: usize,
    lines: Vec<String>,
}

fn push_diff(mismatch: &mut Mismatch, line: String) {
    mismatch.total += 1;
    if mismatch.lines.len() < 8 {
        mismatch.lines.push(line);
    }
}

fn finish_diff(label: &str, mismatch: Mismatch) -> Result<()> {
    if mismatch.total == 0 {
        return Ok(());
    }
    bail!(
        "{label} json mismatch {}: {}",
        mismatch.total,
        mismatch.lines.join("; ")
    );
}

fn expect_json(label: &str, found: &Value, embedded: &str) -> Result<()> {
    let expected: Value =
        serde_json::from_str(embedded).with_context(|| format!("{label} embedded document"))?;
    let mut mismatch = Mismatch {
        total: 0,
        lines: Vec::new(),
    };
    diff_json("", found, &expected, &mut mismatch);
    finish_diff(label, mismatch)
}

fn diff_json(path: &str, found: &Value, expected: &Value, mismatch: &mut Mismatch) {
    match (found, expected) {
        (Value::Object(found_map), Value::Object(expected_map)) => {
            for (key, expected_value) in expected_map {
                let child = child_path(path, key);
                match found_map.get(key) {
                    Some(found_value) => diff_json(&child, found_value, expected_value, mismatch),
                    None => push_diff(mismatch, format!("missing {child}")),
                }
            }
            for key in found_map.keys() {
                if !expected_map.contains_key(key) {
                    push_diff(mismatch, format!("unexpected {}", child_path(path, key)));
                }
            }
        }
        (Value::Array(found_items), Value::Array(expected_items)) => {
            if found_items.len() != expected_items.len() {
                push_diff(
                    mismatch,
                    format!(
                        "{path} len {} != {}",
                        found_items.len(),
                        expected_items.len()
                    ),
                );
            }
            for (index, (found_value, expected_value)) in
                found_items.iter().zip(expected_items).enumerate()
            {
                diff_json(
                    &format!("{path}[{index}]"),
                    found_value,
                    expected_value,
                    mismatch,
                );
            }
        }
        (Value::Number(found_number), Value::Number(expected_number))
            if found_number == expected_number => {}
        (Value::String(found_text), Value::String(expected_text))
            if found_text == expected_text => {}
        (Value::Bool(found_bit), Value::Bool(expected_bit)) if found_bit == expected_bit => {}
        (Value::Null, Value::Null) => {}
        _ => push_diff(
            mismatch,
            format!("{path} {} != {}", brief(found), brief(expected)),
        ),
    }
}

fn child_path(path: &str, key: &str) -> String {
    if path.is_empty() {
        key.to_string()
    } else {
        format!("{path}.{key}")
    }
}

fn brief(value: &Value) -> String {
    let text = value.to_string();
    if text.chars().count() <= 60 {
        return text;
    }
    let truncated: String = text.chars().take(60).collect();
    format!("{truncated}...")
}

fn expect_config_file(label: &str, path: &Path, embedded: &str) -> Result<Value> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {label}"))?;
    let found: Value = serde_json::from_str(&text).with_context(|| format!("parse {label}"))?;
    expect_json(label, &found, embedded)?;
    Ok(found)
}

fn expect_census(label: &str, found: &Census, expected: &Census) -> Result<()> {
    let mut missing = Vec::new();
    let mut extra = Vec::new();
    let mut mismatch = Vec::new();
    for (name, expected_header) in expected {
        match found.get(name) {
            None => missing.push(name.clone()),
            Some(found_header) if found_header != expected_header => mismatch.push(format!(
                "{name} {} {:?} != {} {:?}",
                found_header.dtype.as_str(),
                found_header.shape,
                expected_header.dtype.as_str(),
                expected_header.shape
            )),
            Some(_) => {}
        }
    }
    for name in found.keys() {
        if !expected.contains_key(name) {
            extra.push(name.clone());
        }
    }
    if missing.is_empty() && extra.is_empty() && mismatch.is_empty() {
        return Ok(());
    }
    bail!(
        "{label} missing {} [{}]; extra {} [{}]; mismatch {} [{}]",
        missing.len(),
        preview(&missing),
        extra.len(),
        preview(&extra),
        mismatch.len(),
        preview(&mismatch)
    )
}

fn preview(items: &[String]) -> String {
    items.iter().take(8).cloned().collect::<Vec<_>>().join(", ")
}

fn is_text_linear(name: &str) -> bool {
    name.starts_with("language_model.model.layers.")
        && (name.contains(".self_attn.") || name.contains(".mlp."))
        && name.ends_with("_proj.weight")
}

fn check_thinker_shard_union(found: &Census) -> Result<()> {
    if let Some(name) = found.keys().find(|name| name.starts_with("model.visual")) {
        bail!("v15 union contains {name}");
    }
    for (name, header) in found {
        if !is_text_linear(name) {
            continue;
        }
        ensure!(
            header.dtype == HeaderDtype::F8E4M3,
            "{name} dtype {}",
            header.dtype.as_str()
        );
        let scale_name = format!("{name}_scale");
        let scale = found
            .get(&scale_name)
            .with_context(|| format!("missing {scale_name}"))?;
        ensure!(
            scale.dtype == HeaderDtype::Bf16,
            "{scale_name} dtype {}",
            scale.dtype.as_str()
        );
        let rows = header
            .shape
            .first()
            .copied()
            .with_context(|| format!("{name} rank"))?;
        ensure!(
            scale.shape == [rows, 1],
            "{scale_name} shape {:?}",
            scale.shape
        );
    }
    expect_census(
        "thinker shard union",
        found,
        &census::thinker_shard_union()?,
    )
}

fn check_bf16_base_against_thinker(base: &Census) -> Result<()> {
    let thinker = census::thinker_shard_union()?;
    let mut scales = 0u64;
    let mut dtype_diffs = 0u64;
    let mut same = 0u64;
    for (name, thinker_header) in &thinker {
        if name.ends_with(".weight_scale") {
            ensure!(!base.contains_key(name), "base contains scale {name}");
            scales += 1;
            continue;
        }
        let base_header = base
            .get(name)
            .with_context(|| format!("base missing {name}"))?;
        ensure!(base_header.shape == thinker_header.shape, "{name} shape");
        if base_header.dtype == thinker_header.dtype {
            same += 1;
        } else {
            ensure!(
                thinker_header.dtype == HeaderDtype::F8E4M3
                    && base_header.dtype == HeaderDtype::Bf16,
                "{name} dtype pair {} {}",
                thinker_header.dtype.as_str(),
                base_header.dtype.as_str()
            );
            dtype_diffs += 1;
        }
    }
    for name in base.keys() {
        ensure!(thinker.contains_key(name), "base extra {name}");
    }
    ensure!(scales == 448, "scale count {scales}");
    ensure!(dtype_diffs == 448, "dtype diff count {dtype_diffs}");
    ensure!(same == 560, "shared dtype count {same}");
    ensure!(base.len() == 1008, "base len {}", base.len());
    expect_census("bf16 base", base, &census::base_bf16_census()?)
}

fn lora_module(name: &str) -> Result<(&str, bool)> {
    let rest = name
        .strip_prefix("base_model.model.")
        .with_context(|| format!("lora prefix {name}"))?;
    if let Some(module) = rest.strip_suffix(".lora_A.weight") {
        return Ok((module, true));
    }
    if let Some(module) = rest.strip_suffix(".lora_B.weight") {
        return Ok((module, false));
    }
    bail!("lora name {name}")
}

fn check_lora_on_bf16_base(lora: &Census, base: &Census) -> Result<()> {
    for (name, header) in lora {
        let (module, is_a) = lora_module(name)?;
        let base_header = base
            .get(&format!("{module}.weight"))
            .with_context(|| format!("base module {module}"))?;
        ensure!(
            base_header.dtype == HeaderDtype::Bf16,
            "{module} base dtype {}",
            base_header.dtype.as_str()
        );
        ensure!(base_header.shape.len() == 2, "{module} rank");
        let out = base_header.shape[0];
        let inn = base_header.shape[1];
        ensure!(
            header.dtype == HeaderDtype::F32,
            "{name} dtype {}",
            header.dtype.as_str()
        );
        let want = if is_a { [16, inn] } else { [out, 16] };
        ensure!(
            header.shape.as_slice() == want,
            "{name} shape {:?}",
            header.shape
        );
    }
    expect_census("lora", lora, &census::lora_census()?)
}

fn check_blanken(found: &Census) -> Result<()> {
    if let Some(name) = found.keys().find(|name| name.contains("lm_head")) {
        bail!("BlankEN contains {name}");
    }
    expect_census("BlankEN", found, &census::blanken_census()?)
}

pub(crate) struct CopiedTensor {
    pub dtype: HeaderDtype,
    pub shape: Vec<u64>,
    pub bytes: Vec<u8>,
}

pub(crate) struct MappedSafetensors {
    _file: File,
    map: Mmap,
    data_start: usize,
    spans: BTreeMap<String, (u64, u64)>,
    header: SafetensorsHeader,
}

impl MappedSafetensors {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let header = read_safetensors_header(path)?;
        let file = File::open(path).context("open safetensors")?;
        let map = unsafe { MmapOptions::new().map(&file)? };
        let map_len = u64::try_from(map.len()).context("mmap length")?;
        ensure!(map_len == header.file_len, "mmap length {map_len}");
        let spans = tensor_spans(path)?;
        ensure!(spans.len() == header.tensors.len(), "span count");
        let data_start = usize::try_from(
            8u64.checked_add(header.header_len)
                .context("safetensors data start")?,
        )
        .context("safetensors data start")?;
        Ok(Self {
            _file: file,
            map,
            data_start,
            spans,
            header,
        })
    }

    pub(crate) fn copy(&self, name: &str) -> Result<CopiedTensor> {
        let meta = self
            .header
            .tensors
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        let (start, end) = self
            .spans
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        let from = self
            .data_start
            .checked_add(usize::try_from(*start).context("tensor offset")?)
            .context("tensor offset")?;
        let to = self
            .data_start
            .checked_add(usize::try_from(*end).context("tensor offset")?)
            .context("tensor offset")?;
        ensure!(to <= self.map.len() && to >= from, "span {name}");
        Ok(CopiedTensor {
            dtype: meta.dtype,
            shape: meta.shape.clone(),
            bytes: self.map[from..to].to_vec(),
        })
    }
}

pub(crate) fn copied_bf16(tensor: &CopiedTensor) -> Result<Vec<bf16>> {
    ensure!(tensor.dtype == HeaderDtype::Bf16, "bf16 dtype");
    let elements = tensor
        .shape
        .iter()
        .try_fold(1u64, |n, dim| n.checked_mul(*dim))
        .context("bf16 shape")?;
    let bytes = elements.checked_mul(2).context("bf16 bytes")?;
    ensure!(
        u64::try_from(tensor.bytes.len()).context("bf16 length")? == bytes,
        "bf16 length"
    );
    Ok(tensor
        .bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| bf16::from_le_bytes([chunk[0], chunk[1]]))
        .collect())
}

fn tensor_spans(path: &Path) -> Result<BTreeMap<String, (u64, u64)>> {
    let mut file = File::open(path).context("open safetensors")?;
    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix).context("safetensors length")?;
    let header_len = u64::from_le_bytes(prefix);
    let header_bytes = usize::try_from(header_len).context("safetensors header length")?;
    let mut bytes = vec![0u8; header_bytes];
    file.read_exact(&mut bytes).context("safetensors header")?;
    let document: Value = serde_json::from_slice(&bytes).context("safetensors json")?;
    let object = document.as_object().context("safetensors header object")?;
    let mut spans = BTreeMap::new();
    for (name, value) in object {
        if name == "__metadata__" {
            continue;
        }
        let entry = value.as_object().with_context(|| format!("{name} entry"))?;
        let (start, end) = parse_offsets(
            entry
                .get("data_offsets")
                .with_context(|| format!("{name} data_offsets"))?,
            name,
        )?;
        ensure!(
            spans.insert(name.clone(), (start, end)).is_none(),
            "duplicate tensor {name}"
        );
    }
    Ok(spans)
}

pub fn reject_flash_encoder_names<I, S>(names: I) -> Result<()>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let census = census::flash_tokenizer_census()?;
    let encoders: BTreeSet<&str> = census
        .keys()
        .filter(|name| name.starts_with("encoder."))
        .map(String::as_str)
        .collect();
    ensure!(encoders.len() == 225, "encoder contract {}", encoders.len());
    for name in names {
        let name = name.as_ref();
        if encoders.contains(name) {
            bail!("flash encoder key {name}");
        }
    }
    Ok(())
}

fn prefixed_count(census: &Census, prefix: &str) -> usize {
    census
        .keys()
        .filter(|name| name.starts_with(prefix))
        .count()
}

fn check_tokenizer(found: &Census) -> Result<()> {
    let expected = census::flash_tokenizer_census()?;
    let encoders = prefixed_count(&expected, "encoder.");
    let decoders = prefixed_count(&expected, "decoder.");
    ensure!(encoders == 225, "encoder contract {encoders}");
    ensure!(decoders == 271, "decoder contract {decoders}");
    ensure!(encoders + decoders == expected.len(), "tokenizer prefix");
    let found_encoders = prefixed_count(found, "encoder.");
    ensure!(found_encoders == 225, "encoder tensors {found_encoders}");
    expect_census("speech tokenizer", found, &expected)
}

fn check_e2e_width(config: &Value, embed: &Census) -> Result<()> {
    let hidden = config
        .get("hidden_size")
        .and_then(Value::as_i64)
        .context("talker220 hidden_size")?;
    ensure!(hidden == 16, "talker220 hidden_size {hidden}");
    let emb = embed.get("emb").context("missing emb")?;
    ensure!(
        emb.dtype == HeaderDtype::Bf16,
        "emb dtype {}",
        emb.dtype.as_str()
    );
    ensure!(emb.shape == [151936, 2560], "emb shape {:?}", emb.shape);
    let width = i64::try_from(emb.shape[1]).context("emb width")?;
    ensure!(width != hidden, "emb width {width} equals hidden_size");
    Ok(())
}

fn inference_cfg_rate(yaml: &str) -> Result<&str> {
    for line in yaml.lines() {
        if let Some(rest) = line.trim().strip_prefix("inference_cfg_rate:") {
            return Ok(rest.trim());
        }
    }
    bail!("inference_cfg_rate missing")
}

fn check_tag_cfg_conflict(yaml: &str, readme: &str) -> Result<()> {
    let rate = inference_cfg_rate(yaml)?;
    ensure!(rate == "0.7", "inference_cfg_rate {rate}");
    ensure!(readme.contains(TAG_FLOW_PHRASE), "README flow line");
    Ok(())
}

fn check_e2e_step_conflict(steps: i64, readme: &str) -> Result<()> {
    ensure!(steps == 4, "e2 steps {steps}");
    ensure!(readme.contains("2-step"), "README step line");
    Ok(())
}

fn assert_code_predictor_flags(config: &Value) -> Result<()> {
    let predictor = &config["talker_config"]["code_predictor_config"];
    ensure!(
        predictor["use_bfloat16"] == Value::Bool(false),
        "code_predictor use_bfloat16"
    );
    ensure!(predictor["dtype"].is_null(), "code_predictor dtype");
    Ok(())
}

fn require_substr(label: &str, text: &str, needle: &str) -> Result<()> {
    ensure!(text.contains(needle), "{label} missing {needle}");
    Ok(())
}

fn count_indexed(census: &Census, prefix: &str) -> Result<usize> {
    let head = format!("{prefix}.");
    let mut ids = BTreeSet::new();
    for name in census.keys() {
        let Some(rest) = name.strip_prefix(&head) else {
            continue;
        };
        let index = rest.split('.').next().context("block index")?;
        let n: usize = index
            .parse()
            .with_context(|| format!("{prefix} index {index}"))?;
        ids.insert(n);
    }
    let count = ids.len();
    ensure!(ids.into_iter().eq(0..count), "{prefix} indexes");
    Ok(count)
}

fn check_e2_blocks(config: &Value, tensors: &Census) -> Result<()> {
    let la = json_usize(&config["La"], "La")?;
    let lf = json_usize(&config["Lf"], "Lf")?;
    ensure!(
        count_indexed(tensors, "adapter.ad.ablocks")? == la,
        "ablocks"
    );
    ensure!(
        count_indexed(tensors, "adapter.ad.fblocks")? == lf,
        "fblocks"
    );
    // e2/config.json has no transformer depth field. 22 blocks.
    ensure!(
        count_indexed(tensors, "decoder.estimator.transformer_blocks")? == 22,
        "e2 blocks"
    );
    Ok(())
}

fn json_usize(value: &Value, label: &str) -> Result<usize> {
    let n = value.as_u64().with_context(|| label.to_string())?;
    usize::try_from(n).with_context(|| label.to_string())
}

fn census_bytes(census: &Census, dtype: HeaderDtype) -> Result<u64> {
    let mut total = 0u64;
    for tensor in census.values() {
        if tensor.dtype == dtype {
            total = total.checked_add(tensor.nbytes()?).context("payload")?;
        }
    }
    Ok(total)
}

fn take_prefix(census: &Census, prefix: &str) -> Census {
    census
        .iter()
        .filter(|(name, _)| name.starts_with(prefix))
        .map(|(name, tensor)| (name.clone(), tensor.clone()))
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FileId {
    dev: u64,
    ino: u64,
}

struct Node {
    size: u64,
    mode: u32,
    id: FileId,
}

struct Loaded {
    name: &'static str,
    dir: PathBuf,
    files: BTreeMap<String, Node>,
    dirs: BTreeMap<String, Node>,
}

struct TreeSpec {
    name: &'static str,
    files: &'static [tree_files::ListedFile],
    dirs: &'static [&'static str],
    bytes: u64,
}

const TAG: TreeSpec = TreeSpec {
    name: "Sophon-Realtime-32B-Tag",
    files: tree_files::TAG_FILES,
    dirs: tree_files::TAG_DIRS,
    bytes: 44614290558,
};
const FLASH: TreeSpec = TreeSpec {
    name: "Sophon-Realtime-32B-Flash",
    files: tree_files::FLASH_FILES,
    dirs: tree_files::FLASH_DIRS,
    bytes: 40888825603,
};
const E2E: TreeSpec = TreeSpec {
    name: "Sophon-Realtime-32B-E2E",
    files: tree_files::E2E_FILES,
    dirs: tree_files::E2E_DIRS,
    bytes: 108290246270,
};

pub fn check_published_tree(root: &Path) -> Result<()> {
    check_published_unix(root)
}

#[cfg(unix)]
fn check_published_unix(root: &Path) -> Result<()> {
    let tag = load_tree(root, &TAG)?;
    let flash = load_tree(root, &FLASH)?;
    let e2e = load_tree(root, &E2E)?;
    check_shared_thinker(&tag, &flash, &e2e)?;
    for tree in [&tag, &flash, &e2e] {
        check_thinker_configs(tree)?;
    }
    check_thinker_headers(&tag)?;
    check_tag(&tag)?;
    check_flash(&flash)?;
    check_e2e(&e2e)?;
    Ok(())
}

#[cfg(not(unix))]
fn check_published_unix(root: &Path) -> Result<()> {
    let _ = root;
    bail!("sophon header identity requires unix file ids")
}

#[cfg(unix)]
fn node_from(meta: &std::fs::Metadata) -> Node {
    use std::os::unix::fs::MetadataExt;
    Node {
        size: meta.len(),
        mode: meta.mode() & 0o777,
        id: FileId {
            dev: meta.dev(),
            ino: meta.ino(),
        },
    }
}

#[cfg(unix)]
fn load_tree(root: &Path, spec: &TreeSpec) -> Result<Loaded> {
    let walked = walk_dir(&root.join(spec.name), spec.name)?;
    let mut expected = BTreeMap::new();
    for file in spec.files {
        ensure!(
            expected.insert(file.rel, file.size).is_none(),
            "duplicate {}",
            file.rel
        );
    }
    let found_names: BTreeSet<&str> = walked.files.keys().map(String::as_str).collect();
    let expected_names: BTreeSet<&str> = expected.keys().copied().collect();
    if found_names != expected_names {
        bail!("{}", set_diff(spec.name, &found_names, &expected_names));
    }
    let mut total = 0u64;
    for (rel, node) in &walked.files {
        let size = expected[rel.as_str()];
        ensure!(
            node.size == size,
            "{} size {} != {size}",
            label(spec.name, rel),
            node.size
        );
        ensure!(
            node.mode == 0o444,
            "{} mode {:o}",
            label(spec.name, rel),
            node.mode
        );
        total = total.checked_add(node.size).context("tree bytes")?;
    }
    ensure!(total == spec.bytes, "{} bytes {total}", spec.name);
    ensure!(
        walked.files.len() == spec.files.len(),
        "{} file count",
        spec.name
    );
    let found_dirs: BTreeSet<&str> = walked.dirs.keys().map(String::as_str).collect();
    let expected_dirs: BTreeSet<&str> = spec.dirs.iter().copied().collect();
    if found_dirs != expected_dirs {
        bail!("{}", set_diff(spec.name, &found_dirs, &expected_dirs));
    }
    for (rel, node) in &walked.dirs {
        ensure!(
            node.mode == 0o555,
            "{} dir mode {:o}",
            label(spec.name, rel),
            node.mode
        );
    }
    Ok(Loaded {
        name: spec.name,
        dir: root.join(spec.name),
        files: walked.files,
        dirs: walked.dirs,
    })
}

struct Walked {
    files: BTreeMap<String, Node>,
    dirs: BTreeMap<String, Node>,
}

#[cfg(unix)]
fn walk_dir(dir: &Path, tree: &str) -> Result<Walked> {
    let mut files = BTreeMap::new();
    let mut dirs = BTreeMap::new();
    walk_one(dir, tree, ".", &mut files, &mut dirs)?;
    Ok(Walked { files, dirs })
}

#[cfg(unix)]
fn walk_one(
    dir: &Path,
    tree: &str,
    rel: &str,
    files: &mut BTreeMap<String, Node>,
    dirs: &mut BTreeMap<String, Node>,
) -> Result<()> {
    let meta =
        std::fs::symlink_metadata(dir).with_context(|| format!("stat {}", label(tree, rel)))?;
    if meta.file_type().is_symlink() {
        bail!("symlink {}", label(tree, rel));
    }
    ensure!(meta.is_dir(), "{} is not a directory", label(tree, rel));
    dirs.insert(rel.to_string(), node_from(&meta));
    let entries = std::fs::read_dir(dir).with_context(|| format!("read {}", label(tree, rel)))?;
    for entry in entries {
        let entry = entry.with_context(|| format!("read {}", label(tree, rel)))?;
        let name = entry.file_name();
        let name = name
            .to_str()
            .with_context(|| format!("non-utf8 name in {}", label(tree, rel)))?;
        let child = if rel == "." {
            name.to_string()
        } else {
            format!("{rel}/{name}")
        };
        let meta = std::fs::symlink_metadata(entry.path())
            .with_context(|| format!("stat {}", label(tree, &child)))?;
        if meta.file_type().is_symlink() {
            bail!("symlink {}", label(tree, &child));
        } else if meta.is_dir() {
            walk_one(&entry.path(), tree, &child, files, dirs)?;
        } else if meta.is_file() {
            files.insert(child, node_from(&meta));
        } else {
            bail!("unexpected entry {}", label(tree, &child));
        }
    }
    Ok(())
}

fn label(tree: &str, rel: &str) -> String {
    if rel == "." {
        tree.to_string()
    } else {
        format!("{tree}/{rel}")
    }
}

fn set_diff(tree: &str, found: &BTreeSet<&str>, expected: &BTreeSet<&str>) -> String {
    let missing: Vec<&str> = expected.difference(found).take(8).copied().collect();
    let extra: Vec<&str> = found.difference(expected).take(8).copied().collect();
    format!("{tree} missing {missing:?} extra {extra:?}")
}

fn file_id(tree: &Loaded, rel: &str) -> Result<FileId> {
    Ok(tree
        .files
        .get(rel)
        .with_context(|| format!("{} missing {rel}", tree.name))?
        .id)
}

fn dir_id(tree: &Loaded, rel: &str) -> Result<FileId> {
    Ok(tree
        .dirs
        .get(rel)
        .with_context(|| format!("{} missing dir {rel}", tree.name))?
        .id)
}

fn check_shared_thinker(tag: &Loaded, flash: &Loaded, e2e: &Loaded) -> Result<()> {
    for rel in tag.files.keys() {
        if !rel.starts_with("thinker/") {
            continue;
        }
        let tag_id = file_id(tag, rel)?;
        ensure!(file_id(flash, rel)? == tag_id, "Flash {rel} file id");
        ensure!(file_id(e2e, rel)? == tag_id, "E2E {rel} file id");
    }
    for rel in ["thinker", "thinker/audio"] {
        let tag_id = dir_id(tag, rel)?;
        let flash_id = dir_id(flash, rel)?;
        let e2e_id = dir_id(e2e, rel)?;
        ensure!(
            tag_id != flash_id && tag_id != e2e_id && flash_id != e2e_id,
            "{rel} directory file id"
        );
    }
    ensure!(
        file_id(e2e, "base/model-v15-00001-of-00016.safetensors")?
            != file_id(e2e, "thinker/model-v15-00001-of-00016.safetensors")?,
        "base shard 1 file id"
    );
    Ok(())
}

fn text_at(tree: &Loaded, rel: &str) -> Result<String> {
    let name = label(tree.name, rel);
    std::fs::read_to_string(tree.dir.join(rel)).with_context(|| format!("read {name}"))
}

fn config_at(tree: &Loaded, rel: &str, embedded: &str) -> Result<Value> {
    expect_config_file(&label(tree.name, rel), &tree.dir.join(rel), embedded)
}

fn header_at(tree: &Loaded, rel: &str) -> Result<SafetensorsHeader> {
    read_safetensors_header(&tree.dir.join(rel))
        .with_context(|| format!("{} header", label(tree.name, rel)))
}

struct WeightIndex {
    tensors: BTreeMap<String, String>,
    metadata: Value,
}

fn read_weight_index(tree: &Loaded, rel: &str) -> Result<WeightIndex> {
    let name = label(tree.name, rel);
    let value: Value =
        serde_json::from_str(&text_at(tree, rel)?).with_context(|| format!("parse {name}"))?;
    let object = value
        .as_object()
        .with_context(|| format!("{name} object"))?;
    ensure!(
        object.len() == 2 && object.contains_key("metadata") && object.contains_key("weight_map"),
        "{name} index keys"
    );
    let metadata = object
        .get("metadata")
        .cloned()
        .with_context(|| format!("{name} metadata"))?;
    let map = object["weight_map"]
        .as_object()
        .with_context(|| format!("{name} weight_map"))?;
    let mut tensors = BTreeMap::new();
    for (tensor, file) in map {
        let file = file.as_str().with_context(|| format!("{name} {tensor}"))?;
        ensure!(
            tensors.insert(tensor.clone(), file.to_string()).is_none(),
            "duplicate {tensor}"
        );
    }
    Ok(WeightIndex { tensors, metadata })
}

fn headers_for_index(
    tree: &Loaded,
    dir_rel: &str,
    index: &WeightIndex,
) -> Result<BTreeMap<String, SafetensorsHeader>> {
    let mut names = BTreeSet::new();
    for file in index.tensors.values() {
        names.insert(file.clone());
    }
    let mut headers = BTreeMap::new();
    for file in names {
        let header = header_at(tree, &format!("{dir_rel}/{file}"))?;
        headers.insert(file, header);
    }
    Ok(headers)
}

fn index_agrees(
    label: &str,
    index: &WeightIndex,
    headers: &BTreeMap<String, SafetensorsHeader>,
) -> Result<()> {
    let mut seen = BTreeSet::new();
    for (file, header) in headers {
        for name in header.tensors.keys() {
            let pointed = index
                .tensors
                .get(name)
                .with_context(|| format!("{label} header tensor {name} missing from index"))?;
            ensure!(
                pointed == file,
                "{label} {name} index file {pointed} header file {file}"
            );
            ensure!(seen.insert(name.clone()), "{label} duplicate {name}");
        }
    }
    for name in index.tensors.keys() {
        ensure!(
            seen.contains(name),
            "{label} index tensor {name} missing from headers"
        );
    }
    Ok(())
}

fn union_headers(
    headers: &BTreeMap<String, SafetensorsHeader>,
    files: &[String],
) -> Result<Census> {
    let mut out = Census::new();
    for file in files {
        let header = headers
            .get(file)
            .with_context(|| format!("missing header {file}"))?;
        for (name, tensor) in &header.tensors {
            ensure!(
                out.insert(name.clone(), tensor.clone()).is_none(),
                "duplicate tensor {name}"
            );
        }
    }
    Ok(out)
}

fn sum_data_end(headers: &BTreeMap<String, SafetensorsHeader>, files: &[String]) -> Result<u64> {
    let mut total = 0u64;
    for file in files {
        let header = headers
            .get(file)
            .with_context(|| format!("missing header {file}"))?;
        total = total
            .checked_add(header.data_end)
            .context("payload bytes")?;
    }
    Ok(total)
}

fn sum_rel_sizes(tree: &Loaded, rels: &[String]) -> Result<u64> {
    let mut total = 0u64;
    for rel in rels {
        let node = tree
            .files
            .get(rel)
            .with_context(|| format!("missing {rel}"))?;
        total = total.checked_add(node.size).context("file bytes")?;
    }
    Ok(total)
}

fn v15_files() -> Vec<String> {
    (1..=16)
        .map(|index| format!("model-v15-{index:05}-of-00016.safetensors"))
        .collect()
}

fn file_set_eq(
    label: &str,
    headers: &BTreeMap<String, SafetensorsHeader>,
    files: &[String],
) -> Result<()> {
    let found: BTreeSet<&str> = headers.keys().map(String::as_str).collect();
    let want: BTreeSet<&str> = files.iter().map(String::as_str).collect();
    if found != want {
        bail!("{}", set_diff(label, &found, &want));
    }
    Ok(())
}

fn check_thinker_configs(tree: &Loaded) -> Result<()> {
    let thinker = config_at(
        tree,
        "thinker/config.json",
        published_config::THINKER_CONFIG,
    )?;
    read_thinker(&thinker)?;
    config_at(
        tree,
        "thinker/preprocessor_config.json",
        published_config::THINKER_PREPROCESSOR,
    )?;
    let audio = config_at(
        tree,
        "thinker/audio/config.json",
        published_config::AUDIO_CONFIG,
    )?;
    read_audio_spec(&audio)?;
    config_at(
        tree,
        "thinker/audio/preprocessor_config.json",
        published_config::AUDIO_PREPROCESSOR,
    )?;
    Ok(())
}

fn check_thinker_headers(tree: &Loaded) -> Result<()> {
    let index = read_weight_index(tree, "thinker/model.safetensors.index.json")?;
    ensure!(
        index
            .metadata
            .as_object()
            .is_some_and(|object| object.is_empty()),
        "thinker index metadata"
    );
    ensure!(
        index.tensors.len() == 1807,
        "thinker index {}",
        index.tensors.len()
    );
    let headers = headers_for_index(tree, "thinker", &index)?;
    let mut files = v15_files();
    files.push("visual.safetensors".to_string());
    file_set_eq("thinker index files", &headers, &files)?;
    index_agrees(&label(tree.name, "thinker"), &index, &headers)?;
    let v15 = v15_files();
    for file in &v15 {
        let header = headers
            .get(file)
            .with_context(|| format!("missing header {file}"))?;
        if let Some(name) = header
            .tensors
            .keys()
            .find(|name| name.starts_with("model.visual"))
        {
            bail!("{file} contains {name}");
        }
    }
    let union = union_headers(&headers, &v15)?;
    ensure!(union.len() == 1456, "v15 union {}", union.len());
    ensure!(
        census_bytes(&union, HeaderDtype::F8E4M3)? == THINKER_F8_BYTES,
        "f8 bytes"
    );
    ensure!(
        census_bytes(&union, HeaderDtype::Bf16)? == THINKER_BF16_BYTES,
        "shard bf16 bytes"
    );
    ensure!(
        sum_data_end(&headers, &v15)? == THINKER_SHARD_PAYLOAD,
        "thinker shard payload"
    );
    let rels: Vec<String> = v15.iter().map(|file| format!("thinker/{file}")).collect();
    ensure!(
        sum_rel_sizes(tree, &rels)? == THINKER_V15_FILE_BYTES,
        "thinker v15 file bytes"
    );
    check_thinker_shard_union(&union)?;
    let audio_names: Vec<&String> = union
        .keys()
        .filter(|name| name.starts_with("audio_tower."))
        .collect();
    ensure!(
        audio_names.len() == 297,
        "audio_tower tensors {}",
        audio_names.len()
    );
    let shard1 = &headers
        .get("model-v15-00001-of-00016.safetensors")
        .context("model-v15-00001-of-00016.safetensors")?
        .tensors;
    for name in &audio_names {
        ensure!(shard1.contains_key(*name), "shard 1 missing {name}");
    }
    let projector_names: Vec<&String> = union
        .keys()
        .filter(|name| name.starts_with("multi_modal_projector."))
        .collect();
    ensure!(
        projector_names.len() == 4,
        "projector tensors {}",
        projector_names.len()
    );
    let shard16 = &headers
        .get("model-v15-00016-of-00016.safetensors")
        .context("model-v15-00016-of-00016.safetensors")?
        .tensors;
    for name in &projector_names {
        ensure!(shard16.contains_key(*name), "shard 16 missing {name}");
    }
    let visual = headers
        .get("visual.safetensors")
        .context("visual.safetensors")?;
    ensure!(
        visual.data_end == VISUAL_PAYLOAD,
        "visual payload {}",
        visual.data_end
    );
    expect_census("visual", &visual.tensors, &census::visual_census()?)?;
    let audio = header_at(tree, "thinker/audio/model.safetensors")?;
    ensure!(
        audio.data_end == AUDIO_PAYLOAD,
        "audio payload {}",
        audio.data_end
    );
    expect_census("audio file", &audio.tensors, &census::audio_file_census()?)?;
    let mut subset = take_prefix(&union, "audio_tower.");
    subset.append(&mut take_prefix(&union, "multi_modal_projector."));
    expect_census("audio matches shards", &audio.tensors, &subset)
}

fn check_tag(tree: &Loaded) -> Result<()> {
    config_at(tree, "config.json", published_config::ROOT_TAG)?;
    config_at(tree, "talker/config.json", published_config::TALKER_TAG)?;
    config_at(
        tree,
        "talker/CosyVoice-BlankEN/config.json",
        published_config::BLANKEN_CONFIG,
    )?;
    let blanken = header_at(tree, "talker/CosyVoice-BlankEN/model.safetensors")?;
    ensure!(
        blanken.data_end == BLANKEN_PAYLOAD,
        "BlankEN payload {}",
        blanken.data_end
    );
    check_blanken(&blanken.tensors)?;
    check_tag_cfg_conflict(
        &text_at(tree, "talker/cosyvoice3.yaml")?,
        &text_at(tree, "README_EN.md")?,
    )?;
    let notice = text_at(tree, "talker/NOTICE")?;
    require_substr("Tag/talker/NOTICE", &notice, "tag-tts")?;
    require_substr(
        "Tag/talker/NOTICE",
        &notice,
        "Copyright 2026 Adventists.ai and the tag-tts authors.",
    )?;
    require_substr("Tag/talker/NOTICE", &notice, "Fun-CosyVoice3-0.5B-2512")?;
    require_substr("Tag/talker/NOTICE", &notice, "Only llm.pt was modified")?;
    let license = text_at(tree, "talker/LICENSE")?;
    require_substr("Tag/talker/LICENSE", &license, "Apache License")?;
    require_substr("Tag/talker/LICENSE", &license, "Version 2.0, January 2004")
}

fn check_flash(tree: &Loaded) -> Result<()> {
    config_at(tree, "config.json", published_config::ROOT_FLASH)?;
    let talker = config_at(tree, "talker/config.json", published_config::FLASH_TALKER)?;
    assert_code_predictor_flags(&talker)?;
    config_at(
        tree,
        "talker/preprocessor_config.json",
        published_config::FLASH_TALKER_PREPROCESSOR,
    )?;
    config_at(
        tree,
        "talker/speech_tokenizer/config.json",
        published_config::FLASH_TOKENIZER,
    )?;
    config_at(
        tree,
        "talker/speech_tokenizer/preprocessor_config.json",
        published_config::FLASH_TOKENIZER_PREPROCESSOR,
    )?;
    let weights = header_at(tree, "talker/model.safetensors")?;
    ensure!(
        weights.data_end == FLASH_TALKER_PAYLOAD,
        "flash talker payload {}",
        weights.data_end
    );
    ensure!(
        weights
            .tensors
            .values()
            .all(|tensor| tensor.dtype == HeaderDtype::Bf16),
        "flash talker dtype"
    );
    expect_census(
        "flash talker",
        &weights.tensors,
        &census::flash_talker_census()?,
    )?;
    let tokenizer = header_at(tree, "talker/speech_tokenizer/model.safetensors")?;
    ensure!(
        tokenizer.data_end == TOKENIZER_PAYLOAD,
        "tokenizer payload {}",
        tokenizer.data_end
    );
    check_tokenizer(&tokenizer.tensors)?;
    let license = text_at(tree, "LICENSE")?;
    require_substr("Flash/LICENSE", &license, "Apache License")?;
    require_substr("Flash/LICENSE", &license, "Version 2.0, January 2004")?;
    let notice = text_at(tree, "NOTICE")?;
    require_substr("Flash/NOTICE", &notice, "Copyright 2026 Adventists.ai.")?;
    require_substr("Flash/NOTICE", &notice, "Apache License 2.0")
}

fn check_base(tree: &Loaded) -> Result<Census> {
    let index = read_weight_index(tree, "base/model.safetensors.index.json")?;
    let metadata = index.metadata.as_object().context("base metadata")?;
    ensure!(metadata.len() == 1, "base metadata keys");
    ensure!(
        metadata.get("total_size").and_then(Value::as_u64) == Some(BASE_PAYLOAD),
        "base total_size"
    );
    ensure!(
        index.tensors.len() == 1008,
        "base index {}",
        index.tensors.len()
    );
    ensure!(
        !index
            .tensors
            .keys()
            .any(|name| name.starts_with("model.visual")),
        "base index visual"
    );
    ensure!(
        !index
            .tensors
            .keys()
            .any(|name| name.ends_with(".weight_scale")),
        "base index scale"
    );
    ensure!(
        !index
            .tensors
            .values()
            .any(|file| file == "visual.safetensors"),
        "base visual file"
    );
    let headers = headers_for_index(tree, "base", &index)?;
    let files = v15_files();
    file_set_eq("base index files", &headers, &files)?;
    index_agrees("E2E/base", &index, &headers)?;
    let union = union_headers(&headers, &files)?;
    ensure!(
        sum_data_end(&headers, &files)? == BASE_PAYLOAD,
        "base payload"
    );
    let rels: Vec<String> = files.iter().map(|file| format!("base/{file}")).collect();
    ensure!(
        sum_rel_sizes(tree, &rels)? == BASE_FILE_BYTES,
        "base file bytes"
    );
    check_bf16_base_against_thinker(&union)?;
    Ok(union)
}

fn check_e2e(tree: &Loaded) -> Result<()> {
    config_at(tree, "config.json", published_config::ROOT_E2E)?;
    let talker_cfg = config_at(
        tree,
        "talker220/config.json",
        published_config::E2E_TALKER220,
    )?;
    let embed = header_at(tree, "talker220/embed.safetensors")?;
    ensure!(
        embed.data_end == EMBED_PAYLOAD,
        "embed payload {}",
        embed.data_end
    );
    check_e2e_width(&talker_cfg, &embed.tensors)?;
    expect_census("embed", &embed.tensors, &census::e2e_embed_census()?)?;
    let talker = header_at(tree, "talker220/model.safetensors")?;
    ensure!(
        talker.data_end == TALKER220_PAYLOAD,
        "talker220 payload {}",
        talker.data_end
    );
    expect_census("talker220", &talker.tensors, &census::talker220_census()?)?;
    let e2_cfg = config_at(tree, "e2/config.json", published_config::E2E_CONFIG)?;
    let readme = text_at(tree, "README.md")?;
    let steps = e2_cfg["steps"].as_i64().context("e2 steps")?;
    check_e2e_step_conflict(steps, &readme)?;
    require_substr("E2E/README.md", &readme, "Apache-2.0")?;
    let e2 = header_at(tree, "e2/model.safetensors")?;
    ensure!(e2.data_end == E2_PAYLOAD, "e2 payload {}", e2.data_end);
    expect_census("e2", &e2.tensors, &census::e2_model_census()?)?;
    check_e2_blocks(&e2_cfg, &e2.tensors)?;
    let hift = header_at(tree, "e2/hift.safetensors")?;
    ensure!(
        hift.data_end == HIFT_PAYLOAD,
        "hift payload {}",
        hift.data_end
    );
    expect_census("hift", &hift.tensors, &census::e2_hift_census()?)?;
    config_at(tree, "base/config.json", published_config::E2E_BASE)?;
    let base = check_base(tree)?;
    config_at(
        tree,
        "adapters/tag/adapter_config.json",
        published_config::E2E_ADAPTER,
    )?;
    let lora = header_at(tree, "adapters/tag/adapter_model.safetensors")?;
    ensure!(
        lora.data_end == LORA_PAYLOAD,
        "lora payload {}",
        lora.data_end
    );
    check_lora_on_bf16_base(&lora.tensors, &base)?;
    let voice = header_at(tree, "voices/chelsie.safetensors")?;
    ensure!(
        voice.data_end == CHELSIE_PAYLOAD,
        "chelsie payload {}",
        voice.data_end
    );
    expect_census("chelsie", &voice.tensors, &census::chelsie_census()?)
}

#[cfg(test)]
mod tests {
    use super::published_config::{
        AUDIO_CONFIG, E2E_BASE, E2E_CONFIG, E2E_TALKER220, FLASH_TALKER, ROOT_FLASH, THINKER_CONFIG,
    };
    use super::{
        AUDIO_PAYLOAD, BASE_PAYLOAD, BLANKEN_PAYLOAD, CHELSIE_PAYLOAD, E2_PAYLOAD, EMBED_PAYLOAD,
        FLASH_TALKER_PAYLOAD, HEADER_CAP, HIFT_PAYLOAD, HeaderDtype, LORA_PAYLOAD, TAG_FLOW_PHRASE,
        TALKER220_PAYLOAD, THINKER_BF16_BYTES, THINKER_F8_BYTES, THINKER_SHARD_PAYLOAD,
        TOKENIZER_PAYLOAD, VISUAL_PAYLOAD,
    };
    use serde_json::{Value, json};
    use std::io::{Seek, SeekFrom, Write};
    use std::path::PathBuf;

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new() -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("sophon-m0-{}-{n}", std::process::id()));
            std::fs::create_dir_all(&path).unwrap();
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn assert_err(result: super::Result<()>, needle: &str) {
        let message = format!("{:#}", result.expect_err("expected an error"));
        assert!(message.contains(needle), "{message}");
    }

    fn parse(text: &str) -> Value {
        serde_json::from_str(text).expect("embedded json")
    }

    fn dtype_bytes(census: &super::Census, dtype: HeaderDtype) -> u64 {
        census
            .values()
            .filter(|tensor| tensor.dtype == dtype)
            .map(|tensor| tensor.nbytes().unwrap())
            .sum()
    }

    #[test]
    fn embedded_configs_reject_inserted_keys_and_number_forms() {
        for (label, text) in [
            ("thinker", THINKER_CONFIG),
            ("audio", AUDIO_CONFIG),
            ("flash-root", ROOT_FLASH),
            ("flash-talker", FLASH_TALKER),
            ("e2", E2E_CONFIG),
            ("talker220", E2E_TALKER220),
            ("base", E2E_BASE),
        ] {
            super::expect_json(label, &parse(text), text).unwrap();
        }
        let mut thinker = parse(THINKER_CONFIG);
        thinker["text_config"]["rope_scaling"] = Value::Null;
        assert_err(
            super::expect_json("thinker", &thinker, THINKER_CONFIG),
            "rope_scaling",
        );
        let mut thinker = parse(THINKER_CONFIG);
        thinker["quantization_config"]["version"] = json!("0");
        assert_err(
            super::expect_json("thinker", &thinker, THINKER_CONFIG),
            "version",
        );
        let mut flash = parse(ROOT_FLASH);
        flash["talker_kind"] = json!("tag_tts");
        assert_err(
            super::expect_json("flash-root", &flash, ROOT_FLASH),
            "talker_kind",
        );
        let mut audio = parse(AUDIO_CONFIG);
        audio["audio_full_length"] = json!(true);
        assert_err(
            super::expect_json("audio", &audio, AUDIO_CONFIG),
            "audio_full_length",
        );
        assert!(parse(AUDIO_CONFIG).get("audio_full_length").is_none());
        assert_eq!(parse(E2E_BASE)["audio_full_length"], json!(true));
        let mut e2 = parse(E2E_CONFIG);
        e2["cfg"] = json!(0);
        assert_err(super::expect_json("e2", &e2, E2E_CONFIG), "cfg");
    }

    #[test]
    fn census_counts_shapes_and_byte_totals() {
        let thinker = super::census::thinker_shard_union().unwrap();
        assert_eq!(thinker.len(), 1456);
        assert_eq!(dtype_bytes(&thinker, HeaderDtype::F8E4M3), THINKER_F8_BYTES);
        assert_eq!(dtype_bytes(&thinker, HeaderDtype::Bf16), THINKER_BF16_BYTES);
        assert_eq!(THINKER_F8_BYTES + THINKER_BF16_BYTES, THINKER_SHARD_PAYLOAD);
        let q = "language_model.model.layers.0.self_attn.q_proj.weight";
        assert_eq!(thinker[q].dtype, HeaderDtype::F8E4M3);
        assert_eq!(thinker[q].shape, [8192, 5120]);
        assert_eq!(thinker[&format!("{q}_scale")].dtype, HeaderDtype::Bf16);
        assert_eq!(thinker[&format!("{q}_scale")].shape, [8192, 1]);
        super::check_thinker_shard_union(&thinker).unwrap();

        let visual = super::census::visual_census().unwrap();
        assert_eq!(visual.len(), 351);
        assert_eq!(dtype_bytes(&visual, HeaderDtype::Bf16), VISUAL_PAYLOAD);
        assert_eq!(
            visual["model.visual.patch_embed.proj.weight"].shape,
            [1152, 3, 2, 16, 16]
        );

        let audio = super::census::audio_file_census().unwrap();
        assert_eq!(audio.len(), 301);
        assert_eq!(dtype_bytes(&audio, HeaderDtype::Bf16), AUDIO_PAYLOAD);

        let base = super::census::base_bf16_census().unwrap();
        assert_eq!(base.len(), 1008);
        assert_eq!(dtype_bytes(&base, HeaderDtype::Bf16), BASE_PAYLOAD);
        super::check_bf16_base_against_thinker(&base).unwrap();

        let blanken = super::census::blanken_census().unwrap();
        assert_eq!(blanken.len(), 290);
        assert_eq!(dtype_bytes(&blanken, HeaderDtype::Bf16), BLANKEN_PAYLOAD);
        assert_eq!(blanken["model.layers.0.self_attn.q_proj.bias"].shape, [896]);
        super::check_blanken(&blanken).unwrap();

        let flash = super::census::flash_talker_census().unwrap();
        assert_eq!(flash.len(), 480);
        assert!(
            flash
                .values()
                .all(|tensor| tensor.dtype == HeaderDtype::Bf16)
        );
        assert_eq!(dtype_bytes(&flash, HeaderDtype::Bf16), FLASH_TALKER_PAYLOAD);
        let predictor = parse(FLASH_TALKER);
        super::assert_code_predictor_flags(&predictor).unwrap();

        let tokenizer = super::census::flash_tokenizer_census().unwrap();
        assert_eq!(tokenizer.len(), 496);
        assert_eq!(dtype_bytes(&tokenizer, HeaderDtype::F32), TOKENIZER_PAYLOAD);
        super::check_tokenizer(&tokenizer).unwrap();

        let talker = super::census::talker220_census().unwrap();
        assert_eq!(talker.len(), 367);
        assert_eq!(talker["tin.0.weight"].shape, [1024, 2560]);
        assert_eq!(dtype_bytes(&talker, HeaderDtype::F32), TALKER220_PAYLOAD);

        let embed = super::census::e2e_embed_census().unwrap();
        assert_eq!(embed.len(), 1);
        assert_eq!(dtype_bytes(&embed, HeaderDtype::Bf16), EMBED_PAYLOAD);
        super::check_e2e_width(&parse(E2E_TALKER220), &embed).unwrap();

        let e2 = super::census::e2_model_census().unwrap();
        assert_eq!(e2.len(), 609);
        assert_eq!(dtype_bytes(&e2, HeaderDtype::F32), E2_PAYLOAD);
        super::check_e2_blocks(&parse(E2E_CONFIG), &e2).unwrap();

        let hift = super::census::e2_hift_census().unwrap();
        assert_eq!(hift.len(), 328);
        assert_eq!(
            hift["conv_pre.parametrizations.weight.original1"].shape,
            [512, 80, 5]
        );
        assert_eq!(dtype_bytes(&hift, HeaderDtype::F32), HIFT_PAYLOAD);

        let lora = super::census::lora_census().unwrap();
        assert_eq!(lora.len(), 896);
        let a = "base_model.model.language_model.model.layers.0.self_attn.q_proj.lora_A.weight";
        assert_eq!(lora[a].dtype, HeaderDtype::F32);
        assert_eq!(lora[a].shape, [16, 5120]);
        assert_eq!(dtype_bytes(&lora, HeaderDtype::F32), LORA_PAYLOAD);
        super::check_lora_on_bf16_base(&lora, &base).unwrap();

        let voice = super::census::chelsie_census().unwrap();
        assert_eq!(voice.len(), 12);
        assert_eq!(voice["prompt_mel.en"].shape, [1, 80, 216]);
        assert_eq!(dtype_bytes(&voice, HeaderDtype::F32), CHELSIE_PAYLOAD);
    }

    #[test]
    fn thinker_rejects_bf16_linear_missing_scale_visual_and_norm_dtype() {
        let q = "language_model.model.layers.0.self_attn.q_proj.weight";
        let mut bf16 = super::census::thinker_shard_union().unwrap();
        bf16.get_mut(q).unwrap().dtype = HeaderDtype::Bf16;
        assert_err(super::check_thinker_shard_union(&bf16), q);

        let mut missing = super::census::thinker_shard_union().unwrap();
        missing.remove(&format!("{q}_scale"));
        assert_err(super::check_thinker_shard_union(&missing), "_scale");

        let mut visual = super::census::thinker_shard_union().unwrap();
        visual.insert(
            "model.visual.pos_embed.weight".to_string(),
            super::TensorHeader::new(HeaderDtype::Bf16, &[2304, 1152]).unwrap(),
        );
        assert_err(super::check_thinker_shard_union(&visual), "model.visual");

        let mut norm = super::census::thinker_shard_union().unwrap();
        norm.get_mut("language_model.model.layers.0.self_attn.q_norm.weight")
            .unwrap()
            .dtype = HeaderDtype::F8E4M3;
        assert_err(super::check_thinker_shard_union(&norm), "q_norm");
    }

    #[test]
    fn lora_rejects_fp8_thinker_as_base_and_blanken_rejects_lm_head() {
        let lora = super::census::lora_census().unwrap();
        let thinker = super::census::thinker_shard_union().unwrap();
        assert_err(
            super::check_lora_on_bf16_base(&lora, &thinker),
            "base dtype",
        );

        let mut blanken = super::census::blanken_census().unwrap();
        blanken.insert(
            "lm_head.weight".to_string(),
            super::TensorHeader::new(HeaderDtype::Bf16, &[151936, 896]).unwrap(),
        );
        assert_err(super::check_blanken(&blanken), "lm_head");
    }

    #[test]
    fn tokenizer_rejects_a_deleted_encoder_tensor() {
        let mut tokenizer = super::census::flash_tokenizer_census().unwrap();
        let name = tokenizer
            .keys()
            .find(|name| name.starts_with("encoder."))
            .unwrap()
            .clone();
        tokenizer.remove(&name);
        assert_err(super::check_tokenizer(&tokenizer), "encoder");
    }

    #[test]
    fn e2e_width_stays_distinct_from_hidden_size() {
        let config = parse(E2E_TALKER220);
        let mut embed = super::census::e2e_embed_census().unwrap();
        embed.get_mut("emb").unwrap().shape = vec![151936, 16];
        assert_err(super::check_e2e_width(&config, &embed), "emb shape");
        let mut widened = config.clone();
        widened["hidden_size"] = json!(2560);
        let embed = super::census::e2e_embed_census().unwrap();
        assert_err(super::check_e2e_width(&widened, &embed), "hidden_size");
    }

    #[test]
    fn tag_cfg_and_e2e_step_conflicts_both_stand() {
        let yaml = "training_cfg_rate: 0.2\ninference_cfg_rate: 0.7\n";
        super::check_tag_cfg_conflict(yaml, TAG_FLOW_PHRASE).unwrap();
        assert_err(
            super::check_tag_cfg_conflict("inference_cfg_rate: 0.0\n", TAG_FLOW_PHRASE),
            "0.0",
        );
        assert_err(
            super::check_tag_cfg_conflict(
                "training_cfg_rate: 0.7\ninference_cfg_rate: 0.0\n",
                TAG_FLOW_PHRASE,
            ),
            "0.0",
        );
        assert_err(
            super::check_tag_cfg_conflict(yaml, "4 steps"),
            "README flow line",
        );
        super::check_e2e_step_conflict(4, "a 2-step decoder").unwrap();
        assert_err(
            super::check_e2e_step_conflict(2, "a 2-step decoder"),
            "steps",
        );
        assert_err(
            super::check_e2e_step_conflict(4, "four steps"),
            "README step line",
        );
    }

    #[test]
    fn flash_weights_stay_bf16_when_use_bfloat16_is_false() {
        let config = parse(FLASH_TALKER);
        super::assert_code_predictor_flags(&config).unwrap();
        let mut weights = super::census::flash_talker_census().unwrap();
        weights.get_mut("talker.model.norm.weight").unwrap().dtype = HeaderDtype::F32;
        assert_err(
            super::expect_census(
                "flash",
                &weights,
                &super::census::flash_talker_census().unwrap(),
            ),
            "talker.model.norm.weight",
        );
    }

    #[test]
    fn listed_tree_totals_and_absent_licence_files() {
        fn sum(files: &[super::tree_files::ListedFile]) -> u64 {
            files.iter().map(|file| file.size).sum()
        }
        fn has(files: &[super::tree_files::ListedFile], rel: &str) -> bool {
            files.iter().any(|file| file.rel == rel)
        }
        assert_eq!(super::tree_files::TAG_FILES.len(), 68);
        assert_eq!(super::tree_files::TAG_DIRS.len(), 7);
        assert_eq!(sum(super::tree_files::TAG_FILES), 44614290558);
        assert_eq!(super::tree_files::FLASH_FILES.len(), 56);
        assert_eq!(super::tree_files::FLASH_DIRS.len(), 6);
        assert_eq!(sum(super::tree_files::FLASH_FILES), 40888825603);
        assert_eq!(super::tree_files::E2E_FILES.len(), 74);
        assert_eq!(super::tree_files::E2E_DIRS.len(), 9);
        assert_eq!(sum(super::tree_files::E2E_FILES), 108290246270);
        assert!(!has(super::tree_files::TAG_FILES, "LICENSE"));
        assert!(has(super::tree_files::TAG_FILES, "talker/LICENSE"));
        assert!(has(super::tree_files::FLASH_FILES, "LICENSE"));
        assert!(has(super::tree_files::FLASH_FILES, "NOTICE"));
        assert!(!has(super::tree_files::E2E_FILES, "LICENSE"));
        assert!(!has(super::tree_files::E2E_FILES, "NOTICE"));
    }

    fn write_header(dir: &TempDir, name: &str, header: &Value, payload: u64) -> PathBuf {
        let json = serde_json::to_vec(header).unwrap();
        let path = dir.path.join(name);
        let mut file = std::fs::File::create(&path).unwrap();
        let len = u64::try_from(json.len()).unwrap();
        file.write_all(&len.to_le_bytes()).unwrap();
        file.write_all(&json).unwrap();
        file.set_len(8 + len + payload).unwrap();
        path
    }

    fn tensor(dtype: &str, shape: &[u64], start: u64, end: u64) -> Value {
        json!({"dtype": dtype, "shape": shape, "data_offsets": [start, end]})
    }

    #[test]
    fn header_reader_checks_dtype_span_and_file_length() {
        let dir = TempDir::new();
        let header = json!({
            "__metadata__": {"format": "pt"},
            "w": tensor("F32", &[1], 0, 4)
        });
        let path = write_header(&dir, "ok.safetensors", &header, 4);
        let read = super::read_safetensors_header(&path).unwrap();
        assert_eq!(read.tensors.len(), 1);
        assert!(!read.tensors.contains_key("__metadata__"));
        assert_eq!(read.tensors["w"].dtype, HeaderDtype::F32);
        assert_eq!(read.data_end, 4);
        let len = read.file_len;
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(len - 1)
            .unwrap();
        assert_err(
            super::read_safetensors_header(&path).map(|_| ()),
            "file length",
        );
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(len + 1)
            .unwrap();
        assert_err(
            super::read_safetensors_header(&path).map(|_| ()),
            "file length",
        );

        let unknown = json!({"w": tensor("F64", &[1], 0, 4)});
        let path = write_header(&dir, "dtype.safetensors", &unknown, 4);
        assert_err(
            super::read_safetensors_header(&path).map(|_| ()),
            "unknown dtype",
        );

        let overlap = json!({
            "a": tensor("F32", &[1], 0, 4),
            "b": tensor("F32", &[1], 0, 4)
        });
        let path = write_header(&dir, "overlap.safetensors", &overlap, 4);
        assert_err(
            super::read_safetensors_header(&path).map(|_| ()),
            "gap or overlap",
        );

        let gap = json!({
            "a": tensor("F32", &[1], 0, 4),
            "b": tensor("F32", &[1], 8, 12)
        });
        let path = write_header(&dir, "gap.safetensors", &gap, 12);
        assert_err(
            super::read_safetensors_header(&path).map(|_| ()),
            "gap or overlap",
        );

        let short = json!({"w": tensor("F32", &[1], 0, 2)});
        let path = write_header(&dir, "short.safetensors", &short, 2);
        assert_err(super::read_safetensors_header(&path).map(|_| ()), "span");

        let path = dir.path.join("cap.safetensors");
        std::fs::File::create(&path)
            .unwrap()
            .write_all(&(HEADER_CAP + 1).to_le_bytes())
            .unwrap();
        assert_err(
            super::read_safetensors_header(&path).map(|_| ()),
            "header length",
        );
    }

    fn parse_bytes(json: &str, payload: u64) -> super::Result<()> {
        let header_len = u64::try_from(json.len()).unwrap();
        super::parse_header(header_len, json.as_bytes(), 8 + header_len + payload).map(|_| ())
    }

    #[test]
    fn duplicate_header_keys_are_rejected() {
        let duplicate_tensor = concat!(
            r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"#,
            r#""w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#
        );
        assert_err(parse_bytes(duplicate_tensor, 4), "duplicate tensor w");
        let duplicate_field =
            r#"{"w":{"dtype":"F32","dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        assert_err(parse_bytes(duplicate_field, 4), "w duplicate key dtype");
    }

    #[test]
    fn copy_safetensors_reads_one_span() {
        let dir = TempDir::new();
        let header = json!({
            "a": tensor("F32", &[1], 0, 4),
            "b": tensor("BF16", &[2], 4, 8)
        });
        let path = write_header(&dir, "one.safetensors", &header, 8);
        let read = super::read_safetensors_header(&path).unwrap();
        let data_start = 8 + read.header_len;
        let mut file = std::fs::File::options().write(true).open(&path).unwrap();
        file.seek(SeekFrom::Start(data_start + 4)).unwrap();
        file.write_all(&[0x11, 0x22, 0x33, 0x44]).unwrap();
        let mapped = super::MappedSafetensors::open(&path).unwrap();
        let copied = mapped.copy("b").unwrap();
        assert_eq!(copied.dtype, HeaderDtype::Bf16);
        assert_eq!(copied.shape, vec![2]);
        assert_eq!(copied.bytes, vec![0x11, 0x22, 0x33, 0x44]);
        let other = mapped.copy("a").unwrap();
        assert_eq!(other.bytes, vec![0, 0, 0, 0]);
        assert!(mapped.copy("missing").is_err());
    }

    #[test]
    fn flash_encoder_names_reject_only_the_225_encoder_keys() {
        let census = super::census::flash_tokenizer_census().unwrap();
        let encoders: Vec<_> = census
            .keys()
            .filter(|name| name.starts_with("encoder."))
            .cloned()
            .collect();
        assert_eq!(encoders.len(), 225);
        for name in &encoders {
            let err = super::reject_flash_encoder_names([name.as_str()]).unwrap_err();
            assert!(err.to_string().contains(name), "{name} {err}");
        }
        let decoder = census
            .keys()
            .find(|name| name.starts_with("decoder."))
            .unwrap();
        super::reject_flash_encoder_names([decoder.as_str()]).unwrap();
        super::reject_flash_encoder_names(std::iter::empty::<&str>()).unwrap();
        super::reject_flash_encoder_names(["encoder.not_a_real_key"]).unwrap();
    }

    #[test]
    #[ignore = "requires FF_SOPHON_ROOT"]
    fn sophon_flash_encoder_header_is_rejected() {
        let root = std::env::var_os("FF_SOPHON_ROOT").unwrap_or_else(|| panic!("FF_SOPHON_ROOT"));
        let path = std::path::Path::new(&root)
            .join("Sophon-Realtime-32B-Flash/talker/speech_tokenizer/model.safetensors");
        let header = super::read_safetensors_header(&path).unwrap();
        let err = super::reject_flash_encoder_names(header.tensors.keys()).unwrap_err();
        assert!(
            err.to_string().contains("flash encoder key encoder."),
            "{err}"
        );
    }

    #[test]
    #[ignore = "requires FF_SOPHON_ROOT"]
    fn sophon_published_headers_match_the_contract() {
        let root = std::env::var_os("FF_SOPHON_ROOT").unwrap_or_else(|| panic!("FF_SOPHON_ROOT"));
        super::check_published_tree(std::path::Path::new(&root)).unwrap();
    }
}
