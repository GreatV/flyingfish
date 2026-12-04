use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use memmap2::{Mmap, MmapOptions};
use serde::Deserializer;
use serde::de::{DeserializeSeed, IgnoredAny, MapAccess, Visitor};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::path::Path;

pub type Census = BTreeMap<String, TensorHeader>;

pub(super) const HEADER_CAP: u64 = 64 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeaderDtype {
    F8E4M3,
    Bf16,
    F32,
}

impl HeaderDtype {
    pub(super) fn as_str(self) -> &'static str {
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
    pub spans: BTreeMap<String, (u64, u64)>,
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

pub(super) fn parse_header(
    header_len: u64,
    bytes: &[u8],
    file_len: u64,
) -> Result<SafetensorsHeader> {
    let mut decoder = serde_json::Deserializer::from_slice(bytes);
    let entries =
        Deserializer::deserialize_map(&mut decoder, HeaderVisitor).context("safetensors json")?;
    decoder.end().context("safetensors json")?;
    let mut tensors = Census::new();
    let mut spans = Vec::new();
    let mut span_map = BTreeMap::new();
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
        ensure!(
            span_map.insert(name.clone(), (start, end)).is_none(),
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
        spans: span_map,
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

pub(crate) struct CopiedTensor {
    pub dtype: HeaderDtype,
    pub shape: Vec<u64>,
    pub bytes: Vec<u8>,
}

pub(crate) struct MappedSafetensors {
    _file: File,
    map: Mmap,
    data_start: usize,
    header: SafetensorsHeader,
}

impl MappedSafetensors {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).context("open safetensors")?;
        let map = unsafe { MmapOptions::new().map(&file)? };
        let map_len = u64::try_from(map.len()).context("mmap length")?;
        ensure!(map_len >= 8, "safetensors length");
        let mut prefix = [0u8; 8];
        prefix.copy_from_slice(&map[..8]);
        let header_len = u64::from_le_bytes(prefix);
        ensure!(
            header_len <= HEADER_CAP,
            "safetensors header length {header_len}"
        );
        let header_bytes = usize::try_from(header_len).context("safetensors header length")?;
        let data_start = 8usize
            .checked_add(header_bytes)
            .context("safetensors data start")?;
        ensure!(map.len() >= data_start, "safetensors header");
        let header = parse_header(header_len, &map[8..data_start], map_len)?;
        ensure!(header.spans.len() == header.tensors.len(), "span count");
        Ok(Self {
            _file: file,
            map,
            data_start,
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
            .header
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
