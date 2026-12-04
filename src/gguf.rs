//! GGUF container reader: header, metadata and tensor index over a read-only mmap.
use anyhow::{Context, Result, bail, ensure};
use memmap2::{Mmap, MmapOptions};
use std::{
    collections::{BTreeMap, HashSet},
    fs::File,
    path::{Path, PathBuf},
};

const MAGIC: u32 = 0x4655_4747;
const DEFAULT_ALIGNMENT: u32 = 32;
const MIN_HEADER_BYTES: u64 = 24;
const MAX_TENSOR_NAME_BYTES: usize = 64;
const MAX_TENSOR_DIMS: u32 = 4;
const MIN_TENSOR_RECORD_BYTES: usize = 24; // name length + dimension count + type + offset
const MAX_META_NESTING: u32 = 16;

pub struct GgufFile {
    path: PathBuf,
    map: Mmap,
    header: GgufHeader,
    tensors: Vec<GgufTensor>,
    tensor_order: Vec<usize>,
    data_start: u64,
    orig_shapes: BTreeMap<String, Vec<u32>>,
}

#[derive(Debug)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: usize,
    pub alignment: u32,
    pub architecture: Option<String>,
}

#[derive(Debug)]
pub struct GgufTensor {
    pub name: String,
    pub ggml_type: GgmlType,
    pub dims: Vec<u64>,
    pub offset: u64,
    pub nbytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum GgmlType {
    F32,
    F16,
    Bf16,
    Q4_0,
    Other(u32),
}

impl GgmlType {
    pub fn block_size(self) -> Option<usize> {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => Some(1),
            Self::Q4_0 => Some(32),
            Self::Other(_) => None,
        }
    }

    pub fn block_bytes(self) -> Option<usize> {
        match self {
            Self::F32 => Some(4),
            Self::F16 | Self::Bf16 => Some(2),
            Self::Q4_0 => Some(18),
            Self::Other(_) => None,
        }
    }

    fn from_u32(code: u32) -> Self {
        match code {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            30 => Self::Bf16,
            other => Self::Other(other),
        }
    }
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let len = file
            .metadata()
            .with_context(|| format!("stat {}", path.display()))?
            .len();
        ensure!(len >= MIN_HEADER_BYTES, "truncated GGUF: {len} bytes");
        let map = unsafe { MmapOptions::new().map(&file)? };
        let parsed = parse(&map)?;
        Ok(Self {
            path: path.to_owned(),
            map,
            header: parsed.header,
            tensors: parsed.tensors,
            tensor_order: parsed.tensor_order,
            data_start: parsed.data_start,
            orig_shapes: parsed.orig_shapes,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn data(&self) -> &[u8] {
        &self.map
    }

    /// Absolute file offset of the first tensor byte.
    pub fn data_start(&self) -> u64 {
        self.data_start
    }

    /// The `comfy.gguf.orig_shape.<tensor>` value: the original shape of a packed tensor.
    pub fn orig_shape(&self, tensor: &str) -> Option<&[u32]> {
        self.orig_shapes.get(tensor).map(Vec::as_slice)
    }

    pub fn header(&self) -> &GgufHeader {
        &self.header
    }

    pub fn tensor(&self, name: &str) -> Option<&GgufTensor> {
        let pos = self
            .tensor_order
            .binary_search_by(|&idx| self.tensors[idx].name.as_str().cmp(name))
            .ok()?;
        Some(&self.tensors[self.tensor_order[pos]])
    }

    pub fn tensors(&self) -> impl Iterator<Item = &GgufTensor> {
        self.tensors.iter()
    }
}

struct SliceReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> SliceReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn pos(&self) -> usize {
        self.pos
    }

    fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn take(&mut self, n: usize, what: &str) -> Result<&'a [u8]> {
        let left = self.buf.len() - self.pos;
        ensure!(
            n <= left,
            "truncated GGUF: {what} needs {n} bytes, {left} left"
        );
        let out = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(out)
    }

    fn u8(&mut self, what: &str) -> Result<u8> {
        Ok(self.take(1, what)?[0])
    }

    fn u32(&mut self, what: &str) -> Result<u32> {
        let b = self.take(4, what)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self, what: &str) -> Result<i32> {
        Ok(self.u32(what)? as i32)
    }

    fn u64(&mut self, what: &str) -> Result<u64> {
        let b = self.take(8, what)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn str(&mut self, what: &str) -> Result<&'a str> {
        let len = usize::try_from(self.u64(what)?).context("GGUF string length overflow")?;
        let bytes = self.take(len, what)?;
        std::str::from_utf8(bytes).with_context(|| format!("invalid UTF-8 in {what}"))
    }

    fn bounded_str(&mut self, max_len: usize, what: &str) -> Result<&'a str> {
        let len = usize::try_from(self.u64(what)?).context("GGUF string length overflow")?;
        ensure!(
            len <= max_len,
            "{what} is {len} bytes, over the {max_len}-byte limit"
        );
        let bytes = self.take(len, what)?;
        std::str::from_utf8(bytes).with_context(|| format!("invalid UTF-8 in {what}"))
    }
}

fn ensure_capacity(
    remaining: usize,
    count: usize,
    bytes_per_item: usize,
    what: &str,
) -> Result<()> {
    ensure!(
        count <= remaining / bytes_per_item,
        "truncated GGUF: {what} needs at least {} bytes, {remaining} left",
        count.saturating_mul(bytes_per_item)
    );
    Ok(())
}

struct ParsedGguf {
    header: GgufHeader,
    tensors: Vec<GgufTensor>,
    tensor_order: Vec<usize>,
    data_start: u64,
    orig_shapes: BTreeMap<String, Vec<u32>>,
}

fn parse(buf: &[u8]) -> Result<ParsedGguf> {
    let mut r = SliceReader::new(buf);
    let magic = r.u32("magic")?;
    ensure!(magic == MAGIC, "bad GGUF magic {magic:#010x}");
    let version = r.u32("version")?;
    ensure!(
        version == 2 || version == 3,
        "unsupported GGUF version {version}"
    );
    let tensor_count =
        usize::try_from(r.u64("tensor count")?).context("GGUF tensor count overflow")?;
    let kv_count =
        usize::try_from(r.u64("metadata count")?).context("GGUF metadata count overflow")?;
    ensure!(
        tensor_count <= buf.len(),
        "tensor count {tensor_count} exceeds the {}-byte file",
        buf.len()
    );
    ensure_capacity(r.remaining(), kv_count, 13, "metadata index")?;

    let mut alignment = DEFAULT_ALIGNMENT;
    let mut architecture = None;
    let mut orig_shapes = BTreeMap::new();
    let mut seen_keys = HashSet::new();
    for _ in 0..kv_count {
        let key = r.str("metadata key")?;
        ensure!(seen_keys.insert(key), "duplicate metadata key {key:?}");
        let value_type = r.u32("metadata value type")?;
        if key == "general.alignment" {
            ensure!(
                value_type == 4,
                "metadata {key:?} must be u32 (type 4), got type {value_type}"
            );
            alignment = r.u32(key)?;
        } else if key == "general.architecture" {
            ensure!(
                value_type == 8,
                "metadata {key:?} must be string (type 8), got type {value_type}"
            );
            architecture = Some(r.str(key)?.to_owned());
        } else if let Some(name) = key.strip_prefix("comfy.gguf.orig_shape.") {
            ensure!(!name.is_empty(), "metadata {key:?} has empty tensor name");
            match value_type {
                5 => {
                    let v = r.i32(key)?;
                    ensure!(v > 0, "metadata {key:?} has non-positive value {v}");
                    orig_shapes.insert(name.to_owned(), vec![v as u32]);
                }
                9 => {
                    let element_type = r.u32("array element type")?;
                    ensure!(
                        element_type == 5,
                        "metadata {key:?} array must hold i32 (type 5), got type {element_type}"
                    );
                    let len = usize::try_from(r.u64("array length")?)
                        .context("GGUF array length overflow")?;
                    ensure!(len > 0, "metadata {key:?} has empty shape array");
                    ensure_capacity(r.remaining(), len, 4, "metadata i32 array")?;
                    let mut dims = Vec::with_capacity(len);
                    for _ in 0..len {
                        let v = r.i32(key)?;
                        ensure!(v > 0, "metadata {key:?} has a non-positive dimension");
                        dims.push(v as u32);
                    }
                    orig_shapes.insert(name.to_owned(), dims);
                }
                other => bail!(
                    "metadata {key:?} must be i32 (type 5) or i32 array (type 9), got type {other}"
                ),
            }
        } else {
            skip_meta_value(&mut r, value_type, key, 0)?;
        }
    }

    ensure!(
        alignment > 0 && alignment.is_multiple_of(8),
        "invalid GGUF alignment {alignment}"
    );

    ensure_capacity(
        r.remaining(),
        tensor_count,
        MIN_TENSOR_RECORD_BYTES,
        "tensor index",
    )?;
    let mut tensors = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = r
            .bounded_str(MAX_TENSOR_NAME_BYTES, "tensor name")?
            .to_owned();
        ensure!(!name.is_empty(), "GGUF tensor name is empty");
        let n_dimensions = r.u32("tensor dimension count")?;
        ensure!(
            n_dimensions <= MAX_TENSOR_DIMS,
            "tensor {name:?} has {n_dimensions} dimensions, at most {MAX_TENSOR_DIMS} allowed"
        );
        ensure_capacity(
            r.remaining(),
            n_dimensions as usize,
            8,
            "tensor dimension list",
        )?;
        let mut dims = Vec::with_capacity(n_dimensions as usize);
        for _ in 0..n_dimensions {
            dims.push(r.u64("tensor dimension")?);
        }
        let ggml_type = GgmlType::from_u32(r.u32("tensor type")?);
        let offset = r.u64("tensor offset")?;
        let nbytes = tensor_nbytes(&name, ggml_type, &dims)?;
        ensure!(
            offset.is_multiple_of(u64::from(alignment)),
            "tensor {name:?} offset {offset} is not a multiple of alignment {alignment}"
        );
        tensors.push(GgufTensor {
            name,
            ggml_type,
            dims,
            offset,
            nbytes,
        });
    }

    let pos = r.pos() as u64;
    let data_start =
        pos + (u64::from(alignment) - pos % u64::from(alignment)) % u64::from(alignment);
    ensure!(
        data_start <= buf.len() as u64,
        "truncated GGUF: tensor data starts at byte {data_start} of {}",
        buf.len()
    );
    let mut spans: Vec<(u64, u64, usize)> = Vec::with_capacity(tensors.len());
    for (idx, t) in tensors.iter().enumerate() {
        let start = data_start
            .checked_add(t.offset)
            .context("GGUF tensor offset overflow")?;
        let end = start
            .checked_add(t.nbytes as u64)
            .context("GGUF tensor range overflow")?;
        ensure!(
            end <= buf.len() as u64,
            "tensor {:?} range {start}..{end} is outside the {}-byte file",
            t.name,
            buf.len()
        );
        if t.nbytes > 0 {
            spans.push((t.offset, t.offset + t.nbytes as u64, idx));
        }
    }
    spans.sort_unstable_by_key(|&(start, end, _)| (start, end));
    for pair in spans.windows(2) {
        let (prev_start, prev_end, prev_idx) = pair[0];
        let (cur_start, cur_end, cur_idx) = pair[1];
        ensure!(
            prev_end <= cur_start,
            "overlapping GGUF tensor data: {:?} ({prev_start}..{prev_end}) overlaps {:?} ({cur_start}..{cur_end})",
            tensors[prev_idx].name,
            tensors[cur_idx].name
        );
    }

    let mut tensor_order: Vec<usize> = (0..tensors.len()).collect();
    tensor_order.sort_unstable_by(|&a, &b| tensors[a].name.cmp(&tensors[b].name));
    for pair in tensor_order.windows(2) {
        ensure!(
            tensors[pair[0]].name != tensors[pair[1]].name,
            "duplicate tensor name {:?}",
            tensors[pair[0]].name
        );
    }

    Ok(ParsedGguf {
        header: GgufHeader {
            version,
            tensor_count,
            alignment,
            architecture,
        },
        tensors,
        tensor_order,
        data_start,
        orig_shapes,
    })
}

fn scalar_meta_width(value_type: u32) -> Option<usize> {
    match value_type {
        0 | 1 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn skip_meta_value(r: &mut SliceReader<'_>, value_type: u32, key: &str, depth: u32) -> Result<()> {
    ensure!(
        depth <= MAX_META_NESTING,
        "metadata {key:?} nests deeper than {MAX_META_NESTING} arrays"
    );
    if let Some(width) = scalar_meta_width(value_type) {
        r.take(width, key)?;
        return Ok(());
    }
    match value_type {
        7 => {
            let b = r.u8(key)?;
            ensure!(
                b == 0 || b == 1,
                "metadata {key:?} has invalid bool value {b}"
            );
            Ok(())
        }
        8 => {
            r.str(key)?;
            Ok(())
        }
        9 => {
            let element_type = r.u32("array element type")?;
            let len =
                usize::try_from(r.u64("array length")?).context("GGUF array length overflow")?;
            if let Some(width) = scalar_meta_width(element_type) {
                ensure_capacity(r.remaining(), len, width, "metadata array")?;
                r.take(len * width, key)?;
                return Ok(());
            }
            match element_type {
                7 => {
                    ensure_capacity(r.remaining(), len, 1, "metadata bool array")?;
                    for &b in r.take(len, key)? {
                        ensure!(
                            b == 0 || b == 1,
                            "metadata {key:?} has invalid bool value {b}"
                        );
                    }
                    Ok(())
                }
                8 => {
                    ensure_capacity(r.remaining(), len, 8, "metadata string array")?;
                    for _ in 0..len {
                        r.str(key)?;
                    }
                    Ok(())
                }
                9 => {
                    ensure_capacity(r.remaining(), len, 12, "metadata nested array")?;
                    for _ in 0..len {
                        skip_meta_value(r, 9, key, depth + 1)?;
                    }
                    Ok(())
                }
                other => bail!("metadata {key:?} has unknown array element type {other}"),
            }
        }
        other => bail!("metadata {key:?} has unknown value type {other}"),
    }
}

fn tensor_nbytes(name: &str, ggml_type: GgmlType, dims: &[u64]) -> Result<usize> {
    let (block_size, block_bytes) = match (ggml_type.block_size(), ggml_type.block_bytes()) {
        (Some(size), Some(bytes)) => (size as u128, bytes as u128),
        _ => bail!("tensor {name:?} has unsupported type {ggml_type:?}"),
    };
    ensure!(!dims.is_empty(), "tensor {name:?} has zero dimensions");
    for &d in dims {
        ensure!(d > 0, "tensor {name:?} has a zero dimension");
    }
    ensure!(
        u128::from(dims[0]).is_multiple_of(block_size),
        "tensor {name:?} innermost dimension {} is not a multiple of block size {block_size}",
        dims[0]
    );
    let elements = dims
        .iter()
        .try_fold(1u128, |acc, &d| acc.checked_mul(u128::from(d)))
        .context("GGUF tensor element count overflow")?;
    let nbytes = (elements / block_size)
        .checked_mul(block_bytes)
        .context("GGUF tensor byte count overflow")?;
    usize::try_from(nbytes).with_context(|| format!("tensor {name:?} is {nbytes} bytes, too large"))
}

#[cfg(test)]
#[path = "gguf_tests.rs"]
mod tests;
