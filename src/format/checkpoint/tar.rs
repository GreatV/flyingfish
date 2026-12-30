use super::StoredTensor;
use anyhow::{Context, Result, bail, ensure};
use std::collections::{BTreeMap, BTreeSet};

struct CheckpointBytes<'a> {
    data: &'a [u8],
    position: usize,
}

impl<'a> CheckpointBytes<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let end = self
            .position
            .checked_add(count)
            .context("checkpoint offset overflow")?;
        let bytes = self
            .data
            .get(self.position..end)
            .context("truncated checkpoint record")?;
        self.position = end;
        Ok(bytes)
    }
    fn number(&mut self, width: usize) -> Result<usize> {
        ensure!(width <= 8, "checkpoint integer width");
        let mut bytes = [0u8; 8];
        bytes[..width].copy_from_slice(self.take(width)?);
        Ok(usize::try_from(u64::from_le_bytes(bytes))?)
    }
    fn signature(&mut self, expected: usize) -> Result<()> {
        ensure!(self.number(4)? == expected, "invalid ZIP signature");
        Ok(())
    }
}

pub(crate) fn tar_member_bytes<'a>(data: &'a [u8], name: &str) -> Result<&'a [u8]> {
    Ok(&data[tar_member(data, name)?])
}

pub(crate) fn tar_member(data: &[u8], name: &str) -> Result<std::ops::Range<usize>> {
    tar_member_matching(data, name, |member| member == name)
}

pub(crate) fn tar_member_suffix(data: &[u8], suffix: &str) -> Result<std::ops::Range<usize>> {
    tar_member_matching(data, suffix, |member| member.ends_with(suffix))
}

fn tar_member_matching(
    data: &[u8],
    name: &str,
    matches: impl Fn(&str) -> bool,
) -> Result<std::ops::Range<usize>> {
    let mut position = 0usize;
    while position + 512 <= data.len() {
        let header = &data[position..position + 512];
        if header.iter().all(|&byte| byte == 0) {
            break;
        }
        ensure!(
            &header[257..262] == b"ustar",
            "tar member header is not ustar"
        );
        let field = |range: std::ops::Range<usize>| -> Result<&str> {
            let bytes = &header[range];
            let end = bytes
                .iter()
                .position(|&byte| byte == 0)
                .unwrap_or(bytes.len());
            Ok(std::str::from_utf8(&bytes[..end])?)
        };
        let member = field(0..100)?;
        let size_text = field(124..136)?;
        ensure!(
            !size_text.is_empty() && size_text.bytes().all(|b| b.is_ascii_digit() || b == b' '),
            "tar member size is not octal: {member}"
        );
        let size = usize::from_str_radix(size_text.trim_matches(' '), 8)
            .with_context(|| format!("tar member size parse: {member}"))?;
        let typeflag = header[156];
        ensure!(
            typeflag == b'0' || typeflag == 0,
            "tar member is not a regular file: {member}"
        );
        let data_start = position + 512;
        let data_stop = data_start
            .checked_add(size)
            .context("tar member size overflow")?;
        ensure!(data_stop <= data.len(), "tar member truncated: {member}");
        if matches(member) {
            return Ok(data_start..data_stop);
        }
        position = data_start + size.div_ceil(512) * 512;
    }
    bail!("tar member missing: {name}")
}

fn stored_zip_entries(data: &[u8]) -> Result<BTreeMap<String, std::ops::Range<usize>>> {
    ensure!(data.len() >= 22, "truncated ZIP end record");
    let end = (data.len().saturating_sub(65557)..=data.len() - 22)
        .rev()
        .find(|&i| data[i..i + 4] == [0x50, 0x4b, 5, 6])
        .context("ZIP end record missing")?;
    let mut tail = CheckpointBytes {
        data,
        position: end + 4,
    };
    ensure!(
        tail.number(2)? == 0 && tail.number(2)? == 0,
        "multi-disk ZIP unsupported"
    );
    let entries = tail.number(2)?;
    ensure!(
        entries > 0 && entries < 4096 && tail.number(2)? == entries,
        "ZIP entry count"
    );
    let directory_bytes = tail.number(4)?;
    let directory_offset = tail.number(4)?;
    let comment = tail.number(2)?;
    tail.take(comment)?;
    ensure!(tail.position == data.len(), "trailing ZIP bytes");
    let directory_end = directory_offset
        .checked_add(directory_bytes)
        .context("ZIP directory overflow")?;
    ensure!(directory_end <= end, "ZIP directory exceeds end record");
    if directory_end != end {
        let mut zip64 = CheckpointBytes {
            data,
            position: directory_end,
        };
        zip64.signature(0x06064b50)?;
        ensure!(zip64.number(8)? == 44, "ZIP64 record length");
        zip64.take(4)?;
        ensure!(
            zip64.number(4)? == 0 && zip64.number(4)? == 0,
            "ZIP64 disk count"
        );
        ensure!(
            zip64.number(8)? == entries && zip64.number(8)? == entries,
            "ZIP64 entry count mismatch"
        );
        ensure!(
            zip64.number(8)? == directory_bytes && zip64.number(8)? == directory_offset,
            "ZIP64 directory mismatch"
        );
        zip64.signature(0x07064b50)?;
        ensure!(
            zip64.number(4)? == 0 && zip64.number(8)? == directory_end && zip64.number(4)? == 1,
            "ZIP64 locator mismatch"
        );
        ensure!(zip64.position == end, "ZIP64 trailer length");
    }
    let mut directory = CheckpointBytes {
        data: &data[..directory_end],
        position: directory_offset,
    };
    let mut result = BTreeMap::new();
    let mut occupied = Vec::new();
    for _ in 0..entries {
        directory.signature(0x02014b50)?;
        directory.take(4)?;
        let flags = directory.number(2)?;
        ensure!(
            flags & !0x808 == 0 && directory.number(2)? == 0,
            "compressed or encrypted ZIP member"
        );
        directory.take(4)?;
        let crc = directory.number(4)?;
        let bytes = directory.number(4)?;
        ensure!(directory.number(4)? == bytes, "stored ZIP size mismatch");
        let name_len = directory.number(2)?;
        let extra_len = directory.number(2)?;
        let comment_len = directory.number(2)?;
        ensure!(directory.number(2)? == 0, "ZIP member on another disk");
        directory.take(6)?;
        let local_offset = directory.number(4)?;
        let name = std::str::from_utf8(directory.take(name_len)?)?.to_owned();
        ensure!(
            !name.is_empty()
                && name
                    .split('/')
                    .all(|p| !p.is_empty() && p != "." && p != ".." && !p.contains('\\')),
            "unsafe ZIP member name"
        );
        ensure!(extra_len == 0, "unsupported central ZIP extra fields");
        directory.take(comment_len)?;
        let mut local = CheckpointBytes {
            data: &data[..directory_offset],
            position: local_offset,
        };
        local.signature(0x04034b50)?;
        local.take(2)?;
        ensure!(
            local.number(2)? == flags && local.number(2)? == 0,
            "ZIP local flags/method mismatch"
        );
        local.take(4)?;
        let local_crc = local.number(4)?;
        let compressed = local.number(4)?;
        let uncompressed = local.number(4)?;
        let local_name_len = local.number(2)?;
        let local_extra_len = local.number(2)?;
        ensure!(
            local.take(local_name_len)? == name.as_bytes(),
            "ZIP local name mismatch"
        );
        let extra = local.take(local_extra_len)?;
        if !extra.is_empty() {
            let mut padding = CheckpointBytes {
                data: extra,
                position: 0,
            };
            ensure!(
                padding.number(2)? == 0x4246,
                "unsupported local ZIP extra field"
            );
            let count = padding.number(2)?;
            ensure!(
                padding.take(count)?.iter().all(|&b| b == b'Z') && padding.position == extra.len(),
                "invalid ZIP alignment padding"
            );
        }
        let start = local.position;
        let payload = local.take(bytes)?;
        let stop = local.position;
        let mut computed = !0u32;
        for &byte in payload {
            computed ^= u32::from(byte);
            for _ in 0..8 {
                computed = (computed >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(computed & 1));
            }
        }
        ensure!(
            (!computed) as usize == crc,
            "ZIP payload checksum mismatch: {name}"
        );
        if flags & 8 != 0 {
            ensure!(
                local_crc == 0 && compressed == 0 && uncompressed == 0,
                "ZIP descriptor local fields"
            );
            local.signature(0x08074b50)?;
            ensure!(
                local.number(4)? == crc && local.number(4)? == bytes && local.number(4)? == bytes,
                "ZIP data descriptor mismatch"
            );
        } else {
            ensure!(
                local_crc == crc && compressed == bytes && uncompressed == bytes,
                "ZIP local size/checksum mismatch"
            );
        }
        occupied.push(local_offset..local.position);
        ensure!(
            result.insert(name, start..stop).is_none(),
            "duplicate ZIP entry"
        );
    }
    ensure!(
        directory.position == directory_end,
        "ZIP directory size mismatch"
    );
    occupied.sort_by_key(|r| r.start);
    ensure!(
        occupied.first().is_some_and(|r| r.start == 0)
            && occupied.windows(2).all(|w| w[0].end == w[1].start)
            && occupied.last().is_some_and(|r| r.end == directory_offset),
        "ZIP member overlap or unindexed bytes"
    );
    Ok(result)
}

#[derive(Clone)]
enum CheckpointValue {
    Mark,
    Integer(usize),
    Float,
    String(String),
    Global(String),
    Tuple(Vec<std::rc::Rc<CheckpointValue>>),
    List(Vec<std::rc::Rc<CheckpointValue>>),
    Dictionary(BTreeMap<String, std::rc::Rc<CheckpointValue>>),
    False,
    True,
    None,
    /// Storage key, element count and element bytes (4 for `FloatStorage`, 8 for `LongStorage`).
    Storage(String, usize, usize),
    /// A tensor over a `FloatStorage` (`true`) or another storage type.
    Tensor(StoredTensor, bool),
}

impl CheckpointValue {
    fn text(&self) -> Result<&str> {
        if let Self::String(s) = self {
            Ok(s)
        } else {
            bail!("pickle expected string")
        }
    }
    fn integer(&self) -> Result<usize> {
        if let Self::Integer(i) = self {
            Ok(*i)
        } else {
            bail!("pickle expected integer")
        }
    }
    fn tuple(&self) -> Result<&[std::rc::Rc<Self>]> {
        if let Self::Tuple(v) = self {
            Ok(v)
        } else {
            bail!("pickle expected tuple")
        }
    }
    fn dictionary(&self) -> Result<&BTreeMap<String, std::rc::Rc<Self>>> {
        if let Self::Dictionary(v) = self {
            Ok(v)
        } else {
            bail!("pickle expected dictionary")
        }
    }
    /// A dictionary key: a string, or an integer in decimal.
    fn key(&self) -> Result<String> {
        match self {
            Self::String(s) => Ok(s.clone()),
            Self::Integer(i) => Ok(i.to_string()),
            _ => bail!("pickle dictionary key is neither string nor integer"),
        }
    }
}

struct CheckpointPickle<'a> {
    bytes: CheckpointBytes<'a>,
    stack: Vec<std::rc::Rc<CheckpointValue>>,
    memo: BTreeMap<usize, std::rc::Rc<CheckpointValue>>,
    entries: &'a BTreeMap<String, std::ops::Range<usize>>,
    prefix: &'a str,
    /// Storage files referenced by tensors, including storages shared by views.
    consumed: BTreeSet<String>,
    /// Root key whose dictionary is the state; `None` takes the root itself.
    select: Option<&'a str>,
}

impl CheckpointPickle<'_> {
    fn pop(&mut self) -> Result<std::rc::Rc<CheckpointValue>> {
        self.stack.pop().context("pickle stack underflow")
    }
    fn marked(&mut self) -> Result<Vec<std::rc::Rc<CheckpointValue>>> {
        let index = self
            .stack
            .iter()
            .rposition(|v| matches!(**v, CheckpointValue::Mark))
            .context("pickle MARK missing")?;
        let values = self.stack.split_off(index + 1);
        self.stack.pop();
        Ok(values)
    }
    fn reduce(&mut self) -> Result<CheckpointValue> {
        use CheckpointValue as V;
        let args = self.pop()?;
        let args = args.tuple()?;
        let callable = self.pop()?;
        let V::Global(tag) = &*callable else {
            bail!("pickle REDUCE callable")
        };
        if tag == "collections.OrderedDict" {
            ensure!(args.is_empty(), "OrderedDict constructor arguments");
            return Ok(V::Dictionary(BTreeMap::new()));
        }
        ensure!(
            tag == "torch._utils._rebuild_tensor_v2" && args.len() == 6,
            "unsupported tensor constructor"
        );
        let V::Storage(storage, count, width) = &*args[0] else {
            bail!("tensor storage missing")
        };
        ensure!(
            matches!(*args[4], V::False) && args[5].dictionary()?.is_empty(),
            "tensor grad/hooks unsupported"
        );
        let offset = args[1].integer()?;
        let shape = args[2]
            .tuple()?
            .iter()
            .map(|v| v.integer())
            .collect::<Result<Vec<_>>>()?;
        let strides = args[3]
            .tuple()?
            .iter()
            .map(|v| v.integer())
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            shape.len() <= 8 && shape.len() == strides.len(),
            "tensor rank mismatch"
        );
        let mut elements = 1usize;
        for (&dim, &stride) in shape.iter().zip(&strides).rev() {
            ensure!(dim > 0 && stride == elements, "noncontiguous stored tensor");
            elements = elements
                .checked_mul(dim)
                .context("tensor element count overflow")?;
        }
        ensure!(
            offset + elements <= *count,
            "tensor storage offset/size mismatch"
        );
        let range = self
            .entries
            .get(&format!("{}data/{storage}", self.prefix))
            .context("tensor ZIP storage missing")?;
        self.consumed
            .insert(format!("{}data/{storage}", self.prefix));
        ensure!(
            range.len()
                == count
                    .checked_mul(*width)
                    .context("tensor byte count overflow")?,
            "tensor storage byte count mismatch"
        );
        let start = range.start + offset * width;
        Ok(V::Tensor(
            StoredTensor {
                shape,
                range: start..start + elements * width,
            },
            *width == 4,
        ))
    }
    fn persistent(&mut self) -> Result<CheckpointValue> {
        use CheckpointValue as V;
        let value = self.pop()?;
        let fields = value.tuple()?;
        ensure!(
            fields.len() == 5 && fields[0].text()? == "storage",
            "unsupported persistent ID"
        );
        let width = match &*fields[1] {
            V::Global(s) if s == "torch.FloatStorage" => 4,
            V::Global(s) if s == "torch.LongStorage" => 8,
            _ => bail!("unsupported storage type"),
        };
        let name = fields[2].text()?;
        ensure!(
            !name.is_empty() && name.bytes().all(|b| b.is_ascii_digit()),
            "invalid storage key"
        );
        ensure!(
            fields[3].text()? == "cpu" || fields[3].text()? == "cuda:0",
            "unsupported stored location tag"
        );
        Ok(V::Storage(name.to_owned(), fields[4].integer()?, width))
    }
    fn set_items(&mut self, multiple: bool) -> Result<()> {
        let values = if multiple {
            self.marked()?
        } else {
            let value = self.pop()?;
            vec![self.pop()?, value]
        };
        ensure!(values.len().is_multiple_of(2), "pickle key/value count");
        let mut map = self.pop()?.dictionary()?.clone();
        for pair in values.as_chunks::<2>().0.iter() {
            ensure!(
                map.insert(pair[0].key()?, pair[1].clone()).is_none(),
                "duplicate pickle dictionary key"
            );
        }
        self.stack
            .push(std::rc::Rc::new(CheckpointValue::Dictionary(map)));
        Ok(())
    }
    fn parse(mut self) -> Result<(BTreeMap<String, StoredTensor>, BTreeSet<String>)> {
        use CheckpointValue as V;
        use std::rc::Rc;
        ensure!(
            self.bytes.take(2)? == [0x80, 2],
            "checkpoint requires pickle protocol 2"
        );
        loop {
            ensure!(
                self.stack.len() < 8192 && self.memo.len() < 8192,
                "pickle metadata capacity"
            );
            let opcode = u8::try_from(self.bytes.number(1)?)?;
            let value = match opcode {
                b'(' => Some(V::Mark),
                b')' => Some(V::Tuple(Vec::new())),
                b'}' => Some(V::Dictionary(BTreeMap::new())),
                b'K' => Some(V::Integer(self.bytes.number(1)?)),
                b'M' => Some(V::Integer(self.bytes.number(2)?)),
                b'J' => {
                    let i = self.bytes.number(4)?;
                    ensure!(i <= i32::MAX as usize, "negative pickle integer");
                    Some(V::Integer(i))
                }
                0x89 => Some(V::False),
                0x88 => Some(V::True),
                b'N' => Some(V::None),
                b'G' => {
                    self.bytes.take(8)?;
                    Some(V::Float)
                }
                b']' => Some(V::List(Vec::new())),
                b'a' | b'e' => {
                    let items = if opcode == b'a' {
                        vec![self.pop()?]
                    } else {
                        self.marked()?
                    };
                    let V::List(list) = &*self.pop()? else {
                        bail!("pickle APPEND target is not a list")
                    };
                    let mut list = list.clone();
                    list.extend(items);
                    Some(V::List(list))
                }
                b'X' => {
                    let len = self.bytes.number(4)?;
                    Some(V::String(
                        std::str::from_utf8(self.bytes.take(len)?)?.to_owned(),
                    ))
                }
                b'c' => {
                    let mut names = Vec::new();
                    for _ in 0..2 {
                        let start = self.bytes.position;
                        while self.bytes.number(1)? != usize::from(b'\n') {}
                        names.push(std::str::from_utf8(
                            &self.bytes.data[start..self.bytes.position - 1],
                        )?);
                    }
                    let name = names.join(".");
                    ensure!(
                        [
                            "collections.OrderedDict",
                            "torch.FloatStorage",
                            "torch.LongStorage",
                            "torch._utils._rebuild_tensor_v2"
                        ]
                        .contains(&name.as_str()),
                        "unsupported pickle GLOBAL {name}"
                    );
                    Some(V::Global(name))
                }
                b't' => Some(V::Tuple(self.marked()?)),
                0x85 => Some(V::Tuple(vec![self.pop()?])),
                0x86 => {
                    let second = self.pop()?;
                    let first = self.pop()?;
                    Some(V::Tuple(vec![first, second]))
                }
                0x87 => {
                    let third = self.pop()?;
                    let second = self.pop()?;
                    let first = self.pop()?;
                    Some(V::Tuple(vec![first, second, third]))
                }
                b'R' => Some(self.reduce()?),
                b'Q' => Some(self.persistent()?),
                b'q' | b'r' => {
                    let index = self.bytes.number(if opcode == b'q' { 1 } else { 4 })?;
                    ensure!(
                        index < 8192
                            && self
                                .memo
                                .insert(
                                    index,
                                    self.stack
                                        .last()
                                        .context("pickle memo stack empty")?
                                        .clone()
                                )
                                .is_none(),
                        "pickle memo index overwrite/overflow"
                    );
                    None
                }
                b'h' | b'j' => {
                    let index = self.bytes.number(if opcode == b'h' { 1 } else { 4 })?;
                    let value = self
                        .memo
                        .get(&index)
                        .context("pickle memo reference missing")?;
                    ensure!(
                        !matches!(
                            **value,
                            V::Dictionary(_)
                                | V::List(_)
                                | V::Tensor(..)
                                | V::Storage(..)
                                | V::Mark
                        ),
                        "mutable pickle alias unsupported"
                    );
                    self.stack.push(value.clone());
                    None
                }
                b'u' | b's' => {
                    self.set_items(opcode == b'u')?;
                    None
                }
                b'b' => {
                    let state = self.pop()?;
                    let state = state.dictionary()?;
                    ensure!(state.len() == 1, "unsupported pickle BUILD state");
                    let metadata = state
                        .get("_metadata")
                        .context("state metadata missing")?
                        .dictionary()?;
                    for (module, value) in metadata {
                        let value = value
                            .dictionary()
                            .with_context(|| format!("unsupported module metadata for {module}"))?;
                        let version = value
                            .get("version")
                            .with_context(|| format!("module {module} version missing"))?
                            .integer()
                            .with_context(|| format!("unsupported module metadata for {module}"))?;
                        ensure!(
                            value.len() == 1 && matches!(version, 1 | 2),
                            "unsupported module metadata for {module}: version {version}"
                        );
                    }
                    self.stack
                        .last()
                        .context("BUILD target missing")?
                        .dictionary()?;
                    None
                }
                b'.' => {
                    ensure!(
                        self.stack.len() == 1 && self.bytes.position == self.bytes.data.len(),
                        "pickle trailing stack/data"
                    );
                    let root = self.pop()?;
                    let state = match self.select {
                        Some(key) => root
                            .dictionary()?
                            .get(key)
                            .with_context(|| format!("checkpoint root lacks {key}"))?
                            .clone(),
                        None => root,
                    };
                    let mut tensors = BTreeMap::new();
                    let mut storage_ranges: BTreeSet<(usize, usize)> = BTreeSet::new();
                    for (name, value) in state.dictionary()? {
                        let V::Tensor(tensor, float) = &**value else {
                            bail!("non-tensor state entry {name}")
                        };
                        ensure!(*float, "state entry {name} is not a FloatStorage tensor");
                        let span = (tensor.range.start, tensor.range.end);
                        if !storage_ranges.contains(&span) {
                            ensure!(
                                storage_ranges
                                    .iter()
                                    .all(|&(s, e)| span.1 <= s || e <= span.0),
                                "partially overlapping tensor storage for {name}"
                            );
                            storage_ranges.insert(span);
                        }
                        tensors.insert(name.clone(), tensor.clone());
                    }
                    ensure!(!tensors.is_empty(), "empty state dictionary");
                    return Ok((tensors, self.consumed));
                }
                _ => bail!(
                    "unsupported pickle opcode 0x{opcode:02x} at {}",
                    self.bytes.position - 1
                ),
            };
            if let Some(value) = value {
                self.stack.push(Rc::new(value));
            }
        }
    }
}

pub(super) fn stored_zip_tensors(
    data: &[u8],
    select: Option<&str>,
) -> Result<BTreeMap<String, StoredTensor>> {
    let entries = stored_zip_entries(data)?;
    let pickle_names: Vec<_> = entries
        .keys()
        .filter(|s| s.ends_with("/data.pkl"))
        .collect();
    ensure!(pickle_names.len() == 1, "ZIP requires one data.pkl");
    let name = pickle_names[0];
    let prefix = name
        .strip_suffix("data.pkl")
        .context("pickle path suffix")?;
    for (suffix, expected) in [
        ("byteorder", b"little".as_slice()),
        ("version", b"3\n".as_slice()),
        (".format_version", b"1".as_slice()),
        (".storage_alignment", b"64".as_slice()),
    ] {
        let range = match entries.get(&format!("{prefix}{suffix}")) {
            Some(range) => range.clone(),
            None => {
                ensure!(
                    suffix == ".format_version" || suffix == ".storage_alignment",
                    "ZIP metadata missing"
                );
                continue;
            }
        };
        ensure!(&data[range] == expected, "unsupported ZIP {suffix}");
    }
    let range = entries[name].clone();
    ensure!(
        range.len() <= 16 * 1024 * 1024,
        "pickle metadata exceeds 16 MiB"
    );
    let parser = CheckpointPickle {
        bytes: CheckpointBytes {
            data: &data[range],
            position: 0,
        },
        stack: Vec::new(),
        memo: BTreeMap::new(),
        entries: &entries,
        consumed: BTreeSet::new(),
        prefix,
        select,
    };
    let (tensors, consumed) = parser.parse()?;
    let allowed: BTreeSet<_> = [
        "data.pkl",
        "byteorder",
        "version",
        ".format_version",
        ".storage_alignment",
        ".data/serialization_id",
    ]
    .map(|s| format!("{prefix}{s}"))
    .into_iter()
    .collect();
    ensure!(
        entries
            .iter()
            .all(|(name, _)| allowed.contains(name) || consumed.contains(name)),
        "unconsumed ZIP entries"
    );
    let id = entries
        .get(&format!("{prefix}.data/serialization_id"))
        .with_context(|| format!("stored-ZIP member {prefix}.data/serialization_id missing"))?;
    let id = &data[id.clone()];
    ensure!(
        !id.is_empty() && id.iter().all(u8::is_ascii_digit),
        "invalid serialization ID"
    );
    Ok(tensors)
}

#[cfg(test)]
pub(crate) fn tar_archive(members: &[(&str, &[u8])]) -> Vec<u8> {
    let mut data = Vec::new();
    let header = |name: &str, size: usize, typeflag: u8, out: &mut Vec<u8>| {
        out.extend(std::iter::repeat_n(0u8, 512));
        let start = out.len() - 512;
        out[start..start + name.len()].copy_from_slice(name.as_bytes());
        let octal = format!("{size:011o}\0");
        out[start + 124..start + 136].copy_from_slice(octal.as_bytes());
        out[start + 156] = typeflag;
        out[start + 257..262].copy_from_slice(b"ustar");
    };
    for (name, value) in members {
        header(name, value.len(), b'0', &mut data);
        data.extend_from_slice(value);
        data.extend(std::iter::repeat_n(
            0u8,
            value.len().div_ceil(512) * 512 - value.len(),
        ));
    }
    data.extend(std::iter::repeat_n(0u8, 1024));
    data
}

pub(crate) fn read_nemo_config(nemo: &std::path::Path) -> Result<crate::format::yaml::Value> {
    let file = std::fs::File::open(nemo)?;
    let map = unsafe { memmap2::MmapOptions::new().map(&file)? };
    let text = std::str::from_utf8(tar_member_bytes(&map, "model_config.yaml")?)?;
    crate::format::yaml::parse(text)
}
