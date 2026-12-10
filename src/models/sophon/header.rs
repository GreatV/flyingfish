use crate::format::checkpoint::HeaderPolicy;
use crate::format::checkpoint::MappedShard;
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use safetensors::Dtype;
use std::{collections::BTreeMap, fs::File, path::Path};

pub type Census = BTreeMap<String, TensorHeader>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeaderDtype {
    F8E4M3,
    Bf16,
    F32,
}

impl HeaderDtype {
    fn from_dtype(dtype: Dtype) -> Result<Self> {
        match dtype {
            Dtype::F8_E4M3 => Ok(Self::F8E4M3),
            Dtype::BF16 => Ok(Self::Bf16),
            Dtype::F32 => Ok(Self::F32),
            other => bail!("unknown dtype {other:?}"),
        }
    }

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
    let header =
        crate::format::checkpoint::SafetensorsHeader::read(&mut file, HeaderPolicy::Sophon)?;
    let file_len = u64::try_from(header.file_len)?;
    let data_start = u64::try_from(header.data_start)?;
    let mut tensors = Census::new();
    let mut spans = BTreeMap::new();
    for (name, dtype, shape, range) in header.entries() {
        let dtype = HeaderDtype::from_dtype(dtype.context("Sophon dtype")?)?;
        tensors.insert(
            name.to_owned(),
            TensorHeader {
                dtype,
                shape: shape.iter().map(|&d| d as u64).collect(),
            },
        );
        spans.insert(
            name.to_owned(),
            (
                range.start as u64 - data_start,
                range.end as u64 - data_start,
            ),
        );
    }
    Ok(SafetensorsHeader {
        tensors,
        header_len: data_start - 8,
        data_end: file_len - data_start,
        file_len,
        spans,
    })
}

pub(crate) struct CopiedTensor {
    pub dtype: HeaderDtype,
    pub shape: Vec<u64>,
    pub bytes: Vec<u8>,
}

impl MappedShard {
    pub(super) fn copy(&self, name: &str) -> Result<CopiedTensor> {
        let tensor = self.tensor(name)?;
        Ok(CopiedTensor {
            dtype: HeaderDtype::from_dtype(tensor.dtype())?,
            shape: tensor.shape().iter().map(|&d| d as u64).collect(),
            bytes: tensor.data().to_vec(),
        })
    }
}

pub(super) fn open_shard(path: &Path) -> Result<MappedShard> {
    MappedShard::open(
        &File::open(path).context("open safetensors")?,
        HeaderPolicy::Sophon,
    )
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
