use anyhow::{Result, ensure};
use safetensors::{
    Dtype,
    tensor::{TensorView, serialize_to_file},
};
use std::{
    collections::{BTreeMap, HashMap},
    path::Path,
};

#[derive(Default)]
pub struct Tensors {
    values: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
}

fn le_bytes<T, const N: usize>(values: &[T], to_le: fn(&T) -> [u8; N]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * N);
    for value in values {
        out.extend_from_slice(&to_le(value));
    }
    out
}

fn parent_dir(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

impl Tensors {
    fn add(&mut self, name: String, dtype: Dtype, shape: Vec<usize>, bytes: Vec<u8>) -> Result<()> {
        let n = shape.iter().try_fold(1usize, |a, &b| {
            a.checked_mul(b)
                .ok_or_else(|| anyhow::anyhow!("tensor shape overflow"))
        })?;
        ensure!(
            n.checked_mul(dtype.bitsize()).map(|bits| bits.div_ceil(8)) == Some(bytes.len()),
            "typed tensor shape mismatch {name}"
        );
        ensure!(
            !self.values.contains_key(&name),
            "duplicate typed tensor {name}"
        );
        self.values.insert(name, (dtype, shape, bytes));
        Ok(())
    }
    pub fn f32(&mut self, name: String, shape: Vec<usize>, values: &[f32]) -> Result<()> {
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "nonfinite tensor {name}"
        );
        self.add(
            name,
            Dtype::F32,
            shape,
            le_bytes(values, |v| v.to_le_bytes()),
        )
    }
    pub fn i32(&mut self, name: String, shape: Vec<usize>, values: &[i32]) -> Result<()> {
        self.add(
            name,
            Dtype::I32,
            shape,
            le_bytes(values, |v| v.to_le_bytes()),
        )
    }
    pub fn i64(&mut self, name: String, shape: Vec<usize>, values: &[i64]) -> Result<()> {
        self.add(
            name,
            Dtype::I64,
            shape,
            le_bytes(values, |v| v.to_le_bytes()),
        )
    }
    #[cfg(test)]
    pub fn u8(&mut self, name: String, shape: Vec<usize>, values: &[u8]) -> Result<()> {
        self.add(name, Dtype::U8, shape, values.to_vec())
    }
    #[cfg(test)]
    pub fn bf16(&mut self, name: String, shape: Vec<usize>, values: &[half::bf16]) -> Result<()> {
        self.add(
            name,
            Dtype::BF16,
            shape,
            le_bytes(values, |v| v.to_le_bytes()),
        )
    }
    pub fn u64(&mut self, name: String, shape: Vec<usize>, values: &[u64]) -> Result<()> {
        self.add(
            name,
            Dtype::U64,
            shape,
            le_bytes(values, |v| v.to_le_bytes()),
        )
    }
    pub fn save_new(&self, path: &Path, metadata: HashMap<String, String>) -> Result<()> {
        static NEXT_TMP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let parent = parent_dir(path).canonicalize()?;
        ensure!(
            !parent
                .components()
                .any(|c| matches!(c,std::path::Component::Normal(p) if p=="models")),
            "typed dump cannot be inside models"
        );
        let path = parent.join(
            path.file_name()
                .ok_or_else(|| anyhow::anyhow!("dump filename missing"))?,
        );
        let seq = NEXT_TMP.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut tmp_os = path.as_os_str().to_os_string();
        tmp_os.push(format!(".tmp-{}-{seq}", std::process::id()));
        let tmp = std::path::PathBuf::from(tmp_os);
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        let result = (|| -> Result<()> {
            let views = self
                .values
                .iter()
                .map(|(name, (dtype, shape, data))| {
                    Ok((name.as_str(), TensorView::new(*dtype, shape.clone(), data)?))
                })
                .collect::<Result<Vec<_>>>()?;
            serialize_to_file(views, Some(metadata), &tmp)?;
            std::fs::hard_link(&tmp, &path)?;
            Ok(())
        })();
        let cleanup = std::fs::remove_file(&tmp);
        result?;
        cleanup?;
        Ok(())
    }
}

fn first_nonfinite<T: Copy>(values: &[T], fp16: bool, bits: impl Fn(T) -> u16) -> Option<usize> {
    let exponent = if fp16 { 0x7c00 } else { 0x7f80 };
    let invalid = |&v: &T| bits(v) & exponent == exponent;
    let (blocks, tail) = values.as_chunks::<64>();
    for (i, block) in blocks.iter().enumerate() {
        if block.iter().fold(false, |bad, v| bad | invalid(v)) {
            return block.iter().position(invalid).map(|j| i * block.len() + j);
        }
    }
    tail.iter()
        .position(invalid)
        .map(|j| values.len() - tail.len() + j)
}

pub(crate) fn first_nonfinite_half(words: &[half::bf16], fp16: bool) -> Option<usize> {
    first_nonfinite(words, fp16, half::bf16::to_bits)
}

pub(crate) fn bf16_finite(words: &[half::bf16]) -> bool {
    first_nonfinite_half(words, false).is_none()
}

#[cfg(any(test, feature = "cuda", feature = "rocm", feature = "tpu"))]
pub(crate) fn runtime_half_finite(bytes: &[u8], dtype: Dtype) -> bool {
    let fp16 = match dtype {
        Dtype::F16 => true,
        Dtype::BF16 => false,
        _ => return false,
    };
    first_nonfinite(bytes.as_chunks::<2>().0, fp16, u16::from_le_bytes).is_none()
}

/// Published BF16 weight bits become FP16 bits. The exponent is `(bits >> 7) & 0xFF` and the mantissa is `bits & 0x7F`.
/// Exponent 143 through 255 is a load error naming `name`. A nonzero value with exponent 102 or below stores +0.
/// Exponent 103 with mantissa 0 is `2^-24` and stays. The zero encoding keeps its sign. `report` prints a flush count above zero.
pub fn bf16_weight_to_fp16(name: &str, bytes: &mut [u8], report: bool) -> Result<u64> {
    ensure!(
        bytes.len().is_multiple_of(2),
        "{name}: BF16 weight is {} bytes",
        bytes.len()
    );
    for pair in bytes.as_chunks::<2>().0 {
        let bits = u16::from_le_bytes(*pair);
        if (bits & 0x7F80) >= (143 << 7) {
            anyhow::bail!("{name}: BF16 weight is non-finite or above 65504");
        }
    }
    let mut flushed = 0u64;
    for pair in bytes.as_chunks_mut::<2>().0 {
        let bits = u16::from_le_bytes(*pair);
        let (out, flush) = fp16_from_valid_bf16_bits(bits);
        flushed += u64::from(flush);
        *pair = out.to_le_bytes();
    }
    if report && flushed > 0 {
        eprintln!("{name}: BF16 to FP16 flushed {flushed} values to +0");
    }
    Ok(flushed)
}

/// Generated BF16 table words become the FP16 encoding [`bf16_weight_to_fp16`] stores.
pub fn bf16_table_to_runtime_half(name: &str, table: &mut [half::bf16]) -> Result<()> {
    for value in table.iter() {
        if (value.to_bits() & 0x7F80) >= (143 << 7) {
            anyhow::bail!("{name}: BF16 weight is non-finite or above 65504");
        }
    }
    for value in table.iter_mut() {
        let (out, _) = fp16_from_valid_bf16_bits(value.to_bits());
        *value = half::bf16::from_bits(out);
    }
    Ok(())
}

/// `fp16` rewrites a BF16 tensor through [`bf16_weight_to_fp16`]. F32, I8, and U8 bytes stay as stored.
pub fn convert_loaded_weight(
    name: &str,
    dtype: Dtype,
    bytes: &mut [u8],
    fp16: bool,
) -> Result<u64> {
    if !fp16 || dtype != Dtype::BF16 {
        return Ok(0);
    }
    bf16_weight_to_fp16(name, bytes, false)
}

/// Narrows little-endian F32 weight bytes into FP16 (`fp16 == true`) or BF16 (`fp16 == false`),
/// rejecting non-finite source values and target overflows with errors naming `name`.
pub fn narrow_f32_weight_bytes(name: &str, src: &[u8], dst: &mut [u8], fp16: bool) -> Result<()> {
    ensure!(
        src.len().is_multiple_of(4) && dst.len() == src.len() / 2,
        "{name}: F32 weight narrow slice mismatch ({} -> {} bytes)",
        src.len(),
        dst.len()
    );
    for src_word in src.as_chunks::<4>().0 {
        let value = f32::from_le_bytes(*src_word);
        ensure!(value.is_finite(), "{name}: nonfinite value");
        if fp16 {
            ensure!(
                half::f16::from_f32(value).is_finite(),
                "FP16 overflow for {name}"
            );
        } else {
            ensure!(
                half::bf16::from_f32(value).is_finite(),
                "BF16 overflow for {name}"
            );
        }
    }
    for (src_word, dst_word) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<2>().0)
    {
        let value = f32::from_le_bytes(*src_word);
        let bits = if fp16 {
            half::f16::from_f32(value).to_bits()
        } else {
            half::bf16::from_f32(value).to_bits()
        };
        *dst_word = bits.to_le_bytes();
    }
    Ok(())
}

/// Precondition: `(bits & 0x7F80) < (143 << 7)` (BF16 exponent <= 142).
#[inline]
fn fp16_from_valid_bf16_bits(bits: u16) -> (u16, bool) {
    let exp = (bits >> 7) & 0xFF;
    let man = bits & 0x7F;
    let sign = bits >> 15;
    if exp == 0 && man == 0 {
        return (sign << 15, false);
    }
    if exp <= 102 {
        return (0, true);
    }
    let mag = if exp >= 113 {
        ((exp - 112) << 10) | (man << 3)
    } else {
        let sig = 128u32 + u32::from(man);
        let shift = 110 - i32::from(exp);
        if shift > 0 {
            round_ties_to_even(sig, shift.unsigned_abs()) as u16
        } else {
            (sig << shift.unsigned_abs()) as u16
        }
    };
    ((sign << 15) | mag, false)
}

fn round_ties_to_even(value: u32, shift: u32) -> u32 {
    let half = 1u32 << (shift - 1);
    let trunc = value >> shift;
    let rem = value & ((half << 1) - 1);
    if rem > half || (rem == half && trunc & 1 == 1) {
        trunc + 1
    } else {
        trunc
    }
}

#[cfg(test)]
mod tests;
