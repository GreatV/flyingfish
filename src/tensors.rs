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
mod tests {
    use super::*;

    #[test]
    fn ancestor_bit63_is_stored_as_native_u64() {
        let bits = (1u64 << 63) | 1;
        let mut tensors = Tensors::default();
        tensors.u64("anc".into(), vec![1], &[bits]).unwrap();
        let (dtype, shape, data) = tensors.values.get("anc").unwrap();
        assert_eq!(*dtype, Dtype::U64);
        let view = TensorView::new(*dtype, shape.clone(), data).unwrap();
        let bytes = safetensors::tensor::serialize([("anc", view)], None).unwrap();
        let loaded = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let anc = loaded.tensor("anc").unwrap();
        assert_eq!(u64::from_le_bytes(anc.data().try_into().unwrap()), bits);
    }

    #[test]
    fn sm75_rotary_table_stores_fp16_one() {
        let mut one = [half::bf16::from_bits(0x3f80)];
        bf16_table_to_runtime_half("rotary", &mut one).unwrap();
        assert_eq!(one[0].to_bits(), 0x3c00);
        let mut signed = [half::bf16::from_bits(0xbf80), half::bf16::from_bits(0x3f00)];
        bf16_table_to_runtime_half("rotary", &mut signed).unwrap();
        assert_eq!(signed[0].to_bits(), 0xbc00);
        assert_eq!(signed[1].to_bits(), 0x3800);
    }

    #[test]
    fn sm75_adaln_embedding_stores_fp16_one() {
        let mut one = [half::bf16::from_bits(0x3f80)];
        bf16_table_to_runtime_half("adaln", &mut one).unwrap();
        assert_eq!(one[0].to_bits(), 0x3c00);
    }

    #[test]
    fn sm75_conditioner_text_stores_fp16_one() {
        let mut one = [half::bf16::from_f32(1.0)];
        bf16_table_to_runtime_half("image_text", &mut one).unwrap();
        assert_eq!(one[0].to_bits(), 0x3c00);
        let mut video = [half::bf16::from_f32(1.0)];
        bf16_table_to_runtime_half("video_text", &mut video).unwrap();
        assert_eq!(video[0].to_bits(), 0x3c00);
    }

    fn word(sign: u16, exp: u16, man: u16) -> [u8; 2] {
        ((sign << 15) | (exp << 7) | man).to_le_bytes()
    }

    #[test]
    fn bf16_weight_to_fp16_classifies_exponent_bins() {
        let name = "model.language_model.layers.1.mlp.gate_proj.weight";
        let mut kept = word(0, 142, 127);
        assert_eq!(bf16_weight_to_fp16(name, &mut kept, false).unwrap(), 0);
        assert_eq!(u16::from_le_bytes(kept), 0x7bf8);
        let mut normal = word(0, 142, 0);
        assert_eq!(bf16_weight_to_fp16(name, &mut normal, false).unwrap(), 0);
        assert_eq!(u16::from_le_bytes(normal), 0x7800);
        let mut negative = word(1, 142, 0);
        assert_eq!(bf16_weight_to_fp16(name, &mut negative, false).unwrap(), 0);
        assert_eq!(u16::from_le_bytes(negative), 0xf800);
        let mut min_normal = word(0, 113, 0);
        assert_eq!(
            bf16_weight_to_fp16(name, &mut min_normal, false).unwrap(),
            0
        );
        assert_eq!(u16::from_le_bytes(min_normal), 0x0400);
        let mut subnormal = word(0, 110, 0);
        assert_eq!(bf16_weight_to_fp16(name, &mut subnormal, false).unwrap(), 0);
        assert_eq!(u16::from_le_bytes(subnormal), 0x0080);
        let mut exact = word(0, 103, 0);
        assert_eq!(bf16_weight_to_fp16(name, &mut exact, false).unwrap(), 0);
        assert_eq!(u16::from_le_bytes(exact), 0x0001);
        let mut exact_neg = word(1, 103, 0);
        assert_eq!(bf16_weight_to_fp16(name, &mut exact_neg, false).unwrap(), 0);
        assert_eq!(u16::from_le_bytes(exact_neg), 0x8001);
        let mut down = word(0, 103, 63);
        assert_eq!(bf16_weight_to_fp16(name, &mut down, false).unwrap(), 0);
        assert_eq!(u16::from_le_bytes(down), 0x0001);
        let mut up = word(0, 103, 64);
        assert_eq!(bf16_weight_to_fp16(name, &mut up, false).unwrap(), 0);
        assert_eq!(u16::from_le_bytes(up), 0x0002);
        let mut pos0 = word(0, 0, 0);
        assert_eq!(bf16_weight_to_fp16(name, &mut pos0, false).unwrap(), 0);
        assert_eq!(pos0, [0, 0]);
        let mut neg0 = word(1, 0, 0);
        assert_eq!(bf16_weight_to_fp16(name, &mut neg0, false).unwrap(), 0);
        assert_eq!(u16::from_le_bytes(neg0), 0x8000);
        for (sign, exp, man) in [(0, 102, 0), (1, 102, 127), (0, 0, 1), (1, 1, 1)] {
            let mut bits = word(sign, exp, man);
            assert_eq!(bf16_weight_to_fp16(name, &mut bits, false).unwrap(), 1);
            assert_eq!(bits, [0, 0]);
        }
        let mut mixed = Vec::new();
        mixed.extend(word(0, 142, 0));
        mixed.extend(word(1, 102, 3));
        mixed.extend(word(1, 0, 0));
        assert_eq!(bf16_weight_to_fp16(name, &mut mixed, false).unwrap(), 1);
        assert_eq!(&mixed[0..2], &0x7800u16.to_le_bytes());
        assert_eq!(&mixed[2..4], &[0, 0]);
        assert_eq!(&mixed[4..6], &0x8000u16.to_le_bytes());
        for (sign, exp, man) in [
            (0, 143, 0),
            (1, 143, 127),
            (0, 254, 0),
            (0, 255, 0),
            (1, 255, 0),
            (0, 255, 1),
            (1, 255, 0x7f),
        ] {
            let mut bits = word(sign, exp, man);
            let before = bits;
            let err = bf16_weight_to_fp16(name, &mut bits, false).unwrap_err();
            assert!(err.to_string().contains(name), "{err}");
            assert_eq!(bits, before);
        }
        let mut partial = Vec::new();
        partial.extend(word(0, 142, 0));
        partial.extend(word(0, 143, 0));
        let before = partial.clone();
        let err = bf16_weight_to_fp16(name, &mut partial, false).unwrap_err();
        assert!(err.to_string().contains(name), "{err}");
        assert_eq!(partial, before);
        let mut f32_bytes = 1.0e10f32.to_le_bytes();
        let f32_before = f32_bytes;
        assert_eq!(
            convert_loaded_weight("vae.conv.weight", Dtype::F32, &mut f32_bytes, true).unwrap(),
            0
        );
        assert_eq!(f32_bytes, f32_before);
        let mut i8_bytes = [0x7f];
        assert_eq!(
            convert_loaded_weight("qweight", Dtype::I8, &mut i8_bytes, true).unwrap(),
            0
        );
        assert_eq!(i8_bytes, [0x7f]);
        let mut u8_bytes = [0xff];
        assert_eq!(
            convert_loaded_weight("scale", Dtype::U8, &mut u8_bytes, true).unwrap(),
            0
        );
        assert_eq!(u8_bytes, [0xff]);
        let mut stored = word(0, 102, 1);
        let stored_before = stored;
        assert_eq!(
            convert_loaded_weight(name, Dtype::BF16, &mut stored, false).unwrap(),
            0
        );
        assert_eq!(stored, stored_before);
        assert_eq!(
            convert_loaded_weight(name, Dtype::BF16, &mut stored, true).unwrap(),
            1
        );
        assert_eq!(stored, [0, 0]);
    }

    #[test]
    fn narrow_f32_weight_bytes_narrows_and_rejects_nonfinite_or_overflow() {
        let name = "decoder.blocks.0.proj.weight";
        let values = [0.0f32, -0.0, 1.5, -65504.0, 1.0e-4];
        let src: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

        let mut dst_fp16 = vec![0u8; values.len() * 2];
        narrow_f32_weight_bytes(name, &src, &mut dst_fp16, true).unwrap();
        let expected_fp16: Vec<u8> = values
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        assert_eq!(dst_fp16, expected_fp16);

        let mut dst_bf16 = vec![0u8; values.len() * 2];
        narrow_f32_weight_bytes(name, &src, &mut dst_bf16, false).unwrap();
        let expected_bf16: Vec<u8> = values
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        assert_eq!(dst_bf16, expected_bf16);

        // 70000.0 fits BF16 but overflows FP16 with an error naming `name`.
        let over_fp16 = 70_000.0f32.to_le_bytes();
        let mut out2 = [0u8; 2];
        narrow_f32_weight_bytes(name, &over_fp16, &mut out2, false).unwrap();
        assert_eq!(out2, half::bf16::from_f32(70_000.0).to_bits().to_le_bytes());
        let err = narrow_f32_weight_bytes(name, &over_fp16, &mut out2, true).unwrap_err();
        assert!(format!("{err:#}").contains(&format!("FP16 overflow for {name}")));

        // f32::MAX rounds past finite BF16 range to +Inf.
        let over_bf16 = f32::MAX.to_le_bytes();
        let err = narrow_f32_weight_bytes(name, &over_bf16, &mut out2, false).unwrap_err();
        assert!(format!("{err:#}").contains(&format!("BF16 overflow for {name}")));

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for fp16 in [false, true] {
                let err =
                    narrow_f32_weight_bytes(name, &bad.to_le_bytes(), &mut out2, fp16).unwrap_err();
                let msg = format!("{err:#}");
                assert!(msg.contains(name) && msg.contains("nonfinite"), "{msg}");
            }
        }

        let err = narrow_f32_weight_bytes(name, &src, &mut dst_fp16[..2], false).unwrap_err();
        assert!(format!("{err:#}").contains(name));
    }

    #[test]
    fn parent_dir_handles_bare_relative_filename_and_save_new_uses_unique_temp_files() -> Result<()>
    {
        assert_eq!(parent_dir(Path::new("dump.safetensors")), Path::new("."));
        assert_eq!(
            parent_dir(Path::new("sub/dump.safetensors")),
            Path::new("sub")
        );

        let dir = std::env::temp_dir().join(format!(
            "flyingfish-tensors-save-{}-{}",
            std::process::id(),
            line!()
        ));
        std::fs::create_dir_all(&dir)?;
        let mut t = Tensors::default();
        t.f32("f".into(), vec![2], &[1.25, -2.5])?;
        t.i32("i32".into(), vec![2], &[-7, 42])?;
        t.i64("i64".into(), vec![2], &[i64::MIN, i64::MAX])?;
        t.bf16(
            "b".into(),
            vec![2],
            &[half::bf16::from_f32(1.0), half::bf16::from_f32(-0.5)],
        )?;
        t.u64("u64".into(), vec![1], &[0xdead_beef_cafe_babe])?;
        let p1 = dir.join("a.safetensors");
        let p2 = dir.join("b.safetensors");
        t.save_new(&p1, HashMap::new())?;
        t.save_new(&p2, HashMap::new())?;
        assert!(t.save_new(&p1, HashMap::new()).is_err());
        let raw = std::fs::read(&p1)?;
        let loaded = safetensors::SafeTensors::deserialize(&raw)?;
        assert_eq!(loaded.tensor("f")?.data().len(), 8);
        assert_eq!(loaded.tensor("i64")?.data().len(), 16);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn bf16_to_fp16_exhaustive_all_65536_bit_patterns() {
        let mut valid_words = Vec::new();
        let mut valid_table = Vec::new();
        for bits in 0u16..=u16::MAX {
            let exp = (bits >> 7) & 0xFF;
            let man = bits & 0x7F;
            let sign = bits >> 15;
            let mut single = bits.to_le_bytes();
            let mut tbl = [half::bf16::from_bits(bits)];
            if exp >= 143 {
                assert!(bf16_weight_to_fp16("t", &mut single, false).is_err());
                assert_eq!(single, bits.to_le_bytes());
                assert!(bf16_table_to_runtime_half("t", &mut tbl).is_err());
                assert_eq!(tbl[0].to_bits(), bits);
            } else {
                let flushed = bf16_weight_to_fp16("t", &mut single, false).unwrap();
                bf16_table_to_runtime_half("t", &mut tbl).unwrap();
                let got = u16::from_le_bytes(single);
                assert_eq!(
                    tbl[0].to_bits(),
                    got,
                    "table/weight mismatch bits={bits:#06x}"
                );
                if exp == 0 && man == 0 {
                    assert_eq!(flushed, 0);
                    assert_eq!(got, sign << 15);
                } else if exp <= 102 {
                    assert_eq!(flushed, 1);
                    assert_eq!(got, 0);
                } else {
                    assert_eq!(flushed, 0);
                    let expected = half::f16::from_f32(half::bf16::from_bits(bits).to_f32());
                    assert_eq!(got, expected.to_bits(), "bits={bits:#06x}");
                }
                valid_words.extend_from_slice(&bits.to_le_bytes());
                valid_table.push(half::bf16::from_bits(bits));
            }
        }
        bf16_weight_to_fp16("bulk", &mut valid_words, false).unwrap();
        bf16_table_to_runtime_half("bulk", &mut valid_table).unwrap();
        for (pair, cell) in valid_words.as_chunks::<2>().0.iter().zip(&valid_table) {
            assert_eq!(u16::from_le_bytes(*pair), cell.to_bits());
        }
    }

    #[test]
    fn narrow_f32_weight_bytes_leaves_dst_untouched_on_overflow() {
        let mut src = Vec::new();
        src.extend_from_slice(&1.5f32.to_le_bytes());
        src.extend_from_slice(&70_000.0f32.to_le_bytes());
        let mut dst = [0xAAu8; 4];
        assert!(narrow_f32_weight_bytes("w", &src, &mut dst, true).is_err());
        assert_eq!(dst, [0xAAu8; 4]);
    }
}
