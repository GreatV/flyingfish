use super::*;
use crate::test_support::TempDir;

#[test]
fn half_finite_all_patterns_and_boundaries() {
    for (dtype, fp16) in [(Dtype::BF16, false), (Dtype::F16, true)] {
        let mut bytes = [0u8; 1 + 2 * 131];
        let bytes = &mut bytes[1..];
        let mut words = [half::bf16::ZERO; 131];
        for bits in 0..=u16::MAX {
            let finite = if fp16 {
                half::f16::from_bits(bits).is_finite()
            } else {
                half::bf16::from_bits(bits).is_finite()
            };
            let i = usize::from(bits) % 64;
            words[i] = half::bf16::from_bits(bits);
            assert_eq!(first_nonfinite_half(&words, fp16), (!finite).then_some(i));
            words[i] = half::bf16::ZERO;
            bytes[2 * i..2 * i + 2].copy_from_slice(&bits.to_le_bytes());
            assert_eq!(
                runtime_half_finite(bytes, dtype),
                finite,
                "{dtype:?} {bits:#06x}"
            );
            bytes[2 * i..2 * i + 2].fill(0);
        }
        let inf = if fp16 { 0x7c00u16 } else { 0x7f80 };
        for bits in [inf, inf | 1, inf | 0x8000, inf | 0x8001] {
            for i in [0, 63, 64, 127, 128, 130] {
                bytes[2 * i..2 * i + 2].copy_from_slice(&bits.to_le_bytes());
                assert!(
                    !runtime_half_finite(bytes, dtype),
                    "{dtype:?} {bits:#06x} at {i}"
                );
                words[i] = half::bf16::from_bits(bits);
                assert_eq!(first_nonfinite_half(&words, fp16), Some(i));
                words[i] = half::bf16::ZERO;
                bytes[2 * i..2 * i + 2].fill(0);
            }
        }
    }
}

fn word(sign: u16, exp: u16, man: u16) -> [u8; 2] {
    ((sign << 15) | (exp << 7) | man).to_le_bytes()
}

#[test]
fn bf16_weight_to_fp16_classifies_exponent_bins() {
    let name = "model.language_model.layers.1.mlp.gate_proj.weight";
    let mut mixed = Vec::new();
    mixed.extend(word(0, 142, 0));
    mixed.extend(word(1, 102, 3));
    mixed.extend(word(1, 0, 0));
    assert_eq!(bf16_weight_to_fp16(name, &mut mixed, false).unwrap(), 1);
    assert_eq!(&mixed[0..2], &0x7800u16.to_le_bytes());
    assert_eq!(&mixed[2..4], &[0, 0]);
    assert_eq!(&mixed[4..6], &0x8000u16.to_le_bytes());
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
    assert!(format!("{err:#}").contains(name));

    // f32::MAX rounds past finite BF16 range to +Inf.
    let over_bf16 = f32::MAX.to_le_bytes();
    let err = narrow_f32_weight_bytes(name, &over_bf16, &mut out2, false).unwrap_err();
    assert!(format!("{err:#}").contains(name));

    let err = narrow_f32_weight_bytes(name, &f32::NAN.to_le_bytes(), &mut out2, true).unwrap_err();
    assert!(format!("{err:#}").contains(name));

    let err = narrow_f32_weight_bytes(name, &src, &mut dst_fp16[..2], false).unwrap_err();
    assert!(format!("{err:#}").contains(name));

    let mut sentinel_src = Vec::new();
    sentinel_src.extend_from_slice(&1.5f32.to_le_bytes());
    sentinel_src.extend_from_slice(&70_000.0f32.to_le_bytes());
    let mut dst = [0xAAu8; 4];
    assert!(narrow_f32_weight_bytes("w", &sentinel_src, &mut dst, true).is_err());
    assert_eq!(dst, [0xAAu8; 4]);
}

#[test]
fn parent_dir_handles_bare_relative_filename_and_save_new_uses_unique_temp_files() -> Result<()> {
    let dir = TempDir::new("tensors-save")?;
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
    let u64_view = loaded.tensor("u64")?;
    assert_eq!(u64_view.dtype(), Dtype::U64);
    assert_eq!(
        u64::from_le_bytes(u64_view.data().try_into()?),
        0xdead_beef_cafe_babe
    );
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
