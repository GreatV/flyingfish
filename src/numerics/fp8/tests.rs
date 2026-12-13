use super::*;

#[test]
fn nvfp4_f16_range_checks_actual_codes_when_the_envelope_exceeds_fp16() {
    let name = "projection";
    let codes = [0x22; 8];
    check_nvfp4_f16_range(name, &codes, &[0x38], 65504.0).unwrap();
    for sign in [1.0, -1.0] {
        check_nvfp4_f16_range(name, &codes, &[0x38], sign * 65519.0).unwrap();
        let error = check_nvfp4_f16_range(name, &codes, &[0x38], sign * 65520.0).unwrap_err();
        assert!(error.to_string().contains("projection.weight group"));
    }
    check_nvfp4_f16_range(name, &[0; 8], &[0x7e], 1000.0).unwrap();
    for packed in [0x27, 0x72] {
        let mut bad = codes;
        bad[7] = packed;
        let error = check_nvfp4_f16_range(name, &bad, &[0x38], 11000.0).unwrap_err();
        assert!(error.to_string().contains("projection.weight group"));
    }
    for (scale, global) in [(0x38, f32::NAN), (0x38, f32::INFINITY), (0xff, 65504.0)] {
        let error = check_nvfp4_f16_range(name, &codes, &[scale], global).unwrap_err();
        let tensor = if global.is_finite() {
            "projection.weight_scale group"
        } else {
            "projection.weight_scale_2"
        };
        assert!(error.to_string().contains(tensor));
    }
}
use anyhow::Context;

/// The 512-row projections split on the classes of 58 SMs or fewer never and on those of 108 SMs
/// or more always; the 2048-row projection splits on none of them; a row whose columns are not
/// whole tiles for each part never splits.
#[test]
fn per_channel_gemv_splits_the_underfilled_rows() {
    assert_eq!(gemv_splits(512, 2048, 58), 1);
    assert_eq!(gemv_splits(512, 2048, 108), 4);
    assert_eq!(gemv_splits(2048, 4096, 188), 1);
    assert_eq!(gemv_splits(8192, 2048, 188), 1);
    assert_eq!(gemv_splits(512, 1024, 108), 1);
    assert_eq!(gemv_splits(512, 6144, 188), 4);
    assert_eq!(gemv_splits(1, 2048, 40), 4);
}

#[test]
fn fp16_expert_weight_range() {
    let name = "model.language_model.layers.2.mlp.experts.3.down_proj.weight";
    let scales = |b| [bf16::ONE.to_le_bytes(), bf16::from_f32(b).to_le_bytes()].concat();
    let codes = [0x38, 0x7e, 0x00, 0xf8];
    assert!(validate_fp16_rows(name, &codes, &scales(255.0), 2).is_ok());
    for (last, scale) in [(0xf8, 256.0), (0x7f, 0.0), (0xff, 1.0), (0, f32::INFINITY)] {
        let err = validate_fp16_rows(name, &[0x38, 0x7e, 0, last], &scales(scale), 2)
            .unwrap_err()
            .to_string();
        assert!(err.contains(name) && err.contains("row 1"), "{err}");
    }
}

#[test]
fn fp16_block_weight_range() {
    let name = "mtp.layers.0.self_attn.q_proj.weight";
    let scales = |b| [bf16::ONE.to_le_bytes(), bf16::from_f32(b).to_le_bytes()].concat();
    // 256 * 255 = 65280 <= 65504 (largest BF16 inside F16); 448 * 145 = 64960 <= 65504.
    assert!(
        validate_fp16_blocks(
            name,
            &[0x38, 0x7e, 0x00, 0xf8],
            &scales(255.0),
            [2, 2],
            [1, 2]
        )
        .is_ok()
    );
    assert!(
        validate_fp16_blocks(
            name,
            &[0x38, 0x38, 0x00, 0x7e],
            &scales(145.0),
            [2, 2],
            [1, 2]
        )
        .is_ok()
    );
    // 448 * 146 = 65408 rounds to BF16 65536 > 65504; 256 * 256 = 65536 > 65504; E4M3 NaN; Inf scale.
    for (last, scale) in [
        (0x7e, 146.0),
        (0xf8, 256.0),
        (0x7f, 0.0),
        (0xff, 1.0),
        (0, f32::INFINITY),
    ] {
        let err =
            validate_fp16_blocks(name, &[0x38, 0x7e, 0, last], &scales(scale), [2, 2], [1, 2])
                .unwrap_err()
                .to_string();
        assert!(err.contains(name), "{err}");
    }
}

#[test]
fn nvfp4_e2m1_and_effective_weight_contract() {
    let magnitudes = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    for code in 0u8..16 {
        let mag = magnitudes[(code & 7) as usize];
        let want = if mag == 0.0 || (code & 8) == 0 {
            mag.to_bits()
        } else {
            mag.to_bits() | 0x8000_0000
        };
        assert_eq!(decode_e2m1(code).to_bits(), want, "e2m1 {code}");
        assert_eq!(decode_e2m1(code | 0xf0).to_bits(), want, "e2m1 hi {code}");
    }
    assert_eq!(nvfp4_effective_weight(0x07, 0x38, 1.0), bf16::from_f32(6.0));
}

#[test]
fn block_scale_native_extents_and_controls() -> anyhow::Result<()> {
    for (block, dtype, n, k, shape, bytes) in [
        ([128, 128], Dtype::F32, 2048, 4096, [16, 32], 2048),
        ([32, 32], Dtype::F8_E8M0, 65, 97, [3, 4], 12),
    ] {
        let descriptor = Fp8BlockScale::new(block, dtype)?;
        descriptor.validate_scale(n, k, dtype, &shape, bytes)?;
        assert!(
            descriptor
                .validate_scale(n, k, dtype, &shape, bytes - 1)
                .is_err()
        );
        assert!(
            descriptor
                .validate_scale(n, k, dtype, &[shape[1], shape[0]], bytes)
                .is_err()
        );
        assert!(
            descriptor
                .validate_scale(n, k, Dtype::BF16, &shape, bytes)
                .is_err()
        );
        let wrong_block = Fp8BlockScale::new([block[0] * 2, block[1]], dtype)?;
        assert!(
            wrong_block
                .validate_scale(n, k, dtype, &shape, bytes)
                .is_err()
        );
    }
    let legacy = Fp8ScaleLayout::Block(Fp8BlockScale::new([128, 128], Dtype::BF16)?)
        .block_scale()
        .unwrap();
    legacy.validate_scale(257, 385, Dtype::BF16, &[3, 4], 24)?;
    assert!(Fp8BlockScale::new([0, 32], Dtype::F8_E8M0).is_err());
    assert!(Fp8BlockScale::new([32, 0], Dtype::F8_E8M0).is_err());
    assert!(Fp8BlockScale::new([32, 32], Dtype::F8_E4M3).is_err());
    assert!(legacy.scale_bytes(0, 128).is_err());
    assert!(
        Fp8BlockScale::new([1, 1], Dtype::F32)?
            .scale_bytes(u32::MAX, u32::MAX)
            .is_err()
    );
    Ok(())
}

#[test]
#[ignore = "CPU-only external fixture; set FF_MINICPM_REFERENCE_DIR"]
fn token_quantization_matches_t13_bitwise() -> anyhow::Result<()> {
    let root =
        std::env::var_os("FF_MINICPM_REFERENCE_DIR").context("FF_MINICPM_REFERENCE_DIR missing")?;
    let bytes =
        std::fs::read(std::path::Path::new(&root).join("fixtures/text_32_mixer.safetensors"))?;
    let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
    for (source, prefix) in [
        ("layer_03_mixer_in_norm", "layer_03_attn_in"),
        ("layer_03_o_proj_in", "layer_03_o_proj_in"),
    ] {
        let input = tensors.tensor(source)?;
        let scales = tensors.tensor(&format!("{prefix}_scale"))?;
        let codes = tensors.tensor(&format!("{prefix}_fp8_q"))?;
        let fake = tensors.tensor(&format!("{prefix}_fake_quant"))?;
        anyhow::ensure!(
            input.dtype() == safetensors::Dtype::BF16 && input.shape().len() == 2,
            "invalid {source}"
        );
        let k = input.shape()[1];
        anyhow::ensure!(
            k > 0
                && input.shape()[0] == 32
                && scales.dtype() == safetensors::Dtype::BF16
                && scales.shape() == [32, 1]
                && codes.dtype() == safetensors::Dtype::F8_E4M3
                && codes.shape() == input.shape()
                && fake.dtype() == safetensors::Dtype::BF16
                && fake.shape() == input.shape(),
            "invalid {prefix} reference extents"
        );
        let input_vals = crate::test_support::bf16_tensor(&tensors, source);
        let scale_vals = crate::test_support::bf16_tensor(&tensors, &format!("{prefix}_scale"));
        let fake_vals = crate::test_support::bf16_tensor(&tensors, &format!("{prefix}_fake_quant"));
        for (row, x) in input_vals.chunks_exact(k).enumerate() {
            let (s, c, f) = fake_quant_reference(x)?;
            anyhow::ensure!(
                s.to_bits() == scale_vals[row].to_bits(),
                "{prefix} scale row {row}"
            );
            anyhow::ensure!(
                c == codes.data()[row * k..(row + 1) * k],
                "{prefix} codes row {row}"
            );
            anyhow::ensure!(
                f.iter()
                    .copied()
                    .map(bf16::to_bits)
                    .eq(fake_vals[row * k..(row + 1) * k]
                        .iter()
                        .copied()
                        .map(bf16::to_bits)),
                "{prefix} fake row {row}"
            );
        }
        eprintln!(
            "PASS T13_quantization_oracle source={source} stored_input={:?} byte_mismatches=0",
            input.shape()
        );
    }
    let small = bf16::from_f32(bf16::EPSILON.to_f32() * 0.5);
    let (scale, _, _) = fake_quant_reference(&[small, -small])?;
    let wrong = bf16::from_f32(small.to_f32().max(bf16::EPSILON.to_f32()) / 448.0);
    anyhow::ensure!(
        scale.to_bits() != wrong.to_bits(),
        "max(amax,eps) control undetected"
    );
    let (zero_scale, zero_codes, _) = fake_quant_reference(&[bf16::ZERO, bf16::NEG_ZERO])?;
    anyhow::ensure!(
        zero_scale == bf16::EPSILON && zero_codes == [0, 128],
        "zero-scale boundary mismatch"
    );
    Ok(())
}

/// Effective weights equal the published layer-0 expert-0 BF16 reference bitwise.
#[ignore = "CPU-only external fixture; set FF_MINICPM_REFERENCE_DIR"]
#[test]
fn effective_weight_matches_real_expert_bitwise() -> anyhow::Result<()> {
    let dir =
        std::env::var_os("FF_MINICPM_REFERENCE_DIR").context("FF_MINICPM_REFERENCE_DIR missing")?;
    let f = std::fs::read(std::path::Path::new(&dir).join("expert_l0e0_dequant.safetensors"))
        .context("read expert_l0e0_dequant.safetensors")?;
    let tensors = safetensors::SafeTensors::deserialize(&f)?;
    let pairs = [
        ("gate", "gate_proj.weight_fp8", "gate_proj.weight_scale"),
        ("up", "up_proj.weight_fp8", "up_proj.weight_scale"),
        ("down", "down_proj.weight_fp8", "down_proj.weight_scale"),
    ];
    for (want_name, code_name, scale_name) in pairs {
        let want_vals = crate::test_support::bf16_tensor(&tensors, want_name);
        let codes = tensors.tensor(code_name)?;
        let scale_vals = crate::test_support::bf16_tensor(&tensors, scale_name);
        anyhow::ensure!(
            codes.dtype() == safetensors::Dtype::F8_E4M3,
            "{code_name}: expected F8_E4M3, got {:?}",
            codes.dtype()
        );
        let code_b = codes.data();
        anyhow::ensure!(
            code_b.len() == want_vals.len(),
            "{want_name}: extents want {} code {}",
            want_vals.len(),
            code_b.len()
        );
        let k = code_b.len() / scale_vals.len();
        anyhow::ensure!(
            scale_vals.len() * k == code_b.len(),
            "{want_name}: scale rows do not divide the codes"
        );
        let bad = code_b.iter().enumerate().find_map(|(i, &code)| {
            let got = effective_weight(code, scale_vals[i / k]);
            let exp = want_vals[i];
            (got.to_bits() != exp.to_bits()).then_some((i, got, exp))
        });
        anyhow::ensure!(
            bad.is_none(),
            "{want_name}: effective_weight mismatch at {bad:?}"
        );
        eprintln!("{want_name}: {} weights bitwise-equal", code_b.len());
    }
    Ok(())
}

#[test]
fn decode_e4m3_lut_is_bitwise_exact_for_all_256_codes() {
    for code in 0u8..=255 {
        let sign = u32::from(code & 0x80) << 24;
        let magnitude = code & 0x7f;
        let expected = if magnitude == 0x7f {
            f32::from_bits(sign | 0x7fc0_0000)
        } else {
            let exponent = magnitude >> 3;
            let mantissa = magnitude & 7;
            if exponent == 0 {
                let value = f32::from(mantissa) * (1.0 / 512.0);
                f32::from_bits(value.to_bits() | sign)
            } else {
                f32::from_bits(
                    sign | ((u32::from(exponent) + 120) << 23) | (u32::from(mantissa) << 20),
                )
            }
        };
        let f32_val = decode_e4m3(code);
        assert_eq!(
            f32_val.to_bits(),
            expected.to_bits(),
            "decode_e4m3 LUT mismatch at code 0x{code:02x}"
        );
        let f16_val = half::f16::from_f32(f32_val);
        if magnitude == 0x7f {
            assert!(f16_val.is_nan(), "E4M3 NaN code 0x{code:02x}");
        } else {
            assert_eq!(
                f16_val.to_f32().to_bits(),
                f32_val.to_bits(),
                "E4M3 code 0x{code:02x} not exact in FP16"
            );
        }
    }
}

#[test]
fn encode_e4m3_clamps_overflow_range_and_preserves_nan() {
    assert_eq!(encode_e4m3(f32::INFINITY), 0x7e);
    assert_eq!(encode_e4m3(f32::NEG_INFINITY), 0xfe);
    // NaN inputs must encode to signed E4M3 NaN, never +448.0.
    assert_eq!(encode_e4m3(f32::NAN), 0x7f);
    assert_eq!(encode_e4m3(-f32::NAN), 0xff);
    assert_eq!(encode_e4m3(f32::from_bits(0x7f80_0001)), 0x7f);
    assert_eq!(encode_e4m3(f32::from_bits(0xff80_0001)), 0xff);
    // Exhaustive check over every f32 in [448.0, 512.0] and [-512.0, -448.0].
    let mut bits = 448.0f32.to_bits();
    let end = 512.0f32.to_bits();
    while bits <= end {
        assert_eq!(encode_e4m3(f32::from_bits(bits)), 0x7e);
        assert_eq!(encode_e4m3(f32::from_bits(bits | 0x8000_0000)), 0xfe);
        bits += 1;
    }
}
