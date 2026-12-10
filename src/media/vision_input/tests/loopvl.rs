use super::super::*;

#[test]
fn loopvl_compact_positions_and_media_bounds() -> Result<()> {
    for (h, w) in [(19, 29), (34, 60)] {
        let count = h * w;
        let begin = 7;
        let rows = begin + count + 22;
        let tokens = vec![1; rows];
        let mut modality = vec![0; rows];
        modality[begin..begin + count].fill(1);
        let pixels = vec![0.25; count * 588];
        let grids = [ImageGrid {
            t: 1,
            h: h as u32,
            w: w as u32,
        }];
        let input = MultimodalInput {
            audio: &[],
            input_ids: &tokens,
            modality_ids: &modality,
            pixel_values: &pixels,
            grids: &grids,
        };
        let plan = input.validate_loopvl(65536, 8192, rows + 32)?;
        for p in 0..count {
            assert_eq!(plan.axes[0][begin + p], (begin + p / w) as i32);
            assert_eq!(plan.axes[1][begin + p], (begin + p % w) as i32);
        }
        assert_eq!(plan.axes[0][begin + count], (begin + h.max(w)) as i32);
        assert_eq!(plan.decode_position(rows)?, (begin + h.max(w) + 22) as i32);
        assert_eq!(plan.slots()[0].tokens, begin..begin + count);
        assert!(input.validate_loopvl(65536, 8192, rows).is_err());
        assert!(
            MultimodalInput {
                audio: &[],
                pixel_values: &pixels[..pixels.len() - 1],
                ..input
            }
            .validate_loopvl(65536, 8192, rows + 32)
            .is_err()
        );
        let mut invalid_modality = modality.clone();
        invalid_modality[begin + count] = 1;
        assert!(
            MultimodalInput {
                audio: &[],
                modality_ids: &invalid_modality,
                ..input
            }
            .validate_loopvl(65536, 8192, rows + 32)
            .is_err()
        );
    }
    Ok(())
}

#[test]
fn dinov3_rope_table_matches_model_definition() -> Result<()> {
    let table = super::super::dinov3_rope_table_bf16(5, 64, 64, 64, 100.0)?;
    assert_eq!(table.len(), 4101 * 64);
    for row in 0..5 {
        for col in 0..32 {
            assert_eq!(table[row * 64 + col].to_bits(), 0x3f80);
        }
        for col in 32..64 {
            assert_eq!(table[row * 64 + col].to_bits(), 0x0000);
        }
    }
    let expected_row5_cos: [u16; 8] = [
        0x3f7f, 0xbd98, 0xbf72, 0xbf5c, 0xbec0, 0x3dd5, 0x3ee8, 0x3f2e,
    ];
    let expected_row5_sin: [u16; 8] = [
        0x3dc9, 0x3f7f, 0x3ea9, 0xbf02, 0xbf6d, 0xbf7f, 0xbf64, 0xbf3c,
    ];
    let expected_row4100_sin: [u16; 8] = [
        0xbdc9, 0xbf7f, 0xbea9, 0x3f02, 0x3f6d, 0x3f7f, 0x3f64, 0x3f3c,
    ];
    for i in 0..8 {
        assert_eq!(table[5 * 64 + i].to_bits(), expected_row5_cos[i]);
        assert_eq!(table[5 * 64 + 32 + i].to_bits(), expected_row5_sin[i]);
        assert_eq!(table[4100 * 64 + i].to_bits(), expected_row5_cos[i]);
        assert_eq!(table[4100 * 64 + 32 + i].to_bits(), expected_row4100_sin[i]);
    }
    let fnv1a64 = |items: &[half::bf16]| -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for v in items {
            for b in v.to_bits().to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
        h
    };
    assert_eq!(fnv1a64(&table), 0x328d_0244_c944_5525);
    let wrong_theta = super::super::dinov3_rope_table_bf16(5, 64, 64, 64, 10000.0)?;
    assert_ne!(fnv1a64(&wrong_theta), 0x328d_0244_c944_5525);
    Ok(())
}
