use super::*;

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

fn delegate_grid(width: u32, height: u32, minimum: u32, maximum: u32) -> Result<(u32, u32)> {
    let aspect = f64::from(height) / f64::from(width);
    let raw_area = f64::from(width) * f64::from(height);
    let min_pixels = f64::from(minimum) * 14.0 * 14.0 * 1.5;
    let max_pixels = f64::from(maximum) * 14.0 * 14.0 * 0.95;
    let target = if raw_area > max_pixels {
        (max_pixels / 1.0).max(min_pixels)
    } else {
        raw_area
    };
    let aligned = |area: f64, ceil: bool| {
        let w = (area / aspect).sqrt();
        let h = w * aspect;
        let align = |v: f64| {
            let units = if ceil {
                (v / 14.0).ceil()
            } else {
                (v / 14.0).round_ties_even()
            };
            (units as u32).max(1) * 14
        };
        (align(h), align(w))
    };
    let (mut h, mut w) = aligned(target, false);
    if f64::from(h * w) < min_pixels {
        let w_min = (min_pixels / aspect).sqrt();
        let h_min = w_min * aspect;
        h = ((h_min / 14.0).ceil() as u32).max(1) * 14;
        w = ((w_min / 14.0).ceil() as u32).max(1) * 14;
    }
    Ok((h / 14, w / 14))
}

fn dynamic_grid(width: u32, height: u32, minimum: u32, maximum: u32) -> Result<(u32, u32)> {
    ensure!(width > 0 && height > 0, "image extent");
    ensure!(minimum > 0 && maximum >= minimum, "visual token budget");
    let mut delegate_min = ((f64::from(minimum) / 1.5).floor() as u32).max(1);
    let mut delegate_max = ((f64::from(maximum) / 0.95).ceil() as u32).max(delegate_min);
    for _ in 0..12 {
        let (gh, gw) = delegate_grid(width, height, delegate_min, delegate_max)?;
        let count = gh * gw;
        if (minimum..=maximum).contains(&count) {
            return Ok((gh, gw));
        }
        if count > maximum {
            delegate_max = delegate_min.max(
                (f64::from(delegate_max) * f64::from(maximum) / f64::from(count) * 0.98).floor()
                    as u32,
            );
        } else {
            delegate_min = delegate_max.min(
                (f64::from(delegate_min) * f64::from(minimum) / f64::from(count) * 1.02).ceil()
                    as u32,
            );
        }
    }
    bail!("dynamic visual token budget did not converge")
}

fn pack_2x3(input: &[f32]) -> Vec<f32> {
    let mut output = vec![0.0; 6 * 588];
    for patch in 0..6 {
        let pr = patch / 3;
        let pc = patch % 3;
        for channel in 0..3 {
            for y in 0..14 {
                for x in 0..14 {
                    let source = channel * 28 * 42 + (pr * 14 + y) * 42 + pc * 14 + x;
                    let target = patch * 588 + channel * 196 + y * 14 + x;
                    output[target] = input[source];
                }
            }
        }
    }
    output
}

#[test]
fn loopvl_dynamic_grid_and_patch_packing() -> Result<()> {
    assert_eq!(dynamic_grid(406, 266, 256, 2048)?, (19, 29));
    assert_eq!(dynamic_grid(840, 476, 256, 2048)?, (34, 60));
    for &(w, h) in &[(17, 4099), (4099, 17), (28, 28)] {
        let (gh, gw) = dynamic_grid(w, h, 256, 2048)?;
        assert!((256..=2048).contains(&(gh * gw)));
    }
    assert!(dynamic_grid(0, 28, 256, 2048).is_err());
    let input: Vec<f32> = (0..3 * 28 * 42).map(|v| v as f32).collect();
    let packed = pack_2x3(&input);
    for patch in 0..6 {
        for channel in 0..3 {
            for y in 0..14 {
                for x in 0..14 {
                    let source = channel * 28 * 42 + (patch / 3 * 14 + y) * 42 + patch % 3 * 14 + x;
                    let target = patch * 588 + channel * 196 + y * 14 + x;
                    assert_eq!(packed[target], input[source]);
                }
            }
        }
    }
    println!("PASS loopvl_dynamic_grid grids=19x29,34x60 patch_rows=6x588");
    Ok(())
}

#[test]
fn dinov3_rope_table_matches_model_definition() -> Result<()> {
    let table = super::dinov3_rope_table_bf16(5, 64, 64, 64, 100.0)?;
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
    let wrong_theta = super::dinov3_rope_table_bf16(5, 64, 64, 64, 10000.0)?;
    assert_ne!(fnv1a64(&wrong_theta), 0x328d_0244_c944_5525);
    Ok(())
}
