use super::*;

fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let bit = crc & 1;
            crc >>= 1;
            if bit == 1 {
                crc ^= 0xedb8_8320;
            }
        }
    }
    !crc
}

#[test]
fn oversized_rgba_png_is_rejected_before_allocation() -> Result<()> {
    // Encode a real 1x1 RGBA PNG, then patch its IHDR to declare
    // 4096x4096 (16.8M pixels, above MAX_SOURCE_PIXELS) with a matching
    // CRC; the frame is never decoded because the dimension check must
    // fire first, so the bogus declared size never allocates.
    let mut encoded = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut encoded, 1, 1);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&[10, 20, 30, 255])?;
        writer.finish()?;
    }
    let width_at = encoded
        .windows(4)
        .position(|w| w == b"IHDR")
        .expect("IHDR present")
        + 4;
    encoded[width_at..width_at + 4].copy_from_slice(&16384u32.to_be_bytes());
    encoded[width_at + 4..width_at + 8].copy_from_slice(&16384u32.to_be_bytes());
    // Recompute the IHDR CRC over the patched type + data.
    let crc = crc32(&encoded[width_at - 4..width_at + 13]);
    let crc_at = width_at + 13;
    encoded[crc_at..crc_at + 4].copy_from_slice(&crc.to_be_bytes());
    let png = encoded;
    let error = decode_image_rgba(&png, None).unwrap_err();
    assert!(
        error.to_string().contains("exceeds pixel limit"),
        "unexpected error: {error}"
    );
    Ok(())
}
