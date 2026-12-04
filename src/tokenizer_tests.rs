use super::*;

fn varint(value: u64) -> Vec<u8> {
    let mut out = Vec::new();
    let mut rest = value;
    loop {
        let byte = (rest & 0x7f) as u8;
        rest >>= 7;
        if rest == 0 {
            out.push(byte);
            return out;
        }
        out.push(byte | 0x80);
    }
}

fn piece(text: &str, kind: u64) -> Vec<u8> {
    let mut entry = vec![0x0a, u8::try_from(text.len()).unwrap()];
    entry.extend_from_slice(text.as_bytes());
    entry.extend_from_slice(&[0x15]);
    entry.extend_from_slice(&(-0.5f32).to_le_bytes());
    entry.push(0x18);
    entry.extend_from_slice(&varint(kind));
    let mut field = vec![0x0a, u8::try_from(entry.len()).unwrap()];
    field.extend_from_slice(&entry);
    field
}

#[test]
fn sentencepiece_pieces_read_the_id_order() -> Result<()> {
    let mut proto = Vec::new();
    for (text, kind) in [("<unk>", 2u64), ("▁a", 6), ("b", 6), ("▁the", 6)] {
        proto.extend_from_slice(&piece(text, kind));
    }
    proto.extend_from_slice(&[0x12, 0x02, 0x08, 0x01]);
    let pieces = sentencepiece_pieces(&proto)?;
    assert_eq!(pieces, ["<unk>", "▁a", "b", "▁the"]);
    Ok(())
}

#[test]
fn sentencepiece_pieces_reject_truncated_models() {
    let error = sentencepiece_pieces(&[0x0a, 0x10, 0x0a]).unwrap_err();
    assert!(error.to_string().contains("truncated"), "{error}");
}

#[test]
fn sentencepiece_preserves_missing_text_and_rejects_duplicate_zero_field_and_overflow_varint()
-> Result<()> {
    // Entry without field 1 must preserve id alignment as an empty piece.
    let mut proto = piece("<unk>", 2);
    proto.extend_from_slice(&[0x0a, 0x02, 0x18, 0x06]);
    proto.extend_from_slice(&piece("b", 6));
    assert_eq!(sentencepiece_pieces(&proto)?, ["<unk>", "", "b"]);

    // Duplicate field 1 inside a single SentencePiece entry must error.
    let mut dup = piece("<unk>", 2);
    dup.extend_from_slice(&[0x0a, 0x06, 0x0a, 0x01, b'a', 0x0a, 0x01, b'b']);
    assert!(sentencepiece_pieces(&dup).is_err());

    // Field number 0 tag must error.
    let mut field_zero = piece("<unk>", 2);
    field_zero.extend_from_slice(&[0x00, 0x00]);
    assert!(sentencepiece_pieces(&field_zero).is_err());

    // 10th varint byte > 1 overflows u64 and must error; byte == 1 (u64::MAX) is valid.
    let mut bad_varint = piece("<unk>", 2);
    bad_varint.extend_from_slice(&[
        0x10, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x02,
    ]);
    assert!(sentencepiece_pieces(&bad_varint).is_err());

    let mut max_varint = piece("<unk>", 2);
    max_varint.extend_from_slice(&[
        0x10, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01,
    ]);
    assert_eq!(sentencepiece_pieces(&max_varint)?, ["<unk>"]);
    Ok(())
}
