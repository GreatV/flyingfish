#[test]
fn d128_exact_length_and_offsets() -> Result<()> {
    for n in [128, 129] {
        assert_eq!(decode_kv_length(n, 129)?, n as u32);
    }
    for n in [-1, 0, 130, 256] {
        assert!(decode_kv_length(n, 129).is_err());
    }
    let width = 32 * 128;
    assert_eq!(decode_row_span("Q", width + 8, 8, width)?, 8..width + 8);
    for (elements, offset) in [
        (width - 1, 0),
        (width + 8, 9),
        (width, width + 1),
        (width, usize::MAX),
    ] {
        assert!(decode_row_span("output", elements, offset, width).is_err());
    }
    Ok(())
}
