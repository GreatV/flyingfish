#[test]
fn d128_exact_length_and_offsets() -> Result<()> {
    assert_eq!(decode_kv_length(128, 129)?, 128);
    assert!(decode_kv_length(0, 129).is_err());
    assert!(decode_kv_length(130, 129).is_err());
    let width = 32 * 128;
    assert_eq!(decode_row_span("Q", width + 8, 8, width)?, 8..width + 8);
    assert!(decode_row_span("output", width - 1, 0, width).is_err());
    assert!(decode_row_span("output", width + 8, 9, width).is_err());
    assert!(decode_row_span("output", width, usize::MAX, width).is_err());
    Ok(())
}
