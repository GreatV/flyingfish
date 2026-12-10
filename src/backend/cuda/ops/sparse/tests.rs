use super::*;

#[test]
fn face_counts_preserve_empty_faces_and_reject_invalid_scans() -> Result<()> {
    let offsets = vec![0, 0, 3, 3, 11, 12, 12];
    let allocation = offsets.as_ptr();
    assert_eq!(largest_face(&offsets)?, 8);
    let counts = face_counts_from_offsets(offsets);
    assert_eq!(counts, [0, 3, 0, 8, 1, 0]);
    assert_eq!(counts.as_ptr(), allocation);
    for invalid in [&[][..], &[0], &[1, 2], &[0, 5, 4]] {
        assert!(largest_face(invalid).is_err());
    }
    Ok(())
}
