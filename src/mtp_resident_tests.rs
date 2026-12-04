use super::*;
#[test]
fn request_reserves_next_slot_and_rejects_overflow() {
    assert!(check_request(31, 1, 32).is_ok());
    for (p, n, c) in [
        (0, 1, 32),
        (1, 0, 32),
        (32, 1, 32),
        (usize::MAX, 1, usize::MAX),
    ] {
        assert!(check_request(p, n, c).is_err());
    }
}
