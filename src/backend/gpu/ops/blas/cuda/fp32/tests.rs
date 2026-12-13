use super::*;

#[test]
fn fp32_up_requires_the_qualified_device_and_library() {
    assert!(qualified(89, 130401).is_empty());
    assert!(qualified(89, 130800).is_empty());
    assert!(qualified(121, 130401).is_empty());
    let candidates = qualified(121, 130800);
    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].id, 16);
    assert_eq!(candidates[0].split_k, 1);
    assert!(Fp32Projection::matches(UP));
    assert!(!Fp32Projection::matches(LinearShape { rows: 56, ..UP }));
    assert!(!Fp32Projection::matches(LinearShape {
        rows: 64,
        input: 4096,
        output: 1024
    }));
}
