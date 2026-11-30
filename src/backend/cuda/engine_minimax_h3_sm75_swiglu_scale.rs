fn swiglu_pow2_k(max_abs: f32) -> i32 {
    let mut m = max_abs;
    let mut k = 0;
    while m > 32768.0 && k < 127 {
        m *= 0.5;
        k += 1;
    }
    k
}

fn sm75_fp16_store_faults(v: f32) -> bool {
    !v.is_finite() || v > 65504.0 || v < -65504.0
}

#[test]
fn pow2_k_selects_the_boundary_and_the_k7_set() {
    assert_eq!(swiglu_pow2_k(32768.0), 0);
    assert_eq!(swiglu_pow2_k(65504.0), 1);
    assert_eq!(swiglu_pow2_k(2_097_153.0), 7);
    assert_eq!(swiglu_pow2_k(4_194_304.0), 7);
}

#[test]
fn unscaled_product_trips_the_fp16_store_check() {
    assert!(sm75_fp16_store_faults(108_032.0));
    assert!(!sm75_fp16_store_faults(108_032.0 / 4.0));
    assert!(!sm75_fp16_store_faults(65504.0));
    assert!(!sm75_fp16_store_faults(-65504.0));
}
