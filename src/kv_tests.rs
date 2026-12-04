use super::*;
#[test]
fn prefix_payload_excludes_unsealed_codes_and_partial_statistics() -> Result<()> {
    let format = KvFormat::Affine8;
    assert_eq!(
        format.block_bytes(2048, 129, 2177, 4, 256)?,
        4 * 129 * 256 * 4
    );
    assert_eq!(
        format.block_bytes(128, 128, 2177, 4, 256)?,
        4 * 128 * 256 * 4
    );
    assert_eq!(format.block_bytes(0, 127, 127, 4, 256)?, 4 * 127 * 256 * 4);
    Ok(())
}
#[test]
fn typed_bytes_include_scales_ring_and_cursor() -> Result<()> {
    let a = KvFormat::Affine8.layout(262144, 4, 256)?;
    assert_eq!(
        (a.codes * 2 + (a.k_stats + a.v_stats) * 4) * 16,
        8_992_587_776
    );
    assert_eq!(a.ring_elements * 4 * 16, 147_062_784);
    assert_eq!(a.bytes * 16, 9_139_650_816);
    assert_eq!(
        KvFormat::Bf16.layout(262144, 4, 256)?.bytes * 16,
        17_179_869_184
    );
    assert!(KvFormat::Affine8.layout(usize::MAX, 4, 256).is_err());
    Ok(())
}
#[test]
fn committed_complete_blocks_and_max_verify_rows() -> Result<()> {
    let ring = KvFormat::Affine8.layout(262144, 4, 256)?.ring;
    for n in 0..16384 {
        let start = sealed_until(n);
        assert!(start.is_multiple_of(128) && start <= n.saturating_sub(2048));
        let end = n + crate::mtp::MAX_VERIFY_ROWS;
        let slots = (start.max(64)..end)
            .map(|p| ring_slot(p, ring))
            .collect::<Result<std::collections::BTreeSet<_>>>()?;
        assert_eq!(slots.len(), end - start.max(64).min(end), "prefix={n}");
    }
    assert_eq!([2175, 2176, 2177].map(sealed_until), [0, 128, 128]);
    assert_eq!([2047, 2048, 2049].map(sealed_until), [0, 0, 0]);
    assert_eq!(ring_slot(63, ring)?, 63);
    assert!(ring_slot(64, 64).is_err());
    Ok(())
}

#[test]
fn block_bytes_rejects_invalid_geometry_partial_groups_and_overflow() -> Result<()> {
    assert!(KvFormat::Bf16.block_bytes(0, 16, 64, 0, 256).is_err());
    assert!(KvFormat::Bf16.block_bytes(0, 16, 64, 4, 0).is_err());
    assert!(KvFormat::Affine8.block_bytes(0, 128, 256, 4, 128).is_err());
    assert!(KvFormat::Affine8.block_bytes(0, 129, 2500, 4, 256).is_err());
    assert!(
        KvFormat::Affine8
            .block_bytes(0, 128, 2500, usize::MAX, 256)
            .is_err()
    );
    for prefix in [128usize, 2048, 2176, 2304, 2560, 4096] {
        let sealed = sealed_until(prefix);
        for start in (0..prefix).step_by(GROUP_TOKENS) {
            let max_len = (prefix - start).min(256);
            let tokens = if start < sealed {
                max_len.min(sealed - start)
            } else {
                max_len
            };
            if tokens == 0 {
                continue;
            }
            let got = KvFormat::Affine8.block_bytes(start, tokens, prefix, 4, 256)?;
            let live_ref = (start..start + tokens)
                .filter(|&p| p < SINK_TOKENS || p >= sealed)
                .count();
            let encoded = (start + tokens).min(sealed).saturating_sub(start);
            let stats = encoded / GROUP_TOKENS * 256 * 2 + encoded * 2;
            let expected = 4 * (encoded * 256 * 2 + stats * 4 + live_ref * 256 * 4);
            assert_eq!(
                got, expected,
                "prefix={prefix} start={start} tokens={tokens}"
            );
        }
    }
    Ok(())
}
