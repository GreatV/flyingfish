use super::super::mtp_bound_rows;
use crate::backend::cuda::engine::models::mtp::bucketed_prefill_rows;
use anyhow::Result;

#[test]
fn the_bound_set_is_the_bucket_closure() {
    let set = |rows: &[usize]| {
        rows.iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>()
    };
    assert_eq!(mtp_bound_rows(4), set(&[1, 2, 3, 4]));
    assert_eq!(mtp_bound_rows(16), set(&(1..=16).collect::<Vec<_>>()));
    assert_eq!(
        mtp_bound_rows(2048),
        set(&[
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 32, 64, 128, 256, 512, 1024,
            2048
        ])
    );
    assert_eq!(
        mtp_bound_rows(3000),
        set(&[
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 32, 64, 128, 256, 512, 1024,
            2048, 3000
        ])
    );
}

#[test]
fn every_request_row_maps_into_the_bound_set() -> Result<()> {
    for chunk in [4usize, 16, 3000, 2048] {
        let bound = mtp_bound_rows(chunk);
        for rows in 1..=chunk {
            let bucket = bucketed_prefill_rows(rows as u32, chunk as u32)? as usize;
            assert!(
                bound.contains(&bucket),
                "chunk {chunk} rows {rows} map to unbound bucket {bucket}"
            );
        }
        assert!(
            bucketed_prefill_rows(chunk as u32 + 1, chunk as u32).is_err(),
            "rows beyond the chunk must be rejected"
        );
    }
    Ok(())
}
