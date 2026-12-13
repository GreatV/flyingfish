use super::*;

fn sample_params(mult: u32, hidden: u32) -> HcParams {
    HcParams {
        mult,
        hidden,
        iters: 20,
        eps: 1e-6,
        norm_eps: 1e-6,
    }
}

#[test]
fn embed_stream_chunks_fast_path_and_i32_splitting() -> Result<()> {
    assert_eq!(embed_stream_chunks(1, 4, 8192)?, [(0, 1)]);
    assert_eq!(embed_stream_chunks(65_535, 4, 8192)?, [(0, 65_535)]);
    assert_eq!(
        embed_stream_chunks(65_536, 4, 8192)?,
        [(0, 65_535), (65_535, 1)]
    );
    assert_eq!(
        embed_stream_chunks(74_899, 4, 7168)?,
        [(0, 74_898), (74_898, 1)]
    );
    let multi = embed_stream_chunks(200_000, 4, 8192)?;
    assert_eq!(multi.len(), 4);
    let mut cursor = 0;
    for (start, count) in multi {
        assert_eq!(start, cursor);
        assert!(count > 0 && count * 4 * 8192 <= i32::MAX as usize);
        cursor += count;
    }
    assert_eq!(cursor, 200_000);
    for (rows, mult, hidden) in [
        (0, 4, 8192),
        (1, 0, 8192),
        (1, 4, 0),
        (1, 4, i32::MAX as usize / 2),
        (usize::MAX, 4, 8192),
    ] {
        assert!(embed_stream_chunks(rows, mult, hidden).is_err());
    }

    let cap = checked_capacity(&sample_params(4, 5120), 16)?;
    assert_eq!(
        (
            cap.basis,
            cap.fn_cols,
            cap.stream,
            cap.mix,
            cap.comb,
            cap.partials
        ),
        (24, 20_480, 327_680, 64, 256, 400)
    );
    for (mult, hidden, rows) in [
        (4, 0, 16),
        (4, 5120, 0),
        (1, 5120, 16),
        (4, u32::MAX / 2, 1),
        (4, 1 << 29, 1),
        (4, 5120, i32::MAX as usize + 1),
        (50_000, 1, 1),
    ] {
        assert!(checked_capacity(&sample_params(mult, hidden), rows).is_err());
    }

    assert_eq!(
        checkpoint_element_count(1usize << 62, 1usize << 32, 1usize << 30)?,
        1usize << 60
    );
    for (len, live, saved) in [(0, 4, 2), (16, 0, 1), (16, 4, 0), (16, 4, 5), (15, 4, 2)] {
        assert!(checkpoint_element_count(len, live, saved).is_err());
    }
    let live = |mix_lens: &'static [usize]| CheckpointShape {
        rows: 8,
        stream_len: 8 * 4 * 64,
        mix_lens,
    };
    let saved = |stream_len: usize, mix_lens: &'static [usize]| CheckpointShape {
        rows: 4,
        stream_len,
        mix_lens,
    };
    let live_mix = &[32, 32, 32, 32, 128][..];
    let saved_mix = &[16, 16, 16, 16, 64][..];
    assert_eq!(
        validate_checkpoint_layout(live(live_mix), saved(4 * 4 * 64, saved_mix))?,
        [4, 4, 4, 4, 16]
    );
    for (a, b) in [
        (live(live_mix), saved(4 * 4 * 64, &[16, 16, 64])),
        (live(&[32, 32, 128]), saved(4 * 4 * 64, saved_mix)),
        (live(live_mix), saved(4 * 4 * 32, saved_mix)),
        (live(live_mix), saved(4 * 4 * 64, &[16, 16, 16, 16, 16])),
    ] {
        assert!(validate_checkpoint_layout(a, b).is_err());
    }

    let dim = 96usize;
    let expected: Vec<usize> = (1..=dim).collect();
    for mult in [1usize, 2, 3, 5, 8] {
        let spans = doubling_copy_spans(mult, dim)?;
        assert_eq!(
            spans.len(),
            mult.next_power_of_two().trailing_zeros() as usize
        );
        let mut buf = vec![0usize; mult * dim];
        buf[..dim].copy_from_slice(&expected);
        let mut copied = dim;
        for (dst_offset, len) in spans {
            assert_eq!(dst_offset, copied);
            assert!(len > 0 && len <= copied && dst_offset + len <= mult * dim);
            buf.copy_within(0..len, dst_offset);
            copied += len;
        }
        assert_eq!(copied, mult * dim);
        assert!(
            buf.chunks_exact(dim)
                .all(|chunk| chunk == expected.as_slice())
        );
    }
    for (mult, d) in [(0, 128), (4, 0), (usize::MAX, 2)] {
        assert!(doubling_copy_spans(mult, d).is_err());
    }
    Ok(())
}
