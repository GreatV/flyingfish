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
    assert_eq!(
        embed_stream_chunks(104_858, 4, 5120)?,
        [(0, 104_857), (104_857, 1)]
    );

    let multi = embed_stream_chunks(200_000, 4, 8192)?;
    assert_eq!(multi.len(), 4);
    let mut cursor = 0;
    for (start, count) in multi {
        assert_eq!(start, cursor);
        assert!(count > 0 && count <= i32::MAX as usize);
        assert!(count * 4 * 8192 <= i32::MAX as usize);
        cursor += count;
    }
    assert_eq!(cursor, 200_000);

    assert!(embed_stream_chunks(0, 4, 8192).is_err());
    assert!(embed_stream_chunks(1, 0, 8192).is_err());
    assert!(embed_stream_chunks(1, 4, 0).is_err());
    assert!(embed_stream_chunks(1, 4, i32::MAX as usize / 2).is_err());
    assert!(embed_stream_chunks(usize::MAX, 4, 8192).is_err());
    Ok(())
}

#[test]
fn use_split_mixes_routes_f32_non_split_even_with_partials() {
    assert!(!use_split_mixes(HcFnDtype::F32, true));
    assert!(!use_split_mixes(HcFnDtype::F32, false));
    assert!(use_split_mixes(HcFnDtype::Bf16, true));
    assert!(!use_split_mixes(HcFnDtype::Bf16, false));
}

#[test]
fn checked_capacity_rejects_zero_hidden_and_overflows() -> Result<()> {
    let cap = checked_capacity(&sample_params(4, 5120), 16)?;
    assert_eq!(cap.basis, 24);
    assert_eq!(cap.fn_cols, 20_480);
    assert_eq!(cap.stream, 327_680);
    assert_eq!(cap.mix, 64);
    assert_eq!(cap.comb, 256);
    assert_eq!(cap.partials, 400);

    assert!(checked_capacity(&sample_params(4, 0), 16).is_err());
    assert!(checked_capacity(&sample_params(4, 5120), 0).is_err());
    assert!(checked_capacity(&sample_params(1, 5120), 16).is_err());
    assert!(checked_capacity(&sample_params(4, u32::MAX / 2), 1).is_err());
    assert!(checked_capacity(&sample_params(4, 1 << 29), 1).is_err());
    assert!(checked_capacity(&sample_params(4, 5120), i32::MAX as usize + 1).is_err());
    assert!(checked_capacity(&sample_params(50_000, 1), 1).is_err());
    Ok(())
}

#[test]
fn checkpoint_layout_rejects_mix_mismatch_and_avoids_mul_overflow() -> Result<()> {
    assert_eq!(
        checkpoint_element_count(1usize << 62, 1usize << 32, 1usize << 30)?,
        1usize << 60
    );
    assert!(checkpoint_element_count(0, 4, 2).is_err());
    assert!(checkpoint_element_count(16, 0, 1).is_err());
    assert!(checkpoint_element_count(16, 4, 0).is_err());
    assert!(checkpoint_element_count(16, 4, 5).is_err());
    assert!(checkpoint_element_count(15, 4, 2).is_err());

    let live_five = CheckpointShape {
        rows: 8,
        stream_len: 8 * 4 * 64,
        mix_lens: &[32, 32, 32, 32, 128],
    };
    let saved_five = CheckpointShape {
        rows: 4,
        stream_len: 4 * 4 * 64,
        mix_lens: &[16, 16, 16, 16, 64],
    };
    assert_eq!(
        validate_checkpoint_layout(live_five, saved_five)?,
        [4, 4, 4, 4, 16]
    );

    let saved_three = CheckpointShape {
        rows: 4,
        stream_len: 4 * 4 * 64,
        mix_lens: &[16, 16, 64],
    };
    assert!(
        validate_checkpoint_layout(
            CheckpointShape {
                rows: 8,
                stream_len: 8 * 4 * 64,
                mix_lens: &[32, 32, 32, 32, 128],
            },
            saved_three,
        )
        .is_err()
    );
    assert!(
        validate_checkpoint_layout(
            CheckpointShape {
                rows: 8,
                stream_len: 8 * 4 * 64,
                mix_lens: &[32, 32, 128],
            },
            CheckpointShape {
                rows: 4,
                stream_len: 4 * 4 * 64,
                mix_lens: &[16, 16, 16, 16, 64],
            },
        )
        .is_err()
    );
    assert!(
        validate_checkpoint_layout(
            CheckpointShape {
                rows: 8,
                stream_len: 8 * 4 * 64,
                mix_lens: &[32, 32, 32, 32, 128],
            },
            CheckpointShape {
                rows: 4,
                stream_len: 4 * 4 * 32,
                mix_lens: &[16, 16, 16, 16, 64],
            },
        )
        .is_err()
    );
    assert!(
        validate_checkpoint_layout(
            CheckpointShape {
                rows: 8,
                stream_len: 8 * 4 * 64,
                mix_lens: &[32, 32, 32, 32, 128],
            },
            CheckpointShape {
                rows: 4,
                stream_len: 4 * 4 * 64,
                mix_lens: &[16, 16, 16, 16, 16],
            },
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn doubling_copy_spans_cover_stream_in_log2_steps() -> Result<()> {
    for dim in [96usize, 128] {
        let expected: Vec<usize> = (1..=dim).collect();
        for mult in [1usize, 2, 3, 4, 5, 8] {
            let spans = doubling_copy_spans(mult, dim)?;
            let expected_steps = mult.next_power_of_two().trailing_zeros() as usize;
            assert_eq!(spans.len(), expected_steps);

            let mut buf = vec![0usize; mult * dim];
            buf[..dim].copy_from_slice(&expected);
            let mut copied = dim;
            for (dst_offset, len) in spans {
                assert_eq!(dst_offset, copied);
                assert!(len > 0 && len <= copied);
                assert!(dst_offset + len <= mult * dim);
                buf.copy_within(0..len, dst_offset);
                copied += len;
            }
            assert_eq!(copied, mult * dim);
            for chunk in buf.chunks_exact(dim) {
                assert_eq!(chunk, expected.as_slice());
            }
        }
    }
    assert!(doubling_copy_spans(0, 128).is_err());
    assert!(doubling_copy_spans(4, 0).is_err());
    assert!(doubling_copy_spans(usize::MAX, 2).is_err());
    Ok(())
}
