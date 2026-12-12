use super::*;

/// A prompt of a five-row card, a three-frame reference and a two-row opening turn: the
/// latents and masks of its spans, as the publisher lays them out, and the room tone of a
/// reference without a whole frame, which is the silence latent.
#[test]
fn the_prompt_spans_lay_out_both_streams_latents() {
    let reference: Vec<bf16> = (0..12)
        .map(|index| bf16::from_f32((index / 4 + 1) as f32))
        .collect();
    let silence = vec![bf16::from_f32(9.0); 4];
    let value = |number: f32| vec![bf16::from_f32(number); 4];
    let (none, one, two, three) = (value(0.0), value(1.0), value(2.0), value(3.0));
    let hush = silence.clone();
    let streams = |latents: &[bf16], rows_of: usize| {
        let stream = |block: usize| {
            (0..rows_of)
                .map(|row| {
                    latents[(block * rows_of + row) * 4..(block * rows_of + row + 1) * 4].to_vec()
                })
                .collect::<Vec<_>>()
        };
        (stream(0), stream(1))
    };
    let shape = PromptShape {
        card: 5,
        frames: 3,
        grid: 2,
        total: 10,
        room: 1,
        room_is_silence: false,
    };
    // The whole prompt as one span, its bucket sixteen rows.
    let (model, user) = streams(&shape.latents(0, 10, 16, 4, &reference, &silence), 16);
    assert_eq!(
        model,
        [
            none.clone(),
            none.clone(),
            none.clone(),
            none.clone(),
            none.clone(),
            one,
            two.clone(),
            three.clone(),
            two.clone(),
            two.clone(),
            none.clone(),
            none.clone(),
            none.clone(),
            none.clone(),
            none.clone(),
            none.clone()
        ]
    );
    assert_eq!(
        user,
        [
            none.clone(),
            none.clone(),
            none.clone(),
            none.clone(),
            none.clone(),
            none.clone(),
            none.clone(),
            none.clone(),
            hush.clone(),
            hush.clone(),
            none.clone(),
            none.clone(),
            none.clone(),
            none.clone(),
            none.clone(),
            none.clone()
        ]
    );
    assert_eq!(
        shape.masks(0, 10),
        (
            vec![0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
            vec![0, 0, 0, 0, 0, 0, 0, 0, 1, 1]
        )
    );
    // The last three rows as a span of their own, its bucket four rows.
    let (model, user) = streams(&shape.latents(7, 3, 4, 4, &reference, &silence), 4);
    assert_eq!(model, [three, two.clone(), two, none.clone()]);
    assert_eq!(
        user,
        [none.clone(), hush.clone(), hush.clone(), none.clone()]
    );
    assert_eq!(shape.masks(7, 3), (vec![1, 1, 1], vec![0, 1, 1]));
    // A reference without a whole frame: the room tone is the silence latent.
    let short = PromptShape {
        card: 2,
        frames: 1,
        grid: 2,
        total: 5,
        room: 0,
        room_is_silence: true,
    };
    let (model, user) = streams(&short.latents(0, 5, 8, 4, &reference, &silence), 8);
    assert_eq!(
        model,
        [
            none.clone(),
            none.clone(),
            value(1.0),
            hush.clone(),
            hush.clone(),
            none.clone(),
            none.clone(),
            none.clone()
        ]
    );
    assert_eq!(
        user,
        [
            none.clone(),
            none.clone(),
            none.clone(),
            hush.clone(),
            hush,
            none.clone(),
            none.clone(),
            none
        ]
    );
}

#[test]
fn decision_token_index_and_prefill_span_buckets_enforce_bounds() -> Result<()> {
    assert_eq!(decision_token_index(0, 128)?, 0);
    assert_eq!(decision_token_index(127, 128)?, 127);
    assert!(decision_token_index(128, 128).is_err());
    assert!(decision_token_index(u32::MAX, 128).is_err());
    let buckets = prefill_span_buckets(512)?;
    assert!(
        buckets.len() <= 32 && buckets.contains(&512) && !buckets.contains(&1),
        "expected compact prefill buckets for 512, got {} entries: {buckets:?}",
        buckets.len()
    );
    assert_eq!(
        buckets,
        (1..=512u32)
            .map(|rows| crate::backend::cuda::engine::bucketed_prefill_rows(rows, 512))
            .collect::<Result<BTreeSet<_>>>()?
            .into_iter()
            .filter(|&rows| rows > 1)
            .map(|rows| rows as usize)
            .collect::<Vec<_>>()
    );
    Ok(())
}

#[cfg(feature = "cuda")]
mod ops;
