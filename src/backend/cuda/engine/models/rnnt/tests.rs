use super::*;
use crate::backend::cuda::Device;
use crate::backend::cuda::engine::profile::Range;
use std::path::Path;

#[test]
#[ignore = "requires CUDA and the published Nemotron ASR encoder"]
fn joint_rows_match_copy_reference() -> Result<()> {
    let device = Device::new(0)?;
    let encoder =
        ParakeetEncoder::load_nemotron(Path::new(&std::env::var("FF_NEMOTRON_MODEL")?), &device)?;
    let stream = &encoder.stream;
    let hidden = 640;
    let width = 17;
    let pattern = |i: usize, prime: usize| ((i % prime) as f32 - (prime / 2) as f32) / 32.0;
    let rows: Vec<_> = (0..5 * hidden)
        .map(|i| {
            if i % hidden == 0 {
                -0.0
            } else {
                pattern(i, 251)
            }
        })
        .collect();
    let projected = stream.clone_htod(&rows)?;
    let head = Linear {
        weight: stream.clone_htod(
            &(0..width * hidden)
                .map(|i| pattern(i, 257))
                .collect::<Vec<_>>(),
        )?,
        bias: None,
        input: hidden as u32,
        output: width as u32,
    };
    let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    for stride in [1, 4] {
        let prediction: Vec<_> = (0..stride * hidden)
            .map(|i| {
                if i % hidden == 0 {
                    -0.0
                } else {
                    pattern(i, 239)
                }
            })
            .collect();
        let pred = stream.clone_htod(&prediction)?;
        let n = prediction.len();
        let mut frame = stream.alloc_zeros(n)?;
        let mut sum = stream.alloc_zeros(n)?;
        let mut act = stream.alloc_zeros(n)?;
        let mut logits = stream.alloc_zeros(stride * width)?;
        let mut top2 = Top2Rows::new(stream, stride, width)?;
        let poison = vec![f32::NAN; n];
        for order in [[0, 3, 1, 3], [4, 0, 4, 2]] {
            let offsets = order.map(|row| row * hidden);
            let offsets = &offsets[..stride];
            let mut reference = None;
            for copy in [true, false] {
                stream.memcpy_htod(&poison, &mut frame)?;
                stream.memcpy_htod(&poison, &mut sum)?;
                stream.memcpy_htod(&poison, &mut act)?;
                stream.memcpy_htod(&vec![f32::NAN; logits.len()], &mut logits)?;
                {
                    let name = match (copy, stride) {
                        (true, 1) => c"rnnt.copy.one",
                        (false, 1) => c"rnnt.direct.one",
                        (true, _) => c"rnnt.copy.four",
                        (false, _) => c"rnnt.direct.four",
                    };
                    let _range = Range::new(true, name);
                    if copy {
                        for (lane, &start) in offsets.iter().enumerate() {
                            stream.memcpy_dtod(
                                &projected.slice(start..start + hidden),
                                &mut frame.slice_mut(lane * hidden..(lane + 1) * hidden),
                            )?;
                        }
                        stream.memcpy_dtod(&pred, &mut sum)?;
                        encoder.residual(&mut sum, &frame, 1.0)?;
                    } else {
                        joint_sum(
                            &encoder, &projected, offsets, hidden, &pred, &mut frame, &mut sum,
                        )?;
                    }
                }
                encoder.activate_into(&sum, stride as u32, hidden as u32, 0, &mut act)?;
                encoder.lane_linear_into(&act, stride as u32, stride as u32, &head, &mut logits)?;
                let mut choices = vec![[0u32; 2]; stride];
                top2.read(stream, &logits, f32::MAX, &mut choices)?;
                let sums = stream.clone_dtoh(&sum)?;
                assert_eq!(sums[0].to_bits(), (-0.0f32).to_bits());
                let result = (
                    bits(sums),
                    bits(stream.clone_dtoh(&act)?),
                    bits(stream.clone_dtoh(&logits)?),
                    choices,
                );
                if copy {
                    reference = Some(result);
                } else {
                    assert_eq!(Some(result), reference);
                }
            }
            let mut shifted = offsets.to_vec();
            shifted[0] = ((order[0] + 1) % 5) * hidden;
            joint_sum(
                &encoder, &projected, &shifted, hidden, &pred, &mut frame, &mut sum,
            )?;
            assert_ne!(bits(stream.clone_dtoh(&sum)?), reference.unwrap().0);
            assert_eq!(bits(stream.clone_dtoh(&pred)?), bits(prediction.clone()));
            assert_eq!(bits(stream.clone_dtoh(&projected)?), bits(rows.clone()));
        }
        let mut bad = vec![0; stride];
        bad[stride - 1] = usize::MAX;
        assert!(
            joint_sum(
                &encoder, &projected, &bad, hidden, &pred, &mut frame, &mut sum
            )
            .is_err()
        );
    }
    Ok(())
}
