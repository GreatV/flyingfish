use super::*;

/// Dual-shift 16-step Euler denoising without CFG: verifies exact per-step video/audio schedules,
/// T2V updates of every frame, and I2V pinning of frame 0 to `first_frame` at `t = 0.0` before
/// and after every step (with T2V as the discriminating control).
#[test]
fn denoise_euler_t2v_and_i2v_pin_first_frame_and_separate_shifts() -> Result<()> {
    let shape = [2, 3, 2, 2]; // z=2, T=3, H=2, W=2 -> plane=4, positions=12
    let [z, t, h, w] = shape;
    let plane = h * w;
    let positions = t * plane;
    let audio_rows = 3usize;
    let text_rows = 5usize;
    let video_init: Vec<f32> = (0..z * positions).map(|i| 0.1 * i as f32).collect();
    let audio_init: Vec<f32> = (0..audio_rows * AUDIO_LATENT)
        .map(|i| -0.05 * i as f32)
        .collect();
    let first_frame: Vec<f32> = (0..z * plane).map(|i| 10.0 + i as f32).collect();

    let mut seen_times_t2v = Vec::new();
    let (v_t2v, a_t2v) = denoise_euler_raw(
        (video_init.clone(), audio_init.clone()),
        shape,
        None,
        (text_rows, 16),
        (7.0, 3.0),
        |v_tok, a_lat, time| {
            seen_times_t2v.push(time.to_vec());
            // Constant unit velocity integrates exactly to init - 1.0 over t: 1.0 -> 0.0.
            Ok((vec![1.0; v_tok.len()], vec![2.0; a_lat.len()]))
        },
    )?;
    assert_eq!(seen_times_t2v.len(), 16);
    // Midpoint step 8 has video_t = 7/8 != audio_t = 3/4, text_t = 0.0.
    assert!((seen_times_t2v[8][0] - 7.0 / 8.0).abs() < 1e-6);
    assert!((seen_times_t2v[8][positions] - 3.0 / 4.0).abs() < 1e-6);
    assert!(
        seen_times_t2v[8][positions + audio_rows..]
            .iter()
            .all(|&x| x == 0.0)
    );
    for (&out, &init) in v_t2v.iter().zip(&video_init) {
        assert!((out - (init - 1.0)).abs() < 1e-5);
    }
    for (&out, &init) in a_t2v.iter().zip(&audio_init) {
        assert!((out - (init - 2.0)).abs() < 1e-5);
    }

    let mut seen_times_i2v = Vec::new();
    let (v_i2v, a_i2v) = denoise_euler_raw(
        (video_init.clone(), audio_init.clone()),
        shape,
        Some(&first_frame),
        (text_rows, 16),
        (7.0, 3.0),
        |v_tok, a_lat, time| {
            seen_times_i2v.push(time.to_vec());
            // Verify frame 0 arrived clean before the forward on every single step.
            for p in 0..plane {
                for c in 0..z {
                    assert_eq!(v_tok[p * z + c], first_frame[c * plane + p]);
                }
            }
            // Return large velocity on frame 0 to prove post-step hold pins it back.
            Ok((vec![99.0; v_tok.len()], vec![2.0; a_lat.len()]))
        },
    )?;
    assert_eq!(seen_times_i2v.len(), 16);
    for step_t in &seen_times_i2v {
        assert!(step_t[..plane].iter().all(|&x| x == 0.0));
        assert!(step_t[plane..positions].iter().all(|&x| x > 0.0));
    }
    for c in 0..z {
        assert_eq!(
            &v_i2v[c * positions..c * positions + plane],
            &first_frame[c * plane..(c + 1) * plane]
        );
        for p in plane..positions {
            let expected = video_init[c * positions + p] - 99.0;
            assert!((v_i2v[c * positions + p] - expected).abs() < 1e-3);
        }
    }
    assert_eq!(a_i2v, a_t2v);
    // Discriminating control: T2V did not pin frame 0 to first_frame.
    assert_ne!(v_t2v[..plane], first_frame[..plane]);
    Ok(())
}
