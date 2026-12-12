use super::*;

#[test]
#[ignore = "GPU window required; HD128 Flint attention gate"]
fn gqa32_attention_window_sink_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let capacity = 1024;
    let ring = 513;
    let (hq, hkv, dim) = (32usize, 4usize, 128usize);
    let q: Vec<_> = (0..hq * dim)
        .map(|i| bf16::from_f32((((i * 71 + 13) % 251) as f32) / 64.0 - 2.0))
        .collect();
    let logical_k = |p: usize| -> Vec<bf16> {
        (0..hkv * dim)
            .map(|i| {
                let h = i / dim;
                let d = i % dim;
                bf16::from_f32((((p * 29 + h * 113 + d * 17) % 503) as f32) / 64.0 - 4.0)
            })
            .collect()
    };
    let logical_v = |p: usize| -> Vec<bf16> {
        (0..hkv * dim)
            .map(|i| {
                let h = i / dim;
                let d = i % dim;
                bf16::from_f32((((p * 43 + h * 89 + d * 31) % 503) as f32) / 64.0 - 4.0)
            })
            .collect()
    };
    let mut full_k = vec![bf16::ZERO; hkv * capacity * dim];
    let mut full_v = vec![bf16::ZERO; hkv * capacity * dim];
    for p in 0..capacity {
        for (src, dst) in [(&logical_k(p), &mut full_k), (&logical_v(p), &mut full_v)] {
            for h in 0..hkv {
                let src = &src[h * dim..(h + 1) * dim];
                let dst = &mut dst[(h * capacity + p) * dim..(h * capacity + p + 1) * dim];
                dst.copy_from_slice(src);
            }
        }
    }
    let first = 512;
    let mut window_k = vec![bf16::ZERO; hkv * ring * dim];
    let mut window_v = vec![bf16::ZERO; hkv * ring * dim];
    for logical in 0..ring {
        let p = 512 + logical;
        let physical = if p >= ring { p - ring } else { p };
        for (src, dst) in [
            (&logical_k(p), &mut window_k),
            (&logical_v(p), &mut window_v),
        ] {
            for h in 0..hkv {
                let src = &src[h * dim..(h + 1) * dim];
                let dst = &mut dst[(h * ring + physical) * dim..(h * ring + physical + 1) * dim];
                dst.copy_from_slice(src);
            }
        }
    }
    let expected_window_k = logical_cache(&logical_k, first, ring);
    let expected_window_v = logical_cache(&logical_v, first, ring);
    let sinks: Vec<_> = (0..hq)
        .map(|h| bf16::from_f32(((h * 37 + 5) % 64) as f32 / 8.0 - 4.0))
        .collect();
    let negligible: Vec<_> = vec![bf16::from_f32(-100.0); hq];
    let q_dev = s.clone_htod(&q)?;
    let full_k_dev = s.clone_htod(&full_k)?;
    let full_v_dev = s.clone_htod(&full_v)?;
    let window_k_dev = s.clone_htod(&window_k)?;
    let window_v_dev = s.clone_htod(&window_v)?;
    let sinks_dev = s.clone_htod(&sinks)?;
    let negligible_dev = s.clone_htod(&negligible)?;
    let length = s.clone_htod(&[capacity as i32])?;
    let window_length = s.clone_htod(&[ring as i32])?;
    let window_position = s.clone_htod(&[1024i32])?;
    device.finish_upload()?;
    let plan = AttentionPlan {
        chunk: 512,
        qpack: 4,
        threads: 256,
        merge_threads: 256,
    };
    let config = crate::model_spec::config::Config {
        model_type: "flint".into(),
        hidden_size: 2048,
        intermediate_size: 6144,
        num_hidden_layers: 1,
        num_attention_heads: hq,
        num_key_value_heads: hkv,
        head_dim: dim,
        vocab_size: 150144,
        max_position_embeddings: capacity,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        rope_scaling: None,
        hidden_act: "silu".into(),
        tie_word_embeddings: false,
        torch_dtype: "bfloat16".into(),
        eos_token_id: vec![150001],
        attention_bias: false,
        mlp_bias: false,
    };
    d128_boundary_on_device(&device, &config, plan)?;
    let mut attention = Attention::new(&device.ctx, s, &config, capacity, plan)?;

    let expected_attention = |k: &[bf16], v: &[bf16], cache_len: usize, sinks: &[bf16]| {
        (0..hq * dim)
            .map(|i| {
                let h = i / dim;
                let d = i % dim;
                let kv = h / (hq / hkv);
                let mut scores = vec![0f32; cache_len];
                for (p, score) in scores.iter_mut().enumerate() {
                    *score = (0..dim)
                        .map(|j| {
                            q[h * dim + j].to_f32() * k[(kv * cache_len + p) * dim + j].to_f32()
                        })
                        .sum::<f32>()
                        * (dim as f32).sqrt().recip();
                }
                let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let sink = sinks[h].to_f32();
                let shift = max.max(sink);
                let mut denominator = (sink - shift).exp();
                for score in &scores {
                    denominator += (score - shift).exp();
                }
                let mut numerator = 0f32;
                for p in 0..cache_len {
                    let probability = ((scores[p] - shift).exp() / denominator) as f32;
                    numerator += probability * v[(kv * cache_len + p) * dim + d].to_f32();
                }
                bf16::from_f32(numerator).to_f32()
            })
            .collect::<Vec<_>>()
    };

    let mut normal = s.alloc_zeros::<bf16>(hq * dim)?;
    let mut sink_output = s.alloc_zeros::<bf16>(hq * dim)?;
    let mut negligible_output = s.alloc_zeros::<bf16>(hq * dim)?;
    let mut window_output = s.alloc_zeros::<bf16>(hq * dim)?;
    let run_attn = |attn: &mut Attention,
                    k: &CudaSlice<bf16>,
                    v: &CudaSlice<bf16>,
                    output: &mut CudaSlice<bf16>,
                    len: &CudaSlice<i32>,
                    sinks: Option<&CudaSlice<bf16>>,
                    window: Option<SlidingWindow<'_>>|
     -> Result<()> {
        attn.run_with(
            s,
            GqaDecodeInput {
                q: &q_dev,
                q_offset: 0,
                k,
                v,
                output,
                output_offset: 0,
                length: len,
                sinks,
                window,
            },
        )
    };
    let win_cfg = || SlidingWindow {
        position: &window_position,
        head_stride: (ring * 128) as i32,
    };
    run_attn(
        &mut attention,
        &full_k_dev,
        &full_v_dev,
        &mut normal,
        &length,
        None,
        None,
    )?;
    run_attn(
        &mut attention,
        &full_k_dev,
        &full_v_dev,
        &mut negligible_output,
        &length,
        Some(&negligible_dev),
        None,
    )?;
    run_attn(
        &mut attention,
        &full_k_dev,
        &full_v_dev,
        &mut sink_output,
        &length,
        Some(&sinks_dev),
        None,
    )?;
    run_attn(
        &mut attention,
        &window_k_dev,
        &window_v_dev,
        &mut window_output,
        &window_length,
        Some(&sinks_dev),
        Some(win_cfg()),
    )?;
    s.synchronize()?;

    let normal = s.clone_dtoh(&normal)?;
    let negligible = s.clone_dtoh(&negligible_output)?;
    let sink = s.clone_dtoh(&sink_output)?;
    let window = s.clone_dtoh(&window_output)?;
    ensure!(
        normal
            .iter()
            .zip(&negligible)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "negligible sink changed ordinary attention output"
    );
    let full_expected = expected_attention(&full_k, &full_v, capacity, &sinks);
    let window_expected = expected_attention(&expected_window_k, &expected_window_v, ring, &sinks);
    let bound = crate::backend::cuda::bf16_chain_bound(3, &[dim, ring + 1]);
    for (name, actual, expected) in [
        ("full", &sink, &full_expected),
        ("window", &window, &window_expected),
    ] {
        let (max, _) = crate::numerics::verify::max_abs_rmse(name, actual, expected)?;
        let magnitude = expected
            .iter()
            .map(|value| value.abs())
            .fold(0f32, f32::max);
        if let Some((index, value, wanted)) = actual
            .iter()
            .zip(expected)
            .enumerate()
            .find(|(_, (a, b))| (a.to_f32() - *b).abs() > bound as f32 * magnitude)
            .map(|(index, (a, b))| (index, a.to_f32(), *b))
        {
            eprintln!(
                "{name} first_bad index={index} value={value:e} expected={wanted:e} ordinary={} head={} dim={}",
                normal[index].to_f32(),
                index / dim,
                index % dim
            );
        }
        let limit = bound as f32 * magnitude;
        ensure!(
            max <= f64::from(limit),
            "{name} attention max={max:e} bound={limit}",
        );
        eprintln!("GQA32_ATTENTION mode={name} max_abs={max:e} relative_bound={limit} PASS");
    }

    let mut r5_attention = Attention::new(
        &device.ctx,
        s,
        &config,
        capacity,
        AttentionPlan {
            chunk: 128,
            qpack: 2,
            threads: 256,
            merge_threads: 256,
        },
    )?;
    run_attn(
        &mut r5_attention,
        &full_k_dev,
        &full_v_dev,
        &mut sink_output,
        &length,
        Some(&sinks_dev),
        None,
    )?;
    run_attn(
        &mut r5_attention,
        &window_k_dev,
        &window_v_dev,
        &mut window_output,
        &window_length,
        Some(&sinks_dev),
        Some(win_cfg()),
    )?;
    s.synchronize()?;
    let r5_full = s.clone_dtoh(&sink_output)?;
    let r5_window = s.clone_dtoh(&window_output)?;
    let mut graph_length = s.clone_htod(&[capacity as i32])?;
    s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    r5_attention.set_length(s, capacity as i32, &mut graph_length)?;
    run_attn(
        &mut r5_attention,
        &full_k_dev,
        &full_v_dev,
        &mut sink_output,
        &graph_length,
        Some(&sinks_dev),
        None,
    )?;
    r5_attention.set_length(s, ring as i32, &mut graph_length)?;
    run_attn(
        &mut r5_attention,
        &window_k_dev,
        &window_v_dev,
        &mut window_output,
        &graph_length,
        Some(&sinks_dev),
        Some(win_cfg()),
    )?;
    let captured = s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
    let graph = captured?.context("GQA32 sink graph capture")?;
    graph.upload()?;
    graph.launch()?;
    s.synchronize()?;
    let graph_full = s.clone_dtoh(&sink_output)?;
    let graph_window = s.clone_dtoh(&window_output)?;
    ensure!(
        graph_full
            .iter()
            .zip(&r5_full)
            .all(|(actual, expected)| actual.to_bits() == expected.to_bits())
            && graph_window
                .iter()
                .zip(&r5_window)
                .all(|(actual, expected)| actual.to_bits() == expected.to_bits()),
        "GQA32 chunk-128 qpack-2 sink graph differs from eager attention"
    );
    eprintln!("GQA32_SINK_GRAPH chunk=128 qpack=2 chunks=8 bitwise=true PASS");

    let boundary_sinks = vec![bf16::ZERO; hq];
    let boundary_sinks_dev = s.clone_htod(&boundary_sinks)?;
    device.finish_upload()?;
    for position in [0usize, 511, 512, 262_143] {
        let first = position.saturating_sub(512);
        let tokens = position - first + 1;
        let q = vec![bf16::ZERO; hq * dim];
        let k = vec![bf16::ZERO; hkv * ring * dim];
        let mut v = vec![bf16::ZERO; hkv * ring * dim];
        for logical in [first.saturating_sub(1), first, position] {
            if logical < first || logical > position {
                continue;
            }
            let physical = logical % ring;
            for head in 0..hkv {
                let index = (head * ring + physical) * dim;
                if logical + 1 == first {
                    v[index + 1] = bf16::ONE;
                } else if logical == first && position >= 512 {
                    v[index] = bf16::ONE;
                } else if logical == position {
                    v[index + 2] = bf16::ONE;
                }
            }
        }
        let q_dev = s.clone_htod(&q)?;
        let k_dev = s.clone_htod(&k)?;
        let mut v_dev = s.alloc_zeros::<bf16>(hkv * ring * dim)?;
        s.memcpy_htod(&v, &mut v_dev)?;
        let length_dev = s.clone_htod(&[tokens as i32])?;
        let position_dev = s.clone_htod(&[position as i32])?;
        let mut output = s.alloc_zeros::<bf16>(hq * dim)?;
        device.finish_upload()?;
        attention.run_with(
            s,
            GqaDecodeInput {
                q: &q_dev,
                q_offset: 0,
                k: &k_dev,
                v: &v_dev,
                output: &mut output,
                output_offset: 0,
                length: &length_dev,
                sinks: Some(&boundary_sinks_dev),
                window: Some(SlidingWindow {
                    position: &position_dev,
                    head_stride: (ring * dim) as i32,
                }),
            },
        )?;
        s.synchronize()?;
        let output = s.clone_dtoh(&output)?;
        let expected = bf16::from_f32(1.0 / (tokens as f32 + 1.0)).to_f32();
        let tolerance = 4.0 * bf16::EPSILON.to_f32() * expected;
        for head in 0..hq {
            let base = head * dim;
            ensure!(
                output[base + 1].to_bits() == bf16::ZERO.to_bits(),
                "decode ring p={position} included excluded key"
            );
            for (d, wanted) in [
                (0usize, if position >= 512 { expected } else { 0.0 }),
                (2, expected),
            ] {
                let error = (output[base + d].to_f32() - wanted).abs();
                ensure!(
                    error <= tolerance,
                    "decode ring p={position} d={d} output={:.9e} expected={wanted:e}",
                    output[base + d].to_f32(),
                );
            }
        }
        eprintln!(
            "GQA32_RING position={position} first={first} tokens={tokens} p_minus_512=visible p_minus_513=excluded PASS"
        );
    }
    Ok(())
}
