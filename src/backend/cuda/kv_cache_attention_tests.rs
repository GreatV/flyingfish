#[test]
#[ignore = "GPU window required; head-major KV ring staging"]
fn ring_copy_geometry_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let source_capacity = 513;
    let target_capacity = 1025;
    let rows = 511;
    let sentinel = bf16::from_bits(0x7fc1);
    for (heads, head_dim) in [(4, 128), (1, 256), (2, 256), (8, 256), (1, 512), (8, 512)] {
        let host: Vec<_> = (0..heads * source_capacity * head_dim)
            .map(|i| bf16::from_f32(((i * 37 + 11) % 1009) as f32 / 256.0 - 2.0))
            .collect();
        let source = s.clone_htod(&host)?;
        let empty = vec![sentinel; heads * target_capacity * head_dim + 32];
        for (source_start, target_start, wrap_source, wrap_target) in [
            (2, 17, false, false),
            (503, 0, true, false),
            (2, 1019, false, true),
            (503, 1019, true, true),
        ] {
            let mut expected = empty.clone();
            for head in 0..heads {
                for row in 0..rows {
                    let src = (head * source_capacity + (source_start + row) % source_capacity)
                        * head_dim;
                    let dst = (head * target_capacity + (target_start + row) % target_capacity)
                        * head_dim;
                    expected[dst..dst + head_dim].copy_from_slice(&host[src..src + head_dim]);
                }
            }
            for graph in [false, true] {
                let mut target = s.clone_htod(&empty)?;
                if graph {
                    let (src, dst) = {
                        let (src, _src) = source.device_ptr(s);
                        let (dst, _dst) = target.device_ptr(s);
                        (src, dst)
                    };
                    s.synchronize()?;
                    s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                    let result = super::copy::RingCopy {
                        stream: s,
                        source: &source,
                        target: &mut target,
                        source_capacity,
                        target_capacity,
                        heads,
                        head_dim,
                    }
                    .run_raw(super::copy::RingCopyCall {
                        src,
                        dst,
                        source_start,
                        target_start,
                        rows,
                        wrap_source,
                        wrap_target,
                    });
                    let captured = s.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
                    result?;
                    let captured = captured?.context("ring staging graph is empty")?;
                    captured.launch()?;
                    captured.launch()?;
                } else {
                    super::copy::RingCopy {
                        stream: s,
                        source: &source,
                        target: &mut target,
                        source_capacity,
                        target_capacity,
                        heads,
                        head_dim,
                    }
                    .run(
                        source_start,
                        target_start,
                        rows,
                        wrap_source,
                        wrap_target,
                    )?;
                }
                let actual = s.clone_dtoh(&target)?;
                ensure!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "ring staging differs heads={heads} dim={head_dim} source_start={source_start} target_start={target_start} graph={graph}"
                );
            }
        }
        let mut wrong = s.clone_htod(&empty)?;
        super::copy::RingCopy {
            stream: s,
            source: &source,
            target: &mut wrong,
            source_capacity,
            target_capacity,
            heads,
            head_dim,
        }
        .run(504, 0, rows, true, false)?;
        let wrong = s.clone_dtoh(&wrong)?;
        ensure!(
            wrong[..head_dim]
                .iter()
                .zip(&host[503 * head_dim..504 * head_dim])
                .any(|(a, b)| a.to_bits() != b.to_bits()),
            "shifted ring source control did not discriminate"
        );
        eprintln!(
            "PASS ring_copy_geometry heads={heads} dim={head_dim} rows={rows} source_capacity={source_capacity} target_capacity={target_capacity} graph_eager_exact=true shifted_source_rejected=true"
        );
    }
    Ok(())
}

#[test]
#[ignore = "GPU window required; D128 bidirectional and prefix-LM masks"]
fn prefill_sequence_masks_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let same_bits = |a: &[bf16], b: &[bf16]| {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    };
    for (hq, hkv, rows, prefix) in [(16, 8, 2048, None), (12, 12, 130, Some(65))] {
        let width = hq * 128;
        let pitch = width + 512;
        let capacity = rows + 64;
        let mut host_q = vec![bf16::NAN; rows * pitch];
        for row in 0..rows {
            for col in 0..width {
                host_q[row * pitch + col] =
                    bf16::from_f32(((row * 37 + col * 53 + 11) % 1009) as f32 / 512.0 - 1.0);
            }
        }
        let mut host_k = vec![bf16::NAN; hkv * capacity * 128];
        let mut host_v = host_k.clone();
        for head in 0..hkv {
            for row in 0..rows {
                for col in 0..128 {
                    let i = (head * capacity + row) * 128 + col;
                    host_k[i] = bf16::from_f32(((i * 17 + 23) % 1013) as f32 / 512.0 - 1.0);
                    host_v[i] = bf16::from_f32(((i * 29 + 7) % 1009) as f32 / 512.0 - 1.0);
                }
            }
        }
        let q = s.clone_htod(&host_q)?;
        let k = s.clone_htod(&host_k)?;
        let mut v = s.clone_htod(&host_v)?;
        let mut output = s.alloc_zeros::<bf16>(rows * width)?;
        let mut flash = Flash::new(s.clone(), rows, hq, hkv, 128)?;
        let shape = Shape {
            rows,
            start: 0,
            q_heads: hq,
            kv_heads: hkv,
            capacity,
            head_dim: 128,
            causal: false,
            window_left: None,
        };
        let mut execute = |values: &CudaSlice<bf16>, causal: bool| -> Result<Vec<bf16>> {
            flash.run_masked(super::flash::Query {
                q: &q,
                q_row_stride: pitch,
                k: &k,
                v: values,
                out: &mut output,
                shape: Shape { causal, ..shape },
                keys: rows,
                prefix: if causal { None } else { prefix },
                image_blocks: None,
            })?;
            let values = s.clone_dtoh(&output)?;
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "nonfinite masked prefill"
            );
            Ok(values)
        };
        let baseline = execute(&v, false)?;
        let causal_baseline = execute(&v, true)?;
        let last = prefix.unwrap_or(rows) - 1;
        let mut changed = host_v.clone();
        for head in 0..hkv {
            changed[(head * capacity + last) * 128..(head * capacity + last + 1) * 128]
                .fill(bf16::from_f32(64.0));
        }
        s.memcpy_htod(&changed, &mut v)?;
        let legal = execute(&v, false)?;
        let causal_control = execute(&v, true)?;
        ensure!(
            !same_bits(&legal[..width], &baseline[..width]),
            "legal future prefix key omitted"
        );
        ensure!(
            same_bits(&causal_control[..width], &causal_baseline[..width]),
            "causal control read future key"
        );
        if let Some(p) = prefix {
            let mut changed = host_v.clone();
            for head in 0..hkv {
                changed[(head * capacity + p + 1) * 128..(head * capacity + p + 2) * 128]
                    .fill(bf16::from_f32(64.0));
            }
            s.memcpy_htod(&changed, &mut v)?;
            let future = execute(&v, false)?;
            ensure!(
                same_bits(&future[..(p + 1) * width], &baseline[..(p + 1) * width]),
                "prefix/causal suffix read future key"
            );
            ensure!(
                !same_bits(
                    &future[(p + 1) * width..(p + 2) * width],
                    &baseline[(p + 1) * width..(p + 2) * width]
                ),
                "suffix omitted current key"
            );
        }
        let copied_q = s.clone_dtoh(&q)?;
        ensure!(
            copied_q
                .iter()
                .zip(&host_q)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "pitched query or padding modified"
        );
        eprintln!(
            "PASS prefill_sequence_masks hq={hq} hkv={hkv} rows={rows} prefix={prefix:?} causal_control_rejected=true"
        );
    }
    Ok(())
}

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
    let config = crate::config::Config {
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
    attention.run_with(
        s,
        GqaDecodeInput {
            q: &q_dev,
            q_offset: 0,
            k: &full_k_dev,
            v: &full_v_dev,
            output: &mut normal,
            output_offset: 0,
            length: &length,
            sinks: None,
            window: None,
        },
    )?;
    attention.run_with(
        s,
        GqaDecodeInput {
            q: &q_dev,
            q_offset: 0,
            k: &full_k_dev,
            v: &full_v_dev,
            output: &mut negligible_output,
            output_offset: 0,
            length: &length,
            sinks: Some(&negligible_dev),
            window: None,
        },
    )?;
    attention.run_with(
        s,
        GqaDecodeInput {
            q: &q_dev,
            q_offset: 0,
            k: &full_k_dev,
            v: &full_v_dev,
            output: &mut sink_output,
            output_offset: 0,
            length: &length,
            sinks: Some(&sinks_dev),
            window: None,
        },
    )?;
    attention.run_with(
        s,
        GqaDecodeInput {
            q: &q_dev,
            q_offset: 0,
            k: &window_k_dev,
            v: &window_v_dev,
            output: &mut window_output,
            output_offset: 0,
            length: &window_length,
            sinks: Some(&sinks_dev),
            window: Some(SlidingWindow {
                position: &window_position,
                head_stride: (ring * 128) as i32,
            }),
        },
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
    let bound = super::bf16_chain_bound(3, &[dim, ring + 1]);
    for (name, actual, expected) in [
        ("full", &sink, &full_expected),
        ("window", &window, &window_expected),
    ] {
        let (max, _) = crate::verify::max_abs_rmse(name, actual, expected)?;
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
    r5_attention.run_with(
        s,
        GqaDecodeInput {
            q: &q_dev,
            q_offset: 0,
            k: &full_k_dev,
            v: &full_v_dev,
            output: &mut sink_output,
            output_offset: 0,
            length: &length,
            sinks: Some(&sinks_dev),
            window: None,
        },
    )?;
    r5_attention.run_with(
        s,
        GqaDecodeInput {
            q: &q_dev,
            q_offset: 0,
            k: &window_k_dev,
            v: &window_v_dev,
            output: &mut window_output,
            output_offset: 0,
            length: &window_length,
            sinks: Some(&sinks_dev),
            window: Some(SlidingWindow {
                position: &window_position,
                head_stride: (ring * 128) as i32,
            }),
        },
    )?;
    s.synchronize()?;
    let r5_full = s.clone_dtoh(&sink_output)?;
    let r5_window = s.clone_dtoh(&window_output)?;
    let mut graph_length = s.clone_htod(&[capacity as i32])?;
    s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
    r5_attention.set_length(s, capacity as i32, &mut graph_length)?;
    r5_attention.run_with(
        s,
        GqaDecodeInput {
            q: &q_dev,
            q_offset: 0,
            k: &full_k_dev,
            v: &full_v_dev,
            output: &mut sink_output,
            output_offset: 0,
            length: &graph_length,
            sinks: Some(&sinks_dev),
            window: None,
        },
    )?;
    r5_attention.set_length(s, ring as i32, &mut graph_length)?;
    r5_attention.run_with(
        s,
        GqaDecodeInput {
            q: &q_dev,
            q_offset: 0,
            k: &window_k_dev,
            v: &window_v_dev,
            output: &mut window_output,
            output_offset: 0,
            length: &graph_length,
            sinks: Some(&sinks_dev),
            window: Some(SlidingWindow {
                position: &window_position,
                head_stride: (ring * 128) as i32,
            }),
        },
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
    for position in [0usize, 1, 511, 512, 513, 1024, 1025, 262_143] {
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

#[test]
#[ignore = "GPU window required; Flint native learned-sink gate"]
fn native_gqa32_learned_sink_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let (rows, start, hq, hkv, dim, capacity) =
        (128usize, 64usize, 32usize, 4usize, 128usize, 256usize);
    let slide_rows = 2048usize;
    let q: Vec<_> = (0..rows * hq * dim)
        .map(|i| bf16::from_f32((((i * 83 + 17) % 503) as f32) / 64.0 - 4.0))
        .collect();
    let k: Vec<_> = (0..hkv * capacity * dim)
        .map(|i| bf16::from_f32((((i * 61 + 29) % 503) as f32) / 64.0 - 4.0))
        .collect();
    let v: Vec<_> = (0..hkv * capacity * dim)
        .map(|i| bf16::from_f32((((i * 47 + 41) % 503) as f32) / 64.0 - 4.0))
        .collect();
    let sinks: Vec<_> = (0..hq)
        .map(|h| bf16::from_f32((((h * 41 + 7) % 64) as f32) / 8.0 - 4.0))
        .collect();
    let negligible = vec![bf16::from_f32(-100.0); hq];
    let q_dev = s.clone_htod(&q)?;
    let k_dev = s.clone_htod(&k)?;
    let v_dev = s.clone_htod(&v)?;
    let sinks_dev = s.clone_htod(&sinks)?;
    let negligible_dev = s.clone_htod(&negligible)?;
    let mut ordinary = s.alloc_zeros::<bf16>(rows * hq * dim)?;
    let mut sink_output = s.alloc_zeros::<bf16>(rows * hq * dim)?;
    let mut negligible_output = s.alloc_zeros::<bf16>(rows * hq * dim)?;
    let mut flash = Flash::new(s.clone(), rows.max(slide_rows), hq, hkv, dim)?;
    let shape = Shape {
        rows,
        start,
        q_heads: hq,
        kv_heads: hkv,
        capacity,
        head_dim: dim,
        causal: true,
        window_left: None,
    };
    flash.run(&q_dev, hq * dim, &k_dev, &v_dev, &mut ordinary, shape)?;
    s.memcpy_dtod(&ordinary, &mut sink_output)?;
    flash.apply_sinks(&sinks_dev, &mut sink_output, rows, hq)?;
    s.memcpy_dtod(&ordinary, &mut negligible_output)?;
    flash.apply_sinks(&negligible_dev, &mut negligible_output, rows, hq)?;
    s.synchronize()?;
    let ordinary = s.clone_dtoh(&ordinary)?;
    let negligible_output = s.clone_dtoh(&negligible_output)?;
    let sink_output = s.clone_dtoh(&sink_output)?;
    ensure!(
        ordinary
            .iter()
            .zip(&negligible_output)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "negligible native sink changed ordinary output"
    );
    ensure!(
        ordinary
            .iter()
            .zip(&sink_output)
            .any(|(a, b)| a.to_bits() != b.to_bits()),
        "meaningful native sink did not change ordinary output"
    );
    let negligible_max = ordinary
        .iter()
        .zip(&negligible_output)
        .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
        .fold(0f32, f32::max);

    let mut expected = vec![0f32; rows * hq * dim];
    for row in 0..rows {
        let keys = start + row + 1;
        for (head, sink) in sinks.iter().enumerate() {
            let kv_head = head / (hq / hkv);
            let mut scores = vec![0f32; keys];
            for (position, score) in scores.iter_mut().enumerate() {
                let q_base = (row * hq + head) * dim;
                let k_base = (kv_head * capacity + position) * dim;
                *score = (0..dim)
                    .map(|d| q[q_base + d].to_f32() * k[k_base + d].to_f32())
                    .sum::<f32>()
                    * (dim as f32).sqrt().recip();
            }
            let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = scores.iter().map(|score| (score - max_score).exp()).sum();
            let expected_lse = max_score + sum.ln();
            let denominator = 1.0 + (sink.to_f32() - expected_lse).exp();
            for d in 0..dim {
                let index = (row * hq + head) * dim + d;
                let mut numerator = 0f32;
                for (position, score) in scores.iter().enumerate() {
                    let probability = ((score - max_score).exp() / sum) as f32;
                    let v_base = (kv_head * capacity + position) * dim;
                    numerator += probability * v[v_base + d].to_f32();
                }
                expected[index] = bf16::from_f32(numerator / denominator).to_f32();
            }
        }
    }
    let metrics = attention_metrics("kv.sink", &sink_output, &expected)?;
    let bound = super::bf16_chain_bound(3, &[dim, capacity + 1]);
    let max_bound = bound as f32 * metrics.max_reference;
    ensure!(
        metrics.max_abs <= max_bound,
        "native sink max={:.9e} bound={max_bound:e}",
        metrics.max_abs
    );
    ensure!(
        metrics.p99_abs <= max_bound / 2.0,
        "native sink p99={:.9e} bound={}",
        metrics.p99_abs,
        max_bound / 2.0
    );
    ensure!(
        metrics.mean_abs <= max_bound / 4.0,
        "native sink mean={:.9e} bound={}",
        metrics.mean_abs,
        max_bound / 4.0
    );
    ensure!(
        metrics.cosine >= 1.0 - bound as f32,
        "native sink cosine={:.9e} bound={}",
        metrics.cosine,
        1.0 - bound as f32
    );
    eprintln!(
        "NATIVE_GQA32_SINK rows={rows} negligible_max={negligible_max:e} max_abs={:.9e} p99_abs={:.9e} mean_abs={:.9e} cosine={:.9e} max_reference={:.9e} relative_bound={max_bound:e} PASS",
        metrics.max_abs, metrics.p99_abs, metrics.mean_abs, metrics.cosine, metrics.max_reference
    );

    let (slide_capacity, window) = (2048usize, 512usize);
    let slide_q = vec![bf16::ZERO; slide_rows * hq * dim];
    let slide_k = vec![bf16::ZERO; hkv * slide_capacity * dim];
    let mut slide_v = vec![bf16::ZERO; hkv * slide_capacity * dim];
    let slide_pattern = [1.0f32, -1.0, 0.5, -0.5, 0.25];
    let mut slide_prefix = vec![0f32; slide_capacity + 1];
    for position in 0..slide_capacity {
        slide_prefix[position + 1] = slide_prefix[position] + slide_pattern[position % 5];
        let value = bf16::from_f32(slide_pattern[position % 5]);
        for head in 0..hkv {
            slide_v[(head * slide_capacity + position) * dim] = value;
        }
    }
    let slide_q_dev = s.clone_htod(&slide_q)?;
    let slide_k_dev = s.clone_htod(&slide_k)?;
    let slide_v_dev = s.clone_htod(&slide_v)?;
    let zero_sinks = vec![bf16::ZERO; hq];
    let zero_sinks_dev = s.clone_htod(&zero_sinks)?;
    let mut slide_ordinary = s.alloc_zeros::<bf16>(slide_rows * hq * dim)?;
    let mut slide_sink = s.alloc_zeros::<bf16>(slide_rows * hq * dim)?;
    let slide_shape = Shape {
        rows: slide_rows,
        start: 0,
        q_heads: hq,
        kv_heads: hkv,
        capacity: slide_capacity,
        head_dim: dim,
        causal: true,
        window_left: Some(window),
    };
    flash.run(
        &slide_q_dev,
        hq * dim,
        &slide_k_dev,
        &slide_v_dev,
        &mut slide_ordinary,
        slide_shape,
    )?;
    s.memcpy_dtod(&slide_ordinary, &mut slide_sink)?;
    flash.apply_sinks(&zero_sinks_dev, &mut slide_sink, slide_rows, hq)?;
    s.synchronize()?;
    let slide_ordinary = s.clone_dtoh(&slide_ordinary)?;
    let slide_sink = s.clone_dtoh(&slide_sink)?;
    ensure!(
        slide_ordinary
            .iter()
            .zip(&slide_sink)
            .any(|(ordinary, sink)| ordinary.to_bits() != sink.to_bits()),
        "zero native sink did not rescale sliding prefill"
    );
    let mut slide_expected = vec![0f32; slide_rows * hq * dim];
    for row in 0..slide_rows {
        let first = row.saturating_sub(window);
        let tokens = row - first + 1;
        let window_sum = slide_prefix[row + 1] - slide_prefix[first];
        for head in 0..hq {
            slide_expected[(row * hq + head) * dim] = window_sum / (tokens as f32 + 1.0);
        }
    }
    let slide_metrics = attention_metrics("kv.slide", &slide_sink, &slide_expected)?;
    let slide_bound = super::bf16_chain_bound(3, &[dim, window + 2]);
    let slide_max_bound = slide_bound as f32 * slide_metrics.max_reference;
    eprintln!(
        "NATIVE_SLIDING_METRICS max_abs={:.9e} p99_abs={:.9e} mean_abs={:.9e} cosine={:.9e} max_reference={:.9e}",
        slide_metrics.max_abs,
        slide_metrics.p99_abs,
        slide_metrics.mean_abs,
        slide_metrics.cosine,
        slide_metrics.max_reference
    );
    ensure!(
        slide_metrics.max_abs <= slide_max_bound,
        "sliding native max={:.9e} bound={slide_max_bound:e}",
        slide_metrics.max_abs
    );
    ensure!(
        slide_metrics.p99_abs <= slide_max_bound / 2.0,
        "sliding native p99={:.9e} bound={}",
        slide_metrics.p99_abs,
        slide_max_bound / 2.0
    );
    ensure!(
        slide_metrics.mean_abs <= slide_max_bound / 4.0,
        "sliding native mean={:.9e} bound={}",
        slide_metrics.mean_abs,
        slide_max_bound / 4.0
    );
    ensure!(
        slide_metrics.cosine >= 1.0 - slide_bound as f32,
        "sliding native cosine={:.9e} bound={}",
        slide_metrics.cosine,
        1.0 - slide_bound as f32
    );

    let one_capacity = 1025usize;
    let one_start = 1024usize;
    let one_q = vec![bf16::ZERO; hq * dim];
    let one_k = vec![bf16::ZERO; hkv * one_capacity * dim];
    let mut one_v = vec![bf16::ZERO; hkv * one_capacity * dim];
    for head in 0..hkv {
        one_v[(head * one_capacity + one_start - window) * dim] = bf16::ONE;
        one_v[(head * one_capacity + one_start - window - 1) * dim + 1] = bf16::ONE;
        one_v[(head * one_capacity + one_start) * dim + 2] = bf16::ONE;
    }
    let one_q_dev = s.clone_htod(&one_q)?;
    let one_k_dev = s.clone_htod(&one_k)?;
    let one_v_dev = s.clone_htod(&one_v)?;
    let mut one_output = s.alloc_zeros::<bf16>(hq * dim)?;
    flash.run(
        &one_q_dev,
        hq * dim,
        &one_k_dev,
        &one_v_dev,
        &mut one_output,
        Shape {
            rows: 1,
            start: one_start,
            q_heads: hq,
            kv_heads: hkv,
            capacity: one_capacity,
            head_dim: dim,
            causal: true,
            window_left: Some(window),
        },
    )?;
    flash.apply_sinks(&sinks_dev, &mut one_output, 1, hq)?;
    s.synchronize()?;
    let one_output = s.clone_dtoh(&one_output)?;
    for head in 0..hq {
        let base = head * dim;
        ensure!(
            one_output[base + 1].to_bits() == bf16::ZERO.to_bits(),
            "sliding native included excluded key p-513"
        );
        ensure!(
            one_output[base].to_f32() > 0.0 && one_output[base + 2].to_f32() > 0.0,
            "sliding native omitted p-512 or p"
        );
    }
    eprintln!(
        "NATIVE_GQA32_SLIDING rows={slide_rows} window={window} max_abs={:.9e} p99_abs={:.9e} mean_abs={:.9e} cosine={:.9e} relative_bound={slide_max_bound:e} one_hot_boundary=PASS",
        slide_metrics.max_abs, slide_metrics.p99_abs, slide_metrics.mean_abs, slide_metrics.cosine
    );

    Ok(())
}

