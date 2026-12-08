#[test]
#[ignore = "GPU window required; Flint QK norm/RoPE/NoPE gate"]
fn gqa32_qknorm_rope_nope_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let (max_rows, hq, hkv, dim, capacity, start) =
        (2048usize, 32usize, 4usize, 128usize, 2055usize, 7usize);
    let heads = hq + 2 * hkv;
    let input: Vec<_> = (0..max_rows * heads * dim)
        .map(|i| bf16::from_f32((((i * 73 + 31) % 503) as f32) / 64.0 - 4.0))
        .collect();
    let q_norm: Vec<_> = (0..dim)
        .map(|i| bf16::from_f32((((i * 37 + 3) % 127) as f32) / 64.0 - 1.0))
        .collect();
    let k_norm: Vec<_> = (0..dim)
        .map(|i| bf16::from_f32((((i * 53 + 11) % 127) as f32) / 64.0 - 1.0))
        .collect();
    let expected = |rows: usize, rope: bool| -> Vec<Vec<bf16>> {
        let mut output = input.clone();
        let mut k = vec![bf16::ZERO; hkv * capacity * dim];
        let mut v = vec![bf16::ZERO; hkv * capacity * dim];
        for row in 0..rows {
            let position = start + row;
            for head in 0..heads {
                let base = (row * heads + head) * dim;
                let weight = if head < hq { &q_norm } else { &k_norm };
                if head < hq + hkv {
                    let mut values = [0f32; 128];
                    for d in 0..dim {
                        values[d] = input[base + d].to_f32();
                    }
                    let mean = values.iter().map(|value| value * value).sum::<f32>() / dim as f32;
                    let rstd = (mean + 1e-6).sqrt().recip();
                    for d in 0..dim {
                        output[base + d] = bf16::from_f32(values[d] * rstd * weight[d].to_f32());
                    }
                    if rope {
                        for pair in 0..dim / 2 {
                            let frequency = pair as f32 * 2.0 / dim as f32;
                            let angle = position as f32 * 10_000f32.powf(-frequency);
                            let cos = bf16::from_f32(angle.cos()).to_f32();
                            let sin = bf16::from_f32(angle.sin()).to_f32();
                            let a = output[base + pair].to_f32();
                            let b = output[base + pair + dim / 2].to_f32();
                            output[base + pair] = bf16::from_f32(a * cos - b * sin);
                            output[base + pair + dim / 2] = bf16::from_f32(b * cos + a * sin);
                        }
                    }
                    if head >= hq {
                        let kv_head = head - hq;
                        let dst = (kv_head * capacity + position) * dim;
                        k[dst..dst + dim].copy_from_slice(&output[base..base + dim]);
                    }
                } else {
                    let kv_head = head - hq - hkv;
                    let dst = (kv_head * capacity + position) * dim;
                    v[dst..dst + dim].copy_from_slice(&input[base..base + dim]);
                }
            }
        }
        vec![output, k, v]
    };

    let start_dev = s.clone_htod(&[start as i32])?;
    let q_norm_dev = s.clone_htod(&q_norm)?;
    let k_norm_dev = s.clone_htod(&k_norm)?;
    let module = cubin::module(&device.ctx, "rope")?;
    let rope = module.load_function("draft_qknorm_rope_kv")?;
    let nope = module.load_function("qknorm_kv_nope")?;
    let flint_rope = module.load_function("flint_qknorm_rope_kv")?;
    let flint_nope = module.load_function("flint_qknorm_kv_nope")?;
    for (function, use_rope, name) in [(&rope, true, "rope"), (&nope, false, "nope")] {
        let reference = expected(max_rows, use_rope);
        for rows in [1usize, 2, 3, 64, 512, 513, 1024, 2048] {
            let input_dev = s.clone_htod(&input[..rows * heads * dim])?;
            let k_dev = s.alloc_zeros::<bf16>(hkv * capacity * dim)?;
            let v_dev = s.alloc_zeros::<bf16>(hkv * capacity * dim)?;
            unsafe {
                s.launch_builder(function)
                    .arg(&input_dev)
                    .arg(&k_dev)
                    .arg(&v_dev)
                    .arg(&q_norm_dev)
                    .arg(&k_norm_dev)
                    .arg(&start_dev)
                    .arg(&(rows as i32))
                    .arg(&(hq as i32))
                    .arg(&(hkv as i32))
                    .arg(&(dim as i32))
                    .arg(&(capacity as i32))
                    .arg(&0i32)
                    .arg(&10_000.0f32)
                    .arg(&1e-6f32)
                    .launch(LaunchConfig {
                        grid_dim: ((rows * heads) as u32, 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            s.synchronize()?;
            let actual_output = s.clone_dtoh(&input_dev)?;
            let actual_k = s.clone_dtoh(&k_dev)?;
            let actual_v = s.clone_dtoh(&v_dev)?;
            let expected_output = &reference[0][..rows * heads * dim];
            let mut live_k = Vec::with_capacity(hkv * rows * dim);
            let mut live_v = Vec::with_capacity(hkv * rows * dim);
            let mut expected_k = Vec::with_capacity(hkv * rows * dim);
            let mut expected_v = Vec::with_capacity(hkv * rows * dim);
            for head in 0..hkv {
                for position in start..start + rows {
                    let range =
                        (head * capacity + position) * dim..(head * capacity + position + 1) * dim;
                    live_k.extend_from_slice(&actual_k[range.clone()]);
                    live_v.extend_from_slice(&actual_v[range.clone()]);
                    expected_k.extend_from_slice(&reference[1][range.clone()]);
                    expected_v.extend_from_slice(&reference[2][range.clone()]);
                }
            }
            ensure!(
                live_v
                    .iter()
                    .zip(&expected_v)
                    .all(|(actual, expected)| actual.to_bits() == expected.to_bits()),
                "{name} rows={rows} V writes are not bitwise"
            );
            let output_metrics = attention_metrics(
                &format!("{name}.output"),
                &actual_output,
                &expected_output
                    .iter()
                    .map(|value| value.to_f32())
                    .collect::<Vec<_>>(),
            )?;
            let k_metrics = attention_metrics(
                &format!("{name}.k"),
                &live_k,
                &expected_k
                    .iter()
                    .map(|value| value.to_f32())
                    .collect::<Vec<_>>(),
            )?;
            let bound = super::bf16_chain_bound(3, &[dim]);
            let output_bound = bound as f32 * output_metrics.max_reference;
            let k_bound = bound as f32 * k_metrics.max_reference;
            for (label, metrics, max_bound) in [
                ("output", output_metrics, output_bound),
                ("k", k_metrics, k_bound),
            ] {
                ensure!(
                    metrics.max_abs <= max_bound,
                    "{name} rows={rows} {label} max={:.9e} bound={max_bound:e}",
                    metrics.max_abs
                );
                ensure!(
                    metrics.p99_abs <= max_bound / 2.0,
                    "{name} rows={rows} {label} p99={:.9e} bound={}",
                    metrics.p99_abs,
                    max_bound / 2.0
                );
                ensure!(
                    metrics.mean_abs <= max_bound / 4.0,
                    "{name} rows={rows} {label} mean={:.9e} bound={}",
                    metrics.mean_abs,
                    max_bound / 4.0
                );
                ensure!(
                    metrics.cosine >= 1.0 - bound as f32,
                    "{name} rows={rows} {label} cosine={:.9e} bound={}",
                    metrics.cosine,
                    1.0 - bound as f32
                );
            }
            eprintln!(
                "GQA32_QKNORM mode={name} rows={rows} output_max={:.9e} output_p99={:.9e} output_mean={:.9e} output_cosine={:.9e} k_max={:.9e} PASS",
                output_metrics.max_abs,
                output_metrics.p99_abs,
                output_metrics.mean_abs,
                output_metrics.cosine,
                k_metrics.max_abs
            );
        }
    }
    for (function, use_rope, name) in [
        (&flint_rope, true, "planar-rope"),
        (&flint_nope, false, "planar-nope"),
    ] {
        let rows = 3usize;
        let q_width = hq * dim;
        let kv_width = hkv * dim;
        let mut planar = Vec::with_capacity(rows * (q_width + 2 * kv_width));
        for row in 0..rows {
            let base = row * heads * dim;
            planar.extend_from_slice(&input[base..base + q_width]);
        }
        for row in 0..rows {
            let base = row * heads * dim + q_width;
            planar.extend_from_slice(&input[base..base + kv_width]);
        }
        for row in 0..rows {
            let base = row * heads * dim + q_width + kv_width;
            planar.extend_from_slice(&input[base..base + kv_width]);
        }
        let planar_dev = s.clone_htod(&planar)?;
        let k_dev = s.alloc_zeros::<bf16>(hkv * capacity * dim)?;
        let v_dev = s.alloc_zeros::<bf16>(hkv * capacity * dim)?;
        let q_stride = q_width as u64;
        let kv_stride = kv_width as u64;
        let k_offset = (rows * q_width) as u64;
        let v_offset = (rows * (q_width + kv_width)) as u64;
        unsafe {
            s.launch_builder(function)
                .arg(&planar_dev)
                .arg(&k_dev)
                .arg(&v_dev)
                .arg(&q_norm_dev)
                .arg(&k_norm_dev)
                .arg(&start_dev)
                .arg(&-1i32)
                .arg(&(rows as i32))
                .arg(&(hq as i32))
                .arg(&(hkv as i32))
                .arg(&(dim as i32))
                .arg(&(capacity as i32))
                .arg(&0i32)
                .arg(&10_000.0f32)
                .arg(&1e-6f32)
                .arg(&q_stride)
                .arg(&k_offset)
                .arg(&kv_stride)
                .arg(&v_offset)
                .arg(&kv_stride)
                .launch(LaunchConfig {
                    grid_dim: ((rows * heads) as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        s.synchronize()?;
        let actual = s.clone_dtoh(&planar_dev)?;
        let reference = expected(rows, use_rope);
        let mut expected_q = Vec::with_capacity(rows * q_width);
        let mut expected_k = Vec::with_capacity(rows * kv_width);
        for row in 0..rows {
            let base = row * heads * dim;
            expected_q.extend_from_slice(&reference[0][base..base + q_width]);
            expected_k.extend_from_slice(&reference[0][base + q_width..base + q_width + kv_width]);
        }
        let expected_v = &planar[v_offset as usize..];
        let q_metrics = attention_metrics(
            &format!("{name}.q"),
            &actual[..rows * q_width],
            &expected_q
                .iter()
                .map(|value| value.to_f32())
                .collect::<Vec<_>>(),
        )?;
        let k_metrics = attention_metrics(
            &format!("{name}.k"),
            &actual[k_offset as usize..k_offset as usize + rows * kv_width],
            &expected_k
                .iter()
                .map(|value| value.to_f32())
                .collect::<Vec<_>>(),
        )?;
        let mismatch = actual[v_offset as usize..]
            .iter()
            .zip(expected_v)
            .enumerate()
            .find(|(_, (actual, expected))| actual.to_bits() != expected.to_bits());
        if let Some((index, (actual, expected))) = mismatch {
            ensure!(
                false,
                "{name} V planar writes are not bitwise at index {index}: actual={actual:?} expected={expected:?}"
            );
        }
        let bound = super::bf16_chain_bound(3, &[dim]) as f32;
        for (label, metrics) in [("q", q_metrics), ("k", k_metrics)] {
            let max_bound = bound * metrics.max_reference;
            ensure!(
                metrics.max_abs <= max_bound
                    && metrics.p99_abs <= max_bound / 2.0
                    && metrics.mean_abs <= max_bound / 4.0
                    && metrics.cosine >= 1.0 - bound,
                "{name} {label} max={:.9e} p99={:.9e} mean={:.9e} cosine={:.9e} bound={max_bound:e}",
                metrics.max_abs,
                metrics.p99_abs,
                metrics.mean_abs,
                metrics.cosine
            );
        }
        eprintln!(
            "GQA32_QKNORM mode={name} rows={rows} q_max={:.9e} k_max={:.9e} v_bitwise=true PASS",
            q_metrics.max_abs, k_metrics.max_abs
        );
    }
    Ok(())
}

#[test]
#[ignore = "GPU window required; Flint sliding prefill ring-overwrite gate"]
fn flint_sliding_ring_prefill_interleaved_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let (rows, ring, hq, hkv, dim) = (520usize, 513usize, 32usize, 4usize, 128usize);
    let heads = hq + 2 * hkv;
    let q_width = hq * dim;
    let kv_width = hkv * dim;
    let mut q_source = Vec::with_capacity(rows * q_width);
    let mut k_source = Vec::with_capacity(rows * kv_width);
    let mut v_source = Vec::with_capacity(rows * kv_width);
    for _ in 0..rows {
        let row = q_source.len() / q_width;
        q_source.extend(
            (0..q_width)
                .map(|i| bf16::from_f32((((i * 83 + 17 + row * 29) % 503) as f32) / 64.0 - 4.0)),
        );
        k_source.extend(
            (0..kv_width)
                .map(|i| bf16::from_f32((((i * 61 + 29 + row * 37) % 503) as f32) / 64.0 - 4.0)),
        );
        v_source.extend(
            (0..kv_width)
                .map(|i| bf16::from_f32((((i * 47 + 41 + row * 43) % 503) as f32) / 64.0 - 4.0)),
        );
    }
    let mut planar = q_source;
    planar.extend(k_source);
    planar.extend(v_source);
    let q_norm: Vec<_> = (0..dim)
        .map(|i| bf16::from_f32(((i * 37 + 3) % 127) as f32 / 64.0 - 1.0))
        .collect();
    let k_norm: Vec<_> = (0..dim)
        .map(|i| bf16::from_f32(((i * 53 + 11) % 127) as f32 / 64.0 - 1.0))
        .collect();
    let source = planar.clone();
    let norm_rope = |row: usize, is_q: bool| -> Vec<bf16> {
        let width = if is_q { q_width } else { kv_width };
        let offset = if is_q {
            row * q_width
        } else {
            rows * q_width + row * kv_width
        };
        let head_count = if is_q { hq } else { hkv };
        let weight = if is_q { &q_norm } else { &k_norm };
        let mut values = source[offset..offset + width].to_vec();
        for head in 0..head_count {
            let base = head * dim;
            let squared: f32 = (0..dim).map(|d| values[base + d].to_f32().powi(2)).sum();
            let rstd = (squared / dim as f32 + 1e-6).sqrt().recip();
            for d in 0..dim {
                values[base + d] =
                    bf16::from_f32(values[base + d].to_f32() * rstd * weight[d].to_f32());
            }
            for pair in 0..dim / 2 {
                let angle = row as f32 * 10_000f32.powf(-(pair as f32 * 2.0 / dim as f32));
                let cos = bf16::from_f32(angle.cos()).to_f32();
                let sin = bf16::from_f32(angle.sin()).to_f32();
                let a = values[base + pair].to_f32();
                let b = values[base + pair + dim / 2].to_f32();
                values[base + pair] = bf16::from_f32(a * cos - b * sin);
                values[base + pair + dim / 2] = bf16::from_f32(b * cos + a * sin);
            }
        }
        values
    };
    let normed_q: Vec<_> = (0..rows).map(|row| norm_rope(row, true)).collect();
    let normed_k: Vec<_> = (0..rows).map(|row| norm_rope(row, false)).collect();
    let mut expected = vec![bf16::ZERO; rows * q_width];
    for row in 0..rows {
        let first = row.saturating_sub(ring - 1);
        let q = &normed_q[row];
        for head in 0..hq {
            let kv_head = head / (hq / hkv);
            let mut scores = Vec::with_capacity(row - first + 1);
            for k in &normed_k[first..=row] {
                let score: f32 = (0..dim)
                    .map(|d| q[head * dim + d].to_f32() * k[kv_head * dim + d].to_f32())
                    .sum::<f32>()
                    / (dim as f32).sqrt();
                scores.push(score);
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = scores.iter().map(|score| (score - max).exp()).sum();
            for d in 0..dim {
                let value_offset = rows * (q_width + kv_width) + kv_head * dim;
                let numerator: f32 = scores
                    .iter()
                    .enumerate()
                    .map(|(index, score)| {
                        let position = first + index;
                        let value = source[value_offset + position * kv_width + d].to_f32();
                        (score - max).exp() * value
                    })
                    .sum();
                expected[row * q_width + head * dim + d] = bf16::from_f32(numerator / sum);
            }
        }
    }

    let config = crate::config::Config {
        model_type: "flint".into(),
        hidden_size: 2048,
        intermediate_size: 6144,
        num_hidden_layers: 1,
        num_attention_heads: hq,
        num_key_value_heads: hkv,
        head_dim: dim,
        vocab_size: 150144,
        max_position_embeddings: ring,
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
    let module = cubin::module(&device.ctx, "rope")?;
    let rope = module.load_function("flint_qknorm_rope_kv")?;
    let q_norm_dev = s.clone_htod(&q_norm)?;
    let k_norm_dev = s.clone_htod(&k_norm)?;
    let mut attention = Attention::new(
        &device.ctx,
        s,
        &config,
        ring,
        AttentionPlan {
            chunk: 128,
            qpack: 2,
            threads: 256,
            merge_threads: 256,
        },
    )?;
    let mut position = s.clone_htod(&[0i32])?;
    let mut length = s.clone_htod(&[1i32])?;
    let mut run_case = |interleaved: bool| -> Result<Vec<bf16>> {
        let mut source_dev = s.clone_htod(&source)?;
        let k = s.alloc_zeros::<bf16>(hkv * ring * dim)?;
        let v = s.alloc_zeros::<bf16>(hkv * ring * dim)?;
        let mut output = s.alloc_zeros::<bf16>(rows * q_width)?;
        let k_offset = rows * q_width;
        let v_offset = rows * (q_width + kv_width);
        if !interleaved {
            unsafe {
                s.launch_builder(&rope)
                    .arg(&mut source_dev)
                    .arg(&k)
                    .arg(&v)
                    .arg(&q_norm_dev)
                    .arg(&k_norm_dev)
                    .arg(&position)
                    .arg(&-1i32)
                    .arg(&(rows as i32))
                    .arg(&(hq as i32))
                    .arg(&(hkv as i32))
                    .arg(&(dim as i32))
                    .arg(&(ring as i32))
                    .arg(&(ring as i32))
                    .arg(&10_000.0f32)
                    .arg(&1e-6f32)
                    .arg(&(q_width as u64))
                    .arg(&(k_offset as u64))
                    .arg(&(kv_width as u64))
                    .arg(&(v_offset as u64))
                    .arg(&(kv_width as u64))
                    .launch(LaunchConfig {
                        grid_dim: ((rows * heads) as u32, 1, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        for row in 0..rows {
            let tokens = (row + 1).min(ring);
            s.memcpy_htod(&[row as i32], &mut position)?;
            s.memcpy_htod(&[tokens as i32], &mut length)?;
            if interleaved {
                let q_base = row * q_width;
                let row_k = k_offset + row * kv_width;
                let row_v = v_offset + row * kv_width;
                unsafe {
                    s.launch_builder(&rope)
                        .arg(&mut source_dev.slice_mut(q_base..source_dev.len()))
                        .arg(&k)
                        .arg(&v)
                        .arg(&q_norm_dev)
                        .arg(&k_norm_dev)
                        .arg(&position)
                        .arg(&-1i32)
                        .arg(&1i32)
                        .arg(&(hq as i32))
                        .arg(&(hkv as i32))
                        .arg(&(dim as i32))
                        .arg(&(ring as i32))
                        .arg(&(ring as i32))
                        .arg(&10_000.0f32)
                        .arg(&1e-6f32)
                        .arg(&(q_width as u64))
                        .arg(&((row_k - q_base) as u64))
                        .arg(&(kv_width as u64))
                        .arg(&((row_v - q_base) as u64))
                        .arg(&(kv_width as u64))
                        .launch(LaunchConfig {
                            grid_dim: (heads as u32, 1, 1),
                            block_dim: (128, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
            }
            attention.run_with(
                s,
                GqaDecodeInput {
                    q: &source_dev,
                    q_offset: row * q_width,
                    k: &k,
                    v: &v,
                    output: &mut output,
                    output_offset: row * q_width,
                    length: &length,
                    sinks: None,
                    window: Some(SlidingWindow {
                        position: &position,
                        head_stride: (ring * dim) as i32,
                    }),
                },
            )?;
        }
        s.synchronize()?;
        Ok(s.clone_dtoh(&output)?)
    };
    let interleaved = run_case(true)?;
    let metrics = attention_metrics(
        "kv.interleaved",
        &interleaved,
        &expected
            .iter()
            .map(|value| value.to_f32())
            .collect::<Vec<_>>(),
    )?;
    let bound = super::bf16_chain_bound(3, &[dim, ring + 1]) as f32;
    let max_bound = bound * metrics.max_reference;
    ensure!(
        metrics.max_abs <= max_bound
            && metrics.p99_abs <= max_bound / 2.0
            && metrics.mean_abs <= max_bound / 4.0
            && metrics.cosine >= 1.0 - bound,
        "interleaved ring prefill max={:.9e} p99={:.9e} mean={:.9e} cosine={:.9e} bound={max_bound:e}",
        metrics.max_abs,
        metrics.p99_abs,
        metrics.mean_abs,
        metrics.cosine
    );
    let legacy = run_case(false)?;
    let legacy_metrics = attention_metrics(
        "kv.legacy",
        &legacy,
        &expected
            .iter()
            .map(|value| value.to_f32())
            .collect::<Vec<_>>(),
    )?;
    let legacy_bound = bound * legacy_metrics.max_reference;
    ensure!(
        legacy_metrics.max_abs > legacy_bound || legacy_metrics.cosine < 1.0 - bound,
        "full-write negative control passed the interleaved bound: max={:.9e} cosine={:.9e} bound={legacy_bound:e}",
        legacy_metrics.max_abs,
        legacy_metrics.cosine
    );
    let chunk = 520usize;
    let logical_k: &dyn Fn(usize) -> Vec<bf16> = &|p: usize| -> Vec<bf16> {
        (0..kv_width)
            .map(|i| bf16::from_f32((((i * 61 + 29 + p * 37) % 503) as f32) / 64.0 - 4.0))
            .collect()
    };
    let logical_v: &dyn Fn(usize) -> Vec<bf16> = &|p: usize| -> Vec<bf16> {
        (0..kv_width)
            .map(|i| bf16::from_f32((((i * 47 + 41 + p * 43) % 503) as f32) / 64.0 - 4.0))
            .collect()
    };
    let staged_capacity = 512 + chunk;
    let window = ring - 1;
    let mut flash = Flash::new(s.clone(), chunk, hq, hkv, dim)?;
    let mut initial_k = vec![bf16::ZERO; hkv * ring * dim];
    let mut initial_v = vec![bf16::ZERO; hkv * ring * dim];
    for absolute in 0..=512 {
        let source_k = logical_k(absolute);
        let source_v = logical_v(absolute);
        for head in 0..hkv {
            initial_k
                [(head * ring + absolute % ring) * dim..(head * ring + absolute % ring + 1) * dim]
                .copy_from_slice(&source_k[head * dim..(head + 1) * dim]);
            initial_v
                [(head * ring + absolute % ring) * dim..(head * ring + absolute % ring + 1) * dim]
                .copy_from_slice(&source_v[head * dim..(head + 1) * dim]);
        }
    }
    let mut ring_k = s.clone_htod(&initial_k)?;
    let mut ring_v = s.clone_htod(&initial_v)?;
    let mut stage_k = vec![bf16::ZERO; hkv * staged_capacity * dim];
    let mut stage_v = vec![bf16::ZERO; hkv * staged_capacity * dim];
    for absolute in 513..=1032 {
        let source_k = logical_k(absolute);
        let source_v = logical_v(absolute);
        let storage = absolute - 1;
        for head in 0..hkv {
            stage_k[(head * staged_capacity + storage) * dim
                ..(head * staged_capacity + storage + 1) * dim]
                .copy_from_slice(&source_k[head * dim..(head + 1) * dim]);
            stage_v[(head * staged_capacity + storage) * dim
                ..(head * staged_capacity + storage + 1) * dim]
                .copy_from_slice(&source_v[head * dim..(head + 1) * dim]);
        }
    }
    let mut stage_k = s.clone_htod(&stage_k)?;
    let mut stage_v = s.clone_htod(&stage_v)?;
    for (source, target) in [(&ring_k, &mut stage_k), (&ring_v, &mut stage_v)] {
        super::copy::RingCopy {
            stream: s,
            source,
            target,
            source_capacity: ring,
            target_capacity: staged_capacity,
            heads: hkv,
            head_dim: dim,
        }
        .run(1, 0, 512, true, false)?;
    }
    for (actual, logical) in [
        (s.clone_dtoh(&stage_k)?, &logical_k),
        (s.clone_dtoh(&stage_v)?, &logical_v),
    ] {
        for head in 0..hkv {
            for position in 0..staged_capacity {
                let expected = logical(position + 1);
                assert_eq!(
                    &actual[(head * staged_capacity + position) * dim
                        ..(head * staged_capacity + position + 1) * dim],
                    &expected[head * dim..(head + 1) * dim],
                    "staged K/V mismatch at head={head} position={position}"
                );
            }
        }
    }
    let staged_q = s.alloc_zeros::<bf16>(chunk * hq * dim)?;
    let no_sinks = s.clone_htod(&vec![bf16::NEG_INFINITY; hq])?;
    let mut staged_output = s.alloc_zeros::<bf16>(chunk * hq * dim)?;
    flash.run(
        &staged_q,
        hq * dim,
        &stage_k,
        &stage_v,
        &mut staged_output,
        Shape {
            rows: chunk,
            start: 512,
            q_heads: hq,
            kv_heads: hkv,
            capacity: staged_capacity,
            head_dim: dim,
            causal: true,
            window_left: Some(window),
        },
    )?;
    flash.apply_sinks(&no_sinks, &mut staged_output, chunk, hq)?;
    for (source, target) in [(&stage_k, &mut ring_k), (&stage_v, &mut ring_v)] {
        super::copy::RingCopy {
            stream: s,
            source,
            target,
            source_capacity: staged_capacity,
            target_capacity: ring,
            heads: hkv,
            head_dim: dim,
        }
        .run(519, 520 % ring, 513, false, true)?;
    }
    for (actual, logical) in [
        (s.clone_dtoh(&ring_k)?, &logical_k),
        (s.clone_dtoh(&ring_v)?, &logical_v),
    ] {
        for head in 0..hkv {
            for position in 0..ring {
                let expected = logical(520 + (position + ring - 520 % ring) % ring);
                assert_eq!(
                    &actual[(head * ring + position) * dim..(head * ring + position + 1) * dim],
                    &expected[head * dim..(head + 1) * dim],
                    "committed K/V mismatch at head={head} position={position}"
                );
            }
        }
    }
    let mut prefix = vec![0.0f32; hkv * dim * 1033];
    for head in 0..hkv {
        for d in 0..dim {
            for absolute in 1..=1032 {
                let value = logical_v(absolute)[head * dim + d].to_f32();
                prefix[(head * dim + d) * 1033 + absolute] =
                    prefix[(head * dim + d) * 1033 + absolute - 1] + value;
            }
        }
    }
    let staged_actual = s.clone_dtoh(&staged_output)?;
    let mut expected = vec![0.0f32; chunk * hq * dim];
    for row in 0..chunk {
        let absolute = 513 + row;
        let first = absolute.saturating_sub(window);
        let tokens = absolute - first + 1;
        for head in 0..hq {
            let kv_head = head / (hq / hkv);
            for d in 0..dim {
                let index = (kv_head * dim + d) * 1033;
                let before = if first == 0 {
                    0.0
                } else {
                    prefix[index + first - 1]
                };
                expected[(row * hq + head) * dim + d] =
                    (prefix[index + absolute] - before) / tokens as f32;
            }
        }
    }
    let metrics = attention_metrics("kv.staged", &staged_actual, &expected)?;
    let bound = super::bf16_chain_bound(3, &[dim, window + 2]) as f32 * metrics.max_reference;
    ensure!(
        metrics.max_abs <= bound,
        "staged FA2 max={} bound={bound}",
        metrics.max_abs
    );
    ensure!(metrics.p99_abs <= bound / 2.0, "staged FA2 p99 bound");
    ensure!(metrics.mean_abs <= bound / 4.0, "staged FA2 mean bound");
    ensure!(
        metrics.cosine >= 1.0 - bound as f32,
        "staged FA2 cosine bound"
    );
    for (source, target) in [(&ring_k, &mut stage_k), (&ring_v, &mut stage_v)] {
        super::copy::RingCopy {
            stream: s,
            source,
            target,
            source_capacity: ring,
            target_capacity: staged_capacity,
            heads: hkv,
            head_dim: dim,
        }
        .run(1031 % ring, 0, 1, false, false)?;
    }
    let mut overwrite_output = s.alloc_zeros::<bf16>(chunk * hq * dim)?;
    flash.run(
        &staged_q,
        hq * dim,
        &stage_k,
        &stage_v,
        &mut overwrite_output,
        Shape {
            rows: chunk,
            start: 512,
            q_heads: hq,
            kv_heads: hkv,
            capacity: staged_capacity,
            head_dim: dim,
            causal: true,
            window_left: Some(window),
        },
    )?;
    flash.apply_sinks(&no_sinks, &mut overwrite_output, chunk, hq)?;
    let overwrite_output = s.clone_dtoh(&overwrite_output)?;
    ensure!(
        staged_actual
            .iter()
            .zip(&overwrite_output)
            .any(|(a, b)| a.to_bits() != b.to_bits()),
        "early-key overwrite control does not discriminate"
    );
    eprintln!(
        "FLINT_STAGED_RING chunk={chunk} staged_capacity={staged_capacity} max_abs={:.9e} p99_abs={:.9e} mean_abs={:.9e} cosine={:.9e} relative_bound={bound:e} overwrite_control=PASS",
        metrics.max_abs, metrics.p99_abs, metrics.mean_abs, metrics.cosine
    );
    eprintln!(
        "FLINT_RING_PREFILL rows={rows} ring={ring} interleaved_max={:.9e} interleaved_cosine={:.9e} legacy_max={:.9e} legacy_cosine={:.9e} PASS",
        metrics.max_abs, metrics.cosine, legacy_metrics.max_abs, legacy_metrics.cosine
    );
    Ok(())
}

