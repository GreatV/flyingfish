use super::*;

#[test]
fn split_chunks_cover_each_key_once() {
    for capacity in [1usize, 31, 32, 33, 129, 131072, 262144] {
        for heads in [8, 16, 32] {
            for resident in [1, 48, 128] {
                let (parts, chunk) = split_extent(capacity, heads, resident).unwrap();
                assert!(chunk.is_multiple_of(32));
                assert_eq!(parts, capacity.div_ceil(chunk));
                assert!((parts - 1) * chunk < capacity);
                assert!(parts * chunk >= capacity);
                for key in [0, capacity / 2, capacity - 1] {
                    let part = key / chunk;
                    assert!(part < parts && key < (part + 1) * chunk);
                }
            }
        }
    }
    assert!(split_extent(0, 8, 128).is_err());
    assert!(split_extent(1, 0, 128).is_err());
    assert!(split_extent(1, 8, 0).is_err());
    assert!(split_extent(usize::MAX, 8, 128).is_err());
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn d512_sm75_prefill_bidir_and_split_gpu() -> Result<()> {
    let ctx = crate::backend::cuda::cubin::test_context(0)?;
    let s = ctx.new_stream()?;
    let sm = crate::backend::cuda::cubin::capability(&ctx)?;
    let fp16 = sm < 80;
    let encode = |x: f32| sm75_encode(fp16, x);
    let (d, hq, hkv, scale, tol) = (512usize, 4usize, 2usize, 1.0 / 512.0f32.sqrt(), 0.035f32);
    let fill_q = |rows: usize| sm75_fill_q(fp16, rows, hq, d, 0.03);
    let fill_kv = |cap: usize| sm75_fill_kv(fp16, hkv, cap, d, 0.03, 0.05);

    // 1 & 2. Causal full & bidirectional (rows=33 > 16 bypasses split) + mask control.
    let (rows, start, cap) = (33usize, 7usize, 64usize);
    let ws = Flash::workspace(&s, rows, hq, d, cap)?;
    ensure!(ws > 0, "d512 workspace must be positive");
    let mut flash = Flash::new_with_score(
        s.clone(),
        rows,
        hq,
        hkv,
        d,
        Score::from_tokens(scale, None)?,
        cap,
    )?;
    assert_eq!(flash.shared, d512_dynamic_shared_bytes(sm));
    let mut q_host = fill_q(rows);
    let (mut k_host, mut v_host) = fill_kv(cap);
    for c in 0..64 {
        q_host[c] = encode(2.0);
        k_host[30 * d + c] = encode(2.0);
    }
    v_host[30 * d..31 * d].fill(encode(8.0));
    let q_dev = s.clone_htod(&q_host)?;
    let k_dev = s.clone_htod(&k_host)?;
    let v_dev = s.clone_htod(&v_host)?;
    for causal in [true, false] {
        let st = if causal { start } else { 0 };
        let keys = if causal { start + rows } else { rows };
        let mut out = s.alloc_zeros::<bf16>(rows * hq * d)?;
        flash.run_masked(Query {
            q: &q_dev,
            q_row_stride: hq * d,
            k: &k_dev,
            v: &v_dev,
            out: &mut out,
            shape: Shape {
                rows,
                start: st,
                q_heads: hq,
                kv_heads: hkv,
                capacity: cap,
                head_dim: d,
                causal,
                window_left: None,
            },
            keys,
            prefix: None,
            image_blocks: None,
        })?;
        let got = s.clone_dtoh(&out)?;
        let spec = FlashOracle {
            q: &q_host,
            k: &k_host,
            v: &v_host,
            rows,
            keys,
            capacity: cap,
            q_pitch: hq * d,
            hq,
            hkv,
            d,
            scale: f64::from(scale),
            fp16,
        };
        let err = sm75_max_err(&got, &spec, |r, pos| !causal || pos <= st + r);
        ensure!(err <= tol, "d512 causal={causal} err={err}");
        if !causal {
            let wrong_err = sm75_max_err(&got, &spec, |r, pos| pos <= r);
            ensure!(
                wrong_err > tol,
                "d512 bidirectional negative control did not fire: err={wrong_err}"
            );
        }
    }

    // 3. Split partial + merge path (rows=7 <= 16, capacity=256 forces parts > 1 with populated & empty partitions).
    let (rows_s, start_s, cap_s) = (7usize, 140usize, 256usize);
    let mut flash_split = Flash::new_with_score(
        s.clone(),
        rows_s,
        hq,
        hkv,
        d,
        Score::from_tokens(scale, None)?,
        cap_s,
    )?;
    assert_eq!(flash_split.shared, d512_dynamic_shared_bytes(sm));
    ensure!(
        flash_split
            .split
            .as_ref()
            .is_some_and(|sp| sp.parts > 1 && sp.shared == d512_dynamic_shared_bytes(sm)),
        "expected split D512 parts > 1 with architecture-specific shared memory"
    );
    let q_s = fill_q(rows_s);
    let (k_s, v_s) = fill_kv(cap_s);
    let q_s_dev = s.clone_htod(&q_s)?;
    let k_s_dev = s.clone_htod(&k_s)?;
    let v_s_dev = s.clone_htod(&v_s)?;
    let mut out_s = s.alloc_zeros::<bf16>(rows_s * hq * d)?;
    flash_split.run(
        &q_s_dev,
        hq * d,
        &k_s_dev,
        &v_s_dev,
        &mut out_s,
        Shape {
            rows: rows_s,
            start: start_s,
            q_heads: hq,
            kv_heads: hkv,
            capacity: cap_s,
            head_dim: d,
            causal: true,
            window_left: None,
        },
    )?;
    let got_s = s.clone_dtoh(&out_s)?;
    let spec_s = FlashOracle {
        q: &q_s,
        k: &k_s,
        v: &v_s,
        rows: rows_s,
        keys: start_s + rows_s,
        capacity: cap_s,
        q_pitch: hq * d,
        hq,
        hkv,
        d,
        scale: f64::from(scale),
        fp16,
    };
    let err_s = sm75_max_err(&got_s, &spec_s, |r, pos| pos <= start_s + r);
    ensure!(err_s <= tol, "d512 split partial+merge err={err_s}");
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA GPU"]
fn masked_f32_attention_keeps_tile_and_window_bounds_gpu() -> Result<()> {
    use crate::backend::cuda::contracts::TensorMut;
    use crate::backend::cuda::contracts::view;
    let device = crate::backend::cuda::Device::new(0)?;
    let s = &device.stream;
    let blas = cudarc::cublas::CudaBlas::new(s.clone())?;
    let geometry = [1, 129, 131, 4, 4];
    let op = F32Attention::new(s.clone(), geometry, F32Attention::required_bytes(geometry)?)?;
    assert_eq!(op.tile(), 128);
    let q = s.clone_htod(&[1.0f32; 129 * 4])?;
    let mut keys = [0.0f32; 131 * 4];
    keys[130 * 4] = f32::NAN;
    let k = s.clone_htod(&keys)?;
    let values = std::array::from_fn::<_, { 131 * 4 }, _>(|i| (i + 1) as f32);
    let v = s.clone_htod(&values)?;
    let out = s.clone_htod(&[-1.0f32; 129 * 4 + 8])?;
    op.run_cublas(
        &blas,
        view(&q, s, 0, [1, 129, 4], [516, 4, 1])?,
        view(&k, s, 0, [1, 131, 4], [524, 4, 1])?,
        view(&v, s, 0, [1, 131, 4], [524, 4, 1])?,
        &mut TensorMut(view(&out, s, 4, [1, 129, 4], [516, 4, 1])?),
        F32Mask {
            causal: true,
            valid_keys: 128,
            query_base: 0,
            window: 1,
        },
    )?;
    let output = s.clone_dtoh(&out)?;
    assert_eq!(&output[4..516], &values[..512]);
    assert!(output[516..520].iter().all(|v| v.is_nan()));
    assert_eq!(output[..4], [-1.0; 4]);
    assert_eq!(output[520..], [-1.0; 4]);
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn d64_d72_d128_prefix_sm75_gpu() -> Result<()> {
    let ctx = crate::backend::cuda::cubin::test_context(0)?;
    let s = ctx.new_stream()?;
    let fp16 = crate::backend::cuda::cubin::capability(&ctx)? < 80;
    let encode = |x: f32| sm75_encode(fp16, x);
    let tol = 0.035f32;
    let fill_q = |rows: usize, hq: usize, d: usize| sm75_fill_q(fp16, rows, hq, d, 0.05);
    let fill_kv = |hkv: usize, cap: usize, d: usize| sm75_fill_kv(fp16, hkv, cap, d, 0.05, 0.06);

    // 1 & 2. D64 bidirectional (4H/4KV) and D72 bidirectional (16H/16KV Qwen-VL shape).
    for (d, hq, scale) in [
        (64usize, 4usize, 0.125f32),
        (72usize, 16usize, 1.0 / 72.0f32.sqrt()),
    ] {
        let cap = 70usize;
        let rows = 65usize;
        let mut flash = Flash::new_with_score(
            s.clone(),
            cap,
            hq,
            hq,
            d,
            Score::from_tokens(scale, None)?,
            cap,
        )?;
        let (k_host, v_host) = fill_kv(hq, cap, d);
        let k_dev = s.clone_htod(&k_host)?;
        let v_dev = s.clone_htod(&v_host)?;
        let q_host = fill_q(rows, hq, d);
        let q_dev = s.clone_htod(&q_host)?;
        let mut out = s.alloc_zeros::<bf16>(rows * hq * d)?;
        flash.run_masked(Query {
            q: &q_dev,
            q_row_stride: hq * d,
            k: &k_dev,
            v: &v_dev,
            out: &mut out,
            shape: Shape {
                rows,
                start: 0,
                q_heads: hq,
                kv_heads: hq,
                capacity: cap,
                head_dim: d,
                causal: false,
                window_left: None,
            },
            keys: rows,
            prefix: None,
            image_blocks: None,
        })?;
        let got = s.clone_dtoh(&out)?;
        let spec = FlashOracle {
            q: &q_host,
            k: &k_host,
            v: &v_host,
            rows,
            keys: rows,
            capacity: cap,
            q_pitch: hq * d,
            hq,
            hkv: hq,
            d,
            scale: f64::from(scale),
            fp16,
        };
        let err = sm75_max_err(&got, &spec, |_, _| true);
        ensure!(err <= tol, "d{d} bidirectional rows={rows} err={err}");
    }

    // 3. D128 prefix-LM (8H/2KV, prefix=25, rows=65) + shrunk-prefix negative control.
    let (d, hq, hkv, rows, cap, prefix) = (128usize, 8usize, 2usize, 65usize, 96usize, 25usize);
    let scale = std::f32::consts::FRAC_1_SQRT_2 / 8.0;
    let mut flash_prefix = Flash::new(s.clone(), cap, hq, hkv, d)?;
    let mut q_host = fill_q(rows, hq, d);
    let (mut k_host, mut v_host) = fill_kv(hkv, cap, d);
    for c in 0..32 {
        q_host[c] = encode(2.0);
        k_host[20 * d + c] = encode(2.0);
    }
    v_host[20 * d..21 * d].fill(encode(8.0));
    let q_dev = s.clone_htod(&q_host)?;
    let k_dev = s.clone_htod(&k_host)?;
    let v_dev = s.clone_htod(&v_host)?;
    let mut out = s.alloc_zeros::<bf16>(rows * hq * d)?;
    flash_prefix.run_masked(Query {
        q: &q_dev,
        q_row_stride: hq * d,
        k: &k_dev,
        v: &v_dev,
        out: &mut out,
        shape: Shape {
            rows,
            start: 0,
            q_heads: hq,
            kv_heads: hkv,
            capacity: cap,
            head_dim: d,
            causal: false,
            window_left: None,
        },
        keys: rows,
        prefix: Some(prefix),
        image_blocks: None,
    })?;
    let got = s.clone_dtoh(&out)?;
    let spec = FlashOracle {
        q: &q_host,
        k: &k_host,
        v: &v_host,
        rows,
        keys: rows,
        capacity: cap,
        q_pitch: hq * d,
        hq,
        hkv,
        d,
        scale: f64::from(scale),
        fp16,
    };
    let err = sm75_max_err(&got, &spec, |r, pos| pos < prefix || pos <= r);
    ensure!(err <= tol, "d128 prefix={prefix} err={err}");
    let wrong_err = sm75_max_err(&got, &spec, |r, pos| pos < 12 || pos <= r);
    ensure!(
        wrong_err > tol,
        "d128 prefix negative control did not fire: err={wrong_err}"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn flash_native_and_sink_fp16_fault_controls_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let ctx = crate::backend::cuda::cubin::test_context(0)?;
    if crate::backend::cuda::cubin::capability(&ctx)? >= 80 {
        return Ok(());
    }
    unsafe {
        ctx.disable_event_tracking();
    }
    let s = ctx.new_stream()?;
    let encode = |x: f32| bf16::from_bits(half::f16::from_f32(x).to_bits());
    // 1. D72 bidirectional native attention (rows=65 > 16 hits attention_native).
    {
        let (d, hq, cap, rows) = (72usize, 16usize, 128usize, 65usize);
        let mut flash = Flash::new_with_score(
            s.clone(),
            cap,
            hq,
            hq,
            d,
            Score::from_tokens(1.0 / (d as f32).sqrt(), None)?,
            cap,
        )?;
        let q = s.clone_htod(&vec![encode(0.0); rows * hq * d])?;
        let k = s.clone_htod(&vec![encode(0.0); cap * hq * d])?;
        let ok_v = s.clone_htod(&vec![encode(65504.0); cap * hq * d])?;
        let mut out = s.alloc_zeros::<bf16>(rows * hq * d)?;
        let mut call = |v_buf: &crate::backend::gpu::CudaSlice<bf16>, graph: bool| -> Result<()> {
            let mut run = || {
                flash.run_masked(Query {
                    q: &q,
                    q_row_stride: hq * d,
                    k: &k,
                    v: v_buf,
                    out: &mut out,
                    shape: Shape {
                        rows,
                        start: 0,
                        q_heads: hq,
                        kv_heads: hq,
                        capacity: cap,
                        head_dim: d,
                        causal: false,
                        window_left: None,
                    },
                    keys: rows,
                    prefix: None,
                    image_blocks: None,
                })
            };
            if graph {
                crate::backend::cuda::testing::capture(&s, run)?.launch()?;
            } else {
                run()?;
            }
            Ok(())
        };
        call(&ok_v, false)?;
        call(&ok_v, true)?;
        for (label, bits) in [
            ("nan", 0x7e00u16),
            ("pos_inf", 0x7c00u16),
            ("neg_inf", 0xfc00u16),
        ] {
            let mut host_v = vec![encode(1.0); cap * hq * d];
            host_v[0] = bf16::from_bits(bits);
            let bad_v = s.clone_htod(&host_v)?;
            for graph in [false, true] {
                let err = call(&bad_v, graph).expect_err("flash native nonfinite escaped");
                ensure!(
                    format!("{err:#}")
                        .contains("attention native FP16 output is non-finite or above 65504"),
                    "unexpected flash native err {label} graph={graph}: {err:#}"
                );
                call(&ok_v, graph)?;
            }
        }
    }
    // 2. D512 split merge + apply_sinks_f32 (decode_round + attention_merge_d512).
    {
        let (d, hq, hkv, cap, rows) = (512usize, 4usize, 2usize, 256usize, 2usize);
        let mut flash = Flash::new_with_score(
            s.clone(),
            rows,
            hq,
            hkv,
            d,
            Score::from_tokens(1.0 / (d as f32).sqrt(), None)?,
            cap,
        )?;
        ensure!(
            flash.split.as_ref().is_some_and(|sp| sp.parts > 1),
            "expected split D512 parts > 1"
        );
        let q = s.clone_htod(&vec![encode(0.0); rows * hq * d])?;
        let k = s.clone_htod(&vec![encode(0.0); cap * hkv * d])?;
        let ok_v = s.clone_htod(&vec![encode(65504.0); cap * hkv * d])?;
        let mut bad_host = vec![encode(1.0); cap * hkv * d];
        bad_host[0] = bf16::from_bits(0x7c00);
        let bad_v = s.clone_htod(&bad_host)?;
        let mut out = s.alloc_zeros::<bf16>(rows * hq * d)?;
        let mut call_split = |v_buf: &crate::backend::gpu::CudaSlice<bf16>| {
            flash.run_masked(Query {
                q: &q,
                q_row_stride: hq * d,
                k: &k,
                v: v_buf,
                out: &mut out,
                shape: Shape {
                    rows,
                    start: 32,
                    q_heads: hq,
                    kv_heads: hkv,
                    capacity: cap,
                    head_dim: d,
                    causal: true,
                    window_left: None,
                },
                keys: 34,
                prefix: None,
                image_blocks: None,
            })
        };
        call_split(&ok_v)?;
        let err = call_split(&bad_v).expect_err("d512 split merge fault escaped");
        ensure!(
            format!("{err:#}")
                .contains("attention native FP16 output is non-finite or above 65504"),
            "unexpected d512 split err: {err:#}"
        );
        call_split(&ok_v)?;
    }
    {
        let (d, hq, cap, rows) = (128usize, 4usize, 64usize, 1usize);
        let mut flash = Flash::new_with_score(
            s.clone(),
            cap,
            hq,
            hq,
            d,
            Score::from_tokens(1.0 / (d as f32).sqrt(), None)?,
            cap,
        )?;
        let q = s.clone_htod(&vec![encode(0.0); rows * hq * d])?;
        let k = s.clone_htod(&vec![encode(0.0); cap * hq * d])?;
        let v = s.clone_htod(&vec![encode(1.0); cap * hq * d])?;
        let mut out = s.alloc_zeros::<bf16>(rows * hq * d)?;
        flash.run_masked(Query {
            q: &q,
            q_row_stride: hq * d,
            k: &k,
            v: &v,
            out: &mut out,
            shape: Shape {
                rows,
                start: 0,
                q_heads: hq,
                kv_heads: hq,
                capacity: cap,
                head_dim: d,
                causal: true,
                window_left: None,
            },
            keys: 1,
            prefix: None,
            image_blocks: None,
        })?;
        let sinks = s.clone_htod(&[-100.0f32; 4])?;
        for (label, word) in [
            ("nan", 0x7e00u16),
            ("pos_inf", 0x7c00u16),
            ("neg_inf", 0xfc00u16),
        ] {
            out = s.clone_htod(&vec![bf16::from_bits(word); rows * hq * d])?;
            let err = flash
                .apply_sinks_f32(&sinks, (&mut out, 0), rows, hq)
                .expect_err("sink rescale nonfinite escaped");
            ensure!(
                format!("{err:#}")
                    .contains("attention sink rescale FP16 output is non-finite or above 65504"),
                "unexpected sink err {label}: {err:#}"
            );
            out = s.clone_htod(&vec![encode(65504.0); rows * hq * d])?;
            flash.apply_sinks_f32(&sinks, (&mut out, 0), rows, hq)?;
        }
    }
    Ok(())
}
