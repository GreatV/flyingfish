use super::*;

#[test]
fn native_prefill_parameter_layout() {
    assert_eq!(std::mem::size_of::<Attention>(), 72);
    assert_eq!(std::mem::offset_of!(Attention, position), 64);
    assert_eq!(std::mem::align_of::<Attention>(), 8);
    assert_eq!(std::mem::offset_of!(Attention, rows), 40);
    assert_eq!(std::mem::offset_of!(Attention, q_stride), 48);
    assert_eq!(std::mem::offset_of!(Attention, start), 60);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn qwen_causal_d256_prompt_storage_gpu() -> Result<()> {
    let ctx = crate::backend::cuda::engine::cubin::test_context(0)?;
    let s = ctx.new_stream()?;
    let sm = super::super::super::super::super::engine::cubin::capability(&ctx)?;
    let optin = super::super::super::super::super::optin_shared_bytes(&ctx)?;
    let fp16 = sm < 80;
    let word = |x: f32| sm75_encode(fp16, x);
    let (hq, hkv, d, prefix, cap) = (16usize, 4usize, 256usize, 7usize, 96usize);
    let mut flash = Flash::new(s.clone(), 65, hq, hkv, d)?;
    let expected_shared = sm80_164k_plan(sm, d, optin)
        .map_or(if fp16 { 65536 } else { 98304 }, |(_, shared, _)| shared);
    assert_eq!(flash.shared, expected_shared);
    let mut keys = vec![word(0.0); hkv * cap * d];
    let mut values = vec![word(0.0); hkv * cap * d];
    for group in 0..hkv {
        keys[group * cap * d] = word(16.0);
        for pos in 0..cap {
            values[(group * cap + pos) * d..(group * cap + pos + 1) * d]
                .fill(word(group as f32 + if pos == 0 { 8.0 } else { 0.0 }));
        }
    }
    let k = s.clone_htod(&keys)?;
    let v = s.clone_htod(&values)?;
    for rows in [1, 65] {
        let mut q = vec![word(0.0); rows * hq * d];
        for (i, x) in q.chunks_mut(d).enumerate() {
            x[0] = word(if i % 2 == 1 { 16.0 } else { 0.0 });
        }
        let q = s.clone_htod(&q)?;
        let mut out = s.alloc_zeros::<bf16>(rows * hq * d)?;
        flash.run(
            &q,
            hq * d,
            &k,
            &v,
            &mut out,
            Shape {
                rows,
                start: prefix,
                q_heads: hq,
                kv_heads: hkv,
                capacity: cap,
                head_dim: d,
                causal: true,
                window_left: None,
            },
        )?;
        for (i, row) in s.clone_dtoh(&out)?.chunks(d).enumerate() {
            let head = i % hq;
            let boost = if head % 2 == 1 { 16.0f32.exp() } else { 1.0 };
            let expected =
                (head / (hq / hkv)) as f32 + 8.0 * boost / (boost + (prefix + i / hq) as f32);
            ensure!(
                row.iter()
                    .all(|v| (flash_decode_word(*v, fp16) as f32 - expected).abs() <= 0.033),
                "causal D256 mismatch at row/head {i} of {rows}"
            );
        }
        if rows == 65 {
            let one = s.clone_dtod(&q.slice((rows - 1) * hq * d..rows * hq * d))?;
            let mut tail = s.alloc_zeros::<bf16>(hq * d)?;
            flash.run(
                &one,
                hq * d,
                &k,
                &v,
                &mut tail,
                Shape {
                    rows: 1,
                    start: prefix + rows - 1,
                    q_heads: hq,
                    kv_heads: hkv,
                    capacity: cap,
                    head_dim: d,
                    causal: true,
                    window_left: None,
                },
            )?;
            assert_eq!(
                s.clone_dtoh(&tail)?,
                s.clone_dtoh(&out.slice((rows - 1) * hq * d..rows * hq * d))?
            );
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn d256_sm75_all_prefill_modes_gpu() -> Result<()> {
    let ctx = crate::backend::cuda::engine::cubin::test_context(0)?;
    let s = ctx.new_stream()?;
    let sm = super::super::super::super::super::engine::cubin::capability(&ctx)?;
    let fp16 = sm < 80;
    let encode = |x: f32| sm75_encode(fp16, x);
    let d = 256usize;
    let tol = 0.035f32;
    let fill_q = |rows: usize, hq: usize| sm75_fill_q(fp16, rows, hq, d, 0.04);
    let fill_kv = |hkv: usize, cap: usize| sm75_fill_kv(fp16, hkv, cap, d, 0.04, 0.06);

    // 1. Bidirectional fixed scale (Breeze text_full 4H/1KV/D256).
    let (hq, hkv, cap) = (4usize, 1usize, 130usize);
    let mut flash_bidir = Flash::new(s.clone(), cap, hq, hkv, d)?;
    assert_eq!(flash_bidir.shared, d256_dynamic_shared_bytes(sm));
    let (k_host, v_host) = fill_kv(hkv, cap);
    let k_dev = s.clone_htod(&k_host)?;
    let v_dev = s.clone_htod(&v_host)?;
    for rows in [1usize, 65, 130] {
        let q_host = fill_q(rows, hq);
        let q_dev = s.clone_htod(&q_host)?;
        let mut out = s.alloc_zeros::<bf16>(rows * hq * d)?;
        flash_bidir.run_masked(Query {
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
            hkv,
            d,
            scale: 0.0625,
            fp16,
        };
        let err = sm75_max_err(&got, &spec, |_, _| true);
        ensure!(err <= tol, "d256 bidirectional rows={rows} err={err}");
    }

    // 2. Symmetric sliding window (Breeze text_slide) + discriminating right-radius control.
    for (rows, wl, wr, check_control) in [(65usize, 13usize, 17usize, true), (130, 255, 256, false)]
    {
        let mut flash_sym = Flash::new_with_score(
            s.clone(),
            rows,
            hq,
            hkv,
            d,
            Score {
                scale: 0.0625,
                window_left: Some(wl),
                window_right: Some(wr),
            },
            cap,
        )?;
        assert_eq!(flash_sym.shared, d256_dynamic_shared_bytes(sm));
        let mut q_host = fill_q(rows, hq);
        let (mut k_sym, mut v_sym) = fill_kv(hkv, cap);
        if check_control {
            for c in 0..32 {
                q_host[c] = encode(2.0);
                k_sym[wr * d + c] = encode(2.0);
            }
            v_sym[wr * d..(wr + 1) * d].fill(encode(8.0));
        }
        let q_dev = s.clone_htod(&q_host)?;
        let k_sym_dev = s.clone_htod(&k_sym)?;
        let v_sym_dev = s.clone_htod(&v_sym)?;
        let mut out = s.alloc_zeros::<bf16>(rows * hq * d)?;
        flash_sym.run_masked(Query {
            q: &q_dev,
            q_row_stride: hq * d,
            k: &k_sym_dev,
            v: &v_sym_dev,
            out: &mut out,
            shape: Shape {
                rows,
                start: 0,
                q_heads: hq,
                kv_heads: hkv,
                capacity: cap,
                head_dim: d,
                causal: false,
                window_left: Some(wl),
            },
            keys: rows,
            prefix: None,
            image_blocks: None,
        })?;
        let got = s.clone_dtoh(&out)?;
        let spec = FlashOracle {
            q: &q_host,
            k: &k_sym,
            v: &v_sym,
            rows,
            keys: rows,
            capacity: cap,
            q_pitch: hq * d,
            hq,
            hkv,
            d,
            scale: 0.0625,
            fp16,
        };
        let err = sm75_max_err(&got, &spec, |r, pos| {
            pos >= r.saturating_sub(wl) && pos <= r + wr
        });
        ensure!(
            err <= tol,
            "d256 symmetric ({wl},{wr}) rows={rows} err={err}"
        );
        if check_control {
            let wrong_err = sm75_max_err(&got, &spec, |r, pos| {
                pos >= r.saturating_sub(wl) && pos <= r + (wr - 1)
            });
            ensure!(
                wrong_err > tol,
                "d256 symmetric negative control did not fire: err={wrong_err}"
            );
        }
    }

    // 3 & 4. Explicit-scale bidirectional_scored and causal scored (8H/2KV, scale=0.25).
    let (hq2, hkv2, cap2, start2, scale2) = (8usize, 2usize, 96usize, 7usize, 0.25f32);
    let (k2_host, v2_host) = fill_kv(hkv2, cap2);
    let k2_dev = s.clone_htod(&k2_host)?;
    let v2_dev = s.clone_htod(&v2_host)?;
    let mut flash_scored = Flash::new_with_score(
        s.clone(),
        65,
        hq2,
        hkv2,
        d,
        Score::from_tokens(scale2, None)?,
        cap2,
    )?;
    assert_eq!(flash_scored.shared, d256_dynamic_shared_bytes(sm));
    let rows = 65usize;
    let q2_host = fill_q(rows, hq2);
    let q2_dev = s.clone_htod(&q2_host)?;
    for causal in [false, true] {
        let keys = if causal { start2 + rows } else { rows };
        let start = if causal { start2 } else { 0 };
        let mut out = s.alloc_zeros::<bf16>(rows * hq2 * d)?;
        flash_scored.run_masked(Query {
            q: &q2_dev,
            q_row_stride: hq2 * d,
            k: &k2_dev,
            v: &v2_dev,
            out: &mut out,
            shape: Shape {
                rows,
                start,
                q_heads: hq2,
                kv_heads: hkv2,
                capacity: cap2,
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
            q: &q2_host,
            k: &k2_host,
            v: &v2_host,
            rows,
            keys,
            capacity: cap2,
            q_pitch: hq2 * d,
            hq: hq2,
            hkv: hkv2,
            d,
            scale: f64::from(scale2),
            fp16,
        };
        let err = sm75_max_err(&got, &spec, |r, pos| !causal || pos <= start + r);
        ensure!(
            err <= tol,
            "d256 scored causal={causal} rows={rows} err={err}"
        );
    }

    // 5. Causal sliding window (window_left = 19, scale = 0.25).
    let wl_causal = 19usize;
    let mut flash_win = Flash::new_with_score(
        s.clone(),
        65,
        hq2,
        hkv2,
        d,
        Score {
            scale: scale2,
            window_left: Some(wl_causal),
            window_right: None,
        },
        cap2,
    )?;
    assert_eq!(flash_win.shared, d256_dynamic_shared_bytes(sm));
    let mut out = s.alloc_zeros::<bf16>(rows * hq2 * d)?;
    flash_win.run(
        &q2_dev,
        hq2 * d,
        &k2_dev,
        &v2_dev,
        &mut out,
        Shape {
            rows,
            start: start2,
            q_heads: hq2,
            kv_heads: hkv2,
            capacity: cap2,
            head_dim: d,
            causal: true,
            window_left: Some(wl_causal),
        },
    )?;
    let got = s.clone_dtoh(&out)?;
    let spec = FlashOracle {
        q: &q2_host,
        k: &k2_host,
        v: &v2_host,
        rows,
        keys: start2 + rows,
        capacity: cap2,
        q_pitch: hq2 * d,
        hq: hq2,
        hkv: hkv2,
        d,
        scale: f64::from(scale2),
        fp16,
    };
    let err = sm75_max_err(&got, &spec, |r, pos| {
        let q_pos = start2 + r;
        pos >= q_pos.saturating_sub(wl_causal) && pos <= q_pos
    });
    ensure!(err <= tol, "d256 window rows={rows} err={err}");

    // 6. Block-causal + window (Gemma4 image_blocks crossing 64-row tile boundary) + control.
    let (rows_b, keys_b, wl_b, origin_b) = (65usize, 70usize, 37usize, 5usize);
    let mut flash_blocks = Flash::new_with_score(
        s.clone(),
        rows_b,
        hq2,
        hkv2,
        d,
        Score {
            scale: scale2,
            window_left: Some(wl_b),
            window_right: None,
        },
        cap2,
    )?;
    assert_eq!(flash_blocks.shared, d256_dynamic_shared_bytes(sm));
    let mut bounds = vec![0u32; (origin_b + rows_b) * 2];
    for r in 0..rows_b {
        let idx = (origin_b + r) * 2;
        let (b_start, b_end) = if (60..65).contains(&r) {
            (origin_b + 60, origin_b + 70)
        } else {
            (origin_b + r, origin_b + r + 1)
        };
        bounds[idx] = b_start as u32;
        bounds[idx + 1] = b_end as u32;
    }
    let bounds_dev = s.clone_htod(&bounds)?;
    let mut q_blk = fill_q(rows_b, hq2);
    let (mut k_blk, mut v_blk) = fill_kv(hkv2, cap2);
    for c in 0..16 {
        q_blk[(60 * hq2) * d + c] = encode(2.0);
        k_blk[64 * d + c] = encode(2.0);
    }
    v_blk[64 * d..65 * d].fill(encode(8.0));
    let q_blk_dev = s.clone_htod(&q_blk)?;
    let k_blk_dev = s.clone_htod(&k_blk)?;
    let v_blk_dev = s.clone_htod(&v_blk)?;
    let mut out_blk = s.alloc_zeros::<bf16>(rows_b * hq2 * d)?;
    flash_blocks.run_masked(Query {
        q: &q_blk_dev,
        q_row_stride: hq2 * d,
        k: &k_blk_dev,
        v: &v_blk_dev,
        out: &mut out_blk,
        shape: Shape {
            rows: rows_b,
            start: 0,
            q_heads: hq2,
            kv_heads: hkv2,
            capacity: cap2,
            head_dim: d,
            causal: true,
            window_left: Some(wl_b),
        },
        keys: keys_b,
        prefix: None,
        image_blocks: Some((&bounds_dev, origin_b)),
    })?;
    let got_blk = s.clone_dtoh(&out_blk)?;
    let spec_blk = FlashOracle {
        q: &q_blk,
        k: &k_blk,
        v: &v_blk,
        rows: rows_b,
        keys: keys_b,
        capacity: cap2,
        q_pitch: hq2 * d,
        hq: hq2,
        hkv: hkv2,
        d,
        scale: f64::from(scale2),
        fp16,
    };
    let err_blk = sm75_max_err(&got_blk, &spec_blk, |r, pos| {
        let lo = r.saturating_sub(wl_b);
        let hi = (r + 1)
            .max((bounds[(origin_b + r) * 2 + 1] as usize).saturating_sub(origin_b))
            .min(keys_b);
        pos >= lo && pos < hi
    });
    ensure!(err_blk <= tol, "d256 blocks err={err_blk}");
    let wrong_blk = sm75_max_err(&got_blk, &spec_blk, |r, pos| {
        let lo = r.saturating_sub(wl_b);
        pos >= lo && pos <= r
    });
    ensure!(
        wrong_blk > tol,
        "d256 blocks negative control did not fire: err={wrong_blk}"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn d256_sm75_prefill_lse_gpu() -> Result<()> {
    let ctx = crate::backend::cuda::engine::cubin::test_context(0)?;
    unsafe {
        ctx.disable_event_tracking();
    }
    let s = ctx.new_stream()?;
    let sm = super::super::super::super::super::engine::cubin::capability(&ctx)?;
    let fp16 = sm < 80;
    let encode = |x: f32| sm75_encode(fp16, x);
    let d = 256usize;
    let limits: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../../../tests/fixtures/attention_reference.json"
    ))?;
    let selected_rows = [0usize, 7, 8, 15, 16, 24, 32, 40, 48, 56, 63, 64];
    let guard = encode(-32.0);
    let poison_lse = f32::from_bits(0x7fc0_0001);

    let make_nonuniform_kv = |hkv: usize, cap: usize, keys: usize, rising: bool| {
        let mut k = vec![guard; hkv * cap * d];
        let mut v = vec![guard; hkv * cap * d];
        for h in 0..hkv {
            for pos in 0..keys {
                let tile = pos / 64;
                let amp = if rising {
                    0.06 + (tile as f32) * 0.012
                } else if tile % 5 == 0 {
                    0.35
                } else {
                    0.09
                };
                for c in 0..d {
                    let kv = (((h * 17 + pos * 37 + c * 29 + 11) % 1009) as f32 - 504.0) / 512.0;
                    let vv = (((h * 23 + pos * 41 + c * 19 + 7) % 1013) as f32 - 506.0) / 512.0;
                    k[(h * cap + pos) * d + c] = encode(kv * amp);
                    v[(h * cap + pos) * d + c] = encode(vv);
                }
            }
        }
        (k, v)
    };
    let make_nonuniform_q = |rows: usize, hq: usize, pitch: usize, gain: f32| {
        let mut q = vec![guard; rows * pitch];
        for r in 0..rows {
            for h in 0..hq {
                for c in 0..d {
                    let qv = (((r * 31 + h * 13 + c * 43 + 5) % 1009) as f32 - 504.0) / 512.0;
                    q[r * pitch + h * d + c] = encode(qv * gain);
                }
            }
        }
        q
    };

    let selected_oracle =
        |q: &[bf16],
         k: &[bf16],
         v: &[bf16],
         rows: usize,
         keys: usize,
         cap: usize,
         pitch: usize,
         hq: usize,
         hkv: usize,
         scale: f64,
         visible: &mut dyn FnMut(usize, usize) -> bool| {
            let sel_q: Vec<bf16> = selected_rows
                .iter()
                .filter(|&&r| r < rows)
                .flat_map(|&r| q[r * pitch..r * pitch + hq * d].iter().copied())
                .collect();
            let active_rows: Vec<usize> = selected_rows
                .iter()
                .copied()
                .filter(|&r| r < rows)
                .collect();
            let (want_out, want_lse) = flash_f64_oracle(
                &FlashOracle {
                    q: &sel_q,
                    k,
                    v,
                    rows: active_rows.len(),
                    keys,
                    capacity: cap,
                    q_pitch: hq * d,
                    hq,
                    hkv,
                    d,
                    scale,
                    fp16,
                },
                |sel_i, pos| visible(active_rows[sel_i], pos),
            );
            (active_rows, want_out, want_lse)
        };

    struct LseCase<'a> {
        label: &'a str,
        rows: usize,
        start: usize,
        keys: usize,
        window_left: Option<usize>,
        causal: bool,
        hq: usize,
        hkv: usize,
        scale: f32,
        q_host: &'a [bf16],
        k_host: &'a [bf16],
        v_host: &'a [bf16],
        bound_name: &'a str,
        normalized: bool,
        check_graph: bool,
    }
    let check_case = |cfg: &LseCase<'_>| -> Result<(usize, Vec<bf16>, Vec<f32>, f64)> {
        let cap = cfg.keys + 16;
        let pitch = cfg.hq * d + 128;
        let bound = &limits["limits"][cfg.bound_name];
        let out_max_lim = bound["output_max"]
            .as_f64()
            .with_context(|| format!("{} output_max missing", cfg.bound_name))?;
        let out_rms_lim = bound["output_rms"]
            .as_f64()
            .with_context(|| format!("{} output_rms missing", cfg.bound_name))?;
        let lse_max_lim = bound["lse_max"]
            .as_f64()
            .with_context(|| format!("{} lse_max missing", cfg.bound_name))?;
        let mut op = Flash::new_with_score(
            s.clone(),
            cfg.rows,
            cfg.hq,
            cfg.hkv,
            d,
            Score {
                scale: cfg.scale,
                window_left: cfg.window_left,
                window_right: None,
            },
            cap,
        )?;
        if sm < 80 {
            ensure!(
                op.shared == d256_dynamic_shared_bytes(sm) && op.threads == 128,
                "{} did not bind sm75 D256 prefill kernel (shared={}, threads={})",
                cfg.label,
                op.shared,
                op.threads
            );
        }
        let q_dev = s.clone_htod(cfg.q_host)?;
        let k_dev = s.clone_htod(cfg.k_host)?;
        let v_dev = s.clone_htod(cfg.v_host)?;
        let mut out_dev = s.clone_htod(&vec![guard; cfg.rows * cfg.hq * d + 32])?;
        s.memcpy_htod(&vec![poison_lse; op.lse.len()], &mut op.lse)?;
        let shape = Shape {
            rows: cfg.rows,
            start: cfg.start,
            q_heads: cfg.hq,
            kv_heads: cfg.hkv,
            capacity: cap,
            head_dim: d,
            causal: cfg.causal,
            window_left: cfg.window_left,
        };
        op.run_masked(Query {
            q: &q_dev,
            q_row_stride: pitch,
            k: &k_dev,
            v: &v_dev,
            out: &mut out_dev,
            shape,
            keys: cfg.keys,
            prefix: None,
            image_blocks: None,
        })?;
        let out_host = s.clone_dtoh(&out_dev)?;
        let lse_host = s.clone_dtoh(&op.lse)?;
        ensure!(
            out_host[cfg.rows * cfg.hq * d..]
                .iter()
                .all(|&x| x == guard),
            "{} overwrote output guard",
            cfg.label
        );
        ensure!(
            lse_host.iter().all(|x| x.is_finite()),
            "{} produced non-finite LSE",
            cfg.label
        );
        if cfg.check_graph {
            s.synchronize()?;
            s.begin_capture(
                cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )?;
            op.run_masked(Query {
                q: &q_dev,
                q_row_stride: pitch,
                k: &k_dev,
                v: &v_dev,
                out: &mut out_dev,
                shape,
                keys: cfg.keys,
                prefix: None,
                image_blocks: None,
            })?;
            let graph = s
                .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
                .context("d256 LSE graph missing")?;
            s.memcpy_htod(&vec![guard; cfg.rows * cfg.hq * d + 32], &mut out_dev)?;
            s.memcpy_htod(&vec![poison_lse; op.lse.len()], &mut op.lse)?;
            graph.launch()?;
            let graph_out = s.clone_dtoh(&out_dev)?;
            let graph_lse = s.clone_dtoh(&op.lse)?;
            ensure!(
                graph_out == out_host && graph_lse == lse_host,
                "{} graph/eager output or LSE differed",
                cfg.label
            );
        }
        let mut visible = |r: usize, pos: usize| {
            if !cfg.causal {
                true
            } else {
                let q_pos = cfg.start + r;
                pos <= q_pos
                    && cfg
                        .window_left
                        .is_none_or(|w| pos >= q_pos.saturating_sub(w))
            }
        };
        let (active_rows, want_out, want_lse) = selected_oracle(
            cfg.q_host,
            cfg.k_host,
            cfg.v_host,
            cfg.rows,
            cfg.keys,
            cap,
            pitch,
            cfg.hq,
            cfg.hkv,
            f64::from(cfg.scale),
            &mut visible,
        );
        let actual_out: Vec<f64> = active_rows
            .iter()
            .flat_map(|&r| {
                out_host[r * cfg.hq * d..(r + 1) * cfg.hq * d]
                    .iter()
                    .map(|&v| flash_decode_word(v, fp16))
            })
            .collect();
        let lse_ref = &lse_host;
        let actual_lse: Vec<f64> = active_rows
            .iter()
            .flat_map(|&r| (0..cfg.hq).map(move |h| f64::from(lse_ref[h * cfg.rows + r])))
            .collect();
        let (out_max, out_rms) = errors(&actual_out, &want_out, cfg.normalized)?;
        let (lse_err, _) = errors(&actual_lse, &want_lse, cfg.normalized)?;
        let defect =
            usize::from(out_max > out_max_lim || out_rms > out_rms_lim || lse_err > lse_max_lim);
        println!(
            "PREFILL_D256_LSE {} label={} sm={sm} rows={} keys={} scale={} bound={} out_max={out_max:e} out_rms={out_rms:e} lse_err={lse_err:e} lse_lim={lse_max_lim:e}",
            if defect == 0 { "PASS" } else { "DEFECT" },
            cfg.label,
            cfg.rows,
            cfg.keys,
            cfg.scale,
            cfg.bound_name
        );
        Ok((defect, out_host, lse_host, lse_max_lim))
    };

    let mut defects = 0usize;
    let (hq, hkv, rows, keys) = (8usize, 2usize, 65usize, 1536usize);
    let pitch = hq * d + 128;
    let q_nu = make_nonuniform_q(rows, hq, pitch, 1.0);
    let (k_nu, v_nu) = make_nonuniform_kv(hkv, keys + 16, keys, false);
    defects += check_case(&LseCase {
        label: "bidir-1536-legacy",
        rows,
        start: 0,
        keys,
        window_left: None,
        causal: false,
        hq,
        hkv,
        scale: 0.0625,
        q_host: &q_nu,
        k_host: &k_nu,
        v_host: &v_nu,
        bound_name: "256-bidirectional",
        normalized: true,
        check_graph: true,
    })?
    .0;
    defects += check_case(&LseCase {
        label: "causal-1536-legacy",
        rows,
        start: keys - rows,
        keys,
        window_left: None,
        causal: true,
        hq,
        hkv,
        scale: 0.0625,
        q_host: &q_nu,
        k_host: &k_nu,
        v_host: &v_nu,
        bound_name: "256-causal",
        normalized: true,
        check_graph: false,
    })?
    .0;
    defects += check_case(&LseCase {
        label: "window-1536-scored",
        rows,
        start: keys - rows,
        keys,
        window_left: Some(511),
        causal: true,
        hq,
        hkv,
        scale: 0.25,
        q_host: &q_nu,
        k_host: &k_nu,
        v_host: &v_nu,
        bound_name: "e256-unit",
        normalized: false,
        check_graph: false,
    })?
    .0;
    let (k_rise, v_rise) = make_nonuniform_kv(1, keys + 16, keys, true);
    let q_rise = make_nonuniform_q(rows, 4, 4 * d + 128, 1.5);
    defects += check_case(&LseCase {
        label: "rising-peaks-1536-scored",
        rows,
        start: 0,
        keys,
        window_left: None,
        causal: false,
        hq: 4,
        hkv: 1,
        scale: 0.5,
        q_host: &q_rise,
        k_host: &k_rise,
        v_host: &v_rise,
        bound_name: "e256-unit",
        normalized: false,
        check_graph: false,
    })?
    .0;

    // Production-length tail swamping: prefix establishes denominator[0] ~= 48.0 while
    // trailing 3904 keys add sub-ULP pair sums (x + y ~= 1.3e-6 < half_ulp(48.0)).
    let (sw_rows, sw_keys, sw_hq, sw_hkv) = (65usize, 4096usize, 4usize, 1usize);
    let sw_cap = sw_keys + 16;
    let sw_pitch = sw_hq * d + 128;
    let mut sw_q = vec![guard; sw_rows * sw_pitch];
    for r in 0..sw_rows {
        for h in 0..sw_hq {
            sw_q[r * sw_pitch + h * d] = encode(1.0);
            for c in 1..d {
                let sgn = if (r * 7 + h * 13 + c * 17) % 19 < 9 {
                    1.0
                } else {
                    -1.0
                };
                sw_q[r * sw_pitch + h * d + c] = encode(sgn / 256.0);
            }
        }
    }
    let mut sw_k = vec![guard; sw_hkv * sw_cap * d];
    let mut sw_v = vec![guard; sw_hkv * sw_cap * d];
    for pos in 0..sw_keys {
        sw_k[pos * d] = encode(if pos < 192 { 15.0 } else { 0.75 });
        for c in 1..d {
            let sgn = if (pos * 11 + c * 23) % 17 < 8 {
                1.0
            } else {
                -1.0
            };
            sw_k[pos * d + c] = encode(sgn / 256.0);
        }
        for c in 0..d {
            let vv = (((pos * 29 + c * 37 + 3) % 1009) as f32 - 504.0) / 512.0;
            let val = if c == d - 1 && pos < 192 {
                0.5 + vv * 0.25
            } else {
                vv
            };
            sw_v[pos * d + c] = encode(val);
        }
    }
    let (sw_def, sw_out, sw_lse, sw_lse_lim) = check_case(&LseCase {
        label: "swamp-4096-scored",
        rows: sw_rows,
        start: 0,
        keys: sw_keys,
        window_left: None,
        causal: false,
        hq: sw_hq,
        hkv: sw_hkv,
        scale: 1.0,
        q_host: &sw_q,
        k_host: &sw_k,
        v_host: &sw_v,
        bound_name: "e256-unit",
        normalized: false,
        check_graph: true,
    })?;
    defects += sw_def;

    // Discriminating controls on swamp-4096: prefix key score flip (LSE) and last-dim V flip (output).
    let mut wrong_k = sw_k.clone();
    for pos in 0..192 {
        wrong_k[pos * d] = encode(0.75);
    }
    let mut wrong_v = sw_v.clone();
    for pos in 0..sw_keys {
        let idx = pos * d + (d - 1);
        wrong_v[idx] = encode(-(flash_decode_word(wrong_v[idx], fp16) as f32));
    }
    let mut op_ctrl = Flash::new_with_score(
        s.clone(),
        sw_rows,
        sw_hq,
        sw_hkv,
        d,
        Score {
            scale: 1.0,
            window_left: None,
            window_right: None,
        },
        sw_cap,
    )?;
    let sw_q_dev = s.clone_htod(&sw_q)?;
    let wk_dev = s.clone_htod(&wrong_k)?;
    let wv_dev = s.clone_htod(&wrong_v)?;
    let mut ctrl_out_dev = s.clone_htod(&vec![guard; sw_rows * sw_hq * d + 32])?;
    op_ctrl.run_masked(Query {
        q: &sw_q_dev,
        q_row_stride: sw_pitch,
        k: &wk_dev,
        v: &wv_dev,
        out: &mut ctrl_out_dev,
        shape: Shape {
            rows: sw_rows,
            start: 0,
            q_heads: sw_hq,
            kv_heads: sw_hkv,
            capacity: sw_cap,
            head_dim: d,
            causal: false,
            window_left: None,
        },
        keys: sw_keys,
        prefix: None,
        image_blocks: None,
    })?;
    let ctrl_lse = s.clone_dtoh(&op_ctrl.lse)?;
    let ctrl_out = s.clone_dtoh(&ctrl_out_dev)?;
    let lse_ctrl_delta = sw_lse
        .iter()
        .zip(&ctrl_lse)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
        .fold(0.0f64, f64::max);
    let out_ctrl_delta = sw_out[..sw_rows * sw_hq * d]
        .iter()
        .zip(&ctrl_out[..sw_rows * sw_hq * d])
        .map(|(&a, &b)| (flash_decode_word(a, fp16) - flash_decode_word(b, fp16)).abs())
        .fold(0.0f64, f64::max);
    ensure!(
        lse_ctrl_delta > 10.0 && out_ctrl_delta > 0.1,
        "d256 LSE/tail-dim control escaped: lse_delta={lse_ctrl_delta:e} out_delta={out_ctrl_delta:e}"
    );
    println!(
        "PASS PREFILL_D256_LSE_CONTROLS lse_margin={:e} out_delta={out_ctrl_delta:e} defects={defects}",
        lse_ctrl_delta / sw_lse_lim
    );
    ensure!(defects == 0, "PREFILL_D256_LSE DEFECT count={defects}");
    Ok(())
}

#[test]
fn score_window_half_codec_separates_sm75_fp16_from_bf16() -> Result<()> {
    let one_fp16 = sm75_encode(true, 1.0);
    assert_eq!(one_fp16.to_bits(), 0x3c00);
    assert_ne!(one_fp16, bf16::ONE);
    assert_eq!(sm75_encode(false, 1.0), bf16::ONE);
    let guard_fp16 = sm75_encode(true, -32.0);
    assert_eq!(flash_decode_word(guard_fp16, true), -32.0);
    assert_ne!(flash_decode_word(guard_fp16, false), -32.0);

    let case = Case {
        name: "sm75-uniform".into(),
        d: 128,
        hq: 2,
        hkv: 1,
        mode: "window".into(),
        seed: 47,
        rows: 1,
        start: 1,
        keys: 2,
        extent: 1,
        capacity: 4,
        pitch: 256,
        scale: None,
    };
    let values = vec![sm75_encode(true, 0.5); case.hkv * case.capacity * case.d];
    let fp16_ref = uniform_reference(&case, &values, true);
    let bf16_ref = uniform_reference(&case, &values, false);
    assert!(fp16_ref.iter().all(|&x| (x - 0.5).abs() == 0.0));
    assert!(bf16_ref.iter().all(|&x| (x - 0.5).abs() > 0.0078125));

    for (keys, scale, fp16_span) in [
        (2usize, 0.0625f32, 0u16),
        (2, 1.0, 0),
        (1536, 0.0625, 0),
        (1536, 1.0, 1),
    ] {
        let p = 1.0f64 / (1.0 + (keys - 1) as f64 * (-f64::from(scale)).exp());
        let (blo, bexp, bhi) = score_binding_bounds(false, p)?;
        assert_eq!((blo, bhi), (bexp, bexp));
        let (flo, fexp, fhi) = score_binding_bounds(true, p)?;
        assert_eq!(fhi.to_bits() - flo.to_bits(), fp16_span);
        assert!(flo.to_bits() <= fexp.to_bits() && fexp.to_bits() <= fhi.to_bits());
        assert_ne!(fexp, bexp);
    }
    let wrong_scale = score_binding_bounds(true, 1.0 / (1.0 + 1535.0 * (-0.0625f64).exp()))?.1;
    let (flo, fexp, fhi) = score_binding_bounds(true, 1.0 / (1.0 + 1535.0 * (-1.0f64).exp()))?;
    assert_eq!(
        (flo.to_bits(), fexp.to_bits(), fhi.to_bits()),
        (0x173d, 0x173e, 0x173e)
    );
    assert!(wrong_scale != flo && wrong_scale != fexp && wrong_scale != fhi);
    Ok(())
}

#[test]
#[ignore = "GPU lease; shared window and explicit score dispatch"]
fn score_window_binding_gpu() -> Result<()> {
    let ctx = crate::backend::cuda::engine::cubin::test_context(0)?;
    #[cfg(feature = "cuda")]
    unsafe {
        ctx.disable_event_tracking();
    }
    #[cfg(feature = "cuda")]
    let fp16 = super::super::super::super::super::engine::cubin::capability(&ctx)? < 80;
    #[cfg(feature = "rocm")]
    let fp16 = false;
    let stream = ctx.new_stream()?;
    for (d, hq, hkv, window) in [
        (128, 32, 4, Some(31)),
        (256, 8, 2, Some(31)),
        (512, 8, 2, None),
    ] {
        let case = Case {
            name: "score-binding".into(),
            d,
            hq,
            hkv,
            mode: if window.is_some() { "window" } else { "causal" }.into(),
            seed: 47,
            rows: 3,
            start: 77,
            keys: 80,
            extent: window.unwrap_or(0),
            capacity: 640,
            pitch: hq * d + 128,
            scale: None,
        };
        let values: Vec<_> = (0..hkv * case.capacity * d)
            .map(|i| {
                let head = i / (case.capacity * d);
                let key = i / d % case.capacity;
                sm75_encode(
                    fp16,
                    ((key * 29 + head * 7 + i % d * 3) % 127) as f32 / 64.0 - 63.0 / 64.0,
                )
            })
            .collect();
        let mut b = Buffers {
            q: stream.alloc_zeros(case.rows * case.pitch)?,
            k: stream.alloc_zeros(values.len())?,
            v: stream.clone_htod(&values)?,
            out: stream.alloc_zeros(case.rows * hq * d)?,
        };
        let mut op = if d == 128 {
            Flash::new(stream.clone(), case.rows, hq, hkv, d)?
        } else {
            Flash::new_with_score(
                stream.clone(),
                case.rows,
                hq,
                hkv,
                d,
                Score {
                    scale: 1.0,
                    window_left: window,
                    window_right: None,
                },
                case.capacity,
            )?
        };
        case.run(&mut op, &mut b)?;
        let actual = stream.clone_dtoh(&b.out)?;
        let expected = uniform_reference(&case, &values, fp16);
        ensure!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| (flash_decode_word(*a, fp16) - b).abs() <= 0.0078125),
            "shared score/window output differs D={d}"
        );
        let lse = stream.clone_dtoh(&op.lse)?;
        for head in 0..hq {
            for row in 0..case.rows {
                let count = (0..case.keys)
                    .filter(|&key| visible(&case, row, key))
                    .count();
                ensure!(
                    (f64::from(lse[head * case.rows + row]) - (count as f64).ln()).abs()
                        <= 5.142_130_660_829_025e-6,
                    "shared score/window LSE differs D={d}"
                );
            }
        }
        if d == 128 {
            for mode in ["bidirectional", "prefix"] {
                let mut unbound = case.clone();
                unbound.mode = mode.into();
                unbound.extent = 16;
                ensure!(
                    unbound.run(&mut op, &mut b).is_err(),
                    "unbound D128 Q32/KV4 {mode} mask was accepted"
                );
            }
            println!("PASS unbound_prefill_masks D=128 heads=32 kv_heads=4 rejected=2");
        }
        let mut position = stream.clone_htod(&[3i32])?;
        for limit in [case.capacity - case.rows, 512] {
            op.bind_position(&position, limit)?;
            case.run(&mut op, &mut b)?;
            stream.synchronize()?;
            #[cfg(feature = "cuda")]
            stream.begin_capture(
                cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )?;
            #[cfg(feature = "rocm")]
            let capture = stream.begin_capture()?;
            case.run(&mut op, &mut b)?;
            #[cfg(feature = "cuda")]
            let graph = stream
                .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
                .context("position graph missing")?;
            #[cfg(feature = "rocm")]
            let graph = capture.finish()?;
            for start in [3usize, 512, 701] {
                stream.memcpy_htod(&[start as i32], &mut position)?;
                graph.launch()?;
                let actual = stream.clone_dtoh(&b.out)?;
                let mut dynamic = case.clone();
                dynamic.start = start.min(limit);
                dynamic.keys = dynamic.start + case.rows;
                let expected = uniform_reference(&dynamic, &values, fp16);
                ensure!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| (flash_decode_word(*a, fp16) - b).abs() <= 0.0078125),
                    "captured device position differs D={d} start={start} limit={limit}"
                );
                case.run(&mut op, &mut b)?;
                let eager = stream.clone_dtoh(&b.out)?;
                ensure!(actual == eager, "device-position graph/eager differs D={d}");
            }
        }
        op.position = 0;
        case.run(&mut op, &mut b)?;
        let stale = stream.clone_dtoh(&b.out)?;
        let mut dynamic = case.clone();
        dynamic.start = 512;
        dynamic.keys = 515;
        let expected = uniform_reference(&dynamic, &values, fp16);
        ensure!(
            stale
                .iter()
                .zip(&expected)
                .any(|(a, b)| (flash_decode_word(*a, fp16) - b).abs() > 0.0078125),
            "omitted device-position control was not detected D={d}"
        );
        println!(
            "PASS score_window_binding D={d} heads={hq} kv_heads={hkv} window={window:?} rows=3 device_positions=3,512,701 limits=637,512 graph_eager=true stale_position_rejected=true"
        );
    }
    let one = sm75_encode(fp16, 1.0);
    for (mode, rows, keys) in [
        ("bidirectional", 1usize, 2usize),
        ("bidirectional", 1536, 1536),
        ("causal", 1, 2),
    ] {
        for scale in [0.0625f32, 1.0] {
            let case = Case {
                name: format!("{mode}-score-binding"),
                d: 256,
                hq: 24,
                hkv: 4,
                mode: mode.into(),
                seed: 47,
                rows,
                start: if mode == "causal" { keys - rows } else { 0 },
                keys,
                extent: keys,
                capacity: keys + 23,
                pitch: 24 * 256 + 128,
                scale: Some(scale),
            };
            let mut q = vec![bf16::ZERO; rows * case.pitch];
            for row in 0..rows {
                for head in 0..case.hq {
                    q[row * case.pitch + head * case.d] = one;
                }
            }
            let mut k = vec![bf16::ZERO; case.hkv * case.capacity * case.d];
            let mut v = k.clone();
            for head in 0..case.hkv {
                let last = (head * case.capacity + keys - 1) * case.d;
                k[last] = one;
                v[last..last + case.d].fill(one);
            }
            let mut buffers = Buffers {
                q: stream.clone_htod(&q)?,
                k: stream.clone_htod(&k)?,
                v: stream.clone_htod(&v)?,
                out: stream.alloc_zeros(rows * case.hq * case.d)?,
            };
            let probability = 1.0f64 / (1.0 + (keys - 1) as f64 * (-f64::from(scale)).exp());
            let (lo, expected, hi) = score_binding_bounds(fp16, probability)?;
            let mut op = case.binding(&stream)?;
            case.run(&mut op, &mut buffers)?;
            let actual = stream.clone_dtoh(&buffers.out)?;
            ensure!(
                actual
                    .iter()
                    .all(|&value| value == lo || value == expected || value == hi),
                "{mode} score binding differs rows={rows} keys={keys} scale={scale}"
            );
            println!(
                "PASS {mode}_score_binding D=256 heads=24 kv_heads=4 rows={rows} keys={keys} scale={scale} output_bits={} expected_bits={} relative_rounding_margin=0.0001",
                actual[0].to_bits(),
                expected.to_bits()
            );
        }
    }
    ring_decode_cases(&ctx, &stream, fp16)?;
    Ok(())
}

fn ring_decode_cases(
    ctx: &Arc<crate::backend::gpu::CudaContext>,
    s: &Arc<CudaStream>,
    fp16: bool,
) -> Result<()> {
    use super::super::super::super::super::engine::contracts::Scratch;
    use super::super::super::super::super::engine::contracts::TensorMut;
    use super::super::super::super::super::engine::contracts::view;
    use super::super::super::super::super::ops::attention::decode::RingDecode;
    use super::super::super::super::super::ops::attention::decode::RingDecodeInput;
    use crate::backend::gpu::DevicePtr;
    for (heads, kv) in [(1, 1), (16384, 16384)] {
        ensure!(
            RingDecode::new(ctx, heads, kv, 512, 1.0).is_err(),
            "ring decode accepted invalid partial/KV offsets heads={heads} kv={kv}"
        );
    }
    let limits: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../../../tests/fixtures/attention_reference.json"
    ))?;
    let bound = &limits["limits"]["e256-unit"];
    let maximum = bound["output_max"]
        .as_f64()
        .context("output bound missing")?;
    let rms = bound["output_rms"].as_f64().context("RMS bound missing")?;
    let lse_max = bound["lse_max"].as_f64().context("LSE bound missing")?;
    let guard = sm75_encode(fp16, -32.0);
    let (mut cases, mut defects, mut controls) = (0, 0, 0);
    for kv in [1usize, 2] {
        let op = RingDecode::new(ctx, 8, kv as u32, 512, 1.0)?;
        let bytes = RingDecode::workspace(8, 512)?;
        let mut scratch = s.clone_htod(&vec![0xa5u8; bytes + 256])?;
        let mut position = s.clone_htod(&[0i32])?;
        let qh: Vec<_> = (0..8 * 256)
            .map(|i| {
                sm75_encode(
                    fp16,
                    if i % 256 == 0 {
                        1.0 + (i / 256) as f32 / 16.0
                    } else {
                        ((i * 31 % 1009) as f32 - 504.0) / 32768.0
                    },
                )
            })
            .collect();
        let q = s.clone_htod(&qh)?;
        let mut k = s.clone_htod(&vec![guard; kv * 512 * 256 + 32])?;
        let mut v = s.clone_htod(&vec![guard; kv * 512 * 256 + 32])?;
        let out = s.clone_htod(&vec![guard; 8 * 256 + 32])?;
        let lse = s.clone_htod(&[f32::from_bits(0x7fc00001); 16])?;
        let qv = view(&q, s, 0, [1, 8, 256], [2048, 256, 1])?;
        let kv_shape = [kv as u32, 512, 256];
        let kv_stride = [512 * 256, 256, 1];
        let run = || {
            op.run(
                s,
                RingDecodeInput {
                    q: qv,
                    k: view(&k, s, 0, kv_shape, kv_stride)?,
                    v: view(&v, s, 0, kv_shape, kv_stride)?,
                    position: view(&position, s, 0, [1], [1])?,
                    out: &mut TensorMut(view(&out, s, 0, [1, 8, 256], [2048, 256, 1])?),
                    lse: &mut TensorMut(view(&lse, s, 0, [8], [1])?),
                    scratch: Scratch {
                        ptr: scratch.device_ptr(s).0,
                        bytes: bytes as u64,
                    },
                },
            )
        };
        s.synchronize()?;
        #[cfg(feature = "cuda")]
        s.begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )?;
        #[cfg(feature = "rocm")]
        let capture = s.begin_capture()?;
        let scheduled = run();
        #[cfg(feature = "cuda")]
        let captured = s
            .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
            .context("ring decode graph empty")?;
        #[cfg(feature = "rocm")]
        let captured = capture.finish()?;
        scheduled?;
        for seed in [47usize] {
            for p in [0usize, 511, 512, 8192] {
                let length = (p + 1).min(512);
                let first = p + 1 - length;
                let mut kh = vec![guard; k.len()];
                let mut vh = vec![guard; v.len()];
                for head in 0..kv {
                    for key in first..=p {
                        let base =
                            ((key * 37 + head * 13 + seed) % 1009) as f32 / 128.0 - 504.0 / 128.0;
                        for d in 0..256 {
                            let offset = (head * 512 + key % 512) * 256 + d;
                            kh[offset] = sm75_encode(
                                fp16,
                                if d == 0 {
                                    base
                                } else {
                                    ((key * 256 + d * 41 + head * 7) % 1013) as f32 / 32768.0
                                        - 506.0 / 32768.0
                                },
                            );
                            vh[offset] = sm75_encode(
                                fp16,
                                base / 8.0
                                    + ((key * 256 + d * 43 + head * 11) % 1019) as f32 / 8192.0
                                    - 509.0 / 8192.0,
                            );
                        }
                    }
                }
                let (expected, expected_lse) = flash_f64_oracle(
                    &FlashOracle {
                        q: &qh,
                        k: &kh,
                        v: &vh,
                        rows: 1,
                        keys: 512,
                        capacity: 512,
                        q_pitch: 8 * 256,
                        hq: 8,
                        hkv: kv,
                        d: 256,
                        scale: 1.0,
                        fp16,
                    },
                    |_, slot| (first..=p).any(|key| key % 512 == slot),
                );
                s.memcpy_htod(&kh, &mut k)?;
                s.memcpy_htod(&vh, &mut v)?;
                s.memcpy_htod(&[p as i32], &mut position)?;
                s.memcpy_htod(&vec![0xa5u8; bytes + 256], &mut scratch)?;
                captured.launch()?;
                captured.launch()?;
                let graph = s.clone_dtoh(&out)?;
                let graph_lse = s.clone_dtoh(&lse)?;
                let call = RingDecodeInput {
                    q: qv,
                    k: view(&k, s, 0, kv_shape, kv_stride)?,
                    v: view(&v, s, 0, kv_shape, kv_stride)?,
                    position: view(&position, s, 0, [1], [1])?,
                    out: &mut TensorMut(view(&out, s, 0, [1, 8, 256], [2048, 256, 1])?),
                    lse: &mut TensorMut(view(&lse, s, 0, [8], [1])?),
                    scratch: Scratch {
                        ptr: scratch.device_ptr(s).0,
                        bytes: bytes as u64,
                    },
                };
                op.run(s, call)?;
                let eager = s.clone_dtoh(&out)?;
                let eager_lse = s.clone_dtoh(&lse)?;
                ensure!(
                    graph == eager && graph_lse[..8] == eager_lse[..8],
                    "ring decode graph/eager differs"
                );
                ensure!(
                    graph[2048..].iter().all(|x| *x == guard)
                        && graph_lse[8..].iter().all(|x| x.to_bits() == 0x7fc00001)
                        && s.clone_dtoh(&scratch)?[bytes..].iter().all(|&x| x == 0xa5),
                    "ring decode output/scratch guard changed"
                );
                let (max_error, rms_error) = errors(
                    &graph[..2048]
                        .iter()
                        .map(|&x| flash_decode_word(x, fp16))
                        .collect::<Vec<_>>(),
                    &expected,
                    false,
                )?;
                let (lse_error, _) = errors(
                    &graph_lse[..8]
                        .iter()
                        .map(|&x| f64::from(x))
                        .collect::<Vec<_>>(),
                    &expected_lse,
                    false,
                )?;
                let passed = max_error <= maximum && rms_error <= rms && lse_error <= lse_max;
                defects += usize::from(!passed);
                println!(
                    "RING_DECODE {} kv={kv} position={p} seed={seed} output_max={max_error:e} output_rms={rms_error:e} lse_max={lse_error:e}",
                    if passed { "PASS" } else { "DEFECT" }
                );
                let mut wrong = vh.clone();
                for head in 0..kv {
                    for slot in 0..512 {
                        for d in 0..256 {
                            wrong[(head * 512 + slot) * 256 + d] =
                                vh[(head * 512 + (slot + 1) % 512) * 256 + d];
                        }
                    }
                }
                s.memcpy_htod(&wrong, &mut v)?;
                captured.launch()?;
                let wrong = s.clone_dtoh(&out)?;
                let (control, _) = errors(
                    &wrong[..2048]
                        .iter()
                        .map(|&x| flash_decode_word(x, fp16))
                        .collect::<Vec<_>>(),
                    &expected,
                    false,
                )?;
                controls += usize::from(control > maximum);
                println!(
                    "RING_DECODE_CONTROL kv={kv} position={p} seed={seed} wrong_v_slot_margin={:e}",
                    control / maximum
                );
                cases += 1;
            }
        }
    }
    println!(
        "RING_DECODE_RESULT cases={cases} defects={defects} detected_controls={controls} frozen_limits=true"
    );
    ensure!(
        cases == 8 && defects == 0 && controls == 8,
        "ring decode numerics/indexing DEFECT"
    );
    Ok(())
}
