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
    let ctx = crate::backend::cuda::cubin::test_context(0)?;
    let s = ctx.new_stream()?;
    let sm = super::super::cubin::capability(&ctx)?;
    let optin = super::super::optin_shared_bytes(&ctx)?;
    let fp16 = sm < 80;
    let word = |x: f32| {
        if fp16 {
            bf16::from_bits(half::f16::from_f32(x).to_bits())
        } else {
            bf16::from_f32(x)
        }
    };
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
    for rows in [1, 31, 32, 33, 65] {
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
                row.iter().all(|v| {
                    let x = if fp16 {
                        half::f16::from_bits(v.to_bits()).to_f32()
                    } else {
                        v.to_f32()
                    };
                    (x - expected).abs() <= 0.033
                }),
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

#[test]
fn d256_dynamic_shared_bytes_fits_turing_and_preserves_ampere_plus() {
    assert_eq!(d256_dynamic_shared_bytes(75), 65_536);
    for sm in [80, 86, 89, 90, 120] {
        assert_eq!(d256_dynamic_shared_bytes(sm), 98_304);
    }
}

#[cfg(feature = "cuda")]
#[test]
fn d256_sm75_all_prefill_modes_are_hmma1688_and_spill_free() -> Result<()> {
    let Some(bytes) = super::super::cubin::bytes("attention_native", 75) else {
        return Ok(());
    };
    let cuobjdump = std::env::var_os("CUDA_HOME")
        .map(|h| std::path::Path::new(&h).join("bin/cuobjdump"))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| std::path::PathBuf::from("cuobjdump"));
    let path = std::env::temp_dir().join(format!(
        "attention-native-d256-sm75-{}.cubin",
        std::process::id()
    ));
    std::fs::write(&path, bytes).context("write attention_native sm_75 cubin")?;
    let sass_out = std::process::Command::new(&cuobjdump)
        .arg("-sass")
        .arg(&path)
        .output()
        .context("cuobjdump -sass")?;
    let res_out = std::process::Command::new(&cuobjdump)
        .arg("-res-usage")
        .arg(&path)
        .output()
        .context("cuobjdump -res-usage")?;
    let _ = std::fs::remove_file(&path);
    ensure!(
        sass_out.status.success(),
        "cuobjdump -sass sm_75 failed: {}",
        String::from_utf8_lossy(&sass_out.stderr)
    );
    ensure!(
        res_out.status.success(),
        "cuobjdump -res-usage sm_75 failed: {}",
        String::from_utf8_lossy(&res_out.stderr)
    );
    let sass = String::from_utf8_lossy(&sass_out.stdout);
    let res = String::from_utf8_lossy(&res_out.stdout);
    let parse_field = |line: &str, key: &str| -> Option<usize> {
        let start = line.find(key)? + key.len();
        let digits: String = line[start..]
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        digits.parse().ok()
    };
    for symbol in [
        "attention_prefill_d256",
        "attention_prefill_d256_bidirectional",
        "attention_prefill_d256_symmetric",
        "attention_prefill_d256_bidirectional_scored",
        "attention_prefill_d256_scored",
        "attention_prefill_d256_blocks",
        "attention_prefill_d256_window",
    ] {
        let marker = format!("Function : {symbol}\n");
        let pos = sass
            .find(&marker)
            .with_context(|| format!("sm_75 missing {symbol}"))?;
        let rest = &sass[pos + marker.len()..];
        let end = rest.find("Function :").unwrap_or(rest.len());
        let body = &rest[..end];
        let res_marker = format!("Function {symbol}:");
        let res_line = res
            .lines()
            .skip_while(|line| !line.contains(&res_marker))
            .nth(1)
            .with_context(|| format!("sm_75 missing res-usage for {symbol}"))?;
        let reg = parse_field(res_line, "REG:")
            .with_context(|| format!("sm_75 {symbol} REG missing in {res_line}"))?;
        let stack = parse_field(res_line, "STACK:")
            .with_context(|| format!("sm_75 {symbol} STACK missing in {res_line}"))?;
        let local = parse_field(res_line, "LOCAL:")
            .with_context(|| format!("sm_75 {symbol} LOCAL missing in {res_line}"))?;
        let ops: Vec<&str> = body
            .split_whitespace()
            .map(|w| w.trim_end_matches(';'))
            .filter(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
            .collect();
        let hmma = ops.iter().filter(|op| op.starts_with("HMMA.1688.")).count();
        let ldsm = ops.iter().filter(|op| op.starts_with("LDSM.")).count();
        let bar = ops.iter().filter(|op| op.starts_with("BAR.")).count();
        let traps = ops.iter().filter(|op| **op == "BPT.TRAP").count();
        let spills = ops
            .iter()
            .filter(|op| {
                **op == "STL" || op.starts_with("STL.") || **op == "LDL" || op.starts_with("LDL.")
            })
            .count();
        println!(
            "ATTN_D256_SM75_SASS {symbol} HMMA1688={hmma} LDSM={ldsm} BAR={bar} TRAP={traps} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
        );
        ensure!(
            hmma >= 512
                && ldsm >= 64
                && bar >= 1
                && (16..=255).contains(&reg)
                && stack == 0
                && local == 0
                && spills == 0,
            "sm_75 {symbol} HMMA1688={hmma} LDSM={ldsm} BAR={bar} TRAP={traps} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn d256_sm75_all_prefill_modes_gpu() -> Result<()> {
    let ctx = crate::backend::cuda::cubin::test_context(0)?;
    let s = ctx.new_stream()?;
    let sm = super::super::cubin::capability(&ctx)?;
    let fp16 = sm < 80;
    let encode = |x: f32| {
        if fp16 {
            bf16::from_bits(half::f16::from_f32(x).to_bits())
        } else {
            bf16::from_f32(x)
        }
    };
    let decode = |v: bf16| {
        if fp16 {
            half::f16::from_bits(v.to_bits()).to_f32()
        } else {
            v.to_f32()
        }
    };
    let d = 256usize;
    let tol = 0.035f32;
    struct RefSpec<'a> {
        q: &'a [bf16],
        k: &'a [bf16],
        v: &'a [bf16],
        rows: usize,
        keys: usize,
        cap: usize,
        hq: usize,
        hkv: usize,
        scale: f32,
    }
    let max_err = |actual: &[bf16], spec: &RefSpec<'_>, visible: &dyn Fn(usize, usize) -> bool| {
        let group = spec.hq / spec.hkv;
        let mut worst = 0.0f32;
        for r in 0..spec.rows {
            for h in 0..spec.hq {
                let kv = h / group;
                let q_row = &spec.q[(r * spec.hq + h) * d..(r * spec.hq + h + 1) * d];
                let mut scores = Vec::with_capacity(spec.keys);
                let mut peak = f64::NEG_INFINITY;
                for pos in 0..spec.keys {
                    if !visible(r, pos) {
                        scores.push(f64::NEG_INFINITY);
                        continue;
                    }
                    let k_row = &spec.k[(kv * spec.cap + pos) * d..(kv * spec.cap + pos + 1) * d];
                    let dot: f64 = q_row
                        .iter()
                        .zip(k_row)
                        .map(|(&qv, &kv_e)| f64::from(decode(qv)) * f64::from(decode(kv_e)))
                        .sum();
                    let sc = dot * f64::from(spec.scale);
                    peak = peak.max(sc);
                    scores.push(sc);
                }
                let mut denom = 0.0f64;
                let mut acc = vec![0.0f64; d];
                for (pos, &sc) in scores.iter().enumerate() {
                    if sc == f64::NEG_INFINITY {
                        continue;
                    }
                    let w = (sc - peak).exp();
                    denom += w;
                    let v_row = &spec.v[(kv * spec.cap + pos) * d..(kv * spec.cap + pos + 1) * d];
                    for (dst, &ve) in acc.iter_mut().zip(v_row) {
                        *dst += w * f64::from(decode(ve));
                    }
                }
                let out_row = &actual[(r * spec.hq + h) * d..(r * spec.hq + h + 1) * d];
                for (&got, &sum) in out_row.iter().zip(&acc) {
                    let expected = (sum / denom) as f32;
                    worst = worst.max((decode(got) - expected).abs());
                }
            }
        }
        worst
    };
    let fill_q = |rows: usize, hq: usize| -> Vec<bf16> {
        let mut q = vec![encode(0.0); rows * hq * d];
        for r in 0..rows {
            for h in 0..hq {
                for c in 0..d {
                    let x = (((r * 7 + h * 13 + c * 17) % 29) as f32 - 14.0) * 0.04;
                    q[(r * hq + h) * d + c] = encode(x);
                }
            }
        }
        q
    };
    let fill_kv = |hkv: usize, cap: usize| -> (Vec<bf16>, Vec<bf16>) {
        let mut k = vec![encode(0.0); hkv * cap * d];
        let mut v = vec![encode(0.0); hkv * cap * d];
        for kv in 0..hkv {
            for pos in 0..cap {
                for c in 0..d {
                    let kv_val = (((kv * 11 + pos * 19 + c * 23) % 31) as f32 - 15.0) * 0.04;
                    let vv_val = (((kv * 5 + pos * 29 + c * 7) % 37) as f32 - 18.0) * 0.06;
                    k[(kv * cap + pos) * d + c] = encode(kv_val);
                    v[(kv * cap + pos) * d + c] = encode(vv_val);
                }
            }
        }
        (k, v)
    };

    // 1. Bidirectional fixed scale (Breeze text_full 4H/1KV/D256).
    let (hq, hkv, cap) = (4usize, 1usize, 130usize);
    let mut flash_bidir = Flash::new(s.clone(), cap, hq, hkv, d)?;
    assert_eq!(flash_bidir.shared, d256_dynamic_shared_bytes(sm));
    let (k_host, v_host) = fill_kv(hkv, cap);
    let k_dev = s.clone_htod(&k_host)?;
    let v_dev = s.clone_htod(&v_host)?;
    for rows in [1usize, 31, 64, 65, 130] {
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
        let spec = RefSpec {
            q: &q_host,
            k: &k_host,
            v: &v_host,
            rows,
            keys: rows,
            cap,
            hq,
            hkv,
            scale: 0.0625,
        };
        let err = max_err(&got, &spec, &|_, _| true);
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
        let spec = RefSpec {
            q: &q_host,
            k: &k_sym,
            v: &v_sym,
            rows,
            keys: rows,
            cap,
            hq,
            hkv,
            scale: 0.0625,
        };
        let err = max_err(&got, &spec, &|r, pos| {
            pos >= r.saturating_sub(wl) && pos <= r + wr
        });
        ensure!(
            err <= tol,
            "d256 symmetric ({wl},{wr}) rows={rows} err={err}"
        );
        if check_control {
            let wrong_err = max_err(&got, &spec, &|r, pos| {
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
    for rows in [31usize, 65] {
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
            let spec = RefSpec {
                q: &q2_host,
                k: &k2_host,
                v: &v2_host,
                rows,
                keys,
                cap: cap2,
                hq: hq2,
                hkv: hkv2,
                scale: scale2,
            };
            let err = max_err(&got, &spec, &|r, pos| !causal || pos <= start + r);
            ensure!(
                err <= tol,
                "d256 scored causal={causal} rows={rows} err={err}"
            );
        }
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
    for rows in [31usize, 65] {
        let q2_host = fill_q(rows, hq2);
        let q2_dev = s.clone_htod(&q2_host)?;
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
        let spec = RefSpec {
            q: &q2_host,
            k: &k2_host,
            v: &v2_host,
            rows,
            keys: start2 + rows,
            cap: cap2,
            hq: hq2,
            hkv: hkv2,
            scale: scale2,
        };
        let err = max_err(&got, &spec, &|r, pos| {
            let q_pos = start2 + r;
            pos >= q_pos.saturating_sub(wl_causal) && pos <= q_pos
        });
        ensure!(err <= tol, "d256 window rows={rows} err={err}");
    }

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
    let spec_blk = RefSpec {
        q: &q_blk,
        k: &k_blk,
        v: &v_blk,
        rows: rows_b,
        keys: keys_b,
        cap: cap2,
        hq: hq2,
        hkv: hkv2,
        scale: scale2,
    };
    let err_blk = max_err(&got_blk, &spec_blk, &|r, pos| {
        let lo = r.saturating_sub(wl_b);
        let hi = (r + 1)
            .max((bounds[(origin_b + r) * 2 + 1] as usize).saturating_sub(origin_b))
            .min(keys_b);
        pos >= lo && pos < hi
    });
    ensure!(err_blk <= tol, "d256 blocks err={err_blk}");
    let wrong_blk = max_err(&got_blk, &spec_blk, &|r, pos| {
        let lo = r.saturating_sub(wl_b);
        pos >= lo && pos <= r
    });
    ensure!(
        wrong_blk > tol,
        "d256 blocks negative control did not fire: err={wrong_blk}"
    );
    Ok(())
}

#[test]
#[ignore = "GPU lease; shared window and explicit score dispatch"]
fn score_window_binding_gpu() -> Result<()> {
    let ctx = crate::backend::cuda::cubin::test_context(0)?;
    #[cfg(feature = "cuda")]
    unsafe {
        ctx.disable_event_tracking();
    }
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
                bf16::from_f32(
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
        let expected = uniform_reference(&case, &values);
        ensure!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| (a.to_f64() - b).abs() <= 0.0078125),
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
            for start in [3usize, 109, 511, 512, 513, 519, 701] {
                stream.memcpy_htod(&[start as i32], &mut position)?;
                graph.launch()?;
                let actual = stream.clone_dtoh(&b.out)?;
                let mut dynamic = case.clone();
                dynamic.start = start.min(limit);
                dynamic.keys = dynamic.start + case.rows;
                let expected = uniform_reference(&dynamic, &values);
                ensure!(
                    actual
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| (a.to_f64() - b).abs() <= 0.0078125),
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
        let expected = uniform_reference(&dynamic, &values);
        ensure!(
            stale
                .iter()
                .zip(&expected)
                .any(|(a, b)| (a.to_f64() - b).abs() > 0.0078125),
            "omitted device-position control was not detected D={d}"
        );
        println!(
            "PASS score_window_binding D={d} heads={hq} kv_heads={hkv} window={window:?} rows=3 device_positions=3,109,511,512,513,519,701 limits=637,512 graph_eager=true stale_position_rejected=true"
        );
    }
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
                    q[row * case.pitch + head * case.d] = bf16::ONE;
                }
            }
            let mut k = vec![bf16::ZERO; case.hkv * case.capacity * case.d];
            let mut v = k.clone();
            for head in 0..case.hkv {
                let last = (head * case.capacity + keys - 1) * case.d;
                k[last] = bf16::ONE;
                v[last..last + case.d].fill(bf16::ONE);
            }
            let mut buffers = Buffers {
                q: stream.clone_htod(&q)?,
                k: stream.clone_htod(&k)?,
                v: stream.clone_htod(&v)?,
                out: stream.alloc_zeros(rows * case.hq * case.d)?,
            };
            let probability = 1.0f64 / (1.0 + (keys - 1) as f64 * (-f64::from(scale)).exp());
            let expected = bf16::from_f64(probability);
            for relative in [-0.0001, 0.0001] {
                ensure!(
                    bf16::from_f64(probability * (1.0 + relative)) == expected,
                    "score fixture is too close to a BF16 rounding boundary"
                );
            }
            let mut op = case.binding(&stream)?;
            case.run(&mut op, &mut buffers)?;
            let actual = stream.clone_dtoh(&buffers.out)?;
            ensure!(
                actual.iter().all(|&value| value == expected),
                "{mode} score binding differs rows={rows} keys={keys} scale={scale}"
            );
            println!(
                "PASS {mode}_score_binding D=256 heads=24 kv_heads=4 rows={rows} keys={keys} scale={scale} output_bits={} expected_bits={} relative_rounding_margin=0.0001",
                actual[0].to_bits(),
                expected.to_bits()
            );
        }
    }
    ring_decode_cases(&ctx, &stream)?;
    Ok(())
}

fn ring_decode_cases(
    ctx: &Arc<crate::backend::gpu::CudaContext>,
    s: &Arc<CudaStream>,
) -> Result<()> {
    use super::super::contracts::{Scratch, TensorMut, view};
    use super::super::decode::{RingDecode, RingDecodeInput};
    use crate::backend::gpu::DevicePtr;
    for (heads, kv) in [(1, 1), (16384, 16384)] {
        ensure!(
            RingDecode::new(ctx, heads, kv, 512, 1.0).is_err(),
            "ring decode accepted invalid partial/KV offsets heads={heads} kv={kv}"
        );
    }
    let limits: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/attention_reference.json"
    ))?;
    let bound = &limits["limits"]["e256-unit"];
    let maximum = bound["output_max"]
        .as_f64()
        .context("output bound missing")?;
    let rms = bound["output_rms"].as_f64().context("RMS bound missing")?;
    let lse_max = bound["lse_max"].as_f64().context("LSE bound missing")?;
    let (mut cases, mut defects, mut controls) = (0, 0, 0);
    for kv in [1usize, 2] {
        let op = RingDecode::new(ctx, 8, kv as u32, 512, 1.0)?;
        let bytes = RingDecode::workspace(8, 512)?;
        let mut scratch = s.clone_htod(&vec![0xa5u8; bytes + 256])?;
        let mut position = s.clone_htod(&[0i32])?;
        let qh: Vec<_> = (0..8 * 256)
            .map(|i| {
                bf16::from_f32(if i % 256 == 0 {
                    1.0 + (i / 256) as f32 / 16.0
                } else {
                    ((i * 31 % 1009) as f32 - 504.0) / 32768.0
                })
            })
            .collect();
        let q = s.clone_htod(&qh)?;
        let mut k = s.clone_htod(&vec![bf16::from_f32(-32.0); kv * 512 * 256 + 32])?;
        let mut v = s.clone_htod(&vec![bf16::from_f32(-32.0); kv * 512 * 256 + 32])?;
        let out = s.clone_htod(&vec![bf16::from_f32(-32.0); 8 * 256 + 32])?;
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
        for seed in [47usize, 71] {
            for p in [0usize, 1, 511, 512, 513, 1024, 8192] {
                let length = (p + 1).min(512);
                let first = p + 1 - length;
                let mut kh = vec![bf16::from_f32(-32.0); k.len()];
                let mut vh = vec![bf16::from_f32(-32.0); v.len()];
                for head in 0..kv {
                    for key in first..=p {
                        let base =
                            ((key * 37 + head * 13 + seed) % 1009) as f32 / 128.0 - 504.0 / 128.0;
                        for d in 0..256 {
                            let offset = (head * 512 + key % 512) * 256 + d;
                            kh[offset] = bf16::from_f32(if d == 0 {
                                base
                            } else {
                                ((key * 256 + d * 41 + head * 7) % 1013) as f32 / 32768.0
                                    - 506.0 / 32768.0
                            });
                            vh[offset] = bf16::from_f32(
                                base / 8.0
                                    + ((key * 256 + d * 43 + head * 11) % 1019) as f32 / 8192.0
                                    - 509.0 / 8192.0,
                            );
                        }
                    }
                }
                let mut expected = vec![0f64; 8 * 256];
                let mut expected_lse = Vec::new();
                for head in 0..8 {
                    let kv_head = head / (8 / kv);
                    let scores: Vec<_> = (first..=p)
                        .map(|key| {
                            (0..256)
                                .map(|d| {
                                    qh[head * 256 + d].to_f64()
                                        * kh[(kv_head * 512 + key % 512) * 256 + d].to_f64()
                                })
                                .sum::<f64>()
                        })
                        .collect();
                    let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let weights: Vec<_> = scores.iter().map(|x| (x - peak).exp()).collect();
                    let denominator: f64 = weights.iter().sum();
                    expected_lse.push(peak + denominator.ln());
                    for (key, weight) in (first..=p).zip(weights) {
                        for d in 0..256 {
                            expected[head * 256 + d] += weight / denominator
                                * vh[(kv_head * 512 + key % 512) * 256 + d].to_f64();
                        }
                    }
                }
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
                    graph[2048..].iter().all(|x| *x == bf16::from_f32(-32.0))
                        && graph_lse[8..].iter().all(|x| x.to_bits() == 0x7fc00001)
                        && s.clone_dtoh(&scratch)?[bytes..].iter().all(|&x| x == 0xa5),
                    "ring decode output/scratch guard changed"
                );
                let (max_error, rms_error) = errors(
                    &graph[..2048].iter().map(|x| x.to_f64()).collect::<Vec<_>>(),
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
                    &wrong[..2048].iter().map(|x| x.to_f64()).collect::<Vec<_>>(),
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
        cases == 28 && defects == 0 && controls == 28,
        "ring decode numerics/indexing DEFECT"
    );
    Ok(())
}
