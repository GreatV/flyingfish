use super::*;

#[test]
fn symmetric_window_radii_change_boundary_keys() {
    assert_eq!(window_radii(512), (255, 256));
    assert_eq!(window_radii(1), (0, 0));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU lease; relative_window_attention_d128 equivalence"]
fn relative_window_attention_d128_warp_softmax_gpu() -> Result<()> {
    let ctx = crate::backend::gpu::cubin::test_context(0)?;
    unsafe {
        ctx.disable_event_tracking();
    }
    let s = ctx.new_stream()?;
    let func = crate::backend::gpu::cubin::module(&ctx, "attention")?
        .load_function("relative_window_attention_d128")?;
    let (max_lim, rms_lim) = (2.5e-2f64, 4.0e-3f64);
    let pat = |n: usize, seed: usize| -> Vec<bf16> {
        (0..n)
            .map(|i| {
                let v = ((i * 29 + seed * 47 + 13) % 1009) as i32 - 504;
                bf16::from_f32(v as f32 / 512.0)
            })
            .collect()
    };
    for &(rows, heads, chunk, left, invalid) in &[
        (19u32, 4u32, 12u32, 13u32, -1.0e9f32),
        (35u32, 4u32, 16u32, 17u32, f32::NEG_INFINITY),
    ] {
        let context = chunk + left - 1;
        let rel_rows = context / 2 + 1;
        let hidden = (heads * 128) as usize;
        let (q_scale, k_scale, cap) = (0.125f32, 0.70710677f32, 50.0f32);
        let qh = pat(rows as usize * hidden, 17 + context as usize);
        let kh = pat(rows as usize * hidden, 31 + context as usize);
        let vh = pat(rows as usize * hidden, 59 + context as usize);
        let rh = pat(rel_rows as usize * hidden, 71 + context as usize);
        let dh = pat(128, 97);
        let mh: Vec<u8> = (0..rows as usize).map(|r| u8::from(r % 7 != 5)).collect();
        let qd = s.clone_htod(&qh)?;
        let kd = s.clone_htod(&kh)?;
        let vd = s.clone_htod(&vh)?;
        let rd = s.clone_htod(&rh)?;
        let dd = s.clone_htod(&dh)?;
        let md = s.clone_htod(&mh)?;
        let mut od = s.alloc_zeros::<bf16>(rows as usize * hidden)?;
        unsafe {
            s.launch_builder(&func)
                .arg(&qd)
                .arg(&kd)
                .arg(&vd)
                .arg(&rd)
                .arg(&dd)
                .arg(&md)
                .arg(&mut od)
                .arg(&rows)
                .arg(&heads)
                .arg(&chunk)
                .arg(&left)
                .arg(&q_scale)
                .arg(&k_scale)
                .arg(&cap)
                .arg(&invalid)
                .launch(LaunchConfig {
                    grid_dim: (rows, heads, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        let got: Vec<f64> = s.clone_dtoh(&od)?.iter().map(|x| x.to_f64()).collect();
        let mut want = vec![0.0f64; rows as usize * hidden];
        for r in 0..rows as usize {
            let first = ((r / chunk as usize) * chunk as usize) as isize - left as isize + 1;
            for h in 0..heads as usize {
                let mut logits = Vec::with_capacity(context as usize);
                let mut peak = f64::NEG_INFINITY;
                for c in 0..context as usize {
                    let key = first + c as isize;
                    let lag = r as isize - key;
                    let valid = key >= 0
                        && key < rows as isize
                        && mh[key as usize] != 0
                        && lag >= 0
                        && lag < left as isize - 1;
                    let logit = if valid {
                        let rel_row = (rel_rows as isize - 1 - lag) as usize;
                        let mut content = 0.0f64;
                        let mut position = 0.0f64;
                        for d in 0..128 {
                            let qv = qh[r * hidden + h * 128 + d].to_f64()
                                * f64::from(q_scale)
                                * dh[d].to_f64();
                            let kv = kh[key as usize * hidden + h * 128 + d].to_f64()
                                * f64::from(k_scale);
                            let rv = rh[rel_row * hidden + h * 128 + d].to_f64();
                            content += qv * kv;
                            position += qv * rv;
                        }
                        f64::from(cap) * ((content + position) / f64::from(cap)).tanh()
                    } else {
                        f64::from(invalid)
                    };
                    peak = peak.max(logit);
                    logits.push(logit);
                }
                let probs: Vec<f64> = logits.iter().map(|&x| (x - peak).exp()).collect();
                let sum: f64 = probs.iter().sum();
                for d in 0..128 {
                    let mut acc = 0.0f64;
                    for (c, &p) in probs.iter().enumerate() {
                        let key = first + c as isize;
                        if key >= 0 && key < rows as isize {
                            acc += (p / sum) * vh[key as usize * hidden + h * 128 + d].to_f64();
                        }
                    }
                    want[r * hidden + h * 128 + d] = acc;
                }
            }
        }
        let (m, r) = errors(&got, &want, false)?;
        println!("REL_WIN_GPU context={context} rows={rows} max={m:e} rms={r:e}");
        ensure!(
            m <= max_lim && r <= rms_lim,
            "DEFECT rel-window context={context} max={m:e} rms={r:e}"
        );
        // Negative control: negate and rotate relative table rows and verify error exceeds tolerance.
        let mut bad_rel: Vec<bf16> = rh
            .iter()
            .map(|x| bf16::from_f32(-x.to_f32() * 4.0))
            .collect();
        bad_rel.rotate_left(hidden);
        let bad_rd = s.clone_htod(&bad_rel)?;
        unsafe {
            s.launch_builder(&func)
                .arg(&qd)
                .arg(&kd)
                .arg(&vd)
                .arg(&bad_rd)
                .arg(&dd)
                .arg(&md)
                .arg(&mut od)
                .arg(&rows)
                .arg(&heads)
                .arg(&chunk)
                .arg(&left)
                .arg(&q_scale)
                .arg(&k_scale)
                .arg(&cap)
                .arg(&invalid)
                .launch(LaunchConfig {
                    grid_dim: (rows, heads, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        let wrong: Vec<f64> = s.clone_dtoh(&od)?.iter().map(|x| x.to_f64()).collect();
        let (wm, _) = errors(&wrong, &want, false)?;
        ensure!(
            wm > max_lim,
            "RUNNER_FAIL rel-window relative-shift control did not fail: wm={wm:e}"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn attention_native_cubin_sass_and_occupancy() -> Result<()> {
    use crate::test_support::sass::{
        dump_cubin, function_resources, function_resources_full, function_sass, sass_ops,
        spill_count,
    };
    assert_eq!(sm80_164k_plan(80, 512, 166_912), Some((64, 131_072, 256)));
    assert_eq!(sm80_164k_plan(80, 256, 166_912), Some((128, 131_072, 256)));
    assert_eq!(sm80_164k_plan(80, 128, 166_912), None);
    assert_eq!(sm80_164k_plan(80, 512, 101_376), None);
    for sm in [75, 86, 89, 90, 120] {
        assert_eq!(sm80_164k_plan(sm, 512, 232_448), None);
    }
    let active_ctas = |sm: u32, regs: usize, dyn_smem: usize, static_smem: usize| -> usize {
        let reg_per_warp = (regs * 32).div_ceil(256) * 256;
        let ctas_reg = 16_384 / reg_per_warp;
        let sm_smem = if sm == 80 { 167_936 } else { 102_400 };
        let smem_cta = (dyn_smem + static_smem).div_ceil(1024) * 1024;
        let ctas_smem = sm_smem / smem_cta;
        let max_ctas = if sm == 80 { 16 } else { 12 };
        ctas_reg.min(ctas_smem).min(max_ctas)
    };
    let pipe_specs: [(&str, usize, usize, usize, usize, usize); 14] = [
        (
            "attention_prefill_d64_bidirectional_windows_single_pv_q128",
            256,
            80,
            32_768,
            255,
            255,
        ),
        (
            "attention_prefill_d128_bidirectional_single_pv",
            256,
            144,
            49_152,
            168,
            255,
        ),
        ("attention_prefill_d128", 384, 144, 49_152, 168, 255),
        (
            "attention_prefill_d128_bidirectional",
            384,
            144,
            49_152,
            168,
            255,
        ),
        ("attention_prefill_d128_prefix", 384, 144, 49_152, 168, 255),
        ("attention_prefill_d128_window", 384, 144, 49_152, 168, 255),
        (
            "attention_prefill_d72_bidirectional",
            384,
            144,
            49_152,
            168,
            255,
        ),
        ("attention_prefill_d256", 512, 288, 98_304, 255, 250),
        (
            "attention_prefill_d256_bidirectional",
            512,
            288,
            98_304,
            255,
            250,
        ),
        (
            "attention_prefill_d256_symmetric",
            512,
            288,
            98_304,
            255,
            250,
        ),
        ("attention_prefill_d256_scored", 512, 288, 98_304, 255, 250),
        (
            "attention_prefill_d256_bidirectional_scored",
            512,
            288,
            98_304,
            255,
            250,
        ),
        ("attention_prefill_d256_window", 512, 288, 98_304, 255, 250),
        ("attention_prefill_d256_blocks", 512, 288, 98_304, 255, 250),
    ];
    let sm80_syms = [
        "attention_prefill_d512_sm80",
        "attention_prefill_d512_bidirectional_sm80",
        "attention_prefill_d256_sm80",
        "attention_prefill_d256_bidirectional_sm80",
        "attention_prefill_d256_scored_sm80",
        "attention_prefill_d256_bidirectional_scored_sm80",
        "attention_prefill_d256_window_sm80",
        "attention_prefill_d256_symmetric_sm80",
        "attention_prefill_d256_blocks_sm80",
    ];
    let arches = crate::backend::gpu::cubin::arches();
    ensure!(!arches.is_empty(), "attention_native cubin missing");
    for &sm in arches {
        let bytes = crate::backend::gpu::cubin::bytes("attention_native", sm)
            .with_context(|| format!("attention_native cubin sm_{sm}"))?;
        ensure!(&bytes[..4] == b"\x7fELF", "sm_{sm} cubin is not ELF");
        let (sass, res) = dump_cubin(&format!("attn-native-sm{sm}"), bytes)?;
        if sm == 75 {
            for (symbol, min_hmma, min_ldsm, min_bar, max_reg) in [
                (
                    "attention_prefill_d64_bidirectional",
                    192usize,
                    32usize,
                    1usize,
                    255u32,
                ),
                ("attention_prefill_d72_bidirectional", 384, 64, 1, 255),
                ("attention_prefill_d128_prefix", 384, 64, 1, 255),
                ("attention_prefill_d256", 512, 64, 1, 255),
                ("attention_prefill_d256_bidirectional", 512, 64, 1, 255),
                ("attention_prefill_d256_symmetric", 512, 64, 1, 255),
                (
                    "attention_prefill_d256_bidirectional_scored",
                    512,
                    64,
                    1,
                    255,
                ),
                ("attention_prefill_d256_scored", 512, 64, 1, 255),
                ("attention_prefill_d256_blocks", 512, 64, 1, 255),
                ("attention_prefill_d256_window", 512, 64, 1, 255),
                ("attention_prefill_d512", 128, 40, 1, 255),
                ("attention_prefill_d512_bidirectional", 128, 40, 1, 255),
                ("attention_partial_d512", 128, 40, 1, 255),
                ("attention_merge_d512", 0, 0, 0, 128),
            ] {
                let body = function_sass(&sass, symbol)
                    .with_context(|| format!("sm_75 missing {symbol}"))?;
                let (reg, stack, local) = function_resources(&res, symbol)?;
                let ops = sass_ops(body);
                let hmma = ops.iter().filter(|op| op.starts_with("HMMA.1688.")).count();
                let ldsm = ops.iter().filter(|op| op.starts_with("LDSM.")).count();
                let bar = ops.iter().filter(|op| op.starts_with("BAR.")).count();
                let spills = spill_count(&ops);
                ensure!(
                    hmma >= min_hmma
                        && ldsm >= min_ldsm
                        && bar >= min_bar
                        && (16..=max_reg).contains(&reg)
                        && stack == 0
                        && local == 0
                        && spills == 0,
                    "sm_75 {symbol} HMMA1688={hmma} LDSM={ldsm} BAR={bar} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
                );
            }
        }
        if matches!(sm, 80 | 86 | 120 | 121) {
            for (symbol, exp_hmma, exp_ldsm, dyn_smem, max_reg_80, max_reg_120) in pipe_specs {
                if (sm == 86 && symbol != "attention_prefill_d128_bidirectional_single_pv")
                    || (sm == 80 && dyn_smem == 98_304)
                {
                    continue;
                }
                let body = function_sass(&sass, symbol)
                    .with_context(|| format!("sm_{sm} missing {symbol}"))?;
                let (reg, stack, local, shared) = function_resources_full(&res, symbol)?;
                let ops = sass_ops(body);
                let hmma = ops
                    .iter()
                    .filter(|op| op.starts_with("HMMA.16816."))
                    .count();
                let ldsm = ops.iter().filter(|op| op.starts_with("LDSM.")).count();
                let exp_ldsm = if matches!(sm, 120 | 121) && symbol == IMAGE_D128_SINGLE_PV {
                    136
                } else {
                    exp_ldsm
                };
                let spills = spill_count(&ops);
                let ctas = active_ctas(sm, reg as usize, dyn_smem, shared as usize);
                let max_reg = if sm == 80 || sm == 86 {
                    max_reg_80
                } else {
                    max_reg_120
                };
                let min_ctas = if dyn_smem == 98_304 {
                    1
                } else if sm == 80 && dyn_smem == 49_152 {
                    3
                } else {
                    2
                };
                ensure!(
                    hmma == exp_hmma
                        && ldsm == exp_ldsm
                        && stack == 0
                        && local == 0
                        && spills == 0
                        && reg as usize <= max_reg
                        && ctas >= min_ctas,
                    "sm_{sm} {symbol} REG={reg} CTAS={ctas} HMMA={hmma} LDSM={ldsm} STACK={stack} LOCAL={local} SPILLS={spills}"
                );
            }
        }
        let q128_sym = crate::backend::gpu::ops::attention::flash::IMAGE_D128_SINGLE_PV_Q128;
        let q128_found = function_sass(&sass, q128_sym);
        if sm == 80 {
            let body = q128_found.with_context(|| format!("sm_80 missing {q128_sym}"))?;
            let (reg, stack, local) = function_resources(&res, q128_sym)?;
            let ops = sass_ops(body);
            let hmma = ops
                .iter()
                .filter(|op| op.starts_with("HMMA.16816."))
                .count();
            let ldsm_m88 = ops
                .iter()
                .filter(|op| op.starts_with("LDSM.16.M88.4"))
                .count();
            let ldsm_mt88 = ops
                .iter()
                .filter(|op| op.starts_with("LDSM.16.MT88.4"))
                .count();
            let spills = spill_count(&ops);
            ensure!(
                hmma >= 256
                    && ldsm_m88 >= 48
                    && ldsm_mt88 >= 32
                    && reg <= 255
                    && stack == 0
                    && local == 0
                    && spills == 0,
                "sm_80 {q128_sym} HMMA={hmma} LDSM_M88={ldsm_m88} LDSM_MT88={ldsm_mt88} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
            );
            for removed in [
                "attention_prefill_d128_sm80",
                "attention_prefill_d128_bidirectional_sm80",
                "attention_prefill_d128_bidirectional_single_pv_sm80",
                "attention_prefill_d128_prefix_sm80",
                "attention_prefill_d128_window_sm80",
            ] {
                ensure!(
                    !res.contains(&format!("Function {removed}:")),
                    "{removed} should not be compiled in sm_80 cubin"
                );
            }
            for sym in sm80_syms {
                let (reg, stack, local) = function_resources(&res, sym)?;
                let body = function_sass(&sass, sym)
                    .with_context(|| format!("{sym} missing from sm_80 SASS"))?;
                let ops = sass_ops(body);
                let hmma = ops
                    .iter()
                    .filter(|o| o.starts_with("HMMA.16816.F32.BF16"))
                    .count();
                let ldgsts = ops.iter().filter(|o| o.starts_with("LDGSTS.")).count();
                let ldsm = ops.iter().filter(|o| o.starts_with("LDSM.")).count();
                let spills = spill_count(&ops);
                ensure!(
                    reg <= 255
                        && stack == 0
                        && local == 0
                        && spills == 0
                        && hmma > 0
                        && ldgsts > 0
                        && ldsm > 0,
                    "{sym} failed sm_80 SASS/resource gate"
                );
            }
        } else {
            ensure!(
                q128_found.is_none(),
                "sm_{sm} unexpectedly contains {q128_sym}"
            );
            if sm == 89 {
                for sym in sm80_syms {
                    ensure!(
                        !res.contains(&format!("Function {sym}:")),
                        "{sym} leaked into sm_89 cubin"
                    );
                }
            }
        }
        let rows_sym = "attention_prefill_d128_bidirectional_rows";
        let (reg, stack, local) = function_resources(&res, rows_sym)?;
        let body = function_sass(&sass, rows_sym)
            .with_context(|| format!("sm_{sm} missing SASS for {rows_sym}"))?;
        let ops = sass_ops(body);
        let hmma = ops.iter().filter(|op| op.starts_with("HMMA.")).count();
        let spills = spill_count(&ops);
        let max_reg = if sm == 80 { 168 } else { 255 };
        ensure!(
            hmma > 0 && reg <= max_reg && stack == 0 && local == 0 && spills == 0,
            "sm_{sm} {rows_sym} HMMA={hmma} REG={reg} (max {max_reg}) STACK={stack} LOCAL={local} SPILLS={spills}"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU lease; D128 residual and D256 pipelined equivalence"]
fn d128_res_and_d256_pipelined_gpu() -> Result<()> {
    let ctx = crate::backend::gpu::cubin::test_context(0)?;
    unsafe {
        ctx.disable_event_tracking();
    }
    let stream = ctx.new_stream()?;
    let sm = crate::backend::gpu::cubin::capability(&ctx)?;
    if sm < 80 {
        return Ok(());
    }
    let (out_max_lim, out_rms_lim, lse_max_lim) = (3.0e-2f64, 4.0e-3f64, 2.0e-2f64);
    let cases = [
        ("d128-causal", 128, 8, 2, "causal", 73, 17, 90, 0, None),
        (
            "d128-bidir",
            128,
            8,
            2,
            "bidirectional",
            73,
            0,
            137,
            0,
            None,
        ),
        ("d128-prefix", 128, 8, 2, "prefix", 73, 0, 137, 64, None),
        ("d128-window", 128, 32, 4, "window", 73, 17, 90, 31, None),
        (
            "d72-bidir",
            72,
            8,
            8,
            "bidirectional",
            73,
            0,
            137,
            0,
            Some(1.0 / 72.0f32.sqrt()),
        ),
        ("d256-causal", 256, 8, 2, "causal", 73, 17, 90, 0, None),
        (
            "d256-bidir",
            256,
            8,
            2,
            "bidirectional",
            73,
            0,
            137,
            0,
            None,
        ),
        (
            "d256-scored",
            256,
            8,
            2,
            "causal",
            73,
            17,
            90,
            0,
            Some(0.1f32),
        ),
        (
            "d256-bidir-scored",
            256,
            8,
            2,
            "bidirectional",
            73,
            0,
            137,
            0,
            Some(0.1f32),
        ),
        (
            "d256-window",
            256,
            8,
            2,
            "window",
            73,
            17,
            90,
            31,
            Some(0.1f32),
        ),
        (
            "d256-symmetric",
            256,
            8,
            2,
            "symmetric",
            73,
            0,
            137,
            31,
            Some(0.1f32),
        ),
    ];
    for (name, d, hq, hkv, mode, rows, start, keys, extent, scale) in cases {
        let capacity = keys + 16;
        let case = Case {
            name: name.into(),
            d,
            hq,
            hkv,
            mode: mode.into(),
            seed: 53,
            rows,
            start,
            keys,
            extent,
            capacity,
            pitch: hq * d + 32,
            scale,
        };
        let mut buffers = case.buffers(&stream)?;
        let mut op = case.binding(&stream)?;
        case.run(&mut op, &mut buffers)?;
        let out_host = stream.clone_dtoh(&buffers.out)?;
        let lse_host = stream.clone_dtoh(&op.lse)?;
        let q_host = stream.clone_dtoh(&buffers.q)?;
        let k_host = stream.clone_dtoh(&buffers.k)?;
        let v_host = stream.clone_dtoh(&buffers.v)?;
        let fp16 = crate::backend::gpu::device_info(stream.context())?
            .arch
            .fp16_stored_half();
        let (ref_out, ref_lse) = case_f64_oracle(&case, &q_host, &k_host, &v_host, fp16);
        let actual: Vec<f64> = out_host[..rows * hq * d]
            .iter()
            .map(|v| flash_decode_word(*v, fp16))
            .collect();
        let lse_ref = &lse_host;
        let actual_lse: Vec<f64> = (0..rows)
            .flat_map(|r| (0..hq).map(move |h| f64::from(lse_ref[h * rows + r])))
            .collect();
        let (out_max, out_rms) = errors(&actual, &ref_out, true)?;
        let (lse_max, _) = errors(&actual_lse, &ref_lse, true)?;
        println!(
            "ATTN_PIPE_GPU name={name} out_max={out_max:e} out_rms={out_rms:e} lse_max={lse_max:e}"
        );
        ensure!(
            out_max <= out_max_lim && out_rms <= out_rms_lim && lse_max <= lse_max_lim,
            "DEFECT {name} out_max={out_max:e} out_rms={out_rms:e} lse_max={lse_max:e}"
        );
        if matches!(name, "d128-causal" | "d256-causal") {
            let mut shifted_q = q_host.clone();
            shifted_q.rotate_left(case.pitch);
            stream.memcpy_htod(&shifted_q, &mut buffers.q)?;
            case.run(&mut op, &mut buffers)?;
            let wrong: Vec<f64> = stream.clone_dtoh(&buffers.out)?[..rows * hq * d]
                .iter()
                .map(|v| v.to_f64())
                .collect();
            let (wrong_max, _) = errors(&wrong, &ref_out, true)?;
            ensure!(
                wrong_max > out_max_lim,
                "RUNNER_FAIL Q-shift control did not fail for {name}: wrong_max={wrong_max:e}"
            );
        }
    }
    // D256 image-blocks mode (MODE == 5).
    let (d, hq, hkv, rows, keys, window, scale) = (256, 8, 2, 73, 137, 31, 0.1f32);
    let capacity = keys + 16;
    let case = Case {
        name: "d256-blocks".into(),
        d,
        hq,
        hkv,
        mode: "window".into(),
        seed: 59,
        rows,
        start: 0,
        keys,
        extent: window,
        capacity,
        pitch: hq * d + 32,
        scale: Some(scale),
    };
    let mut blocks_host = Vec::with_capacity(keys * 2);
    for q in 0..keys {
        if (64..96).contains(&q) {
            blocks_host.push(64u32);
            blocks_host.push(96u32);
        } else {
            blocks_host.push(q as u32);
            blocks_host.push(q as u32 + 1);
        }
    }
    let blocks_dev = stream.clone_htod(&blocks_host)?;
    let mut buffers = case.buffers(&stream)?;
    let mut op = case.binding(&stream)?;
    op.run_masked(Query {
        q: &buffers.q,
        q_row_stride: case.pitch,
        k: &buffers.k,
        v: &buffers.v,
        out: &mut buffers.out,
        shape: Shape {
            rows,
            start: 0,
            q_heads: hq,
            kv_heads: hkv,
            capacity,
            head_dim: d,
            causal: true,
            window_left: Some(window),
        },
        keys,
        prefix: None,
        image_blocks: Some((&blocks_dev, 0)),
    })?;
    let out_host = stream.clone_dtoh(&buffers.out)?;
    let q_host = stream.clone_dtoh(&buffers.q)?;
    let k_host = stream.clone_dtoh(&buffers.k)?;
    let v_host = stream.clone_dtoh(&buffers.v)?;
    let (ref_out, _) = flash_f64_oracle(
        &FlashOracle {
            q: &q_host,
            k: &k_host,
            v: &v_host,
            rows,
            keys,
            capacity,
            q_pitch: case.pitch,
            hq,
            hkv,
            d,
            scale: f64::from(scale),
            fp16: false,
        },
        |row, key| {
            let lo = row.saturating_sub(window);
            let hi = (row + 1).max(blocks_host[row * 2 + 1] as usize).min(keys);
            key >= lo && key < hi
        },
    );
    let actual: Vec<f64> = out_host[..rows * hq * d]
        .iter()
        .map(|v| v.to_f64())
        .collect();
    let (out_max, out_rms) = errors(&actual, &ref_out, true)?;
    println!("ATTN_PIPE_GPU name=d256-blocks out_max={out_max:e} out_rms={out_rms:e}");
    ensure!(
        out_max <= out_max_lim && out_rms <= out_rms_lim,
        "DEFECT d256-blocks out_max={out_max:e} out_rms={out_rms:e}"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU lease; sm80/sm12x D64 video VAE q128 window equivalence and FP64 oracle"]
fn vae_d64_q128_windows_gpu() -> Result<()> {
    let ctx = crate::backend::gpu::cubin::test_context(0)?;
    unsafe {
        ctx.disable_event_tracking();
    }
    let stream = ctx.new_stream()?;
    let sm = crate::backend::gpu::cubin::capability(&ctx)?;
    ensure!(
        matches!(sm, 80 | 120 | 121),
        "vae_d64_q128_windows_gpu requires sm_80 or sm_12x (got sm_{sm})"
    );
    let (lim_max, lim_rms, lim_lse) = (3.0e-2f64, 4.0e-3f64, 2.0e-2f64);
    let sentinel = bf16::from_f32(-123.5);
    let width = 32 * 64;
    let shapes: [(&str, &[usize], bool); 3] = [
        ("boundary-64", &[64, 64], false),
        ("video-b3", &[1797, 1797, 1797], false),
        ("oracle-65-129", &[65, 129], true),
    ];
    let mut controls = 0usize;
    for (name, lengths, check_f64) in shapes {
        let rows: usize = lengths.iter().sum();
        let case = Case {
            name: name.into(),
            d: 64,
            hq: 32,
            hkv: 32,
            mode: "bidirectional".into(),
            seed: 53,
            rows,
            start: 0,
            keys: rows,
            extent: 0,
            capacity: rows,
            pitch: width + 8,
            scale: Some(0.125),
        };
        let mut q = vec![sentinel; rows * case.pitch];
        let mut k = vec![sentinel; rows * width];
        let mut v = k.clone();
        let mut offsets = vec![0u32];
        for (tile, &length) in lengths.iter().enumerate() {
            let first = *offsets.last().context("offsets empty")? as usize;
            for row in first..first + length {
                for head in 0..32 {
                    for col in 0..64 {
                        let position = row + tile * 269;
                        q[row * case.pitch + head * 64 + col] =
                            case.extended_value(position, head, col, b'q');
                        k[(head * rows + row) * 64 + col] =
                            case.extended_value(position, head, col, b'k');
                        v[(head * rows + row) * 64 + col] = bf16::from_f32(
                            case.extended_value(position, head, col, b'v').to_f32()
                                + tile as f32 * 0.25,
                        );
                    }
                }
            }
            offsets.push(u32::try_from(first + length)?);
        }
        let mut buffers = Buffers {
            q: stream.clone_htod(&q)?,
            k: stream.clone_htod(&k)?,
            v: stream.clone_htod(&v)?,
            out: stream.clone_htod(&vec![sentinel; rows * width + 8])?,
        };
        let mut ref_op = case.binding(&stream)?;
        ref_op.lse = stream.clone_htod(&vec![-123.5f32; rows * 32 + 8])?;
        ref_op.bind_windows(&offsets, i32::MAX as u32, VAE_D64_SINGLE_PV, 64, 24_576)?;
        stream.memset_zeros(&mut buffers.out.slice_mut(..rows * width))?;
        stream.memset_zeros(&mut ref_op.lse.slice_mut(..rows * 32))?;
        case.run(&mut ref_op, &mut buffers)?;
        let ref_out = stream.clone_dtoh(&buffers.out)?;
        let ref_lse = stream.clone_dtoh(&ref_op.lse)?;
        ensure!(
            ref_out[..rows * width].iter().all(|x| x.is_finite())
                && ref_lse[..rows * 32].iter().all(|x| x.is_finite())
                && ref_out[rows * width..].iter().all(|&x| x == sentinel)
                && ref_lse[rows * 32..].iter().all(|&x| x == -123.5),
            "RUNNER_FAIL q64 reference guard/nonfinite {name}"
        );

        let longest = lengths.iter().copied().max().unwrap_or(0);
        let want_sym = if longest > 64 {
            VAE_D64_SINGLE_PV_Q128
        } else {
            VAE_D64_SINGLE_PV
        };
        let mut op = case.binding(&stream)?;
        op.lse = stream.clone_htod(&vec![-123.5f32; rows * 32 + 8])?;
        op.bind_bf16_windows(&offsets, true)?;
        ensure!(
            op.windows.as_ref().map(|w| w.symbol) == Some(want_sym),
            "expected {want_sym} for {name}, got {:?}",
            op.windows.as_ref().map(|w| w.symbol)
        );

        let mut eager: Option<(Vec<bf16>, Vec<f32>)> = None;
        for graph in [false, true] {
            stream.memset_zeros(&mut buffers.out.slice_mut(..rows * width))?;
            stream.memset_zeros(&mut op.lse.slice_mut(..rows * 32))?;
            if graph {
                stream.begin_capture(
                    cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )?;
                let launched = case.run(&mut op, &mut buffers);
                let captured = stream.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
                launched?;
                captured?.context("D64 q128 graph empty")?.launch()?;
            } else {
                case.run(&mut op, &mut buffers)?;
            }
            let got_out = stream.clone_dtoh(&buffers.out)?;
            let got_lse = stream.clone_dtoh(&op.lse)?;
            ensure!(
                got_out[..rows * width].iter().all(|x| x.is_finite())
                    && got_lse[..rows * 32].iter().all(|x| x.is_finite())
                    && got_out[rows * width..].iter().all(|&x| x == sentinel)
                    && got_lse[rows * 32..].iter().all(|&x| x == -123.5),
                "RUNNER_FAIL q128 guard/nonfinite {name} graph={graph}"
            );
            let out_diffs = got_out[..rows * width]
                .iter()
                .zip(&ref_out[..rows * width])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let lse_diffs = got_lse[..rows * 32]
                .iter()
                .zip(&ref_lse[..rows * 32])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            ensure!(
                out_diffs == 0 && lse_diffs == 0,
                "DEFECT {name} graph={graph} symbol={want_sym} out_diffs={out_diffs} lse_diffs={lse_diffs}"
            );
            if let Some((prior_out, prior_lse)) = eager.as_ref() {
                ensure!(
                    got_out
                        .iter()
                        .zip(prior_out)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                        && got_lse
                            .iter()
                            .zip(prior_lse)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "DEFECT {name} eager/graph mismatch"
                );
            } else {
                eager = Some((got_out, got_lse));
            }
        }
        println!(
            "VAE_D64_Q128_PARITY name={name} symbol={want_sym} lengths={lengths:?} out_bit_diffs=0 lse_bit_diffs=0 eager_graph=bit_exact"
        );

        if check_f64 {
            let (got_out, got_lse) = eager.as_ref().context("missing eager output")?;
            let (f64_out, raw_lse) = flash_f64_oracle(
                &FlashOracle {
                    q: &q,
                    k: &k,
                    v: &v,
                    rows,
                    keys: rows,
                    capacity: rows,
                    q_pitch: case.pitch,
                    hq: 32,
                    hkv: 32,
                    d: 64,
                    scale: 0.125,
                    fp16: false,
                },
                |row, key| {
                    offsets.windows(2).any(|w| {
                        (w[0] as usize..w[1] as usize).contains(&row)
                            && (w[0] as usize..w[1] as usize).contains(&key)
                    })
                },
            );
            let mut f64_lse = vec![0.0f64; rows * 32];
            for w in offsets.windows(2) {
                let (first, end) = (w[0] as usize, w[1] as usize);
                let len = end - first;
                for r in 0..len {
                    for h in 0..32 {
                        f64_lse[first * 32 + h * len + r] = raw_lse[(first + r) * 32 + h];
                    }
                }
            }
            let actual_out: Vec<f64> = got_out[..rows * width].iter().map(|x| x.to_f64()).collect();
            let actual_lse: Vec<f64> = got_lse[..rows * 32].iter().map(|&x| f64::from(x)).collect();
            let (out_max, out_rms) = errors(&actual_out, &f64_out, false)?;
            let (lse_max, _) = errors(&actual_lse, &f64_lse, false)?;
            println!(
                "VAE_D64_Q128_F64 name={name} out_max={out_max:e} out_rms={out_rms:e} lse_max={lse_max:e} limits=({lim_max:e},{lim_rms:e},{lim_lse:e})"
            );
            ensure!(
                out_max <= lim_max && out_rms <= lim_rms && lse_max <= lim_lse,
                "DEFECT {name} FP64 oracle out_max={out_max:e} out_rms={out_rms:e} lse_max={lse_max:e}"
            );
            op.bind_bf16_windows(&[0, u32::try_from(rows)?], true)?;
            ensure!(op.windows.as_ref().map(|w| w.symbol) == Some(VAE_D64_SINGLE_PV_Q128));
            case.run(&mut op, &mut buffers)?;
            let wrong_out = stream.clone_dtoh(&buffers.out)?;
            let wrong_bits = wrong_out[..rows * width]
                .iter()
                .zip(&got_out[..rows * width])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let wrong_f64: Vec<f64> = wrong_out[..rows * width]
                .iter()
                .map(|x| x.to_f64())
                .collect();
            let (wrong_max, _) = errors(&wrong_f64, &f64_out, false)?;
            ensure!(
                wrong_bits > 0 && wrong_max > lim_max,
                "RUNNER_FAIL merged-window control escaped: wrong_bits={wrong_bits} wrong_max={wrong_max:e}"
            );
            println!(
                "VAE_D64_Q128_CONTROL name={name} merged_bit_diffs={wrong_bits} wrong_max={wrong_max:e} status=FAIL_AS_REQUIRED"
            );
            controls += 1;
        }
    }
    ensure!(controls == 1, "merged-window control count");
    println!(
        "PASS VAE_D64_Q128_WINDOWS_GPU sm={sm} shapes={} controls={controls} bit_diffs=0",
        shapes.len()
    );
    Ok(())
}
