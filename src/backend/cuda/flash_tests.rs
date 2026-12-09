use super::*;
#[cfg(feature = "cuda")]
use crate::backend::tma::TensorMapElement::Bf16;

#[test]
fn disjoint_windows_enforce_capacity_and_ragged_bounds() -> Result<()> {
    let tile = u32::try_from(Flash::tile(64)?)?;
    assert_eq!(
        Flash::window_geometry(&[0, 17, 48], 48, 12, 48 * 12, 64)?,
        (48, 2, 1)
    );
    assert_eq!(
        Flash::window_geometry(&[0, 64, 129, 1926], 1797, 32, 1926 * 32, tile)?,
        (1926, 3, 1797u32.div_ceil(tile))
    );
    assert_eq!(
        Flash::window_geometry(&[0, 65], 65, 32, 65 * 32, 16)?,
        (65, 1, 5)
    );
    for offsets in [&[][..], &[0], &[1, 17], &[0, 0], &[0, 65, 64], &[0, 1798]] {
        assert!(Flash::window_geometry(offsets, 1797, 32, 65536, tile).is_err());
    }
    assert!(Flash::window_geometry(&[0, 64, 129], 1797, 32, 128 * 32, tile).is_err());
    assert!(Flash::window_geometry(&[0, u32::MAX], u32::MAX, 32, usize::MAX, tile).is_err());
    assert!(Flash::window_geometry(&[0, 1], 1, usize::MAX, 1, tile).is_err());
    assert!(Flash::window_geometry(&[0, 49], 48, 1, 49, tile).is_err());
    assert!(Flash::window_geometry(&[0, 1], 48, 1, 1, 0).is_err());
    Ok(())
}

include!("tma_tests.rs");

struct Sm90TileQuery {
    mode: u8,
    bq: usize,
    bk: usize,
    qstart: usize,
    start_pos: usize,
    keys: usize,
    extent: usize,
    right_win: usize,
}

fn sm90_tile_bounds(q: &Sm90TileQuery) -> (usize, usize) {
    let diagonal = q.start_pos + q.qstart;
    let first_key = if matches!(q.mode, 3 | 6) {
        diagonal.saturating_sub(q.extent)
    } else {
        0
    };
    let first_kt = first_key / q.bk;
    let stop_cta = match q.mode {
        0 | 3 => q.keys.min(diagonal + q.bq),
        2 => q.keys.min(q.extent.max(diagonal + q.bq)),
        6 => q.keys.min(diagonal + q.bq + q.right_win),
        _ => q.keys,
    };
    (first_kt, stop_cta.div_ceil(q.bk))
}

fn sm90_key_visible(mode: u8, q_abs: usize, key: usize, extent: usize, right: usize) -> bool {
    match mode {
        0 => key <= q_abs,
        1 => true,
        2 => key < extent.max(q_abs + 1),
        3 => key <= q_abs && q_abs - key <= extent,
        6 => key + extent >= q_abs && key <= q_abs + right,
        _ => false,
    }
}

#[test]
fn sm90_tile_bounds_cover_causal_prefix_and_window() {
    let cases = [
        (0u8, 128, 128, 0, 0, 1024, 0, 0, (0, 1)),
        (0, 128, 128, 128, 67, 260, 0, 0, (0, 3)),
        (1, 128, 128, 0, 67, 260, 0, 0, (0, 3)),
        (2, 128, 128, 0, 0, 1024, 200, 0, (0, 2)),
        (2, 128, 128, 0, 67, 260, 96, 0, (0, 2)),
        (3, 128, 128, 256, 100, 1024, 73, 0, (2, 4)),
        (3, 128, 128, 0, 263, 456, 73, 0, (1, 4)),
        (3, 128, 128, 128, 67, 260, 73, 0, (0, 3)),
    ];
    for (mode, bq, bk, qstart, start_pos, keys, extent, right_win, expected) in cases {
        let query = Sm90TileQuery {
            mode,
            bq,
            bk,
            qstart,
            start_pos,
            keys,
            extent,
            right_win,
        };
        let bounds = sm90_tile_bounds(&query);
        assert_eq!(bounds, expected, "mode={mode} qstart={qstart}");
        let (first_kt, last_kt) = bounds;
        for r in qstart..qstart + bq {
            let q_abs = start_pos + r;
            for k in 0..keys {
                let vis = sm90_key_visible(mode, q_abs, k, extent, right_win);
                let kt = k / bk;
                if vis {
                    assert!(
                        (first_kt..last_kt).contains(&kt),
                        "missed visible key={k} kt={kt} mode={mode}"
                    );
                }
                if kt < first_kt || kt >= last_kt {
                    assert!(!vis, "pruned tile kt={kt} had visible key={k} mode={mode}");
                }
            }
        }
    }
    // Discriminating control: shrinking last_kt by 1 drops a visible key.
    let causal = Sm90TileQuery {
        mode: 0,
        bq: 128,
        bk: 128,
        qstart: 0,
        start_pos: 67,
        keys: 260,
        extent: 0,
        right_win: 0,
    };
    let (first_kt, last_kt) = sm90_tile_bounds(&causal);
    assert_eq!((first_kt, last_kt), (0, 2));
    let dropped_key = (last_kt - 1) * causal.bk;
    assert!(sm90_key_visible(0, 67 + 127, dropped_key, 0, 0));
}

#[cfg(feature = "cuda")]
use crate::test_support::sass::cuobjdump_bin as sm90_cuobjdump_bin;

#[cfg(feature = "cuda")]
use crate::test_support::sass::function_sass as sm90_function_sass;

#[cfg(feature = "cuda")]
use crate::test_support::sass::sm90_function_resources;

#[cfg(feature = "cuda")]
fn sm90_assert_cubin_kernels(tag: &str, specs: &[(&str, usize, usize)]) -> Result<()> {
    if super::super::cubin::arches().contains(&89) {
        ensure!(
            super::super::cubin::bytes("attention_sm90", 89).is_none(),
            "attention_sm90 unexpectedly present for sm_89"
        );
    }
    if !super::super::cubin::arches().contains(&90) {
        return Ok(());
    }
    let bytes = super::super::cubin::bytes("attention_sm90", 90)
        .context("attention_sm90 sm_90 cubin missing")?;
    let path =
        std::env::temp_dir().join(format!("attention-sm90-{tag}-{}.cubin", std::process::id()));
    std::fs::write(&path, bytes).context("write sm90 cubin")?;
    let sass_out = std::process::Command::new(sm90_cuobjdump_bin())
        .arg("-sass")
        .arg(&path)
        .output()
        .context("cuobjdump -sass")?;
    let res_out = std::process::Command::new(sm90_cuobjdump_bin())
        .arg("-res-usage")
        .arg(&path)
        .output()
        .context("cuobjdump -res-usage")?;
    let _ = std::fs::remove_file(&path);
    ensure!(
        sass_out.status.success(),
        "cuobjdump -sass failed: {}",
        String::from_utf8_lossy(&sass_out.stderr)
    );
    ensure!(
        res_out.status.success(),
        "cuobjdump -res-usage failed: {}",
        String::from_utf8_lossy(&res_out.stderr)
    );
    let sass_text = String::from_utf8_lossy(&sass_out.stdout);
    let res_text = String::from_utf8_lossy(&res_out.stdout);
    for &(symbol, want_gmma, min_utmaldg) in specs {
        let body = sm90_function_sass(&sass_text, symbol)
            .with_context(|| format!("{symbol} missing from sm_90 SASS"))?;
        let ops: Vec<&str> = body
            .split_whitespace()
            .map(|w| w.trim_end_matches(';'))
            .filter(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
            .collect();
        let gmma = ops
            .iter()
            .filter(|o| o.starts_with("HGMMA.") || o.starts_with("GMMA."))
            .count();
        let utmaldg = ops.iter().filter(|o| o.starts_with("UTMALDG.")).count();
        let setmaxreg = ops
            .iter()
            .filter(|o| o.starts_with("USETMAXREG.") || o.starts_with("SETMAXNREG."))
            .count();
        let wga = ops.iter().filter(|&&o| o == "WARPGROUP.ARRIVE").count();
        let wgd = ops
            .iter()
            .filter(|o| o.starts_with("WARPGROUP.DEPBAR.LE"))
            .count();
        let ldsm = ops.iter().filter(|o| o.starts_with("LDSM.")).count();
        let spills = ops
            .iter()
            .filter(|&&o| {
                o == "STL" || o.starts_with("STL.") || o == "LDL" || o.starts_with("LDL.")
            })
            .count();
        let (reg, stack, local) = sm90_function_resources(&res_text, symbol)?;
        println!(
            "SM90_SASS {symbol} GMMA={gmma} UTMALDG={utmaldg} USETMAXREG={setmaxreg} WGA={wga} WGD={wgd} LDSM={ldsm} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
        );
        ensure!(
            gmma == want_gmma
                && utmaldg >= min_utmaldg
                && setmaxreg == 2
                && wga >= 2
                && wgd >= 2
                && ldsm == 0
                && reg <= 232
                && stack == 0
                && local == 0
                && spills == 0,
            "sm_90 {symbol} failed SASS/resource gate: GMMA={gmma}/{want_gmma} UTMALDG={utmaldg} USETMAXREG={setmaxreg} WGA={wga} WGD={wgd} LDSM={ldsm} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn flash_decode_phase1_cubin_is_spill_free_and_preserves_occupancy() -> Result<()> {
    let cuobjdump = std::env::var_os("CUDA_HOME")
        .map(|h| std::path::Path::new(&h).join("bin/cuobjdump"))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| std::path::PathBuf::from("cuobjdump"));
    let parse_field = |line: &str, key: &str| -> Option<usize> {
        let start = line.find(key)? + key.len();
        let digits: String = line[start..]
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        digits.parse().ok()
    };
    let specs: [(&str, usize, usize); 19] = [
        ("flash_decode_phase1_q1", 64, 56),
        ("flash_decode_phase1_q2", 72, 64),
        ("flash_decode_phase1_q4", 128, 128),
        ("flash_decode_phase1_q8", 255, 255),
        ("flash_decode_window_phase1_q1", 64, 56),
        ("flash_decode_window_phase1_q2", 72, 64),
        ("flash_decode_window_phase1_q4", 128, 128),
        ("flash_decode_window_phase1_q8", 255, 255),
        ("flash_decode_ring_d256_q1", 64, 56),
        ("flash_decode_ring_d256_q2", 64, 64),
        ("flash_decode_ring_d256_q4", 128, 128),
        ("flash_decode_ring_d256_q8", 255, 255),
        ("flash_decode_d512_q1", 72, 72),
        ("flash_decode_d512_q2", 96, 96),
        ("flash_decode_d512_q4", 168, 168),
        ("flash_decode_mq_phase1_q1", 64, 56),
        ("flash_decode_mq_phase1_q2", 72, 64),
        ("flash_decode_mq_phase1_q4", 128, 128),
        ("flash_decode_mq_phase1_q8", 255, 255),
    ];
    let mut checked = 0usize;
    for &sm in super::super::cubin::arches() {
        let bytes = super::super::cubin::bytes("attention", sm)
            .with_context(|| format!("missing attention cubin for sm_{sm}"))?;
        checked += 1;
        let path = std::env::temp_dir().join(format!(
            "attention-fd-p1-sm{sm}-{}.cubin",
            std::process::id()
        ));
        std::fs::write(&path, bytes).with_context(|| format!("write attention sm_{sm}"))?;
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
            "cuobjdump -sass sm_{sm} failed: {}",
            String::from_utf8_lossy(&sass_out.stderr)
        );
        ensure!(
            res_out.status.success(),
            "cuobjdump -res-usage sm_{sm} failed: {}",
            String::from_utf8_lossy(&res_out.stderr)
        );
        let sass = String::from_utf8_lossy(&sass_out.stdout);
        let res = String::from_utf8_lossy(&res_out.stdout);
        for (symbol, max_reg, max_reg_89) in specs {
            let marker = format!("Function : {symbol}\n");
            let pos = sass
                .find(&marker)
                .with_context(|| format!("sm_{sm} missing {symbol}"))?;
            let rest = &sass[pos + marker.len()..];
            let end = rest.find("Function :").unwrap_or(rest.len());
            let body = &rest[..end];
            let res_marker = format!("Function {symbol}:");
            let res_line = res
                .lines()
                .skip_while(|line| !line.contains(&res_marker))
                .nth(1)
                .with_context(|| format!("sm_{sm} missing res-usage for {symbol}"))?;
            let reg = parse_field(res_line, "REG:")
                .with_context(|| format!("sm_{sm} {symbol} REG missing"))?;
            let stack = parse_field(res_line, "STACK:")
                .with_context(|| format!("sm_{sm} {symbol} STACK missing"))?;
            let local = parse_field(res_line, "LOCAL:")
                .with_context(|| format!("sm_{sm} {symbol} LOCAL missing"))?;
            let ops: Vec<&str> = body
                .split_whitespace()
                .map(|w| w.trim_end_matches(';'))
                .filter(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
                .collect();
            let ex2 = ops.iter().filter(|op| op.starts_with("MUFU.EX2")).count();
            // Exclude stackless intra-function CALL.REL.NOINC warp-shuffle thunks emitted by ptxas.
            let calls = ops
                .iter()
                .filter(|op| op.starts_with("CALL") && !op.starts_with("CALL.REL.NOINC"))
                .count();
            let spills = ops
                .iter()
                .filter(|op| {
                    **op == "STL"
                        || op.starts_with("STL.")
                        || **op == "LDL"
                        || op.starts_with("LDL.")
                })
                .count();
            let reg_limit = if sm == 89 {
                max_reg_89
            } else if sm >= 80 {
                max_reg
            } else {
                255
            };
            println!(
                "FD_P1_SASS sm={sm} {symbol} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills} EX2={ex2} CALL={calls}"
            );
            ensure!(
                stack == 0
                    && local == 0
                    && spills == 0
                    && calls == 0
                    && ex2 >= 2
                    && reg <= reg_limit,
                "sm_{sm} {symbol} REG={reg} (max {reg_limit}) STACK={stack} LOCAL={local} SPILLS={spills} EX2={ex2} CALL={calls}"
            );
        }
    }
    ensure!(
        checked > 0,
        "no compiled CUDA archs checked for attention cubin"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn sm90_d128_residual_cubin_is_wgmma_tma_and_spill_free() -> Result<()> {
    sm90_assert_cubin_kernels(
        "d128-residual",
        &[
            (SM90_D128_SINGLE_PV, 24, 20),
            (SM90_D128_CAUSAL, 40, 20),
            (SM90_D128_BIDIR, 40, 20),
            (SM90_D128_PREFIX, 40, 20),
            (SM90_D128_WINDOW, 40, 20),
            (SM90_D64_WINDOWS_SINGLE_PV, 12, 12),
        ],
    )
}

#[cfg(feature = "cuda")]
fn sm90_f64_reference(
    case: &Case,
    q_host: &[bf16],
    k_host: &[bf16],
    v_host: &[bf16],
) -> (Vec<f64>, Vec<f64>) {
    let inv_scale = f64::from(case.scale.unwrap_or_else(|| {
        if case.d == 256 {
            0.0625
        } else {
            std::f32::consts::FRAC_1_SQRT_2 / 8.0
        }
    }));
    let mut ref_out = Vec::with_capacity(case.rows * case.hq * case.d);
    let mut ref_lse = Vec::with_capacity(case.rows * case.hq);
    for row in 0..case.rows {
        for h in 0..case.hq {
            let kvh = h * case.hkv / case.hq;
            let valid_keys: Vec<usize> =
                (0..case.keys).filter(|&k| visible(case, row, k)).collect();
            let mut scores = Vec::with_capacity(valid_keys.len());
            for &k_idx in &valid_keys {
                let mut dot = 0.0f64;
                for dim in 0..case.d {
                    let qv = q_host[row * case.pitch + h * case.d + dim].to_f64();
                    let kv = k_host[(kvh * case.capacity + k_idx) * case.d + dim].to_f64();
                    dot += qv * kv;
                }
                scores.push(dot * inv_scale);
            }
            let max_score = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - max_score).exp()).collect();
            let sum: f64 = weights.iter().sum();
            ref_lse.push(max_score + sum.ln());
            for dim in 0..case.d {
                let acc: f64 = weights
                    .iter()
                    .zip(&valid_keys)
                    .map(|(w, &k_idx)| {
                        (w / sum) * v_host[(kvh * case.capacity + k_idx) * case.d + dim].to_f64()
                    })
                    .sum();
                ref_out.push(acc);
            }
        }
    }
    (ref_out, ref_lse)
}

#[cfg(feature = "cuda")]
fn sm90_verify_case_gpu(
    stream: &Arc<CudaStream>,
    case: &Case,
    bound: &serde_json::Value,
) -> Result<(Vec<f64>, Vec<bf16>, f64)> {
    let mut buffers = case.buffers(stream)?;
    let mut op = case.binding(stream)?;
    ensure!(
        op.sm90_prefill.is_some(),
        "RUNNER_FAIL sm90 path not bound for {}",
        case.name
    );
    case.run(&mut op, &mut buffers)?;
    let eager = stream.clone_dtoh(&buffers.out)?;
    let eager_lse = stream.clone_dtoh(&op.lse)?;
    ensure!(
        eager[..case.rows * case.hq * case.d]
            .iter()
            .all(|x| x.is_finite())
            && eager_lse.iter().all(|x| x.is_finite()),
        "RUNNER_FAIL non-finite sm90 output for {}",
        case.name
    );
    ensure!(
        eager[case.rows * case.hq * case.d..]
            .iter()
            .all(|x| x.to_bits() == 0x7fc1),
        "DEFECT output guard overwritten for {}",
        case.name
    );
    stream.begin_capture(
        cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
    )?;
    case.run(&mut op, &mut buffers)?;
    let graph = stream
        .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
        .context("sm90 graph missing")?;
    graph.launch()?;
    let captured = stream.clone_dtoh(&buffers.out)?;
    ensure!(
        eager
            .iter()
            .zip(&captured)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "DEFECT sm90 graph/eager mismatch for {}",
        case.name
    );
    let q_host = stream.clone_dtoh(&buffers.q)?;
    let k_host = stream.clone_dtoh(&buffers.k)?;
    let v_host = stream.clone_dtoh(&buffers.v)?;
    let (ref_out, ref_lse) = sm90_f64_reference(case, &q_host, &k_host, &v_host);
    let actual: Vec<f64> = eager[..case.rows * case.hq * case.d]
        .iter()
        .map(|v| v.to_f64())
        .collect();
    let actual_lse: Vec<f64> = (0..case.rows)
        .flat_map(|r| {
            let vals = &eager_lse;
            (0..case.hq).map(move |h| f64::from(vals[h * case.rows + r]))
        })
        .collect();
    let normalized = case.scale.is_none();
    let (out_max, out_rms) = errors(&actual, &ref_out, normalized)?;
    let (lse_max, _) = errors(&actual_lse, &ref_lse, normalized)?;
    let max_lim = bound["output_max"].as_f64().context("output_max")?;
    let rms_lim = bound["output_rms"].as_f64().context("output_rms")?;
    let lse_lim = bound["lse_max"].as_f64().context("lse_max")?;
    let bad = out_max > max_lim || out_rms > rms_lim || lse_max > lse_lim;
    println!(
        "SM90_FLASH name={} mode={} rows={} start={} keys={} out_max={out_max:e} out_rms={out_rms:e} lse_max={lse_max:e} status={}",
        case.name,
        case.mode,
        case.rows,
        case.start,
        case.keys,
        if bad { "DEFECT" } else { "PASS" }
    );
    ensure!(
        !bad,
        "DEFECT sm90 {} exceeded frozen limits: out_max={out_max:e}/{max_lim:e} out_rms={out_rms:e}/{rms_lim:e} lse_max={lse_max:e}/{lse_lim:e}",
        case.name
    );
    Ok((ref_out, eager, max_lim))
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU lease; H100 sm_90a D128 causal/bidir/prefix/window equivalence"]
fn sm90_d128_causal_window_prefix_gpu() -> Result<()> {
    let ctx = crate::backend::cuda::cubin::test_context(0)?;
    let sm = super::super::cubin::capability(&ctx)?;
    ensure!(
        sm == 90,
        "RUNNER_FAIL sm90 D128 gate requires sm_90 (got sm_{sm})"
    );
    let optin = super::super::optin_shared_bytes(&ctx)?;
    ensure!(
        DeviceArchitecture::Cuda(sm).hopper(optin).d128_eligible(),
        "RUNNER_FAIL sm90 opt-in SMEM {optin} below D128 requirement"
    );
    // SAFETY: all allocations, copies and launches use this one stream.
    unsafe {
        ctx.disable_event_tracking();
    }
    let stream = ctx.new_stream()?;
    let limits: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/attention_reference.json"
    ))?;
    let cases = [
        ("sm90-d128-causal-193", 8, 2, "causal", 193, 67, 260, 0),
        (
            "sm90-d128-bidir-193",
            8,
            2,
            "bidirectional",
            193,
            67,
            260,
            0,
        ),
        ("sm90-d128-prefix-193", 8, 2, "prefix", 193, 67, 260, 96),
        ("sm90-d128-window-193", 32, 4, "window", 193, 67, 260, 73),
        ("sm90-d128-window-prune", 32, 4, "window", 193, 263, 456, 73),
        ("sm90-d128-causal-17", 8, 2, "causal", 17, 67, 84, 0),
        ("sm90-d128-bidir-17", 8, 2, "bidirectional", 17, 67, 84, 0),
        ("sm90-d128-prefix-17", 8, 2, "prefix", 17, 67, 109, 96),
        ("sm90-d128-window-17", 32, 4, "window", 17, 67, 84, 73),
    ];
    for (name, hq, hkv, mode, rows, start, keys, extent) in cases {
        let case = Case {
            name: name.into(),
            d: 128,
            hq,
            hkv,
            mode: mode.into(),
            seed: 47,
            rows,
            start,
            keys,
            extent,
            capacity: keys + 19,
            pitch: hq * 128 + 64,
            scale: None,
        };
        let family = format!("128-{mode}");
        sm90_verify_case_gpu(&stream, &case, &limits["limits"][family])?;
    }
    // Negative control 1: 1-row Q shift must exceed frozen tolerance.
    let ctrl_case = Case {
        name: "sm90-d128-ctrl-qshift".into(),
        d: 128,
        hq: 8,
        hkv: 2,
        mode: "causal".into(),
        seed: 47,
        rows: 193,
        start: 67,
        keys: 260,
        extent: 0,
        capacity: 279,
        pitch: 8 * 128 + 64,
        scale: None,
    };
    let (ref_out, causal_out, max_lim) =
        sm90_verify_case_gpu(&stream, &ctrl_case, &limits["limits"]["128-causal"])?;
    let mut buffers = ctrl_case.buffers(&stream)?;
    let q_host = stream.clone_dtoh(&buffers.q)?;
    let mut shifted_q = q_host.clone();
    for r in 0..ctrl_case.rows {
        let src = (r + 1) % ctrl_case.rows;
        shifted_q[r * ctrl_case.pitch..(r + 1) * ctrl_case.pitch]
            .copy_from_slice(&q_host[src * ctrl_case.pitch..(src + 1) * ctrl_case.pitch]);
    }
    stream.memcpy_htod(&shifted_q, &mut buffers.q)?;
    let mut op = ctrl_case.binding(&stream)?;
    ctrl_case.run(&mut op, &mut buffers)?;
    let shifted_actual: Vec<f64> = stream.clone_dtoh(&buffers.out)?
        [..ctrl_case.rows * ctrl_case.hq * ctrl_case.d]
        .iter()
        .map(|v| v.to_f64())
        .collect();
    let (qshift_err, _) = errors(&shifted_actual, &ref_out, true)?;
    ensure!(
        qshift_err > max_lim,
        "RUNNER_FAIL sm90 D128 1-row Q shift control escaped: err={qshift_err:e}"
    );
    // Negative control 2: causal vs bidirectional mask violation on identical inputs.
    let mut bidir_case = ctrl_case.clone();
    bidir_case.mode = "bidirectional".into();
    let (_, bidir_out, _) =
        sm90_verify_case_gpu(&stream, &bidir_case, &limits["limits"]["128-bidirectional"])?;
    let causal_f64: Vec<f64> = causal_out[..ctrl_case.rows * ctrl_case.hq * ctrl_case.d]
        .iter()
        .map(|v| v.to_f64())
        .collect();
    let bidir_f64: Vec<f64> = bidir_out[..ctrl_case.rows * ctrl_case.hq * ctrl_case.d]
        .iter()
        .map(|v| v.to_f64())
        .collect();
    let (mask_diff, _) = errors(&causal_f64, &bidir_f64, true)?;
    ensure!(
        mask_diff > max_lim,
        "RUNNER_FAIL sm90 D128 causal-vs-bidir control escaped: diff={mask_diff:e}"
    );
    println!(
        "PASS SM90_D128_PREFILL cases={} qshift_err={qshift_err:e} mask_diff={mask_diff:e} controls=2",
        cases.len()
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn sm90_d256_tma_geometry_and_symmetric_tile_bounds() -> Result<()> {
    assert_eq!(
        Bf16.geometry_3d(0x4000, [256, 24, 1536], [256, 24 * 256 + 128], [64, 1, 64])?,
        ([256, 24, 1536], [512, 12_544], [64, 1, 64])
    );
    assert_eq!(
        Bf16.geometry_3d(0x8000, [256, 4096, 4], [256, 4096 * 256], [64, 64, 1])?,
        ([256, 4096, 4], [512, 2_097_152], [64, 64, 1])
    );
    assert!(
        Bf16.geometry_3d(0x4008, [256, 24, 64], [256, 6144], [64, 1, 64])
            .is_err()
    );
    assert!(
        Bf16.geometry_3d(0x4000, [256, 24, 64], [256, 6148], [64, 1, 64])
            .is_err()
    );
    assert!(
        Bf16.geometry_3d(0x4000, [256, 24, 64], [256, 6144], [32, 1, 64])
            .is_err()
    );
    assert!(
        Bf16.geometry_3d(0x4000, [256, 0, 64], [256, 6144], [64, 1, 64])
            .is_err()
    );
    assert!(
        Bf16.geometry_3d(0x4000, [256, 4096, 4], [256, 4096 * 256], [64, 512, 1])
            .is_err()
    );
    let cases = [
        (0u8, 128, 64, 0, 0, 1024, 0, 0, (0, 2)),
        (0, 128, 64, 128, 67, 260, 0, 0, (0, 5)),
        (1, 128, 64, 0, 67, 260, 0, 0, (0, 5)),
        (3, 128, 64, 0, 263, 456, 73, 0, (2, 7)),
        (6, 128, 64, 128, 67, 512, 73, 73, (1, 7)),
        (6, 128, 64, 128, 67, 512, 73, 41, (1, 6)),
    ];
    for (mode, bq, bk, qstart, start_pos, keys, extent, right_win, expected) in cases {
        let query = Sm90TileQuery {
            mode,
            bq,
            bk,
            qstart,
            start_pos,
            keys,
            extent,
            right_win,
        };
        let bounds = sm90_tile_bounds(&query);
        assert_eq!(bounds, expected, "d256 mode={mode} qstart={qstart}");
        let (first_kt, last_kt) = bounds;
        for r in qstart..qstart + bq {
            let q_abs = start_pos + r;
            for k in 0..keys {
                let vis = sm90_key_visible(mode, q_abs, k, extent, right_win);
                let kt = k / bk;
                if vis {
                    assert!(
                        (first_kt..last_kt).contains(&kt),
                        "d256 missed key={k} kt={kt} mode={mode}"
                    );
                }
                if kt < first_kt || kt >= last_kt {
                    assert!(!vis, "d256 pruned kt={kt} had visible key={k} mode={mode}");
                }
            }
        }
    }
    // Discriminating control: tightening either side of symmetric bounds drops a visible key.
    let sym = Sm90TileQuery {
        mode: 6,
        bq: 128,
        bk: 64,
        qstart: 128,
        start_pos: 67,
        keys: 512,
        extent: 73,
        right_win: 41,
    };
    let (first_kt, last_kt) = sm90_tile_bounds(&sym);
    assert_eq!((first_kt, last_kt), (1, 6));
    assert!(sm90_key_visible(6, 67 + 128, first_kt * 64 + 63, 73, 41));
    assert!(sm90_key_visible(6, 67 + 255, (last_kt - 1) * 64, 73, 41));
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn sm90_d256_cubin_is_wgmma_tma_and_spill_free() -> Result<()> {
    sm90_assert_cubin_kernels(
        "d256-all-modes",
        &[
            (SM90_D256_CAUSAL, 32, 12),
            (SM90_D256_BIDIR, 32, 12),
            (SM90_D256_WINDOW, 32, 12),
            (SM90_D256_SYMMETRIC, 32, 12),
        ],
    )
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU lease; H100 sm_90a D256 causal/bidir/window/symmetric equivalence"]
fn sm90_d256_all_modes_gpu() -> Result<()> {
    let ctx = crate::backend::cuda::cubin::test_context(0)?;
    let sm = super::super::cubin::capability(&ctx)?;
    ensure!(
        sm == 90,
        "RUNNER_FAIL sm90 D256 gate requires sm_90 (got sm_{sm})"
    );
    let optin = super::super::optin_shared_bytes(&ctx)?;
    ensure!(
        DeviceArchitecture::Cuda(sm).hopper(optin).d256_eligible(),
        "RUNNER_FAIL sm90 opt-in SMEM {optin} below D256 requirement"
    );
    // SAFETY: all allocations, copies and launches use this one stream.
    unsafe {
        ctx.disable_event_tracking();
    }
    let stream = ctx.new_stream()?;
    let limits: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/attention_reference.json"
    ))?;
    let cases = [
        (
            "sm90-d256-causal-193",
            "causal",
            193,
            67,
            260,
            0,
            None,
            "256-causal",
        ),
        (
            "sm90-d256-causal-scored-193",
            "causal",
            193,
            67,
            260,
            0,
            Some(1.0f32),
            "e256-unit",
        ),
        (
            "sm90-d256-bidir-193",
            "bidirectional",
            193,
            67,
            260,
            0,
            None,
            "256-bidirectional",
        ),
        (
            "sm90-d256-bidir-scored-193",
            "bidirectional",
            193,
            67,
            260,
            0,
            Some(1.0f32),
            "e256-unit",
        ),
        (
            "sm90-d256-window-193",
            "window",
            193,
            67,
            260,
            73,
            Some(1.0f32),
            "e256-unit",
        ),
        (
            "sm90-d256-window-prune",
            "window",
            193,
            263,
            456,
            73,
            Some(1.0f32),
            "e256-unit",
        ),
        (
            "sm90-d256-sym-193",
            "symmetric",
            193,
            67,
            260,
            73,
            Some(0.0625f32),
            "e256-legacy",
        ),
        (
            "sm90-d256-sym-unit-193",
            "symmetric",
            193,
            67,
            260,
            73,
            Some(1.0f32),
            "e256-unit",
        ),
        (
            "sm90-d256-causal-17",
            "causal",
            17,
            67,
            84,
            0,
            None,
            "256-causal",
        ),
        (
            "sm90-d256-bidir-17",
            "bidirectional",
            17,
            67,
            84,
            0,
            Some(1.0f32),
            "e256-unit",
        ),
        (
            "sm90-d256-window-17",
            "window",
            17,
            67,
            84,
            73,
            Some(1.0f32),
            "e256-unit",
        ),
        (
            "sm90-d256-sym-17",
            "symmetric",
            17,
            67,
            84,
            73,
            Some(1.0f32),
            "e256-unit",
        ),
    ];
    for (name, mode, rows, start, keys, extent, scale, family) in cases {
        let case = Case {
            name: name.into(),
            d: 256,
            hq: 16,
            hkv: 4,
            mode: mode.into(),
            seed: 47,
            rows,
            start,
            keys,
            extent,
            capacity: keys + 19,
            pitch: 16 * 256 + 64,
            scale,
        };
        sm90_verify_case_gpu(&stream, &case, &limits["limits"][family])?;
    }
    // Negative control 1: 1-row Q shift must exceed frozen tolerance.
    let ctrl_case = Case {
        name: "sm90-d256-ctrl-qshift".into(),
        d: 256,
        hq: 16,
        hkv: 4,
        mode: "causal".into(),
        seed: 47,
        rows: 193,
        start: 67,
        keys: 260,
        extent: 0,
        capacity: 279,
        pitch: 16 * 256 + 64,
        scale: None,
    };
    let (ref_out, causal_out, max_lim) =
        sm90_verify_case_gpu(&stream, &ctrl_case, &limits["limits"]["256-causal"])?;
    let mut buffers = ctrl_case.buffers(&stream)?;
    let q_host = stream.clone_dtoh(&buffers.q)?;
    let mut shifted_q = q_host.clone();
    for r in 0..ctrl_case.rows {
        let src = (r + 1) % ctrl_case.rows;
        shifted_q[r * ctrl_case.pitch..(r + 1) * ctrl_case.pitch]
            .copy_from_slice(&q_host[src * ctrl_case.pitch..(src + 1) * ctrl_case.pitch]);
    }
    stream.memcpy_htod(&shifted_q, &mut buffers.q)?;
    let mut op = ctrl_case.binding(&stream)?;
    ctrl_case.run(&mut op, &mut buffers)?;
    let shifted_actual: Vec<f64> = stream.clone_dtoh(&buffers.out)?
        [..ctrl_case.rows * ctrl_case.hq * ctrl_case.d]
        .iter()
        .map(|v| v.to_f64())
        .collect();
    let (qshift_err, _) = errors(&shifted_actual, &ref_out, true)?;
    ensure!(
        qshift_err > max_lim,
        "RUNNER_FAIL sm90 D256 1-row Q shift control escaped: err={qshift_err:e}"
    );
    // Negative control 2: causal vs bidirectional mask violation on identical inputs.
    let mut bidir_case = ctrl_case.clone();
    bidir_case.mode = "bidirectional".into();
    let (_, bidir_out, _) =
        sm90_verify_case_gpu(&stream, &bidir_case, &limits["limits"]["256-bidirectional"])?;
    let causal_f64: Vec<f64> = causal_out[..ctrl_case.rows * ctrl_case.hq * ctrl_case.d]
        .iter()
        .map(|v| v.to_f64())
        .collect();
    let bidir_f64: Vec<f64> = bidir_out[..ctrl_case.rows * ctrl_case.hq * ctrl_case.d]
        .iter()
        .map(|v| v.to_f64())
        .collect();
    let (mask_diff, _) = errors(&causal_f64, &bidir_f64, true)?;
    ensure!(
        mask_diff > max_lim,
        "RUNNER_FAIL sm90 D256 causal-vs-bidir control escaped: diff={mask_diff:e}"
    );
    println!(
        "PASS SM90_D256_PREFILL cases={} qshift_err={qshift_err:e} mask_diff={mask_diff:e} controls=2",
        cases.len()
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn sm90_d512_tma_geometry_and_tile_bounds() -> Result<()> {
    assert_eq!(
        Bf16.geometry_3d(0x4000, [512, 16, 193], [512, 16 * 512 + 64], [64, 1, 64])?,
        ([512, 16, 193], [1024, 16_512], [64, 1, 64])
    );
    assert_eq!(
        Bf16.geometry_3d(0x8000, [512, 4096, 2], [512, 4096 * 512], [64, 64, 1])?,
        ([512, 4096, 2], [1024, 4_194_304], [64, 64, 1])
    );
    assert!(
        Bf16.geometry_3d(0x4008, [512, 16, 64], [512, 8192], [64, 1, 64])
            .is_err()
    );
    assert!(
        Bf16.geometry_3d(0x4000, [512, 16, 64], [512, 8196], [64, 1, 64])
            .is_err()
    );
    assert!(
        Bf16.geometry_3d(0x4000, [512, 16, 64], [512, 8192], [32, 1, 64])
            .is_err()
    );
    for (mode, qstart, start_pos, keys, expected) in [
        (0u8, 0usize, 0usize, 1024usize, (0usize, 1usize)),
        (0, 64, 67, 260, (0, 4)),
        (0, 128, 67, 260, (0, 5)),
        (1, 0, 0, 260, (0, 5)),
    ] {
        let query = Sm90TileQuery {
            mode,
            bq: 64,
            bk: 64,
            qstart,
            start_pos,
            keys,
            extent: 0,
            right_win: 0,
        };
        let (first_kt, last_kt) = sm90_tile_bounds(&query);
        assert_eq!((first_kt, last_kt), expected);
        for r in qstart..qstart + 64 {
            for k in 0..keys {
                let vis = sm90_key_visible(mode, start_pos + r, k, 0, 0);
                let kt = k / 64;
                if vis {
                    assert!((first_kt..last_kt).contains(&kt));
                }
                if kt >= last_kt {
                    assert!(!vis);
                }
            }
        }
    }
    // Discriminating control: shrinking causal last_kt by 1 drops a visible diagonal key.
    let causal = Sm90TileQuery {
        mode: 0,
        bq: 64,
        bk: 64,
        qstart: 64,
        start_pos: 67,
        keys: 260,
        extent: 0,
        right_win: 0,
    };
    let (_, last_kt) = sm90_tile_bounds(&causal);
    assert!(sm90_key_visible(0, 67 + 127, (last_kt - 1) * 64, 0, 0));
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn sm90_d512_cubin_is_wgmma_tma_and_spill_free() -> Result<()> {
    sm90_assert_cubin_kernels(
        "d512-splitd",
        &[(SM90_D512_CAUSAL, 32, 24), (SM90_D512_BIDIR, 32, 24)],
    )
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU lease; H100 sm_90a D512 causal/bidir/device-position equivalence"]
fn sm90_d512_causal_bidir_and_device_position_gpu() -> Result<()> {
    let ctx = crate::backend::cuda::cubin::test_context(0)?;
    let sm = super::super::cubin::capability(&ctx)?;
    ensure!(
        sm == 90,
        "RUNNER_FAIL sm90 D512 gate requires sm_90 (got sm_{sm})"
    );
    let optin = super::super::optin_shared_bytes(&ctx)?;
    ensure!(
        DeviceArchitecture::Cuda(sm).hopper(optin).d512_eligible(),
        "RUNNER_FAIL sm90 opt-in SMEM {optin} below D512 requirement"
    );
    // SAFETY: all allocations, copies and launches use this one stream.
    unsafe {
        ctx.disable_event_tracking();
    }
    let stream = ctx.new_stream()?;
    let limits: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/attention_reference.json"
    ))?;
    let cases = [
        (
            "sm90-d512-causal-193",
            "causal",
            193,
            67,
            260,
            Some(1.0f32),
            "e512-unit",
        ),
        (
            "sm90-d512-causal-17",
            "causal",
            17,
            67,
            84,
            Some(1.0f32),
            "e512-unit",
        ),
        (
            "sm90-d512-bidir-193",
            "bidirectional",
            193,
            0,
            260,
            Some(1.0f32),
            "e512-unit",
        ),
        (
            "sm90-d512-bidir-17",
            "bidirectional",
            17,
            0,
            84,
            Some(1.0f32),
            "e512-unit",
        ),
    ];
    for (name, mode, rows, start, keys, scale, family) in cases {
        let case = Case {
            name: name.into(),
            d: 512,
            hq: 8,
            hkv: 2,
            mode: mode.into(),
            seed: 47,
            rows,
            start,
            keys,
            extent: 0,
            capacity: keys + 19,
            pitch: 8 * 512 + 64,
            scale,
        };
        sm90_verify_case_gpu(&stream, &case, &limits["limits"][family])?;
    }
    // Gemma 4 CUDA-graph bind_position dynamic-start equivalence + stale-position control.
    let pos_case = Case {
        name: "sm90-d512-pos-65".into(),
        d: 512,
        hq: 8,
        hkv: 2,
        mode: "causal".into(),
        seed: 47,
        rows: 65,
        start: 0,
        keys: 640,
        extent: 0,
        capacity: 640,
        pitch: 8 * 512 + 64,
        scale: Some(1.0),
    };
    let mut pos_buffers = pos_case.buffers(&stream)?;
    let q_pos = stream.clone_dtoh(&pos_buffers.q)?;
    let k_pos = stream.clone_dtoh(&pos_buffers.k)?;
    let v_pos = stream.clone_dtoh(&pos_buffers.v)?;
    let mut pos_op = pos_case.binding(&stream)?;
    ensure!(
        pos_op.sm90_prefill.is_some(),
        "RUNNER_FAIL D512 sm90 missing"
    );
    let mut position = stream.clone_htod(&[3i32])?;
    let limit = 512usize;
    pos_op.bind_position(&position, limit)?;
    pos_case.run(&mut pos_op, &mut pos_buffers)?;
    stream.synchronize()?;
    stream.begin_capture(
        cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
    )?;
    pos_case.run(&mut pos_op, &mut pos_buffers)?;
    let pos_graph = stream
        .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
        .context("D512 position graph missing")?;
    let bound = &limits["limits"]["e512-unit"];
    let max_lim = bound["output_max"].as_f64().context("output_max")?;
    let rms_lim = bound["output_rms"].as_f64().context("output_rms")?;
    for start in [3usize, 109, 511, 512, 701] {
        stream.memcpy_htod(&[start as i32], &mut position)?;
        pos_graph.launch()?;
        let graph_out = stream.clone_dtoh(&pos_buffers.out)?;
        pos_case.run(&mut pos_op, &mut pos_buffers)?;
        let eager_out = stream.clone_dtoh(&pos_buffers.out)?;
        ensure!(
            graph_out
                .iter()
                .zip(&eager_out)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "DEFECT D512 bind_position graph/eager mismatch start={start}"
        );
        let mut dyn_case = pos_case.clone();
        dyn_case.start = start.min(limit);
        dyn_case.keys = dyn_case.start + pos_case.rows;
        let (ref_out, _) = sm90_f64_reference(&dyn_case, &q_pos, &k_pos, &v_pos);
        let actual: Vec<f64> = graph_out[..pos_case.rows * pos_case.hq * pos_case.d]
            .iter()
            .map(|v| v.to_f64())
            .collect();
        let (out_max, out_rms) = errors(&actual, &ref_out, false)?;
        ensure!(
            out_max <= max_lim && out_rms <= rms_lim,
            "DEFECT D512 bind_position start={start} out_max={out_max:e}/{max_lim:e} out_rms={out_rms:e}/{rms_lim:e}"
        );
    }
    // Negative control 1: 1-row Q shift must exceed frozen tolerance.
    let ctrl_case = Case {
        name: "sm90-d512-ctrl-qshift".into(),
        d: 512,
        hq: 8,
        hkv: 2,
        mode: "causal".into(),
        seed: 47,
        rows: 193,
        start: 67,
        keys: 260,
        extent: 0,
        capacity: 279,
        pitch: 8 * 512 + 64,
        scale: Some(1.0),
    };
    let (ref_out, causal_out, ctrl_lim) = sm90_verify_case_gpu(&stream, &ctrl_case, bound)?;
    let mut buffers = ctrl_case.buffers(&stream)?;
    let q_host = stream.clone_dtoh(&buffers.q)?;
    let mut shifted_q = q_host.clone();
    for r in 0..ctrl_case.rows {
        let src = (r + 1) % ctrl_case.rows;
        shifted_q[r * ctrl_case.pitch..(r + 1) * ctrl_case.pitch]
            .copy_from_slice(&q_host[src * ctrl_case.pitch..(src + 1) * ctrl_case.pitch]);
    }
    stream.memcpy_htod(&shifted_q, &mut buffers.q)?;
    let mut op = ctrl_case.binding(&stream)?;
    ctrl_case.run(&mut op, &mut buffers)?;
    let shifted_actual: Vec<f64> = stream.clone_dtoh(&buffers.out)?
        [..ctrl_case.rows * ctrl_case.hq * ctrl_case.d]
        .iter()
        .map(|v| v.to_f64())
        .collect();
    let (qshift_err, _) = errors(&shifted_actual, &ref_out, false)?;
    ensure!(
        qshift_err > ctrl_lim,
        "RUNNER_FAIL sm90 D512 1-row Q shift control escaped: err={qshift_err:e}"
    );
    // Negative control 2: causal vs bidirectional mask violation on identical inputs.
    let mut bidir_case = ctrl_case.clone();
    bidir_case.mode = "bidirectional".into();
    let (_, bidir_out, _) = sm90_verify_case_gpu(&stream, &bidir_case, bound)?;
    let causal_f64: Vec<f64> = causal_out[..ctrl_case.rows * ctrl_case.hq * ctrl_case.d]
        .iter()
        .map(|v| v.to_f64())
        .collect();
    let bidir_f64: Vec<f64> = bidir_out[..ctrl_case.rows * ctrl_case.hq * ctrl_case.d]
        .iter()
        .map(|v| v.to_f64())
        .collect();
    let (mask_diff, _) = errors(&causal_f64, &bidir_f64, false)?;
    ensure!(
        mask_diff > ctrl_lim,
        "RUNNER_FAIL sm90 D512 causal-vs-bidir control escaped: diff={mask_diff:e}"
    );
    println!(
        "PASS SM90_D512_PREFILL cases={} pos_starts=5 qshift_err={qshift_err:e} mask_diff={mask_diff:e} controls=2",
        cases.len()
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU lease; flash_decode phase1 overlap/exp2/merge equivalence"]
fn flash_decode_phase1_overlap_exp2_merge_gpu() -> Result<()> {
    use super::super::contracts::{Scratch, TensorMut, view};
    use super::super::decode::{
        CausalDecodeD512, CausalDecodeD512Input, RingDecode, RingDecodeInput,
    };
    use crate::backend::gpu::DevicePtr;

    let ctx = crate::backend::cuda::cubin::test_context(0)?;
    unsafe {
        ctx.disable_event_tracking();
    }
    let s = ctx.new_stream()?;
    let module = super::super::cubin::module(&ctx, "attention")?;
    let p2 = module.load_function("flash_decode_phase2")?;
    let mq_p2 = module.load_function("flash_decode_mq_phase2")?;
    let fp16 = super::super::cubin::capability(&ctx)? < 80;
    let encode = |x: f32| -> bf16 {
        if fp16 {
            bf16::from_bits(half::f16::from_f32(x).to_bits())
        } else {
            bf16::from_f32(x)
        }
    };
    let decode = |x: bf16| -> f64 {
        if fp16 {
            f64::from(half::f16::from_bits(x.to_bits()).to_f32())
        } else {
            x.to_f64()
        }
    };
    let (max_lim, rms_lim) = (2.5e-2f64, 4.0e-3f64);
    let pat = |n: usize, seed: usize| -> Vec<bf16> {
        (0..n)
            .map(|i| {
                let v = ((i * 37 + seed * 53 + 17) % 1009) as i32 - 504;
                encode(v as f32 / 256.0)
            })
            .collect()
    };
    let eval_ref = |q: &[bf16],
                    k: &[bf16],
                    v: &[bf16],
                    hq: usize,
                    hkv: usize,
                    d: usize,
                    cap: usize,
                    len: usize,
                    first_pos: usize,
                    ring: usize,
                    scale: f64|
     -> (Vec<f64>, Vec<f64>) {
        let gqa = hq / hkv;
        let mut out = Vec::with_capacity(hq * d);
        let mut lse_out = Vec::with_capacity(hq);
        for h in 0..hq {
            let kv = h / gqa;
            let mut scores = Vec::with_capacity(len);
            let mut peak = f64::NEG_INFINITY;
            for pos in 0..len {
                let cpos = (first_pos + pos) % ring;
                let mut dot = 0.0f64;
                for dim in 0..d {
                    dot += decode(q[h * d + dim]) * decode(k[(kv * cap + cpos) * d + dim]);
                }
                let sc = dot * scale;
                peak = peak.max(sc);
                scores.push(sc);
            }
            let w: Vec<f64> = scores.iter().map(|&sc| (sc - peak).exp()).collect();
            let sum: f64 = w.iter().sum();
            lse_out.push(peak + sum.ln());
            for dim in 0..d {
                let mut acc = 0.0f64;
                for (pos, &wt) in w.iter().enumerate() {
                    let cpos = (first_pos + pos) % ring;
                    acc += (wt / sum) * decode(v[(kv * cap + cpos) * d + dim]);
                }
                out.push(acc);
            }
        }
        (out, lse_out)
    };

    // 1. D=128 causal across all qpack in {1, 2, 4, 8}, threads in {128, 256}, and partial tail lengths.
    let (hq, hkv, d, cap, chunk) = (16usize, 2usize, 128usize, 160usize, 64usize);
    let qh = pat(hq * d, 11);
    let kh = pat(hkv * cap * d, 23);
    let vh = pat(hkv * cap * d, 41);
    let q_dev = s.clone_htod(&qh)?;
    let k_dev = s.clone_htod(&kh)?;
    let v_dev = s.clone_htod(&vh)?;
    let mut out_dev = s.alloc_zeros::<bf16>(hq * d)?;
    let max_chunks = cap.div_ceil(chunk);
    let mut scratch = s.alloc_zeros::<f32>(hq * max_chunks * 130)?;
    for &(qp, threads, len) in &[
        (1usize, 128u32, 1usize),
        (2, 128, 7),
        (4, 128, 137),
        (8, 128, 137),
        (8, 256, 137),
    ] {
        let p1 = module.load_function(&format!("flash_decode_phase1_q{qp}"))?;
        let len_dev = s.clone_htod(&[len as i32])?;
        let nchunks = len.div_ceil(chunk) as u32;
        let (hq_i, hkv_i, gqa_i, d_i, hs_i, ps_i, ch_i) = (
            hq as i32,
            hkv as i32,
            (hq / hkv) as i32,
            d as i32,
            (cap * d) as i32,
            d as i32,
            chunk as i32,
        );
        unsafe {
            s.launch_builder(&p1)
                .arg(&q_dev)
                .arg(&k_dev)
                .arg(&v_dev)
                .arg(&mut scratch)
                .arg(&len_dev)
                .arg(&hq_i)
                .arg(&hkv_i)
                .arg(&gqa_i)
                .arg(&d_i)
                .arg(&hs_i)
                .arg(&ps_i)
                .arg(&hs_i)
                .arg(&ps_i)
                .arg(&ch_i)
                .launch(LaunchConfig {
                    grid_dim: (nchunks, (hq / qp) as u32, 1),
                    block_dim: (threads, 1, 1),
                    shared_mem_bytes: (qp * (threads as usize / 32) * 130 * 4) as u32,
                })?;
            s.launch_builder(&p2)
                .arg(&mut scratch)
                .arg(&mut out_dev)
                .arg(&len_dev)
                .arg(&hq_i)
                .arg(&hkv_i)
                .arg(&gqa_i)
                .arg(&d_i)
                .arg(&ch_i)
                .launch(LaunchConfig {
                    grid_dim: (hq as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: ((2 * nchunks + 256) * 4),
                })?;
        }
        let got: Vec<f64> = s.clone_dtoh(&out_dev)?.iter().map(|&x| decode(x)).collect();
        let (want, _) = eval_ref(
            &qh,
            &kh,
            &vh,
            hq,
            hkv,
            d,
            cap,
            len,
            0,
            cap,
            1.0 / 128.0f64.sqrt(),
        );
        let (m, r) = errors(&got, &want, false)?;
        println!("FD_P1_GPU d128 qp={qp} threads={threads} len={len} max={m:e} rms={r:e}");
        ensure!(
            m <= max_lim && r <= rms_lim,
            "DEFECT d128 qp={qp} len={len} max={m:e} rms={r:e}"
        );
        if qp == 8 && threads == 256 {
            let mut bad_k = kh.clone();
            bad_k.rotate_left(cap * d);
            let bad_k_dev = s.clone_htod(&bad_k)?;
            unsafe {
                s.launch_builder(&p1)
                    .arg(&q_dev)
                    .arg(&bad_k_dev)
                    .arg(&v_dev)
                    .arg(&mut scratch)
                    .arg(&len_dev)
                    .arg(&hq_i)
                    .arg(&hkv_i)
                    .arg(&gqa_i)
                    .arg(&d_i)
                    .arg(&hs_i)
                    .arg(&ps_i)
                    .arg(&hs_i)
                    .arg(&ps_i)
                    .arg(&ch_i)
                    .launch(LaunchConfig {
                        grid_dim: (nchunks, (hq / qp) as u32, 1),
                        block_dim: (threads, 1, 1),
                        shared_mem_bytes: (qp * (threads as usize / 32) * 130 * 4) as u32,
                    })?;
                s.launch_builder(&p2)
                    .arg(&mut scratch)
                    .arg(&mut out_dev)
                    .arg(&len_dev)
                    .arg(&hq_i)
                    .arg(&hkv_i)
                    .arg(&gqa_i)
                    .arg(&d_i)
                    .arg(&ch_i)
                    .launch(LaunchConfig {
                        grid_dim: (hq as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: ((2 * nchunks + 256) * 4),
                    })?;
            }
            let wrong: Vec<f64> = s.clone_dtoh(&out_dev)?.iter().map(|&x| decode(x)).collect();
            let (wm, _) = errors(&wrong, &want, false)?;
            ensure!(
                wm > max_lim,
                "RUNNER_FAIL d128 K-head control did not fail: wm={wm:e}"
            );
        }
    }

    // 2. D=128 sliding-window wrap-around.
    {
        let (ring, pos_val, len, qp) = (96usize, 130i32, 96usize, 4usize);
        let k_win = pat(hkv * ring * d, 71);
        let v_win = pat(hkv * ring * d, 73);
        let kw_dev = s.clone_htod(&k_win)?;
        let vw_dev = s.clone_htod(&v_win)?;
        let len_dev = s.clone_htod(&[len as i32])?;
        let pos_dev = s.clone_htod(&[pos_val])?;
        let wp1 = module.load_function("flash_decode_window_phase1_q4")?;
        let nchunks = len.div_ceil(chunk) as u32;
        let (hq_i, hkv_i, gqa_i, d_i, hs_i, ps_i, ch_i, ring_i) = (
            hq as i32,
            hkv as i32,
            (hq / hkv) as i32,
            d as i32,
            (ring * d) as i32,
            d as i32,
            chunk as i32,
            ring as i32,
        );
        unsafe {
            s.launch_builder(&wp1)
                .arg(&q_dev)
                .arg(&kw_dev)
                .arg(&vw_dev)
                .arg(&mut scratch)
                .arg(&len_dev)
                .arg(&hq_i)
                .arg(&hkv_i)
                .arg(&gqa_i)
                .arg(&d_i)
                .arg(&hs_i)
                .arg(&ps_i)
                .arg(&hs_i)
                .arg(&ps_i)
                .arg(&ch_i)
                .arg(&pos_dev)
                .arg(&ring_i)
                .launch(LaunchConfig {
                    grid_dim: (nchunks, (hq / qp) as u32, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: (qp * 4 * 130 * 4) as u32,
                })?;
            s.launch_builder(&p2)
                .arg(&mut scratch)
                .arg(&mut out_dev)
                .arg(&len_dev)
                .arg(&hq_i)
                .arg(&hkv_i)
                .arg(&gqa_i)
                .arg(&d_i)
                .arg(&ch_i)
                .launch(LaunchConfig {
                    grid_dim: (hq as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: ((2 * nchunks + 256) * 4),
                })?;
        }
        let got: Vec<f64> = s.clone_dtoh(&out_dev)?.iter().map(|&x| decode(x)).collect();
        let first_pos = ((pos_val as usize + 1) - len) % ring;
        let (want, _) = eval_ref(
            &qh,
            &k_win,
            &v_win,
            hq,
            hkv,
            d,
            ring,
            len,
            first_pos,
            ring,
            1.0 / 128.0f64.sqrt(),
        );
        let (m, r) = errors(&got, &want, false)?;
        println!("FD_P1_GPU d128-window ring={ring} pos={pos_val} max={m:e} rms={r:e}");
        ensure!(
            m <= max_lim && r <= rms_lim,
            "DEFECT d128-window max={m:e} rms={r:e}"
        );
    }

    // 3. D=256 RingDecode (pre-wrap partial tail + wrapped).
    {
        let (heads, kv, ring, scale) = (8usize, 2usize, 128usize, 0.0625f32);
        let op = RingDecode::new(&ctx, heads as u32, kv as u32, ring as u32, scale)?;
        let ws_bytes = RingDecode::workspace(heads, ring)?;
        let scratch_b = s.alloc_zeros::<u8>(ws_bytes)?;
        let q256 = pat(heads * 256, 83);
        let k256 = pat(kv * ring * 256, 89);
        let v256 = pat(kv * ring * 256, 97);
        let qd = s.clone_htod(&q256)?;
        let kd = s.clone_htod(&k256)?;
        let vd = s.clone_htod(&v256)?;
        let od = s.alloc_zeros::<bf16>(heads * 256)?;
        let lse_d = s.alloc_zeros::<f32>(heads)?;
        for pos_val in [1i32, 73i32, 157i32] {
            let pd = s.clone_htod(&[pos_val])?;
            op.run(
                &s,
                RingDecodeInput {
                    q: view(
                        &qd,
                        &s,
                        0,
                        [1, heads as u32, 256],
                        [heads as u64 * 256, 256, 1],
                    )?,
                    k: view(
                        &kd,
                        &s,
                        0,
                        [kv as u32, ring as u32, 256],
                        [ring as u64 * 256, 256, 1],
                    )?,
                    v: view(
                        &vd,
                        &s,
                        0,
                        [kv as u32, ring as u32, 256],
                        [ring as u64 * 256, 256, 1],
                    )?,
                    position: view(&pd, &s, 0, [1], [1])?,
                    out: &mut TensorMut(view(
                        &od,
                        &s,
                        0,
                        [1, heads as u32, 256],
                        [heads as u64 * 256, 256, 1],
                    )?),
                    lse: &mut TensorMut(view(&lse_d, &s, 0, [heads as u32], [1])?),
                    scratch: Scratch {
                        ptr: scratch_b.device_ptr(&s).0,
                        bytes: ws_bytes as u64,
                    },
                },
            )?;
            let got: Vec<f64> = s.clone_dtoh(&od)?.iter().map(|&x| decode(x)).collect();
            let got_lse: Vec<f64> = s
                .clone_dtoh(&lse_d)?
                .iter()
                .map(|&x| f64::from(x))
                .collect();
            let len = (pos_val as usize + 1).min(ring);
            let first_pos = (pos_val as usize + 1 - len) % ring;
            let (want, want_lse) = eval_ref(
                &q256,
                &k256,
                &v256,
                heads,
                kv,
                256,
                ring,
                len,
                first_pos,
                ring,
                f64::from(scale),
            );
            let (m, r) = errors(&got, &want, false)?;
            let (lse_m, _) = errors(&got_lse, &want_lse, false)?;
            println!("FD_P1_GPU d256-ring pos={pos_val} max={m:e} rms={r:e} lse_max={lse_m:e}");
            ensure!(
                m <= max_lim && r <= rms_lim && lse_m <= 1.5e-2,
                "DEFECT d256-ring pos={pos_val} max={m:e} rms={r:e} lse_max={lse_m:e}"
            );
        }
        // Direct flash_decode_ring_d256_q2 launch (covers DH>=256 && QP>1 Level-2 merge live).
        let p1_q2 = module.load_function("flash_decode_ring_d256_q2")?;
        let merge_256 = module.load_function("flash_decode_ring_d256_merge")?;
        let chunk_q2 = 64u32;
        let parts_q2 = (ring as u32).div_ceil(chunk_q2);
        let (heads_u, kv_u, ring_u) = (heads as u32, kv as u32, ring as u32);
        for pos_val in [1i32, 157i32] {
            let pd = s.clone_htod(&[pos_val])?;
            let (qp, _qg) = qd.device_ptr(&s);
            let (kp, _kg) = kd.device_ptr(&s);
            let (vp, _vg) = vd.device_ptr(&s);
            let (sp, _sg) = scratch_b.device_ptr(&s);
            let (pp, _pg) = pd.device_ptr(&s);
            let (op_ptr, _og) = od.device_ptr(&s);
            let (lp_ptr, _lg) = lse_d.device_ptr(&s);
            unsafe {
                s.launch_builder(&p1_q2)
                    .arg(&qp)
                    .arg(&kp)
                    .arg(&vp)
                    .arg(&sp)
                    .arg(&pp)
                    .arg(&heads_u)
                    .arg(&kv_u)
                    .arg(&ring_u)
                    .arg(&chunk_q2)
                    .arg(&scale)
                    .launch(LaunchConfig {
                        grid_dim: (parts_q2, heads_u / 2, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 2 * 4640,
                    })?;
                s.launch_builder(&merge_256)
                    .arg(&sp)
                    .arg(&op_ptr)
                    .arg(&lp_ptr)
                    .arg(&pp)
                    .arg(&heads_u)
                    .arg(&ring_u)
                    .arg(&chunk_q2)
                    .launch(LaunchConfig {
                        grid_dim: (heads_u, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: (2 * parts_q2 + 256) * 4,
                    })?;
            }
            s.synchronize()?;
            let got: Vec<f64> = s.clone_dtoh(&od)?.iter().map(|&x| decode(x)).collect();
            let got_lse: Vec<f64> = s
                .clone_dtoh(&lse_d)?
                .iter()
                .map(|&x| f64::from(x))
                .collect();
            let len = (pos_val as usize + 1).min(ring);
            let first_pos = (pos_val as usize + 1 - len) % ring;
            let (want, want_lse) = eval_ref(
                &q256,
                &k256,
                &v256,
                heads,
                kv,
                256,
                ring,
                len,
                first_pos,
                ring,
                f64::from(scale),
            );
            let (m, r) = errors(&got, &want, false)?;
            let (lse_m, _) = errors(&got_lse, &want_lse, false)?;
            println!("FD_P1_GPU d256-ring-q2 pos={pos_val} max={m:e} rms={r:e} lse_max={lse_m:e}");
            ensure!(
                m <= max_lim && r <= rms_lim && lse_m <= 1.5e-2,
                "DEFECT d256-ring-q2 pos={pos_val} max={m:e} rms={r:e} lse_max={lse_m:e}"
            );
        }
    }

    // 4. D=512 CausalDecodeD512 (empty-warp pos=1, single-pass pos=3, multi-chunk partial tail pos=137).
    {
        let (heads, kv, cap512, scale) = (8usize, 2usize, 160usize, 1.0 / 512.0f32.sqrt());
        let op = CausalDecodeD512::new(&ctx, heads as u32, kv as u32, cap512 as u32, scale)?;
        let ws_bytes = CausalDecodeD512::workspace(heads, cap512)?;
        let scratch_b = s.alloc_zeros::<u8>(ws_bytes)?;
        let q512 = pat(heads * 512, 101);
        let k512 = pat(kv * cap512 * 512, 103);
        let v512 = pat(kv * cap512 * 512, 107);
        let qd = s.clone_htod(&q512)?;
        let kd = s.clone_htod(&k512)?;
        let vd = s.clone_htod(&v512)?;
        let od = s.alloc_zeros::<bf16>(heads * 512)?;
        let lse_d = s.alloc_zeros::<f32>(heads)?;
        for pos_val in [1i32, 3i32, 137i32] {
            let pd = s.clone_htod(&[pos_val])?;
            op.run(
                &s,
                CausalDecodeD512Input {
                    q: view(
                        &qd,
                        &s,
                        0,
                        [1, heads as u32, 512],
                        [heads as u64 * 512, 512, 1],
                    )?,
                    k: view(
                        &kd,
                        &s,
                        0,
                        [kv as u32, cap512 as u32, 512],
                        [cap512 as u64 * 512, 512, 1],
                    )?,
                    v: view(
                        &vd,
                        &s,
                        0,
                        [kv as u32, cap512 as u32, 512],
                        [cap512 as u64 * 512, 512, 1],
                    )?,
                    position: view(&pd, &s, 0, [1], [1])?,
                    out: &mut TensorMut(view(
                        &od,
                        &s,
                        0,
                        [1, heads as u32, 512],
                        [heads as u64 * 512, 512, 1],
                    )?),
                    lse: &mut TensorMut(view(&lse_d, &s, 0, [heads as u32], [1])?),
                    scratch: Scratch {
                        ptr: scratch_b.device_ptr(&s).0,
                        bytes: ws_bytes as u64,
                    },
                },
            )?;
            let got: Vec<f64> = s.clone_dtoh(&od)?.iter().map(|&x| decode(x)).collect();
            let got_lse: Vec<f64> = s
                .clone_dtoh(&lse_d)?
                .iter()
                .map(|&x| f64::from(x))
                .collect();
            let len = pos_val as usize + 1;
            let (want, want_lse) = eval_ref(
                &q512,
                &k512,
                &v512,
                heads,
                kv,
                512,
                cap512,
                len,
                0,
                cap512,
                f64::from(scale),
            );
            let (m, r) = errors(&got, &want, false)?;
            let (lse_m, _) = errors(&got_lse, &want_lse, false)?;
            println!("FD_P1_GPU d512-causal pos={pos_val} max={m:e} rms={r:e} lse_max={lse_m:e}");
            ensure!(
                m <= max_lim && r <= rms_lim && lse_m <= 1.5e-2,
                "DEFECT d512-causal pos={pos_val} max={m:e} rms={r:e} lse_max={lse_m:e}"
            );
        }
        // Direct flash_decode_d512_q2 launch (covers DH=512 && QP>1 Level-2 merge live).
        let p1_q2 = module.load_function("flash_decode_d512_q2")?;
        let merge_512 = module.load_function("flash_decode_d512_merge")?;
        let chunk_q2 = 64u32;
        let parts_q2 = (cap512 as u32).div_ceil(chunk_q2);
        let (heads_u, kv_u, cap_u) = (heads as u32, kv as u32, cap512 as u32);
        for pos_val in [1i32, 137i32] {
            let pd = s.clone_htod(&[pos_val])?;
            let (qp, _qg) = qd.device_ptr(&s);
            let (kp, _kg) = kd.device_ptr(&s);
            let (vp, _vg) = vd.device_ptr(&s);
            let (sp, _sg) = scratch_b.device_ptr(&s);
            let (pp, _pg) = pd.device_ptr(&s);
            let (op_ptr, _og) = od.device_ptr(&s);
            let (lp_ptr, _lg) = lse_d.device_ptr(&s);
            unsafe {
                s.launch_builder(&p1_q2)
                    .arg(&qp)
                    .arg(&kp)
                    .arg(&vp)
                    .arg(&sp)
                    .arg(&pp)
                    .arg(&heads_u)
                    .arg(&kv_u)
                    .arg(&cap_u)
                    .arg(&chunk_q2)
                    .arg(&scale)
                    .launch(LaunchConfig {
                        grid_dim: (parts_q2, heads_u / 2, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 2 * 9248,
                    })?;
                s.launch_builder(&merge_512)
                    .arg(&sp)
                    .arg(&op_ptr)
                    .arg(&lp_ptr)
                    .arg(&pp)
                    .arg(&heads_u)
                    .arg(&cap_u)
                    .arg(&chunk_q2)
                    .launch(LaunchConfig {
                        grid_dim: (heads_u, 1, 1),
                        block_dim: (512, 1, 1),
                        shared_mem_bytes: (2 * parts_q2 + 512) * 4,
                    })?;
            }
            s.synchronize()?;
            let got: Vec<f64> = s.clone_dtoh(&od)?.iter().map(|&x| decode(x)).collect();
            let got_lse: Vec<f64> = s
                .clone_dtoh(&lse_d)?
                .iter()
                .map(|&x| f64::from(x))
                .collect();
            let len = pos_val as usize + 1;
            let (want, want_lse) = eval_ref(
                &q512,
                &k512,
                &v512,
                heads,
                kv,
                512,
                cap512,
                len,
                0,
                cap512,
                f64::from(scale),
            );
            let (m, r) = errors(&got, &want, false)?;
            let (lse_m, _) = errors(&got_lse, &want_lse, false)?;
            println!(
                "FD_P1_GPU d512-causal-q2 pos={pos_val} max={m:e} rms={r:e} lse_max={lse_m:e}"
            );
            ensure!(
                m <= max_lim && r <= rms_lim && lse_m <= 1.5e-2,
                "DEFECT d512-causal-q2 pos={pos_val} max={m:e} rms={r:e} lse_max={lse_m:e}"
            );
        }
    }

    // 5. D=128 Multi-query fdmq (M=5 straddling chunk boundary, qpack in {2, 4, 8}).
    {
        let (m_tok, l_pref, ch_mq) = (5usize, 61usize, 64usize);
        let q_mq = pat(m_tok * hq * d, 113);
        let qm_dev = s.clone_htod(&q_mq)?;
        let mut om_dev = s.alloc_zeros::<bf16>(m_tok * hq * d)?;
        let len_dev = s.clone_htod(&[l_pref as i32])?;
        let nchunks = (l_pref + m_tok).div_ceil(ch_mq);
        let mut sc_mq = s.alloc_zeros::<f32>(m_tok * hq * nchunks * 130)?;
        for qp in [2usize, 4, 8] {
            let mq_p1 = module.load_function(&format!("flash_decode_mq_phase1_q{qp}"))?;
            let (m_i, hq_i, hkv_i, gqa_i, d_i, qt_i, qh_i, hs_i, ps_i, ch_i) = (
                m_tok as i32,
                hq as i32,
                hkv as i32,
                (hq / hkv) as i32,
                d as i32,
                (hq * d) as i32,
                d as i32,
                (cap * d) as i32,
                d as i32,
                ch_mq as i32,
            );
            unsafe {
                s.launch_builder(&mq_p1)
                    .arg(&qm_dev)
                    .arg(&k_dev)
                    .arg(&v_dev)
                    .arg(&mut sc_mq)
                    .arg(&len_dev)
                    .arg(&m_i)
                    .arg(&hq_i)
                    .arg(&hkv_i)
                    .arg(&gqa_i)
                    .arg(&d_i)
                    .arg(&qt_i)
                    .arg(&qh_i)
                    .arg(&hs_i)
                    .arg(&ps_i)
                    .arg(&hs_i)
                    .arg(&ps_i)
                    .arg(&ch_i)
                    .launch(LaunchConfig {
                        grid_dim: (nchunks as u32, (hq / qp) as u32, m_tok as u32),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: (qp * 4 * 130 * 4) as u32,
                    })?;
                s.launch_builder(&mq_p2)
                    .arg(&mut sc_mq)
                    .arg(&mut om_dev)
                    .arg(&len_dev)
                    .arg(&m_i)
                    .arg(&hq_i)
                    .arg(&hkv_i)
                    .arg(&gqa_i)
                    .arg(&d_i)
                    .arg(&qt_i)
                    .arg(&qh_i)
                    .arg(&ch_i)
                    .launch(LaunchConfig {
                        grid_dim: ((hq * m_tok) as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: ((2 * nchunks + 256) * 4) as u32,
                    })?;
            }
            let got_all: Vec<f64> = s.clone_dtoh(&om_dev)?.iter().map(|&x| decode(x)).collect();
            let mut want_all = Vec::with_capacity(m_tok * hq * d);
            for qi in 0..m_tok {
                let q_slice = &q_mq[qi * hq * d..(qi + 1) * hq * d];
                want_all.extend(
                    eval_ref(
                        q_slice,
                        &kh,
                        &vh,
                        hq,
                        hkv,
                        d,
                        cap,
                        l_pref + qi + 1,
                        0,
                        cap,
                        1.0 / 128.0f64.sqrt(),
                    )
                    .0,
                );
            }
            let (m, r) = errors(&got_all, &want_all, false)?;
            println!("FD_P1_GPU fdmq qp={qp} M={m_tok} L={l_pref} max={m:e} rms={r:e}");
            ensure!(
                m <= max_lim && r <= rms_lim,
                "DEFECT fdmq qp={qp} max={m:e} rms={r:e}"
            );
        }
    }
    Ok(())
}

include!("flash_prefill_tests.rs");
include!("flash_prefill_tests_turing.rs");
include!("flash_prefill_tests_d256.rs");

include!("flash_reference_tests.rs");

#[cfg(feature = "cuda")]
#[test]
fn d128_q128_native_cubin_is_present_on_sm80_spill_free_and_absent_on_other_arches() -> Result<()> {
    let cuobjdump = std::env::var_os("CUDA_HOME")
        .map(|h| std::path::Path::new(&h).join("bin/cuobjdump"))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| std::path::PathBuf::from("cuobjdump"));
    let symbol = crate::backend::setup::IMAGE_D128_SINGLE_PV_Q128;
    let sms = crate::backend::cuda::cubin::arches();
    ensure!(!sms.is_empty(), "attention_native cubin missing");
    let parse_field = |line: &str, key: &str| -> Option<u32> {
        line.split_whitespace()
            .find_map(|tok| tok.strip_prefix(key)?.parse::<u32>().ok())
    };
    for &sm in sms {
        let bytes = crate::backend::cuda::cubin::bytes("attention_native", sm)
            .with_context(|| format!("attention_native cubin sm_{sm}"))?;
        let path =
            std::env::temp_dir().join(format!("attn-d128-q128-{}-{sm}.cubin", std::process::id()));
        std::fs::write(&path, bytes).context("write attention_native cubin")?;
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
            "cuobjdump -sass sm_{sm} failed: {}",
            String::from_utf8_lossy(&sass_out.stderr)
        );
        ensure!(
            res_out.status.success(),
            "cuobjdump -res-usage sm_{sm} failed: {}",
            String::from_utf8_lossy(&res_out.stderr)
        );
        let sass = String::from_utf8_lossy(&sass_out.stdout);
        let res = String::from_utf8_lossy(&res_out.stdout);
        let marker = format!("Function : {symbol}\n");
        let found = sass.find(&marker).map(|pos| {
            let rest = &sass[pos + marker.len()..];
            let end = rest.find("Function :").unwrap_or(rest.len());
            &rest[..end]
        });
        if sm == 80 {
            let body = found.with_context(|| format!("sm_{sm} missing {symbol}"))?;
            let res_marker = format!("Function {symbol}:");
            let res_line = res
                .lines()
                .skip_while(|line| !line.contains(&res_marker))
                .nth(1)
                .with_context(|| format!("sm_{sm} missing res-usage for {symbol}"))?;
            let reg = parse_field(res_line, "REG:")
                .with_context(|| format!("sm_{sm} {symbol} REG missing in {res_line}"))?;
            let stack = parse_field(res_line, "STACK:")
                .with_context(|| format!("sm_{sm} {symbol} STACK missing in {res_line}"))?;
            let local = parse_field(res_line, "LOCAL:")
                .with_context(|| format!("sm_{sm} {symbol} LOCAL missing in {res_line}"))?;
            let ops: Vec<&str> = body
                .split_whitespace()
                .map(|w| w.trim_end_matches(';'))
                .filter(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
                .collect();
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
            let spills = ops
                .iter()
                .filter(|op| {
                    **op == "STL"
                        || op.starts_with("STL.")
                        || **op == "LDL"
                        || op.starts_with("LDL.")
                })
                .count();
            println!(
                "ATTN_D128_Q128_SASS sm_{sm} HMMA={hmma} LDSM_M88={ldsm_m88} LDSM_MT88={ldsm_mt88} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
            );
            ensure!(
                hmma >= 256
                    && ldsm_m88 >= 48
                    && ldsm_mt88 >= 32
                    && reg <= 255
                    && stack == 0
                    && local == 0
                    && spills == 0,
                "sm_{sm} {symbol} HMMA={hmma} LDSM_M88={ldsm_m88} LDSM_MT88={ldsm_mt88} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
            );
        } else {
            ensure!(found.is_none(), "sm_{sm} unexpectedly contains {symbol}");
        }
    }
    Ok(())
}

#[test]
fn q128_qrow_occupancy_accounts_for_double_tile() {
    assert!(Flash::q128_qrow_occupancy_ok(2, 3, 64));
    assert!(Flash::q128_qrow_occupancy_ok(2, 4, 64));
    assert!(!Flash::q128_qrow_occupancy_ok(1, 3, 64));
    assert!(!Flash::q128_qrow_occupancy_ok(0, 0, 64));
    assert!(!Flash::q128_qrow_occupancy_ok(1, 2, 128));
    assert!(Flash::q128_qrow_occupancy_ok(2, 2, 128));
}

#[cfg(feature = "cuda")]
fn sm80_cuobjdump_bin() -> std::path::PathBuf {
    if let Some(home) = std::env::var_os("CUDA_HOME") {
        let candidate = std::path::Path::new(&home).join("bin/cuobjdump");
        if candidate.is_file() {
            return candidate;
        }
    }
    std::path::PathBuf::from("cuobjdump")
}

#[cfg(feature = "cuda")]
struct Sm80RefMask<'a> {
    keys: usize,
    prefix: Option<usize>,
    window_right: Option<usize>,
    image_blocks: Option<&'a [u32]>,
}

#[cfg(feature = "cuda")]
fn sm80_ref_f64(
    q: &[bf16],
    k: &[bf16],
    v: &[bf16],
    shape: Shape,
    scale: f64,
    mask: Sm80RefMask<'_>,
) -> (Vec<f64>, Vec<f64>) {
    let gqa = shape.q_heads / shape.kv_heads;
    let d = shape.head_dim;
    let mut out = vec![0.0f64; shape.rows * shape.q_heads * d];
    let mut lse = vec![0.0f64; shape.q_heads * shape.rows];
    for r in 0..shape.rows {
        let pos = shape.start + r;
        let lo = shape.window_left.map_or(0, |w| pos.saturating_sub(w));
        let hi = if let Some(blocks) = mask.image_blocks {
            let end = blocks[pos * 2 + 1] as usize;
            end.max(pos + 1).min(mask.keys)
        } else if let Some(pref) = mask.prefix {
            pref.max(pos + 1).min(mask.keys)
        } else if let Some(right) = mask.window_right {
            (pos + right + 1).min(mask.keys)
        } else if !shape.causal {
            mask.keys
        } else {
            (pos + 1).min(mask.keys)
        };
        for h in 0..shape.q_heads {
            let kvh = h / gqa;
            let q_off = (r * shape.q_heads + h) * d;
            let mut scores = vec![f64::NEG_INFINITY; mask.keys];
            let mut max_s = f64::NEG_INFINITY;
            for (c, slot) in scores.iter_mut().enumerate().take(hi).skip(lo) {
                let k_off = (kvh * shape.capacity + c) * d;
                let mut dot = 0.0f64;
                for j in 0..d {
                    dot += f64::from(q[q_off + j].to_f32()) * f64::from(k[k_off + j].to_f32());
                }
                let s = dot * scale;
                *slot = s;
                max_s = max_s.max(s);
            }
            let mut sum = 0.0f64;
            for s in &mut scores {
                if s.is_finite() {
                    *s = (*s - max_s).exp();
                    sum += *s;
                } else {
                    *s = 0.0;
                }
            }
            lse[h * shape.rows + r] = max_s + sum.ln();
            for j in 0..d {
                let mut acc = 0.0f64;
                for (c, &w) in scores.iter().enumerate() {
                    if w != 0.0 {
                        let v_off = (kvh * shape.capacity + c) * d;
                        acc += w * f64::from(v[v_off + j].to_f32());
                    }
                }
                out[q_off + j] = acc / sum;
            }
        }
    }
    (out, lse)
}

#[cfg(feature = "cuda")]
#[test]
fn sm80_164k_plan_and_cubin() -> Result<()> {
    assert_eq!(sm80_164k_plan(80, 512, 166_912), Some((64, 131_072, 256)));
    assert_eq!(sm80_164k_plan(80, 256, 166_912), Some((128, 131_072, 256)));
    assert_eq!(sm80_164k_plan(80, 128, 166_912), None);
    assert_eq!(sm80_164k_plan(80, 512, 101_376), None);
    assert_eq!(sm80_164k_plan(80, 256, 101_376), None);
    assert_eq!(sm80_164k_plan(80, 128, 49_152), None);
    assert_eq!(sm80_164k_plan(80, 64, 166_912), None);
    for sm in [75, 86, 89, 90, 120] {
        for d in [128, 256, 512] {
            assert_eq!(sm80_164k_plan(sm, d, 232_448), None);
        }
    }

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

    if let Some(bytes89) = super::super::cubin::bytes("attention_native", 89) {
        let p89 =
            std::env::temp_dir().join(format!("attn-sm80-check-89-{}.cubin", std::process::id()));
        std::fs::write(&p89, bytes89)?;
        let out = std::process::Command::new(sm80_cuobjdump_bin())
            .arg("-res-usage")
            .arg(&p89)
            .output()
            .context("cuobjdump sm_89")?;
        let _ = std::fs::remove_file(&p89);
        ensure!(out.status.success());
        let txt = String::from_utf8_lossy(&out.stdout);
        for sym in sm80_syms {
            ensure!(
                !txt.contains(&format!("Function {sym}:")),
                "{sym} leaked into sm_89 cubin"
            );
        }
    }

    if !super::super::cubin::arches().contains(&80) {
        return Ok(());
    }
    let bytes = super::super::cubin::bytes("attention_native", 80)
        .context("attention_native sm_80 cubin missing")?;
    ensure!(&bytes[..4] == b"\x7fELF", "sm_80 cubin is not ELF");
    let path =
        std::env::temp_dir().join(format!("attn-sm80-check-80-{}.cubin", std::process::id()));
    std::fs::write(&path, bytes)?;
    let res_out = std::process::Command::new(sm80_cuobjdump_bin())
        .arg("-res-usage")
        .arg(&path)
        .output()
        .context("cuobjdump -res-usage sm_80")?;
    let sass_out = std::process::Command::new(sm80_cuobjdump_bin())
        .arg("-sass")
        .arg(&path)
        .output()
        .context("cuobjdump -sass sm_80")?;
    let _ = std::fs::remove_file(&path);
    ensure!(res_out.status.success() && sass_out.status.success());
    let res_text = String::from_utf8_lossy(&res_out.stdout);
    let sass_text = String::from_utf8_lossy(&sass_out.stdout);

    for removed in [
        "attention_prefill_d128_sm80",
        "attention_prefill_d128_bidirectional_sm80",
        "attention_prefill_d128_bidirectional_single_pv_sm80",
        "attention_prefill_d128_prefix_sm80",
        "attention_prefill_d128_window_sm80",
    ] {
        ensure!(
            !res_text.contains(&format!("Function {removed}:")),
            "{removed} should not be compiled in sm_80 cubin"
        );
    }

    for sym in sm80_syms {
        let rmarker = format!("Function {sym}:");
        let rrest = res_text
            .find(&rmarker)
            .map(|i| &res_text[i + rmarker.len()..])
            .with_context(|| format!("{sym} missing from sm_80 res-usage"))?;
        let rblock = &rrest[..rrest.find("Function ").unwrap_or(rrest.len())];
        let field = |name: &str| -> Result<u32> {
            rblock
                .split_whitespace()
                .find_map(|w| w.strip_prefix(name)?.parse().ok())
                .with_context(|| format!("{sym} missing {name}"))
        };
        let (reg, stack, local) = (field("REG:")?, field("STACK:")?, field("LOCAL:")?);
        let smarker = format!("Function : {sym}\n");
        let sstart = sass_text
            .find(&smarker)
            .with_context(|| format!("{sym} missing from sm_80 SASS"))?
            + smarker.len();
        let srest = &sass_text[sstart..];
        let sbody = &srest[..srest.find("Function :").unwrap_or(srest.len())];
        let ops: Vec<&str> = sbody
            .split_whitespace()
            .map(|w| w.trim_end_matches(';'))
            .filter(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
            .collect();
        let hmma = ops
            .iter()
            .filter(|o| o.starts_with("HMMA.16816.F32.BF16"))
            .count();
        let ldgsts = ops.iter().filter(|o| o.starts_with("LDGSTS.")).count();
        let ldsm = ops.iter().filter(|o| o.starts_with("LDSM.")).count();
        let spills = ops
            .iter()
            .filter(|&&o| {
                o == "STL" || o.starts_with("STL.") || o == "LDL" || o.starts_with("LDL.")
            })
            .count();
        println!(
            "SM80_ATTN_SASS sym={sym} REG={reg} STACK={stack} LOCAL={local} HMMA={hmma} LDGSTS={ldgsts} LDSM={ldsm} SPILLS={spills}"
        );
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
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU lease; Ampere sm_80 164-KiB D512/D256 F64 oracle & negative control"]
fn sm80_164k_attention_matches_oracle_gpu() -> Result<()> {
    let ctx = crate::backend::cuda::cubin::test_context(0)?;
    let sm = super::super::cubin::capability(&ctx)?;
    let optin = super::super::optin_shared_bytes(&ctx)?;
    ensure!(
        sm == 80 && optin >= SM80_D512_SMEM_BYTES as usize,
        "RUNNER_FAIL sm80 164-KiB attention gate requires sm_80 (got sm_{sm}, optin={optin})"
    );
    // SAFETY: all allocations, copies and launches use this one stream.
    unsafe {
        ctx.disable_event_tracking();
    }
    let stream = ctx.new_stream()?;
    let make_vec = |len: usize, seed: usize| -> Vec<bf16> {
        (0..len)
            .map(|i| {
                bf16::from_f32(
                    (((i * 17 + seed * 31) as f64 * 0.618_033_988_749_894_9).sin() * 0.35) as f32,
                )
            })
            .collect()
    };

    #[derive(Clone, Copy)]
    enum Sm80Mode {
        Causal,
        Bidir,
        ScoredCausal,
        ScoredBidir,
        ScoredWindow(usize),
        Symmetric(usize, usize),
        Blocks(usize),
    }
    let cases = [
        (
            "d512_causal",
            512usize,
            4usize,
            2usize,
            131usize,
            131usize,
            Sm80Mode::ScoredCausal,
        ),
        ("d512_bidir", 512, 4, 2, 131, 131, Sm80Mode::ScoredBidir),
        ("d256_causal", 256, 4, 2, 197, 197, Sm80Mode::Causal),
        ("d256_bidir", 256, 4, 2, 197, 197, Sm80Mode::Bidir),
        (
            "d256_scored_causal",
            256,
            4,
            2,
            131,
            131,
            Sm80Mode::ScoredCausal,
        ),
        (
            "d256_scored_bidir",
            256,
            4,
            2,
            131,
            131,
            Sm80Mode::ScoredBidir,
        ),
        (
            "d256_window",
            256,
            4,
            2,
            131,
            131,
            Sm80Mode::ScoredWindow(37),
        ),
        (
            "d256_symmetric",
            256,
            4,
            2,
            131,
            131,
            Sm80Mode::Symmetric(29, 31),
        ),
        ("d256_blocks", 256, 4, 2, 131, 131, Sm80Mode::Blocks(43)),
    ];

    for (label, d, hq, hkv, rows, keys, mode) in cases {
        let scored = matches!(
            mode,
            Sm80Mode::ScoredCausal
                | Sm80Mode::ScoredBidir
                | Sm80Mode::ScoredWindow(_)
                | Sm80Mode::Symmetric(_, _)
                | Sm80Mode::Blocks(_)
        );
        let causal = matches!(
            mode,
            Sm80Mode::Causal
                | Sm80Mode::ScoredCausal
                | Sm80Mode::ScoredWindow(_)
                | Sm80Mode::Blocks(_)
        );
        let window_left = match mode {
            Sm80Mode::ScoredWindow(w) | Sm80Mode::Symmetric(w, _) | Sm80Mode::Blocks(w) => Some(w),
            _ => None,
        };
        let window_right = match mode {
            Sm80Mode::Symmetric(_, r) => Some(r),
            _ => None,
        };
        let prefix = None;
        let use_blocks = matches!(mode, Sm80Mode::Blocks(_));
        let scale_f64 = if scored && d == 256 {
            0.0825f64
        } else {
            (d as f64).powf(-0.5)
        };
        let scale = scale_f64 as f32;
        let mut flash = if scored {
            let score = Score {
                scale,
                window_left,
                window_right,
            };
            Flash::new_with_score(Arc::clone(&stream), rows, hq, hkv, d, score, keys)?
        } else {
            Flash::new(Arc::clone(&stream), rows, hq, hkv, d)?
        };
        ensure!(
            flash.threads == SM80_164K_THREADS,
            "RUNNER_FAIL expected sm_80 256T path for {label}"
        );
        let q_h = make_vec(rows * hq * d, d + 1);
        let k_h = make_vec(hkv * keys * d, d + 7);
        let v_h = make_vec(hkv * keys * d, d + 13);
        let q_d = stream.clone_htod(&q_h)?;
        let k_d = stream.clone_htod(&k_h)?;
        let v_d = stream.clone_htod(&v_h)?;
        let mut out_d = stream.alloc_zeros::<bf16>(rows * hq * d)?;
        let blocks_h = use_blocks.then(|| {
            let mut b = vec![0u32; rows * 2];
            for pos in 16..64 {
                b[pos * 2] = 16;
                b[pos * 2 + 1] = 64;
            }
            for pos in 80..112 {
                b[pos * 2] = 80;
                b[pos * 2 + 1] = 112;
            }
            b
        });
        let blocks_d = blocks_h
            .as_ref()
            .map(|b| stream.clone_htod(b))
            .transpose()?;
        let shape = Shape {
            rows,
            start: 0,
            q_heads: hq,
            kv_heads: hkv,
            capacity: keys,
            head_dim: d,
            causal,
            window_left,
        };
        flash.run_masked(Query {
            q: &q_d,
            q_row_stride: hq * d,
            k: &k_d,
            v: &v_d,
            out: &mut out_d,
            shape,
            keys,
            prefix,
            image_blocks: blocks_d.as_ref().map(|b| (b, 0usize)),
        })?;
        let got = stream.clone_dtoh(&out_d)?;
        let got_lse = stream.clone_dtoh(&flash.lse)?;
        let (want, want_lse) = sm80_ref_f64(
            &q_h,
            &k_h,
            &v_h,
            shape,
            scale_f64,
            Sm80RefMask {
                keys,
                prefix,
                window_right,
                image_blocks: blocks_h.as_deref(),
            },
        );
        let mut max_abs = 0.0f64;
        let mut sq = 0.0f64;
        for (g, &w) in got.iter().zip(&want) {
            let e = (f64::from(g.to_f32()) - w).abs();
            max_abs = max_abs.max(e);
            sq += e * e;
        }
        let rms = (sq / want.len() as f64).sqrt();
        let lse_max = got_lse
            .iter()
            .zip(&want_lse)
            .map(|(&g, &w)| (f64::from(g) - w).abs())
            .fold(0.0f64, f64::max);
        println!(
            "SM80_ATTN_GPU label={label} d={d} max_abs={max_abs:e} rms={rms:e} lse_max={lse_max:e}"
        );
        ensure!(
            max_abs <= 2.5e-2 && rms <= 3.5e-3 && lse_max <= 2.5e-2,
            "DEFECT sm80 {label} max_abs={max_abs:e} rms={rms:e} lse_max={lse_max:e}"
        );
        let mut v_flip = v_h.clone();
        for h in 0..hkv {
            for r in 0..keys {
                let idx = (h * keys + r) * d + (d - 1);
                v_flip[idx] = bf16::from_f32(-v_flip[idx].to_f32());
            }
        }
        let v_flip_d = stream.clone_htod(&v_flip)?;
        flash.run_masked(Query {
            q: &q_d,
            q_row_stride: hq * d,
            k: &k_d,
            v: &v_flip_d,
            out: &mut out_d,
            shape,
            keys,
            prefix,
            image_blocks: blocks_d.as_ref().map(|b| (b, 0usize)),
        })?;
        let got_flip = stream.clone_dtoh(&out_d)?;
        let diff = got
            .iter()
            .zip(&got_flip)
            .map(|(a, b)| (f64::from(a.to_f32()) - f64::from(b.to_f32())).abs())
            .fold(0.0f64, f64::max);
        ensure!(
            diff > 0.1,
            "RUNNER_FAIL sm80 last-dim V sign-flip control escaped for {label}: {diff:e}"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn d128_bidirectional_rows_cubin_is_spill_free() -> Result<()> {
    struct DropFile(std::path::PathBuf);
    impl Drop for DropFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let arches = super::super::cubin::arches();
    ensure!(!arches.is_empty(), "no CUDA architectures compiled");
    let symbol = "attention_prefill_d128_bidirectional_rows";
    for &sm in arches {
        let bytes = super::super::cubin::bytes("attention_native", sm)
            .with_context(|| format!("attention_native sm_{sm} cubin missing"))?;
        let path = std::env::temp_dir().join(format!(
            "attention-native-rows-sm{sm}-{}.cubin",
            std::process::id()
        ));
        let _guard = DropFile(path.clone());
        std::fs::write(&path, bytes)?;
        let res_out = std::process::Command::new(sm90_cuobjdump_bin())
            .arg("-res-usage")
            .arg(&path)
            .output()
            .context("cuobjdump -res-usage")?;
        ensure!(
            res_out.status.success(),
            "cuobjdump -res-usage failed for sm_{sm}: {}",
            String::from_utf8_lossy(&res_out.stderr)
        );
        let res_text = String::from_utf8_lossy(&res_out.stdout);
        let (reg, stack, local) = sm90_function_resources(&res_text, symbol)?;
        let sass_out = std::process::Command::new(sm90_cuobjdump_bin())
            .arg("-sass")
            .arg(&path)
            .output()
            .context("cuobjdump -sass")?;
        ensure!(
            sass_out.status.success(),
            "cuobjdump -sass failed for sm_{sm}: {}",
            String::from_utf8_lossy(&sass_out.stderr)
        );
        let sass_text = String::from_utf8_lossy(&sass_out.stdout);
        let body = sm90_function_sass(&sass_text, symbol)
            .with_context(|| format!("sm_{sm} missing SASS for {symbol}"))?;
        let mut hmma = 0usize;
        let mut spills = 0usize;
        for line in body.lines() {
            let Some((_, rhs)) = line.split_once("*/") else {
                continue;
            };
            for tok in rhs.split_whitespace() {
                let op = tok.trim_end_matches(';');
                if op.starts_with("HMMA.") {
                    hmma += 1;
                } else if op == "STL"
                    || op.starts_with("STL.")
                    || op == "LDL"
                    || op.starts_with("LDL.")
                {
                    spills += 1;
                }
            }
        }
        println!(
            "ATTN_D128_ROWS_SASS sm_{sm} HMMA={hmma} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
        );
        let max_reg = if sm == 80 { 168 } else { 255 };
        ensure!(
            hmma > 0 && reg <= max_reg && stack == 0 && local == 0 && spills == 0,
            "sm_{sm} {symbol} HMMA={hmma} REG={reg} (max {max_reg}) STACK={stack} LOCAL={local} SPILLS={spills}"
        );
    }
    Ok(())
}
