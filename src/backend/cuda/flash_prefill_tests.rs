#[test]
fn symmetric_window_radii_change_boundary_keys() {
    let (left, right) = window_radii(512);
    assert_eq!((left, right), (255, 256));
    let keys = 1000;
    assert!(symmetric_visible(0, 256, keys, left, right));
    assert!(!symmetric_visible(0, 257, keys, left, right));
    assert!(symmetric_visible(300, 45, keys, left, right));
    assert!(symmetric_visible(300, 556, keys, left, right));
    assert!(!symmetric_visible(300, 44, keys, left, right));
    assert!(!symmetric_visible(300, 557, keys, left, right));
    assert!(symmetric_visible(300, 44, keys, 256, 256));
    let (shift_left, shift_right) = (left - 1, right + 1);
    assert_eq!((shift_left, shift_right), (254, 257));
    assert!(!symmetric_visible(300, 45, keys, shift_left, shift_right));
    assert!(symmetric_visible(300, 46, keys, shift_left, shift_right));
    assert!(symmetric_visible(300, 557, keys, shift_left, shift_right));
}

#[cfg(feature = "cuda")]
#[test]
fn relative_window_attention_d128_cubin_has_two_barriers_and_no_spills() -> Result<()> {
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
    let symbol = "relative_window_attention_d128";
    let mut checked = 0usize;
    for &sm in super::super::cubin::arches() {
        let bytes = super::super::cubin::bytes("attention", sm)
            .with_context(|| format!("missing attention cubin for sm_{sm}"))?;
        checked += 1;
        let path = std::env::temp_dir().join(format!(
            "attention-rel-win-sm{sm}-{}.cubin",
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
        let bars = ops
            .iter()
            .filter(|op| **op == "BAR.SYNC" || op.starts_with("BAR.SYNC."))
            .count();
        let spills = ops
            .iter()
            .filter(|op| {
                **op == "STL" || op.starts_with("STL.") || **op == "LDL" || op.starts_with("LDL.")
            })
            .count();
        println!(
            "REL_WIN_SASS sm={sm} {symbol} REG={reg} BAR={bars} STACK={stack} LOCAL={local} SPILLS={spills}"
        );
        ensure!(
            bars == 2 && stack == 0 && local == 0 && spills == 0 && reg <= 64,
            "sm_{sm} {symbol} REG={reg} BAR={bars} (exp 2) STACK={stack} LOCAL={local} SPILLS={spills}"
        );
    }
    ensure!(
        checked > 0,
        "no compiled CUDA archs checked for attention cubin"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU lease; relative_window_attention_d128 equivalence"]
fn relative_window_attention_d128_warp_softmax_gpu() -> Result<()> {
    let ctx = crate::backend::cuda::cubin::test_context(0)?;
    unsafe {
        ctx.disable_event_tracking();
    }
    let s = ctx.new_stream()?;
    let func = super::super::cubin::module(&ctx, "attention")?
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

fn leading_tile_all_masked(query: usize, keys: usize, left: usize, right: usize) -> bool {
    let diagonal = (query / 64) * 64;
    let first = diagonal.saturating_sub(left) / 64 * 64;
    (0..64).all(|column| {
        let key = first + column;
        key >= keys || !symmetric_visible(query, key, keys, left, right)
    })
}

fn empty_tile_alpha(peak: f32, next: f32, scale: f32, guard: bool) -> f32 {
    let delta = peak - next;
    let mut alpha = if delta.is_nan() {
        f32::NAN
    } else {
        (delta * std::f32::consts::LOG2_E * scale).exp2()
    };
    if guard && next == f32::NEG_INFINITY {
        alpha = 0.0;
    }
    alpha
}

#[test]
fn mode6_masked_leading_tile_softmax_stays_finite() {
    let (left, right) = window_radii(512);
    let keys = 652;
    let query = 319;
    assert_eq!((left, right), (255, 256));
    assert!(leading_tile_all_masked(query, keys, left, right));
    assert!(symmetric_visible(query, query - left, keys, left, right));
    assert!(!symmetric_visible(query, 63, keys, left, right));
    let scale = 0.0625;
    let guarded = empty_tile_alpha(f32::NEG_INFINITY, f32::NEG_INFINITY, scale, true);
    let open = empty_tile_alpha(f32::NEG_INFINITY, f32::NEG_INFINITY, scale, false);
    assert!(guarded.is_finite());
    assert!(open.is_nan());
    assert_eq!(guarded, 0.0);
    let kernel = include_str!("../../../device/src/lib.rs");
    let wipe = kernel
        .find("alpha[row] = 0.0;")
        .expect("empty-tile alpha wipe");
    let before = &kernel[wipe.saturating_sub(256)..wipe];
    assert!(
        before.contains("MODE == 6"),
        "mode 6 empty tile leaves non-finite softmax"
    );
}

#[cfg(feature = "cuda")]
#[test]
fn d128_res_and_d256_sm80_sm120_pipelined_sass_and_occupancy() -> Result<()> {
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
    let active_ctas = |sm: u32, regs: usize, dyn_smem: usize, static_smem: usize| -> usize {
        let reg_per_warp = (regs * 32).div_ceil(256) * 256;
        let ctas_reg = 16_384 / reg_per_warp;
        let sm_smem = if sm == 80 { 167_936 } else { 102_400 };
        let smem_cta = (dyn_smem + static_smem).div_ceil(1024) * 1024;
        let ctas_smem = sm_smem / smem_cta;
        let max_ctas = if sm == 80 { 16 } else { 12 };
        ctas_reg.min(ctas_smem).min(max_ctas)
    };
    let specs: [(&str, usize, usize, usize, usize, usize); 14] = [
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
    for sm in [80u32, 120u32, 121u32] {
        let Some(bytes) = super::super::cubin::bytes("attention_native", sm) else {
            continue;
        };
        let path = std::env::temp_dir().join(format!(
            "attention-native-pipe-sm{sm}-{}.cubin",
            std::process::id()
        ));
        std::fs::write(&path, bytes).with_context(|| format!("write sm_{sm} cubin"))?;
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
        for (symbol, exp_hmma, exp_ldsm, dyn_smem, max_reg_80, max_reg_120) in specs {
            // sm_80 D=256 dispatches to 256T BQ=128 *_sm80 kernels (checked in sm80_164k_plan_and_cubin).
            if sm == 80 && dyn_smem == 98_304 {
                continue;
            }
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
            let shared = parse_field(res_line, "SHARED:")
                .with_context(|| format!("sm_{sm} {symbol} SHARED missing"))?;
            let ops: Vec<&str> = body
                .split_whitespace()
                .map(|w| w.trim_end_matches(';'))
                .filter(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
                .collect();
            let hmma = ops
                .iter()
                .filter(|op| op.starts_with("HMMA.16816."))
                .count();
            let ldsm = ops.iter().filter(|op| op.starts_with("LDSM.")).count();
            let spills = ops
                .iter()
                .filter(|op| {
                    **op == "STL"
                        || op.starts_with("STL.")
                        || **op == "LDL"
                        || op.starts_with("LDL.")
                })
                .count();
            let ctas = active_ctas(sm, reg, dyn_smem, shared);
            let max_reg = if sm == 80 { max_reg_80 } else { max_reg_120 };
            let min_ctas = if dyn_smem == 98_304 {
                1
            } else if sm == 80 && dyn_smem == 49_152 {
                3
            } else {
                2
            };
            println!(
                "ATTN_PIPE_SASS sm={sm} {symbol} REG={reg} CTAS={ctas} HMMA={hmma} LDSM={ldsm} STACK={stack} LOCAL={local} SPILLS={spills}"
            );
            ensure!(
                hmma == exp_hmma
                    && ldsm == exp_ldsm
                    && stack == 0
                    && local == 0
                    && spills == 0
                    && reg <= max_reg
                    && ctas >= min_ctas,
                "sm_{sm} {symbol} REG={reg} (max {max_reg}) CTAS={ctas} (min {min_ctas}) HMMA={hmma} (exp {exp_hmma}) LDSM={ldsm} (exp {exp_ldsm}) STACK={stack} LOCAL={local} SPILLS={spills}"
            );
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU lease; D128 residual and D256 pipelined equivalence"]
fn d128_res_and_d256_pipelined_gpu() -> Result<()> {
    let ctx = crate::backend::cuda::cubin::test_context(0)?;
    unsafe {
        ctx.disable_event_tracking();
    }
    let stream = ctx.new_stream()?;
    let sm = super::super::cubin::capability(&ctx)?;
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
        let inv_scale = f64::from(scale.unwrap_or_else(|| {
            if d == 256 {
                0.0625
            } else {
                std::f32::consts::FRAC_1_SQRT_2 / 8.0
            }
        }));
        let mut ref_out = Vec::with_capacity(rows * hq * d);
        let mut ref_lse = Vec::with_capacity(rows * hq);
        for row in 0..rows {
            for h in 0..hq {
                let kvh = h * hkv / hq;
                let valid: Vec<usize> = (0..keys).filter(|&k| visible(&case, row, k)).collect();
                let mut scores = Vec::with_capacity(valid.len());
                for &k_idx in &valid {
                    let mut dot = 0.0f64;
                    for dim in 0..d {
                        dot += q_host[row * case.pitch + h * d + dim].to_f64()
                            * k_host[(kvh * capacity + k_idx) * d + dim].to_f64();
                    }
                    scores.push(dot * inv_scale);
                }
                let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let w: Vec<f64> = scores.iter().map(|s| (s - max_s).exp()).collect();
                let sum: f64 = w.iter().sum();
                ref_lse.push(max_s + sum.ln());
                for dim in 0..d {
                    let acc: f64 = w
                        .iter()
                        .zip(&valid)
                        .map(|(wt, &k_idx)| {
                            (wt / sum) * v_host[(kvh * capacity + k_idx) * d + dim].to_f64()
                        })
                        .sum();
                    ref_out.push(acc);
                }
            }
        }
        let actual: Vec<f64> = out_host[..rows * hq * d]
            .iter()
            .map(|v| v.to_f64())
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
    let mut ref_out = Vec::with_capacity(rows * hq * d);
    for row in 0..rows {
        let lo = row.saturating_sub(window);
        let hi = (row + 1).max(blocks_host[row * 2 + 1] as usize).min(keys);
        for h in 0..hq {
            let kvh = h * hkv / hq;
            let mut scores = Vec::with_capacity(hi - lo);
            for k_idx in lo..hi {
                let mut dot = 0.0f64;
                for dim in 0..d {
                    dot += q_host[row * case.pitch + h * d + dim].to_f64()
                        * k_host[(kvh * capacity + k_idx) * d + dim].to_f64();
                }
                scores.push(dot * f64::from(scale));
            }
            let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let w: Vec<f64> = scores.iter().map(|s| (s - max_s).exp()).collect();
            let sum: f64 = w.iter().sum();
            for dim in 0..d {
                let acc: f64 = w
                    .iter()
                    .enumerate()
                    .map(|(off, wt)| {
                        (wt / sum) * v_host[(kvh * capacity + lo + off) * d + dim].to_f64()
                    })
                    .sum();
                ref_out.push(acc);
            }
        }
    }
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
fn vae_d64_window_f64_oracle(
    q: &[bf16],
    k: &[bf16],
    v: &[bf16],
    offsets: &[u32],
    pitch: usize,
) -> (Vec<f64>, Vec<f64>) {
    let rows = *offsets.last().unwrap_or(&0) as usize;
    let width = 32 * 64;
    let mut f64_out = vec![0.0f64; rows * width];
    let mut f64_lse = vec![0.0f64; rows * 32];
    for pair in offsets.windows(2) {
        let (first, end) = (pair[0] as usize, pair[1] as usize);
        let len = end - first;
        for local_row in 0..len {
            let row = first + local_row;
            for h in 0..32 {
                let scores: Vec<f64> = (first..end)
                    .map(|key| {
                        let dot: f64 = (0..64)
                            .map(|d| {
                                q[row * pitch + h * 64 + d].to_f64()
                                    * k[(h * rows + key) * 64 + d].to_f64()
                            })
                            .sum();
                        dot * 0.125
                    })
                    .collect();
                let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - max_s).exp()).collect();
                let sum: f64 = weights.iter().sum();
                f64_lse[first * 32 + h * len + local_row] = max_s + sum.ln();
                for d in 0..64 {
                    f64_out[row * width + h * 64 + d] = weights
                        .iter()
                        .enumerate()
                        .map(|(j, wt)| (wt / sum) * v[(h * rows + first + j) * 64 + d].to_f64())
                        .sum();
                }
            }
        }
    }
    (f64_out, f64_lse)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU lease; sm80/sm12x D64 video VAE q128 window equivalence and FP64 oracle"]
fn vae_d64_q128_windows_gpu() -> Result<()> {
    let ctx = crate::backend::cuda::cubin::test_context(0)?;
    unsafe {
        ctx.disable_event_tracking();
    }
    let stream = ctx.new_stream()?;
    let sm = super::super::cubin::capability(&ctx)?;
    ensure!(
        matches!(sm, 80 | 120 | 121),
        "vae_d64_q128_windows_gpu requires sm_80 or sm_12x (got sm_{sm})"
    );
    let limits: serde_json::Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/attention_reference.json"
    ))?;
    // Uniform-Q floor frozen from tests/fixtures/attention_reference.json limits["128-bidirectional"];
    // non-uniform periodic floor frozen from d128_res_and_d256_pipelined_gpu (3.0e-2, 4.0e-3, 2.0e-2).
    let uni_bound = &limits["limits"]["128-bidirectional"];
    let uni_limits = (
        uni_bound["output_max"]
            .as_f64()
            .context("128-bidirectional output_max missing")?,
        uni_bound["output_rms"]
            .as_f64()
            .context("128-bidirectional output_rms missing")?,
        uni_bound["lse_max"]
            .as_f64()
            .context("128-bidirectional lse_max missing")?,
    );
    let periodic_limits = (3.0e-2f64, 4.0e-3f64, 2.0e-2f64);
    let sentinel = bf16::from_f32(-123.5);
    let width = 32 * 64;
    let shapes: [(&str, &[usize], bool, bool); 7] = [
        ("boundary-64", &[64, 64], false, false),
        ("mixed-q128", &[1, 64, 65, 72, 73, 1797], false, false),
        ("video-b1", &[1797], false, false),
        ("video-b3", &[1797, 1797, 1797], false, false),
        ("small-17-19", &[17, 19], false, false),
        ("oracle-65-129", &[65, 129], false, true),
        ("uniform-129-65", &[129, 65], true, true),
    ];
    let mut controls = 0usize;
    for (name, lengths, uniform, check_f64) in shapes {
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
                        q[row * case.pitch + head * 64 + col] = if uniform {
                            bf16::ZERO
                        } else {
                            case.extended_value(position, head, col, b'q')
                        };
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
                let captured =
                    stream.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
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
            let (f64_out, f64_lse) = vae_d64_window_f64_oracle(&q, &k, &v, &offsets, case.pitch);
            let actual_out: Vec<f64> = got_out[..rows * width].iter().map(|x| x.to_f64()).collect();
            let actual_lse: Vec<f64> = got_lse[..rows * 32].iter().map(|&x| f64::from(x)).collect();
            let (out_max, out_rms) = errors(&actual_out, &f64_out, false)?;
            let (lse_max, _) = errors(&actual_lse, &f64_lse, false)?;
            let (lim_max, lim_rms, lim_lse) = if uniform { uni_limits } else { periodic_limits };
            println!(
                "VAE_D64_Q128_F64 name={name} uniform={uniform} out_max={out_max:e} out_rms={out_rms:e} lse_max={lse_max:e} limits=({lim_max:e},{lim_rms:e},{lim_lse:e})"
            );
            ensure!(
                out_max <= lim_max && out_rms <= lim_rms && lse_max <= lim_lse,
                "DEFECT {name} FP64 oracle out_max={out_max:e} out_rms={out_rms:e} lse_max={lse_max:e}"
            );
            if !uniform {
                op.bind_bf16_windows(&[0, u32::try_from(rows)?], true)?;
                ensure!(op.windows.as_ref().map(|w| w.symbol) == Some(VAE_D64_SINGLE_PV_Q128));
                case.run(&mut op, &mut buffers)?;
                let wrong_out = stream.clone_dtoh(&buffers.out)?;
                let wrong_bits = wrong_out[..rows * width]
                    .iter()
                    .zip(&got_out[..rows * width])
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let wrong_f64: Vec<f64> =
                    wrong_out[..rows * width].iter().map(|x| x.to_f64()).collect();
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
    }
    ensure!(controls == 1, "merged-window control count");
    println!(
        "PASS VAE_D64_Q128_WINDOWS_GPU sm={sm} shapes={} controls={controls} bit_diffs=0",
        shapes.len()
    );
    Ok(())
}
