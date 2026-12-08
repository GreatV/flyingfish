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

#[test]
fn d512_dynamic_shared_bytes_fits_turing_and_preserves_ampere_plus() {
    assert_eq!(d512_dynamic_shared_bytes(75), 57_344);
    assert!(d512_dynamic_shared_bytes(75) <= 65_536);
    for sm in [80, 86, 89, 90, 120] {
        assert_eq!(d512_dynamic_shared_bytes(sm), 90_112);
    }
}

#[cfg(feature = "cuda")]
#[test]
fn d512_sm75_all_kernels_are_hmma1688_and_spill_free() -> Result<()> {
    let Some(bytes) = super::super::cubin::bytes("attention_native", 75) else {
        return Ok(());
    };
    let cuobjdump = std::env::var_os("CUDA_HOME")
        .map(|h| std::path::Path::new(&h).join("bin/cuobjdump"))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| std::path::PathBuf::from("cuobjdump"));
    let path = std::env::temp_dir().join(format!(
        "attention-native-d512-sm75-{}.cubin",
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
    for (symbol, min_hmma, min_ldsm, min_bar, max_reg) in [
        (
            "attention_prefill_d512",
            128usize,
            40usize,
            1usize,
            255usize,
        ),
        ("attention_prefill_d512_bidirectional", 128, 40, 1, 255),
        ("attention_partial_d512", 128, 40, 1, 255),
        ("attention_merge_d512", 0, 0, 0, 128),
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
        let spills = ops
            .iter()
            .filter(|op| {
                **op == "STL" || op.starts_with("STL.") || **op == "LDL" || op.starts_with("LDL.")
            })
            .count();
        println!(
            "ATTN_SM75_D512_SASS {symbol} HMMA1688={hmma} LDSM={ldsm} BAR={bar} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
        );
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
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn d512_sm75_prefill_bidir_and_split_gpu() -> Result<()> {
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
    let (d, hq, hkv, scale, tol) = (512usize, 4usize, 2usize, 1.0 / 512.0f32.sqrt(), 0.035f32);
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
    let fill_q = |rows: usize| -> Vec<bf16> {
        let mut q = vec![encode(0.0); rows * hq * d];
        for r in 0..rows {
            for h in 0..hq {
                for c in 0..d {
                    let x = (((r * 7 + h * 13 + c * 17) % 29) as f32 - 14.0) * 0.03;
                    q[(r * hq + h) * d + c] = encode(x);
                }
            }
        }
        q
    };
    let fill_kv = |cap: usize| -> (Vec<bf16>, Vec<bf16>) {
        let mut k = vec![encode(0.0); hkv * cap * d];
        let mut v = vec![encode(0.0); hkv * cap * d];
        for kv in 0..hkv {
            for pos in 0..cap {
                for c in 0..d {
                    let kv_val = (((kv * 11 + pos * 19 + c * 23) % 31) as f32 - 15.0) * 0.03;
                    let vv_val = (((kv * 5 + pos * 29 + c * 7) % 37) as f32 - 18.0) * 0.05;
                    k[(kv * cap + pos) * d + c] = encode(kv_val);
                    v[(kv * cap + pos) * d + c] = encode(vv_val);
                }
            }
        }
        (k, v)
    };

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
        let spec = RefSpec {
            q: &q_host,
            k: &k_host,
            v: &v_host,
            rows,
            keys,
            cap,
            hq,
            hkv,
            scale,
        };
        let err = max_err(&got, &spec, &|r, pos| !causal || pos <= st + r);
        ensure!(err <= tol, "d512 causal={causal} err={err}");
        if !causal {
            let wrong_err = max_err(&got, &spec, &|r, pos| pos <= r);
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
    let spec_s = RefSpec {
        q: &q_s,
        k: &k_s,
        v: &v_s,
        rows: rows_s,
        keys: start_s + rows_s,
        cap: cap_s,
        hq,
        hkv,
        scale,
    };
    let err_s = max_err(&got_s, &spec_s, &|r, pos| pos <= start_s + r);
    ensure!(err_s <= tol, "d512 split partial+merge err={err_s}");
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA GPU"]
fn masked_f32_attention_keeps_tile_and_window_bounds_gpu() -> Result<()> {
    use crate::backend::cuda::contracts::{TensorMut, view};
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

#[test]
fn unit_window_excludes_first_expired_key() {
    assert!(Score::from_tokens(1.0, Some(0)).is_err());
    for tokens in [1usize, 512, 1024] {
        let score = Score::from_tokens(1.0, Some(tokens)).unwrap();
        let left = score.window_left.unwrap();
        for query in [0usize, tokens - 1, tokens, tokens + 1, 4095] {
            for key in 0..=query {
                assert_eq!(key >= query.saturating_sub(left), key + tokens > query);
            }
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
fn d128_single_pv_sm86_pipelined_sass_and_occupancy() -> Result<()> {
    let Some(bytes) = super::super::cubin::bytes("attention_native", 86) else {
        return Ok(());
    };
    let cuobjdump = std::env::var_os("CUDA_HOME")
        .map(|h| std::path::Path::new(&h).join("bin/cuobjdump"))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| std::path::PathBuf::from("cuobjdump"));
    let path = std::env::temp_dir().join(format!(
        "attention-native-sm86-{}.cubin",
        std::process::id()
    ));
    std::fs::write(&path, bytes).context("write attention_native sm_86 cubin")?;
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
        "cuobjdump -sass sm_86 failed: {}",
        String::from_utf8_lossy(&sass_out.stderr)
    );
    ensure!(
        res_out.status.success(),
        "cuobjdump -res-usage sm_86 failed: {}",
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
    let symbol = "attention_prefill_d128_bidirectional_single_pv";
    let marker = format!("Function : {symbol}\n");
    let pos = sass
        .find(&marker)
        .with_context(|| format!("sm_86 missing {symbol}"))?;
    let rest = &sass[pos + marker.len()..];
    let end = rest.find("Function :").unwrap_or(rest.len());
    let body = &rest[..end];
    let res_marker = format!("Function {symbol}:");
    let res_line = res
        .lines()
        .skip_while(|line| !line.contains(&res_marker))
        .nth(1)
        .with_context(|| format!("sm_86 missing res-usage for {symbol}"))?;
    let reg = parse_field(res_line, "REG:").context("sm_86 REG missing")?;
    let stack = parse_field(res_line, "STACK:").context("sm_86 STACK missing")?;
    let local = parse_field(res_line, "LOCAL:").context("sm_86 LOCAL missing")?;
    let shared = parse_field(res_line, "SHARED:").context("sm_86 SHARED missing")?;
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
            **op == "STL" || op.starts_with("STL.") || **op == "LDL" || op.starts_with("LDL.")
        })
        .count();
    let reg_per_warp = (reg * 32).div_ceil(256) * 256;
    let ctas_reg = 16_384 / reg_per_warp;
    let smem_cta = (49_152 + shared).div_ceil(1024) * 1024;
    let ctas_smem = 102_400 / smem_cta;
    let ctas = ctas_reg.min(ctas_smem).min(12);
    println!(
        "ATTN_SM86_SASS {symbol} REG={reg} CTAS={ctas} HMMA={hmma} LDSM={ldsm} STACK={stack} LOCAL={local} SHARED={shared} SPILLS={spills}"
    );
    ensure!(
        hmma == 256
            && ldsm == 144
            && stack == 0
            && local == 0
            && spills == 0
            && reg <= 168
            && ctas >= 2,
        "sm_86 {symbol} REG={reg} CTAS={ctas} HMMA={hmma} LDSM={ldsm} STACK={stack} LOCAL={local} SPILLS={spills}"
    );
    Ok(())
}

#[test]
fn native_d128_admits_integral_gqa() {
    for (heads, kv_heads) in [
        (16, 2),
        (16, 8),
        (12, 12),
        (32, 4),
        (56, 56),
        (32, 8),
        (64, 8),
        (56, 8),
    ] {
        assert!(
            native_d128(heads, kv_heads, 128),
            "D128 GQA {heads}/{kv_heads} must be native"
        );
    }
    assert!(!native_d128(56, 8, 256), "wrong head_dim");
    assert!(!native_d128(56, 8, 72), "wrong head_dim");
    assert!(!native_d128(10, 4, 128), "non-integral GQA");
    assert!(!native_d128(56, 0, 128), "zero kv heads");
    assert!(!native_d128(7, 8, 128), "more kv than q heads");
}

#[cfg(feature = "cuda")]
#[test]
fn d64_d72_d128_prefix_sm75_are_hmma1688_and_spill_free() -> Result<()> {
    let Some(bytes) = super::super::cubin::bytes("attention_native", 75) else {
        return Ok(());
    };
    let cuobjdump = std::env::var_os("CUDA_HOME")
        .map(|h| std::path::Path::new(&h).join("bin/cuobjdump"))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| std::path::PathBuf::from("cuobjdump"));
    let path = std::env::temp_dir().join(format!(
        "attention-native-d64-d72-d128-prefix-sm75-{}.cubin",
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
    for (symbol, min_hmma, min_ldsm) in [
        ("attention_prefill_d64_bidirectional", 192usize, 32usize),
        ("attention_prefill_d72_bidirectional", 384usize, 64usize),
        ("attention_prefill_d128_prefix", 384usize, 64usize),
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
        let spills = ops
            .iter()
            .filter(|op| {
                **op == "STL" || op.starts_with("STL.") || **op == "LDL" || op.starts_with("LDL.")
            })
            .count();
        println!(
            "ATTN_SM75_UNIT_A_SASS {symbol} HMMA1688={hmma} LDSM={ldsm} BAR={bar} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
        );
        ensure!(
            hmma >= min_hmma
                && ldsm >= min_ldsm
                && bar >= 1
                && (16..=255).contains(&reg)
                && stack == 0
                && local == 0
                && spills == 0,
            "sm_75 {symbol} HMMA1688={hmma} LDSM={ldsm} BAR={bar} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn d64_d72_d128_prefix_sm75_gpu() -> Result<()> {
    let ctx = crate::backend::cuda::cubin::test_context(0)?;
    let s = ctx.new_stream()?;
    let fp16 = super::super::cubin::capability(&ctx)? < 80;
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
        d: usize,
        scale: f32,
    }
    let max_err = |actual: &[bf16], spec: &RefSpec<'_>, visible: &dyn Fn(usize, usize) -> bool| {
        let group = spec.hq / spec.hkv;
        let d = spec.d;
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
    let fill_q = |rows: usize, hq: usize, d: usize| -> Vec<bf16> {
        let mut q = vec![encode(0.0); rows * hq * d];
        for r in 0..rows {
            for h in 0..hq {
                for c in 0..d {
                    let x = (((r * 7 + h * 13 + c * 17) % 29) as f32 - 14.0) * 0.05;
                    q[(r * hq + h) * d + c] = encode(x);
                }
            }
        }
        q
    };
    let fill_kv = |hkv: usize, cap: usize, d: usize| -> (Vec<bf16>, Vec<bf16>) {
        let mut k = vec![encode(0.0); hkv * cap * d];
        let mut v = vec![encode(0.0); hkv * cap * d];
        for kv in 0..hkv {
            for pos in 0..cap {
                for c in 0..d {
                    let kv_val = (((kv * 11 + pos * 19 + c * 23) % 31) as f32 - 15.0) * 0.05;
                    let vv_val = (((kv * 5 + pos * 29 + c * 7) % 37) as f32 - 18.0) * 0.06;
                    k[(kv * cap + pos) * d + c] = encode(kv_val);
                    v[(kv * cap + pos) * d + c] = encode(vv_val);
                }
            }
        }
        (k, v)
    };

    // 1 & 2. D64 bidirectional (4H/4KV) and D72 bidirectional (16H/16KV Qwen-VL shape).
    for (d, hq, scale) in [
        (64usize, 4usize, 0.125f32),
        (72usize, 16usize, 1.0 / 72.0f32.sqrt()),
    ] {
        let cap = 70usize;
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
        for rows in [31usize, 65] {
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
            let spec = RefSpec {
                q: &q_host,
                k: &k_host,
                v: &v_host,
                rows,
                keys: rows,
                cap,
                hq,
                hkv: hq,
                d,
                scale,
            };
            let err = max_err(&got, &spec, &|_, _| true);
            ensure!(err <= tol, "d{d} bidirectional rows={rows} err={err}");
        }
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
    let spec = RefSpec {
        q: &q_host,
        k: &k_host,
        v: &v_host,
        rows,
        keys: rows,
        cap,
        hq,
        hkv,
        d,
        scale,
    };
    let err = max_err(&got, &spec, &|r, pos| pos < prefix || pos <= r);
    ensure!(err <= tol, "d128 prefix={prefix} err={err}");
    let wrong_err = max_err(&got, &spec, &|r, pos| pos < 12 || pos <= r);
    ensure!(
        wrong_err > tol,
        "d128 prefix negative control did not fire: err={wrong_err}"
    );
    Ok(())
}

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
