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
