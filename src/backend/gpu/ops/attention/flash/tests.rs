use super::*;
#[cfg(feature = "cuda")]
use crate::backend::gpu::tma::TensorMapElement::{Bf16, U8};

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

mod tma;

struct FlashOracle<'a> {
    q: &'a [bf16],
    k: &'a [bf16],
    v: &'a [bf16],
    rows: usize,
    keys: usize,
    capacity: usize,
    q_pitch: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    scale: f64,
    fp16: bool,
}

fn flash_decode_word(v: bf16, fp16: bool) -> f64 {
    if fp16 {
        f64::from(half::f16::from_bits(v.to_bits()).to_f32())
    } else {
        v.to_f64()
    }
}

fn flash_f64_oracle(
    spec: &FlashOracle<'_>,
    mut visible_key: impl FnMut(usize, usize) -> bool,
) -> (Vec<f64>, Vec<f64>) {
    let mut ref_out = Vec::with_capacity(spec.rows * spec.hq * spec.d);
    let mut ref_lse = Vec::with_capacity(spec.rows * spec.hq);
    for row in 0..spec.rows {
        let valid: Vec<usize> = (0..spec.keys).filter(|&k| visible_key(row, k)).collect();
        for h in 0..spec.hq {
            let kvh = h * spec.hkv / spec.hq;
            let mut scores = Vec::with_capacity(valid.len());
            for &k_idx in &valid {
                let mut dot = 0.0f64;
                for dim in 0..spec.d {
                    let qv =
                        flash_decode_word(spec.q[row * spec.q_pitch + h * spec.d + dim], spec.fp16);
                    let kv = flash_decode_word(
                        spec.k[(kvh * spec.capacity + k_idx) * spec.d + dim],
                        spec.fp16,
                    );
                    dot += qv * kv;
                }
                scores.push(dot * spec.scale);
            }
            let max_score = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - max_score).exp()).collect();
            let sum: f64 = weights.iter().sum();
            ref_lse.push(max_score + sum.ln());
            for dim in 0..spec.d {
                let acc: f64 = weights
                    .iter()
                    .zip(&valid)
                    .map(|(w, &k_idx)| {
                        (w / sum)
                            * flash_decode_word(
                                spec.v[(kvh * spec.capacity + k_idx) * spec.d + dim],
                                spec.fp16,
                            )
                    })
                    .sum();
                ref_out.push(acc);
            }
        }
    }
    (ref_out, ref_lse)
}

fn case_f64_oracle(
    case: &Case,
    q: &[bf16],
    k: &[bf16],
    v: &[bf16],
    fp16: bool,
) -> (Vec<f64>, Vec<f64>) {
    let scale = f64::from(case.scale.unwrap_or_else(|| {
        if case.d == 256 {
            0.0625
        } else {
            std::f32::consts::FRAC_1_SQRT_2 / 8.0
        }
    }));
    flash_f64_oracle(
        &FlashOracle {
            q,
            k,
            v,
            rows: case.rows,
            keys: case.keys,
            capacity: case.capacity,
            q_pitch: case.pitch,
            hq: case.hq,
            hkv: case.hkv,
            d: case.d,
            scale,
            fp16,
        },
        |r, key| visible(case, r, key),
    )
}

fn sm75_encode(fp16: bool, x: f32) -> bf16 {
    if fp16 {
        bf16::from_bits(half::f16::from_f32(x).to_bits())
    } else {
        bf16::from_f32(x)
    }
}

fn encode_exact_half(fp16: bool, value: bf16) -> Result<bf16> {
    if !fp16 {
        return Ok(value);
    }
    let f = value.to_f32();
    let h = half::f16::from_f32(f);
    ensure!(
        h.is_finite() && h.to_f32() == f,
        "sm75 FP16 conversion is not bit-exact for BF16 value {f} (0x{:04x})",
        value.to_bits()
    );
    Ok(bf16::from_bits(h.to_bits()))
}

fn score_binding_bounds(fp16: bool, probability: f64) -> Result<(bf16, bf16, bf16)> {
    let encode = |x: f64| {
        if fp16 {
            bf16::from_bits(half::f16::from_f64(x).to_bits())
        } else {
            bf16::from_f64(x)
        }
    };
    let expected = encode(probability);
    let lo = encode(probability * (1.0 - 0.0001));
    let hi = encode(probability * (1.0 + 0.0001));
    if fp16 {
        ensure!(
            lo.to_bits() <= expected.to_bits()
                && expected.to_bits() <= hi.to_bits()
                && hi.to_bits() - lo.to_bits() <= 1,
            "score fixture spans more than 1 FP16 ULP across the 0.0001 relative margin"
        );
    } else {
        ensure!(
            lo == expected && hi == expected,
            "score fixture is too close to a BF16 rounding boundary"
        );
    }
    Ok((lo, expected, hi))
}

#[cfg(feature = "cuda")]
fn sm75_fill_q(fp16: bool, rows: usize, hq: usize, d: usize, gain: f32) -> Vec<bf16> {
    let mut q = vec![sm75_encode(fp16, 0.0); rows * hq * d];
    for r in 0..rows {
        for h in 0..hq {
            for c in 0..d {
                let x = (((r * 7 + h * 13 + c * 17) % 29) as f32 - 14.0) * gain;
                q[(r * hq + h) * d + c] = sm75_encode(fp16, x);
            }
        }
    }
    q
}

#[cfg(feature = "cuda")]
fn sm75_fill_kv(
    fp16: bool,
    hkv: usize,
    cap: usize,
    d: usize,
    k_gain: f32,
    v_gain: f32,
) -> (Vec<bf16>, Vec<bf16>) {
    let mut k = vec![sm75_encode(fp16, 0.0); hkv * cap * d];
    let mut v = vec![sm75_encode(fp16, 0.0); hkv * cap * d];
    for kv in 0..hkv {
        for pos in 0..cap {
            for c in 0..d {
                let kv_val = (((kv * 11 + pos * 19 + c * 23) % 31) as f32 - 15.0) * k_gain;
                let vv_val = (((kv * 5 + pos * 29 + c * 7) % 37) as f32 - 18.0) * v_gain;
                k[(kv * cap + pos) * d + c] = sm75_encode(fp16, kv_val);
                v[(kv * cap + pos) * d + c] = sm75_encode(fp16, vv_val);
            }
        }
    }
    (k, v)
}

#[cfg(feature = "cuda")]
fn sm75_max_err(
    actual: &[bf16],
    spec: &FlashOracle<'_>,
    visible_key: impl FnMut(usize, usize) -> bool,
) -> f32 {
    let (want, _) = flash_f64_oracle(spec, visible_key);
    actual
        .iter()
        .zip(&want)
        .map(|(&got, &exp)| (flash_decode_word(got, spec.fp16) as f32 - exp as f32).abs())
        .fold(0.0f32, f32::max)
}

#[cfg(feature = "cuda")]
#[test]
fn attention_cubin_sass_and_occupancy() -> Result<()> {
    use crate::test_support::sass::{
        dump_cubin, function_resources, function_sass, sass_ops, spill_count,
    };
    let specs: [(&str, u32, u32); 19] = [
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
    for &sm in crate::backend::gpu::cubin::arches() {
        let bytes = crate::backend::gpu::cubin::bytes("attention", sm)
            .with_context(|| format!("missing attention cubin for sm_{sm}"))?;
        checked += 1;
        let (sass, res) = dump_cubin(&format!("attn-sm{sm}"), bytes)?;
        let rw_sym = "relative_window_attention_d128";
        let rw_body =
            function_sass(&sass, rw_sym).with_context(|| format!("sm_{sm} missing {rw_sym}"))?;
        let (rw_reg, rw_stack, rw_local) = function_resources(&res, rw_sym)?;
        let rw_ops = sass_ops(rw_body);
        let rw_bars = rw_ops
            .iter()
            .filter(|op| **op == "BAR.SYNC" || op.starts_with("BAR.SYNC."))
            .count();
        let rw_spills = spill_count(&rw_ops);
        ensure!(
            rw_bars == 2 && rw_stack == 0 && rw_local == 0 && rw_spills == 0 && rw_reg <= 64,
            "sm_{sm} {rw_sym} REG={rw_reg} BAR={rw_bars} STACK={rw_stack} LOCAL={rw_local} SPILLS={rw_spills}"
        );
        for (symbol, max_reg, max_reg_89) in specs {
            let body = function_sass(&sass, symbol)
                .with_context(|| format!("sm_{sm} missing {symbol}"))?;
            let (reg, stack, local) = function_resources(&res, symbol)?;
            let ops = sass_ops(body);
            let ex2 = ops.iter().filter(|op| op.starts_with("MUFU.EX2")).count();
            // Exclude stackless intra-function CALL.REL.NOINC warp-shuffle thunks emitted by ptxas.
            let calls = ops
                .iter()
                .filter(|op| op.starts_with("CALL") && !op.starts_with("CALL.REL.NOINC"))
                .count();
            let spills = spill_count(&ops);
            let reg_limit = if sm == 89 {
                max_reg_89
            } else if sm >= 80 {
                max_reg
            } else {
                255
            };
            ensure!(
                stack == 0
                    && local == 0
                    && spills == 0
                    && calls == 0
                    && ex2 >= 2
                    && reg <= reg_limit,
                "sm_{sm} {symbol} REG={reg} (max {reg_limit}) STACK={stack} LOCAL={local} SPILLS={spills} EX2={ex2} CALL={calls}"
            );
            if matches!(symbol, "flash_decode_phase1_q1" | "flash_decode_phase1_q2") {
                let (want_ldgs, q_loads) = if symbol == "flash_decode_phase1_q1" {
                    (5usize, 1usize)
                } else {
                    (4usize, 2usize)
                };
                let ldgs: Vec<usize> = ops
                    .iter()
                    .enumerate()
                    .filter_map(|(i, op)| op.starts_with("LDG.E.128").then_some(i))
                    .collect();
                ensure!(
                    ldgs.len() == want_ldgs,
                    "sm_{sm} {symbol} expected {want_ldgs} LDG.E.128 ops, got {}",
                    ldgs.len()
                );
                let ffmas_between = ops[ldgs[q_loads]..ldgs[want_ldgs - 1]]
                    .iter()
                    .filter(|op| **op == "FFMA" || op.starts_with("FFMA."))
                    .count();
                ensure!(
                    ffmas_between == 0,
                    "sm_{sm} {symbol} serialized K/V loads: {ffmas_between} FFMA ops between loop LDG.E.128"
                );
            }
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
fn sm90_attention_cubin_is_wgmma_tma_and_spill_free() -> Result<()> {
    use crate::test_support::sass::{
        dump_cubin, function_resources, function_sass, sass_ops, spill_count,
    };
    if crate::backend::gpu::cubin::arches().contains(&89) {
        ensure!(
            crate::backend::gpu::cubin::bytes("attention_sm90", 89).is_none(),
            "attention_sm90 unexpectedly present for sm_89"
        );
    }
    if !crate::backend::gpu::cubin::arches().contains(&90) {
        return Ok(());
    }
    let bytes = crate::backend::gpu::cubin::bytes("attention_sm90", 90)
        .context("attention_sm90 sm_90 cubin missing")?;
    let (sass_text, res_text) = dump_cubin("attn-sm90-all", bytes)?;
    for (symbol, want_gmma, min_utmaldg) in [
        (SM90_D128_SINGLE_PV, 24usize, 20usize),
        (SM90_D128_CAUSAL, 40, 20),
        (SM90_D128_BIDIR, 40, 20),
        (SM90_D128_PREFIX, 40, 20),
        (SM90_D128_WINDOW, 40, 20),
        (SM90_D64_WINDOWS_SINGLE_PV, 12, 12),
        (SM90_D256_CAUSAL, 32, 12),
        (SM90_D256_BIDIR, 32, 12),
        (SM90_D256_WINDOW, 32, 12),
        (SM90_D256_SYMMETRIC, 32, 12),
        (SM90_D512_CAUSAL, 32, 24),
        (SM90_D512_BIDIR, 32, 24),
    ] {
        let body = function_sass(&sass_text, symbol)
            .with_context(|| format!("{symbol} missing from sm_90 SASS"))?;
        let ops = sass_ops(body);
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
        let spills = spill_count(&ops);
        let (reg, stack, local) = function_resources(&res_text, symbol)?;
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
fn sm90_check_controls(
    stream: &Arc<CudaStream>,
    ctrl_case: &Case,
    causal_bound: &serde_json::Value,
    bidir_bound: &serde_json::Value,
    normalized: bool,
) -> Result<(f64, f64)> {
    let (ref_out, causal_out, max_lim) = sm90_verify_case_gpu(stream, ctrl_case, causal_bound)?;
    let mut buffers = ctrl_case.buffers(stream)?;
    let q_host = stream.clone_dtoh(&buffers.q)?;
    let mut shifted_q = q_host.clone();
    for r in 0..ctrl_case.rows {
        let src = (r + 1) % ctrl_case.rows;
        shifted_q[r * ctrl_case.pitch..(r + 1) * ctrl_case.pitch]
            .copy_from_slice(&q_host[src * ctrl_case.pitch..(src + 1) * ctrl_case.pitch]);
    }
    stream.memcpy_htod(&shifted_q, &mut buffers.q)?;
    let mut op = ctrl_case.binding(stream)?;
    ctrl_case.run(&mut op, &mut buffers)?;
    let shifted_actual: Vec<f64> = stream.clone_dtoh(&buffers.out)?
        [..ctrl_case.rows * ctrl_case.hq * ctrl_case.d]
        .iter()
        .map(|v| v.to_f64())
        .collect();
    let (qshift_err, _) = errors(&shifted_actual, &ref_out, normalized)?;
    ensure!(
        qshift_err > max_lim,
        "RUNNER_FAIL sm90 D{} 1-row Q shift control escaped: err={qshift_err:e}",
        ctrl_case.d
    );
    let mut bidir_case = ctrl_case.clone();
    bidir_case.mode = "bidirectional".into();
    let (_, bidir_out, _) = sm90_verify_case_gpu(stream, &bidir_case, bidir_bound)?;
    let causal_f64: Vec<f64> = causal_out[..ctrl_case.rows * ctrl_case.hq * ctrl_case.d]
        .iter()
        .map(|v| v.to_f64())
        .collect();
    let bidir_f64: Vec<f64> = bidir_out[..ctrl_case.rows * ctrl_case.hq * ctrl_case.d]
        .iter()
        .map(|v| v.to_f64())
        .collect();
    let (mask_diff, _) = errors(&causal_f64, &bidir_f64, normalized)?;
    ensure!(
        mask_diff > max_lim,
        "RUNNER_FAIL sm90 D{} causal-vs-bidir control escaped: diff={mask_diff:e}",
        ctrl_case.d
    );
    Ok((qshift_err, mask_diff))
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
    let (ref_out, ref_lse) = case_f64_oracle(case, &q_host, &k_host, &v_host, false);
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
    let ctx = crate::backend::gpu::cubin::test_context(0)?;
    let sm = crate::backend::gpu::cubin::capability(&ctx)?;
    ensure!(
        sm == 90,
        "RUNNER_FAIL sm90 D128 gate requires sm_90 (got sm_{sm})"
    );
    let optin = crate::backend::gpu::optin_shared_bytes(&ctx)?;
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
        "../../../../../../tests/fixtures/attention_reference.json"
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
    let (qshift_err, mask_diff) = sm90_check_controls(
        &stream,
        &ctrl_case,
        &limits["limits"]["128-causal"],
        &limits["limits"]["128-bidirectional"],
        true,
    )?;
    println!(
        "PASS SM90_D128_PREFILL cases={} qshift_err={qshift_err:e} mask_diff={mask_diff:e} controls=2",
        cases.len()
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU lease; H100 sm_90a D256 causal/bidir/window/symmetric equivalence"]
fn sm90_d256_all_modes_gpu() -> Result<()> {
    let ctx = crate::backend::gpu::cubin::test_context(0)?;
    let sm = crate::backend::gpu::cubin::capability(&ctx)?;
    ensure!(
        sm == 90,
        "RUNNER_FAIL sm90 D256 gate requires sm_90 (got sm_{sm})"
    );
    let optin = crate::backend::gpu::optin_shared_bytes(&ctx)?;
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
        "../../../../../../tests/fixtures/attention_reference.json"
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
    let (qshift_err, mask_diff) = sm90_check_controls(
        &stream,
        &ctrl_case,
        &limits["limits"]["256-causal"],
        &limits["limits"]["256-bidirectional"],
        true,
    )?;
    println!(
        "PASS SM90_D256_PREFILL cases={} qshift_err={qshift_err:e} mask_diff={mask_diff:e} controls=2",
        cases.len()
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU lease; H100 sm_90a D512 causal/bidir/device-position equivalence"]
fn sm90_d512_causal_bidir_and_device_position_gpu() -> Result<()> {
    let ctx = crate::backend::gpu::cubin::test_context(0)?;
    let sm = crate::backend::gpu::cubin::capability(&ctx)?;
    ensure!(
        sm == 90,
        "RUNNER_FAIL sm90 D512 gate requires sm_90 (got sm_{sm})"
    );
    let optin = crate::backend::gpu::optin_shared_bytes(&ctx)?;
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
        "../../../../../../tests/fixtures/attention_reference.json"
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
    for start in [3usize, 512, 701] {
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
        let (ref_out, _) = case_f64_oracle(&dyn_case, &q_pos, &k_pos, &v_pos, false);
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
    let (qshift_err, mask_diff) = sm90_check_controls(&stream, &ctrl_case, bound, bound, false)?;
    println!(
        "PASS SM90_D512_PREFILL cases={} pos_starts=3 qshift_err={qshift_err:e} mask_diff={mask_diff:e} controls=2",
        cases.len()
    );
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
#[ignore = "GPU lease; flash_decode phase1 overlap/exp2/merge equivalence"]
fn flash_decode_phase1_overlap_exp2_merge_gpu() -> Result<()> {
    use crate::backend::gpu::DevicePtr;
    use crate::backend::gpu::contracts::Scratch;
    use crate::backend::gpu::contracts::TensorMut;
    use crate::backend::gpu::contracts::view;
    use crate::backend::gpu::ops::attention::decode::CausalDecodeD512;
    use crate::backend::gpu::ops::attention::decode::CausalDecodeD512Input;
    use crate::backend::gpu::ops::attention::decode::RingDecode;
    use crate::backend::gpu::ops::attention::decode::RingDecodeInput;

    let ctx = crate::backend::gpu::cubin::test_context(0)?;
    #[cfg(feature = "cuda")]
    unsafe {
        ctx.disable_event_tracking();
    }
    let s = ctx.new_stream()?;
    let module = crate::backend::gpu::cubin::module(&ctx, "attention")?;
    let p2 = module.load_function("flash_decode_phase2")?;
    let mq_p2 = module.load_function("flash_decode_mq_phase2")?;
    #[cfg(feature = "cuda")]
    let fp16 = crate::backend::gpu::cubin::capability(&ctx)? < 80;
    #[cfg(not(feature = "cuda"))]
    let fp16 = false;
    let decode = |x: bf16| flash_decode_word(x, fp16);
    let (max_lim, rms_lim) = (2.5e-2f64, 4.0e-3f64);
    let pat = |n: usize, seed: usize| -> Vec<bf16> {
        (0..n)
            .map(|i| {
                let v = ((i * 37 + seed * 53 + 17) % 1009) as i32 - 504;
                sm75_encode(fp16, v as f32 / 256.0)
            })
            .collect()
    };
    let ring_ref = |q: &[bf16],
                    k: &[bf16],
                    v: &[bf16],
                    dims: [usize; 5],
                    span: [usize; 3],
                    scale: f64|
     -> (Vec<f64>, Vec<f64>) {
        let [hq, hkv, d, cap, ring] = dims;
        let [first_pos, len, _] = span;
        flash_f64_oracle(
            &FlashOracle {
                q,
                k,
                v,
                rows: 1,
                keys: ring,
                capacity: cap,
                q_pitch: hq * d,
                hq,
                hkv,
                d,
                scale,
                fp16,
            },
            |_, cpos| (0..len).any(|pos| (first_pos + pos) % ring == cpos),
        )
    };

    for &(qp, threads) in &[(1usize, 128u32), (1, 256), (2, 128), (2, 256)] {
        let f = module.load_function(&format!("flash_decode_phase1_q{qp}"))?;
        let smem = qp * (threads as usize / 32) * 130 * 4;
        let active = f.occupancy_max_active_blocks_per_multiprocessor(threads, smem, None)?;
        println!(
            "FD_P1_OCCUPANCY qp={qp} threads={threads} smem={smem} active_blocks_per_sm={active}"
        );
    }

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
        (1, 128, 7),
        (1, 256, 137),
        (2, 128, 7),
        (2, 256, 137),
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
        let raw_out = s.clone_dtoh(&out_dev)?;
        let out_bytes: Vec<u8> = raw_out
            .iter()
            .flat_map(|x| x.to_bits().to_le_bytes())
            .collect();
        let bits_sha = crate::generate::prefix_state::sha256(&out_bytes);
        let got: Vec<f64> = raw_out.iter().map(|&x| decode(x)).collect();
        let (want, _) = ring_ref(
            &qh,
            &kh,
            &vh,
            [hq, hkv, d, cap, cap],
            [0, len, 0],
            1.0 / 128.0f64.sqrt(),
        );
        let (m, r) = errors(&got, &want, false)?;
        println!(
            "FD_P1_GPU d128 qp={qp} threads={threads} len={len} max={m:e} rms={r:e} sha256={bits_sha}"
        );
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

    // 1b. D=128 MHA production shape (LoopVL: hq=12, hkv=12, gqa=1, chunk=192, len=1025, threads=256).
    {
        let (l_hq, l_hkv, l_d, l_cap, l_chunk, l_len, l_threads) = (
            12usize, 12usize, 128usize, 1152usize, 192usize, 1025usize, 256u32,
        );
        let l_qh = pat(l_hq * l_d, 71);
        let l_kh = pat(l_hkv * l_cap * l_d, 83);
        let l_vh = pat(l_hkv * l_cap * l_d, 97);
        let l_q = s.clone_htod(&l_qh)?;
        let l_k = s.clone_htod(&l_kh)?;
        let l_v = s.clone_htod(&l_vh)?;
        let mut l_out = s.alloc_zeros::<bf16>(l_hq * l_d)?;
        let l_nchunks = l_len.div_ceil(l_chunk) as u32;
        let mut l_scratch = s.alloc_zeros::<f32>(l_hq * l_cap.div_ceil(l_chunk) * 130)?;
        let l_len_dev = s.clone_htod(&[l_len as i32])?;
        let p1 = module.load_function("flash_decode_phase1_q1")?;
        let (hq_i, hkv_i, gqa_i, d_i, hs_i, ps_i, ch_i) = (
            l_hq as i32,
            l_hkv as i32,
            1i32,
            l_d as i32,
            (l_cap * l_d) as i32,
            l_d as i32,
            l_chunk as i32,
        );
        unsafe {
            s.launch_builder(&p1)
                .arg(&l_q)
                .arg(&l_k)
                .arg(&l_v)
                .arg(&mut l_scratch)
                .arg(&l_len_dev)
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
                    grid_dim: (l_nchunks, l_hq as u32, 1),
                    block_dim: (l_threads, 1, 1),
                    shared_mem_bytes: ((l_threads as usize / 32) * 130 * 4) as u32,
                })?;
            s.launch_builder(&p2)
                .arg(&mut l_scratch)
                .arg(&mut l_out)
                .arg(&l_len_dev)
                .arg(&hq_i)
                .arg(&hkv_i)
                .arg(&gqa_i)
                .arg(&d_i)
                .arg(&ch_i)
                .launch(LaunchConfig {
                    grid_dim: (l_hq as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: ((2 * l_nchunks + 256) * 4),
                })?;
        }
        let raw_out = s.clone_dtoh(&l_out)?;
        let out_bytes: Vec<u8> = raw_out
            .iter()
            .flat_map(|x| x.to_bits().to_le_bytes())
            .collect();
        let bits_sha = crate::generate::prefix_state::sha256(&out_bytes);
        let got: Vec<f64> = raw_out.iter().map(|&x| decode(x)).collect();
        let (want, _) = ring_ref(
            &l_qh,
            &l_kh,
            &l_vh,
            [l_hq, l_hkv, l_d, l_cap, l_cap],
            [0, l_len, 0],
            1.0 / 128.0f64.sqrt(),
        );
        let (m, r) = errors(&got, &want, false)?;
        println!(
            "FD_P1_GPU d128_loopvl qp=1 threads={l_threads} len={l_len} max={m:e} rms={r:e} sha256={bits_sha}"
        );
        ensure!(
            m <= max_lim && r <= rms_lim,
            "DEFECT d128_loopvl qp=1 len={l_len} max={m:e} rms={r:e}"
        );
        let mut bad_v = l_vh.clone();
        bad_v.rotate_left(l_cap * l_d);
        let bad_v_dev = s.clone_htod(&bad_v)?;
        unsafe {
            s.launch_builder(&p1)
                .arg(&l_q)
                .arg(&l_k)
                .arg(&bad_v_dev)
                .arg(&mut l_scratch)
                .arg(&l_len_dev)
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
                    grid_dim: (l_nchunks, l_hq as u32, 1),
                    block_dim: (l_threads, 1, 1),
                    shared_mem_bytes: ((l_threads as usize / 32) * 130 * 4) as u32,
                })?;
            s.launch_builder(&p2)
                .arg(&mut l_scratch)
                .arg(&mut l_out)
                .arg(&l_len_dev)
                .arg(&hq_i)
                .arg(&hkv_i)
                .arg(&gqa_i)
                .arg(&d_i)
                .arg(&ch_i)
                .launch(LaunchConfig {
                    grid_dim: (l_hq as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: ((2 * l_nchunks + 256) * 4),
                })?;
        }
        let wrong: Vec<f64> = s.clone_dtoh(&l_out)?.iter().map(|&x| decode(x)).collect();
        let (wm, _) = errors(&wrong, &want, false)?;
        ensure!(
            wm > max_lim,
            "RUNNER_FAIL d128_loopvl V-head control did not fail: wm={wm:e}"
        );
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
        let (want, _) = ring_ref(
            &qh,
            &k_win,
            &v_win,
            [hq, hkv, d, ring, ring],
            [first_pos, len, 0],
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
        for pos_val in [1i32, 157i32] {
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
            let (want, want_lse) = ring_ref(
                &q256,
                &k256,
                &v256,
                [heads, kv, 256, ring, ring],
                [first_pos, len, 0],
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
            let (want, want_lse) = ring_ref(
                &q256,
                &k256,
                &v256,
                [heads, kv, 256, ring, ring],
                [first_pos, len, 0],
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
        for pos_val in [1i32, 137i32] {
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
            let (want, want_lse) = ring_ref(
                &q512,
                &k512,
                &v512,
                [heads, kv, 512, cap512, cap512],
                [0, len, 0],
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
            let (want, want_lse) = ring_ref(
                &q512,
                &k512,
                &v512,
                [heads, kv, 512, cap512, cap512],
                [0, len, 0],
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
        for qp in [2usize, 8] {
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
                    ring_ref(
                        q_slice,
                        &kh,
                        &vh,
                        [hq, hkv, d, cap, cap],
                        [0, l_pref + qi + 1, 0],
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

mod prefill;

mod prefill_turing;

mod prefill_d256;

mod reference;

#[cfg(feature = "cuda")]
#[test]
fn flash_native_shared_mem_and_admission_guards() {
    assert_eq!(d256_dynamic_shared_bytes(75), 65_536);
    assert_eq!(d256_dynamic_shared_bytes(80), 98_304);
    assert_eq!(d512_dynamic_shared_bytes(75), 57_344);
    assert_eq!(d512_dynamic_shared_bytes(80), 90_112);
    assert!(Flash::q128_qrow_occupancy_ok(2, 3, 64));
    assert!(!Flash::q128_qrow_occupancy_ok(1, 3, 64));
    assert!(Flash::q128_qrow_occupancy_ok(2, 2, 128));
    assert!(!Flash::q128_qrow_occupancy_ok(1, 2, 128));
    assert!(native_d128(56, 8, 128));
    assert!(!native_d128(10, 4, 128));
    assert!(!native_d128(56, 0, 128));
    assert!(!native_d128(56, 8, 256));
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU lease; Ampere sm_80 164-KiB D512/D256 F64 oracle & negative control"]
fn sm80_164k_attention_matches_oracle_gpu() -> Result<()> {
    let ctx = crate::backend::gpu::cubin::test_context(0)?;
    let sm = crate::backend::gpu::cubin::capability(&ctx)?;
    let optin = crate::backend::gpu::optin_shared_bytes(&ctx)?;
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
        let (want, want_lse) = flash_f64_oracle(
            &FlashOracle {
                q: &q_h,
                k: &k_h,
                v: &v_h,
                rows,
                keys,
                capacity: keys,
                q_pitch: hq * d,
                hq,
                hkv,
                d,
                scale: scale_f64,
                fp16: false,
            },
            |r, c| {
                let lo = window_left.map_or(0, |w| r.saturating_sub(w));
                let hi = if let Some(blocks) = blocks_h.as_deref() {
                    (blocks[r * 2 + 1] as usize).max(r + 1).min(keys)
                } else if let Some(right) = window_right {
                    (r + right + 1).min(keys)
                } else if !causal {
                    keys
                } else {
                    (r + 1).min(keys)
                };
                c >= lo && c < hi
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
        let lse_max = (0..rows)
            .flat_map(|r| {
                let gl = &got_lse;
                let wl = &want_lse;
                (0..hq).map(move |h| (f64::from(gl[h * rows + r]) - wl[r * hq + h]).abs())
            })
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
use reference::*;
