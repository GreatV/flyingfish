use super::*;
use crate::backend::cuda::contracts::view;

const HIDDEN: usize = 5120;
const INTERMEDIATE: usize = 2304;
const LIMIT: f32 = 10.0;
const OUTPUT_ULP_TOL: u32 = 1;
const OUTPUT_ABS_TOL: f64 = 0.1;

use crate::test_support::w4a8::{ExpertHost, pattern, w4a8_oracle_row};

fn sm120_cuobjdump_bin() -> std::path::PathBuf {
    if let Some(home) = std::env::var_os("CUDA_HOME") {
        let candidate = std::path::Path::new(&home).join("bin/cuobjdump");
        if candidate.is_file() {
            return candidate;
        }
    }
    std::path::PathBuf::from("cuobjdump")
}

fn sm120_function_sass<'a>(dump: &'a str, name: &str) -> Option<&'a str> {
    let marker = format!("Function : {name}\n");
    let start = dump.find(&marker)? + marker.len();
    let rest = &dump[start..];
    let end = rest.find("Function :").unwrap_or(rest.len());
    Some(&rest[..end])
}

fn sm120_function_resources(dump: &str, function: &str) -> Result<(u32, u32, u32)> {
    let marker = format!("Function {function}:");
    let rest = dump
        .find(&marker)
        .map(|start| &dump[start + marker.len()..])
        .with_context(|| format!("{function} resources missing"))?;
    let end = rest.find("Function ").unwrap_or(rest.len());
    let block = &rest[..end];
    let field = |name: &str| -> Result<u32> {
        block
            .split_whitespace()
            .find_map(|word| word.strip_prefix(name)?.parse().ok())
            .with_context(|| format!("{function} missing {name}"))
    };
    Ok((field("REG:")?, field("STACK:")?, field("LOCAL:")?))
}

#[test]
fn moe_prefill_w4a8_sm120_tile_schedule_and_scale_contract() -> Result<()> {
    assert!(moe_prefill_w4a8_sm120_eligible(120));
    assert!(moe_prefill_w4a8_sm120_eligible(121));
    for sm in [75, 80, 86, 89, 90] {
        assert!(!moe_prefill_w4a8_sm120_eligible(sm));
    }
    validate_ue8m0_scales("expert0.gate_scales", &[0x00, 0x7f, 0xfe])?;
    let err = validate_ue8m0_scales("expert0.down_scales", &[0x7f, 0xff])
        .unwrap_err()
        .to_string();
    assert!(err.contains("expert0.down_scales") && err.contains("scale[1]"));
    assert_eq!(moe_prefill_w4a8_max_m_tiles(512, 6, 384, 32)?, 480);
    assert_eq!(moe_prefill_w4a8_max_m_tiles(2048, 6, 384, 32)?, 768);
    assert_eq!(moe_prefill_w4a8_max_m_tiles(4096, 6, 384, 64)?, 768);
    assert_eq!(moe_prefill_w4a8_max_m_tiles(17, 6, 384, 32)?, 102);
    let bytes = moe_prefill_w4a8_sm120_scratch_bytes(2048, 6, 384, 5120, 2304)?;
    assert!(bytes > 100_000_000 && bytes < 115_000_000);
    assert!(moe_prefill_w4a8_sm120_scratch_bytes(16, 6, 384, 5120, 32).is_err());
    let ex = ExpertHost::new(1, 64, 64);
    let x: Vec<bf16> = (0..64)
        .map(|i| bf16::from_f32((pattern(i, 0.25) * 4.0) as f32))
        .collect();
    let clamped = w4a8_oracle_row(&x, &ex, 0.75, 2.0, true);
    let unclamped = w4a8_oracle_row(&x, &ex, 0.75, 2.0, false);
    let clamp_diff = clamped
        .iter()
        .zip(&unclamped)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    ensure!(
        clamp_diff > 1.0,
        "SwiGLU clamp control escaped: diff={clamp_diff:e}"
    );
    Ok(())
}

#[test]
fn moe_prefill_w4a8_sm120_cubin_is_qmma_sf_and_spill_free() -> Result<()> {
    if cubin::arches().contains(&89) {
        ensure!(
            cubin::bytes("moe_prefill_mxfp4_sm120", 89).is_none(),
            "moe_prefill_mxfp4_sm120 unexpectedly present for sm_89"
        );
    }
    for sm in [120, 121]
        .into_iter()
        .filter(|sm| cubin::arches().contains(sm))
    {
        let bytes = cubin::bytes("moe_prefill_mxfp4_sm120", sm)
            .with_context(|| format!("moe_prefill_mxfp4_sm120 sm_{sm} cubin missing"))?;
        ensure!(&bytes[..4] == b"\x7fELF", "sm_120 cubin is not ELF");
        let path = std::env::temp_dir().join(format!(
            "moe-prefill-mxfp4-sm120-gate-{}.cubin",
            std::process::id()
        ));
        std::fs::write(&path, bytes).context("write sm_120 cubin")?;
        let sass_out = std::process::Command::new(sm120_cuobjdump_bin())
            .arg("-sass")
            .arg(&path)
            .output()
            .context("cuobjdump -sass")?;
        let res_out = std::process::Command::new(sm120_cuobjdump_bin())
            .arg("-res-usage")
            .arg(&path)
            .output()
            .context("cuobjdump -res-usage")?;
        let _ = std::fs::remove_file(&path);
        ensure!(sass_out.status.success() && res_out.status.success());
        let sass_text = String::from_utf8_lossy(&sass_out.stdout);
        let res_text = String::from_utf8_lossy(&res_out.stdout);
        for (symbol, want_qmma, min_ldsm, max_reg) in [
            (MOE_W4A8_SM120_ACT_QUANT, 0usize, 0usize, 64u32),
            (MOE_W4A8_SM120_COUNT_SCAN, 0, 0, 64),
            (MOE_W4A8_SM120_PERMUTE, 0, 0, 80),
            (MOE_W4A8_SM120_GATE_UP_M32, 16, 10, 128),
            (MOE_W4A8_SM120_GATE_UP_M64, 32, 12, 128),
            (MOE_W4A8_SM120_DOWN_M32, 8, 6, 128),
            (MOE_W4A8_SM120_DOWN_M64, 16, 8, 128),
        ] {
            let body = sm120_function_sass(&sass_text, symbol)
                .with_context(|| format!("{symbol} missing from sm_120 SASS"))?;
            let ops: Vec<&str> = body
                .split_whitespace()
                .map(|w| w.trim_end_matches(';'))
                .filter(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
                .collect();
            let qmma = ops
                .iter()
                .filter(|o| o.starts_with("QMMA.SF.16832.F32.E4M3.E2M1.E8"))
                .count();
            let ldsm = ops.iter().filter(|o| o.starts_with("LDSM.")).count();
            let spills = ops
                .iter()
                .filter(|&&o| {
                    o == "STL" || o.starts_with("STL.") || o == "LDL" || o.starts_with("LDL.")
                })
                .count();
            let (reg, stack, local) = sm120_function_resources(&res_text, symbol)?;
            println!(
                "SM120_MOE_W4A8_SASS sm={sm} {symbol} QMMA={qmma} LDSM={ldsm} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
            );
            ensure!(
                qmma == want_qmma
                    && ldsm >= min_ldsm
                    && reg <= max_reg
                    && stack == 0
                    && local == 0
                    && spills == 0,
                "sm_120 {symbol} failed SASS/resource gate: QMMA={qmma}/{want_qmma} LDSM={ldsm} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "GPU lease; Blackwell sm_120a DeepSeek-V4.1 W4A8 grouped MoE prefill F64 oracle"]
fn moe_prefill_w4a8_sm120_matches_oracle_and_controls_gpu() -> Result<()> {
    let ctx = crate::backend::cuda::cubin::test_context(0)?;
    let sm = cubin::capability(&ctx)?;
    ensure!(
        moe_prefill_w4a8_sm120_eligible(sm),
        "RUNNER_FAIL sm_120 W4A8 MoE prefill gate requires the sm12x family (got sm_{sm})"
    );
    // SAFETY: all allocations, copies and launches use this one stream.
    unsafe {
        ctx.disable_event_tracking();
    }
    let stream = ctx.new_stream()?;
    let ops = MoePrefillW4A8Sm120::new(&ctx)?;

    let num_experts = 4usize;
    let top_k = 2usize;
    let experts_host: Vec<ExpertHost> = (0..num_experts)
        .map(|e| ExpertHost::new(e * 7 + 1, HIDDEN, INTERMEDIATE))
        .collect();
    let mut dev_bufs = Vec::new();
    let mut slot_table = vec![0u64; num_experts * 6];
    for (e, ex) in experts_host.iter().enumerate() {
        validate_ue8m0_scales("gate", &ex.gate_scales)?;
        validate_ue8m0_scales("up", &ex.up_scales)?;
        validate_ue8m0_scales("down", &ex.down_scales)?;
        let bufs = [
            stream.clone_htod(&ex.gate_codes)?,
            stream.clone_htod(&ex.gate_scales)?,
            stream.clone_htod(&ex.up_codes)?,
            stream.clone_htod(&ex.up_scales)?,
            stream.clone_htod(&ex.down_codes)?,
            stream.clone_htod(&ex.down_scales)?,
        ];
        for (j, b) in bufs.iter().enumerate() {
            slot_table[e * 6 + j] = view(b, &stream, 0, [b.len() as u32], [1])?.ptr;
        }
        dev_bufs.push(bufs);
    }
    let slots_d = stream.clone_htod(&slot_table)?;
    let valid_d = stream.clone_htod(&vec![1u32; num_experts])?;

    for (rows, use_m64) in [(17usize, false), (64, false), (129, true)] {
        let x_host: Vec<bf16> = (0..rows * HIDDEN)
            .map(|i| bf16::from_f32((pattern(i + rows * 13, 0.11) * 0.2) as f32))
            .collect();
        let mut ids_host = vec![0i32; rows * top_k];
        let mut rw_host = vec![0.0f32; rows * top_k];
        for r in 0..rows {
            let e0 = (r * 3) % num_experts;
            let e1 = (e0 + 1 + (r % (num_experts - 1))) % num_experts;
            ids_host[r * top_k] = e0 as i32;
            ids_host[r * top_k + 1] = e1 as i32;
            rw_host[r * top_k] = 0.55 + 0.03 * (r % 5) as f32;
            rw_host[r * top_k + 1] = 0.45 - 0.02 * (r % 4) as f32;
        }
        let x_d = stream.clone_htod(&x_host)?;
        let ids_d = stream.clone_htod(&ids_host)?;
        let rw_d = stream.clone_htod(&rw_host)?;
        let scratch_len = moe_prefill_w4a8_sm120_scratch_bytes(
            rows as u32,
            top_k as u32,
            num_experts as u32,
            HIDDEN as u32,
            INTERMEDIATE as u32,
        )? as usize;
        let scratch_d = stream.alloc_zeros::<u8>(scratch_len)?;
        let contrib_d = stream.alloc_zeros::<bf16>(rows * top_k * HIDDEN)?;

        let launch_once = || -> Result<()> {
            let mut contrib_v = TensorMut(view(
                &contrib_d,
                &stream,
                0,
                [rows as u32, top_k as u32, HIDDEN as u32],
                [(top_k * HIDDEN) as u64, HIDDEN as u64, 1],
            )?);
            ops.run_with_tile(
                &stream,
                MoePrefillW4A8Dispatch {
                    x: view(
                        &x_d,
                        &stream,
                        0,
                        [rows as u32, HIDDEN as u32],
                        [HIDDEN as u64, 1],
                    )?,
                    ids: view(
                        &ids_d,
                        &stream,
                        0,
                        [rows as u32, top_k as u32],
                        [top_k as u64, 1],
                    )?,
                    route_weights: view(
                        &rw_d,
                        &stream,
                        0,
                        [rows as u32, top_k as u32],
                        [top_k as u64, 1],
                    )?,
                    slots: view(
                        &slots_d,
                        &stream,
                        0,
                        [num_experts as u32, SLOT_POINTERS],
                        [u64::from(SLOT_POINTERS), 1],
                    )?,
                    slot_valid: view(&valid_d, &stream, 0, [num_experts as u32], [1])?,
                    intermediate: INTERMEDIATE as u32,
                    swiglu_limit: LIMIT,
                    contributions: &mut contrib_v,
                },
                &view(&scratch_d, &stream, 0, [scratch_len as u32], [1])?,
                use_m64,
            )
        };

        launch_once()?;
        let eager = stream.clone_dtoh(&contrib_d)?;

        stream.begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )?;
        launch_once()?;
        let graph = stream
            .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
            .context("empty sm_120 W4A8 MoE graph")?;
        graph.launch()?;
        let replay = stream.clone_dtoh(&contrib_d)?;
        ensure!(
            eager
                .iter()
                .zip(&replay)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "DEFECT rows={rows} use_m64={use_m64} graph/eager mismatch"
        );

        // Score sample boundary rows against exact F64 oracle under frozen w4a8.rs limits.
        for &r in &[0usize, rows / 2, rows - 1] {
            for c in 0..top_k {
                let e = ids_host[r * top_k + c] as usize;
                let want_f64 = w4a8_oracle_row(
                    &x_host[r * HIDDEN..(r + 1) * HIDDEN],
                    &experts_host[e],
                    rw_host[r * top_k + c],
                    LIMIT,
                    true,
                );
                let got_slice = &eager[(r * top_k + c) * HIDDEN..(r * top_k + c + 1) * HIDDEN];
                for d in 0..HIDDEN {
                    let got = got_slice[d];
                    let want = bf16::from_f32(want_f64[d] as f32);
                    let (dist, _, _) = crate::verify::bf16_ulp_max(
                        &format!("sm120.r{r}.c{c}.d{d}"),
                        &[got],
                        &[want],
                        None,
                    )?;
                    let abs = (f64::from(got.to_f32()) - want_f64[d]).abs();
                    ensure!(
                        u32::from(dist) <= OUTPUT_ULP_TOL || abs <= OUTPUT_ABS_TOL,
                        "DEFECT sm120 rows={rows} m64={use_m64} r={r} c={c} d={d} ulp={dist} abs={abs:e}"
                    );
                }
            }
        }

        // Discriminating controls on rows=17: swapped nibbles & shifted scales.
        if rows == 17 {
            let swapped_gc: Vec<u8> = experts_host[0]
                .gate_codes
                .iter()
                .map(|&b| (b >> 4) | ((b & 0x0f) << 4))
                .collect();
            let swapped_d = stream.clone_htod(&swapped_gc)?;
            let mut bad_table = slot_table.clone();
            bad_table[0] = view(&swapped_d, &stream, 0, [swapped_d.len() as u32], [1])?.ptr;
            let bad_slots_d = stream.clone_htod(&bad_table)?;
            let mut contrib_v = TensorMut(view(
                &contrib_d,
                &stream,
                0,
                [rows as u32, top_k as u32, HIDDEN as u32],
                [(top_k * HIDDEN) as u64, HIDDEN as u64, 1],
            )?);
            ops.run_with_tile(
                &stream,
                MoePrefillW4A8Dispatch {
                    x: view(
                        &x_d,
                        &stream,
                        0,
                        [rows as u32, HIDDEN as u32],
                        [HIDDEN as u64, 1],
                    )?,
                    ids: view(
                        &ids_d,
                        &stream,
                        0,
                        [rows as u32, top_k as u32],
                        [top_k as u64, 1],
                    )?,
                    route_weights: view(
                        &rw_d,
                        &stream,
                        0,
                        [rows as u32, top_k as u32],
                        [top_k as u64, 1],
                    )?,
                    slots: view(
                        &bad_slots_d,
                        &stream,
                        0,
                        [num_experts as u32, SLOT_POINTERS],
                        [u64::from(SLOT_POINTERS), 1],
                    )?,
                    slot_valid: view(&valid_d, &stream, 0, [num_experts as u32], [1])?,
                    intermediate: INTERMEDIATE as u32,
                    swiglu_limit: LIMIT,
                    contributions: &mut contrib_v,
                },
                &view(&scratch_d, &stream, 0, [scratch_len as u32], [1])?,
                false,
            )?;
            let bad_got = stream.clone_dtoh(&contrib_d)?;
            let diff = eager[..HIDDEN]
                .iter()
                .zip(&bad_got[..HIDDEN])
                .map(|(a, b)| (f64::from(a.to_f32()) - f64::from(b.to_f32())).abs())
                .fold(0.0f64, f64::max);
            ensure!(
                diff > OUTPUT_ABS_TOL,
                "RUNNER_FAIL swapped-nibble control escaped: diff={diff:e}"
            );
            let mut shifted_gs = experts_host[0].gate_scales.clone();
            shifted_gs.rotate_left(1);
            let shifted_d = stream.clone_htod(&shifted_gs)?;
            let mut bad_scale_table = slot_table.clone();
            bad_scale_table[1] = view(&shifted_d, &stream, 0, [shifted_d.len() as u32], [1])?.ptr;
            let bad_scale_slots_d = stream.clone_htod(&bad_scale_table)?;
            let mut contrib_v = TensorMut(view(
                &contrib_d,
                &stream,
                0,
                [rows as u32, top_k as u32, HIDDEN as u32],
                [(top_k * HIDDEN) as u64, HIDDEN as u64, 1],
            )?);
            ops.run_with_tile(
                &stream,
                MoePrefillW4A8Dispatch {
                    x: view(
                        &x_d,
                        &stream,
                        0,
                        [rows as u32, HIDDEN as u32],
                        [HIDDEN as u64, 1],
                    )?,
                    ids: view(
                        &ids_d,
                        &stream,
                        0,
                        [rows as u32, top_k as u32],
                        [top_k as u64, 1],
                    )?,
                    route_weights: view(
                        &rw_d,
                        &stream,
                        0,
                        [rows as u32, top_k as u32],
                        [top_k as u64, 1],
                    )?,
                    slots: view(
                        &bad_scale_slots_d,
                        &stream,
                        0,
                        [num_experts as u32, SLOT_POINTERS],
                        [u64::from(SLOT_POINTERS), 1],
                    )?,
                    slot_valid: view(&valid_d, &stream, 0, [num_experts as u32], [1])?,
                    intermediate: INTERMEDIATE as u32,
                    swiglu_limit: LIMIT,
                    contributions: &mut contrib_v,
                },
                &view(&scratch_d, &stream, 0, [scratch_len as u32], [1])?,
                false,
            )?;
            let scale_got = stream.clone_dtoh(&contrib_d)?;
            let scale_diff = eager[..HIDDEN]
                .iter()
                .zip(&scale_got[..HIDDEN])
                .map(|(a, b)| (f64::from(a.to_f32()) - f64::from(b.to_f32())).abs())
                .fold(0.0f64, f64::max);
            ensure!(
                scale_diff > OUTPUT_ABS_TOL,
                "RUNNER_FAIL shifted-scale control escaped: diff={scale_diff:e}"
            );
        }
        println!("SM120_MOE_W4A8_CASE rows={rows} use_m64={use_m64} graph_exact=true status=PASS");
    }
    let _keep = dev_bufs;
    println!("PASS SM120_MOE_W4A8_PREFILL shapes=3 controls=swapped_nibble");
    Ok(())
}
