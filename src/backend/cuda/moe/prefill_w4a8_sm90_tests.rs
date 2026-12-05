use super::*;
use crate::backend::cuda::contracts::view;
use crate::fp8::decode_e4m3;

const HIDDEN: usize = 5120;
const INTERMEDIATE: usize = 2304;
const LIMIT: f32 = 10.0;
const OUTPUT_ULP_TOL: u32 = 1;
const OUTPUT_ABS_TOL: f64 = 0.1;

const E2M1: [f64; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

use crate::test_support::w4a8::{ExpertHost, pattern, w4a8_oracle_row};

fn unpack_4nibbles_to_e4m3_cpu(p16: u32) -> u32 {
    let lut: [u8; 8] = [0x00, 0x30, 0x38, 0x3c, 0x40, 0x44, 0x48, 0x4c];
    let mut out = 0u32;
    for i in 0..4u32 {
        let nib = (p16 >> (i * 4)) & 0xf;
        let byte = lut[(nib & 7) as usize] | (((nib & 8) << 4) as u8);
        out |= u32::from(byte) << (i * 8);
    }
    out
}

use crate::test_support::sass::cuobjdump_bin as sm90_cuobjdump_bin;

use crate::test_support::sass::function_sass as sm90_function_sass;

use crate::test_support::sass::sm90_function_resources;

#[test]
fn moe_prefill_w4a8_sm90_bridge_swizzle_and_schedule_contract() -> Result<()> {
    assert!(moe_prefill_w4a8_sm90_eligible(90));
    for sm in [75, 80, 86, 89, 120] {
        assert!(!moe_prefill_w4a8_sm90_eligible(sm));
    }
    // Exhaustive 16-value E2M1 -> FP8 E4M3 exact bridge verification.
    for nib in 0u32..16 {
        let packed = nib | (nib << 4) | (nib << 8) | (nib << 12);
        let e4m3_word = unpack_4nibbles_to_e4m3_cpu(packed);
        for lane in 0..4 {
            let code = ((e4m3_word >> (lane * 8)) & 0xff) as u8;
            let got = f64::from(decode_e4m3(code));
            let want = E2M1[nib as usize];
            ensure!(
                got.to_bits() == want.to_bits(),
                "E2M1->E4M3 mismatch nib={nib:#x} code={code:#04x} got={got} want={want}"
            );
        }
    }
    // 64B WGMMA swizzle (phys_c16 = c16 ^ ((r >> 1) & 3)) is conflict-free across 8 rows.
    for c16 in 0usize..4 {
        let mut banks = [false; 32];
        for r in 0usize..8 {
            let phys_c16 = c16 ^ ((r >> 1) & 3);
            let byte_addr = r * 64 + phys_c16 * 16;
            for w in 0..4 {
                let bank = ((byte_addr + w * 4) / 4) % 32;
                ensure!(!banks[bank], "64B swizzle bank conflict c16={c16} r={r}");
                banks[bank] = true;
            }
        }
        assert!(banks.iter().all(|&b| b));
    }
    validate_ue8m0_scales_sm90("expert0.gate_scales", &[0x00, 0x7f, 0xfe])?;
    let err = validate_ue8m0_scales_sm90("expert0.down_scales", &[0x7f, 0xff])
        .unwrap_err()
        .to_string();
    assert!(err.contains("expert0.down_scales") && err.contains("scale[1]"));
    assert_eq!(moe_prefill_w4a8_sm90_max_m_tiles(512, 6, 384)?, 432);
    assert_eq!(moe_prefill_w4a8_sm90_max_m_tiles(4096, 6, 384)?, 768);
    assert_eq!(moe_prefill_w4a8_sm90_max_m_tiles(17, 6, 384)?, 102);
    let bytes = moe_prefill_w4a8_sm90_scratch_bytes(2048, 6, 384, 5120, 2304)?;
    assert!(bytes > 100_000_000 && bytes < 115_000_000);
    assert!(moe_prefill_w4a8_sm90_scratch_bytes(16, 6, 384, 5120, 32).is_err());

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
fn moe_prefill_w4a8_sm90_cubin_is_wgmma_and_spill_free() -> Result<()> {
    if cubin::arches().contains(&89) {
        ensure!(
            cubin::bytes("moe_prefill_w4a8_sm90", 89).is_none(),
            "moe_prefill_w4a8_sm90 unexpectedly present for sm_89"
        );
    }
    if !cubin::arches().contains(&90) {
        return Ok(());
    }
    let bytes = cubin::bytes("moe_prefill_w4a8_sm90", 90)
        .context("moe_prefill_w4a8_sm90 sm_90 cubin missing")?;
    ensure!(&bytes[..4] == b"\x7fELF", "sm_90 cubin is not ELF");
    let path = std::env::temp_dir().join(format!(
        "moe-prefill-w4a8-sm90-gate-{}.cubin",
        std::process::id()
    ));
    std::fs::write(&path, bytes).context("write sm_90 cubin")?;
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
    ensure!(sass_out.status.success() && res_out.status.success());
    let sass_text = String::from_utf8_lossy(&sass_out.stdout);
    let res_text = String::from_utf8_lossy(&res_out.stdout);
    for (symbol, want_gmma, min_fence, min_prmt, max_reg) in [
        (MOE_W4A8_SM90_ACT_QUANT, 0usize, 0usize, 0usize, 64u32),
        (MOE_W4A8_SM90_COUNT_SCAN, 0, 0, 0, 64),
        (MOE_W4A8_SM90_PERMUTE, 0, 0, 0, 80),
        (MOE_W4A8_SM90_GATE_UP_M64, 4, 2, 32, 168),
        (MOE_W4A8_SM90_DOWN_M64, 2, 2, 16, 128),
    ] {
        let body = sm90_function_sass(&sass_text, symbol)
            .with_context(|| format!("{symbol} missing from sm_90a SASS"))?;
        let ops: Vec<&str> = body
            .split_whitespace()
            .map(|w| w.trim_end_matches(';'))
            .filter(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
            .collect();
        let gmma = ops
            .iter()
            .filter(|o| o.starts_with("QGMMA.64x64x32.F32.E4M3.E4M3"))
            .count();
        let wga = ops.iter().filter(|&&o| o == "WARPGROUP.ARRIVE").count();
        let wgd = ops
            .iter()
            .filter(|o| o.starts_with("WARPGROUP.DEPBAR"))
            .count();
        let fence = ops
            .iter()
            .filter(|o| o.starts_with("FENCE.VIEW.ASYNC"))
            .count();
        let ldsm = ops.iter().filter(|o| o.starts_with("LDSM.")).count();
        let prmt = ops.iter().filter(|&&o| o == "PRMT").count();
        let spills = ops
            .iter()
            .filter(|&&o| {
                o == "STL" || o.starts_with("STL.") || o == "LDL" || o.starts_with("LDL.")
            })
            .count();
        let (reg, stack, local) = sm90_function_resources(&res_text, symbol)?;
        println!(
            "SM90_MOE_W4A8_SASS {symbol} QGMMA={gmma} WGA={wga} WGD={wgd} FENCE={fence} LDSM={ldsm} PRMT={prmt} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
        );
        ensure!(
            gmma == want_gmma
                && wga == want_gmma
                && wgd == want_gmma
                && fence >= min_fence
                && ldsm == 0
                && prmt >= min_prmt
                && reg <= max_reg
                && stack == 0
                && local == 0
                && spills == 0,
            "sm_90a {symbol} failed SASS/resource gate: QGMMA={gmma}/{want_gmma} WGA={wga} WGD={wgd} FENCE={fence} LDSM={ldsm} PRMT={prmt} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "GPU lease; Hopper sm_90a DeepSeek-V4.1 W4A8 grouped MoE prefill F64 oracle"]
fn moe_prefill_w4a8_sm90_matches_oracle_and_controls_gpu() -> Result<()> {
    let ctx = crate::backend::cuda::cubin::test_context(0)?;
    let sm = cubin::capability(&ctx)?;
    ensure!(
        moe_prefill_w4a8_sm90_eligible(sm),
        "RUNNER_FAIL sm_90a W4A8 MoE prefill gate requires sm_90 (got sm_{sm})"
    );
    // SAFETY: all allocations, copies and launches use this one stream.
    unsafe {
        ctx.disable_event_tracking();
    }
    let stream = ctx.new_stream()?;
    let ops = MoePrefillW4A8Sm90::new(&ctx)?;

    for &(hidden, inter, rows_list) in &[
        (192usize, 192usize, &[17usize, 96usize][..]),
        (HIDDEN, INTERMEDIATE, &[17usize, 64usize, 129usize][..]),
    ] {
        let num_experts = 4usize;
        let top_k = 2usize;
        let experts_host: Vec<ExpertHost> = (0..num_experts)
            .map(|e| ExpertHost::new(e * 7 + 1, hidden, inter))
            .collect();
        let mut dev_bufs = Vec::new();
        let mut slot_table = vec![0u64; num_experts * 6];
        for (e, ex) in experts_host.iter().enumerate() {
            validate_ue8m0_scales_sm90("gate", &ex.gate_scales)?;
            validate_ue8m0_scales_sm90("up", &ex.up_scales)?;
            validate_ue8m0_scales_sm90("down", &ex.down_scales)?;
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

        for &rows in rows_list {
            let x_host: Vec<bf16> = (0..rows * hidden)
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
            let scratch_len = moe_prefill_w4a8_sm90_scratch_bytes(
                rows as u32,
                top_k as u32,
                num_experts as u32,
                hidden as u32,
                inter as u32,
            )? as usize;
            let scratch_d = stream.alloc_zeros::<u8>(scratch_len)?;
            let contrib_d = stream.alloc_zeros::<bf16>(rows * top_k * hidden)?;

            let launch_once = || -> Result<()> {
                let mut contrib_v = TensorMut(view(
                    &contrib_d,
                    &stream,
                    0,
                    [rows as u32, top_k as u32, hidden as u32],
                    [(top_k * hidden) as u64, hidden as u64, 1],
                )?);
                ops.run(
                    &stream,
                    MoePrefillW4A8Sm90Dispatch {
                        x: view(
                            &x_d,
                            &stream,
                            0,
                            [rows as u32, hidden as u32],
                            [hidden as u64, 1],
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
                        intermediate: inter as u32,
                        swiglu_limit: LIMIT,
                        contributions: &mut contrib_v,
                    },
                    &view(&scratch_d, &stream, 0, [scratch_len as u32], [1])?,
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
                .context("empty sm_90a W4A8 MoE graph")?;
            graph.launch()?;
            let replay = stream.clone_dtoh(&contrib_d)?;
            ensure!(
                eager
                    .iter()
                    .zip(&replay)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "DEFECT sm90 H={hidden} I={inter} rows={rows} graph/eager mismatch"
            );

            for &r in &[0usize, rows / 2, rows - 1] {
                for c in 0..top_k {
                    let e = ids_host[r * top_k + c] as usize;
                    let want_f64 = w4a8_oracle_row(
                        &x_host[r * hidden..(r + 1) * hidden],
                        &experts_host[e],
                        rw_host[r * top_k + c],
                        LIMIT,
                        true,
                    );
                    let got_slice = &eager[(r * top_k + c) * hidden..(r * top_k + c + 1) * hidden];
                    for d in 0..hidden {
                        let got = got_slice[d];
                        let want = bf16::from_f32(want_f64[d] as f32);
                        let (dist, _, _) = crate::verify::bf16_ulp_max(
                            &format!("sm90.r{r}.c{c}.d{d}"),
                            &[got],
                            &[want],
                            None,
                        )?;
                        let abs = (f64::from(got.to_f32()) - want_f64[d]).abs();
                        ensure!(
                            u32::from(dist) <= OUTPUT_ULP_TOL || abs <= OUTPUT_ABS_TOL,
                            "DEFECT sm90 H={hidden} I={inter} rows={rows} r={r} c={c} d={d} ulp={dist} abs={abs:e}"
                        );
                    }
                }
            }

            if hidden == HIDDEN && rows == 17 {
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
                    [rows as u32, top_k as u32, hidden as u32],
                    [(top_k * hidden) as u64, hidden as u64, 1],
                )?);
                ops.run(
                    &stream,
                    MoePrefillW4A8Sm90Dispatch {
                        x: view(
                            &x_d,
                            &stream,
                            0,
                            [rows as u32, hidden as u32],
                            [hidden as u64, 1],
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
                        intermediate: inter as u32,
                        swiglu_limit: LIMIT,
                        contributions: &mut contrib_v,
                    },
                    &view(&scratch_d, &stream, 0, [scratch_len as u32], [1])?,
                )?;
                let bad_got = stream.clone_dtoh(&contrib_d)?;
                let diff = eager[..hidden]
                    .iter()
                    .zip(&bad_got[..hidden])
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
                bad_scale_table[1] =
                    view(&shifted_d, &stream, 0, [shifted_d.len() as u32], [1])?.ptr;
                let bad_scale_slots_d = stream.clone_htod(&bad_scale_table)?;
                let mut contrib_v = TensorMut(view(
                    &contrib_d,
                    &stream,
                    0,
                    [rows as u32, top_k as u32, hidden as u32],
                    [(top_k * hidden) as u64, hidden as u64, 1],
                )?);
                ops.run(
                    &stream,
                    MoePrefillW4A8Sm90Dispatch {
                        x: view(
                            &x_d,
                            &stream,
                            0,
                            [rows as u32, hidden as u32],
                            [hidden as u64, 1],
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
                        intermediate: inter as u32,
                        swiglu_limit: LIMIT,
                        contributions: &mut contrib_v,
                    },
                    &view(&scratch_d, &stream, 0, [scratch_len as u32], [1])?,
                )?;
                let bad_scale_got = stream.clone_dtoh(&contrib_d)?;
                let sdiff = eager[..hidden]
                    .iter()
                    .zip(&bad_scale_got[..hidden])
                    .map(|(a, b)| (f64::from(a.to_f32()) - f64::from(b.to_f32())).abs())
                    .fold(0.0f64, f64::max);
                ensure!(
                    sdiff > OUTPUT_ABS_TOL,
                    "RUNNER_FAIL shifted-scale control escaped: diff={sdiff:e}"
                );
            }
        }
        drop(dev_bufs);
    }
    Ok(())
}
