use super::*;
use crate::backend::cuda::contracts::view;
use crate::fp8::{decode_e4m3, encode_e4m3};

const HIDDEN: usize = 5120;
const INTERMEDIATE: usize = 2304;
const LIMIT: f32 = 10.0;
// Exact small-K (64x64) parity thresholds where Ada sm_89 FP22 QMMA has zero truncation.
const OUTPUT_ULP_TOL: u32 = 1;
const OUTPUT_ABS_TOL: f64 = 0.05;
// 2026-12-03: Ada sm_89 FP8 QMMA accumulates 32-element dot products in ~13-bit (FP22)
// internal precision rather than FP32; on the 5120x2304 two-stage fixture (oracle RMS ~2035,
// max ~8064), host FP22 simulation measures ~9/2304 intermediate E4M3 code flips (~0.18% rel
// RMS, up to 1 BF16 ULP = 64 peak vs 67.6% rel RMS / ~4924 peak on the swapped-nibble mutant).
const PROD_REL_RMS_TOL: f64 = 0.01;
const PROD_MAX_ABS_TOL: f64 = 96.0;

const E2M1: [f64; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];
const E2M1_TO_E4M3: [u8; 16] = [
    0x00, 0x30, 0x38, 0x3c, 0x40, 0x44, 0x48, 0x4c, 0x80, 0xb0, 0xb8, 0xbc, 0xc0, 0xc4, 0xc8, 0xcc,
];

fn pattern(seed: usize, phase: f64) -> f64 {
    (seed as f64 * 0.6180339887498949 + phase).sin()
}

fn e8m0_value(code: u8) -> f64 {
    let exp = i64::from(code) - 127;
    f64::from_bits(((exp + 1023) as u64) << 52)
}

fn log2_ceil(value: f32) -> i32 {
    let bits = value.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32 - 127;
    exponent + i32::from((bits & 0x7fffff) != 0)
}

fn act_quant_cpu(x: &[f32]) -> (Vec<u8>, Vec<u8>) {
    let groups = x.len() / 32;
    let mut codes = vec![0u8; x.len()];
    let mut scales = vec![0u8; groups];
    for g in 0..groups {
        let slice = &x[g * 32..(g + 1) * 32];
        let amax = slice
            .iter()
            .fold(0.0f32, |a, &v| a.max(v.abs()))
            .max(1e-4f32);
        let exp = log2_ceil(amax * (1.0f32 / 448.0f32));
        let scale = f32::from_bits(((exp + 127) as u32) << 23);
        scales[g] = (exp + 127) as u8;
        for i in 0..32 {
            codes[g * 32 + i] = encode_e4m3((slice[i] / scale).clamp(-448.0, 448.0));
        }
    }
    (codes, scales)
}

fn nibble_at(row: usize, k: usize) -> u8 {
    let mut hash = (k as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (row as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    hash ^= hash >> 29;
    hash = hash.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    hash ^= hash >> 32;
    (hash % 16) as u8
}

fn packed_row(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows * (cols / 2)];
    for r in 0..rows {
        for i in 0..cols / 2 {
            out[r * (cols / 2) + i] =
                nibble_at(r + seed, 2 * i) | (nibble_at(r + seed, 2 * i + 1) << 4);
        }
    }
    out
}

fn scale_rows(rows: usize, blocks: usize, seed: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows * blocks];
    for r in 0..rows {
        for b in 0..blocks {
            out[r * blocks + b] = 124 + (((r + seed) * 3 + b * 5) % 4) as u8;
        }
    }
    out
}

struct ExpertHost {
    gate_codes: Vec<u8>,
    gate_scales: Vec<u8>,
    up_codes: Vec<u8>,
    up_scales: Vec<u8>,
    down_codes: Vec<u8>,
    down_scales: Vec<u8>,
}

impl ExpertHost {
    fn new(seed: usize, hidden: usize, inter: usize) -> Self {
        Self {
            gate_codes: packed_row(inter, hidden, seed),
            gate_scales: scale_rows(inter, hidden / 32, seed),
            up_codes: packed_row(inter, hidden, seed + 3),
            up_scales: scale_rows(inter, hidden / 32, seed + 3),
            down_codes: packed_row(hidden, inter, seed + 5),
            down_scales: scale_rows(hidden, inter / 32, seed + 5),
        }
    }
}

fn w4a8_oracle_row(
    x: &[bf16],
    ex: &ExpertHost,
    route_weight: f32,
    limit: f32,
    clamp: bool,
) -> Vec<f64> {
    let hidden = x.len();
    let h_blocks = hidden / 32;
    let inter = ex.gate_scales.len() / h_blocks;
    let xf: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
    let (ac, as_) = act_quant_cpu(&xf);
    let h_half = hidden / 2;
    let mut h_bf16 = vec![0.0f32; inter];
    for (row, h_slot) in h_bf16.iter_mut().enumerate().take(inter) {
        let (mut g_acc, mut u_acc) = (0.0f64, 0.0f64);
        for (b, &a_scale) in as_.iter().enumerate().take(h_blocks) {
            let (mut gs, mut us) = (0.0f64, 0.0f64);
            for k in 0..32 {
                let idx = b * 32 + k;
                let a = f64::from(decode_e4m3(ac[idx]));
                let gb = ex.gate_codes[row * h_half + idx / 2];
                let ub = ex.up_codes[row * h_half + idx / 2];
                let gn = if (idx & 1) == 0 { gb & 15 } else { gb >> 4 };
                let un = if (idx & 1) == 0 { ub & 15 } else { ub >> 4 };
                gs += E2M1[usize::from(gn)] * a;
                us += E2M1[usize::from(un)] * a;
            }
            let sa = e8m0_value(a_scale);
            g_acc += gs * sa * e8m0_value(ex.gate_scales[row * h_blocks + b]);
            u_acc += us * sa * e8m0_value(ex.up_scales[row * h_blocks + b]);
        }
        let g0 = f64::from(bf16::from_f32(g_acc as f32).to_f32());
        let u0 = f64::from(bf16::from_f32(u_acc as f32).to_f32());
        let (g, u) = if clamp {
            (
                g0.min(f64::from(limit)),
                u0.clamp(-f64::from(limit), f64::from(limit)),
            )
        } else {
            (g0, u0)
        };
        let silu = (g / (1.0 + (-g).exp())) as f32;
        *h_slot = bf16::from_f32((silu * u as f32) * route_weight).to_f32();
    }
    let (hc, hs) = act_quant_cpu(&h_bf16);
    let i_blocks = inter / 32;
    let i_half = inter / 2;
    let mut out = vec![0.0f64; hidden];
    for (d, out_slot) in out.iter_mut().enumerate().take(hidden) {
        let mut acc = 0.0f64;
        for (b, &h_scale) in hs.iter().enumerate().take(i_blocks) {
            let mut sum = 0.0f64;
            for k in 0..32 {
                let idx = b * 32 + k;
                let a = f64::from(decode_e4m3(hc[idx]));
                let db = ex.down_codes[d * i_half + idx / 2];
                let dn = if (idx & 1) == 0 { db & 15 } else { db >> 4 };
                sum += E2M1[usize::from(dn)] * a;
            }
            acc += sum * e8m0_value(h_scale) * e8m0_value(ex.down_scales[d * i_blocks + b]);
        }
        *out_slot = f64::from(bf16::from_f32(acc as f32).to_f32());
    }
    out
}

fn sm89_cuobjdump_bin() -> std::path::PathBuf {
    if let Some(home) = std::env::var_os("CUDA_HOME") {
        let candidate = std::path::Path::new(&home).join("bin/cuobjdump");
        if candidate.is_file() {
            return candidate;
        }
    }
    std::path::PathBuf::from("cuobjdump")
}

fn sm89_function_sass<'a>(dump: &'a str, name: &str) -> Option<&'a str> {
    let marker = format!("Function : {name}\n");
    let start = dump.find(&marker)? + marker.len();
    let rest = &dump[start..];
    let end = rest.find("Function :").unwrap_or(rest.len());
    Some(&rest[..end])
}

fn sm89_function_resources(dump: &str, function: &str) -> Result<(u32, u32, u32)> {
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
fn moe_prefill_w4a8_sm89_e2m1_bridge_and_schedule_contract() -> Result<()> {
    assert!(moe_prefill_w4a8_sm89_eligible(89));
    for sm in [75, 80, 86, 90, 120] {
        assert!(!moe_prefill_w4a8_sm89_eligible(sm));
    }
    // Verify all 16 E2M1 codes map bit-exactly into FP8 E4M3.
    for code in 0..16usize {
        let decoded = f64::from(decode_e4m3(E2M1_TO_E4M3[code]));
        assert_eq!(decoded, E2M1[code], "E2M1->E4M3 mismatch at code {code}");
    }
    validate_ue8m0_scales_sm89("expert0.gate_scales", &[0x00, 0x7f, 0xfe])?;
    let err = validate_ue8m0_scales_sm89("expert0.down_scales", &[0x7f, 0xff])
        .unwrap_err()
        .to_string();
    assert!(err.contains("expert0.down_scales") && err.contains("scale[1]"));
    assert_eq!(moe_prefill_w4a8_sm89_max_m_tiles(2048, 6, 384, 32)?, 768);
    assert_eq!(moe_prefill_w4a8_sm89_max_m_tiles(4096, 6, 384, 64)?, 768);
    let bytes = moe_prefill_w4a8_sm89_scratch_bytes(2048, 6, 384, 5120, 2304)?;
    assert!(bytes > 100_000_000 && bytes < 115_000_000);
    let ex = ExpertHost::new(1, 64, 64);
    let x: Vec<bf16> = (0..64)
        .map(|i| bf16::from_f32((pattern(i, 0.25) * 4.0) as f32))
        .collect();
    let clamped = w4a8_oracle_row(&x, &ex, 0.75, 2.0, true);
    let unclamped = w4a8_oracle_row(&x, &ex, 0.75, 2.0, false);
    let diff = clamped
        .iter()
        .zip(&unclamped)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    ensure!(diff > 1.0, "SwiGLU clamp control escaped: diff={diff:e}");
    Ok(())
}

#[test]
fn moe_prefill_w4a8_sm89_cubin_is_qmma_and_spill_free() -> Result<()> {
    if !cubin::arches().contains(&89) {
        return Ok(());
    }
    let bytes = cubin::bytes("moe_prefill_w4a8_mma", 89)
        .context("moe_prefill_w4a8_mma sm_89 cubin missing")?;
    ensure!(&bytes[..4] == b"\x7fELF", "sm_89 cubin is not ELF");
    let path = std::env::temp_dir().join(format!(
        "moe-prefill-w4a8-sm89-gate-{}.cubin",
        std::process::id()
    ));
    std::fs::write(&path, bytes).context("write sm_89 cubin")?;
    let sass_out = std::process::Command::new(sm89_cuobjdump_bin())
        .arg("-sass")
        .arg(&path)
        .output()
        .context("cuobjdump -sass")?;
    let res_out = std::process::Command::new(sm89_cuobjdump_bin())
        .arg("-res-usage")
        .arg(&path)
        .output()
        .context("cuobjdump -res-usage")?;
    let _ = std::fs::remove_file(&path);
    ensure!(sass_out.status.success() && res_out.status.success());
    let sass_text = String::from_utf8_lossy(&sass_out.stdout);
    let res_text = String::from_utf8_lossy(&res_out.stdout);
    for (symbol, want_qmma, min_ldsm, max_reg) in [
        (MOE_W4A8_SM89_ACT_QUANT, 0usize, 0usize, 64u32),
        (MOE_W4A8_SM89_COUNT_SCAN, 0, 0, 64),
        (MOE_W4A8_SM89_PERMUTE, 0, 0, 80),
        (MOE_W4A8_SM89_GATE_UP_M32, 16, 10, 128),
        (MOE_W4A8_SM89_GATE_UP_M64, 16, 10, 128),
        (MOE_W4A8_SM89_DOWN_M32, 8, 6, 128),
        (MOE_W4A8_SM89_DOWN_M64, 16, 8, 128),
    ] {
        let body = sm89_function_sass(&sass_text, symbol)
            .with_context(|| format!("{symbol} missing from sm_89 SASS"))?;
        let ops: Vec<&str> = body
            .split_whitespace()
            .map(|w| w.trim_end_matches(';'))
            .filter(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
            .collect();
        let qmma = ops
            .iter()
            .filter(|o| o.starts_with("QMMA.16832.F32.E4M3.E4M3"))
            .count();
        let ldsm = ops.iter().filter(|o| o.starts_with("LDSM.")).count();
        let spills = ops
            .iter()
            .filter(|&&o| {
                o == "STL" || o.starts_with("STL.") || o == "LDL" || o.starts_with("LDL.")
            })
            .count();
        let (reg, stack, local) = sm89_function_resources(&res_text, symbol)?;
        println!(
            "SM89_MOE_W4A8_SASS {symbol} QMMA={qmma} LDSM={ldsm} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
        );
        ensure!(
            qmma == want_qmma
                && ldsm >= min_ldsm
                && reg <= max_reg
                && stack == 0
                && local == 0
                && spills == 0,
            "sm_89 {symbol} failed SASS/resource gate: QMMA={qmma}/{want_qmma} LDSM={ldsm} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "GPU lease; Ada sm_89 DeepSeek-V4.1 W4A8 grouped MoE prefill F64 oracle"]
fn moe_prefill_w4a8_mma_matches_oracle_and_controls_gpu() -> Result<()> {
    let ctx = CudaContext::new(0)?;
    let sm = cubin::capability(&ctx)?;
    ensure!(
        moe_prefill_w4a8_sm89_eligible(sm),
        "RUNNER_FAIL sm_89 W4A8 MoE prefill gate requires sm_89 (got sm_{sm})"
    );
    // SAFETY: all allocations, copies and launches use this one stream.
    unsafe {
        ctx.disable_event_tracking();
    }
    let stream = ctx.new_stream()?;
    let ops = MoePrefillW4A8Mma::new(&ctx)?;

    // 1. Exact small-K (64x64) parity check on both m32 and m64 tiles with integer activations
    //    so Ada sm_89 FP22 QMMA accumulation has zero rounding noise vs the F64 oracle.
    {
        let (s_hidden, s_inter, s_experts, s_topk) = (64usize, 64usize, 4usize, 2usize);
        let s_experts_host: Vec<ExpertHost> = (0..s_experts)
            .map(|e| {
                let mut ex = ExpertHost::new(e * 11 + 3, s_hidden, s_inter);
                ex.gate_scales.fill(127);
                ex.up_scales.fill(127);
                ex.down_scales.fill(127);
                ex
            })
            .collect();
        let mut s_dev_bufs = Vec::new();
        let mut s_slot_table = vec![0u64; s_experts * 6];
        for (e, ex) in s_experts_host.iter().enumerate() {
            let bufs = [
                stream.clone_htod(&ex.gate_codes)?,
                stream.clone_htod(&ex.gate_scales)?,
                stream.clone_htod(&ex.up_codes)?,
                stream.clone_htod(&ex.up_scales)?,
                stream.clone_htod(&ex.down_codes)?,
                stream.clone_htod(&ex.down_scales)?,
            ];
            for (j, b) in bufs.iter().enumerate() {
                s_slot_table[e * 6 + j] = view(b, &stream, 0, [b.len() as u32], [1])?.ptr;
            }
            s_dev_bufs.push(bufs);
        }
        let s_slots_d = stream.clone_htod(&s_slot_table)?;
        let s_valid_d = stream.clone_htod(&vec![1u32; s_experts])?;
        for (s_rows, s_use_m64) in [(17usize, false), (65usize, true)] {
            let x_host: Vec<bf16> = (0..s_rows * s_hidden)
                .map(|i| {
                    let v = ((i * 7 + 3) % 5) as i32 - 2;
                    bf16::from_f32(v as f32 * 0.125)
                })
                .collect();
            let mut ids_host = vec![0i32; s_rows * s_topk];
            let mut rw_host = vec![0.0f32; s_rows * s_topk];
            for r in 0..s_rows {
                let e0 = (r * 3) % s_experts;
                let e1 = (e0 + 1 + (r % (s_experts - 1))) % s_experts;
                ids_host[r * s_topk] = e0 as i32;
                ids_host[r * s_topk + 1] = e1 as i32;
                rw_host[r * s_topk] = 0.5;
                rw_host[r * s_topk + 1] = 0.25;
            }
            let x_d = stream.clone_htod(&x_host)?;
            let ids_d = stream.clone_htod(&ids_host)?;
            let rw_d = stream.clone_htod(&rw_host)?;
            let scratch_len = moe_prefill_w4a8_sm89_scratch_bytes(
                s_rows as u32,
                s_topk as u32,
                s_experts as u32,
                s_hidden as u32,
                s_inter as u32,
            )? as usize;
            let scratch_d = stream.alloc_zeros::<u8>(scratch_len)?;
            let contrib_d = stream.alloc_zeros::<bf16>(s_rows * s_topk * s_hidden)?;
            let mut contrib_v = TensorMut(view(
                &contrib_d,
                &stream,
                0,
                [s_rows as u32, s_topk as u32, s_hidden as u32],
                [(s_topk * s_hidden) as u64, s_hidden as u64, 1],
            )?);
            ops.run_with_tile(
                &stream,
                MoePrefillW4A8MmaDispatch {
                    x: view(
                        &x_d,
                        &stream,
                        0,
                        [s_rows as u32, s_hidden as u32],
                        [s_hidden as u64, 1],
                    )?,
                    ids: view(
                        &ids_d,
                        &stream,
                        0,
                        [s_rows as u32, s_topk as u32],
                        [s_topk as u64, 1],
                    )?,
                    route_weights: view(
                        &rw_d,
                        &stream,
                        0,
                        [s_rows as u32, s_topk as u32],
                        [s_topk as u64, 1],
                    )?,
                    slots: view(
                        &s_slots_d,
                        &stream,
                        0,
                        [s_experts as u32, SLOT_POINTERS],
                        [u64::from(SLOT_POINTERS), 1],
                    )?,
                    slot_valid: view(&s_valid_d, &stream, 0, [s_experts as u32], [1])?,
                    intermediate: s_inter as u32,
                    swiglu_limit: LIMIT,
                    contributions: &mut contrib_v,
                },
                &view(&scratch_d, &stream, 0, [scratch_len as u32], [1])?,
                s_use_m64,
            )?;
            let got_all = stream.clone_dtoh(&contrib_d)?;
            let mut exact_defects = 0usize;
            let mut worst_ulp = 0u16;
            let mut worst_abs = 0.0f64;
            for r in 0..s_rows {
                for c in 0..s_topk {
                    let e = ids_host[r * s_topk + c] as usize;
                    let want_f64 = w4a8_oracle_row(
                        &x_host[r * s_hidden..(r + 1) * s_hidden],
                        &s_experts_host[e],
                        rw_host[r * s_topk + c],
                        LIMIT,
                        true,
                    );
                    let got_slice =
                        &got_all[(r * s_topk + c) * s_hidden..(r * s_topk + c + 1) * s_hidden];
                    for (d, (&got, &want_val)) in got_slice.iter().zip(&want_f64).enumerate() {
                        let want = bf16::from_f32(want_val as f32);
                        let (dist, _, _) = crate::verify::bf16_ulp_max(
                            &format!("sm89.exact.r{r}.c{c}.d{d}"),
                            &[got],
                            &[want],
                            None,
                        )?;
                        let abs = (f64::from(got.to_f32()) - want_val).abs();
                        worst_ulp = worst_ulp.max(dist);
                        worst_abs = worst_abs.max(abs);
                        if u32::from(dist) > OUTPUT_ULP_TOL && abs > OUTPUT_ABS_TOL {
                            exact_defects += 1;
                        }
                    }
                }
            }
            println!(
                "SM89_MOE_W4A8_EXACT rows={s_rows} use_m64={s_use_m64} worst_ulp={worst_ulp} worst_abs={worst_abs:e} defects={exact_defects}"
            );
            ensure!(
                exact_defects == 0,
                "DEFECT sm89 exact 64x64 rows={s_rows} use_m64={s_use_m64} worst_ulp={worst_ulp} worst_abs={worst_abs:e} defects={exact_defects}"
            );
        }
        let _keep_s = s_dev_bufs;
    }

    // 2. Production 5120x2304 shape with CUDA graph parity, Ada FP22 bounds, and 2 controls.
    let num_experts = 4usize;
    let top_k = 2usize;
    let experts_host: Vec<ExpertHost> = (0..num_experts)
        .map(|e| ExpertHost::new(e * 7 + 1, HIDDEN, INTERMEDIATE))
        .collect();
    let mut dev_bufs = Vec::new();
    let mut slot_table = vec![0u64; num_experts * 6];
    for (e, ex) in experts_host.iter().enumerate() {
        validate_ue8m0_scales_sm89("gate", &ex.gate_scales)?;
        validate_ue8m0_scales_sm89("up", &ex.up_scales)?;
        validate_ue8m0_scales_sm89("down", &ex.down_scales)?;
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

    let mut total_defects = 0usize;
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
        let scratch_len = moe_prefill_w4a8_sm89_scratch_bytes(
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
                MoePrefillW4A8MmaDispatch {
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
            .context("empty sm_89 W4A8 MoE graph")?;
        graph.launch()?;
        let replay = stream.clone_dtoh(&contrib_d)?;
        ensure!(
            eager
                .iter()
                .zip(&replay)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "DEFECT sm89 rows={rows} use_m64={use_m64} graph/eager mismatch"
        );

        let mut worst_abs = 0.0f64;
        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        let mut checked_elems = 0usize;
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
                for (&got, &want_val) in got_slice.iter().zip(&want_f64) {
                    let abs = (f64::from(got.to_f32()) - want_val).abs();
                    worst_abs = worst_abs.max(abs);
                    err_sq += abs * abs;
                    ref_sq += want_val * want_val;
                    checked_elems += 1;
                }
            }
        }
        let rms_err = (err_sq / checked_elems as f64).sqrt();
        let rms_ref = (ref_sq / checked_elems as f64).sqrt();
        let rel_rms = rms_err / rms_ref.max(1e-12);
        let case_defect = usize::from(rel_rms > PROD_REL_RMS_TOL || worst_abs > PROD_MAX_ABS_TOL);
        total_defects += case_defect;
        println!(
            "SM89_MOE_W4A8_CASE rows={rows} use_m64={use_m64} rel_rms={rel_rms:e} rms_err={rms_err:e} rms_ref={rms_ref:e} worst_abs={worst_abs:e} defect={case_defect} graph_exact=true"
        );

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
                MoePrefillW4A8MmaDispatch {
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
                diff > PROD_MAX_ABS_TOL,
                "RUNNER_FAIL sm_89 swapped-nibble control escaped: diff={diff:e}"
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
                MoePrefillW4A8MmaDispatch {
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
                scale_diff > PROD_MAX_ABS_TOL,
                "RUNNER_FAIL sm_89 shifted-scale control escaped: diff={scale_diff:e}"
            );
        }
    }
    let _keep = dev_bufs;
    ensure!(
        total_defects == 0,
        "DEFECT SM89_MOE_W4A8_PREFILL total_defects={total_defects}"
    );
    println!("PASS SM89_MOE_W4A8_PREFILL shapes=3 defects=0 controls=2");
    Ok(())
}
