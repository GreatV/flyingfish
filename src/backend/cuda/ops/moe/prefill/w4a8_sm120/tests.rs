use super::*;
use crate::backend::cuda::testing::W4A8Bounds;
use crate::backend::cuda::testing::W4A8PrefillSpec;
use crate::backend::cuda::testing::run_w4a8_prefill_suite;
use crate::test_support::sass::{cuobjdump_bin, function_sass, sm90_function_resources};

const HIDDEN: usize = 5120;
const INTERMEDIATE: usize = 2304;
const OUTPUT_ULP_TOL: u32 = 1;
const OUTPUT_ABS_TOL: f64 = 0.1;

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
        let sass_out = std::process::Command::new(cuobjdump_bin())
            .args(["-sass"])
            .arg(&path)
            .output()
            .context("cuobjdump -sass")?;
        let res_out = std::process::Command::new(cuobjdump_bin())
            .args(["-res-usage"])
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
            let body = function_sass(&sass_text, symbol)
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
            let (reg, stack, local) = sm90_function_resources(&res_text, symbol)?;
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
    unsafe {
        ctx.disable_event_tracking();
    }
    let stream = ctx.new_stream()?;
    let ops = MoePrefillW4A8Sm120::new(&ctx)?;
    run_w4a8_prefill_suite(
        &stream,
        &W4A8PrefillSpec {
            tag: "sm120",
            hidden: HIDDEN,
            inter: INTERMEDIATE,
            cases: &[(17, false), (129, true)],
            exact_scales: false,
            bounds: W4A8Bounds::Ulp {
                ulp: OUTPUT_ULP_TOL,
                abs: OUTPUT_ABS_TOL,
            },
        },
        moe_prefill_w4a8_sm120_scratch_bytes,
        |a| {
            ops.run_with_tile(
                &stream,
                MoePrefillW4A8Dispatch {
                    x: a.x,
                    ids: a.ids,
                    route_weights: a.route_weights,
                    slots: a.slots,
                    slot_valid: a.slot_valid,
                    intermediate: a.intermediate,
                    swiglu_limit: a.swiglu_limit,
                    contributions: a.contributions,
                },
                &a.scratch,
                a.use_m64,
            )
        },
    )
}
