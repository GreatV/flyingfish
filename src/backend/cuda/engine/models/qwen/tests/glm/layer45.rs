use super::*;

pub(super) struct VerifyAdmission {
    pub(super) tau_max_abs: Vec<f32>,
    pub(super) tau_rmse: Vec<f32>,
    pub(super) gated_positions: std::collections::BTreeSet<usize>,
}

fn require_f32(json: &serde_json::Value, pointer: &str) -> Result<f32> {
    let number = json
        .pointer(pointer)
        .with_context(|| format!("Runner FAIL missing {pointer}"))?
        .as_f64()
        .with_context(|| format!("Runner FAIL {pointer} not a number"))?;
    let scored = number as f32;
    ensure!(
        number.is_finite() && scored.is_finite(),
        "Runner FAIL non-finite {pointer}"
    );
    Ok(scored)
}

fn require_f32_values(value: &serde_json::Value, name: &str) -> Result<Vec<f32>> {
    let array = value
        .as_array()
        .with_context(|| format!("Runner FAIL missing {name}"))?;
    array
        .iter()
        .map(|value| {
            let number = value
                .as_f64()
                .with_context(|| format!("Runner FAIL {name} element"))?;
            let scored = number as f32;
            ensure!(
                number.is_finite() && scored.is_finite(),
                "Runner FAIL non-finite {name}"
            );
            Ok(scored)
        })
        .collect()
}

fn require_f32_at(json: &serde_json::Value, pointer: &str) -> Result<Vec<f32>> {
    require_f32_values(
        json.pointer(pointer)
            .with_context(|| format!("Runner FAIL missing {pointer}"))?,
        pointer,
    )
}

fn require_i32_at(json: &serde_json::Value, pointer: &str) -> Result<Vec<i32>> {
    let array = json
        .pointer(pointer)
        .with_context(|| format!("Runner FAIL missing {pointer}"))?
        .as_array()
        .with_context(|| format!("Runner FAIL {pointer} array"))?;
    array
        .iter()
        .map(|value| {
            Ok(value
                .as_i64()
                .with_context(|| format!("Runner FAIL {pointer} element"))? as i32)
        })
        .collect()
}

fn admit_layer45_arm(json: &serde_json::Value, arm: &str, expert_set: bool) -> Result<()> {
    require_i32_at(json, &format!("/router_tap/{arm}/normal_ids"))?;
    require_f32_at(json, &format!("/router_tap/{arm}/normal_weights"))?;
    let min_margin = require_f32(json, &format!("/router_tap/{arm}/min_margin_8_vs_9"))?;
    let spread = require_f32(
        json,
        &format!("/router_tap/{arm}/cross_arm_selection_scores_max_abs"),
    )?;
    let exceeds = json
        .pointer(&format!("/router_tap/{arm}/margin_exceeds_spread"))
        .with_context(|| format!("Runner FAIL missing /router_tap/{arm}/margin_exceeds_spread"))?
        .as_bool()
        .with_context(|| format!("Runner FAIL /router_tap/{arm}/margin_exceeds_spread"))?;
    ensure!(
        exceeds && min_margin > spread,
        "Runner FAIL unqualified floor {arm}"
    );
    if expert_set {
        let set = require_i32_at(json, "/router_tap/production/expected_expert_set")?;
        ensure!(
            set.len() == 8,
            "Runner FAIL expected_expert_set length {}",
            set.len()
        );
    }
    Ok(())
}

fn admit_layer45_thresholds(json: &serde_json::Value) -> Result<()> {
    require_f32(json, "/logits/unified/tau_max_abs")?;
    require_f32(json, "/logits/unified/tau_rmse")?;
    require_f32(json, "/router_tap/tau_weights_max_abs")?;
    require_f32(json, "/router_tap/tau_weights_rmse")?;
    admit_layer45_arm(json, "synthetic", false)?;
    admit_layer45_arm(json, "production", true)
}

pub(super) fn admit_verify_thresholds(
    thresholds: &serde_json::Value,
    control: &serde_json::Value,
) -> Result<VerifyAdmission> {
    let count = usize::try_from(
        thresholds
            .get("positions_count")
            .context("Runner FAIL missing positions_count")?
            .as_u64()
            .context("Runner FAIL positions_count")?,
    )?;
    let tau_max_abs = require_f32_values(
        &thresholds["tau_max_abs_per_position"],
        "tau_max_abs_per_position",
    )?;
    let tau_rmse = require_f32_values(
        &thresholds["tau_rmse_per_position"],
        "tau_rmse_per_position",
    )?;
    ensure!(
        tau_max_abs.len() == tau_rmse.len() && tau_max_abs.len() == count,
        "Runner FAIL verify tau length {} {} {count}",
        tau_max_abs.len(),
        tau_rmse.len()
    );
    let gated_positions = control
        .get("gated_positions")
        .context("Runner FAIL missing gated_positions")?
        .as_array()
        .context("Runner FAIL gated_positions")?
        .iter()
        .map(|value| {
            usize::try_from(value.as_u64().context("Runner FAIL gated position")?)
                .context("Runner FAIL gated position")
        })
        .collect::<Result<std::collections::BTreeSet<_>>>()?;
    ensure!(
        gated_positions.iter().all(|position| *position < count),
        "Runner FAIL gated position outside the array"
    );
    Ok(VerifyAdmission {
        tau_max_abs,
        tau_rmse,
        gated_positions,
    })
}

pub(super) fn verify_position_tau(values: &[f32], position: usize) -> Result<f32> {
    values
        .get(position)
        .copied()
        .context("Runner FAIL verify position outside tau array")
}

fn layer45_qualified_json() -> serde_json::Value {
    serde_json::json!({
        "logits": {
            "unified": {
                "tau_max_abs": 0.20562434196472168,
                "tau_rmse": 0.04017127677798271
            }
        },
        "router_tap": {
            "tau_weights_max_abs": 0.0028,
            "tau_weights_rmse": 0.0016,
            "synthetic": {
                "normal_ids": [182, 51, 131, 78, 146, 15, 76, 0],
                "normal_weights": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
                "min_margin_8_vs_9": 0.011381149291992188,
                "cross_arm_selection_scores_max_abs": 0.005793,
                "margin_exceeds_spread": true
            },
            "production": {
                "normal_ids": [102, 55, 138, 278, 145, 190, 249, 219],
                "normal_weights": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
                "expected_expert_set": [55, 102, 138, 145, 190, 219, 249, 278],
                "min_margin_8_vs_9": 0.01715850830078125,
                "cross_arm_selection_scores_max_abs": 0.003126,
                "margin_exceeds_spread": true
            }
        }
    })
}

fn verify_qualified_json() -> (serde_json::Value, serde_json::Value) {
    (
        serde_json::json!({
            "positions_count": 2,
            "tau_max_abs_per_position": [0.26171875, 0.75],
            "tau_rmse_per_position": [0.04800696671009064, 0.13747455179691315]
        }),
        serde_json::json!({"gated_positions": [0, 1]}),
    )
}

#[test]
fn glm_fixture_admission_rejects_nonfinite_number() -> Result<()> {
    let mut layer45 = layer45_qualified_json();
    layer45["logits"]["unified"]["tau_rmse"] = serde_json::json!(1.0e39);
    ensure!(admit_layer45_thresholds(&layer45).is_err());
    let (mut thresholds, control) = verify_qualified_json();
    thresholds["tau_max_abs_per_position"][0] = serde_json::json!(1.0e39);
    ensure!(admit_verify_thresholds(&thresholds, &control).is_err());
    thresholds = verify_qualified_json().0;
    thresholds["tau_rmse_per_position"][1] = serde_json::json!(-1.0e39);
    ensure!(admit_verify_thresholds(&thresholds, &control).is_err());
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU GLM Layer 45; FF_Q38_GPU_WINDOW=granted, FF_GLM_MODEL"]
fn glm_mtp_long_index_keeps_the_current_tail_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let model_dir =
        PathBuf::from(std::env::var_os("FF_GLM_MODEL").context("FF_GLM_MODEL missing")?);
    let device = Device::new(0)?;
    unsafe {
        device.ctx.disable_event_tracking();
    }
    let ops = crate::backend::cuda::ops::common::Ops::new(&device.ctx)?;
    let closure = std::rc::Rc::new(crate::backend::cuda::calibrate::closure::Closure::new(
        false,
        "glm_mtp".into(),
    ));
    let blas = Blas::new(&device, &ops, &std::env::temp_dir(), closure)?;
    let model_spec = crate::model_spec::ModelSpec::read(&model_dir)?;
    let route = crate::backend::cuda::ops::moe::route::RouteHandles::new(&device.stream)?;
    let mut runtime = GlmMtpRuntime::load(&model_dir, &device, &route, true, 4096, &model_spec, 1)?;
    runtime.check_long_index(&blas)
}
