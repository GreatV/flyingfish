use super::gate_tests::synth_signal;
use super::*;
use anyhow::Context;
use serde_json::Value;

/// Walks the per-layer outputs of synth3 step 0 against the reference layer
/// cells and names the first layer that departs.
#[test]
#[ignore = "GPU + published archive + layer cells; set FF_MULTITALKER_NEMO, FF_N6E_FROZEN, FF_N6E_INPUTS"]
fn multitalker_layer_bisection_names_the_first_diverging_layer() -> Result<()> {
    let nemo = std::env::var("FF_MULTITALKER_NEMO").context("FF_MULTITALKER_NEMO")?;
    let frozen = std::env::var("FF_N6E_FROZEN").context("FF_N6E_FROZEN")?;
    let device = Device::new(0)?;
    let model = Multitalker::load(Path::new(&nemo), &device)?;
    let cells: Value = serde_json::from_str(&std::fs::read_to_string(
        Path::new(&frozen).join("frozen-cells-4090a1-fp32-kfix.json"),
    )?)?;
    let layers: Value = serde_json::from_str(&std::fs::read_to_string(
        Path::new(&frozen).join("layer-cells-cpu.json"),
    )?)?;
    let mask_values: Vec<f32> = cells["synth3/masks"]
        .as_array()
        .context("synth masks")?
        .iter()
        .map(|v| Ok(v.as_f64().context("mask")? as f32))
        .collect::<Result<_>>()?;
    let features = model.features(&synth_signal())?;
    let mut session = model.stream(features, mask_values, false, 4, false)?;
    let mut stream = model.encoder.multitalker_stream(4)?;
    let step = model
        .stream_step(&mut session, &mut stream)?
        .context("step")?;
    let reference = &layers["kernel/step0"]["layers"];
    let mut named = None;
    for index in 0..24 {
        let ours = &stream.trace[index + 1];
        let theirs: Vec<f32> = {
            let capture = reference[str::to_string(&index.to_string())]
                .as_array()
                .context("layer capture")?
                .last()
                .context("layer output")?;
            let mut flat = Vec::new();
            fn flatten(value: &Value, out: &mut Vec<f32>) {
                match value {
                    Value::Array(items) => items.iter().for_each(|item| flatten(item, out)),
                    Value::Number(number) => out.push(number.as_f64().unwrap_or(f64::NAN) as f32),
                    _ => out.push(f32::NAN),
                }
            }
            flatten(capture, &mut flat);
            flat
        };
        let (diff, _) =
            crate::verify::max_abs_rmse(&format!("multitalker.layer.{index}"), ours, &theirs)?;
        println!("LAYER {index:02} maxdiff {diff:.3e}");
        if diff > 1.0 && named.is_none() {
            named = Some((index, diff));
        }
    }
    let _ = step;
    match named {
        Some((index, diff)) => println!("FIRST_DIVERGING layer {index} diff {diff:.3e}"),
        None => println!("FIRST_DIVERGING none"),
    }
    Ok(())
}
