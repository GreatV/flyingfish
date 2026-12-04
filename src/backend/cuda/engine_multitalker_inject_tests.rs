use super::*;
use anyhow::Context;
use serde_json::Value;

fn flatten(value: &Value, out: &mut Vec<f32>) {
    match value {
        Value::Array(items) => items.iter().for_each(|item| flatten(item, out)),
        Value::Number(number) => out.push(number.as_f64().unwrap_or(f64::NAN) as f32),
        _ => out.push(f32::NAN),
    }
}

/// Common-input per-layer bisection: inject the 4090 reference's captured
/// layer input into our layer step (fresh step-0 session, no caches) and
/// compare the output against the captured one.
#[test]
#[ignore = "GPU + published archive + 4090 layer cells; set FF_MULTITALKER_NEMO, FF_N6E_FROZEN"]
fn multitalker_common_input_layers() -> Result<()> {
    let nemo = std::env::var("FF_MULTITALKER_NEMO").context("FF_MULTITALKER_NEMO")?;
    let frozen = std::env::var("FF_N6E_FROZEN").context("FF_N6E_FROZEN")?;
    let device = Device::new(0)?;
    let model = Multitalker::load(Path::new(&nemo), &device)?;
    let cells: Value = serde_json::from_str(&std::fs::read_to_string(
        Path::new(&frozen).join("layer-cells-4090-fp32.json"),
    )?)?;
    let layers = cells["kernel/step0"]["layers"]
        .as_object()
        .context("layers")?;
    for index in 0..24 {
        let entry = layers
            .get(&index.to_string())
            .with_context(|| format!("layer {index} capture"))?;
        let mut input = Vec::new();
        flatten(entry.get("in").context("layer input")?, &mut input);
        let mut expected = Vec::new();
        flatten(entry.get("out").context("layer output")?, &mut expected);
        ensure!(
            input.len() == 4 * 14 * 1024 && expected.len() == input.len(),
            "layer {index} capture shape {} vs {}",
            input.len(),
            expected.len()
        );
        let mut session = model.encoder.multitalker_stream(4)?;
        let input_dev = model.encoder.stream.clone_htod(&input)?;
        let output = model
            .encoder
            .multitalker_inject_layer(index, &input_dev, &mut session)?;
        let ours = model.encoder.stream.clone_dtoh(&output)?;
        let (diff, _) =
            crate::verify::max_abs_rmse(&format!("multitalker.common.{index}"), &ours, &expected)?;
        println!("COMMON_INPUT layer {index:02} maxdiff {diff:.3e}");
        if index == 0 {
            let submodules = cells["kernel/step0"]["layer0_submodules"]
                .as_object()
                .context("submodules")?;
            for name in ["(0, 'feed_forward1')", "(0, 'self_attn')", "(0, 'conv')"] {
                let Some(entry) = submodules.get(name) else {
                    continue;
                };
                let mut input = Vec::new();
                flatten(entry.get("in").context("submodule in")?, &mut input);
                let mut want = Vec::new();
                flatten(entry.get("out").context("submodule out")?, &mut want);
                let input_dev = model.encoder.stream.clone_htod(&input)?;
                let mut probe_session = model.encoder.multitalker_stream(4)?;
                let output = match name {
                    "(0, 'feed_forward1')" => {
                        model.encoder.multitalker_inject_ff1(0, &input_dev)?
                    }
                    "(0, 'self_attn')" => {
                        model
                            .encoder
                            .multitalker_inject_attn(0, &input_dev, &mut probe_session)?
                    }
                    _ => {
                        model
                            .encoder
                            .multitalker_inject_conv(0, &input_dev, &mut probe_session)?
                    }
                };
                let ours = model.encoder.stream.clone_dtoh(&output)?;
                let (mut diff, mut scale) = (0.0f32, 0.0f32);
                for (x, y) in ours.iter().zip(&want) {
                    diff = diff.max((x - y).abs());
                    scale = scale.max(y.abs());
                }
                println!("SUBMODULE {name} maxdiff {diff:.3e} scale {scale:.3e}");
            }
        }
    }
    Ok(())
}
