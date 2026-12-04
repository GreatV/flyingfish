use anyhow::{Result, bail};

pub(crate) enum LowpCaptureSlot {
    Refiner,
    Layer,
    One,
}

pub(crate) fn lowp_one_layer(label: Option<&str>) -> Result<bool> {
    let Some(label) = label.map(str::trim).filter(|label| !label.is_empty()) else {
        return Ok(false);
    };
    match label {
        "minimax-video" | "h3-image" => Ok(true),
        other => bail!("low-precision capture label {other}"),
    }
}

pub(crate) fn lowp_capture_slot(
    rows: usize,
    modulated: bool,
    one_layer: bool,
) -> Option<LowpCaptureSlot> {
    if one_layer {
        return modulated.then_some(LowpCaptureSlot::One);
    }
    if rows == 7 {
        Some(LowpCaptureSlot::Refiner)
    } else if rows > 0 {
        Some(LowpCaptureSlot::Layer)
    } else {
        None
    }
}

#[cfg(test)]
#[path = "lowp_capture_tests.rs"]
mod tests;
