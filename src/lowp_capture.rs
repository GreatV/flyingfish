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
mod tests {
    use super::{LowpCaptureSlot, lowp_capture_slot, lowp_one_layer};

    #[test]
    fn capture_label_selects_one_modulated_layer() {
        assert!(!lowp_one_layer(None).unwrap());
        assert!(!lowp_one_layer(Some("")).unwrap());
        assert!(!lowp_one_layer(Some("   ")).unwrap());
        assert!(lowp_one_layer(Some("minimax-video")).unwrap());
        assert!(lowp_one_layer(Some("h3-image")).unwrap());
        let err = lowp_one_layer(Some("other")).unwrap_err().to_string();
        assert!(err.contains("other"), "{err}");
        assert!(matches!(
            lowp_capture_slot(7, false, false),
            Some(LowpCaptureSlot::Refiner)
        ));
        assert!(matches!(
            lowp_capture_slot(37717, true, false),
            Some(LowpCaptureSlot::Layer)
        ));
        assert!(lowp_capture_slot(7, false, true).is_none());
        assert!(matches!(
            lowp_capture_slot(7, true, true),
            Some(LowpCaptureSlot::One)
        ));
        assert!(matches!(
            lowp_capture_slot(39741, true, true),
            Some(LowpCaptureSlot::One)
        ));
        assert!(matches!(
            lowp_capture_slot(1024, true, true),
            Some(LowpCaptureSlot::One)
        ));
        assert!(lowp_capture_slot(39741, false, true).is_none());
        assert!(lowp_capture_slot(0, false, false).is_none());
        assert!(lowp_capture_slot(0, false, true).is_none());
    }
}
