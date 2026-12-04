use super::*;

#[test]
#[ignore = "CPU definition fixtures; set FF_HI3D_IMAGE_FIXTURES"]
fn hi3d_preparation_matches_definition() -> Result<()> {
    let root = std::path::PathBuf::from(
        std::env::var_os("FF_HI3D_IMAGE_FIXTURES").context("FF_HI3D_IMAGE_FIXTURES")?,
    );
    let frozen: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("FROZEN.json"))?)?;
    ensure!(
        frozen["scope"] == "encoder62_preparation37"
            && frozen["preparation"]
                .as_object()
                .is_some_and(|v| v.len() == 37),
        "complete preparation freeze required before candidate"
    );
    let source_bytes = std::fs::read(root.join("cpu-r2/inputs.safetensors"))?;
    let source = safetensors::SafeTensors::deserialize(&source_bytes)?;
    let anchor_bytes = std::fs::read(root.join("preparation-anchor.safetensors"))?;
    let anchor = safetensors::SafeTensors::deserialize(&anchor_bytes)?;
    let rows: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("selected-rows.json"))?)?;
    let read_f32 = |t: safetensors::tensor::TensorView<'_>| -> Result<Vec<f32>> {
        ensure!(
            t.dtype() == safetensors::Dtype::F32,
            "preparation tensor dtype"
        );
        Ok(t.data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect())
    };
    let score = |name: &str, actual: &[f32], control: bool| -> Result<usize> {
        let mut defects = 0;
        let expected = read_f32(anchor.tensor(name)?)?;
        ensure!(
            expected.len() == actual.len() && actual.iter().all(|v| v.is_finite()),
            "preparation numeric extent/value"
        );
        let (max, sum) = actual
            .iter()
            .zip(&expected)
            .fold((0f64, 0f64), |(max, sum), (&a, &b)| {
                let d = f64::from(a) - f64::from(b);
                (max.max(d.abs()), sum + d * d)
            });
        for (metric, value) in [
            ("max_abs", max),
            ("rmse", (sum / actual.len() as f64).sqrt()),
        ] {
            let bound = frozen["preparation"][name]["bounds"][metric]
                .as_f64()
                .context("preparation frozen bound missing")?;
            let defect = if control {
                value <= 10.0 * bound
            } else {
                value > bound
            };
            defects += usize::from(defect);
            println!(
                "N5_M2A_PREPARATION cell={name} metric={metric} value={value:.15e} bound={bound:.15e} control={control} result={}",
                if defect { "DEFECT" } else { "PASS" }
            );
        }
        Ok(defects)
    };
    let mut defects = 0;
    let mut cases = 0;
    for name in anchor
        .names()
        .into_iter()
        .filter_map(|s| s.strip_suffix(".prepared"))
    {
        let rgba = source.tensor(&format!("{name}.rgba"))?;
        let orientation = source.tensor(&format!("{name}.orientation"))?;
        let orientation = u8::try_from(i32::from_le_bytes(orientation.data().try_into()?))?;
        let (rgb, shape) =
            prepare_rgba_white(rgba.data(), [rgba.shape()[0], rgba.shape()[1]], orientation)?;
        let expected = anchor.tensor(&format!("{name}.prepared"))?;
        ensure!(
            shape == expected.shape()[..2] && rgb.len() == expected.data().len(),
            "definition prepared extent mismatch {name}"
        );
        let mismatches = rgb
            .iter()
            .zip(expected.data())
            .filter(|(a, b)| a != b)
            .count();
        defects += usize::from(mismatches > 0);
        println!("N5_M2A_PREPARATION_EXACT cell={name}.prepared mismatches={mismatches}");
        let lanczos = crate::serve::image::resize_lanczos(
            &rgb,
            [shape[0], shape[1], 3],
            [224, 224],
            crate::serve::image::ResizeRounding::Fixed22,
        )?;
        let expected = anchor.tensor(&format!("{name}.lanczos"))?;
        ensure!(
            lanczos.len() == expected.data().len(),
            "definition Lanczos extent mismatch"
        );
        let mismatches = lanczos
            .iter()
            .zip(expected.data())
            .filter(|(a, b)| a != b)
            .count();
        defects += usize::from(mismatches > 0);
        println!("N5_M2A_PREPARATION_EXACT cell={name}.lanczos mismatches={mismatches}");
        let values = rgb
            .iter()
            .map(|&x| f32::from(x) / 255.0)
            .collect::<Vec<_>>();
        let values = resize_bilinear_chw_f32(&values, [shape[0], shape[1], 3], [756, 756])?;
        let key = format!("{name}.bilinear");
        let ids = rows[&key]
            .as_array()
            .context("bilinear sample rows missing")?;
        let selected = |swap: bool| -> Result<Vec<f32>> {
            let mut out = Vec::with_capacity(ids.len() * 3);
            for id in ids {
                let id = usize::try_from(id.as_u64().context("bilinear sample row")?)?;
                let index = if swap { id % 756 * 756 + id / 756 } else { id };
                for c in 0..3 {
                    out.push(values[c * 756 * 756 + index]);
                }
            }
            Ok(out)
        };
        defects += score(&key, &selected(false)?, false)?;
        if frozen["preparation"][&key]["control"]["affected"] == true {
            defects += score(&key, &selected(true)?, true)?;
        }
        cases += 1;
    }
    let position = read_f32(source.tensor("position.source")?)?;
    let resized = resize_bicubic_hwc_f32(&position[1024..], [37, 37, 1024], [54, 54])?;
    let mut selected = [Vec::new(), Vec::new()];
    for id in rows["position.bicubic"]
        .as_array()
        .context("position sample rows missing")?
    {
        let id = usize::try_from(id.as_u64().context("position sample row")?)?;
        for (swap, out) in selected.iter_mut().enumerate() {
            let index = if swap == 0 {
                id
            } else {
                id % 54 * 54 + id / 54
            };
            out.extend_from_slice(&resized[index * 1024..(index + 1) * 1024]);
        }
    }
    defects += score("position.bicubic", &selected[0], false)?;
    defects += score("position.bicubic", &selected[1], true)?;
    ensure!(cases == 12, "preparation cases unexecuted");
    println!(
        "N5_M2A_PREPARATION {} cases={cases} defects={defects} prepared_and_lanczos=exact_comparison spatial_lookup_control=true",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "finite preparation candidate defects");
    Ok(())
}

#[test]
#[ignore = "CPU publisher RGBA/Lanczos fixtures; set FF_PIXAL_CONDITIONING_ROOT"]
fn pixal_preprocessing_matches_publisher_bytes() -> Result<()> {
    let root = std::path::PathBuf::from(
        std::env::var_os("FF_PIXAL_CONDITIONING_ROOT").context("FF_PIXAL_CONDITIONING_ROOT")?,
    );
    let bytes = std::fs::read(root.join("gate-inputs.safetensors"))?;
    let inputs = safetensors::SafeTensors::deserialize(&bytes)?;
    for name in ["cottage", "robot_crab"] {
        let rgba = inputs.tensor(&format!("{name}-rgba"))?;
        let (rgb, shape) = rgba_foreground_crop(rgba.data(), rgba.shape()[1], rgba.shape()[0])?;
        let expected = inputs.tensor(&format!("{name}-prepared"))?;
        ensure!(
            shape == expected.shape()[..2] && rgb == expected.data(),
            "publisher crop mismatch {name}"
        );
        for side in [512, 1024] {
            let resized = crate::serve::image::resize_lanczos(
                &rgb,
                [shape[0], shape[1], 3],
                [side, side],
                crate::serve::image::ResizeRounding::Fixed22,
            )?;
            let expected = inputs.tensor(&format!("{name}-rgb{side}"))?;
            let mismatches = resized
                .iter()
                .zip(expected.data())
                .filter(|(a, b)| a != b)
                .count();
            ensure!(
                mismatches == 0,
                "publisher RGB Lanczos mismatch {name}/{side}: {mismatches} bytes"
            );
        }
    }
    let expected = inputs.tensor("mv-image")?;
    for view in 0..4 {
        let rgba = inputs.tensor(&format!("mv-{view}-rgba"))?;
        let resized = crate::serve::image::resize_lanczos(
            rgba.data(),
            [rgba.shape()[0], rgba.shape()[1], 4],
            [512, 512],
            crate::serve::image::ResizeRounding::Fixed22,
        )?;
        let mut mismatches = 0;
        for (i, pixel) in resized.as_chunks::<4>().0.iter().enumerate() {
            for (c, &byte) in pixel[..3].iter().enumerate() {
                let value = (f32::from(byte) / 255.0) * (f32::from(pixel[3]) / 255.0);
                let offset = ((view * 512 * 512 + i) * 3 + c) * 4;
                let golden = f32::from_le_bytes(expected.data()[offset..offset + 4].try_into()?);
                mismatches += usize::from(value.to_bits() != golden.to_bits());
            }
        }
        ensure!(
            mismatches == 0,
            "publisher multi-view alpha mismatch view={view}: {mismatches} values"
        );
    }
    println!(
        "PASS PIXAL_PREPROCESSING single_media=2 rgb_resizes=4 multi_media=4 mismatched_bytes=0 mismatched_f32_bits=0"
    );
    Ok(())
}

#[test]
fn bf16_finiteness_separable_bicubic_and_extreme_aspect_crop_are_exact() -> Result<()> {
    // Exhaustive boundary verification of integer is_bf16_finite against half::bf16::from_f32.
    for bits in [
        0x0000_0000u32,
        0x8000_0000,
        0x0000_0001,
        0x7F7F_0000,
        0x7F7F_7FFE,
        0x7F7F_7FFF,
        0x7F7F_8000,
        0x7F7F_8001,
        0x7F7F_FFFF,
        0x7F80_0000,
        0x7FC0_0000,
        0xFF7F_7FFF,
        0xFF7F_8000,
        0xFF80_0000,
        0xFFC0_0000,
    ] {
        let v = f32::from_bits(bits);
        assert_eq!(
            is_bf16_finite(v),
            v.is_finite() && half::bf16::from_f32(v).is_finite(),
            "is_bf16_finite mismatch at 0x{bits:08x}"
        );
    }

    // Separable resize_bicubic_hwc_f32 matches direct 2D 4x4 formula bit-for-bit.
    let (h, w, c, oh, ow) = (17usize, 19usize, 32usize, 24usize, 23usize);
    let input: Vec<f32> = (0..h * w * c)
        .map(|i| ((i.wrapping_mul(37) % 199) as f32 - 99.0) * 0.01)
        .collect();
    let fast = resize_bicubic_hwc_f32(&input, [h, w, c], [oh, ow])?;
    let coeff = |v: f32| {
        let x = v.abs();
        if x <= 1.0 {
            (1.25 * x - 2.25) * x * x + 1.0
        } else if x < 2.0 {
            ((-0.75 * x + 3.75) * x - 6.0) * x + 3.0
        } else {
            0.0
        }
    };
    let mut expected = vec![0.0f32; oh * ow * c];
    for y in 0..oh {
        let sy = (y as f32 + 0.5) * (h as f32 / oh as f32) - 0.5;
        let iy = sy.floor() as isize;
        let wy: [f32; 4] = std::array::from_fn(|i| coeff(sy - (iy + i as isize - 1) as f32));
        for x in 0..ow {
            let sx = (x as f32 + 0.5) * (w as f32 / ow as f32) - 0.5;
            let ix = sx.floor() as isize;
            let wx: [f32; 4] = std::array::from_fn(|i| coeff(sx - (ix + i as isize - 1) as f32));
            for ch in 0..c {
                let mut val = 0.0f32;
                for (j, &cy) in wy.iter().enumerate() {
                    let yy = (iy + j as isize - 1).clamp(0, h as isize - 1) as usize;
                    let mut row = 0.0f32;
                    for (i, &cx) in wx.iter().enumerate() {
                        let xx = (ix + i as isize - 1).clamp(0, w as isize - 1) as usize;
                        row += input[(yy * w + xx) * c + ch] * cx;
                    }
                    val += row * cy;
                }
                expected[(y * ow + x) * c + ch] = val;
            }
        }
    }
    for (idx, (a, b)) in fast.iter().zip(&expected).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "bicubic bit mismatch at {idx}");
    }

    // Extreme 2048x1 aspect ratio must not truncate height to 0 in rgba_foreground_crop.
    let mut strip = vec![0u8; 2048 * 4];
    for x in 100..116 {
        strip[x * 4..x * 4 + 4].copy_from_slice(&[200, 100, 50, 255]);
    }
    let (_, [out_h, out_w]) = rgba_foreground_crop(&strip, 2048, 1)?;
    assert!(out_h > 0 && out_w > 0);
    Ok(())
}
