use super::*;
#[cfg(feature = "cuda")]
use super::{
    hi3d::Hi3DImageConditioner,
    idol::{IdolCamera, IdolConfig, IdolOctreeDecoder, IdolVisionEncoderRuntime},
    pixal3d_conditioning::{PixalConditioningRuntime, PixalConditioningShape, ProjectionCamera},
};
use crate::backend::cuda::weights::StoredTensor;
#[cfg(feature = "cuda")]
use crate::backend::cuda::{env_path, fixture_reference};

pub(super) fn test_blas(
    device: &Device,
    output: &std::path::Path,
    closure: std::rc::Rc<crate::backend::cuda::closure::Closure>,
) -> Result<Blas> {
    #[cfg(feature = "cuda")]
    {
        let ops = crate::backend::cuda::ops::Ops::new(&device.ctx)?;
        Blas::new(device, &ops, output, closure)
    }
    #[cfg(feature = "rocm")]
    {
        let _ = (output, closure);
        Blas::new(device.stream.clone())
    }
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "CPU checkpoint headers; set FF_DINOV2_MODEL and FF_CLIP_MODEL"]
fn hi3d_image_inventory_cpu() -> Result<()> {
    for (env, expected) in [("FF_DINOV2_MODEL", 439), ("FF_CLIP_MODEL", 592)] {
        let dir = std::path::PathBuf::from(
            std::env::var_os(env).context("vision model directory missing")?,
        );
        let cfg = VisionEncoderConfig::from_dir(&dir)?;
        let file = std::fs::File::open(dir.join("model.safetensors"))?;
        let map = unsafe { memmap2::MmapOptions::new().map(&file)? };
        let mut loader = SafetensorsLoader::new(&map)?;
        ensure!(
            loader.remaining.len() == expected,
            "published vision inventory count mismatch"
        );
        loader.validate_absolute_vision(&cfg)?;
        let counted: Vec<String> = loader
            .remaining
            .iter()
            .filter(|name| name.as_str() != "embeddings.mask_token")
            .cloned()
            .collect();
        let elements = counted
            .iter()
            .try_fold(0usize, |sum, name| -> Result<usize> {
                Ok(sum + loader.tensor(name)?.shape().iter().product::<usize>())
            })?;
        ensure!(
            elements == cfg.expected_loaded_elements(),
            "vision parameter element accounting mismatch"
        );
        if cfg.model_type == "dinov2" {
            let name = "embeddings.patch_embeddings.projection.weight";
            let tensor = loader.tensor(name)?;
            let wrong = safetensors::tensor::TensorView::new(
                tensor.dtype(),
                vec![1024, 14, 14, 3],
                tensor.data(),
            )?;
            let names: Vec<String> = loader.remaining.iter().cloned().collect();
            let mut tensors = std::collections::BTreeMap::new();
            for stored in &names {
                let view = loader.tensor(stored)?;
                tensors.insert(
                    stored.clone(),
                    safetensors::tensor::TensorView::new(
                        view.dtype(),
                        view.shape().to_vec(),
                        view.data(),
                    )?,
                );
            }
            tensors.insert(name.into(), wrong);
            let mutant = safetensors::tensor::serialize(tensors, None)?;
            let mut mutant = SafetensorsLoader::new(&mutant)?;
            ensure!(
                mutant.validate_absolute_vision(&cfg).is_err(),
                "physical kernel input extent control accepted"
            );
        }
    }
    println!(
        "N5_M2A_INVENTORY PASS dino_tensors=439 clip_tensors=592 clip_vision_tensors=392 integer_positions=true physical_extent_control=rejected GPU_allocations=0"
    );
    Ok(())
}

#[test]
fn f32_block_weight_rejects_f16_overflow() -> Result<()> {
    let value = 131072.0f32;
    let raw = value.to_le_bytes();
    let view = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![1], &raw)?;
    let bytes = safetensors::tensor::serialize([("blocks.0.attn.qkv.weight", view)], None)?;
    let mut loader = SafetensorsLoader::new(&bytes)?;
    let err = loader
        .take_f16_host("blocks.0.attn.qkv.weight", &[1])
        .expect_err("F32 131072.0");
    ensure!(
        err.to_string().contains("blocks.0.attn.qkv.weight")
            && err.to_string().contains("overflows F16 or is non-finite"),
        "{err}"
    );
    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "T2 M2 conditioning gate: FF_T2_DINO_MODEL FF_T2_CONDITIONING_ROOT FF_T2_CONDITIONING_OUTPUT"]
fn t2_conditioning_cells_gpu() -> Result<()> {
    use crate::serve::image::{ResizeRounding, decode_image, resize_lanczos};
    let env = |name: &str| -> Result<std::path::PathBuf> {
        std::env::var_os(name)
            .map(Into::into)
            .with_context(|| format!("{name} missing"))
    };
    let dino_dir = env("FF_T2_DINO_MODEL")?;
    let root = env("FF_T2_CONDITIONING_ROOT")?;
    let out = env("FF_T2_CONDITIONING_OUTPUT")?;
    std::fs::create_dir_all(&out)?;
    let floor: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("conditioning-floor-r1.json"))?)?;
    let cells = floor["cells"]
        .as_array()
        .context("conditioning cells missing")?;
    ensure!(cells.len() == 24, "conditioning cell scope differs");
    let tau = |case: &str, key: &str| -> Result<(f64, f64)> {
        let cell = cells
            .iter()
            .find(|c| c["case"] == case && c["key"] == key)
            .with_context(|| format!("cell {case}/{key} missing"))?;
        Ok((
            cell["tau"]["max_abs"].as_f64().context("tau max_abs")?,
            cell["tau"]["rmse"].as_f64().context("tau rmse")?,
        ))
    };
    let read_cell = |case: &str, key: &str| -> Result<Vec<f32>> {
        let bytes = std::fs::read(root.join(format!("conditioning-r0a/{case}-{key}.safetensors")))?;
        let st = safetensors::SafeTensors::deserialize(&bytes)?;
        read_f32_tensor(&st, key)
    };
    let metric = |a: &[f32], b: &[f32]| -> Result<(f64, f64)> {
        crate::verify::max_abs_rmse("vision.conditioning", a, b)
    };
    fn other_case(fixture: &str, side: u32) -> String {
        let other = if fixture == "cottage" {
            "robot_crab"
        } else {
            "cottage"
        };
        format!("{other}-{side}")
    }
    let device = Device::new(0)?;
    let mut blas = test_blas(
        &device,
        &out,
        std::rc::Rc::new(crate::backend::cuda::closure::Closure::new(
            false,
            "t2 conditioning gate".into(),
        )),
    )?;
    let (free, total) = device.ctx.mem_get_info()?;
    let limit = (total - total / 8).saturating_sub(total - free);
    let blocks: [usize; 3] = [0, 11, 23];
    let mut defects = 0usize;
    let mut scored = 0usize;
    let project = env("FF_T2_PROJECT")?;
    let decode_rgba = |path: &std::path::Path| -> Result<(Vec<u8>, [usize; 3])> {
        let reader = std::io::BufReader::new(std::fs::File::open(path)?);
        let mut decoder = png::Decoder::new(reader);
        decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
        let mut reader = decoder.read_info()?;
        let mut bytes = vec![0u8; reader.output_buffer_size().unwrap_or(0)];
        let info = reader.next_frame(&mut bytes)?;
        ensure!(
            info.bit_depth == png::BitDepth::Eight && info.color_type == png::ColorType::Rgba,
            "fixture RGBA decode mismatch: {}",
            path.display()
        );
        let [w, h] = [info.width as usize, info.height as usize];
        Ok((bytes, [h, w, 4]))
    };
    let original = |fixture: &str| -> Result<(Vec<u8>, [usize; 3])> {
        let path = if fixture == "odd" {
            project.join("evidence/T2-M0-r1/odd-rgba.png")
        } else {
            project.join(format!("fixtures/pixal3d/{fixture}.png"))
        };
        decode_rgba(&path)
    };
    let preprocess_audit: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("preprocess-audit.json"))?)?;
    let audit_cells = preprocess_audit["cells"]
        .as_array()
        .context("preprocess audit cells missing")?;
    ensure!(audit_cells.len() == 6, "preprocess audit scope differs");
    let mut crops: std::collections::BTreeMap<&'static str, (Vec<u8>, [usize; 2])> =
        std::collections::BTreeMap::new();
    for fixture in ["cottage", "robot_crab", "odd"] {
        let (rgba, shape) = original(fixture)?;
        let (crop, crop_shape) = TrellisImageConditioner::preprocess_rgba(&rgba, shape, 1.0)?;
        let expected_crop = decode_image(
            &std::fs::read(root.join(format!("conditioning-r0a/{fixture}-crop.png")))?,
            Some("image/png"),
        )?;
        ensure!(
            crop_shape == [expected_crop.height, expected_crop.width],
            "{fixture} crop shape mismatch"
        );
        let crop_mismatches = crop
            .iter()
            .zip(expected_crop.pixels.iter())
            .filter(|(a, b)| a != b)
            .count();
        println!("T2_M2_CROP_EXACT fixture={fixture} mismatches={crop_mismatches}");
        defects += usize::from(crop_mismatches > 0);
        scored += 1;
        let (wrong_crop, wrong_shape) =
            TrellisImageConditioner::preprocess_rgba(&rgba, shape, 1.1)?;
        for side in [512u32, 1024] {
            let baseline = resize_lanczos(
                &crop,
                [crop_shape[0], crop_shape[1], 3],
                [side as usize, side as usize],
                ResizeRounding::Fixed22,
            )?;
            let stored = decode_image(
                &std::fs::read(root.join(format!("conditioning-r0a/{fixture}-{side}-rgb.png")))?,
                Some("image/png"),
            )?;
            let mismatches = baseline
                .iter()
                .zip(stored.pixels.iter())
                .filter(|(a, b)| a != b)
                .count();
            println!(
                "T2_M2_PREPARATION_EXACT fixture={fixture} side={side} mismatches={mismatches}"
            );
            defects += usize::from(mismatches > 0);
            scored += 1;
            let control = resize_lanczos(
                &wrong_crop,
                [wrong_shape[0], wrong_shape[1], 3],
                [side as usize, side as usize],
                ResizeRounding::Fixed22,
            )?;
            let differences = control
                .iter()
                .zip(baseline.iter())
                .filter(|(a, b)| a != b)
                .count();
            let frozen = audit_cells
                .iter()
                .find(|c| c["fixture"] == fixture && c["side"].as_u64() == Some(side as u64))
                .with_context(|| format!("audit cell {fixture}/{side} missing"))?;
            let frozen_control = frozen["control_differing_elements"]
                .as_u64()
                .context("frozen control")?;
            println!(
                "T2_M2_PREPROCESS_CONTROL fixture={fixture} side={side} differences={differences} frozen={frozen_control} result={}",
                if differences == frozen_control as usize {
                    "PASS"
                } else {
                    "DEFECT"
                }
            );
            defects += usize::from(differences != frozen_control as usize);
            scored += 1;
        }
        crops.insert(
            match fixture {
                "cottage" => "cottage",
                "robot_crab" => "robot_crab",
                _ => "odd",
            },
            (crop, crop_shape),
        );
    }
    for side in [512u32, 1024] {
        let mut conditioner =
            TrellisImageConditioner::load(&device, &mut blas, &dino_dir, side, &blocks, limit)?;
        for fixture in ["cottage", "robot_crab"] {
            let case = format!("{fixture}-{side}");
            let (crop, crop_shape) = crops.get(fixture).context("native crop missing")?.clone();
            let resized = resize_lanczos(
                &crop,
                [crop_shape[0], crop_shape[1], 3],
                [side as usize, side as usize],
                ResizeRounding::Fixed22,
            )?;
            let expected = decode_image(
                &std::fs::read(root.join(format!("conditioning-r0a/{fixture}-{side}-rgb.png")))?,
                Some("image/png"),
            )?;
            let mismatches = resized
                .iter()
                .zip(expected.pixels.iter())
                .filter(|(a, b)| a != b)
                .count();
            println!("T2_M2_PREPARATION_REPLAY case={case} mismatches={mismatches}");
            defects += usize::from(mismatches > 0);
            scored += 1;
            let chw = TrellisImageConditioner::prepare_chw(
                &crop,
                [crop_shape[0], crop_shape[1], 3],
                side,
            )?;
            let mean = [0.485f32, 0.456, 0.406];
            let std = [0.229f32, 0.224, 0.225];
            let normalized: Vec<f32> = chw
                .iter()
                .enumerate()
                .map(|(index, value)| {
                    let channel = index / (side as usize * side as usize);
                    (value - mean[channel]) / std[channel]
                })
                .collect();
            let run = |cond: &mut TrellisImageConditioner| -> Result<Vec<(String, Vec<f32>)>> {
                let stages = cond.encode_stages(&blas, &chw, &blocks)?;
                let mut values = vec![
                    ("actual_pixels".to_string(), normalized.clone()),
                    ("embedding".to_string(), stages.embedding),
                    ("features".to_string(), stages.features),
                ];
                for (block, tensor) in stages.blocks {
                    values.push((format!("block{block}"), tensor));
                }
                Ok(values)
            };
            let eager = run(&mut conditioner)?;
            let stream = &device.stream;
            stream.synchronize()?;
            conditioner.stage(&chw)?;
            stream.begin_capture(
                cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )?;
            let launch = conditioner.compute(&blas, &blocks);
            let graph = stream.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
            launch?;
            let graph = graph?.context("empty conditioning graph")?;
            graph.launch().context("launch conditioning graph")?;
            stream.synchronize()?;
            let replay = conditioner.read_stages(&blocks)?;
            let replay = {
                let stages = replay;
                let mut values = vec![
                    ("actual_pixels".to_string(), normalized.clone()),
                    ("embedding".to_string(), stages.embedding),
                    ("features".to_string(), stages.features),
                ];
                for (block, tensor) in stages.blocks {
                    values.push((format!("block{block}"), tensor));
                }
                values
            };
            ensure!(
                replay.len() == eager.len(),
                "graph/eager stage count mismatch"
            );
            for ((name, a), (_, b)) in replay.iter().zip(&eager) {
                let identical = a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
                println!("T2_M2_GRAPH_EAGER_IDENTICAL case={case} key={name} bits={identical}");
                defects += usize::from(!identical);
            }
            for (name, native) in &eager {
                let (tau_max, tau_rmse) = tau(&case, name)?;
                let reference = read_cell(&case, name)?;
                let (max_abs, rmse) = metric(native, &reference)?;
                let pass = max_abs <= tau_max && rmse <= tau_rmse;
                let other_reference = read_cell(&other_case(fixture, side), name)?;
                let (control_max, control_rmse) = metric(native, &other_reference)?;
                let control_ok = control_max > 10.0 * tau_max && control_rmse > 10.0 * tau_rmse;
                println!(
                    "T2_M2_CONDITIONING_CELL case={case} key={name} max_abs={max_abs:.15e} rmse={rmse:.15e} tau_max={tau_max:.15e} tau_rmse={tau_rmse:.15e} control_max={control_max:.15e} control_rmse={control_rmse:.15e} result={}",
                    if pass { "PASS" } else { "DEFECT" }
                );
                defects += usize::from(!pass) + usize::from(!control_ok);
                scored += 1;
            }
        }
    }
    ensure!(defects == 0, "T2 M2 conditioning gate defects: {defects}");
    println!(
        "PASS T2_M2_CONDITIONING cells={scored} blocks=3 stages=16 exact_preprocessing=4 graph_eager_bit_identical=true"
    );
    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "capture-order discriminator: FF_T2_DINO_MODEL FF_T2_CONDITIONING_ORDER_INPUT"]
fn trellis_conditioner_capture_order_gpu() -> Result<()> {
    let dino_dir: std::path::PathBuf = std::env::var_os("FF_T2_DINO_MODEL")
        .map(Into::into)
        .context("FF_DINOV2_MODEL missing")?;
    let input: std::path::PathBuf = std::env::var_os("FF_T2_CONDITIONING_ORDER_INPUT")
        .map(Into::into)
        .context("FF_T2_CONDITIONING_ORDER_INPUT missing")?;
    let device = Device::new(0)?;
    let output = input
        .parent()
        .map(std::path::Path::to_path_buf)
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    let mut blas = test_blas(
        &device,
        &output,
        std::rc::Rc::new(crate::backend::cuda::closure::Closure::new(
            false,
            "capture order discriminator".into(),
        )),
    )?;
    let (free, total) = device.ctx.mem_get_info()?;
    let limit = (total - total / 8).saturating_sub(total - free);
    let mut conditioner =
        TrellisImageConditioner::load(&device, &mut blas, &dino_dir, 512, &[23, 0, 11], limit)?;
    let bytes = std::fs::read(&input)?;
    let mut chw = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.as_chunks::<4>().0 {
        chw.push(f32::from_le_bytes(*chunk));
    }
    let descending = conditioner.encode_stages(&blas, &chw, &[23, 0, 11])?;
    let ascending = conditioner.encode_stages(&blas, &chw, &[0, 11, 23])?;
    ensure!(
        descending.embedding.len() == ascending.embedding.len()
            && descending
                .embedding
                .iter()
                .zip(&ascending.embedding)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
        "embedding differs across capture orders"
    );
    fn find(stages: &TrellisConditioningStages, block: usize) -> Result<&[f32]> {
        Ok(stages
            .blocks
            .iter()
            .find(|(index, _)| *index == block)
            .with_context(|| format!("block {block} missing"))?
            .1
            .as_slice())
    }
    for block in [0usize, 11, 23] {
        let a = find(&descending, block)?;
        let b = find(&ascending, block)?;
        ensure!(
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "block {block} differs across capture orders"
        );
    }
    println!("PASS T2_M2_CAPTURE_ORDER blocks=23,0,11_vs_0,11,23 identical=true");
    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires image definition fixtures, DINOv2 and CLIP checkpoints"]
fn hi3d_image_conditioning_definition_gpu() -> Result<()> {
    use crate::backend::cuda::closure::Closure;
    use std::{collections::BTreeMap, path::PathBuf, rc::Rc};
    let path = |name: &str| -> Result<PathBuf> {
        Ok(PathBuf::from(
            std::env::var_os(name).with_context(|| format!("{name} missing"))?,
        ))
    };
    let root = path("FF_HI3D_IMAGE_FIXTURES")?;
    let frozen: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("FROZEN.json"))?)?;
    let preparation_frozen = match frozen["scope"].as_str() {
        Some("encoder62_only") => false,
        Some("encoder62_preparation37") => true,
        _ => anyhow::bail!("unsupported image freeze scope"),
    };
    let prepared_bytes = std::fs::read(
        env_path("FF_HI3D_IMAGE_PREPARATION_REFERENCE")?.join("preparation-anchor.safetensors"),
    )?;
    let prepared = safetensors::SafeTensors::deserialize(&prepared_bytes)?;
    let cells = frozen["cells"]
        .as_object()
        .context("image frozen cells missing")?;
    ensure!(cells.len() == 62, "image frozen cell scope differs");
    let input_bytes =
        std::fs::read(env_path("FF_HI3D_IMAGE_PREPARATION_REFERENCE")?.join("inputs.safetensors"))?;
    let inputs = safetensors::SafeTensors::deserialize(&input_bytes)?;
    let anchor_bytes =
        std::fs::read(env_path("FF_HI3D_IMAGE_PREPARATION_REFERENCE")?.join("anchor.safetensors"))?;
    let anchor = safetensors::SafeTensors::deserialize(&anchor_bytes)?;
    let operator_bytes = std::fs::read(
        env_path("FF_HI3D_IMAGE_PREPARATION_REFERENCE")?.join("operator-inputs.safetensors"),
    )?;
    let operator_inputs = safetensors::SafeTensors::deserialize(&operator_bytes)?;
    let observations: serde_json::Value = serde_json::from_slice(&std::fs::read(
        env_path("FF_HI3D_IMAGE_PREPARATION_REFERENCE")?.join("observations.json"),
    )?)?;
    let selected = &observations["selected_rows"];
    let device = Device::new(0)?;
    let stream = &device.stream;
    let output = path("FF_HI3D_IMAGE_OUTPUT")?;
    std::fs::create_dir_all(&output)?;
    let mut blas = test_blas(
        &device,
        &output,
        Rc::new(Closure::new(false, "image definition gate".into())),
    )?;
    let mut runtime = Hi3DImageConditioner::load(
        &device,
        &mut blas,
        &path("FF_DINOV2_MODEL")?,
        &path("FF_CLIP_MODEL")?,
        {
            let (free, total) = device.ctx.mem_get_info()?;
            (total - total / 8).saturating_sub(total - free)
        },
    )?;
    let mut actual = BTreeMap::new();
    let mut replay = BTreeMap::new();
    for (name, common) in [("cottage", true), ("robot_crab", true), ("cottage", false)] {
        let rgba = inputs.tensor(&format!("{name}.rgba"))?;
        let orientation = inputs.tensor(&format!("{name}.orientation"))?;
        let orientation = u8::try_from(i32::from_le_bytes(orientation.data().try_into()?))?;
        let mut taps = BTreeMap::new();
        let mut tap = |family: usize, index: usize, values: &CudaSlice<f32>| -> Result<()> {
            if ![0, 11, 23].contains(&index) {
                return Ok(());
            }
            let family = if family == 0 { "dino" } else { "clip" };
            let key = format!("{family}.block{index}");
            let ids = selected[&key]
                .as_array()
                .context("encoder selected rows missing")?;
            let host = stream.clone_dtoh(values)?;
            let mut rows = Vec::with_capacity(ids.len() * 1024);
            for id in ids {
                let start = usize::try_from(id.as_u64().context("encoder selected row")?)? * 1024;
                rows.extend_from_slice(
                    host.get(start..start + 1024)
                        .context("encoder selected row outside hidden state")?,
                );
            }
            taps.insert(format!("{name}.{key}"), rows);
            Ok(())
        };
        let context = if common {
            let rgb = prepared.tensor(&format!("{name}.prepared"))?;
            runtime.encode_rgb_tapped(
                &blas,
                rgb.data(),
                [rgb.shape()[0], rgb.shape()[1]],
                Some(&mut tap),
            )?
        } else {
            runtime.encode_rgba_tapped(
                &blas,
                rgba.data(),
                [rgba.shape()[0], rgba.shape()[1]],
                orientation,
                Some(&mut tap),
            )?
        };
        let context = stream.clone_dtoh(context)?;
        taps.insert(format!("{name}.context"), context);
        if actual.contains_key(&format!("{name}.context")) {
            replay = taps;
        } else {
            actual.extend(taps);
        }
    }
    ensure!(
        runtime.encoder_calls() == [3, 3],
        "native encoder call count mismatch"
    );
    for image in ["cottage", "robot_crab"] {
        for (family, (encoder, _)) in runtime.encoders.iter().enumerate() {
            let family = if family == 0 { "dino" } else { "clip" };
            for index in [0, 11, 23] {
                let layer = &encoder.layers[index];
                let suffixes: &[&str] = if family == "dino" {
                    &["norm1", "norm2", "scale1", "scale2", "activation"]
                } else {
                    &["norm1", "norm2", "activation"]
                };
                for &suffix in suffixes {
                    let key = format!("{image}.{family}.block{index}.{suffix}");
                    let tensor = operator_inputs.tensor(&format!("{key}.input"))?;
                    let width = u32::try_from(
                        *tensor
                            .shape()
                            .last()
                            .context("operator input width missing")?,
                    )?;
                    let host = read_f32_tensor(&operator_inputs, &format!("{key}.input"))?;
                    let rows = u32::try_from(host.len() / width as usize)?;
                    let input = stream.clone_htod(&host)?;
                    let result = stream.alloc_zeros::<f32>(host.len())?;
                    match suffix {
                        "norm1" | "norm2" => encoder.layer_norm(
                            stream,
                            if suffix == "norm1" {
                                &layer.norm1
                            } else {
                                &layer.norm2
                            },
                            &input,
                            &result,
                            rows,
                        )?,
                        "scale1" | "scale2" => encoder.scale_residual(
                            stream,
                            &result,
                            &input,
                            if suffix == "scale1" {
                                &layer.scale1
                            } else {
                                &layer.scale2
                            },
                            rows,
                        )?,
                        "activation" => unsafe {
                            stream
                                .launch_builder(&encoder.kernels.gelu)
                                .arg(&input)
                                .arg(&0u64)
                                .arg(&result)
                                .arg(&rows)
                                .arg(&width)
                                .launch(grid(host.len().div_ceil(256).min(65535), 256))?;
                        },
                        _ => unreachable!(),
                    }
                    actual.insert(key, stream.clone_dtoh(&result)?);
                }
            }
        }
    }
    ensure!(actual.len() == cells.len(), "native image cells unexecuted");
    let mut defects = 0;
    let mut score = |name: &str,
                     candidate: &[f32],
                     reference: &[f32],
                     control: bool,
                     comparison: &str,
                     gated: bool|
     -> Result<()> {
        let (max, rmse) =
            crate::verify::max_abs_rmse(&format!("vision.image.{name}"), candidate, reference)?;
        for (metric, value) in [("max_abs", max), ("rmse", rmse)] {
            let bound = cells[name]["bounds"][metric]
                .as_f64()
                .context("image bound missing")?;
            let defect = if control {
                value <= 10.0 * bound
            } else {
                value > bound
            };
            defects += usize::from(gated && defect);
            println!(
                "N5_M2A_IMAGE_METRIC cell={name} metric={metric} value={value:.15e} bound={bound:.15e} control={control} comparison={comparison} result={}",
                if !gated {
                    "MEASUREMENT"
                } else if defect {
                    "DEFECT"
                } else {
                    "PASS"
                }
            );
        }
        Ok(())
    };
    ensure!(replay.len() == 7, "A-B-A replay taps unexecuted");
    for (name, values) in &replay {
        score(
            name,
            values,
            &actual[name],
            false,
            "A_B_A_native_RGBA",
            preparation_frozen,
        )?;
    }
    for name in cells.keys() {
        let reference = read_f32_tensor(&anchor, name)?;
        let (image, suffix) = name.split_once('.').context("image cell key")?;
        let other = if image == "cottage" {
            "robot_crab"
        } else {
            "cottage"
        };
        score(
            name,
            &actual[name],
            &reference,
            false,
            "definition_common_RGB",
            true,
        )?;
        score(
            name,
            &actual[&format!("{other}.{suffix}")],
            &reference,
            true,
            "image_swap",
            true,
        )?;
    }
    let calls = runtime.encoder_calls();
    let allocated_bytes = runtime.allocated_bytes;
    let context = runtime.into_context()?;
    ensure!(
        context.len() == 2917 * 2048,
        "retained image context extent mismatch"
    );
    println!(
        "N5_M2A_IMAGE_GATE {} cells={} defects={defects} calls={calls:?} common_RGB_images=2 native_RGBA_gated={preparation_frozen} A_B_A_checked=true allocated_bytes={allocated_bytes} retained_context_bytes={} encoder_storage_released=true no_timing=true",
        if defects == 0 { "PASS" } else { "DEFECT" },
        cells.len(),
        context.num_bytes()
    );
    ensure!(defects == 0, "finite image candidate defects");
    Ok(())
}

fn q38_geometry() -> VisionGeometry {
    VisionGeometry {
        spec: VisionSpec::q38(),
        patch: PATCH,
        mlp: 4304,
        insert_scale: 1,
        insert_layer: None,
        deepstack: None,
    }
}
#[test]
fn minicpm_window_attention_holds_no_key_tile_padding() -> Result<()> {
    let root = serde_json::from_str(include_str!("../../../tests/data/minicpm-config.json"))?;
    let model = ModelSpec::minicpm(&root, &serde_json::json!({"eos_token_id":[248044,248046]}))?;
    let geometry = VisionGeometry::from_model(&model)?;
    // One image of 1,120 patches, the recorded 4090 media request.
    let grid = [crate::vision_input::ImageGrid { t: 1, h: 28, w: 40 }];
    let mut packings = VisionPackings::new(&geometry, &grid)?;
    let window = packings.window.as_ref().context("insert window packing")?;
    assert_eq!((window.real_rows(), window.padded_rows()), (1120, 1120));
    let prefix = if cfg!(feature = "rocm") { 5_160_960 } else { 0 };
    assert_eq!(
        tower_bytes(&geometry, &packings, true)?.0,
        44_383_000 + prefix
    );
    // Planted mutant: the windows padded to the key tile, the recorded request bytes.
    packings.window = Some(PatchPacking::build(&[PatchGrid { h: 2, w: 2 }; 280])?);
    assert_eq!(
        tower_bytes(&geometry, &packings, true)?.0,
        121_649_944 + prefix
    );
    Ok(())
}

#[test]
fn tower_budget_includes_image_padding_and_merger_output() -> Result<()> {
    let packing = PatchPacking::build(&[PatchGrid { h: 2, w: 2 }, PatchGrid { h: 2, w: 4 }])?;
    assert_eq!((packing.real_rows(), packing.padded_rows()), (12, 128));
    let packings = VisionPackings {
        tower: packing.clone(),
        down: None,
        window: None,
    };
    let (bytes, scratch) = tower_bytes(&q38_geometry(), &packings, true)?;
    let row_bytes = if cfg!(feature = "rocm") { 23072 } else { 18464 };
    let expected =
        12 * row_bytes + 12 * (1152 * 5 + 4304) * 2 + 128 * 1152 * 2 + 3 * 5120 * 2 + 40 + scratch;
    assert_eq!(bytes, expected);
    assert!(scratch >= VisionMergerOps::workspace(&VisionSpec::q38(), 12)?.bytes as usize);
    let deepstack = VisionGeometry {
        deepstack: Some([8, 16, 24]),
        ..q38_geometry()
    };
    assert_eq!(
        tower_bytes(&deepstack, &packings, true)?,
        (expected + 3 * 3 * 5120 * 2, scratch)
    );
    let root = serde_json::from_str(include_str!("../../../tests/data/gemma4-e2b-config.json"))?;
    let model = ModelSpec::gemma4(&root, &serde_json::json!({"eos_token_id":1}))?;
    let vision = model
        .vision
        .as_ref()
        .context("vision configuration missing")?;
    let ids = [
        vec![vision.start_token],
        vec![vision.image_token; 280],
        vec![vision.end_token],
    ]
    .concat()
    .repeat(2);
    let modalities = [vec![0], vec![1; 280], vec![0]].concat().repeat(2);
    let pixels = vec![0.25; 2 * 2520 * 768];
    let grids = [ImageGrid { t: 1, h: 42, w: 60 }; 2];
    let input = MultimodalInput {
        audio: &[],
        input_ids: &ids,
        modality_ids: &modalities,
        pixel_values: &pixels,
        grids: &grids,
    };
    let single = MultimodalInput {
        audio: &[],
        input_ids: &ids[..282],
        modality_ids: &modalities[..282],
        pixel_values: &pixels[..2520 * 768],
        grids: &grids[..1],
    };
    let single_bytes = VisionRuntime::request_bytes(&model, &single, 1024, false)?;
    let pair_bytes = VisionRuntime::request_bytes(&model, &input, 1024, false)?;
    assert_eq!(
        pair_bytes - single_bytes,
        2520 * (4 * 768 + 2 * 64) + 280 * 1536 * 2 + 64
    );
    assert!(single_bytes >= 2520 * 768 * 4 + 280 * 1536 * 2 + 2520 * 768 * 2);
    assert!(VisionRuntime::request_bytes(&model, &input, 512, false).is_err());
    Ok(())
}

#[test]
#[ignore = "requires local vision GPU window; pack and graph position checks"]
fn vision_pack_positions_gpu() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_VISION_WINDOW").as_deref() == Ok("granted"),
        "vision GPU window missing"
    );
    let device = Device::new(0)?;
    let s = &device.stream;
    let io = VisionIo::new(&device, OUTPUT)?;
    let packing = PatchPacking::build(&[PatchGrid { h: 2, w: 2 }, PatchGrid { h: 14, w: 20 }])?;
    let rows = packing.real_rows();
    let padded = packing.padded_rows();
    let host: Vec<_> = (0..rows as usize * 3456)
        .map(|i| bf16::from_bits((i as u16).wrapping_mul(40503)))
        .collect();
    let raw = s.clone_htod(&host)?;
    let guard = bf16::from_bits(0xa55a);
    let guard_words = 8;
    let guarded = |n| s.clone_htod(&vec![guard; n + 2 * guard_words]);
    let q = guarded(rows as usize * 1152)?;
    let k = guarded(rows as usize * 1152)?;
    let v = guarded(padded as usize * 1152)?;
    let input = dense(&raw, s, [rows, 3456])?;
    let qv = dense_at(&q, s, [16, rows, 72], guard_words)?;
    let kv = dense_at(&k, s, [16, rows, 72], guard_words)?;
    let vv = dense_at(&v, s, [16, padded, 72], guard_words)?;
    let mut misaligned = qv;
    misaligned.ptr += 2;
    assert!(
        io.pack_fused(s, &input, [&misaligned, &kv, &vv], [[0, 0, 1]])
            .is_err()
    );
    let wrong_shape = dense_at(&q, s, [16, rows, 71], guard_words)?;
    assert!(
        io.pack_fused(s, &input, [&wrong_shape, &kv, &vv], [[0, 0, 1]])
            .is_err()
    );
    for image in 0..packing.images() {
        let first = packing.cu_seqlens()[image] as u32;
        let n = packing.cu_seqlens()[image + 1] as u32 - first;
        let key_first = packing.k_bases()[image] as u32;
        for (offset, count) in [(0, n - 1), (n - 1, 1)] {
            io.pack_fused(
                s,
                &input,
                [&qv, &kv, &vv],
                [[first + offset, key_first + offset, count]],
            )?;
        }
    }
    let q = s.clone_dtoh(&q)?;
    let k = s.clone_dtoh(&k)?;
    let v = s.clone_dtoh(&v)?;
    let mut expected_v = vec![guard.to_bits(); v.len()];
    for image in 0..packing.images() {
        let first = packing.cu_seqlens()[image] as usize;
        let end = packing.cu_seqlens()[image + 1] as usize;
        for row in first..end {
            for h in 0..16usize {
                for d in 0..72 {
                    let src = row * 3456 + h * 72 + d;
                    let dst = guard_words + (h * rows as usize + row) * 72 + d;
                    assert_eq!(q[dst].to_bits(), host[src].to_bits());
                    assert_eq!(k[dst].to_bits(), host[src + 1152].to_bits());
                    let vr = packing.k_bases()[image] as usize + row - first;
                    expected_v[guard_words + (h * padded as usize + vr) * 72 + d] =
                        host[src + 2304].to_bits();
                }
            }
        }
    }
    let bits: Vec<_> = v.into_iter().map(bf16::to_bits).collect();
    assert_eq!(
        bits, expected_v,
        "V packing changed an image or its padding"
    );
    let wrong_base = packing.cu_seqlens()[1] as usize;
    assert_ne!(
        bits[guard_words + wrong_base * 72],
        host[wrong_base * 3456 + 2304].to_bits()
    );
    for plane in [&q, &k] {
        assert!(
            plane[..guard_words]
                .iter()
                .chain(&plane[plane.len() - guard_words..])
                .all(|word| word.to_bits() == guard.to_bits())
        );
    }

    let gather =
        cubin::module(&device.ctx, "q38_vision_io")?.load_function("q38_text_positions")?;
    let image_axes: Vec<i32> = (0..12).flat_map(|p| [p, p / 2, p / 3]).collect();
    let mut table = s.clone_htod(&image_axes)?;
    let active = s.clone_htod(&[-1i32; 15])?;
    let mut meta = s.clone_htod(&[2i32, 3, 5, 12, 1, 0, 0, 0])?;
    let tp = {
        let (ptr, _guard) = table.device_ptr(s);
        ptr
    };
    let ap = {
        let (ptr, _guard) = active.device_ptr(s);
        ptr
    };
    let mp = {
        let (ptr, _guard) = meta.device_ptr(s);
        ptr
    };
    let launch = || -> Result<()> {
        unsafe {
            s.launch_builder(&gather)
                .arg(&tp)
                .arg(&ap)
                .arg(&mp)
                .arg(&5u32)
                .launch(grid(1, 256))?;
        }
        Ok(())
    };
    launch()?;
    let got = s.clone_dtoh(&active)?;
    assert_eq!(&got[..9], &image_axes[6..15]);
    assert_eq!(&got[9..], &[-1; 6]);
    s.memcpy_htod(&[5i32, 1, 6, 12, 1, 0, 0, 0], &mut meta)?;
    s.synchronize()?;
    let graph = crate::backend::cuda::moe::testing::capture(s, launch)?;
    graph.launch()?;
    assert_eq!(&s.clone_dtoh(&active)?[..3], &image_axes[15..18]);
    let text: Vec<i32> = (0..12).flat_map(|p| [p; 3]).collect();
    s.memcpy_htod(&text, &mut table)?;
    s.memcpy_htod(&[6i32, 1, 7, 12, 1, 0, 0, 0], &mut meta)?;
    graph.launch()?;
    assert_eq!(&s.clone_dtoh(&active)?[..3], &[6; 3]);
    eprintln!("VISION_PACK_AND_POSITIONS two images/padding/nonzero prefix/tail/graph/reset PASS");
    Ok(())
}
#[test]
fn prefix_budget_is_checked_and_counts_each_live_buffer() {
    let row_bytes = if cfg!(feature = "rocm") { 23072 } else { 18464 };
    assert_eq!(
        prefix_bytes(256, &q38_geometry(), true).unwrap(),
        256 * row_bytes
    );
    for (rows, delta) in [(1120, 5_160_960), (7104, 32_735_232)] {
        let geometry = q38_geometry();
        let off = prefix_bytes(rows, &geometry, false).unwrap();
        let on = prefix_bytes(rows, &geometry, true).unwrap();
        assert_eq!(on - off, delta);
        let packing = VisionPackings::new(
            &geometry,
            &[ImageGrid {
                t: 1,
                h: 2,
                w: rows as u32 / 2,
            }],
        )
        .unwrap();
        let (off_total, scratch) = tower_bytes(&geometry, &packing, false).unwrap();
        let (on_total, trace_scratch) = tower_bytes(&geometry, &packing, true).unwrap();
        assert_eq!(on_total - off_total, delta);
        assert_eq!(scratch, trace_scratch);
        let free = off_total + 4096;
        assert!(check_vision_budget(off_total, free, 4096).is_ok());
        assert!(check_vision_budget(on_total, free, 4096).is_err());
    }
    assert!(prefix_bytes(0, &q38_geometry(), true).is_err());
    assert!(prefix_bytes(usize::MAX, &q38_geometry(), true).is_err());
}
#[test]
fn splice_guards_reject_mismatched_ranges_and_aliases() -> Result<()> {
    let features = unsafe {
        Tensor::new(
            0x10000,
            [4, OUTPUT],
            [u64::from(OUTPUT), 1],
            4 * u64::from(OUTPUT) * 2,
        )?
    };
    let output = unsafe {
        Tensor::new(
            0x100000,
            [6, OUTPUT],
            [u64::from(OUTPUT), 1],
            6 * u64::from(OUTPUT) * 2,
        )?
    };
    let good = SpliceRange {
        chunk_rows: 2..5,
        feature_rows: 1..4,
    };
    assert_eq!(splice_bounds(&features, &output, &good, OUTPUT)?, 3);
    assert!(
        splice_bounds(
            &features,
            &output,
            &SpliceRange {
                chunk_rows: 2..5,
                feature_rows: 2..5
            },
            OUTPUT
        )
        .is_err()
    );
    assert!(
        splice_bounds(
            &features,
            &output,
            &SpliceRange {
                chunk_rows: 2..6,
                feature_rows: 1..4
            },
            OUTPUT
        )
        .is_err()
    );
    assert!(splice_bounds(&features, &features, &good, OUTPUT).is_err());
    Ok(())
}

#[test]
#[ignore = "requires explicit local vision GPU window: FF_Q38_VISION_WINDOW=granted"]
fn vision_io_gpu() -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_VISION_WINDOW").as_deref() == Ok("granted"),
        "vision GPU window missing"
    );
    let device = Device::new(0)?;
    let s = &device.stream;
    let io = Arc::new(VisionIo::new(&device, OUTPUT)?);
    let model = ModelSpec::qwen(
        &serde_json::from_str(include_str!("../../../tests/data/q38-config.json"))?,
        &serde_json::Value::Null,
    )?;
    let image_grids = [crate::vision_input::ImageGrid { t: 1, h: 4, w: 6 }];
    let rows = 24u32;
    let physical_fp16 = device.info.arch.fp16_stored_half();
    let store = |x: f32| {
        if physical_fp16 {
            bf16::from_bits(half::f16::from_f32(x).to_bits())
        } else {
            bf16::from_f32(x)
        }
    };
    let load = |x: bf16| {
        if physical_fp16 {
            half::f16::from_bits(x.to_bits()).to_f32()
        } else {
            x.to_f32()
        }
    };
    let pattern = [
        -1.0f32,
        -0.25,
        -0.0,
        0.0,
        0.1,
        f32::from_bits(0x3f80_8000),
        1.0039064,
        f32::from_bits(0xbf80_8000),
    ];
    let pixels: Vec<_> = (0..rows as usize * PATCH as usize)
        .map(|i| pattern[i % pattern.len()])
        .collect();
    let input = s.clone_htod(&pixels)?;
    let packed = s.clone_htod(&vec![bf16::NAN; pixels.len()])?;
    io.cast_patches(
        s,
        dense(&input, s, [rows, PATCH])?,
        &mut TensorMut(dense(&packed, s, [rows, PATCH])?),
        PATCH,
    )?;
    ensure!(
        s.clone_dtoh(&packed)?
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
            == pixels
                .iter()
                .copied()
                .map(|v| store(v).to_bits())
                .collect::<Vec<_>>(),
        "patch cast mismatch"
    );

    let tables = VisionPositions::new(
        model.vision.as_ref().unwrap(),
        model.architecture,
        &image_grids,
        rows as usize,
    )?;
    let indices: Vec<_> = tables.bilinear_indices.iter().flatten().copied().collect();
    let coefficients: Vec<_> = tables.bilinear_weights.iter().flatten().copied().collect();
    let position_host: Vec<_> = (0..2304 * HIDDEN as usize)
        .map(|i| bf16::from_f32((i % 17) as f32 / 32.0 - 0.25))
        .collect();
    let patch_host: Vec<_> = (0..rows as usize * HIDDEN as usize)
        .map(|i| store((i % 7) as f32 / 16.0 - 0.125))
        .collect();
    let position = s.clone_htod(&position_host)?;
    let patch = s.clone_htod(&patch_host)?;
    let index = s.clone_htod(&indices)?;
    let mut expected_pos = Vec::with_capacity(patch_host.len());
    let mut expected_hidden = Vec::with_capacity(patch_host.len());
    for (i, patch_word) in patch_host.iter().enumerate() {
        let row = i / HIDDEN as usize;
        let col = i % HIDDEN as usize;
        let mut sum = 0f32;
        for corner in 0..4 {
            let ix = corner * rows as usize + row;
            sum += position_host[indices[ix] as usize * HIDDEN as usize + col].to_f32()
                * coefficients[ix];
        }
        expected_pos.push(sum.to_bits());
        expected_hidden.push(store(load(*patch_word) + load(store(sum))).to_bits());
    }
    let rounded_mismatches = expected_pos
        .iter()
        .filter(|&&word| load(store(f32::from_bits(word))).to_bits() != word)
        .count();
    ensure!(
        rounded_mismatches > 0,
        "rounded-position control did not discriminate"
    );
    for trace in [false, true] {
        let tables = BilinearTables::new(s, &coefficients, patch_host.len(), trace)?;
        assert_eq!(tables.values.is_some(), trace);
        assert_eq!(tables.trace_values().is_ok(), trace);
        for graph in [false, true] {
            let hidden = s.clone_htod(&vec![bf16::NAN; patch_host.len()])?;
            device.finish_upload()?;
            let pos = tables
                .values
                .as_ref()
                .map(|v| dense(v, s, [rows, HIDDEN]).map(TensorMut))
                .transpose()?;
            let inputs = PositionInputs {
                table: dense(&position, s, [2304, HIDDEN])?,
                indices: dense(&index, s, [4, rows])?,
                weights: dense(&tables.coefficients, s, [4, rows])?,
                patches: dense(&patch, s, [rows, HIDDEN])?,
                bias: None,
                trace_patches: false,
            };
            let hidden_view = dense(&hidden, s, [rows, HIDDEN])?;
            let launch = || io.position_add(s, inputs, &mut TensorMut(hidden_view), pos, HIDDEN);
            if graph {
                crate::backend::cuda::moe::testing::capture(s, launch)?.launch()?;
            } else {
                launch()?;
            }
            ensure!(
                s.clone_dtoh(&hidden)?
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(expected_hidden.iter().copied()),
                "position hidden mismatch trace={trace} graph={graph}"
            );
            if let Some(values) = &tables.values {
                ensure!(
                    s.clone_dtoh(values)?
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(expected_pos.iter().copied()),
                    "FP32 position trace mismatch graph={graph}"
                );
            }
            println!(
                "VISION_POSITION_PASS trace={trace} graph={graph} trace_elements={} rounded_control_mismatches={rounded_mismatches}",
                tables.values.as_ref().map_or(0, |v| v.len())
            );
        }
    }

    let mut ids = vec![100, 248053];
    ids.extend([248056; 6]);
    ids.extend([248054, 200]);
    let mut modalities = vec![0; 10];
    modalities[2..8].fill(1);
    for width in [1536, 2048, 2560, OUTPUT] {
        let io = Arc::new(VisionIo::new(&device, width)?);
        let plan = MultimodalInput {
            audio: &[],
            input_ids: &ids,
            modality_ids: &modalities,
            pixel_values: &pixels,
            grids: &image_grids,
        }
        .validate(&model, 32)?;
        let feature_host: Vec<_> = (0..6 * width as usize)
            .map(|i| bf16::from_bits(0x3e00 + ((i * 37) % 509) as u16))
            .collect();
        let mut encoded = EncodedImages::new(plan, s.clone_htod(&feature_host)?, io)?;
        let sentinel = bf16::from_f32(-7.0);
        for first in [0usize, 5, 10] {
            let output = s.clone_htod(&vec![sentinel; 5 * width as usize])?;
            encoded.splice(s, first, &mut TensorMut(dense(&output, s, [5, width])?))?;
            let got = s.clone_dtoh(&output)?;
            for row in 0..5 {
                let absolute = first + row;
                let begin = row * width as usize;
                let expected = if (2..8).contains(&absolute) {
                    &feature_host[(absolute - 2) * width as usize..][..width as usize]
                } else {
                    &vec![sentinel; width as usize]
                };
                ensure!(
                    got[begin..begin + width as usize] == *expected,
                    "splice width={width} corrupted image/text row={absolute}"
                );
            }
        }
        let mut shifted = feature_host.clone();
        shifted.rotate_left(width as usize);
        s.memcpy_htod(&shifted, &mut encoded.features)?;
        let output = s.clone_htod(&vec![sentinel; 10 * width as usize])?;
        encoded.splice(s, 0, &mut TensorMut(dense(&output, s, [10, width])?))?;
        let got = s.clone_dtoh(&output)?;
        let mismatches = got[2 * width as usize..8 * width as usize]
            .iter()
            .zip(&feature_host)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        ensure!(
            mismatches > 0,
            "splice wrong-source-row control width={width} was not detected"
        );
        eprintln!(
            "VISION_SPLICE width={width} chunks=3 bitwise=true wrong_source_row_mismatches={mismatches} PASS"
        );
    }
    eprintln!("VISION_IO cast/bilinear_fp32/cast_before_add/chunk_splice/text_preservation PASS");
    Ok(())
}

struct MergedInput {
    ids: Vec<u32>,
    modalities: Vec<u8>,
    /// Per-image packs `[channels, side, patches*side]`, merged per (c, ky) stripe before use.
    pixel_packs: Vec<(usize, Vec<f32>)>,
    grids: Vec<ImageGrid>,
}

/// Interleaves NaViT packs along the patch axis: for every (channel, ky) row, each pack's columns
/// follow in order, matching the official processor's multi-image layout.
fn merge_pixel_packs(packs: &[(usize, Vec<f32>)], channels: usize, side: usize) -> Vec<f32> {
    let total: usize = packs.iter().map(|(patches, _)| *patches).sum();
    let mut merged = vec![0f32; channels * side * total * side];
    for c in 0..channels {
        for ky in 0..side {
            let row = c * side + ky;
            let mut column = 0usize;
            for (patches, pixels) in packs {
                let source = row * patches * side;
                let span = patches * side;
                merged[row * total * side + column..][..span]
                    .copy_from_slice(&pixels[source..source + span]);
                column += span;
            }
        }
    }
    merged
}

fn tensor_values<T, const N: usize>(
    source: &safetensors::SafeTensors<'_>,
    name: &str,
    dtype: safetensors::Dtype,
    convert: impl Fn([u8; N]) -> T,
) -> Result<Vec<T>> {
    let tensor = source.tensor(name)?;
    ensure!(tensor.dtype() == dtype, "{name} must be {dtype:?}");
    Ok(tensor
        .data()
        .as_chunks::<N>()
        .0
        .iter()
        .map(|v| convert(*v))
        .collect())
}

/// Metrics of one candidate/reference tap: max and mean absolute difference, p99, and cosine.
fn tap_metrics(candidate: &[f32], reference: &[f32]) -> Result<serde_json::Value> {
    let measured = crate::verify::metrics("minicpm.vision.tap", candidate, reference)?;
    let mut diffs: Vec<f64> = candidate
        .iter()
        .zip(reference)
        .map(|(&c, &r)| (f64::from(c) - f64::from(r)).abs())
        .collect();
    diffs.sort_by(f64::total_cmp);
    let p99 = diffs[(diffs.len() - 1) * 99 / 100];
    Ok(serde_json::json!({
        "elements": candidate.len(),
        "max_abs": measured.max_abs,
        "mean_abs": measured.mean_abs,
        "p99_abs": p99,
        "cosine": measured.cosine,
    }))
}

/// Gate of the MiniCPM tower against the T0 fixtures.
#[test]
#[ignore = "requires FF_MINICPM_VISION_WINDOW=granted, FF_MODEL, FF_MINICPM_REFERENCE_DIR, \
                FF_MINICPM_VISION_OUTPUT_DIR, FF_MINICPM_TOLERANCES and FF_MINICPM_VISION_REFERENCE"]
fn minicpm_vision_tower_gpu() -> Result<()> {
    use crate::backend::cuda::closure::Closure;
    use std::{collections::BTreeMap, path::PathBuf, rc::Rc};
    ensure!(
        std::env::var("FF_MINICPM_VISION_WINDOW").as_deref() == Ok("granted"),
        "vision GPU window missing"
    );
    let model_dir = PathBuf::from(std::env::var_os("FF_MODEL").context("model directory missing")?);
    let fixture_reference = PathBuf::from(
        std::env::var_os("FF_MINICPM_REFERENCE_DIR")
            .context("reference fixture directory missing")?,
    );
    let output = PathBuf::from(
        std::env::var_os("FF_MINICPM_VISION_OUTPUT_DIR")
            .context("vision output directory missing")?,
    );
    #[cfg(feature = "cuda")]
    let tolerance_path =
        PathBuf::from(std::env::var_os("FF_MINICPM_TOLERANCES").context("tolerance file missing")?);
    let reference_dir = PathBuf::from(
        std::env::var_os("FF_MINICPM_VISION_REFERENCE").context("reference directory missing")?,
    );
    #[cfg(feature = "cuda")]
    let tolerances: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&tolerance_path)?)?;
    #[cfg(feature = "rocm")]
    let tolerances = serde_json::from_str::<serde_json::Value>(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/minicpm_reference.json"
    )))?["vision_tower"]
        .clone();
    std::fs::create_dir_all(&output)?;
    let model = ModelSpec::read(&model_dir)?;
    ensure!(
        model.architecture == Architecture::MiniCpmV47,
        "MiniCPM model directory required"
    );
    let device = Device::new(0)?;
    let s = &device.stream;
    let common = CommonOpsRef::new(&device.ctx)?;
    let mut blas = test_blas(
        &device,
        &output,
        Rc::new(Closure::new(false, "minicpm vision gate".into())),
    )?;
    let mut catalog = WeightCatalog::load_with_policy(
        &model_dir,
        &model,
        &device,
        crate::checkpoint::LoadPolicy::VisionOnly,
    )?;
    ensure!(
        catalog.bytes == 1_105_972_064,
        "vision-only weight ledger mismatch"
    );
    let runtime = LayerNormTower::from_catalog(&model, &mut catalog, &device, common)?;
    ensure!(
        catalog.tensors.is_empty(),
        "vision binding left unloaded owners"
    );
    let mut standalone: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    let mut verdict: BTreeMap<String, (f64, f64, bool)> = BTreeMap::new();
    let mut merged_input: Option<MergedInput> = None;
    let mut merged_expected: Vec<(&str, usize)> = Vec::new();
    let vision = model
        .vision
        .as_ref()
        .context("vision configuration missing")?;
    for (case, pixels_key, sizes_key, video) in [
        ("image_hockey_16x", "pixel_values", "target_sizes", false),
        ("image_boat_16x", "pixel_values", "target_sizes", false),
        (
            "video_football_16x",
            "pixel_values_videos",
            "target_sizes_videos",
            true,
        ),
        (
            "video_control_same_grid_16x",
            "pixel_values_videos",
            "target_sizes_videos",
            true,
        ),
        (
            "video_control_clip2_16x",
            "pixel_values_videos",
            "target_sizes_videos",
            true,
        ),
    ] {
        let path = fixture_reference.join(format!("{case}.safetensors"));
        let file =
            std::fs::File::open(&path).with_context(|| format!("open {}", path.display()))?;
        let map = unsafe { memmap2::MmapOptions::new().map(&file)? };
        let source = safetensors::SafeTensors::deserialize(&map)?;
        let sizes = tensor_values(
            &source,
            sizes_key,
            safetensors::Dtype::I32,
            i32::from_le_bytes,
        )?;
        ensure!(sizes.len().is_multiple_of(2), "target_sizes extent");
        let grids: Vec<ImageGrid> = sizes
            .chunks(2)
            .map(|pair| -> Result<ImageGrid> {
                Ok(ImageGrid {
                    t: 1,
                    h: u32::try_from(pair[0])?,
                    w: u32::try_from(pair[1])?,
                })
            })
            .collect::<Result<_>>()?;
        let ids: Vec<u32> = tensor_values(
            &source,
            "input_ids",
            safetensors::Dtype::I64,
            i64::from_le_bytes,
        )?
        .into_iter()
        .map(|id| Ok(u32::try_from(id)?))
        .collect::<Result<_>>()?;
        let modalities: Vec<u8> = tensor_values(
            &source,
            "mm_token_type_ids",
            safetensors::Dtype::I64,
            i64::from_le_bytes,
        )?
        .into_iter()
        .map(|m| Ok(u8::try_from(m)?))
        .collect::<Result<_>>()?;
        let pixel_tensor = source.tensor(pixels_key)?;
        ensure!(
            pixel_tensor.dtype() == safetensors::Dtype::F32,
            "fixture pixel dtype"
        );
        let pixels: Vec<f32> = pixel_tensor
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect();
        let input = MultimodalInput {
            audio: &[],
            input_ids: &ids,
            modality_ids: &modalities,
            pixel_values: &pixels,
            grids: &grids,
        };
        let request = runtime.prepare(
            &device,
            &mut blas,
            &input,
            input.validate(&model, ids.len())?,
            device.ctx.mem_get_info()?.1 / 16,
            true,
        )?;
        let feature_rows = request.prefix.positions.feature_rows();
        let mut trace = crate::trace::Trace::default();
        trace.set_device(&device.info.name)?;
        let images = runtime.encode(s, &blas, request, Some(&mut trace))?;
        ensure!(
            images.features.len() == feature_rows * model.vision.as_ref().unwrap().output as usize,
            "merger output extent"
        );
        trace.save(&output.join(format!("{case}-tower.safetensors")))?;
        let ref_path = reference_dir.join(format!("ref-{case}.safetensors"));
        let ref_file = std::fs::File::open(&ref_path)
            .with_context(|| format!("open {}", ref_path.display()))?;
        let ref_map = unsafe { memmap2::MmapOptions::new().map(&ref_file)? };
        let reference = safetensors::SafeTensors::deserialize(&ref_map)?;
        let insert_tap = format!(
            "vision_layer_{:02}_out",
            model
                .vision
                .as_ref()
                .and_then(|v| v.minicpm.as_ref())
                .context("MiniCPM vision configuration missing")?
                .insert_layer
        );
        let mut taps = vec![
            "vision_patch_embeddings",
            insert_tap.as_str(),
            "vit_merger_out",
            "vision_tower_out",
            "merger_out",
        ];
        if video {
            taps.push("vit_merger_in");
        }
        for tap in taps {
            let trace_tap = if tap == "vision_patch_embeddings" {
                "after_pos_add"
            } else if tap == "vit_merger_in" {
                insert_tap.as_str()
            } else {
                tap
            };
            let candidate = trace.values(trace_tap)?;
            let reference_values = tensor_values(&reference, tap, safetensors::Dtype::BF16, |v| {
                bf16::from_bits(u16::from_le_bytes(v)).to_f32()
            })?;
            let metrics = tap_metrics(&candidate, &reference_values)?;
            let k = tolerances[case][tap]["k"]
                .as_f64()
                .with_context(|| format!("missing k {case}/{tap}"))?;
            let rms = tolerances[case][tap]["rms"]
                .as_f64()
                .with_context(|| format!("missing rms {case}/{tap}"))?;
            ensure!(
                k.is_finite() && k >= 0.0 && rms.is_finite() && rms >= 0.0,
                "invalid tolerance {case}/{tap}: k={k} rms={rms}"
            );
            let ratio = crate::verify::half_ulp_ratio(
                &format!("minicpm_vision.{case}.{tap}"),
                &candidate,
                &reference_values,
                rms as f32,
            )?;
            let fixture_values = tensor_values(&source, tap, safetensors::Dtype::BF16, |v| {
                bf16::from_bits(u16::from_le_bytes(v)).to_f32()
            })?;
            let fixture_metrics = tap_metrics(&candidate, &fixture_values)?;
            let pass = ratio <= k;
            eprintln!(
                "{}",
                serde_json::json!({"minicpm_vision_gate": {"case": case, "tap": tap,
                        "max_abs": metrics["max_abs"], "max_ulp_ratio": ratio, "k": k, "rms": rms,
                        "cosine": metrics["cosine"],
                        "max_abs_over_rms": metrics["max_abs"].as_f64().context("max_abs")? / rms,
                        "pass": pass, "fixture_secondary": fixture_metrics}})
            );
            verdict.insert(
                format!("{case}/{tap}"),
                (metrics["max_abs"].as_f64().context("max_abs")?, ratio, pass),
            );
            standalone.insert(format!("{case}/{tap}"), candidate);
        }
        let patches: usize = grids.iter().map(|g| (g.h * g.w) as usize).sum();
        ensure!(
            pixels.len()
                == vision.channels as usize
                    * vision.patch as usize
                    * patches
                    * vision.patch as usize,
            "fixture pixel extent"
        );
        if !video {
            match merged_input.as_mut() {
                Some(merged) => {
                    merged.ids.extend_from_slice(&ids);
                    merged.modalities.extend_from_slice(&modalities);
                    merged.pixel_packs.push((patches, pixels));
                    merged.grids.extend_from_slice(&grids);
                }
                None => {
                    merged_input = Some(MergedInput {
                        ids,
                        modalities,
                        pixel_packs: vec![(patches, pixels)],
                        grids,
                    });
                }
            }
            merged_expected.push((case, feature_rows));
        }
    }
    // Two-image reach control: each packed merger block is scored against its standalone run at
    // `merger_out_packed`; one-row-shifted and swapped-order reads must exceed that bound and the
    // two blocks must not be byte-identical.
    if let Some(merged) = merged_input {
        ensure!(
            merged_expected.len() == 2,
            "two-image reach control needs exactly two image cases, got {}",
            merged_expected.len()
        );
        let vision_config = model
            .vision
            .as_ref()
            .context("vision configuration missing")?;
        let merged_pixels = merge_pixel_packs(
            &merged.pixel_packs,
            vision_config.channels as usize,
            vision_config.patch as usize,
        );
        let input = MultimodalInput {
            audio: &[],
            input_ids: &merged.ids,
            modality_ids: &merged.modalities,
            pixel_values: &merged_pixels,
            grids: &merged.grids,
        };
        let request = runtime.prepare(
            &device,
            &mut blas,
            &input,
            input.validate(&model, merged.ids.len())?,
            device.ctx.mem_get_info()?.1 / 16,
            true,
        )?;
        let mut trace = crate::trace::Trace::default();
        trace.set_device(&device.info.name)?;
        let _images = runtime.encode(s, &blas, request, Some(&mut trace))?;
        trace.save(&output.join("merged-tower.safetensors"))?;
        let merged = trace.values("merger_out")?;
        let output_width = model.vision.as_ref().unwrap().output as usize;
        let first = merged_expected[0].1 * output_width;
        let second = merged_expected[1].1 * output_width;
        ensure!(
            merged.len() == first + second,
            "merged merger output extent"
        );
        let mut packed_bounds = Vec::new();
        for (index, (case, rows)) in merged_expected.iter().enumerate() {
            let start = if index == 0 { 0 } else { first };
            let extent = rows * output_width;
            let block = &merged[start..start + extent];
            let reference = standalone
                .get(&format!("{case}/merger_out"))
                .with_context(|| format!("standalone merger missing for {case}"))?;
            let metrics = tap_metrics(block, reference)?;
            let bound = &tolerances[case]["merger_out_packed"];
            let k = bound["k"]
                .as_f64()
                .with_context(|| format!("missing k {case}/merger_out_packed"))?;
            let rms = bound["rms"]
                .as_f64()
                .with_context(|| format!("missing rms {case}/merger_out_packed"))?;
            ensure!(
                k.is_finite() && k >= 0.0 && rms.is_finite() && rms >= 0.0,
                "invalid tolerance {case}/merger_out_packed: k={k} rms={rms}"
            );
            let ratio = crate::verify::half_ulp_ratio(
                &format!("minicpm_vision.{case}.merger_out_packed"),
                block,
                reference,
                rms as f32,
            )?;
            let shifted = if index == 0 {
                start + output_width
            } else {
                start - output_width
            };
            let shifted_ratio = crate::verify::half_ulp_ratio(
                &format!("minicpm_vision.{case}.merger_out_packed_shifted"),
                &merged[shifted..shifted + extent],
                reference,
                rms as f32,
            )?;
            let pass = ratio <= k;
            eprintln!(
                "{}",
                serde_json::json!({"minicpm_vision_control": {"case": case,
                        "tap": "merger_out_packed", "max_ulp_ratio": ratio, "k": k, "rms": rms,
                        "shifted_ratio": shifted_ratio, "shifted_margin": shifted_ratio / k,
                        "pass": pass, "metrics": metrics}})
            );
            ensure!(
                shifted_ratio > k,
                "{case} one-row-shifted block is within the packed bound: {shifted_ratio} <= {k}"
            );
            verdict.insert(
                format!("{case}/merger_out_packed"),
                (metrics["max_abs"].as_f64().context("max_abs")?, ratio, pass),
            );
            packed_bounds.push((k, rms));
        }
        let (case, rows) = merged_expected[0];
        let extent = rows * output_width;
        ensure!(
            extent <= second,
            "swapped-order control needs the second block to cover the first"
        );
        let (k, rms) = packed_bounds[0];
        let swapped_ratio = crate::verify::half_ulp_ratio(
            &format!("minicpm_vision.{case}.merger_out_packed_swapped"),
            &merged[first..first + extent],
            standalone
                .get(&format!("{case}/merger_out"))
                .with_context(|| format!("standalone merger missing for {case}"))?,
            rms as f32,
        )?;
        eprintln!(
            "{}",
            serde_json::json!({"minicpm_vision_control": {"case": case,
                    "tap": "merger_out_packed_swapped", "swapped_ratio": swapped_ratio, "k": k,
                    "swapped_margin": swapped_ratio / k}})
        );
        ensure!(
            swapped_ratio > k,
            "{case} swapped-order block is within the packed bound: {swapped_ratio} <= {k}"
        );
        ensure!(
            merged[..first] != merged[first..],
            "the two images produced identical merger blocks"
        );
    }
    let tap_reports: Vec<_> = verdict
            .iter()
            .map(|(key, (max_abs, ratio, pass))| {
                serde_json::json!({"tap": key, "max_abs": max_abs, "max_ulp_ratio": ratio, "pass": pass})
            })
            .collect();
    let defects: Vec<&String> = verdict
        .iter()
        .filter(|(_, (_, _, pass))| !pass)
        .map(|(key, _)| key)
        .collect();
    eprintln!(
        "{}",
        serde_json::json!({"minicpm_vision_verdict": {"taps": tap_reports, "defects": defects}})
    );
    ensure!(
        defects.is_empty(),
        "vision gate exceeds the frozen bound at {defects:?}"
    );
    Ok(())
}

#[test]
#[ignore = "requires FF_Q38_VISION_WINDOW=granted, FF_Q38_MODEL, FF_Q38_MERGER_INPUT_DIR and FF_Q38_VISION_OUTPUT_DIR"]
fn vision_merger_stages_gpu() -> Result<()> {
    use crate::backend::cuda::closure::Closure;
    use std::{path::PathBuf, rc::Rc};
    ensure!(
        std::env::var("FF_Q38_VISION_WINDOW").as_deref() == Ok("granted"),
        "vision GPU window missing"
    );
    let path = |name| -> Result<PathBuf> {
        Ok(PathBuf::from(
            std::env::var_os(name).with_context(|| format!("{name} is required"))?,
        ))
    };
    let model_dir = path("FF_Q38_MODEL")?;
    let input_dir = path("FF_Q38_MERGER_INPUT_DIR")?;
    let output = path("FF_Q38_VISION_OUTPUT_DIR")?;
    std::fs::create_dir_all(&output)?;
    let model = ModelSpec::read(&model_dir)?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let common = CommonOpsRef::new(&device.ctx)?;
    let mut blas = test_blas(
        &device,
        &output,
        Rc::new(Closure::new(false, "merger stages".into())),
    )?;
    let mut catalog = WeightCatalog::load_with_policy(
        &model_dir,
        &model,
        &device,
        crate::checkpoint::LoadPolicy::VisionOnly,
    )?;
    let geometry = VisionGeometry::from_model(&model)?;
    let vision = model
        .vision
        .as_ref()
        .context("vision configuration missing")?;
    let weights = VisionWeights::take(&mut catalog, geometry, vision, model.architecture)?;
    let m = &weights.merger;
    for case in ["img-report", "img-nonsquare", "img-marker", "img-tiny"] {
        let source =
            crate::trace::Trace::read(&input_dir.join(format!("{case}-tower.safetensors")))?;
        let host: Vec<_> = source
            .values("block26_out")?
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let rows = u32::try_from(host.len() / HIDDEN as usize)?;
        let tokens = rows / 4;
        let x = s.clone_htod(&host)?;
        let out = s.alloc_zeros::<bf16>((tokens * OUTPUT) as usize)?;
        let spec = VisionSpec::q38();
        let req = VisionMergerOps::workspace(&spec, rows)?;
        let scratch = s.alloc_zeros::<u8>(req.bytes as usize)?;
        let plan = VisionMergerOps::prepare(
            &spec,
            VisionMergerBindings {
                x: dense(&x, s, [rows, HIDDEN])?,
                norm_w: dense(&m.norm.weight, s, [HIDDEN])?,
                norm_b: dense(&m.norm.bias, s, [HIDDEN])?,
                fc1_w: dense(&m.fc1.weight, s, m.fc1.shape)?,
                fc1_b: dense(&m.fc1.bias, s, [4608])?,
                fc2_w: dense(&m.fc2.weight, s, m.fc2.shape)?,
                fc2_b: dense(&m.fc2.bias, s, [OUTPUT])?,
                out: TensorMut(dense(&out, s, [tokens, OUTPUT])?),
            },
            common.clone(),
            &mut blas,
        )?;
        let (ptr, _hold) = scratch.device_ptr(s);
        VisionMergerOps::run(
            &plan,
            s,
            &blas,
            Scratch {
                ptr,
                bytes: req.bytes,
            },
        )?;
        let actual = s.clone_dtoh(&out)?;
        let expected = source.values("merger_out")?;
        ensure!(
            actual.len() == expected.len()
                && actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_f32().to_bits() == b.to_bits()),
            "isolated merger differs from tower: {case}"
        );
        let raw = s.clone_dtoh(&scratch)?;
        // The merger workspace contains two equally sized row buffers.
        let bytes = host.len() * size_of::<bf16>();
        ensure!(raw.len() == 2 * bytes, "merger workspace layout changed");
        let decode = |data: &[u8]| -> Vec<bf16> {
            data.as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16::from_bits(u16::from_le_bytes(*b)))
                .collect()
        };
        let ln = decode(&raw[..bytes]);
        let gelu = decode(&raw[bytes..]);
        // GELU overwrites fc1 in place; the replayed fc1 must equal the production scratch bits.
        let ln_device = s.clone_htod(&ln)?;
        let fc1_device = s.alloc_zeros::<bf16>(host.len())?;
        m.fc1.run(
            s,
            &blas,
            dense(&ln_device, s, [tokens, 4608])?,
            &mut TensorMut(dense(&fc1_device, s, [tokens, 4608])?),
        )?;
        let fc1 = s.clone_dtoh(&fc1_device)?;
        let activation = dense(&fc1_device, s, [tokens, 1, 4608])?;
        common
            .gate
            .gelu(s, activation, &mut TensorMut(activation), GeluMode::Exact)?;
        ensure!(
            s.clone_dtoh(&fc1_device)?
                .iter()
                .zip(&gelu)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "fc1 replay differs from production GELU: {case}"
        );
        let mut trace = crate::trace::Trace::default();
        trace.set_device(&device.info.name)?;
        for (name, width, values) in [
            ("merger_input", HIDDEN, host),
            ("merger_ln", HIDDEN, ln),
            ("merger_fc1", 4608, fc1),
            ("merger_gelu", 4608, gelu),
            ("merger_out", OUTPUT, actual),
        ] {
            trace.add(
                name.into(),
                vec![values.len() / width as usize, width as usize],
                values.into_iter().map(bf16::to_f32).collect(),
            )?;
        }
        trace.save(&output.join(format!("{case}-merger.safetensors")))?;
    }
    Ok(())
}

fn patch_position_bits(
    device: &Device,
    blas: &mut Blas,
    patch: &BiasedWeight,
    host: &[bf16],
    expected_patch: &[bf16],
    cell: (u32, bool, bool),
) -> Result<usize> {
    let (rows, bilinear, zero_position) = cell;
    let s = &device.stream;
    let width = patch.shape[0];
    let table_rows = if bilinear { 2304 } else { 4900 };
    let position_host: Vec<_> = (0..table_rows * width)
        .map(|i| {
            if zero_position {
                bf16::ZERO
            } else {
                bf16::from_f32((i % 17) as f32 / 32.0 - 0.25)
            }
        })
        .collect();
    let position = s.clone_htod(&position_host)?;
    let (indices, coefficients) = if bilinear {
        let (h, w) = match rows {
            1 => (2, 2),
            37 => (2, 20),
            1120 => (28, 40),
            7104 => (96, 74),
            _ => bail!("patch position fixture row extent unsupported"),
        };
        let model = ModelSpec::qwen(
            &serde_json::from_str(include_str!("../../../tests/data/q38-config.json"))?,
            &serde_json::Value::Null,
        )?;
        let tables = VisionPositions::new(
            model.vision.as_ref().context("vision fixture missing")?,
            model.architecture,
            &[ImageGrid { t: 1, h, w }],
            (h * w) as usize,
        )?;
        let indices = tables
            .bilinear_indices
            .iter()
            .flat_map(|corner| corner[..rows as usize].iter().copied())
            .collect::<Vec<_>>();
        let coefficients = tables
            .bilinear_weights
            .iter()
            .flat_map(|corner| corner[..rows as usize].iter().copied())
            .collect::<Vec<_>>();
        (indices, coefficients)
    } else {
        (
            (0..rows)
                .map(|row| ((row * 13) % table_rows) as i32)
                .collect(),
            Vec::new(),
        )
    };
    let expected: Vec<_> = expected_patch
        .iter()
        .enumerate()
        .map(|(i, patch)| {
            let (row, column) = (i / width as usize, i % width as usize);
            let pos = if bilinear {
                let mut sum = 0.0f32;
                for corner in 0..4 {
                    let offset = corner * rows as usize + row;
                    sum += position_host[indices[offset] as usize * width as usize + column]
                        .to_f32()
                        * coefficients[offset];
                }
                bf16::from_f32(sum)
            } else {
                position_host[indices[row] as usize * width as usize + column]
            };
            bf16::from_f32(patch.to_f32() + pos.to_f32())
        })
        .collect();
    let x = s.clone_htod(host)?;
    let y = s.alloc_zeros::<bf16>((rows * width) as usize)?;
    let hidden = s.alloc_zeros::<bf16>((rows * width) as usize)?;
    let indices = s.clone_htod(&indices)?;
    let tables = if bilinear {
        #[cfg(feature = "cuda")]
        blas.prepare_fixed(rows, width, patch.shape[1])?;
        #[cfg(feature = "rocm")]
        patch.prepare(s, blas, rows)?;
        Some(BilinearTables {
            coefficients: s.clone_htod(&coefficients)?,
            values: Some(s.alloc_zeros((rows * width) as usize)?),
        })
    } else {
        patch.prepare(s, blas, rows)?;
        None
    };
    let io = VisionIo::new(device, OUTPUT)?;
    device.finish_upload()?;
    let execute = |trace_patches| {
        io.project_position(
            s,
            blas,
            PatchPositionBindings {
                patch,
                position: &position,
                indices: &indices,
                bilinear: tables.as_ref(),
                packed: &x,
                patch_output: &y,
                hidden: &hidden,
                trace_patches,
            },
        )
    };
    let mut defects = 0;
    for graph in [false, true] {
        for trace in [false, true] {
            let captured = if graph {
                Some(crate::backend::cuda::moe::testing::capture(s, || {
                    execute(trace)
                })?)
            } else {
                None
            };
            for _ in 0..2 {
                if let Some(graph) = &captured {
                    graph.launch()?;
                } else {
                    execute(trace)?;
                }
                let actual = s.clone_dtoh(&hidden)?;
                ensure!(
                    actual.iter().all(|v| v.is_finite()),
                    "nonfinite positioned patch"
                );
                let wrong = actual
                    .iter()
                    .zip(&expected)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let pre_position = if trace || !bilinear {
                    s.clone_dtoh(&y)?
                        .iter()
                        .zip(expected_patch)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count()
                } else {
                    0
                };
                defects += wrong + pre_position;
                println!(
                    "{} VISION_PATCH_POSITION rows={rows} bilinear={bilinear} zero_position={zero_position} graph={graph} trace={trace} bit_mismatches={wrong} pre_position_mismatches={pre_position}",
                    if wrong + pre_position == 0 {
                        "PASS"
                    } else {
                        "DEFECT"
                    }
                );
            }
        }
    }
    Ok(defects)
}

#[test]
#[ignore = "requires FF_Q38_VISION_WINDOW=granted and FF_Q38_VISION_OUTPUT_DIR"]
fn vision_merger_bias_rounding_gpu() -> Result<()> {
    use crate::backend::cuda::closure::Closure;
    use crate::backend::gpu::DevicePtr;
    use std::{path::PathBuf, rc::Rc, time::Instant};
    ensure!(
        std::env::var("FF_Q38_VISION_WINDOW").as_deref() == Ok("granted"),
        "vision GPU window missing"
    );
    let output = PathBuf::from(
        std::env::var_os("FF_Q38_VISION_OUTPUT_DIR").context("vision output directory missing")?,
    );
    std::fs::create_dir_all(&output)?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let closure = Rc::new(Closure::new(false, "merger bias rounding".into()));
    let mut blas = test_blas(&device, &output, closure.clone())?;
    for rows in [1u32, 37, 1120, 7104] {
        blas.prepare_fixed(rows, HIDDEN, PATCH)?;
    }
    closure.freeze_fixed()?;
    closure.ready(Instant::now())?;
    let mut patch_defects = 0;
    let mut position_defects = 0;
    {
        use crate::checkpoint::{TensorEntry, TensorManifest, TensorScope};
        use std::collections::BTreeMap;

        for (prefix, stored_shape) in [
            (
                "model.vision_tower.embeddings.patch_embedding",
                vec![1152usize, 3, 14, 14],
            ),
            (
                "model.visual.patch_embed.proj",
                vec![1152usize, 3, 2, 16, 16],
            ),
        ] {
            let width = stored_shape[0] as u32;
            let input = stored_shape[1..].iter().product::<usize>() as u32;
            let half_ulp = bf16::from_f32(bf16::EPSILON.to_f32() / 2.0);
            let mut weight = vec![bf16::ZERO; (width * input) as usize];
            let mut bias = Vec::with_capacity(width as usize);
            for (column, values) in weight.chunks_exact_mut(input as usize).enumerate() {
                let sign = if column < width as usize / 2 {
                    1.0
                } else {
                    -1.0
                };
                values[0] = bf16::from_f32(sign);
                values[1] = bf16::from_f32(sign * half_ulp.to_f32());
                bias.push(values[1]);
            }
            let mut tensors = BTreeMap::new();
            let mut entries = BTreeMap::new();
            let mut bytes = 0;
            for (suffix, shape, values) in [
                ("weight", stored_shape.to_vec(), weight),
                ("bias", vec![width as usize], bias),
            ] {
                let name = format!("{prefix}.{suffix}");
                let size = values.len() * size_of::<bf16>();
                tensors.insert(name.clone(), StoredTensor::Bf16(s.clone_htod(&values)?));
                entries.insert(
                    name,
                    TensorEntry {
                        dtype: safetensors::Dtype::BF16,
                        shape,
                        shard: "patch-fixture.safetensors".into(),
                        bytes: size,
                        load: true,
                        data_start: 0,
                        data_offsets: [0, size as u64],
                        scope: TensorScope::Vision,
                        layer: None,
                        role: suffix.into(),
                        scale_name: None,
                        quant: None,
                        swap_halves: false,
                    },
                );
                bytes += size;
            }
            let mut catalog = WeightCatalog {
                #[cfg(feature = "cuda")]
                dense: None,
                linear_format: crate::model_spec::LinearFormat::Bf16,
                tensors,
                manifest: TensorManifest {
                    entries,
                    resident_bytes: bytes,
                },
                bytes,
                #[cfg(feature = "cuda")]
                upload_content_sha256: None,
                upload_hashed_bytes: None,
                load_wall_ms: 0.0,
                classic: None,
            };
            let patch = BiasedWeight::patch(&mut catalog, prefix, [width, input], &stored_shape)?;
            let bias_pointer = patch.bias.device_ptr(s).0;
            for rows in [1u32, 37, 1120, 7104] {
                let mut host = vec![bf16::ZERO; (rows * input) as usize];
                for row in host.chunks_exact_mut(input as usize) {
                    row[..2].fill(bf16::ONE);
                }
                let x = s.clone_htod(&host)?;
                let y = s.alloc_zeros::<bf16>((rows * width) as usize)?;
                if rows == 1 {
                    let zero = s.alloc_zeros::<bf16>(width as usize)?;
                    blas.prepare_biased(
                        rows,
                        width,
                        input,
                        dense(&zero, s, [width])?,
                        LinearBiasMode::AfterOutputRound,
                    )?;
                    blas.linear_biased(
                        dense(&patch.weight, s, [width, input])?,
                        dense(&zero, s, [width])?,
                        dense(&x, s, [rows, input])?,
                        &mut TensorMut(dense(&y, s, [rows, width])?),
                        LinearBiasMode::AfterOutputRound,
                    )?;
                    let actual = s.clone_dtoh(&y)?;
                    let wrong = actual
                        .iter()
                        .enumerate()
                        .filter(|(i, value)| {
                            value.to_bits()
                                != bf16::from_f32(if *i < width as usize / 2 { 1.0 } else { -1.0 })
                                    .to_bits()
                        })
                        .count();
                    patch_defects += usize::from(wrong != 0);
                    println!(
                        "{} VISION_PATCH_ZERO_BIAS input={input} bit_mismatches={wrong} positive_bits={} negative_bits={}",
                        if wrong == 0 { "PASS" } else { "DEFECT" },
                        actual[0].to_bits(),
                        actual[width as usize / 2].to_bits()
                    );
                }
                if rows == 1 {
                    ensure!(
                        patch
                            .run(
                                s,
                                &blas,
                                dense(&x, s, [rows, input])?,
                                &mut TensorMut(dense(&y, s, [rows, width])?),
                            )
                            .is_err(),
                        "unprepared patch projection executed after Ready"
                    );
                }
                for mode in [
                    LinearBiasMode::AfterOutputRound,
                    LinearBiasMode::BeforeOutputRound,
                    LinearBiasMode::AfterOutputRound,
                ] {
                    match mode {
                        LinearBiasMode::AfterOutputRound => patch.prepare(s, &mut blas, rows)?,
                        LinearBiasMode::BeforeOutputRound => blas.prepare_biased(
                            rows,
                            width,
                            input,
                            dense(&patch.bias, s, [width])?,
                            mode,
                        )?,
                    }
                    match mode {
                        LinearBiasMode::AfterOutputRound => patch.run(
                            s,
                            &blas,
                            dense(&x, s, [rows, input])?,
                            &mut TensorMut(dense(&y, s, [rows, width])?),
                        )?,
                        LinearBiasMode::BeforeOutputRound => blas.linear_biased(
                            dense(&patch.weight, s, [width, input])?,
                            dense(&patch.bias, s, [width])?,
                            dense(&x, s, [rows, input])?,
                            &mut TensorMut(dense(&y, s, [rows, width])?),
                            mode,
                        )?,
                    }
                    let magnitude = match mode {
                        LinearBiasMode::AfterOutputRound => 1.0,
                        LinearBiasMode::BeforeOutputRound => 1.0 + 2.0 * half_ulp.to_f32(),
                    };
                    let actual = s.clone_dtoh(&y)?;
                    let wrong = actual
                        .iter()
                        .enumerate()
                        .filter(|(index, value)| {
                            let sign = if index % (width as usize) < width as usize / 2 {
                                1.0
                            } else {
                                -1.0
                            };
                            value.to_bits() != bf16::from_f32(sign * magnitude).to_bits()
                        })
                        .count();
                    ensure!(
                        patch.bias.device_ptr(s).0 == bias_pointer,
                        "patch preparation moved the bias pointer"
                    );
                    patch_defects += usize::from(wrong != 0);
                    println!(
                        "{} vision_patch_bias_rounding projection={prefix} stored_shape={stored_shape:?} rows={rows} width={width} input={input} mode={mode:?} bit_mismatches={wrong} positive_bits={} negative_bits={}",
                        if wrong == 0 { "PASS" } else { "DEFECT" },
                        actual[0].to_bits(),
                        actual[width as usize / 2].to_bits()
                    );
                }
                let expected: Vec<_> = (0..rows as usize * width as usize)
                    .map(|i| {
                        bf16::from_f32(if i % (width as usize) < width as usize / 2 {
                            1.0
                        } else {
                            -1.0
                        })
                    })
                    .collect();
                position_defects += patch_position_bits(
                    &device,
                    &mut blas,
                    &patch,
                    &host,
                    &expected,
                    (rows, input == PATCH, true),
                )?;
            }
        }
    }
    println!(
        "VISION_PATCH_BIAS_SUMMARY layouts=2 row_shapes=4 request_modes=3 defects={patch_defects}"
    );
    {
        let (input, width) = (1536u32, 1152u32);
        let activation = |phase: usize, k: usize| ((k * 5 + phase * 7) % 23) as i32 - 11;
        let coefficient = |phase: usize, k: usize| ((k * 11 + phase * 3) % 31) as i32 - 15;
        ensure!(
            input * 11 * 15 < 1 << 24,
            "full-K dot exceeds FP32 exact integers"
        );
        let mut expected = vec![0u16; 23 * 31];
        let mut truncated_differences = 0;
        for rp in 0..23 {
            for cp in 0..31 {
                let dot: i32 = (0..input as usize)
                    .map(|k| activation(rp, k) * coefficient(cp, k))
                    .sum();
                let short: i32 = (0..2).map(|k| activation(rp, k) * coefficient(cp, k)).sum();
                let bias = (cp as f32 - 15.0) / 8.0;
                let rounded =
                    |value| bf16::from_f32(bf16::from_f32(value as f32).to_f32() + bias).to_bits();
                expected[rp * 31 + cp] = rounded(dot);
                truncated_differences += usize::from(rounded(dot) != rounded(short));
            }
        }
        ensure!(
            truncated_differences > 0,
            "truncated-K patch control escaped"
        );
        println!(
            "PASS VISION_PATCH_FULL_K_CONTROL truncated_k=2 differing_phases={truncated_differences}"
        );
        let weights: Vec<_> = (0..width as usize * input as usize)
            .map(|i| {
                bf16::from_f32(coefficient((i / input as usize) % 31, i % input as usize) as f32)
            })
            .collect();
        let weight = s.clone_htod(&weights)?;
        let bias = s.clone_htod(
            &(0..width as usize)
                .map(|c| bf16::from_f32(((c % 31) as f32 - 15.0) / 8.0))
                .collect::<Vec<_>>(),
        )?;
        let patch = BiasedWeight {
            f32_bias: None,
            weight,
            bias,
            shape: [width, input],
            bias_mode: LinearBiasMode::AfterOutputRound,
        };
        for rows in [1u32, 37, 1120, 7104] {
            let host: Vec<_> = (0..rows as usize * input as usize)
                .map(|i| {
                    bf16::from_f32(activation((i / input as usize) % 23, i % input as usize) as f32)
                })
                .collect();
            let expected: Vec<_> = (0..rows as usize * width as usize)
                .map(|i| {
                    bf16::from_bits(
                        expected[(i / width as usize % 23) * 31 + i % width as usize % 31],
                    )
                })
                .collect();
            let wrong = patch_position_bits(
                &device,
                &mut blas,
                &patch,
                &host,
                &expected,
                (rows, true, false),
            )?;
            println!(
                "{} VISION_PATCH_FULL_K rows={rows} input={input} width={width} periods=23,31 bit_mismatches={wrong}",
                if wrong == 0 { "PASS" } else { "DEFECT" }
            );
            patch_defects += usize::from(wrong != 0);
        }
    }
    let input = 4608u32;
    let half_ulp = bf16::from_f32(1.0 / 256.0);
    // The dot product is a BF16 midpoint. Adding bias before conversion
    // gives 1 + 1/128; rounding the dot product first instead gives 1.
    let expected = bf16::from_bits(0x3f81);
    for width in [4608u32, 5120] {
        let mut weight = vec![bf16::ZERO; (width * input) as usize];
        for row in weight.chunks_exact_mut(input as usize) {
            row[0] = bf16::ONE;
            row[input as usize / 2] = half_ulp;
        }
        let weight = s.clone_htod(&weight)?;
        let bias = s.clone_htod(&vec![half_ulp; width as usize])?;
        for rows in [64u32, 1024] {
            let x = s.clone_htod(&vec![bf16::ONE; (rows * input) as usize])?;
            let y = s.clone_htod(&vec![bf16::NAN; (rows * width) as usize])?;
            let bias = dense(&bias, s, [width])?;
            blas.prepare_biased(rows, width, input, bias, LinearBiasMode::BeforeOutputRound)?;
            blas.linear_biased(
                dense(&weight, s, [width, input])?,
                bias,
                dense(&x, s, [rows, input])?,
                &mut TensorMut(dense(&y, s, [rows, width])?),
                LinearBiasMode::BeforeOutputRound,
            )?;
            let got = s.clone_dtoh(&y)?;
            let wrong = got
                .iter()
                .filter(|v| v.to_bits() != expected.to_bits())
                .count();
            ensure!(
                wrong == 0,
                "bias rounded after GEMM: M={rows} N={width}, {wrong} wrong elements"
            );
        }
    }
    closure.assert_ready()?;
    println!("VISION_PATCH_POSITION_SUMMARY bit_mismatches={position_defects}");
    ensure!(
        patch_defects == 0 && position_defects == 0,
        "VISION_PATCH_BIAS DEFECT cases={patch_defects} positioned={position_defects}"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires exclusive sm89 vision window and the native Qwen checkpoint"]
fn vision_patch_operation_timing_gpu() -> Result<()> {
    use crate::backend::cuda::closure::Closure;
    use std::{path::PathBuf, rc::Rc, time::Instant};
    ensure!(
        std::env::var("FF_Q38_VISION_WINDOW").as_deref() == Ok("granted"),
        "vision GPU window missing"
    );
    let directory =
        PathBuf::from(std::env::var_os("FF_Q38_MODEL").context("model directory missing")?);
    let output = PathBuf::from(
        std::env::var_os("FF_Q38_VISION_OUTPUT_DIR").context("vision output directory missing")?,
    );
    std::fs::create_dir_all(&output)?;
    let model = ModelSpec::read(&directory)?;
    ensure!(
        model.architecture == Architecture::Qwen35Text,
        "patch timing requires the Qwen checkpoint"
    );
    let geometry = VisionGeometry::from_model(&model)?;
    let vision = model
        .vision
        .as_ref()
        .context("vision configuration missing")?;
    let stored_shape = [
        vision.hidden as usize,
        vision.channels as usize,
        vision.temporal_patch as usize,
        vision.patch as usize,
        vision.patch as usize,
    ];
    ensure!(
        stored_shape == [1152, 3, 2, 16, 16] && geometry.patch == 1536,
        "patch timing checkpoint geometry mismatch"
    );
    let device = Device::new(0)?;
    ensure!(
        device.info.arch == crate::backend::setup::DeviceArchitecture::Cuda(89),
        "operator timing requires sm89"
    );
    let stream = &device.stream;
    let closure = Rc::new(Closure::new(false, "patch operation timing".into()));
    let blas = test_blas(&device, &output, closure.clone())?;
    let mut catalog = WeightCatalog::load_with_policy(
        &directory,
        &model,
        &device,
        crate::checkpoint::LoadPolicy::VisionOnly,
    )?;
    let patch = BiasedWeight::patch(
        &mut catalog,
        "model.visual.patch_embed.proj",
        [vision.hidden, geometry.patch],
        &stored_shape,
    )?;
    let position = catalog.take_bf16(
        "model.visual.pos_embed.weight",
        &[2304, vision.hidden as usize],
    )?;
    let io = VisionIo::new(&device, geometry.output())?;
    drop(catalog);
    for rows in [1u32, 37, 1120, 7104] {
        blas.prepare_fixed(rows, vision.hidden, geometry.patch)?;
    }
    closure.freeze_fixed()?;
    closure.ready(Instant::now())?;
    device.finish_upload()?;
    for (rows, h, w) in [(1u32, 2, 2), (37, 2, 20), (1120, 28, 40), (7104, 96, 74)] {
        let input: Vec<_> = (0..rows as usize * geometry.patch as usize)
            .map(|index| bf16::from_f32(((index * 17 % 251) as f32 - 125.0) / 128.0))
            .collect();
        let input = stream.clone_htod(&input)?;
        let output = stream.alloc_zeros::<bf16>(rows as usize * vision.hidden as usize)?;
        let tables = VisionPositions::new(
            vision,
            model.architecture,
            &[ImageGrid { t: 1, h, w }],
            (h * w) as usize,
        )?;
        let indices: Vec<_> = tables
            .bilinear_indices
            .iter()
            .flat_map(|corner| corner[..rows as usize].iter().copied())
            .collect();
        let coefficients: Vec<_> = tables
            .bilinear_weights
            .iter()
            .flat_map(|corner| corner[..rows as usize].iter().copied())
            .collect();
        let indices = stream.clone_htod(&indices)?;
        let bilinear = BilinearTables {
            coefficients: stream.clone_htod(&coefficients)?,
            values: None,
        };
        let hidden = stream.alloc_zeros::<bf16>(rows as usize * vision.hidden as usize)?;
        let execute = || {
            io.project_position(
                stream,
                &blas,
                PatchPositionBindings {
                    patch: &patch,
                    position: &position,
                    indices: &indices,
                    bilinear: Some(&bilinear),
                    packed: &input,
                    patch_output: &output,
                    hidden: &hidden,
                    trace_patches: false,
                },
            )
        };
        execute()?;
        let reference = stream.clone_dtoh(&hidden)?;
        ensure!(
            reference.iter().all(|value| value.is_finite()),
            "nonfinite native patch output"
        );
        for graph in [false, true] {
            let captured = if graph {
                stream.begin_capture(
                    cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )?;
                let result = execute();
                let captured = stream.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0));
                result?;
                Some(captured?.context("empty patch operation graph")?)
            } else {
                None
            };
            let mean_ms = crate::backend::cuda::time_prepared_operation(
                stream,
                || Ok(()),
                || {
                    if let Some(graph) = &captured {
                        graph.launch()?;
                        Ok(())
                    } else {
                        execute()
                    }
                },
            )?;
            ensure!(
                stream
                    .clone_dtoh(&hidden)?
                    .iter()
                    .zip(&reference)
                    .all(|(actual, expected)| actual.to_bits() == expected.to_bits()),
                "patch operation replay changed rows={rows} graph={graph}"
            );
            println!(
                "T20_OP_SAMPLE {}",
                serde_json::json!({"operation":"patch","mode":"projection_bias_position",
                        "rows":rows,"valid":rows,"graph":graph,"warm":16,"calls":32,
                        "mean_ms":mean_ms,"native_weights":true,"bias_mode":format!("{:?}",patch.bias_mode)})
            );
        }
    }
    closure.assert_ready()?;
    Ok(())
}

#[test]
#[ignore = "requires local vision GPU window and model/fixture/output paths; full tower diagnostics"]
fn vision_tower_gpu() -> Result<()> {
    use crate::backend::cuda::closure::Closure;
    use safetensors::{Dtype, SafeTensors};
    use std::{path::PathBuf, rc::Rc, time::Instant};
    ensure!(
        std::env::var("FF_Q38_VISION_WINDOW").as_deref() == Ok("granted"),
        "vision GPU window missing"
    );
    let model_dir =
        PathBuf::from(std::env::var_os("FF_Q38_MODEL").context("model directory missing")?);
    let fixtures =
        PathBuf::from(std::env::var_os("FF_Q38_FIXTURE_DIR").context("fixture directory missing")?);
    let output = PathBuf::from(
        std::env::var_os("FF_Q38_VISION_OUTPUT_DIR").context("vision output directory missing")?,
    );
    std::fs::create_dir_all(&output)?;
    let model = ModelSpec::read(&model_dir)?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let common = CommonOpsRef::new(&device.ctx)?;
    let closure = Rc::new(Closure::new(false, "vision prefix diagnostic".into()));
    let mut blas = test_blas(&device, &output, closure.clone())?;
    let mut catalog = WeightCatalog::load_with_policy(
        &model_dir,
        &model,
        &device,
        crate::checkpoint::LoadPolicy::VisionOnly,
    )?;
    ensure!(
        catalog.bytes == 921_460_192,
        "vision-only weight ledger mismatch"
    );
    let runtime = LayerNormTower::from_catalog(&model, &mut catalog, &device, common)?;
    ensure!(
        catalog.tensors.is_empty(),
        "vision binding left unloaded owners"
    );
    closure.freeze_fixed()?;
    closure.ready(Instant::now())?;
    for case in ["img-report", "img-nonsquare", "img-marker", "img-tiny"] {
        let file = std::fs::File::open(fixtures.join(format!("{case}.safetensors")))?;
        let map = unsafe { memmap2::MmapOptions::new().map(&file)? };
        let source = SafeTensors::deserialize(&map)?;
        let integers = |key: &str| -> Result<Vec<i64>> {
            let t = source.tensor(key)?;
            ensure!(t.dtype() == Dtype::I64, "fixture integer dtype mismatch");
            Ok(t.data()
                .as_chunks::<8>()
                .0
                .iter()
                .map(|v| i64::from_le_bytes(*v))
                .collect())
        };
        let ids = integers("input_ids")?
            .into_iter()
            .map(u32::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let modalities = integers("mm_token_type_ids")?
            .into_iter()
            .map(u8::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        let grid = integers("image_grid_thw")?;
        ensure!(grid.len() == 3, "single image fixture expected");
        let grids = [crate::vision_input::ImageGrid {
            t: grid[0].try_into()?,
            h: grid[1].try_into()?,
            w: grid[2].try_into()?,
        }];
        let pixels = source.tensor("pixel_values_fp32")?;
        ensure!(pixels.dtype() == Dtype::F32, "fixture pixel dtype mismatch");
        let pixels: Vec<_> = pixels
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect();
        let input = MultimodalInput {
            audio: &[],
            input_ids: &ids,
            modality_ids: &modalities,
            pixel_values: &pixels,
            grids: &grids,
        };
        let request = runtime.prepare(
            &device,
            &mut blas,
            &input,
            input.validate(&model, ids.len())?,
            device.ctx.mem_get_info()?.1 / 16,
            true,
        )?;
        let rows = request.prefix.positions.patch_rows();
        let mut trace = crate::trace::Trace::default();
        trace.set_device(&device.info.name)?;
        let images = runtime.encode(s, &blas, request, Some(&mut trace))?;
        ensure!(
            images.features.len() == rows / 4 * OUTPUT as usize,
            "merger output missing"
        );
        trace.save(&output.join(format!("{case}-tower.safetensors")))?;
        eprintln!(
            "VISION_TOWER_DIAGNOSTIC {case} rows={rows} written; numerical verdict requires per-stage reference checks"
        );
    }
    closure.assert_ready()?;
    eprintln!("VISION_REQUEST_BINDINGS PASS cases=4 after_ready=true");
    Ok(())
}

#[cfg(feature = "cuda")]
fn decode_rgb_png_chw_f32(path: &std::path::Path, side: usize) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    let decoded = crate::serve::image::decode_image(&bytes, None)?;
    ensure!(
        decoded.width as usize == side
            && decoded.height as usize == side
            && decoded.pixels.len() == 3 * side * side,
        "unexpected PNG dimensions {}x{}",
        decoded.width,
        decoded.height
    );
    let hw = side * side;
    let mut chw = vec![0.0f32; 3 * hw];
    for idx in 0..hw {
        for c in 0..3 {
            chw[c * hw + idx] = f32::from(decoded.pixels[idx * 3 + c]) / 255.0f32;
        }
    }
    Ok(chw)
}

#[cfg(feature = "cuda")]
fn max_abs_and_rmse(actual: &[f32], expected: &[f32]) -> Result<(f64, f64)> {
    crate::verify::max_abs_rmse("vision.metric", actual, expected)
}

#[cfg(feature = "cuda")]
fn read_f32_tensor(st: &safetensors::SafeTensors<'_>, key: &str) -> Result<Vec<f32>> {
    let v = st.tensor(key)?;
    ensure!(
        v.dtype() == safetensors::Dtype::F32,
        "expected F32 for {key}, got {:?}",
        v.dtype()
    );
    Ok(v.data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

#[cfg(feature = "cuda")]
fn read_bf16_tensor(st: &safetensors::SafeTensors<'_>, key: &str) -> Result<Vec<bf16>> {
    let v = st.tensor(key)?;
    ensure!(
        v.dtype() == safetensors::Dtype::BF16,
        "expected BF16 for {key}, got {:?}",
        v.dtype()
    );
    Ok(v.data()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16::from_le_bytes(*b))
        .collect())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires local GPU window and FF_DINOV3_MODEL, FF_FLUX2_VAE_MODEL, FF_IDOL_FIXTURE_DIR, FF_IDOL_THRESHOLDS"]
fn dinov3_and_flux2_vae_match_definition_gpu() -> Result<()> {
    use crate::backend::cuda::closure::Closure;
    use std::{path::PathBuf, rc::Rc, time::Instant};

    let dinov3_dir =
        PathBuf::from(std::env::var_os("FF_DINOV3_MODEL").context("FF_DINOV3_MODEL missing")?);
    let vae_dir = PathBuf::from(
        std::env::var_os("FF_FLUX2_VAE_MODEL").context("FF_FLUX2_VAE_MODEL missing")?,
    );
    let fixture_dir = PathBuf::from(
        std::env::var_os("FF_IDOL_FIXTURE_DIR").context("FF_IDOL_FIXTURE_DIR missing")?,
    );
    let thresholds_path = PathBuf::from(
        std::env::var_os("FF_IDOL_THRESHOLDS").context("FF_IDOL_THRESHOLDS missing")?,
    );
    let ref_png_f32_path = PathBuf::from(
        std::env::var_os("FF_IDOL_REF_PNG_F32").context("FF_IDOL_REF_PNG_F32 missing")?,
    );
    let runtime_dir = std::env::temp_dir().join(format!("ff-idol-m2-{}", std::process::id()));
    std::fs::create_dir_all(&runtime_dir)?;

    let thresholds: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&thresholds_path)?)?;
    let tensor_tau = |name: &str| -> Result<(bool, bool, f64, f64)> {
        let entry = &thresholds["tensors"][name];
        Ok((
            entry["gating_max_abs"]
                .as_bool()
                .context("gating_max_abs missing")?,
            entry["gating_rmse"]
                .as_bool()
                .context("gating_rmse missing")?,
            entry["tau_max_abs"]
                .as_f64()
                .context("tau_max_abs missing")?,
            entry["tau_rmse"].as_f64().context("tau_rmse missing")?,
        ))
    };

    let device = Device::new(0)?;
    let s = &device.stream;
    let common = CommonOpsRef::new(&device.ctx)?;
    let closure = Rc::new(Closure::new(false, "I1-M2 DINOv3 + FLUX.2 VAE".into()));
    let mut blas = test_blas(&device, &runtime_dir, closure.clone())?;
    let reserve = device.ctx.mem_get_info()?.1 / 16;
    let mut runtime =
        IdolVisionEncoderRuntime::load(&device, &mut blas, common, &dinov3_dir, &vae_dir, reserve)?;
    closure.freeze_fixed()?;
    closure.ready(Instant::now())?;

    let sample_size = runtime.vae.cfg.sample_size as usize;
    let ref_png_file = std::fs::File::open(&ref_png_f32_path)?;
    let ref_png_mmap = unsafe { memmap2::MmapOptions::new().map(&ref_png_file)? };
    let ref_png_st = safetensors::SafeTensors::deserialize(&ref_png_mmap)?;
    let mut worst: std::collections::BTreeMap<&str, (f64, f64)> = std::collections::BTreeMap::new();
    for case in ["armchair", "avocado"] {
        let chw =
            decode_rgb_png_chw_f32(&fixture_dir.join(format!("{case}_1024.png")), sample_size)?;
        let ref_file = std::fs::File::open(fixture_dir.join(case).join("reference.safetensors"))?;
        let ref_mmap = unsafe { memmap2::MmapOptions::new().map(&ref_file)? };
        let ref_st = safetensors::SafeTensors::deserialize(&ref_mmap)?;
        let ref_px = read_f32_tensor(&ref_png_st, &format!("{case}_pixel_values_f32"))?;
        ensure!(
            chw.len() == ref_px.len(),
            "pixel_values_f32 length mismatch: {} vs {}",
            chw.len(),
            ref_px.len()
        );
        let diff_f32_bits = chw
            .iter()
            .zip(&ref_px)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!("I1_M2_PNG_ENGINE_DECODE case={case} diff_f32_bits={diff_f32_bits}");
        ensure!(
            diff_f32_bits == 0,
            "engine decode_image F32 mismatch for {case}: {diff_f32_bits} elements differ"
        );
        let vae_eps = read_bf16_tensor(&ref_st, "vae_eps")?;

        let (d_out, v_out) = runtime.encode_image(s, &blas, &chw, &vae_eps, true)?;

        for (name, actual) in [
            ("dinov3_layer0", d_out.layer0.as_ref().unwrap()),
            ("dinov3_layer15", d_out.layer15.as_ref().unwrap()),
            ("feature1", &d_out.feature1),
            ("vae_moments", &v_out.moments_f32),
            ("feature2", &v_out.feature2_f32),
        ] {
            let expected = read_f32_tensor(&ref_st, name)?;
            let (ma, rmse) = max_abs_and_rmse(actual, &expected)?;
            let (gate_ma, gate_rmse, tau_ma, tau_rmse) = tensor_tau(name)?;
            println!(
                "I1_M2_METRIC case={case} tensor={name} max_abs={ma:.8} tau_max_abs={tau_ma:.8} gating_max_abs={gate_ma} rmse={rmse:.8} tau_rmse={tau_rmse:.8} gating_rmse={gate_rmse}"
            );
            if gate_ma {
                ensure!(
                    ma <= tau_ma,
                    "DEFECT {case} {name} max_abs {ma} > tau {tau_ma}"
                );
            }
            if gate_rmse {
                ensure!(
                    rmse <= tau_rmse,
                    "DEFECT {case} {name} rmse {rmse} > tau {tau_rmse}"
                );
            }
            let entry = worst.entry(name).or_insert((0.0, 0.0));
            entry.0 = entry.0.max(ma);
            entry.1 = entry.1.max(rmse);
        }

        if case == "armchair" {
            let dino = match &runtime.dinov3.inner {
                DinoEncoderStorage::Bf16(dino) => dino,
                #[cfg(feature = "cuda")]
                DinoEncoderStorage::F32(_) => bail!("Idol gate requires BF16 DINO"),
            };
            let d_cfg = &dino.cfg;
            let patches_side = dino.image_side / d_cfg.patch_size;
            let head_dim = d_cfg.head_dim() as usize;
            let prefix_rows = d_cfg.prefix_rows();
            let mut mutant_rope = crate::vision_input::dinov3_rope_table_bf16(
                prefix_rows,
                patches_side,
                patches_side,
                d_cfg.head_dim(),
                d_cfg.rope_theta,
            )?;
            mutant_rope.copy_within(prefix_rows * head_dim..2 * prefix_rows * head_dim, 0);
            let mutant_rope_gpu = s.clone_htod(&mutant_rope)?;
            let neg_d = runtime.dinov3.encode(
                s,
                &blas,
                &mut runtime.dinov3_ws,
                &chw,
                Some(&mutant_rope_gpu),
                false,
            )?;
            let ref_f1 = read_f32_tensor(&ref_st, "feature1")?;
            let (neg_f1_ma, neg_f1_rmse) = max_abs_and_rmse(&neg_d.feature1, &ref_f1)?;
            let (_, _, tau_f1_ma, tau_f1_rmse) = tensor_tau("feature1")?;
            println!(
                "I1_M2_NEG control=neg_g1a_rotate_prefix tensor=feature1 max_abs={neg_f1_ma:.8} ratio_max_abs={:.4} rmse={neg_f1_rmse:.8} ratio_rmse={:.4}",
                neg_f1_ma / tau_f1_ma,
                neg_f1_rmse / tau_f1_rmse
            );
            ensure!(
                neg_f1_rmse >= 10.0 * tau_f1_rmse,
                "neg_g1a_rotate_prefix feature1 rmse {neg_f1_rmse} < 10 * tau {tau_f1_rmse}"
            );

            let neg_v =
                runtime
                    .vae
                    .encode(s, &blas, &mut runtime.vae_ws, &chw, &vae_eps, [1, 0, 1, 0])?;
            for (name, actual) in [
                ("vae_moments", &neg_v.moments_f32),
                ("feature2", &neg_v.feature2_f32),
            ] {
                let expected = read_f32_tensor(&ref_st, name)?;
                let (neg_ma, neg_rmse) = max_abs_and_rmse(actual, &expected)?;
                let (_, _, tau_ma, tau_rmse) = tensor_tau(name)?;
                println!(
                    "I1_M2_NEG control=neg_g1b_wrong_asym_pad tensor={name} max_abs={neg_ma:.8} ratio_max_abs={:.4} rmse={neg_rmse:.8} ratio_rmse={:.4}",
                    neg_ma / tau_ma,
                    neg_rmse / tau_rmse
                );
                ensure!(
                    neg_ma >= 10.0 * tau_ma && neg_rmse >= 10.0 * tau_rmse,
                    "neg_g1b_wrong_asym_pad {name} did not exceed 10*tau: max_abs={neg_ma} rmse={neg_rmse}"
                );
            }
        }
    }
    closure.assert_ready()?;
    let _ = std::fs::remove_dir_all(&runtime_dir);
    println!(
        "I1_M2_GATE PASS strip_pixels={} feature1_worst_rmse={:.8} vae_moments_worst_max_abs={:.8} vae_moments_worst_rmse={:.8} feature2_worst_max_abs={:.8} feature2_worst_rmse={:.8}",
        runtime.vae_ws.strip_pixels,
        worst["feature1"].1,
        worst["vae_moments"].0,
        worst["vae_moments"].1,
        worst["feature2"].0,
        worst["feature2"].1
    );
    Ok(())
}
#[cfg(feature = "cuda")]
fn pixal_execute(
    s: &Arc<CudaStream>,
    graph: bool,
    mut run: impl FnMut() -> Result<()>,
) -> Result<()> {
    if graph {
        s.begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )?;
        let result = run();
        let captured = crate::backend::cuda::skinny_fault::end_capture(
            s.clone(),
            cudarc::driver::sys::CUgraphInstantiate_flags(0),
        );
        result?;
        captured?.context("empty Pixal operation graph")?.launch()?;
    } else {
        run()?;
    }
    s.synchronize()?;
    Ok(())
}

#[cfg(feature = "cuda")]
fn pixal_capture(
    s: &Arc<CudaStream>,
    captured: &mut Option<crate::backend::gpu::CudaGraph>,
    mut run: impl FnMut() -> Result<()>,
) -> Result<()> {
    if captured.is_none() {
        s.begin_capture(
            cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
        )?;
        let result = run();
        let graph = crate::backend::cuda::skinny_fault::end_capture(
            s.clone(),
            cudarc::driver::sys::CUgraphInstantiate_flags(0),
        );
        result?;
        *captured = Some(graph?.context("empty persistent Pixal graph")?);
    }
    captured
        .as_ref()
        .context("persistent Pixal graph missing")?
        .launch()?;
    s.synchronize()?;
    Ok(())
}

#[cfg(feature = "cuda")]
fn pixal_guard(s: &Arc<CudaStream>, buffer: &mut CudaSlice<f32>) -> Result<()> {
    let count = buffer.len();
    drop(std::mem::replace(buffer, s.alloc_zeros(1)?));
    s.synchronize()?;
    *buffer = s.alloc_zeros(count + 64)?;
    s.memcpy_htod(&[12345.25f32; 64], &mut buffer.slice_mut(count..))?;
    Ok(())
}

#[cfg(feature = "cuda")]
fn pixal_check_guard(s: &Arc<CudaStream>, buffer: &CudaSlice<f32>) -> Result<()> {
    let guard = s.clone_dtoh(&buffer.slice(buffer.len() - 64..))?;
    ensure!(
        guard == [12345.25f32; 64],
        "conditioning output canary changed"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn pixal_score(
    s: &Arc<CudaStream>,
    actual: &CudaSlice<f32>,
    expected: safetensors::tensor::TensorView<'_>,
    cell: &serde_json::Value,
    tag: &str,
    channels_first: bool,
    negative: bool,
) -> Result<bool> {
    ensure!(
        expected.dtype() == safetensors::Dtype::F32,
        "reference dtype {tag}"
    );
    let count = expected.data().len() / 4;
    ensure!(
        count > 0 && count <= actual.len(),
        "reference/native extent {tag}"
    );
    let channels = expected.shape()[0];
    let plane = count / channels;
    let control = cell["control"].as_str().context("frozen control")?;
    let kind = if negative {
        0
    } else {
        match control {
            "patch_x_y_transpose" => 1,
            "register_split_offset_one" | "global register index shift" => 2,
            "projection_x_z_transpose"
            | "projection X/Z index swap"
            | "projection X/Z coordinate indexing" => 3,
            "NAF_guide_spatial_x_y_transpose" => 4,
            _ => 0,
        }
    };
    let width = *expected.shape().last().context("reference rank")?;
    let rows = count / width;
    let side = match kind {
        1 => ((rows - 5) as f64).sqrt() as usize,
        3 => (rows as f64).cbrt().round() as usize,
        4 => expected.shape()[1],
        _ => 1,
    };
    if kind == 1 {
        ensure!(side * side + 5 == rows, "patch control shape");
    }
    if kind == 3 {
        ensure!(side * side * side == rows, "projection control shape");
    }
    let mut negative_max = 0.0f64;
    let mut negative_squares = 0.0f64;
    let mut maximum = 0.0f64;
    let mut squares = 0.0f64;
    for first in (0..count).step_by(262144) {
        let data = s.clone_dtoh(&actual.slice(first..(first + 262144).min(count)))?;
        for (j, &a) in data.iter().enumerate() {
            let index = first + j;
            let logical = if channels_first {
                (index % channels) * plane + index / channels
            } else {
                index
            };
            let e = f32::from_le_bytes(expected.data()[logical * 4..logical * 4 + 4].try_into()?);
            ensure!(
                a.is_finite() && e.is_finite(),
                "Runner FAIL {tag}: non-finite at [{index}]"
            );
            let d = f64::from(a) - f64::from(e);
            maximum = maximum.max(d.abs());
            squares += d * d;
            if kind != 0 {
                let row = index / width;
                let column = index % width;
                let wrong = match kind {
                    1 if row >= 5 => {
                        let patch = row - 5;
                        (5 + (patch % side) * side + patch / side) * width + column
                    }
                    1 => index,
                    2 => ((row + 1) % 5) * width + column,
                    3 => {
                        let x = row / (side * side);
                        let y = (row / side) % side;
                        let z = row % side;
                        ((z * side + y) * side + x) * width + column
                    }
                    4 => {
                        let pixel = index / channels;
                        let c = index % channels;
                        c * plane + (pixel % side) * side + pixel / side
                    }
                    _ => unreachable!(),
                };
                let value =
                    f32::from_le_bytes(expected.data()[wrong * 4..wrong * 4 + 4].try_into()?);
                ensure!(value.is_finite(), "nonfinite control reference {tag}");
                let delta = f64::from(a) - f64::from(value);
                negative_max = negative_max.max(delta.abs());
                negative_squares += delta * delta;
            }
        }
    }
    let rmse = (squares / count as f64).sqrt();
    let tau_max = cell["tau"]["max_abs"]
        .as_f64()
        .context("frozen max_abs tau")?;
    let tau_rmse = cell["tau"]["rmse"].as_f64().context("frozen RMSE tau")?;
    let pass = if negative {
        maximum >= 10.0 * tau_max && rmse >= 10.0 * tau_rmse
    } else {
        maximum <= tau_max && rmse <= tau_rmse
    };
    if kind != 0 {
        let negative_rmse = (negative_squares / count as f64).sqrt();
        let valid = negative_max >= 10.0 * tau_max && negative_rmse >= 10.0 * tau_rmse;
        println!(
            "P1_M2_NATIVE_INDEX_CONTROL {tag} control={control} ratio_max_abs={:.8} ratio_rmse={:.8} discriminating={valid}",
            negative_max / tau_max,
            negative_rmse / tau_rmse
        );
        if pass {
            ensure!(valid, "native index control not discriminating {tag}");
        }
    }
    println!(
        "P1_M2_CELL {} {tag} negative={negative} max_abs={maximum:.12e} rmse={rmse:.12e} tau_max_abs={tau_max:.12e} tau_rmse={tau_rmse:.12e}",
        if pass { "PASS" } else { "DEFECT" }
    );
    Ok(pass)
}

#[cfg(feature = "cuda")]
fn pixal_anchor() -> Result<serde_json::Value> {
    let anchor: serde_json::Value =
        serde_json::from_slice(&std::fs::read(std::path::PathBuf::from(
            std::env::var_os("FF_PIXAL_CONDITIONING_FREEZE")
                .context("FF_PIXAL_CONDITIONING_FREEZE")?,
        ))?)?;
    ensure!(
        anchor["anchor"] == "r0a"
            && anchor["tau_changed"] == true
            && anchor["added_reference"] == "r5cpu-full"
            && anchor["cells"] == 96
            && anchor["gating_metrics"] == 192
            && anchor["reference_valid"] == true,
        "M2 r0a amendment invalid"
    );
    let controls = anchor["controls"].as_array().context("M2 controls")?;
    ensure!(controls.len() == 96, "M2 control count");
    for c in controls {
        ensure!(
            c["reference_valid"] == true
                && c["ratios"]["max_abs"].as_f64().context("control ratio")? >= 10.0
                && c["ratios"]["rmse"].as_f64().context("control ratio")? >= 10.0,
            "reference control under 10 tau"
        );
        let table = anchor["tables"]
            .as_array()
            .context("M2 tables")?
            .iter()
            .find(|t| t["source_table"] == c["source_table"])
            .context("control table")?;
        let cell = table["cells"]
            .as_array()
            .context("M2 cells")?
            .iter()
            .find(|v| v["name"] == c["name"] && v["key"] == c["key"])
            .context("control cell")?;
        ensure!(cell["tau"] == c["tau"], "amended tau mismatch");
    }
    Ok(anchor)
}

#[cfg(feature = "cuda")]
fn pixal_camera(
    inputs: &safetensors::SafeTensors<'_>,
    project: &std::path::Path,
    name: &str,
) -> Result<ProjectionCamera> {
    let metadata: serde_json::Value = serde_json::from_slice(&std::fs::read(
        project
            .join("fixtures/pixal3d")
            .join(format!("{name}-camera.json")),
    )?)?;
    Ok(ProjectionCamera {
        world_to_camera: read_f32_tensor(inputs, &format!("{name}-world-to-camera"))?
            .try_into()
            .map_err(|_| anyhow::anyhow!("camera extent"))?,
        horizontal_fov: metadata["camera_angle_x"].as_f64().context("camera FOV")? as f32,
        mesh_scale: metadata["mesh_scale"]
            .as_f64()
            .context("camera mesh scale")? as f32,
    })
}

#[test]
#[ignore = "requires CUDA, DINOv3, NAF and frozen single-view fusion captures"]
#[cfg(feature = "cuda")]
fn pixal_multiview_one_hr_texture_gpu() -> Result<()> {
    use crate::backend::cuda::closure::Closure;
    use sha2::{Digest, Sha256};
    use std::{path::PathBuf, rc::Rc};
    let freeze_path = PathBuf::from(
        std::env::var_os("FF_PIXAL_COMPOSITION_FREEZE").context("FF_PIXAL_COMPOSITION_FREEZE")?,
    );
    let bytes = std::fs::read(&freeze_path)?;
    ensure!(
        format!("{:x}", Sha256::digest(&bytes))
            == "301489b487d9ee4fccbae6dac7764612fd70807535184731bef92d79c490a6cf",
        "M4c freeze integrity"
    );
    let freeze: serde_json::Value = serde_json::from_slice(&bytes)?;
    let cells = freeze["mv1_conditioning"]["cells"]
        .as_array()
        .context("MV1 cells")?;
    ensure!(cells.len() == 4, "MV1 coverage");
    let root = PathBuf::from(
        std::env::var_os("FF_PIXAL_CONDITIONING_ROOT").context("FF_PIXAL_CONDITIONING_ROOT")?,
    );
    let dino = PathBuf::from(std::env::var_os("FF_DINOV3_MODEL").context("FF_DINOV3_MODEL")?);
    let naf = PathBuf::from(std::env::var_os("FF_NAF_MODEL").context("FF_NAF_MODEL")?);
    let runtime_dir = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR")?,
    );
    let input_file = std::fs::File::open(root.join("gate-inputs.safetensors"))?;
    let input_map = unsafe { memmap2::MmapOptions::new().map(&input_file)? };
    let inputs = safetensors::SafeTensors::deserialize(&input_map)?;
    let matrices = read_f32_tensor(&inputs, "mv-world-to-camera")?;
    let angles = read_f32_tensor(&inputs, "mv-angle")?;
    let camera = ProjectionCamera {
        world_to_camera: matrices[..12].try_into()?,
        horizontal_fov: angles[0],
        mesh_scale: read_f32_tensor(&inputs, "mv-mesh-scale")?[0],
    };
    let device = Device::new(0)?;
    let s = &device.stream;
    let mut blas = test_blas(
        &device,
        &runtime_dir,
        Rc::new(Closure::new(false, "Pixal single-view fusion".into())),
    )?;
    let coordinates: Vec<_> = (0..64usize.pow(3))
        .map(|i| [(i / 4096) as i32, ((i / 64) % 64) as i32, (i % 64) as i32])
        .collect();
    let mut defects = 0;
    let mut scored = 0;
    for (stage, naf_side) in [("shape1024", 512), ("tex1024", 1024)] {
        let shape = PixalConditioningShape {
            image_side: 1024,
            grid_side: 64,
            naf_side: Some(naf_side),
        };
        let request = Rc::new(());
        let mut native = PixalConditioningRuntime::load(
            &device,
            &mut blas,
            &dino,
            Some(&naf),
            shape,
            Some(&coordinates),
            &request,
        )?;
        for control in [false, true] {
            let rgba = inputs.tensor(if control {
                "robot_crab-rgba"
            } else {
                "mv-0-rgba"
            })?;
            native.stage_view_rgba(s, rgba.data(), [rgba.shape()[0], rgba.shape()[1]], camera)?;
            native.run_view(s, &blas, 0, 1)?;
            for (key, output) in [
                ("global", &native.global),
                ("projection", &native.projection),
            ] {
                let name = format!("MV1-{stage}-{key}");
                let cell = cells
                    .iter()
                    .find(|cell| cell["name"] == name)
                    .context("MV1 frozen cell")?;
                let file = std::fs::File::open(
                    cell["anchor"]["path"].as_str().context("MV1 anchor path")?,
                )?;
                let map = unsafe { memmap2::MmapOptions::new().map(&file)? };
                let reference = safetensors::SafeTensors::deserialize(&map)?;
                let score_cell =
                    serde_json::json!({"tau":cell["tau"], "control":"wrong_media_same_camera"});
                let pass = pixal_score(
                    s,
                    output,
                    reference.tensor(key)?,
                    &score_cell,
                    &format!("M4C {name} control={control}"),
                    false,
                    control,
                )?;
                if control {
                    ensure!(pass, "MV1 media control under 10 tau {name}");
                } else {
                    scored += 1;
                    defects += usize::from(!pass);
                }
            }
        }
        let owned = native.finish()?;
        owned.binding(&coordinates, shape, &request, &[camera])?;
    }
    println!(
        "P1_M4C_MV1 {} cells={scored} metrics={} controls={scored} defects={defects} eager=true",
        if defects == 0 { "PASS" } else { "DEFECT" },
        scored * 2
    );
    ensure!(scored == 4 && defects == 0, "MV1 conditioning defect");
    Ok(())
}

#[test]
#[ignore = "requires CUDA, published DINOv3 and supplied RGBA fixtures"]
#[cfg(feature = "cuda")]
fn pixal_conditioning_owned_projection_gpu() -> Result<()> {
    use crate::backend::cuda::closure::Closure;
    use std::{path::PathBuf, rc::Rc};
    let root = PathBuf::from(
        std::env::var_os("FF_PIXAL_CONDITIONING_ROOT").context("FF_PIXAL_CONDITIONING_ROOT")?,
    );
    let dino = PathBuf::from(std::env::var_os("FF_DINOV3_MODEL").context("FF_DINOV3_MODEL")?);
    let project = root
        .parent()
        .and_then(|p| p.parent())
        .context("project root")?;
    let file = std::fs::File::open(root.join("gate-inputs.safetensors"))?;
    let map = unsafe { memmap2::MmapOptions::new().map(&file)? };
    let inputs = safetensors::SafeTensors::deserialize(&map)?;
    let rgba = inputs.tensor("cottage-rgba")?;
    let camera = pixal_camera(&inputs, project, "cottage")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR")?,
    );
    let mut blas = test_blas(
        &device,
        &runtime,
        Rc::new(Closure::new(false, "projected conditioning".into())),
    )?;
    let request = Rc::new(());
    let shape = PixalConditioningShape {
        image_side: 512,
        grid_side: 32,
        naf_side: None,
    };
    let mut dense =
        PixalConditioningRuntime::load(&device, &mut blas, &dino, None, shape, None, &request)?;
    dense.stage_rgba(s, rgba.data(), [rgba.shape()[0], rgba.shape()[1]], camera)?;
    dense.run_view(s, &blas, 0, 1)?;
    ensure!(
        dense.dino_ws.completed_encodes == 1,
        "dense media encoder count"
    );
    let expected = s.clone_dtoh(&dense.projection)?;
    let global = s.clone_dtoh(&dense.global)?;
    let attention_bytes = dense.dino_ws.flash_d64.workspace_bytes();
    drop(dense);
    for canonical in [false, true] {
        let points: Vec<[i32; 3]> = (0..if canonical { 32768 } else { 4099 })
            .map(|i| {
                let index = if canonical { i } else { (i * 37 + 11) % 32768 };
                [index / 1024, (index / 32) % 32, index % 32]
            })
            .collect();
        let mut encoder = PixalConditioningRuntime::load(
            &device,
            &mut blas,
            &dino,
            None,
            shape,
            Some(&points),
            &request,
        )?;
        let coordinate_bytes = encoder
            .coordinates
            .as_ref()
            .context("coordinate binding")?
            .1
            .num_bytes();
        ensure!(
            coordinate_bytes == if canonical { 0 } else { points.len() * 12 },
            "projection route coordinate allocation"
        );
        ensure!(
            encoder.dino_ws.flash_d64.workspace_bytes() == attention_bytes,
            "attention tile changed"
        );
        encoder.stage_rgba(s, rgba.data(), [rgba.shape()[0], rgba.shape()[1]], camera)?;
        encoder.run_view(s, &blas, 0, 1)?;
        ensure!(
            encoder.dino_ws.completed_encodes == 1,
            "indexed media encoder count"
        );
        s.synchronize()?;
        let before = device.ctx.mem_get_info()?.0;
        let encoded = encoder.finish()?;
        s.synchronize()?;
        let after = device.ctx.mem_get_info()?.0;
        ensure!(
            after > before,
            "encoder workspace remained resident after finish"
        );
        let (actual_global, actual) = encoded.binding(&points, shape, &request, &[camera])?;
        ensure!(
            s.clone_dtoh(actual_global)? == global,
            "global handoff differs"
        );
        let selected: Vec<f32> = points
            .iter()
            .flat_map(|p| {
                let i = (p[0] as usize * 32 + p[1] as usize) * 32 + p[2] as usize;
                expected[i * 1024..(i + 1) * 1024].iter().copied()
            })
            .collect();
        ensure!(
            s.clone_dtoh(actual)? == selected,
            "indexed projection differs from dense selection"
        );
        ensure!(
            encoded
                .binding(&points, shape, &Rc::new(()), &[camera])
                .is_err(),
            "foreign request accepted"
        );
        let mut wrong_camera = camera;
        wrong_camera.world_to_camera[3] += 0.25;
        ensure!(
            encoded
                .binding(&points, shape, &request, &[wrong_camera])
                .is_err(),
            "foreign camera accepted"
        );
        let mut wrong_points = points.clone();
        wrong_points.rotate_left(1);
        ensure!(
            encoded
                .binding(&wrong_points, shape, &request, &[camera])
                .is_err(),
            "foreign row order accepted"
        );
        println!(
            "P1_M4C_RUNTIME PASS canonical={canonical} rows={} global_values={} projection_values={} coordinate_bytes={coordinate_bytes} attention_workspace_bytes={attention_bytes} released_encoder_bytes={} bit_exact=true binding_controls=3",
            points.len(),
            actual_global.len(),
            actual.len(),
            after - before
        );
    }
    Ok(())
}

#[test]
#[ignore = "GPU published Pixal conditioning reference; FF_PIXAL_CONDITIONING_ROOT, FF_DINOV3_MODEL, FF_NAF_MODEL"]
#[cfg(feature = "cuda")]
fn pixal_conditioning_definition_gpu() -> Result<()> {
    use crate::backend::cuda::closure::Closure;
    use std::{path::PathBuf, rc::Rc};
    let root = PathBuf::from(
        std::env::var_os("FF_PIXAL_CONDITIONING_ROOT").context("FF_PIXAL_CONDITIONING_ROOT")?,
    );
    let dino = PathBuf::from(std::env::var_os("FF_DINOV3_MODEL").context("FF_DINOV3_MODEL")?);
    let naf = PathBuf::from(std::env::var_os("FF_NAF_MODEL").context("FF_NAF_MODEL")?);
    let project = root
        .parent()
        .and_then(|p| p.parent())
        .context("evidence root")?;
    let anchor = pixal_anchor()?;
    let inputs_file = std::fs::File::open(root.join("gate-inputs.safetensors"))?;
    let inputs_map = unsafe { memmap2::MmapOptions::new().map(&inputs_file)? };
    let inputs = safetensors::SafeTensors::deserialize(&inputs_map)?;
    let device = Device::new(0)?;
    device.finish_upload()?;
    let s = &device.stream;
    let runtime_dir = std::env::temp_dir().join(format!("ff-pixal-m2-{}", std::process::id()));
    std::fs::create_dir_all(&runtime_dir)?;
    let mut blas = test_blas(
        &device,
        &runtime_dir,
        Rc::new(Closure::new(false, "Pixal conditioning".into())),
    )?;
    let mut defects = 0;
    let mut cells = 0;
    for (stage, image_side, grid_side, naf_side) in [
        ("ss", 512, 16, None),
        ("dino1024", 1024, 64, None),
        ("shape512", 512, 32, Some(512)),
        ("shape1024", 1024, 64, Some(512)),
        ("tex1024", 1024, 64, Some(1024)),
        ("tex1536", 1024, 96, Some(1024)),
    ] {
        let table = anchor["tables"]
            .as_array()
            .context("tables")?
            .iter()
            .find(|t| t["source_table"] == format!("floors-conditioning-{stage}.json"))
            .context("conditioning table")?;
        let mut native = PixalConditioningRuntime::load(
            &device,
            &mut blas,
            &dino,
            naf_side.map(|_| naf.as_path()),
            PixalConditioningShape {
                image_side,
                grid_side,
                naf_side,
            },
            None,
            &std::rc::Rc::new(()),
        )?;
        println!(
            "P1_M2_SETUP stage={stage} allocated_bytes={} projection_rows={} channels={} no_cache=true",
            native.allocated_bytes, native.projection_rows, native.channels
        );
        pixal_guard(s, &mut native.projection)?;
        if let Some((_, ws)) = &mut native.naf {
            pixal_guard(s, &mut ws.guide)?;
            pixal_guard(s, &mut ws.output)?;
        }
        let mut embedding_graph = None;
        let mut pipeline_graph = None;
        for name in ["cottage", "robot_crab"] {
            let rgba = inputs.tensor(&format!("{name}-rgba"))?;
            let (prepared, dimensions) = crate::vision_input::rgba_foreground_crop(
                rgba.data(),
                rgba.shape()[1],
                rgba.shape()[0],
            )?;
            let golden = inputs.tensor(&format!("{name}-prepared"))?;
            ensure!(
                dimensions == golden.shape()[..2] && prepared == golden.data(),
                "publisher RGBA crop mismatch {name}"
            );
            let resized = crate::serve::image::resize_lanczos(
                &prepared,
                [dimensions[0], dimensions[1], 3],
                [image_side as usize, image_side as usize],
                crate::serve::image::ResizeRounding::Fixed22,
            )?;
            ensure!(
                resized == inputs.tensor(&format!("{name}-rgb{image_side}"))?.data(),
                "publisher Lanczos mismatch {name}/{image_side}"
            );
            let camera = pixal_camera(&inputs, project, name)?;
            native.stage_rgba(s, rgba.data(), [rgba.shape()[0], rgba.shape()[1]], camera)?;
            let reference_file = std::fs::File::open(
                fixture_reference("FF_PIXAL_CONDITIONING", stage, "REFERENCE")?
                    .join(format!("{name}.safetensors")),
            )?;
            let reference_map = unsafe { memmap2::MmapOptions::new().map(&reference_file)? };
            let reference = safetensors::SafeTensors::deserialize(&reference_map)?;
            for graph in [false, true] {
                if graph {
                    pixal_capture(s, &mut embedding_graph, || {
                        native.dino.embed(s, &blas, &mut native.dino_ws)
                    })?;
                } else {
                    native.dino.embed(s, &blas, &mut native.dino_ws)?;
                }

                let embedding = table["cells"]
                    .as_array()
                    .context("cells")?
                    .iter()
                    .find(|c| c["name"] == name && c["key"] == "dino_embeddings")
                    .context("embedding cell")?;
                let tag = format!(
                    "stage={stage} media={name} mode={} key=dino_embeddings",
                    if graph { "graph" } else { "eager" }
                );
                defects += usize::from(!pixal_score(
                    s,
                    &native.dino_ws.x_a,
                    reference.tensor("dino_embeddings")?,
                    embedding,
                    &tag,
                    false,
                    false,
                )?);
                cells += 1;
                if graph {
                    pixal_capture(s, &mut pipeline_graph, || {
                        native.run_device(s, &blas, 0, 1, native.projection_rows)
                    })?;
                } else {
                    native.run_device(s, &blas, 0, 1, native.projection_rows)?;
                }
                pixal_check_guard(s, &native.projection)?;
                if let Some((_, ws)) = &native.naf {
                    pixal_check_guard(s, &ws.guide)?;
                    pixal_check_guard(s, &ws.output)?;
                }

                for cell in table["cells"]
                    .as_array()
                    .context("cells")?
                    .iter()
                    .filter(|c| c["name"] == name && c["key"] != "dino_embeddings")
                {
                    let key = cell["key"].as_str().context("cell key")?;
                    let (data, channels_first) = match key {
                        "dino_final_block" => (&native.dino_ws.x_a, false),
                        "global" => (&native.global, false),
                        "projection" => (&native.projection, false),
                        "naf_guide_features" => {
                            (&native.naf.as_ref().context("NAF guide")?.1.guide, true)
                        }
                        "naf_output" => {
                            (&native.naf.as_ref().context("NAF output")?.1.output, true)
                        }
                        _ => bail!("unhandled conditioning cell {key}"),
                    };
                    let tag = format!(
                        "stage={stage} media={name} mode={} key={key}",
                        if graph { "graph" } else { "eager" }
                    );
                    defects += usize::from(!pixal_score(
                        s,
                        data,
                        reference.tensor(key)?,
                        cell,
                        &tag,
                        channels_first,
                        false,
                    )?);
                    cells += 1;
                }
                let (free, total) = device.ctx.mem_get_info()?;
                ensure!(
                    total - free <= 22_000_000_000,
                    "M2 graph/library allocations exceed 22 GB device budget"
                );
                println!(
                    "P1_M2_CAPACITY stage={stage} media={name} graph={graph} device_used_bytes={} output_guards=PASS",
                    total - free
                );
                if let Some((encoder, ws)) = &native.naf {
                    let features = dense_at(
                        &native.dino_ws.feature1,
                        s,
                        [ws.source_side * ws.source_side, 1024],
                        5120,
                    )?;
                    let dilation = 2 * ws.dilation;
                    pixal_execute(s, graph, || {
                        unsafe {
                            s.launch_builder(&encoder.attention)
                                .arg(&ws.guide)
                                .arg(&ws.keys)
                                .arg(&features.ptr)
                                .arg(&ws.output)
                                .arg(&ws.output_side)
                                .arg(&ws.output_side)
                                .arg(&ws.source_side)
                                .arg(&ws.source_side)
                                .arg(&4u32)
                                .arg(&dilation)
                                .arg(&dilation)
                                .launch(grid(
                                    ws.output_side as usize * ws.output_side as usize,
                                    128,
                                ))?;
                        }
                        Ok(())
                    })?;
                    let cell = table["cells"]
                        .as_array()
                        .context("cells")?
                        .iter()
                        .find(|c| c["name"] == name && c["key"] == "naf_output")
                        .context("NAF control cell")?;
                    let tag = format!(
                        "stage={stage} media={name} graph={graph} control=NAF_wrong_dilation_double"
                    );
                    let discriminating = pixal_score(
                        s,
                        &ws.output,
                        reference.tensor("naf_output")?,
                        cell,
                        &tag,
                        true,
                        true,
                    )?;
                    ensure!(discriminating, "NAF doubled-dilation control under 10 tau");
                    pixal_check_guard(s, &ws.output)?;
                }
            }
        }
    }
    std::fs::remove_dir_all(runtime_dir)?;
    println!(
        "P1_M2_CONDITIONING {} cells={cells} defects={defects} graph=true eager=true",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(
        cells == 128 && defects == 0,
        "conditioning candidate defects={defects}, cells={cells}"
    );
    Ok(())
}

#[test]
#[ignore = "GPU published Pixal multi-view reference; FF_PIXAL_CONDITIONING_ROOT, FF_DINOV3_MODEL, FF_NAF_MODEL"]
#[cfg(feature = "cuda")]
fn pixal_multiview_definition_gpu() -> Result<()> {
    use crate::backend::cuda::closure::Closure;
    use std::{path::PathBuf, rc::Rc};
    let root = PathBuf::from(
        std::env::var_os("FF_PIXAL_CONDITIONING_ROOT").context("FF_PIXAL_CONDITIONING_ROOT")?,
    );
    let dino = PathBuf::from(std::env::var_os("FF_DINOV3_MODEL").context("FF_DINOV3_MODEL")?);
    let naf = PathBuf::from(std::env::var_os("FF_NAF_MODEL").context("FF_NAF_MODEL")?);
    let anchor = pixal_anchor()?;
    let input_file = std::fs::File::open(root.join("gate-inputs.safetensors"))?;
    let input_map = unsafe { memmap2::MmapOptions::new().map(&input_file)? };
    let inputs = safetensors::SafeTensors::deserialize(&input_map)?;
    let matrices = read_f32_tensor(&inputs, "mv-world-to-camera")?;
    let angles = read_f32_tensor(&inputs, "mv-angle")?;
    let scale = read_f32_tensor(&inputs, "mv-mesh-scale")?[0];
    let expected_images = read_f32_tensor(&inputs, "mv-image")?;
    let control_bytes = std::fs::read(root.join("gate-camera-control.safetensors"))?;
    let control_inputs = safetensors::SafeTensors::deserialize(&control_bytes)?;
    let inverse_camera: [f32; 12] =
        read_f32_tensor(&control_inputs, "nonanchor_inverse_world_to_camera")?
            .try_into()
            .map_err(|_| anyhow::anyhow!("camera control extent"))?;
    let device = Device::new(0)?;
    device.finish_upload()?;
    let s = &device.stream;
    let runtime_dir = std::env::temp_dir().join(format!("ff-pixal-mv-{}", std::process::id()));
    std::fs::create_dir_all(&runtime_dir)?;
    let mut blas = test_blas(
        &device,
        &runtime_dir,
        Rc::new(Closure::new(false, "Pixal multi-view".into())),
    )?;
    let mut defects = 0;
    let mut cells = 0;
    for (stage, grid_side, naf_side) in [("ss", 16, None), ("shape512", 32, Some(512))] {
        let table = anchor["tables"]
            .as_array()
            .context("tables")?
            .iter()
            .find(|t| t["source_table"] == format!("floors-mv-{stage}.json"))
            .context("MV table")?;
        let mut native = PixalConditioningRuntime::load(
            &device,
            &mut blas,
            &dino,
            naf_side.map(|_| naf.as_path()),
            PixalConditioningShape {
                image_side: 512,
                grid_side,
                naf_side,
            },
            None,
            &std::rc::Rc::new(()),
        )?;
        for count in [1u32, 2, 4, 9] {
            let reference_file = std::fs::File::open(
                fixture_reference("FF_PIXAL_MULTIVIEW_CONDITIONING", stage, "REFERENCE")?
                    .join(format!("V{count}.safetensors")),
            )?;
            let reference_map = unsafe { memmap2::MmapOptions::new().map(&reference_file)? };
            let reference = safetensors::SafeTensors::deserialize(&reference_map)?;
            let mut graphs: [Option<crate::backend::gpu::CudaGraph>; 3] = [None, None, None];
            for graph in [false, true] {
                for view in 0..count {
                    let index = view as usize % 4;
                    let rgba = inputs.tensor(&format!("mv-{index}-rgba"))?;
                    let camera = ProjectionCamera {
                        world_to_camera: matrices[index * 12..(index + 1) * 12].try_into()?,
                        horizontal_fov: angles[index],
                        mesh_scale: scale,
                    };
                    native.stage_view_rgba(
                        s,
                        rgba.data(),
                        [rgba.shape()[0], rgba.shape()[1]],
                        camera,
                    )?;
                    let image = s.clone_dtoh(&native.image)?;
                    ensure!(
                        image
                            == expected_images[index * 512 * 512 * 3..(index + 1) * 512 * 512 * 3],
                        "MV RGBA publisher preprocessing mismatch view={index}"
                    );
                    if graph {
                        let slot = if view == 0 {
                            0
                        } else if view + 1 == count {
                            2
                        } else {
                            1
                        };
                        pixal_capture(s, &mut graphs[slot], || {
                            native.run_device(s, &blas, view, count, native.projection_rows)
                        })?;
                    } else {
                        native.run_device(s, &blas, view, count, native.projection_rows)?;
                    }
                }
                for (key, data) in [
                    ("global", &native.global),
                    ("projection", &native.projection),
                ] {
                    let name = format!("V{count}-{key}");
                    let cell = table["cells"]
                        .as_array()
                        .context("cells")?
                        .iter()
                        .find(|c| c["name"] == name)
                        .context("MV cell")?;
                    let tag = format!(
                        "stage=mv-{stage} views={count} mode={} key={key}",
                        if graph { "graph" } else { "eager" }
                    );
                    defects += usize::from(!pixal_score(
                        s,
                        data,
                        reference.tensor(key)?,
                        cell,
                        &tag,
                        false,
                        false,
                    )?);
                    cells += 1;
                }
                if count > 1 {
                    for (control, key) in [("media", "global"), ("camera", "projection")] {
                        for view in 0..count {
                            let index = view as usize % 4;
                            let rgba = inputs.tensor(&if control == "media" && view == 1 {
                                "robot_crab-rgba".to_owned()
                            } else {
                                format!("mv-{index}-rgba")
                            })?;
                            let camera = ProjectionCamera {
                                world_to_camera: if control == "camera" && view == 1 {
                                    inverse_camera
                                } else {
                                    matrices[index * 12..(index + 1) * 12].try_into()?
                                },
                                horizontal_fov: angles[index],
                                mesh_scale: scale,
                            };
                            native.stage_view_rgba(
                                s,
                                rgba.data(),
                                [rgba.shape()[0], rgba.shape()[1]],
                                camera,
                            )?;
                            if graph {
                                let slot = if view == 0 {
                                    0
                                } else if view + 1 == count {
                                    2
                                } else {
                                    1
                                };
                                pixal_capture(s, &mut graphs[slot], || {
                                    native.run_device(s, &blas, view, count, native.projection_rows)
                                })?;
                            } else {
                                native.run_device(s, &blas, view, count, native.projection_rows)?;
                            }
                        }
                        let cell = table["cells"]
                            .as_array()
                            .context("cells")?
                            .iter()
                            .find(|c| c["name"] == format!("V{count}-{key}"))
                            .context("MV control cell")?;
                        let data = if key == "global" {
                            &native.global
                        } else {
                            &native.projection
                        };
                        let tag = format!(
                            "stage=mv-{stage} views={count} graph={graph} control=nonanchor_{control}"
                        );
                        let discriminating =
                            pixal_score(s, data, reference.tensor(key)?, cell, &tag, false, true)?;
                        ensure!(discriminating, "MV native control under 10 tau: {tag}");
                    }
                }
            }
        }
    }
    std::fs::remove_dir_all(runtime_dir)?;
    println!(
        "P1_M2_MULTIVIEW {} cells={cells} defects={defects} graph=true eager=true",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(
        cells == 32 && defects == 0,
        "multi-view candidate defects={defects}, cells={cells}"
    );
    Ok(())
}

#[test]
#[ignore = "GPU published projection reference; FF_PIXAL_CONDITIONING_ROOT"]
#[cfg(feature = "cuda")]
fn project_bilinear_definition_gpu() -> Result<()> {
    use std::path::PathBuf;
    let root = PathBuf::from(
        std::env::var_os("FF_PIXAL_CONDITIONING_ROOT").context("FF_PIXAL_CONDITIONING_ROOT")?,
    );
    let project = root
        .parent()
        .and_then(|p| p.parent())
        .context("evidence root")?;
    let anchor = pixal_anchor()?;
    let table = anchor["tables"]
        .as_array()
        .context("tables")?
        .iter()
        .find(|t| t["source_table"] == "floors-projection-published.json")
        .context("projection table")?;
    let input_file = std::fs::File::open(root.join("gate-inputs.safetensors"))?;
    let input_map = unsafe { memmap2::MmapOptions::new().map(&input_file)? };
    let inputs = safetensors::SafeTensors::deserialize(&input_map)?;
    let device = Device::new(0)?;
    device.finish_upload()?;
    let s = &device.stream;
    let op = cubin::module(&device.ctx, "vision_ops")?.load_function("project_bilinear_f32")?;
    let focal = cubin::module(&device.ctx, "vision_ops")?.load_function("perspective_focal_f32")?;
    let mut host = Vec::with_capacity(31 * 37 * 17);
    for y in 0..31 {
        for x in 0..37 {
            for c in 0..17 {
                host.push(
                    ((y * 7 + x * 11 + c * 3) % 19 - 9) as f32 / 16.0
                        + ((y * 13 + x * 5 + c * 7) % 23 - 11) as f32 / 32.0,
                );
            }
        }
    }
    let feature = s.clone_htod(&host)?;
    let mut defects = 0;
    let mut cells = 0;
    let mut mask_controls = 0;
    for grid_side in [16u32, 32, 64, 96] {
        let count = grid_side.pow(3);
        let output = s.alloc_zeros::<f32>(count as usize * 17)?;
        for name in ["cottage", "robot_crab", "near"] {
            let mut camera = pixal_camera(
                &inputs,
                project,
                if name == "near" { "cottage" } else { name },
            )?;
            if name == "near" {
                camera.world_to_camera[11] = -0.125;
            }
            let mut parameters = camera.world_to_camera.to_vec();
            parameters.extend([camera.horizontal_fov, camera.mesh_scale, 1024.0]);
            let parameters = s.clone_htod(&parameters)?;
            unsafe {
                s.launch_builder(&focal)
                    .arg(&parameters)
                    .launch(grid(1, 1))?;
            }
            let reference_file = std::fs::File::open(
                std::path::PathBuf::from(
                    std::env::var_os("FF_PIXAL_PROJECTION_REFERENCE")
                        .context("FF_PIXAL_PROJECTION_REFERENCE")?,
                )
                .join(format!("{grid_side}-{name}.safetensors")),
            )?;
            let reference_map = unsafe { memmap2::MmapOptions::new().map(&reference_file)? };
            let reference = safetensors::SafeTensors::deserialize(&reference_map)?;
            for graph in [false, true] {
                for chunk in [count, 65521] {
                    pixal_execute(s, graph, || {
                        for first in (0..count).step_by(chunk as usize) {
                            let rows = chunk.min(count - first);
                            unsafe {
                                s.launch_builder(&op)
                                    .arg(&feature)
                                    .arg(&output)
                                    .arg(&parameters)
                                    .arg(&grid_side)
                                    .arg(&31u32)
                                    .arg(&37u32)
                                    .arg(&17u32)
                                    .arg(&17u32)
                                    .arg(&0u32)
                                    .arg(&u64::from(first))
                                    .arg(&rows)
                                    .arg(&0u32)
                                    .arg(&1.0f32)
                                    .launch(grid(
                                        (u64::from(rows) * 17).div_ceil(256).min(65535) as usize,
                                        256,
                                    ))?;
                            }
                        }
                        Ok(())
                    })?;
                    for suffix in if name == "near" {
                        vec!["", "-invalid-mask"]
                    } else {
                        vec![""]
                    } {
                        let label = format!("{grid_side}-{name}{suffix}");
                        let cell = table["cells"]
                            .as_array()
                            .context("cells")?
                            .iter()
                            .find(|c| c["name"] == label)
                            .context("projection cell")?;
                        let tag = format!(
                            "stage=projection cell={label} mode={} chunk={chunk}",
                            if graph { "graph" } else { "eager" }
                        );
                        defects += usize::from(!pixal_score(
                            s,
                            &output,
                            reference.tensor("r0a")?,
                            cell,
                            &tag,
                            false,
                            false,
                        )?);
                        cells += 1;
                        if suffix == "-invalid-mask" {
                            let masked = reference.tensor("wrong_zero_invalid")?;
                            let unmasked = reference.tensor("r3math")?;
                            ensure!(
                                masked.dtype() == safetensors::Dtype::F64
                                    && unmasked.dtype() == safetensors::Dtype::F64
                                    && masked.shape() == unmasked.shape()
                                    && masked.data().len() == output.len() * 8,
                                "frozen projection mask layout"
                            );
                            let mut wrong = s.clone_dtoh(&output)?;
                            let mut invalid = 0;
                            for ((row, masked), unmasked) in wrong
                                .as_chunks_mut::<17>()
                                .0
                                .iter_mut()
                                .zip(masked.data().as_chunks::<{ 17 * 8 }>().0.iter())
                                .zip(unmasked.data().as_chunks::<{ 17 * 8 }>().0.iter())
                            {
                                let zero = masked
                                    .as_chunks::<8>()
                                    .0
                                    .iter()
                                    .all(|v| f64::from_le_bytes(*v) == 0.0);
                                let signal = unmasked
                                    .as_chunks::<8>()
                                    .0
                                    .iter()
                                    .any(|v| f64::from_le_bytes(*v) != 0.0);
                                ensure!(signal, "ambiguous frozen projection mask");
                                if zero {
                                    row.fill(0.0);
                                    invalid += 1;
                                } else {
                                    ensure!(masked == unmasked, "frozen mask alters a valid row");
                                }
                            }
                            ensure!(invalid > 0, "projection mask control has no invalid rows");
                            let wrong = s.clone_htod(&wrong)?;
                            defects += usize::from(!pixal_score(
                                s,
                                &wrong,
                                reference.tensor("r0a")?,
                                cell,
                                &format!(
                                    "{tag} control=native_output_zero_invalid invalid={invalid}"
                                ),
                                false,
                                true,
                            )?);
                            mask_controls += 1;
                        }
                    }
                }
            }
        }
    }
    println!(
        "P1_M2_PROJECTION {} cells={cells} defects={defects} mask_controls={mask_controls} graph=true eager=true full=true chunk65521=true",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(
        cells == 64 && mask_controls == 16 && defects == 0,
        "projection candidate defects={defects}, cells={cells}"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn read_i64_tensor(st: &safetensors::SafeTensors<'_>, key: &str) -> Result<Vec<i64>> {
    let v = st.tensor(key)?;
    ensure!(
        v.dtype() == safetensors::Dtype::I64,
        "expected I64 for {key}, got {:?}",
        v.dtype()
    );
    Ok(v.data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| i64::from_le_bytes(*b))
        .collect())
}

#[cfg(feature = "cuda")]
struct KdTree3d {
    pts: Vec<[f64; 3]>,
}

#[cfg(feature = "cuda")]
impl KdTree3d {
    fn build(flat_xyz: &[f32]) -> Self {
        let mut pts: Vec<[f64; 3]> = flat_xyz
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| [f64::from(c[0]), f64::from(c[1]), f64::from(c[2])])
            .collect();
        let n = pts.len();
        Self::sort_range(&mut pts, 0, n, 0);
        Self { pts }
    }

    fn sort_range(pts: &mut [[f64; 3]], start: usize, end: usize, depth: usize) {
        if end - start <= 1 {
            return;
        }
        let axis = depth % 3;
        let mid = start + (end - start) / 2;
        pts[start..end].select_nth_unstable_by(mid - start, |a, b| {
            a[axis]
                .partial_cmp(&b[axis])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        Self::sort_range(pts, start, mid, depth + 1);
        Self::sort_range(pts, mid + 1, end, depth + 1);
    }

    fn nearest_dist_sq(&self, q: [f64; 3]) -> f64 {
        let mut best_sq = f64::INFINITY;
        self.search(0, self.pts.len(), 0, q, &mut best_sq);
        best_sq
    }

    fn search(&self, start: usize, end: usize, depth: usize, q: [f64; 3], best_sq: &mut f64) {
        if start >= end {
            return;
        }
        let mid = start + (end - start) / 2;
        let p = self.pts[mid];
        let dx = q[0] - p[0];
        let dy = q[1] - p[1];
        let dz = q[2] - p[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 < *best_sq {
            *best_sq = d2;
        }
        let axis = depth % 3;
        let diff = q[axis] - p[axis];
        if diff <= 0.0 {
            self.search(start, mid, depth + 1, q, best_sq);
            if diff * diff < *best_sq {
                self.search(mid + 1, end, depth + 1, q, best_sq);
            }
        } else {
            self.search(mid + 1, end, depth + 1, q, best_sq);
            if diff * diff < *best_sq {
                self.search(start, mid, depth + 1, q, best_sq);
            }
        }
    }
}

#[cfg(feature = "cuda")]
fn anchor_means_from_xyz(xyz: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(8192 * 3);
    for a in 0..8192 {
        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        let mut sz = 0.0f64;
        for g in 0..32 {
            let base = (a * 32 + g) * 3;
            sx += f64::from(xyz[base]);
            sy += f64::from(xyz[base + 1]);
            sz += f64::from(xyz[base + 2]);
        }
        out.push((sx / 32.0) as f32);
        out.push((sy / 32.0) as f32);
        out.push((sz / 32.0) as f32);
    }
    out
}

#[cfg(feature = "cuda")]
fn coarse_tv_from_xyz(xyz_a: &[f32], xyz_b: &[f32], grid_res: usize) -> f64 {
    let anc_a = anchor_means_from_xyz(xyz_a);
    let anc_b = anchor_means_from_xyz(xyz_b);
    let total_bins = grid_res * grid_res * grid_res;
    let mut ca = vec![0.0f64; total_bins];
    let mut cb = vec![0.0f64; total_bins];
    let bin_pt = |p: &[f32], hist: &mut [f64]| {
        let ix = (((f64::from(p[0]) + 0.5) * grid_res as f64).floor() as isize)
            .clamp(0, grid_res as isize - 1) as usize;
        let iy = (((f64::from(p[1]) + 0.5) * grid_res as f64).floor() as isize)
            .clamp(0, grid_res as isize - 1) as usize;
        let iz = (((f64::from(p[2]) + 0.5) * grid_res as f64).floor() as isize)
            .clamp(0, grid_res as isize - 1) as usize;
        hist[(ix * grid_res + iy) * grid_res + iz] += 1.0;
    };
    for p in anc_a.as_chunks::<3>().0 {
        bin_pt(p, &mut ca);
    }
    for p in anc_b.as_chunks::<3>().0 {
        bin_pt(p, &mut cb);
    }
    let l1: f64 = ca.iter().zip(&cb).map(|(a, b)| (a - b).abs()).sum();
    0.5 * l1 / 8192.0
}

#[cfg(feature = "cuda")]
fn chamfer_l2_and_rms(xyz_a: &[f32], xyz_b: &[f32]) -> (f64, f64) {
    let tree_b = KdTree3d::build(xyz_b);
    let tree_a = KdTree3d::build(xyz_a);
    let n_a = (xyz_a.len() / 3) as f64;
    let n_b = (xyz_b.len() / 3) as f64;
    let mut sum_d_ab = 0.0f64;
    let mut sum_d2_ab = 0.0f64;
    for c in xyz_a.as_chunks::<3>().0 {
        let d2 = tree_b.nearest_dist_sq([f64::from(c[0]), f64::from(c[1]), f64::from(c[2])]);
        sum_d_ab += d2.sqrt();
        sum_d2_ab += d2;
    }
    let mut sum_d_ba = 0.0f64;
    let mut sum_d2_ba = 0.0f64;
    for c in xyz_b.as_chunks::<3>().0 {
        let d2 = tree_a.nearest_dist_sq([f64::from(c[0]), f64::from(c[1]), f64::from(c[2])]);
        sum_d_ba += d2.sqrt();
        sum_d2_ba += d2;
    }
    let chamfer_l2 = 0.5 * (sum_d_ab / n_a + sum_d_ba / n_b);
    let chamfer_rms = (0.5 * (sum_d2_ab / n_a + sum_d2_ba / n_b)).sqrt();
    (chamfer_l2, chamfer_rms)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires local GPU window and FF_IDOL_MODEL, FF_DINOV3_MODEL, FF_FLUX2_VAE_MODEL, FF_IDOL_FIXTURE_DIR, FF_IDOL_THRESHOLDS"]
fn idol_m3_gates_and_e2e_match_definition_gpu() -> Result<()> {
    use std::path::PathBuf;

    let idol_dir =
        PathBuf::from(std::env::var_os("FF_IDOL_MODEL").context("FF_IDOL_MODEL missing")?);
    let dinov3_dir =
        PathBuf::from(std::env::var_os("FF_DINOV3_MODEL").context("FF_DINOV3_MODEL missing")?);
    let vae_dir = PathBuf::from(
        std::env::var_os("FF_FLUX2_VAE_MODEL").context("FF_FLUX2_VAE_MODEL missing")?,
    );
    let fixture_dir = PathBuf::from(
        std::env::var_os("FF_IDOL_FIXTURE_DIR").context("FF_IDOL_FIXTURE_DIR missing")?,
    );
    let thresholds_path = PathBuf::from(
        std::env::var_os("FF_IDOL_THRESHOLDS").context("FF_IDOL_THRESHOLDS missing")?,
    );
    let runtime_dir = std::env::temp_dir().join(format!("ff-idol-m3-{}", std::process::id()));
    std::fs::create_dir_all(&runtime_dir)?;

    let thresholds: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&thresholds_path)?)?;
    let tensor_tau = |name: &str| -> Result<(bool, bool, f64, f64)> {
        let entry = &thresholds["tensors"][name];
        Ok((
            entry["gating_max_abs"]
                .as_bool()
                .context("gating_max_abs missing")?,
            entry["gating_rmse"]
                .as_bool()
                .context("gating_rmse missing")?,
            entry["tau_max_abs"]
                .as_f64()
                .context("tau_max_abs missing")?,
            entry["tau_rmse"].as_f64().context("tau_rmse missing")?,
        ))
    };
    let e2e_tau = |name: &str| -> Result<(bool, f64)> {
        let entry = &thresholds["e2e_distributional"][name];
        Ok((
            entry["gating"].as_bool().context("gating missing")?,
            entry["tau"].as_f64().context("tau missing")?,
        ))
    };

    let options = crate::RunOptions {
        device: 0,
        runtime_dir: runtime_dir.clone(),
        verbose: true,
    };
    let mut pipe =
        crate::backend::IdolPipelineRuntime::open(&idol_dir, &dinov3_dir, &vae_dir, &options)?;
    let stream = pipe.blas.stream().clone();
    let s = &stream;
    ensure!(
        pipe.denoiser_ws.cfg_batch == 2,
        "expected derived cfg_batch=2 on 24 GB GPU, got {}",
        pipe.denoiser_ws.cfg_batch
    );

    let defects = std::cell::RefCell::new(Vec::<String>::new());
    let check_metric = |case: &str,
                        mode: &str,
                        name: &str,
                        actual: &[f32],
                        expected: &[f32]|
     -> Result<(f64, f64)> {
        let (ma, rmse) = max_abs_and_rmse(actual, expected)?;
        let (gate_ma, gate_rmse, tau_ma, tau_rmse) = tensor_tau(name)?;
        println!(
            "I1_M3_METRIC case={case} mode={mode} tensor={name} max_abs={ma:.8} tau_max_abs={tau_ma:.8} gating_max_abs={gate_ma} rmse={rmse:.8} tau_rmse={tau_rmse:.8} gating_rmse={gate_rmse}"
        );
        if gate_ma && ma > tau_ma {
            println!("I1_M3_DEFECT {case} {mode} {name} max_abs {ma} > tau {tau_ma}");
            defects
                .borrow_mut()
                .push(format!("{case} {mode} {name} max_abs"));
        }
        if gate_rmse && rmse > tau_rmse {
            println!("I1_M3_DEFECT {case} {mode} {name} rmse {rmse} > tau {tau_rmse}");
            defects
                .borrow_mut()
                .push(format!("{case} {mode} {name} rmse"));
        }
        Ok((ma, rmse))
    };

    let sample_size = pipe.vision.vae.cfg.sample_size as usize;
    let mut e2e_xyz_by_case: std::collections::BTreeMap<String, Vec<f32>> =
        std::collections::BTreeMap::new();
    let mut ref_e2e_xyz_by_case: std::collections::BTreeMap<String, Vec<f32>> =
        std::collections::BTreeMap::new();
    let mut ply_bytes_by_case: std::collections::BTreeMap<String, Vec<u8>> =
        std::collections::BTreeMap::new();

    let mut first_seeded_ply = None;
    let camera_values = |c: &IdolCamera| [c.yaw, c.pitch, c.radius, c.fov];
    for case in ["armchair", "avocado"] {
        let chw =
            decode_rgb_png_chw_f32(&fixture_dir.join(format!("{case}_1024.png")), sample_size)?;
        let (seeded, camera) = pipe.generate_from_rgb(&chw, 42)?;
        ensure!(
            !seeded.xyz.is_empty() && camera_values(&camera).into_iter().all(f64::is_finite),
            "{case} seeded Idol output is empty or has a nonfinite camera"
        );
        let path = runtime_dir.join(format!("{case}_seeded.ply"));
        seeded.save_ply(&path)?;
        let ply = std::fs::read(path)?;
        if let Some(first) = &first_seeded_ply {
            ensure!(
                *first != ply,
                "seeded Idol splats are identical across images"
            );
        } else {
            let (again, again_camera) = pipe.generate_from_rgb(&chw, 42)?;
            for (left, right) in [
                (&seeded.xyz, &again.xyz),
                (&seeded.features_dc, &again.features_dc),
                (&seeded.scaling, &again.scaling),
                (&seeded.rotation, &again.rotation),
                (&seeded.opacity, &again.opacity),
                (&seeded.ply_mat, &again.ply_mat),
            ] {
                ensure!(
                    left.iter()
                        .map(|v| v.to_bits())
                        .eq(right.iter().map(|v| v.to_bits())),
                    "same-image, same-seed Idol splats differ"
                );
            }
            ensure!(
                camera_values(&camera).map(f64::to_bits)
                    == camera_values(&again_camera).map(f64::to_bits),
                "same-image, same-seed Idol cameras differ"
            );
            first_seeded_ply = Some(ply);
        }
        let ref_file = std::fs::File::open(fixture_dir.join(case).join("reference.safetensors"))?;
        let ref_mmap = unsafe { memmap2::MmapOptions::new().map(&ref_file)? };
        let ref_st = safetensors::SafeTensors::deserialize(&ref_mmap)?;

        let ref_f1 = read_f32_tensor(&ref_st, "feature1")?;
        let ref_f2 = read_f32_tensor(&ref_st, "feature2")?;
        let init_lat = read_f32_tensor(&ref_st, "init_latent")?;
        let init_cam = read_f32_tensor(&ref_st, "init_camera")?;
        let step25_in_lat = read_f32_tensor(&ref_st, "step25_in_latent")?;
        let step25_in_cam = read_f32_tensor(&ref_st, "step25_in_camera")?;
        let zero_f1 = vec![0.0f32; 4101 * 1280];
        let zero_f2 = vec![0.0f32; 4101 * 128];

        let rescale_t = 3.0f64;
        let u25 = 1.0f64 - 25.0f64 / 50.0f64;
        let t25 = (1000.0f64 * (rescale_t * u25 / (1.0f64 + (rescale_t - 1.0f64) * u25))) as f32;

        for batch_cfg in [false, true] {
            let mode = if batch_cfg { "cfg_b2" } else { "cfg_b1" };
            let (vc0_lat, vc0_cam, vu0_lat, vu0_cam, vc25_lat, vc25_cam, vu25_lat, vu25_cam) =
                if batch_cfg {
                    pipe.denoiser.prepare_conditioning(
                        s,
                        &mut pipe.denoiser_ws,
                        &ref_f1,
                        &ref_f2,
                    )?;
                    let lat_len = 8192 * 16;
                    s.memcpy_htod(
                        &init_lat,
                        &mut pipe.denoiser_ws.latent_in_f32.slice_mut(0..lat_len),
                    )?;
                    s.memcpy_htod(
                        &init_lat,
                        &mut pipe
                            .denoiser_ws
                            .latent_in_f32
                            .slice_mut(lat_len..2 * lat_len),
                    )?;
                    s.memcpy_htod(
                        &init_cam,
                        &mut pipe.denoiser_ws.camera_in_f32.slice_mut(0..5),
                    )?;
                    s.memcpy_htod(
                        &init_cam,
                        &mut pipe.denoiser_ws.camera_in_f32.slice_mut(5..10),
                    )?;
                    let (b0_lat, b0_cam) = pipe.denoiser.forward_batch(
                        s,
                        &pipe.blas,
                        &mut pipe.denoiser_ws,
                        2,
                        1000.0f32,
                        8.0f32,
                    )?;
                    s.memcpy_htod(
                        &step25_in_lat,
                        &mut pipe.denoiser_ws.latent_in_f32.slice_mut(0..lat_len),
                    )?;
                    s.memcpy_htod(
                        &step25_in_lat,
                        &mut pipe
                            .denoiser_ws
                            .latent_in_f32
                            .slice_mut(lat_len..2 * lat_len),
                    )?;
                    s.memcpy_htod(
                        &step25_in_cam,
                        &mut pipe.denoiser_ws.camera_in_f32.slice_mut(0..5),
                    )?;
                    s.memcpy_htod(
                        &step25_in_cam,
                        &mut pipe.denoiser_ws.camera_in_f32.slice_mut(5..10),
                    )?;
                    let (b25_lat, b25_cam) = pipe.denoiser.forward_batch(
                        s,
                        &pipe.blas,
                        &mut pipe.denoiser_ws,
                        2,
                        t25,
                        8.0f32,
                    )?;
                    (
                        b0_lat[..lat_len].to_vec(),
                        b0_cam[..5].to_vec(),
                        b0_lat[lat_len..].to_vec(),
                        b0_cam[5..].to_vec(),
                        b25_lat[..lat_len].to_vec(),
                        b25_cam[..5].to_vec(),
                        b25_lat[lat_len..].to_vec(),
                        b25_cam[5..].to_vec(),
                    )
                } else {
                    let (vc0_l, vc0_c) = pipe.denoiser.eval_single(
                        s,
                        &pipe.blas,
                        &mut pipe.denoiser_ws,
                        (&init_lat, &init_cam),
                        (&ref_f1, &ref_f2),
                        (1000.0f32, 8.0f32),
                    )?;
                    let (vu0_l, vu0_c) = pipe.denoiser.eval_single(
                        s,
                        &pipe.blas,
                        &mut pipe.denoiser_ws,
                        (&init_lat, &init_cam),
                        (&zero_f1, &zero_f2),
                        (1000.0f32, 8.0f32),
                    )?;
                    let (vc25_l, vc25_c) = pipe.denoiser.eval_single(
                        s,
                        &pipe.blas,
                        &mut pipe.denoiser_ws,
                        (&step25_in_lat, &step25_in_cam),
                        (&ref_f1, &ref_f2),
                        (t25, 8.0f32),
                    )?;
                    let (vu25_l, vu25_c) = pipe.denoiser.eval_single(
                        s,
                        &pipe.blas,
                        &mut pipe.denoiser_ws,
                        (&step25_in_lat, &step25_in_cam),
                        (&zero_f1, &zero_f2),
                        (t25, 8.0f32),
                    )?;
                    (vc0_l, vc0_c, vu0_l, vu0_c, vc25_l, vc25_c, vu25_l, vu25_c)
                };

            let vcfg0_lat: Vec<f32> = vc0_lat
                .iter()
                .zip(&vu0_lat)
                .map(|(c, u)| 4.0f32 * c - 3.0f32 * u)
                .collect();
            let vcfg0_cam: Vec<f32> = vc0_cam
                .iter()
                .zip(&vu0_cam)
                .map(|(c, u)| 4.0f32 * c - 3.0f32 * u)
                .collect();
            let vcfg25_lat: Vec<f32> = vc25_lat
                .iter()
                .zip(&vu25_lat)
                .map(|(c, u)| 4.0f32 * c - 3.0f32 * u)
                .collect();
            let vcfg25_cam: Vec<f32> = vc25_cam
                .iter()
                .zip(&vu25_cam)
                .map(|(c, u)| 4.0f32 * c - 3.0f32 * u)
                .collect();

            for (t_name, actual) in [
                ("g2a_step0_v_cond_latent", &vc0_lat),
                ("g2a_step0_v_cond_camera", &vc0_cam),
                ("g2a_step0_v_uncond_latent", &vu0_lat),
                ("g2a_step0_v_uncond_camera", &vu0_cam),
                ("g2a_step0_v_cfg_latent", &vcfg0_lat),
                ("g2a_step0_v_cfg_camera", &vcfg0_cam),
                ("g2a_step25_v_cond_latent", &vc25_lat),
                ("g2a_step25_v_cond_camera", &vc25_cam),
                ("g2a_step25_v_cfg_latent", &vcfg25_lat),
                ("g2a_step25_v_cfg_camera", &vcfg25_cam),
            ] {
                let expected = read_f32_tensor(&ref_st, t_name)?;
                check_metric(case, mode, t_name, actual, &expected)?;
            }

            let traj = pipe.denoiser.sample_flow(
                s,
                &pipe.blas,
                &mut pipe.denoiser_ws,
                (&init_lat, &init_cam),
                (&ref_f1, &ref_f2),
                batch_cfg,
            )?;
            for (t_name, actual) in [
                ("g2b_step0_out_latent", &traj.step0_latent),
                ("g2b_step9_out_latent", &traj.step9_latent),
                ("g2b_step24_out_latent", &traj.step24_latent),
                ("g2b_step49_out_latent", &traj.step49_latent),
                ("g2b_step49_out_camera", &traj.step49_camera),
            ] {
                let expected = read_f32_tensor(&ref_st, t_name)?;
                check_metric(case, mode, t_name, actual, &expected)?;
            }
        }

        if case == "armchair" {
            let (neg_vc0_lat, neg_vc0_cam) = pipe.denoiser.eval_single(
                s,
                &pipe.blas,
                &mut pipe.denoiser_ws,
                (&init_lat, &init_cam),
                (&ref_f1, &ref_f2),
                (1000.0f32, 1.0f32),
            )?;
            for (t_name, actual) in [
                ("g2a_step0_v_cond_latent", &neg_vc0_lat),
                ("g2a_step0_v_cond_camera", &neg_vc0_cam),
            ] {
                let expected = read_f32_tensor(&ref_st, t_name)?;
                let (neg_ma, neg_rmse) = max_abs_and_rmse(actual, &expected)?;
                let (_, _, tau_ma, tau_rmse) = tensor_tau(t_name)?;
                println!(
                    "I1_M3_NEG control=neg_g2_no_sqrt64_scale tensor={t_name} max_abs={neg_ma:.8} ratio_max_abs={:.4} rmse={neg_rmse:.8} ratio_rmse={:.4}",
                    neg_ma / tau_ma,
                    neg_rmse / tau_rmse
                );
                ensure!(
                    neg_ma >= 10.0 * tau_ma && neg_rmse >= 10.0 * tau_rmse,
                    "neg_g2_no_sqrt64_scale {t_name} < 10*tau: max_abs={neg_ma} rmse={neg_rmse}"
                );
            }
        }

        let tf_latent = read_f32_tensor(&ref_st, "g2b_step49_out_latent")?;
        let mut max_logits_ma = 0.0f64;
        let mut max_logits_rmse = 0.0f64;
        let mut max_probs_ma = 0.0f64;
        let mut max_probs_rmse = 0.0f64;
        let mut tf_sample_mismatches = 0usize;

        for l in 1..=8usize {
            let p_coords_i64 = read_i64_tensor(&ref_st, &format!("l{l}_parent_coords_int"))?;
            let p_counts_i64 = read_i64_tensor(&ref_st, &format!("l{l}_parent_counts"))?;
            let res_p = (1usize << (l - 1)) as f32;
            let p_norm: Vec<f32> = p_coords_i64
                .iter()
                .map(|&v| (v as f32 + 0.5f32) / res_p)
                .collect();
            let (logits, probs) = pipe.octree.forward_level(
                s,
                &pipe.blas,
                &mut pipe.octree_ws,
                &p_norm,
                &tf_latent,
                ((1usize << l) as f32, true),
            )?;
            let ref_logits = read_f32_tensor(&ref_st, &format!("l{l}_logits"))?;
            let ref_probs = read_f32_tensor(&ref_st, &format!("l{l}_probs"))?;
            let (l_ma, l_rmse) = max_abs_and_rmse(&logits, &ref_logits)?;
            let (p_ma, p_rmse) = max_abs_and_rmse(&probs, &ref_probs)?;
            println!(
                "I1_M3_G3A_LEVEL case={case} level={l} nodes={} logits_max_abs={l_ma:.8} logits_rmse={l_rmse:.8} probs_max_abs={p_ma:.8} probs_rmse={p_rmse:.8} (diagnostic, not scored)",
                p_counts_i64.len()
            );
            max_logits_ma = max_logits_ma.max(l_ma);
            max_logits_rmse = max_logits_rmse.max(l_rmse);
            max_probs_ma = max_probs_ma.max(p_ma);
            max_probs_rmse = max_probs_rmse.max(p_rmse);

            let unique_n = read_i64_tensor(&ref_st, &format!("l{l}_unique_n"))?;
            let mut keyed_u0 = std::collections::BTreeMap::new();
            for &n in &unique_n {
                if n > 0 {
                    let u0_vec = read_f32_tensor(&ref_st, &format!("l{l}_u0_raw_n{n}"))?;
                    keyed_u0.insert(n, u0_vec);
                }
            }
            let sampled_replay =
                IdolOctreeDecoder::systematic_sample_level(&ref_probs, &p_counts_i64, &keyed_u0)?;
            let ref_sampled = read_i64_tensor(&ref_st, &format!("l{l}_sampled"))?;
            tf_sample_mismatches += sampled_replay
                .iter()
                .zip(&ref_sampled)
                .filter(|(a, b)| a != b)
                .count();
        }
        println!("I1_M3_TF_SAMPLE case={case} mismatches={tf_sample_mismatches}");
        ensure!(
            tf_sample_mismatches == 0,
            "teacher-forced systematic_sample mismatches on {case}: {tf_sample_mismatches}"
        );

        for (t_name, ma, rmse) in [
            ("g3a_all_levels_logits", max_logits_ma, max_logits_rmse),
            ("g3a_all_levels_probs", max_probs_ma, max_probs_rmse),
        ] {
            let (gate_ma, gate_rmse, tau_ma, tau_rmse) = tensor_tau(t_name)?;
            println!(
                "I1_M3_METRIC case={case} mode=tf tensor={t_name} max_abs={ma:.8} tau_max_abs={tau_ma:.8} gating_max_abs={gate_ma} rmse={rmse:.8} tau_rmse={tau_rmse:.8} gating_rmse={gate_rmse}"
            );
            if gate_ma && ma > tau_ma {
                println!("I1_M3_DEFECT {case} {t_name} max_abs {ma} > tau {tau_ma}");
                defects
                    .borrow_mut()
                    .push(format!("{case} {t_name} max_abs"));
            }
            if gate_rmse && rmse > tau_rmse {
                println!("I1_M3_DEFECT {case} {t_name} rmse {rmse} > tau {tau_rmse}");
                defects.borrow_mut().push(format!("{case} {t_name} rmse"));
            }
        }

        if case == "armchair" {
            let p_coords_l4 = read_i64_tensor(&ref_st, "l4_parent_coords_int")?;
            let p_norm_l4: Vec<f32> = p_coords_l4
                .iter()
                .map(|&v| (v as f32 + 0.5f32) / 8.0f32)
                .collect();
            let (neg_l4_logits, neg_l4_probs) = pipe.octree.forward_level(
                s,
                &pipe.blas,
                &mut pipe.octree_ws,
                &p_norm_l4,
                &tf_latent,
                (16.0f32, false),
            )?;
            let ref_l4_logits = read_f32_tensor(&ref_st, "l4_logits")?;
            let ref_l4_probs = read_f32_tensor(&ref_st, "l4_probs")?;
            for (t_name, actual, expected) in [
                ("g3a_all_levels_logits", &neg_l4_logits, &ref_l4_logits),
                ("g3a_all_levels_probs", &neg_l4_probs, &ref_l4_probs),
            ] {
                let (neg_ma, neg_rmse) = max_abs_and_rmse(actual, expected)?;
                let (_, _, tau_ma, tau_rmse) = tensor_tau(t_name)?;
                println!(
                    "I1_M3_NEG control=neg_g3a_no_two_pi_l4 tensor={t_name} max_abs={neg_ma:.8} ratio_max_abs={:.4} rmse={neg_rmse:.8} ratio_rmse={:.4}",
                    neg_ma / tau_ma,
                    neg_rmse / tau_rmse
                );
                ensure!(
                    neg_ma >= 10.0 * tau_ma && neg_rmse >= 10.0 * tau_rmse,
                    "neg_g3a_no_two_pi_l4 {t_name} < 10*tau: max_abs={neg_ma} rmse={neg_rmse}"
                );
            }
        }

        let tf_anchors = read_f32_tensor(&ref_st, "anchors")?;
        let tf_gs_features = pipe.gaussian.forward(
            s,
            &pipe.blas,
            &mut pipe.gaussian_ws,
            &tf_anchors,
            &tf_latent,
        )?;
        let tf_splat = pipe
            .gaussian
            .to_representation(&tf_anchors, &tf_gs_features, None)?;
        for (t_name, actual) in [
            ("g3b_gs_features", &tf_gs_features),
            ("g3b_xyz", &tf_splat.xyz),
            ("g3b_features_dc", &tf_splat.features_dc),
            ("g3b_scaling", &tf_splat.scaling),
            ("g3b_rotation", &tf_splat.rotation),
            ("g3b_opacity", &tf_splat.opacity),
            ("g3b_ply_mat", &tf_splat.ply_mat),
        ] {
            let expected = read_f32_tensor(&ref_st, t_name)?;
            check_metric(case, "tf", t_name, actual, &expected)?;
        }

        if case == "armchair" {
            let neg_splat =
                pipe.gaussian
                    .to_representation(&tf_anchors, &tf_gs_features, Some(0.0f32))?;
            let ref_xyz = read_f32_tensor(&ref_st, "g3b_xyz")?;
            let (neg_ma, neg_rmse) = max_abs_and_rmse(&neg_splat.xyz, &ref_xyz)?;
            let (_, _, tau_ma, tau_rmse) = tensor_tau("g3b_xyz")?;
            println!(
                "I1_M3_NEG control=neg_g3b_no_base_offset tensor=g3b_xyz max_abs={neg_ma:.8} ratio_max_abs={:.4} rmse={neg_rmse:.8} ratio_rmse={:.4}",
                neg_ma / tau_ma,
                neg_rmse / tau_rmse
            );
            ensure!(
                neg_ma >= 10.0 * tau_ma && neg_rmse >= 10.0 * tau_rmse,
                "neg_g3b_no_base_offset g3b_xyz < 10*tau: max_abs={neg_ma} rmse={neg_rmse}"
            );
        }

        let vae_eps = read_bf16_tensor(&ref_st, "vae_eps")?;
        let (e2e_splat, e2e_cam) =
            pipe.generate_with_initial_draws(&chw, (&vae_eps, &init_lat, &init_cam), (42, true))?;
        println!(
            "I1_M3_E2E_CAMERA case={case} yaw={:.6} pitch={:.6} radius={:.6} fov={:.6}",
            e2e_cam.yaw, e2e_cam.pitch, e2e_cam.radius, e2e_cam.fov
        );
        let ply_path = runtime_dir.join(format!("{case}_e2e.ply"));
        e2e_splat.save_ply(&ply_path)?;
        ply_bytes_by_case.insert(case.to_string(), std::fs::read(&ply_path)?);

        let ref_e2e_xyz = read_f32_tensor(&ref_st, "e2e_xyz")?;
        let dc_l3 = coarse_tv_from_xyz(&e2e_splat.xyz, &ref_e2e_xyz, 8);
        let dc_l4 = coarse_tv_from_xyz(&e2e_splat.xyz, &ref_e2e_xyz, 16);
        let (ch_l2, ch_rms) = chamfer_l2_and_rms(&e2e_splat.xyz, &ref_e2e_xyz);
        let (anc_ch_l2, _) = chamfer_l2_and_rms(
            &anchor_means_from_xyz(&e2e_splat.xyz),
            &anchor_means_from_xyz(&ref_e2e_xyz),
        );
        for (m_name, val) in [
            ("delta_count_l3_8x8x8", dc_l3),
            ("delta_count_l4_16x16x16", dc_l4),
            ("chamfer_l2", ch_l2),
            ("chamfer_rms", ch_rms),
            ("anchor_chamfer_l2", anc_ch_l2),
        ] {
            let (gating, tau) = e2e_tau(m_name)?;
            println!(
                "I1_M3_E2E_METRIC case={case} metric={m_name} value={val:.8} tau={tau:.8} gating={gating}"
            );
            if gating && val > tau {
                println!("I1_M3_DEFECT E2E {case} {m_name} {val} > tau {tau}");
                defects.borrow_mut().push(format!("E2E {case} {m_name}"));
            }
        }
        e2e_xyz_by_case.insert(case.to_string(), e2e_splat.xyz);
        ref_e2e_xyz_by_case.insert(case.to_string(), ref_e2e_xyz);
    }

    ensure!(
        ply_bytes_by_case["armchair"] != ply_bytes_by_case["avocado"],
        "armchair and avocado E2E .ply files are byte-identical"
    );
    let neg_dc_l3 = coarse_tv_from_xyz(
        &e2e_xyz_by_case["avocado"],
        &ref_e2e_xyz_by_case["armchair"],
        8,
    );
    let neg_dc_l4 = coarse_tv_from_xyz(
        &e2e_xyz_by_case["avocado"],
        &ref_e2e_xyz_by_case["armchair"],
        16,
    );
    let (neg_ch_l2, neg_ch_rms) = chamfer_l2_and_rms(
        &e2e_xyz_by_case["avocado"],
        &ref_e2e_xyz_by_case["armchair"],
    );
    for (m_name, neg_val) in [
        ("delta_count_l3_8x8x8", neg_dc_l3),
        ("delta_count_l4_16x16x16", neg_dc_l4),
        ("chamfer_l2", neg_ch_l2),
        ("chamfer_rms", neg_ch_rms),
    ] {
        let (_, tau) = e2e_tau(m_name)?;
        println!(
            "I1_M3_NEG control=neg_g4_cross_image metric={m_name} value={neg_val:.8} ratio={:.4}",
            neg_val / tau
        );
        ensure!(
            neg_val >= 10.0 * tau,
            "neg_g4_cross_image {m_name} {neg_val} < 10 * tau {tau}"
        );
    }

    let capacity = i64::try_from(pipe.octree_ws.coords_f32.len() / 3)?;
    for bad in [0, -1, capacity + 1] {
        ensure!(
            pipe.octree
                .sample_octree(s, &pipe.blas, &mut pipe.octree_ws, &[], (bad, 1, 0))
                .is_err(),
            "sample_octree accepted num_points {bad} with capacity {capacity}"
        );
    }
    println!("I1_M3_SAMPLE_OCTREE_BOUNDS PASS capacity={capacity} rejected=3");

    pipe.closure.assert_ready()?;
    println!(
        "I1_M3_PUBLIC_API PASS images=2 seed=42 requests=3 repeat_splat_bits=exact repeat_camera_bits=exact cross_image_ply=distinct"
    );
    let _ = std::fs::remove_dir_all(&runtime_dir);
    let defects = defects.into_inner();
    ensure!(
        defects.is_empty(),
        "I1_M3_GATE DEFECT cells outside the frozen thresholds: {defects:?}"
    );
    println!("I1_M3_GATE PASS cases=2 cfg_modes=2 e2e=PASS");
    Ok(())
}

fn temp_config_dir(tag: &str, json: &serde_json::Value) -> Result<std::path::PathBuf> {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let id = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("ff-vision-cfg-{tag}-{}-{id}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec(json)?)?;
    Ok(dir)
}

#[test]
fn tower_projection_extent_covers_each_phase() -> Result<()> {
    let geometry = q38_geometry();
    for (rows, saving) in [(1120, 7_741_440), (7104, 49_102_848)] {
        let shared = geometry.projection_words(rows)? * size_of::<bf16>();
        assert_eq!(shared, rows * 4304 * 2);
        assert_eq!(rows * (3456 + 4304) * 2 - shared, saving);
    }
    assert_eq!(
        VisionGeometry {
            mlp: 1024,
            ..geometry
        }
        .projection_words(3)?,
        3 * 3456
    );
    assert!(geometry.projection_words(usize::MAX).is_err());
    assert!(
        VisionGeometry {
            mlp: 4303,
            ..geometry
        }
        .projection_words(3)
        .is_err()
    );
    Ok(())
}

#[test]
fn tower_bytes_omits_k_buffer_when_rope_disabled() -> Result<()> {
    let packing = PatchPacking::build(&[PatchGrid { h: 2, w: 2 }, PatchGrid { h: 2, w: 4 }])?;
    let packings = VisionPackings {
        tower: packing,
        down: None,
        window: None,
    };
    let rope_geom = VisionGeometry {
        spec: VisionSpec::q38(),
        patch: PATCH,
        mlp: 4304,
        insert_scale: 1,
        insert_layer: None,
        deepstack: None,
    };
    let no_rope_geom = VisionGeometry {
        spec: VisionSpec {
            rope: false,
            ..VisionSpec::q38()
        },
        ..rope_geom
    };
    let (rope_bytes, rope_scratch) = tower_bytes(&rope_geom, &packings, true)?;
    let (no_rope_bytes, no_rope_scratch) = tower_bytes(&no_rope_geom, &packings, true)?;
    let saved_k = 12 * (rope_geom.hidden() as usize) * 2;
    assert_eq!(
        (rope_bytes - rope_scratch) - (no_rope_bytes - no_rope_scratch),
        saved_k
    );
    Ok(())
}

#[test]
fn vision_geometry_honors_qwen35_output_width() -> Result<()> {
    let mut model = ModelSpec::qwen(
        &serde_json::from_str(include_str!("../../../tests/data/q38-config.json"))?,
        &serde_json::Value::Null,
    )?;
    model.vision.as_mut().context("vision missing")?.output = 3584;
    let geom = VisionGeometry::from_model(&model)?;
    assert_eq!(geom.output(), 3584);
    assert_eq!(geom.spec.merger_fc2, 3584);
    Ok(())
}

#[test]
fn vision_encoder_and_flux2_vae_configs_reject_invalid_bounds() -> Result<()> {
    let valid_dino = serde_json::json!({
        "model_type": "dinov3_vit",
        "hidden_act": "gelu",
        "hidden_size": 1024,
        "intermediate_size": 4096,
        "key_bias": false,
        "layer_norm_eps": 1e-6,
        "mlp_bias": true,
        "num_attention_heads": 16,
        "num_channels": 3,
        "num_hidden_layers": 24,
        "num_register_tokens": 4,
        "patch_size": 16,
        "proj_bias": true,
        "query_bias": true,
        "rope_theta": 100.0,
        "use_gated_mlp": false,
        "value_bias": true
    });
    let dir = temp_config_dir("dino-ok", &valid_dino)?;
    let cfg = VisionEncoderConfig::from_dir(&dir)?;
    let _ = std::fs::remove_dir_all(&dir);
    let ws_gelu = cfg.workspace_bytes(512)?;
    let mut gated = cfg.clone();
    gated.use_gated_mlp = true;
    assert_ne!(ws_gelu, gated.workspace_bytes(512)?);

    for (tag, mut bad) in [
        ("inter", valid_dino.clone()),
        ("rope", valid_dino.clone()),
        ("eps", valid_dino.clone()),
    ] {
        match tag {
            "inter" => bad["intermediate_size"] = serde_json::json!(512),
            "rope" => bad["rope_theta"] = serde_json::json!(0.0),
            _ => bad["layer_norm_eps"] = serde_json::json!(0.0),
        }
        let dir = temp_config_dir(tag, &bad)?;
        let res = VisionEncoderConfig::from_dir(&dir);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(res.is_err(), "VisionEncoderConfig accepted invalid {tag}");
    }

    let valid_vae = serde_json::json!({
        "_class_name": "AutoencoderKLFlux2",
        "act_fn": "silu",
        "batch_norm_eps": 1e-4,
        "block_out_channels": [128, 256, 512, 512],
        "down_block_types": [
            "DownEncoderBlock2D",
            "DownEncoderBlock2D",
            "DownEncoderBlock2D",
            "DownEncoderBlock2D"
        ],
        "in_channels": 3,
        "latent_channels": 32,
        "layers_per_block": 2,
        "mid_block_add_attention": true,
        "norm_num_groups": 32,
        "patch_size": [2, 2],
        "sample_size": 1024,
        "use_quant_conv": true
    });
    let dir = temp_config_dir("vae-ok", &valid_vae)?;
    assert!(Flux2VaeConfig::from_dir(&dir).is_ok());
    let _ = std::fs::remove_dir_all(&dir);

    for (tag, mut bad) in [
        ("shift33", valid_vae.clone()),
        ("bn-eps", valid_vae.clone()),
        ("nonmono", valid_vae.clone()),
    ] {
        match tag {
            "shift33" => {
                bad["block_out_channels"] = serde_json::json!(vec![32u32; 33]);
                bad["down_block_types"] = serde_json::json!(vec!["DownEncoderBlock2D"; 33]);
            }
            "bn-eps" => bad["batch_norm_eps"] = serde_json::json!(0.0),
            _ => {
                bad["block_out_channels"] = serde_json::json!([512, 256]);
                bad["down_block_types"] =
                    serde_json::json!(["DownEncoderBlock2D", "DownEncoderBlock2D"]);
            }
        }
        let dir = temp_config_dir(tag, &bad)?;
        let res = Flux2VaeConfig::from_dir(&dir);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(res.is_err(), "Flux2VaeConfig accepted invalid {tag}");
    }
    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
fn idol_camera_octree_and_config_reject_nonfinite_and_invalid_inputs() -> Result<()> {
    assert!(IdolCamera::from_raw(&[0.0, 1.0, 0.0, 0.5, 0.5]).is_ok());
    for bad in [
        [f32::NAN, 1.0, 0.0, 0.5, 0.5],
        [0.0, f32::INFINITY, 0.0, 0.5, 0.5],
        [0.0, 1.0, 0.0, f32::NEG_INFINITY, 0.5],
        [0.0, 1.0, 0.0, 0.5, f32::NAN],
    ] {
        assert!(IdolCamera::from_raw(&bad).is_err());
    }

    let mut u0 = std::collections::BTreeMap::new();
    u0.insert(8i64, vec![0.25f32]);
    let valid_probs = [0.125f32; 8];
    let sampled = IdolOctreeDecoder::systematic_sample_level(&valid_probs, &[8], &u0)?;
    assert_eq!(sampled.iter().sum::<i64>(), 8);

    let mut nan_probs = valid_probs;
    nan_probs[3] = f32::NAN;
    assert!(IdolOctreeDecoder::systematic_sample_level(&nan_probs, &[8], &u0).is_err());
    assert!(IdolOctreeDecoder::systematic_sample_level(&valid_probs, &[-1], &u0).is_err());

    let mut bad_u0 = std::collections::BTreeMap::new();
    bad_u0.insert(8i64, vec![f32::NAN]);
    assert!(IdolOctreeDecoder::systematic_sample_level(&valid_probs, &[8], &bad_u0).is_err());
    bad_u0.insert(8i64, vec![1.5f32]);
    assert!(IdolOctreeDecoder::systematic_sample_level(&valid_probs, &[8], &bad_u0).is_err());

    let valid_idol = serde_json::json!({
        "denoiser": {
            "name": "LatentSeqMMFlowModel",
            "args": {
                "q_token_length": 8192,
                "in_channels": 16,
                "cam_channels": 5,
                "model_channels": 1024,
                "cond_channels": 1280,
                "cond2_channels": 128,
                "num_blocks": 24,
                "num_refiner_blocks": 2,
                "num_heads": 16,
                "mlp_ratio": 4
            }
        },
        "decoder": {
            "name": "OctreeProbabilityFixedlenDecoder",
            "args": {
                "model_channels": 1024,
                "cond_channels": 16,
                "num_blocks": 4,
                "num_heads": 16,
                "mlp_ratio": 4
            }
        },
        "decoder_gs": {
            "name": "GaussianFixedlenDecoder",
            "args": {
                "in_channels": 3,
                "model_channels": 1024,
                "cond_channels": 16,
                "num_blocks": 16,
                "num_heads": 16,
                "mlp_ratio": 4,
                "representation_config": {
                    "num_gaussians": 32,
                    "lr": {
                        "_xyz": 1.0,
                        "_features_dc": 1.0,
                        "_opacity": 1.0,
                        "_scaling": 1.0,
                        "_rotation": 1.0
                    },
                    "perturbe_size": 0.1,
                    "3d_filter_kernel_size": 0.1,
                    "scaling_bias": 0.04,
                    "opacity_bias": 0.1
                }
            }
        },
        "image_size": 1024,
        "max_voxel_level": 8
    });
    let dir = temp_config_dir("idol-ok", &valid_idol)?;
    assert!(IdolConfig::from_dir(&dir).is_ok());
    let _ = std::fs::remove_dir_all(&dir);

    for (tag, mut bad) in [
        ("scale0", valid_idol.clone()),
        ("op1", valid_idol.clone()),
        ("filtneg", valid_idol.clone()),
    ] {
        let rep = &mut bad["decoder_gs"]["args"]["representation_config"];
        match tag {
            "scale0" => rep["scaling_bias"] = serde_json::json!(0.0),
            "op1" => rep["opacity_bias"] = serde_json::json!(1.0),
            _ => rep["3d_filter_kernel_size"] = serde_json::json!(-0.1),
        }
        let dir = temp_config_dir(tag, &bad)?;
        let res = IdolConfig::from_dir(&dir);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(res.is_err(), "IdolConfig accepted invalid {tag}");
    }
    Ok(())
}

#[test]
#[cfg(feature = "cuda")]
fn trellis_preprocess_and_prepare_chw_validate_inputs() -> Result<()> {
    let mut rgba = vec![0u8; 4 * 4 * 4];
    rgba[3] = 255;
    rgba[(3 * 4 + 3) * 4 + 3] = 255;
    assert!(TrellisImageConditioner::preprocess_rgba(&rgba, [4, 4, 4], 1.0).is_ok());
    for bad_factor in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(TrellisImageConditioner::preprocess_rgba(&rgba, [4, 4, 4], bad_factor).is_err());
    }
    assert!(
        TrellisImageConditioner::preprocess_rgba(&[], [1usize << (usize::BITS - 2), 1, 4], 1.0)
            .is_err()
    );
    assert!(TrellisImageConditioner::prepare_chw(&[0u8; 16], [4, 4, 1], 4).is_err());
    assert!(TrellisImageConditioner::prepare_chw(&rgba, [4, 4, 4], 4).is_err());
    Ok(())
}

#[test]
fn axial_head_dim_policy_matches_backend_boundary() -> Result<()> {
    super::backend::validate_axial_head_dim(64)?;
    let d72 = super::backend::validate_axial_head_dim(72);
    if cfg!(feature = "rocm") {
        let err = d72.expect_err("ROCm must reject AxialTower head_dim=72");
        assert!(err.to_string().contains("head_dim=72"), "{err}");
    } else {
        d72?;
    }
    Ok(())
}
