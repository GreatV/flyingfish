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
