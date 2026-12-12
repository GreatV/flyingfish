#[cfg(feature = "cuda")]
use super::*;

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
        let captured = crate::backend::cuda::ops::linear::skinny_fault::end_capture(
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
        let graph = crate::backend::cuda::ops::linear::skinny_fault::end_capture(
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
    use crate::backend::cuda::calibrate::closure::Closure;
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
    use crate::backend::cuda::calibrate::closure::Closure;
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
    use crate::backend::cuda::calibrate::closure::Closure;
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
            let (prepared, dimensions) = crate::media::vision_input::rgba_foreground_crop(
                rgba.data(),
                rgba.shape()[1],
                rgba.shape()[0],
            )?;
            let golden = inputs.tensor(&format!("{name}-prepared"))?;
            ensure!(
                dimensions == golden.shape()[..2] && prepared == golden.data(),
                "publisher RGBA crop mismatch {name}"
            );
            let resized = crate::media::image::resize_lanczos(
                &prepared,
                [dimensions[0], dimensions[1], 3],
                [image_side as usize, image_side as usize],
                crate::media::image::ResizeRounding::Fixed22,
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
    use crate::backend::cuda::calibrate::closure::Closure;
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
