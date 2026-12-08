impl DecoderGate {
    fn texture(flow: bool) -> Result<Self> {
        let bytes = std::fs::read(env_path("FF_PIXAL_FREEZE")?)?;
        ensure!(
            format!("{:x}", Sha256::digest(&bytes))
                == "131ca343a31a35164d7547565712795ccdd69efadfdc982ef2cb1e6adc3047ee",
            "texture freeze integrity mismatch"
        );
        let freeze: Value = serde_json::from_slice(&bytes)?;
        ensure!(
            freeze["reference_valid"] == true,
            "invalid texture reference"
        );
        let mut cells = BTreeMap::new();
        let mut anchors = BTreeMap::new();
        for table in freeze["tables"]
            .as_array()
            .context("texture tables missing")?
        {
            let family = table["family"].as_str().context("family missing")?;
            let table_name = table["source_table"].as_str().context("table missing")?;
            for cell in table["cells"].as_array().context("cells missing")? {
                let name = cell["name"].as_str().context("name missing")?;
                let selected = if flow {
                    family == "slat"
                } else {
                    (family == "decoder-fixed" && name == "tex-fields")
                        || name == "guided-texture-coordinate-identity"
                        || name.starts_with("normalization-")
                        || (family == "transition" && name.ends_with("-tex"))
                };
                if !selected {
                    continue;
                }
                let key = id(table_name, name, cell["key"].as_str());
                let mut anchor = cell["anchor"].clone();
                if anchor.is_null() && cell["sources"].is_object() {
                    anchor = cell["sources"][cell["comparison_anchor"]
                        .as_str()
                        .context("texture anchor missing")?]
                    .clone();
                }
                if !anchor.is_null() {
                    anchors.insert(key.clone(), anchor);
                }
                for (metric, ratio) in cell["ratios"].as_object().into_iter().flatten() {
                    if cell["frozen_gating_metrics"][metric] == true {
                        ensure!(
                            ratio.as_f64().context("control ratio missing")? >= 10.0,
                            "weak frozen texture control"
                        );
                    }
                }
                ensure!(
                    cells.insert(key, cell.clone()).is_none(),
                    "duplicate texture cell"
                );
            }
        }
        println!(
            "P1_M4B_FREEZE flow={flow} cells={} minimum_control_ratio={}",
            cells.len(),
            freeze["minimum_gated_control_ratio"]
        );
        Ok(Self {
            package: if flow {
                "P1_M4B_FLOW"
            } else {
                "P1_M4B_MATERIAL"
            },
            cells,
            anchors,
            seen: BTreeSet::new(),
            defects: 0,
        })
    }
}

fn texture_launch_contract(positive: usize, negative: usize, subdivision: usize) -> Result<()> {
    ensure!(
        positive == 12 && negative == 0 && subdivision == 0,
        "texture launch contract defect"
    );
    Ok(())
}

#[test]
fn guided_material_contract_rejects_mutants() -> Result<()> {
    let coordinates = [[0, 1, 3, 5], [0, 7, 11, 13]];
    let logits: Vec<_> = (0..16).map(|i| (i as f32 - 7.0) / 3.0).collect();
    let guide = SubdivisionGuide {
        coordinates: &coordinates,
        logits: &logits,
    };
    guide.validate(&coordinates)?;
    let mut foreign = coordinates;
    foreign.swap(0, 1);
    ensure!(
        guide.validate(&foreign).is_err(),
        "foreign guide mutant survived"
    );
    validate_guide_count(DecoderKind::Texture, 4)?;
    ensure!(
        validate_guide_count(DecoderKind::Texture, 3).is_err(),
        "missing guide mutant survived"
    );
    texture_launch_contract(12, 0, 0)?;
    for mutant in [(11, 0, 0), (12, 1, 0), (12, 0, 1)] {
        ensure!(
            texture_launch_contract(mutant.0, mutant.1, mutant.2).is_err(),
            "launch mutant survived"
        );
    }
    ensure!(
        !DecoderKind::Texture
            .inventory()
            .keys()
            .any(|k| k.contains("to_subdiv")),
        "texture predictor weights present"
    );
    println!(
        "P1_M4B_CONTRACT_CPU PASS foreign_guide=rejected missing_guide=rejected positive_count_mutant=rejected negative_count_mutant=rejected subdivision_launch_mutant=rejected"
    );
    Ok(())
}

#[test]
#[ignore = "requires frozen texture captures; CPU only"]
fn pixal3d_texture_freeze_cpu() -> Result<()> {
    for flow in [true, false] {
        let gate = DecoderGate::texture(flow)?;
        ensure!(
            gate.cells.len() == if flow { 190 } else { 16 },
            "texture subset mismatch"
        );
        for anchor in gate.anchors.values() {
            let path = Path::new(anchor["path"].as_str().context("anchor path missing")?);
            ensure!(path.is_file(), "texture anchor absent: {}", path.display());
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA, published texture checkpoints and frozen captures"]
fn pixal3d_texture_flow_matches_frozen_definition_gpu() -> Result<()> {
    let selected = DecoderGate::texture(true)?;
    let mut gate = Gate {
        package: selected.package,
        cells: selected.cells,
        anchors: selected.anchors,
        seen: BTreeSet::new(),
        defects: 0,
    };
    let model = env_path("FF_PIXAL_MODEL")?;
    let runtime = env_path("FLYINGFISH_RUNTIME_DIR")?;
    for (case, capture, _, core, requested) in SURFACE_CASES {
        let base = env_path(capture)?;
        let input = base.join("tex_slat-0-inputs.safetensors");
        let points = coordinates(&tensor(&input, "noise.coords")?)?;
        let stem = format!(
            "slat_flow_imgshape2tex_dit_1_3B_1024_bf16{}",
            if core.starts_with("mv-") { "_mv" } else { "" }
        );
        let mut flow = Flow::open(
            &Device::new(0)?,
            &model.join("ckpts"),
            &stem,
            &runtime,
            (
                &points,
                if case == "crab1408" {
                    88
                } else {
                    requested / 16
                },
            ),
            &Rc::new(()),
            12_000_000_000,
        )?;
        let mut positive = flow.conditioning(
            &f32_tensor(&input, "cond.global")?,
            &f32_tensor(&input, "cond.proj.features")?,
            &coordinates(&tensor(&input, "cond.proj.coords")?)?,
        )?;
        let physical_base = if case == "crab1408" {
            env_path("FF_PIXAL_TEXTURE_SHAPE_ROBOT_CRAB_1408_REFERENCE")?
        } else {
            base.clone()
        };
        let physical_path = physical_base.join("result.safetensors");
        let physical = f32_tensor(&physical_path, "result.1.0.features")?;
        let shape_coords = coordinates(&tensor(&physical_path, "result.1.0.coords")?)?;
        flow.condition_shape(&mut positive, &physical, &shape_coords)?;
        let mut wrong = shape_coords.clone();
        wrong.rotate_left(1);
        ensure!(
            flow.condition_shape(&mut positive, &physical, &wrong)
                .is_err(),
            "foreign concat mutant survived"
        );
        let actual_core = if case == "crab1408" {
            "single-1408-robot_crab"
        } else {
            core
        };
        let table = format!("floors-slat-{actual_core}-tex-angular-r1.json");
        let coords = tensor(&input, "noise.coords")?;
        gate.score(
            id(&table, "coordinate_alignment", None),
            &coords.shape,
            &flow
                .coordinates
                .iter()
                .flat_map(|p| [0.0, p[0] as f64, p[1] as f64, p[2] as f64])
                .collect::<Vec<_>>(),
        )?;
        println!(
            "P1_M4B_ATTENTION case={case} rows={} heads={} lse_bytes={} quadratic_workspace_bytes=0 route=online_softmax",
            flow.rows,
            flow.spec.num_heads,
            flow.flash.lse.len() * size_of::<f32>()
        );
        flow_cells(
            &mut flow,
            &mut gate,
            FlowCase {
                table: &table,
                fixture: None,
                shape: vec![points.len(), 32],
            },
            &f32_tensor(&input, "noise.features")?,
            &positive,
            None,
        )?;
    }
    gate.finish()
}

fn material_pointwise(g: &mut DecoderGate, model: &Path) -> Result<()> {
    let d = Device::new(0)?;
    let ops = PixalOps::load(&d)?;
    let path = env_path("FF_PIXAL_NORMALIZATION")?;
    let shape = tensor(&path, "physical_shape")?;
    let noise = f32_tensor(&path, "noise")?;
    let mut normalized = d
        .stream
        .clone_htod(&shape.values.iter().map(|&x| x as f32).collect::<Vec<_>>())?;
    let mean = f32_tensor(&path, "shape_mean")?;
    let std = f32_tensor(&path, "shape_std")?;
    channel_transform(&d, &ops, &mut normalized, [&mean, &std], true)?;
    g.score_f32(
        id("m4-geometry-pointwise", "normalization-shape_inverse", None),
        &shape.shape,
        &d.stream.clone_dtoh(&normalized)?,
    )?;
    let mut denorm = d.stream.clone_htod(&noise)?;
    channel_transform(
        &d,
        &ops,
        &mut denorm,
        [
            &f32_tensor(&path, "tex_mean")?,
            &f32_tensor(&path, "tex_std")?,
        ],
        false,
    )?;
    g.score_f32(
        id("m4-geometry-pointwise", "normalization-tex_denorm", None),
        &shape.shape,
        &d.stream.clone_dtoh(&denorm)?,
    )?;
    drop(denorm);
    let noise_device = d.stream.clone_htod(&noise)?;
    let concat = d.stream.alloc_zeros::<f32>(noise.len() * 2)?;
    let kernel = cubin::module(&d.ctx, "q38_common")?.load_function("concat_rows_f32")?;
    unsafe {
        d.stream
            .launch_builder(&kernel)
            .arg(&noise_device)
            .arg(&normalized)
            .arg(&concat)
            .arg(&(shape.shape[0] as i64))
            .arg(&32i32)
            .arg(&32i32)
            .launch(flat(noise.len() * 2))?;
    }
    let actual = d.stream.clone_dtoh(&concat)?;
    let normalized_host = d.stream.clone_dtoh(&normalized)?;
    let cpu: Vec<f32> = noise
        .as_chunks::<32>()
        .0
        .iter()
        .zip(normalized_host.as_chunks::<32>().0.iter())
        .flat_map(|(a, b)| a.iter().chain(b).copied())
        .collect();
    let valid_concat = |values: &[f32]| -> Result<()> {
        ensure!(values == cpu, "row concat defect");
        Ok(())
    };
    valid_concat(&actual)?;
    let reversed: Vec<f32> = normalized_host
        .as_chunks::<32>()
        .0
        .iter()
        .zip(noise.as_chunks::<32>().0.iter())
        .flat_map(|(a, b)| a.iter().chain(b).copied())
        .collect();
    ensure!(
        valid_concat(&reversed).is_err(),
        "reversed halves mutant survived"
    );
    g.score_f32(
        id("m4-geometry-pointwise", "normalization-concat", None),
        &[shape.shape[0], 64],
        &actual,
    )?;
    drop((concat, noise_device, normalized));
    let raw: Vec<f32> = (0..257 * 6)
        .map(|i| ((i * 37 % 103) - 51) as f32 / 13.0)
        .collect();
    let mut material = d.stream.clone_htod(&raw)?;
    channel_transform(&d, &ops, &mut material, [&[0.5; 6], &[0.5; 6]], false)?;
    let expected: Vec<f32> = raw.iter().map(|&v| v * 0.5 + 0.5).collect();
    let validate = |values: &[f32]| -> Result<()> {
        ensure!(values == expected, "material channel/affine defect");
        Ok(())
    };
    validate(&d.stream.clone_dtoh(&material)?)?;
    let mut swapped = expected.clone();
    for row in swapped.as_chunks_mut::<6>().0 {
        row.swap(3, 4);
    }
    ensure!(validate(&swapped).is_err(), "PBR channel mutant survived");
    let clipped: Vec<_> = expected.iter().map(|&x| x.clamp(0.0, 1.0)).collect();
    ensure!(
        validate(&clipped).is_err(),
        "material clamp mutant survived"
    );
    println!(
        "P1_M4B_POINTWISE_CONTRACT PASS reversed_halves=rejected channel_order=rejected clamp=rejected"
    );
    let config: Value = serde_json::from_slice(&std::fs::read(model.join("pipeline.json"))?)?;
    let norm = &config["args"]["tex_slat_normalization"];
    let mean: Vec<f32> = serde_json::from_value(norm["mean"].clone())?;
    let std: Vec<f32> = serde_json::from_value(norm["std"].clone())?;
    for (fixture, capture) in [
        ("cottage", "FF_PIXAL_PIPELINE_COTTAGE_1536_REFERENCE"),
        ("robot_crab", "FF_PIXAL_PIPELINE_ROBOT_CRAB_1408_REFERENCE"),
        ("mv4", "FF_PIXAL_PIPELINE_MULTIVIEW_1024_REFERENCE"),
    ] {
        let input = env_path(capture)?.join("tex_slat-0-outputs.safetensors");
        let host = tensor(&input, "samples.features")?;
        let mut values = d
            .stream
            .clone_htod(&host.values.iter().map(|&v| v as f32).collect::<Vec<_>>())?;
        channel_transform(&d, &ops, &mut values, [&mean, &std], false)?;
        g.score_f32(
            id(
                "floors-transition-published.json",
                &format!("{fixture}-tex"),
                None,
            ),
            &host.shape,
            &d.stream.clone_dtoh(&values)?,
        )?;
    }
    Ok(())
}

fn material_fixed(
    g: &mut DecoderGate,
    decoder: &PixalDecoder,
    case: (&str, &str, &str),
) -> Result<()> {
    let (case, capture, table) = case;
    let capture = if case == "crab1408" {
        "FF_PIXAL_TEXTURE_SHAPE_ROBOT_CRAB_1408_REFERENCE"
    } else {
        capture
    };
    let base = env_path(capture)?;
    let input = base.join("result.safetensors");
    let coords = decoder_coordinates(&input, "result.1.1.coords")?;
    let latent = f32_tensor(&input, "result.1.1.features")?;
    let topology = base.join("raw-geometry-material.safetensors");
    let mut stored = Vec::new();
    for stage in 0..4 {
        stored.push(SparseDecoderOutput {
            coordinates: decoder_coordinates(&topology, &format!("subdivisions.{stage}.coords"))?,
            features: f32_tensor(&topology, &format!("subdivisions.{stage}.features"))?,
            channels: 8,
        });
    }
    let guides: Vec<_> = stored
        .iter()
        .map(|s| SubdivisionGuide {
            coordinates: &s.coordinates,
            logits: &s.features,
        })
        .collect();
    let before = decoder.subdivision_launches.get();
    let (sites, features) = decoder.sparse_decode(
        coords,
        &latent,
        &guides,
        |plan, (parents, predicted), (next, _)| {
            ensure!(predicted.is_empty(), "texture computed subdivision logits");
            surface_count(
                case,
                "texture-fixed",
                plan,
                [parents.coordinates().len(), next.coordinates().len()],
            )?;
            Ok(())
        },
    )?;
    let output = decoder.output_head(&sites, features)?;
    let actual = decoder.device.stream.clone_dtoh(&output)?;
    let expected_coords = decoder_coordinates(
        &base.join("tex_slat_decoder-fields.safetensors"),
        "output.coords",
    )?;
    ensure!(
        sites.coordinates() == expected_coords,
        "fixed texture coordinate mismatch"
    );
    g.score_f32(
        id(table, "tex-fields", None),
        &[sites.coordinates().len(), 6],
        &actual,
    )?;
    texture_launch_contract(12, 0, decoder.subdivision_launches.get() - before)?;
    ensure!(
        texture_launch_contract(12, 0, 1).is_err(),
        "texture subdivision mutant survived"
    );
    println!(
        "P1_M4B_MATERIAL_FIXED case={case} rows={} subdivision_launches=0",
        sites.coordinates().len()
    );
    Ok(())
}

fn material_generated(
    g: &mut DecoderGate,
    shape: &PixalDecoder,
    texture: &PixalDecoder,
    case: (&str, &str),
) -> Result<()> {
    let (case, capture) = case;
    let capture = if case == "crab1408" {
        "FF_PIXAL_TEXTURE_SHAPE_ROBOT_CRAB_1408_REFERENCE"
    } else {
        capture
    };
    let input = env_path(capture)?.join("result.safetensors");
    let coords = decoder_coordinates(&input, "result.1.0.coords")?;
    let latent = f32_tensor(&input, "result.1.0.features")?;
    let (shape_output, guides) = shape.decode(coords.clone(), &latent, &[])?;
    let expected = shape_output.coordinates;
    drop(shape_output.features);
    let latent = f32_tensor(&input, "result.1.1.features")?;
    ensure!(
        decoder_coordinates(&input, "result.1.1.coords")? == coords,
        "shape/texture latent identity mismatch"
    );
    let borrowed: Vec<_> = guides
        .iter()
        .map(|s| SubdivisionGuide {
            coordinates: &s.coordinates,
            logits: &s.features,
        })
        .collect();
    let mut tested = 0;
    let mut mismatches = 0;
    let before = texture.subdivision_launches.get();
    let (sites, features) = texture.sparse_decode(
        coords,
        &latent,
        &borrowed,
        |plan @ [stage, _, _], (parents, predicted), (next, _)| {
            ensure!(predicted.is_empty(), "texture predicted subdivision");
            let guide = &guides[stage];
            ensure!(
                parents.coordinates() == guide.coordinates,
                "generated parent identity mismatch"
            );
            let mask: Vec<[bool; 8]> = guide
                .features
                .as_chunks::<8>()
                .0
                .iter()
                .map(|r| r.map(|x| x > 0.0))
                .collect();
            let (expected, _) = parents.subdivide(&mask, usize::MAX)?;
            tested += expected.coordinates().len();
            mismatches += expected
                .coordinates()
                .iter()
                .zip(next.coordinates())
                .filter(|(a, b)| a != b)
                .count()
                + expected
                    .coordinates()
                    .len()
                    .abs_diff(next.coordinates().len());
            surface_count(
                case,
                "texture-generated",
                plan,
                [parents.coordinates().len(), next.coordinates().len()],
            )?;
            Ok(())
        },
    )?;
    drop(features);
    tested += expected.len();
    mismatches += expected
        .iter()
        .zip(sites.coordinates())
        .filter(|(a, b)| a != b)
        .count()
        + expected.len().abs_diff(sites.coordinates().len());
    texture_launch_contract(12, 0, texture.subdivision_launches.get() - before)?;
    let core = SURFACE_CASES
        .iter()
        .find(|c| c.0 == case)
        .context("unknown material case")?
        .3;
    g.exact_count(
        id(
            &format!("m4-own-branch-contract-{core}"),
            "guided-texture-coordinate-identity",
            None,
        ),
        tested,
        mismatches,
    )
}

#[test]
#[ignore = "requires CUDA, published material checkpoints and frozen captures"]
fn pixal3d_material_matches_frozen_definition_gpu() -> Result<()> {
    let mut g = DecoderGate::texture(false)?;
    let model = env_path("FF_PIXAL_MODEL")?;
    let runtime = env_path("FLYINGFISH_RUNTIME_DIR")?;
    material_pointwise(&mut g, &model)?;
    let shape = PixalDecoder::open(
        &Device::new(0)?,
        &model,
        DecoderKind::Shape,
        &runtime,
        22_000_000_000,
    )?;
    let texture = PixalDecoder::open(
        &Device::new(0)?,
        &model,
        DecoderKind::Texture,
        &runtime,
        22_000_000_000,
    )?;
    for (case, capture, table, _, _) in SURFACE_CASES {
        material_fixed(&mut g, &texture, (case, capture, table))?;
        material_generated(&mut g, &shape, &texture, (case, capture))?;
    }
    g.finish()
}

fn indexed_projection(
    device: &Device,
    input: u64,
    output: &CudaSlice<f32>,
    camera: &CudaSlice<f32>,
    coordinates: &CudaSlice<i32>,
    geometry: [u32; 6],
) -> Result<()> {
    let [side, height, width, channels, output_channels, offset] = geometry;
    let rows = u32::try_from(coordinates.len() / 3)?;
    let kernel =
        cubin::module(&device.ctx, "vision_ops")?.load_function("project_bilinear_indexed_f32")?;
    for first in (0..rows).step_by(8191) {
        let count = (rows - first).min(8191);
        unsafe {
            device
                .stream
                .launch_builder(&kernel)
                .arg(&input)
                .arg(output)
                .arg(camera)
                .arg(coordinates)
                .arg(&side)
                .arg(&height)
                .arg(&width)
                .arg(&channels)
                .arg(&output_channels)
                .arg(&offset)
                .arg(&u64::from(first))
                .arg(&count)
                .arg(&0u32)
                .arg(&1.0f32)
                .launch(grid(
                    (u64::from(count) * u64::from(channels))
                        .div_ceil(256)
                        .min(65535) as usize,
                    256,
                ))?;
        }
    }
    Ok(())
}
fn projection_features(
    device: &Device,
    source: &Path,
    output: &CudaSlice<f32>,
    camera: &CudaSlice<f32>,
    coords: &CudaSlice<i32>,
    side: u32,
) -> Result<()> {
    let s = &device.stream;
    let hidden = f32_tensor(source, "dino_final_block")?;
    ensure!(hidden.len() == 4101 * 1024, "projection DINO input shape");
    let input = s.clone_htod(&hidden)?;
    let normalized = s.alloc_zeros::<f32>(hidden.len())?;
    let common = cubin::module(&device.ctx, "q38_common")?;
    let norm = common.load_function("q38_layer_norm_f32")?;
    unsafe {
        s.launch_builder(&norm)
            .arg(&input)
            .arg(&0u64)
            .arg(&0u64)
            .arg(&normalized)
            .arg(&4101u32)
            .arg(&1u32)
            .arg(&1024u32)
            .arg(&1024u64)
            .arg(&1024u64)
            .arg(&1u64)
            .arg(&1024u64)
            .arg(&1024u64)
            .arg(&1u64)
            .arg(&1e-5f32)
            .launch(grid(4101, 256))?;
    }
    indexed_projection(
        device,
        ptr(&normalized, device) + 5 * 1024 * 4,
        output,
        camera,
        coords,
        [side, 64, 64, 1024, 2048, 0],
    )?;
    let checkpoint = MappedCheckpoint::open_component(
        source.parent().context("feature parent")?,
        source
            .file_stem()
            .and_then(|x| x.to_str())
            .context("feature stem")?,
    )?;
    let tensors = checkpoint.component_tensors()?;
    let naf = tensors.get("naf_output").context("NAF features missing")?;
    ensure!(
        naf.dtype == "F32"
            && naf.shape.len() == 3
            && naf.shape[0] == 1024
            && naf.shape[1] == naf.shape[2],
        "projection NAF input shape"
    );
    let extent = naf.shape[1];
    let plane = extent * extent;
    let transpose = common.load_function("transpose_f32")?;
    for channel in (0..1024).step_by(32) {
        let values: Vec<_> = naf.data[channel * plane * 4..(channel + 32) * plane * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect();
        let chw = s.clone_htod(&values)?;
        let hwc = s.alloc_zeros::<f32>(values.len())?;
        unsafe {
            s.launch_builder(&transpose)
                .arg(&chw)
                .arg(&hwc)
                .arg(&32i64)
                .arg(&(plane as i64))
                .launch(flat(values.len()))?;
        }
        indexed_projection(
            device,
            ptr(&hwc, device),
            output,
            camera,
            coords,
            [
                side,
                extent as u32,
                extent as u32,
                32,
                2048,
                (1024 + channel) as u32,
            ],
        )?;
        s.synchronize()?;
    }
    Ok(())
}
#[test]
#[ignore = "requires CUDA and frozen projection captures"]
fn pixal3d_indexed_projection_gpu() -> Result<()> {
    let freeze_path = env_path("FF_PIXAL_COMPOSITION_FREEZE")?;
    let bytes = std::fs::read(&freeze_path)?;
    ensure!(
        format!("{:x}", Sha256::digest(&bytes))
            == "301489b487d9ee4fccbae6dac7764612fd70807535184731bef92d79c490a6cf",
        "projection freeze integrity"
    );
    let freeze: Value = serde_json::from_slice(&bytes)?;
    let root = freeze_path.parent().context("freeze parent")?;
    let project = env_path("FF_PIXAL_REFERENCE")?;
    let synthetic: Value = serde_json::from_slice(&std::fs::read(
        root.join("projection-synthetic-cpu/metadata.json"),
    )?)?;
    let real: Value = serde_json::from_slice(&std::fs::read(
        root.join("projection-real-cpu/metadata.json"),
    )?)?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let module = cubin::module(&device.ctx, "vision_ops")?;
    let focal = module.load_function("perspective_focal_f32")?;
    let cells = freeze["projection"]["cells"]
        .as_array()
        .context("projection cells")?;
    ensure!(cells.len() == 33, "projection coverage");
    let mut defects = 0;
    let mut seen = BTreeSet::new();
    for cell in cells {
        let name = cell["name"].as_str().context("cell name")?;
        ensure!(seen.insert(name), "duplicate projection cell");
        let is_synthetic = cell["kind"] == "synthetic";
        let metadata = if is_synthetic { &synthetic } else { &real };
        let record = metadata["records"]
            .as_array()
            .context("projection metadata")?
            .iter()
            .find(|r| r["name"] == name)
            .context("projection record")?;
        let side = u32::try_from(record["grid"].as_u64().context("projection grid")?)?;
        let fixture = record["fixture"].as_str().context("projection fixture")?;
        let camera: Value = serde_json::from_slice(&std::fs::read(
            project.join("fixtures/pixal3d").join(format!(
                "{}-camera.json",
                if fixture == "near" {
                    "cottage"
                } else {
                    fixture
                }
            )),
        )?)?;
        let mut parameters: Vec<f32> =
            serde_json::from_value::<Vec<Vec<f32>>>(camera["world_to_camera"].clone())?
                .into_iter()
                .take(3)
                .flatten()
                .collect();
        if fixture == "near" {
            parameters[11] = -0.125;
        }
        parameters.extend([
            camera["camera_angle_x"].as_f64().context("fov")? as f32,
            camera["mesh_scale"].as_f64().context("scale")? as f32,
            1024.0,
        ]);
        ensure!(parameters.len() == 15, "camera extent");
        let camera = s.clone_htod(&parameters)?;
        unsafe {
            s.launch_builder(&focal).arg(&camera).launch(grid(1, 1))?;
        }
        let path = Path::new(
            cell["sources"]["cpu"]
                .as_str()
                .context("projection source")?,
        );
        let coordinates = coordinates(&tensor(path, "coords")?)?;
        ensure!(
            coordinates
                .iter()
                .flatten()
                .all(|&v| v >= 0 && v < side as i32),
            "projection coordinate bound"
        );
        let coords = s.clone_htod(coordinates.as_flattened())?;
        let channels = if is_synthetic { 17 } else { 2048 };
        let count = coordinates.len() * channels;
        let mut output = s.alloc_zeros::<f32>(count + 64)?;
        s.memcpy_htod(&[12345.25f32; 64], &mut output.slice_mut(count..))?;
        let synthetic_input = if is_synthetic {
            let mut data = Vec::with_capacity(31 * 37 * 17);
            for y in 0..31 {
                for x in 0..37 {
                    for c in 0..17 {
                        data.push(
                            ((y * 7 + x * 11 + c * 3) % 19 - 9) as f32 / 16.0
                                + ((y * 13 + x * 5 + c * 7) % 23 - 11) as f32 / 32.0,
                        );
                    }
                }
            }
            let input = s.clone_htod(&data)?;
            indexed_projection(
                &device,
                ptr(&input, &device),
                &output,
                &camera,
                &coords,
                [side, 31, 37, 17, 17, 0],
            )?;
            Some(input)
        } else {
            projection_features(
                &device,
                Path::new(
                    record["sources"]["r0a"]
                        .as_str()
                        .context("feature source")?,
                ),
                &output,
                &camera,
                &coords,
                side,
            )?;
            None
        };
        s.synchronize()?;
        ensure!(
            s.clone_dtoh(&output.slice(count..))? == [12345.25f32; 64],
            "projection canary"
        );
        let actual: Vec<f64> = s
            .clone_dtoh(&output.slice(..count))?
            .into_iter()
            .map(f64::from)
            .collect();
        let reference = tensor(path, if is_synthetic { "anchor" } else { "r0a" })?;
        let measured = metrics(&actual, &reference.values)?;
        let mut pass = true;
        for metric in ["max_abs", "rmse"] {
            let tau = cell["tau"][metric].as_f64().context("projection tau")?;
            if measured[metric] > tau {
                pass = false;
                defects += 1;
            }
            println!(
                "P1_M4C_PROJECTION_CELL {} name={name} metric={metric} value={} tau={tau}",
                if measured[metric] <= tau {
                    "PASS"
                } else {
                    "DEFECT"
                },
                measured[metric]
            );
        }
        let control = if let Some(input) = synthetic_input {
            let swapped: Vec<_> = coordinates.iter().map(|p| [p[2], p[1], p[0]]).collect();
            let coords = s.clone_htod(swapped.as_flattened())?;
            indexed_projection(
                &device,
                ptr(&input, &device),
                &output,
                &camera,
                &coords,
                [side, 31, 37, 17, 17, 0],
            )?;
            s.clone_dtoh(&output.slice(..count))?
                .into_iter()
                .map(f64::from)
                .collect::<Vec<_>>()
        } else {
            let mut wrong = actual.clone();
            wrong.rotate_right(channels);
            wrong
        };
        let wrong = metrics(&control, &reference.values)?;
        for metric in ["max_abs", "rmse"] {
            let ratio = wrong[metric] / cell["tau"][metric].as_f64().context("control tau")?;
            ensure!(
                ratio >= 10.0,
                "projection control weak: {name} {metric} {ratio}"
            );
            println!("P1_M4C_PROJECTION_CONTROL PASS name={name} metric={metric} ratio={ratio}");
        }
        println!(
            "P1_M4C_PROJECTION_ROWS name={name} rows={} grid={side} indexed_output_bytes={} dense_output_bytes={} coordinate_bytes={} pass={pass}",
            coordinates.len(),
            count * 4,
            u64::from(side).pow(3) * channels as u64 * 4,
            coordinates.len() * 12
        );
    }
    println!(
        "P1_M4C_PROJECTION_GATE {} cells={} metrics={} defects={defects}",
        if defects == 0 { "PASS" } else { "DEFECT" },
        seen.len(),
        seen.len() * 2
    );
    ensure!(defects == 0, "indexed projection candidate defects");
    Ok(())
}

#[test]
#[ignore = "requires CUDA; conditioning stream, context and capacity controls"]
fn pixal3d_device_handoff_gpu() -> Result<()> {
    use std::io::Write;
    if let Ok(case) = std::env::var("FF_PIXAL_HANDOFF_CHILD") {
        ensure!(
            matches!(case.as_str(), "copy_nan" | "cast_nan" | "cast_overflow"),
            "invalid handoff control"
        );
        let device = Device::new(0)?;
        let ops = PixalOps::load(&device)?;
        let mut values = vec![1.0f32; 257];
        values[128] = if case == "cast_overflow" {
            f32::MAX
        } else {
            f32::NAN
        };
        let input = device.stream.clone_htod(&values)?;
        if case == "copy_nan" {
            let output = device.stream.alloc_zeros::<f32>(257)?;
            finite_copy(&device, &ops.copy_finite_f32, &input, &output)?;
            std::mem::forget(output);
        } else {
            let output = device.stream.alloc_zeros::<bf16>(257)?;
            let kernel = cubin::module(&device.ctx, "vision_ops")?
                .load_function("vision_downcast_f32_to_bf16_checked")?;
            unsafe {
                device
                    .stream
                    .launch_builder(&kernel)
                    .arg(&input)
                    .arg(&output)
                    .arg(&257u32)
                    .launch(flat(257))?;
            }
            std::mem::forget(output);
        }
        let error = device
            .stream
            .synchronize()
            .expect_err("invalid handoff value did not trap");
        ensure!(
            matches!(
                error.0,
                cudarc::driver::sys::CUresult::CUDA_ERROR_ILLEGAL_INSTRUCTION
                    | cudarc::driver::sys::CUresult::CUDA_ERROR_LAUNCH_FAILED
            ),
            "unexpected handoff failure: {error:?}"
        );
        println!("P1_M4C_HANDOFF_TRAP PASS case={case}");
        std::io::stdout().flush()?;
        std::process::exit(0);
    }
    for case in ["copy_nan", "cast_nan", "cast_overflow"] {
        let result = std::process::Command::new(std::env::current_exe()?)
            .args([
                "backend::cuda::pixal3d::tests::pixal3d_device_handoff_gpu",
                "--exact",
                "--include-ignored",
                "--test-threads=1",
                "--nocapture",
            ])
            .env("FF_PIXAL_HANDOFF_CHILD", case)
            .output()?;
        let output = String::from_utf8_lossy(&result.stdout);
        ensure!(
            result.status.success()
                && output.contains(&format!("P1_M4C_HANDOFF_TRAP PASS case={case}")),
            "handoff control {case} failed: {output} {}",
            String::from_utf8_lossy(&result.stderr)
        );
        print!("{output}");
    }
    let device = Device::new(0)?;
    let ops = PixalOps::load(&device)?;
    let producer = device.ctx.new_stream()?;
    let mut source = producer.alloc_zeros::<f32>(257)?;
    producer.synchronize()?;
    let mut values: Vec<f32> = (0..257)
        .map(|i| ((i * 37 % 97) + 1) as f32 / 97.0)
        .collect();
    values[..6].copy_from_slice(
        &[
            0x3f807fff, 0x3f808000, 0x3f808001, 0x3f817fff, 0x3f818000, 0x3f818001,
        ]
        .map(f32::from_bits),
    );
    let stale = device.stream.alloc_zeros::<f32>(257)?;
    let copy = cubin::module(&device.ctx, "q38_common")?.load_function("copy_finite_f32")?;
    let source_ptr = source.device_ptr(&producer).0;
    let stale_ptr = ptr(&stale, &device);
    unsafe {
        device
            .stream
            .launch_builder(&copy)
            .arg(&source_ptr)
            .arg(&stale_ptr)
            .arg(&257u64)
            .launch(flat(257))?;
    }
    let release = device.stream.record_event(Some(
        cudarc::driver::sys::CUevent_flags::CU_EVENT_DISABLE_TIMING,
    ))?;
    producer.wait(&release)?;
    producer.memcpy_htod(&values, &mut source)?;
    let output = device.stream.alloc_zeros::<f32>(257)?;
    finite_copy(&device, &ops.copy_finite_f32, &source, &output)?;
    drop(source);
    drop(producer);
    ensure!(
        device.stream.clone_dtoh(&output)? == values,
        "producer handoff differs"
    );
    let stale_values = device.stream.clone_dtoh(&stale)?;
    ensure!(
        stale_values.iter().all(|&v| v == 0.0) && stale_values != values,
        "missing-dependency control did not expose stale contents"
    );
    let cast = cubin::module(&device.ctx, "vision_ops")?
        .load_function("vision_downcast_f32_to_bf16_checked")?;
    let cast_output = device.stream.alloc_zeros::<bf16>(257)?;
    unsafe {
        device
            .stream
            .launch_builder(&cast)
            .arg(&output)
            .arg(&cast_output)
            .arg(&257u32)
            .launch(flat(257))?;
    }
    ensure!(
        device.stream.clone_dtoh(&cast_output)?
            == values
                .iter()
                .copied()
                .map(bf16::from_f32)
                .collect::<Vec<_>>(),
        "device conditioning BF16 rounding differs"
    );
    ensure!(
        values
            .iter()
            .any(|&value| bf16::from_f32(value) != bf16::from_bits((value.to_bits() >> 16) as u16)),
        "truncation control did not discriminate"
    );
    let ordinal = cudarc::driver::result::device::get(0)?;
    let mut context = std::ptr::null_mut();
    let foreign = unsafe {
        cudarc::driver::sys::cuCtxCreate_v4(&mut context, std::ptr::null_mut(), 0, ordinal)
            .result()?;
        match cudarc::driver::CudaContext::from_raw_context(0, ordinal, context) {
            Ok(context) => context,
            Err(error) => {
                cudarc::driver::sys::cuCtxDestroy_v2(context).result()?;
                return Err(error.into());
            }
        }
    };
    let other_stream = foreign.new_stream()?;
    let other = other_stream.alloc_zeros::<f32>(257)?;
    ensure!(
        wait_input(&device, &other).is_err(),
        "foreign context accepted"
    );
    drop(other);
    drop(other_stream);
    drop(foreign);
    device.ctx.bind_to_thread()?;
    let (free, _) = device.ctx.mem_get_info()?;
    let used = device.memory_used()?;
    let needed = 257 * size_of::<f32>();
    ensure!(
        device
            .workspace_budget(free, used, needed - 1, needed)
            .is_err(),
        "undersized live-set budget accepted"
    );
    ensure!(
        device
            .workspace_budget(free, used, needed - 1, needed - 4)
            .is_ok(),
        "one-word omission control did not discriminate"
    );
    let growth = device.stream.alloc_zeros::<u8>(64 << 20)?;
    let (free_after, _) = device.ctx.mem_get_info()?;
    let used_after = device.memory_used()?;
    ensure!(
        device.workspace_budget(free, used, 1, 0).is_err(),
        "allocation growth above the limit accepted"
    );
    ensure!(
        device.workspace_budget(free, used, free, 0).is_ok(),
        "allocation growth inside the limit rejected"
    );
    drop(growth);
    println!(
        "P1_M4C_HANDOFF PASS values=257 cast_bit_exact=true producer_lifetime=true foreign_context_rejected=true stale_read_mutant=257 capacity_omission_bytes=4 timing=false pool_delta={} used_growth={}",
        free.saturating_sub(free_after),
        used_after.saturating_sub(used)
    );
    Ok(())
}

#[test]
#[ignore = "requires CUDA and frozen normalization captures"]
fn pixal3d_composed_normalization_gpu() -> Result<()> {
    let path = env_path("FF_PIXAL_COMPOSITION_FREEZE")?;
    let bytes = std::fs::read(path)?;
    ensure!(
        format!("{:x}", Sha256::digest(&bytes))
            == "301489b487d9ee4fccbae6dac7764612fd70807535184731bef92d79c490a6cf",
        "M4c freeze integrity"
    );
    let freeze: Value = serde_json::from_slice(&bytes)?;
    let cells = freeze["normalization"]
        .as_array()
        .context("normalization cells")?;
    ensure!(cells.len() == 18, "normalization coverage");
    let device = Device::new(0)?;
    let ops = PixalOps::load(&device)?;
    let mut defects = 0;
    for cell in cells {
        let name = cell["name"].as_str().context("normalization name")?;
        let path = Path::new(cell["path"].as_str().context("normalization path")?);
        let input = f32_tensor(path, "normalized")?;
        let mean = f32_tensor(path, "mean")?;
        let std = f32_tensor(path, "std")?;
        let reference = tensor(path, "physical")?;
        let mut output = device.stream.clone_htod(&input)?;
        channel_transform(&device, &ops, &mut output, [&mean, &std], false)?;
        let observed: Vec<_> = device
            .stream
            .clone_dtoh(&output)?
            .into_iter()
            .map(f64::from)
            .collect();
        let distance = metrics(&observed, &reference.values)?;
        for metric in ["max_abs", "rmse"] {
            let tau = cell["tau"][metric].as_f64().context("normalization tau")?;
            let pass = distance[metric] <= tau;
            defects += usize::from(!pass);
            println!(
                "P1_M4C_NORMALIZATION_CELL {} name={name} metric={metric} value={} tau={tau}",
                if pass { "PASS" } else { "DEFECT" },
                distance[metric]
            );
        }
        channel_transform(&device, &ops, &mut output, [&mean, &std], false)?;
        let doubled: Vec<_> = device
            .stream
            .clone_dtoh(&output)?
            .into_iter()
            .map(f64::from)
            .collect();
        for (control, values) in [
            (
                "omitted",
                input.into_iter().map(f64::from).collect::<Vec<_>>(),
            ),
            ("doubled", doubled),
        ] {
            let distance = metrics(&values, &reference.values)?;
            for metric in ["max_abs", "rmse"] {
                let ratio = distance[metric]
                    / cell["tau"][metric]
                        .as_f64()
                        .context("normalization control tau")?;
                ensure!(
                    ratio >= 10.0,
                    "normalization control weak {name} {control} {metric}"
                );
                println!(
                    "P1_M4C_NORMALIZATION_CONTROL PASS name={name} control={control} metric={metric} ratio={ratio}"
                );
            }
        }
    }
    println!(
        "P1_M4C_NORMALIZATION {} cells=18 metrics=36 controls=36 defects={defects}",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "normalization defects");
    Ok(())
}

#[test]
fn coordinate_noise_preserves_batch_axes_and_channel_layout() -> Result<()> {
    let shape = [2usize, 3, 5, 7, 11];
    let values: Vec<_> = (0..shape.iter().product()).map(|i| i as f32).collect();
    let field = CoordinateNoise {
        values: &values,
        shape,
        batch: 1,
    };
    let coordinates = [[2, 1, 6], [0, 4, 1], [1, 3, 0]];
    let rows = field.gather(&coordinates, 11, false)?;
    let columns = field.gather(&coordinates, 11, true)?;
    for (row, [x, y, z]) in coordinates.into_iter().enumerate() {
        for channel in 0..11 {
            let expected =
                ((((3 + x as usize) * 5 + y as usize) * 7 + z as usize) * 11 + channel) as f32;
            assert_eq!(rows[row * 11 + channel], expected);
            assert_eq!(columns[channel * coordinates.len() + row], expected);
        }
    }
    let wrong_batch = CoordinateNoise { batch: 0, ..field };
    assert_ne!(wrong_batch.gather(&coordinates, 11, false)?, rows);
    assert_ne!(columns, rows);
    assert!(field.gather(&[[3, 0, 0]], 11, false).is_err());
    assert!(field.gather(&[[-1, 0, 0]], 11, false).is_err());
    assert!(field.gather(&coordinates, 10, false).is_err());
    Ok(())
}

#[test]
#[ignore = "requires frozen coordinate noise fixtures; CPU only"]
fn pixal3d_coordinate_noise_fixture_cpu() -> Result<()> {
    let bytes = std::fs::read(env_path("FF_PIXAL_COMPOSITION_FREEZE")?)?;
    ensure!(
        format!("{:x}", Sha256::digest(&bytes))
            == "301489b487d9ee4fccbae6dac7764612fd70807535184731bef92d79c490a6cf",
        "M4c freeze integrity"
    );
    let freeze: Value = serde_json::from_slice(&bytes)?;
    let cells = freeze["noise"].as_array().context("noise cells")?;
    let root = env_path("FF_PIXAL_COORDINATE_NOISE_ROOT")?;
    let mut scored = 0;
    for stage in ["ss", "lr", "hr", "tex"] {
        let data = tensor(&root.join(format!("{stage}.safetensors")), "noise")?;
        let shape: [usize; 5] = data
            .shape
            .try_into()
            .map_err(|_| anyhow::anyhow!("noise field rank"))?;
        let values: Vec<_> = data.values.into_iter().map(|v| v as f32).collect();
        let field = CoordinateNoise {
            values: &values,
            shape,
            batch: 0,
        };
        for cell in cells.iter().filter(|cell| cell["stage"] == stage) {
            let source = Path::new(cell["source"].as_str().context("noise source")?);
            let dense = stage == "ss";
            let coordinates = if dense {
                (0..16usize.pow(3))
                    .map(|i| [(i / 256) as i32, ((i / 16) % 16) as i32, (i % 16) as i32])
                    .collect::<Vec<_>>()
            } else {
                coordinates(&tensor(source, "noise.coords")?)?
            };
            let expected = f32_tensor(source, if dense { "noise" } else { "noise.features" })?;
            let actual = field.gather(&coordinates, shape[4], dense)?;
            ensure!(
                actual == expected,
                "coordinate noise mismatch {} {stage}",
                cell["case"]
            );
            let swapped: Vec<_> = coordinates.iter().map(|p| [p[2], p[1], p[0]]).collect();
            let wrong = field.gather(&swapped, shape[4], dense)?;
            let flips = wrong.iter().zip(&expected).filter(|(a, b)| a != b).count();
            ensure!(
                flips > 0
                    && flips as u64
                        == cell["axis_swap_control_changed_components"]
                            .as_u64()
                            .context("noise control count")?,
                "noise axis control mismatch"
            );
            println!(
                "P1_M4C_NOISE_CELL PASS case={} stage={stage} values={} axis_control_flips={flips}",
                cell["case"],
                actual.len()
            );
            scored += 1;
        }
    }
    ensure!(scored == 24, "noise fixture coverage");
    println!("P1_M4C_NOISE PASS cells={scored} axis_controls={scored} exact=true CPU_only=true");
    Ok(())
}

#[test]
fn generation_rejects_extra_decoder_passes_and_forward_branches() -> Result<()> {
    let mut spec: FlowSpec = serde_json::from_value(serde_json::json!({
        "resolution":16,"in_channels":8,"out_channels":8,"model_channels":1536,
        "cond_channels":1024,"num_blocks":30,"num_heads":12,"mlp_ratio":5.333333333333333,
        "pe_mode":"rope","share_mod":true,"qk_rms_norm":true,"qk_rms_norm_cross":true,
        "image_attn_mode":"proj","dtype":"bfloat16","proj_in_channels":null
    }))?;
    for (channels, negative) in [(8, 10), (32, 9), (64, 0)] {
        spec.in_channels = channels;
        flow_call_contract(&spec, [12, negative])?;
        assert!(flow_call_contract(&spec, [11, negative]).is_err());
        assert!(flow_call_contract(&spec, [12, negative + 1]).is_err());
    }
    spec.out_channels = 32;
    ensure!(
        Work::<bf16>::planned_bytes(43632, &spec, 5)? == 3_010_590_144,
        "published texture work count"
    );
    ensure!(
        Work::<bf16>::planned_bytes(usize::MAX, &spec, 5).is_err(),
        "work count overflow accepted"
    );
    spec.model_channels = 2112;
    spec.mlp_ratio = 4.0;
    assert_eq!(Work::<f16>::planned_bytes(1, &spec, 2917)?, 49_399_684);
    assert_eq!(
        Work::<f16>::planned_bytes(1, &spec, 2917)? - 24_642_816,
        24_756_868
    );
    assert!(Work::<f16>::planned_bytes(usize::MAX, &spec, 2917).is_err());
    ensure!(
        F32Attention::required_bytes([12, 43632, 5, 128, 128])? == 847_872,
        "cross attention tile count"
    );
    decoder_pass_contract(1)?;
    assert!(decoder_pass_contract(0).is_err());
    assert!(decoder_pass_contract(2).is_err());
    Ok(())
}

fn generation_capture(
    path: &Path,
    coordinates: &[[i32; 3]],
    values: &[f32],
    shape: Vec<usize>,
) -> Result<()> {
    use safetensors::tensor::TensorView;
    ensure!(!path.exists(), "generation capture already exists");
    let points: Vec<u8> = coordinates
        .iter()
        .flat_map(|p| [0, p[0], p[1], p[2]])
        .flat_map(i32::to_le_bytes)
        .collect();
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    safetensors::serialize_to_file(
        [
            (
                "coordinates",
                TensorView::new(Dtype::I32, vec![coordinates.len(), 4], &points)?,
            ),
            ("features", TensorView::new(Dtype::F32, shape, &bytes)?),
        ],
        None,
        path,
    )?;
    Ok(())
}

fn generation_measurement(
    case: &Value,
    stage: usize,
    coordinates: &[[i32; 3]],
    actual: &[f32],
    freeze: &Value,
) -> Result<()> {
    if stage == 0 {
        let source = Path::new(case["capture"].as_str().context("chain capture")?)
            .join("sparse_structure-0-outputs.safetensors");
        let expected = tensor(&source, "samples")?;
        let distance = metrics(
            &actual.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
            &expected.values,
        )?;
        println!(
            "P1_M4C_CHAIN_MEASUREMENT case={} stage=SS rows={} max_abs={} rmse={} gating=false",
            case["case"],
            coordinates.len(),
            distance["max_abs"],
            distance["rmse"]
        );
        return Ok(());
    }
    let name = format!(
        "{}-{}",
        case["case"].as_str().context("case name")?,
        ["SS", "LR", "HR", "texture"][stage]
    );
    let cell = freeze["normalization"]
        .as_array()
        .context("normalization cells")?
        .iter()
        .find(|c| c["name"] == name)
        .context("chain normalization capture")?;
    let path = Path::new(cell["path"].as_str().context("normalization path")?);
    let expected_coordinates = decoder_coordinates(path, "coords")?;
    let expected = f32_tensor(path, "physical")?;
    let sites = SparseSites::new(expected_coordinates)?;
    let mut common = 0;
    let mut got = Vec::new();
    let mut want = Vec::new();
    for (row, p) in coordinates.iter().enumerate() {
        if let Some(index) = sites.row([0, p[0], p[1], p[2]]) {
            common += 1;
            for channel in 0..32 {
                got.push(actual[row * 32 + channel]);
                want.push(expected[index as usize * 32 + channel]);
            }
        }
    }
    let (maximum, common_rmse) = if common == 0 {
        (0.0, f64::NAN)
    } else {
        crate::verify::max_abs_rmse(&format!("pixal3d.chain.{name}"), &got, &want)?
    };
    let union = coordinates.len() + sites.coordinates().len() - common;
    println!(
        "P1_M4C_CHAIN_MEASUREMENT name={name} native_rows={} reference_rows={} common={common} jaccard_disagreement={} prior_decoder_full_grid_reference_pair_jaccard_disagreement=0.5926020937353391 common_max_abs={maximum} common_rmse={} gating=false",
        coordinates.len(),
        sites.coordinates().len(),
        1.0 - common as f64 / union as f64,
        common_rmse
    );
    Ok(())
}

#[test]
#[ignore = "requires CUDA, published Pixal3D components, RGBA/cameras and coordinate noise"]
fn pixal3d_generated_request_gpu() -> Result<()> {
    let bytes = std::fs::read(env_path("FF_PIXAL_COMPOSITION_FREEZE")?)?;
    ensure!(
        format!("{:x}", Sha256::digest(&bytes))
            == "301489b487d9ee4fccbae6dac7764612fd70807535184731bef92d79c490a6cf",
        "M4c freeze integrity"
    );
    let freeze: Value = serde_json::from_slice(&bytes)?;
    let name = std::env::var("FF_PIXAL_GENERATION_CASE").context("FF_PIXAL_GENERATION_CASE")?;
    let case = freeze["cases"]
        .as_array()
        .context("chain cases")?
        .iter()
        .find(|case| case["case"] == name)
        .context("unfrozen generation case")?;
    let (fixture, resolution) = name.rsplit_once('-').context("case resolution")?;
    let resolution: u32 = resolution.parse()?;
    let view_count = match fixture {
        "mv4" => 4,
        "mv1" => 1,
        "cottage" | "robot_crab" => 1,
        _ => anyhow::bail!("case fixture"),
    };
    let multiview = fixture.starts_with("mv");
    let inputs = env_path("FF_PIXAL_CONDITIONING_ROOT")?
        .join("gate-inputs.safetensors")
        .canonicalize()?;
    let input_file = std::fs::File::open(&inputs)?;
    let input_map = unsafe { memmap2::MmapOptions::new().map(&input_file)? };
    let archive = safetensors::SafeTensors::deserialize(&input_map)?;
    let root = env_path("FF_PIXAL_REFERENCE")?;
    let mut views = Vec::new();
    for index in 0..view_count {
        let prefix = if multiview {
            format!("mv-{index}")
        } else {
            fixture.to_owned()
        };
        let rgba = archive.tensor(&format!("{prefix}-rgba"))?;
        let camera = if multiview {
            let matrices = f32_tensor(&inputs, "mv-world-to-camera")?;
            crate::backend::ProjectionCamera {
                world_to_camera: matrices[index * 12..(index + 1) * 12].try_into()?,
                horizontal_fov: f32_tensor(&inputs, "mv-angle")?[index],
                mesh_scale: f32_tensor(&inputs, "mv-mesh-scale")?[0],
            }
        } else {
            let meta: Value = serde_json::from_slice(&std::fs::read(
                root.join("fixtures/pixal3d")
                    .join(format!("{fixture}-camera.json")),
            )?)?;
            crate::backend::ProjectionCamera {
                world_to_camera: f32_tensor(&inputs, &format!("{fixture}-world-to-camera"))?
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("camera extent"))?,
                horizontal_fov: meta["camera_angle_x"].as_f64().context("camera FOV")? as f32,
                mesh_scale: meta["mesh_scale"].as_f64().context("camera scale")? as f32,
            }
        };
        views.push(PixalView {
            rgba: rgba.data(),
            dimensions: [rgba.shape()[0], rgba.shape()[1]],
            camera,
        });
    }
    let noise_root = env_path("FF_PIXAL_COORDINATE_NOISE_ROOT")?;
    let noise = ["ss", "lr", "hr", "tex"]
        .map(|stage| -> Result<_> {
            let data = tensor(&noise_root.join(format!("{stage}.safetensors")), "noise")?;
            let shape: [usize; 5] = data
                .shape
                .try_into()
                .map_err(|_| anyhow::anyhow!("noise rank"))?;
            Ok((
                data.values
                    .into_iter()
                    .map(|v| v as f32)
                    .collect::<Vec<_>>(),
                shape,
            ))
        })
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    let model = env_path("FF_PIXAL_MODEL")?;
    let dino = env_path("FF_DINOV3_MODEL")?;
    let naf = env_path("FF_NAF_MODEL")?;
    let runtime = env_path("FLYINGFISH_RUNTIME_DIR")?;
    let generation = PixalGeneration {
        model: &model,
        dino: &dino,
        naf: &naf,
        runtime: &runtime,
        views: &views,
        multiview,
        requested_resolution: resolution,
        noise: std::array::from_fn(|index| CoordinateNoise {
            values: &noise[index].0,
            shape: noise[index].1,
            batch: 0,
        }),
    };
    let output_dir = env_path("FF_PIXAL_GENERATION_OUTPUT_DIR")?;
    std::fs::create_dir(&output_dir)?;
    let device = Device::new(0)?;
    if fixture == "mv4" {
        for (label, changed) in [("A0", false), ("B", true), ("A1", false)] {
            let mut current: Vec<_> = views
                .iter()
                .map(|v| PixalView {
                    rgba: v.rgba,
                    dimensions: v.dimensions,
                    camera: v.camera,
                })
                .collect();
            if changed {
                let rgba = archive.tensor("robot_crab-rgba")?;
                current[1].rgba = rgba.data();
                current[1].dimensions = [rgba.shape()[0], rgba.shape()[1]];
            }
            let current_generation = PixalGeneration {
                views: &current,
                noise: std::array::from_fn(|i| CoordinateNoise {
                    values: generation.noise[i].values,
                    shape: generation.noise[i].shape,
                    batch: generation.noise[i].batch,
                }),
                ..generation
            };
            let destination = output_dir.join(label);
            std::fs::create_dir(&destination)?;
            generation_run(&current_generation, &device, case, &freeze, &destination)?;
        }
        for file in ["stage0", "stage1", "stage2", "stage3", "mesh", "material"] {
            let suffix = format!("{file}.safetensors");
            let equal = generation_equal(
                &output_dir.join("A0").join(&suffix),
                &output_dir.join("A1").join(&suffix),
            )?;
            ensure!(equal, "A->B->A changed {file}");
        }
        let different = !generation_equal(
            &output_dir.join("A0/stage0.safetensors"),
            &output_dir.join("B/stage0.safetensors"),
        )?;
        ensure!(different, "non-anchor media input did not reach generation");
        println!(
            "P1_M4C_ISOLATION PASS requests=3 exact_A_files=6 changed_non_anchor=1 different_B=true"
        );
    } else {
        generation_run(&generation, &device, case, &freeze, &output_dir)?;
    }
    Ok(())
}

fn generation_equal(left: &Path, right: &Path) -> Result<bool> {
    let a = std::fs::File::open(left)?;
    let b = std::fs::File::open(right)?;
    let a = unsafe { memmap2::MmapOptions::new().map(&a)? };
    let b = unsafe { memmap2::MmapOptions::new().map(&b)? };
    let a = safetensors::SafeTensors::deserialize(&a)?;
    let b = safetensors::SafeTensors::deserialize(&b)?;
    let names: BTreeSet<_> = a.names().into_iter().collect();
    if names != b.names().into_iter().collect() {
        return Ok(false);
    }
    for name in names {
        let x = a.tensor(name)?;
        let y = b.tensor(name)?;
        if x.dtype() != y.dtype() || x.shape() != y.shape() || x.data() != y.data() {
            return Ok(false);
        }
    }
    Ok(true)
}

fn generation_run(
    generation: &PixalGeneration<'_>,
    device: &Device,
    case: &Value,
    freeze: &Value,
    output_dir: &Path,
) -> Result<()> {
    use safetensors::tensor::TensorView;
    let name = case["case"].as_str().context("case name")?;
    let mut seen = Vec::new();
    let mut grids = Vec::new();
    let retention_limit = if name == "cottage-1024" {
        0
    } else {
        usize::MAX
    };
    let result =
        generation.run_observed(device, retention_limit, |stage, grid, coordinates, data| {
            ensure!(stage == seen.len(), "missing or repeated flow stage");
            seen.push(stage);
            grids.push(grid);
            let actual = device.stream.clone_dtoh(data)?;
            ensure!(
                actual.iter().all(|v| v.is_finite()),
                "nonfinite stage output"
            );
            let shape = if stage == 0 {
                vec![1, 8, 16, 16, 16]
            } else {
                vec![coordinates.len(), 32]
            };
            generation_capture(
                &output_dir.join(format!("stage{stage}.safetensors")),
                coordinates,
                &actual,
                shape,
            )?;
            generation_measurement(case, stage, coordinates, &actual, freeze)?;
            println!(
                "P1_M4C_STAGE PASS case={name} stage={stage} grid={grid} rows={} values={}",
                coordinates.len(),
                actual.len()
            );
            Ok(())
        })?;
    ensure!(
        seen == [0, 1, 2, 3] && grids == [16, 32, result.resolution / 16, result.resolution / 16],
        "stage/grid integration mismatch"
    );
    ensure!(
        result.origin == [-0.5; 3] && result.voxel_size == 1.0 / result.resolution as f32,
        "output world grid mismatch"
    );
    ensure!(
        result.mesh.vertices.len().is_multiple_of(3)
            && result.mesh.vertices.iter().all(|x| x.is_finite())
            && result.mesh.faces.len().is_multiple_of(3)
            && result
                .mesh
                .faces
                .iter()
                .all(|&i| i >= 0 && (i as usize) < result.mesh.vertices.len() / 3),
        "invalid raw mesh"
    );
    ensure!(
        result.material.channels == 6
            && result.material.features.len() == result.material.coordinates.len() * 6
            && result.material.features.iter().all(|x| x.is_finite())
            && result.material.coordinates.iter().all(|p| p[0] == 0
                && p[1..]
                    .iter()
                    .all(|&v| v >= 0 && v < result.resolution as i32)),
        "invalid material voxel fields"
    );
    let coordinates: Vec<_> = result
        .material
        .coordinates
        .iter()
        .map(|p| [p[1], p[2], p[3]])
        .collect();
    generation_capture(
        &output_dir.join("material.safetensors"),
        &coordinates,
        &result.material.features,
        vec![coordinates.len(), 6],
    )?;
    let vertices: Vec<u8> = result
        .mesh
        .vertices
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let faces: Vec<u8> = result
        .mesh
        .faces
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let world: Vec<u8> = [
        result.origin[0],
        result.origin[1],
        result.origin[2],
        result.voxel_size,
    ]
    .into_iter()
    .flat_map(f32::to_le_bytes)
    .collect();
    safetensors::serialize_to_file(
        [
            ("world_grid", TensorView::new(Dtype::F32, vec![4], &world)?),
            (
                "vertices",
                TensorView::new(
                    Dtype::F32,
                    vec![result.mesh.vertices.len() / 3, 3],
                    &vertices,
                )?,
            ),
            (
                "faces",
                TensorView::new(Dtype::I32, vec![result.mesh.faces.len() / 3, 3], &faces)?,
            ),
        ],
        None,
        &output_dir.join("mesh.safetensors"),
    )?;
    println!(
        "P1_M4C_GENERATED_REQUEST PASS case={name} actual_resolution={} vertices={} faces={} material_rows={} generated_reference_comparisons=measurements timing=false",
        result.resolution,
        result.mesh.vertices.len() / 3,
        result.mesh.faces.len() / 3,
        result.material.coordinates.len()
    );
    Ok(())
}
