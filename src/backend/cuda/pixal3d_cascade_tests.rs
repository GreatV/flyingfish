fn cascade_rope(
    flow: &Flow<f16>,
    gate: &mut OperationGate,
    source: &Path,
    file: &str,
) -> Result<()> {
    for role in ["q", "k"] {
        let input = half_tensor(source, &format!("rope_{role}"))?;
        ensure!(
            input.len() == 257 * 22 * 96,
            "high-grid QK prefix extent differs"
        );
        let data = flow.device.stream.clone_htod(&input)?;
        unsafe {
            flow.device
                .stream
                .launch_builder(&flow.kernels.rope)
                .arg(&data)
                .arg(&flow.phases)
                .arg(&257i32)
                .arg(&22i32)
                .arg(&96i32)
                .arg(&96i32)
                .arg(&1i32)
                .launch(flat(input.len() / 2))?;
        }
        let values = flow
            .device
            .stream
            .clone_dtoh(&data)?
            .into_iter()
            .map(f16::to_f64)
            .collect::<Vec<_>>();
        gate.score(&format!("{file}/rotated_{role}"), &values, false)?;
    }
    Ok(())
}

fn cascade_mesh(high: bool, case: &str) -> Result<crate::sparse::SparseMesh> {
    let anchor = env_path(if high {
        "FF_HI3D_CASCADE_HIGH_TRANSITION_REFERENCE"
    } else {
        "FF_HI3D_CASCADE_BASE_TRANSITION_REFERENCE"
    })?;
    let (vertices, mut faces) = if case == "open_loop" {
        (
            f32_tensor(&anchor.join("open_loop-fill.safetensors"), "input_vertices")?,
            (0..7).flat_map(|i| [7, (i + 1) % 7, i]).collect(),
        )
    } else {
        let path = if high {
            fixture_reference("FF_HI3D_CASCADE_CONTINUED", case, "REFERENCE")?
                .join("mesh.safetensors")
        } else {
            fixture_reference("FF_HI3D_LINKED", case, "REFERENCE")?.join("mesh.safetensors")
        };
        (
            f32_tensor(&path, "vertices")?,
            tensor(&path, "faces")?
                .values
                .into_iter()
                .map(|v| v as i32)
                .collect::<Vec<_>>(),
        )
    };
    faces.extend(
        tensor(
            &anchor.join(format!("{case}-fill.safetensors")),
            "added_faces",
        )?
        .values
        .into_iter()
        .map(|v| v as i32),
    );
    Ok(crate::sparse::SparseMesh { vertices, faces })
}

fn cascade_stable_logits(
    root: &Path,
    selector: &Value,
    values: &[f32],
    control: bool,
) -> Result<bool> {
    let path = root.join(
        selector["path"]
            .as_str()
            .context("stable selector path missing")?,
    );
    let checkpoint = MappedCheckpoint::open_component(
        path.parent().context("selector parent missing")?,
        path.file_stem()
            .and_then(|v| v.to_str())
            .context("selector stem missing")?,
    )?;
    let eligible = checkpoint.tensor("eligible")?;
    let positive = checkpoint.tensor("positive")?;
    ensure!(
        eligible.dtype() == Dtype::U8
            && positive.dtype() == Dtype::U8
            && eligible.data().len() == values.len().div_ceil(8)
            && positive.data().len() == eligible.data().len()
            && values.iter().all(|v| v.is_finite()),
        "invalid stable occupancy bank"
    );
    let mut flips = 0;
    for ((row, &mask), &baseline) in values.chunks(8).zip(eligible.data()).zip(positive.data()) {
        let bits = row
            .iter()
            .enumerate()
            .fold(0u8, |bits, (i, &v)| bits | (u8::from(v > 0.0) << i));
        flips += ((bits ^ baseline) & mask).count_ones() as usize;
    }
    let eligible = eligible
        .data()
        .iter()
        .map(|v| v.count_ones() as usize)
        .sum::<usize>();
    ensure!(
        selector["eligible"].as_u64() == Some(eligible as u64) && eligible > 0,
        "stable occupancy census differs"
    );
    let valid = if control { flips >= 32 } else { flips == 0 };
    println!(
        "{} N5_M4_STABLE_OCCUPANCY eligible={eligible} flips={flips} control={control} exact={}",
        if valid { "PASS" } else { "DEFECT" },
        flips == 0
    );
    Ok(valid)
}

fn cascade_stage<T>(
    decoder: &PixalDecoder,
    gate: &mut OperationGate,
    bank: &Path,
    stage: usize,
    input: &[T],
    control: bool,
    convert: impl Fn(T) -> f64 + Copy,
) -> Result<usize>
where
    T: DeviceRepr + Copy + ValidAsZeroBits + 'static,
{
    let coordinates = tensor(bank, "coordinates")?;
    let n = coordinates.shape[0];
    ensure!(
        coordinates.shape == [n, 3],
        "high-grid point coordinate extent differs"
    );
    let sites = SparseSites::new(
        coordinates
            .values
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| {
                if control {
                    [0, p[2] as i32, p[1] as i32, p[0] as i32]
                } else {
                    [0, p[0] as i32, p[1] as i32, p[2] as i32]
                }
            })
            .collect(),
    )?;
    drop(coordinates);
    let [ci, co] = match stage {
        3 => [512, 512],
        2 => [512, 256],
        1 => [256, 128],
        0 => [128, 128],
        _ => anyhow::bail!("invalid decoder stage"),
    };
    ensure!(
        input.len() == n * ci,
        "high-grid point feature extent differs"
    );
    let d = &decoder.device;
    let input = d.stream.clone_htod(input)?;
    let workspace = PointWorkspace::<T>::new(decoder, &sites, [ci, co], stage == 0)?;
    let features = decoder.point_blocks(&workspace, input, stage, [ci, co])?;
    let file = format!("dec{stage}.safetensors");
    let cell = &gate.cells[&format!("{file}/features")];
    let anchor = gate.root.join(
        cell["anchor_file"]
            .as_str()
            .context("stage anchor missing")?,
    );
    let rows = tensor(&anchor, "selected_rows")?
        .values
        .into_iter()
        .map(|v| v as usize)
        .collect::<Vec<_>>();
    if !control {
        gate.score(
            &format!("{file}/features"),
            &selected_values(d, &features, &rows, co, convert)?,
            false,
        )?;
    }
    let mut defects = 0;
    if stage > 0 {
        let logits =
            decoder.point_head(&workspace, matrix::<T>(ptr(&features, d), n, co)?, stage)?;
        let values = d.stream.clone_dtoh(&logits)?;
        drop(logits);
        if !control {
            let active = values
                .as_chunks::<8>()
                .0
                .iter()
                .map(|r| r.map(|v| v > 0.0))
                .collect::<Vec<_>>();
            let count = active.iter().flatten().filter(|&&v| v).count();
            ensure!(
                count > 0 && sites.subdivide(&active, count - 1).is_err(),
                "short actual child capacity was not rejected"
            );
            println!(
                "PASS N5_M4_CHILD_CAPACITY rows={n} selected={count} short_capacity={} rejected_before_emit=true",
                count - 1
            );
        }
        if !control {
            gate.score(
                &format!("{file}/occupancy_logits"),
                &values.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                false,
            )?;
        }
        let freeze: Value = serde_json::from_slice(&std::fs::read(gate.root.join("FROZEN.json"))?)?;
        let shape = gate.kind.split('/').nth(1).context("stage shape missing")?;
        defects += usize::from(!cascade_stable_logits(
            &gate.root,
            &freeze["G6_stages"][shape]["selectors"][format!("{file}/occupancy_logits")],
            &values,
            control,
        )?);
        drop(values);
        if !control {
            let projection =
                decoder.point_project(matrix::<T>(ptr(&features, d), n, co)?, stage)?;
            gate.score(
                &format!("{file}/projection"),
                &selected_values(d, &projection, &rows, 8 * co, f16::to_f64)?,
                false,
            )?;
        }
    } else {
        let fields = decoder.point_field(&workspace, &features, &workspace.conv)?;
        drop(features);
        let selected = selected_values(d, &fields, &rows, 40, f64::from)?;
        if !control {
            gate.score(
                &format!("{file}/raw_fields"),
                &selected
                    .as_chunks::<40>()
                    .0
                    .iter()
                    .flat_map(|r| r[8..].iter().copied())
                    .collect::<Vec<_>>(),
                false,
            )?;
            gate.score(
                &format!("{file}/sdf_sign"),
                &selected
                    .as_chunks::<40>()
                    .0
                    .iter()
                    .flat_map(|r| r[..8].iter().copied())
                    .collect::<Vec<_>>(),
                false,
            )?;
        }
        unsafe {
            d.stream
                .launch_builder(
                    decoder
                        .k
                        .corner_fields
                        .as_ref()
                        .context("field activation missing")?,
                )
                .arg(&fields)
                .arg(&u32::try_from(n)?)
                .launch(flat(n * 32))?;
        }
        let activated = selected_values(d, &fields, &rows, 40, f64::from)?
            .as_chunks::<40>()
            .0
            .iter()
            .flat_map(|r| r[8..].iter().copied())
            .collect::<Vec<_>>();
        gate.score(&format!("{file}/activated_fields"), &activated, control)?;
    }
    Ok(defects)
}

fn cascade_decoder_stages(shapes: &[&str]) -> Result<()> {
    let model = env_path("FF_HI3D_MODEL")?;
    let runtime = env_path("FLYINGFISH_RUNTIME_DIR")?;
    let d = Device::new(0)?;
    let (_, total) = d.ctx.mem_get_info()?;
    let decoder = PixalDecoder::open(
        &d,
        &model,
        DecoderKind::PointTransformer,
        &runtime,
        total.min(14 << 30).saturating_sub(total / 32),
    )?;
    let mut defects = 0;
    for &shape in shapes {
        let mut gate = OperationGate::cascade("G6_stages", Some(shape), 13)?;
        for stage in [3, 2, 1, 0] {
            let bank = fixture_reference("FF_HI3D_CASCADE", shape, "REFERENCE")?
                .join(format!("dec{stage}-input.safetensors"));
            if stage == 3 {
                let input = f32_tensor(&bank, "feat")?;
                for control in [false, true] {
                    defects += cascade_stage(
                        &decoder,
                        &mut gate,
                        &bank,
                        stage,
                        &input,
                        control,
                        f64::from,
                    )?;
                }
            } else {
                let input = half_tensor(&bank, "feat")?;
                for control in [false, true] {
                    defects += cascade_stage(
                        &decoder,
                        &mut gate,
                        &bank,
                        stage,
                        &input,
                        control,
                        f16::to_f64,
                    )?;
                }
            }
        }
        ensure!(
            gate.seen.len() == gate.cells.len(),
            "high-grid stage cells unexecuted"
        );
        if gate.finish().is_err() {
            defects += 1;
        }
    }
    cascade_resources("decoder-stages")?;
    ensure!(defects == 0, "high-grid decoder candidate defects");
    Ok(())
}

fn cascade_corner_incidence(
    fields: &super::super::sparse::CornerFields,
    path: &Path,
    parents: &SparseSites,
) -> Result<bool> {
    let mapped = MappedCheckpoint::open_component(path, "canonical-corners")?;
    let grid = mapped.tensor("unique_grid")?;
    let cubes = mapped.tensor("cubes")?;
    let counts = mapped.tensor("counts")?;
    let sites = fields.layout.sites.coordinates();
    ensure!(
        grid.dtype() == Dtype::I64 && cubes.dtype() == Dtype::I64 && counts.dtype() == Dtype::I64,
        "canonical corner index storage differs"
    );
    let grid_exact = grid.shape() == [sites.len(), 3]
        && grid
            .data()
            .as_chunks::<24>()
            .0
            .iter()
            .zip(sites)
            .all(|(bytes, p)| {
                bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .zip(&p[1..])
                    .all(|(b, &v)| i64::from_le_bytes(*b) == v as i64)
            });
    let cubes_exact = cubes.shape() == [parents.coordinates().len(), 8]
        && cubes.data().len() / 8 == fields.layout.cube_to_corner.len()
        && cubes
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .zip(parents.sorted_rows().iter().flat_map(|&(_, row)| {
                fields.layout.cube_to_corner[8 * row as usize..8 * row as usize + 8].iter()
            }))
            .all(|(b, &v)| i64::from_le_bytes(*b) == v as i64);
    let counts_exact = counts.shape() == [sites.len()]
        && counts
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .zip(fields.layout.contributor_offsets.windows(2))
            .all(|(b, p)| i64::from_le_bytes(*b) == (p[1] - p[0]) as i64);
    let exact = grid_exact && cubes_exact && counts_exact;
    println!(
        "{} N5_M4_CORNER_INCIDENCE corners={} contributions={} full_grid_cubes_counts_exact={exact} grid_exact={grid_exact} counts_exact={counts_exact} cube_rows=lexicographic_parent cubes_exact={cubes_exact}",
        if exact { "PASS" } else { "DEFECT" },
        sites.len(),
        fields.layout.contributors.len()
    );
    Ok(exact)
}

fn cascade_corner_geometry(shapes: &[&str]) -> Result<()> {
    let root = env_path("FF_HI3D_CASCADE_REFERENCE")?;
    let freeze: Value = serde_json::from_slice(&std::fs::read(root.join("FROZEN.json"))?)?;
    let d = Device::new(0)?;
    let mut defects = 0;
    for &shape in shapes {
        let mut gate = OperationGate::cascade("G6_geometry", Some(shape), 3)?;
        let anchor = PathBuf::from(
            gate.cells["means"]["anchor_file"]
                .as_str()
                .context("corner anchor missing")?,
        );
        let arm = anchor
            .components()
            .next()
            .and_then(|p| p.as_os_str().to_str())
            .context("corner arm missing")?;
        let metadata = &freeze["arm_provenance"][arm]["metadata"];
        let basename = |key: &str| -> Result<&std::ffi::OsStr> {
            Path::new(
                metadata[key]
                    .as_str()
                    .context("corner source provenance missing")?,
            )
            .file_name()
            .context("corner directory missing")
        };
        let source = root.join(basename("source")?).join("decoded.safetensors");
        let full_anchor = root.join(basename("anchor")?);
        let coordinates = tensor(&source, "coordinates")?;
        let n = coordinates.shape[0];
        ensure!(
            coordinates.shape == [n, 3],
            "decoded cube coordinates differ"
        );
        let coordinates = coordinates
            .values
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| [0, p[0] as i32, p[1] as i32, p[2] as i32])
            .collect::<Vec<_>>();
        let features = f32_tensor(&source, "feat")?;
        let signs = f32_tensor(&source, "sdf_sign")?;
        ensure!(
            features.len() == n * 32 && signs.len() == n * 8,
            "decoded corner feature extent differs"
        );
        let attributes = features
            .as_chunks::<32>()
            .0
            .iter()
            .zip(signs.as_chunks::<8>().0.iter())
            .flat_map(|(f, s)| s.iter().chain(f.iter()).copied())
            .collect::<Vec<_>>();
        drop(features);
        drop(signs);
        let matrix = f32_tensor(&source, "matrix")?;
        ensure!(matrix.len() == 16, "decoded frame extent differs");
        let coarse = tensor(
            &fixture_reference("FF_HI3D_CASCADE", shape, "REFERENCE")?.join("input.safetensors"),
            "coordinates",
        )?;
        ensure!(
            coarse.shape.len() == 2 && coarse.shape[1] == 3,
            "coarse support frame layout differs"
        );
        let coarse = SparseSites::new(
            coarse
                .values
                .as_chunks::<3>()
                .0
                .iter()
                .map(|p| [0, p[0] as i32, p[1] as i32, p[2] as i32])
                .collect(),
        )?;
        let frame = coarse.unit_ball_frame()?;
        println!(
            "N5_M4_FRAME case={shape} coarse_rows={} max_coefficient_error={}",
            coarse.coordinates().len(),
            frame
                .as_flattened()
                .iter()
                .zip(&matrix)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0f32, f32::max)
        );
        let rows = tensor(&root.join(&anchor), "selected_rows")?
            .values
            .into_iter()
            .map(|v| v as usize)
            .collect::<Vec<_>>();
        for control in [false, true] {
            let sites = SparseSites::new(
                coordinates
                    .iter()
                    .map(|&p| if control { [0, p[3], p[2], p[1]] } else { p })
                    .collect(),
            )?;
            let (free, total) = d.ctx.mem_get_info()?;
            let used = d.memory_used()?;
            let budget = [free, used, total.min(14 << 30).saturating_sub(total / 32)];
            let input = d.stream.clone_htod(&attributes)?;
            let fields = super::super::sparse::corner_fields(&d, &sites, &input, frame, budget)?;
            drop(input);
            if !control {
                defects += usize::from(!cascade_corner_incidence(&fields, &full_anchor, &sites)?);
                gate.score(
                    "means",
                    &selected_values(&d, &fields.means, &rows, 5, f64::from)?,
                    false,
                )?;
            }
            gate.score(
                "positions",
                &selected_values(&d, &fields.positions, &rows, 3, f64::from)?,
                control,
            )?;
            let scalar = d.stream.clone_dtoh(&fields.scalar)?;
            if !control {
                gate.score(
                    "signed_sdf",
                    &scalar.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                    false,
                )?;
            }
            defects += usize::from(!cascade_stable_logits(
                &root,
                &freeze["G6_geometry"][shape]["selectors"]["signed_sdf"],
                &scalar,
                control,
            )?);
            drop(scalar);
            if !control {
                drop(fields.layout);
                drop(fields.means);
                let mesh = super::super::sparse::cube_mesh(
                    &d,
                    sites,
                    fields.cube_to_corner,
                    fields.positions,
                    fields.scalar,
                    budget,
                )?;
                ensure!(
                    mesh.vertices.len().is_multiple_of(3)
                        && mesh.faces.len().is_multiple_of(3)
                        && mesh.vertices.iter().all(|v| v.is_finite())
                        && mesh
                            .faces
                            .iter()
                            .all(|&v| v >= 0 && (v as usize) < mesh.vertices.len() / 3),
                    "nonfinite or invalid high-grid extracted mesh"
                );
                println!(
                    "N5_M4_EXTRACTION_MEASUREMENT case={shape} vertices={} faces={} topology_equivalence=false timing=false",
                    mesh.vertices.len() / 3,
                    mesh.faces.len() / 3
                );
            }
        }
        ensure!(
            gate.seen.len() == gate.cells.len(),
            "high-grid corner cells unexecuted"
        );
        if gate.finish().is_err() {
            defects += 1;
        }
    }
    cascade_resources("corner-geometry")?;
    ensure!(defects == 0, "high-grid corner/geometry candidate defects");
    Ok(())
}

fn cascade_incidence_exact(voxels: &TriangleVoxels, path: &Path) -> Result<bool> {
    let coordinates = tensor(path, "voxel_coords")?;
    let counts = tensor(path, "voxel_face_count")?;
    let offsets = tensor(path, "voxel_face_start")?;
    let owners = tensor(path, "voxel_face_idx")?;
    let face_counts = tensor(path, "face_voxel_count")?;
    ensure!(
        coordinates.shape == [counts.values.len(), 3]
            && offsets.values.len() == counts.values.len(),
        "invalid frozen triangle incidence layout"
    );
    let mut exact = face_counts.values.len() == voxels.face_counts.len()
        && face_counts
            .values
            .iter()
            .zip(&voxels.face_counts)
            .all(|(&a, &b)| a == b as f64)
        && coordinates.shape[0] == voxels.sites.coordinates().len()
        && owners.values.len() == voxels.voxel_faces.len();
    if !exact {
        println!(
            "N5_M4_TRIANGLE_FACE_DIAGNOSTIC first_different_counts={:?}",
            face_counts
                .values
                .iter()
                .zip(&voxels.face_counts)
                .enumerate()
                .filter(|(_, (a, b))| **a != **b as f64)
                .take(8)
                .map(|(i, (&a, &b))| (i, a, b))
                .collect::<Vec<_>>()
        );
    }
    let mut differences = 0;
    for (row, p) in coordinates.values.as_chunks::<3>().0.iter().enumerate() {
        let Some(actual) = voxels.sites.row([0, p[0] as i32, p[1] as i32, p[2] as i32]) else {
            differences += 1;
            continue;
        };
        let actual = actual as usize;
        let start = offsets.values[row] as usize;
        let count = counts.values[row] as usize;
        ensure!(
            start + count <= owners.values.len(),
            "frozen owner extent overflow"
        );
        let mut expected = owners.values[start..start + count]
            .iter()
            .map(|&v| v as u32)
            .collect::<Vec<_>>();
        expected.sort_unstable();
        let span = voxels.voxel_offsets[actual] as usize..voxels.voxel_offsets[actual + 1] as usize;
        if voxels.voxel_faces[span.clone()] != expected && differences < 4 {
            println!(
                "N5_M4_TRIANGLE_VOXEL_DIAGNOSTIC coordinate={p:?} expected_prefix={:?} actual_prefix={:?}",
                expected.iter().take(12).collect::<Vec<_>>(),
                voxels.voxel_faces[span.clone()]
                    .iter()
                    .take(12)
                    .collect::<Vec<_>>()
            );
        }
        differences += usize::from(voxels.voxel_faces[span] != expected);
    }
    exact &= differences == 0;
    println!(
        "N5_M4_TRIANGLE_INCIDENCE exact={exact} expected_voxels={} actual_voxels={} expected_emissions={} actual_emissions={} different_voxel_relations={differences}",
        coordinates.shape[0],
        voxels.sites.coordinates().len(),
        owners.values.len(),
        voxels.voxel_faces.len()
    );
    Ok(exact)
}

#[test]
#[ignore = "requires admitted CUDA and frozen high-grid decoder banks"]
fn hi3d_cascade_decoder_1024_cottage_gpu() -> Result<()> {
    cascade_decoder_stages(&["1024-cottage"])
}
#[test]
#[ignore = "requires admitted CUDA and frozen high-grid decoder banks"]
fn hi3d_cascade_decoder_1024_robot_gpu() -> Result<()> {
    cascade_decoder_stages(&["1024-robot-crab"])
}
#[test]
#[ignore = "requires admitted CUDA and frozen high-grid decoder banks"]
fn hi3d_cascade_decoder_1536_cottage_gpu() -> Result<()> {
    cascade_decoder_stages(&["1536-cottage"])
}
#[test]
#[ignore = "requires admitted CUDA and frozen high-grid decoder banks"]
fn hi3d_cascade_decoder_1536_robot_gpu() -> Result<()> {
    cascade_decoder_stages(&["1536-robot-crab"])
}
#[test]
#[ignore = "requires admitted CUDA and frozen high-grid corner banks"]
fn hi3d_cascade_geometry_1024_cottage_gpu() -> Result<()> {
    cascade_corner_geometry(&["1024-cottage"])
}
#[test]
#[ignore = "requires admitted CUDA and frozen high-grid corner banks"]
fn hi3d_cascade_geometry_1024_robot_gpu() -> Result<()> {
    cascade_corner_geometry(&["1024-robot-crab"])
}
#[test]
#[ignore = "requires admitted CUDA and frozen high-grid corner banks"]
fn hi3d_cascade_geometry_1536_cottage_gpu() -> Result<()> {
    cascade_corner_geometry(&["1536-cottage"])
}
#[test]
#[ignore = "requires admitted CUDA and frozen high-grid corner banks"]
fn hi3d_cascade_geometry_1536_robot_gpu() -> Result<()> {
    cascade_corner_geometry(&["1536-robot-crab"])
}

#[test]
#[ignore = "requires admitted CUDA"]
fn adaptive_mesh_reuses_faces_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let mesh = crate::sparse::SparseMesh {
        vertices: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
        faces: vec![0, 1, 2, 2, 1, 3],
    };
    let (free, _) = device.ctx.mem_get_info()?;
    let used = device.memory_used()?;
    let budget = [free, used, 64 << 20];
    assert!(adaptive_mesh_support(&device, &mesh, 32, 1, usize::MAX, [free, used, 23]).is_err());
    let first = triangle_voxels(&device, &mesh, 32, 3, usize::MAX, budget)?;
    let (grid, adaptive) = adaptive_mesh_support(
        &device,
        &mesh,
        32,
        first.sites.coordinates().len() - 1,
        usize::MAX,
        budget,
    )?;
    assert!(grid < 32);
    let expected = triangle_voxels(&device, &mesh, grid, 3, usize::MAX, budget)?;
    assert_eq!(expected.sites.coordinates(), adaptive.sites.coordinates());
    assert_eq!(expected.face_counts, adaptive.face_counts);
    assert_eq!(expected.voxel_offsets, adaptive.voxel_offsets);
    assert_eq!(expected.voxel_faces, adaptive.voxel_faces);
    Ok(())
}

#[test]
#[ignore = "requires admitted CUDA and frozen mesh/support/triangle-incidence records"]
fn hi3d_cascade_mesh_support_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let mut defects = 0;
    let mut cells = 0;
    for tag in ["minus", "exact", "plus"] {
        let path = env_path("FF_HI3D_CASCADE_BASE_TRANSITION_REFERENCE")?
            .join(format!("triangle-boundary-{tag}.safetensors"));
        let mesh = crate::sparse::SparseMesh {
            vertices: f32_tensor(&path, "vertices")?,
            faces: tensor(&path, "faces")?
                .values
                .into_iter()
                .map(|v| v as i32)
                .collect(),
        };
        let (free, _) = device.ctx.mem_get_info()?;
        let used = device.memory_used()?;
        for pad in [u32::MAX, (1 << 31) + 1] {
            ensure!(
                triangle_voxels(&device, &mesh, 12, pad, usize::MAX, [free, used, 1 << 30]).is_err(),
                "overflowing voxel pad was accepted"
            );
        }
        let voxels = triangle_voxels(&device, &mesh, 12, 3, usize::MAX, [free, used, 1 << 30])?;
        let exact = cascade_incidence_exact(&voxels, &path)?;
        defects += usize::from(!exact);
        println!(
            "{} N5_M4_TRIANGLE_BOUNDARY case={tag} exact={exact}",
            if exact { "PASS" } else { "DEFECT" }
        );
        cells += 1;
    }
    for high in [false, true] {
        let anchor = env_path(if high {
            "FF_HI3D_CASCADE_HIGH_TRANSITION_REFERENCE"
        } else {
            "FF_HI3D_CASCADE_BASE_TRANSITION_REFERENCE"
        })?;
        let metadata: Value = serde_json::from_slice(&std::fs::read(anchor.join("report.json"))?)?;
        for case in ["open_loop", "cottage", "robot_crab"] {
            let mesh = cascade_mesh(high, case)?;
            for nominal in if high {
                &[192u32][..]
            } else {
                &[128u32, 192][..]
            } {
                let source = &metadata["cases"][case]["voxel"][nominal.to_string()];
                let expected_grid = source["accepted_grid"]
                    .as_u64()
                    .context("accepted reference grid missing")?;
                let limit = source["budget"]
                    .as_u64()
                    .context("reference support budget missing")?
                    as usize;
                let (free, total) = device.ctx.mem_get_info()?;
                let used = device.memory_used()?;
                let budget = [free, used, total.min(14 << 30).saturating_sub(total / 32)];
                let (grid, voxels) =
                    adaptive_mesh_support(&device, &mesh, *nominal, limit, usize::MAX, budget)?;
                let exact = grid as u64 == expected_grid
                    && cascade_incidence_exact(
                        &voxels,
                        &anchor.join(format!("{case}-intersections-{nominal}.safetensors")),
                    )?;
                defects += usize::from(!exact);
                let baseline: BTreeSet<_> = voxels.sites.coordinates().iter().copied().collect();
                let emissions = voxels.voxel_faces.len();
                if case == "open_loop" {
                    let largest = *voxels.face_counts.iter().max().context("no mesh faces")?;
                    let tile = usize::try_from(largest)?;
                    ensure!(tile < emissions, "mesh fixture fits in one tile");
                    let tiled = super::super::sparse::triangle_voxels_tiled(
                        &device,
                        &mesh,
                        grid,
                        3,
                        emissions,
                        budget,
                        Some(tile),
                    )?;
                    ensure!(
                        tiled.face_counts == voxels.face_counts
                            && tiled.voxel_offsets == voxels.voxel_offsets
                            && tiled.voxel_faces == voxels.voxel_faces
                            && tiled.sites.coordinates() == voxels.sites.coordinates(),
                        "tiling changed triangle incidence"
                    );
                }
                drop(voxels);
                let control = triangle_voxels(&device, &mesh, grid, 0, usize::MAX, budget)?;
                let wrong: BTreeSet<_> = control.sites.coordinates().iter().copied().collect();
                let changed = baseline.symmetric_difference(&wrong).count();
                defects += usize::from(changed == 0);
                drop(control);
                if case == "open_loop" {
                    let short = triangle_voxels(&device, &mesh, grid, 3, emissions - 1, budget);
                    ensure!(
                        short
                            .err()
                            .is_some_and(|e| e.to_string().starts_with("triangle emission needs")),
                        "short emission reservation was not rejected before emit"
                    );
                }
                println!(
                    "{} N5_M4_SUPPORT case={case} high={high} nominal={nominal} accepted_grid={grid} exact={exact} pad0_membership_changes={changed} emissions={emissions}",
                    if exact && changed > 0 {
                        "PASS"
                    } else {
                        "DEFECT"
                    }
                );
                cells += 1;
            }
        }
    }
    println!(
        "N5_M4_SUPPORT_GATE cells={cells} defects={defects} short_emission_capacity=rejected timing=false"
    );
    cascade_resources("mesh-support")?;
    ensure!(
        cells == 12 && defects == 0,
        "mesh/support finite candidate defects"
    );
    Ok(())
}

#[test]
#[ignore = "requires admitted CUDA, high-grid weights and frozen common inputs"]
fn hi3d_cascade_flow_definition_gpu() -> Result<()> {
    let model = env_path("FF_HI3D_MODEL")?;
    let runtime = env_path("FLYINGFISH_RUNTIME_DIR")?;
    let context = f32_tensor(
        &env_path("FF_HI3D_LINKED_COTTAGE_REFERENCE")?.join("handoff.safetensors"),
        "condition",
    )?;
    let mut gate = OperationGate::cascade("G2_bounded", None, 12)?;
    for maximum in [63, 64, 94, 95] {
        let file = format!("flow-max{maximum}.safetensors");
        let source = env_path("FF_HI3D_CASCADE_FLOW_REFERENCE")?.join(&file);
        let points = tensor(&source, "coordinates")?;
        ensure!(
            points.shape == [257, 3],
            "high-grid input coordinate layout differs"
        );
        let coordinates = points
            .values
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| p.map(|v| v as i32))
            .collect::<Vec<_>>();
        let resolution = if maximum < 64 { 128 } else { 192 };
        let mut flow = Flow::<f16>::open_hi3d(
            &Device::new(0)?,
            &model,
            "transformer_1024",
            &runtime,
            &coordinates,
            resolution,
            14 << 30,
        )?;
        let positive = flow.conditioning(&context, &[], &coordinates)?;
        let input = flow
            .device
            .stream
            .clone_htod(&f32_tensor(&source, "noise")?)?;
        let mut output = flow.device.stream.alloc_zeros::<f32>(input.len())?;
        flow.set_times(&[820.0])?;
        ensure!(
            flow.context_slot(&positive).is_err(),
            "unprepared context cache binding accepted"
        );
        ensure!(
            flow.prepare_contexts(&[&positive, &positive]).is_err(),
            "duplicate context identity accepted"
        );
        flow.prepare_contexts(&[&positive])?;
        let recreated = flow.conditioning(&context, &[], &coordinates)?;
        ensure!(
            flow.context_slot(&recreated).is_err(),
            "same-value unprepared context identity accepted"
        );
        drop(recreated);
        cascade_rope(&flow, &mut gate, &source, &file)?;
        flow.forward(&input, 0, &positive, &mut output)?;
        flow_padded_identity(&mut flow, &input, &positive, &mut output, &mut gate.defects)?;
        gate.score(
            &format!("{file}/velocity"),
            &flow
                .device
                .stream
                .clone_dtoh(&output)?
                .into_iter()
                .map(f64::from)
                .collect::<Vec<_>>(),
            false,
        )?;
        if maximum == 95 {
            let parent =
                SparseSites::new(coordinates.iter().map(|p| [0, p[0], p[1], p[2]]).collect())?
                    .downsample(2)?
                    .0;
            let points = flow.device.stream.clone_htod(
                &parent
                    .coordinates()
                    .iter()
                    .flat_map(|p| p[1..].iter().map(|&v| v as f32))
                    .collect::<Vec<_>>(),
            )?;
            let frequencies = flow.device.stream.clone_htod(
                &(0..48)
                    .map(|i| 1.0 / 10000f32.powf((i % 16) as f32 / 16.0))
                    .collect::<Vec<_>>(),
            )?;
            unsafe {
                flow.device
                    .stream
                    .launch_builder(&flow.kernels.phases)
                    .arg(&points)
                    .arg(&frequencies)
                    .arg(&(flow.rows as i32))
                    .arg(&1i32)
                    .arg(&96i32)
                    .arg(&flow.phases)
                    .launch(flat(flow.rows * 48))?;
            }
            flow.forward(&input, 0, &positive, &mut output)?;
            gate.score(
                &format!("{file}/velocity"),
                &flow
                    .device
                    .stream
                    .clone_dtoh(&output)?
                    .into_iter()
                    .map(f64::from)
                    .collect::<Vec<_>>(),
                true,
            )?;
        }
        println!(
            "N5_M4_FLOW_EXECUTION training_grid=128 execution_grid={resolution} pooled_max={maximum} rows={} phases=spatial_phases rope=flow_rope_f16 attention=D96 eager=true",
            coordinates.len()
        );
        if maximum == 63 {
            ensure!(
                flow.context_cache.is_some(),
                "bounded flow did not derive cached mode"
            );
            let expected = flow.device.stream.clone_dtoh(&output)?;
            let io = flow.io.as_ref().context("bounded sparse IO missing")?;
            let shape = [io.rows, flow.rows, flow.spec.model_channels, 256];
            let tiles = SparseFlowIo::gather_partition(shape, flow.context_allowance)?;
            let widths = [256, 128, 256, 1056, 4224, 128, 512, 128];
            let minimum = tiles
                .into_iter()
                .zip(widths)
                .map(|(tile, width)| 2 * 27 * width * tile)
                .max()
                .context("sparse partition minimum missing")?;
            let budget = (14usize << 30)
                .checked_sub(flow.context_allowance)
                .and_then(|n| n.checked_add(minimum + (1_158_212_352 + 23_896_064) / 2))
                .context("bounded uncached budget overflow")?;
            drop(positive);
            drop(input);
            drop(output);
            let device = flow.device.clone();
            drop(flow);
            device.stream.synchronize()?;
            let mut uncached = Flow::<f16>::open_hi3d(
                &device,
                &model,
                "transformer_1024",
                &runtime,
                &coordinates,
                resolution,
                budget,
            )?;
            ensure!(
                uncached.context_cache.is_none(),
                "bounded flow did not derive uncached mode"
            );
            let actual_tiles = SparseFlowIo::gather_partition(shape, uncached.context_allowance)?;
            ensure!(actual_tiles == tiles, "bounded uncached partition differs");
            let condition = uncached.conditioning(&context, &[], &coordinates)?;
            let input = uncached
                .device
                .stream
                .clone_htod(&f32_tensor(&source, "noise")?)?;
            let mut output = uncached.device.stream.alloc_zeros::<f32>(input.len())?;
            uncached.set_times(&[820.0])?;
            uncached.prepare_contexts(&[&condition])?;
            uncached.forward(&input, 0, &condition, &mut output)?;
            let actual = uncached.device.stream.clone_dtoh(&output)?;
            ensure!(
                expected.iter().chain(&actual).all(|v| v.is_finite()),
                "bounded cache modes nonfinite"
            );
            let bits: u64 = expected
                .iter()
                .zip(&actual)
                .map(|(a, b)| u64::from((a.to_bits() ^ b.to_bits()).count_ones()))
                .sum();
            gate.defects += usize::from(bits != 0);
            println!(
                "{} F16_CONTEXT_DERIVED_MODES enabled_then_disabled=true budget={budget} equal_partitions=true output_bits={bits} threshold_bits=0",
                if bits == 0 { "PASS" } else { "DEFECT" }
            );
            let negative = uncached.conditioning(&vec![0.0; context.len()], &[], &coordinates)?;
            let noise = f32_tensor(&source, "noise")?;
            let sampled = uncached.sample_heun(&noise, &condition, &negative)?;
            ensure!(
                uncached.context_cache.is_none()
                    && sampled.len() == noise.len()
                    && sampled.iter().all(|value| value.is_finite()),
                "derived uncached sampler extent, mode or nonfinite failure"
            );
        }
    }
    gate.finish()
}

#[test]
#[ignore = "requires admitted CUDA and four frozen high-grid production supports"]
fn hi3d_cascade_production_flow_gpu() -> Result<()> {
    let model = env_path("FF_HI3D_MODEL")?;
    let runtime = env_path("FLYINGFISH_RUNTIME_DIR")?;
    for shape in [
        "1024-cottage",
        "1024-robot-crab",
        "1536-cottage",
        "1536-robot-crab",
    ] {
        let mut gate = OperationGate::cascade("G2_production", Some(shape), 3)?;
        let directory = fixture_reference("FF_HI3D_CASCADE", shape, "REFERENCE")?;
        let source = directory.join("production-flow.safetensors");
        let coordinates = lattice(&source, "coordinates")?;
        let state = f32_tensor(&source, "state")?;
        let time = f32_tensor(&source, "timestep")?;
        let case = if shape.ends_with("cottage") {
            "cottage"
        } else {
            "robot_crab"
        };
        let context = f32_tensor(
            &fixture_reference("FF_HI3D_LINKED", case, "REFERENCE")?.join("handoff.safetensors"),
            "condition",
        )?;
        let resolution = if shape.starts_with("1024") { 128 } else { 192 };
        for control in [false, true] {
            let coordinates: Vec<_> = coordinates
                .iter()
                .map(|&p| if control { [p[2], p[1], p[0]] } else { p })
                .collect();
            let mut flow = Flow::<f16>::open_hi3d(
                &Device::new(0)?,
                &model,
                "transformer_1024",
                &runtime,
                &coordinates,
                resolution,
                14 << 30,
            )?;
            let condition = flow.conditioning(&context, &[], &coordinates)?;
            let input = flow.device.stream.clone_htod(&state)?;
            let mut output = flow.device.stream.alloc_zeros::<f32>(state.len())?;
            flow.set_times(&time)?;
            flow.prepare_contexts(&[&condition])?;
            if !control {
                let anchor = gate.root.join(
                    gate.cells["production.safetensors/rotated_q"]["anchor_file"]
                        .as_str()
                        .context("anchor missing")?,
                );
                cascade_rope(&flow, &mut gate, &anchor, "production.safetensors")?;
            }
            flow.forward(&input, 0, &condition, &mut output)?;
            if !control {
                flow_padded_identity(
                    &mut flow,
                    &input,
                    &condition,
                    &mut output,
                    &mut gate.defects,
                )?;
            }
            gate.score(
                "production.safetensors/velocity",
                &flow
                    .device
                    .stream
                    .clone_dtoh(&output)?
                    .into_iter()
                    .map(f64::from)
                    .collect::<Vec<_>>(),
                control,
            )?;
            println!(
                "N5_M4_PRODUCTION_EXECUTION case={shape} control={control} input_rows={} parent_rows={} execution_grid={resolution} eager=true",
                coordinates.len(),
                flow.rows
            );
        }
        gate.finish()?;
    }
    Ok(())
}

#[test]
#[ignore = "requires admitted CUDA and frozen common-state Heun slopes"]
fn hi3d_cascade_heun_updates_gpu() -> Result<()> {
    let mut gate = OperationGate::cascade("G3_common_state_and_both_slopes", None, 116)?;
    let device = Device::new(0)?;
    let update = cubin::module(&device.ctx, "flow")?.load_function("heun_update_f32")?;
    let files = gate
        .cells
        .keys()
        .map(|name| name.split('/').next().unwrap().to_owned())
        .collect::<BTreeSet<_>>();
    for file in files {
        let (rows, step) = if let Some(rows) = file.strip_prefix("production-") {
            (rows.trim_end_matches(".safetensors").parse::<usize>()?, 12)
        } else {
            (
                257,
                file.trim_start_matches("heun-")
                    .trim_end_matches(".safetensors")
                    .parse::<usize>()?,
            )
        };
        let source =
            env_path("FF_HI3D_CASCADE_FLOW_REFERENCE")?.join(format!("heun-{step:02}.safetensors"));
        let mut inputs = Vec::new();
        for key in ["state", "first_slope", "second_slope"] {
            let compact = f32_tensor(&source, key)?;
            ensure!(compact.len() == 257 * 32, "common Heun extent differs");
            let values = (0..rows)
                .flat_map(|r| {
                    let index = if rows == 257 { r } else { r * 131 % 257 };
                    compact[index * 32..(index + 1) * 32].iter().copied()
                })
                .collect::<Vec<_>>();
            inputs.push(device.stream.clone_htod(&values)?);
        }
        let (time, next) = heun_schedule(rows, 25)?[step];
        for (key, value) in [("sigma", time), ("next_sigma", next)] {
            gate.score(&format!("{file}/{key}"), &[value as f64], false)?;
        }
        let output = device.stream.alloc_zeros::<f32>(rows * 32)?;
        for (key, second, control) in [
            ("predicted", 0, false),
            ("updated", ptr(&inputs[2], &device), false),
            ("updated", ptr(&inputs[0], &device), true),
        ] {
            if control && (rows != 257 || step != 12) {
                continue;
            }
            let second = if control {
                ptr(&inputs[1], &device)
            } else {
                second
            };
            unsafe {
                device
                    .stream
                    .launch_builder(&update)
                    .arg(&inputs[0])
                    .arg(&inputs[1])
                    .arg(&second)
                    .arg(&output)
                    .arg(&((rows * 32) as u64))
                    .arg(&(time - next))
                    .launch(flat(rows * 32))?;
            }
            gate.score(
                &format!("{file}/{key}"),
                &device
                    .stream
                    .clone_dtoh(&output)?
                    .into_iter()
                    .map(f64::from)
                    .collect::<Vec<_>>(),
                control,
            )?;
        }
    }
    gate.finish()
}
fn metrics(x: &[f64], y: &[f64]) -> Result<BTreeMap<&'static str, f64>> {
    let measured = crate::verify::metrics("pixal3d", x, y)?;
    let cosine = (1.0 - measured.cosine).clamp(0.0, 2.0);
    Ok(BTreeMap::from([
        ("max_abs", measured.max_abs),
        ("rmse", measured.rmse),
        ("cosine_error", cosine),
    ]))
}
struct ExtractionInput {
    coordinates: Vec<[i32; 4]>,
    cubes: Vec<u32>,
    positions: Vec<f32>,
    scalar: Vec<f32>,
}
impl ExtractionInput {
    fn run(&self, d: &Device, positions: &[f32]) -> Result<crate::sparse::SparseMesh> {
        let initial = d.ctx.mem_get_info()?.0;
        let used = d.memory_used()?;
        super::super::sparse::cube_mesh(
            d,
            SparseSites::new(self.coordinates.clone())?,
            d.stream.clone_htod(&self.cubes)?,
            d.stream.clone_htod(positions)?,
            d.stream.clone_htod(&self.scalar)?,
            [initial, used, 6 << 30],
        )
    }
}
fn extraction_sites(path: &Path, key: &str) -> Result<Vec<[i32; 4]>> {
    let coordinates = tensor(path, key)?;
    ensure!(
        coordinates.shape.len() == 2 && coordinates.shape[1] == 3,
        "cube coordinates must be [rows,3]"
    );
    coordinates
        .values
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| {
            let mut row = [0; 4];
            for i in 0..3 {
                ensure!(
                    p[i] >= 0.0 && p[i] <= i32::MAX as f64 && p[i].fract() == 0.0,
                    "invalid cube coordinate"
                );
                row[i + 1] = p[i] as i32;
            }
            Ok(row)
        })
        .collect()
}
fn extraction_indices(path: &Path, key: &str) -> Result<Vec<usize>> {
    tensor(path, key)?
        .values
        .into_iter()
        .map(|v| {
            ensure!(
                v >= 0.0 && v <= u32::MAX as f64 && v.fract() == 0.0,
                "invalid extraction index"
            );
            Ok(v as usize)
        })
        .collect()
}
fn extraction_exact(g: &mut OperationGate, name: &str, mismatches: usize) {
    g.defects += usize::from(mismatches != 0);
    println!(
        "{} N5_M3_EXACT cell={name} mismatches={mismatches}",
        if mismatches == 0 { "PASS" } else { "DEFECT" }
    );
}
fn extraction_faces(
    faces: &[i32],
    relabel: Option<&[usize]>,
) -> Result<BTreeMap<[usize; 3], usize>> {
    ensure!(faces.len().is_multiple_of(3), "triangle extent mismatch");
    let mut output = BTreeMap::new();
    for face in faces.as_chunks::<3>().0 {
        let mut f = [0; 3];
        for i in 0..3 {
            let index = usize::try_from(face[i])?;
            f[i] = if let Some(map) = relabel {
                *map.get(index).context("face exceeds relabelling")?
            } else {
                index
            };
        }
        let first = f
            .iter()
            .enumerate()
            .min_by_key(|&(_, v)| v)
            .context("empty triangle")?
            .0;
        let canonical = std::array::from_fn(|i| f[(first + i) % 3]);
        *output.entry(canonical).or_insert(0) += 1;
    }
    Ok(output)
}
fn extraction_inverse(mapping: &[usize]) -> Result<Vec<usize>> {
    let mut inverse = vec![usize::MAX; mapping.len()];
    for (physical, &source) in mapping.iter().enumerate() {
        ensure!(
            source < mapping.len() && inverse[source] == usize::MAX,
            "reference correspondence is not a bijection"
        );
        inverse[source] = physical;
    }
    Ok(inverse)
}
fn extraction_mesh_check(
    g: &mut OperationGate,
    name: &str,
    mesh: &crate::sparse::SparseMesh,
    mapping: &[usize],
    source_faces: &[f64],
) -> Result<bool> {
    ensure!(
        mesh.vertices.len().is_multiple_of(3) && mesh.vertices.iter().all(|v| v.is_finite()),
        "invalid extraction vertex buffer"
    );
    ensure!(
        mesh.faces
            .iter()
            .all(|&v| v >= 0 && (v as usize) < mesh.vertices.len() / 3),
        "extraction face exceeds capacity"
    );
    let complete = mesh.vertices.len() / 3 == mapping.len();
    extraction_exact(
        g,
        &format!("{name}.vertex_count"),
        (mesh.vertices.len() / 3).abs_diff(mapping.len()),
    );
    if complete {
        let inverse = extraction_inverse(mapping)?;
        let reference: Vec<_> = source_faces.iter().map(|&v| v as i32).collect();
        let expected = extraction_faces(&reference, Some(&inverse))?;
        let actual = extraction_faces(&mesh.faces, None)?;
        let mismatches = expected
            .iter()
            .filter(|(k, v)| actual.get(*k) != Some(*v))
            .count()
            + actual.keys().filter(|k| !expected.contains_key(*k)).count();
        extraction_exact(g, &format!("{name}.oriented_faces"), mismatches);
    }
    Ok(complete)
}
fn extraction_select(values: &[f32], selected: &[usize], width: usize) -> Result<Vec<f64>> {
    ensure!(
        width > 0
            && values.len().is_multiple_of(width)
            && selected.iter().all(|&r| r < values.len() / width),
        "extraction selector exceeds output"
    );
    Ok(selected
        .iter()
        .flat_map(|&r| values[r * width..(r + 1) * width].iter().map(|&v| v as f64))
        .collect())
}

fn extraction_real(g: &mut OperationGate, d: &Device, case: &str) -> Result<()> {
    let root = g.root.clone();
    let bank = fixture_reference("FF_HI3D_DECODER", case, "REFERENCE")?.join("decoded.safetensors");
    let original = bank_sites(&bank)?;
    let signs = f32_tensor(&bank, "sdf_sign")?;
    let features = f32_tensor(&bank, "feat")?;
    let matrix = f32_tensor(&bank, "matrix")?;
    ensure!(
        matrix.len() == 16
            && signs.len() == original.coordinates().len() * 8
            && features.len() == original.coordinates().len() * 32,
        "decoded corner bank extent mismatch"
    );
    let frame = std::array::from_fn(|r| std::array::from_fn(|c| matrix[r * 4 + c]));
    let mut order: Vec<_> = (0..original.coordinates().len()).collect();
    order.sort_unstable_by_key(|&i| original.coordinates()[i]);
    let sites = SparseSites::new(order.iter().map(|&i| original.coordinates()[i]).collect())?;
    let mut fields = Vec::with_capacity(order.len() * 40);
    for &i in &order {
        fields.extend_from_slice(&signs[i * 8..(i + 1) * 8]);
        fields.extend_from_slice(&features[i * 32..(i + 1) * 32]);
    }
    drop(original);
    drop(signs);
    drop(features);
    drop(order);
    let selected = extraction_indices(
        &root.join("selectors.safetensors"),
        &format!("{case}.corner_indices"),
    )?;
    let stable = extraction_indices(
        &root.join("selectors.safetensors"),
        &format!("{case}.stable_sign_rows"),
    )?;
    let initial = d.ctx.mem_get_info()?.0;
    let used = d.memory_used()?;
    let values = d.stream.clone_htod(&fields)?;
    let aggregate =
        super::super::sparse::corner_fields(d, &sites, &values, frame, [initial, used, 6 << 30])?;
    let canonical = env_path("FF_HI3D_EXTRACTION_DEFINITION_REFERENCE")?
        .join(format!("{case}/canonical-corners.safetensors"));
    let inverse = extraction_indices(&canonical, "cubes")?;
    extraction_exact(
        g,
        &format!("{case}.cube_to_corner"),
        aggregate
            .layout
            .cube_to_corner
            .iter()
            .map(|&i| i as usize)
            .zip(&inverse)
            .filter(|(a, b)| a != *b)
            .count()
            + aggregate
                .layout
                .cube_to_corner
                .len()
                .abs_diff(inverse.len()),
    );
    let unique = tensor(&canonical, "unique_grid")?;
    let actual_grid: Vec<_> = aggregate
        .layout
        .sites
        .coordinates()
        .iter()
        .flat_map(|p| p[1..].iter().map(|&v| v as f64))
        .collect();
    extraction_exact(
        g,
        &format!("{case}.unique_grid"),
        actual_grid
            .iter()
            .zip(&unique.values)
            .filter(|(a, b)| a != b)
            .count()
            + actual_grid.len().abs_diff(unique.values.len()),
    );
    let means = selected_values(d, &aggregate.means, &selected, 5, f64::from)?;
    let positions = selected_values(d, &aggregate.positions, &selected, 3, f64::from)?;
    let scalar = selected_values(d, &aggregate.scalar, &selected, 1, f64::from)?;
    g.score(&format!("{case}.corner_means"), &means, false)?;
    g.score(&format!("{case}.world_positions"), &positions, false)?;
    g.score(
        &format!("{case}.signed_sdf"),
        &stable.iter().map(|&r| scalar[r]).collect::<Vec<_>>(),
        false,
    )?;
    drop(aggregate);
    drop(values);
    let mut associated = fields.clone();
    for (source, target) in fields
        .as_chunks::<40>()
        .0
        .iter()
        .zip(associated.as_chunks_mut::<40>().0)
    {
        for corner in 0..8 {
            let previous = (corner + 7) % 8;
            target[corner] = source[previous];
            target[8 + corner] = source[8 + previous];
            target[16 + corner * 3..19 + corner * 3]
                .copy_from_slice(&source[16 + previous * 3..19 + previous * 3]);
        }
    }
    let control = d.stream.clone_htod(&associated)?;
    let aggregate =
        super::super::sparse::corner_fields(d, &sites, &control, frame, [initial, used, 6 << 30])?;
    g.score(
        &format!("{case}.corner_means"),
        &selected_values(d, &aggregate.means, &selected, 5, f64::from)?,
        true,
    )?;
    g.score(
        &format!("{case}.world_positions"),
        &selected_values(d, &aggregate.positions, &selected, 3, f64::from)?,
        true,
    )?;
    let scalar = selected_values(d, &aggregate.scalar, &selected, 1, f64::from)?;
    g.score(
        &format!("{case}.signed_sdf"),
        &stable.iter().map(|&r| scalar[r]).collect::<Vec<_>>(),
        true,
    )?;
    drop(aggregate);
    drop(control);
    for (source, target) in fields
        .as_chunks::<40>()
        .0
        .iter()
        .zip(associated.as_chunks_mut::<40>().0)
    {
        target[..16].copy_from_slice(&source[..16]);
    }
    let control = d.stream.clone_htod(&associated)?;
    let aggregate =
        super::super::sparse::corner_fields(d, &sites, &control, frame, [initial, used, 6 << 30])?;
    let control_positions = d.stream.clone_dtoh(&aggregate.positions)?;
    drop(aggregate);
    drop(control);
    drop(fields);
    drop(associated);
    let fixed = env_path("FF_HI3D_EXTRACTION_DEFINITION_REFERENCE")?
        .join(format!("{case}/canonical-extractor-input.safetensors"));
    let fixture = ExtractionInput {
        coordinates: sites.coordinates().to_vec(),
        cubes: inverse.iter().map(|&i| i as u32).collect(),
        positions: f32_tensor(&fixed, "positions")?,
        scalar: f32_tensor(&fixed, "signed_sdf")?,
    };
    let correspondence = env_path("FF_HI3D_VERTEX_CORRESPONDENCE_REFERENCE")?
        .join(format!("{case}.correspondence.safetensors"));
    let mapping = extraction_indices(&correspondence, "oracle_indices")?;
    let selection = extraction_indices(
        &root.join("selectors.safetensors"),
        &format!("{case}.vertex_indices"),
    )?;
    let source_faces = tensor(
        &env_path("FF_HI3D_VERTEX_DEFINITION_REFERENCE")?.join(format!("{case}.safetensors")),
        "faces",
    )?;
    let mesh = fixture.run(d, &fixture.positions)?;
    let name = format!("{case}.fixed_topology_vertices");
    if extraction_mesh_check(g, &name, &mesh, &mapping, &source_faces.values)? {
        g.score(
            &name,
            &extraction_select(&mesh.vertices, &selection, 3)?,
            false,
        )?;
        let control = fixture.run(d, &control_positions)?;
        if control.vertices.len() == mesh.vertices.len() {
            g.score(
                &name,
                &extraction_select(&control.vertices, &selection, 3)?,
                true,
            )?;
        } else {
            extraction_exact(
                g,
                &format!("{name}.control_vertex_count"),
                control.vertices.len().abs_diff(mesh.vertices.len()),
            );
        }
    } else {
        g.seen.insert(name);
    }
    Ok(())
}

fn extraction_analytic(g: &mut OperationGate, d: &Device) -> Result<()> {
    let proof: Value = serde_json::from_slice(&std::fs::read(
        env_path("FF_HI3D_ANALYTIC_DESCRIPTOR_REFERENCE")?.join("proof.json"),
    )?)?;
    let records = proof["records"]
        .as_array()
        .context("analytic records missing")?;
    ensure!(
        records.len() == 775 && proof["reference_proof"] == "PASS",
        "invalid analytic coverage"
    );
    let descriptor =
        env_path("FF_HI3D_ANALYTIC_DESCRIPTOR_REFERENCE")?.join("descriptor.safetensors");
    let all_positions = f32_tensor(&descriptor, "positions")?;
    let all_control = f32_tensor(&descriptor, "control_positions")?;
    let all_scalar = f32_tensor(&descriptor, "scalar")?;
    let local = env_path("FF_HI3D_EXTRACTION_CASES_REFERENCE")?.join("cases.safetensors");
    let closed = env_path("FF_HI3D_EXTRACTION_CLOSED_REFERENCE")?.join("closed.safetensors");
    let source = env_path("FF_HI3D_ANALYTIC_FIELDS_REFERENCE")?.join("outputs.safetensors");
    let mut values = Vec::new();
    let mut controls = Vec::new();
    let mut comparable = true;
    let mut winding_control = false;
    for record in records {
        let name = record["name"].as_str().context("analytic name missing")?;
        let first = record["point_offset"]
            .as_u64()
            .context("analytic point offset missing")? as usize;
        let points = record["points"]
            .as_u64()
            .context("analytic point count missing")? as usize;
        ensure!(
            first + points <= all_scalar.len()
                && (first + points) * 3 <= all_positions.len()
                && all_positions.len() == all_control.len(),
            "analytic descriptor extent mismatch"
        );
        let base = if name.starts_with("closed.") {
            &closed
        } else {
            &local
        };
        let fixture = ExtractionInput {
            coordinates: extraction_sites(base, "cube_map")?,
            cubes: extraction_indices(base, "cube_idx")?
                .into_iter()
                .map(|i| i as u32)
                .collect(),
            positions: all_positions[first * 3..(first + points) * 3].to_vec(),
            scalar: all_scalar[first..first + points].to_vec(),
        };
        let mapping = indices(&record["oracle_indices"])?;
        let faces = tensor(&source, &format!("{name}.faces"))?;
        let mesh = fixture.run(d, &fixture.positions)?;
        let complete = extraction_mesh_check(g, name, &mesh, &mapping, &faces.values)?;
        comparable &= complete;
        if complete {
            values.extend(mesh.vertices.iter().map(|&v| v as f64));
        }
        let control = fixture.run(d, &all_control[first * 3..(first + points) * 3])?;
        comparable &= control.vertices.len() == mapping.len() * 3;
        extraction_exact(
            g,
            &format!("{name}.control_vertex_count"),
            control.vertices.len().abs_diff(mapping.len() * 3),
        );
        if control.vertices.len() == mapping.len() * 3 {
            controls.extend(control.vertices.iter().map(|&v| v as f64));
        }
        if !winding_control && !mesh.faces.is_empty() {
            let actual = extraction_faces(&mesh.faces, None)?;
            let mut reversed = mesh.faces.clone();
            reversed[..3].reverse();
            let wrong = extraction_faces(&reversed, None)?;
            extraction_exact(
                g,
                "reverse_one_triangle_control",
                usize::from(actual == wrong),
            );
            println!(
                "N5_M3_WINDING_CONTROL case={name} oriented_counter_changed={} undirected_geometry_unchanged=true",
                actual != wrong
            );
            winding_control = true;
        }
    }
    ensure!(winding_control, "winding control was not executed");
    let name = "analytic.all775.fixed_topology_vertices";
    if comparable {
        g.score(name, &values, false)?;
        g.score(name, &controls, true)?;
    } else {
        g.seen.insert(name.into());
        println!("DEFECT N5_M3_METRIC cell={name} result=not_comparable_due_to_vertex_count");
    }
    println!(
        "N5_M3_ANALYTIC_COVERAGE records=775 local_cases=256 closed_sign_arms=512 tie_cases=7"
    );
    Ok(())
}

fn extraction_geometry(g: &mut OperationGate, d: &Device) -> Result<()> {
    let source = env_path("FF_HI3D_GEOMETRY_NATIVE_REFERENCE")?.join("outputs.safetensors");
    let cpu = env_path("FF_HI3D_GEOMETRY_DEFINITION_REFERENCE")?.join("outputs.safetensors");
    for case in ["open_plane", "closed_sphere", "disconnected_spheres"] {
        let fixture = ExtractionInput {
            coordinates: extraction_sites(&source, "cube_map")?,
            cubes: extraction_indices(&source, "cube_idx")?
                .into_iter()
                .map(|i| i as u32)
                .collect(),
            positions: f32_tensor(&source, "positions")?,
            scalar: f32_tensor(&source, &format!("{case}.field"))?,
        };
        let mapping = extraction_indices(&source, &format!("{case}.oracle_indices"))?;
        let faces = tensor(&source, &format!("{case}.definition.faces"))?;
        let mesh = fixture.run(d, &fixture.positions)?;
        let name = format!("geometry.{case}.fixed_topology_vertices");
        if extraction_mesh_check(g, &name, &mesh, &mapping, &faces.values)? {
            g.score(
                &name,
                &mesh.vertices.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                false,
            )?;
            let points = fixture.positions.len() / 3;
            let control_positions: Vec<_> = (0..points)
                .flat_map(|i| {
                    let previous = (i + points - 1) % points;
                    fixture.positions[previous * 3..(previous + 1) * 3]
                        .iter()
                        .copied()
                })
                .collect();
            let control = fixture.run(d, &control_positions)?;
            extraction_exact(
                g,
                &format!("{name}.control_vertex_count"),
                control.vertices.len().abs_diff(mapping.len() * 3),
            );
            if control.vertices.len() == mapping.len() * 3 {
                g.score(
                    &name,
                    &control
                        .vertices
                        .iter()
                        .map(|&v| v as f64)
                        .collect::<Vec<_>>(),
                    true,
                )?;
            }
        } else {
            g.seen.insert(name);
        }
        let expected = tensor(&cpu, &format!("{case}.definition.vertices"))?;
        println!(
            "N5_M3_GEOMETRY_COVERAGE case={case} vertices={} reference_vertices={} faces={}",
            mesh.vertices.len() / 3,
            expected.values.len() / 3,
            mesh.faces.len() / 3
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires admitted CUDA and frozen corner/extraction inputs"]
fn hi3d_sparse_extraction_definition_gpu() -> Result<()> {
    let mut gate = OperationGate::extraction()?;
    let d = Device::new(0)?;
    for case in ["cottage", "robot"] {
        extraction_real(&mut gate, &d, case)?;
    }
    extraction_analytic(&mut gate, &d)?;
    extraction_geometry(&mut gate, &d)?;
    gate.finish()?;
    println!(
        "PASS N5_M3_EXTRACTION_GATE continuous_cells=12 analytic_records=775 geometry_cases=3 real_cases=2 controls=true eager=true timing=false"
    );
    Ok(())
}

fn linked_mesh_save(
    path: &Path,
    mesh: &crate::sparse::SparseMesh,
    coordinates: &[[i32; 4]],
    latent: &[f32],
    frame: [[f32; 4]; 4],
) -> Result<()> {
    use std::io::Write;
    let vertices: Vec<_> = mesh.vertices.iter().flat_map(|v| v.to_le_bytes()).collect();
    let faces: Vec<_> = mesh.faces.iter().flat_map(|v| v.to_le_bytes()).collect();
    let coordinates_data: Vec<_> = coordinates
        .as_flattened()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let latent_data: Vec<_> = latent.iter().flat_map(|v| v.to_le_bytes()).collect();
    let matrix: Vec<_> = frame
        .as_flattened()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let tensors = BTreeMap::from([
        (
            "vertices",
            safetensors::tensor::TensorView::new(
                Dtype::F32,
                vec![mesh.vertices.len() / 3, 3],
                &vertices,
            )?,
        ),
        (
            "faces",
            safetensors::tensor::TensorView::new(
                Dtype::I32,
                vec![mesh.faces.len() / 3, 3],
                &faces,
            )?,
        ),
        (
            "coordinates",
            safetensors::tensor::TensorView::new(
                Dtype::I32,
                vec![coordinates.len(), 4],
                &coordinates_data,
            )?,
        ),
        (
            "final_latents",
            safetensors::tensor::TensorView::new(
                Dtype::F32,
                vec![coordinates.len(), 32],
                &latent_data,
            )?,
        ),
        (
            "matrix",
            safetensors::tensor::TensorView::new(Dtype::F32, vec![4, 4], &matrix)?,
        ),
    ]);
    let bytes = safetensors::tensor::serialize(tensors, None)?;
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?
        .write_all(&bytes)?;
    Ok(())
}

fn linked_mesh_case(
    model: &Path,
    runtime: &Path,
    output: &Path,
    context: &CudaSlice<f32>,
    support: &str,
    label: &str,
) -> Result<crate::sparse::SparseMesh> {
    let source = fixture_reference("FF_HI3D_LINKED", support, "REFERENCE")?;
    let handoff = source.join("handoff.safetensors");
    let coordinates = decoder_coordinates(&handoff, "coordinates")?;
    ensure!(
        coordinates.iter().all(|p| p[0] == 0),
        "linked source support has multiple batches"
    );
    let grid: Vec<_> = coordinates.iter().map(|p| [p[1], p[2], p[3]]).collect();
    let noise = f32_tensor(&handoff, "noise")?;
    ensure!(
        noise.len() == grid.len() * 32,
        "linked source noise extent mismatch"
    );
    let observations: Value =
        serde_json::from_slice(&std::fs::read(source.join("observations.json"))?)?;
    let frame: [[f32; 4]; 4] = serde_json::from_value(observations["matrix"].clone())?;
    let device = Device::new(0)?;
    let budget = || -> Result<usize> {
        // The envelope is derived from the sensed available: a unified pool's raw free bytes move with the page
        // cache and with other consumers.
        let (free, total, _) = device.pool_memory()?;
        let envelope = total.saturating_sub(total / 4);
        envelope
            .checked_sub(total - free)
            .context("linked resident data exceeds derived device envelope")
    };
    let mut flow = Flow::<f16>::open_hi3d(
        &device,
        model,
        "transformer_512",
        runtime,
        &grid,
        64,
        budget()?,
    )?;
    ensure!(
        flow.coordinates == grid
            && flow.io.as_ref().context("linked sparse IO missing")?.rows == grid.len(),
        "linked support did not reach flow setup"
    );
    let positive = flow.conditioning_device(context, &grid)?;
    let zero = flow.device.stream.alloc_zeros::<f32>(2917 * 2048)?;
    let negative = flow.conditioning_device(&zero, &grid)?;
    let latent = flow.sample_heun(&noise, &positive, &negative)?;
    ensure!(
        latent.len() == coordinates.len() * 32 && latent.iter().all(|v| v.is_finite()),
        "linked latent handoff is invalid"
    );
    drop(positive);
    drop(negative);
    drop(zero);
    drop(flow);
    let decoder = PixalDecoder::open(
        &device,
        model,
        DecoderKind::PointTransformer,
        runtime,
        budget()?,
    )?;
    let mesh = decoder.points_mesh(coordinates.clone(), &latent, frame, 64)?;
    ensure!(
        mesh.vertices.len().is_multiple_of(3)
            && mesh.vertices.iter().all(|v| v.is_finite())
            && mesh.faces.len().is_multiple_of(3),
        "linked mesh has invalid buffers"
    );
    ensure!(
        mesh.faces
            .iter()
            .all(|&v| v >= 0 && (v as usize) < mesh.vertices.len() / 3),
        "linked mesh face exceeds capacity"
    );
    let path = output.join(label);
    std::fs::create_dir(&path)?;
    linked_mesh_save(
        &path.join("native.safetensors"),
        &mesh,
        &coordinates,
        &latent,
        frame,
    )?;
    let repeat: Value = serde_json::from_slice(&std::fs::read(fixture_reference(
        "FF_HI3D_LINKED",
        support,
        "OBSERVATIONS",
    )?)?)?;
    println!(
        "N5_M3_LINKED_MEASUREMENT label={label} support={support} input_rows={} latent_channels=32 updates=25 vertices={} faces={} source_r1_vertices={} source_r1_faces={} source_r2_vertices={} source_r2_faces={} equivalence_gate=false hole_fill=false timing=false",
        grid.len(),
        mesh.vertices.len() / 3,
        mesh.faces.len() / 3,
        observations["vertices"],
        observations["triangles"],
        repeat["vertices"],
        repeat["triangles"]
    );
    Ok(mesh)
}

fn linked_image_contexts() -> Result<(Vec<CudaSlice<f32>>, usize)> {
    let image_root = env_path("FF_HI3D_IMAGE_FIXTURES")?;
    let runtime_path = env_path("FLYINGFISH_RUNTIME_DIR")?;
    let image_bytes =
        std::fs::read(env_path("FF_HI3D_IMAGE_PREPARATION_REFERENCE")?.join("inputs.safetensors"))?;
    let images = safetensors::SafeTensors::deserialize(&image_bytes)?;
    let image_freeze: Value =
        serde_json::from_slice(&std::fs::read(image_root.join("FROZEN.json"))?)?;
    let device = Device::new(0)?;
    let ops = Ops::new(&device.ctx)?;
    let mut blas = Blas::new(
        &device,
        &ops,
        &runtime_path,
        Rc::new(Closure::new(false, "linked image mesh gate".into())),
    )?;
    let mut conditioner = crate::backend::Hi3DImageConditioner::load(
        &device,
        &mut blas,
        &env_path("FF_DINOV2_MODEL")?,
        &env_path("FF_CLIP_MODEL")?,
        {
            let (free, total) = device.ctx.mem_get_info()?;
            (total - total / 8).saturating_sub(total - free)
        },
    )?;
    let mut contexts = Vec::new();
    let mut hosts = Vec::new();
    for (index, name) in ["cottage", "robot_crab", "cottage"].into_iter().enumerate() {
        let rgba = images.tensor(&format!("{name}.rgba"))?;
        let orientation = images.tensor(&format!("{name}.orientation"))?;
        ensure!(
            rgba.dtype() == Dtype::U8 && rgba.shape().len() == 3 && rgba.shape()[2] == 4,
            "linked RGBA input layout mismatch"
        );
        let orientation = u8::try_from(i32::from_le_bytes(orientation.data().try_into()?))?;
        let context = conditioner.encode_rgba(
            &blas,
            rgba.data(),
            [rgba.shape()[0], rgba.shape()[1]],
            orientation,
        )?;
        let mut owned = device.stream.alloc_zeros::<f32>(context.len())?;
        device.stream.memcpy_dtod(context, &mut owned)?;
        hosts.push(device.stream.clone_dtoh(&owned)?);
        contexts.push(owned);
        ensure!(
            conditioner.encoder_calls() == [(index + 1) as u64; 2],
            "linked image encoder call count differs"
        );
        println!(
            "PASS N5_M3_LINKED_MEDIA image={name} invocation={} encoder_calls={:?}",
            index + 1,
            conditioner.encoder_calls()
        );
    }
    drop(conditioner.into_context()?);
    drop(blas);
    let bounds = &image_freeze["cells"]["cottage.context"]["bounds"];
    let first: Vec<_> = hosts[0].iter().map(|&v| v as f64).collect();
    let swapped: Vec<_> = hosts[1].iter().map(|&v| v as f64).collect();
    let replay: Vec<_> = hosts[2].iter().map(|&v| v as f64).collect();
    let isolated = metrics(&replay, &first)?;
    let image_control = metrics(&swapped, &first)?;
    let mut defects = 0;
    for metric in ["max_abs", "rmse"] {
        let bound = bounds[metric]
            .as_f64()
            .context("frozen image context bound missing")?;
        let bad = isolated[metric] > bound || image_control[metric] <= 10.0 * bound;
        defects += usize::from(bad);
        println!(
            "{} N5_M3_LINKED_CONTEXT metric={metric} replay={} bound={bound} image_control={} control_multiple={}",
            if bad { "DEFECT" } else { "PASS" },
            isolated[metric],
            image_control[metric],
            image_control[metric] / bound
        );
    }
    drop(hosts);
    drop(first);
    drop(swapped);
    drop(replay);
    Ok((contexts, defects))
}

#[test]
#[ignore = "requires admitted CUDA, published image/flow/decoder checkpoints and frozen media"]
fn hi3d_linked_image_mesh_gpu() -> Result<()> {
    let model = env_path("FF_HI3D_MODEL")?;
    let output = env_path("FF_HI3D_IMAGE_OUTPUT")?;
    let runtime_path = env_path("FLYINGFISH_RUNTIME_DIR")?;
    std::fs::create_dir_all(&output)?;
    let (contexts, mut defects) = linked_image_contexts()?;
    let mut meshes = Vec::new();
    for (index, support, label) in [
        (0, "cottage", "cottage-A1"),
        (1, "robot_crab", "robot-B1"),
        (2, "cottage", "cottage-A2"),
        (0, "robot_crab", "cottage-image-robot-support-control"),
    ] {
        let mesh = linked_mesh_case(
            &model,
            &runtime_path,
            &output,
            &contexts[index],
            support,
            label,
        )?;
        let empty = mesh.vertices.is_empty() || mesh.faces.is_empty();
        defects += usize::from(empty);
        println!(
            "{} N5_M3_LINKED_NONEMPTY label={label} vertices={} triangles={}",
            if empty { "DEFECT" } else { "PASS" },
            mesh.vertices.len() / 3,
            mesh.faces.len() / 3
        );
        meshes.push(mesh);
    }
    let distinct_media =
        meshes[1].vertices != meshes[3].vertices || meshes[1].faces != meshes[3].faces;
    let distinct_support =
        meshes[0].vertices != meshes[3].vertices || meshes[0].faces != meshes[3].faces;
    defects += usize::from(!distinct_media) + usize::from(!distinct_support);
    println!(
        "{} N5_M3_LINKED_ASSOCIATION image_outputs_differ_at_fixed_support_and_noise={distinct_media} held_image_support_swap_differs={distinct_support}",
        if distinct_media && distinct_support {
            "PASS"
        } else {
            "DEFECT"
        }
    );
    println!(
        "{} N5_M3_LINKED_GATE image_inputs=2 main_runs=3 support_controls=1 encoder_calls=3,3 raw_meshes=4 defects={defects} unforced_equivalence=false hole_fill=false timing=false",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "finite linked pipeline candidate defects");
    Ok(())
}

/// Rerun stability: two full generations of the same case in ONE process,
/// same seed, must produce the bit-identical raw mesh. Guards the group
/// norm's fixed-order moment reduction (and any later ordering regression).
#[test]
#[ignore = "GPU + published models; set FF_HI3D_MODEL, FF_DINOV2_MODEL, FF_CLIP_MODEL, FF_HI3D_GENERATION_REFERENCE, FF_HI3D_IMAGE_PREPARATION_REFERENCE, FLYINGFISH_RUNTIME_DIR"]
fn hi3d_generation_rerun_stability_gpu() -> Result<()> {
    let root = env_path("FF_HI3D_GENERATION_REFERENCE")?;
    let freeze: Value = serde_json::from_slice(&std::fs::read(root.join("FROZEN.json"))?)?;
    let case = freeze["initial"]
        .as_object()
        .context("initial cases")?
        .keys()
        .next()
        .context("no initial case")?
        .to_owned();
    let source = freeze["initial"][&case]["input_mesh"]
        .as_str()
        .context("initial mesh anchor missing")?;
    let mesh = crate::sparse::SparseMesh {
        vertices: f32_tensor(Path::new(source), "vertices")?,
        faces: tensor(Path::new(source), "faces")?
            .values
            .into_iter()
            .map(|v| v as i32)
            .collect(),
    };
    let bytes =
        std::fs::read(env_path("FF_HI3D_IMAGE_PREPARATION_REFERENCE")?.join("inputs.safetensors"))?;
    let images = safetensors::SafeTensors::deserialize(&bytes)?;
    let rgba = images.tensor(&format!("{case}.rgba"))?;
    let orientation = images.tensor(&format!("{case}.orientation"))?;
    let orientation = u8::try_from(i32::from_le_bytes(orientation.data().try_into()?))?;
    let device = Device::new(0)?;
    let mut runs = Vec::new();
    for _ in 0..2 {
        let generation = Hi3DGeneration {
            model: &env_path("FF_HI3D_MODEL")?,
            dino: &env_path("FF_DINOV2_MODEL")?,
            clip: &env_path("FF_CLIP_MODEL")?,
            runtime: &env_path("FLYINGFISH_RUNTIME_DIR")?,
            rgba: rgba.data(),
            dimensions: [rgba.shape()[0], rgba.shape()[1]],
            orientation,
            mesh: &mesh,
            requested_resolution: 512,
            seed: 0,
        };
        let (raw, _) = generation.run(&device)?;
        runs.push((raw.vertices, raw.faces));
    }
    let same = runs[0].0 == runs[1].0 && runs[0].1 == runs[1].1;
    println!(
        "HI3D_RERUN_STABILITY in_process_runs=2 raw_equal={same} vertices={}",
        runs[0].0.len() / 3
    );
    ensure!(same, "in-process reruns differ: kernel nondeterminism");
    Ok(())
}

fn linked_image_cascade(case: &str, requested: u32, processed: bool) -> Result<()> {
    let root = env_path("FF_HI3D_GENERATION_REFERENCE")?;
    let freeze: Value = serde_json::from_slice(&std::fs::read(root.join("FROZEN.json"))?)?;
    let source = freeze["initial"][case]["input_mesh"]
        .as_str()
        .context("initial mesh anchor missing")?;
    let mesh = crate::sparse::SparseMesh {
        vertices: f32_tensor(Path::new(source), "vertices")?,
        faces: tensor(Path::new(source), "faces")?
            .values
            .into_iter()
            .map(|v| v as i32)
            .collect(),
    };
    let bytes =
        std::fs::read(env_path("FF_HI3D_IMAGE_PREPARATION_REFERENCE")?.join("inputs.safetensors"))?;
    let images = safetensors::SafeTensors::deserialize(&bytes)?;
    let rgba = images.tensor(&format!("{case}.rgba"))?;
    let orientation = images.tensor(&format!("{case}.orientation"))?;
    ensure!(
        rgba.dtype() == Dtype::U8 && rgba.shape().len() == 3 && rgba.shape()[2] == 4,
        "RGBA fixture layout mismatch"
    );
    let generation = Hi3DGeneration {
        model: &env_path("FF_HI3D_MODEL")?,
        dino: &env_path("FF_DINOV2_MODEL")?,
        clip: &env_path("FF_CLIP_MODEL")?,
        runtime: &env_path("FLYINGFISH_RUNTIME_DIR")?,
        rgba: rgba.data(),
        dimensions: [rgba.shape()[0], rgba.shape()[1]],
        orientation: u8::try_from(i32::from_le_bytes(orientation.data().try_into()?))?,
        mesh: &mesh,
        requested_resolution: requested,
        seed: 0,
    };
    let device = Device::new(0)?;
    let (raw, achieved) = if processed {
        generation.run_processed(&device)?
    } else {
        generation.run(&device)?
    };
    ensure!(
        achieved == requested,
        "generation returned the wrong resolution"
    );
    if processed {
        let root = env_path("FF_HI3D_QEM_REFERENCE")?;
        let frozen: Value = serde_json::from_slice(&std::fs::read(root.join("FROZEN.json"))?)?;
        let old: Value = serde_json::from_slice(&std::fs::read(
            frozen["previous_operator_freeze"]
                .as_str()
                .context("normalization freeze missing")?,
        )?)?;
        let key = format!(
            "{}{requested}",
            if case == "robot_crab" { "robot" } else { case }
        );
        let tau = old["float_cells"][format!("{key}.normalize")]["tau"]["max_abs"]
            .as_f64()
            .context("normalization floor missing")?;
        let points = raw.vertices.as_chunks::<3>().0;
        let mean: [f64; 3] = std::array::from_fn(|i| {
            points.iter().map(|p| f64::from(p[i])).sum::<f64>() / points.len() as f64
        });
        let radius = points
            .iter()
            .map(|p| p.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt())
            .fold(0.0, f64::max);
        let minimum = frozen["cases"][&key]["minimum_output_faces"]
            .as_u64()
            .context("minimum output count missing")? as usize;
        let maximum = frozen["cases"][&key]["target_faces"]
            .as_u64()
            .context("output target missing")? as usize;
        ensure!(
            (minimum..=maximum).contains(&(raw.faces.len() / 3))
                && mean.iter().all(|v| v.abs() <= tau)
                && (radius - 1.0).abs() <= 3.0f64.sqrt() * tau,
            "processed generation output count or normalization defect"
        );
        ensure!(
            (radius * 0.5 - 1.0).abs() > 10.0 * 3.0f64.sqrt() * tau,
            "processed scale control does not discriminate"
        );
        println!(
            "PASS N5_M6_PROCESSED_ENTRY case={case} requested={requested} vertices={} faces={} mean={mean:?} radius={radius} scale_control_multiple={} timing=false",
            points.len(),
            raw.faces.len() / 3,
            (radius * 0.5 - 1.0).abs() / (3.0f64.sqrt() * tau)
        );
    }
    let suffix = if processed { "-processed" } else { "" };
    let output = env_path("FF_HI3D_IMAGE_OUTPUT")?.join(format!("{case}-{requested}{suffix}"));
    std::fs::create_dir_all(&output)?;
    let vertices = raw
        .vertices
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    let faces = raw
        .faces
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    safetensors::tensor::serialize_to_file(
        BTreeMap::from([
            (
                "vertices",
                safetensors::tensor::TensorView::new(
                    Dtype::F32,
                    vec![raw.vertices.len() / 3, 3],
                    &vertices,
                )?,
            ),
            (
                "faces",
                safetensors::tensor::TensorView::new(
                    Dtype::I32,
                    vec![raw.faces.len() / 3, 3],
                    &faces,
                )?,
            ),
        ]),
        None,
        &output.join("native.safetensors"),
    )?;
    if !processed {
        println!(
            "PASS N5_M5_GENERATION case={case} requested={requested} achieved={achieved} initial_support=mesh_derived vertices={} faces={} raw=true topology_equivalence=false timing=false",
            raw.vertices.len() / 3,
            raw.faces.len() / 3
        );
    }
    cascade_resources(case)
}

fn cascade_resources(case: &str) -> Result<()> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    ensure!(
        unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } == 0,
        "native cascade getrusage failed"
    );
    let usage = unsafe { usage.assume_init() };
    println!(
        "N5_M4_NATIVE_RESOURCES case={case} peak_host_ru_maxrss_KiB={} proc_io={:?}",
        usage.ru_maxrss,
        std::fs::read_to_string("/proc/self/io")?
    );
    Ok(())
}

#[test]
#[ignore = "requires admitted CUDA and published image/flow/decoder weights"]
fn hi3d_linked_cascade_cottage_gpu() -> Result<()> {
    linked_image_cascade("cottage", 1024, false)
}
#[test]
#[ignore = "requires admitted CUDA and published image/flow/decoder weights"]
fn hi3d_linked_cascade_robot_gpu() -> Result<()> {
    linked_image_cascade("robot_crab", 1536, false)
}

#[test]
fn hi3d_generation_rejects_zero_extent() -> Result<()> {
    let mesh = crate::sparse::SparseMesh {
        vertices: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        faces: vec![0, 0, 0],
    };
    let path = Path::new("");
    let request = Hi3DGeneration {
        model: path,
        dino: path,
        clip: path,
        runtime: path,
        rgba: &[0, 0, 0, 255],
        dimensions: [1, 1],
        orientation: 1,
        mesh: &mesh,
        requested_resolution: 512,
        seed: 0,
    };
    request.validate()?;
    let point = crate::sparse::SparseMesh {
        vertices: vec![0.25; 9],
        faces: vec![0, 1, 2],
    };
    ensure!(
        Hi3DGeneration {
            mesh: &point,
            ..request
        }
        .validate()
        .is_err(),
        "finite zero-extent mesh accepted"
    );
    println!(
        "PASS N5_M5_INPUT_CONTRACT positive_extent=true degenerate_faces_retained=true zero_extent_rejected=true CUDA_initialized=false"
    );
    Ok(())
}

fn generation_score(
    label: &str,
    actual: &[f64],
    expected: &[f64],
    tau: &Value,
    control: bool,
) -> Result<bool> {
    let observed = metrics(actual, expected)?;
    let mut valid = true;
    for metric in ["max_abs", "rmse"] {
        let bound = tau[metric]
            .as_f64()
            .context("frozen refinement bound missing")?;
        ensure!(
            bound.is_finite() && bound > 0.0,
            "invalid frozen refinement bound"
        );
        let pass = if control {
            observed[metric] > 10.0 * bound
        } else {
            observed[metric] <= bound
        };
        valid &= pass;
        println!(
            "{} N5_M5_SCORE label={label} metric={metric} observed={} tau={bound} control={control} multiple={}",
            if pass { "PASS" } else { "DEFECT" },
            observed[metric],
            observed[metric] / bound
        );
    }
    Ok(valid)
}

#[test]
#[ignore = "requires admitted CUDA and frozen initial geometry"]
fn hi3d_generation_initial_support_gpu() -> Result<()> {
    let root = env_path("FF_HI3D_GENERATION_REFERENCE")?;
    let freeze: Value = serde_json::from_slice(&std::fs::read(root.join("FROZEN.json"))?)?;
    ensure!(
        freeze["status"] == "FROZEN_REFERENCE_VALID" && freeze["native_candidates"] == 0,
        "invalid initial geometry freeze"
    );
    let device = Device::new(0)?;
    let mut defects = 0;
    for case in ["cottage", "robot_crab", "open_loop"] {
        let frozen = &freeze["initial"][case];
        let mesh_path = Path::new(
            frozen["input_mesh"]
                .as_str()
                .context("initial input missing")?,
        );
        let mesh = crate::sparse::SparseMesh {
            vertices: f32_tensor(mesh_path, "vertices")?,
            faces: tensor(mesh_path, "faces")?
                .values
                .into_iter()
                .map(|v| v as i32)
                .collect(),
        };
        let (free, total) = device.ctx.mem_get_info()?;
        let used = device.memory_used()?;
        let budget = [free, used, total - total / 8];
        let (grid, voxels) = adaptive_mesh_support(&device, &mesh, 64, 80000, usize::MAX, budget)?;
        let coordinates = tensor(
            Path::new(
                frozen["exact"]["coordinates"]["path"]
                    .as_str()
                    .context("coordinate anchor missing")?,
            ),
            "coordinates",
        )?;
        let face_counts = tensor(
            Path::new(
                frozen["exact"]["face_counts"]["path"]
                    .as_str()
                    .context("count anchor missing")?,
            ),
            "face_counts",
        )?;
        let offsets = tensor(
            Path::new(
                frozen["exact"]["offsets"]["path"]
                    .as_str()
                    .context("offset anchor missing")?,
            ),
            "offsets",
        )?;
        let faces = tensor(
            Path::new(
                frozen["exact"]["faces"]["path"]
                    .as_str()
                    .context("face anchor missing")?,
            ),
            "faces",
        )?;
        let expected_grid = frozen["reference_census"]["accepted_grid"]
            .as_u64()
            .context("accepted initial grid missing")?;
        let exact = grid as u64 == expected_grid
            && coordinates.shape == [voxels.sites.coordinates().len(), 3]
            && coordinates
                .values
                .iter()
                .zip(voxels.sites.coordinates().iter().flat_map(|p| &p[1..]))
                .all(|(&a, &b)| a == b as f64)
            && face_counts.values.len() == voxels.face_counts.len()
            && face_counts
                .values
                .iter()
                .zip(&voxels.face_counts)
                .all(|(&a, &b)| a == b as f64)
            && offsets.values.len() == voxels.voxel_offsets.len()
            && offsets
                .values
                .iter()
                .zip(&voxels.voxel_offsets)
                .all(|(&a, &b)| a == b as f64)
            && faces.values.len() == voxels.voxel_faces.len()
            && faces
                .values
                .iter()
                .zip(&voxels.voxel_faces)
                .all(|(&a, &b)| a == b as f64);
        defects += usize::from(!exact);
        println!(
            "{} N5_M5_INITIAL_EXACT case={case} grid={grid} coordinates={} face_counts={} offsets={} face_ids={} all_records_compared=true",
            if exact { "PASS" } else { "DEFECT" },
            voxels.sites.coordinates().len(),
            voxels.face_counts.len(),
            voxels.voxel_offsets.len(),
            voxels.voxel_faces.len()
        );
        let frame = tensor(
            Path::new(
                frozen["frame"]["anchor"]["path"]
                    .as_str()
                    .context("frame anchor missing")?,
            ),
            "frame",
        )?;
        let matrix = voxels.sites.unit_ball_frame()?;
        defects += usize::from(!generation_score(
            &format!("{case}.frame"),
            &matrix
                .as_flattened()
                .iter()
                .map(|&v| v as f64)
                .collect::<Vec<_>>(),
            &frame.values,
            &frozen["frame"]["tau"],
            false,
        )?);
        let baseline: BTreeSet<_> = voxels.sites.coordinates().iter().copied().collect();
        let emissions = voxels.voxel_faces.len();
        drop(voxels);
        drop(coordinates);
        drop(face_counts);
        drop(offsets);
        drop(faces);
        let wrong = triangle_voxels(&device, &mesh, grid, 0, usize::MAX, budget)?;
        let changed = baseline
            .symmetric_difference(&wrong.sites.coordinates().iter().copied().collect())
            .count();
        defects += usize::from(changed == 0);
        let wrong_frame = wrong.sites.unit_ball_frame()?;
        defects += usize::from(!generation_score(
            &format!("{case}.frame.pad0"),
            &wrong_frame
                .as_flattened()
                .iter()
                .map(|&v| v as f64)
                .collect::<Vec<_>>(),
            &frame.values,
            &frozen["frame"]["tau"],
            true,
        )?);
        println!(
            "{} N5_M5_INITIAL_CONTROL case={case} membership_changes={changed}",
            if changed > 0 { "PASS" } else { "DEFECT" }
        );
        drop(wrong);
        if case == "open_loop" {
            ensure!(
                triangle_voxels(&device, &mesh, grid, 3, emissions - 1, budget)
                    .err()
                    .is_some_and(|e| e.to_string().starts_with("triangle emission needs")),
                "short emission capacity was accepted"
            );
            println!(
                "PASS N5_M5_INITIAL_CAPACITY required={emissions} capacity={} rejected_before_emit=true",
                emissions - 1
            );
        }
    }
    ensure!(
        defects == 0,
        "initial geometry candidate defects: {defects}"
    );
    println!(
        "PASS N5_M5_INITIAL_GATE cases=3 complete_discrete_banks=12 frame_cells=3 controls=3 capacity_controls=1 defects=0 timing=false"
    );
    Ok(())
}

#[test]
#[ignore = "requires admitted CUDA and frozen first-forward inputs"]
fn hi3d_generation_first_forward_gpu() -> Result<()> {
    generation_first_forward(0)
}

#[test]
#[ignore = "requires both admitted CUDA devices and frozen first-forward inputs"]
fn hi3d_generation_selected_device_gpu() -> Result<()> {
    generation_first_forward(1)
}

fn generation_first_forward(ordinal: usize) -> Result<()> {
    let root = env_path("FF_HI3D_GENERATION_REFERENCE")?;
    let freeze: Value = serde_json::from_slice(&std::fs::read(root.join("FROZEN.json"))?)?;
    ensure!(
        freeze["status"] == "FROZEN_REFERENCE_VALID" && freeze["native_candidates"] == 0,
        "invalid first-forward freeze"
    );
    let model = env_path("FF_HI3D_MODEL")?;
    let runtime = env_path("FLYINGFISH_RUNTIME_DIR")?;
    let mut defects = 0;
    for case in ["cottage", "robot_crab"] {
        let cell = &freeze["flow"][case];
        let source = Path::new(
            cell["common_input"]["path"]
                .as_str()
                .context("first-forward source missing")?,
        );
        let grid = decoder_coordinates(source, "coordinates")?
            .iter()
            .map(|p| [p[1], p[2], p[3]])
            .collect::<Vec<_>>();
        let noise = f32_tensor(source, "state")?;
        let context = f32_tensor(source, "context")?;
        let time = f32_tensor(source, "timestep")?;
        ensure!(
            time.len() == 1 && noise.len() == grid.len() * 32,
            "first-forward input extent differs"
        );
        let anchor = tensor(
            Path::new(
                cell["anchor"]["path"]
                    .as_str()
                    .context("velocity anchor missing")?,
            ),
            "velocity",
        )?;
        let device = Device::new(ordinal)?;
        let device_context = device.stream.clone_htod(&context)?;
        if ordinal != 0 {
            let wrong_device = Device::new(0)?;
            let wrong_flow = Flow::<f16>::open_hi3d(
                &wrong_device,
                &model,
                "transformer_512",
                &runtime,
                &grid,
                64,
                7 << 30,
            )?;
            ensure!(
                wrong_flow
                    .conditioning_device(&device_context, &grid)
                    .is_err(),
                "wrong-device conditioning was accepted"
            );
            println!(
                "PASS N5_M5_DEVICE_SELECTION_CONTROL case={case} selected_ordinal={ordinal} wrong_ordinal=0 rejected=true timing=false"
            );
        }
        for control in [false, true] {
            let grid = grid
                .iter()
                .map(|p| if control { [p[2], p[1], p[0]] } else { *p })
                .collect::<Vec<_>>();
            let open = || {
                Flow::<f16>::open_hi3d(
                    &device,
                    &model,
                    "transformer_512",
                    &runtime,
                    &grid,
                    64,
                    7 << 30,
                )
            };
            if !control {
                drop(open()?);
            }
            let first = open()?;
            let first_workspace =
                first.io.as_ref().context("flow IO missing")?.blocks[2].conv[0].workspace_bytes();
            drop(first);
            let mut flow = open()?;
            let repeated_workspace =
                flow.io.as_ref().context("flow IO missing")?.blocks[2].conv[0].workspace_bytes();
            ensure!(
                first_workspace == repeated_workspace,
                "consecutive flow setup changed gather capacity"
            );
            println!(
                "PASS N5_M5_CONSECUTIVE_SETUP case={case} control={control} ordinal={ordinal} workspace_bytes={repeated_workspace} repeat_equal=true timing=false"
            );
            device.stream.synchronize()?;
            let (free_after_setup, total) = device.ctx.mem_get_info()?;
            ensure!(
                total - free_after_setup <= 8 << 30,
                "consecutive flow setup exceeded the device lease"
            );
            ensure!(
                flow.device.ctx == device.ctx
                    && flow.device.stream.as_ref() == device.stream.as_ref()
                    && flow.device.upload.as_ref() == device.upload.as_ref(),
                "flow did not retain selected device and streams"
            );
            let conditioning = flow.conditioning_device(&device_context, &grid)?;
            flow.set_times(&time)?;
            flow.prepare_contexts(&[&conditioning])?;
            let input = flow.device.stream.clone_htod(&noise)?;
            let mut output = flow.device.stream.alloc_zeros::<f32>(noise.len())?;
            flow.forward(&input, 0, &conditioning, &mut output)?;
            if !control {
                flow_padded_identity(&mut flow, &input, &conditioning, &mut output, &mut defects)?;
            }
            let actual = flow
                .device
                .stream
                .clone_dtoh(&output)?
                .into_iter()
                .map(f64::from)
                .collect::<Vec<_>>();
            defects += usize::from(!generation_score(
                &format!("{case}.velocity"),
                &actual,
                &anchor.values,
                &cell["tau"],
                control,
            )?);
            println!(
                "N5_M5_FIRST_FORWARD_EXECUTION case={case} control={control} ordinal={ordinal} context_and_streams_retained=true free_after_setup={free_after_setup} total_device_bytes={total} lease_bytes={} rows={} pooled_rows={} timestep={} common_state_and_context=true attention=D96 timing=false",
                8u64 << 30,
                grid.len(),
                flow.rows,
                time[0]
            );
        }
    }
    ensure!(defects == 0, "first-forward candidate defects: {defects}");
    println!("PASS N5_M5_FIRST_FORWARD_GATE cells=2 controls=2 defects=0 timing=false");
    Ok(())
}

#[test]
#[ignore = "requires admitted CUDA and published image/flow/decoder weights"]
fn hi3d_generation_cottage_512_gpu() -> Result<()> {
    linked_image_cascade("cottage", 512, false)
}
#[test]
#[ignore = "requires admitted CUDA and published image/flow/decoder weights"]
fn hi3d_generation_robot_512_gpu() -> Result<()> {
    linked_image_cascade("robot_crab", 512, false)
}

#[test]
#[ignore = "requires admitted CUDA and published image/flow/decoder weights"]
fn hi3d_generation_processed_512_gpu() -> Result<()> {
    linked_image_cascade("cottage", 512, true)
}
