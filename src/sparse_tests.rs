use super::*;
use crate::checkpoint::MappedCheckpoint;
use std::collections::BTreeMap;
use std::path::Path;

#[test]
#[ignore = "requires published cascade coordinate fixtures; CPU only"]
fn sparse_cascade_quantization_matches_published_coordinates() -> Result<()> {
    for (key, resolution, input_rows, output_rows) in [
        (
            "FF_PIXAL_PIPELINE_COTTAGE_1536_REFERENCE",
            1536,
            1_106_372,
            26_702,
        ),
        (
            "FF_PIXAL_PIPELINE_ROBOT_CRAB_1408_REFERENCE",
            1408,
            2_040_175,
            43_632,
        ),
        (
            "FF_PIXAL_PIPELINE_MULTIVIEW_1024_REFERENCE",
            1024,
            1_185_392,
            17_324,
        ),
    ] {
        let dir = std::env::var_os(key).with_context(|| format!("{key} required"))?;
        let read = |stem: &str, name: &str, rows: usize| -> Result<Vec<[i32; 4]>> {
            let bank = MappedCheckpoint::open_component(Path::new(&dir), stem)?;
            ensure!(
                bank.tensor(name)?.shape() == [rows, 4],
                "invalid cascade coordinate extent"
            );
            Ok(integers(&bank, name)?.as_chunks::<4>().0.to_vec())
        };
        let input = read(
            "shape_slat_decoder.blocks.3.4-call0-fixed-input",
            "output.0.coords",
            input_rows,
        )?;
        let expected = read("shape_slat-1-inputs", "noise.coords", output_rows)?;
        let actual = SparseSites::new(input)?.round_unique(512, resolution / 16)?;
        ensure!(
            actual.coordinates() == expected,
            "cascade coordinate mismatch for {key}"
        );
        for (index, &point) in expected.iter().enumerate() {
            ensure!(
                actual.row(point) == Some(index as i32),
                "cascade lookup mismatch for {key}"
            );
        }
    }
    Ok(())
}

fn full_quadric(q: Quadric) -> [f64; 16] {
    let q = q.0;
    [
        q[0], q[1], q[2], q[3], q[1], q[4], q[5], q[6], q[2], q[5], q[7], q[8], q[3], q[6], q[8],
        q[9],
    ]
}

fn qem_initial(points: &[[f64; 3]], faces: &[[i32; 3]]) -> Vec<Quadric> {
    let mut q = vec![Quadric::default(); points.len()];
    for triangle in faces {
        let [a, b, c] = triangle.map(|v| points[v as usize]);
        let n = vector_cross(vector_sub(b, a), vector_sub(c, a));
        let length = vector_dot(n, n).sqrt();
        let n = n.map(|v| v / length);
        let plane = Quadric::plane([n[0], n[1], n[2], -vector_dot(n, a)]);
        for &v in triangle {
            q[v as usize] = q[v as usize].add(plane);
        }
    }
    q
}

fn qem_wrong(mut q: Quadric) -> Quadric {
    for i in [1, 2, 3, 5, 6, 8] {
        q.0[i] *= 0.5;
    }
    q
}

fn qem_float(
    name: &str,
    actual: &[f64],
    expected: &[f64],
    control: &[f64],
    field: &serde_json::Value,
) -> Result<usize> {
    ensure!(
        actual.len() == expected.len() && actual.len() == control.len() && !actual.is_empty(),
        "quadric field extent mismatch"
    );
    let error_pair = crate::verify::max_abs_rmse(&format!("sparse.qem.{name}"), actual, expected)?;
    let bad_pair =
        crate::verify::max_abs_rmse(&format!("sparse.qem.{name}.control"), control, expected)?;
    let error = [error_pair.0, error_pair.1];
    let bad = [bad_pair.0, bad_pair.1];
    let tau = [
        field["tau"]["max_abs"]
            .as_f64()
            .context("QEM max floor missing")?,
        field["tau"]["RMS"]
            .as_f64()
            .context("QEM RMS floor missing")?,
    ];
    ensure!(
        (0..2).all(|i| bad[i] > 10.0 * tau[i]),
        "QEM control does not discriminate {name}"
    );
    let defects = usize::from((0..2).any(|i| error[i] > tau[i]));
    println!(
        "N5_M6_QEM_FLOAT cell={name} max_abs={} RMS={} control_max_multiple={} control_RMS_multiple={} defects={defects}",
        error[0],
        error[1],
        bad[0] / tau[0],
        bad[1] / tau[1]
    );
    Ok(defects)
}

fn qem_reference() -> Result<(std::path::PathBuf, serde_json::Value)> {
    let root = std::path::PathBuf::from(
        std::env::var("FF_HI3D_QEM_REFERENCE").context("FF_HI3D_QEM_REFERENCE required")?,
    );
    let frozen = serde_json::from_slice(&std::fs::read(root.join("FROZEN.json"))?)?;
    Ok((root, frozen))
}

fn qem_resources() -> Result<()> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    ensure!(
        unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) } == 0,
        "mesh gate getrusage failed"
    );
    let usage = unsafe { usage.assume_init() };
    println!(
        "N5_M6_QEM_HOST ru_maxrss_KiB={} GPU_runs=0 timing=false",
        usage.ru_maxrss
    );
    Ok(())
}

#[test]
fn mesh_qem_queue_and_link_indices() -> Result<()> {
    let mut queue = EdgeQueue::new(97);
    let mut expected = BTreeMap::new();
    for i in 0..97u32 {
        let cost = ((i * 67) % 97) as f64;
        queue.set(i, cost);
        expected.insert(i, cost);
    }
    for i in 0..388u32 {
        let slot = (i * 31) % 97;
        if i % 3 == 0 {
            queue.remove(slot);
            expected.remove(&slot);
        } else {
            let cost = ((i * 43) % 103) as f64;
            queue.set(slot, cost);
            expected.insert(slot, cost);
        }
        assert!(queue.heap.len() <= 97 && queue.peak <= 97);
    }
    let mut order = expected.into_iter().collect::<Vec<_>>();
    order.sort_by(|(a, x), (b, y)| x.total_cmp(y).then(a.cmp(b)));
    for (slot, cost) in order {
        assert_eq!(queue.pop(), Some((slot, cost)));
    }
    assert!(queue.pop().is_none());
    let mut mesh = SparseMesh {
        vertices: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        faces: vec![0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3],
    };
    let mut state = MeshDecimator::new(&mesh)?;
    assert!(!state.protected.iter().any(|&v| v));
    state.star(0, 1);
    assert!(!state.link_valid(0, 1));
    let original = mesh.faces.clone();
    assert!(mesh.simplify(2).is_err());
    assert_eq!(mesh.faces, original);
    assert_eq!(mesh.simplify(4)?.0, vec![0, 1, 2, 3]);
    let source = SurfaceMesh {
        points: vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        faces: vec![[0, 1, 2]],
    };
    let mut candidate = SurfaceMesh {
        points: source.points[..3].to_vec(),
        faces: vec![[0, 1, 2]],
    };
    assert_eq!(
        qem_inherited_faces(&source, &candidate, &[0, 1, 2])?,
        vec![true]
    );
    assert_eq!(
        qem_inherited_faces(&source, &candidate, &[0, 1, 3])?,
        vec![false]
    );
    candidate.points[2][1] = f64::from_bits(1.0f64.to_bits() + 1);
    assert_eq!(
        qem_inherited_faces(&source, &candidate, &[0, 1, 2])?,
        vec![false]
    );
    candidate.points = source.points[..3]
        .iter()
        .map(|p| [p[0] + 32.0, p[1], p[2]])
        .collect();
    assert_eq!(
        qem_inherited_faces(&source, &candidate, &[0, 1, 2])?,
        vec![false]
    );
    Ok(())
}

#[test]
fn mesh_qem_dirty_star_changes_output() -> Result<()> {
    let n = 6i32;
    let mut vertices = Vec::new();
    for y in 0..n {
        for x in 0..n {
            vertices.extend([x as f32, y as f32, (x * y) as f32 * 0.15]);
        }
    }
    let mut faces = Vec::new();
    for y in 0..n - 1 {
        for x in 0..n - 1 {
            let a = y * n + x;
            let b = a + 1;
            let c = a + n;
            let d = c + 1;
            faces.extend([a, b, d, a, d, c]);
        }
    }
    let source = SparseMesh { vertices, faces };
    let target = source.faces.len() / 3 - 4;
    let decimate = |dirty: Option<usize>| -> Result<_> {
        let mut state = MeshDecimator::new(&source)?;
        state.dirty_star_at = dirty;
        state.run(target, |_, _, _, _| Ok(()))?;
        let contractions = state.contractions;
        let (mesh, ancestry, _) = state.finish()?;
        Ok((mesh.vertices, mesh.faces, ancestry, contractions))
    };
    let (vertices, faces, ancestry, contractions) = decimate(None)?;
    let (dirty_vertices, dirty_faces, dirty_ancestry, _) = decimate(Some(1))?;
    ensure!(
        contractions >= 2,
        "patch accepted {contractions} contractions"
    );
    ensure!(
        vertices != dirty_vertices,
        "dirty star left vertices unchanged"
    );
    ensure!(faces != dirty_faces, "dirty star left faces unchanged");
    ensure!(
        ancestry != dirty_ancestry,
        "dirty star left ancestry unchanged"
    );
    Ok(())
}

#[test]
#[ignore]
fn sparse_mesh_qem_definition_cpu() -> Result<()> {
    let (root, frozen) = qem_reference()?;
    let analytic = &frozen["analytic"];
    let fields = &analytic["given_edge_math_fields"];
    let old_file = Path::new(
        analytic["existing_given_edge_math_floors"]
            .as_str()
            .context("operator freeze missing")?,
    );
    let old = old_file
        .parent()
        .context("operator fixture parent missing")?;
    let mut cells = 0;
    let mut defects = 0;
    for label in ["asymmetric_tetrahedron", "asymmetric_octahedron"] {
        let name = format!("{label}.initial_quadric");
        let arm = Path::new(
            fields[&name]["provenance"][0]
                .as_str()
                .context("quadric provenance missing")?,
        )
        .parent()
        .context("quadric arm missing")?;
        let bank = fixture(&old.join(arm).join(format!("{label}-input.safetensors")))?;
        let p = mesh_values(&bank, "vertices")?;
        let f = integers(&bank, "faces")?;
        let mesh = SparseMesh {
            vertices: p.iter().map(|&x| x as f32).collect(),
            faces: f,
        };
        let state = MeshDecimator::new(&mesh)?;
        let expected = fixture(
            &old.join(arm)
                .join(format!("{label}-definition-quadrics.safetensors")),
        )?;
        let expected = mesh_values(&expected, "quadric_f64")?;
        let actual: Vec<_> = state
            .quadrics
            .iter()
            .copied()
            .flat_map(full_quadric)
            .collect();
        let control: Vec<_> = state
            .quadrics
            .iter()
            .copied()
            .map(qem_wrong)
            .flat_map(full_quadric)
            .collect();
        defects += qem_float(&name, &actual, &expected, &control, &fields[&name])?;
        cells += 1;
        let records: serde_json::Value = serde_json::from_slice(&std::fs::read(
            old.join(arm).join("FRESH_COLLAPSE_ASSOCIATION.json"),
        )?)?;
        let name = format!("{label}.fresh_position_given_edge");
        let mut actual = Vec::new();
        let mut expected = Vec::new();
        let mut control = Vec::new();
        for row in records.as_array().context("fresh edge records missing")? {
            if row["case"].as_str() != Some(label) {
                continue;
            }
            let ids = row["inferred_lost_vertices"]
                .as_array()
                .context("source edge missing")?;
            let q = state.quadrics[ids[0].as_u64().context("source vertex missing")? as usize]
                .add(state.quadrics[ids[1].as_u64().context("source vertex missing")? as usize]);
            actual.extend(q.stationary().context("fresh edge matrix singular")?);
            control.extend(
                qem_wrong(q)
                    .stationary()
                    .context("control matrix singular")?,
            );
            expected.extend(
                row["publisher_position"]
                    .as_array()
                    .context("publisher position missing")?
                    .iter()
                    .map(|v| v.as_f64().unwrap()),
            );
        }
        defects += qem_float(&name, &actual, &expected, &control, &fields[&name])?;
        cells += 1;
    }
    let prefix = Path::new(
        fields["prefix1.position_given_edge"]["provenance"][0]
            .as_str()
            .context("prefix provenance missing")?,
    )
    .parent()
    .context("prefix arm missing")?;
    let first = fixture(&old.join(prefix).join("step-001.safetensors"))?;
    let points = mesh_values(&first, "vertices")?;
    let faces = integers(&first, "faces")?;
    let mut q = qem_initial(points.as_chunks::<3>().0, faces.as_chunks::<3>().0);
    for step in 1..=40 {
        let bank = fixture(&old.join(prefix).join(format!("step-{step:03}.safetensors")))?;
        let name = format!("prefix{step}.quadric_hypothesis");
        let actual: Vec<_> = q.iter().copied().flat_map(full_quadric).collect();
        let control: Vec<_> = q
            .iter()
            .copied()
            .map(qem_wrong)
            .flat_map(full_quadric)
            .collect();
        defects += qem_float(
            &name,
            &actual,
            &mesh_values(&bank, "accumulated_quadric_hypothesis")?,
            &control,
            &fields[&name],
        )?;
        let ids = integers(&bank, "source_edge")?;
        ensure!(ids.len() == 2, "prescribed edge extent differs");
        let merged = q[ids[0] as usize].add(q[ids[1] as usize]);
        let name = format!("prefix{step}.position_given_edge");
        defects += qem_float(
            &name,
            &merged.stationary().context("prefix matrix singular")?,
            &mesh_values(&bank, "publisher_position")?,
            &qem_wrong(merged)
                .stationary()
                .context("prefix control matrix singular")?,
            &fields[&name],
        )?;
        let points = mesh_values(&bank, "vertices")?;
        let points = points.as_chunks::<3>().0;
        let next = mesh_values(&bank, "next_vertices")?;
        q = next
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| {
                points
                    .iter()
                    .position(|old| old == p)
                    .map_or(merged, |i| q[i])
            })
            .collect();
        cells += 2;
    }
    let exact = fixture(
        &root.join(
            analytic["exact_new"]
                .as_str()
                .context("exact analytic fixture missing")?,
        ),
    )?;
    let planes = mesh_values(&exact, "planes")?;
    let q = planes
        .as_chunks::<4>()
        .0
        .iter()
        .fold(Quadric::default(), |q, &p| q.add(Quadric::plane(p)));
    ensure!(
        full_quadric(q).as_slice() == mesh_values(&exact, "summed_quadric")?,
        "axis-plane quadric differs"
    );
    let point = q.stationary().context("axis matrix singular")?;
    ensure!(
        point.as_slice() == mesh_values(&exact, "expected_point")? && q.energy(point) == 0.0,
        "axis minimizer differs"
    );
    let wrong = qem_wrong(q).stationary().context("axis control singular")?;
    ensure!(q.energy(wrong) == 3.5, "cross-term control not detected");
    let segment = mesh_values(&exact, "segment")?;
    let singular = Quadric::plane([0.0, 0.0, 1.0, -2.0]);
    ensure!(
        singular.stationary().is_none()
            && singular
                .segment(segment[..3].try_into()?, segment[3..].try_into()?)
                .as_slice()
                == mesh_values(&exact, "segment_minimizer")?,
        "singular segment minimizer differs"
    );
    let flat = mesh_values(&exact, "flat_segment")?;
    for t in [0.0, 0.5, 1.0] {
        ensure!(
            singular.energy(std::array::from_fn(
                |i| flat[i] + t * (flat[i + 3] - flat[i])
            )) == 0.0,
            "flat minimizer not stationary"
        );
    }
    ensure!(cells == 84, "analytic cell coverage differs");
    println!(
        "{} N5_M6_QEM_MATH cells={cells} defects={defects} prescribed_edges=40 control=half_cross_terms timing=false",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "quadric arithmetic defects");
    Ok(())
}

#[test]
#[ignore]
fn sparse_mesh_qem_production_cpu() -> Result<()> {
    let (root, frozen) = qem_reference()?;
    let case = std::env::var("FF_HI3D_QEM_CASE").context("FF_HI3D_QEM_CASE required")?;
    let cell = &frozen["cases"][&case];
    let source = fixture(&root.join(cell["D"].as_str().context("QEM source missing")?))?;
    let mut mesh = SparseMesh {
        vertices: mesh_values(&source, "vertices")?
            .into_iter()
            .map(|v| v as f32)
            .collect(),
        faces: integers(&source, "faces")?,
    };
    let raw = fixture(Path::new(
        cell["raw_input"].as_str().context("raw input missing")?,
    ))?;
    let mut raw_mesh = SparseMesh {
        vertices: mesh_values(&raw, "vertices")?
            .into_iter()
            .map(|v| v as f32)
            .collect(),
        faces: integers(&raw, "faces")?,
    };
    raw_mesh.fill_holes(
        raw_mesh
            .faces
            .len()
            .checked_mul(4)
            .context("fill capacity overflow")?
            / 3,
    )?;
    raw_mesh.filter_components(0.005)?;
    ensure!(
        raw_mesh.vertices == mesh.vertices && raw_mesh.faces == mesh.faces,
        "full native fill/filter handoff differs from frozen D"
    );
    mesh = raw_mesh;
    drop(raw);
    drop(source);
    let target = cell["target_faces"]
        .as_u64()
        .context("target face count missing")? as usize;
    let mut state = MeshDecimator::new(&mesh)?;
    let census = fixture(
        &root.join(
            cell["census_fixture"]
                .as_str()
                .context("census fixture missing")?,
        ),
    )?;
    let expected_protected = integers(&census, "protected_vertices")?;
    let actual_protected = state
        .protected
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| p.then_some(i as i32))
        .collect::<Vec<_>>();
    let mut audit_defects = usize::from(expected_protected != actual_protected);
    let normals = mesh_values(&census, "original_normals")?;
    let mut inherited = state.quadrics.clone();
    let mut adjacency = vec![Vec::<u32>::new(); state.points.len()];
    for (f, t) in mesh.faces.as_chunks::<3>().0.iter().enumerate() {
        for &v in t {
            adjacency[v as usize].push(f as u32);
        }
    }
    let mut observed = 0;
    let mut minimum_original_cosine = 1.0f64;
    state.run(target, |s, a, b, point| {
        audit_defects += usize::from(
            s.quadrics[a as usize].0 != inherited[a as usize].0
                || s.quadrics[b as usize].0 != inherited[b as usize].0,
        );
        inherited[a as usize] = inherited[a as usize].add(inherited[b as usize]);
        let mut expected = adjacency[a as usize].clone();
        expected.extend(&adjacency[b as usize]);
        expected.sort_unstable();
        expected.dedup();
        audit_defects += usize::from(expected != s.star_faces);
        for &f in &expected {
            let old: [i32; 3] = mesh.faces[3 * f as usize..3 * f as usize + 3].try_into()?;
            let removed = old.contains(&(a as i32)) && old.contains(&(b as i32));
            if !removed {
                let previous = old
                    .map(|v| std::array::from_fn(|i| f64::from(mesh.vertices[3 * v as usize + i])));
                let next = old.map(|v| {
                    if v as u32 == a || v as u32 == b {
                        point
                    } else {
                        std::array::from_fn(|i| f64::from(mesh.vertices[3 * v as usize + i]))
                    }
                });
                for (&v, p) in old.iter().zip(previous) {
                    audit_defects += usize::from(s.points[v as usize] != p);
                }
                let n = vector_cross(vector_sub(next[1], next[0]), vector_sub(next[2], next[0]));
                let length = vector_dot(n, n).sqrt();
                let original: [f64; 3] = normals[3 * f as usize..3 * f as usize + 3].try_into()?;
                let cosine = vector_dot(n, original) / length;
                if cosine.is_finite() {
                    minimum_original_cosine = minimum_original_cosine.min(cosine);
                }
                let before = vector_cross(
                    vector_sub(previous[1], previous[0]),
                    vector_sub(previous[2], previous[0]),
                );
                audit_defects += usize::from(
                    !cosine.is_finite()
                        || cosine < 0.5
                        || length <= 0.0
                        || vector_dot(n, before) <= 0.0,
                );
            }
            for &v in &old {
                if let Some(i) = adjacency[v as usize].iter().position(|&x| x == f) {
                    adjacency[v as usize].swap_remove(i);
                } else {
                    audit_defects += 1;
                }
            }
            if removed {
                mesh.faces[3 * f as usize..3 * f as usize + 3].fill(-1);
            } else {
                for v in &mut mesh.faces[3 * f as usize..3 * f as usize + 3] {
                    if *v as u32 == b {
                        *v = a as i32;
                    }
                    adjacency[*v as usize].push(f);
                }
            }
        }
        mesh.vertices[3 * a as usize..3 * a as usize + 3].copy_from_slice(&point.map(|x| x as f32));
        observed += 1;
        Ok(())
    })?;
    for (v, &head) in state.heads.iter().enumerate() {
        if head != u32::MAX {
            audit_defects += usize::from(state.quadrics[v].0 != inherited[v].0);
        }
    }
    let peak = state.queue.peak;
    let (mut mesh, ancestry, original_vertices) = state.finish()?;
    let output = std::path::PathBuf::from(
        std::env::var("FF_HI3D_QEM_OUTPUT").context("FF_HI3D_QEM_OUTPUT required")?,
    );
    std::fs::create_dir(&output)?;
    let mut arrays = BTreeMap::from([
        (
            "vertices",
            (
                safetensors::Dtype::F32,
                vec![mesh.vertices.len() / 3, 3],
                mesh.vertices
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            ),
        ),
        (
            "faces",
            (
                safetensors::Dtype::I32,
                vec![mesh.faces.len() / 3, 3],
                mesh.faces
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            ),
        ),
        (
            "original_faces",
            (
                safetensors::Dtype::I64,
                vec![ancestry.len()],
                ancestry
                    .iter()
                    .flat_map(|&v| (v as i64).to_le_bytes())
                    .collect::<Vec<_>>(),
            ),
        ),
        (
            "original_vertices",
            (
                safetensors::Dtype::I64,
                vec![original_vertices.len()],
                original_vertices
                    .iter()
                    .flat_map(|&v| (v as i64).to_le_bytes())
                    .collect::<Vec<_>>(),
            ),
        ),
    ]);
    mesh.normalize()?;
    arrays.insert(
        "normalized_vertices",
        (
            safetensors::Dtype::F32,
            vec![mesh.vertices.len() / 3, 3],
            mesh.vertices
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        ),
    );
    let views = arrays
        .iter()
        .map(|(&name, (dtype, shape, data))| {
            Ok((
                name,
                safetensors::tensor::TensorView::new(*dtype, shape.clone(), data)?,
            ))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    safetensors::tensor::serialize_to_file(views, None, &output.join("native.safetensors"))?;
    println!(
        "{} N5_M6_QEM_CAPTURE case={case} vertices={} faces={} target={target} ancestry={} contractions={observed} queue_peak={peak} minimum_original_normal_cosine={minimum_original_cosine} audit_defects={audit_defects} timing=false",
        if audit_defects == 0 { "PASS" } else { "DEFECT" },
        mesh.vertices.len() / 3,
        mesh.faces.len() / 3,
        ancestry.len()
    );
    ensure!(audit_defects == 0, "streamed contraction audit defects");
    qem_resources()?;
    Ok(())
}

struct SurfaceMesh {
    points: Vec<[f64; 3]>,
    faces: Vec<[u32; 3]>,
}

impl SurfaceMesh {
    fn read(path: &Path) -> Result<Self> {
        let bank = fixture(path)?;
        let points = mesh_values(&bank, "vertices")?.as_chunks::<3>().0.to_vec();
        let faces = integers(&bank, "faces")?
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| p.map(|v| v as u32))
            .collect::<Vec<_>>();
        ensure!(
            !points.is_empty()
                && !faces.is_empty()
                && points.iter().flatten().all(|v| v.is_finite())
                && faces.iter().flatten().all(|&v| (v as usize) < points.len()),
            "surface fixture layout or values invalid"
        );
        Ok(Self { points, faces })
    }

    fn triangle(&self, face: u32) -> [[f64; 3]; 3] {
        self.faces[face as usize].map(|v| self.points[v as usize])
    }

    fn frame(&mut self, frame: &serde_json::Value) -> Result<()> {
        let center = frame["center"].as_array().context("frame center missing")?;
        let radius = frame["radius"].as_f64().context("frame radius missing")?;
        ensure!(
            center.len() == 3 && radius.is_finite() && radius > 0.0,
            "invalid common frame"
        );
        for p in &mut self.points {
            for axis in 0..3 {
                p[axis] =
                    (p[axis] - center[axis].as_f64().context("frame coordinate missing")?) / radius;
            }
        }
        Ok(())
    }

    fn queries(&self, mut support: impl FnMut(u32)) -> Result<Vec<[f64; 3]>> {
        let mut total = 0.0;
        let cdf = (0..self.faces.len())
            .map(|f| {
                let [a, b, c] = self.triangle(f as u32);
                let n = vector_cross(vector_sub(b, a), vector_sub(c, a));
                total += vector_dot(n, n).sqrt() * 0.5;
                total
            })
            .collect::<Vec<_>>();
        ensure!(
            total.is_finite() && total > 0.0,
            "surface query area invalid"
        );
        let radical = |mut i: usize, base: usize| {
            let mut value = 0.0;
            let mut fraction = 1.0 / base as f64;
            while i != 0 {
                value += (i % base) as f64 * fraction;
                i /= base;
                fraction /= base as f64;
            }
            value
        };
        let mut face = 0;
        let mut queries = Vec::with_capacity(32768);
        for i in 0..32768 {
            let quantile = (i as f64 + 0.5) * (total / 32768.0);
            while cdf[face] <= quantile {
                face += 1;
            }
            let r = radical(i + 1, 2).sqrt();
            let v = radical(i + 1, 3);
            let weights = [1.0 - r, r * (1.0 - v), r * v];
            let t = self.triangle(face as u32);
            support(face as u32);
            queries.push(std::array::from_fn(|axis| {
                t[0][axis] * weights[0] + t[1][axis] * weights[1] + t[2][axis] * weights[2]
            }));
        }
        Ok(queries)
    }
}

fn qem_inherited_faces(
    source: &SurfaceMesh,
    candidate: &SurfaceMesh,
    original_vertices: &[i32],
) -> Result<Vec<bool>> {
    ensure!(
        original_vertices.len() == candidate.points.len()
            && original_vertices
                .iter()
                .all(|&v| v >= 0 && (v as usize) < source.points.len()),
        "inherited triangle vertex mapping invalid"
    );
    let canonical =
        |[a, b, c]: [u32; 3]| [[a, b, c], [b, c, a], [c, a, b]].into_iter().min().unwrap();
    let mut keys = source
        .faces
        .iter()
        .copied()
        .map(canonical)
        .collect::<Vec<_>>();
    keys.sort_unstable();
    let unchanged = candidate
        .points
        .iter()
        .zip(original_vertices)
        .map(|(point, &v)| {
            point
                .iter()
                .zip(source.points[v as usize])
                .all(|(&a, b)| a.to_bits() == b.to_bits())
        })
        .collect::<Vec<_>>();
    Ok(candidate
        .faces
        .iter()
        .map(|triangle| {
            triangle.iter().all(|&v| unchanged[v as usize])
                && keys
                    .binary_search(&canonical(
                        triangle.map(|v| original_vertices[v as usize] as u32),
                    ))
                    .is_ok()
        })
        .collect())
}

struct SurfaceNode {
    lo: [f64; 3],
    hi: [f64; 3],
    start: usize,
    len: usize,
    children: [usize; 2],
}

struct SurfaceTree<'a> {
    mesh: &'a SurfaceMesh,
    ids: Vec<u32>,
    nodes: Vec<SurfaceNode>,
}

fn segment_distance(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = vector_sub(b, a);
    let length = vector_dot(d, d);
    let t = if length > 0.0 {
        (vector_dot(vector_sub(p, a), d) / length).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let point = std::array::from_fn(|i| (1.0 - t) * a[i] + t * b[i]);
    let delta = vector_sub(p, point);
    vector_dot(delta, delta)
}

fn triangle_distance(p: [f64; 3], [a, b, c]: [[f64; 3]; 3]) -> f64 {
    let mut best = segment_distance(p, a, b)
        .min(segment_distance(p, b, c))
        .min(segment_distance(p, c, a));
    let n = vector_cross(vector_sub(b, a), vector_sub(c, a));
    let length = vector_dot(n, n);
    if length > 0.0 {
        let w = [
            vector_dot(vector_cross(vector_sub(b, p), vector_sub(c, p)), n) / length,
            vector_dot(vector_cross(vector_sub(c, p), vector_sub(a, p)), n) / length,
            vector_dot(vector_cross(vector_sub(a, p), vector_sub(b, p)), n) / length,
        ];
        if w.iter().all(|v| v.is_finite() && *v >= 0.0) {
            let sum = w[0] + w[1] + w[2];
            if sum > 0.0 {
                let u = if w[0] + w[1] > 0.0 {
                    (w[1] / (w[0] + w[1])).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let v = (w[2] / sum).clamp(0.0, 1.0);
                let point =
                    std::array::from_fn(|i| (1.0 - v) * ((1.0 - u) * a[i] + u * b[i]) + v * c[i]);
                let delta = vector_sub(p, point);
                best = best.min(vector_dot(delta, delta));
            }
        }
    }
    best
}

impl<'a> SurfaceTree<'a> {
    fn new(mesh: &'a SurfaceMesh) -> Self {
        let mut tree = Self {
            mesh,
            ids: (0..mesh.faces.len() as u32).collect(),
            nodes: Vec::new(),
        };
        tree.partition(0, mesh.faces.len());
        tree
    }

    fn partition(&mut self, start: usize, len: usize) -> usize {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for &f in &self.ids[start..start + len] {
            for p in self.mesh.triangle(f) {
                for axis in 0..3 {
                    lo[axis] = lo[axis].min(p[axis]);
                    hi[axis] = hi[axis].max(p[axis]);
                }
            }
        }
        let index = self.nodes.len();
        self.nodes.push(SurfaceNode {
            lo,
            hi,
            start,
            len,
            children: [usize::MAX; 2],
        });
        if len > 8 {
            let axis = (0..3)
                .max_by(|&i, &j| (hi[i] - lo[i]).total_cmp(&(hi[j] - lo[j])))
                .unwrap();
            let mesh = self.mesh;
            self.ids[start..start + len].select_nth_unstable_by(len / 2, |&a, &b| {
                let center = |f| mesh.triangle(f).into_iter().map(|p| p[axis]).sum::<f64>();
                center(a).total_cmp(&center(b)).then(a.cmp(&b))
            });
            self.nodes[index].children = [
                self.partition(start, len / 2),
                self.partition(start + len / 2, len - len / 2),
            ];
        }
        index
    }

    fn box_distance(&self, p: [f64; 3], index: usize) -> f64 {
        let node = &self.nodes[index];
        (0..3)
            .map(|i| (node.lo[i] - p[i]).max(p[i] - node.hi[i]).max(0.0).powi(2))
            .sum()
    }

    fn distance(&self, p: [f64; 3]) -> f64 {
        let mut stack = [0usize; 64];
        let mut count = 1;
        let mut best = f64::INFINITY;
        while count != 0 {
            count -= 1;
            let index = stack[count];
            if self.box_distance(p, index) > best {
                continue;
            }
            let node = &self.nodes[index];
            if node.children[0] == usize::MAX {
                for &f in &self.ids[node.start..node.start + node.len] {
                    best = best.min(triangle_distance(p, self.mesh.triangle(f)));
                }
            } else {
                let [mut a, mut b] = node.children;
                if self.box_distance(p, a) < self.box_distance(p, b) {
                    std::mem::swap(&mut a, &mut b);
                }
                assert!(count + 2 <= stack.len());
                stack[count] = a;
                stack[count + 1] = b;
                count += 2;
            }
        }
        best.sqrt()
    }

    fn measure(
        &self,
        points: &[[f64; 3]],
        queries: &[[f64; 3]],
        mut visit: impl FnMut(usize, f64),
    ) -> Result<[f64; 2]> {
        ensure!(queries.len() == 32768, "surface query count differs");
        let mut maximum = 0.0f64;
        let mut squares = 0.0;
        for (i, &p) in points.iter().chain(queries).enumerate() {
            let d = self.distance(p);
            ensure!(d.is_finite() && d >= 0.0, "nonfinite surface distance");
            visit(i, d);
            maximum = maximum.max(d);
            if i >= points.len() {
                squares += d * d;
            }
        }
        Ok([maximum, (squares / queries.len() as f64).sqrt()])
    }

    fn metrics(&self, points: &[[f64; 3]], queries: &[[f64; 3]]) -> Result<[f64; 2]> {
        self.measure(points, queries, |_, _| {})
    }
}

fn qem_proximity_validity(root: &Path, frozen: &serde_json::Value) -> Result<()> {
    let mut total = 0;
    let mut kinds = 0;
    for (path, layout) in frozen["layouts"]
        .as_object()
        .context("fixture layouts missing")?
    {
        if layout.get("queries").is_none() || layout.get("vertices").is_none() {
            continue;
        }
        let key = if layout.get("expected_distance").is_some() {
            "expected_distance"
        } else {
            "expected"
        };
        let bank = fixture(&root.join(path))?;
        let mesh = SurfaceMesh::read(&root.join(path))?;
        let queries = mesh_values(&bank, "queries")?;
        let expected = mesh_values(&bank, key)?;
        let tree = SurfaceTree::new(&mesh);
        for (&p, &d) in queries.as_chunks::<3>().0.iter().zip(&expected) {
            ensure!(
                (tree.distance(p) - d).abs() <= 1e-12,
                "native triangle evaluator exact fixture differs"
            );
        }
        let [a, b, c] = mesh.triangle(0);
        kinds |= if mesh.points.len() > 3 {
            8
        } else if a == b && a == c {
            4
        } else if vector_dot(
            vector_cross(vector_sub(b, a), vector_sub(c, a)),
            vector_cross(vector_sub(b, a), vector_sub(c, a)),
        ) == 0.0
        {
            2
        } else {
            1
        };
        total += expected.len();
    }
    ensure!(kinds == 15, "triangle evaluator validity coverage differs");
    ensure!(
        frozen["native_decimator_candidates"].as_u64() == Some(0),
        "reference freeze is not pre-candidate"
    );
    println!(
        "PASS N5_M6_QEM_EVALUATOR exact_queries={total} unused_vertices_excluded_from_target=true timing=false"
    );
    Ok(())
}

struct MeshCensus {
    labels: Vec<usize>,
    stats: Vec<[i64; 5]>,
    boundary: Vec<[u32; 2]>,
    singular: Vec<(u64, Vec<(usize, bool)>)>,
    fans: Vec<usize>,
    zero: Vec<usize>,
    duplicates: usize,
}

fn census_union(parent: &mut [usize], a: usize, b: usize) {
    let a = component_root(parent, a);
    let b = component_root(parent, b);
    if a != b {
        parent[a.max(b)] = a.min(b);
    }
}

fn mesh_census(mesh: &SurfaceMesh) -> MeshCensus {
    let mut edges = Vec::with_capacity(mesh.faces.len() * 3);
    let mut zero = Vec::new();
    for (f, triangle) in mesh.faces.iter().enumerate() {
        let [a, b, c] = mesh.triangle(f as u32);
        let n = vector_cross(vector_sub(b, a), vector_sub(c, a));
        if vector_dot(n, n) == 0.0 {
            zero.push(f);
        }
        for side in 0..3 {
            let a = triangle[side];
            let b = triangle[(side + 1) % 3];
            edges.push((
                (u64::from(a.min(b)) << 32) | u64::from(a.max(b)),
                3 * f + side,
            ));
        }
    }
    edges.sort_unstable();
    let vertex = |c: usize| mesh.faces[c / 3][c % 3];
    let next = |c: usize| c / 3 * 3 + (c % 3 + 1) % 3;
    let mut parent = (0..mesh.faces.len()).collect::<Vec<_>>();
    let mut corners = (0..mesh.faces.len() * 3).collect::<Vec<_>>();
    let mut first = 0;
    while first < edges.len() {
        let mut end = first + 1;
        while end < edges.len() && edges[end].0 == edges[first].0 {
            end += 1;
        }
        if end - first == 2 {
            let (a, b) = (edges[first].1, edges[first + 1].1);
            if a / 3 != b / 3 {
                census_union(&mut parent, a / 3, b / 3);
                if vertex(a) == vertex(b) {
                    census_union(&mut corners, a, b);
                    census_union(&mut corners, next(a), next(b));
                } else {
                    census_union(&mut corners, a, next(b));
                    census_union(&mut corners, next(a), b);
                }
            }
        }
        first = end;
    }
    let mut roots = vec![usize::MAX; parent.len()];
    let mut stats = Vec::<[i64; 5]>::new();
    let mut labels = Vec::with_capacity(parent.len());
    for f in 0..parent.len() {
        let root = component_root(&mut parent, f);
        if roots[root] == usize::MAX {
            roots[root] = stats.len();
            stats.push([f as i64, 0, 0, 0, 0]);
        }
        labels.push(roots[root]);
        stats[roots[root]][3] += 1;
    }
    drop(parent);
    drop(roots);
    let mut pairs = Vec::with_capacity(mesh.faces.len() * 3);
    for c in 0..corners.len() {
        let root = component_root(&mut corners, c);
        pairs.push((u64::from(vertex(c)) << 32) | root as u64);
    }
    drop(corners);
    pairs.sort_unstable();
    pairs.dedup();
    let mut fans = vec![0; mesh.points.len()];
    for &p in &pairs {
        fans[(p >> 32) as usize] += 1;
    }
    pairs.clear();
    for (f, triangle) in mesh.faces.iter().enumerate() {
        for &v in triangle {
            pairs.push(((labels[f] as u64) << 32) | u64::from(v));
        }
    }
    pairs.sort_unstable();
    pairs.dedup();
    for p in pairs {
        stats[(p >> 32) as usize][1] += 1;
    }
    let mut boundary = Vec::new();
    let mut singular = Vec::new();
    first = 0;
    while first < edges.len() {
        let mut end = first + 1;
        while end < edges.len() && edges[end].0 == edges[first].0 {
            end += 1;
        }
        let mut components = edges[first..end]
            .iter()
            .map(|e| labels[e.1 / 3])
            .collect::<Vec<_>>();
        components.sort_unstable();
        components.dedup();
        for c in components {
            stats[c][2] += 1;
        }
        if end - first == 1 {
            boundary.push([vertex(edges[first].1), vertex(next(edges[first].1))]);
        }
        if end - first > 2 {
            singular.push((
                edges[first].0,
                edges[first..end]
                    .iter()
                    .map(|e| (e.1 / 3, vertex(e.1) == (e.0 >> 32) as u32))
                    .collect(),
            ));
        }
        first = end;
    }
    drop(edges);
    for row in &mut stats {
        row[4] = row[1] - row[2] + row[3];
    }
    let mut triples = mesh
        .faces
        .iter()
        .map(|t| {
            let mut t = *t;
            t.sort_unstable();
            t
        })
        .collect::<Vec<_>>();
    triples.sort_unstable();
    let duplicates = (0..triples.len())
        .filter(|&i| {
            (i > 0 && triples[i] == triples[i - 1])
                || (i + 1 < triples.len() && triples[i] == triples[i + 1])
        })
        .count();
    MeshCensus {
        labels,
        stats,
        boundary,
        singular,
        fans,
        zero,
        duplicates,
    }
}

fn qem_structural(
    root: &Path,
    cell: &serde_json::Value,
    source: &SurfaceMesh,
    candidate: &SurfaceMesh,
    bank: &MappedCheckpoint,
) -> Result<usize> {
    let reference = fixture(
        &root.join(
            cell["census_fixture"]
                .as_str()
                .context("census fixture missing")?,
        ),
    )?;
    let old = mesh_census(source);
    let expected_labels = integers(&reference, "face_component")?;
    let expected_stats = integers(&reference, "component_stats")?;
    ensure!(
        old.labels
            .iter()
            .copied()
            .eq(expected_labels.iter().map(|&x| x as usize))
            && old
                .stats
                .iter()
                .flatten()
                .copied()
                .eq(expected_stats.iter().map(|&x| i64::from(x))),
        "native source component census differs from frozen oracle"
    );
    let mut old_boundary = old.boundary.clone();
    old_boundary.sort_unstable();
    let mut expected_boundary = integers(&reference, "directed_boundary")?
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| p.map(|v| v as u32))
        .collect::<Vec<_>>();
    expected_boundary.sort_unstable();
    ensure!(
        old_boundary == expected_boundary
            && old.singular.len()
                == cell["census"]["nonmanifold_edges"]
                    .as_u64()
                    .context("singular edge count missing")? as usize
            && old.fans.iter().filter(|&&n| n > 1).count()
                == cell["census"]["multiple_fan_vertices"]
                    .as_u64()
                    .context("fan count missing")? as usize,
        "native source edge/fan census differs"
    );
    let current = mesh_census(candidate);
    let ancestry = integers(bank, "original_faces")?;
    let original_vertices = integers(bank, "original_vertices")?;
    ensure!(
        ancestry.len() == candidate.faces.len()
            && original_vertices.len() == candidate.points.len()
            && ancestry.windows(2).all(|p| p[0] < p[1])
            && original_vertices.windows(2).all(|p| p[0] < p[1]),
        "candidate ancestry layout invalid"
    );
    ensure!(
        ancestry
            .iter()
            .all(|&f| f >= 0 && (f as usize) < source.faces.len())
            && original_vertices
                .iter()
                .all(|&v| v >= 0 && (v as usize) < source.points.len()),
        "candidate ancestry index invalid"
    );
    let mut defects = 0;
    let mut boundary = current
        .boundary
        .iter()
        .map(|p| p.map(|v| original_vertices[v as usize] as u32))
        .collect::<Vec<_>>();
    boundary.sort_unstable();
    defects += usize::from(boundary != old_boundary);
    for v in integers(&reference, "protected_vertices")? {
        defects += usize::from(
            original_vertices
                .binary_search(&v)
                .map_or(true, |i| candidate.points[i] != source.points[v as usize]),
        );
    }
    for (i, &n) in current.fans.iter().enumerate() {
        defects += usize::from(n != old.fans[original_vertices[i] as usize]);
    }
    let mut singular = current
        .singular
        .iter()
        .map(|&(key, ref faces)| {
            let a = original_vertices[(key >> 32) as usize] as u32;
            let b = original_vertices[(key & 0xffffffff) as usize] as u32;
            let mut faces = faces
                .iter()
                .map(|&(f, direction)| (ancestry[f] as usize, direction))
                .collect::<Vec<_>>();
            faces.sort_unstable();
            (((u64::from(a.min(b))) << 32) | u64::from(a.max(b)), faces)
        })
        .collect::<Vec<_>>();
    singular.sort_unstable();
    defects += usize::from(singular != old.singular);
    defects += usize::from(current.duplicates != old.duplicates);
    let zeros = current
        .zero
        .iter()
        .map(|&f| ancestry[f] as usize)
        .collect::<Vec<_>>();
    defects += usize::from(zeros != old.zero);
    let mut mapped = vec![usize::MAX; current.stats.len()];
    for (f, &label) in current.labels.iter().enumerate() {
        let expected = old.labels[ancestry[f] as usize];
        if mapped[label] == usize::MAX {
            mapped[label] = expected;
        }
        defects += usize::from(mapped[label] != expected);
    }
    let mut unique = mapped.clone();
    unique.sort_unstable();
    unique.dedup();
    defects += usize::from(unique.len() != old.stats.len() || mapped.len() != old.stats.len());
    for (c, &original) in mapped.iter().enumerate() {
        defects += usize::from(current.stats[c][4] != old.stats[original][4]);
    }
    let normals = mesh_values(&reference, "original_normals")?;
    let mut minimum_cosine = 1.0f64;
    for (f, &original) in ancestry.iter().enumerate() {
        let n0: [f64; 3] = normals[3 * original as usize..3 * original as usize + 3].try_into()?;
        if n0 == [0.0; 3] {
            continue;
        }
        let [a, b, c] = candidate.triangle(f as u32);
        let n = vector_cross(vector_sub(b, a), vector_sub(c, a));
        let length = vector_dot(n, n).sqrt();
        let cosine = vector_dot(n, n0) / length;
        if cosine.is_finite() {
            minimum_cosine = minimum_cosine.min(cosine);
        }
        defects += usize::from(!cosine.is_finite() || length <= 0.0 || cosine < 0.5);
    }
    let minimum = cell["minimum_output_faces"]
        .as_u64()
        .context("minimum face count missing")? as usize;
    let maximum = cell["target_faces"]
        .as_u64()
        .context("target face count missing")? as usize;
    defects += usize::from(!(minimum..=maximum).contains(&candidate.faces.len()));
    println!(
        "N5_M6_QEM_STRUCTURE faces={} components={} boundary={} singular={} minimum_original_normal_cosine={minimum_cosine} defects={defects}",
        candidate.faces.len(),
        current.stats.len(),
        current.boundary.len(),
        current.singular.len()
    );
    Ok(defects)
}

fn qem_queries(common: &Path, kind: &str) -> Result<Vec<[f64; 3]>> {
    let bank = fixture(&common.join(format!("{kind}-queries.safetensors")))?;
    let points = mesh_values(&bank, "points")?;
    ensure!(
        points.len() == 3 * 32768,
        "canonical point bank extent differs"
    );
    Ok(points.as_chunks::<3>().0.to_vec())
}

fn translation_certificate(input: &SurfaceMesh, output: &SurfaceMesh) -> f64 {
    let bounds = |mesh: &SurfaceMesh, shift: f64| {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for triangle in &mesh.faces {
            for &v in triangle {
                for axis in 0..3 {
                    let p = mesh.points[v as usize][axis] + if axis == 0 { shift } else { 0.0 };
                    lo[axis] = lo[axis].min(p);
                    hi[axis] = hi[axis].max(p);
                }
            }
        }
        (lo, hi)
    };
    let (a, b) = bounds(input, 0.0);
    let (c, d) = bounds(output, 32.0);
    (0..3)
        .map(|i| (c[i] - b[i]).max(a[i] - d[i]).max(0.0).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn qem_final_normalization(
    frozen: &serde_json::Value,
    case: &str,
    mesh: &SurfaceMesh,
    bank: &MappedCheckpoint,
) -> Result<usize> {
    let old: serde_json::Value = serde_json::from_slice(&std::fs::read(
        frozen["previous_operator_freeze"]
            .as_str()
            .context("normalization freeze missing")?,
    )?)?;
    let bounds = &old["float_cells"][format!("{case}.normalize")]["tau"];
    let normalized = mesh_values(bank, "normalized_vertices")?;
    ensure!(
        normalized.len() == mesh.points.len() * 3 && normalized.iter().all(|v| v.is_finite()),
        "normalized result layout invalid"
    );
    let mean: [f64; 3] = std::array::from_fn(|i| {
        mesh.points.iter().map(|p| p[i]).sum::<f64>() / mesh.points.len() as f64
    });
    let radius = mesh
        .points
        .iter()
        .map(|&p| {
            let d = vector_sub(p, mean);
            vector_dot(d, d).sqrt()
        })
        .fold(0.0, f64::max);
    ensure!(
        radius > 0.0 && radius.is_finite(),
        "normalization definition radius invalid"
    );
    let mut scaled = Vec::with_capacity(normalized.len());
    let mut rows = Vec::with_capacity(normalized.len());
    for (&point, row) in mesh.points.iter().zip(normalized.as_chunks::<3>().0) {
        for axis in 0..3 {
            scaled.push((point[axis] - mean[axis]) / radius);
            rows.push(row[axis]);
        }
    }
    let (maximum, rms) =
        crate::verify::max_abs_rmse(&format!("sparse.norm.final.{case}"), &scaled, &rows)?;
    let defects = usize::from(
        maximum
            > bounds["max_abs"]
                .as_f64()
                .context("normalization max floor missing")?
            || rms
                > bounds["RMS"]
                    .as_f64()
                    .context("normalization RMS floor missing")?,
    );
    println!(
        "N5_M6_PROCESSED_NORMALIZATION case={case} max_abs={maximum} RMS={rms} defects={defects}"
    );
    Ok(defects)
}

#[test]
#[ignore]
fn sparse_mesh_qem_reference_cpu() -> Result<()> {
    let (root, frozen) = qem_reference()?;
    qem_proximity_validity(&root, &frozen)?;
    let case = std::env::var("FF_HI3D_QEM_CASE").context("FF_HI3D_QEM_CASE required")?;
    let cell = &frozen["cases"][&case];
    let d = root.join(cell["D"].as_str().context("D fixture missing")?);
    let common = d.parent().context("common reference parent missing")?;
    let output = std::path::PathBuf::from(
        std::env::var("FF_HI3D_QEM_OUTPUT").context("FF_HI3D_QEM_OUTPUT required")?,
    )
    .join("native");
    std::fs::create_dir_all(&output)?;
    ensure!(
        !output.join("metrics.json").exists(),
        "native reference already captured"
    );
    let mut meshes = vec![
        (
            "R",
            SurfaceMesh::read(Path::new(
                cell["raw_input"].as_str().context("RAW fixture missing")?,
            ))?,
            qem_queries(common, "R")?,
        ),
        ("D", SurfaceMesh::read(&d)?, qem_queries(common, "D")?),
        (
            "P",
            SurfaceMesh::read(Path::new(
                cell["publisher_P"]
                    .as_str()
                    .context("publisher fixture missing")?,
            ))?,
            qem_queries(common, "P")?,
        ),
        (
            "LOW",
            SurfaceMesh::read(
                &root.join(
                    cell["control_LOW"]
                        .as_str()
                        .context("control fixture missing")?,
                ),
            )?,
            qem_queries(common, "LOW")?,
        ),
    ];
    for (_, mesh, _) in &mut meshes {
        mesh.frame(&cell["frame"])?;
    }
    let mut records = BTreeMap::new();
    for target in 0..meshes.len() {
        let tree = SurfaceTree::new(&meshes[target].1);
        for source in 0..meshes.len() {
            if target == source {
                continue;
            }
            if (meshes[source].0 == "P" && meshes[target].0 == "LOW")
                || (meshes[source].0 == "LOW" && meshes[target].0 == "P")
            {
                continue;
            }
            let direction = format!("{}->{}", meshes[source].0, meshes[target].0);
            let file = output.join(format!(
                "{}-to-{}.safetensors",
                meshes[source].0, meshes[target].0
            ));
            ensure!(
                !file.exists(),
                "native reference direction already captured"
            );
            let control = meshes[source].0 == "LOW" || meshes[target].0 == "LOW";
            let mut distances = Vec::new();
            let values =
                tree.measure(&meshes[source].1.points, &meshes[source].2, |_, value| {
                    if !control {
                        distances.push(value);
                    }
                })?;
            if !control {
                let bytes = distances
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>();
                let tensor = safetensors::tensor::TensorView::new(
                    safetensors::Dtype::F64,
                    vec![distances.len()],
                    &bytes,
                )?;
                safetensors::tensor::serialize_to_file(
                    BTreeMap::from([("distance", tensor)]),
                    None,
                    &file,
                )?;
            }
            let row = serde_json::json!({"max":values[0],"RMS":values[1],"vertex_queries":meshes[source].1.points.len(),"surface_queries":meshes[source].2.len(),"distance_file":if control {None} else {file.file_name().and_then(|s|s.to_str())},"control":control});
            println!("N5_M6_NATIVE_REFERENCE case={case} direction={direction} {row}");
            records.insert(direction, row);
        }
    }
    use std::io::Write;
    let result = serde_json::json!({"case":case,"metrics":records,"evaluator":"explicit_convex_surface_points","candidate_data_read":false,"timing":false});
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output.join("metrics.json"))?;
    writeln!(file, "{}", serde_json::to_string_pretty(&result)?)?;
    println!("PASS N5_M6_NATIVE_REFERENCE {result}");
    qem_resources()?;
    Ok(())
}

#[test]
#[ignore]
fn sparse_mesh_qem_geometry_cpu() -> Result<()> {
    let (root, frozen) = qem_reference()?;
    let evaluator: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root.join("FROZEN-evaluator.json"))
            .context("FROZEN-evaluator.json required before re-scoring")?,
    )?;
    let inherited_freeze: serde_json::Value = serde_json::from_slice(
        &std::fs::read(root.join("FROZEN-evaluator-2.json"))
            .context("FROZEN-evaluator-2.json required before re-scoring")?,
    )?;
    ensure!(
        inherited_freeze["parent"].as_str().map(Path::new)
            == Some(root.join("FROZEN-evaluator.json").as_path()),
        "inherited maximum addendum parent differs"
    );
    qem_proximity_validity(&root, &frozen)?;
    let case = std::env::var("FF_HI3D_QEM_CASE").context("FF_HI3D_QEM_CASE required")?;
    let cell = &frozen["cases"][&case];
    let output = std::path::PathBuf::from(
        std::env::var("FF_HI3D_QEM_OUTPUT").context("FF_HI3D_QEM_OUTPUT required")?,
    );
    ensure!(
        !output.join("SCORES.json").exists(),
        "geometry score already recorded"
    );
    let source_path = root.join(cell["D"].as_str().context("D fixture missing")?);
    let source = SurfaceMesh::read(&source_path)?;
    let candidate = SurfaceMesh::read(&output.join("native.safetensors"))?;
    let bank = fixture(&output.join("native.safetensors"))?;
    let mut defects = qem_structural(&root, cell, &source, &candidate, &bank)?;
    defects += qem_final_normalization(&frozen, &case, &candidate, &bank)?;
    let inherited =
        qem_inherited_faces(&source, &candidate, &integers(&bank, "original_vertices")?)?;
    let mut inherited_vertices = vec![false; candidate.points.len()];
    for (triangle, &same) in candidate.faces.iter().zip(&inherited) {
        if same {
            for &vertex in triangle {
                inherited_vertices[vertex as usize] = true;
            }
        }
    }
    drop(bank);
    let frame = &cell["frame"];
    let common = source_path
        .parent()
        .context("common query parent missing")?;
    let mut inputs = vec![
        (
            "R",
            SurfaceMesh::read(Path::new(
                cell["raw_input"].as_str().context("RAW fixture missing")?,
            ))?,
            qem_queries(common, "R")?,
        ),
        ("D", source, qem_queries(common, "D")?),
    ];
    let mut outputs = vec![
        (
            "P",
            SurfaceMesh::read(Path::new(
                cell["publisher_P"]
                    .as_str()
                    .context("publisher fixture missing")?,
            ))?,
            qem_queries(common, "P")?,
        ),
        ("C", candidate, Vec::new()),
        (
            "LOW",
            SurfaceMesh::read(
                &root.join(
                    cell["control_LOW"]
                        .as_str()
                        .context("control fixture missing")?,
                ),
            )?,
            qem_queries(common, "LOW")?,
        ),
    ];
    for (_, mesh, _) in &mut inputs {
        mesh.frame(frame)?;
    }
    let mut query_faces = Vec::new();
    for (name, mesh, queries) in &mut outputs {
        mesh.frame(frame)?;
        if *name == "C" {
            *queries = mesh.queries(|face| query_faces.push(face))?;
        }
        if *name == "P" {
            ensure!(
                *queries == mesh.queries(|_| {})?,
                "native area-query construction differs from canonical reference"
            );
        }
    }
    let raw_max_field = &evaluator["cases"][&case]["fields"]["P->R.max"];
    let raw_max_bound = raw_max_field["quality_bound"]
        .as_f64()
        .context("raw maximum bound missing")?;
    let raw_max_tau = raw_max_field["tau"]
        .as_f64()
        .context("raw maximum floor missing")?;
    let mut lifted_queries = 0usize;
    let mut largest_lift = 0.0f64;
    let mut maximum_unlifted = 0.0f64;
    let mut inherited_violations = 0usize;
    let mut changed_violations = 0usize;
    let mut metrics = BTreeMap::new();
    for (name, mesh, _) in &outputs {
        let tree = SurfaceTree::new(mesh);
        for (input, source, queries) in &inputs {
            let error = tree.metrics(&source.points, queries)?;
            metrics.insert((name.to_string(), format!("{input}->P")), error);
            println!(
                "N5_M6_QEM_DISTANCE case={case} arm={name} direction={input}->{name} max={} RMS={}",
                error[0], error[1]
            );
        }
    }
    let mut translation = BTreeMap::new();
    for (input, mesh, _) in &inputs {
        translation.insert(
            input.to_string(),
            translation_certificate(mesh, &outputs[0].1),
        );
        let tree = SurfaceTree::new(mesh);
        for (name, source, queries) in &outputs {
            let error = tree.measure(&source.points, queries, |index, distance| {
                if *input != "R" || *name != "C" {
                    return;
                }
                let same = if index < source.points.len() {
                    inherited_vertices[index]
                } else {
                    inherited[query_faces[index - source.points.len()] as usize]
                };
                if distance > raw_max_bound && same {
                    let point = if index < source.points.len() {
                        source.points[index]
                    } else {
                        queries[index - source.points.len()]
                    };
                    let input_distance = tree.distance(point);
                    assert_eq!(input_distance.to_bits(), distance.to_bits());
                    let permitted = raw_max_bound.max(input_distance + raw_max_tau);
                    largest_lift = largest_lift.max(permitted - raw_max_bound);
                    lifted_queries += 1;
                    inherited_violations += usize::from(distance > permitted);
                } else {
                    maximum_unlifted = maximum_unlifted.max(distance);
                    changed_violations += usize::from(distance > raw_max_bound);
                }
            })?;
            metrics.insert((name.to_string(), format!("P->{input}")), error);
            println!(
                "N5_M6_QEM_DISTANCE case={case} arm={name} direction={name}->{input} max={} RMS={}",
                error[0], error[1]
            );
        }
    }
    let mut records = BTreeMap::new();
    let mut best_control = 0.0f64;
    let mut minimum_control = f64::INFINITY;
    let mut minimum_translation = f64::INFINITY;
    for (key, field) in evaluator["cases"][&case]["fields"]
        .as_object()
        .context("quality fields missing")?
    {
        let (direction, metric) = key.rsplit_once('.').context("metric key invalid")?;
        let i = usize::from(metric == "RMS");
        let reference = metrics[&("P".to_string(), direction.to_string())][i];
        let actual = metrics[&("C".to_string(), direction.to_string())][i];
        let control = metrics[&("LOW".to_string(), direction.to_string())][i];
        let expected = field["native_E"]
            .as_f64()
            .context("publisher metric missing")?;
        let tau = field["tau"].as_f64().context("metric floor missing")?;
        let bound = field["quality_bound"]
            .as_f64()
            .context("quality bound missing")?;
        let mut formula = (1.25 * expected).max(tau);
        if direction.contains('R') {
            formula = formula.max(
                field["input_floor"]
                    .as_f64()
                    .context("R-direction input floor missing")?
                    + tau,
            );
        }
        ensure!(bound == formula, "evaluator addendum bound formula differs");
        ensure!(
            (reference - expected).abs() <= tau,
            "native evaluator disagrees with frozen publisher metric {key}"
        );
        let input = if direction.contains('R') { "R" } else { "D" };
        let certified = translation[input] / bound;
        ensure!(
            certified > 10.0,
            "translation validity control failed {key}"
        );
        minimum_translation = minimum_translation.min(certified);
        if input == "D" {
            best_control = best_control.max(control / bound);
            minimum_control = minimum_control.min(control / bound);
        }
        let defect = if key == "P->R.max" {
            maximum_unlifted > bound || inherited_violations != 0
        } else {
            actual > bound
        };
        defects += usize::from(defect);
        println!(
            "N5_M6_QEM_SCORE case={case} field={key} value={actual} bound={bound} publisher_native={reference} publisher_frozen={expected} publisher_blackbox={} control_multiple={} defect={defect}",
            field["blackbox_E"],
            control / bound
        );
        records.insert(key.clone(), serde_json::json!({"value":actual,"quality_bound":bound,"reference_native":reference,"reference_frozen":expected,"reference_blackbox":field["blackbox_E"],"input_floor":field["input_floor"],"reference_delta":(reference-expected).abs(),"control_value":control,"control_multiple":control/bound,"translation_certificate_multiple":certified,"defect":defect}));
    }
    ensure!(
        best_control > 2.0,
        "realistic degradation control failed frozen detector"
    );
    let inheritance = serde_json::json!({"inherited_faces":inherited.iter().filter(|&&same|same).count(),"inherited_vertices":inherited_vertices.iter().filter(|&&same|same).count(),"inherited_surface_queries":query_faces.iter().filter(|&&face|inherited[face as usize]).count(),"max_queries_lifted":lifted_queries,"largest_lift":largest_lift,"maximum_unlifted_distance":maximum_unlifted,"changed_query_violations":changed_violations,"inherited_query_violations":inherited_violations,"R_to_C_queries_lifted":0,"RMS_lifted":false});
    println!("N5_M6_QEM_INHERITED_MAX case={case} {inheritance}");
    let result = serde_json::json!({"case":case,"metric_cells":records.len(),"fields":records,"defects":defects,"minimum_realistic_control_multiple":minimum_control,"best_realistic_control_multiple":best_control,"minimum_translation_certificate_multiple":minimum_translation,"inherited_max":inheritance,"timing":false});
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output.join("SCORES.json"))?;
    writeln!(file, "{}", serde_json::to_string_pretty(&result)?)?;
    println!(
        "{} N5_M6_QEM_GEOMETRY {result}",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    qem_resources()?;
    ensure!(defects == 0, "mesh simplification defects");
    Ok(())
}

fn integers(bank: &MappedCheckpoint, key: &str) -> Result<Vec<i32>> {
    let t = bank.tensor(key)?;
    match t.dtype() {
        safetensors::Dtype::I32 => Ok(t
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b))
            .collect()),
        safetensors::Dtype::I64 => t
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i32::try_from(i64::from_le_bytes(*b)).map_err(Into::into))
            .collect(),
        _ => anyhow::bail!("mesh indices require signed integer storage"),
    }
}

fn canonical(faces: &[i32]) -> Vec<[i32; 3]> {
    let mut rows = faces
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| {
            let [a, b, c] = *p;
            [[a, b, c], [b, c, a], [c, a, b]].into_iter().min().unwrap()
        })
        .collect::<Vec<_>>();
    rows.sort_unstable();
    rows
}

fn fixture(path: &Path) -> Result<MappedCheckpoint> {
    MappedCheckpoint::open_component(
        path.parent().context("mesh fixture parent missing")?,
        path.file_stem()
            .and_then(|s| s.to_str())
            .context("mesh fixture stem missing")?,
    )
}

fn mesh_values(bank: &MappedCheckpoint, key: &str) -> Result<Vec<f64>> {
    let t = bank.tensor(key)?;
    match t.dtype() {
        safetensors::Dtype::F32 => Ok(t
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f64::from(f32::from_le_bytes(*b)))
            .collect()),
        safetensors::Dtype::F64 => Ok(t
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b))
            .collect()),
        safetensors::Dtype::I64 => Ok(t
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b) as f64)
            .collect()),
        _ => anyhow::bail!("mesh numeric storage requires F32, F64 or I64"),
    }
}

fn compare_normalization(
    root: &Path,
    arm: &str,
    input: (&str, &str),
    expected_file: &str,
    expected_key: &str,
    bounds: &serde_json::Value,
) -> Result<bool> {
    let source = fixture(&root.join(arm).join(input.0))?;
    let mut vertices = mesh_values(&source, input.1)?;
    normalize_vertices(&mut vertices)?;
    let reference = fixture(&root.join(arm).join(expected_file))?;
    let expected = mesh_values(&reference, expected_key)?;
    ensure!(
        vertices.len() == expected.len(),
        "normalization extent differs"
    );
    let max_bound = bounds["max_abs"].as_f64().context("max bound missing")?;
    let rms_bound = bounds["RMS"].as_f64().context("RMS bound missing")?;
    let measure = |cell: &str, actual: &[f64]| -> Result<(f64, f64)> {
        crate::verify::max_abs_rmse(cell, actual, &expected)
    };
    let (max, rms) = measure("sparse.norm.vertices", &vertices)?;
    let boundary = vertices
        .iter()
        .map(|&v| f64::from(v as f32))
        .collect::<Vec<_>>();
    let (boundary_max, boundary_rms) = measure("sparse.norm.boundary", &boundary)?;
    let control = mesh_values(&reference, "aabb_control")?;
    ensure!(
        control.len() == expected.len(),
        "normalization control extent differs"
    );
    let (control_max, control_rms) = measure("sparse.norm.control", &control)?;
    ensure!(
        control_max > 10.0 * max_bound && control_rms > 10.0 * rms_bound,
        "normalization control does not discriminate"
    );
    let pass = max <= max_bound
        && rms <= rms_bound
        && boundary_max <= max_bound
        && boundary_rms <= rms_bound;
    println!(
        "{} N5_M6_NORMALIZE arm={arm} vertices={} max_abs={max:e} RMS={rms:e} boundary_max_abs={boundary_max:e} boundary_RMS={boundary_rms:e} tau_max={max_bound:e} tau_RMS={rms_bound:e} AABB_control_max={control_max:e} AABB_control_RMS={control_rms:e}",
        if pass { "PASS" } else { "DEFECT" },
        vertices.len() / 3
    );
    Ok(pass)
}

fn compare_component_fixture(root: &Path, file: &str) -> Result<bool> {
    let bank = fixture(&root.join(file))?;
    let source_key = if file.ends_with("components.safetensors") && !file.contains("corners") {
        "vertices"
    } else {
        "input_vertices"
    };
    let face_key = if source_key == "vertices" {
        "faces"
    } else {
        "input_faces"
    };
    let mut mesh = SparseMesh {
        vertices: mesh_values(&bank, source_key)?
            .iter()
            .map(|&v| v as f32)
            .collect(),
        faces: integers(&bank, face_key)?,
    };
    let (selected, _) = mesh.filter_components(0.005)?;
    let expected_vertices = mesh_values(&bank, "filtered_vertices")?
        .iter()
        .map(|&v| v as f32)
        .collect::<Vec<_>>();
    let mut pass =
        mesh.faces == integers(&bank, "filtered_faces")? && mesh.vertices == expected_vertices;
    if source_key == "vertices" {
        let expected_selected = integers(&bank, "selected_face_ids")?;
        pass &= selected
            == expected_selected
                .iter()
                .map(|&v| v as usize)
                .collect::<Vec<_>>();
        let control = integers(&bank, "vertex_control_face_ids")?;
        ensure!(
            control.len() == expected_selected.len() + 4,
            "shared-vertex control does not discriminate"
        );
    }
    println!(
        "{} N5_M6_COMPONENTS fixture={file} retained_faces={} selected_first={:?} shared_vertex_control_extra_faces={}",
        if pass { "PASS" } else { "DEFECT" },
        mesh.faces.len() / 3,
        selected.first(),
        if source_key == "vertices" { 4 } else { 0 }
    );
    Ok(pass)
}

#[test]
#[ignore = "requires frozen final-fill, component and normalization fixtures; CPU only"]
fn sparse_mesh_postprocess_definition_cpu() -> Result<()> {
    let root = std::env::var_os("FF_HI3D_POSTPROCESS_REFERENCE")
        .context("postprocess fixtures required")?;
    let root = Path::new(&root);
    let frozen: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("FROZEN.json"))?)?;
    let mut defects = 0;
    let mut records = 0;
    for case in ["cottage512", "robot512", "cottage1024", "robot1536"] {
        let arm = format!("local-{case}-r0");
        let path = frozen["production"][case]["local"]["input"]
            .as_str()
            .context("raw mesh path missing")?;
        let raw = fixture(Path::new(path))?;
        let raw_vertices = mesh_values(&raw, "vertices")?
            .iter()
            .map(|&v| v as f32)
            .collect::<Vec<_>>();
        let original = integers(&raw, "faces")?;
        let fill = fixture(&root.join(&arm).join("fill-added.safetensors"))?;
        let expected_fill = integers(&fill, "added_faces")?;
        let mut mesh = SparseMesh {
            vertices: raw_vertices,
            faces: original.clone(),
        };
        let added = mesh.fill_holes((original.len() + expected_fill.len()) / 3)?;
        let exact = canonical(&mesh.faces[original.len()..]) == canonical(&expected_fill);
        ensure!(
            mesh.faces[..original.len()] == original,
            "final fill changed original faces"
        );
        defects += usize::from(!exact);
        records += 1;
        println!(
            "{} N5_M6_FINAL_FILL case={case} added_faces={added} expected_faces={} oriented_multiset_exact={exact}",
            if exact { "PASS" } else { "DEFECT" },
            expected_fill.len() / 3
        );
        mesh.faces = original;
        mesh.faces.extend(expected_fill);
        let filled_faces = mesh.faces.clone();
        let (selected, used) = mesh.filter_components(0.005)?;
        let expected = fixture(&root.join(&arm).join("filter-maps.safetensors"))?;
        let expected_selected = integers(&expected, "selected_filled_face_ids")?;
        let expected_used = integers(&expected, "used_original_vertex_ids")?;
        let raw_vertices = raw.tensor("vertices")?;
        let vertices_exact = mesh.vertices.len() == 3 * expected_used.len()
            && mesh
                .vertices
                .as_chunks::<3>()
                .0
                .iter()
                .zip(&expected_used)
                .all(|(point, &original)| {
                    (0..3).all(|axis| {
                        let offset = 4 * (3 * original as usize + axis);
                        point[axis]
                            == f32::from_le_bytes(
                                raw_vertices.data()[offset..offset + 4].try_into().unwrap(),
                            )
                    })
                });
        let faces_exact = mesh.faces.len() == 3 * expected_selected.len()
            && mesh
                .faces
                .as_chunks::<3>()
                .0
                .iter()
                .zip(&expected_selected)
                .all(|(triangle, &original)| {
                    (0..3).all(|axis| {
                        triangle[axis] >= 0
                            && expected_used.get(triangle[axis] as usize)
                                == Some(&filled_faces[3 * original as usize + axis])
                    })
                });
        let exact = selected
            == expected_selected
                .iter()
                .map(|&v| v as usize)
                .collect::<Vec<_>>()
            && used
                == expected_used
                    .iter()
                    .map(|&v| v as usize)
                    .collect::<Vec<_>>()
            && vertices_exact
            && faces_exact;
        defects += usize::from(!exact);
        records += 1;
        println!(
            "{} N5_M6_FINAL_COMPONENTS case={case} vertices={} faces={} exact_maps={exact} complete_vertices={vertices_exact} complete_faces={faces_exact} common_filled_input=true",
            if exact { "PASS" } else { "DEFECT" },
            mesh.vertices.len() / 3,
            mesh.faces.len() / 3
        );
        drop(filled_faces);
        drop(mesh);
        let bounds = &frozen["float_cells"][format!("{case}.normalize")]["tau"];
        defects += usize::from(!compare_normalization(
            root,
            &arm,
            ("simplified-common.safetensors", "vertices"),
            "normalization-common.safetensors",
            "vertices_f64",
            bounds,
        )?);
        records += 1;
    }
    for file in [
        "local-bounded-r1/components.safetensors",
        "local-corners-r1/201_equal_components.safetensors",
        "local-corners-r1/201_equal_connected_components_reverse_vertices.safetensors",
        "local-corners-r1/nonmanifold_valence3.safetensors",
        "local-corners-r1/duplicate_reversed_degenerate.safetensors",
    ] {
        defects += usize::from(!compare_component_fixture(root, file)?);
        records += 1;
    }
    for case in [
        "triangle_boundary",
        "pyramid_boundary5",
        "loop10001_skipped",
    ] {
        let source = fixture(
            &root
                .join("local-corners-r1")
                .join(format!("{case}.safetensors")),
        )?;
        let mut mesh = SparseMesh {
            vertices: mesh_values(&source, "input_vertices")?
                .iter()
                .map(|&v| v as f32)
                .collect(),
            faces: integers(&source, "input_faces")?,
        };
        let original = mesh.faces.clone();
        let expected = integers(&source, "added_faces")?;
        mesh.fill_holes((original.len() + expected.len()) / 3)?;
        let exact = canonical(&mesh.faces[original.len()..]) == canonical(&expected);
        let reversed = canonical(&integers(&source, "reversed_ear_control")?);
        ensure!(
            expected.is_empty() || canonical(&expected) != reversed,
            "reversed-ear control does not discriminate"
        );
        defects += usize::from(!exact);
        records += 1;
        println!(
            "{} N5_M6_FINAL_FILL_CORNER case={case} added_faces={} reversed_ear_discriminates={}",
            if exact { "PASS" } else { "DEFECT" },
            expected.len() / 3,
            !expected.is_empty()
        );
    }
    defects += usize::from(!compare_normalization(
        root,
        "local-bounded-r1",
        ("normalization.safetensors", "input_vertices"),
        "normalization.safetensors",
        "normalized_f64",
        &frozen["float_cells"]["bounded.normalize"]["tau"],
    )?);
    records += 1;
    println!(
        "N5_M6_POSTPROCESS_GATE records={records} defects={defects} CPU_only=true decimator=false timing=false"
    );
    ensure!(defects == 0, "final mesh operator defects");
    Ok(())
}

#[test]
fn mesh_normalization_preserves_faces_and_rejects_invalid_buffers() -> Result<()> {
    let mut mesh = SparseMesh {
        vertices: vec![0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        faces: vec![0, 1, 2],
    };
    let original = mesh.faces.clone();
    mesh.normalize()?;
    assert_eq!(mesh.faces, original);
    for axis in 0..3 {
        assert!(
            mesh.vertices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|p| f64::from(p[axis]))
                .sum::<f64>()
                .abs()
                < 1e-6
        );
    }
    let mut degenerate = SparseMesh {
        vertices: vec![1.0; 9],
        faces: original.clone(),
    };
    assert!(degenerate.normalize().is_err());
    assert_eq!(degenerate.vertices, vec![1.0; 9]);
    let mut invalid = SparseMesh {
        vertices: vec![0.0; 9],
        faces: vec![-1, 1, 2],
    };
    assert!(invalid.filter_components(0.005).is_err());
    assert!(invalid.normalize().is_err());
    assert!(mesh.filter_components(f64::NAN).is_err());
    Ok(())
}

#[test]
#[ignore = "requires frozen raw meshes and oriented hole-fill faces; CPU only"]
fn sparse_mesh_fill_definition_cpu() -> Result<()> {
    let root =
        std::env::var_os("FF_HI3D_CASCADE_REFERENCE").context("cascade fixtures required")?;
    let prefix =
        std::env::var_os("FF_HI3D_EXTRACTION_REFERENCE").context("raw mesh fixtures required")?;
    let root = Path::new(&root);
    let prefix = Path::new(&prefix);
    let mut records = 0;
    let mut defects = 0;
    for high in [false, true] {
        let anchor_dir = root.join(if high {
            "transition1024-sm86-released-r1"
        } else {
            "transition-sm86-full-r1"
        });
        for case in ["open_loop", "cottage", "robot_crab"] {
            let anchor = MappedCheckpoint::open_component(&anchor_dir, &format!("{case}-fill"))?;
            let source = if case == "open_loop" {
                anchor_dir.clone()
            } else if high {
                root.join(format!("continued1024-{}-sm86-r1", case.replace('_', "-")))
            } else {
                prefix.join(format!("linked-sm89-{case}-r1"))
            };
            let mapped = MappedCheckpoint::open_component(
                &source,
                if case == "open_loop" {
                    "open_loop-fill"
                } else {
                    "mesh"
                },
            )?;
            let t = mapped.tensor(if case == "open_loop" {
                "input_vertices"
            } else {
                "vertices"
            })?;
            ensure!(
                t.dtype() == safetensors::Dtype::F32 && t.shape().len() == 2 && t.shape()[1] == 3,
                "mesh vertex layout differs"
            );
            let vertices = t
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect::<Vec<_>>();
            let original = if case == "open_loop" {
                (0..7).flat_map(|i| [7, (i + 1) % 7, i]).collect::<Vec<_>>()
            } else {
                integers(&mapped, "faces")?
            };
            let expected = integers(&anchor, "added_faces")?;
            let capacity = original.len() / 3 + expected.len() / 3;
            let mut mesh = SparseMesh {
                vertices,
                faces: original.clone(),
            };
            let count = mesh.fill_holes(capacity)?;
            let actual_faces = canonical(&mesh.faces[original.len()..]);
            let expected_faces = canonical(&expected);
            let exact = actual_faces == expected_faces;
            if !exact {
                let actual = actual_faces
                    .iter()
                    .copied()
                    .collect::<std::collections::BTreeSet<_>>();
                let expected = expected_faces
                    .iter()
                    .copied()
                    .collect::<std::collections::BTreeSet<_>>();
                println!(
                    "N5_M4_FILL_DIAGNOSTIC case={case} high={high} missing={} extra={} first_missing={:?} first_extra={:?}",
                    expected.difference(&actual).count(),
                    actual.difference(&expected).count(),
                    expected.difference(&actual).take(8).collect::<Vec<_>>(),
                    actual.difference(&expected).take(8).collect::<Vec<_>>()
                );
            }
            defects += usize::from(!exact);
            ensure!(
                mesh.faces[..original.len()] == original,
                "fill changed original faces"
            );
            println!(
                "{} N5_M4_FILL case={case} high={high} original_faces={} added_faces={count} expected_faces={} oriented_exact={exact} skip_fill_control={}",
                if exact { "PASS" } else { "DEFECT" },
                original.len() / 3,
                expected.len() / 3,
                !expected.is_empty()
            );
            if case == "open_loop" {
                ensure!(
                    count == 5 && capacity > 0,
                    "skip-fill control failed to discriminate"
                );
                mesh.faces.truncate(original.len());
                ensure!(
                    mesh.fill_holes(capacity - 1).is_err() && mesh.faces == original,
                    "short fill capacity wrote output"
                );
            }
            records += 1;
        }
    }
    println!(
        "N5_M4_FILL_GATE records={records} defects={defects} short_capacity=rejected timing=false"
    );
    ensure!(defects == 0, "oriented boundary fill defects");
    Ok(())
}

struct ClosedCubeMesh {
    components: Vec<[i8; 12]>,
    quads: Vec<[usize; 4]>,
    faces: Vec<[usize; 3]>,
}

fn component_sets(row: &[i8; 14]) -> Vec<Vec<[usize; 2]>> {
    let mut groups = vec![Vec::new(); row[12] as usize];
    for (edge, &group) in row[..12].iter().enumerate() {
        if group >= 0 {
            groups[group as usize].push(cube_edge_corners(edge));
        }
    }
    for group in &mut groups {
        group.sort_unstable();
    }
    groups.sort_unstable();
    groups
}

fn oriented<const N: usize>(face: [usize; N]) -> [usize; N] {
    let first = face.iter().enumerate().min_by_key(|&(_, v)| v).unwrap().0;
    std::array::from_fn(|i| face[(first + i) % N])
}

fn closed_case(table: &[[i8; 14]; 256], mask: usize, flip: bool) -> Result<ClosedCubeMesh> {
    let coordinates: Vec<_> = (0..4)
        .flat_map(|x| (0..4).flat_map(move |y| (0..4).map(move |z| [0, x, y, z])))
        .collect();
    let sites = SparseSites::new(coordinates)?;
    let negative = |p: [i32; 4]| {
        let inside = p[1..].iter().all(|&v| (1..=2).contains(&v));
        let sign = inside && mask & (1 << ((p[1] - 1) + 2 * (p[2] - 1) + 4 * (p[3] - 1))) != 0;
        sign ^ flip
    };
    let masks: Vec<usize> = sites
        .coordinates()
        .iter()
        .map(|p| {
            (0..8).fold(0, |mask, i| {
                let corner = [
                    0,
                    p[1] + (i & 1),
                    p[2] + ((i >> 1) & 1),
                    p[3] + ((i >> 2) & 1),
                ];
                mask | (usize::from(negative(corner)) << i)
            })
        })
        .collect();
    let mut resolved = Vec::new();
    for (row, p) in sites.coordinates().iter().enumerate() {
        let mut split = false;
        for axis in 0..3 {
            for side in 0..2 {
                let mut q = *p;
                q[axis + 1] += if side == 0 { -1 } else { 1 };
                if let Some(other) = sites.row(q) {
                    split |= table[masks[row]][13] & (1 << (2 * axis + side)) != 0
                        && table[masks[other as usize]][13] & (1 << (2 * axis + 1 - side)) != 0;
                }
            }
        }
        resolved.push(if split { masks[row] ^ 255 } else { masks[row] });
    }
    let mut owners: BTreeMap<_, Vec<_>> = BTreeMap::new();
    let mut labels = Vec::new();
    for (row, p) in sites.coordinates().iter().enumerate() {
        let components = table[resolved[row]];
        labels.push(std::array::from_fn(|e| components[e]));
        for (edge, &component) in components[..12].iter().enumerate() {
            if component < 0 {
                continue;
            }
            let lower = cube_edge_corners(edge)[0];
            let point = [
                0,
                p[1] + (lower & 1) as i32,
                p[2] + ((lower >> 1) & 1) as i32,
                p[3] + ((lower >> 2) & 1) as i32,
            ];
            owners
                .entry((point, edge / 4))
                .or_default()
                .push((row, row * 4 + component as usize));
        }
    }
    let mut quads = Vec::new();
    let mut faces = Vec::new();
    for ((point, axis), rows) in owners {
        assert_eq!(rows.len(), 4);
        let b = (axis + 1) % 3 + 1;
        let c = (axis + 2) % 3 + 1;
        let mut quad = [0; 4];
        for (i, (db, dc)) in [(-1, -1), (0, -1), (0, 0), (-1, 0)].into_iter().enumerate() {
            quad[i] = rows
                .iter()
                .find(|&&(row, _)| {
                    let p = sites.coordinates()[row];
                    p[b] - point[b] == db && p[c] - point[c] == dc
                })
                .unwrap()
                .1;
        }
        if !negative(point) {
            quad.reverse();
        }
        let [a, b, c, d] = quad;
        quads.push(quad);
        faces.extend(if axis == 1 {
            [[a, b, d], [b, c, d]]
        } else {
            [[a, b, c], [a, c, d]]
        });
    }
    Ok(ClosedCubeMesh {
        components: labels,
        quads,
        faces,
    })
}

fn closed_winding(faces: &[[usize; 3]]) -> bool {
    let mut incidence: BTreeMap<[usize; 2], (usize, i32)> = BTreeMap::new();
    for face in faces {
        for i in 0..3 {
            let a = face[i];
            let b = face[(i + 1) % 3];
            let value = incidence.entry([a.min(b), a.max(b)]).or_default();
            value.0 += 1;
            value.1 += if a < b { 1 } else { -1 };
        }
    }
    incidence
        .values()
        .all(|&(count, direction)| count == 2 && direction == 0)
}

#[test]
fn cube_face_graph_rotations_complements_and_closed_winding() -> Result<()> {
    let table = cube_topology()?;
    assert_eq!(table[6][12], 2);
    assert_eq!(table[249][12], 1);
    assert_eq!(table.iter().map(|row| row[12]).max(), Some(4));
    assert_eq!(table.iter().filter(|row| row[12] == 0).count(), 2);
    assert_eq!(
        (0..256)
            .filter(|&m| component_sets(&table[m]) != component_sets(&table[m ^ 255]))
            .count(),
        120
    );
    let mut rotations = 0;
    for axes in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let parity = (usize::from(axes[0] > axes[1])
            + usize::from(axes[0] > axes[2])
            + usize::from(axes[1] > axes[2]))
            % 2;
        for reflection in 0u8..8 {
            if reflection.count_ones() as usize % 2 != parity {
                continue;
            }
            rotations += 1;
            let map = |corner: usize| {
                axes.iter().enumerate().fold(0, |result, (a, &b)| {
                    result | ((((corner >> b) & 1) ^ usize::from((reflection >> a) & 1)) << a)
                })
            };
            for mask in 0..256 {
                let rotated = (0..8).fold(0, |result, c| result | (((mask >> c) & 1) << map(c)));
                let mut expected = component_sets(&table[mask]);
                for group in &mut expected {
                    for edge in group.iter_mut() {
                        *edge = edge.map(map);
                        edge.sort_unstable();
                    }
                    group.sort_unstable();
                }
                expected.sort_unstable();
                assert_eq!(component_sets(&table[rotated]), expected);
            }
        }
    }
    assert_eq!(rotations, 24);
    let mut agree = 0;
    for mask in 0..256 {
        let first = closed_case(&table, mask, false)?;
        let second = closed_case(&table, mask, true)?;
        assert!(closed_winding(&first.faces) && closed_winding(&second.faces));
        if first.components == second.components {
            agree += 1;
            let mut forward: Vec<_> = first.quads.into_iter().map(oriented).collect();
            let mut reverse: Vec<_> = second
                .quads
                .into_iter()
                .map(|mut q| {
                    q.reverse();
                    oriented(q)
                })
                .collect();
            forward.sort_unstable();
            reverse.sort_unstable();
            assert_eq!(forward, reverse);
        }
        if mask == 1 {
            let mut control = first.faces;
            control[0].reverse();
            assert!(!closed_winding(&control));
        }
    }
    assert_eq!(agree, 172);
    Ok(())
}

#[test]
fn sparse_maps_preserve_batches_axes_children_and_half_even() -> Result<()> {
    let sites = SparseSites::new(vec![[0, 2, 3, 5], [0, 3, 3, 5], [0, 2, 3, 6], [1, 2, 3, 5]])?;
    let maps = sites.neighbours_3x3()?;
    assert_eq!(maps[0][13], 0);
    assert_eq!(maps[0][22], 1);
    assert_eq!(maps[0][14], 2);
    assert_eq!(maps[3][13], 3);
    assert_eq!(maps[3].iter().filter(|&&r| r >= 0).count(), 1);
    assert_ne!(maps[0][22], maps[0][14]);
    let (parents, inverse) = sites.downsample(2)?;
    assert_eq!(
        parents.coordinates(),
        &[[0, 1, 1, 2], [0, 1, 1, 3], [1, 1, 1, 2]]
    );
    assert_eq!(inverse, [0, 0, 1, 2]);
    assert!(sites.downsample(0).is_err());
    let (corners, inverse) =
        SparseSites::deduplicate(vec![[1, 0, 2, 3], [0, 4, 5, 6], [0, 4, 5, 6], [0, 1, 2, 3]])?;
    assert_eq!(
        corners.coordinates(),
        &[[0, 1, 2, 3], [0, 4, 5, 6], [1, 0, 2, 3]]
    );
    assert_eq!(inverse, [2, 1, 1, 0]);
    let coordinates: Vec<_> = (0..3)
        .flat_map(|x| (0..2).flat_map(move |y| (0..2).map(move |z| [0, x, y, z])))
        .collect();
    let cubes = SparseSites::new((0..12).map(|i| coordinates[i * 7 % 12]).collect())?;
    let corners = cubes.cube_corners()?;
    assert_eq!(corners.sites.coordinates().len(), 36);
    assert_eq!(corners.cube_to_corner.len(), 96);
    assert_eq!(corners.contributors.len(), 96);
    assert_eq!(corners.contributor_offsets.last(), Some(&96));
    let mut degrees = std::collections::BTreeSet::new();
    let mut control_mismatches = 0;
    for (unique, pair) in corners.contributor_offsets.windows(2).enumerate() {
        degrees.insert(pair[1] - pair[0]);
        for &source in &corners.contributors[pair[0] as usize..pair[1] as usize] {
            assert_eq!(corners.cube_to_corner[source as usize] as usize, unique);
            let p = cubes.coordinates()[source as usize / 8];
            let c = source % 8;
            assert_eq!(
                corners.sites.coordinates()[unique],
                [
                    p[0],
                    p[1] + (c & 1) as i32,
                    p[2] + ((c >> 1) & 1) as i32,
                    p[3] + ((c >> 2) & 1) as i32
                ]
            );
            let swapped = ((c & 1) << 2) | (c & 2) | ((c & 4) >> 2);
            control_mismatches += usize::from(
                corners.cube_to_corner[source as usize]
                    != corners.cube_to_corner[source as usize / 8 * 8 + swapped as usize],
            );
        }
    }
    assert_eq!(degrees, [1, 2, 4, 8].into_iter().collect());
    assert_eq!(control_mismatches, 48);
    assert!(
        SparseSites::new(vec![[0, i32::MAX, 0, 0]])?
            .cube_corners()
            .is_err()
    );
    let masks = [
        [false, true, false, false, false, false, false, false],
        [false; 8],
        [false; 8],
        [false, false, false, false, true, false, false, false],
    ];
    let (children, source) = sites.subdivide(&masks, 2)?;
    assert_eq!(children.coordinates(), &[[0, 5, 6, 10], [1, 4, 6, 11]]);
    assert_eq!(source, [[0, 1], [3, 4]]);
    assert!(sites.subdivide(&masks, 1).is_err());
    let z_first =
        std::array::from_fn(|child| std::array::from_fn(|axis| ((child >> (2 - axis)) & 1) as i32));
    let (children, source) = sites.subdivide_with_offsets(&masks, 2, &z_first)?;
    assert_eq!(children.coordinates(), &[[0, 4, 6, 11], [1, 5, 6, 10]]);
    assert_eq!(source, [[0, 1], [3, 4]]);
    assert!(
        sites
            .subdivide_with_offsets(&masks, 2, &[[0; 3]; 8])
            .is_err()
    );
    assert!(sites.serialized_windows(0).is_err());
    assert!(
        SparseSites::new(vec![[0, 65536, 0, 0]])?
            .serialized_windows(48)
            .is_err()
    );
    let ties =
        SparseSites::new(vec![[0, 0, 1, 2], [0, 1, 1, 2], [1, 0, 1, 2]])?.round_unique(512, 513)?;
    assert_eq!(
        ties.coordinates(),
        &[[0, 0, 2, 2], [0, 2, 2, 2], [1, 0, 2, 2]]
    );
    for (i, &point) in ties.coordinates().iter().enumerate() {
        assert_eq!(ties.row(point), Some(i as i32));
    }
    let sites = SparseSites::new(vec![
        [0, 511, 511, 511],
        [0, 1, 0, 0],
        [0, 0, 0, 0],
        [1, 0, 0, 0],
    ])?;
    let rounded = sites.round_unique(512, 2)?;
    assert_eq!(
        rounded.coordinates(),
        &[[0, 0, 0, 0], [0, 1, 1, 1], [1, 0, 0, 0]]
    );
    assert!(sites.round_unique(511, 2).is_err());
    assert!(SparseSites::new(vec![[0, 1, 2, 3], [0, 1, 2, 3]]).is_err());
    assert!(SparseSites::new(vec![[0, 0, -1, 0]]).is_err());
    assert!(SparseSites::new(vec![[1, 0, 0, 0], [0, 0, 0, 0]]).is_err());
    assert!(
        SparseSites::new(vec![[0, i32::MAX, 0, 0]])?
            .neighbours_3x3()
            .is_err()
    );
    assert!(
        SparseSites::new(vec![[0, i32::MAX, 0, 0]])?
            .subdivide(&[[true; 8]], 8)
            .is_err()
    );
    Ok(())
}
