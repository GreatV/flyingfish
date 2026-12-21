use anyhow::{Context, Result, bail, ensure};
use std::io::{BufWriter, Write};

/// A triangle mesh for the mesh writers: row-major positions [rows, 3],
/// triangle indices [faces, 3], optional per-vertex RGB bytes [rows, 3] and
/// named extra per-vertex float channels [rows].
pub struct MeshWrite<'a> {
    pub positions: &'a [f32],
    pub triangles: &'a [i32],
    pub rgb: Option<&'a [u8]>,
    pub extras: &'a [(&'a str, &'a [f32])],
}

impl MeshWrite<'_> {
    fn rows(&self) -> Result<usize> {
        let rows = self.positions.len() / 3;
        ensure!(
            !self.positions.is_empty() && self.positions.len() == rows * 3,
            "mesh positions extent"
        );
        ensure!(
            self.triangles.len().is_multiple_of(3),
            "mesh triangle extent"
        );
        if let Some(rgb) = self.rgb {
            ensure!(rgb.len() == rows * 3, "mesh RGB extent");
        }
        for (name, values) in self.extras {
            ensure!(values.len() == rows, "mesh extra channel {name} extent");
        }
        Ok(rows)
    }
}

/// Binary little-endian PLY with float x y z, optional uchar red green blue
/// and named float extras, and uchar-count/int-index triangle lists. The
/// publisher's mesh export stores vertex colours as bytes scaled linearly
/// from the attribute values (o_voxel postprocess.py:281-284); no sRGB
/// conversion is applied here either.
pub fn write_ply(writer: impl Write, mesh: &MeshWrite<'_>) -> Result<()> {
    let rows = mesh.rows()?;
    let faces = mesh.triangles.len() / 3;
    let mut header = format!(
        "ply\nformat binary_little_endian 1.0\nelement vertex {rows}\nproperty float x\nproperty float y\nproperty float z\n"
    );
    if mesh.rgb.is_some() {
        header.push_str("property uchar red\nproperty uchar green\nproperty uchar blue\n");
    }
    for (name, _) in mesh.extras {
        header.push_str(&format!("property float {name}\n"));
    }
    header.push_str(&format!(
        "element face {faces}\nproperty list uchar int vertex_index\nend_header\n"
    ));
    let mut writer = BufWriter::with_capacity(64 * 1024, writer);
    writer.write_all(header.as_bytes())?;
    let mut vertex = Vec::with_capacity(12 + 3 + 4 * mesh.extras.len());
    for row in 0..rows {
        vertex.clear();
        for value in &mesh.positions[row * 3..row * 3 + 3] {
            vertex.extend_from_slice(&value.to_le_bytes());
        }
        if let Some(rgb) = mesh.rgb {
            vertex.extend_from_slice(&rgb[row * 3..row * 3 + 3]);
        }
        for (_, values) in mesh.extras {
            vertex.extend_from_slice(&values[row].to_le_bytes());
        }
        writer.write_all(&vertex)?;
    }
    let mut face_buf = [0u8; 13];
    face_buf[0] = 3;
    for face in mesh.triangles.as_chunks::<3>().0 {
        face_buf[1..5].copy_from_slice(&face[0].to_le_bytes());
        face_buf[5..9].copy_from_slice(&face[1].to_le_bytes());
        face_buf[9..13].copy_from_slice(&face[2].to_le_bytes());
        writer.write_all(&face_buf)?;
    }
    writer.flush()?;
    Ok(())
}

/// OBJ with v x y z r g b (the common vertex-colour extension, RGB as [0, 1]
/// floats from the byte channels) and 1-based f v1 v2 v3 triangles. Extra
/// float channels have no OBJ slot and are not written.
pub fn write_obj(writer: impl Write, mesh: &MeshWrite<'_>) -> Result<()> {
    let rows = mesh.rows()?;
    let mut writer = BufWriter::with_capacity(64 * 1024, writer);
    for row in 0..rows {
        let [x, y, z] = [
            mesh.positions[row * 3],
            mesh.positions[row * 3 + 1],
            mesh.positions[row * 3 + 2],
        ];
        if let Some(rgb) = mesh.rgb {
            let [r, g, b] = [
                f32::from(rgb[row * 3]) / 255.0,
                f32::from(rgb[row * 3 + 1]) / 255.0,
                f32::from(rgb[row * 3 + 2]) / 255.0,
            ];
            writeln!(writer, "v {x} {y} {z} {r} {g} {b}")?;
        } else {
            writeln!(writer, "v {x} {y} {z}")?;
        }
    }
    for face in mesh.triangles.as_chunks::<3>().0 {
        let mut one_based = [0i32; 3];
        for (slot, &index) in one_based.iter_mut().zip(face) {
            ensure!(index >= 0, "negative OBJ face index {index}");
            *slot = index.checked_add(1).context("OBJ face index overflow")?;
        }
        writeln!(
            writer,
            "f {} {} {}",
            one_based[0], one_based[1], one_based[2]
        )?;
    }
    writer.flush()?;
    Ok(())
}

/// A triangle mesh read from a mesh file: row-major positions [rows, 3] and
/// triangle indices [faces, 3].
pub struct MeshRead {
    pub positions: Vec<f32>,
    pub triangles: Vec<i32>,
}

/// Reads the binary little-endian PLY layout `write_ply` emits (float x y z,
/// optional uchar red green blue, named float extras, uchar-count/int-index
/// triangle lists; extra vertex properties are skipped by size) and OBJ `v`
/// vertex and `f` triangle lines (other lines are ignored). Vertex colours
/// and extras are discarded.
pub fn read_mesh(bytes: &[u8], extension: &str) -> Result<MeshRead> {
    match extension {
        "ply" => read_ply(bytes),
        "obj" => read_obj(bytes),
        other => bail!("unsupported mesh extension {other:?}"),
    }
}

fn read_ply(bytes: &[u8]) -> Result<MeshRead> {
    let header_end = bytes
        .windows("end_header\n".len())
        .position(|window| window == b"end_header\n")
        .map(|position| position + "end_header\n".len())
        .context("PLY end_header missing")?;
    let header = std::str::from_utf8(&bytes[..header_end])?;
    ensure!(
        header.contains("format binary_little_endian 1.0"),
        "only binary little-endian PLY is supported"
    );
    let mut vertex_properties = 0usize;
    let mut leading_floats = 0usize;
    let mut vertex_bytes = 0usize;
    let mut faces = 0usize;
    let mut rows = 0usize;
    let mut in_vertices = false;
    for line in header.lines() {
        let words: Vec<_> = line.split_whitespace().collect();
        match (words.first().copied(), in_vertices) {
            (Some("element"), _) => {
                in_vertices = words.get(1).copied() == Some("vertex");
                if words.get(1).copied() == Some("face") {
                    faces = words
                        .get(2)
                        .and_then(|count| count.parse::<usize>().ok())
                        .context("PLY face count")?;
                }
                if in_vertices {
                    rows = words
                        .get(2)
                        .and_then(|count| count.parse::<usize>().ok())
                        .context("PLY vertex count")?;
                }
            }
            (Some("property"), true) => {
                let prop_bytes = match words.get(1).copied() {
                    Some("float") | Some("float32") => {
                        if vertex_properties < 3 {
                            leading_floats += 1;
                        }
                        4usize
                    }
                    Some("uchar") | Some("uint8") => 1,
                    Some("int") | Some("int32") => 4,
                    other => bail!("unsupported PLY property type {other:?}"),
                };
                vertex_properties += 1;
                vertex_bytes = vertex_bytes
                    .checked_add(prop_bytes)
                    .context("PLY vertex stride overflow")?;
            }
            _ => {}
        }
    }
    ensure!(
        vertex_properties >= 3 && leading_floats == 3 && vertex_bytes >= 12,
        "PLY vertex properties must begin with float x y z"
    );
    let mut body = &bytes[header_end..];
    let needed_vertex_bytes = rows
        .checked_mul(vertex_bytes)
        .context("PLY vertex byte count overflow")?;
    let needed_face_bytes = faces
        .checked_mul(13)
        .context("PLY face byte count overflow")?;
    let needed_total = needed_vertex_bytes
        .checked_add(needed_face_bytes)
        .context("PLY body size overflow")?;
    ensure!(
        body.len() >= needed_total,
        "truncated PLY body: need {needed_total} bytes, have {}",
        body.len()
    );
    let pos_len = rows.checked_mul(3).context("PLY position count overflow")?;
    let mut positions = Vec::with_capacity(pos_len);
    for _ in 0..rows {
        let row = body.get(..vertex_bytes).context("truncated PLY vertex")?;
        body = &body[vertex_bytes..];
        positions.extend(
            row[..12]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|value| f32::from_le_bytes(*value)),
        );
    }
    let tri_len = faces
        .checked_mul(3)
        .context("PLY triangle count overflow")?;
    let mut triangles = Vec::with_capacity(tri_len);
    for _ in 0..faces {
        let count = *body.first().context("truncated PLY face count")? as usize;
        ensure!(count == 3, "PLY face with {count} vertices");
        body = &body[1..];
        let face = body.get(..12).context("truncated PLY face")?;
        body = &body[12..];
        triangles.extend(
            face.as_chunks::<4>()
                .0
                .iter()
                .map(|value| i32::from_le_bytes(*value)),
        );
    }
    Ok(MeshRead {
        positions,
        triangles,
    })
}

fn read_obj(bytes: &[u8]) -> Result<MeshRead> {
    let text = std::str::from_utf8(bytes)?;
    let mut positions = Vec::new();
    let mut triangles = Vec::new();
    for line in text.lines() {
        let mut words = line.split_whitespace();
        match words.next() {
            Some("v") => {
                let values: Vec<f32> = words
                    .take(3)
                    .map(|word| word.parse::<f32>())
                    .collect::<Result<_, _>>()
                    .context("OBJ vertex")?;
                ensure!(
                    values.len() == 3 && values.iter().all(|v| v.is_finite()),
                    "OBJ vertex requires 3 finite coordinates"
                );
                positions.extend(values);
            }
            Some("f") => {
                // Positive indices are 1-based; negative indices count back
                // from the vertex count at this face (OBJ relative
                // references). Polygons other than triangles are rejected,
                // not truncated.
                let rows = positions.len() / 3;
                let rows_i64 = i64::try_from(rows).context("OBJ vertex count overflow")?;
                let indices: Vec<i32> = words
                    .map(|word| {
                        word.split('/')
                            .next()
                            .and_then(|index| index.parse::<i32>().ok())
                            .context("OBJ face index")
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                ensure!(
                    indices.len() == 3,
                    "OBJ face carries {} vertex references; only triangles are supported",
                    indices.len()
                );
                let resolved: Vec<i32> = indices
                    .iter()
                    .map(|&index| {
                        let zero_based = if index > 0 {
                            i64::from(index) - 1
                        } else {
                            rows_i64
                                .checked_add(i64::from(index))
                                .context("OBJ relative face index overflow")?
                        };
                        ensure!(
                            zero_based >= 0 && zero_based < rows_i64,
                            "OBJ face index {index} outside the {rows} defined vertices"
                        );
                        i32::try_from(zero_based).context("OBJ resolved face index exceeds i32")
                    })
                    .collect::<Result<_>>()?;
                triangles.extend(resolved);
            }
            _ => {}
        }
    }
    Ok(MeshRead {
        positions,
        triangles,
    })
}
