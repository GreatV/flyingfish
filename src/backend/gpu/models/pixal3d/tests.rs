use super::*;
use crate::backend::gpu::env_path;
use crate::backend::gpu::fixture_reference;
use crate::format::checkpoint::MappedCheckpoint;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, path::PathBuf};

type CellId = (String, String, Option<String>);
struct HostTensor {
    shape: Vec<usize>,
    values: Vec<f64>,
}
fn tensor(path: &Path, key: &str) -> Result<HostTensor> {
    let checkpoint = MappedCheckpoint::open_component(
        path.parent().context("tensor parent missing")?,
        path.file_stem()
            .and_then(|x| x.to_str())
            .context("tensor stem missing")?,
    )?;
    let tensors = checkpoint.component_tensors()?;
    let t = tensors
        .get(key)
        .with_context(|| format!("{} lacks {key}", path.display()))?;
    let values = match t.dtype.as_str() {
        "F32" => t
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b) as f64)
            .collect(),
        "F64" => t
            .data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b))
            .collect(),
        "BF16" => t
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16::from_le_bytes(*b).to_f64())
            .collect(),
        "F16" => t
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::f16::from_le_bytes(*b).to_f64())
            .collect(),
        "I32" => t
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b) as f64)
            .collect(),
        "I64" => t
            .data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b) as f64)
            .collect(),
        "U64" => t
            .data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| u64::from_le_bytes(*b) as f64)
            .collect(),
        "BOOL" => t.data.iter().map(|&x| x as f64).collect(),
        dtype => anyhow::bail!("unsupported reference dtype {dtype}"),
    };
    Ok(HostTensor {
        shape: t.shape.clone(),
        values,
    })
}
fn f32_tensor(path: &Path, key: &str) -> Result<Vec<f32>> {
    Ok(tensor(path, key)?
        .values
        .into_iter()
        .map(|x| x as f32)
        .collect())
}
fn half_tensor(path: &Path, key: &str) -> Result<Vec<f16>> {
    let checkpoint = MappedCheckpoint::open_component(
        path.parent().context("feature bank parent missing")?,
        path.file_stem()
            .and_then(|v| v.to_str())
            .context("feature bank stem missing")?,
    )?;
    let t = checkpoint.tensor(key)?;
    ensure!(
        t.dtype() == Dtype::F16,
        "feature bank must retain F16 storage"
    );
    Ok(t.data()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|v| f16::from_le_bytes(*v))
        .collect())
}
fn indices(value: &Value) -> Result<Vec<usize>> {
    value
        .as_array()
        .context("selected rows missing")?
        .iter()
        .map(|v| usize::try_from(v.as_u64().context("invalid selected row")?).map_err(Into::into))
        .collect()
}
fn selected_values<T: DeviceRepr + Copy>(
    d: &Device,
    values: &CudaSlice<T>,
    rows: &[usize],
    width: usize,
    convert: impl Fn(T) -> f64,
) -> Result<Vec<f64>> {
    ensure!(
        width > 0
            && values.len().is_multiple_of(width)
            && rows.iter().all(|&r| r < values.len() / width),
        "selected rows outside feature bank"
    );
    let mut output = Vec::with_capacity(rows.len() * width);
    for &row in rows {
        output.extend(
            d.stream
                .clone_dtoh(&values.slice(row * width..(row + 1) * width))?
                .into_iter()
                .map(&convert),
        );
    }
    Ok(output)
}
fn bank_sites(path: &Path) -> Result<SparseSites> {
    let grid = tensor(path, "grid_coord")?;
    let batch = tensor(path, "batch")?;
    ensure!(
        grid.shape == [batch.values.len(), 3],
        "feature bank grid/batch extent mismatch"
    );
    SparseSites::new(
        grid.values
            .as_chunks::<3>()
            .0
            .iter()
            .zip(batch.values)
            .map(|(p, b)| [b as i32, p[0] as i32, p[1] as i32, p[2] as i32])
            .collect(),
    )
}
fn id(table: &str, name: &str, key: Option<&str>) -> CellId {
    (table.into(), name.into(), key.map(str::to_owned))
}

struct OperationGate {
    root: PathBuf,
    kind: String,
    prefix: &'static str,
    cells: BTreeMap<String, Value>,
    seen: BTreeSet<String>,
    defects: usize,
    decoder_anchor: Option<PathBuf>,
    decoder_key: Option<String>,
}
impl OperationGate {
    fn cascade(section: &str, case: Option<&str>, count: usize) -> Result<Self> {
        let root = env_path("FF_HI3D_CASCADE_REFERENCE")?;
        let freeze: Value = serde_json::from_slice(&std::fs::read(root.join("FROZEN.json"))?)?;
        ensure!(
            freeze["status"] == "FROZEN" && freeze["numeric_cells"] == 228,
            "invalid high-grid reference freeze"
        );
        let source = if let Some(case) = case {
            &freeze[section][case]
        } else {
            &freeze[section]
        };
        let mut cells: BTreeMap<String, Value> = serde_json::from_value(source["metrics"].clone())?;
        if section.starts_with("G2") {
            cells.retain(|name, _| {
                name.ends_with("/velocity")
                    || name.ends_with("/rotated_q")
                    || name.ends_with("/rotated_k")
            });
        }
        ensure!(cells.len() == count, "high-grid frozen coverage differs");
        for (name, cell) in &mut cells {
            let anchor = cell["pairs"][0]["left"]
                .as_str()
                .context("high-grid per-cell reference provenance missing")?;
            let (file, key) = if section == "G6_geometry" {
                ("taps.safetensors", name.as_str())
            } else {
                name.split_once('/')
                    .context("high-grid cell has no tensor key")?
            };
            cell["anchor_file"] = format!("{anchor}/{file}").into();
            cell["anchor_tensor"] = key.into();
            cell["bounds"] = cell["tau"].clone();
            if section == "G6_stages" && name.ends_with("/activated_fields") {
                ensure!(
                    source["controls"]
                        .as_array()
                        .context("field controls missing")?
                        .iter()
                        .filter(|c| c["cell"] == *name && c["kind"] == "swap_xz_fields")
                        .all(|c| c["detection_statistic"] == "rmse" && c["pass"] == true),
                    "field detection contract differs"
                );
                cell["detection_statistic"] = "rmse".into();
            }
        }
        Ok(Self {
            root,
            kind: format!("{section}/{}", case.unwrap_or("bounded")),
            prefix: "N5_M4",
            cells,
            seen: BTreeSet::new(),
            defects: 0,
            decoder_anchor: None,
            decoder_key: None,
        })
    }

    fn decoder(kind: &str, freeze_name: &str, anchor_name: &str, count: usize) -> Result<Self> {
        let root = env_path("FF_HI3D_DECODER_REFERENCE")?;
        let freeze_path = env_path(freeze_name)?;
        let anchor = env_path(anchor_name)?;
        let freeze: Value = serde_json::from_slice(&std::fs::read(freeze_path)?)?;
        ensure!(
            freeze["reference_protocol"] == "PASS",
            "decoder reference protocol is invalid"
        );
        let cells: BTreeMap<String, Value> = serde_json::from_value(freeze["cells"].clone())?;
        ensure!(
            cells.len() == count
                && cells
                    .values()
                    .all(|cell| cell["reference_protocol"] == "PASS"),
            "decoder cell coverage or protocol mismatch"
        );
        let decoder_anchor = Some(anchor.join("anchor.safetensors"));
        Ok(Self {
            root,
            kind: kind.into(),
            prefix: "N5_M2B",
            cells,
            seen: BTreeSet::new(),
            defects: 0,
            decoder_anchor,
            decoder_key: None,
        })
    }
    fn extraction() -> Result<Self> {
        let root = env_path("FF_HI3D_EXTRACTION_REFERENCE")?;
        let freeze: Value = serde_json::from_slice(&std::fs::read(root.join("FROZEN.json"))?)?;
        let source = freeze["continuous_cells"]
            .as_array()
            .context("extraction cells missing")?;
        ensure!(
            source.len() == 12 && freeze["native_candidates"] == 0,
            "invalid extraction freeze coverage"
        );
        let mut cells = BTreeMap::new();
        for cell in source {
            ensure!(
                cell["pairs"].as_array().is_some_and(|p| p.len() == 45),
                "extraction reference pairs missing"
            );
            for metric in ["max_abs", "rmse"] {
                ensure!(
                    cell["control"]["tau_multiple"][metric]
                        .as_f64()
                        .is_some_and(|v| v > 10.0),
                    "weak extraction reference control"
                );
            }
            let name = cell["name"]
                .as_str()
                .context("extraction cell name missing")?;
            let mut cell = cell.clone();
            cell["bounds"] = cell["tau"].clone();
            ensure!(
                cells.insert(name.to_owned(), cell).is_none(),
                "duplicate extraction cell"
            );
        }
        Ok(Self {
            root,
            kind: "extraction".into(),
            prefix: "N5_M3",
            cells,
            seen: BTreeSet::new(),
            defects: 0,
            decoder_anchor: None,
            decoder_key: None,
        })
    }
    fn score(&mut self, name: &str, values: &[f64], control: bool) -> Result<()> {
        if !control {
            ensure!(self.seen.insert(name.into()), "duplicate operation score");
        }
        self.measure(name, values, control)
    }
    fn replay(&mut self, name: &str, values: &[f64], mode: &str) -> Result<()> {
        ensure!(self.seen.contains(name), "unscored operation replay");
        println!("N5_M2B_MODE cell={name} mode={mode}");
        self.measure(name, values, false)
    }
    fn measure(&mut self, name: &str, values: &[f64], control: bool) -> Result<()> {
        let cell = self.cells.get(name).context("cell outside frozen scope")?;
        let anchor = if let Some(path) = cell["anchor_file"].as_str() {
            tensor(
                &self.root.join(path),
                cell["anchor_tensor"]
                    .as_str()
                    .context("anchor tensor missing")?,
            )?
        } else if let Some(path) = &self.decoder_anchor {
            if let Some(source) = cell["source_cell"].as_str() {
                let source = tensor(path, source)?;
                let width = source.shape[1];
                let rows = cell["selector"]["rows"]
                    .as_array()
                    .context("selector rows missing")?;
                let mut values = Vec::with_capacity(rows.len() * width);
                for row in rows {
                    let row = usize::try_from(row.as_u64().context("invalid selector row")?)?;
                    ensure!(row < source.shape[0], "selector exceeds anchor rows");
                    values.extend_from_slice(&source.values[row * width..(row + 1) * width]);
                }
                HostTensor {
                    shape: vec![rows.len(), width],
                    values,
                }
            } else {
                tensor(path, self.decoder_key.as_deref().unwrap_or(name))?
            }
        } else {
            tensor(
                &self.root.join(&self.kind).join("anchor.safetensors"),
                &format!("{name}.anchor"),
            )?
        };
        let errors = metrics(values, &anchor.values)?;
        for metric in ["max_abs", "rmse"] {
            let bound = cell[if self.decoder_anchor.is_some() {
                "tau"
            } else {
                "bounds"
            }][metric]
                .as_f64()
                .context("bound missing")?;
            let value = errors[metric];
            if control && cell["detection_statistic"] == "rmse" && metric == "max_abs" {
                println!(
                    "{}_CONTROL_MEASUREMENT cell={name} metric={metric} value={value:.15e} bound={bound:.15e} detection_statistic=rmse",
                    self.prefix
                );
                continue;
            }
            if !control && let Some(bound) = cell["original_tau"][metric].as_f64() {
                println!(
                    "N5_M2B_ORIGINAL_FIELD_METRIC cell={name} metric={metric} value={value:.15e} bound={bound:.15e} result={}",
                    if value > bound { "DEFECT" } else { "PASS" }
                );
            }
            let defect = if control {
                value <= 10.0 * bound
            } else {
                value > bound
            };
            self.defects += usize::from(defect);
            println!(
                "{}_METRIC kind={} cell={name} metric={metric} value={value:.15e} bound={bound:.15e} control={control} result={}",
                self.prefix,
                self.kind,
                if defect { "DEFECT" } else { "PASS" }
            );
        }
        Ok(())
    }
    fn finish(self) -> Result<()> {
        ensure!(
            self.seen.len() == self.cells.len(),
            "operation cells unexecuted"
        );
        println!(
            "{}_GATE {} kind={} cells={} defects={} timing=false",
            self.prefix,
            if self.defects == 0 { "PASS" } else { "DEFECT" },
            self.kind,
            self.seen.len(),
            self.defects
        );
        ensure!(self.defects == 0, "finite operation candidate defects");
        Ok(())
    }
}

fn lattice(path: &Path, key: &str) -> Result<Vec<[i32; 3]>> {
    let t = tensor(path, key)?;
    ensure!(
        t.shape.len() == 2
            && t.shape[1] == 4
            && t.values.as_chunks::<4>().0.iter().all(|p| p[0] == 0.0),
        "single-sample lattice required"
    );
    Ok(t.values
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| [p[1] as i32, p[2] as i32, p[3] as i32])
        .collect())
}

fn normalized_features<
    I: DeviceRepr + Copy + 'static,
    O: DeviceRepr + Copy + ValidAsZeroBits + 'static,
>(
    d: &Device,
    plan: &crate::backend::gpu::ops::sparse::BatchGroupNorm,
    input: Vec<I>,
    affine: [&CudaSlice<f32>; 2],
    shape: [usize; 2],
    selected: &[usize],
    convert: impl Fn(O) -> f64,
) -> Result<Vec<f64>> {
    let [n, c] = shape;
    let x = d.stream.clone_htod(&input)?;
    drop(input);
    let output = d.stream.alloc_zeros::<O>(n * c)?;
    plan.run::<I, O>(
        matrix(ptr(&x, d), n, c)?,
        [
            view(affine[0], &d.stream, 0, [c as u32], [1])?,
            view(affine[1], &d.stream, 0, [c as u32], [1])?,
        ],
        &mut TensorMut(matrix(ptr(&output, d), n, c)?),
    )?;
    ensure!(
        selected.iter().all(|&row| row < n),
        "norm selected row exceeds support"
    );
    selected_values(d, &output, selected, c, convert)
}

fn head_case<T: DeviceRepr + Copy + ValidAsZeroBits + 'static>(
    decoder: &PixalDecoder,
    gate: &mut OperationGate,
    case: &str,
    stage: usize,
    input: Vec<T>,
) -> Result<()> {
    let name = format!("decoder.dec.dec{stage}.up.upsample");
    let bank = fixture_reference("FF_HI3D_DECODER", case, "REFERENCE")?
        .join(format!("{name}.input.safetensors"));
    let sites = bank_sites(&bank)?;
    let n = sites.coordinates().len();
    ensure!(input.len().is_multiple_of(n), "head input extent mismatch");
    let c = input.len() / n;
    let d = &decoder.device;
    let input = d.stream.clone_htod(&input)?;
    let x = matrix::<T>(ptr(&input, d), n, c)?;
    let workspace = PointWorkspace::new(decoder, &sites, [c, c], false)?;
    let maps = fixture_reference("FF_HI3D_HEAD", case, "REFERENCE")?.join("maps.safetensors");
    let rows: Vec<_> = tensor(&maps, &format!("{name}.selected_parents"))?
        .values
        .into_iter()
        .map(|v| v as usize)
        .collect();
    gate.decoder_anchor =
        Some(fixture_reference("FF_HI3D_HEAD", case, "REFERENCE")?.join("anchor.safetensors"));
    let w = decoder
        .weights
        .float
        .get(&format!("{name}.cls_head.fc.0.weights"))
        .context("head norm weight missing")?;
    let b = decoder
        .weights
        .float
        .get(&format!("{name}.cls_head.fc.0.bias"))
        .context("head norm bias missing")?;
    let normalized = d.stream.alloc_zeros::<f32>(n * c)?;
    decoder.point_norm(
        &workspace.norms,
        &format!("{name}.cls_head.fc.0"),
        x,
        &mut TensorMut(matrix::<f32>(ptr(&normalized, d), n, c)?),
    )?;
    gate.decoder_key = Some(format!("{name}.normalized"));
    gate.score(
        &format!("{case}.{name}.normalized"),
        &selected_values(d, &normalized, &rows, c, f64::from)?,
        false,
    )?;
    drop(normalized);
    let offsets: Vec<_> = (0..n)
        .step_by(47)
        .chain(std::iter::once(n))
        .map(|v| v as u32)
        .collect();
    let plan = BatchGroupNorm::new(d, &offsets, c, 32, 1e-6, 64 << 20)?;
    let wrong = d.stream.alloc_zeros::<f32>(n * c)?;
    plan.run::<T, f32>(
        x,
        [
            view(w, &d.stream, 0, [c as u32], [1])?,
            view(b, &d.stream, 0, [c as u32], [1])?,
        ],
        &mut TensorMut(matrix(ptr(&wrong, d), n, c)?),
    )?;
    gate.score(
        &format!("{case}.{name}.normalized"),
        &selected_values(d, &wrong, &rows, c, f64::from)?,
        true,
    )?;
    drop(wrong);
    let logits = decoder.point_head(&workspace, x, stage)?;
    let values = d.stream.clone_dtoh(&logits)?;
    drop(logits);
    let scores: Vec<_> = values.iter().map(|&v| f64::from(v)).collect();
    gate.decoder_key = Some(format!("{name}.logits"));
    gate.score(&format!("{case}.{name}.logits"), &scores, false)?;
    let permutation = [0, 4, 2, 6, 1, 5, 3, 7];
    let wrong: Vec<_> = values
        .as_chunks::<8>()
        .0
        .iter()
        .flat_map(|row| permutation.map(|i| f64::from(row[i])))
        .collect();
    gate.score(&format!("{case}.{name}.logits"), &wrong, true)?;
    let selectors = env_path("FF_HI3D_HEAD_SELECTORS")?;
    let key = format!("{case}.stage{stage}");
    let stable = tensor(&selectors, &format!("{key}.stable"))?.values;
    let expected = tensor(&selectors, &format!("{key}.expected_occupied"))?.values;
    ensure!(
        stable.len() == values.len() && expected.len() == values.len(),
        "stable selector extent mismatch"
    );
    let decision_defects = values
        .iter()
        .zip(&stable)
        .zip(&expected)
        .filter(|((v, s), e)| **s != 0.0 && ((**v > 0.0) != (**e != 0.0)))
        .count();
    gate.defects += decision_defects;
    let active: Vec<_> = values
        .as_chunks::<8>()
        .0
        .iter()
        .map(|row| std::array::from_fn(|i| row[i] > 0.0))
        .collect();
    let offsets =
        std::array::from_fn(|i| [((i >> 2) & 1) as i32, ((i >> 1) & 1) as i32, (i & 1) as i32]);
    let (children, source) = sites.subdivide_with_offsets(&active, 12_000_000, &offsets)?;
    let source_map: BTreeMap<_, _> = source
        .iter()
        .enumerate()
        .map(|(r, p)| ((p[0] as usize, p[1] as usize), r))
        .collect();
    let mut associations = 0;
    for (i, (&s, &e)) in stable.iter().zip(&expected).enumerate() {
        if s == 0.0 || e == 0.0 {
            continue;
        }
        let parent = i / 8;
        let child = i % 8;
        if let Some(&row) = source_map.get(&(parent, child)) {
            let p = sites.coordinates()[parent];
            ensure!(
                children.coordinates()[row]
                    == [
                        p[0],
                        2 * p[1] + offsets[child][0],
                        2 * p[2] + offsets[child][1],
                        2 * p[3] + offsets[child][2]
                    ],
                "stable child coordinate/source mismatch"
            );
            associations += 1;
        }
    }
    println!(
        "N5_M2B_STABLE {} selector={key} decision_defects={decision_defects} physical_associations={associations} near_zero_propagated=true",
        if decision_defects == 0 {
            "PASS"
        } else {
            "DEFECT"
        }
    );
    drop(workspace);
    let projection = decoder.point_project(x, stage)?;
    let projected = selected_values(d, &projection, &rows, 8 * c, f16::to_f64)?;
    gate.decoder_key = Some(format!("{name}.projection"));
    gate.score(&format!("{case}.{name}.projection"), &projected, false)?;
    let wrong: Vec<_> = projected
        .chunks_exact(8 * c)
        .flat_map(|row| {
            permutation
                .iter()
                .flat_map(move |&i| row[i * c..(i + 1) * c].iter().copied())
        })
        .collect();
    gate.score(&format!("{case}.{name}.projection"), &wrong, true)?;
    let pairs = d.stream.clone_htod(source.as_flattened())?;
    let features = d.stream.alloc_zeros::<f16>(source.len() * c)?;
    decoder.c2s(
        &projection,
        &pairs,
        &features,
        [n, source.len(), c, c],
        false,
    )?;
    for &parent in &rows {
        for child in 0..8 {
            if let Some(&row) = source_map.get(&(parent, child)) {
                let actual = d
                    .stream
                    .clone_dtoh(&features.slice(row * c..(row + 1) * c))?;
                let wanted = d.stream.clone_dtoh(
                    &projection.slice((parent * 8 + child) * c..(parent * 8 + child + 1) * c),
                )?;
                ensure!(
                    actual == wanted,
                    "physical child feature association mismatch"
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires admitted GPU, published decoder and frozen reference inputs"]
fn hi3d_decoder_heads_gpu() -> Result<()> {
    let decoder = PixalDecoder::open(
        &Device::new(0)?,
        &env_path("FF_HI3D_MODEL")?,
        DecoderKind::PointTransformer,
        &env_path("FLYINGFISH_RUNTIME_DIR")?,
        6 << 30,
    )?;
    let mut gate = OperationGate::decoder(
        "occupancy-heads",
        "FF_HI3D_DECODER_HEADS_FREEZE",
        "FF_HI3D_HEAD_COTTAGE_REFERENCE",
        18,
    )?;
    for case in ["cottage", "robot"] {
        for stage in [3, 2, 1] {
            let bank = fixture_reference("FF_HI3D_DECODER", case, "REFERENCE")?.join(format!(
                "decoder.dec.dec{stage}.up.upsample.input.safetensors"
            ));
            if stage == 3 {
                head_case(&decoder, &mut gate, case, stage, f32_tensor(&bank, "feat")?)?;
            } else {
                head_case(
                    &decoder,
                    &mut gate,
                    case,
                    stage,
                    half_tensor(&bank, "feat")?,
                )?;
            }
        }
    }
    gate.finish()
}

#[test]
#[ignore = "requires admitted GPU, published decoder and frozen reference inputs"]
fn hi3d_decoder_field_affine_gpu() -> Result<()> {
    let mut decoder = PixalDecoder::open(
        &Device::new(0)?,
        &env_path("FF_HI3D_MODEL")?,
        DecoderKind::PointTransformer,
        &env_path("FLYINGFISH_RUNTIME_DIR")?,
        6 << 30,
    )?;
    let d = &decoder.device;
    let mut gate = OperationGate::decoder(
        "single-round-affine",
        "FF_HI3D_DECODER_AFFINE_FREEZE",
        "FF_HI3D_AFFINE_REFERENCE",
        1,
    )?;
    gate.decoder_anchor = Some(env_path("FF_HI3D_AFFINE_REFERENCE")?.join("outputs.safetensors"));
    gate.decoder_key = Some("anchor".into());
    let rows = indices(&gate.cells["affine.production_qkv"]["definition"]["selected_rows"])?;
    let (n, ci, co) = (11295usize, 512usize, 1536usize);
    let unit = 2f32.powi(-10);
    let input: Vec<_> = (0..n * ci)
        .map(|i| {
            f16::from_f32(1.0 + unit * (1 + (((i / ci) * 127 + (i % ci) * 61) % 251) % 2) as f32)
        })
        .collect();
    let mut weight = vec![f16::ZERO; ci * co];
    let mut bias = vec![f16::ZERO; co];
    for column in 0..co {
        let sign = if (column * 61 % 127).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        weight[column * ci + column * 127 % ci] = f16::from_f32(sign * (1.0 + unit));
        bias[column] = f16::from_f32(sign * unit / 2.0);
    }
    let name = "decoder.mid.block0.attn.qkv";
    decoder
        .weights
        .half
        .insert(format!("{name}.weight"), d.stream.clone_htod(&weight)?);
    decoder
        .weights
        .half
        .insert(format!("{name}.bias"), d.stream.clone_htod(&bias)?);
    let input = d.stream.clone_htod(&input)?;
    let output = d.stream.alloc_zeros::<f16>(n * co)?;
    decoder.point_linear(
        name,
        matrix(ptr(&input, d), n, ci)?,
        &mut TensorMut(matrix(ptr(&output, d), n, co)?),
        true,
    )?;
    gate.score(
        "affine.production_qkv",
        &selected_values(d, &output, &rows, co, f16::to_f64)?,
        false,
    )?;
    decoder.point_linear(
        name,
        matrix(ptr(&input, d), n, ci)?,
        &mut TensorMut(matrix(ptr(&output, d), n, co)?),
        false,
    )?;
    let early = selected_values(d, &output, &rows, co, f16::to_f64)?;
    let wrong: Vec<_> = early
        .into_iter()
        .enumerate()
        .map(|(i, v)| f16::from_f32(v as f32 + bias[i % co].to_f32()).to_f64())
        .collect();
    gate.score("affine.production_qkv", &wrong, true)?;
    gate.finish()
}

fn stage_case<I, O>(
    decoder: &PixalDecoder,
    gate: &mut OperationGate,
    name: &str,
    bank: &Path,
    input: Vec<I>,
    execute: impl Fn(&PointWorkspace<I>, &SparseConv<f32>, CudaSlice<I>) -> Result<CudaSlice<O>>,
    convert: impl Fn(O) -> f64,
) -> Result<()>
where
    I: DeviceRepr + Copy + ValidAsZeroBits + 'static,
    O: DeviceRepr + Copy + 'static,
{
    let cell = &gate.cells[name];
    let rows = indices(&cell["definition"]["selected_rows"])?;
    let ci = cell["definition"]["full_input_shape"][1]
        .as_u64()
        .context("stage input width missing")? as usize;
    let co = cell["definition"]["output_shape"][1]
        .as_u64()
        .context("stage output width missing")? as usize;
    let sites = bank_sites(bank)?;
    let n = sites.coordinates().len();
    ensure!(input.len() == n * ci, "stage input extent mismatch");
    let d = &decoder.device;
    let workspace = PointWorkspace::new(
        decoder,
        &sites,
        [
            ci.max(co),
            co.max(if name.ends_with(".field") { 128 } else { co }),
        ],
        name.ends_with(".field") || name.ends_with(".dec0"),
    )?;
    let max_width = ci.max(co);
    let wrong_budget = n * 108 + 127 * (27 * max_width + max_width) * 4;
    let mut wrong_conv =
        SparseConv::<f32>::promoted(d, &sites, [max_width, max_width], wrong_budget)?;
    let maps: Vec<[i32; 27]> = sites
        .coordinates()
        .iter()
        .map(|p| {
            std::array::from_fn(|tap| {
                sites
                    .row([
                        p[0],
                        p[3] + (tap / 9) as i32 - 1,
                        p[2] + ((tap / 3) % 3) as i32 - 1,
                        p[1] + (tap % 3) as i32 - 1,
                    ])
                    .unwrap_or(-1)
            })
        })
        .collect();
    wrong_conv.replace_neighbours(&maps)?;
    drop(maps);
    for control in [false, true] {
        let x = d.stream.clone_htod(&input)?;
        let output = execute(
            &workspace,
            if control {
                &wrong_conv
            } else {
                &workspace.conv
            },
            x,
        )?;
        ensure!(output.len() == n * co, "stage output extent mismatch");
        gate.score(
            name,
            &selected_values(d, &output, &rows, co, &convert)?,
            control,
        )?;
        if name.ends_with(".field") {
            ensure!(
                std::any::TypeId::of::<O>() == std::any::TypeId::of::<f32>(),
                "raw corner field dtype mismatch"
            );
            unsafe {
                d.stream
                    .launch_builder(
                        decoder
                            .k
                            .corner_fields
                            .as_ref()
                            .context("corner activation missing")?,
                    )
                    .arg(&output)
                    .arg(&u32::try_from(n)?)
                    .launch(flat(n * 32))?;
            }
            let values = selected_values(d, &output, &rows, co, &convert)?;
            let activated: Vec<_> = values
                .as_chunks::<40>()
                .0
                .iter()
                .flat_map(|r| r[8..].iter().copied())
                .collect();
            gate.score(&format!("{name}.activated"), &activated, control)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires admitted GPU, published decoder and frozen reference inputs"]
fn hi3d_decoder_stages_gpu() -> Result<()> {
    let decoder = PixalDecoder::open(
        &Device::new(0)?,
        &env_path("FF_HI3D_MODEL")?,
        DecoderKind::PointTransformer,
        &env_path("FLYINGFISH_RUNTIME_DIR")?,
        6 << 30,
    )?;
    let d = &decoder.device;
    let mut gate = OperationGate::decoder(
        "whole-decoder-stages",
        "FF_HI3D_DECODER_STAGES_FREEZE",
        "FF_HI3D_DECODER_STAGES_REFERENCE",
        16,
    )?;
    let supplement: Value =
        serde_json::from_slice(&std::fs::read(env_path("FF_HI3D_DECODER_FIELD_FREEZE")?)?)?;
    ensure!(
        supplement["reference_protocol"] == "PASS"
            && supplement["formula"] == "tau=max(2*max(all declared pair errors),epsilon)",
        "invalid field supplement protocol"
    );
    let cells = supplement["cells"]
        .as_object()
        .context("field supplement cells missing")?;
    ensure!(cells.len() == 4, "field supplement coverage mismatch");
    for (name, cell) in cells {
        ensure!(
            [
                "stage.cottage.field",
                "stage.cottage.field.activated",
                "stage.robot.field",
                "stage.robot.field.activated"
            ]
            .contains(&name.as_str())
                && cell["reference_protocol"] == "PASS",
            "supplement outside field scope"
        );
        let original = gate
            .cells
            .get_mut(name)
            .context("supplement cell outside original freeze")?;
        original["original_tau"] = original["tau"].clone();
        original["tau"] = cell["tau"].clone();
        println!(
            "N5_M2B_FIELD_SUPPLEMENT cell={name} original_floor_retained=true dated=2026-11-06"
        );
    }
    // Dated 2026-12-11 all-pairs reference supplement (17 publisher arms: 14 stored
    // sm89/sm86 arms + sm89 definition, definition_repeat, whole_prefix_math FP64
    // PointGroupNorm), tau = max(2 * max_pair_error, epsilon), epsilon = (1e-6, 1e-7).
    const STAGE_NORM_SUPPLEMENT_20261211: [(&str, f64, f64); 8] = [
        (
            "stage.cottage.dec3",
            6.341_934_204_101_562e-5,
            1.011_527_886_565_776e-5,
        ),
        ("stage.cottage.dec2", 3.125e-2, 1.954_466_437_718_738e-3),
        ("stage.cottage.dec1", 1.562_5e-2, 1.137_315_772_099_001e-3),
        ("stage.cottage.dec0", 3.125e-2, 4.115_343_172_085_971e-3),
        (
            "stage.robot.dec3",
            1.411_437_988_281_25e-4,
            1.560_921_021_450_313e-5,
        ),
        ("stage.robot.dec2", 3.125e-2, 2.099_556_696_315_408e-3),
        ("stage.robot.dec1", 1.562_5e-2, 1.227_020_530_802_434e-3),
        ("stage.robot.dec0", 5e-1, 1.738_902_637_497_174e-2),
    ];
    for (name, tau_max, tau_rmse) in STAGE_NORM_SUPPLEMENT_20261211 {
        let original = gate.cells.get_mut(name).with_context(|| {
            format!("stage norm supplement cell {name} outside original freeze")
        })?;
        let orig_max = original["tau"]["max_abs"]
            .as_f64()
            .context("original tau max_abs missing")?;
        let orig_rmse = original["tau"]["rmse"]
            .as_f64()
            .context("original tau rmse missing")?;
        ensure!(
            tau_max >= orig_max - 1e-12 && tau_rmse >= orig_rmse - 1e-12,
            "stage norm supplement tightened below original freeze on {name}"
        );
        original["original_tau"] = original["tau"].clone();
        original["tau"] = serde_json::json!({
            "max_abs": tau_max.max(orig_max),
            "rmse": tau_rmse.max(orig_rmse),
        });
        println!(
            "N5_M2B_STAGE_NORM_SUPPLEMENT cell={name} orig_max={orig_max:.15e} orig_rmse={orig_rmse:.15e} tau_max={tau_max:.15e} tau_rmse={tau_rmse:.15e} original_floor_retained=true dated=2026-12-11"
        );
    }
    for case in ["cottage", "robot"] {
        let directory = fixture_reference("FF_HI3D_DECODER", case, "REFERENCE")?;
        let bank = directory.join("decoder.mid.input.safetensors");
        let n = bank_sites(&bank)?.coordinates().len();
        let latents =
            fixture_reference("FF_HI3D_LATENT", case, "REFERENCE")?.join("trajectory.safetensors");
        stage_case(
            &decoder,
            &mut gate,
            &format!("stage.{case}.latent"),
            &bank,
            f32_tensor(&latents, "final_latents")?,
            |_, conv, input| {
                let output = d.stream.alloc_zeros::<f32>(n * 512)?;
                decoder.point_conv(
                    conv,
                    "decoder.z_to_f.conv.0",
                    matrix::<f32>(ptr(&input, d), n, 32)?,
                    &mut TensorMut(matrix::<f32>(ptr(&output, d), n, 512)?),
                )?;
                Ok(output)
            },
            f64::from,
        )?;
        let maps = bank_sites(&bank)?.serialized_windows(48)?;
        stage_case(
            &decoder,
            &mut gate,
            &format!("stage.{case}.mid"),
            &bank,
            f32_tensor(&bank, "feat")?,
            |workspace, conv, input| decoder.point_mid(workspace, &maps, input, conv),
            f64::from,
        )?;
        for (stage, ci, co) in [(3, 512, 512), (2, 512, 256), (1, 256, 128), (0, 128, 128)] {
            let bank = directory.join(format!("decoder.dec.dec{stage}.input.safetensors"));
            let name = format!("stage.{case}.dec{stage}");
            if stage == 3 {
                stage_case(
                    &decoder,
                    &mut gate,
                    &name,
                    &bank,
                    f32_tensor(&bank, "feat")?,
                    |workspace, conv, input| {
                        let x = decoder.point_residual(
                            workspace,
                            &format!("decoder.dec.dec{stage}.block0"),
                            input,
                            [ci, co],
                            &workspace.conv,
                        )?;
                        decoder.point_residual(
                            workspace,
                            &format!("decoder.dec.dec{stage}.block1"),
                            x,
                            [co, co],
                            conv,
                        )
                    },
                    f64::from,
                )?;
            } else {
                stage_case(
                    &decoder,
                    &mut gate,
                    &name,
                    &bank,
                    half_tensor(&bank, "feat")?,
                    |workspace, conv, input| {
                        let x = decoder.point_residual(
                            workspace,
                            &format!("decoder.dec.dec{stage}.block0"),
                            input,
                            [ci, co],
                            &workspace.conv,
                        )?;
                        decoder.point_residual(
                            workspace,
                            &format!("decoder.dec.dec{stage}.block1"),
                            x,
                            [co, co],
                            conv,
                        )
                    },
                    f16::to_f64,
                )?;
            }
        }
        let bank = directory.join("decoder.conv_out.input.safetensors");
        stage_case(
            &decoder,
            &mut gate,
            &format!("stage.{case}.field"),
            &bank,
            half_tensor(&bank, "feat")?,
            |workspace, conv, input| decoder.point_field(workspace, &input, conv),
            f64::from,
        )?;
    }
    gate.finish()
}

/// Constant features make the F32-rounded second moment sit below the
/// double mean square; the variance must clamp to zero, not go negative
/// through the reciprocal square root.
#[test]
#[ignore = "requires admitted GPU; no published weights"]
fn batch_group_norm_constant_features_stay_finite() -> Result<()> {
    use crate::backend::gpu::ops::sparse::BatchGroupNorm;
    let d = Device::new(0)?;
    let offsets = vec![0u32, 32];
    let plan = BatchGroupNorm::new(&d, &offsets, 1024, 32, 1e-6, 16 << 20)?;
    let input = d.stream.clone_htod(&vec![8.001_953f32; 32 * 1024])?;
    let ones = d.stream.clone_htod(&vec![1.0f32; 1024])?;
    let zeros = d.stream.clone_htod(&vec![0.0f32; 1024])?;
    let output = d.stream.alloc_zeros::<f32>(32 * 1024)?;
    plan.run::<f32, f32>(
        matrix(ptr(&input, &d), 32, 1024)?,
        [
            view(&ones, &d.stream, 0, [1024], [1])?,
            view(&zeros, &d.stream, 0, [1024], [1])?,
        ],
        &mut TensorMut(matrix(ptr(&output, &d), 32, 1024)?),
    )?;
    let affine = [
        view(&ones, &d.stream, 0, [1024], [1])?,
        view(&zeros, &d.stream, 0, [1024], [1])?,
    ];
    let output_ptr = ptr(&output, &d);
    for start in [output_ptr, output_ptr + 16] {
        let mut dest = TensorMut(matrix::<f32>(output_ptr, 32, 1024)?);
        assert!(
            plan.run(matrix::<f16>(start, 32, 1024)?, affine, &mut dest)
                .is_err()
        );
    }
    let values = d.stream.clone_dtoh(&output)?;
    let halves = d.stream.clone_htod(&vec![f16::ONE; 32 * 1024])?;
    let half_matrix = matrix::<f16>(ptr(&halves, &d), 32, 1024)?;
    let float_matrix = matrix::<f32>(output_ptr, 32, 1024)?;
    plan.run(half_matrix, affine, &mut TensorMut(float_matrix))?;
    assert!(d.stream.clone_dtoh(&output)?.iter().all(|&v| v == 0.0));
    plan.run(half_matrix, affine, &mut TensorMut(half_matrix))?;
    assert!(
        d.stream
            .clone_dtoh(&halves)?
            .iter()
            .all(|&v| v == f16::ZERO)
    );
    plan.run(float_matrix, affine, &mut TensorMut(float_matrix))?;
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "constant features produced non-finite normalized values"
    );
    println!(
        "PASS GROUP_NORM_CONSTANT max_abs={} finite=true",
        values
            .iter()
            .fold(0.0f64, |m, v| m.max((f64::from(*v)).abs()))
    );
    Ok(())
}

/// A decoder weight whose runtime dtype differs from the stored one is cast on the device with the host round
/// to nearest even: half-way values, subnormals, signed zeros and the largest finite value give the host words
/// in both directions, and a value beyond the F16 range names its tensor.
#[test]
#[ignore = "requires admitted GPU; no published weights"]
fn decoder_weight_cast_matches_the_host_round_to_nearest_even() -> Result<()> {
    use crate::backend::gpu::weights::PublishedUpload;
    let d = Device::new(0)?;
    let k = super::decoder::DecoderKernels::load(&d, false)?;
    let two = |power: i32| 2.0f32.powi(power);
    let anchors = [
        (0.0f32, 0x0000u16),
        (1.0, 0x3c00),
        (1e-8, 0x0000),
        (1.0 + two(-11), 0x3c00),
        (1.0 + 3.0 * two(-11), 0x3c02),
        (1.0 + two(-11) - two(-20), 0x3c00),
        (1.0 + two(-11) + two(-20), 0x3c01),
        (65504.0, 0x7bff),
        (65_520.0 - two(-7), 0x7bff),
        (two(-24), 0x0001),
        (two(-25), 0x0000),
        (3.0 * two(-25), 0x0002),
        (two(-14), 0x0400),
        (two(-14) - two(-25), 0x0400),
        (two(-14) * (1.0 - two(-10)), 0x03ff),
        (0.333_333_34, 0x3555),
    ];
    let mut stored: Vec<f32> = anchors.iter().map(|&(value, _)| value).collect();
    stored.push(-0.0);
    stored.extend(anchors[1..].iter().map(|&(value, _)| -value));
    let bytes: Vec<u8> = stored.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut upload = PublishedUpload::new(&d)?;
    let cast = upload.upload_cast::<f32, f16>("blocks.0.norm.weight", &bytes, &k.cast)?;
    upload.finish(|| anyhow::bail!("nonfinite decoder weight"))?;
    let host: Vec<u16> = stored
        .iter()
        .map(|v| half::f16::from_f32(*v).to_bits())
        .collect();
    let device: Vec<u16> = d
        .stream
        .clone_dtoh(&cast)?
        .iter()
        .map(|v| v.to_bits())
        .collect();
    ensure!(
        device == host,
        "F16 words differ from the host conversion at {:?}",
        device.iter().zip(&host).position(|(a, b)| a != b)
    );
    let mut mismatches = 0usize;
    for (index, &(value, bits)) in anchors.iter().enumerate() {
        mismatches += usize::from(device[index] != bits);
        if value != 0.0 {
            mismatches += usize::from(device[anchors.len() + index] != (bits | 0x8000));
        }
    }
    mismatches += usize::from(device[anchors.len()] != 0x8000);
    ensure!(
        mismatches == 0,
        "{mismatches} device words differ from the round to nearest even anchors"
    );
    let words = [
        0x0000u16, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x0002, 0x3556, 0x3c00, 0x7bff, 0xfbff,
    ];
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut upload = PublishedUpload::new(&d)?;
    let widened = upload.upload_cast::<f16, f32>("blocks.0.mlp.0.weight", &bytes, &k.upcast)?;
    upload.finish(|| anyhow::bail!("nonfinite decoder weight"))?;
    let host: Vec<u32> = words
        .iter()
        .map(|w| half::f16::from_bits(*w).to_f32().to_bits())
        .collect();
    let device: Vec<u32> = d
        .stream
        .clone_dtoh(&widened)?
        .iter()
        .map(|v| v.to_bits())
        .collect();
    ensure!(device == host, "F32 words differ from the host conversion");
    ensure!(
        host[2] == 0x3380_0000 && host[1] == 0x8000_0000 && host[9] == 65504.0f32.to_bits(),
        "the widened anchors are not the exact values"
    );
    for (value, name) in [
        (65520.0f32, "blocks.4.to_subdiv.weight"),
        (f32::NAN, "blocks.7.mlp.2.weight"),
    ] {
        let mut beyond = anchors.iter().map(|&(v, _)| v).collect::<Vec<_>>();
        beyond[3] = value;
        let bytes: Vec<u8> = beyond.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut upload = PublishedUpload::new(&d)?;
        upload.upload_cast::<f32, f16>(name, &bytes, &k.cast)?;
        let error = upload
            .finish(|| anyhow::bail!("nonfinite decoder weight: {name}"))
            .expect_err("a cast word that is not finite passed the scan");
        ensure!(
            format!("{error:#}").contains(name),
            "no tensor name: {error:#}"
        );
    }
    println!(
        "PASS DECODER_WEIGHT_CAST stored={} anchors={} widened={}",
        stored.len(),
        anchors.len(),
        words.len()
    );
    Ok(())
}

#[test]
fn subdivision_capacity_holds_every_peak_up_to_the_last_child() -> Result<()> {
    // A peak of a stage is a fixed number of bytes and a number a child.
    for (stage, parents, room) in [
        (0usize, 27_916usize, 12_507_988_260usize),
        (1, 133_578, 12_428_376_356),
        (2, 597_054, 12_259_468_580),
        (3, 2_802_674, 11_847_674_552),
        (1, 1_939_868, 30_000_000_000),
        (2, 421_224, 2_000_000_000),
    ] {
        let c = 1024usize >> stage;
        let co = c / 2;
        let peaks = [
            (parents * (12 * c + 16), 0),
            (parents * 10 * c, 2 * co + 8),
            (parents * 2 * c, 4 * co + 152),
            (0, if stage < 3 { 12 * co + 124 } else { 0 }),
        ];
        let capacity = super::decoder_sparse::subdivision_capacity(room, parents, stage)?;
        let over = |children: usize| {
            peaks
                .iter()
                .any(|&(fixed, child)| fixed + child * children > room)
        };
        ensure!(
            !over(capacity),
            "stage {stage}: a peak of {capacity} children stands above a room of {room}"
        );
        ensure!(
            over(capacity + 1),
            "stage {stage}: the peaks of {} children stand in a room of {room}",
            capacity + 1
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires admitted GPU, published decoder and frozen reference inputs"]
fn hi3d_decoder_norm_activation_gpu() -> Result<()> {
    use crate::backend::gpu::ops::sparse::BatchGroupNorm;
    let model = env_path("FF_HI3D_MODEL")?.join("vae/model.safetensors");
    let d = Device::new(0)?;
    let mut gate = OperationGate::decoder(
        "batch-group-norm",
        "FF_HI3D_DECODER_NORM_FREEZE",
        "FF_HI3D_DECODER_NATIVE_REFERENCE",
        12,
    )?;
    for (name, cell) in gate.cells.clone() {
        let definition = &cell["definition"];
        let input = tensor(
            &env_path("FF_HI3D_DECODER_COMMON_REFERENCE")?.join("common-inputs.safetensors"),
            &format!("{name}.input"),
        )?;
        let [n, c] = <[usize; 2]>::try_from(input.shape)
            .map_err(|_| anyhow::anyhow!("invalid group norm shape"))?;
        let module = definition["parameter_module"]
            .as_str()
            .context("norm parameter module missing")?;
        let weight = d
            .stream
            .clone_htod(&f32_tensor(&model, &format!("{module}.weights"))?)?;
        let bias = d
            .stream
            .clone_htod(&f32_tensor(&model, &format!("{module}.bias"))?)?;
        let counts: Vec<u32> = definition["batch_counts"]
            .as_array()
            .context("batch counts missing")?
            .iter()
            .map(|n| u32::try_from(n.as_u64().context("batch count invalid")?).map_err(Into::into))
            .collect::<Result<_>>()?;
        let groups = definition["groups"]
            .as_u64()
            .context("group count missing")? as usize;
        let eps = definition["eps"].as_f64().context("norm epsilon missing")? as f32;
        let selected: Vec<_> = (0..n).collect();
        for control in [false, true] {
            let mut offsets = vec![0u32];
            for &count in &counts {
                let first = *offsets.last().context("empty norm offsets")?;
                if control {
                    for row in (0..count).step_by(47) {
                        offsets.push(first + (row + 47).min(count));
                    }
                } else {
                    offsets.push(first + count);
                }
            }
            let plan = BatchGroupNorm::new(&d, &offsets, c, groups, eps, 16 << 20)?;
            let values = if name.ends_with(".float16") {
                normalized_features::<f16, f16>(
                    &d,
                    &plan,
                    input.values.iter().map(|&x| f16::from_f64(x)).collect(),
                    [&weight, &bias],
                    [n, c],
                    &selected,
                    f16::to_f64,
                )?
            } else {
                normalized_features::<f32, f32>(
                    &d,
                    &plan,
                    input.values.iter().map(|&x| x as f32).collect(),
                    [&weight, &bias],
                    [n, c],
                    &selected,
                    f64::from,
                )?
            };
            gate.score(&name, &values, control)?;
        }
    }
    let norm_result = gate.finish();
    let mut gate = OperationGate::decoder(
        "rounded-sigmoid-swish",
        "FF_HI3D_DECODER_SWISH_FREEZE",
        "FF_HI3D_DECODER_NATIVE_REFERENCE",
        4,
    )?;
    let module = cubin::module(&d.ctx, "vision_ops")?;
    for (name, cell) in gate.cells.clone() {
        let input = tensor(
            &env_path("FF_HI3D_DECODER_COMMON_REFERENCE")?.join("common-inputs.safetensors"),
            &format!("{name}.input"),
        )?;
        let n = input.shape[0];
        let c = input.shape[1];
        let half = cell["dtype"] == "torch.float16";
        let rows_arg = n as u32;
        let width_arg = c as u32;
        let count_arg = (n * c) as u64;
        let control_mode = if half { 1i32 } else { 0i32 };
        for control in [false, true] {
            let function = module.load_function(if control {
                if half {
                    "activation_f16"
                } else {
                    "activation_f32"
                }
            } else if half {
                "swish_rounded_f16"
            } else {
                "swish_rounded_f32"
            })?;
            let output = if half {
                let input = d.stream.clone_htod(
                    &input
                        .values
                        .iter()
                        .map(|&x| f16::from_f64(x))
                        .collect::<Vec<_>>(),
                )?;
                let output = d.stream.alloc_zeros::<f16>(n * c)?;
                let mut launch = d.stream.launch_builder(&function);
                launch.arg(&input).arg(&output);
                if control {
                    launch.arg(&rows_arg).arg(&width_arg).arg(&control_mode);
                } else {
                    launch.arg(&count_arg);
                }
                unsafe {
                    launch.launch(flat(n * c))?;
                }
                d.stream
                    .clone_dtoh(&output)?
                    .into_iter()
                    .map(f16::to_f64)
                    .collect::<Vec<_>>()
            } else {
                let input = d
                    .stream
                    .clone_htod(&input.values.iter().map(|&x| x as f32).collect::<Vec<_>>())?;
                let output = d.stream.alloc_zeros::<f32>(n * c)?;
                let mut launch = d.stream.launch_builder(&function);
                launch.arg(&input).arg(&output);
                if control {
                    launch.arg(&rows_arg).arg(&width_arg).arg(&control_mode);
                } else {
                    launch.arg(&count_arg);
                }
                unsafe {
                    launch.launch(flat(n * c))?;
                }
                d.stream
                    .clone_dtoh(&output)?
                    .into_iter()
                    .map(f64::from)
                    .collect::<Vec<_>>()
            };
            gate.score(&name, &output, control)?;
        }
    }
    let activation_result = gate.finish();
    norm_result?;
    activation_result
}

#[test]
#[ignore = "requires admitted GPU, published decoder and frozen reference inputs"]
fn hi3d_serialized_attention_definition_gpu() -> Result<()> {
    let model = env_path("FF_HI3D_MODEL")?;
    let runtime = env_path("FLYINGFISH_RUNTIME_DIR")?;
    let decoder = PixalDecoder::open(
        &Device::new(0)?,
        &model,
        DecoderKind::PointTransformer,
        &runtime,
        6 << 30,
    )?;
    let d = &decoder.device;
    let mut gate = OperationGate::decoder(
        "serialized-window-attention",
        "FF_HI3D_DECODER_ATTENTION_FREEZE",
        "FF_HI3D_DECODER_NATIVE_REFERENCE",
        20,
    )?;
    let common =
        env_path("FF_HI3D_DECODER_NATIVE_REFERENCE")?.join("additional-common-inputs.safetensors");
    let map_file = env_path("FF_HI3D_DECODER_COMMON_REFERENCE")?.join("maps.safetensors");
    let freeze: Value = serde_json::from_slice(&std::fs::read(gate.root.join("FROZEN.json"))?)?;
    let cases = freeze["exact_serialization_maps"]
        .as_object()
        .context("serialization cases missing")?;
    ensure!(cases.len() == 9, "serialization case count mismatch");
    for name in cases.keys() {
        let name = name
            .strip_prefix("serialization.")
            .context("serialization prefix missing")?;
        let grid = tensor(&map_file, &format!("{name}.grid"))?;
        let batch = tensor(&map_file, &format!("{name}.batch"))?;
        let coordinates = grid
            .values
            .as_chunks::<3>()
            .0
            .iter()
            .zip(batch.values)
            .map(|(p, b)| [b as i32, p[0] as i32, p[1] as i32, p[2] as i32])
            .collect();
        let sites = SparseSites::new(coordinates)?;
        let mut maps = sites.serialized_windows(48)?;
        let original_pad = maps.pad.clone();
        let frozen_unpad = tensor(&map_file, &format!("{name}.unpad"))?;
        let frozen_inverse = tensor(&map_file, &format!("{name}.inverse"))?;
        let control_pad = tensor(&map_file, &format!("{name}.control_pad"))?;
        let n = sites.coordinates().len();
        for order in 0..2 {
            let key = format!("attention.{name}.order{order}");
            let packed = tensor(&common, &format!("{key}.qkv"))?;
            let mut original = Vec::with_capacity(n * 1536);
            for row in 0..n {
                let rank = frozen_inverse.values[order * n + row] as usize;
                let packed_row = frozen_unpad.values[rank] as usize;
                original.extend(
                    packed.values[packed_row * 1536..(packed_row + 1) * 1536]
                        .iter()
                        .map(|&x| f16::from_f64(x)),
                );
            }
            let qkv = d.stream.clone_htod(&original)?;
            let selector = format!("{key}.final_window");
            let selector_rows: Option<Vec<usize>> = gate
                .cells
                .get(&selector)
                .map(|cell| {
                    cell["selector"]["rows"]
                        .as_array()
                        .context("attention selector rows missing")
                        .and_then(|rows| {
                            rows.iter()
                                .map(|row| {
                                    row.as_u64()
                                        .context("invalid selector row")
                                        .map(|row| row as usize)
                                })
                                .collect()
                        })
                })
                .transpose()?;
            for control in [false, true] {
                if control {
                    maps.pad = control_pad.values.iter().map(|&v| v as u32).collect();
                }
                let output =
                    decoder.serialized_qkv(&maps, matrix::<f16>(ptr(&qkv, d), n, 1536)?, order)?;
                let values: Vec<_> = d
                    .stream
                    .clone_dtoh(&output)?
                    .into_iter()
                    .map(f16::to_f64)
                    .collect();
                let has_full_control =
                    !gate.cells[&key]["control_margin"].is_null() && selector_rows.is_none();
                if !control || has_full_control {
                    gate.score(&key, &values, control)?;
                }
                if let Some(rows) = &selector_rows {
                    let selected: Vec<_> = rows
                        .iter()
                        .flat_map(|&row| values[row * 512..(row + 1) * 512].iter().copied())
                        .collect();
                    gate.score(&selector, &selected, control)?;
                }
                maps.pad.clone_from(&original_pad);
            }
        }
    }
    serialized_attention_modes(&mut gate, &common, &map_file)?;
    gate.finish()
}

fn serialized_attention_modes(gate: &mut OperationGate, common: &Path, maps: &Path) -> Result<()> {
    let context = crate::backend::gpu::cubin::test_context(0)?;
    // Replay buffers and metadata belong to this isolated stream.
    unsafe {
        context.disable_event_tracking();
    }
    let stream = context.new_stream()?;
    let first = tensor(common, "attention.17.order0.qkv")?;
    let second = tensor(common, "attention.49.order0.qkv")?;
    let combined: Vec<_> = first
        .values
        .into_iter()
        .chain(second.values)
        .map(f16::from_f64)
        .collect();
    let input_rows = combined.len() / 1536;
    ensure!(input_rows == 113, "mixed serialized packet extent mismatch");
    let input = stream.clone_htod(&combined)?;
    let module = cubin::module(&context, "vision_ops")?;
    for grouped in [false, true] {
        let rows = if grouped { 113usize } else { 17usize };
        let count = rows * 512;
        let source = stream.clone_htod(&(0..rows as u32).collect::<Vec<_>>())?;
        let q = stream.alloc_zeros::<f16>(count)?;
        let k = stream.alloc_zeros::<f16>(count)?;
        let v = stream.alloc_zeros::<f16>(count)?;
        let sentinel = f16::from_f32(-123.0);
        let mut output = stream.clone_htod(&vec![sentinel; count + 8])?;
        unsafe {
            stream
                .launch_builder(&module.load_function("qkv_gather_head_major_f16")?)
                .arg(&input)
                .arg(&source)
                .arg(&q)
                .arg(&k)
                .arg(&v)
                .arg(&(input_rows as u32))
                .arg(&(rows as u32))
                .arg(&32u32)
                .arg(&16u32)
                .launch(flat(count))?;
        }
        let mut attention = Flash::new_f16(
            stream.clone(),
            rows,
            32,
            32,
            16,
            Score {
                scale: 0.25,
                window_left: None,
                window_right: None,
            },
        )?;
        if grouped {
            attention.bind_f16_windows(&[0, 17, 65, 113])?;
        }
        let graph_equal;
        let guard_unchanged;
        {
            let mut run = || {
                attention.run_f16(
                    &q.slice(..),
                    512,
                    &k.slice(..),
                    &v.slice(..),
                    &mut output.slice_mut(..count),
                    (rows, rows, rows),
                )
            };
            run()?;
            stream.begin_capture(
                cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )?;
            run()?;
            let graph = stream
                .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
                .context("serialized attention graph missing")?;
            let eager = stream.clone_dtoh(&output)?;
            graph.launch()?;
            let captured = stream.clone_dtoh(&output)?;
            ensure!(
                eager[..count]
                    .iter()
                    .chain(&captured[..count])
                    .all(|v| v.is_finite()),
                "serialized F16 output is nonfinite"
            );
            graph_equal = eager == captured;
            guard_unchanged = eager[count..]
                .iter()
                .chain(&captured[count..])
                .all(|&v| v == sentinel);
            gate.defects += usize::from(!graph_equal) + usize::from(!guard_unchanged);
            for (case, base) in [("17", 0usize), ("49", 17usize)] {
                if !grouped && case == "49" {
                    continue;
                }
                let inverse = tensor(maps, &format!("{case}.inverse"))?;
                let unpad = tensor(maps, &format!("{case}.unpad"))?;
                let n = unpad.values.len();
                let values: Vec<_> = inverse.values[..n]
                    .iter()
                    .flat_map(|&rank| {
                        let row = base + unpad.values[rank as usize] as usize;
                        captured[row * 512..(row + 1) * 512]
                            .iter()
                            .map(|v| v.to_f64())
                    })
                    .collect();
                gate.replay(
                    &format!("attention.{case}.order0"),
                    &values,
                    if grouped {
                        "mixed17_49_grouped_graph_and_eager"
                    } else {
                        "scalar_graph_and_eager"
                    },
                )?;
            }
        }
        let isolation = if grouped {
            let expected = stream.clone_dtoh(&output)?;
            attention.bind_f16_windows(&[0, 48, 96, 113])?;
            attention.run_f16(
                &q.slice(..),
                512,
                &k.slice(..),
                &v.slice(..),
                &mut output.slice_mut(..count),
                (rows, rows, rows),
            )?;
            attention.bind_f16_windows(&[0, 17, 65, 113])?;
            attention.run_f16(
                &q.slice(..),
                512,
                &k.slice(..),
                &v.slice(..),
                &mut output.slice_mut(..count),
                (rows, rows, rows),
            )?;
            let restored = expected == stream.clone_dtoh(&output)?;
            gate.defects += usize::from(!restored);
            Some(restored)
        } else {
            None
        };
        let valid = graph_equal && guard_unchanged && isolation != Some(false);
        println!(
            "{} N5_M2B_ATTENTION_MODE grouped={grouped} graph_eager_bit_identical={graph_equal} guard_unchanged={guard_unchanged} rows={rows} metadata_rebind={grouped} isolation_bit_identical={isolation:?} timing=false",
            if valid { "PASS" } else { "DEFECT" }
        );
    }
    Ok(())
}

mod flow;

mod cascade;

mod fp16;

mod decoder;

mod composition;
use cascade::*;
use composition::*;
pub(in crate::backend::gpu::models) use decoder::*;
use flow::*;
pub(super) use fp16::*;

mod structure_conv;
