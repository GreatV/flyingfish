use super::*;

#[cfg(feature = "cuda")]
pub(super) fn hi3d_flow_spec(resolution: usize) -> FlowSpec {
    FlowSpec {
        resolution,
        in_channels: 32,
        out_channels: 32,
        model_channels: 2112,
        cond_channels: 2048,
        num_blocks: 24,
        num_heads: 22,
        mlp_ratio: 4.0,
        pe_mode: "rope".into(),
        share_mod: true,
        qk_rms_norm: true,
        qk_rms_norm_cross: false,
        image_attn_mode: "full".into(),
        dtype: "float16".into(),
        proj_in_channels: None,
    }
}

#[cfg(feature = "cuda")]
fn sparse_gather_pattern(i: usize, raw: bool) -> f16 {
    if raw && i.is_multiple_of(19) {
        f16::from_bits([0, 0x8000, 1, 0x8001, 0x7bff, 0xfbff][i / 19 % 6])
    } else {
        f16::from_f32(((i * 37 % 101) as f32 - 50.0) / 512.0)
    }
}

#[cfg(feature = "cuda")]
fn sparse_gather_case(
    d: &Device,
    blas: &Blas,
    shape: [usize; 4],
    range: [usize; 2],
    raw: bool,
    control: bool,
) -> Result<usize> {
    use cudarc::driver::sys;
    let [sites, ci, co, tile] = shape;
    let [first, rows] = range;
    ensure!(first + rows <= sites && rows <= tile, "sparse gate range");
    let width = 27 * ci;
    let guard = f16::from_f32(-123.0);
    let bank = Rc::new(d.stream.alloc_zeros::<f16>(tile * width + 8)?);
    let lattice = SparseSites::new(
        (0..sites)
            .map(|i| {
                [
                    0,
                    (i / 4096) as i32,
                    ((i / 64) % 64) as i32,
                    (i % 64) as i32,
                ]
            })
            .collect(),
    )?;
    let mut conv = SparseConv::shared(d, &lattice, ci, bank.clone())?;
    let mut maps = (0..sites)
        .map(|row| {
            std::array::from_fn(|tap| {
                if (row + tap) % 11 == 0 {
                    -1
                } else {
                    ((row * 131 + tap * 17 + 3) % sites) as i32
                }
            })
        })
        .collect::<Vec<[i32; 27]>>();
    maps[first][0] = -1;
    maps[first][1] = 0;
    maps[first][2] = (sites - 1) as i32;
    maps[first][3] = (sites - 1) as i32;
    conv.replace_neighbours(&maps)?;
    let mut scalar = SparseConv::shared(d, &lattice, ci, bank.clone())?;
    scalar.replace_neighbours(&maps)?;
    scalar.set_gather_reference(true)?;
    let input = d.stream.clone_htod(
        &(0..sites * ci)
            .map(|i| sparse_gather_pattern(i, raw))
            .collect::<Vec<_>>(),
    )?;
    let output = d.stream.alloc_zeros::<f16>(sites * co + 16)?;
    let bias = d.stream.clone_htod(
        &(0..co)
            .map(|i| sparse_gather_pattern(i + 313, false))
            .collect::<Vec<_>>(),
    )?;
    let weight = d.stream.clone_htod(
        &(0..co * width)
            .map(|i| sparse_gather_pattern(i + 977, false))
            .collect::<Vec<_>>(),
    )?;
    let guard_device = d.stream.clone_htod(&[guard])?;
    let fill = cubin::module(&d.ctx, "q38_common")?.load_function("q38_bias_fill_f16")?;
    let reset = || -> Result<()> {
        for (address, count) in [(ptr(&bank, d), bank.len()), (ptr(&output, d), output.len())] {
            unsafe {
                d.stream
                    .launch_builder(&fill)
                    .arg(&address)
                    .arg(&guard_device)
                    .arg(&(count as u64))
                    .arg(&1u32)
                    .launch(flat(count))?;
            }
        }
        Ok(())
    };
    let y = view(
        &output,
        &d.stream,
        8 + first * co,
        [rows as u32, co as u32],
        [co as u64, 1],
    )?;
    let b = dense(&bias, d, [co as u32])?;
    let w = matrix(ptr(&weight, d), co, width)?;
    let x = matrix(ptr(&bank, d), rows, width)?;
    let gemm = || -> Result<()> {
        if !raw {
            blas.linear_f16(w, x, &mut TensorMut(y), true)?;
        }
        Ok(())
    };
    let snapshot = || -> Result<Vec<Vec<f16>>> {
        let columns = d.stream.clone_dtoh(bank.as_ref())?;
        let values = d.stream.clone_dtoh(&output)?;
        ensure!(
            columns[rows * width..].iter().all(|v| *v == guard)
                && values[..8 + first * co]
                    .iter()
                    .chain(&values[8 + (first + rows) * co..])
                    .all(|v| *v == guard),
            "sparse gather canary overwritten"
        );
        ensure!(
            columns.iter().chain(&values).all(|v| v.is_finite()),
            "nonfinite sparse gather"
        );
        Ok(vec![columns, values])
    };
    reset()?;
    scalar.prepare(&input, b, y, range)?;
    let expected = snapshot()?;
    for (i, value) in expected[0][..rows * width].iter().enumerate() {
        let source = maps[first + i / width][i % width / ci];
        let reference = if source < 0 {
            f16::ZERO
        } else {
            sparse_gather_pattern(source as usize * ci + i % ci, raw)
        };
        ensure!(
            value.to_bits() == reference.to_bits(),
            "invalid scalar gather reference"
        );
    }
    for (i, value) in expected[1][8 + first * co..8 + (first + rows) * co]
        .iter()
        .enumerate()
    {
        ensure!(
            value.to_bits() == sparse_gather_pattern(i % co + 313, false).to_bits(),
            "invalid bias reference"
        );
    }
    gemm()?;
    let expected_output = d.stream.clone_dtoh(&output)?;
    let mut defects = 0;
    reset()?;
    conv.prepare(&input, b, y, range)?;
    let column_bias_bits = producer_snapshot_bits(&expected, &snapshot()?)?;
    gemm()?;
    let bits = |a: &[f16], b: &[f16]| -> u64 {
        a.iter()
            .zip(b)
            .map(|(a, b)| u64::from((a.to_bits() ^ b.to_bits()).count_ones()))
            .sum()
    };
    let output_bits = bits(&expected_output, &d.stream.clone_dtoh(&output)?);
    defects += usize::from(column_bias_bits != 0 || output_bits != 0);
    let mut signatures = Vec::new();
    for reference in [true, false] {
        let selected = if reference { &scalar } else { &conv };
        for full in [false, true] {
            reset()?;
            d.finish_upload()?;
            d.stream
                .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            selected.prepare(&input, b, y, range)?;
            if full {
                gemm()?;
            }
            let graph = d
                .stream
                .end_capture(sys::CUgraphInstantiate_flags(0))?
                .context("sparse graph missing")?;
            let resources = producer_graph_resources(&graph)?;
            let prep = resources
                .iter()
                .filter(|r| r["phase"] == "sparse_gather" || r["phase"] == "bias_fill")
                .collect::<Vec<_>>();
            let vector = ci.is_multiple_of(8) && !reference;
            ensure!(
                prep.len() == if vector { 1 } else { 2 },
                "sparse prep launch count differs"
            );
            let gather = prep
                .iter()
                .find(|r| r["phase"] == "sparse_gather")
                .context("sparse graph gather missing")?;
            ensure!(
                gather["function"]
                    == if vector {
                        "sparse_gather_bias_f16x8"
                    } else {
                        "sparse_gather_f16"
                    }
                    && gather["block"] == serde_json::json!([256, 1, 1])
                    && gather["dynamic_shared_bytes"] == 0
                    && gather["local_bytes"] == 0,
                "sparse graph binding/resources differ"
            );
            let groups = if vector {
                (rows * width / 8).max(rows * co)
            } else {
                rows * width
            };
            ensure!(
                gather["grid"] == serde_json::json!([groups.div_ceil(256), 1, 1]),
                "sparse graph grid differs"
            );
            graph.launch()?;
            let graph_bits = if full {
                let values = snapshot()?;
                bits(&expected[0], &values[0]) + bits(&expected_output, &values[1])
            } else {
                producer_snapshot_bits(&expected, &snapshot()?)?
            };
            ensure!(
                !reference || graph_bits == 0,
                "scalar sparse graph reference differs"
            );
            defects += usize::from(graph_bits != 0);
            println!(
                "{} F16_VECTOR_GATHER_GRAPH shape={shape:?} range={range:?} reference={reference} full={full} raw={raw} bits={graph_bits} threshold_bits=0 resources={}",
                if graph_bits == 0 { "PASS" } else { "DEFECT" },
                serde_json::json!(resources)
            );
            if full {
                signatures.push(resources);
            }
        }
    }
    let select = |r: &[Value], phase: &str| {
        r.iter()
            .filter(|v| v["phase"] == phase)
            .cloned()
            .collect::<Vec<_>>()
    };
    ensure!(
        select(&signatures[0], "vendor") == select(&signatures[1], "vendor"),
        "sparse vendor GEMM changed"
    );
    let old = select(&signatures[0], "sparse_gather");
    let new = select(&signatures[1], "sparse_gather");
    ensure!(
        new[0]["active_warps"].as_u64() >= old[0]["active_warps"].as_u64(),
        "sparse gather loses resident warps"
    );
    if control {
        maps[first][13] = if maps[first][13] == 0 { 1 } else { 0 };
        conv.replace_neighbours(&maps)?;
        reset()?;
        conv.prepare(&input, b, y, range)?;
        let actual = snapshot()?;
        let start = 13 * ci;
        let margin = bits(
            &expected[0][start..start + ci],
            &actual[0][start..start + ci],
        );
        let unchanged = bits(&expected[0][..start], &actual[0][..start])
            + bits(&expected[0][start + ci..], &actual[0][start + ci..])
            + bits(&expected[1], &actual[1]);
        defects += usize::from(margin == 0 || unchanged != 0);
        println!(
            "{} F16_VECTOR_GATHER_CONTROL wrong_neighbour=true margin_bits={margin} unaffected_bits={unchanged}",
            if margin > 0 && unchanged == 0 {
                "PASS"
            } else {
                "DEFECT"
            }
        );
        maps[first][13] = -2;
        ensure!(
            conv.replace_neighbours(&maps).is_err(),
            "invalid sparse neighbour accepted"
        );
        maps[first][13] = sites as i32;
        ensure!(
            conv.replace_neighbours(&maps).is_err(),
            "out-of-bounds sparse neighbour accepted"
        );
        ensure!(
            matrix::<f16>(ptr(&input, d) + 2, 1, ci).is_err(),
            "unaligned sparse view accepted"
        );
    }
    println!(
        "{} F16_VECTOR_GATHER_IDENTITY shape={shape:?} range={range:?} raw={raw} column_bias_bits={column_bias_bits} output_bits={output_bits} defects={defects} threshold_bits=0 eager_graph=true",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    Ok(defects)
}

#[test]
#[ignore]
#[cfg(feature = "cuda")]
fn f16_sparse_gather_identity_gpu() -> Result<()> {
    let d = Device::new(0)?;
    let ops = Ops::new(&d.ctx)?;
    let runtime = env_path("FLYINGFISH_RUNTIME_DIR")?;
    let blas = Blas::new(
        &d,
        &ops,
        &runtime,
        Rc::new(Closure::new(false, "sparse gather identity".into())),
    )?;
    let mut defects = 0;
    defects += promoted_sparse_pair(&d, &blas, f16::from_f32, f16::to_f32)?;
    defects += promoted_sparse_pair(&d, &blas, f16::from_f32, |x: f32| x)?;
    defects += promoted_sparse_pair(&d, &blas, |x: f32| x, f16::to_f32)?;
    defects += promoted_sparse_pair(&d, &blas, |x: f32| x, |x: f32| x)?;
    let mut cells = 0;
    for (shape, range, raw, control) in [
        ([33, 7, 13, 8], [8, 7], false, false),
        ([33, 8, 128, 17], [0, 17], false, true),
        ([33, 128, 13, 8], [8, 7], true, false),
        ([258, 4224, 128, 257], [257, 1], false, false),
        ([99928, 4224, 128, 257], [99671, 257], false, false),
        ([99928, 128, 128, 127], [127, 127], false, false),
    ] {
        defects += sparse_gather_case(&d, &blas, shape, range, raw, control)?;
        cells += 1;
    }
    let sm = cubin::capability(&d.ctx)?;
    ensure!(
        matches!(sm, 86 | 89 | 121),
        "sparse gate architecture {sm} unqualified"
    );
    let max_tile = matches!(sm, 89 | 121);
    if max_tile {
        let (sites, ci, co) = (18_838usize, 4_224usize, 128usize);
        let width = 27 * ci;
        let fixed_bytes = (sites * ci + sites * co + 16 + co * width + co + 1 + 8)
            * size_of::<f16>()
            + 2 * sites * 27 * size_of::<i32>();
        let free = d.ctx.mem_get_info()?.0;
        let elements = free.saturating_sub(fixed_bytes) / size_of::<f16>();
        let tile = SparseConv::tile_rows(sites, ci, elements)?;
        ensure!(
            tile == 18_829,
            "sparse gather max tile needs 18829 rows, fits {tile} with {free} free bytes"
        );
        for range in [[0, tile], [tile, sites - tile]] {
            defects += sparse_gather_case(&d, &blas, [sites, ci, co, tile], range, false, false)?;
            cells += 1;
        }
    }
    println!(
        "F16_VECTOR_GATHER_RESULT sm={sm} cells={cells} controls=1 max_tile={max_tile} defects={defects} threshold_bits=0 timing=false"
    );
    ensure!(
        defects == 0 && cells == if max_tile { 8 } else { 6 },
        "sparse gather candidate defects"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn promoted_sparse_pair<I, O>(
    d: &Device,
    blas: &Blas,
    encode: fn(f32) -> I,
    decode: fn(O) -> f32,
) -> Result<usize>
where
    I: DeviceRepr + Copy + 'static,
    O: DeviceRepr + crate::backend::gpu::ValidAsZeroBits + Copy + 'static,
{
    use cudarc::driver::sys;
    let mut defects = 0;
    for ci in [9, 16] {
        let (co, sites, tile) = (13, 17, 8);
        let lattice = SparseSites::new((0..sites).map(|i| [0, i as i32, 0, 0]).collect())?;
        let map = lattice.neighbours_3x3()?;
        let input_host = (0..sites * ci)
            .map(|i| sparse_gather_pattern(i, false).to_f32())
            .collect::<Vec<_>>();
        let input = d
            .stream
            .clone_htod(&input_host.iter().copied().map(encode).collect::<Vec<_>>())?;
        let output = d.stream.alloc_zeros::<O>(sites * co)?;
        let expected = d.stream.alloc_zeros::<O>(sites * co)?;
        let weight = d.stream.clone_htod(
            &(0..co * 27 * ci)
                .map(|i| sparse_gather_pattern(i + 977, false).to_f32())
                .collect::<Vec<_>>(),
        )?;
        let bias = d.stream.clone_htod(
            &(0..co)
                .map(|i| sparse_gather_pattern(i + 313, false).to_f32())
                .collect::<Vec<_>>(),
        )?;
        let budget = sites * 108 + tile * (27 * 17 + co) * 4;
        let conv = SparseConv::<f32>::promoted(d, &lattice, [17, co], budget)?;
        let weight = matrix(ptr(&weight, d), co, 27 * ci)?;
        let b = dense(&bias, d, [co as u32])?;
        let run = || {
            conv.run_promoted(
                blas,
                matrix::<I>(ptr(&input, d), sites, ci)?,
                weight,
                b,
                &mut TensorMut(matrix::<O>(ptr(&output, d), sites, co)?),
            )
        };
        run()?;
        let store = cubin::module(&d.ctx, "vision_ops")?.load_function(if size_of::<O>() == 2 {
            "sparse_conv_store_f16"
        } else {
            "sparse_conv_store_f32"
        })?;
        for first in (0..sites).step_by(tile) {
            let rows = tile.min(sites - first);
            let columns = (0..rows * 27 * ci)
                .map(|i| {
                    let source = map[first + i / (27 * ci)][i % (27 * ci) / ci];
                    if source < 0 {
                        0.0
                    } else {
                        input_host[source as usize * ci + i % ci]
                    }
                })
                .collect::<Vec<_>>();
            let columns = d.stream.clone_htod(&columns)?;
            let product = d.stream.alloc_zeros::<f32>(rows * co)?;
            blas.linear_f32(
                weight,
                matrix(ptr(&columns, d), rows, 27 * ci)?,
                &mut TensorMut(matrix(ptr(&product, d), rows, co)?),
            )?;
            unsafe {
                d.stream
                    .launch_builder(&store)
                    .arg(&product)
                    .arg(&b.ptr)
                    .arg(&expected)
                    .arg(&(first as u64))
                    .arg(&(rows as u32))
                    .arg(&(co as u32))
                    .launch(flat(rows * co))?;
            }
        }
        let reference = d.stream.clone_dtoh(&expected)?;
        let bits = |actual: &[O]| -> Result<u64> {
            ensure!(
                reference.len() == actual.len()
                    && reference
                        .iter()
                        .chain(actual)
                        .all(|&v| decode(v).is_finite()),
                "promoted sparse extent/nonfinite failure"
            );
            Ok(reference
                .iter()
                .zip(actual)
                .map(|(&a, &b)| u64::from((decode(a).to_bits() ^ decode(b).to_bits()).count_ones()))
                .sum())
        };
        let eager_bits = bits(&d.stream.clone_dtoh(&output)?)?;
        d.finish_upload()?;
        d.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        run()?;
        let graph = d
            .stream
            .end_capture(sys::CUgraphInstantiate_flags(0))?
            .context("promoted sparse graph missing")?;
        let resources = producer_graph_resources(&graph)?;
        let gather = if size_of::<I>() == 2 {
            "sparse_gather_f16_to_f32"
        } else {
            "sparse_gather_f32"
        };
        ensure!(
            resources.iter().filter(|r| r["function"] == gather).count() == 3
                && resources
                    .iter()
                    .filter(|r| r["function"]
                        == if size_of::<O>() == 2 {
                            "sparse_conv_store_f16"
                        } else {
                            "sparse_conv_store_f32"
                        })
                    .count()
                    == 3
                && resources
                    .iter()
                    .all(|r| r["function"] != "sparse_gather_bias_f16x8"),
            "promoted sparse binding changed"
        );
        graph.launch()?;
        let graph_bits = bits(&d.stream.clone_dtoh(&output)?)?;
        ensure!(
            reference.iter().all(|&v| decode(v).is_finite()),
            "nonfinite promoted reference"
        );
        println!(
            "{} F16_VECTOR_GATHER_PROMOTED input={} output={} actual_Ci={ci} reserved_Ci=17 Co=13 rows=17 tile=8 eager_bits={eager_bits} graph_bits={graph_bits} threshold_bits=0 resources={}",
            if eager_bits == 0 && graph_bits == 0 {
                "PASS"
            } else {
                "DEFECT"
            },
            std::any::type_name::<I>(),
            std::any::type_name::<O>(),
            serde_json::json!(resources)
        );
        defects += usize::from(eager_bits != 0 || graph_bits != 0);
    }
    Ok(defects)
}

pub(super) struct Gate {
    pub(super) package: &'static str,
    pub(super) cells: BTreeMap<CellId, Value>,
    pub(super) anchors: BTreeMap<CellId, Value>,
    pub(super) seen: BTreeSet<CellId>,
    pub(super) defects: usize,
}
impl Gate {
    pub(super) fn new() -> Result<Self> {
        let bytes = std::fs::read(env_path("FF_PIXAL_FREEZE")?)?;
        let digest = format!("{:x}", Sha256::digest(&bytes));
        ensure!(
            digest == "b667b2e214ec746e40fd6380a611142c0172cd83141f748a1e7f365e20aa7a18",
            "M3 freeze integrity mismatch"
        );
        let freeze: Value = serde_json::from_slice(&bytes)?;
        ensure!(
            freeze["reference_valid"] == true,
            "invalid reference freeze"
        );
        let selected: BTreeSet<_> = freeze["split"]["M3a"]
            .as_array()
            .context("M3a split missing")?
            .iter()
            .map(|c| {
                id(
                    c["table"].as_str().unwrap(),
                    c["name"].as_str().unwrap(),
                    c["key"].as_str(),
                )
            })
            .collect();
        let mut cells = BTreeMap::new();
        let mut anchors = BTreeMap::new();
        for table in freeze["tables"]
            .as_array()
            .context("freeze tables missing")?
        {
            let name = table["source_table"]
                .as_str()
                .context("table source missing")?;
            for c in table["cells"].as_array().context("cells missing")? {
                let k = id(
                    name,
                    c["name"].as_str().context("cell name missing")?,
                    c["key"].as_str(),
                );
                if selected.contains(&k) {
                    cells.insert(k, c.clone());
                }
            }
        }
        let mut minimum = f64::INFINITY;
        for c in freeze["controls"].as_array().context("controls missing")? {
            let k = id(
                c["table"].as_str().context("control table missing")?,
                c["name"].as_str().context("control name missing")?,
                c["key"].as_str(),
            );
            if selected.contains(&k) {
                ensure!(c["valid"] == true, "invalid frozen control");
                if let Some(ratios) = c["ratios"].as_object() {
                    for (metric, value) in ratios {
                        if c["gating"][metric] == true {
                            let ratio = value.as_f64().context("control ratio missing")?;
                            ensure!(ratio >= 10.0, "weak frozen control");
                            minimum = minimum.min(ratio);
                        }
                    }
                }
                anchors.insert(k, c["anchor"].clone());
            }
        }
        ensure!(
            cells.len() == 764 && anchors.len() == 764,
            "M3a frozen coverage mismatch"
        );
        println!(
            "P1_M3A_FROZEN cells=764 minimum_control_ratio={minimum:.15} thresholds_unchanged=true freeze={}",
            &digest[..8]
        );
        Ok(Self {
            package: "P1_M3A",
            cells,
            anchors,
            seen: BTreeSet::new(),
            defects: 0,
        })
    }
    pub(super) fn score(&mut self, key: CellId, shape: &[usize], candidate: &[f64]) -> Result<()> {
        ensure!(
            self.seen.insert(key.clone()),
            "duplicate frozen cell score: {key:?}"
        );
        let cell = self
            .cells
            .get(&key)
            .context("cell outside M3a frozen split")?;
        let anchor = &self.anchors[&key];
        let reference = tensor(
            Path::new(anchor["path"].as_str().context("anchor path missing")?),
            anchor["key"].as_str().context("anchor key missing")?,
        )?;
        ensure!(
            shape == reference.shape && candidate.len() == reference.values.len(),
            "candidate/anchor layout mismatch {key:?}: {shape:?} {:?}",
            reference.shape
        );
        if let Some(taus) = cell["tau"].as_object() {
            let values = metrics(candidate, &reference.values)?;
            for (name, tau) in taus {
                let tau = tau.as_f64().context("invalid frozen tau")?;
                let value = values[name.as_str()];
                let gating = cell["frozen_gating_metrics"][name] == true;
                let defect = gating && value > tau;
                self.defects += usize::from(defect);
                println!(
                    "{}_METRIC {}",
                    self.package,
                    serde_json::json!({"table":key.0,"name":key.1,"key":key.2,"metric":name,"value":value,"tau":tau,"gating":gating,"result":if defect {"DEFECT"} else {"PASS"}})
                );
            }
        } else {
            ensure!(
                candidate.iter().all(|x| x.is_finite()),
                "non-finite exact cell"
            );
            let mismatches = candidate
                .iter()
                .zip(&reference.values)
                .filter(|(a, b)| a != b)
                .count();
            let gating = cell["frozen_gating_metrics"]["exact"] == true;
            self.defects += usize::from(gating && mismatches > 0);
            println!(
                "{}_EXACT {}",
                self.package,
                serde_json::json!({"table":key.0,"name":key.1,"mismatches":mismatches,"gating":gating})
            );
        }
        Ok(())
    }
    pub(super) fn score_f32(&mut self, key: CellId, shape: &[usize], values: &[f32]) -> Result<()> {
        self.score(
            key,
            shape,
            &values.iter().map(|&x| x as f64).collect::<Vec<_>>(),
        )
    }
    pub(super) fn finish(self) -> Result<()> {
        let missing: Vec<_> = self
            .cells
            .keys()
            .filter(|k| !self.seen.contains(*k))
            .collect();
        ensure!(missing.is_empty(), "unscored frozen cells: {missing:?}");
        println!(
            "{}_GATE {} cells={} defects={} timing=false eager=true",
            self.package,
            if self.defects == 0 { "PASS" } else { "DEFECT" },
            self.seen.len(),
            self.defects
        );
        ensure!(
            self.defects == 0,
            "finite candidate defects: {}",
            self.defects
        );
        Ok(())
    }
}

fn download_bf(d: &Device, values: &CudaSlice<bf16>) -> Result<Vec<f32>> {
    Ok(d.stream
        .clone_dtoh(values)?
        .into_iter()
        .map(bf16::to_f32)
        .collect())
}
fn upload_bf(d: &Device, values: &[f32]) -> Result<CudaSlice<bf16>> {
    Ok(d.stream.clone_htod(
        &values
            .iter()
            .copied()
            .map(bf16::from_f32)
            .collect::<Vec<_>>(),
    )?)
}
fn ss_coordinates() -> Vec<[i32; 3]> {
    (0..4096)
        .map(|i| [i / 256, (i / 16) % 16, i % 16])
        .collect()
}
pub(super) fn coordinates(t: &HostTensor) -> Result<Vec<[i32; 3]>> {
    ensure!(
        t.shape.len() == 2 && t.shape[1] == 4 && t.values.len() == t.shape[0] * 4,
        "sparse coordinates must be stored [N,4]"
    );
    t.values
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| {
            ensure!(
                p[0] == 0.0
                    && p.iter()
                        .all(|&v| v >= 0.0 && v <= i32::MAX as f64 && v.fract() == 0.0),
                "invalid captured coordinate"
            );
            Ok([p[1] as i32, p[2] as i32, p[3] as i32])
        })
        .collect()
}
fn sampler_cells(gate: &mut Gate) -> Result<()> {
    let d = Device::new(0)?;
    for (sparse, kind, shape) in [
        (false, "sparse_structure", vec![1, 8, 16, 16, 16]),
        (true, "shape_slat", vec![20749, 32]),
    ] {
        let count = shape.iter().product();
        let noise: Vec<_> = (0..count)
            .map(|i| ((i * 7 % 17) as f32 - 8.0) / 8.0)
            .collect();
        let positive: Vec<_> = (0..count)
            .map(|i| ((i * 11 % 19) as f32 - 9.0) / 9.0)
            .collect();
        let negative: Vec<_> = (0..count)
            .map(|i| ((i * 13 % 23) as f32 - 11.0) / 13.0)
            .collect();
        for text in ["1.0", "0.9", "0.6", "0.599"] {
            let t: f64 = text.parse()?;
            let mut sampler = Sampler::new(&d, &noise, true)?;
            d.stream.memcpy_htod(&positive, &mut sampler.positive)?;
            d.stream.memcpy_htod(
                &negative,
                sampler.negative.as_mut().context("CFG buffer missing")?,
            )?;
            sampler.step(&d, t, t - 0.037, sparse)?;
            gate.score_f32(
                id(
                    "floors-sampler-published.json",
                    &format!("{kind}-{text}"),
                    None,
                ),
                &shape,
                &d.stream.clone_dtoh(&sampler.state)?,
            )?;
        }
    }
    Ok(())
}
pub(super) struct FlowCase<'a> {
    pub(super) table: &'a str,
    pub(super) fixture: Option<&'a str>,
    pub(super) shape: Vec<usize>,
}
impl FlowCase<'_> {
    pub(super) fn cell(&self, name: &str) -> CellId {
        match self.fixture {
            Some(f) => id(self.table, f, Some(name)),
            None => id(self.table, name, None),
        }
    }
}
pub(super) fn flow_cells(
    flow: &mut Flow,
    gate: &mut Gate,
    case: FlowCase<'_>,
    noise: &[f32],
    positive: &Conditioning,
    negative: Option<&Conditioning>,
) -> Result<()> {
    let sparse = flow.spec.sparse();
    let steps = flow.steps;
    let times = schedule(sparse, steps);
    flow.set_times(
        &times[..steps]
            .iter()
            .map(|t| (1000.0 * t) as f32)
            .collect::<Vec<_>>(),
    )?;
    let mut sampler = Sampler::new(&flow.device, noise, !flow.spec.texture())?;
    let mut call = 0;
    let mut forwards = [0usize; 2];
    for step in 0..steps {
        for (index, condition) in [Some(positive), negative].into_iter().enumerate() {
            let Some(condition) = condition else { continue };
            if index == 1 && !(0.6..=1.0).contains(&times[step]) {
                continue;
            }
            let output = if index == 0 {
                &mut sampler.positive
            } else {
                sampler.negative.as_mut().context("CFG buffer missing")?
            };
            flow.forward_observe(&sampler.state, step, condition, output, |f, block| {
                if sparse && [0, 1, 10, 11, 20].contains(&call) && [0, 15, 29].contains(&block) {
                    gate.score_f32(
                        case.cell(&format!("call{call}-blocks-block{block}")),
                        &[f.rows, 1536],
                        &download_bf(&f.device, &f.work.hidden)?,
                    )?;
                }
                Ok(())
            })?;
            gate.score_f32(
                case.cell(&format!("velocity{call}")),
                &case.shape,
                &flow.device.stream.clone_dtoh(output)?,
            )?;
            call += 1;
            forwards[index] += 1;
        }
        sampler.step(&flow.device, times[step], times[step + 1], sparse)?;
        gate.score_f32(
            case.cell(&format!("state{step}")),
            &case.shape,
            &flow.device.stream.clone_dtoh(&sampler.state)?,
        )?;
    }
    ensure!(
        call == if flow.spec.texture() {
            12
        } else if sparse {
            21
        } else {
            22
        },
        "CFG branch call count mismatch"
    );
    if flow.spec.texture() {
        texture_launch_contract(forwards[0], forwards[1], 0)?;
        ensure!(
            texture_launch_contract(forwards[0], forwards[1] + 1, 0).is_err(),
            "negative branch mutant survived"
        );
        println!(
            "P1_M4B_BRANCHES positive={} negative={} mutant=rejected",
            forwards[0], forwards[1]
        );
    }
    gate.score_f32(
        case.cell("final"),
        &case.shape,
        &flow.device.stream.clone_dtoh(&sampler.state)?,
    )?;
    println!(
        "{}_FLOW_COMPLETE table={} fixture={:?} forwards={call} steps={steps}",
        gate.package, case.table, case.fixture
    );
    Ok(())
}
fn fixed_ss(flow: &mut Flow, gate: &mut Gate, variant: &str) -> Result<()> {
    let base = env_path("FF_PIXAL_SS_REFERENCE")?.join(format!("ss-operators-{variant}"));
    let table = format!("floors-ss-fixed-{variant}-angular-r1.json");
    for fixture in ["cottage", "robot_crab"] {
        for call in [0, 1, 12, 13, 21] {
            for block in [0, 15, 29] {
                let name = format!("{fixture}-call{call}-block{block}");
                let input = base.join(format!("{name}-inputs.safetensors"));
                let hidden = f32_tensor(&input, "h")?;
                flow.device.stream.memcpy_htod(
                    &hidden.into_iter().map(bf16::from_f32).collect::<Vec<_>>(),
                    &mut flow.work.hidden,
                )?;
                let modulation = upload_bf(&flow.device, &f32_tensor(&input, "t")?)?;
                let condition = flow.conditioning(
                    &f32_tensor(&input, "global_cond")?,
                    &f32_tensor(&input, "proj_cond")?,
                    &flow.coordinates,
                )?;
                flow.block::<false>(block, ptr(&modulation, &flow.device), &condition, None)?;
                gate.score_f32(
                    id(&table, &name, None),
                    &[1, 4096, 1536],
                    &download_bf(&flow.device, &flow.work.hidden)?,
                )?;
                for (part, kind) in ["q", "k"].into_iter().enumerate() {
                    let name = format!("{name}-{kind}_rms_norm");
                    let input = upload_bf(
                        &flow.device,
                        &f32_tensor(&base.join(format!("{name}-mixed.safetensors")), "input")?,
                    )?;
                    flow.kernels.l2(
                        &flow.device,
                        ptr(&input, &flow.device),
                        ptr(&flow.work.q, &flow.device),
                        flow.blocks[block].gamma[part],
                        4096,
                        false,
                    )?;
                    gate.score_f32(
                        id(&table, &name, None),
                        &[1, 4096, 12, 128],
                        &download_bf(&flow.device, &flow.work.q)?,
                    )?;
                }
            }
        }
    }
    Ok(())
}
fn ss_flows(gate: &mut Gate, model: &Path, runtime: &Path, root: &Path) -> Result<()> {
    let conditioning = env_path("FF_PIXAL_CONDITIONING_SS_RECOVERED")?;
    for variant in ["single", "mv"] {
        let stem = format!(
            "ss_flow_img_dit_1_3B_64_bf16{}",
            if variant == "mv" { "_mv" } else { "" }
        );
        let mut flow = Flow::open(
            &Device::new(0)?,
            &model.join("ckpts"),
            &stem,
            runtime,
            (&ss_coordinates(), 16),
            &Rc::new(()),
            10_000_000_000,
        )?;
        fixed_ss(&mut flow, gate, variant)?;
        attention_ss(&mut flow, gate, variant)?;
        let mut initial = Vec::new();
        for fixture in ["cottage", "robot_crab"] {
            let noise = f32_tensor(&root.join("fixtures/pixal3d/ss-noise.safetensors"), fixture)?;
            let input = conditioning.join(format!("{fixture}.safetensors"));
            let positive = flow.conditioning(
                &f32_tensor(&input, "global")?,
                &f32_tensor(&input, "projection")?,
                &flow.coordinates,
            )?;
            let negative =
                flow.conditioning(&vec![0.0; 5120], &vec![0.0; 4096 * 1024], &flow.coordinates)?;
            flow.set_times(&[1000.0])?;
            let x = flow.device.stream.clone_htod(&noise)?;
            let mut out = flow.device.stream.alloc_zeros(noise.len())?;
            flow.forward(&x, 0, &positive, &mut out)?;
            initial.push(flow.device.stream.clone_dtoh(&out)?);
            flow_cells(
                &mut flow,
                gate,
                FlowCase {
                    table: &format!("floors-ss-{variant}.json"),
                    fixture: Some(fixture),
                    shape: vec![8, 16, 16, 16],
                },
                &noise,
                &positive,
                Some(&negative),
            )?;
        }
        let input = conditioning.join("cottage.safetensors");
        let positive = flow.conditioning(
            &f32_tensor(&input, "global")?,
            &f32_tensor(&input, "projection")?,
            &flow.coordinates,
        )?;
        let noise = f32_tensor(
            &root.join("fixtures/pixal3d/ss-noise.safetensors"),
            "cottage",
        )?;
        flow.set_times(&[1000.0])?;
        let x = flow.device.stream.clone_htod(&noise)?;
        let mut out = flow.device.stream.alloc_zeros(noise.len())?;
        flow.forward(&x, 0, &positive, &mut out)?;
        ensure!(
            initial[0] == flow.device.stream.clone_dtoh(&out)? && initial[0] != initial[1],
            "two-sample workspace isolation failed"
        );
        println!(
            "P1_M3A_ISOLATION PASS variant={variant} order=A_B_A bit_exact=true two_outputs_differ=true"
        );
    }
    Ok(())
}
fn shape_flows(gate: &mut Gate, model: &Path, runtime: &Path) -> Result<()> {
    for (variant, resolution, fixture, stages) in [
        ("single", 1024, "cottage", vec![0, 1]),
        ("single", 1024, "robot_crab", vec![0, 1]),
        ("single", 1536, "cottage", vec![1]),
        ("single", 1536, "robot_crab", vec![1]),
        ("mv", 1024, "mv4", vec![0, 1]),
    ] {
        let base = fixture_reference(
            "FF_PIXAL_PIPELINE",
            &format!("{variant}-{resolution}-{fixture}"),
            "REFERENCE",
        )?;
        for stage in stages {
            let input = base.join(format!("shape_slat-{stage}-inputs.safetensors"));
            let coords = tensor(&input, "noise.coords")?;
            let points = coordinates(&coords)?;
            for key in ["cond.proj.coords", "neg_cond.proj.coords"] {
                ensure!(
                    tensor(&input, key)?.values == coords.values,
                    "captured conditioning coordinate alignment differs"
                );
            }
            let stem = format!(
                "slat_flow_img2shape_dit_1_3B_{}_bf16{}",
                if stage == 0 { 512 } else { 1024 },
                if variant == "mv" { "_mv" } else { "" }
            );
            let mut flow = Flow::open(
                &Device::new(0)?,
                &model.join("ckpts"),
                &stem,
                runtime,
                (
                    &points,
                    if stage == 0 {
                        32
                    } else if resolution == 1536 && fixture == "robot_crab" {
                        88
                    } else {
                        resolution / 16
                    },
                ),
                &Rc::new(()),
                10_000_000_000,
            )?;
            let global = f32_tensor(&input, "cond.global")?;
            let projected = f32_tensor(&input, "cond.proj.features")?;
            let aligned = coordinates(&tensor(&input, "cond.proj.coords")?)?;
            let positive = flow.conditioning(&global, &projected, &aligned)?;
            let mut wrong = aligned.clone();
            wrong.rotate_left(1);
            ensure!(
                flow.conditioning(&global, &projected, &wrong).is_err(),
                "misaligned projection rows were accepted"
            );
            drop(global);
            drop(projected);
            let negative = flow.conditioning(
                &f32_tensor(&input, "neg_cond.global")?,
                &f32_tensor(&input, "neg_cond.proj.features")?,
                &coordinates(&tensor(&input, "neg_cond.proj.coords")?)?,
            )?;
            let actual = if resolution == 1536 && fixture == "robot_crab" {
                1408
            } else {
                resolution
            };
            let table = format!(
                "floors-slat-{variant}-{actual}-{fixture}-{}-angular-r1.json",
                if stage == 0 { "lr" } else { "hr" }
            );
            gate.score(
                id(&table, "coordinate_alignment", None),
                &coords.shape,
                &flow
                    .coordinates
                    .iter()
                    .flat_map(|p| [0.0, p[0] as f64, p[1] as f64, p[2] as f64])
                    .collect::<Vec<_>>(),
            )?;
            flow_cells(
                &mut flow,
                gate,
                FlowCase {
                    table: &table,
                    fixture: None,
                    shape: vec![points.len(), 32],
                },
                &f32_tensor(&input, "noise.features")?,
                &positive,
                Some(&negative),
            )?;
        }
    }
    Ok(())
}

fn head_major(values: &[f32], rows: usize) -> Vec<f32> {
    (0..12)
        .flat_map(|head| {
            (0..rows).flat_map(move |row| {
                (0..128).map(move |channel| values[(row * 12 + head) * 128 + channel])
            })
        })
        .collect()
}
fn row_major(values: &[f32], rows: usize) -> Vec<f32> {
    (0..rows)
        .flat_map(|row| {
            (0..12).flat_map(move |head| {
                (0..128).map(move |channel| values[(head * rows + row) * 128 + channel])
            })
        })
        .collect()
}
fn rotate(
    flow: &Flow,
    values: &CudaSlice<bf16>,
    phases: &CudaSlice<f32>,
    head_major: bool,
) -> Result<()> {
    let kernel = if head_major {
        &flow.kernels.rope_hm
    } else {
        &flow.kernels.rope
    };
    unsafe {
        flow.device
            .stream
            .launch_builder(kernel)
            .arg(values)
            .arg(phases)
            .arg(&(flow.rows as i32))
            .arg(&12i32)
            .arg(&128i32)
            .arg(&128i32)
            .launch(flat(flow.rows * 12 * 64))?;
    }
    Ok(())
}
impl Gate {
    pub(super) fn control(&self, key: CellId, values: &[f32]) -> Result<()> {
        let cell = &self.cells[&key];
        let anchor = &self.anchors[&key];
        let reference = tensor(
            Path::new(
                anchor["path"]
                    .as_str()
                    .context("control anchor path missing")?,
            ),
            anchor["key"]
                .as_str()
                .context("control anchor key missing")?,
        )?;
        let distances = metrics(
            &values.iter().map(|&v| v as f64).collect::<Vec<_>>(),
            &reference.values,
        )?;
        for (metric, tau) in cell["tau"]
            .as_object()
            .context("control needs float cell")?
        {
            if cell["frozen_gating_metrics"][metric] != true {
                continue;
            }
            let ratio = distances[metric.as_str()] / tau.as_f64().context("control tau missing")?;
            println!(
                "P1_M3A_NATIVE_CONTROL table={} name={} metric={metric} ratio={ratio}",
                key.0, key.1
            );
            ensure!(
                ratio >= 10.0,
                "native phase-index control fails to separate at 10 tau"
            );
        }
        Ok(())
    }
}
fn attention_ss(flow: &mut Flow, gate: &mut Gate, variant: &str) -> Result<()> {
    let table = "floors-attention-index-published.json";
    let n = 4096;
    let base = env_path("FF_PIXAL_SS_REFERENCE")?.join(format!("ss-operators-{variant}"));
    let values: Vec<_> = (0..n)
        .flat_map(|r| {
            (0..12).flat_map(move |h| {
                (0..128).map(move |c| {
                    ((r * 7 + h * 11 + c * 3) % 17) as f32 / 16.0 - 8.0 / 16.0
                        + ((r * 13 + h * 5 + c * 7) % 19) as f32 / 32.0
                        - 9.0 / 32.0
                })
            })
        })
        .collect();
    let values = head_major(&values, n);
    flow.device.stream.memcpy_htod(
        &values.into_iter().map(bf16::from_f32).collect::<Vec<_>>(),
        &mut flow.work.v,
    )?;
    for block in [0, 15, 29] {
        let prefix = format!("cottage-call0-block{block}");
        let q = f32_tensor(
            &base.join(format!("{prefix}-q_rms_norm-mixed.safetensors")),
            "output",
        )?;
        let k = f32_tensor(
            &base.join(format!("{prefix}-k_rms_norm-mixed.safetensors")),
            "output",
        )?;
        flow.device.stream.memcpy_htod(
            &q.iter().copied().map(bf16::from_f32).collect::<Vec<_>>(),
            &mut flow.work.q,
        )?;
        flow.device.stream.memcpy_htod(
            &head_major(&k, n)
                .into_iter()
                .map(bf16::from_f32)
                .collect::<Vec<_>>(),
            &mut flow.work.kn,
        )?;
        rotate(flow, &flow.work.q, &flow.phases, false)?;
        rotate(flow, &flow.work.kn, &flow.phases, true)?;
        gate.score_f32(
            id(table, &format!("{variant}-{prefix}-q"), None),
            &[1, n, 12, 128],
            &download_bf(&flow.device, &flow.work.q)?,
        )?;
        gate.score_f32(
            id(table, &format!("{variant}-{prefix}-k"), None),
            &[1, n, 12, 128],
            &row_major(&download_bf(&flow.device, &flow.work.kn)?, n),
        )?;
        flow.flash.run(
            &flow.work.q,
            1536,
            &flow.work.kn,
            &flow.work.v,
            &mut flow.work.attention,
            Shape {
                rows: n,
                start: 0,
                capacity: n,
                q_heads: 12,
                kv_heads: 12,
                head_dim: 128,
                causal: false,
                window_left: None,
            },
        )?;
        gate.score_f32(
            id(table, &format!("{variant}-{prefix}-attention"), None),
            &[1, n, 12, 128],
            &download_bf(&flow.device, &flow.work.attention)?,
        )?;
        if block == 0 && variant == "single" {
            let phases = flow.device.stream.clone_dtoh(&flow.phases)?;
            let wrong: Vec<_> = ss_coordinates()
                .iter()
                .flat_map(|p| {
                    let other = (p[2] * 256 + p[1] * 16 + p[0]) as usize;
                    phases[other * 128..(other + 1) * 128].iter().copied()
                })
                .collect();
            let wrong = flow.device.stream.clone_htod(&wrong)?;
            let q = upload_bf(&flow.device, &q)?;
            rotate(flow, &q, &wrong, false)?;
            gate.control(
                id(table, &format!("{variant}-{prefix}-q"), None),
                &download_bf(&flow.device, &q)?,
            )?;
        }
    }
    Ok(())
}
fn selected_rows(values: &[f32], rows: usize) -> Vec<f32> {
    (0..127)
        .flat_map(|i| {
            let row = i * 131 % rows;
            values[row * 1536..(row + 1) * 1536].iter().copied()
        })
        .collect()
}
fn sparse_attention(gate: &mut Gate, model: &Path, runtime: &Path) -> Result<()> {
    let table = "floors-sparse-attention-published.json";
    for (resolution, fixture, stage) in [
        (1024, "cottage", 0),
        (1024, "robot_crab", 1),
        (1536, "robot_crab", 1),
    ] {
        let input = fixture_reference(
            "FF_PIXAL_PIPELINE",
            &format!("single-{resolution}-{fixture}"),
            "REFERENCE",
        )?
        .join(format!("shape_slat-{stage}-inputs.safetensors"));
        let coordinates = coordinates(&tensor(&input, "noise.coords")?)?;
        let n = coordinates.len();
        let mut flow = Flow::open(
            &Device::new(0)?,
            &model.join("ckpts"),
            "slat_flow_img2shape_dit_1_3B_1024_bf16",
            runtime,
            (
                &coordinates,
                if stage == 0 {
                    32
                } else if resolution == 1536 {
                    88
                } else {
                    64
                },
            ),
            &Rc::new(()),
            10_000_000_000,
        )?;
        for (part, kind) in ["q", "k"].into_iter().enumerate() {
            let values: Vec<_> = (0..n)
                .flat_map(|r| {
                    (0..12).flat_map(move |h| {
                        (0..128).map(move |c| {
                            if part == 0 {
                                (((r * 7 + h * 11 + c * 3) % 17) as f32 - 8.0) / 8.0
                                    + (((r * 13 + h * 5 + c * 7) % 19) as f32 - 9.0) / 16.0
                            } else {
                                (((r * 11 + h * 3 + c * 7) % 23) as f32 - 11.0) / 8.0
                            }
                        })
                    })
                })
                .collect();
            let input = upload_bf(&flow.device, &values)?;
            let output = if part == 0 {
                &flow.work.q
            } else {
                &flow.work.kn
            };
            flow.kernels.l2(
                &flow.device,
                ptr(&input, &flow.device),
                ptr(output, &flow.device),
                flow.blocks[15].gamma[part],
                n,
                part == 1,
            )?;
            let norm = download_bf(&flow.device, output)?;
            let norm = if part == 1 { row_major(&norm, n) } else { norm };
            gate.score_f32(
                id(table, &format!("{n}-{kind}_norm"), None),
                &[127, 12, 128],
                &selected_rows(&norm, n),
            )?;
            rotate(&flow, output, &flow.phases, part == 1)?;
            let rotated = download_bf(&flow.device, output)?;
            let rotated = if part == 1 {
                row_major(&rotated, n)
            } else {
                rotated
            };
            gate.score_f32(
                id(table, &format!("{n}-{kind}_rope"), None),
                &[127, 12, 128],
                &selected_rows(&rotated, n),
            )?;
        }
        let values: Vec<_> = (0..n)
            .flat_map(|r| {
                (0..12).flat_map(move |h| {
                    (0..128).map(move |c| (((r * 5 + h * 7 + c * 11) % 29) as f32 - 14.0) / 16.0)
                })
            })
            .collect();
        flow.device.stream.memcpy_htod(
            &head_major(&values, n)
                .into_iter()
                .map(bf16::from_f32)
                .collect::<Vec<_>>(),
            &mut flow.work.v,
        )?;
        let q = upload_bf(
            &flow.device,
            &selected_rows(&download_bf(&flow.device, &flow.work.q)?, n),
        )?;
        let mut output = flow.device.stream.alloc_zeros::<bf16>(127 * 1536)?;
        flow.flash.run_masked(
            super::super::super::super::super::ops::attention::flash::Query {
                q: &q,
                q_row_stride: 1536,
                k: &flow.work.kn,
                v: &flow.work.v,
                out: &mut output,
                keys: n,
                prefix: None,
                image_blocks: None,
                shape: Shape {
                    rows: 127,
                    start: 0,
                    capacity: n,
                    q_heads: 12,
                    kv_heads: 12,
                    head_dim: 128,
                    causal: false,
                    window_left: None,
                },
            },
        )?;
        gate.score_f32(
            id(table, &format!("{n}-attention"), None),
            &[127, 12, 128],
            &download_bf(&flow.device, &output)?,
        )?;
    }
    Ok(())
}

fn transitions(gate: &mut Gate, model: &Path) -> Result<()> {
    let config: Value = serde_json::from_slice(&std::fs::read(model.join("pipeline.json"))?)?;
    let normalization = &config["args"]["shape_slat_normalization"];
    let coefficients = |name: &str| -> Result<Vec<f32>> {
        normalization[name]
            .as_array()
            .context("normalization missing")?
            .iter()
            .map(|v| Ok(v.as_f64().context("normalization value invalid")? as f32))
            .collect()
    };
    let channels = FlowSpec::read(
        &model.join("ckpts"),
        "slat_flow_img2shape_dit_1_3B_1024_bf16",
    )?
    .out_channels;
    let mean = coefficients("mean")?;
    let std = coefficients("std")?;
    ensure!(
        mean.len() == channels && std.len() == channels,
        "normalization width differs from flow"
    );
    let d = Device::new(0)?;
    let ops = PixalOps::load(&d)?;
    for (variant, resolution, fixture) in [
        ("single", 1536, "cottage"),
        ("single", 1536, "robot_crab"),
        ("mv", 1024, "mv4"),
    ] {
        let input = fixture_reference(
            "FF_PIXAL_PIPELINE",
            &format!("{variant}-{resolution}-{fixture}"),
            "REFERENCE",
        )?
        .join("shape_slat-1-outputs.safetensors");
        let host = tensor(&input, "samples.features")?;
        let mut values = d
            .stream
            .clone_htod(&host.values.iter().map(|&x| x as f32).collect::<Vec<_>>())?;
        channel_transform(&d, &ops, &mut values, [&mean, &std], false)?;
        gate.score_f32(
            id(
                "floors-transition-published.json",
                &format!("{fixture}-shape"),
                None,
            ),
            &host.shape,
            &d.stream.clone_dtoh(&values)?,
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires admitted GPU, published checkpoints and frozen P1 M3 reference captures"]
fn pixal3d_flows_match_frozen_definition_gpu() -> Result<()> {
    let mut gate = Gate::new()?;
    let model = env_path("FF_PIXAL_MODEL")?;
    let root = env_path("FF_PIXAL_REFERENCE")?;
    let runtime = env_path("FLYINGFISH_RUNTIME_DIR")?;
    sampler_cells(&mut gate)?;
    transitions(&mut gate, &model)?;
    ss_flows(&mut gate, &model, &runtime, &root)?;
    sparse_attention(&mut gate, &model, &runtime)?;
    shape_flows(&mut gate, &model, &runtime)?;
    gate.finish()
}

#[test]
fn context_cache_preserves_sparse_partitions() -> Result<()> {
    let growth = 1_158_212_352usize + 23_896_064;
    for (shape, bank, expected) in [
        (
            [57439, 13019, 2112, 256],
            13_101_606_144,
            [57439, 57439, 13019, 13019, 18829, 57439, 57439, 57439],
        ),
        (
            [99928, 22775, 2112, 256],
            11_045_120_488,
            [99928, 99928, 22775, 22775, 18829, 99928, 99928, 99928],
        ),
    ] {
        assert_eq!(SparseFlowIo::gather_partition(shape, bank)?, expected);
        assert!(SparseFlowIo::context_cache_fits(shape, bank, growth)?);
        let boundary = 4_294_819_584 + growth;
        assert!(SparseFlowIo::context_cache_fits(shape, boundary, growth)?);
        assert!(!SparseFlowIo::context_cache_fits(
            shape,
            boundary - 1,
            growth
        )?);
        let changed = SparseFlowIo::gather_partition(shape, 4_294_819_583)?;
        assert_eq!(
            shape[0].div_ceil(changed[4]),
            shape[0].div_ceil(expected[4])
        );
        assert_ne!(changed, expected);
    }
    let shape = [11295, 2548, 2112, 256];
    let full = 2_576_344_320usize;
    assert!(SparseFlowIo::context_cache_fits(
        shape,
        full + growth,
        growth
    )?);
    assert!(!SparseFlowIo::context_cache_fits(
        shape,
        full + growth - 1,
        growth
    )?);
    assert!(!SparseFlowIo::context_cache_fits(shape, full, growth)?);
    assert!(SparseFlowIo::context_cache_fits(shape, 0, growth).is_err());
    assert!(SparseFlowIo::gather_partition([usize::MAX, 1, 2112, 256], full).is_err());
    assert!(SparseConv::tile_rows(1, 0, 1).is_err());
    assert!(SparseConv::tile_rows(1, i32::MAX as usize, 1).is_err());
    assert_eq!(SparseConv::tile_rows(99928, 4224, usize::MAX)?, 18829);
    assert_eq!(SparseConv::tile_rows(1, 256, 27 * 256 - 1)?, 0);
    assert_eq!(SparseConv::tile_rows(1, 256, 27 * 256)?, 1);
    for (sparse, expected) in [(false, 22), (true, 21)] {
        let times = schedule(sparse, 12);
        assert_eq!((times[0], times[12]), (1.0, 0.0));
        assert!(times.windows(2).all(|t| t[0] > t[1]));
        assert_eq!(
            times[..12]
                .iter()
                .map(|t| 1 + usize::from((0.6..=1.0).contains(t)))
                .sum::<usize>(),
            expected
        );
    }
    let geometry = [24, 2917, 2112];
    let plane = geometry[1] * geometry[2];
    let mut offsets = BTreeSet::new();
    for slot in 0..2 {
        for block in 0..24 {
            let pair = context_cache_offsets(geometry, slot, block)?;
            assert_eq!(pair[1] - pair[0], plane);
            for offset in pair {
                assert_eq!(offset % 8, 0);
                assert!(offsets.insert(offset));
            }
        }
    }
    assert_eq!(
        offsets.into_iter().collect::<Vec<_>>(),
        (0..96).map(|i| i * plane).collect::<Vec<_>>()
    );
    for (shape, slot, block) in [
        (geometry, 2, 0),
        (geometry, 0, 24),
        ([0, 2917, 2112], 0, 0),
        ([24, usize::MAX, 2112], 0, 0),
    ] {
        assert!(context_cache_offsets(shape, slot, block).is_err());
    }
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
    assert_eq!(Work::<bf16>::planned_bytes(43632, &spec, 5)?, 3_010_590_144);
    assert!(Work::<bf16>::planned_bytes(usize::MAX, &spec, 5).is_err());
    spec.model_channels = 2112;
    spec.mlp_ratio = 4.0;
    assert_eq!(Work::<f16>::planned_bytes(1, &spec, 2917)?, 49_399_684);
    assert!(Work::<f16>::planned_bytes(usize::MAX, &spec, 2917).is_err());
    assert_eq!(
        F32Attention::required_bytes([12, 43632, 5, 128, 128])?,
        847_872
    );
    decoder_pass_contract(1)?;
    assert!(decoder_pass_contract(0).is_err() && decoder_pass_contract(2).is_err());
    Ok(())
}

#[cfg(feature = "cuda")]
fn context_projection_signature(graph: &cudarc::driver::CudaGraph) -> Result<Vec<String>> {
    use cudarc::driver::sys::{self, CUgraphNodeType};
    let mut count = 0;
    unsafe {
        sys::cuGraphGetNodes(graph.cu_graph(), std::ptr::null_mut(), &mut count).result()?;
    }
    ensure!(
        count >= 3,
        "context projection graph omits a chain operation"
    );
    let mut nodes = vec![std::ptr::null_mut(); count];
    unsafe {
        sys::cuGraphGetNodes(graph.cu_graph(), nodes.as_mut_ptr(), &mut count).result()?;
    }
    let mut signature = Vec::new();
    for node in nodes.into_iter().take(count) {
        let mut kind = CUgraphNodeType::CU_GRAPH_NODE_TYPE_EMPTY;
        let mut params = std::mem::MaybeUninit::uninit();
        let mut name = std::ptr::null();
        unsafe {
            sys::cuGraphNodeGetType(node, &mut kind).result()?;
            ensure!(
                kind == CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL,
                "context projection graph has a non-kernel node"
            );
            sys::cuGraphKernelNodeGetParams_v2(node, params.as_mut_ptr()).result()?;
            let p = params.assume_init();
            let mut function = p.func;
            if function.is_null() {
                ensure!(
                    !p.kern.is_null(),
                    "context projection kernel handle missing"
                );
                sys::cuKernelGetFunction(&mut function, p.kern).result()?;
            }
            sys::cuFuncGetName(&mut name, function).result()?;
            ensure!(!name.is_null(), "context projection kernel name missing");
            signature.push(format!(
                "{}@{:p}:grid={},{},{}:block={},{},{}:shared={}",
                std::ffi::CStr::from_ptr(name).to_str()?,
                function,
                p.gridDimX,
                p.gridDimY,
                p.gridDimZ,
                p.blockDimX,
                p.blockDimY,
                p.blockDimZ,
                p.sharedMemBytes
            ));
        }
    }
    ensure!(
        signature
            .iter()
            .any(|s| s.starts_with("q38_bias_fill_f16@"))
            && signature
                .iter()
                .any(|s| s.starts_with("kv_unpack_head_major_f16@")),
        "context projection graph omits bias fill or unpack"
    );
    signature.sort();
    Ok(signature)
}

#[cfg(feature = "cuda")]
pub(super) fn context_projection_bits(left: &[f16], right: &[f16]) -> Result<u64> {
    ensure!(
        left.len() == right.len() && left.iter().chain(right).all(|v| v.is_finite()),
        "context projection extent/nonfinite failure"
    );
    Ok(left
        .iter()
        .zip(right)
        .map(|(a, b)| u64::from((a.to_bits() ^ b.to_bits()).count_ones()))
        .sum())
}

#[test]
#[cfg(feature = "cuda")]
#[ignore = "requires admitted CUDA"]
fn hi3d_context_cache_synthetic_identity_gpu() -> Result<()> {
    use cudarc::driver::sys;
    let runtime = env_path("FLYINGFISH_RUNTIME_DIR")?;
    let device = Device::new(0)?;
    let ops = Ops::new(&device.ctx)?;
    let mut blas = Blas::new(
        &device,
        &ops,
        &runtime,
        Rc::new(Closure::new(true, "context cache gate".into())),
    )?;
    blas.prepare_f16_biased()?;
    device.finish_upload()?;
    let (rows, hidden, input, blocks) = (2917usize, 2112usize, 2048usize, 2usize);
    let plane = rows * hidden;
    let sentinel = f16::from_f32(-123.0);
    let mut defects = 0;
    let mut cells = 0;
    let mut controls = 0;
    let spec = hi3d_flow_spec(64);
    let kernels = Kernels::load::<f16>(&device, &spec)?;
    let mut bank = device
        .stream
        .alloc_zeros::<f16>(2 * blocks * 2 * plane + 8)?;
    device.stream.memcpy_htod(
        &[sentinel; 8],
        &mut bank.slice_mut(2 * blocks * 2 * plane..),
    )?;
    let packed = device.stream.clone_htod(&vec![sentinel; 2 * plane + 8])?;
    let reference = [
        device.stream.clone_htod(&vec![sentinel; plane + 8])?,
        device.stream.clone_htod(&vec![sentinel; plane + 8])?,
    ];
    let positive: Vec<_> = (0..rows * input)
        .map(|i| {
            let row = i / input;
            let channel = i % input;
            f16::from_f32((((row * 13 + channel * 7) % 97) as f32 - 48.0) / 64.0)
        })
        .collect();
    let contexts = [
        device.stream.clone_htod(&positive)?,
        device.stream.alloc_zeros::<f16>(rows * input)?,
    ];
    let mut gold = Vec::new();
    for block in 0..blocks {
        let host = |bias: bool, count: usize| -> Vec<f16> {
            (0..count)
                .map(|i| {
                    if bias {
                        f16::from_f32(
                            (((i * 23 + block * 11) % 89) as f32 - 44.0) / 128.0 + 1.0 / 4096.0,
                        )
                    } else {
                        f16::from_f32(
                            ((((i / input) * 31 + i % input * 17 + block * 13) % 101) as f32
                                - 50.0)
                                / 1024.0,
                        )
                    }
                })
                .collect()
        };
        let weight = device.stream.clone_htod(&host(false, 2 * hidden * input))?;
        let bias = device.stream.clone_htod(&host(true, 2 * hidden))?;
        let linear = Linear {
            weight: dense(&weight, &device, [2 * hidden as u32, input as u32])?,
            bias: dense(&bias, &device, [2 * hidden as u32])?,
        };
        for (slot, context) in contexts.iter().enumerate() {
            let offsets = context_cache_offsets([blocks, rows, hidden], slot, block)?;
            let outputs = [
                ptr(&packed, &device),
                ptr(&bank, &device) + (2 * offsets[0]) as u64,
                ptr(&bank, &device) + (2 * offsets[1]) as u64,
            ];
            let reference_outputs = [0, ptr(&reference[0], &device), ptr(&reference[1], &device)];
            kernels.prepare_cross_kv(
                &device,
                &blas,
                linear,
                ptr(context, &device),
                outputs,
                rows,
            )?;
            let eager_packed = device.stream.clone_dtoh(&packed)?;
            let eager = [
                device
                    .stream
                    .clone_dtoh(&bank.slice(offsets[0]..offsets[0] + plane))?,
                device
                    .stream
                    .clone_dtoh(&bank.slice(offsets[1]..offsets[1] + plane))?,
            ];
            linear.run(&blas, rows, ptr(context, &device), ptr(&packed, &device))?;
            kernels.unpack(&device, ptr(&packed, &device), reference_outputs, rows, 2)?;
            let expected_packed = device.stream.clone_dtoh(&packed)?;
            let expected = [
                device.stream.clone_dtoh(&reference[0])?,
                device.stream.clone_dtoh(&reference[1])?,
            ];
            ensure!(
                eager_packed[2 * plane..]
                    .iter()
                    .chain(&expected_packed[2 * plane..])
                    .all(|v| *v == sentinel)
                    && expected
                        .iter()
                        .all(|a| a[plane..].iter().all(|v| *v == sentinel)),
                "context projection workspace guard failure"
            );
            let packed_bits =
                context_projection_bits(&eager_packed[..2 * plane], &expected_packed[..2 * plane])?;
            let kv_bits = context_projection_bits(&eager[0], &expected[0][..plane])?
                + context_projection_bits(&eager[1], &expected[1][..plane])?;
            device
                .stream
                .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            kernels.prepare_cross_kv(
                &device,
                &blas,
                linear,
                ptr(context, &device),
                outputs,
                rows,
            )?;
            let graph = device
                .stream
                .end_capture(sys::CUgraphInstantiate_flags(0))?
                .context("context cache graph missing")?;
            let signature = context_projection_signature(&graph)?;
            device
                .stream
                .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            linear.run(&blas, rows, ptr(context, &device), ptr(&packed, &device))?;
            kernels.unpack(&device, ptr(&packed, &device), reference_outputs, rows, 2)?;
            let old_graph = device
                .stream
                .end_capture(sys::CUgraphInstantiate_flags(0))?
                .context("context reference graph missing")?;
            let old_signature = context_projection_signature(&old_graph)?;
            let signature_equal = signature == old_signature;
            graph.launch()?;
            let captured_packed = device.stream.clone_dtoh(&packed)?;
            let captured = [
                device
                    .stream
                    .clone_dtoh(&bank.slice(offsets[0]..offsets[0] + plane))?,
                device
                    .stream
                    .clone_dtoh(&bank.slice(offsets[1]..offsets[1] + plane))?,
            ];
            let graph_bits = context_projection_bits(
                &captured_packed[..2 * plane],
                &expected_packed[..2 * plane],
            )? + context_projection_bits(&captured[0], &expected[0][..plane])?
                + context_projection_bits(&captured[1], &expected[1][..plane])?;
            old_graph.launch()?;
            let old_packed = device.stream.clone_dtoh(&packed)?;
            let old_reference = [
                device.stream.clone_dtoh(&reference[0])?,
                device.stream.clone_dtoh(&reference[1])?,
            ];
            ensure!(
                captured_packed[2 * plane..]
                    .iter()
                    .chain(&old_packed[2 * plane..])
                    .all(|v| *v == sentinel)
                    && old_reference
                        .iter()
                        .all(|a| a[plane..].iter().all(|v| *v == sentinel)),
                "context projection graph workspace guard failure"
            );
            let reference_graph_bits =
                context_projection_bits(&old_packed[..2 * plane], &expected_packed[..2 * plane])?
                    + context_projection_bits(&old_reference[0][..plane], &expected[0][..plane])?
                    + context_projection_bits(&old_reference[1][..plane], &expected[1][..plane])?;
            let valid = packed_bits == 0
                && kv_bits == 0
                && graph_bits == 0
                && reference_graph_bits == 0
                && signature_equal;
            defects += usize::from(!valid);
            cells += 1;
            gold.push((
                offsets,
                [expected[0][..plane].to_vec(), expected[1][..plane].to_vec()],
                packed_bits,
            ));
            if block == 0 && slot == 1 {
                let reference_margin = context_projection_bits(&gold[0].1[0], &gold[1].1[0])?
                    + context_projection_bits(&gold[0].1[1], &gold[1].1[1])?;
                ensure!(
                    reference_margin > 0,
                    "context slot-swap reference control did not discriminate"
                );
                let control_bits = context_projection_bits(&gold[0].1[0], &eager[0])?
                    + context_projection_bits(&gold[0].1[1], &eager[1])?;
                let detected = control_bits > 0 && gold[0].2 == 0;
                defects += usize::from(!detected);
                controls += 1;
            }
        }
    }
    let mut reuse_bits = 0;
    for (offsets, expected, _) in gold {
        for (offset, expected) in offsets.into_iter().zip(expected) {
            reuse_bits += context_projection_bits(
                &device
                    .stream
                    .clone_dtoh(&bank.slice(offset..offset + plane))?,
                &expected,
            )?;
        }
    }
    ensure!(
        device
            .stream
            .clone_dtoh(&bank.slice(2 * blocks * 2 * plane..))?
            .iter()
            .all(|v| *v == sentinel),
        "context cache bank guard failure"
    );
    defects += usize::from(reuse_bits != 0);
    ensure!(
        cells == 4 && controls == 1 && defects == 0,
        "context cache candidate defects"
    );
    Ok(())
}

#[test]
fn conditioning_rejects_another_flow_with_the_same_row_count() -> Result<()> {
    let coordinates = [[1, 3, 7], [2, 5, 11], [4, 9, 13]];
    let origin = Rc::new(());
    validate_conditioning_origin(&origin.clone(), &origin)?;
    assert!(validate_conditioning_origin(&Rc::new(()), &origin).is_err());
    let first_context = Rc::new(());
    let bindings = [Some(first_context.clone()), None];
    assert_eq!(conditioning_cache_slot(&bindings, &first_context)?, 0);
    assert!(conditioning_cache_slot(&bindings, &Rc::new(())).is_err());
    let camera = crate::backend::ProjectionCamera {
        world_to_camera: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -2.0],
        horizontal_fov: 0.7,
        mesh_scale: 1.0,
    };
    let shape = crate::backend::PixalConditioningShape {
        image_side: 1024,
        grid_side: 88,
        naf_side: Some(512),
    };
    validate_projection_binding(
        [&origin, &origin],
        [&coordinates, &coordinates],
        [shape, shape],
        [&[camera], &[camera]],
    )?;
    let reordered = [coordinates[2], coordinates[0], coordinates[1]];
    assert!(
        validate_projection_binding(
            [&origin, &origin],
            [&coordinates, &reordered],
            [shape, shape],
            [&[camera], &[camera]]
        )
        .is_err()
    );
    Ok(())
}
