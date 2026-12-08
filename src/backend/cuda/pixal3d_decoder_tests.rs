struct DecoderGate {
    package: &'static str,
    cells: BTreeMap<CellId, Value>,
    anchors: BTreeMap<CellId, Value>,
    seen: BTreeSet<CellId>,
    defects: usize,
}
impl DecoderGate {
    fn surface(geometry_only: bool) -> Result<Self> {
        let bytes = std::fs::read(env_path("FF_PIXAL_FREEZE")?)?;
        ensure!(
            format!("{:x}", Sha256::digest(&bytes))
                == "bf1b4a4402f1918096c5ca1162f3410acef0cc8a574f755e85b3cf74133d146f",
            "M4 forced-stage freeze integrity mismatch"
        );
        let sibling: Value = serde_json::from_slice(&bytes)?;
        ensure!(
            sibling["reference_valid"] == true,
            "invalid stage reference"
        );
        let bytes = std::fs::read(
            sibling["prior_freeze"]["path"]
                .as_str()
                .context("prior freeze missing")?,
        )?;
        ensure!(
            format!("{:x}", Sha256::digest(&bytes))
                == "131ca343a31a35164d7547565712795ccdd69efadfdc982ef2cb1e6adc3047ee",
            "M4 freeze integrity mismatch"
        );
        let freeze: Value = serde_json::from_slice(&bytes)?;
        ensure!(freeze["reference_valid"] == true, "invalid M4 reference");
        let mut cells = BTreeMap::new();
        let mut anchors = BTreeMap::new();
        for table in freeze["tables"].as_array().context("M4 tables missing")? {
            let family = table["family"].as_str().context("M4 family missing")?;
            if family == "slat" || (family == "geometry") != geometry_only {
                continue;
            }
            let table_name = table["source_table"]
                .as_str()
                .context("M4 table name missing")?;
            for c in table["cells"].as_array().context("M4 cells missing")? {
                let name = c["name"].as_str().context("M4 cell name missing")?;
                if name == "guided-texture-coordinate-identity"
                    || (family == "decoder-fixed" && name == "tex-fields")
                    || name.starts_with("normalization-")
                {
                    continue;
                }
                let key = id(table_name, name, c["key"].as_str());
                let mut anchor = c["anchor"].clone();
                if anchor.is_null() && c["sources"].is_object() && family != "stable-decisions" {
                    anchor = c["sources"][c["comparison_anchor"]
                        .as_str()
                        .context("comparison arm missing")?]
                    .clone();
                }
                if family == "geometry" && c["sources"].is_array() {
                    let name = if let Some(suffix) = name.strip_prefix("compaction-") {
                        suffix.to_owned()
                    } else if name == "head-strict-edge-sign" {
                        "f64.flags".into()
                    } else {
                        let (case, field) =
                            name.rsplit_once('-').context("analytic field missing")?;
                        format!("{case}.{field}")
                    };
                    anchor = serde_json::json!({"path":c["sources"][0], "key":name});
                }
                if !anchor.is_null() {
                    anchors.insert(key.clone(), anchor);
                }
                ensure!(cells.insert(key, c.clone()).is_none(), "duplicate M4 cell");
            }
        }
        if !geometry_only {
            for table in sibling["tables"]
                .as_array()
                .context("stage tables missing")?
            {
                let table_name = table["source_table"]
                    .as_str()
                    .context("stage table missing")?;
                for cell in table["cells"].as_array().context("stage cells missing")? {
                    let name = cell["name"].as_str().context("stage cell missing")?;
                    let key = id(table_name, name, None);
                    ensure!(cells.contains_key(&key), "unknown stable stage");
                    cells.insert(key, cell.clone());
                    let key = id(table_name, &format!("{name}-logits"), None);
                    cells.insert(
                        key.clone(),
                        serde_json::json!({
                            "tau":cell["numeric_tau"],
                            "frozen_gating_metrics":cell["numeric_gating_metrics"]
                        }),
                    );
                    anchors.insert(
                        key,
                        serde_json::json!({"path":cell["sources"]["fp16"],"key":"logits"}),
                    );
                    cells.insert(
                        id(table_name, &format!("{name}-own-mask-compaction"), None),
                        serde_json::json!({"tau":0}),
                    );
                }
            }
        }
        println!(
            "P1_M4A_FREEZE cells={} minimum_control_ratio={} unforced_topology=measurement reference_jaccard=0.5926020937353391",
            cells.len(),
            freeze["minimum_gated_control_ratio"]
        );
        Ok(Self {
            package: if geometry_only {
                "P1_M4A_GEOMETRY"
            } else {
                "P1_M4A_SHAPE"
            },
            cells,
            anchors,
            seen: BTreeSet::new(),
            defects: 0,
        })
    }
    fn exact_count(&mut self, key: CellId, tested: usize, mismatches: usize) -> Result<()> {
        ensure!(
            self.cells.contains_key(&key) && self.seen.insert(key.clone()),
            "unknown or repeated exact cell {key:?}"
        );
        ensure!(tested > 0, "empty exact support {key:?}");
        self.defects += usize::from(mismatches > 0);
        println!(
            "{}_EXACT {}",
            self.package,
            serde_json::json!({"table":key.0,"name":key.1,"tested":tested,"mismatches":mismatches,"result":if mismatches==0{"PASS"}else{"DEFECT"}})
        );
        Ok(())
    }
    fn new() -> Result<Self> {
        let path = env_path("FF_PIXAL_FREEZE")?;
        let bytes = std::fs::read(&path)?;
        ensure!(
            format!("{:x}", Sha256::digest(&bytes))
                == "c76d0ebf168e6177c9e443dbd608f63847dc412bfb5f6da3e0f01e0e7b1c7cd5",
            "M3 freeze integrity mismatch"
        );
        let freeze: Value = serde_json::from_slice(&bytes)?;
        ensure!(freeze["reference_valid"] == true, "invalid M3 freeze");
        let selected: BTreeSet<_> = freeze["split"]["M3b"]
            .as_array()
            .context("M3b split missing")?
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
        for table in freeze["tables"].as_array().context("tables missing")? {
            let name = table["source_table"]
                .as_str()
                .context("table name missing")?;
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
        for c in freeze["controls"].as_array().context("controls missing")? {
            let k = id(
                c["table"].as_str().unwrap(),
                c["name"].as_str().unwrap(),
                c["key"].as_str(),
            );
            if selected.contains(&k) {
                ensure!(c["valid"] == true, "invalid control");
                if let Some(ratios) = c["ratios"].as_object() {
                    for (m, v) in ratios {
                        if c["gating"][m] == true {
                            ensure!(v.as_f64().context("ratio missing")? >= 10.0, "weak control");
                        }
                    }
                }
                anchors.insert(k, c["anchor"].clone());
            }
        }
        ensure!(
            cells.len() == 41 && anchors.len() == 41,
            "M3b primary coverage mismatch"
        );
        let bytes = std::fs::read(env_path("FF_PIXAL_PREFIX_FREEZE")?)?;
        ensure!(
            format!("{:x}", Sha256::digest(&bytes))
                == "aeebbf22ae6031391f85e1be7dec572cf9dd2cae6ee44cf02ec0ecccba025d27",
            "prefix freeze integrity mismatch"
        );
        let prefix: Value = serde_json::from_slice(&bytes)?;
        ensure!(prefix["reference_valid"] == true, "invalid prefix freeze");
        for table in prefix["tables"]
            .as_array()
            .context("prefix tables missing")?
        {
            let case = table["case"].as_str().context("prefix case missing")?;
            ensure!(table["anchor"] == "r3math", "unexpected prefix anchor");
            for c in table["cells"].as_array().context("prefix cells missing")? {
                ensure!(c["reference_valid"] == true, "invalid prefix cell");
                let name = c["name"].as_str().context("prefix name missing")?;
                let (stage, key) = name.split_once('-').context("prefix stage/key missing")?;
                let k = id(case, name, None);
                let mut c = c.clone();
                c["frozen_gating_metrics"] = c["gating_metrics"].clone();
                if let Some(ratios) = c["ratios"].as_object() {
                    for (m, v) in ratios {
                        if c["gating_metrics"][m] == true {
                            ensure!(
                                v.as_f64().context("prefix ratio missing")? >= 10.0,
                                "weak prefix control"
                            );
                        }
                    }
                }
                cells.insert(k.clone(), c);
                anchors.insert(k,serde_json::json!({"path":fixture_reference("FF_PIXAL_PREFIX", case, "REFERENCE")?.join(format!("{stage}.safetensors")),"key":if key=="coordinates"{"coords"}else{key}}));
            }
        }
        ensure!(
            cells.len() == 101 && anchors.len() == 101,
            "M3b total coverage mismatch"
        );
        Ok(Self {
            package: "P1_M3B",
            cells,
            anchors,
            seen: BTreeSet::new(),
            defects: 0,
        })
    }
    fn anchor(&self, k: &CellId) -> Result<HostTensor> {
        let a = self.anchors.get(k).context("unknown gate cell")?;
        tensor(
            Path::new(a["path"].as_str().context("anchor path missing")?),
            a["key"].as_str().context("anchor key missing")?,
        )
    }
    fn score(&mut self, k: CellId, shape: &[usize], values: &[f64]) -> Result<()> {
        let reference = self.anchor(&k)?;
        self.score_against(k, shape, values, reference)
    }
    fn score_against(
        &mut self,
        k: CellId,
        shape: &[usize],
        values: &[f64],
        reference: HostTensor,
    ) -> Result<()> {
        ensure!(self.seen.insert(k.clone()), "duplicate score {k:?}");
        let c = &self.cells[&k];
        ensure!(
            shape == reference.shape && values.len() == reference.values.len(),
            "gate shape mismatch {k:?}"
        );
        ensure!(
            values.iter().all(|x| x.is_finite()),
            "nonfinite candidate {k:?}"
        );
        if let Some(taus) = c["tau"].as_object() {
            let result = metrics(values, &reference.values)?;
            for (name, tau) in taus {
                let tau = tau.as_f64().context("tau missing")?;
                let gating = c["frozen_gating_metrics"][name] == true;
                let defect = gating && result[name.as_str()] > tau;
                self.defects += usize::from(defect);
                println!(
                    "{}_METRIC {}",
                    self.package,
                    serde_json::json!({"table":k.0,"name":k.1,"key":k.2,"metric":name,"value":result[name.as_str()],"tau":tau,"gating":gating,"result":if defect{"DEFECT"}else{"PASS"}})
                );
            }
        } else {
            let (reference, values) = if k.1.ends_with("-coarse") {
                (pool(&reference.values, 64, 32), pool(values, 64, 32))
            } else {
                (reference.values, values.to_vec())
            };
            let margin = c["margin_tau"].as_f64();
            let quant = k.1.ends_with("stable-quantization");
            let mut stable = 0;
            let mut mismatches = 0;
            for (&a, &b) in reference.iter().zip(&values) {
                let valid = margin.is_none_or(|tau| {
                    if quant {
                        (a - (a.floor() + 0.5)).abs() > tau
                    } else {
                        a.abs() > tau
                    }
                });
                if valid {
                    stable += 1;
                    mismatches += usize::from(if quant {
                        a.round_ties_even() != b.round_ties_even()
                    } else if margin.is_some() {
                        (a > 0.0) != (b > 0.0)
                    } else {
                        a != b
                    });
                }
            }
            let gating = c["frozen_gating_metrics"]["exact"] == true;
            self.defects += usize::from(gating && mismatches > 0);
            println!(
                "{}_EXACT {}",
                self.package,
                serde_json::json!({"table":k.0,"name":k.1,"stable":stable,"mismatches":mismatches,"gating":gating})
            );
        }
        Ok(())
    }
    fn score_f32(&mut self, k: CellId, shape: &[usize], values: &[f32]) -> Result<()> {
        self.score(
            k,
            shape,
            &values.iter().map(|&x| x as f64).collect::<Vec<_>>(),
        )
    }
    fn finish(self) -> Result<()> {
        ensure!(
            self.seen.len() == self.cells.len(),
            "unscored decoder cells: {:?}",
            self.cells
                .keys()
                .filter(|k| !self.seen.contains(*k))
                .collect::<Vec<_>>()
        );
        println!(
            "{}_GATE {} cells={} defects={} timing=false eager=true",
            self.package,
            if self.defects == 0 { "PASS" } else { "DEFECT" },
            self.seen.len(),
            self.defects
        );
        ensure!(self.defects == 0, "decoder candidate defects");
        Ok(())
    }
}
fn pool(values: &[f64], side: usize, target: usize) -> Vec<f64> {
    let f = side / target;
    let mut out = vec![f64::NEG_INFINITY; target.pow(3)];
    for x in 0..side {
        for y in 0..side {
            for z in 0..side {
                let i = (x / f * target + y / f) * target + z / f;
                out[i] = out[i].max(values[(x * side + y) * side + z]);
            }
        }
    }
    out
}
fn decoder_coordinates(path: &Path, key: &str) -> Result<Vec<[i32; 4]>> {
    let t = tensor(path, key)?;
    ensure!(
        t.shape.len() == 2 && t.shape[1] == 4,
        "coordinate layout mismatch"
    );
    t.values
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| {
            ensure!(
                v.iter()
                    .all(|&x| x.fract() == 0.0 && x >= 0.0 && x <= i32::MAX as f64),
                "invalid coordinate"
            );
            Ok(v.map(|x| x as i32))
        })
        .collect()
}
fn host(d: &Device, x: &CudaSlice<f16>) -> Result<Vec<f32>> {
    Ok(d.stream
        .clone_dtoh(x)?
        .into_iter()
        .map(f16::to_f32)
        .collect())
}

fn dense_decoder_cells(g: &mut DecoderGate, model: &Path, runtime: &Path) -> Result<()> {
    let decoder = PixalDecoder::open(
        &Device::new(0)?,
        model,
        DecoderKind::Structure,
        runtime,
        4_000_000_000,
    )?;
    let mut first = None;
    for variant in ["single", "mv"] {
        for fixture in ["cottage", "robot_crab"] {
            for fixed in [false, true] {
                let arm = if fixed { "r2" } else { "r3math" };
                let path = env_path("FF_PIXAL_PREFIX_RECOVERED")?.join(format!(
                    "recovered/ss-{variant}-{arm}/{fixture}-flow.safetensors"
                ));
                let latent = f32_tensor(&path, "final")?;
                let logits = decoder.structure(&latent)?;
                let table = if fixed {
                    format!("floors-ss-fixed-{variant}-angular-r1.json")
                } else {
                    format!("floors-ss-{variant}.json")
                };
                let name = if fixed {
                    format!("{fixture}-decoder")
                } else {
                    fixture.into()
                };
                let key = id(&table, &name, if fixed { None } else { Some("logits") });
                if g.cells.contains_key(&key) {
                    g.score_f32(key, &[1, 1, 64, 64, 64], &logits)?;
                }
                let table = format!("floors-decisions-{variant}.json");
                let name = format!(
                    "{fixture}-{}-occupancy",
                    if fixed { "fixed-decoder" } else { "unforced" }
                );
                g.score_f32(id(&table, &name, None), &[1, 1, 64, 64, 64], &logits)?;
                if !fixed {
                    g.score_f32(
                        id(&table, &format!("{fixture}-unforced-coarse"), None),
                        &[1, 1, 64, 64, 64],
                        &logits,
                    )?;
                }
                let sites = PixalDecoder::structure_sites(&logits, 64, 32)?;
                let pooled = pool(
                    &logits.iter().map(|&x| x as f64).collect::<Vec<_>>(),
                    64,
                    32,
                );
                let expected: Vec<_> = pooled
                    .iter()
                    .enumerate()
                    .filter(|(_, value)| **value > 0.0)
                    .map(|(i, _)| {
                        [
                            0,
                            (i / 1024) as i32,
                            ((i / 32) % 32) as i32,
                            (i % 32) as i32,
                        ]
                    })
                    .collect();
                ensure!(
                    sites.coordinates() == expected,
                    "occupancy/maxpool/argwhere coordinate mismatch"
                );
                if first.is_none() {
                    first = Some((latent, logits));
                }
            }
        }
    }
    let (input, expected) = first.context("dense fixture missing")?;
    let device_input = decoder.device.stream.clone_htod(&input)?;
    ensure!(
        decoder.structure_device(device_input)? == expected,
        "device CHW decoder handoff differs from host entry"
    );
    ensure!(
        decoder.structure(&input)? == expected,
        "dense A-B-A isolation defect"
    );
    println!("P1_M3B_ISOLATION PASS dense_A_B_A_bit_exact=true");
    Ok(())
}
fn pointwise(g: &mut DecoderGate, decoder: &PixalDecoder) -> Result<()> {
    let d = &decoder.device;
    for (stage, c) in [1024usize, 512, 256, 128].into_iter().enumerate() {
        let n = 4099;
        let mut values = Vec::with_capacity(n * c);
        for row in 0..n {
            for channel in 0..c {
                let a = ((row * 7 + channel * 11) % 17) as f32 - 8.0;
                let b = ((row * 13 + channel * 5) % 19) as f32 - 9.0;
                let mut x = f16::from_f32(a / 32.0 + b / 64.0);
                if row == 0 {
                    x = f16::from_f32(0.25);
                } else if row == 1 {
                    x = f16::from_f32(0.25 + ((channel % 7) as f32 - 3.0) / 4096.0);
                } else if row == 2 {
                    x = f16::from_f32(x.to_f32() * 16.0);
                }
                values.push(x);
            }
        }
        let x = d.stream.clone_htod(&values)?;
        let norm = d.stream.alloc_zeros::<f16>(n * c)?;
        let name = format!("blocks.{stage}.0");
        decoder.norm16(Some(&format!("{name}.norm")), &x, &norm, n, c, 1e-6)?;
        g.score_f32(
            id(
                "floors-pointwise-published.json",
                &format!("shape-{c}-norm"),
                None,
            ),
            &[n, c],
            &host(d, &norm)?,
        )?;
        let mut wide = d.stream.alloc_zeros::<f16>(n * c * 4)?;
        let mut output = d.stream.alloc_zeros::<f16>(n * c)?;
        decoder.linear16(&format!("{name}.mlp.0"), &norm, &mut wide, [n, c, 4 * c])?;
        decoder.k.act(d, ptr(&wide, d), n, 4 * c, false)?;
        decoder.linear16(&format!("{name}.mlp.2"), &wide, &mut output, [n, 4 * c, c])?;
        let k = id(
            "floors-pointwise-published.json",
            &format!("shape-{c}-mlp_residual"),
            None,
        );
        if stage == 0 {
            let wrong = host(d, &output)?;
            let reference = g.anchor(&k)?;
            let separation = metrics(
                &wrong.iter().map(|&x| x as f64).collect::<Vec<_>>(),
                &reference.values,
            )?;
            for metric in ["max_abs", "rmse"] {
                let tau = g.cells[&k]["tau"][metric]
                    .as_f64()
                    .context("control tau missing")?;
                ensure!(
                    separation[metric] >= 10.0 * tau,
                    "MLP no-residual control weak"
                );
                println!(
                    "P1_M3B_CONTROL omitted_residual metric={metric} ratio={}",
                    separation[metric] / tau
                );
            }
        }
        decoder.k.add(d, &output, &x, &decoder.ones, [n, c])?;
        g.score_f32(k, &[n, c], &host(d, &output)?)?;
    }
    Ok(())
}
fn sparse_ops(g: &mut DecoderGate, decoder: &PixalDecoder) -> Result<()> {
    let d = &decoder.device;
    let sites = SparseSites::new(vec![[0, 0, 0, 0]])?;
    let conv = SparseConv::new(d, &sites, 1, 27 * 6)?;
    let v = f16::from_f32(1.0 + 1.0 / 1024.0);
    let bias = f16::from_f32(1.0 / 2048.0);
    let mut weights = vec![f16::ZERO; 27];
    weights[13] = v;
    let weights = d.stream.clone_htod(&weights)?;
    let bias_device = d.stream.clone_htod(&[bias])?;
    let input = d.stream.clone_htod(&[v])?;
    let mut output = d.stream.alloc_zeros::<f16>(1)?;
    conv.run(
        &decoder.blas,
        &input,
        dense(&weights, d, [1, 27])?,
        dense(&bias_device, d, [1])?,
        &mut output,
    )?;
    let one_round = f16::from_f32(v.to_f32() * v.to_f32() + bias.to_f32());
    let two_round = f16::from_f32(f16::from_f32(v.to_f32() * v.to_f32()).to_f32() + bias.to_f32());
    ensure!(
        one_round != two_round && d.stream.clone_dtoh(&output)? == [one_round],
        "sparse bias rounded twice"
    );
    println!(
        "P1_M3B_BIAS PASS single_round={} double_round_control={} bit_exact=true",
        one_round.to_f32(),
        two_round.to_f32()
    );
    drop(conv);

    for c2s in [false, true] {
        let path = if c2s {
            env_path("FF_PIXAL_SPARSE_C2S_OPERATOR")?
        } else {
            env_path("FF_PIXAL_SPARSE_CONV_OPERATOR")?
        };
        let sites = SparseSites::new(decoder_coordinates(&path, "coords")?)?;
        let n = sites.coordinates().len();
        let input = f32_tensor(&path, "features")?;
        let input: Vec<_> = input.into_iter().map(f16::from_f32).collect();
        let x = d.stream.clone_htod(&input)?;
        let co = if c2s { 4096 } else { 1024 };
        let live = n
            .checked_mul(co * size_of::<f16>())
            .context("sparse operator output overflow")?;
        let budget = d.workspace_budget(decoder.initial_free, decoder.initial_used, decoder.device_budget, live)?;
        let conv = SparseConv::new(d, &sites, 1024, budget)?;
        let mut y = d.stream.alloc_zeros::<f16>(n * co)?;
        decoder.sparse_conv(
            &conv,
            if c2s {
                "blocks.0.4.conv1"
            } else {
                "blocks.0.0.conv"
            },
            &x,
            &mut y,
            1024,
        )?;
        drop(conv);
        let table = if c2s {
            "floors-sparse-c2s-published-r2.json"
        } else {
            "floors-sparse-conv-published.json"
        };
        g.score_f32(id(table, "output", None), &[n, co], &host(d, &y)?)?;
        drop(y);
        if !c2s {
            continue;
        }
        let norm = d.stream.alloc_zeros::<f16>(n * 1024)?;
        decoder.norm16(Some("blocks.0.4.norm1"), &x, &norm, n, 1024, 1e-6)?;
        g.score_f32(id(table, "norm", None), &[n, 1024], &host(d, &norm)?)?;
        let mut sub = d.stream.alloc_zeros::<f16>(n * 8)?;
        decoder.linear16("blocks.0.4.to_subdiv", &x, &mut sub, [n, 1024, 8])?;
        let sub = host(d, &sub)?;
        g.score_f32(id(table, "subdivision", None), &[n, 8], &sub)?;
        g.score_f32(id(table, "stable_subdivision_sign", None), &[n, 8], &sub)?;
        let mut wide = d.stream.alloc_zeros::<f16>(n * 4096)?;
        let mut y = d.stream.alloc_zeros::<f16>(n * 1024)?;
        decoder.linear16("blocks.0.0.mlp.0", &norm, &mut wide, [n, 1024, 4096])?;
        decoder.k.act(d, ptr(&wide, d), n, 4096, false)?;
        decoder.linear16("blocks.0.0.mlp.2", &wide, &mut y, [n, 4096, 1024])?;
        decoder.k.add(d, &y, &x, &decoder.ones, [n, 1024])?;
        g.score_f32(id(table, "mlp_residual", None), &[n, 1024], &host(d, &y)?)?;
        drop(wide);
        drop(y);
        drop(norm);
        drop(x);
        let guide = f32_tensor(&path, "subdivision")?;
        let masks: Vec<_> = guide
            .as_chunks::<8>()
            .0
            .iter()
            .map(|v| v.map(|x| x > 0.0))
            .collect();
        let (children, pairs) = sites.subdivide(&masks, n * 8)?;
        let coords = children
            .coordinates()
            .as_flattened()
            .iter()
            .map(|&x| x as f64)
            .collect::<Vec<_>>();
        g.score(
            id(table, "channel_to_spatial", None),
            &[children.coordinates().len(), 4],
            &coords,
        )?;
        let common = f32_tensor(&path, "output")?
            .into_iter()
            .map(f16::from_f32)
            .collect::<Vec<_>>();
        let input = d.stream.clone_htod(&common)?;
        let pairs = d.stream.clone_htod(pairs.as_flattened())?;
        let features = d
            .stream
            .alloc_zeros::<f16>(children.coordinates().len() * 512)?;
        decoder.c2s(
            &input,
            &pairs,
            &features,
            [n, children.coordinates().len(), 512, 512],
            false,
        )?;
        ensure!(
            host(d, &features)? == f32_tensor(&path, "child_features")?,
            "C2S fixed-feature indexing defect"
        );
        println!(
            "P1_M3B_C2S PASS fixed_features_bit_exact=true rows={}",
            children.coordinates().len()
        );
    }
    Ok(())
}
fn decoder_transitions(g: &mut DecoderGate) -> Result<()> {
    for (fixture, resolution, capture) in [
        ("cottage", 1536, "FF_PIXAL_PIPELINE_COTTAGE_1536_REFERENCE"),
        (
            "robot_crab",
            1408,
            "FF_PIXAL_PIPELINE_ROBOT_CRAB_1408_REFERENCE",
        ),
        ("mv4", 1024, "FF_PIXAL_PIPELINE_MULTIVIEW_1024_REFERENCE"),
    ] {
        let base = env_path(capture)?;
        let sites = SparseSites::new(decoder_coordinates(
            &base.join("shape_slat_decoder.blocks.3.4-call0-fixed-input.safetensors"),
            "output.0.coords",
        )?)?;
        let scaled = sites.scaled_coordinates(512, resolution / 16)?;
        for suffix in ["quantization", "stable-quantization"] {
            g.score_f32(
                id(
                    "floors-transition-published.json",
                    &format!("{fixture}-{suffix}"),
                    None,
                ),
                &[scaled.len(), 3],
                scaled.as_flattened(),
            )?;
        }
        let result = sites.round_unique(512, resolution / 16)?;
        let expected = decoder_coordinates(
            &base.join("shape_slat-1-inputs.safetensors"),
            "noise.coords",
        )?;
        ensure!(
            result.coordinates() == expected,
            "cascade round/unique coordinate defect"
        );
        println!(
            "P1_M3B_TRANSITION PASS fixture={fixture} input_rows={} output_rows={} exact=true",
            sites.coordinates().len(),
            result.coordinates().len()
        );
    }
    Ok(())
}
fn prefix(
    g: &mut DecoderGate,
    decoder: &PixalDecoder,
    model: &Path,
    linked: Option<&[f32]>,
) -> Result<()> {
    let pipeline: Value = serde_json::from_slice(&std::fs::read(model.join("pipeline.json"))?)?;
    let norm = &pipeline["args"]["shape_slat_normalization"];
    let mean = norm["mean"].as_array().context("shape mean missing")?;
    let std = norm["std"].as_array().context("shape std missing")?;
    ensure!(
        mean.len() == 32 && std.len() == 32,
        "shape normalization width mismatch"
    );
    for (case, capture) in [
        ("cottage1024", "FF_PIXAL_PIPELINE_COTTAGE_1024_REFERENCE"),
        ("crab1024", "FF_PIXAL_PIPELINE_ROBOT_CRAB_1024_REFERENCE"),
        ("cottage1536", "FF_PIXAL_PIPELINE_COTTAGE_1536_REFERENCE"),
        ("crab1408", "FF_PIXAL_PIPELINE_ROBOT_CRAB_1408_REFERENCE"),
        ("mv41024", "FF_PIXAL_PIPELINE_MULTIVIEW_1024_REFERENCE"),
    ] {
        if linked.is_some() && case != "cottage1024" {
            continue;
        }
        let base = env_path(capture)?;
        let input = base.join("shape_slat-0-outputs.safetensors");
        let coords = decoder_coordinates(&input, "samples.coords")?;
        let mut latent = match linked {
            Some(values) => values.to_vec(),
            None => f32_tensor(&input, "samples.features")?,
        };
        for (i, x) in latent.iter_mut().enumerate() {
            *x = *x * std[i % 32].as_f64().context("invalid std")? as f32
                + mean[i % 32].as_f64().context("invalid mean")? as f32;
        }
        let mut guide_coords = Vec::new();
        let mut guide_logits = Vec::new();
        for (stage, block) in [4, 16, 8, 4].into_iter().enumerate() {
            let suffix = if case == "cottage1024" {
                "-fixed-input.safetensors"
            } else {
                "-call0-fixed-input.safetensors"
            };
            let path = base.join(format!("shape_slat_decoder.blocks.{stage}.{block}{suffix}"));
            guide_coords.push(decoder_coordinates(&path, "output.1.coords")?);
            guide_logits.push(f32_tensor(&path, "output.1.features")?);
        }
        let guides: Vec<_> = guide_coords
            .iter()
            .zip(&guide_logits)
            .map(|(coordinates, logits)| SubdivisionGuide {
                coordinates,
                logits,
            })
            .collect();
        decoder.shape_prefix(coords, &latent, &guides, |stage, out, sub| {
            if linked.is_some() {
                let anchor = g.anchor(&id(case, &format!("stage{stage}-features"), None))?;
                let values: Vec<_> = out.features.iter().map(|&x| x as f64).collect();
                let errors = metrics(&values, &anchor.values);
                let reference = g.anchor(&id(case, &format!("stage{stage}-coordinates"), None))?;
                let coordinates_equal = out.coordinates.as_flattened().iter().map(|&x| x as f64).eq(reference.values);
                println!("P1_M3B_LINKED_DIAGNOSTIC case={case} stage={stage} rows={} metrics={errors:?} coordinates_equal={coordinates_equal} recorded_guides=true", out.coordinates.len());
                return Ok(());
            }
            g.score_f32(
                id(case, &format!("stage{stage}-features"), None),
                &[out.coordinates.len(), out.channels],
                &out.features,
            )?;
            g.score_f32(
                id(case, &format!("stage{stage}-subdivision"), None),
                &[sub.len() / 8, 8],
                sub,
            )?;
            g.score(
                id(case, &format!("stage{stage}-coordinates"), None),
                &[out.coordinates.len(), 4],
                &out.coordinates
                    .as_flattened()
                    .iter()
                    .map(|&x| x as f64)
                    .collect::<Vec<_>>(),
            )?;
            println!(
                "P1_M3B_PREFIX_PROGRESS case={case} stage={stage} rows={} channels={}",
                out.coordinates.len(),
                out.channels
            );
            Ok(())
        })?;
    }
    Ok(())
}

fn linked_lr(model: &Path, runtime: &Path) -> Result<Vec<f32>> {
    let input = env_path("FF_PIXAL_PIPELINE_COTTAGE_1024_REFERENCE")?
        .join("shape_slat-0-inputs.safetensors");
    let points = coordinates(&tensor(&input, "noise.coords")?)?;
    let mut flow = Flow::open(
        &Device::new(0)?,
        &model.join("ckpts"),
        "slat_flow_img2shape_dit_1_3B_512_bf16",
        runtime,
        (&points, 32),
        &Rc::new(()),
        10_000_000_000,
    )?;
    let positive = flow.conditioning(
        &f32_tensor(&input, "cond.global")?,
        &f32_tensor(&input, "cond.proj.features")?,
        &coordinates(&tensor(&input, "cond.proj.coords")?)?,
    )?;
    let negative = flow.conditioning(
        &f32_tensor(&input, "neg_cond.global")?,
        &f32_tensor(&input, "neg_cond.proj.features")?,
        &coordinates(&tensor(&input, "neg_cond.proj.coords")?)?,
    )?;
    let noise = f32_tensor(&input, "noise.features")?;
    let latent = flow.sample(&noise, &positive, Some(&negative))?;
    let times = schedule(true, flow.steps);
    let forwards = flow.steps
        + times[..flow.steps]
            .iter()
            .filter(|t| (0.6..=1.0).contains(*t))
            .count();
    println!(
        "P1_M3B_LINKED_LR rows={} steps={} forwards={forwards} finite={} diagnostics_only=true",
        points.len(),
        flow.steps,
        latent.iter().all(|x| x.is_finite())
    );
    Ok(latent)
}

#[test]
#[ignore = "requires a CUDA GPU, published checkpoints, and the frozen Pixal3D captures"]
fn pixal3d_decoders_match_frozen_definition_gpu() -> Result<()> {
    let model = env_path("FF_PIXAL_MODEL")?;
    let runtime = env_path("FLYINGFISH_RUNTIME_DIR")?;
    let mut g = DecoderGate::new()?;
    dense_decoder_cells(&mut g, &model, &runtime)?;
    let decoder = PixalDecoder::open(
        &Device::new(0)?,
        &model,
        DecoderKind::Shape,
        &runtime,
        10_000_000_000,
    )?;
    pointwise(&mut g, &decoder)?;
    sparse_ops(&mut g, &decoder)?;
    decoder_transitions(&mut g)?;
    prefix(&mut g, &decoder, &model, None)?;
    drop(decoder);
    let latent = linked_lr(&model, &runtime)?;
    let decoder = PixalDecoder::open(
        &Device::new(0)?,
        &model,
        DecoderKind::Shape,
        &runtime,
        10_000_000_000,
    )?;
    prefix(&mut g, &decoder, &model, Some(&latent))?;
    g.finish()
}

#[test]
fn structure_sites_keep_xyz_order() -> Result<()> {
    let mut logits = vec![-1.0; 8usize.pow(3)];
    logits[(8 + 3) * 8 + 6] = 1.0;
    logits[(5 * 8 + 7) * 8] = 2.0;
    let expected = vec![[0, 0, 1, 3], [0, 2, 3, 0]];
    let sites = PixalDecoder::structure_sites(&logits, 8, 4)?;
    assert_eq!(sites.coordinates(), expected);
    let swapped: Vec<_> = sites
        .coordinates()
        .iter()
        .map(|p| [p[0], p[3], p[2], p[1]])
        .collect();
    assert_eq!(swapped.len(), expected.len());
    assert_ne!(swapped, expected);
    let line = SparseSites::new((0..512).map(|x| [0, x, 0, 0]).collect())?;
    assert_eq!(line.round_unique(512, 96)?.coordinates().len(), 96);
    let (resolution, sites) = PixalDecoder::cascade_grid(&line, 1536, 96)?;
    assert_eq!((resolution, sites.coordinates().len()), (1408, 88));
    let (resolution, sites) = PixalDecoder::cascade_grid(&line, 1536, 88)?;
    assert_eq!((resolution, sites.coordinates().len()), (1280, 80));
    let (resolution, sites) = PixalDecoder::cascade_grid(&line, 1536, 1)?;
    assert_eq!((resolution, sites.coordinates().len()), (1024, 64));
    Ok(())
}

fn geometry_compaction(g: &mut DecoderGate, d: &Device, input: &Path) -> Result<()> {
    let sites = SparseSites::new(decoder_coordinates(input, "coords")?)?;
    let logits = f32_tensor(input, "logits")?;
    let masks: Vec<_> = logits
        .as_chunks::<8>()
        .0
        .iter()
        .map(|v| v.map(|x| x > 0.0))
        .collect();
    let (children, pairs) = sites.subdivide(&masks, sites.coordinates().len() * 8)?;
    g.score(
        id("m4-geometry-exact", "compaction-coords", None),
        &[children.coordinates().len(), 4],
        &children
            .coordinates()
            .as_flattened()
            .iter()
            .map(|&x| x as f64)
            .collect::<Vec<_>>(),
    )?;
    for (name, key) in [
        ("compaction-offsets", "counts"),
        ("compaction-capacity_prefix", "capacity_counts"),
    ] {
        let values: Vec<u64> = tensor(input, key)?
            .values
            .into_iter()
            .map(|x| x as u64)
            .collect();
        let counts = d.stream.clone_htod(&values)?;
        let prefix = super::super::sparse::exclusive_scan(d, &counts)?;
        let actual = d.stream.clone_dtoh(&prefix)?;
        g.score(
            id("m4-geometry-exact", name, None),
            &[actual.len()],
            &actual.iter().map(|&x| x as f64).collect::<Vec<_>>(),
        )?;
        if key == "capacity_counts" {
            ensure!(
                actual.last().copied().unwrap() > u32::MAX as u64,
                "wide-scan discriminator lost"
            );
        }
    }
    let rows = sites.coordinates().len();
    let values: Vec<_> = (0..rows * 128)
        .flat_map(|i| {
            let bits = ((((i * 29 + 7) % 251) as f32 - 125.0) / 127.0).to_bits();
            [
                f16::from_bits(bits as u16),
                f16::from_bits((bits >> 16) as u16),
            ]
        })
        .collect();
    let x = d.stream.clone_htod(&values)?;
    let pairs = d.stream.clone_htod(pairs.as_flattened())?;
    let y = d
        .stream
        .alloc_zeros::<f16>(children.coordinates().len() * 32)?;
    let module = cubin::module(&d.ctx, "vision_ops")?;
    unsafe {
        d.stream
            .launch_builder(&module.load_function("channel_to_spatial_f16")?)
            .arg(&x)
            .arg(&pairs)
            .arg(&y)
            .arg(&(rows as u32))
            .arg(&(children.coordinates().len() as u32))
            .arg(&32u32)
            .arg(&32u32)
            .arg(&0i32)
            .launch(flat(y.len()))?;
    }
    // Two adjacent F16 payloads preserve every bit of each F32 indexing fixture.
    let raw = d.stream.clone_dtoh(&y)?;
    let actual: Vec<f32> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|v| f32::from_bits(v[0].to_bits() as u32 | ((v[1].to_bits() as u32) << 16)))
        .collect();
    g.score_f32(
        id("m4-geometry-exact", "compaction-features", None),
        &[children.coordinates().len(), 16],
        &actual,
    )?;
    let swapped = tensor(input, "wrong_axis_coords")?;
    ensure!(
        swapped.values
            != children
                .coordinates()
                .as_flattened()
                .iter()
                .map(|&x| x as f64)
                .collect::<Vec<_>>(),
        "axis control vanished"
    );
    Ok(())
}

fn geometry_heads(g: &mut DecoderGate, d: &Device, input: &Path) -> Result<()> {
    let fields = f32_tensor(input, "head_fields")?;
    let rows = fields.len() / 7;
    let values = d.stream.clone_htod(&fields)?;
    let dual = d.stream.alloc_zeros::<f32>(rows * 3)?;
    let flags = d.stream.alloc_zeros::<u8>(rows * 3)?;
    let weights = d.stream.alloc_zeros::<f32>(rows)?;
    let module = cubin::module(&d.ctx, "vision_ops")?;
    unsafe {
        d.stream
            .launch_builder(&module.load_function("dual_grid_head_f32")?)
            .arg(&values)
            .arg(&(rows as u32))
            .arg(&dual)
            .arg(&flags)
            .arg(&weights)
            .launch(flat(rows))?;
        d.stream
            .launch_builder(&module.load_function("activation_f32")?)
            .arg(&weights)
            .arg(&weights)
            .arg(&(rows as u32))
            .arg(&1u32)
            .arg(&3i32)
            .launch(flat(rows))?;
    }
    let host_dual = d.stream.clone_dtoh(&dual)?;
    g.score_f32(
        id("m4-geometry-pointwise", "head-dual", None),
        &[rows, 3],
        &host_dual,
    )?;
    g.score_f32(
        id("m4-geometry-pointwise", "head-weight", None),
        &[rows, 1],
        &d.stream.clone_dtoh(&weights)?,
    )?;
    g.score(
        id("m4-geometry-exact", "head-strict-edge-sign", None),
        &[rows, 3],
        &d.stream
            .clone_dtoh(&flags)?
            .iter()
            .map(|&x| x as f64)
            .collect::<Vec<_>>(),
    )?;
    let all_coords = decoder_coordinates(input, "coords")?;
    let coordinates = d.stream.clone_htod(all_coords[..rows].as_flattened())?;
    for resolution in [64u32, 1024, 1152, 1280, 1408, 1536] {
        let vertices = d.stream.clone_htod(&host_dual)?;
        unsafe {
            d.stream
                .launch_builder(&module.load_function("sparse_grid_world_f32")?)
                .arg(&coordinates)
                .arg(&vertices)
                .arg(&(rows as u32))
                .arg(&resolution)
                .arg(&-0.5f32)
                .launch(flat(rows * 3))?;
        }
        let name = if resolution == 64 {
            "head-world".to_owned()
        } else {
            format!("head-world{resolution}")
        };
        g.score_f32(
            id("m4-geometry-pointwise", &name, None),
            &[rows, 3],
            &d.stream.clone_dtoh(&vertices)?,
        )?;
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA and frozen geometry fixtures"]
fn sparse_geometry_matches_frozen_definition_gpu() -> Result<()> {
    let mut g = DecoderGate::surface(true)?;
    let input = env_path("FF_PIXAL_TOPOLOGY")?;
    let d = Device::new(0)?;
    let (free, _) = d.ctx.mem_get_info()?;
    let used = d.memory_used()?;
    geometry_compaction(&mut g, &d, &input)?;
    geometry_heads(&mut g, &d, &input)?;
    for axis in 0..3 {
        for resolution in [8u32, 16] {
            for case in [
                "disconnected",
                "open_boundary",
                "tie",
                "positive_split",
                "negative_split",
                "degenerate",
            ] {
                let name = format!("axis{axis}-grid{resolution}-{case}");
                let vertex_key = id("m4-geometry-exact", &format!("{name}-vertices"), None);
                let path = PathBuf::from(
                    g.anchors[&vertex_key]["path"]
                        .as_str()
                        .context("analytic source missing")?,
                );
                let c = tensor(&path, &format!("{name}.coords"))?;
                let coordinates = c
                    .values
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|v| [0, v[0] as i32, v[1] as i32, v[2] as i32])
                    .collect();
                let sites = SparseSites::new(coordinates)?;
                let dual = d
                    .stream
                    .clone_htod(&f32_tensor(&path, &format!("{name}.dual"))?)?;
                let weights = d
                    .stream
                    .clone_htod(&f32_tensor(&path, &format!("{name}.weights"))?)?;
                let flags = tensor(&path, &format!("{name}.flags"))?
                    .values
                    .into_iter()
                    .map(|x| x as u8)
                    .collect::<Vec<_>>();
                let flags = d.stream.clone_htod(&flags)?;
                let mesh = super::super::sparse::mesh_from_dual(
                    &d,
                    sites,
                    dual,
                    flags,
                    weights,
                    resolution,
                    [free, used, free],
                )?;
                g.score_f32(vertex_key, &[mesh.vertices.len() / 3, 3], &mesh.vertices)?;
                g.score(
                    id("m4-geometry-exact", &format!("{name}-faces"), None),
                    &[mesh.faces.len() / 3, 3],
                    &mesh.faces.iter().map(|&x| x as f64).collect::<Vec<_>>(),
                )?;
                if case != "degenerate" {
                    ensure!(
                        mesh.faces.iter().map(|&x| x as f64).collect::<Vec<_>>()
                            != tensor(&path, &format!("{name}.wrong_winding"))?.values,
                        "winding control vanished"
                    );
                }
            }
        }
    }
    let counts: Vec<u64> = (0..1_048_589)
        .map(|i| ((i * 7) % 1031) as u64 + if i % 4099 == 0 { 1u64 << 32 } else { 0 })
        .collect();
    let mut expected = Vec::with_capacity(counts.len() + 1);
    expected.push(0u64);
    for &v in &counts {
        expected.push(
            expected
                .last()
                .unwrap()
                .checked_add(v)
                .context("CPU prefix overflow")?,
        );
    }
    let prefix = super::super::sparse::exclusive_scan(&d, &d.stream.clone_htod(&counts)?)?;
    let actual = d.stream.clone_dtoh(&prefix)?;
    ensure!(actual == expected, "hierarchical wide prefix defect");
    ensure!(
        actual.iter().any(|&x| x != x as u32 as u64),
        "32-bit prefix control vanished"
    );
    println!(
        "P1_M4A_SCAN PASS elements={} levels=3 exact=true u32_control=true",
        counts.len()
    );
    let sites = SparseSites::new(vec![
        [0, 0, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 1, 0],
        [0, 0, 1, 1],
        [1, 0, 0, 0],
        [1, 0, 0, 1],
        [1, 0, 1, 0],
    ])?;
    let mut flags = vec![0u8; 21];
    flags[0] = 1;
    flags[12] = 1;
    let mesh = super::super::sparse::mesh_from_dual(
        &d,
        sites,
        d.stream.clone_htod(&[0.5f32; 21])?,
        d.stream.clone_htod(&flags)?,
        d.stream.clone_htod(&[1f32; 7])?,
        8,
        [free, used, free],
    )?;
    ensure!(
        mesh.faces == [0, 1, 2, 2, 1, 3],
        "cross-batch edge lookup defect"
    );
    let sites = SparseSites::new(vec![[0, 0, 0, 0]])?;
    let mesh = super::super::sparse::mesh_from_dual(
        &d,
        sites,
        d.stream.clone_htod(&[0.5f32; 3])?,
        d.stream.clone_htod(&[0u8; 3])?,
        d.stream.clone_htod(&[1f32])?,
        8,
        [free, used, free],
    )?;
    ensure!(
        mesh.faces.is_empty() && mesh.vertices.len() == 3,
        "empty edge set defect"
    );
    println!("P1_M4A_MESH_BOUNDARY PASS batch_isolation=true missing_corner=true empty_edges=true");
    g.finish()
}

fn surface_signs(
    g: &mut DecoderGate,
    case: &str,
    name: &str,
    values: &[f32],
    reference: &[f64],
) -> Result<()> {
    let key = id(&format!("m4-decisions-{case}.json"), name, None);
    let cell = &g.cells[&key];
    let margin = cell["margin_tau"].as_f64().context("sign margin missing")?;
    ensure!(values.len() == reference.len(), "sign extent mismatch");
    let mut selected = 0;
    let mut mismatches = 0;
    for (&value, &anchor) in values.iter().zip(reference) {
        ensure!(value.is_finite(), "nonfinite sign input");
        if anchor.abs() > margin {
            selected += 1;
            mismatches += usize::from((value > 0.0) != (anchor > 0.0));
        }
    }
    ensure!(
        Some(selected as u64) == cell["stable"].as_u64(),
        "frozen sign support mismatch"
    );
    g.exact_count(key, selected, mismatches)
}

fn surface_count(case: &str, phase: &str, plan: [usize; 3], rows: [usize; 2]) -> Result<()> {
    let [stage, parent_bytes, child_bytes] = plan;
    let channels = 1024 >> stage;
    let [parent, child] = rows;
    let parent_map = parent * 27 * size_of::<i32>();
    let child_map = child * 27 * size_of::<i32>();
    let parent_columns = parent_bytes
        .checked_sub(parent_map)
        .context("parent map bound")?;
    let child_columns = child_bytes
        .checked_sub(child_map)
        .context("child map bound")?;
    let parent_tile = parent_columns / (27 * channels * size_of::<f16>());
    let child_tile = child_columns / (27 * (channels / 2) * size_of::<f16>());
    ensure!(parent_tile > 0 && child_tile > 0, "empty gather tile");
    let calls =
        ([4, 16, 8, 4][stage] + 1) * parent.div_ceil(parent_tile) + child.div_ceil(child_tile);
    let texture = phase.starts_with("texture-");
    println!(
        "{}_COUNT {}",
        if texture { "P1_M4B" } else { "P1_M4A" },
        serde_json::json!({"case":case,"phase":phase,"stage":stage,"parent_rows":parent,"child_rows":child,"channels":channels,"parent_map_bytes":parent_map,"child_map_bytes":child_map,"parent_columns_bytes":parent_columns,"child_columns_bytes":child_columns,"parent_tile_rows":parent_tile,"child_tile_rows":child_tile,"gather_launches":calls,"bias_launches":calls,"gemm_dispatches":calls,"subdivision_d2h_bytes":if texture{0}else{parent*8*size_of::<f16>()},"child_pair_h2d_bytes":child*2*size_of::<u32>()})
    );
    Ok(())
}

fn surface_fixed(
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
    let path = base.join("result.safetensors");
    let coordinates = decoder_coordinates(&path, "result.1.0.coords")?;
    let latent = f32_tensor(&path, "result.1.0.features")?;
    let topology = base.join("raw-geometry-material.safetensors");
    let mut guide_coords = Vec::new();
    let mut guide_logits = Vec::new();
    for stage in 0..4 {
        guide_coords.push(decoder_coordinates(
            &topology,
            &format!("subdivisions.{stage}.coords"),
        )?);
        guide_logits.push(f32_tensor(
            &topology,
            &format!("subdivisions.{stage}.features"),
        )?);
    }
    let guides: Vec<_> = guide_coords
        .iter()
        .zip(&guide_logits)
        .map(|(coordinates, logits)| SubdivisionGuide {
            coordinates,
            logits,
        })
        .collect();
    let (sites, features) = decoder.sparse_decode(
        coordinates,
        &latent,
        &guides,
        |plan @ [stage, _, _], (parents, sub), (next, _)| {
            surface_count(
                case,
                "fixed",
                plan,
                [parents.coordinates().len(), next.coordinates().len()],
            )?;
            let key = id(table, &format!("shape-subdivision{stage}"), None);
            g.score_f32(key.clone(), &[sub.len() / 8, 8], sub)?;
            let anchor = g.anchor(&key)?;
            surface_signs(g, case, &format!("subdivision{stage}"), sub, &anchor.values)?;
            println!(
                "P1_M4A_FIXED_PROGRESS case={case} stage={stage} rows={}",
                next.coordinates().len()
            );
            Ok(())
        },
    )?;
    let output = decoder.output_head(&sites, features)?;
    let fields = decoder.device.stream.clone_dtoh(&output)?;
    let expected = decoder_coordinates(
        &base.join("shape_slat_decoder-fields.safetensors"),
        "output.coords",
    )?;
    ensure!(
        sites.coordinates() == expected,
        "forced shape coordinate identity mismatch"
    );
    let key = id(table, "shape-fields", None);
    g.score_f32(key.clone(), &[sites.coordinates().len(), 7], &fields)?;
    let anchor = g.anchor(&key)?;
    let reference: Vec<_> = anchor
        .values
        .as_chunks::<7>()
        .0
        .iter()
        .flat_map(|v| v[3..6].iter().copied())
        .collect();
    let candidate: Vec<_> = fields
        .as_chunks::<7>()
        .0
        .iter()
        .flat_map(|v| v[3..6].iter().copied())
        .collect();
    surface_signs(g, case, "edges", &candidate, &reference)?;
    println!(
        "P1_M4A_FIXED_COMPLETE case={case} rows={} sparse_convolutions=40",
        sites.coordinates().len()
    );
    Ok(())
}

fn surface_selection(cell: &Value) -> Result<(Vec<[i32; 4]>, HostTensor, HostTensor)> {
    let path = Path::new(
        cell["selection_fixture"]
            .as_str()
            .context("selection path missing")?,
    );
    let bytes = std::fs::read(path)?;
    ensure!(
        format!("{:x}", Sha256::digest(&bytes))
            == cell["selection_fixture_sha256"]
                .as_str()
                .context("selection digest missing")?,
        "selection integrity mismatch"
    );
    drop(bytes);
    let coordinates = decoder_coordinates(path, "coords")?;
    let selected = tensor(path, "selected")?;
    let signs = tensor(path, "signs")?;
    ensure!(
        selected.shape == [coordinates.len(), 8] && signs.shape == selected.shape,
        "invalid selection layout"
    );
    let tested = selected.values.iter().filter(|&&v| v != 0.0).count();
    ensure!(
        tested > 0
            && selected
                .values
                .as_chunks::<8>()
                .0
                .iter()
                .all(|row| row.iter().any(|&v| v != 0.0))
            && cell["selected_decisions"].as_u64() == Some(tested as u64)
            && cell["selected_parents"].as_u64() == Some(coordinates.len() as u64)
            && cell["common_parents"]
                .as_u64()
                .is_some_and(|n| n >= coordinates.len() as u64),
        "stable support changed"
    );
    Ok((coordinates, selected, signs))
}

fn surface_stable(
    g: &mut DecoderGate,
    case: &str,
    phase: &str,
    level: usize,
    parents: &SparseSites,
    logits: &[f32],
    gating: bool,
) -> Result<()> {
    let key = id(
        &format!("m4-stable-decisions-{case}"),
        &format!("{phase}-stage{level}"),
        None,
    );
    let (coordinates, selected, signs) = surface_selection(&g.cells[&key])?;
    let mut tested = 0;
    let mut mismatches = 0;
    let mut missing = 0;
    for (i, &point) in coordinates.iter().enumerate() {
        let row = parents.row(point);
        missing += usize::from(row.is_none());
        for bit in 0..8 {
            if selected.values[i * 8 + bit] != 0.0 {
                tested += 1;
                let mismatch = row.is_none_or(|row| {
                    (logits[row as usize * 8 + bit] > 0.0) != (signs.values[i * 8 + bit] != 0.0)
                });
                if mismatch && mismatches < 4 {
                    println!(
                        "P1_M4A_STABLE_DETAIL {}",
                        serde_json::json!({"case":case,"phase":phase,"level":level,"parent":point,"bit":bit,"candidate":row.map(|r| logits[r as usize * 8 + bit]),"expected_positive":signs.values[i * 8 + bit] != 0.0})
                    );
                }
                mismatches += usize::from(mismatch);
            }
        }
    }
    println!(
        "P1_M4A_STABLE_SUPPORT case={case} phase={phase} level={level} parents={} missing={missing}",
        coordinates.len()
    );
    if gating {
        g.exact_count(key, tested, mismatches)
    } else {
        println!(
            "P1_M4A_GENERATED_STABLE_MEASUREMENT case={case} phase={phase} level={level} tested={tested} mismatches={mismatches} gating=false"
        );
        Ok(())
    }
}

fn surface_own(
    g: &mut DecoderGate,
    table: &str,
    phase: &str,
    level: usize,
    parents: &SparseSites,
    logits: &[f32],
    children: &SparseSites,
) -> Result<()> {
    let mut row = 0;
    let mut mismatches = 0;
    for (&parent, values) in parents.coordinates().iter().zip(logits.as_chunks::<8>().0) {
        for (bit, &value) in values.iter().enumerate() {
            if value > 0.0 {
                let expected = [
                    parent[0],
                    parent[1] * 2 + (bit as i32 & 1),
                    parent[2] * 2 + ((bit as i32 >> 1) & 1),
                    parent[3] * 2 + ((bit as i32 >> 2) & 1),
                ];
                mismatches += usize::from(children.coordinates().get(row) != Some(&expected));
                row += 1;
            }
        }
    }
    mismatches += children.coordinates().len().abs_diff(row);
    g.exact_count(
        id(
            table,
            &format!("{phase}-stage{level}-own-mask-compaction"),
            None,
        ),
        row.max(children.coordinates().len()),
        mismatches,
    )
}

fn surface_divergence(
    label: [&str; 2],
    level: usize,
    parents: &SparseSites,
    logits: &[f32],
    path: &Path,
) -> Result<()> {
    let [case, phase] = label;
    let coordinates = decoder_coordinates(path, "subdivision.coords")?;
    let reference = f32_tensor(path, "subdivision.features")?;
    ensure!(
        reference.len() == coordinates.len() * 8,
        "reference subdivision extent mismatch"
    );
    let mut flips = 0;
    let mut missing = 0;
    let mut got = Vec::new();
    let mut want = Vec::new();
    for (point, values) in coordinates.iter().zip(reference.as_chunks::<8>().0) {
        let Some(row) = parents.row(*point) else {
            missing += 1;
            continue;
        };
        for (bit, &expected) in values.iter().enumerate() {
            let actual = logits[row as usize * 8 + bit];
            got.push(actual);
            want.push(expected);
            if (actual > 0.0) != (expected > 0.0) {
                if flips < 4 {
                    println!(
                        "P1_M4A_BRANCH_DETAIL {}",
                        serde_json::json!({"case":case,"phase":phase,"level":level,"parent":point,"bit":bit,"candidate":actual,"r0a":expected,"gating":false})
                    );
                }
                flips += 1;
            }
        }
    }
    let maximum = if got.is_empty() {
        0.0
    } else {
        crate::verify::max_abs_rmse(
            &format!("pixal3d.branch.{case}.{phase}.l{level}"),
            &got,
            &want,
        )?
        .0
    };
    println!(
        "P1_M4A_BRANCH_MEASUREMENT {}",
        serde_json::json!({"case":case,"phase":phase,"level":level,"r0a_parents":coordinates.len(),"missing_parents":missing,"common_parent_max_abs":maximum,"sign_flips":flips,"gating":false})
    );
    Ok(())
}

fn surface_forced(g: &mut DecoderGate, decoder: &PixalDecoder, case: &str) -> Result<()> {
    let table = format!("m4-stable-decisions-{case}");
    let d = &decoder.device;
    for phase in ["LR", "HR"] {
        for (level, blocks) in [4, 16, 8, 4].into_iter().enumerate() {
            let name = format!("{phase}-stage{level}");
            let cell = &g.cells[&id(&table, &name, None)];
            let path = Path::new(
                cell["forced_common_input"]["path"]
                    .as_str()
                    .context("stage input missing")?,
            );
            let parents = SparseSites::new(decoder_coordinates(path, "coords")?)?;
            let anchor_path = Path::new(
                cell["sources"]["fp16"]
                    .as_str()
                    .context("stage anchor missing")?,
            );
            ensure!(
                decoder_coordinates(anchor_path, "coords")? == parents.coordinates(),
                "stage anchor row identity mismatch"
            );
            let host = tensor(path, "features")?;
            let n = parents.coordinates().len();
            let channels = 1024 >> level;
            ensure!(
                host.shape == [n, channels] && host.values.iter().all(|x| x.is_finite()),
                "stage input layout or finite check failed"
            );
            let input: Vec<_> = host.values.iter().map(|&x| f16::from_f64(x)).collect();
            drop(host);
            let x = d.stream.clone_htod(&input)?;
            drop(input);
            let budget = d.workspace_budget(
                decoder.initial_free,
                decoder.initial_used,
                decoder.device_budget,
                n * channels * 14,
            )?;
            let conv = SparseConv::new(d, &parents, channels, budget)?;
            let parent_bytes = conv.workspace_bytes();
            let x = decoder.next_blocks(level, &conv, x, channels, blocks)?;
            let (children, features, logits, child_conv) =
                decoder.up_stage(level, &parents, x, conv, None)?;
            surface_count(
                case,
                &format!("forced-{phase}"),
                [level, parent_bytes, child_conv.workspace_bytes()],
                [n, children.coordinates().len()],
            )?;
            g.score_f32(
                id(&table, &format!("{name}-logits"), None),
                &[n, 8],
                &logits,
            )?;
            surface_stable(g, case, phase, level, &parents, &logits, true)?;
            surface_own(g, &table, phase, level, &parents, &logits, &children)?;
            drop(features);
        }
    }
    Ok(())
}

fn surface_generated(
    g: &mut DecoderGate,
    decoder: &PixalDecoder,
    model: &Path,
    case: (&str, &str, u32),
) -> Result<()> {
    let (case, core, requested) = case;
    let base = fixture_reference("FF_PIXAL_SURFACE", core, "REFERENCE")?;
    let metadata: Value = serde_json::from_slice(&std::fs::read(base.join("metadata.json"))?)?;
    let resolution = metadata["trace"]
        .as_array()
        .context("capture trace missing")?
        .iter()
        .find(|v| v["stage"] == "decode")
        .context("decode stage missing")?["actual_resolution"]
        .as_u64()
        .context("actual grid missing")? as u32;
    let config: Value = serde_json::from_slice(&std::fs::read(model.join("pipeline.json"))?)?;
    let norm = &config["args"]["shape_slat_normalization"];
    let mean: Vec<f32> = norm["mean"]
        .as_array()
        .context("shape mean missing")?
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect();
    let std: Vec<f32> = norm["std"]
        .as_array()
        .context("shape std missing")?
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect();
    let d = &decoder.device;
    for (call, phase) in ["LR", "HR"].into_iter().enumerate() {
        let input = base.join(format!("shape_slat-{call}-outputs.safetensors"));
        let coords = decoder_coordinates(&input, "samples.coords")?;
        let mut latent = d
            .stream
            .clone_htod(&f32_tensor(&input, "samples.features")?)?;
        channel_transform(d, &decoder.pixal_ops, &mut latent, [&mean, &std], false)?;
        let physical = d.stream.clone_dtoh(&latent)?;
        drop(latent);
        let (sites, features) = decoder.sparse_decode(coords, &physical, &[], |plan @ [level, _, _], (parents, logits), (next, _)| {
            surface_count(case, phase, plan, [parents.coordinates().len(), next.coordinates().len()])?;
            surface_stable(g, case, phase, level, parents, logits, false)?;
            surface_own(g, &format!("m4-own-branch-contract-{core}"), phase, level, parents, logits, next)?;
            let reference = base.join(format!("shape_slat_decoder.blocks.{level}.{}-call{call}-topology.safetensors", [4,16,8,4][level]));
            surface_divergence([case, phase], level, parents, logits, &reference)?;
            let reference = decoder_coordinates(&reference, "child_coords")?;
            let common = reference.iter().filter(|&&p| next.row(p).is_some()).count();
            let union = reference.len() + next.coordinates().len() - common;
            let disagreement = 1.0 - common as f64 / union as f64;
            println!("P1_M4A_COORDINATE_MEASUREMENT case={case} phase={phase} level={level} candidate_rows={} reference_rows={} jaccard_disagreement={disagreement} gating=false input=recorded_flow_output reference_pair_cottage1024=0.5926020937353391", next.coordinates().len(), reference.len());
            Ok(())
        })?;
        if phase == "LR" {
            drop(features);
            let (actual, quantized) = PixalDecoder::cascade_grid(&sites, requested, 49152)?;
            println!(
                "P1_M4A_CASCADE_MEASUREMENT case={case} requested={requested} actual={actual} rows={} recorded_actual={resolution} gating=false",
                quantized.coordinates().len()
            );
        } else {
            let fields = decoder.output_head(&sites, features)?;
            let mesh = super::super::sparse::dual_grid_mesh(
                d,
                sites,
                fields,
                resolution,
                [decoder.initial_free, decoder.initial_used, decoder.device_budget],
            )?;
            println!(
                "P1_M4A_RAW_MESH_MEASUREMENT case={case} actual_grid={resolution} vertices={} triangles={} gating=false scope=generated_decoder_on_recorded_flow",
                mesh.vertices.len() / 3,
                mesh.faces.len() / 3
            );
            ensure!(
                mesh.vertices.iter().all(|x| x.is_finite()),
                "nonfinite generated raw mesh"
            );
            ensure!(
                mesh.faces
                    .iter()
                    .all(|&x| x >= 0 && (x as usize) < mesh.vertices.len() / 3),
                "raw mesh index outside vertices"
            );
        }
    }
    Ok(())
}

fn surface_normalization(g: &mut DecoderGate, model: &Path) -> Result<()> {
    let config: Value = serde_json::from_slice(&std::fs::read(model.join("pipeline.json"))?)?;
    let d = Device::new(0)?;
    let ops = PixalOps::load(&d)?;
    for (fixture, capture) in [
        ("cottage", "FF_PIXAL_PIPELINE_COTTAGE_1536_REFERENCE"),
        ("robot_crab", "FF_PIXAL_PIPELINE_ROBOT_CRAB_1408_REFERENCE"),
        ("mv4", "FF_PIXAL_PIPELINE_MULTIVIEW_1024_REFERENCE"),
    ] {
        for (kind, stage) in [("shape", "shape_slat-1"), ("tex", "tex_slat-0")] {
            let norm = &config["args"][format!("{kind}_slat_normalization")];
            let mean: Vec<_> = norm["mean"]
                .as_array()
                .context("normalization mean missing")?
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            let std: Vec<_> = norm["std"]
                .as_array()
                .context("normalization scale missing")?
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            let input = env_path(capture)?.join(format!("{stage}-outputs.safetensors"));
            let host = tensor(&input, "samples.features")?;
            let mut values = d
                .stream
                .clone_htod(&host.values.iter().map(|&x| x as f32).collect::<Vec<_>>())?;
            channel_transform(&d, &ops, &mut values, [&mean, &std], false)?;
            g.score_f32(
                id(
                    "floors-transition-published.json",
                    &format!("{fixture}-{kind}"),
                    None,
                ),
                &host.shape,
                &d.stream.clone_dtoh(&values)?,
            )?;
        }
    }
    Ok(())
}

fn canonical_quad(faces: &[i32]) -> Option<([i32; 4], [i32; 6])> {
    let mut sorted: [i32; 6] = faces.try_into().ok()?;
    sorted.sort_unstable();
    let mut key = [-1; 4];
    let mut count = 0;
    for (i, &v) in sorted.iter().enumerate() {
        if i == 0 || v != sorted[i - 1] {
            if count == 4 {
                return None;
            }
            key[count] = v;
            count += 1;
        }
    }
    if count != 4 {
        return None;
    }
    let mut triangles = [[0; 3]; 2];
    for (i, face) in faces.as_chunks::<3>().0.iter().enumerate() {
        let first = (0..3).min_by_key(|&j| face[j]).unwrap();
        triangles[i] = [face[first], face[(first + 1) % 3], face[(first + 2) % 3]];
    }
    triangles.sort_unstable();
    Some((key, triangles.as_flattened().try_into().unwrap()))
}

fn surface_mesh(g: &mut DecoderGate) -> Result<()> {
    let d = Device::new(0)?;
    let (free, _) = d.ctx.mem_get_info()?;
    let used = d.memory_used()?;
    let base = env_path("FF_PIXAL_PIPELINE_COTTAGE_1024_REFERENCE")?;
    let path = base.join("shape_slat_decoder-fields.safetensors");
    let sites = SparseSites::new(decoder_coordinates(&path, "output.coords")?)?;
    let fields = f32_tensor(&path, "output.features")?;
    let flags: Vec<u8> = fields
        .as_chunks::<7>()
        .0
        .iter()
        .flat_map(|v| v[3..6].iter().map(|&x| u8::from(x > 0.0)))
        .collect();
    drop(fields);
    let mesh_path = env_path("FF_PIXAL_SURFACE_MESH_INPUT")?;
    let dual = d
        .stream
        .clone_htod(&f32_tensor(&mesh_path, "dual_vertices")?)?;
    let weights = d
        .stream
        .clone_htod(&f32_tensor(&mesh_path, "split_weight")?)?;
    let mesh = super::super::sparse::mesh_from_dual(
        &d,
        sites,
        dual,
        d.stream.clone_htod(&flags)?,
        weights,
        1024,
        [free, used, free],
    )?;
    g.score_f32(
        id("floors-mesh-published-r2.json", "vertices", None),
        &[mesh.vertices.len() / 3, 3],
        &mesh.vertices,
    )?;
    let reference = tensor(&mesh_path, "faces")?
        .values
        .into_iter()
        .map(|v| v as i32)
        .collect::<Vec<_>>();
    let weight = tensor(&env_path("FF_PIXAL_MESH_SPLIT_REFERENCE")?, "split_weight")?.values;
    let key = id(
        "floors-mesh-published-r2.json",
        "stable_split_topology",
        None,
    );
    let cell = &g.cells[&key];
    let margin = cell["margin_tau"].as_f64().context("mesh margin missing")?;
    let mut expected = Vec::new();
    for pair in reference.as_chunks::<6>().0 {
        let split = pair[3] == pair[0];
        let quad = [
            pair[0],
            pair[1],
            if split { pair[2] } else { pair[5] },
            if split { pair[5] } else { pair[2] },
        ];
        let delta = weight[quad[0] as usize] * weight[quad[2] as usize]
            - weight[quad[1] as usize] * weight[quad[3] as usize];
        if delta.abs() > margin {
            expected.push(canonical_quad(pair).context("invalid frozen quad")?);
        }
    }
    ensure!(
        cell["stable_quads"].as_u64() == Some(expected.len() as u64),
        "frozen mesh support mismatch"
    );
    let mut actual: Vec<_> = mesh
        .faces
        .as_chunks::<6>()
        .0
        .iter()
        .filter_map(|p| canonical_quad(p))
        .collect();
    let invalid = mesh.faces.len() / 6 - actual.len();
    expected.sort_unstable();
    actual.sort_unstable();
    let mut cursor = 0;
    let mut mismatches = invalid;
    for pair in &expected {
        while cursor < actual.len() && actual[cursor].0 < pair.0 {
            cursor += 1;
        }
        if actual.get(cursor) == Some(pair) {
            cursor += 1;
        } else {
            mismatches += 1;
        }
    }
    g.exact_count(key, expected.len(), mismatches)?;
    println!(
        "P1_M4A_MESH_SUPPORT total_quads={} stable_quads={} outside_stable={} canonical_winding=true multiplicity=true",
        reference.len() / 6,
        expected.len(),
        reference.len() / 6 - expected.len()
    );
    Ok(())
}

const SURFACE_CASES: [(&str, &str, &str, &str, u32); 5] = [
    (
        "cottage1024",
        "FF_PIXAL_PIPELINE_COTTAGE_1024_REFERENCE",
        "m4-floors-decoder-fixed-cottage-angular-r1.json",
        "single-1024-cottage",
        1024,
    ),
    (
        "crab1024",
        "FF_PIXAL_PIPELINE_ROBOT_CRAB_1024_REFERENCE",
        "m4-floors-decoder-fixed-robot_crab-angular-r1.json",
        "single-1024-robot_crab",
        1024,
    ),
    (
        "cottage1536",
        "FF_PIXAL_PIPELINE_COTTAGE_1536_REFERENCE",
        "floors-decoder-cottage1536-full-m4.json",
        "single-1536-cottage",
        1536,
    ),
    (
        "crab1408",
        "FF_PIXAL_PIPELINE_ROBOT_CRAB_1408_REFERENCE",
        "floors-decoder-crab1408-full-m4.json",
        "single-1536-robot_crab",
        1536,
    ),
    (
        "mv41024",
        "FF_PIXAL_PIPELINE_MULTIVIEW_1024_REFERENCE",
        "floors-decoder-mv41024-full-m4.json",
        "mv-1024-mv4",
        1024,
    ),
];

#[test]
#[ignore = "requires frozen surface captures; CPU only"]
fn pixal3d_surface_freeze_cpu() -> Result<()> {
    for (geometry, expected) in [(true, 85), (false, 236)] {
        let gate = DecoderGate::surface(geometry)?;
        ensure!(
            gate.cells.len() == expected,
            "surface cell coverage mismatch"
        );
        for (key, cell) in &gate.cells {
            if cell["selection_fixture"].is_string() {
                ensure!(
                    !gate.anchors.contains_key(key)
                        && cell["selection_fixture"].is_string()
                        && cell["selected_decisions"].as_u64().is_some_and(|n| n > 0),
                    "invalid stable-decision support"
                );
                surface_selection(cell)?;
                for fixture in cell["reference_fixtures"]
                    .as_object()
                    .context("stage fixtures missing")?
                    .values()
                {
                    let bytes =
                        std::fs::read(fixture["path"].as_str().context("fixture path missing")?)?;
                    ensure!(
                        format!("{:x}", Sha256::digest(&bytes))
                            == fixture["sha256"]
                                .as_str()
                                .context("fixture digest missing")?,
                        "stage fixture integrity mismatch"
                    );
                }
            }
        }
    }
    let mut gate = DecoderGate::surface(false)?;
    for (case, _, table, _, _) in SURFACE_CASES {
        for level in 0..5 {
            let name = if level == 4 {
                "edges".to_owned()
            } else {
                format!("subdivision{level}")
            };
            let field = if level == 4 {
                "shape-fields".to_owned()
            } else {
                format!("shape-{name}")
            };
            let key = id(table, &field, None);
            let sign_key = id(&format!("m4-decisions-{case}.json"), &name, None);
            ensure!(
                gate.cells[&key]["comparison_anchor"] == gate.cells[&sign_key]["comparison_anchor"],
                "sign and numeric comparison anchors differ"
            );
            let anchor = gate.anchor(&key)?;
            let reference = if level == 4 {
                anchor
                    .values
                    .as_chunks::<7>()
                    .0
                    .iter()
                    .flat_map(|row| row[3..6].iter().copied())
                    .collect()
            } else {
                anchor.values
            };
            let candidate: Vec<_> = reference.iter().map(|&v| v as f32).collect();
            surface_signs(&mut gate, case, &name, &candidate, &reference)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA, published checkpoints and frozen decoder captures"]
fn pixal3d_generated_topology_isolation_gpu() -> Result<()> {
    let model = env_path("FF_PIXAL_MODEL")?;
    let runtime = env_path("FLYINGFISH_RUNTIME_DIR")?;
    let base = env_path("FF_PIXAL_SURFACE_COTTAGE_1024_REFERENCE")?;
    let input = base.join("shape_slat-0-outputs.safetensors");
    let coordinates = decoder_coordinates(&input, "samples.coords")?;
    let config: Value = serde_json::from_slice(&std::fs::read(model.join("pipeline.json"))?)?;
    let norm = &config["args"]["shape_slat_normalization"];
    let channels = |key: &str| -> Result<Vec<f32>> {
        norm[key]
            .as_array()
            .context("shape normalization array missing")?
            .iter()
            .map(|x| Ok(x.as_f64().context("shape normalization value missing")? as f32))
            .collect()
    };
    let mean = channels("mean")?;
    let std = channels("std")?;
    let decoder = PixalDecoder::open(
        &Device::new(0)?,
        &model,
        DecoderKind::Shape,
        &runtime,
        12_000_000_000,
    )?;
    let d = &decoder.device;
    let mut latent = d
        .stream
        .clone_htod(&f32_tensor(&input, "samples.features")?)?;
    channel_transform(d, &decoder.pixal_ops, &mut latent, [&mean, &std], false)?;
    let physical = d.stream.clone_dtoh(&latent)?;
    drop(latent);
    let mut guide_coords = Vec::new();
    let mut guide_logits = Vec::new();
    let mut paths = Vec::new();
    for (level, block) in [4, 16, 8, 4].into_iter().enumerate() {
        let path = base.join(format!(
            "shape_slat_decoder.blocks.{level}.{block}-call0-topology.safetensors"
        ));
        guide_coords.push(decoder_coordinates(&path, "subdivision.coords")?);
        guide_logits.push(f32_tensor(&path, "subdivision.features")?);
        paths.push(path);
    }
    let guides: Vec<_> = guide_coords
        .iter()
        .zip(&guide_logits)
        .map(|(coordinates, logits)| SubdivisionGuide {
            coordinates,
            logits,
        })
        .collect();
    let mut baseline_logits = Vec::new();
    let mut baseline_parents = Vec::new();
    for forced_prefix in [0, 2, 4] {
        println!("P1_M4A_TOPOLOGY_ISOLATION_BEGIN forced_prefix={forced_prefix} gating=false");
        let mut gate = DecoderGate::surface(false)?;
        gate.package = "P1_M4A_TOPOLOGY_ISOLATION";
        let (sites, features) = decoder.sparse_decode(
            coordinates.clone(),
            &physical,
            &guides[..forced_prefix],
            |[level, _, _], (parents, logits), (next, _)| {
                if level < 2 {
                    if forced_prefix == 0 {
                        baseline_logits.push(logits.to_vec());
                        baseline_parents.push(parents.coordinates().to_vec());
                    } else {
                        ensure!(
                            logits == baseline_logits[level]
                                && parents.coordinates() == baseline_parents[level],
                            "topology intervention changed an upstream input or logit"
                        );
                    }
                }
                let reference_children = decoder_coordinates(&paths[level], "child_coords")?;
                if level == 0 || level < forced_prefix {
                    ensure!(
                        next.coordinates() == reference_children,
                        "recorded topology intervention differs from reference"
                    );
                }
                println!(
                    "P1_M4A_TOPOLOGY_ISOLATION_STAGE forced_prefix={forced_prefix} level={level} parents={} children={} reference_children={} gating=false",
                    parents.coordinates().len(), next.coordinates().len(), reference_children.len()
                );
                surface_stable(&mut gate, "cottage1024", "LR", level, parents, logits, false)?;
                surface_divergence(["cottage1024", "LR"], level, parents, logits, &paths[level])?;
                let point = [0, 38, 27, 60];
                if level == 2 {
                    println!(
                        "P1_M4A_TOPOLOGY_ISOLATION_POINT {}",
                        serde_json::json!({"forced_prefix":forced_prefix,"parent":point,"bit":6,"logit":parents.row(point).map(|row| logits[row as usize * 8 + 6]),"gating":false})
                    );
                }
                Ok(())
            },
        )?;
        drop(features);
        println!(
            "P1_M4A_TOPOLOGY_ISOLATION_END forced_prefix={forced_prefix} scored_cells={} mismatching_cells={} final_rows={} gating=false",
            gate.seen.len(),
            gate.defects,
            sites.coordinates().len()
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA, published checkpoints and frozen decoder captures"]
fn pixal3d_shape_mesh_matches_frozen_definition_gpu() -> Result<()> {
    let mut g = DecoderGate::surface(false)?;
    let model = env_path("FF_PIXAL_MODEL")?;
    let runtime = env_path("FLYINGFISH_RUNTIME_DIR")?;
    dense_decoder_cells(&mut g, &model, &runtime)?;
    decoder_transitions(&mut g)?;
    surface_normalization(&mut g, &model)?;
    surface_mesh(&mut g)?;
    let decoder = PixalDecoder::open(
        &Device::new(0)?,
        &model,
        DecoderKind::Shape,
        &runtime,
        22_000_000_000,
    )?;
    for (case, capture, table, core, requested) in SURFACE_CASES {
        surface_forced(&mut g, &decoder, case)?;
        surface_fixed(&mut g, &decoder, (case, capture, table))?;
        surface_generated(&mut g, &decoder, &model, (case, core, requested))?;
    }
    g.finish()
}

pub(crate) enum DecodeTap<'a> {
    Block0 {
        stage: usize,
        coordinates: &'a [[i32; 4]],
        features: &'a [f32],
    },
    Stage {
        stage: usize,
        coordinates: &'a [[i32; 4]],
        features: &'a [f32],
    },
    Subdivision {
        stage: usize,
        coordinates: &'a [[i32; 4]],
        logits: &'a [f32],
    },
    Head {
        coordinates: &'a [[i32; 4]],
        features: &'a [f32],
    },
    Fields {
        coordinates: &'a [[i32; 4]],
        features: &'a [f32],
    },
}

/// Full sparse decode with host taps: block-0 output per stage, the stage
/// output after C2S upsampling, the shape subdivision logits, the pre-head
/// features and the final fields (texture affine applied).
pub(crate) fn decode_tapped<F>(
    decoder: &PixalDecoder,
    coordinates: Vec<[i32; 4]>,
    latent: &[f32],
    guides: &[SparseDecoderOutput],
    mut tap: F,
) -> Result<()>
where
    F: FnMut(DecodeTap<'_>) -> Result<()>,
{
    ensure!(
        latent.len() == coordinates.len() * 32 && latent.iter().all(|x| x.is_finite()),
        "invalid denormalized sparse latent"
    );
    let d = &decoder.device;
    d.workspace_budget(
        decoder.initial_free,
        decoder.initial_used,
        decoder.device_budget,
        latent
            .len()
            .checked_mul(size_of::<f32>())
            .context("latent bytes overflow")?,
    )?;
    let input = d.stream.clone_htod(latent)?;
    wait_input(d, &input)?;
    let sites = SparseSites::new(coordinates)?;
    let n = sites.coordinates().len();
    let live = n
        .checked_mul(1024 * 6)
        .context("sparse input live bytes overflow")?;
    d.workspace_budget(decoder.initial_free, decoder.initial_used, decoder.device_budget, live)?;
    let mut float = d.stream.alloc_zeros::<f32>(n * 1024)?;
    decoder.linear32("from_latent", &input, &mut float, [n, 32, 1024])?;
    drop(input);
    let mut x = d.stream.alloc_zeros::<f16>(n * 1024)?;
    decoder
        .k
        .cast(d, [ptr(&float, d), ptr(&x, d)], n * 1024, false)?;
    drop(float);
    let additional = n
        .checked_mul(1024 * 14)
        .context("initial sparse workspace overflow")?;
    let budget = d.workspace_budget(decoder.initial_free, decoder.initial_used, decoder.device_budget, additional)?;
    let mut conv = SparseConv::new(d, &sites, 1024, budget)?;
    let mut sites = sites;
    let borrowed: Vec<_> = guides
        .iter()
        .map(|g| SubdivisionGuide {
            coordinates: &g.coordinates,
            logits: &g.features,
        })
        .collect();
    let mut fields = None;
    for stage in 0..4 {
        let parent = sites.coordinates().to_vec();
        let c = 1024 >> stage;
        x = decoder.next_blocks_observed(
            stage,
            &conv,
            x,
            c,
            [4, 16, 8, 4][stage],
            |block, out| {
                if block != 0 {
                    return Ok(());
                }
                let features: Vec<f32> = d
                    .stream
                    .clone_dtoh(out)?
                    .iter()
                    .map(|value| f16::to_f32(*value))
                    .collect();
                tap(DecodeTap::Block0 {
                    stage,
                    coordinates: &parent,
                    features: &features,
                })
            },
        )?;
        let (next, features, predicted, next_conv) =
            decoder.up_stage(stage, &sites, x, conv, borrowed.get(stage))?;
        if matches!(decoder.kind, DecoderKind::Shape) {
            tap(DecodeTap::Subdivision {
                stage,
                coordinates: sites.coordinates(),
                logits: &predicted,
            })?;
        }
        let stage_features: Vec<f32> = d
            .stream
            .clone_dtoh(&features)?
            .iter()
            .map(|value| f16::to_f32(*value))
            .collect();
        tap(DecodeTap::Stage {
            stage,
            coordinates: next.coordinates(),
            features: &stage_features,
        })?;
        sites = next;
        x = features;
        conv = next_conv;
        if stage == 3 {
            // The published head normalizes its input (LN eps 1e-5, no
            // affine) before the output projection; the head tap observes
            // the normalized features.
            let rows = sites.coordinates().len();
            let channels = x.len() / rows;
            let normalized = d.stream.alloc_zeros::<f32>(x.len())?;
            decoder.k.norm(
                d,
                [ptr(&x, d), ptr(&normalized, d)],
                [rows, channels],
                [0, 0],
                [false, true],
                1e-5,
            )?;
            let head: Vec<f32> = d.stream.clone_dtoh(&normalized)?.to_vec();
            drop(normalized);
            tap(DecodeTap::Head {
                coordinates: sites.coordinates(),
                features: &head,
            })?;
            // The frozen decoder fixtures store the raw head output; the
            // pipeline applies the texture x0.5+0.5 affine downstream.
            let output = decoder.output_head(&sites, x)?;
            let decoded: Vec<f32> = d.stream.clone_dtoh(&output)?.to_vec();
            fields = Some(decoded);
            break;
        }
    }
    let fields = fields.context("decode produced no fields")?;
    tap(DecodeTap::Fields {
        coordinates: sites.coordinates(),
        features: &fields,
    })
}
