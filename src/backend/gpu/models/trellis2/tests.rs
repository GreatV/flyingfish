use super::*;
use std::io::{BufRead, Read, Write};

#[test]
fn flow_live_set_drops_the_f32_attention_arrays() -> Result<()> {
    // Rows and geometry of the largest published case: guided shape
    // sampling at 47548 sites, 12 heads of dim 128, context 4101.
    let rows = 47548usize;
    let channels = 32usize;
    let context = 4101usize;
    let spec = FlowSpec {
        resolution: 1024,
        in_channels: 32,
        out_channels: 32,
        model_channels: 1536,
        cond_channels: 1024,
        num_blocks: 30,
        num_heads: 12,
        mlp_ratio: 5.3334,
        pe_mode: "rope".into(),
        share_mod: true,
        qk_rms_norm: true,
        qk_rms_norm_cross: true,
        image_attn_mode: "full".into(),
        dtype: "bfloat16".into(),
        proj_in_channels: None,
    };
    let h = spec.model_channels;
    // The live set before the Flash prefill op: seven F32 rows-wide arrays
    // (Q, K, V and the output of the self attention, Q and the output of
    // the cross attention, the input rows) and two F32 context-wide arrays.
    let before = 4
        * (rows * h * 7
            + rows * spec.in_channels
            + context * h * 2
            + 6 * h
            + 256
            + rows * spec.out_channels)
        + 2 * (rows * (h * 14 + spec.feed_forward_width())
            + context * (h * 5 + spec.cond_channels)
            + 12 * h)
        + 4 * rows
        + 4 * (3 * h + 128);
    let now = flow_live_bytes(rows, context, &spec);
    assert_eq!(before - now, 4 * (rows * h * 5 + context * h * 2));
    // The unguided set drops the CFG buffers and the std scalars.
    assert_eq!(
        sampler_live_bytes(rows, channels, true),
        4 * (rows * channels * 6 + 2)
    );
    assert_eq!(
        sampler_live_bytes(rows, channels, false),
        4 * rows * channels * 3
    );
    Ok(())
}

#[ignore = "TRELLIS.2 noise draws: requires admitted GPU"]
#[test]
fn trellis_noise_draws_are_seeded_per_stream() -> Result<()> {
    let device = super::Device::new(0)?;
    let count = 256usize;
    let draw = |seed: u64, stream: u64| -> Result<Vec<f32>> {
        super::philox_normals(&device, seed, stream, count)
    };
    let reference = draw(42, super::TRELLIS_NOISE_STREAMS[0])?;
    // Same seed and stream: bit-identical redraw.
    let repeat = draw(42, super::TRELLIS_NOISE_STREAMS[0])?;
    assert_eq!(reference, repeat);
    // Seed + 1 changes every draw's bits (the control).
    let seeded = draw(43, super::TRELLIS_NOISE_STREAMS[0])?;
    assert_ne!(reference, seeded);
    // The four documented stream ids are pairwise distinct, and each
    // stream's counter range is disjoint: draws at the same seed differ.
    for (index, stream) in super::TRELLIS_NOISE_STREAMS.iter().enumerate() {
        for other in &super::TRELLIS_NOISE_STREAMS[index + 1..] {
            assert_ne!(stream, other);
            assert_ne!(draw(42, *stream)?, draw(42, *other)?);
        }
    }
    Ok(())
}

#[test]
fn rope_phase_axes_are_slowest_first() {
    // Coprime extents so (z, y, x) = (1, 2, 3) has every coordinate
    // distinct: any axis permutation changes at least one angle.
    let extents = [3usize, 4, 5];
    let dim = 128usize;
    let freq_dim = dim / 2 / 3;
    let mut sites = Vec::new();
    for z in 0..extents[0] {
        for y in 0..extents[1] {
            for x in 0..extents[2] {
                sites.push([z as i32, y as i32, x as i32]);
            }
        }
    }
    let phases = rope_phase_sites(&sites, dim, freq_dim);
    let row = (extents[1] + 2) * extents[2] + 3;
    // Expected phases built from the model definition: freqs[i] =
    // 10000^(-i/21), pair p uses axis p/21 (slowest first) and freq p%21.
    let expected = |pair: usize, coords: [f32; 3]| -> (f32, f32) {
        if pair < 3 * freq_dim {
            let freq = 10000f32.powf(-((pair % freq_dim) as f32) / freq_dim as f32);
            let angle = coords[pair / freq_dim] * freq;
            (angle.cos(), angle.sin())
        } else {
            (1.0, 0.0)
        }
    };
    let coords = [1.0f32, 2.0, 3.0];
    for pair in [
        0usize,
        1,
        freq_dim - 1,
        freq_dim,
        2 * freq_dim,
        3 * freq_dim - 1,
    ] {
        let base = row * dim + 2 * pair;
        let (cos, sin) = expected(pair, coords);
        assert!(
            (phases[base] - cos).abs() < 1e-6 && (phases[base + 1] - sin).abs() < 1e-6,
            "pair {pair}: got ({}, {}), expected ({cos}, {sin})",
            phases[base],
            phases[base + 1]
        );
    }
    let base = row * dim + 2 * 3 * freq_dim;
    assert_eq!(phases[base], 1.0);
    assert_eq!(phases[base + 1], 0.0);
}

#[test]
fn published_checkpoint_metadata_header_loads() -> Result<()> {
    let dir = std::env::temp_dir().join(format!("trellis2-metadata-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let mut header = std::collections::BTreeMap::new();
    header.insert(
        "__metadata__".to_string(),
        serde_json::json!({"format": "pt"}),
    );
    header.insert(
        "w".to_string(),
        serde_json::json!({"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}),
    );
    header.insert(
        "scale".to_string(),
        serde_json::json!({"dtype": "F32", "shape": [1], "data_offsets": [4, 8]}),
    );
    let text = serde_json::to_string(&header)?;
    let mut file = (text.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(text.as_bytes());
    file.extend_from_slice(&[1u8, 0, 2, 0]);
    file.extend_from_slice(&0.5f32.to_le_bytes());
    let path = dir.join("metadata_head.safetensors");
    std::fs::write(&path, &file)?;
    let mapped =
        crate::format::checkpoint::MappedCheckpoint::open_component(&dir, "metadata_head")?;
    let tensors = mapped.component_tensors()?;
    ensure!(tensors.len() == 2, "metadata entry leaked as a tensor");
    ensure!(tensors["w"].dtype == "BF16" && tensors["scale"].dtype == "F32");
    ensure!(tensors["scale"].data == 0.5f32.to_le_bytes());
    std::fs::remove_file(&path)?;
    std::fs::remove_dir(&dir)?;
    Ok(())
}

fn rotate_row_channels(values: &[f32], channels: usize) -> Vec<f32> {
    let rows = values.len() / channels;
    let mut rotated = vec![0f32; values.len()];
    for row in 0..rows {
        let base = row * channels;
        for ch in 0..channels {
            rotated[base + ch] = values[base + (ch + 1) % channels];
        }
    }
    rotated
}

fn slat_control_detected(control_max: f64, control_rmse: f64, tau_max: f64, tau_rmse: f64) -> bool {
    control_max > tau_max
        && control_rmse > tau_rmse
        && (control_max > 10.0 * tau_max || control_rmse > 10.0 * tau_rmse)
}

fn gather_indexed_rows(
    full: &[f32],
    full_rows: usize,
    width: usize,
    indices: &[i64],
) -> Result<Vec<f32>> {
    ensure!(
        full.len() == full_rows * width,
        "full capture extent {} != {} * {width}",
        full.len(),
        full_rows
    );
    let mut out = Vec::with_capacity(indices.len() * width);
    for &idx in indices {
        let row = usize::try_from(idx).context("negative row index")?;
        ensure!(row < full_rows, "row index {row} out of range {full_rows}");
        out.extend_from_slice(&full[row * width..(row + 1) * width]);
    }
    Ok(out)
}

/// The sixteen cases of the flow gate in the order it runs them: the kind, the fixture and the resolution of the
/// record directory of a case.
const SLAT_FLOW_CASES: [(&str, &str, &str); 16] = [
    ("shape", "cottage", "512"),
    ("shape", "robot_crab", "512"),
    ("tex", "cottage", "512"),
    ("tex", "robot_crab", "512"),
    ("shape", "cottage", "1024"),
    ("shape", "robot_crab", "1024"),
    ("tex", "cottage", "1024"),
    ("tex", "robot_crab", "1024"),
    ("shape", "cottage", "1024cascade"),
    ("shape", "robot_crab", "1024cascade"),
    ("tex", "cottage", "1024cascade"),
    ("tex", "robot_crab", "1024cascade"),
    ("shape", "cottage", "1536cascade"),
    ("shape", "robot_crab", "1536cascade"),
    ("tex", "cottage", "1536cascade"),
    ("tex", "robot_crab", "1536cascade"),
];
/// The blocks of the flow whose output a capture records, and the captures of each case.
const SLAT_FLOW_BLOCKS: [usize; 3] = [0, 15, 29];
const SLAT_FLOW_CAPTURES: usize = 3;

/// The cases `FF_TRELLIS2_SLAT_CASES` names, commas between them; none names every case.
fn slat_scope() -> Vec<String> {
    std::env::var("FF_TRELLIS2_SLAT_CASES")
        .map(|value| {
            value
                .split(',')
                .map(str::trim)
                .filter(|token| !token.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

fn slat_flow_case_name(kind: &str, fixture: &str, resolution: &str) -> String {
    format!("{kind}-{fixture}-{resolution}")
}

/// The cells of a floor file under the root of the fixtures.
fn slat_flow_cells(root: &std::path::Path, file: &str) -> Result<Vec<serde_json::Value>> {
    let path = root.join(file);
    let floor: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&path).with_context(|| format!("flow floor {} missing", path.display()))?,
    )?;
    floor["cells"]
        .as_array()
        .cloned()
        .context("flow floor cells missing")
}

/// The case of a cell of a floor: the second field of its id.
fn slat_flow_cell_case(id: &str) -> &str {
    id.split('/').nth(1).unwrap_or_default()
}

/// The cases a scope names, in the order of the gate; an empty scope is all of them and a name that is no case is
/// an error.
fn slat_flow_cases(
    scope: &[String],
) -> Result<Vec<&'static (&'static str, &'static str, &'static str)>> {
    for name in scope {
        ensure!(
            SLAT_FLOW_CASES
                .iter()
                .any(|case| slat_flow_case_name(case.0, case.1, case.2) == *name),
            "TRELLIS.2 SLAT flow gate: case {name} is not one of the sixteen"
        );
    }
    Ok(SLAT_FLOW_CASES
        .iter()
        .filter(|case| {
            scope.is_empty() || scope.contains(&slat_flow_case_name(case.0, case.1, case.2))
        })
        .collect())
}

/// The ids of the cells the floor holds for a case.
fn slat_flow_case_ids<'a>(cells: &'a [serde_json::Value], case: &str) -> Vec<&'a str> {
    cells
        .iter()
        .filter_map(|cell| cell["id"].as_str())
        .filter(|id| slat_flow_cell_case(id) == case)
        .collect()
}

fn slat_flow_velocity_id(case: &str, call: usize) -> String {
    format!("flow/{case}/call{call}-velocity/velocity.features")
}

fn slat_flow_block_id(case: &str, call: usize, block: usize) -> String {
    format!("flow/{case}/call{call}-block{block}/output.features")
}

/// The captures of a case: the calls whose block output the floor holds. `ids` are the cells the floor holds for
/// the case and `calls` the forwards of its record: each id is the velocity of one call or the output of a block
/// at a capture, each of those cells is present once, and there are `SLAT_FLOW_CAPTURES` captures.
fn slat_flow_captures(ids: &[&str], case: &str, calls: usize) -> Result<Vec<usize>> {
    let mut sorted: Vec<&str> = ids.to_vec();
    sorted.sort_unstable();
    if let Some([first, ..]) = sorted.windows(2).find(|pair| pair[0] == pair[1]) {
        anyhow::bail!("TRELLIS.2 SLAT flow gate: cell {first} of the floor is twice in the scope");
    }
    let prefix = format!("flow/{case}/call");
    let mut captures: Vec<usize> = Vec::new();
    for id in ids {
        let rest = id
            .strip_prefix(&prefix)
            .with_context(|| format!("flow floor cell {id} is no cell of the case {case}"))?;
        let (call, what) = rest
            .split_once('-')
            .with_context(|| format!("flow floor cell {id} is no cell of the case {case}"))?;
        if what.starts_with("block") {
            let call: usize = call
                .parse()
                .with_context(|| format!("flow floor cell {id} names no call"))?;
            if !captures.contains(&call) {
                captures.push(call);
            }
        }
    }
    captures.sort_unstable();
    ensure!(
        captures.len() == SLAT_FLOW_CAPTURES,
        "TRELLIS.2 SLAT flow gate: the floor of the case {case} holds the block output of {} captures, not {SLAT_FLOW_CAPTURES}",
        captures.len()
    );
    let expected: Vec<String> = (1..=calls)
        .map(|call| slat_flow_velocity_id(case, call))
        .chain(captures.iter().flat_map(|&call| {
            SLAT_FLOW_BLOCKS
                .iter()
                .map(move |&block| slat_flow_block_id(case, call, block))
        }))
        .collect();
    if let Some(missing) = expected
        .iter()
        .find(|id| sorted.binary_search(&id.as_str()).is_err())
    {
        anyhow::bail!(
            "TRELLIS.2 SLAT flow gate: the floor of the case {case} lacks the cell {missing}"
        );
    }
    if let Some(extra) = sorted
        .iter()
        .find(|id| !expected.iter().any(|expected| expected.as_str() == **id))
    {
        anyhow::bail!(
            "TRELLIS.2 SLAT flow gate: the floor of the case {case} holds the cell {extra} beside the cells the gate scores"
        );
    }
    Ok(captures)
}

/// The allowance of a set of cells for the maximum absolute error: the smallest number of cells an arm of the floor
/// stands over its leave-one-out bound and the largest share it reaches there. An arm equal to the record in every
/// cell of the set is left out. The leave-one-out bound of an arm in a cell is the bound of the floor made from the
/// other arms.
struct SlatFlowAllowance {
    over_max_abs: usize,
    share_max_abs: f64,
    over_rmse: usize,
    arms: Vec<String>,
}

impl SlatFlowAllowance {
    /// The rule of zero: every cell over a bound is a defect.
    const ZERO: SlatFlowAllowance = SlatFlowAllowance {
        over_max_abs: 0,
        share_max_abs: 1.0,
        over_rmse: 0,
        arms: Vec::new(),
    };
}

fn slat_flow_allowance(cells: &[&serde_json::Value], record: &str) -> Result<SlatFlowAllowance> {
    fn arms_of(cell: &serde_json::Value) -> Result<Vec<&str>> {
        cell["arms"]
            .as_array()
            .context("flow floor cell arms")?
            .iter()
            .map(|arm| arm["name"].as_str().context("flow floor arm name"))
            .collect()
    }
    let first = cells
        .first()
        .context("flow floor holds no cell of this set")?;
    let arms = arms_of(first)?;
    ensure!(
        arms.contains(&record),
        "the record {record} is not an arm of the flow floor"
    );
    let mut over_max_abs = vec![0usize; arms.len()];
    let mut share_max_abs = vec![0f64; arms.len()];
    let mut over_rmse = vec![0usize; arms.len()];
    let mut differs = vec![false; arms.len()];
    for cell in cells {
        ensure!(
            arms_of(cell)? == arms,
            "the arms of flow floor cell {} differ",
            cell["id"]
        );
        let roundoff = cell["roundoff"]
            .as_f64()
            .context("flow floor cell roundoff")?;
        let pairs: Vec<&serde_json::Value> = cell["pairs"]
            .as_array()
            .context("flow floor cell pairs")?
            .iter()
            .collect();
        let distance = |a: &str, b: &str| -> Result<[f64; 2]> {
            let pair = pairs
                .iter()
                .copied()
                .find(|pair| {
                    (pair["left"] == a && pair["right"] == b)
                        || (pair["left"] == b && pair["right"] == a)
                })
                .with_context(|| format!("flow floor pair {a} {b} missing"))?;
            Ok([
                pair["max_abs"]
                    .as_f64()
                    .context("flow floor pair max_abs")?,
                pair["rmse"].as_f64().context("flow floor pair rmse")?,
            ])
        };
        for (index, &arm) in arms.iter().enumerate() {
            if arm == record {
                continue;
            }
            let [far_max_abs, far_rmse] = distance(record, arm)?;
            let mut among = [0f64; 2];
            for pair in &pairs {
                if pair["left"] != arm && pair["right"] != arm {
                    among[0] = among[0].max(
                        pair["max_abs"]
                            .as_f64()
                            .context("flow floor pair max_abs")?,
                    );
                    among[1] = among[1].max(pair["rmse"].as_f64().context("flow floor pair rmse")?);
                }
            }
            let bound_max_abs = (2.0 * among[0]).max(roundoff);
            let bound_rmse = (2.0 * among[1]).max(roundoff);
            ensure!(
                bound_max_abs > 0.0 && bound_rmse > 0.0,
                "a leave-one-out bound of flow floor cell {} is zero",
                cell["id"]
            );
            if far_max_abs != 0.0 || far_rmse != 0.0 {
                differs[index] = true;
            }
            share_max_abs[index] = share_max_abs[index].max(far_max_abs / bound_max_abs);
            over_max_abs[index] += usize::from(far_max_abs > bound_max_abs);
            over_rmse[index] += usize::from(far_rmse > bound_rmse);
        }
    }
    let mut allowance = SlatFlowAllowance {
        over_max_abs: usize::MAX,
        share_max_abs: 0.0,
        over_rmse: 0,
        arms: Vec::new(),
    };
    for (index, &arm) in arms.iter().enumerate() {
        if differs[index] {
            allowance.arms.push(arm.to_owned());
            allowance.over_max_abs = allowance.over_max_abs.min(over_max_abs[index]);
            allowance.share_max_abs = allowance.share_max_abs.max(share_max_abs[index]);
            allowance.over_rmse += over_rmse[index];
        }
    }
    if allowance.arms.is_empty() {
        allowance.over_max_abs = 0;
    }
    Ok(allowance)
}

/// The cells of one run of the flow gate. A cell over its bound of rmse, or over the largest share of the allowance,
/// is a defect at once; a cell over the bound of the maximum absolute error alone waits in held for the count of the
/// set.
#[derive(Default)]
struct SlatFlowTally {
    scored: usize,
    defects: usize,
    over_rmse: usize,
    over_max_abs: usize,
    largest_share: f64,
    control_defects: usize,
    held: Vec<(String, String)>,
}

impl SlatFlowTally {
    /// Scores a cell from [max_abs, rmse, control_max_abs, control_rmse] against the bounds of the cell.
    fn score(
        &mut self,
        id: &str,
        metrics: [f64; 4],
        tau: (f64, f64),
        allowance: &SlatFlowAllowance,
    ) {
        let [max_abs, rmse, control_max_abs, control_rmse] = metrics;
        let (tau_max_abs, tau_rmse) = tau;
        let share = max_abs / tau_max_abs;
        let control_ok =
            slat_control_detected(control_max_abs, control_rmse, tau_max_abs, tau_rmse);
        let head = format!(
            "TRELLIS2_SLAT_CELL id={id} max_abs={max_abs:.15e} rmse={rmse:.15e} tau_max={tau_max_abs:.15e} tau_rmse={tau_rmse:.15e} control_max={control_max_abs:.15e} control_rmse={control_rmse:.15e} result="
        );
        let tail = if control_ok { "clear" } else { "DEFECT" };
        self.scored += 1;
        self.control_defects += usize::from(!control_ok);
        self.over_rmse += usize::from(rmse > tau_rmse);
        self.over_max_abs += usize::from(max_abs > tau_max_abs);
        self.largest_share = self.largest_share.max(share);
        if rmse > tau_rmse || (max_abs > tau_max_abs && share > allowance.share_max_abs) {
            self.defects += 1;
            println!("{head}DEFECT control={tail}");
        } else if max_abs > tau_max_abs {
            self.held.push((head, tail.to_owned()));
        } else {
            println!("{head}PASS control={tail}");
        }
    }

    /// Scores a cell whose stored rows or coordinates differ from the capture.
    fn defect(&mut self, id: &str, reason: &str, stored_rows: usize, case_rows: usize) {
        println!(
            "TRELLIS2_SLAT_CELL id={id} stored_rows={stored_rows} case_rows={case_rows} result=DEFECT reason={reason}"
        );
        self.scored += 1;
        self.defects += 1;
    }

    /// Every cell that waited is a defect when the cells over the bound of the maximum absolute error are more than
    /// the allowance.
    fn verdict(
        &mut self,
        allowance: &SlatFlowAllowance,
        skipped: usize,
        cases_run: usize,
    ) -> Result<()> {
        let waiting = self.held.len();
        let over = self.over_max_abs > allowance.over_max_abs;
        let outcome = if over { "DEFECT" } else { "PASS" };
        for (head, tail) in self.held.drain(..) {
            println!("{head}{outcome} control={tail}");
        }
        println!(
            "TRELLIS2_SLAT_FLOW_OVER cells={} over_rmse={} over_max_abs={} allowed={} largest_share={:.4}",
            self.scored,
            self.over_rmse,
            self.over_max_abs,
            allowance.over_max_abs,
            self.largest_share
        );
        self.defects += if over { waiting } else { 0 };
        ensure!(
            self.defects == 0,
            "TRELLIS.2 SLAT flow gate: {} defects over {} cells",
            self.defects,
            self.scored
        );
        ensure!(
            self.control_defects == 0,
            "TRELLIS.2 SLAT flow gate: {} control defects over {} cells",
            self.control_defects,
            self.scored
        );
        ensure!(
            skipped == 0,
            "TRELLIS.2 SLAT flow gate: {skipped} cells skipped over {} scored",
            self.scored
        );
        ensure!(cases_run > 0, "TRELLIS.2 SLAT flow gate: no cases matched");
        Ok(())
    }
}

#[test]
fn slat_gate_helpers_catch_channel_rotation_skips_and_control_defects() -> Result<()> {
    let (rows, channels) = (5usize, 32usize);
    let values: Vec<f32> = (0..rows * channels)
        .map(|i| ((i / channels) * 100 + (i % channels)) as f32)
        .collect();
    let rotated = rotate_row_channels(&values, channels);
    assert_eq!(rotated[0], 1.0);
    assert_eq!(rotated[channels - 1], 0.0);
    assert_eq!(rotated[channels], 101.0);
    assert_eq!(rotated[2 * channels - 1], 100.0);

    // Detected only when both metrics exceed tau and one exceeds 10x tau.
    assert!(slat_control_detected(7.43, 1.58, 1.074, 0.0246));
    assert!(!slat_control_detected(0.9, 1.58, 1.074, 0.0246));
    assert!(!slat_control_detected(5.0, 0.10, 1.0, 0.02));

    let gathered = gather_indexed_rows(&values, rows, channels, &[3, 1])?;
    assert_eq!(&gathered[0..2], &[300.0, 301.0]);
    assert_eq!(&gathered[channels..channels + 2], &[100.0, 101.0]);
    assert!(gather_indexed_rows(&values, rows, channels, &[5]).is_err());
    assert!(gather_indexed_rows(&values, rows, channels, &[-1]).is_err());

    // A stand-in floor of four arms: same is the record in every cell; tile stands over its leave-one-out bound in
    // one cell by 1.5, sm86 in one cell by 2.5.
    let cell = |id: &str, tile: [f64; 2], sm86: [f64; 2]| {
        serde_json::json!({
            "id": id,
            "roundoff": 1e-6,
            "arms": [{"name": "rec"}, {"name": "same"}, {"name": "tile"}, {"name": "sm86"}],
            "pairs": [
                {"left": "rec", "right": "same", "max_abs": 0.0, "rmse": 0.0},
                {"left": "rec", "right": "tile", "max_abs": tile[0], "rmse": tile[1]},
                {"left": "rec", "right": "sm86", "max_abs": sm86[0], "rmse": sm86[1]},
                {"left": "same", "right": "tile", "max_abs": tile[0], "rmse": tile[1]},
                {"left": "same", "right": "sm86", "max_abs": sm86[0], "rmse": sm86[1]},
                {"left": "tile", "right": "sm86", "max_abs": 1.0, "rmse": 0.1},
            ]
        })
    };
    let floor = [
        cell("a", [1.0, 0.1], [1.0, 0.1]),
        cell("b", [3.0, 0.1], [1.0, 0.1]),
        cell("c", [1.0, 0.1], [5.0, 0.1]),
    ];
    let cells: Vec<&serde_json::Value> = floor.iter().collect();
    let allowance = slat_flow_allowance(&cells, "rec")?;
    assert_eq!((allowance.over_max_abs, allowance.over_rmse), (1, 0));
    assert!((allowance.share_max_abs - 2.5).abs() < 1e-12);
    assert_eq!(allowance.arms, ["tile", "sm86"]);
    let equal = [cell("z", [0.0, 0.0], [0.0, 0.0])];
    let equal: Vec<&serde_json::Value> = equal.iter().collect();
    let none = slat_flow_allowance(&equal, "rec")?;
    assert_eq!(
        (none.over_max_abs, none.share_max_abs, none.arms.len()),
        (0, 0.0, 0)
    );
    assert!(slat_flow_allowance(&cells, "lost").is_err());
    assert!(slat_flow_allowance(&[], "rec").is_err());

    let tau = (1.0, 1.0);
    let mut tally = SlatFlowTally::default();
    tally.score("a", [0.5, 0.5, 50.0, 50.0], tau, &allowance);
    tally.score("b", [2.0, 0.5, 50.0, 50.0], tau, &allowance);
    tally.verdict(&allowance, 0, 1)?;
    assert_eq!((tally.scored, tally.over_max_abs, tally.defects), (2, 1, 0));

    // One cell too many: both cells over the bound of the maximum absolute error are defects.
    let mut tally = SlatFlowTally::default();
    tally.score("a", [1.5, 0.5, 50.0, 50.0], tau, &allowance);
    tally.score("b", [2.0, 0.5, 50.0, 50.0], tau, &allowance);
    assert!(tally.verdict(&allowance, 0, 1).is_err());
    assert_eq!((tally.defects, tally.over_max_abs), (2, 2));

    // One share too large.
    let mut tally = SlatFlowTally::default();
    tally.score("a", [2.6, 0.5, 50.0, 50.0], tau, &allowance);
    assert!(tally.verdict(&allowance, 0, 1).is_err());
    assert_eq!(tally.defects, 1);

    // A cell over the bound of rmse is a defect at any count of the set.
    let mut tally = SlatFlowTally::default();
    tally.score("a", [0.5, 1.5, 50.0, 50.0], tau, &allowance);
    assert!(tally.verdict(&allowance, 0, 1).is_err());
    assert_eq!((tally.defects, tally.over_rmse), (1, 1));

    // A control over in the maximum absolute error alone is not detected.
    let mut tally = SlatFlowTally::default();
    tally.score("a", [0.5, 0.5, 50.0, 0.5], tau, &allowance);
    assert!(tally.verdict(&allowance, 0, 1).is_err());
    assert_eq!(tally.control_defects, 1);

    // The rule of zero: one cell over the bound of the maximum absolute error is a defect.
    let mut tally = SlatFlowTally::default();
    tally.score(
        "a",
        [1.0 + 1e-9, 0.5, 50.0, 50.0],
        tau,
        &SlatFlowAllowance::ZERO,
    );
    assert!(tally.verdict(&SlatFlowAllowance::ZERO, 0, 1).is_err());
    assert_eq!(tally.defects, 1);

    let mut tally = SlatFlowTally::default();
    tally.defect("a", "extent_mismatch", 3, 4);
    assert!(tally.verdict(&SlatFlowAllowance::ZERO, 0, 1).is_err());
    assert!(
        SlatFlowTally {
            scored: 10,
            ..Default::default()
        }
        .verdict(&SlatFlowAllowance::ZERO, 1, 1)
        .is_err()
    );
    assert!(
        SlatFlowTally::default()
            .verdict(&SlatFlowAllowance::ZERO, 0, 0)
            .is_err()
    );
    Ok(())
}

#[test]
fn slat_flow_cases_and_captures_tie_the_scored_cells_to_the_floor() -> Result<()> {
    fn ids(cells: &[String]) -> Vec<&str> {
        cells.iter().map(String::as_str).collect()
    }
    fn error(cells: &[String], case: &str, calls: usize) -> String {
        format!(
            "{:#}",
            slat_flow_captures(&ids(cells), case, calls).expect_err("the floor is refused")
        )
    }
    let case = slat_flow_case_name("tex", "cottage", "1024");
    let case_name = case.as_str();
    let cells: Vec<String> = (1..=12)
        .map(|call| slat_flow_velocity_id(&case, call))
        .chain([1, 6, 12].into_iter().flat_map(|call| {
            SLAT_FLOW_BLOCKS
                .iter()
                .map(move |&block| slat_flow_block_id(case_name, call, block))
        }))
        .collect();
    assert_eq!(slat_flow_captures(&ids(&cells), &case, 12)?, [1, 6, 12]);

    // Control: the three block cells of one capture are gone; two captures are left.
    let missing_trio: Vec<String> = cells
        .iter()
        .filter(|id| !id.contains("/call6-block"))
        .cloned()
        .collect();
    assert_eq!(missing_trio.len(), cells.len() - 3);
    assert!(
        error(&missing_trio, &case, 12).contains("2 captures, not 3"),
        "{}",
        error(&missing_trio, &case, 12)
    );

    // Control: one cell of the floor twice.
    let mut twice = cells.clone();
    twice.push(cells[0].clone());
    assert!(
        error(&twice, &case, 12).contains("is twice"),
        "{}",
        error(&twice, &case, 12)
    );

    // A block cell beside the three of a capture, a fourth capture, a velocity cell less than the calls of the
    // record.
    let mut extra = cells.clone();
    extra.push(slat_flow_block_id(&case, 6, 7));
    assert!(
        error(&extra, &case, 12).contains("beside the cells"),
        "{}",
        error(&extra, &case, 12)
    );
    let mut fourth = cells.clone();
    fourth.push(slat_flow_block_id(&case, 2, 0));
    assert!(
        error(&fourth, &case, 12).contains("4 captures, not 3"),
        "{}",
        error(&fourth, &case, 12)
    );
    let short: Vec<String> = cells
        .iter()
        .filter(|id| !id.contains("/call12-velocity/"))
        .cloned()
        .collect();
    assert!(
        error(&short, &case, 12).contains("lacks the cell"),
        "{}",
        error(&short, &case, 12)
    );

    // A scope names cases that exist, in the order of the gate; a name that is no case is an error.
    let scope =
        |names: &[&str]| -> Vec<String> { names.iter().map(|&name| name.to_owned()).collect() };
    let two = slat_flow_cases(&scope(&["shape-cottage-1024", "tex-robot_crab-512"]))?;
    assert_eq!(
        two.iter()
            .map(|case| slat_flow_case_name(case.0, case.1, case.2))
            .collect::<Vec<_>>(),
        ["tex-robot_crab-512", "shape-cottage-1024"]
    );
    assert_eq!(slat_flow_cases(&scope(&[]))?.len(), 16);
    assert!(slat_flow_cases(&scope(&["shape-cottage-1024", "shape-cottage-102"])).is_err());
    Ok(())
}

#[ignore = "TRELLIS.2 SLAT flow floors: FF_TRELLIS2_SLAT_FIXTURES FF_TRELLIS2_SLAT_FLOOR FF_TRELLIS2_SLAT_RECORD, optional FF_TRELLIS2_SLAT_CASES"]
#[test]
fn slat_flow_floor_cells() -> Result<()> {
    let root: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_SLAT_FIXTURES")
        .context("FF_TRELLIS2_SLAT_FIXTURES missing")?
        .into();
    let file = std::env::var("FF_TRELLIS2_SLAT_FLOOR").context("FF_TRELLIS2_SLAT_FLOOR missing")?;
    let record =
        std::env::var("FF_TRELLIS2_SLAT_RECORD").context("FF_TRELLIS2_SLAT_RECORD missing")?;
    let cases = slat_flow_cases(&slat_scope())?;
    let cells = slat_flow_cells(&root, &file)?;
    let mut scored = 0usize;
    for &(kind, fixture, resolution) in cases.iter().copied() {
        let case = slat_flow_case_name(kind, fixture, resolution);
        let path = root.join(format!("{case}{record}")).join("metadata.json");
        let metadata: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&path).with_context(|| format!("record {} missing", path.display()))?,
        )?;
        let calls = metadata["forwards"].as_u64().context("forwards")? as usize;
        let ids = slat_flow_case_ids(&cells, &case);
        let captures = slat_flow_captures(&ids, &case, calls)?;
        for id in &ids {
            println!("TRELLIS2_SLAT_FLOOR_CELL floor={file} id={id}");
        }
        println!(
            "TRELLIS2_SLAT_FLOOR_CASE floor={file} case={case} calls={calls} captures={} cells={}",
            captures
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(","),
            ids.len()
        );
        scored += ids.len();
    }
    println!(
        "TRELLIS2_SLAT_FLOOR floor={file} cases={} cells={scored}",
        cases.len()
    );
    Ok(())
}

fn read_coords(path: &std::path::Path, key: &str) -> Result<Vec<[i32; 3]>> {
    let bytes = std::fs::read(path)?;
    #[derive(serde::Deserialize)]
    struct Header {
        dtype: String,
        data_offsets: [usize; 2],
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into()?) as usize;
    let header: std::collections::BTreeMap<String, Header> =
        serde_json::from_slice(&bytes[8..8 + header_len])?;
    let entry = header
        .get(key)
        .with_context(|| format!("tensor {key} missing"))?;
    ensure!(entry.dtype == "I32", "coords tensor is not I32");
    let start = entry.data_offsets[0];
    let end = entry.data_offsets[1];
    let data = &bytes[8 + header_len + start..8 + header_len + end];
    ensure!(data.len() % 16 == 0, "coords tensor extent mismatch");
    let stride = data.len() / 16;
    let words: Vec<i32> = data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_le_bytes(*b))
        .collect();
    Ok((0..stride)
        .map(|row| [words[row * 4 + 1], words[row * 4 + 2], words[row * 4 + 3]])
        .collect())
}

fn read_tensor(path: &std::path::Path, key: &str) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    #[derive(serde::Deserialize)]
    struct Header {
        dtype: String,
        data_offsets: [usize; 2],
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into()?) as usize;
    let header: std::collections::BTreeMap<String, Header> =
        serde_json::from_slice(&bytes[8..8 + header_len])?;
    let entry = header
        .get(key)
        .with_context(|| format!("tensor {key} missing"))?;
    let start = entry.data_offsets[0];
    let end = entry.data_offsets[1];
    let data = &bytes[8 + header_len + start..8 + header_len + end];
    Ok(match entry.dtype.as_str() {
        "F32" => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect(),
        "F16" => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::f16::from_bits(u16::from_le_bytes(*b)).to_f32())
            .collect(),
        "BF16" => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from(bf16::from_bits(u16::from_le_bytes(*b))))
            .collect(),
        other => anyhow::bail!("unexpected gate tensor dtype {other}"),
    })
}

fn read_i64(path: &std::path::Path, key: &str) -> Result<Vec<i64>> {
    let bytes = std::fs::read(path)?;
    #[derive(serde::Deserialize)]
    struct Header {
        dtype: String,
        data_offsets: [usize; 2],
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into()?) as usize;
    let header: std::collections::BTreeMap<String, Header> =
        serde_json::from_slice(&bytes[8..8 + header_len])?;
    let entry = header
        .get(key)
        .with_context(|| format!("tensor {key} missing"))?;
    ensure!(entry.dtype == "I64", "indices tensor is not I64");
    let start = entry.data_offsets[0];
    let end = entry.data_offsets[1];
    Ok(bytes[8 + header_len + start..8 + header_len + end]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| i64::from_le_bytes(*b))
        .collect())
}

fn has_key(path: &std::path::Path, key: &str) -> Result<bool> {
    let bytes = std::fs::read(path)?;
    let header_len = u64::from_le_bytes(bytes[0..8].try_into()?) as usize;
    let header: std::collections::BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(&bytes[8..8 + header_len])?;
    Ok(header.contains_key(key))
}

fn read_coords4(path: &std::path::Path, key: &str) -> Result<Vec<[i32; 4]>> {
    let bytes = std::fs::read(path)?;
    #[derive(serde::Deserialize)]
    struct Header {
        dtype: String,
        data_offsets: [usize; 2],
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into()?) as usize;
    let header: std::collections::BTreeMap<String, Header> =
        serde_json::from_slice(&bytes[8..8 + header_len])?;
    let entry = header
        .get(key)
        .with_context(|| format!("tensor {key} missing"))?;
    ensure!(entry.dtype == "I32", "coords tensor is not I32");
    let start = entry.data_offsets[0];
    let end = entry.data_offsets[1];
    let data = &bytes[8 + header_len + start..8 + header_len + end];
    ensure!(data.len() % 16 == 0, "coords tensor extent mismatch");
    Ok(data
        .as_chunks::<16>()
        .0
        .iter()
        .map(|b| {
            [
                i32::from_le_bytes(b[0..4].try_into().unwrap()),
                i32::from_le_bytes(b[4..8].try_into().unwrap()),
                i32::from_le_bytes(b[8..12].try_into().unwrap()),
                i32::from_le_bytes(b[12..16].try_into().unwrap()),
            ]
        })
        .collect())
}

#[test]
#[ignore = "TRELLIS.2 SS flow cells: FF_TRELLIS2_SS_CHECKPOINT FF_TRELLIS2_SS_FIXTURES FF_TRELLIS2_SS_OUTPUT, optional FF_TRELLIS2_SS_LIMIT_BYTES"]
fn ss_flow_cells_gpu() -> Result<()> {
    let checkpoint: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_SS_CHECKPOINT")
        .map(Into::into)
        .context("FF_TRELLIS2_SS_CHECKPOINT missing")?;
    let root: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_SS_FIXTURES")
        .map(Into::into)
        .context("FF_TRELLIS2_SS_FIXTURES missing")?;
    let out: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_SS_OUTPUT")
        .map(Into::into)
        .context("FF_TRELLIS2_SS_OUTPUT missing")?;
    std::fs::create_dir_all(&out)?;
    let floor: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("ss-floor-r3.json"))?)?;
    let cells = floor["cells"]
        .as_array()
        .context("SS floor cells missing")?;
    let tau = |id: &str| -> Result<(f64, f64)> {
        let cell = cells
            .iter()
            .find(|c| c["id"] == id)
            .with_context(|| format!("cell {id} missing"))?;
        Ok((
            cell["tau"]["max_abs"].as_f64().context("tau max_abs")?,
            cell["tau"]["rmse"].as_f64().context("tau rmse")?,
        ))
    };
    let metric = |a: &[f32], b: &[f32]| -> Result<(f64, f64)> {
        crate::numerics::verify::max_abs_rmse("trellis.pair", a, b)
    };
    let score = |native: &[f32],
                 reference: &[f32],
                 channels: usize,
                 id: &str,
                 defects: &mut usize|
     -> Result<()> {
        let (tau_max, tau_rmse) = tau(id)?;
        let (max_abs, rmse) = metric(native, reference)?;
        let width = native.len() / channels;
        let rotated: Vec<f32> = (0..native.len())
            .map(|index| {
                let channel = index / width;
                native[index - channel * width + ((channel + 1) % channels) * width]
            })
            .collect();
        let (control_max, control_rmse) = metric(native, &rotated)?;
        let pass = max_abs <= tau_max && rmse <= tau_rmse;
        let control_ok = control_max > 10.0 * tau_max && control_rmse > 10.0 * tau_rmse;
        println!(
            "TRELLIS2_SS_CELL id={id} max_abs={max_abs:.15e} rmse={rmse:.15e} tau_max={tau_max:.15e} tau_rmse={tau_rmse:.15e} control_max={control_max:.15e} control_rmse={control_rmse:.15e} result={}",
            if pass && control_ok { "PASS" } else { "DEFECT" }
        );
        *defects += usize::from(!pass) + usize::from(!control_ok);
        Ok(())
    };
    let device = Device::new(0)?;
    let ops = crate::backend::gpu::ops::common::Ops::new(&device.ctx)?;
    let mut blas = Blas::new(
        &device,
        &ops,
        &out,
        std::rc::Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
            true,
            "ss flow cells".into(),
        )),
    )?;
    let (free, total) = device.ctx.mem_get_info()?;
    let limit = match std::env::var("FF_TRELLIS2_SS_LIMIT_BYTES") {
        Ok(value) => value
            .trim()
            .parse::<usize>()
            .with_context(|| format!("invalid FF_TRELLIS2_SS_LIMIT_BYTES: {value}"))?,
        Err(_) => (total - total / 8).saturating_sub(total - free),
    };
    let mut defects = 0usize;
    let mut scored = 0usize;
    let mut bit_failures = 0usize;
    for fixture in ["cottage", "robot_crab"] {
        let cond: Vec<f32> = read_tensor(
            &root.join(format!(
                "conditioning-r0a/{fixture}-512-features.safetensors"
            )),
            "features",
        )?;
        // CFG runs pos (cond) then neg (zero context) per step; the final
        // step is unguided, so calls 2..=20 even carry the zero context.
        let neg_cond = vec![0f32; cond.len()];
        let mut flow = TrellisSsFlow::load(&device, &mut blas, &checkpoint, 1029, limit)?;
        let capture_dir = root.join(format!("ss-{fixture}-r0a"));
        for call in 1..=22 {
            let input = read_tensor(
                &capture_dir.join(format!("flow-call{call}-input.safetensors")),
                "x",
            )?;
            let t = read_tensor(
                &capture_dir.join(format!("flow-call{call}-input.safetensors")),
                "t",
            )?[0];
            ensure!(input.len() == 8 * 4096, "SS input extent");
            let mut rows = vec![0f32; 4096 * 8];
            for (index, value) in input.iter().enumerate() {
                rows[(index % 4096) * 8 + index / 4096] = *value;
            }
            let blocks: &[usize] = if [1, 11, 22].contains(&call) {
                &[0, 15, 29]
            } else {
                &[]
            };
            eprintln!(
                "STAGE lens: x={} cond={} rows={} width={} ctx={}",
                rows.len(),
                cond.len(),
                flow.rows,
                flow.width,
                flow.context_rows
            );
            let call_cond = if call % 2 == 0 && call < 22 {
                &neg_cond
            } else {
                &cond
            };
            // A unified pool's raw free bytes move with the page cache and with other consumers; the per-call
            // check reads this process's default-pool bytes there.
            let unified = device.unified_pool()?;
            let before_stage = if call == 2 {
                Some(if unified {
                    device.memory_used()?
                } else {
                    device.ctx.mem_get_info()?.0
                })
            } else {
                None
            };
            flow.stage(&blas, &rows, t, call_cond)?;
            flow.compute(&blas, blocks)?;
            let velocity = flow.read_velocity(&blas)?;
            let captured = flow.read_capture(blocks)?;
            if let Some(before) = before_stage {
                let after = if unified {
                    device.memory_used()?
                } else {
                    device.ctx.mem_get_info()?.0
                };
                ensure!(
                    after == before,
                    "per-call device allocation: {before} -> {after}"
                );
                println!("TRELLIS2_SS_STAGE_ALLOC stable=true bytes={after}");
            }
            let reference = read_tensor(
                &capture_dir.join(format!("flow-call{call}-velocity.safetensors")),
                "velocity",
            )?;
            let mut velocity_reference = vec![0f32; reference.len()];
            for (index, value) in reference.iter().enumerate() {
                velocity_reference[(index % 4096) * 8 + index / 4096] = *value;
            }
            score(
                &velocity,
                &velocity_reference,
                8,
                &format!("ss/{fixture}/flow-call{call}-velocity/velocity"),
                &mut defects,
            )?;
            scored += 1;
            for (slot, block) in blocks.iter().enumerate() {
                let stored = read_tensor(
                    &capture_dir.join(format!("flow-call{call}-block{block}.safetensors")),
                    "output",
                )?;
                score(
                    &captured[slot],
                    &stored,
                    1536,
                    &format!("ss/{fixture}/flow-call{call}-block{block}/output"),
                    &mut defects,
                )?;
                scored += 1;
            }
            let stream = &device.stream;
            stream.synchronize()?;
            flow.stage(&blas, &rows, t, call_cond)?;
            stream.begin_capture(
                cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )?;
            let launch = flow.compute(&blas, blocks);
            let graph = crate::backend::gpu::ops::linear::skinny_fault::end_capture(
                stream.clone(),
                cudarc::driver::sys::CUgraphInstantiate_flags(0),
            );
            launch?;
            let graph = graph.context("empty SS graph")?;
            graph.as_ref().context("SS graph missing")?.launch()?;
            stream.synchronize()?;
            let replay_velocity = flow.read_velocity(&blas)?;
            let identical = velocity
                .iter()
                .zip(&replay_velocity)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            println!(
                "TRELLIS2_SS_GRAPH_EAGER_IDENTICAL fixture={fixture} call={call} bits={identical}"
            );
            bit_failures += usize::from(!identical);
        }
    }
    ensure!(
        defects == 0 && bit_failures == 0,
        "TRELLIS.2 SS flow cells gate: {defects} defects, {bit_failures} graph mismatches"
    );
    println!(
        "PASS TRELLIS2_SS_FLOW cells={scored} fixtures=2 calls=22 graph_eager_bit_identical=true"
    );
    Ok(())
}

#[ignore = "TRELLIS.2 SS sampler and decode: FF_TRELLIS2_SS_CHECKPOINT FF_TRELLIS2_SS_FIXTURES FF_TRELLIS2_SS_OUTPUT FF_TRELLIS_IMAGE_MODEL FLYINGFISH_RUNTIME_DIR, optional FF_TRELLIS2_SS_LIMIT_BYTES"]
#[test]
fn ss_sample_decode_cells_gpu() -> Result<()> {
    let checkpoint: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_SS_CHECKPOINT")
        .map(Into::into)
        .context("FF_TRELLIS2_SS_CHECKPOINT missing")?;
    ensure!(
        checkpoint.is_file(),
        "SS flow checkpoint not found: {}",
        checkpoint.display()
    );
    let root: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_SS_FIXTURES")
        .map(Into::into)
        .context("FF_TRELLIS2_SS_FIXTURES missing")?;
    let image_model: std::path::PathBuf = std::env::var_os("FF_TRELLIS_IMAGE_MODEL")
        .map(Into::into)
        .context("FF_TRELLIS_IMAGE_MODEL missing")?;
    let runtime = std::path::PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
    );
    let sampler_floor: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("sampler-floor-r1/floor.json"))?)?;
    let sampler_cells = sampler_floor["cells"]
        .as_array()
        .context("sampler floor cells missing")?;
    let ss_floor: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("ss-floor-r3.json"))?)?;
    let ss_cells = ss_floor["cells"]
        .as_array()
        .context("SS floor cells missing")?;
    let tau_of = |cells: &[serde_json::Value], id: &str| -> Result<(f64, f64)> {
        let cell = cells
            .iter()
            .find(|c| c["id"] == id)
            .with_context(|| format!("cell {id} missing"))?;
        Ok((
            cell["tau"]["max_abs"].as_f64().context("tau max_abs")?,
            cell["tau"]["rmse"].as_f64().context("tau rmse")?,
        ))
    };
    let metric = |a: &[f32], b: &[f32]| -> Result<(f64, f64)> {
        crate::numerics::verify::max_abs_rmse("trellis.pair", a, b)
    };
    let device = Device::new(0)?;
    let (free, total) = device.ctx.mem_get_info()?;
    let limit = match std::env::var("FF_TRELLIS2_SS_LIMIT_BYTES") {
        Ok(value) => value
            .trim()
            .parse::<usize>()
            .with_context(|| format!("invalid FF_TRELLIS2_SS_LIMIT_BYTES: {value}"))?,
        Err(_) => (total - total / 8).saturating_sub(total - free),
    };
    let mut defects = 0usize;
    let mut scored = 0usize;
    let rows = 4096usize;
    for fixture in ["cottage", "robot_crab"] {
        let record = root.join(format!("ss-{fixture}-r0a"));
        let mut noise = vec![0f32; rows * 8];
        {
            let stored = read_tensor(&record.join("sampler-input.safetensors"), "noise")?;
            for (index, value) in stored.iter().enumerate() {
                noise[(index % rows) * 8 + index / rows] = *value;
            }
        }
        let stored_neg: Vec<f32> =
            read_tensor(&record.join("sampler-input.safetensors"), "neg_cond")?;
        ensure!(
            stored_neg.iter().all(|v| v.to_bits() == 0),
            "stored unguided context is not all-zero bits"
        );
        // The frozen state cells price the Euler blend given the
        // reference model outputs (the captured per-call velocities),
        // not the native model difference, which the flow cells bound.
        let mut velocities = Vec::new();
        for call in 1..=22 {
            let stored = read_tensor(
                &record.join(format!("flow-call{call}-velocity.safetensors")),
                "velocity",
            )?;
            let mut row_major = vec![0f32; rows * 8];
            for (index, value) in stored.iter().enumerate() {
                row_major[(index % rows) * 8 + index / rows] = *value;
            }
            velocities.push(row_major);
        }
        let times = crate::backend::gpu::models::pixal3d::schedule(false, 12);
        let mut sampler =
            crate::backend::gpu::models::pixal3d::Sampler::new(&device, &noise, true)?;
        let mut call = 0usize;
        let mut previous = noise.clone();
        for step in 0..12 {
            let t = times[step];
            device
                .stream
                .memcpy_htod(&velocities[call], &mut sampler.positive)
                .map_err(anyhow::Error::from)?;
            call += 1;
            if (0.6..=1.0).contains(&t) {
                let branch = sampler
                    .negative
                    .as_mut()
                    .context("CFG branch buffer missing")?;
                device
                    .stream
                    .memcpy_htod(&velocities[call], branch)
                    .map_err(anyhow::Error::from)?;
                call += 1;
            }
            sampler.step(&device, t, times[step + 1], false)?;
            let state: Vec<f32> = device.stream.clone_dtoh(&sampler.state)?.to_vec();
            let stored = read_tensor(
                &record.join("sampler-output.safetensors"),
                &format!("state{}", step + 1),
            )?;
            let mut reference = vec![0f32; rows * 8];
            for (index, value) in stored.iter().enumerate() {
                reference[(index % rows) * 8 + index / rows] = *value;
            }
            let id = format!("sampler/ss-{fixture}-r0a/state{}", step + 1);
            let (tau_max, tau_rmse) = tau_of(sampler_cells, &id)?;
            let (max_abs, rmse) = metric(&state, &reference)?;
            let flipped: Vec<f32> = state
                .iter()
                .zip(previous.iter())
                .map(|(s, p)| 2.0 * p - s)
                .collect();
            let (control_max, control_rmse) = metric(&state, &flipped)?;
            let pass = max_abs <= tau_max && rmse <= tau_rmse;
            let control_ok = control_max > 10.0 * tau_max && control_rmse > 10.0 * tau_rmse;
            println!(
                "TRELLIS2_SS_SAMPLE id={id} max_abs={max_abs:.15e} rmse={rmse:.15e} tau_max={tau_max:.15e} tau_rmse={tau_rmse:.15e} control_max={control_max:.15e} control_rmse={control_rmse:.15e} result={}",
                if pass && control_ok { "PASS" } else { "DEFECT" }
            );
            scored += 1;
            defects += usize::from(!pass) + usize::from(!control_ok);
            previous = state;
        }
        ensure!(call == 22, "captured velocity call count mismatch: {call}");
        let decoder = crate::backend::gpu::models::pixal3d::PixalDecoder::open(
            &device,
            &image_model,
            crate::models::pixal3d::DecoderKind::Structure,
            &runtime,
            limit,
        )?;
        let latent = read_tensor(&record.join("decoder-final.safetensors"), "latent")?;
        let logits = decoder.structure(&latent)?;
        let reference = read_tensor(&record.join("decoder-final.safetensors"), "logits")?;
        for id in [
            format!("ss/{fixture}/decoder-final/logits"),
            format!("ss/{fixture}/decoder-out_layer.2/output"),
        ] {
            let (tau_max, tau_rmse) = tau_of(ss_cells, &id)?;
            let (max_abs, rmse) = metric(&logits, &reference)?;
            let flipped: Vec<f32> = logits.iter().map(|v| -v).collect();
            let (control_max, control_rmse) = metric(&logits, &flipped)?;
            let pass = max_abs <= tau_max && rmse <= tau_rmse;
            let control_ok = control_max > 10.0 * tau_max && control_rmse > 10.0 * tau_rmse;
            println!(
                "TRELLIS2_SS_DECODE id={id} max_abs={max_abs:.15e} rmse={rmse:.15e} tau_max={tau_max:.15e} tau_rmse={tau_rmse:.15e} control_max={control_max:.15e} control_rmse={control_rmse:.15e} result={}",
                if pass && control_ok { "PASS" } else { "DEFECT" }
            );
            scored += 1;
            defects += usize::from(!pass) + usize::from(!control_ok);
        }
    }
    ensure!(
        defects == 0,
        "TRELLIS.2 SS sampler/decode gate: {defects} defects over {scored} cells"
    );
    println!("PASS TRELLIS2_SS_SAMPLE_DECODE cells={scored} fixtures=2 states=12");
    Ok(())
}

#[ignore = "TRELLIS.2 SLAT flow cells: FF_TRELLIS2_MODEL FF_TRELLIS2_SLAT_FIXTURES FF_TRELLIS2_SLAT_OUTPUT FLYINGFISH_RUNTIME_DIR, optional FF_TRELLIS2_SS_LIMIT_BYTES"]
#[test]
fn slat_flow_cells_gpu() -> Result<()> {
    let model: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_MODEL")
        .map(Into::into)
        .context("FF_TRELLIS2_MODEL missing")?;
    let root: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_SLAT_FIXTURES")
        .map(Into::into)
        .context("FF_TRELLIS2_SLAT_FIXTURES missing")?;
    let out: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_SLAT_OUTPUT")
        .map(Into::into)
        .context("FF_TRELLIS2_SLAT_OUTPUT missing")?;
    std::fs::create_dir_all(&out)?;
    let runtime = std::path::PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
    );
    let device = Device::new(0)?;
    // Published BF16 weights store and compute as FP16 below sm80; the flow gate reads the FP16 floor and record there.
    let fp16 = device.info.arch.fp16_stored_half();
    let (floor_file, record) = if fp16 {
        ("flow-floor-fp16-r1.json", "-fp16-r0a")
    } else {
        ("flow-floor-r2.json", "-r0a")
    };
    println!("TRELLIS2_SLAT_FLOW_SET floor_file={floor_file} record_suffix={record}");
    let cells = slat_flow_cells(&root, floor_file)?;
    let tau_of = |id: &str| -> Result<(f64, f64)> {
        let cell = cells
            .iter()
            .find(|c| c["id"] == id)
            .with_context(|| format!("cell {id} missing"))?;
        Ok((
            cell["tau"]["max_abs"].as_f64().context("tau max_abs")?,
            cell["tau"]["rmse"].as_f64().context("tau rmse")?,
        ))
    };
    let metric = |a: &[f32], b: &[f32]| -> Result<(f64, f64)> {
        crate::numerics::verify::max_abs_rmse("trellis.pair", a, b)
    };
    let ops = crate::backend::gpu::ops::common::Ops::new(&device.ctx)?;
    let mut blas = Blas::new(
        &device,
        &ops,
        &runtime,
        std::rc::Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
            false,
            "SLAT flow cells".into(),
        )),
    )?;
    let (free, total) = device.ctx.mem_get_info()?;
    let limit = match std::env::var("FF_TRELLIS2_SS_LIMIT_BYTES") {
        Ok(value) => value
            .trim()
            .parse::<usize>()
            .with_context(|| format!("invalid FF_TRELLIS2_SS_LIMIT_BYTES: {value}"))?,
        Err(_) => (total - total / 8).saturating_sub(total - free),
    };
    let pipeline: serde_json::Value =
        serde_json::from_slice(&std::fs::read(model.join("pipeline.json"))?)?;
    let models = &pipeline["args"]["models"];
    let mut tally = SlatFlowTally::default();
    let scope = slat_scope();
    let cases = slat_flow_cases(&scope)?;
    // Below sm80 the bound of the maximum absolute error carries the allowance of the arms of the floor over the cells
    // in scope; elsewhere every cell over a bound is a defect.
    let scoped: Vec<&serde_json::Value> = cells
        .iter()
        .filter(|cell| {
            let case = cell["id"]
                .as_str()
                .map(slat_flow_cell_case)
                .unwrap_or_default();
            scope.is_empty() || scope.contains(&case.to_owned())
        })
        .collect();
    let allowance = if fp16 {
        slat_flow_allowance(&scoped, "r0a")?
    } else {
        SlatFlowAllowance::ZERO
    };
    println!(
        "TRELLIS2_SLAT_FLOW_RULE cells={} max_abs_cells_allowed={} max_abs_share_allowed={:.4} arms_over_rmse={} arms={}",
        scoped.len(),
        allowance.over_max_abs,
        allowance.share_max_abs,
        allowance.over_rmse,
        allowance.arms.join(",")
    );
    for &(kind, fixture, resolution) in cases.iter().copied() {
        let case = slat_flow_case_name(kind, fixture, resolution);
        let dir = root.join(format!("{case}{record}"));
        let metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("metadata.json"))?)?;
        let checkpoint_key = metadata["checkpoint"].as_str().context("checkpoint key")?;
        let checkpoint = model.join(format!(
            "ckpts/{}.safetensors",
            models[checkpoint_key]
                .as_str()
                .context("pipeline model entry missing")?
                .trim_start_matches("ckpts/")
        ));
        let context_rows = metadata["context_rows"].as_u64().context("context rows")? as usize;
        let calls = metadata["forwards"].as_u64().context("forwards")? as usize;
        let captures = slat_flow_captures(&slat_flow_case_ids(&cells, &case), &case, calls)?;
        let sites = read_coords(&dir.join("sampler-input.safetensors"), "noise.coords")?;
        let concat = if kind == "tex" {
            Some(read_tensor(
                &dir.join("sampler-input.safetensors"),
                "concat_cond.features",
            )?)
        } else {
            None
        };
        let cond: Vec<f32> = read_tensor(&dir.join("sampler-input.safetensors"), "cond")?;
        let mut flow = TrellisSsFlow::load_flow(
            &device,
            &mut blas,
            &checkpoint,
            &sites,
            context_rows,
            limit,
            kind == "shape",
        )?;
        // Call order from the published schedule: a guided step issues
        // pos then neg (zero context) inside the guidance interval; a
        // step outside it issues a single pos call. The texture sampler
        // runs strength 1.0: one pos call per step, no branch.
        let times = crate::backend::gpu::models::pixal3d::schedule(true, 12);
        let mut branch: Vec<bool> = Vec::new();
        if kind == "tex" {
            branch = vec![false; 12];
        } else {
            for t in &times[..12] {
                branch.push(false);
                if (0.6..=1.0).contains(t) {
                    branch.push(true);
                }
            }
        }
        ensure!(
            branch.len() == calls,
            "schedule call count {} differs from forwards {calls}",
            branch.len()
        );
        for call in 1..=calls {
            let input_path = if dir
                .join(format!("flow-call{call}-input.safetensors"))
                .exists()
            {
                dir.join(format!("flow-call{call}-input.safetensors"))
            } else {
                dir.join(format!("call{call}-input.safetensors"))
            };
            let input = read_tensor(&input_path, "x.features")?;
            let t = read_tensor(&dir.join(format!("call{call}-input.safetensors")), "t")?[0];
            let mut x = input.clone();
            if let Some(concat) = &concat {
                let rows = input.len() / 32;
                x = (0..rows * 64)
                    .map(|i| {
                        let row = i / 64;
                        let channel = i % 64;
                        if channel < 32 {
                            input[row * 32 + channel]
                        } else {
                            concat[row * 32 + channel - 32]
                        }
                    })
                    .collect();
            }
            let blocks: Vec<usize> = if captures.contains(&call) {
                SLAT_FLOW_BLOCKS.to_vec()
            } else {
                Vec::new()
            };
            let guidance: Vec<f32> = if branch[call - 1] {
                vec![0f32; cond.len()]
            } else {
                cond.clone()
            };
            let (velocity, captures) = flow.velocity(&blas, &x, t, &guidance, &blocks)?;
            let reference = read_tensor(
                &dir.join(format!("call{call}-velocity.safetensors")),
                "velocity.features",
            )?;
            let id = slat_flow_velocity_id(&case, call);
            let tau = tau_of(&id)?;
            let (max_abs, rmse) = metric(&velocity, &reference)?;
            let (control_max_abs, control_rmse) =
                metric(&velocity, &rotate_row_channels(&velocity, 32))?;
            tally.score(
                &id,
                [max_abs, rmse, control_max_abs, control_rmse],
                tau,
                &allowance,
            );
            for (slot, block) in blocks.iter().enumerate() {
                let path = dir.join(format!("call{call}-block{block}.safetensors"));
                let id = slat_flow_block_id(&case, call, *block);
                let reference = read_tensor(&path, "output.features")?;
                let candidate = if has_key(&path, "output.row_indices")? {
                    let full_rows = read_i64(&path, "output.full_rows")?;
                    let row_indices = read_i64(&path, "output.row_indices")?;
                    let stored_coords = read_coords(&path, "output.coords")?;
                    let subset_coords: Option<Vec<[i32; 3]>> = row_indices
                        .iter()
                        .map(|&r| usize::try_from(r).ok().and_then(|i| sites.get(i).copied()))
                        .collect();
                    let full_ok = full_rows.as_slice() == [sites.len() as i64];
                    let coords_ok = subset_coords.as_deref() == Some(stored_coords.as_slice());
                    if !full_ok || !coords_ok {
                        tally.defect(
                            &id,
                            "indexed_coords_mismatch",
                            stored_coords.len(),
                            sites.len(),
                        );
                        continue;
                    }
                    gather_indexed_rows(&captures[slot], sites.len(), 1536, &row_indices)?
                } else {
                    if has_key(&path, "output.coords")?
                        && read_coords(&path, "output.coords")? != sites
                    {
                        tally.defect(
                            &id,
                            "coords_mismatch",
                            reference.len() / 1536,
                            captures[slot].len() / 1536,
                        );
                        continue;
                    }
                    captures[slot].clone()
                };
                if reference.len() != candidate.len() {
                    tally.defect(
                        &id,
                        "extent_mismatch",
                        reference.len() / 1536,
                        candidate.len() / 1536,
                    );
                    continue;
                }
                let tau = tau_of(&id)?;
                let (max_abs, rmse) = metric(&candidate, &reference)?;
                let (control_max_abs, control_rmse) =
                    metric(&candidate, &rotate_row_channels(&candidate, 1536))?;
                tally.score(
                    &id,
                    [max_abs, rmse, control_max_abs, control_rmse],
                    tau,
                    &allowance,
                );
            }
        }
    }
    let skipped = scoped.len().saturating_sub(tally.scored);
    tally.verdict(&allowance, skipped, cases.len())?;
    println!(
        "PASS TRELLIS2_SLAT_FLOW cells={} skipped={skipped} control_defects={} cases={}",
        tally.scored,
        tally.control_defects,
        cases.len()
    );
    Ok(())
}

#[ignore = "TRELLIS.2 SLAT sampler cells: FF_TRELLIS2_MODEL FF_TRELLIS2_SLAT_FIXTURES FF_TRELLIS2_SLAT_OUTPUT FLYINGFISH_RUNTIME_DIR, optional FF_TRELLIS2_SS_LIMIT_BYTES FF_TRELLIS2_SLAT_CASES"]
#[test]
fn slat_sample_cells_gpu() -> Result<()> {
    let model: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_MODEL")
        .map(Into::into)
        .context("FF_TRELLIS2_MODEL missing")?;
    let root: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_SLAT_FIXTURES")
        .map(Into::into)
        .context("FF_TRELLIS2_SLAT_FIXTURES missing")?;
    let out: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_SLAT_OUTPUT")
        .map(Into::into)
        .context("FF_TRELLIS2_SLAT_OUTPUT missing")?;
    std::fs::create_dir_all(&out)?;
    let runtime = std::path::PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
    );
    let floor: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("sampler-floor-r1/floor.json"))?)?;
    let cells = floor["cells"]
        .as_array()
        .context("sampler floor cells missing")?;
    let tau_of = |id: &str| -> Result<(f64, f64)> {
        let cell = cells
            .iter()
            .find(|c| c["id"] == id)
            .with_context(|| format!("cell {id} missing"))?;
        Ok((
            cell["tau"]["max_abs"].as_f64().context("tau max_abs")?,
            cell["tau"]["rmse"].as_f64().context("tau rmse")?,
        ))
    };
    let metric = |a: &[f32], b: &[f32]| -> Result<(f64, f64)> {
        crate::numerics::verify::max_abs_rmse("trellis.pair", a, b)
    };
    let pipeline: serde_json::Value =
        serde_json::from_slice(&std::fs::read(model.join("pipeline.json"))?)?;
    let models = &pipeline["args"]["models"];
    let device = Device::new(0)?;
    let ops = crate::backend::gpu::ops::common::Ops::new(&device.ctx)?;
    let mut blas = Blas::new(
        &device,
        &ops,
        &runtime,
        std::rc::Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
            false,
            "SLAT sampler cells".into(),
        )),
    )?;
    let (free, total) = device.ctx.mem_get_info()?;
    let limit = match std::env::var("FF_TRELLIS2_SS_LIMIT_BYTES") {
        Ok(value) => value
            .trim()
            .parse::<usize>()
            .with_context(|| format!("invalid FF_TRELLIS2_SS_LIMIT_BYTES: {value}"))?,
        Err(_) => (total - total / 8).saturating_sub(total - free),
    };
    let mut defects = 0usize;
    let mut scored = 0usize;
    let mut cases_run = 0usize;
    let scope: Vec<String> = std::env::var("FF_TRELLIS2_SLAT_CASES")
        .map(|value| {
            value
                .split(',')
                .map(str::trim)
                .filter(|token| !token.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    for case in [
        ("shape", "cottage", "512"),
        ("shape", "robot_crab", "512"),
        ("tex", "cottage", "512"),
        ("tex", "robot_crab", "512"),
        ("shape", "cottage", "1024"),
        ("shape", "robot_crab", "1024"),
        ("tex", "cottage", "1024"),
        ("tex", "robot_crab", "1024"),
        ("shape", "cottage", "1024cascade"),
        ("shape", "robot_crab", "1024cascade"),
        ("tex", "cottage", "1024cascade"),
        ("tex", "robot_crab", "1024cascade"),
        ("shape", "cottage", "1536cascade"),
        ("shape", "robot_crab", "1536cascade"),
        ("tex", "cottage", "1536cascade"),
        ("tex", "robot_crab", "1536cascade"),
    ] {
        let (kind, fixture, resolution) = case;
        let name = format!("{kind}-{fixture}-{resolution}");
        if !scope.is_empty() && !scope.contains(&name) {
            continue;
        }
        cases_run += 1;
        let dir = root.join(format!("{name}-r0a"));
        let metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("metadata.json"))?)?;
        let checkpoint_key = metadata["checkpoint"].as_str().context("checkpoint key")?;
        let context_rows = metadata["context_rows"].as_u64().context("context rows")? as usize;
        let forwards = metadata["forwards"].as_u64().context("forwards")? as usize;
        let sites = read_coords(&dir.join("sampler-input.safetensors"), "noise.coords")?;
        let noise = read_tensor(&dir.join("sampler-input.safetensors"), "noise.features")?;
        let cond: Vec<f32> = read_tensor(&dir.join("sampler-input.safetensors"), "cond")?;
        ensure!(
            cond.len() == context_rows * 1024,
            "context extent mismatch on {name}"
        );
        // The frozen state cells price the Euler blend given the
        // reference model outputs (the captured per-call velocities);
        // the native model difference is bounded by the flow cells.
        let mut velocities = Vec::with_capacity(forwards);
        for call in 1..=forwards {
            velocities.push(read_tensor(
                &dir.join(format!("call{call}-velocity.safetensors")),
                "velocity.features",
            )?);
        }
        let guided = kind == "shape";
        if guided {
            let stored_neg: Vec<f32> =
                read_tensor(&dir.join("sampler-input.safetensors"), "neg_cond")?;
            ensure!(
                stored_neg.iter().all(|v| v.to_bits() == 0),
                "stored unguided context is not all-zero bits on {name}"
            );
        }
        let times = crate::backend::gpu::models::pixal3d::schedule(true, 12);
        let mut sampler =
            crate::backend::gpu::models::pixal3d::Sampler::new(&device, &noise, guided)?;
        let mut call = 0usize;
        let mut previous = noise.clone();
        for step in 0..12 {
            let t = times[step];
            device
                .stream
                .memcpy_htod(&velocities[call], &mut sampler.positive)
                .map_err(anyhow::Error::from)?;
            call += 1;
            if guided && (0.6..=1.0).contains(&t) {
                let branch = sampler
                    .negative
                    .as_mut()
                    .context("CFG branch buffer missing")?;
                device
                    .stream
                    .memcpy_htod(&velocities[call], branch)
                    .map_err(anyhow::Error::from)?;
                call += 1;
            }
            sampler.step(&device, t, times[step + 1], true)?;
            let state: Vec<f32> = device.stream.clone_dtoh(&sampler.state)?.to_vec();
            let reference = read_tensor(
                &dir.join("sampler-output.safetensors"),
                &format!("state{}.features", step + 1),
            )?;
            let id = format!("sampler/{name}-r0a/state{}", step + 1);
            let (tau_max, tau_rmse) = tau_of(&id)?;
            let (max_abs, rmse) = metric(&state, &reference)?;
            let flipped: Vec<f32> = state
                .iter()
                .zip(previous.iter())
                .map(|(s, p)| 2.0 * p - s)
                .collect();
            let (control_max, control_rmse) = metric(&state, &flipped)?;
            let pass = max_abs <= tau_max && rmse <= tau_rmse;
            let control_ok = control_max > 10.0 * tau_max && control_rmse > 10.0 * tau_rmse;
            println!(
                "TRELLIS2_SLAT_SAMPLE id={id} max_abs={max_abs:.15e} rmse={rmse:.15e} tau_max={tau_max:.15e} tau_rmse={tau_rmse:.15e} control_max={control_max:.15e} control_rmse={control_rmse:.15e} result={}",
                if pass && control_ok { "PASS" } else { "DEFECT" }
            );
            scored += 1;
            defects += usize::from(!pass) + usize::from(!control_ok);
            previous = state;
        }
        ensure!(
            call == forwards,
            "schedule call count {call} differs from forwards {forwards} on {name}"
        );
        let normalization = &pipeline["args"][format!("{kind}_slat_normalization")];
        let mean = normalization["mean"]
            .as_array()
            .context("normalization mean missing")?;
        let std = normalization["std"]
            .as_array()
            .context("normalization std missing")?;
        ensure!(
            mean.len() == 32 && std.len() == 32,
            "normalization channels are not the published 32"
        );
        let mean: Vec<f32> = mean
            .iter()
            .filter_map(|v| v.as_f64().map(|v| v as f32))
            .collect();
        let std: Vec<f32> = std
            .iter()
            .filter_map(|v| v.as_f64().map(|v| v as f32))
            .collect();
        let channels = noise.len() / sites.len();
        // The frozen normalization taus price the affine arithmetic on
        // the captured state12 (every floor arm recomputed the affine
        // from the same stored tensor), not the sampler replay residual,
        // which the state cells score separately.
        let stored_state =
            read_tensor(&dir.join("sampler-output.safetensors"), "state12.features")?;
        let slat = normalize_slat(&stored_state, &mean, &std);
        let reference = read_tensor(&dir.join("stage-output.safetensors"), "slat.features")?;
        let mut omitted = slat.clone();
        for row in 0..sites.len() {
            omitted[row * channels] = stored_state[row * channels];
        }
        let id = format!("normalization/{name}-r0a");
        let (tau_max, tau_rmse) = tau_of(&id)?;
        let (max_abs, rmse) = metric(&slat, &reference)?;
        let (control_max, control_rmse) = metric(&slat, &omitted)?;
        let pass = max_abs <= tau_max && rmse <= tau_rmse;
        let control_ok = control_max > 10.0 * tau_max && control_rmse > 10.0 * tau_rmse;
        println!(
            "TRELLIS2_SLAT_NORMALIZE id={id} max_abs={max_abs:.15e} rmse={rmse:.15e} tau_max={tau_max:.15e} tau_rmse={tau_rmse:.15e} control_max={control_max:.15e} control_rmse={control_rmse:.15e} result={}",
            if pass && control_ok { "PASS" } else { "DEFECT" }
        );
        scored += 1;
        defects += usize::from(!pass) + usize::from(!control_ok);
        if name == "shape-cottage-512" || name == "tex-cottage-512" {
            let checkpoint = model.join(format!(
                "ckpts/{}.safetensors",
                models[checkpoint_key]
                    .as_str()
                    .context("pipeline model entry missing")?
                    .trim_start_matches("ckpts/")
            ));
            let concat = if kind == "tex" {
                Some(read_tensor(
                    &dir.join("sampler-input.safetensors"),
                    "concat_cond.features",
                )?)
            } else {
                None
            };
            let mut flow = TrellisSsFlow::load_flow(
                &device,
                &mut blas,
                &checkpoint,
                &sites,
                context_rows,
                limit,
                kind == "shape",
            )?;
            let (_, states) = flow.sample(
                &blas,
                &noise,
                &cond,
                StageSampling {
                    sparse: true,
                    guided,
                    concat: concat.as_deref(),
                },
                true,
            )?;
            let stored_states: Vec<Vec<f32>> = (1..=12)
                .map(|step| {
                    read_tensor(
                        &dir.join("sampler-output.safetensors"),
                        &format!("state{step}.features"),
                    )
                })
                .collect::<Result<_>>()?;
            let drift: Vec<f64> = states
                .iter()
                .zip(&stored_states)
                .map(|(state, stored)| metric(state, stored).map(|(m, _)| m))
                .collect::<Result<_>>()?;
            println!(
                "TRELLIS2_SLAT_NATIVE_LOOP case={name} calls={forwards} states={} final_state_drift={:.15e} worst_intermediate={:.15e}",
                drift.len(),
                drift[11],
                drift[..11].iter().copied().fold(f64::MIN, f64::max)
            );
        }
    }
    ensure!(
        defects == 0,
        "TRELLIS.2 SLAT sampler gate: {defects} defects over {scored} cells"
    );
    ensure!(
        cases_run > 0,
        "TRELLIS.2 SLAT sampler gate: no cases matched"
    );
    println!("PASS TRELLIS2_SLAT_SAMPLE cells={scored} cases={cases_run}");
    Ok(())
}
#[ignore = "TRELLIS.2 SLAT decoder cells: FF_TRELLIS2_MODEL FF_TRELLIS2_SLAT_FIXTURES FF_TRELLIS2_SLAT_OUTPUT FLYINGFISH_RUNTIME_DIR, optional FF_TRELLIS2_SS_LIMIT_BYTES FF_TRELLIS2_SLAT_CASES"]
#[test]
fn slat_decoder_cells_gpu() -> Result<()> {
    let model: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_MODEL")
        .map(Into::into)
        .context("FF_TRELLIS2_MODEL missing")?;
    let root: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_SLAT_FIXTURES")
        .map(Into::into)
        .context("FF_TRELLIS2_SLAT_FIXTURES missing")?;
    let out: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_SLAT_OUTPUT")
        .map(Into::into)
        .context("FF_TRELLIS2_SLAT_OUTPUT missing")?;
    std::fs::create_dir_all(&out)?;
    let runtime = std::path::PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
    );
    let floor: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("decoder-floor-mlp32-r2.json"))?)?;
    let cells = floor["cells"]
        .as_array()
        .context("decoder floor cells missing")?;
    let tau_of = |id: &str| -> Result<(f64, f64)> {
        let cell = cells
            .iter()
            .find(|c| c["id"] == id)
            .with_context(|| format!("cell {id} missing"))?;
        Ok((
            cell["tau"]["max_abs"].as_f64().context("tau max_abs")?,
            cell["tau"]["rmse"].as_f64().context("tau rmse")?,
        ))
    };
    let metric = |a: &[f32], b: &[f32]| -> Result<(f64, f64)> {
        crate::numerics::verify::max_abs_rmse("trellis.pair", a, b)
    };
    let device = Device::new(0)?;
    let (free, total) = device.ctx.mem_get_info()?;
    let limit = match std::env::var("FF_TRELLIS2_SS_LIMIT_BYTES") {
        Ok(value) => value
            .trim()
            .parse::<usize>()
            .with_context(|| format!("invalid FF_TRELLIS2_SS_LIMIT_BYTES: {value}"))?,
        Err(_) => (total - total / 8).saturating_sub(total - free),
    };
    let scope: Vec<String> = std::env::var("FF_TRELLIS2_SLAT_CASES")
        .map(|value| {
            value
                .split(',')
                .map(str::trim)
                .filter(|token| !token.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let mut defects = 0usize;
    let mut scored = 0usize;
    let mut skipped = 0usize;
    let mut cases_run = 0usize;
    for kind in ["shape", "tex"] {
        let mut in_scope = false;
        for case in [
            ("cottage", "512"),
            ("robot_crab", "512"),
            ("cottage", "1024"),
            ("robot_crab", "1024"),
            ("cottage", "1024cascade"),
            ("robot_crab", "1024cascade"),
            ("cottage", "1536cascade"),
            ("robot_crab", "1536cascade"),
        ] {
            let name = format!("{kind}-{}-{}", case.0, case.1);
            if !scope.is_empty() && !scope.contains(&name) {
                continue;
            }
            in_scope = true;
            let decoder_kind = if kind == "shape" {
                crate::models::pixal3d::DecoderKind::Shape
            } else {
                crate::models::pixal3d::DecoderKind::Texture
            };
            let device = device.clone();
            let mut decoder = crate::backend::gpu::models::pixal3d::PixalDecoder::open(
                &device,
                &model,
                decoder_kind,
                &runtime,
                limit,
            )?;
            decoder.bind_reference_f16();
            cases_run += 1;
            let dir = root.join(format!("decode-{name}-r0a"));
            let stage_output = root.join(format!("{name}-r0a/stage-output.safetensors"));
            let coordinates = read_coords4(&stage_output, "slat.coords")?;
            let latent = read_tensor(&stage_output, "slat.features")?;
            let shape_dir = root.join(format!("decode-shape-{}-{}-r0a", case.0, case.1));
            let guides: Vec<crate::backend::gpu::models::pixal3d::SparseDecoderOutput> = (0..4)
                .map(|stage| {
                    let path = shape_dir.join(format!("subdivision{stage}.safetensors"));
                    Ok(crate::backend::gpu::models::pixal3d::SparseDecoderOutput {
                        coordinates: read_coords4(&path, "coords")?,
                        features: read_tensor(&path, "features")?,
                        channels: 8,
                    })
                })
                .collect::<Result<_>>()?;
            let forced_stages: Vec<crate::backend::gpu::models::pixal3d::SparseDecoderOutput> = (0
                ..4)
                .map(|stage| {
                    let path = dir.join(format!("stage{stage}-input.safetensors"));
                    Ok(crate::backend::gpu::models::pixal3d::SparseDecoderOutput {
                        coordinates: read_coords4(&path, "coords")?,
                        features: read_tensor(&path, "features")?,
                        channels: 1024 >> stage,
                    })
                })
                .collect::<Result<_>>()?;
            let mut block_cells = 0usize;
            let mut stage_cells = 0usize;
            let mut subdivision_cells = 0usize;
            let mut head_cells = 0usize;
            let mut field_cells = 0usize;
            let mut stage3_divergent = false;
            let score = |id: &str,
                         coordinates: &[[i32; 4]],
                         features: &[f32],
                         stored: &[f32],
                         defects: &mut usize,
                         scored: &mut usize|
             -> Result<()> {
                let (tau_max, tau_rmse) = tau_of(id)?;
                let (max_abs, rmse) = metric(features, stored)?;
                let width = features.len() / coordinates.len();
                let control = rotate_row_channels(features, width);
                let (control_max, control_rmse) = metric(features, &control)?;
                let pass = max_abs <= tau_max && rmse <= tau_rmse;
                let control_ok =
                    slat_control_detected(control_max, control_rmse, tau_max, tau_rmse);
                println!(
                    "TRELLIS2_SLAT_DECODE id={id} max_abs={max_abs:.15e} rmse={rmse:.15e} tau_max={tau_max:.15e} tau_rmse={tau_rmse:.15e} control_max={control_max:.15e} control_rmse={control_rmse:.15e} result={}",
                    if pass && control_ok { "PASS" } else { "DEFECT" }
                );
                *scored += 1;
                *defects += usize::from(!pass) + usize::from(!control_ok);
                Ok(())
            };
            crate::backend::gpu::models::pixal3d::tests::decode_tapped(
                &decoder,
                coordinates.clone(),
                &latent,
                &guides,
                Some(&forced_stages),
                |tap| match tap {
                    crate::backend::gpu::models::pixal3d::tests::DecodeTap::Block0 {
                        stage,
                        coordinates,
                        features,
                    } => {
                        block_cells += 1;
                        let path = dir.join(format!("stage{stage}-block0.safetensors"));
                        let rows = if has_key(&path, "row_indices")? {
                            read_i64(&path, "row_indices")?
                        } else {
                            (0..coordinates.len() as i64).collect::<Vec<i64>>()
                        };
                        let width = features.len() / coordinates.len();
                        let subset_coords: Vec<[i32; 4]> =
                            rows.iter().map(|&r| coordinates[r as usize]).collect();
                        let stored_coords = read_coords4(&path, "coords")?;
                        if stored_coords != subset_coords {
                            println!(
                                "TRELLIS2_SLAT_STRUCTURAL id=decoder/decode-{name}/stage{stage}-block0 stored_rows={} case_rows={} result=DEFECT",
                                stored_coords.len(),
                                subset_coords.len()
                            );
                            defects += 1;
                            scored += 1;
                            return Ok(());
                        }
                        let stored = read_tensor(&path, "features")?;
                        let subset: Vec<f32> = rows
                            .iter()
                            .flat_map(|&r| {
                                let row = r as usize * width;
                                features[row..row + width].iter().copied()
                            })
                            .collect();
                        score(
                            &format!("decoder/decode-{name}/stage{stage}-block0"),
                            &subset_coords,
                            &subset,
                            &stored,
                            &mut defects,
                            &mut scored,
                        )
                    }
                    crate::backend::gpu::models::pixal3d::tests::DecodeTap::Stage {
                        stage,
                        coordinates,
                        features,
                    } => {
                        stage_cells += 1;
                        let count = [4usize, 16, 8, 4][stage];
                        let stored_children = read_coords4(
                            &dir.join(format!("children{stage}.safetensors")),
                            "coords",
                        )?;
                        let mut native_sorted = coordinates.to_vec();
                        native_sorted.sort_unstable();
                        let mut stored_sorted = stored_children;
                        stored_sorted.sort_unstable();
                        if native_sorted != stored_sorted {
                            println!(
                                "TRELLIS2_SLAT_STRUCTURAL id=decoder/decode-{name}/children{stage} stored_rows={} native_rows={} result=DEFECT",
                                stored_sorted.len(),
                                native_sorted.len()
                            );
                            defects += 1;
                            scored += 1;
                            if stage == 3 {
                                stage3_divergent = true;
                            }
                            return Ok(());
                        }
                        let path = dir.join(format!("stage{stage}-block{count}.safetensors"));
                        let rows = read_i64(&path, "row_indices")?;
                        let stored_coords = read_coords4(&path, "coords")?;
                        let width = features.len() / coordinates.len();
                        let subset_coords: Vec<[i32; 4]> =
                            rows.iter().map(|&r| coordinates[r as usize]).collect();
                        if stored_coords != subset_coords {
                            println!(
                                "TRELLIS2_SLAT_STRUCTURAL id=decoder/decode-{name}/stage{stage}-block{count} stored_rows={} case_rows={} result=DEFECT",
                                stored_coords.len(),
                                subset_coords.len()
                            );
                            defects += 1;
                            scored += 1;
                            if stage == 3 {
                                stage3_divergent = true;
                            }
                            return Ok(());
                        }
                        let stored = read_tensor(&path, "features")?;
                        let subset: Vec<f32> = rows
                            .iter()
                            .flat_map(|&r| {
                                let row = r as usize * width;
                                features[row..row + width].iter().copied()
                            })
                            .collect();
                        score(
                            &format!("decoder/decode-{name}/stage{stage}-block{count}"),
                            &subset_coords,
                            &subset,
                            &stored,
                            &mut defects,
                            &mut scored,
                        )
                    }
                    crate::backend::gpu::models::pixal3d::tests::DecodeTap::Subdivision {
                        stage,
                        coordinates,
                        logits,
                    } => {
                        subdivision_cells += 1;
                        let path = dir.join(format!("subdivision{stage}.safetensors"));
                        let stored_coords = read_coords4(&path, "coords")?;
                        if stored_coords != coordinates {
                            println!(
                                "TRELLIS2_SLAT_STRUCTURAL id=decoder/decode-{name}/subdivision{stage} stored_rows={} case_rows={} result=DEFECT",
                                stored_coords.len(),
                                coordinates.len()
                            );
                            defects += 1;
                            scored += 1;
                            return Ok(());
                        }
                        let stored = read_tensor(&path, "features")?;
                        score(
                            &format!("decoder/decode-{name}/subdivision{stage}"),
                            coordinates,
                            logits,
                            &stored,
                            &mut defects,
                            &mut scored,
                        )
                    }
                    crate::backend::gpu::models::pixal3d::tests::DecodeTap::Head {
                        coordinates,
                        features,
                    } => {
                        head_cells += 1;
                        if stage3_divergent {
                            println!(
                                "TRELLIS2_SLAT_SKIP id=decoder/decode-{name}/head-observed reason=children_divergent"
                            );
                            skipped += 1;
                            return Ok(());
                        }
                        let path = dir.join("head-input.safetensors");
                        let stored_coords = read_coords4(&path, "coords")?;
                        if stored_coords != coordinates {
                            println!(
                                "TRELLIS2_SLAT_STRUCTURAL id=decoder/decode-{name}/head-observed stored_rows={} case_rows={} result=DEFECT",
                                stored_coords.len(),
                                coordinates.len()
                            );
                            defects += 1;
                            scored += 1;
                            stage3_divergent = true;
                            return Ok(());
                        }
                        let stored = read_tensor(&path, "features")?;
                        let stage3_path = dir.join("stage3-block4.safetensors");
                        let width = features.len() / coordinates.len();
                        let (eval_coords, eval_native, eval_stored) =
                            if has_key(&stage3_path, "row_indices")? {
                                let rows = read_i64(&stage3_path, "row_indices")?;
                                let subset_coords: Vec<[i32; 4]> =
                                    rows.iter().map(|&r| coordinates[r as usize]).collect();
                                let subset_native =
                                    gather_indexed_rows(features, coordinates.len(), width, &rows)?;
                                let subset_stored =
                                    gather_indexed_rows(&stored, coordinates.len(), width, &rows)?;
                                (subset_coords, subset_native, subset_stored)
                            } else {
                                (coordinates.to_vec(), features.to_vec(), stored)
                            };
                        score(
                            &format!("decoder/decode-{name}/head-observed"),
                            &eval_coords,
                            &eval_native,
                            &eval_stored,
                            &mut defects,
                            &mut scored,
                        )
                    }
                    crate::backend::gpu::models::pixal3d::tests::DecodeTap::Fields {
                        coordinates,
                        features,
                    } => {
                        field_cells += 1;
                        if stage3_divergent {
                            println!(
                                "TRELLIS2_SLAT_SKIP id=decoder/decode-{name}/fields reason=children_divergent"
                            );
                            skipped += 1;
                            return Ok(());
                        }
                        let path = dir.join("fields.safetensors");
                        let stored_coords = read_coords4(&path, "coords")?;
                        if stored_coords != coordinates {
                            println!(
                                "TRELLIS2_SLAT_STRUCTURAL id=decoder/decode-{name}/fields stored_rows={} case_rows={} result=DEFECT",
                                stored_coords.len(),
                                coordinates.len()
                            );
                            defects += 1;
                            scored += 1;
                            stage3_divergent = true;
                            return Ok(());
                        }
                        let stored = read_tensor(&path, "features")?;
                        score(
                            &format!("decoder/decode-{name}/fields"),
                            coordinates,
                            features,
                            &stored,
                            &mut defects,
                            &mut scored,
                        )
                    }
                },
            )?;
            let expected_subdivisions = usize::from(kind == "shape") * 4;
            ensure!(
                block_cells == 4
                    && stage_cells == 4
                    && subdivision_cells == expected_subdivisions
                    && head_cells == 1
                    && field_cells == 1,
                "tap counts differ from the fixture contract on {name}: blocks={block_cells} stages={stage_cells} subdivisions={subdivision_cells} head={head_cells} fields={field_cells}"
            );
            // Unforced stage0->fields end-to-end measurement (no threshold until an unforced floor is frozen).
            let unforced_guides: &[crate::backend::gpu::models::pixal3d::SparseDecoderOutput] =
                if kind == "tex" { &guides } else { &[] };
            let mut unforced_coords = Vec::new();
            let mut unforced_fields = Vec::new();
            crate::backend::gpu::models::pixal3d::tests::decode_tapped(
                &decoder,
                coordinates.clone(),
                &latent,
                unforced_guides,
                None,
                |tap| {
                    if let crate::backend::gpu::models::pixal3d::tests::DecodeTap::Fields {
                        coordinates,
                        features,
                    } = tap
                    {
                        unforced_coords = coordinates.to_vec();
                        unforced_fields = features.to_vec();
                    }
                    Ok(())
                },
            )?;
            let stored_path = dir.join("fields.safetensors");
            let stored_coords = read_coords4(&stored_path, "coords")?;
            if stored_coords == unforced_coords {
                let stored = read_tensor(&stored_path, "features")?;
                let (max_abs, rmse) = metric(&unforced_fields, &stored)?;
                println!(
                    "TRELLIS2_SLAT_DECODE_UNFORCED_MEASURE id=decoder/decode-{name}/fields rows={} max_abs={max_abs:.15e} rmse={rmse:.15e}",
                    unforced_coords.len()
                );
            } else {
                println!(
                    "TRELLIS2_SLAT_DECODE_UNFORCED_MEASURE id=decoder/decode-{name}/fields rows={} stored_rows={} coords_equal=false",
                    unforced_coords.len(),
                    stored_coords.len()
                );
            }
        }
        if in_scope {
            // The decoder for this kind is dropped implicitly at the loop
            // iteration boundary; the next kind opens its own weights.
        }
    }
    ensure!(
        defects == 0,
        "TRELLIS.2 SLAT decoder gate: {defects} defects over {scored} cells"
    );
    ensure!(
        skipped == 0,
        "TRELLIS.2 SLAT decoder gate: {skipped} cells skipped over {scored} scored"
    );
    ensure!(
        cases_run > 0,
        "TRELLIS.2 SLAT decoder gate: no cases matched"
    );
    println!("PASS TRELLIS2_SLAT_DECODE cells={scored} skipped={skipped} cases={cases_run}");
    Ok(())
}
#[ignore = "TRELLIS.2 geometry cells: FF_TRELLIS2_MODEL FF_TRELLIS2_SLAT_FIXTURES FF_TRELLIS2_SLAT_OUTPUT FLYINGFISH_RUNTIME_DIR, optional FF_TRELLIS2_SLAT_CASES"]
#[test]
fn slat_geometry_cells_gpu() -> Result<()> {
    let root: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_SLAT_FIXTURES")
        .map(Into::into)
        .context("FF_TRELLIS2_SLAT_FIXTURES missing")?;
    let out: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_SLAT_OUTPUT")
        .map(Into::into)
        .context("FF_TRELLIS2_SLAT_OUTPUT missing")?;
    std::fs::create_dir_all(&out)?;
    let floor: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("geometry-floor-r1/floor.json"))?)?;
    let cells = floor["cells"]
        .as_array()
        .context("geometry floor cells missing")?;
    let tau_of = |id: &str| -> Result<(f64, f64)> {
        let cell = cells
            .iter()
            .find(|c| c["id"] == id)
            .with_context(|| format!("cell {id} missing"))?;
        Ok((
            cell["tau"]["max_abs"].as_f64().context("tau max_abs")?,
            cell["tau"]["rmse"].as_f64().context("tau rmse")?,
        ))
    };
    let metric = |a: &[f32], b: &[f32]| -> Result<(f64, f64)> {
        crate::numerics::verify::max_abs_rmse("trellis.pair", a, b)
    };
    let score = |id: &str,
                 native: &[f32],
                 stored: &[f32],
                 control: &[f32],
                 defects: &mut usize|
     -> Result<()> {
        let (tau_max, tau_rmse) = tau_of(id)?;
        let (max_abs, rmse) = metric(native, stored)?;
        let (control_max, control_rmse) = metric(native, control)?;
        let pass = max_abs <= tau_max && rmse <= tau_rmse;
        let control_ok = control_max > 10.0 * tau_max && control_rmse > 10.0 * tau_rmse;
        println!(
            "TRELLIS2_GEOMETRY_CELL id={id} max_abs={max_abs:.15e} rmse={rmse:.15e} tau_max={tau_max:.15e} tau_rmse={tau_rmse:.15e} control_max={control_max:.15e} control_rmse={control_rmse:.15e} result={}",
            if pass && control_ok { "PASS" } else { "DEFECT" }
        );
        if !pass || !control_ok {
            *defects += 1;
        }
        Ok(())
    };
    let device = Device::new(0)?;
    let (free, _) = device.ctx.mem_get_info()?;
    let used = device.memory_used()?;
    let scope: Vec<String> = std::env::var("FF_TRELLIS2_SLAT_CASES")
        .map(|value| {
            value
                .split(',')
                .map(str::trim)
                .filter(|token| !token.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    let vision_ops = crate::backend::gpu::cubin::module(&device.ctx, "vision_ops")?;
    let mut defects = 0usize;
    let mut scored = 0usize;
    let mut cases_run = 0usize;
    for fixture in ["cottage", "robot_crab"] {
        for resolution in ["512", "1024", "1024cascade", "1536cascade"] {
            let name = format!("{fixture}-{resolution}");
            if !scope.is_empty() && !scope.contains(&name) {
                continue;
            }
            cases_run += 1;
            let geometry_dir = root.join(format!("geometry-{name}-r0a"));
            let metadata: serde_json::Value =
                serde_json::from_slice(&std::fs::read(geometry_dir.join("metadata.json"))?)?;
            let resolution = metadata["resolution"].as_u64().context("resolution")? as u32;
            let shape_fields = read_tensor(
                &root.join(format!("decode-shape-{name}-r0a/fields.safetensors")),
                "features",
            )?;
            let coordinates = read_coords4(
                &root.join(format!("decode-shape-{name}-r0a/fields.safetensors")),
                "coords",
            )?;
            let rows = coordinates.len();
            ensure!(shape_fields.len() == rows * 7, "shape fields extent");
            let sites = crate::numerics::sparse::SparseSites::new(coordinates.clone())?;
            let d = &device;
            let fields = d.stream.clone_htod(&shape_fields)?;
            let vertices = d.stream.alloc_zeros::<f32>(rows * 3)?;
            let flags = d.stream.alloc_zeros::<u8>(rows * 3)?;
            let weights = d.stream.alloc_zeros::<f32>(rows)?;
            unsafe {
                d.stream
                    .launch_builder(&vision_ops.load_function("dual_grid_head_f32")?)
                    .arg(&fields)
                    .arg(&(rows as u32))
                    .arg(&vertices)
                    .arg(&flags)
                    .arg(&weights)
                    .launch(crate::backend::gpu::ops::common::flat(rows))?;
            }
            let native_weights: Vec<f32> = d.stream.clone_dtoh(&weights)?.to_vec();
            unsafe {
                d.stream
                    .launch_builder(&vision_ops.load_function("activation_f32")?)
                    .arg(&weights)
                    .arg(&weights)
                    .arg(&(rows as u32))
                    .arg(&1u32)
                    .arg(&3i32)
                    .launch(crate::backend::gpu::ops::common::flat(rows))?;
            }
            let dual: Vec<f32> = d.stream.clone_dtoh(&vertices)?.to_vec();
            let stored_dual =
                read_tensor(&geometry_dir.join("extraction-input.safetensors"), "dual")?;
            if stored_dual.len() != dual.len() {
                println!(
                    "TRELLIS2_GEOMETRY_CELL id=geometry/{name}/dual stored_rows={} case_rows={} result=DEFECT reason=extent_mismatch",
                    stored_dual.len() / 3,
                    dual.len() / 3
                );
                defects += 1;
                scored += 1;
                continue;
            }
            let mut swapped = dual.clone();
            for row in 0..rows {
                swapped.swap(row * 3, row * 3 + 2);
            }
            score(
                &format!("geometry/{name}/dual"),
                &dual,
                &stored_dual,
                &swapped,
                &mut defects,
            )?;
            scored += 1;
            let stored_weights = read_tensor(
                &geometry_dir.join("extraction-input.safetensors"),
                "weights",
            )?;
            let activated: Vec<f32> = d.stream.clone_dtoh(&weights)?.to_vec();
            ensure!(
                stored_weights.len() == activated.len(),
                "weights extent mismatch on {name}"
            );
            score(
                &format!("geometry/{name}/weights"),
                &activated,
                &stored_weights,
                &native_weights,
                &mut defects,
            )?;
            scored += 1;
            let budget = [free, used, free];
            let mesh = crate::backend::gpu::ops::sparse::mesh_from_dual(
                d, sites, vertices, flags, weights, resolution, budget,
            )?;
            let stored_vertices =
                read_tensor(&geometry_dir.join("raw-mesh.safetensors"), "vertices")?;
            ensure!(
                stored_vertices.len() == mesh.vertices.len(),
                "vertex extent mismatch on {name}: {} vs {}",
                stored_vertices.len(),
                mesh.vertices.len()
            );
            let rescaled: Vec<f32> = mesh
                .vertices
                .iter()
                .map(|v| (v + 0.5) * resolution as f32 / (resolution + 1) as f32 - 0.5)
                .collect();
            score(
                &format!("geometry/{name}/vertices"),
                &mesh.vertices,
                &stored_vertices,
                &rescaled,
                &mut defects,
            )?;
            scored += 1;
            let tex_fields = read_tensor(
                &root.join(format!("decode-tex-{name}-r0a/fields.safetensors")),
                "features",
            )?;
            let material: Vec<f32> = tex_fields.iter().map(|value| value * 0.5 + 0.5).collect();
            let stored_material =
                read_tensor(&geometry_dir.join("material.safetensors"), "features")?;
            ensure!(
                stored_material.len() == material.len(),
                "material extent mismatch on {name}"
            );
            let width = 6usize;
            let mut swapped_channels = material.clone();
            for row in 0..material.len() / width {
                swapped_channels.swap(row * width, row * width + 2);
            }
            score(
                &format!("geometry/{name}/material"),
                &material,
                &stored_material,
                &swapped_channels,
                &mut defects,
            )?;
            scored += 1;
        }
    }
    ensure!(
        defects == 0,
        "TRELLIS.2 geometry gate: {defects} defects over {scored} cells"
    );
    ensure!(cases_run > 0, "TRELLIS.2 geometry gate: no cases matched");
    ensure!(
        scored == cases_run * 4,
        "TRELLIS.2 geometry gate: scored {scored} cells over {cases_run} cases"
    );
    println!("PASS TRELLIS2_GEOMETRY cells={scored} cases={cases_run}");
    Ok(())
}

struct E2eFixtureFloor {
    ss_min_jaccard: f64,
    lr_slat_tau: (f64, f64),
    unguided_children_min_jaccard: [f64; 4],
    lr_fine_vrel_tau: f64,
    cascade_min_jaccard: f64,
    hr_slat_tau: (f64, f64),
    mesh_vrel_tau: f64,
    mesh_c64_min_jaccard: f64,
    tex_slat_tau: (f64, f64),
    material_mean_std_tau: (f64, f64),
}

// Frozen 2026-12-10 as 2x worst reference-arm pair across the uniform 5-arm
// set {r0a, t512, t256, t128, t64} ({r0a(8191), rt4093, rt2039, rt1021, rt509}
// for common-latent unguided children0..3).
fn e2e_fixture_floor(fixture: &str) -> Result<E2eFixtureFloor> {
    match fixture {
        "cottage" => Ok(E2eFixtureFloor {
            ss_min_jaccard: 0.96880782,
            lr_slat_tau: (42.8112, 0.9108),
            unguided_children_min_jaccard: [1.0, 0.99983724, 0.99910667, 0.99605282],
            lr_fine_vrel_tau: 0.006978,
            cascade_min_jaccard: 0.97723796,
            hr_slat_tau: (39.1321, 0.7739),
            mesh_vrel_tau: 0.003149,
            mesh_c64_min_jaccard: 0.99913978,
            tex_slat_tau: (10.4611, 0.2811),
            material_mean_std_tau: (3.203773e-2, 4.347935e-3),
        }),
        "robot_crab" => Ok(E2eFixtureFloor {
            ss_min_jaccard: 0.94064443,
            lr_slat_tau: (32.0147, 1.1756),
            unguided_children_min_jaccard: [1.0, 0.99996478, 0.99938554, 0.99717832],
            lr_fine_vrel_tau: 0.007840,
            cascade_min_jaccard: 0.97984746,
            hr_slat_tau: (42.2200, 1.3836),
            mesh_vrel_tau: 0.004193,
            mesh_c64_min_jaccard: 0.99915933,
            tex_slat_tau: (17.5937, 0.6152),
            material_mean_std_tau: (2.307990e-2, 1.226206e-2),
        }),
        other => anyhow::bail!("no frozen TRELLIS.2 E2E floor for {other}"),
    }
}

fn site_jaccard(a: &[[i32; 3]], b: &[[i32; 3]]) -> (f64, usize, usize, usize) {
    let (mut i, mut j, mut inter) = (0usize, 0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Equal => {
                inter += 1;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    let union = a.len() + b.len() - inter;
    let sym_diff = union - inter;
    let jaccard = if union == 0 {
        1.0
    } else {
        inter as f64 / union as f64
    };
    (jaccard, inter, union, sym_diff)
}

fn sort_dedup_sites3(sites: impl Iterator<Item = [i32; 3]>) -> Vec<[i32; 3]> {
    let mut out: Vec<[i32; 3]> = sites.collect();
    out.sort_unstable();
    out.dedup();
    out
}

fn check_site_jaccard_with_control(
    label: &str,
    native_sorted: &[[i32; 3]],
    stored_sorted: &[[i32; 3]],
    min_jaccard: f64,
) -> Result<(f64, usize, f64, usize)> {
    let (jaccard, inter, union, sym_diff) = site_jaccard(native_sorted, stored_sorted);
    let swapped = sort_dedup_sites3(native_sorted.iter().map(|c| [c[2], c[1], c[0]]));
    let (ctrl_jaccard, _, _, ctrl_sym_diff) = site_jaccard(&swapped, stored_sorted);
    let tau_gap = 1.0 - min_jaccard;
    ensure!(
        ctrl_jaccard < min_jaccard && (1.0 - ctrl_jaccard) >= (10.0 * tau_gap).max(0.1),
        "{label} xz-swap control does not discriminate: ctrl_jaccard={ctrl_jaccard:.8} min_jaccard={min_jaccard:.8}"
    );
    ensure!(
        jaccard >= min_jaccard,
        "{label} Jaccard below frozen floor: jaccard={jaccard:.8} < {min_jaccard:.8} (native={} stored={} inter={inter} union={union} sym_diff={sym_diff})",
        native_sorted.len(),
        stored_sorted.len()
    );
    Ok((jaccard, sym_diff, ctrl_jaccard, ctrl_sym_diff))
}

fn channel_mean_std_6(values: &[f32]) -> Result<([f64; 6], [f64; 6])> {
    ensure!(
        !values.is_empty() && values.len().is_multiple_of(6),
        "expected non-empty 6-channel tensor, got {} elems",
        values.len()
    );
    let rows = values.len() / 6;
    let mut sum = [0.0f64; 6];
    let mut sum_sq = [0.0f64; 6];
    for row in values.as_chunks::<6>().0 {
        for c in 0..6 {
            let v = row[c] as f64;
            ensure!(v.is_finite(), "non-finite material value at channel {c}");
            sum[c] += v;
            sum_sq[c] += v * v;
        }
    }
    let n = rows as f64;
    let mut mean = [0.0f64; 6];
    let mut std = [0.0f64; 6];
    let denom = if rows > 1 { (rows - 1) as f64 } else { 1.0 };
    for c in 0..6 {
        mean[c] = sum[c] / n;
        let var = ((sum_sq[c] - n * mean[c] * mean[c]).max(0.0)) / denom;
        std[c] = var.sqrt();
    }
    Ok((mean, std))
}

#[test]
fn slat_e2e_site_jaccard_and_channel_stats_discriminate() -> Result<()> {
    let a = sort_dedup_sites3([[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 3, 4]].into_iter());
    let b = sort_dedup_sites3([[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 3, 5]].into_iter());
    let (j, inter, union, sym) = site_jaccard(&a, &b);
    assert_eq!((inter, union, sym), (3, 5, 2));
    assert!((j - 0.6).abs() < 1e-12);
    let (mean, std) = channel_mean_std_6(&[
        0.1, 0.2, 0.3, 0.4, 0.5, 1.0, //
        0.3, 0.2, 0.5, 0.4, 0.7, 1.0,
    ])?;
    assert!((mean[0] - 0.2).abs() < 1e-6);
    assert!((mean[5] - 1.0).abs() < 1e-6);
    assert!(std[0] > 0.1 && std[5] < 1e-6);
    Ok(())
}

#[ignore = "TRELLIS.2 end-to-end mesh: FF_TRELLIS2_MODEL FF_TRELLIS_IMAGE_MODEL FF_TRELLIS2_SLAT_FIXTURES FF_TRELLIS2_SLAT_OUTPUT FLYINGFISH_RUNTIME_DIR"]
#[test]
fn slat_e2e_mesh_gpu() -> Result<()> {
    let model: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_MODEL")
        .map(Into::into)
        .context("FF_TRELLIS2_MODEL missing")?;
    let image_model: std::path::PathBuf = std::env::var_os("FF_TRELLIS_IMAGE_MODEL")
        .map(Into::into)
        .context("FF_TRELLIS_IMAGE_MODEL missing")?;
    let root: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_SLAT_FIXTURES")
        .map(Into::into)
        .context("FF_TRELLIS2_SLAT_FIXTURES missing")?;
    let out: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_SLAT_OUTPUT")
        .map(Into::into)
        .context("FF_TRELLIS2_SLAT_OUTPUT missing")?;
    std::fs::create_dir_all(&out)?;
    let runtime = std::path::PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
    );
    let pipeline: serde_json::Value =
        serde_json::from_slice(&std::fs::read(model.join("pipeline.json"))?)?;
    let models = &pipeline["args"]["models"];
    let normalization = |kind: &str| -> Result<(Vec<f32>, Vec<f32>)> {
        let entry = &pipeline["args"][format!("{kind}_slat_normalization")];
        let read = |key: &str| -> Result<Vec<f32>> {
            entry[key]
                .as_array()
                .context("normalization entry missing")?
                .iter()
                .map(|v| Ok(v.as_f64().context("normalization value")? as f32))
                .collect()
        };
        Ok((read("mean")?, read("std")?))
    };
    let checkpoint = |key: &str| -> Result<std::path::PathBuf> {
        Ok(model.join(format!(
            "ckpts/{}.safetensors",
            models[key]
                .as_str()
                .context("pipeline model entry missing")?
                .trim_start_matches("ckpts/")
        )))
    };
    let metrics = |a: &[f32], b: &[f32]| -> Result<(f64, f64)> {
        crate::numerics::verify::max_abs_rmse("trellis.e2e", a, b)
    };
    let device = Device::new(0)?;
    let ops = crate::backend::gpu::ops::common::Ops::new(&device.ctx)?;
    let mut blas = Blas::new(
        &device,
        &ops,
        &runtime,
        std::rc::Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
            false,
            "SLAT end to end".into(),
        )),
    )?;
    let (free, total) = device.ctx.mem_get_info()?;
    let limit = (total - total / 8).saturating_sub(total - free);
    for fixture in ["cottage", "robot_crab"] {
        let floor = e2e_fixture_floor(fixture)?;
        let ss_dir = root.join(format!("ss-{fixture}-r0a"));
        let ss_noise_stored = read_tensor(&ss_dir.join("sampler-input.safetensors"), "noise")?;
        let ss_cond: Vec<f32> = read_tensor(&ss_dir.join("sampler-input.safetensors"), "cond")?;
        let mut ss_noise = vec![0f32; ss_noise_stored.len()];
        for (index, value) in ss_noise_stored.iter().enumerate() {
            ss_noise[(index % 4096) * 8 + index / 4096] = *value;
        }
        {
            let mut flow = TrellisSsFlow::load(
                &device,
                &mut blas,
                &checkpoint("sparse_structure_flow_model")?,
                1029,
                limit,
            )?;
            let (z_s, _) = flow.sample(
                &blas,
                &ss_noise,
                &ss_cond,
                StageSampling {
                    sparse: false,
                    guided: true,
                    concat: None,
                },
                false,
            )?;
            drop(flow);
            let stored_z_stored =
                read_tensor(&ss_dir.join("sampler-output.safetensors"), "state12")?;
            let mut stored_z = vec![0f32; stored_z_stored.len()];
            for (index, value) in stored_z_stored.iter().enumerate() {
                stored_z[(index % 4096) * 8 + index / 4096] = *value;
            }
            let (drift, drift_rmse) = metrics(&z_s, &stored_z)?;
            println!(
                "TRELLIS2_E2E_DRIFT stage=ss fixture={fixture} kind=z_s max_abs={drift:.15e} rmse={drift_rmse:.15e} rows={}",
                z_s.len() / 8
            );
            let decoder = crate::backend::gpu::models::pixal3d::PixalDecoder::open(
                &device,
                &image_model,
                crate::models::pixal3d::DecoderKind::Structure,
                &runtime,
                limit,
            )?;
            let mut latent = vec![0f32; z_s.len()];
            for (index, value) in z_s.iter().enumerate() {
                latent[(index % 8) * 4096 + index / 8] = *value;
            }
            let logits = decoder.structure(&latent)?;
            drop(decoder);
            let sites = crate::backend::gpu::models::pixal3d::PixalDecoder::structure_sites(
                &logits, 64, 32,
            )?;
            let stored_sites = read_coords(
                &root.join(format!("shape-{fixture}-512-r0a/sampler-input.safetensors")),
                "noise.coords",
            )?;
            let native_sorted =
                sort_dedup_sites3(sites.coordinates().iter().map(|c| [c[1], c[2], c[3]]));
            let stored_sorted = sort_dedup_sites3(stored_sites.into_iter());
            let (jaccard, sym_diff, ctrl_jaccard, ctrl_sym_diff) = check_site_jaccard_with_control(
                &format!("SS site set ({fixture})"),
                &native_sorted,
                &stored_sorted,
                floor.ss_min_jaccard,
            )?;
            println!(
                "TRELLIS2_E2E_STRUCTURE stage=ss-decode fixture={fixture} sites={} stored_sites={} jaccard={jaccard:.8} min_jaccard={:.8} sym_diff={sym_diff} ctrl_jaccard={ctrl_jaccard:.8} ctrl_sym_diff={ctrl_sym_diff}",
                native_sorted.len(),
                stored_sorted.len(),
                floor.ss_min_jaccard
            );
        }
        let lr_dir = root.join(format!("shape-{fixture}-512-r0a"));
        let lr_sites = read_coords(&lr_dir.join("sampler-input.safetensors"), "noise.coords")?;
        let lr_noise = read_tensor(&lr_dir.join("sampler-input.safetensors"), "noise.features")?;
        let lr_cond: Vec<f32> = read_tensor(&lr_dir.join("sampler-input.safetensors"), "cond")?;
        let (shape_mean, shape_std) = normalization("shape")?;
        let lr_slat = {
            let mut flow = TrellisSsFlow::load_flow(
                &device,
                &mut blas,
                &checkpoint("shape_slat_flow_model_512")?,
                &lr_sites,
                1029,
                limit,
                true,
            )?;
            let (state, _) = flow.sample(
                &blas,
                &lr_noise,
                &lr_cond,
                StageSampling {
                    sparse: true,
                    guided: true,
                    concat: None,
                },
                false,
            )?;
            drop(flow);
            normalize_slat(&state, &shape_mean, &shape_std)
        };
        let stored_lr = read_tensor(&lr_dir.join("stage-output.safetensors"), "slat.features")?;
        let (lr_drift, lr_rmse) = metrics(&lr_slat, &stored_lr)?;
        ensure!(
            lr_drift <= floor.lr_slat_tau.0 && lr_rmse <= floor.lr_slat_tau.1,
            "shape-lr slat exceeds frozen floor on {fixture}: max_abs={lr_drift:.6e} (tau={:.6e}) rmse={lr_rmse:.6e} (tau={:.6e})",
            floor.lr_slat_tau.0,
            floor.lr_slat_tau.1
        );
        println!(
            "TRELLIS2_E2E_DRIFT stage=shape-lr fixture={fixture} kind=slat max_abs={lr_drift:.15e} rmse={lr_rmse:.15e} rows={}",
            lr_slat.len() / 32
        );
        let lr_decode_dir = root.join(format!("decode-shape-{fixture}-512-r0a"));
        let hr_coordinates = {
            let decoder = crate::backend::gpu::models::pixal3d::PixalDecoder::open(
                &device,
                &model,
                crate::models::pixal3d::DecoderKind::Shape,
                &runtime,
                limit,
            )?;
            let coords4: Vec<[i32; 4]> = lr_sites.iter().map(|c| [0, c[0], c[1], c[2]]).collect();
            // Gate native unguided subdivision children0..3 from canonical common latent.
            let mut unguided_stages: [Vec<[i32; 3]>; 4] = Default::default();
            crate::backend::gpu::models::pixal3d::tests::decode_tapped(
                &decoder,
                coords4.clone(),
                &stored_lr,
                &[],
                None,
                |tap| {
                    if let crate::backend::gpu::models::pixal3d::tests::DecodeTap::Stage {
                        stage,
                        coordinates,
                        ..
                    } = tap
                    {
                        unguided_stages[stage] =
                            sort_dedup_sites3(coordinates.iter().map(|c| [c[1], c[2], c[3]]));
                    }
                    Ok(())
                },
            )?;
            let stage_files = [
                "stage1-input.safetensors",
                "stage2-input.safetensors",
                "stage3-input.safetensors",
                "fields.safetensors",
            ];
            for stage in 0..4 {
                let stored_stage = sort_dedup_sites3(
                    read_coords4(&lr_decode_dir.join(stage_files[stage]), "coords")?
                        .into_iter()
                        .map(|c| [c[1], c[2], c[3]]),
                );
                let (j, sym, cj, csym) = check_site_jaccard_with_control(
                    &format!("unguided children{stage} ({fixture})"),
                    &unguided_stages[stage],
                    &stored_stage,
                    floor.unguided_children_min_jaccard[stage],
                )?;
                println!(
                    "TRELLIS2_E2E_STRUCTURE stage=unguided-children{stage} fixture={fixture} sites={} stored_sites={} jaccard={j:.8} min_jaccard={:.8} sym_diff={sym} ctrl_jaccard={cj:.8} ctrl_sym_diff={csym}",
                    unguided_stages[stage].len(),
                    stored_stage.len(),
                    floor.unguided_children_min_jaccard[stage]
                );
            }
            let (decoded, _) = decoder.decode(coords4, &lr_slat, &[])?;
            decoded.coordinates
        };
        let cascade_dir = root.join(format!("cascade-{fixture}-1024-r0a"));
        let cascade_metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(cascade_dir.join("metadata.json"))?)?;
        let input_rows = cascade_metadata["input_rows"]
            .as_u64()
            .context("input rows")? as usize;
        let fine_vrel = (hr_coordinates.len().abs_diff(input_rows) as f64)
            / (hr_coordinates.len().max(input_rows) as f64);
        ensure!(
            fine_vrel <= floor.lr_fine_vrel_tau,
            "LR decode site count rel diff exceeds frozen floor on {fixture}: {} vs {input_rows} (vrel={fine_vrel:.6} > {:.6})",
            hr_coordinates.len(),
            floor.lr_fine_vrel_tau
        );
        let stored_hr = read_coords4(&cascade_dir.join("coordinates.safetensors"), "coords")?;
        // Published rule: ((coord + 0.5) / 512 * (resolution / 16))
        // truncated to int, then unique; the resolution drops by 128 while
        // the token count stays >= 49152 (1024 floor).
        let quantize = |coords: &[[i32; 4]], resolution: usize| -> Vec<[i32; 4]> {
            let mut quantized: Vec<[i32; 4]> = coords
                .iter()
                .map(|c| {
                    [
                        c[0],
                        (((c[1] as f64 + 0.5) / 512.0 * (resolution as f64 / 16.0)) as i32),
                        (((c[2] as f64 + 0.5) / 512.0 * (resolution as f64 / 16.0)) as i32),
                        (((c[3] as f64 + 0.5) / 512.0 * (resolution as f64 / 16.0)) as i32),
                    ]
                })
                .collect();
            quantized.sort_unstable();
            quantized.dedup();
            quantized
        };
        let mut hr_resolution = 1024usize;
        let mut native_hr_sites4 = quantize(&hr_coordinates, hr_resolution);
        while native_hr_sites4.len() >= 49152 && hr_resolution > 1024 {
            hr_resolution -= 128;
            native_hr_sites4 = quantize(&hr_coordinates, hr_resolution);
        }
        let native_cascade_sorted =
            sort_dedup_sites3(native_hr_sites4.iter().map(|c| [c[1], c[2], c[3]]));
        let stored_cascade_sorted = sort_dedup_sites3(stored_hr.iter().map(|c| [c[1], c[2], c[3]]));
        let (casc_j, casc_sym, casc_cj, casc_csym) = check_site_jaccard_with_control(
            &format!("cascade HR sites ({fixture})"),
            &native_cascade_sorted,
            &stored_cascade_sorted,
            floor.cascade_min_jaccard,
        )?;
        // Verify exact deterministic cascade quantization + rounding control on canonical LR decode coords.
        let canonical_fine = read_coords4(&lr_decode_dir.join("fields.safetensors"), "coords")?;
        ensure!(
            canonical_fine.len() == input_rows,
            "canonical LR decode row mismatch on {fixture}: {} vs {input_rows}",
            canonical_fine.len()
        );
        let canonical_hr_sites4 = quantize(&canonical_fine, hr_resolution);
        ensure!(
            canonical_hr_sites4 == stored_hr,
            "canonical cascade sites differ on {fixture}: {} vs {}",
            canonical_hr_sites4.len(),
            stored_hr.len()
        );
        let mut rounded: Vec<[i32; 4]> = canonical_fine
            .iter()
            .map(|c| {
                [
                    c[0],
                    (((c[1] as f64 + 0.5) / 512.0 * (1024.0 / 16.0)).round()) as i32,
                    (((c[2] as f64 + 0.5) / 512.0 * (1024.0 / 16.0)).round()) as i32,
                    (((c[3] as f64 + 0.5) / 512.0 * (1024.0 / 16.0)).round()) as i32,
                ]
            })
            .collect();
        rounded.sort_unstable();
        rounded.dedup();
        ensure!(
            rounded.len() != stored_hr.len(),
            "rounding control does not discriminate on {fixture}"
        );
        println!(
            "TRELLIS2_E2E_STRUCTURE stage=cascade fixture={fixture} resolution={hr_resolution} fine_rows={} stored_fine_rows={input_rows} fine_vrel={fine_vrel:.6} sites={} stored_sites={} jaccard={casc_j:.8} min_jaccard={:.8} sym_diff={casc_sym} ctrl_jaccard={casc_cj:.8} ctrl_sym_diff={casc_csym} canonical_exact=true round_control_sites={}",
            hr_coordinates.len(),
            native_cascade_sorted.len(),
            stored_cascade_sorted.len(),
            floor.cascade_min_jaccard,
            rounded.len()
        );
        let hr_sites4 = stored_hr;
        let hr_dir = root.join(format!("shape-{fixture}-1024cascade-r0a"));
        let hr_noise = read_tensor(&hr_dir.join("sampler-input.safetensors"), "noise.features")?;
        let hr_cond: Vec<f32> = read_tensor(&hr_dir.join("sampler-input.safetensors"), "cond")?;
        let hr_sites: Vec<[i32; 3]> = hr_sites4.iter().map(|c| [c[1], c[2], c[3]]).collect();
        let shape_slat = {
            let mut flow = TrellisSsFlow::load_flow(
                &device,
                &mut blas,
                &checkpoint("shape_slat_flow_model_1024")?,
                &hr_sites,
                4101,
                limit,
                true,
            )?;
            let (state, _) = flow.sample(
                &blas,
                &hr_noise,
                &hr_cond,
                StageSampling {
                    sparse: true,
                    guided: true,
                    concat: None,
                },
                false,
            )?;
            drop(flow);
            normalize_slat(&state, &shape_mean, &shape_std)
        };
        let stored_hr_slat =
            read_tensor(&hr_dir.join("stage-output.safetensors"), "slat.features")?;
        let (hr_drift, hr_rmse) = metrics(&shape_slat, &stored_hr_slat)?;
        ensure!(
            hr_drift <= floor.hr_slat_tau.0 && hr_rmse <= floor.hr_slat_tau.1,
            "shape-hr slat exceeds frozen floor on {fixture}: max_abs={hr_drift:.6e} (tau={:.6e}) rmse={hr_rmse:.6e} (tau={:.6e})",
            floor.hr_slat_tau.0,
            floor.hr_slat_tau.1
        );
        println!(
            "TRELLIS2_E2E_DRIFT stage=shape-hr fixture={fixture} kind=slat max_abs={hr_drift:.15e} rmse={hr_rmse:.15e} rows={}",
            shape_slat.len() / 32
        );
        let (mesh, guides) = {
            let decoder = crate::backend::gpu::models::pixal3d::PixalDecoder::open(
                &device,
                &model,
                crate::models::pixal3d::DecoderKind::Shape,
                &runtime,
                limit,
            )?;
            let latent = device.stream.clone_htod(&shape_slat)?;
            let (mesh, guides) = decoder.shape_mesh_device(
                hr_sites4.clone(),
                latent,
                u32::try_from(hr_resolution)?,
            )?;
            (mesh, guides)
        };
        let geometry_dir = root.join(format!("geometry-{fixture}-1024cascade-r0a"));
        let geometry_metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(geometry_dir.join("metadata.json"))?)?;
        let expected_vertices =
            geometry_metadata["vertices"].as_u64().context("vertices")? as usize;
        let mesh_vertices = mesh.vertices.len() / 3;
        ensure!(
            mesh.vertices.len().is_multiple_of(3)
                && mesh_vertices > 0
                && mesh.vertices.iter().all(|v| v.is_finite()),
            "mesh vertices invalid on {fixture}"
        );
        ensure!(
            !mesh.faces.is_empty()
                && mesh.faces.len().is_multiple_of(3)
                && mesh.faces.iter().all(|&idx| (idx as usize) < mesh_vertices),
            "mesh face indices out of bounds on {fixture}"
        );
        let mesh_vrel = (mesh_vertices.abs_diff(expected_vertices) as f64)
            / (mesh_vertices.max(expected_vertices) as f64);
        ensure!(
            mesh_vrel <= floor.mesh_vrel_tau,
            "mesh vertex count rel diff exceeds frozen floor on {fixture}: {mesh_vertices} vs {expected_vertices} (vrel={mesh_vrel:.6} > {:.6})",
            floor.mesh_vrel_tau
        );
        println!(
            "TRELLIS2_E2E_DRIFT stage=mesh fixture={fixture} kind=vertices vertices={mesh_vertices} stored_vertices={expected_vertices} vrel={mesh_vrel:.6} faces={}",
            mesh.faces.len() / 3
        );
        let tex_dir = root.join(format!("tex-{fixture}-1024cascade-r0a"));
        let tex_noise = read_tensor(&tex_dir.join("sampler-input.safetensors"), "noise.features")?;
        let tex_cond: Vec<f32> = read_tensor(&tex_dir.join("sampler-input.safetensors"), "cond")?;
        let (tex_mean, tex_std) = normalization("tex")?;
        let concat = texture_concat(&shape_slat, &shape_mean, &shape_std);
        let tex_slat = {
            let mut flow = TrellisSsFlow::load_flow(
                &device,
                &mut blas,
                &checkpoint("tex_slat_flow_model_1024")?,
                &hr_sites,
                4101,
                limit,
                false,
            )?;
            let (state, _) = flow.sample(
                &blas,
                &tex_noise,
                &tex_cond,
                StageSampling {
                    sparse: true,
                    guided: false,
                    concat: Some(&concat),
                },
                false,
            )?;
            drop(flow);
            normalize_slat(&state, &tex_mean, &tex_std)
        };
        let stored_tex_slat =
            read_tensor(&tex_dir.join("stage-output.safetensors"), "slat.features")?;
        let (tex_drift, tex_rmse) = metrics(&tex_slat, &stored_tex_slat)?;
        ensure!(
            tex_drift <= floor.tex_slat_tau.0 && tex_rmse <= floor.tex_slat_tau.1,
            "tex slat exceeds frozen floor on {fixture}: max_abs={tex_drift:.6e} (tau={:.6e}) rmse={tex_rmse:.6e} (tau={:.6e})",
            floor.tex_slat_tau.0,
            floor.tex_slat_tau.1
        );
        println!(
            "TRELLIS2_E2E_DRIFT stage=tex fixture={fixture} kind=slat max_abs={tex_drift:.15e} rmse={tex_rmse:.15e} rows={}",
            tex_slat.len() / 32
        );
        // The Fields tap carries the raw head output (the fields
        // fixtures); the material applies the pipeline x0.5+0.5 affine
        // on top of it.
        let mut tex_fields = Vec::new();
        let mut tex_coords = Vec::new();
        {
            let decoder = crate::backend::gpu::models::pixal3d::PixalDecoder::open(
                &device,
                &model,
                crate::models::pixal3d::DecoderKind::Texture,
                &runtime,
                limit,
            )?;
            crate::backend::gpu::models::pixal3d::tests::decode_tapped(
                &decoder,
                hr_sites4.clone(),
                &tex_slat,
                &guides,
                None,
                |tap| {
                    if let crate::backend::gpu::models::pixal3d::tests::DecodeTap::Fields {
                        coordinates,
                        features,
                    } = tap
                    {
                        tex_coords = coordinates.to_vec();
                        tex_fields = features.to_vec();
                    }
                    Ok(())
                },
            )?;
        }
        ensure!(
            tex_coords.len() == mesh_vertices && tex_fields.len() == mesh_vertices * 6,
            "tex-decode output count mismatch on {fixture}: coords={} fields={} vertices={mesh_vertices}",
            tex_coords.len(),
            tex_fields.len()
        );
        // Gate coarse 64^3 mesh/field occupancy (1024 >> 4) against frozen ref floor + xz-swap control.
        let native_c64 =
            sort_dedup_sites3(tex_coords.iter().map(|c| [c[1] >> 4, c[2] >> 4, c[3] >> 4]));
        let stored_hr_coords = read_coords4(
            &root.join(format!(
                "decode-shape-{fixture}-1024cascade-r0a/fields.safetensors"
            )),
            "coords",
        )?;
        let stored_c64 = sort_dedup_sites3(
            stored_hr_coords
                .iter()
                .map(|c| [c[1] >> 4, c[2] >> 4, c[3] >> 4]),
        );
        let (c64_j, c64_sym, c64_cj, c64_csym) = check_site_jaccard_with_control(
            &format!("mesh coarse-64 occupancy ({fixture})"),
            &native_c64,
            &stored_c64,
            floor.mesh_c64_min_jaccard,
        )?;
        println!(
            "TRELLIS2_E2E_STRUCTURE stage=mesh-coarse64 fixture={fixture} cells={} stored_cells={} jaccard={c64_j:.8} min_jaccard={:.8} sym_diff={c64_sym} ctrl_jaccard={c64_cj:.8} ctrl_sym_diff={c64_csym}",
            native_c64.len(),
            stored_c64.len(),
            floor.mesh_c64_min_jaccard
        );
        let material: Vec<f32> = tex_fields.iter().map(|v| v * 0.5 + 0.5).collect();
        let (mat_mean, mat_std) = channel_mean_std_6(&material)?;
        let stored_material = read_tensor(&geometry_dir.join("material.safetensors"), "features")?;
        let (ref_mean, ref_std) = channel_mean_std_6(&stored_material)?;
        let mean_diff = (0..6)
            .map(|c| (mat_mean[c] - ref_mean[c]).abs())
            .fold(0.0f64, f64::max);
        let std_diff = (0..6)
            .map(|c| (mat_std[c] - ref_std[c]).abs())
            .fold(0.0f64, f64::max);
        let ctrl_mean_diff = (0..6)
            .map(|c| (mat_mean[(c + 1) % 6] - ref_mean[c]).abs())
            .fold(0.0f64, f64::max);
        let ctrl_std_diff = (0..6)
            .map(|c| (mat_std[(c + 1) % 6] - ref_std[c]).abs())
            .fold(0.0f64, f64::max);
        ensure!(
            ctrl_mean_diff >= 10.0 * floor.material_mean_std_tau.0
                && ctrl_std_diff >= 10.0 * floor.material_mean_std_tau.1,
            "material channel-rotation control does not discriminate on {fixture}: mean={ctrl_mean_diff:.6e} std={ctrl_std_diff:.6e}"
        );
        ensure!(
            mean_diff <= floor.material_mean_std_tau.0 && std_diff <= floor.material_mean_std_tau.1,
            "material 6-ch distribution exceeds frozen floor on {fixture}: mean_diff={mean_diff:.6e} (tau={:.6e}) std_diff={std_diff:.6e} (tau={:.6e})",
            floor.material_mean_std_tau.0,
            floor.material_mean_std_tau.1
        );
        println!(
            "TRELLIS2_E2E_DRIFT stage=material fixture={fixture} kind=channel_stats mean_max_diff={mean_diff:.6e} std_max_diff={std_diff:.6e} ctrl_mean={ctrl_mean_diff:.6e} ctrl_std={ctrl_std_diff:.6e} rows={}",
            material.len() / 6
        );
    }
    println!("PASS TRELLIS2_E2E fixtures=2 stages=8 structural=reference_floored");
    Ok(())
}

fn write_le_f32(path: &std::path::Path, values: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    std::fs::write(path, bytes)?;
    Ok(())
}

fn write_le_i32(path: &std::path::Path, values: &[i32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    std::fs::write(path, bytes)?;
    Ok(())
}

/// The RGBA image of a disk of `side` pixels: the background alpha is 0 outside radius side/3.
fn disk_rgba(side: usize) -> Result<Vec<u8>> {
    let mut rgba = vec![0u8; side * side * 4];
    for y in 0..side {
        for x in 0..side {
            let idx = (y * side + x) * 4;
            let dx = x as isize - (side as isize / 2);
            let dy = y as isize - (side as isize / 2);
            let inside = dx * dx + dy * dy <= (side as isize / 3).pow(2);
            rgba[idx] = u8::try_from((x * 23 + y * 41) % 251)?;
            rgba[idx + 1] = u8::try_from((x * 37 + y * 19) % 251)?;
            rgba[idx + 2] = u8::try_from((x * 53 + y * 13) % 251)?;
            rgba[idx + 3] = if inside { 255 } else { 0 };
        }
    }
    Ok(rgba)
}

#[ignore = "TRELLIS.2 image mesh bytes: FF_TRELLIS2_MODEL FF_TRELLIS2_DINO FLYINGFISH_RUNTIME_DIR FF_TRELLIS2_MESH_OUTPUT"]
#[test]
fn trellis_image_mesh_bytes_gpu() -> Result<()> {
    let model: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_MODEL")
        .map(Into::into)
        .context("FF_TRELLIS2_MODEL missing")?;
    let dino: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_DINO")
        .map(Into::into)
        .context("FF_TRELLIS2_DINO missing")?;
    let runtime: std::path::PathBuf = std::env::var_os("FLYINGFISH_RUNTIME_DIR")
        .map(Into::into)
        .context("FLYINGFISH_RUNTIME_DIR missing")?;
    let out: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_MESH_OUTPUT")
        .map(Into::into)
        .context("FF_TRELLIS2_MESH_OUTPUT missing")?;
    std::fs::create_dir_all(&runtime)?;
    std::fs::create_dir_all(&out)?;
    let side = 512usize;
    let rgba = disk_rgba(side)?;
    let mesh = TrellisTo3d {
        model: &model,
        dino: &dino,
        runtime: &runtime,
        rgba: &rgba,
        dimensions: [side, side],
        seed: 42,
        device: 0,
    }
    .run()?;
    write_le_f32(&out.join("trellis_vertices.bin"), &mesh.vertices)?;
    write_le_i32(&out.join("trellis_faces.bin"), &mesh.faces)?;
    write_le_f32(&out.join("trellis_material.bin"), &mesh.material)?;
    println!(
        "TRELLIS_OK res={} verts={} faces={} mat={}",
        mesh.resolution,
        mesh.vertices.len(),
        mesh.faces.len(),
        mesh.material.len()
    );
    Ok(())
}

/// The request of the image under a fixed list of seeds: every seed gives a mesh. The lines SPARSE_UP_STAGE of
/// the decoders give the sites of every level and the capacity of every stage.
#[ignore = "TRELLIS.2 image mesh seeds: FF_TRELLIS2_MODEL FF_TRELLIS2_DINO FLYINGFISH_RUNTIME_DIR"]
#[test]
fn trellis_image_mesh_seeds_gpu() -> Result<()> {
    const SEEDS: [u64; 8] = [42, 1, 2, 3, 5, 8, 13, 21];
    let model: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_MODEL")
        .map(Into::into)
        .context("FF_TRELLIS2_MODEL missing")?;
    let dino: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_DINO")
        .map(Into::into)
        .context("FF_TRELLIS2_DINO missing")?;
    let runtime: std::path::PathBuf = std::env::var_os("FLYINGFISH_RUNTIME_DIR")
        .map(Into::into)
        .context("FLYINGFISH_RUNTIME_DIR missing")?;
    std::fs::create_dir_all(&runtime)?;
    let side = 512usize;
    let rgba = disk_rgba(side)?;
    for seed in SEEDS {
        let mesh = TrellisTo3d {
            model: &model,
            dino: &dino,
            runtime: &runtime,
            rgba: &rgba,
            dimensions: [side, side],
            seed,
            device: 0,
        }
        .run()?;
        ensure!(
            mesh.vertices.len().is_multiple_of(3)
                && mesh.faces.len().is_multiple_of(3)
                && !mesh.faces.is_empty(),
            "seed {seed}: no mesh"
        );
        println!(
            "TRELLIS2_SEED seed={seed} res={} vertices={} faces={}",
            mesh.resolution,
            mesh.vertices.len() / 3,
            mesh.faces.len() / 3
        );
    }
    println!("PASS TRELLIS2_SEEDS seeds={}", SEEDS.len());
    Ok(())
}

/// The request of the disk image under seed 8 twice: alone, then while a child process holds the bytes that
/// leave it at most the device budget of a 16 GB device. Both give the same mesh.
#[ignore = "TRELLIS.2 image mesh under the budget of a 16 GB device: FF_TRELLIS2_MODEL FF_TRELLIS2_DINO FLYINGFISH_RUNTIME_DIR"]
#[test]
fn trellis_image_mesh_t4_budget_gpu() -> Result<()> {
    const BUDGET: usize = 13_526_343_680;
    let model: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_MODEL")
        .map(Into::into)
        .context("FF_TRELLIS2_MODEL missing")?;
    let dino: std::path::PathBuf = std::env::var_os("FF_TRELLIS2_DINO")
        .map(Into::into)
        .context("FF_TRELLIS2_DINO missing")?;
    let runtime: std::path::PathBuf = std::env::var_os("FLYINGFISH_RUNTIME_DIR")
        .map(Into::into)
        .context("FLYINGFISH_RUNTIME_DIR missing")?;
    std::fs::create_dir_all(&runtime)?;
    let side = 512usize;
    let rgba = disk_rgba(side)?;
    let alone = TrellisTo3d {
        model: &model,
        dino: &dino,
        runtime: &runtime,
        rgba: &rgba,
        dimensions: [side, side],
        seed: 8,
        device: 0,
    }
    .run()?;
    // The request's device budget is its free bytes less an eighth of the device.
    let probe = Device::new(0)?;
    let (free, total) = probe.free_bytes()?;
    let held = free
        .checked_sub(BUDGET + total / 8)
        .context("the free bytes of the device cannot stand in for a 16 GB device")?;
    let (mut child, mut reader) = spawn_pool_holder(held)?;
    let under = TrellisTo3d {
        model: &model,
        dino: &dino,
        runtime: &runtime,
        rgba: &rgba,
        dimensions: [side, side],
        seed: 8,
        device: 0,
    }
    .run();
    child
        .stdin
        .take()
        .context("holder stdin")?
        .write_all(b"\n")?;
    let mut rest = String::new();
    reader.read_to_string(&mut rest)?;
    let status = child.wait()?;
    ensure!(status.success(), "pool holder exited with {status}");
    let under = under?;
    ensure!(
        alone.resolution == under.resolution
            && alone.vertices == under.vertices
            && alone.faces == under.faces
            && alone.material == under.material,
        "the mesh under the budget differs from the mesh alone"
    );
    println!(
        "PASS TRELLIS2_T4_BUDGET seed=8 res={} vertices={} faces={} held={held}",
        under.resolution,
        under.vertices.len() / 3,
        under.faces.len() / 3
    );
    Ok(())
}

/// The holder child: this test binary run again with FF_POOL_HOLDER_BYTES set. It allocates that many bytes on the
/// device, prints HELD, waits for one line on stdin, then frees them and exits. The harness prints its "test <name>
/// ... " prefix on the same line, so the parent takes the line that ends with HELD.
fn spawn_pool_holder(
    bytes: usize,
) -> Result<(
    std::process::Child,
    std::io::BufReader<std::process::ChildStdout>,
)> {
    let name = concat!(
        module_path!(),
        "::loads_count_their_own_allocations_when_free_rises_gpu"
    );
    let name = name.split_once("::").context("module path")?.1;
    let mut child = std::process::Command::new(std::env::current_exe()?)
        .args([
            "--exact",
            name,
            "--include-ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("FF_POOL_HOLDER_BYTES", bytes.to_string())
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()?;
    let mut reader = std::io::BufReader::new(child.stdout.take().context("holder stdout")?);
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            let status = child.wait()?;
            anyhow::bail!("pool holder exited with {status} before signalling");
        }
        if line.trim_end().ends_with("HELD") {
            return Ok((child, reader));
        }
    }
}

/// Runs one load on its own thread while a child process holds `held` bytes on the device. The child releases them
/// once the load has allocated `threshold` bytes in this process's default memory pool, so the pool's free bytes rise
/// between the load's two readings. `load` builds the load's device and calls `ready` just before the loader. Returns
/// the load's value and the pool's free bytes around it, after at most three attempts.
fn with_rising_free<T, L>(
    probe: &Device,
    held: usize,
    threshold: usize,
    load: &L,
) -> Result<(T, usize, usize)>
where
    T: Send,
    L: Fn(&dyn Fn()) -> Result<T> + Sync,
{
    for _ in 0..3 {
        let (mut child, mut reader) = spawn_pool_holder(held)?;
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<()>();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<Result<T>>();
        let (result, rose, free_before) = std::thread::scope(|scope| {
            // The worker owns both senders, so a panic in the load ends the parent's wait.
            let worker = scope.spawn(move || {
                let _ = done_tx.send(load(&move || {
                    let _ = ready_tx.send(());
                }));
            });
            ready_rx
                .recv()
                .context("load thread ended before its first reading")?;
            let used_before = probe.memory_used()?;
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
            loop {
                if probe.memory_used()? >= used_before.saturating_add(threshold) {
                    break;
                }
                match done_rx.try_recv() {
                    Err(std::sync::mpsc::TryRecvError::Empty) => {}
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        worker
                            .join()
                            .map_err(|_| anyhow::anyhow!("load thread panicked"))?;
                        anyhow::bail!("load thread ended without a result");
                    }
                    Ok(Err(error)) => return Err(error),
                    Ok(Ok(_)) => {
                        anyhow::bail!("the load ended before it allocated {threshold} bytes")
                    }
                }
                ensure!(
                    std::time::Instant::now() < deadline,
                    "the load did not allocate {threshold} bytes"
                );
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
            let (free_before, _) = probe.ctx.mem_get_info()?;
            child
                .stdin
                .take()
                .context("holder stdin")?
                .write_all(b"\n")?;
            let mut rose = false;
            let result = loop {
                match done_rx.try_recv() {
                    Ok(result) => break result,
                    Err(std::sync::mpsc::TryRecvError::Empty) => {
                        let (free, _) = probe.ctx.mem_get_info()?;
                        rose |= free >= free_before + held / 2;
                        std::thread::sleep(std::time::Duration::from_micros(200));
                    }
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        worker
                            .join()
                            .map_err(|_| anyhow::anyhow!("load thread panicked"))?;
                        anyhow::bail!("load thread ended without a result");
                    }
                }
            };
            Ok::<_, anyhow::Error>((result, rose, free_before))
        })?;
        let mut rest = String::new();
        reader.read_to_string(&mut rest)?;
        let status = child.wait()?;
        ensure!(status.success(), "pool holder exited with {status}");
        let (free_after, _) = probe.ctx.mem_get_info()?;
        if rose && free_after > free_before {
            return Ok((result?, free_before, free_after));
        }
    }
    anyhow::bail!("the pool's free bytes did not rise across the load in three attempts")
}

#[ignore = "unified pool, GPU, published weights: FF_TRELLIS2_SS_CHECKPOINT FF_DINOV2_MODEL FF_CLIP_MODEL FF_TRELLIS2_DINO FLYINGFISH_RUNTIME_DIR; FF_POOL_HOLDER_BYTES selects the holder child"]
#[test]
fn loads_count_their_own_allocations_when_free_rises_gpu() -> Result<()> {
    if let Some(bytes) = std::env::var_os("FF_POOL_HOLDER_BYTES") {
        let device = Device::new(0)?;
        let held = device
            .stream
            .alloc_zeros::<u8>(bytes.to_string_lossy().parse::<usize>()?)?;
        device.stream.synchronize()?;
        println!("HELD");
        let mut line = String::new();
        std::io::stdin().read_line(&mut line)?;
        drop(held);
        device.stream.synchronize()?;
        return Ok(());
    }
    let probe = Device::new(0)?;
    if !probe.unified_pool()? {
        println!(
            "SKIP loads_count_their_own_allocations_when_free_rises_gpu: the pool is not unified"
        );
        return Ok(());
    }
    let path = |name: &str| -> Result<std::path::PathBuf> {
        std::env::var_os(name)
            .map(std::path::PathBuf::from)
            .with_context(|| format!("{name} missing"))
    };
    let checkpoint = path("FF_TRELLIS2_SS_CHECKPOINT")?;
    let dinov2 = path("FF_DINOV2_MODEL")?;
    let clip = path("FF_CLIP_MODEL")?;
    let dinov3 = path("FF_TRELLIS2_DINO")?;
    let runtime = path("FLYINGFISH_RUNTIME_DIR")?;
    std::fs::create_dir_all(&runtime)?;
    let (_, total) = probe.ctx.mem_get_info()?;
    let limit = total - total / 8;
    let held = 8usize << 30;
    let mut defects = 0usize;

    let ((), ss_before, ss_after) =
        with_rising_free(&probe, held, 1 << 30, &|ready: &dyn Fn()| -> Result<()> {
            let device = Device::new(0)?;
            let ops = crate::backend::gpu::ops::common::Ops::new(&device.ctx)?;
            let mut blas = Blas::new(
                &device,
                &ops,
                &runtime,
                std::rc::Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
                    false,
                    "pool rise".into(),
                )),
            )?;
            ready();
            TrellisSsFlow::load(&device, &mut blas, &checkpoint, 1029, limit)?;
            Ok(())
        })?;
    println!("POOL_RISE load=ss_flow free_before={ss_before} free_after={ss_after} result=PASS");

    let (hi3d, hi3d_before, hi3d_after) = with_rising_free(
        &probe,
        held,
        1 << 30,
        &|ready: &dyn Fn()| -> Result<usize> {
            let device = Device::new(0)?;
            let ops = crate::backend::gpu::ops::common::Ops::new(&device.ctx)?;
            let mut blas = Blas::new(
                &device,
                &ops,
                &runtime,
                std::rc::Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
                    false,
                    "pool rise".into(),
                )),
            )?;
            ready();
            Ok(crate::backend::Hi3DImageConditioner::load(
                &device, &mut blas, &dinov2, &clip, limit,
            )?
            .allocated_bytes)
        },
    )?;
    let hi3d_ok = hi3d >= 256 << 20;
    defects += usize::from(!hi3d_ok);
    println!(
        "POOL_RISE load=hi3d_conditioner free_before={hi3d_before} free_after={hi3d_after} allocated_bytes={hi3d} result={}",
        if hi3d_ok { "PASS" } else { "DEFECT" }
    );

    let (trellis, trellis_before, trellis_after) = with_rising_free(
        &probe,
        held,
        512 << 20,
        &|ready: &dyn Fn()| -> Result<usize> {
            let device = Device::new(0)?;
            let ops = crate::backend::gpu::ops::common::Ops::new(&device.ctx)?;
            let mut blas = Blas::new(
                &device,
                &ops,
                &runtime,
                std::rc::Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
                    false,
                    "pool rise".into(),
                )),
            )?;
            ready();
            Ok(crate::backend::TrellisImageConditioner::load(
                &device,
                &mut blas,
                &dinov3,
                512,
                &[],
                limit,
            )?
            .allocated_bytes)
        },
    )?;
    let trellis_ok = trellis >= 256 << 20;
    defects += usize::from(!trellis_ok);
    println!(
        "POOL_RISE load=trellis_conditioner free_before={trellis_before} free_after={trellis_after} allocated_bytes={trellis} result={}",
        if trellis_ok { "PASS" } else { "DEFECT" }
    );

    ensure!(
        defects == 0,
        "a load did not count its own allocations while the pool's free bytes rose"
    );
    Ok(())
}

#[test]
fn trellis2_sm75_weight_conditioning_and_capture_encoding() -> Result<()> {
    let kept = super::trellis_f32_kept_names(2);
    ensure!(kept.len() == 10 + 2 * 7, "f32 kept count {}", kept.len());
    ensure!(
        kept.contains("input_layer.weight")
            && kept.contains("blocks.1.self_attn.q_rms_norm.gamma")
            && !kept.contains("blocks.0.self_attn.to_qkv.weight"),
        "unexpected f32 kept set"
    );

    let vals = [1.5f32, -0.25, 65280.0, 0.0];
    let raw: Vec<u8> = vals
        .iter()
        .flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes())
        .collect();
    let bf_words =
        super::encode_trellis_bf16_weight("blocks.0.self_attn.to_qkv.weight", &raw, false)?;
    let fp16_words =
        super::encode_trellis_bf16_weight("blocks.0.self_attn.to_qkv.weight", &raw, true)?;
    for (i, &v) in vals.iter().enumerate() {
        ensure!(bf_words[i].to_bits() == bf16::from_f32(v).to_bits());
        ensure!(fp16_words[i].to_bits() == half::f16::from_f32(v).to_bits());
    }
    ensure!(
        super::decode_trellis_capture(&bf_words, false) == vals.to_vec()
            && super::decode_trellis_capture(&fp16_words, true) == vals.to_vec(),
        "capture decode mismatch"
    );
    ensure!(
        super::decode_trellis_capture(&fp16_words, false)[0] != 1.5,
        "fp16/bf16 capture decode must differ"
    );

    for bad in [
        bf16::from_f32(65536.0),
        bf16::from_f32(-65536.0),
        bf16::NAN,
        bf16::INFINITY,
    ] {
        let bad_raw = bad.to_bits().to_le_bytes();
        let err = super::encode_trellis_bf16_weight("blocks.0.mlp.mlp.0.weight", &bad_raw, true)
            .expect_err("out-of-range BF16 weight escaped sm75 range check");
        ensure!(
            format!("{err:#}").contains("blocks.0.mlp.mlp.0.weight"),
            "missing tensor name: {err:#}"
        );
    }
    let encode_cond = |values: &[f32], fp16_store: bool| {
        <bf16 as crate::backend::gpu::models::pixal3d::FlowElement>::encode_host(
            "trellis2 flow conditioning",
            values,
            fp16_store,
        )
    };
    for bad in [
        65519.0f32,
        -65519.0,
        65536.0,
        -65536.0,
        f32::NAN,
        f32::INFINITY,
    ] {
        let cond_err = encode_cond(&[bad], true)
            .expect_err("out-of-range conditioning escaped sm75 range check");
        ensure!(
            format!("{cond_err:#}").contains("trellis2 flow conditioning"),
            "missing conditioning label: {cond_err:#}"
        );
    }
    for bad in [f32::NAN, f32::INFINITY] {
        let cond_err = encode_cond(&[bad], false)
            .expect_err("a non-finite conditioning escaped the BF16 device");
        ensure!(
            format!("{cond_err:#}").contains("trellis2 flow conditioning"),
            "missing conditioning label: {cond_err:#}"
        );
    }
    // The conditioning is cast from F32 once: ten mantissa bits below sm80 (1 + 2^-10 survives, the
    // halfway 1 + 2^-11 ties to even), 65504 stored and 65519 refused as the kernels of sm75 do, the
    // seven of BF16 where the device stores BF16.
    let ten_bits = 1.0f32 + 2.0f32.powi(-10);
    let cond_f16 = encode_cond(
        &[
            ten_bits,
            -ten_bits,
            1.0 + 2.0f32.powi(-11),
            1.0 + 2.0f32.powi(-7),
            65504.0,
            1e-8,
        ],
        true,
    )?;
    let f16_words: Vec<u16> = cond_f16.iter().map(|w| w.to_bits()).collect();
    ensure!(
        f16_words == [0x3C01, 0xBC01, 0x3C00, 0x3C08, 0x7BFF, 0x0000],
        "conditioning below sm80 is not the F16 word of the F32 value: {f16_words:x?}"
    );
    // Where the device stores BF16 the words are those of bf16::from_f32, the words the callers made before: a
    // table over the range, with the two roundings of a tie (a tie goes to the even word).
    let table = [
        1.5f32,
        -0.25,
        65280.0,
        0.0,
        65504.0,
        1e-8,
        1.0 + 2.0f32.powi(-8),
        1.0 + 3.0 * 2.0f32.powi(-8),
        -(1.0 + 2.0f32.powi(-8)),
        2.0f32.powi(-126),
        3.0e38,
    ];
    let cond_bf16 = encode_cond(&table, false)?;
    ensure!(
        cond_bf16
            .iter()
            .zip(table.iter())
            .all(|(word, &v)| word.to_bits() == bf16::from_f32(v).to_bits()),
        "conditioning on a BF16 device is not the BF16 word of every value of the table"
    );
    let bf16_ties: Vec<u16> = cond_bf16[6..9].iter().map(|w| w.to_bits()).collect();
    ensure!(
        bf16_ties == [0x3F80, 0x3F82, 0xBF80],
        "a tie of the BF16 cast does not go to the even word: {bf16_ties:x?}"
    );
    // The latent the texture flow concatenates reaches the rows of the input in F32: each channel comes
    // back to the units of the state with its own mean and standard deviation, and bits beyond the seven
    // of BF16 survive that and the row of the input. The latent is mean + scale * unit in exact F32.
    let mean = [1.0f32, -2.0, 0.5, 4.0];
    let scale = [2.0f32, 0.25, 8.0, 0.5];
    let units = [
        1.0f32 + 2.0f32.powi(-11),
        -(1.0 + 5.0 * 2.0f32.powi(-14)),
        1.0 + 3.0 * 2.0f32.powi(-12),
        -(1.0 + 2.0f32.powi(-13)),
        1.0 + 7.0 * 2.0f32.powi(-15),
        1.0 + 2.0f32.powi(-10),
        -(1.0 + 9.0 * 2.0f32.powi(-14)),
        1.0 + 2.0f32.powi(-12),
    ];
    let shape_slat: Vec<f32> = (0..8)
        .map(|i| mean[i % 4] + scale[i % 4] * units[i])
        .collect();
    let words = |values: &[f32]| -> Vec<u32> { values.iter().map(|v| v.to_bits()).collect() };
    let concat = texture_concat(&shape_slat, &mean, &scale);
    ensure!(
        words(&concat) == words(&units),
        "the latent does not come back to the units of the state channel by channel in F32: {:x?}",
        words(&concat)
    );
    ensure!(
        texture_concat(
            &[3.0, 0.0, 6.0, 5.0],
            &[1.0, 2.0, 2.0, 3.0],
            &[2.0, 4.0, 1.0, 0.5]
        ) == [1.0, -0.5, 4.0, 4.0],
        "the latent is not brought back to the units of the state channel by channel"
    );
    let state = [0.25f32, -0.5, 1.5, 2.0, -3.0, 4.0];
    let rows = flow_input_rows(&state, &concat, 3, 7);
    let expected: Vec<f32> = [
        state[0], state[1], state[2], units[0], units[1], units[2], units[3], state[3], state[4],
        state[5], units[4], units[5], units[6], units[7],
    ]
    .to_vec();
    ensure!(
        words(&rows) == words(&expected),
        "the rows of the input are not the state channels, then the latent channels, in F32"
    );
    let ok_bf16_big = bf16::from_f32(65536.0).to_bits().to_le_bytes();
    ensure!(
        super::encode_trellis_bf16_weight("blocks.0.mlp.mlp.0.weight", &ok_bf16_big, false)?[0]
            .to_bits()
            == bf16::from_f32(65536.0).to_bits(),
        "native BF16 path altered valid BF16 value"
    );
    Ok(())
}
