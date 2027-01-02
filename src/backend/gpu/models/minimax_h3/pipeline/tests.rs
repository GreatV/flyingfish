use super::*;

#[cfg(test)]
#[derive(Clone, serde::Deserialize)]
pub(in crate::backend::gpu::models::minimax_h3) struct CompositionCell {
    pub(in crate::backend::gpu::models::minimax_h3) shape: Vec<usize>,
    pub(in crate::backend::gpu::models::minimax_h3) tau_abs: f64,
    pub(in crate::backend::gpu::models::minimax_h3) tau_rmse: f64,
    pub(in crate::backend::gpu::models::minimax_h3) tau_relative_rmse: f64,
    pub(in crate::backend::gpu::models::minimax_h3) gating: bool,
    pub(in crate::backend::gpu::models::minimax_h3) gating_metrics: Vec<String>,
    pub(in crate::backend::gpu::models::minimax_h3) reference_arms: Vec<String>,
}

#[cfg(test)]
#[derive(serde::Deserialize)]
pub(in crate::backend::gpu::models::minimax_h3) struct ConditionerReading {
    pub(in crate::backend::gpu::models::minimax_h3) cpu_row: Vec<f32>,
    pub(in crate::backend::gpu::models::minimax_h3) max_abs: f64,
    pub(in crate::backend::gpu::models::minimax_h3) rmse: f64,
    pub(in crate::backend::gpu::models::minimax_h3) coordinate_abs: f64,
}

#[cfg(test)]
#[derive(serde::Deserialize)]
pub(in crate::backend::gpu::models::minimax_h3) struct ConditionerSinkErratum {
    pub(in crate::backend::gpu::models::minimax_h3) date: String,
    pub(in crate::backend::gpu::models::minimax_h3) native_arrays_read: bool,
    pub(in crate::backend::gpu::models::minimax_h3) row: usize,
    pub(in crate::backend::gpu::models::minimax_h3) sink_factor: f64,
    pub(in crate::backend::gpu::models::minimax_h3) min_row_norm_factor: f64,
    pub(in crate::backend::gpu::models::minimax_h3) sink_channels: Vec<usize>,
    pub(in crate::backend::gpu::models::minimax_h3) outlier_threshold: f64,
}

#[cfg(test)]
#[derive(serde::Deserialize)]
pub(in crate::backend::gpu::models::minimax_h3) struct CompositionFloors {
    pub(in crate::backend::gpu::models::minimax_h3) freeze_revision: String,
    pub(in crate::backend::gpu::models::minimax_h3) formula: String,
    pub(in crate::backend::gpu::models::minimax_h3) native_candidate_run: bool,
    pub(in crate::backend::gpu::models::minimax_h3) native_candidate_used_in_floor: bool,
    pub(in crate::backend::gpu::models::minimax_h3) r6_qualified: bool,
    pub(in crate::backend::gpu::models::minimax_h3) r6_control_checks: usize,
    pub(in crate::backend::gpu::models::minimax_h3) conditioner_partition: serde_json::Value,
    pub(in crate::backend::gpu::models::minimax_h3) cells:
        std::collections::BTreeMap<String, CompositionCell>,
    pub(in crate::backend::gpu::models::minimax_h3) conditioner_reading: ConditionerReading,
    pub(in crate::backend::gpu::models::minimax_h3) conditioner_sink_erratum:
        ConditionerSinkErratum,
    pub(in crate::backend::gpu::models::minimax_h3) stage_controls:
        std::collections::BTreeMap<String, bool>,
}

#[cfg(test)]
pub(in crate::backend::gpu::models::minimax_h3) struct CompositionGate {
    pub(in crate::backend::gpu::models::minimax_h3) root: std::path::PathBuf,
    pub(in crate::backend::gpu::models::minimax_h3) floors: CompositionFloors,
    pub(in crate::backend::gpu::models::minimax_h3) gating: usize,
    pub(in crate::backend::gpu::models::minimax_h3) measurements: usize,
    pub(in crate::backend::gpu::models::minimax_h3) controls: usize,
    pub(in crate::backend::gpu::models::minimax_h3) control_failed: bool,
    pub(in crate::backend::gpu::models::minimax_h3) defects: Vec<String>,
    pub(in crate::backend::gpu::models::minimax_h3) seen: std::collections::BTreeSet<String>,
    pub(in crate::backend::gpu::models::minimax_h3) capture: Option<(std::path::PathBuf, String)>,
}

#[cfg(test)]
pub(in crate::backend::gpu::models::minimax_h3) fn composition_stamp() -> Result<String> {
    let output = std::process::Command::new("date")
        .args(["-u", "+%Y-%m-%dT%H:%M:%SZ"])
        .output()?;
    ensure!(output.status.success(), "Runner FAIL UTC clock command");
    Ok(String::from_utf8(output.stdout)?.trim().to_owned())
}

#[cfg(test)]
fn composition_values(root: &Path, relative: &str, shape: &[usize]) -> Result<Vec<f64>> {
    use safetensors::{Dtype, SafeTensors};
    let path = root.join(relative).with_extension("safetensors");
    let bytes = std::fs::read(&path).with_context(|| format!("open {}", path.display()))?;
    let file = SafeTensors::deserialize(&bytes)?;
    let value = file.tensor("value")?;
    ensure!(
        value.shape() == shape,
        "Runner FAIL {relative} shape {:?} != {shape:?}",
        value.shape()
    );
    let values: Vec<f64> = match value.dtype() {
        Dtype::BF16 => value
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f64::from(bf16::from_bits(u16::from_le_bytes(*b)).to_f32()))
            .collect(),
        Dtype::F32 => value
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f64::from(f32::from_le_bytes(*b)))
            .collect(),
        Dtype::F64 => value
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| f64::from_le_bytes(*b))
            .collect(),
        Dtype::I64 => value
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b) as f64)
            .collect(),
        Dtype::U8 => value.data().iter().map(|&v| f64::from(v)).collect(),
        other => anyhow::bail!("Runner FAIL {relative} dtype {other:?}"),
    };
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "Runner FAIL {relative} nonfinite fixture"
    );
    Ok(values)
}

#[cfg(test)]
impl CompositionGate {
    pub(in crate::backend::gpu::models::minimax_h3) fn read(root: &Path) -> Result<Self> {
        let floors: CompositionFloors =
            serde_json::from_slice(&std::fs::read(root.join("FROZEN_FLOORS.json"))?)?;
        ensure!(
            floors.freeze_revision == "r6-conv"
                && floors.formula == "max(2 * worst_valid_reference_pair, 1e-6)"
                && !floors.native_candidate_run
                && !floors.native_candidate_used_in_floor
                && floors.r6_qualified
                && floors.r6_control_checks == 41,
            "Runner FAIL composition floor declaration"
        );
        let outliers: Vec<usize> =
            serde_json::from_value(floors.conditioner_partition["outlier_channels"].clone())
                .context("Runner FAIL conditioner partition outlier_channels")?;
        let threshold = floors.conditioner_partition["threshold"]
            .as_f64()
            .context("Runner FAIL conditioner partition threshold")?;
        let erratum = &floors.conditioner_sink_erratum;
        ensure!(
            erratum.date == "2026-12-12"
                && !erratum.native_arrays_read
                && erratum.row == 20
                && erratum.sink_factor.to_bits() == 5.0_f64.to_bits()
                && erratum.min_row_norm_factor.to_bits() == 0.5_f64.to_bits()
                && threshold.is_finite()
                && threshold > 0.0
                && !outliers.is_empty()
                && outliers.len() < 5120
                && outliers.windows(2).all(|v| v[0] < v[1])
                && outliers.iter().all(|&v| v < 5120)
                && erratum.sink_channels == outliers
                && erratum.outlier_threshold.to_bits() == threshold.to_bits(),
            "Runner FAIL conditioner sink erratum declaration"
        );
        for stage in [
            "conditioner",
            "anchor",
            "transformer_video",
            "transformer_audio",
            "video_decoder",
            "audio_decoder",
        ] {
            ensure!(
                floors.stage_controls.get(stage) == Some(&true),
                "Runner FAIL {stage} has no detected reference control"
            );
        }
        for (key, cell) in &floors.cells {
            ensure!(
                [cell.tau_abs, cell.tau_rmse, cell.tau_relative_rmse]
                    .into_iter()
                    .all(|v| v.is_finite() && v >= 1e-6),
                "Runner FAIL {key} invalid floor"
            );
            ensure!(
                (cell.gating_metrics == ["max_abs", "rmse"]
                    || cell.gating_metrics == ["max_abs", "rmse", "relative_rmse"])
                    && !cell.reference_arms.is_empty(),
                "Runner FAIL {key} scoring declaration"
            );
        }
        ensure!(
            !floors
                .cells
                .keys()
                .any(|key| key.starts_with("conditioner-effect/")),
            "Runner FAIL functional conditioner cells are not composition gates"
        );
        for case in ["text", "first", "last", "both"] {
            for part in ["bulk", "outlier"] {
                let key = format!("producer/{case}/conditioner/{part}");
                let cell = floors
                    .cells
                    .get(&key)
                    .context("conditioner subcell missing")?;
                ensure!(
                    cell.gating == (case == "text")
                        && cell.gating_metrics == ["max_abs", "rmse"]
                        && cell.reference_arms == ["arm-a", "arm-b", "arm-e"],
                    "Runner FAIL {key} conditioner status or references"
                );
            }
        }
        Ok(Self {
            root: root.to_path_buf(),
            floors,
            gating: 0,
            measurements: 0,
            controls: 0,
            control_failed: false,
            defects: Vec::new(),
            seen: std::collections::BTreeSet::new(),
            capture: None,
        })
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn complete(
        &self,
        case: &str,
        conv_only: bool,
    ) -> Result<()> {
        let expected: std::collections::BTreeSet<_> = self
            .floors
            .cells
            .iter()
            .filter(|(key, floor)| {
                let conv = (key.starts_with("producer/") && key.contains("/anchor-"))
                    || (key.starts_with("replay/") && key.contains("/decoded-"));
                floor.gating && key.split('/').nth(1) == Some(case) && (!conv_only || conv)
            })
            .map(|(key, _)| key.clone())
            .collect();
        ensure!(
            !expected.is_empty() && self.seen == expected,
            "Runner FAIL case={case} gating coverage missing={:?} extra={:?}",
            expected.difference(&self.seen).collect::<Vec<_>>(),
            self.seen.difference(&expected).collect::<Vec<_>>()
        );
        if conv_only {
            let cells = match case {
                "text" => 4,
                "first" | "last" => 5,
                "both" => 6,
                _ => anyhow::bail!("Runner FAIL unknown conv case {case}"),
            };
            ensure!(
                expected.len() == cells
                    && expected
                        .iter()
                        .all(|key| self.floors.cells[key].reference_arms
                            == if key.contains("/decoded-video-") {
                                ["arm-a", "arm-b", "arm-c"]
                            } else {
                                ["arm-a", "arm-b", "arm-f"]
                            })
                    && self.gating == cells * 3
                    && self.controls == 0
                    && !self.control_failed,
                "Runner FAIL case={case} conv cells, references or comparison count"
            );
            return Ok(());
        }
        let exact = expected
            .iter()
            .filter(|key| key.starts_with("replay/") && key.contains("/decoder-"))
            .count();
        let comparisons = expected
            .iter()
            .filter(|key| !(key.starts_with("replay/") && key.contains("/decoder-")))
            .map(|key| self.floors.cells[key].reference_arms.len())
            .sum::<usize>()
            + usize::from(case == "first" || case == "both");
        let controls = match case {
            "text" => 2,
            "both" => 1,
            _ => 0,
        };
        ensure!(
            exact == 2
                && self.gating == comparisons
                && self.controls == controls
                && !self.control_failed,
            "Runner FAIL case={case} comparison count or control strength"
        );
        Ok(())
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn values(
        &self,
        relative: &str,
        shape: &[usize],
    ) -> Result<Vec<f64>> {
        composition_values(&self.root, relative, shape)
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn f32(
        &self,
        relative: &str,
        shape: &[usize],
    ) -> Result<Vec<f32>> {
        let values: Vec<f32> = self
            .values(relative, shape)?
            .into_iter()
            .map(|v| v as f32)
            .collect();
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "Runner FAIL {relative} F32 overflow"
        );
        Ok(values)
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn exact<A: crate::numerics::verify::Scalar>(
        &self,
        relative: &str,
        candidate: &[A],
        shape: &[usize],
    ) -> Result<()> {
        let reference = self.values(relative, shape)?;
        ensure!(
            candidate.len() == reference.len()
                && candidate
                    .iter()
                    .zip(&reference)
                    .all(|(&a, &b)| a.to_f64().to_bits() == b.to_bits()),
            "Runner FAIL {relative} input bits differ"
        );
        println!(
            "HYPERFLOW_EXACT PASS input={relative} shape={shape:?} bits=0 utc={}",
            composition_stamp()?
        );
        Ok(())
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn bf16_video_floors(
        &mut self,
        case: &str,
        mode: &str,
    ) -> Result<()> {
        let file = format!("BF16_VIDEO_{}_FLOORS.json", mode.to_ascii_uppercase());
        let frozen: serde_json::Value =
            serde_json::from_slice(&std::fs::read(self.root.join(file)).with_context(|| {
                format!("Runner FAIL missing publisher BF16 video freeze {mode}")
            })?)?;
        ensure!(
            frozen["precision"] == "publisher-bf16"
                && frozen["formula"] == "max(2 * worst_valid_reference_pair, 1e-6)"
                && frozen["native_arrays_read"] == false
                && frozen["controls"][mode][case] == true,
            "Runner FAIL unqualified BF16 video floor {mode}/{case}"
        );
        for (role, shape) in [
            ("decoded-video-sample", vec![1, 3, 5, 768, 1344]),
            ("decoded-video-stats", vec![124, 3, 4]),
            ("decoded-video-seams", vec![3, 14, 96, 168]),
        ] {
            let key = format!("{mode}/{case}/{role}");
            let mut cell: CompositionCell =
                serde_json::from_value(frozen["cells"][&key].clone())
                    .with_context(|| format!("Runner FAIL absent BF16 floor {key}"))?;
            ensure!(
                cell.shape == shape
                    && cell.gating
                    && cell.gating_metrics == ["max_abs", "rmse"]
                    && cell.reference_arms == ["arm-a", "arm-b", "arm-c"]
                    && [cell.tau_abs, cell.tau_rmse]
                        .iter()
                        .all(|v| v.is_finite() && *v >= 1e-6),
                "Runner FAIL malformed BF16 floor {key}"
            );
            if mode == "free" {
                cell.gating = false;
            }
            self.floors.cells.insert(key, cell);
        }
        Ok(())
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn media(
        &mut self,
        case: &str,
        mode: &str,
        generated: &Generated,
    ) -> Result<()> {
        let (shape, decoded) = &generated.video_decoded;
        ensure!(
            shape.len() == 5
                && shape[0] == 1
                && shape[1] == 3
                && shape[2] >= 124
                && shape[3] == 768
                && shape[4] == 1344
                && decoded.len() == shape.iter().product::<usize>(),
            "Runner FAIL decoded video shape {shape:?}"
        );
        let pixels = 768 * 1344;
        let mut sample = Vec::with_capacity(3 * 5 * pixels);
        for channel in 0..3 {
            for frame in [0, 31, 62, 93, 123] {
                let start = (channel * shape[2] + frame) * pixels;
                sample.extend_from_slice(&decoded[start..start + pixels]);
            }
        }
        let mut statistics = Vec::with_capacity(124 * 3 * 4);
        for frame in 0..124 {
            for channel in 0..3 {
                let start = (channel * shape[2] + frame) * pixels;
                let plane = &decoded[start..start + pixels];
                ensure!(
                    plane.iter().all(|v| v.is_finite()),
                    "Runner FAIL decoder nonfinite frame={frame}"
                );
                let mean = plane.iter().map(|v| f64::from(*v)).sum::<f64>() / pixels as f64;
                let variance = plane
                    .iter()
                    .map(|v| (f64::from(*v) - mean).powi(2))
                    .sum::<f64>()
                    / pixels as f64;
                let lo = plane
                    .iter()
                    .map(|v| f64::from(*v))
                    .fold(f64::INFINITY, f64::min);
                let hi = plane
                    .iter()
                    .map(|v| f64::from(*v))
                    .fold(f64::NEG_INFINITY, f64::max);
                statistics.extend([mean, variance.sqrt(), lo, hi]);
            }
        }
        let source = if mode == "replay" { "replay-a" } else { "a" };
        let mut seams = Vec::with_capacity(3 * 14 * 96 * 168);
        for channel in 0..3 {
            for frame in [16, 17, 33, 34, 50, 51, 67, 68, 84, 85, 101, 102, 118, 119] {
                let start = (channel * shape[2] + frame) * pixels;
                for y in (0..768).step_by(8) {
                    seams.extend(
                        decoded[start + y * 1344..start + (y + 1) * 1344]
                            .iter()
                            .step_by(8)
                            .map(|&v| f64::from(v)),
                    );
                }
            }
        }
        for (role, values, extent) in [
            (
                "decoded-video-sample",
                sample.iter().map(|v| f64::from(*v)).collect::<Vec<_>>(),
                vec![1, 3, 5, 768, 1344],
            ),
            ("decoded-video-stats", statistics, vec![124, 3, 4]),
            ("decoded-video-seams", seams, vec![3, 14, 96, 168]),
            (
                "decoded-audio",
                generated
                    .output
                    .audio
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect(),
                vec![2, 165600],
            ),
        ] {
            let relative = if role.starts_with("decoded-video-") {
                format!("bf16-video/{source}/{case}/{role}")
            } else {
                format!("{source}/{case}/{role}")
            };
            self.score(
                &format!("{mode}/{case}/{role}"),
                &relative,
                &values,
                &extent,
            )?;
        }
        Ok(())
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn begin_cell(
        &mut self,
        key: &str,
        shape: &[usize],
    ) -> Result<()> {
        let floor = self
            .floors
            .cells
            .get(key)
            .with_context(|| format!("Runner FAIL missing floor {key}"))?;
        ensure!(
            floor.shape == shape,
            "Runner FAIL {key} candidate shape {shape:?} != {:?}",
            floor.shape
        );
        if floor.gating {
            ensure!(
                self.seen.insert(key.to_owned()),
                "Runner FAIL duplicate gating cell {key}"
            );
        }
        Ok(())
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn score_values<
        A: crate::numerics::verify::Scalar,
    >(
        &mut self,
        key: &str,
        arm: &str,
        candidate: &[A],
        reference: &[f64],
    ) -> Result<()> {
        let floor = self
            .floors
            .cells
            .get(key)
            .context("Runner FAIL score cell")?;
        let m = crate::numerics::verify::metrics(key, candidate, reference)?;
        let pass = m.max_abs <= floor.tau_abs
            && m.rmse <= floor.tau_rmse
            && (!floor.gating_metrics.iter().any(|v| v == "relative_rmse")
                || m.rel_rmse <= floor.tau_relative_rmse);
        let result = if !floor.gating {
            "MEASUREMENT"
        } else if pass {
            "PASS"
        } else {
            "DEFECT"
        };
        println!(
            "HYPERFLOW_CELL {result} cell={key} reference={arm} max_abs={} rmse={} relative_rmse={} tau_abs={} tau_rmse={} tau_relative_rmse={} utc={}",
            m.max_abs,
            m.rmse,
            m.rel_rmse,
            floor.tau_abs,
            floor.tau_rmse,
            floor.tau_relative_rmse,
            composition_stamp()?
        );
        if floor.gating {
            self.gating += 1;
            if !pass {
                self.defects.push(format!("{key}/{arm}"));
            }
        } else {
            self.measurements += 1;
        }
        Ok(())
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn score<A: crate::numerics::verify::Scalar>(
        &mut self,
        key: &str,
        relative: &str,
        candidate: &[A],
        shape: &[usize],
    ) -> Result<()> {
        self.begin_cell(key, shape)?;
        if let Some((directory, device)) = &self.capture {
            let file = directory.join(key.replace('/', "-"));
            if key.ends_with("decoded-video-stats") {
                let path = file.with_extension("json");
                ensure!(!path.exists(), "Runner FAIL capture already exists");
                let values: Vec<_> = candidate.iter().map(|&v| v.to_f64()).collect();
                ensure!(
                    values.iter().all(|v| v.is_finite()),
                    "Runner FAIL capture nonfinite"
                );
                std::fs::write(
                    path,
                    serde_json::to_vec(&serde_json::json!({"shape":shape,"value":values}))?,
                )?;
            } else {
                let path = file.with_extension("safetensors");
                ensure!(!path.exists(), "Runner FAIL capture already exists");
                let mut trace = crate::format::trace::Trace::default();
                trace.set_device(device)?;
                trace.add(
                    "value".into(),
                    shape.to_vec(),
                    candidate.iter().map(|&v| v.to_f64() as f32).collect(),
                )?;
                trace.save(&path)?;
            }
        }
        for arm in self.floors.cells[key].reference_arms.clone() {
            let reference = self.values(&format!("{arm}/{relative}"), shape)?;
            self.score_values(key, &arm, candidate, &reference)?;
        }
        Ok(())
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn conditioner(
        &mut self,
        case: &str,
        values: &[bf16],
    ) -> Result<()> {
        ensure!(
            values.len().is_multiple_of(5120),
            "Runner FAIL conditioner extent"
        );
        let rows = values.len() / 5120;
        let outliers: Vec<usize> =
            serde_json::from_value(self.floors.conditioner_partition["outlier_channels"].clone())?;
        ensure!(
            !outliers.is_empty()
                && outliers.len() < 5120
                && outliers.windows(2).all(|v| v[0] < v[1])
                && outliers.iter().all(|&v| v < 5120),
            "Runner FAIL conditioner partition"
        );
        for (part, is_outlier) in [("bulk", false), ("outlier", true)] {
            let channels: Vec<_> = (0..5120)
                .filter(|c| outliers.binary_search(c).is_ok() == is_outlier)
                .collect();
            let actual: Vec<_> = values
                .as_chunks::<5120>()
                .0
                .iter()
                .flat_map(|row| channels.iter().map(|&c| row[c]))
                .collect();
            let key = format!("producer/{case}/conditioner/{part}");
            self.begin_cell(&key, &[1, rows, channels.len()])?;
            for arm in self.floors.cells[&key].reference_arms.clone() {
                let full = self.values(
                    &format!("{arm}/producer-a/{case}/conditioner"),
                    &[1, rows, 5120],
                )?;
                let reference: Vec<_> = full
                    .as_chunks::<5120>()
                    .0
                    .iter()
                    .flat_map(|row| channels.iter().map(|&c| row[c]))
                    .collect();
                self.score_values(&key, &arm, &actual, &reference)?;
            }
        }
        if case == "both" {
            let refs = ["arm-a", "arm-b", "arm-e"].map(|arm| -> Result<f64> {
                Ok(self.values(
                    &format!("{arm}/producer-a/{case}/conditioner"),
                    &[1, rows, 5120],
                )?[1953 * 5120 + 731])
            });
            let [a, b, e] = refs;
            println!(
                "HYPERFLOW_NAMED_MEASUREMENT cell=producer/both/conditioner/row1953-column731 native={} reference_a={} reference_b={} reference_e={} gating=false",
                values[1953 * 5120 + 731],
                a?,
                b?,
                e?
            );
            self.measurements += 1;
        }
        Ok(())
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn sample_step(
        &mut self,
        case: &str,
        i: usize,
        step: &crate::backend::gpu::models::minimax_h3::SampleTrace,
    ) -> Result<()> {
        let common = format!("common/a/{case}");
        let video_rows = self.floors.cells[&format!("free/{case}/post-video-{i}")].shape[0];
        for (role, values, shape) in [
            ("post-video", &step.video, vec![video_rows, 96]),
            ("post-audio", &step.audio, vec![414, 32]),
            ("velocity-video", &step.video_velocity, vec![37296, 96]),
            ("velocity-audio", &step.audio_velocity, vec![414, 32]),
        ] {
            self.score(
                &format!("free/{case}/{role}-{i}"),
                &format!("a/{case}/{role}-{i}"),
                values,
                &shape,
            )?;
        }
        let prefix = (video_rows - 37296) * 96;
        let initial = self.values(&format!("{common}/enter-video-0"), &[video_rows, 96])?;
        ensure!(
            step.video[..prefix]
                .iter()
                .zip(&initial[..prefix])
                .all(|(&a, &b)| f64::from(a).to_bits() == b.to_bits()),
            "Runner FAIL conditioning prefix changed step{i}"
        );
        println!(
            "HYPERFLOW_FORWARD case={case} phase=free step={i} state=COMPLETE utc={}",
            composition_stamp()?
        );
        Ok(())
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn conditioner_reading(
        &mut self,
        values: &[bf16],
    ) -> Result<()> {
        let rule = &self.floors.conditioner_reading;
        let erratum = &self.floors.conditioner_sink_erratum;
        let score = evaluate_conditioner_reading(values, rule, erratum)?;
        println!(
            "HYPERFLOW_CONDITIONER_READING {} branch={} row={} column=731 native={} cpu_f32={} distance={} allowed_coordinate={} max_abs={} allowed_max_abs={} rmse={} allowed_rmse={} bulk_max_abs={} bulk_rmse={} max_outlier_abs={} allowed_outlier={} row_norm={} median_row_norm={} utc={}",
            if score.pass { "PASS" } else { "DEFECT" },
            score.branch,
            erratum.row,
            score.coordinate,
            rule.cpu_row[731],
            score.coordinate_delta,
            rule.coordinate_abs,
            score.all_max_abs,
            rule.max_abs,
            score.all_rmse,
            rule.rmse,
            score.bulk_max_abs,
            score.bulk_rmse,
            score.max_outlier_abs,
            erratum.outlier_threshold,
            score.row_norm,
            score.median_row_norm,
            composition_stamp()?
        );
        self.gating += 1;
        if !score.pass {
            self.defects.push("conditioner/F32-row".into());
        }
        ensure!(
            erratum.sink_channels.binary_search(&0).is_err(),
            "Runner FAIL conditioner reading control column 0 is in sink_channels"
        );
        let mut perturbed = values.to_vec();
        let target = erratum.row * 5120;
        perturbed[target] = bf16::from_f32(perturbed[target].to_f32() + 2500.0);
        let control = evaluate_conditioner_reading(&perturbed, rule, erratum)?;
        let detected = !control.pass;
        println!(
            "HYPERFLOW_CONTROL {} cell=conditioner/F32-row branch={} non_sink_column=0 delta=2500 bulk_max_abs={} bulk_rmse={} allowed_max_abs={} allowed_rmse={} utc={}",
            if detected { "PASS" } else { "FAIL" },
            control.branch,
            control.bulk_max_abs,
            control.bulk_rmse,
            rule.max_abs,
            rule.rmse,
            composition_stamp()?
        );
        self.controls += 1;
        if !detected {
            self.control_failed = true;
        }
        Ok(())
    }

    pub(in crate::backend::gpu::models::minimax_h3) fn handoff_control(
        &mut self,
        stream: &str,
        values: &[f32],
    ) -> Result<()> {
        let swapped: Vec<_> = match stream {
            "audio" => {
                ensure!(
                    values.len() == 414 * 32,
                    "Runner FAIL teacher audio control extent"
                );
                values[207 * 32..]
                    .iter()
                    .chain(&values[..207 * 32])
                    .copied()
                    .collect()
            }
            "video" => {
                ensure!(
                    values.len() == 37296 * 96,
                    "Runner FAIL teacher video control extent"
                );
                values
                    .as_chunks::<96>()
                    .0
                    .iter()
                    .flat_map(|row| row[48..].iter().chain(&row[..48]))
                    .copied()
                    .collect()
            }
            _ => anyhow::bail!("Runner FAIL unknown teacher control stream {stream}"),
        };
        let key = format!("teacher/text/teacher-{stream}-3");
        let floor = self
            .floors
            .cells
            .get(&key)
            .context("Runner FAIL handoff control floor")?;
        let shape = if stream == "video" {
            [37296, 96]
        } else {
            [414, 32]
        };
        for arm in ["arm-a", "arm-b"] {
            let reference = self.values(&format!("{arm}/a/text/teacher-{stream}-3"), &shape)?;
            let m = crate::numerics::verify::metrics(&key, &swapped, &reference)?;
            let ratios = [
                m.max_abs / floor.tau_abs,
                m.rmse / floor.tau_rmse,
                m.rel_rmse / floor.tau_relative_rmse,
            ];
            let detected = ratios.into_iter().any(|r| r > 3.0);
            println!(
                "HYPERFLOW_CONTROL {} cell={key} reference={arm} channel_block_swap=true factor=3 ratio_abs={} ratio_rmse={} ratio_relative_rmse={} utc={}",
                if detected { "PASS" } else { "FAIL" },
                ratios[0],
                ratios[1],
                ratios[2],
                composition_stamp()?
            );
            self.control_failed |= !detected;
        }
        self.controls += 1;
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn one_shot_request_host_buffers_reduce_the_dit_host_budget() -> Result<()> {
    let gib = 1usize << 30;
    let sample = || H3Budget::from_measured(8 * gib, 16 * gib, 2 << 20, 20 * gib);
    let mut budget = sample()?;
    let (host_before, pinned_before) = (budget.host_remaining, budget.spendable_pinned_host());
    let live = [3 * (1 << 20) + 7, 640 << 10, 5];
    let charged = charge_request_host(&mut budget, "video_request_host", &live)?;
    assert_eq!(charged, live.iter().sum::<usize>());
    assert_eq!(budget.host_remaining, host_before - charged);
    assert!(budget.spendable_pinned_host() < pinned_before);
    let mut tight = sample()?;
    let remaining = tight.host_remaining;
    assert!(charge_request_host(&mut tight, "video_request_host", &[remaining, 1]).is_err());
    assert!(charge_request_host(&mut tight, "video_request_host", &[usize::MAX, 1]).is_err());
    assert_eq!(
        charge_request_host(&mut tight, "video_request_host", &[remaining])?,
        remaining
    );
    assert_eq!(tight.host_remaining, 0);
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "GPU; publisher BF16 video / F32 audio references and capture directory"]
fn hyperflow_streamed_decoder_matches_frozen_references() -> Result<()> {
    conv_decoder_gate::<false>(
        true,
        crate::backend::gpu::models::minimax_h3::Placement::Streamed,
    )
}

#[cfg(test)]
#[test]
#[ignore = "GPU; publisher BF16 video / F32 audio references and capture directory"]
fn hyperflow_serial_decoder_matches_frozen_references() -> Result<()> {
    conv_decoder_gate::<true>(
        true,
        crate::backend::gpu::models::minimax_h3::Placement::Derived,
    )
}

#[cfg(test)]
fn conv_decoder_gate<const SERIAL: bool>(
    hyperflow: bool,
    placement: crate::backend::gpu::models::minimax_h3::Placement,
) -> Result<()> {
    use crate::media::image::RgbImage;
    use crate::models::minimax_h3::KeyframeAnchor;
    use crate::models::minimax_h3::prepare_video;
    let path = |key| {
        std::env::var_os(key)
            .map(std::path::PathBuf::from)
            .with_context(|| format!("{key} missing"))
    };
    let case = std::env::var("FF_HYPERFLOW_CASE").context("FF_HYPERFLOW_CASE missing")?;
    let model = path("FF_MODEL")?;
    let component = if hyperflow {
        path("FF_HYPERFLOW_MODEL")?
    } else {
        model.join("transformer")
    };
    let spec = H3Spec::parse(&serde_json::from_slice(&std::fs::read(
        component.join("config.json"),
    )?)?)?;
    ensure!(
        spec.is_hyperflow()? == hyperflow,
        "Runner FAIL HyperFlow component required"
    );
    let mut gate = CompositionGate::read(&path("FF_HYPERFLOW_COMPOSITION")?)?;
    gate.bf16_video_floors(&case, "replay")?;
    let out = path("FF_H3_CAPTURE")?;
    std::fs::create_dir_all(&out)?;
    let image = |height, width, offset| RgbImage {
        height,
        width,
        pixels: (0..height * width * 3)
            .map(|i| ((i * 73 + offset) % 251) as u8)
            .collect(),
    };
    let (first, last) = (image(273, 481, 17), image(389, 267, 83));
    let anchors = match case.as_str() {
        "text" => vec![],
        "first" => vec![(KeyframeAnchor::First, &first)],
        "last" => vec![(KeyframeAnchor::Last, &first)],
        "both" => vec![
            (KeyframeAnchor::First, &first),
            (KeyframeAnchor::Last, &last),
        ],
        _ => anyhow::bail!("Runner FAIL unknown conv case {case}"),
    };
    let encoder = model.join("text_encoder");
    let tokenizer = crate::format::detok::Shared::load(&encoder)?;
    let request = prepare_video(
        &model,
        &spec,
        "A small animal walks beside a wooden bridge in warm daylight.",
        &anchors,
        ((124, 42), (6, (12.0, 3.0))),
        (&encoder, &tokenizer),
    )?;
    let (geometry, _) = request.layout(&spec)?;
    let vae = VaeSpec::read(&model)?;
    let audio = AudioVaeSpec::read(&model)?;
    let video_shape = [
        1,
        vae.latent_channels,
        geometry.latent_frames,
        geometry.latent_height,
        geometry.latent_width,
    ];
    let anchor_shape = [
        1,
        vae.latent_channels,
        1,
        geometry.latent_height,
        geometry.latent_width,
    ];
    ensure!(
        video_shape == [1, 24, 37, 48, 84]
            && request.height == 768
            && request.width == 1344
            && geometry.frames == 124,
        "Runner FAIL conv production geometry"
    );
    for (i, (_, pixels)) in request.keyframes.iter().enumerate() {
        let values: Vec<_> = pixels.iter().map(|&v| f64::from(v)).collect();
        gate.exact(
            &format!("prepared/{case}/keyframe-{i}"),
            &values,
            &[3, 768, 1344],
        )?;
    }
    let runtime = std::env::temp_dir().join(format!("ff-hyperflow-conv-{}", std::process::id()));
    std::fs::create_dir(&runtime)?;
    let result = (|| -> Result<()> {
        let device = Device::new(0)?;
        let ops = Ops::new(&device.ctx)?;
        let mut blas = crate::backend::gpu::models::minimax_h3::open_blas(
            &device,
            &ops,
            &runtime,
            Rc::new(Closure::new(false, "HyperFlow conv cells".into())),
        )?;
        gate.capture = Some((out.clone(), device.info.name.clone()));
        println!(
            "HYPERFLOW_CONV_CASE_START case={case} conditioner_forwards=0 dit_forwards=0 utc={}",
            composition_stamp()?
        );
        let eps = if request.keyframes.is_empty() {
            None
        } else {
            let values = gate.f32(&format!("common/a/{case}/posterior-eps-0"), &anchor_shape)?;
            if request.keyframes.len() == 2 {
                gate.exact(
                    &format!("common/a/{case}/posterior-eps-1"),
                    &values,
                    &anchor_shape,
                )?;
            }
            Some(device.stream.clone_htod(&values)?)
        };
        let mut budget = H3Budget::sample(&device)?;
        let produced = keyframes(
            (&device, &blas, &mut budget),
            &model,
            &request,
            eps.as_ref(),
        )?;
        ensure!(
            produced.len() == anchors.len(),
            "Runner FAIL conv anchor count"
        );
        for (i, values) in produced.iter().enumerate() {
            gate.score(
                &format!("producer/{case}/anchor-{i}"),
                &format!("producer-a/{case}/anchor-{i}"),
                values,
                &anchor_shape,
            )?;
        }
        let video = gate.f32(
            &format!("arm-a/replay-a/{case}/decoder-video-input"),
            &video_shape,
        )?;
        let audio_input = gate.f32(
            &format!("arm-a/replay-a/{case}/decoder-audio-input"),
            &[2, 32, 207],
        )?;
        let mut decode_budget = H3Budget::sample(&device)?;
        let generated = decode::<SERIAL>(
            (&device, &mut blas, &mut decode_budget),
            (&model, &request, None),
            (&geometry, &vae, &audio),
            (video, audio_input),
            placement,
        )?;
        gate.exact(
            &format!("arm-a/replay-a/{case}/decoder-video-input"),
            &generated.video_latents.1,
            &video_shape,
        )?;
        gate.exact(
            &format!("arm-a/replay-a/{case}/decoder-audio-input"),
            &generated.audio_latents.1,
            &[2, 32, 207],
        )?;
        gate.media(&case, "replay", &generated)?;
        gate.complete(&case, true)?;
        Ok(())
    })();
    let cleanup = std::fs::remove_dir_all(&runtime);
    result?;
    cleanup?;
    let pass = gate.defects.is_empty();
    println!(
        "HYPERFLOW_CONV_CASE_COMPLETE case={case} result={} gating_comparisons={} defects={} conditioner_forwards=0 dit_forwards=0 utc={}",
        if pass { "PASS" } else { "DEFECT" },
        gate.gating,
        gate.defects.len(),
        composition_stamp()?
    );
    ensure!(pass, "DEFECT conv cells {:?}", gate.defects);
    Ok(())
}

#[cfg(test)]
#[test]
#[ignore = "GPU; FF_MODEL, FF_HYPERFLOW_MODEL, FF_HYPERFLOW_COMPOSITION fixtures and FF_HYPERFLOW_CASE"]
fn hyperflow_composition_matches_frozen_references() -> Result<()> {
    use crate::media::image::RgbImage;
    use crate::models::minimax_h3::KeyframeAnchor;
    use crate::models::minimax_h3::prepare_video;
    let path = |key| {
        std::env::var_os(key)
            .map(std::path::PathBuf::from)
            .with_context(|| format!("{key} missing"))
    };
    let selected = std::env::var("FF_HYPERFLOW_CASE").context("FF_HYPERFLOW_CASE missing")?;
    ensure!(
        matches!(selected.as_str(), "text" | "first" | "last" | "both"),
        "Runner FAIL unknown composition case {selected}"
    );
    let (model, component) = (path("FF_MODEL")?, path("FF_HYPERFLOW_MODEL")?);
    let spec = H3Spec::parse(&serde_json::from_slice(&std::fs::read(
        component.join("config.json"),
    )?)?)?;
    ensure!(
        spec.is_hyperflow()?,
        "setup needs the HyperFlow fl2va component"
    );
    let shared_gate = Rc::new(std::cell::RefCell::new(CompositionGate::read(&path(
        "FF_HYPERFLOW_COMPOSITION",
    )?)?));
    shared_gate
        .borrow_mut()
        .bf16_video_floors(&selected, "replay")?;
    // 2026-11-22 erratum: free/*/decoded-video-{sample,stats,seams} stay gating=false measurements against the frozen BF16 floors; VAE channel control ctrl_max_abs 4.38-6.17 is below free-trajectory tau_abs 8.00-8.76.
    shared_gate
        .borrow_mut()
        .bf16_video_floors(&selected, "free")?;
    let vae = VaeSpec::read(&model)?;
    let audio_spec = AudioVaeSpec::read(&model)?;
    let image = |height, width, offset| RgbImage {
        height,
        width,
        pixels: (0..height * width * 3)
            .map(|i| ((i * 73 + offset) % 251) as u8)
            .collect(),
    };
    let (first, last) = (image(273, 481, 17), image(389, 267, 83));
    let runtime =
        std::env::temp_dir().join(format!("ff-hyperflow-composition-{}", std::process::id()));
    std::fs::create_dir(&runtime)?;
    let encoder = model.join("text_encoder");
    let tokenizer = crate::format::detok::Shared::load(&encoder)?;
    let result = (|| -> Result<bool> {
        let mut cases = Vec::new();
        for (case, anchors) in [
            ("text", vec![]),
            ("first", vec![(KeyframeAnchor::First, &first)]),
            ("last", vec![(KeyframeAnchor::Last, &first)]),
            (
                "both",
                vec![
                    (KeyframeAnchor::First, &first),
                    (KeyframeAnchor::Last, &last),
                ],
            ),
        ]
        .into_iter()
        .filter(|(case, _)| *case == selected)
        {
            let mut gate = shared_gate.borrow_mut();
            let request = prepare_video(
                &model,
                &spec,
                "A small animal walks beside a wooden bridge in warm daylight.",
                &anchors,
                ((124, 42), (6, (12.0, 3.0))),
                (&encoder, &tokenizer),
            )?;
            let (geometry, layout) = request.layout(&spec)?;
            let common = format!("common/a/{case}");
            let anchor_count = request.keyframes.len();
            let (text_rows, video_rows, audio_rows) = (
                request.token_ids.len(),
                layout.video_indices.len(),
                layout.audio_indices.len(),
            );
            let video_shape = [
                1,
                vae.latent_channels,
                geometry.latent_frames,
                geometry.latent_height,
                geometry.latent_width,
            ];
            let anchor_shape = [
                1,
                vae.latent_channels,
                1,
                geometry.latent_height,
                geometry.latent_width,
            ];
            ensure!(
                video_shape == [1, 24, 37, 48, 84]
                    && audio_rows == 414
                    && spec.video_row_width() == 96,
                "Runner FAIL production geometry"
            );
            gate.exact(
                &format!("{common}/input_ids"),
                &request
                    .token_ids
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect::<Vec<_>>(),
                &[1, text_rows],
            )?;
            gate.exact(
                &format!("{common}/token_tags"),
                &layout
                    .token_tags
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect::<Vec<_>>(),
                &[layout.rows()],
            )?;
            gate.exact(
                &format!("{common}/position_ids"),
                &layout
                    .position_ids
                    .iter()
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>(),
                &[layout.rows(), 3],
            )?;
            for (role, ids) in [
                ("video_indices", &layout.video_indices),
                ("audio_indices", &layout.audio_indices),
                ("text_indices", &layout.text_indices),
            ] {
                gate.exact(
                    &format!("{common}/{role}"),
                    &ids.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
                    &[ids.len()],
                )?;
            }
            for (i, step) in hyperflow_steps(6)?.iter().enumerate() {
                let row = RowTimesteps::hyperflow(&layout, step);
                gate.exact(
                    &format!("{common}/t-{i}"),
                    &row.timesteps,
                    &[row.timesteps.len()],
                )?;
                gate.exact(
                    &format!("{common}/r-{i}"),
                    &row.endpoints,
                    &[row.endpoints.len()],
                )?;
                gate.exact(
                    &format!("{common}/time-indices-{i}"),
                    &row.indices
                        .iter()
                        .map(|&v| f64::from(v))
                        .collect::<Vec<_>>(),
                    &[layout.rows()],
                )?;
            }
            let input = {
                let load =
                    |role: &str, shape: &[usize]| gate.f32(&format!("{common}/{role}"), shape);
                let posterior = if anchor_count == 0 {
                    Vec::new()
                } else {
                    load("posterior-eps-0", &anchor_shape)?
                };
                if anchor_count == 2 {
                    gate.exact(
                        &format!("{common}/posterior-eps-1"),
                        &posterior,
                        &anchor_shape,
                    )?;
                }
                let mut anchor_draws = Vec::new();
                let mut reference_anchors = Vec::new();
                for i in 0..anchor_count {
                    anchor_draws.extend(load(&format!("noise-{i}"), &anchor_shape)?);
                    reference_anchors.push(load(&format!("anchor-{i}"), &anchor_shape)?);
                }
                let mut teachers = Vec::new();
                for i in 0..6 {
                    teachers.push((
                        load(&format!("enter-video-{i}"), &[video_rows, 96])?,
                        load(&format!("enter-audio-{i}"), &[audio_rows, 32])?,
                    ));
                }
                ReplayInput {
                    case,
                    gate: Rc::clone(&shared_gate),
                    draws: [
                        posterior,
                        anchor_draws,
                        load(&format!("noise-{anchor_count}"), &video_shape)?,
                        load(&format!("noise-{}", anchor_count + 1), &[audio_rows, 32])?,
                    ],
                    conditioner: load("conditioner", &[1, text_rows, 5120])?
                        .into_iter()
                        .map(bf16::from_f32)
                        .collect(),
                    anchors: reference_anchors,
                    teacher_inputs: teachers,
                }
            };
            println!(
                "HYPERFLOW_CASE_START case={case} phase=producer utc={}",
                composition_stamp()?
            );
            {
                let device = Device::new(0)?;
                let ops = Ops::new(&device.ctx)?;
                let mut blas = crate::backend::gpu::models::minimax_h3::open_blas(
                    &device,
                    &ops,
                    &runtime,
                    Rc::new(Closure::new(false, "HyperFlow producers".into())),
                )?;
                let mut budget = H3Budget::sample(&device)?;
                let conditioner = condition(
                    (&device, &mut blas, &mut budget.clone()),
                    &model,
                    &request,
                    &runtime,
                )?;
                gate.conditioner(case, &conditioner)?;
                if case == "both" {
                    gate.conditioner_reading(&conditioner)?;
                }
                let posterior = if anchor_count == 0 {
                    None
                } else {
                    Some(device.stream.clone_htod(&input.draws[0])?)
                };
                let produced = keyframes(
                    (&device, &blas, &mut budget.clone()),
                    &model,
                    &request,
                    posterior.as_ref(),
                )?;
                ensure!(
                    produced.len() == anchor_count,
                    "Runner FAIL producer anchor count"
                );
                for (i, anchor) in produced.iter().enumerate() {
                    gate.score(
                        &format!("producer/{case}/anchor-{i}"),
                        &format!("producer-a/{case}/anchor-{i}"),
                        anchor,
                        &anchor_shape,
                    )?;
                }
                if case == "first" {
                    let mut control = request.clone();
                    control.pixel_values =
                        gate.f32("arm-a/media-control/first/pixel_values", &[4032, 1536])?;
                    ensure!(
                        control.pixel_values != request.pixel_values,
                        "Runner FAIL media-control input identical"
                    );
                    let output = condition(
                        (&device, &mut blas, &mut budget),
                        &model,
                        &control,
                        &runtime,
                    )?;
                    let distance = crate::numerics::verify::metrics(
                        "conditioner-media-control",
                        &output,
                        &conditioner,
                    )?;
                    let reached = !distance.exact;
                    println!(
                        "HYPERFLOW_MEDIA {} ids_grids_equal=true pixels_different=true conditioner_different={reached} max_abs={} rmse={} utc={}",
                        if reached { "PASS" } else { "DEFECT" },
                        distance.max_abs,
                        distance.rmse,
                        composition_stamp()?
                    );
                    gate.gating += 1;
                    if !reached {
                        gate.defects.push("conditioner/media-control".into());
                    }
                }
            }
            drop(gate);
            cases.push((case, request, input));
        }
        for (case, request, input) in &cases {
            let mut gate = shared_gate.borrow_mut();
            let device = Device::new(0)?;
            let ops = Ops::new(&device.ctx)?;
            let mut blas = crate::backend::gpu::models::minimax_h3::open_blas(
                &device,
                &ops,
                &runtime,
                Rc::new(Closure::new(false, "HyperFlow teacher".into())),
            )?;
            let (_, layout) = request.layout(&spec)?;
            let mut budget = H3Budget::sample(&device)?;
            let visits = crate::generate::prefill::placement_visits(request.evaluations, 1)?;
            let VideoTransformer {
                mut dit,
                table,
                adaln: plan,
                scale,
                ..
            } = prepare_transformer(
                (&device, &mut blas, &mut budget),
                (&component, None, None),
                (&spec, &layout),
                (request.evaluations, 1, request.shifts, false),
                &mut |budget, args, bind_ffn| {
                    choose_single_video_dit(
                        budget,
                        args,
                        bind_ffn,
                        (true, Placement::Derived, visits, 0),
                        None,
                    )
                },
            )?;
            ensure!(
                input.teacher_inputs.len() == plan.row_pairs.len(),
                "Runner FAIL teacher step count"
            );
            let kernels = BlockKernels::new(&device)?;
            let context = BlockContext {
                s: &device.stream,
                blas: &blas,
                kernels: &kernels,
                spec: &spec,
                lora_scale: scale,
            };
            let text = crate::backend::gpu::models::minimax_h3::upload_runtime_half(
                &device.stream,
                device.info.arch.fp16_stored_half(),
                "video_text",
                &input.conditioner,
            )?;
            println!(
                "HYPERFLOW_CASE_START case={case} phase=teacher steps=6 utc={}",
                composition_stamp()?
            );
            for (i, (video, audio)) in input.teacher_inputs.iter().enumerate() {
                println!(
                    "HYPERFLOW_FORWARD case={case} phase=teacher step={i} state=START utc={}",
                    composition_stamp()?
                );
                let s = &device.stream;
                let video = s.clone_htod(video)?;
                let audio = s.clone_htod(audio)?;
                let row_pairs = s.clone_htod(&plan.row_pairs[i])?;
                let row_timesteps = s.clone_htod(&plan.row_timesteps[i])?;
                dit.step(
                    &context,
                    &table,
                    (
                        u32::try_from(plan.pairs.len())?,
                        u32::try_from(plan.timesteps.len())?,
                    ),
                    &crate::backend::gpu::models::minimax_h3::StepInputs {
                        video: &video,
                        audio: &audio,
                        text: &text,
                        row_pairs: &row_pairs,
                        row_timesteps: &row_timesteps,
                    },
                )?;
                let video = s.clone_dtoh(&dit.video)?;
                let audio = s.clone_dtoh(&dit.audio)?;
                for (role, values, shape) in
                    [("video", &video, [37296, 96]), ("audio", &audio, [414, 32])]
                {
                    gate.score(
                        &format!("teacher/{case}/teacher-{role}-{i}"),
                        &format!("a/{case}/teacher-{role}-{i}"),
                        values,
                        &shape,
                    )?;
                }
                if *case == "text" && i == 3 {
                    gate.handoff_control("video", &video)?;
                    gate.handoff_control("audio", &audio)?;
                }
                println!(
                    "HYPERFLOW_FORWARD case={case} phase=teacher step={i} state=COMPLETE utc={}",
                    composition_stamp()?
                );
            }
        }
        for (case, request, _) in &cases {
            let mut gate = shared_gate.borrow_mut();
            println!(
                "HYPERFLOW_CASE_START case={case} phase=isolated_decoder video_dtype=BF16 audio_dtype=F32 utc={}",
                composition_stamp()?
            );
            let (geometry, layout) = request.layout(&spec)?;
            let video_shape = [
                1,
                vae.latent_channels,
                geometry.latent_frames,
                geometry.latent_height,
                geometry.latent_width,
            ];
            let video_rows = layout.video_indices.len();
            let common = format!("common/a/{case}");
            let decoded = {
                let device = Device::new(0)?;
                let ops = Ops::new(&device.ctx)?;
                let mut blas = crate::backend::gpu::models::minimax_h3::open_blas(
                    &device,
                    &ops,
                    &runtime,
                    Rc::new(Closure::new(false, "HyperFlow isolated decoders".into())),
                )?;
                let last_video = gate.f32(&format!("{common}/post-video-5"), &[video_rows, 96])?;
                let last_audio = gate.f32(&format!("{common}/post-audio-5"), &[414, 32])?;
                let latents = decoder_latents(
                    (&spec, &vae, &audio_spec),
                    (&geometry, &layout),
                    (&last_video, &last_audio),
                )?;
                gate.exact(
                    &format!("arm-a/replay-a/{case}/decoder-video-input"),
                    &latents.0,
                    &video_shape,
                )?;
                gate.exact(
                    &format!("arm-a/replay-a/{case}/decoder-audio-input"),
                    &latents.1,
                    &[2, 32, 207],
                )?;
                for role in ["video", "audio"] {
                    gate.seen
                        .insert(format!("replay/{case}/decoder-{role}-input"));
                }
                let mut budget = H3Budget::sample(&device)?;
                decode::<false>(
                    (&device, &mut blas, &mut budget),
                    (&model, request, None),
                    (&geometry, &vae, &audio_spec),
                    latents,
                    crate::backend::gpu::models::minimax_h3::Placement::Derived,
                )?
            };
            gate.media(case, "replay", &decoded)?;
        }
        for (case, request, input) in cases {
            println!(
                "HYPERFLOW_CASE_START case={case} phase=free_measurement steps=6 utc={}",
                composition_stamp()?
            );
            let (geometry, layout) = request.layout(&spec)?;
            let (video_rows, audio_rows, text_rows) = (
                layout.video_indices.len(),
                layout.audio_indices.len(),
                request.token_ids.len(),
            );
            let video_shape = [
                1,
                vae.latent_channels,
                geometry.latent_frames,
                geometry.latent_height,
                geometry.latent_width,
            ];
            let common = format!("common/a/{case}");
            let generated = run_mode(
                (&model, &component),
                None,
                &request,
                (0, &runtime),
                None,
                NoiseDraws::Recorded(input),
                false,
            )?;
            let replay = generated
                .replay
                .as_ref()
                .context("Runner FAIL composition replay missing")?;
            ensure!(
                replay.steps.len() == 6,
                "Runner FAIL composition sample count"
            );
            let mut gate = shared_gate.borrow_mut();
            gate.exact(
                &format!("{common}/enter-video-0"),
                &replay.initial.0,
                &[video_rows, 96],
            )?;
            gate.exact(
                &format!("{common}/enter-audio-0"),
                &replay.initial.1,
                &[audio_rows, 32],
            )?;
            gate.score(
                &format!("free/{case}/refiner"),
                &format!("a/{case}/refiner"),
                &replay.refiner,
                &[1, text_rows, spec.hidden],
            )?;
            gate.score(
                &format!("free/{case}/decoder-video-input"),
                &format!("a/{case}/decoder-video-input"),
                &generated.video_latents.1,
                &video_shape,
            )?;
            gate.score(
                &format!("free/{case}/decoder-audio-input"),
                &format!("a/{case}/decoder-audio-input"),
                &generated.audio_latents.1,
                &[2, 32, 207],
            )?;
            gate.media(case, "free", &generated)?;
            println!(
                "HYPERFLOW_CHAIN case={case} rows={} ffn_chunk={} text_chunk={} forwards=6 prefix_bits=0 utc={}",
                layout.rows(),
                replay.chunks.0,
                replay.chunks.1,
                composition_stamp()?
            );
        }
        let gate = shared_gate.borrow();
        gate.complete(&selected, false)?;
        println!(
            "{} HYPERFLOW_COMPOSITION case={selected} cases=1 sampler_steps=6 teacher_steps=6 gating_comparisons={} measurements={} controls={} defects={} utc={}",
            if gate.defects.is_empty() {
                "PASS"
            } else {
                "DEFECT"
            },
            gate.gating,
            gate.measurements,
            gate.controls,
            gate.defects.len(),
            composition_stamp()?
        );
        Ok(gate.defects.is_empty())
    })();
    let cleanup = std::fs::remove_dir_all(&runtime);
    let pass = result?;
    cleanup?;
    println!(
        "HYPERFLOW_CASE_COMPLETE case={selected} result={} utc={}",
        if pass { "PASS" } else { "DEFECT" },
        composition_stamp()?
    );
    ensure!(
        pass,
        "DEFECT composition cells {:?}",
        shared_gate.borrow().defects
    );
    Ok(())
}

#[cfg(test)]
#[test]
fn composition_case_completion_retains_defects_and_rejects_missing_cells() -> Result<()> {
    let keys = [
        "teacher/first/teacher-video-1",
        "replay/first/decoder-video-input",
        "replay/first/decoder-audio-input",
        "producer/first/conditioner/bulk",
    ];
    let floors = CompositionFloors {
        freeze_revision: "r6-conv".into(),
        formula: "max(2 * worst_valid_reference_pair, 1e-6)".into(),
        native_candidate_run: false,
        native_candidate_used_in_floor: false,
        r6_qualified: true,
        r6_control_checks: 41,
        conditioner_partition: serde_json::json!({"outlier_channels":[731],"threshold":422.0}),
        cells: keys
            .iter()
            .map(|key| {
                (
                    (*key).into(),
                    CompositionCell {
                        shape: vec![1],
                        tau_abs: 1e-6,
                        tau_rmse: 1e-6,
                        tau_relative_rmse: 1e-6,
                        gating: !key.starts_with("producer/"),
                        gating_metrics: vec!["max_abs".into(), "rmse".into()],
                        reference_arms: if key.starts_with("producer/") {
                            vec!["arm-a".into(), "arm-b".into(), "arm-e".into()]
                        } else {
                            vec!["arm-a".into(), "arm-b".into()]
                        },
                    },
                )
            })
            .collect(),
        conditioner_reading: ConditionerReading {
            cpu_row: Vec::new(),
            max_abs: 0.0,
            rmse: 0.0,
            coordinate_abs: 0.0,
        },
        conditioner_sink_erratum: ConditionerSinkErratum {
            date: "2026-12-12".into(),
            native_arrays_read: false,
            row: 20,
            sink_factor: 5.0,
            min_row_norm_factor: 0.5,
            sink_channels: vec![731],
            outlier_threshold: 422.0,
        },
        stage_controls: std::collections::BTreeMap::new(),
    };
    let mut gate = CompositionGate {
        root: std::path::PathBuf::new(),
        floors,
        gating: 3,
        measurements: 0,
        controls: 0,
        control_failed: false,
        defects: vec![format!("{}/arm-a", keys[0])],
        seen: keys
            .into_iter()
            .filter(|key| !key.starts_with("producer/"))
            .map(str::to_owned)
            .collect(),
        capture: None,
    };
    gate.complete("first", false)?;
    assert!(!gate.defects.is_empty());
    gate.score_values(keys[3], "arm-e", &[100.0f32], &[0.0])?;
    assert_eq!(gate.measurements, 1);
    assert_eq!(gate.defects.len(), 1);
    gate.complete("first", false)?;
    gate.gating -= 1;
    assert!(gate.complete("first", false).is_err());
    gate.gating += 1;
    gate.seen.remove(keys[0]);
    assert!(gate.complete("first", false).is_err());
    let conv = [
        "producer/first/anchor-0",
        "replay/first/decoded-video-sample",
        "replay/first/decoded-video-stats",
        "replay/first/decoded-video-seams",
        "replay/first/decoded-audio",
    ];
    let cell = gate.floors.cells[keys[0]].clone();
    gate.floors.cells = conv
        .iter()
        .map(|key| {
            let mut cell = cell.clone();
            cell.reference_arms = vec![
                "arm-a".into(),
                "arm-b".into(),
                if key.contains("/decoded-video-") {
                    "arm-c".into()
                } else {
                    "arm-f".into()
                },
            ];
            ((*key).into(), cell)
        })
        .collect();
    gate.seen = conv.iter().map(|key| (*key).to_owned()).collect();
    gate.gating = 15;
    gate.complete("first", true)?;
    assert!(!gate.defects.is_empty());
    gate.seen.remove(conv[0]);
    assert!(gate.complete("first", true).is_err());
    gate.seen.insert(conv[0].into());
    gate.gating -= 1;
    assert!(gate.complete("first", true).is_err());

    let dir = std::env::temp_dir().join(format!("ff-bf16-video-floors-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let check_bf16_modes = (|| -> Result<()> {
        for (mode, filename) in [
            ("replay", "BF16_VIDEO_REPLAY_FLOORS.json"),
            ("free", "BF16_VIDEO_FREE_FLOORS.json"),
        ] {
            let mut cells = serde_json::Map::new();
            for (role, shape) in [
                (
                    "decoded-video-sample",
                    serde_json::json!([1, 3, 5, 768, 1344]),
                ),
                ("decoded-video-stats", serde_json::json!([124, 3, 4])),
                ("decoded-video-seams", serde_json::json!([3, 14, 96, 168])),
            ] {
                cells.insert(
                    format!("{mode}/first/{role}"),
                    serde_json::json!({
                        "shape": shape,
                        "tau_abs": 0.5,
                        "tau_rmse": 0.02,
                        "tau_relative_rmse": 1e-6,
                        "gating": true,
                        "gating_metrics": ["max_abs", "rmse"],
                        "reference_arms": ["arm-a", "arm-b", "arm-c"],
                    }),
                );
            }
            std::fs::write(
                dir.join(filename),
                serde_json::to_vec(&serde_json::json!({
                    "precision": "publisher-bf16",
                    "formula": "max(2 * worst_valid_reference_pair, 1e-6)",
                    "native_arrays_read": false,
                    "controls": {mode: {"first": true}},
                    "cells": cells,
                }))?,
            )?;
        }
        gate.root = dir.clone();
        gate.floors.cells.clear();
        gate.seen.clear();
        gate.gating = 0;
        gate.measurements = 0;
        gate.controls = 0;
        gate.defects.clear();
        for key in [
            "teacher/first/teacher-audio-4",
            "replay/first/decoder-video-input",
            "replay/first/decoder-audio-input",
        ] {
            gate.floors.cells.insert(key.into(), cell.clone());
            gate.seen.insert(key.into());
        }
        gate.bf16_video_floors("first", "replay")?;
        gate.bf16_video_floors("first", "free")?;
        for role in [
            "decoded-video-sample",
            "decoded-video-stats",
            "decoded-video-seams",
        ] {
            assert!(gate.floors.cells[&format!("replay/first/{role}")].gating);
            let free_shape = {
                let free_cell = &gate.floors.cells[&format!("free/first/{role}")];
                assert!(!free_cell.gating);
                assert_eq!(free_cell.tau_abs.to_bits(), 0.5f64.to_bits());
                free_cell.shape.clone()
            };
            gate.begin_cell(&format!("replay/first/{role}"), &free_shape)?;
            gate.begin_cell(&format!("free/first/{role}"), &free_shape)?;
            for arm in ["arm-a", "arm-b", "arm-c"] {
                gate.score_values(&format!("replay/first/{role}"), arm, &[0.0f32], &[0.0])?;
                gate.score_values(&format!("free/first/{role}"), arm, &[100.0f32], &[0.0])?;
            }
        }
        assert_eq!(gate.gating, 9);
        assert_eq!(gate.measurements, 9);
        assert!(gate.defects.is_empty());
        gate.gating += 3;
        gate.complete("first", false)?;
        gate.score_values(
            "replay/first/decoded-video-sample",
            "arm-a",
            &[100.0f32],
            &[0.0],
        )?;
        assert_eq!(
            gate.defects,
            vec!["replay/first/decoded-video-sample/arm-a"]
        );
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&dir);
    check_bf16_modes?;
    Ok(())
}

#[cfg(test)]
struct ConditionerReadingScore {
    branch: &'static str,
    pass: bool,
    median_row_norm: f64,
    row_norm: f64,
    coordinate: f64,
    coordinate_delta: f64,
    all_max_abs: f64,
    all_rmse: f64,
    bulk_max_abs: f64,
    bulk_rmse: f64,
    max_outlier_abs: f64,
}

// 2026-12-12: open correction after a native result was seen; row 20 is bistable across
// pre-existing publisher arms (auto-BF16 non-sink vs MATH-BF16 sink), using the frozen
// 2026-11-16 outlier_channels/threshold, 0.5x collapsed-row guard (0.670x min across arms),
// and unchanged bulk tolerances.
#[cfg(test)]
fn evaluate_conditioner_reading(
    values: &[bf16],
    rule: &ConditionerReading,
    erratum: &ConditionerSinkErratum,
) -> Result<ConditionerReadingScore> {
    ensure!(
        values.len().is_multiple_of(5120) && rule.cpu_row.len() == 5120,
        "Runner FAIL conditioner reading extent"
    );
    let rows = values.len() / 5120;
    ensure!(erratum.row < rows, "Runner FAIL conditioner reading row");
    let mut norms: Vec<f64> = values
        .as_chunks::<5120>()
        .0
        .iter()
        .map(|row| {
            let sq: f64 = row
                .iter()
                .map(|v| {
                    let x = f64::from(v.to_f32());
                    x * x
                })
                .sum();
            sq.sqrt()
        })
        .collect();
    ensure!(
        norms.iter().all(|v| v.is_finite()),
        "Runner FAIL conditioner nonfinite row norm"
    );
    let row_norm = norms[erratum.row];
    norms.sort_by(f64::total_cmp);
    let mid = norms.len() / 2;
    let median_row_norm = if norms.len().is_multiple_of(2) {
        0.5 * (norms[mid - 1] + norms[mid])
    } else {
        norms[mid]
    };
    ensure!(
        median_row_norm > 0.0,
        "Runner FAIL conditioner zero median row norm"
    );
    let row = &values[erratum.row * 5120..(erratum.row + 1) * 5120];
    let all = crate::numerics::verify::metrics("conditioner-F32-row", row, &rule.cpu_row)?;
    let coordinate = f64::from(row[731].to_f32());
    let coordinate_delta = (coordinate - f64::from(rule.cpu_row[731])).abs();
    let mut bulk_actual = Vec::with_capacity(5120 - erratum.sink_channels.len());
    let mut bulk_ref = Vec::with_capacity(5120 - erratum.sink_channels.len());
    for (c, (&got, &want)) in row.iter().zip(&rule.cpu_row).enumerate() {
        if erratum.sink_channels.binary_search(&c).is_err() {
            bulk_actual.push(got);
            bulk_ref.push(want);
        }
    }
    let bulk =
        crate::numerics::verify::metrics("conditioner-F32-row-bulk", &bulk_actual, &bulk_ref)?;
    let max_outlier_abs = erratum
        .sink_channels
        .iter()
        .map(|&c| f64::from(row[c].to_f32()).abs())
        .fold(0.0_f64, f64::max);
    let (branch, pass) = if row_norm > erratum.sink_factor * median_row_norm {
        (
            "high_sink",
            all.max_abs <= rule.max_abs
                && all.rmse <= rule.rmse
                && coordinate_delta <= rule.coordinate_abs,
        )
    } else {
        (
            "low_sink",
            row_norm >= erratum.min_row_norm_factor * median_row_norm
                && max_outlier_abs <= erratum.outlier_threshold
                && bulk.max_abs <= rule.max_abs
                && bulk.rmse <= rule.rmse,
        )
    };
    Ok(ConditionerReadingScore {
        branch,
        pass,
        median_row_norm,
        row_norm,
        coordinate,
        coordinate_delta,
        all_max_abs: all.max_abs,
        all_rmse: all.rmse,
        bulk_max_abs: bulk.max_abs,
        bulk_rmse: bulk.rmse,
        max_outlier_abs,
    })
}

#[cfg(test)]
#[test]
fn conditioner_reading_sink_rule_and_controls() -> Result<()> {
    let mut cpu_row = vec![0.0_f32; 5120];
    for (c, slot) in cpu_row.iter_mut().enumerate() {
        *slot = if c % 2 == 0 { 16.0 } else { -16.0 };
    }
    cpu_row[731] = 14_998.229;
    cpu_row[1016] = 3.527_154_4;
    cpu_row[2994] = 2_096.201_4;
    cpu_row[811] = -186.408_5;

    let rule = ConditionerReading {
        cpu_row: cpu_row.clone(),
        max_abs: 2_153.771_484_375,
        rmse: 30.652_619_117_356_57,
        coordinate_abs: 2_153.771_484_375,
    };
    let erratum = ConditionerSinkErratum {
        date: "2026-12-12".into(),
        native_arrays_read: false,
        row: 20,
        sink_factor: 5.0,
        min_row_norm_factor: 0.5,
        sink_channels: vec![731, 1016, 2994],
        outlier_threshold: 422.0,
    };

    // 41 rows with background row norm ~244 (matching published median_row_norm ~244).
    let mut base = vec![bf16::from_f32(3.41); 41 * 5120];
    let row20 = 20 * 5120..21 * 5120;

    // 1. High-sink row (arm-a scale) passes unchanged high_sink branch.
    let mut high = base.clone();
    for (dst, &v) in high[row20.clone()].iter_mut().zip(&cpu_row) {
        *dst = bf16::from_f32(v);
    }
    high[20 * 5120 + 731] = bf16::from_f32(17_152.0);
    let high_score = evaluate_conditioner_reading(&high, &rule, &erratum)?;
    assert_eq!(high_score.branch, "high_sink");
    assert!(high_score.pass);

    // 2. Low-sink row (auto-BF16 scale) fails old full-row rule and passes low_sink branch.
    let mut low = base.clone();
    for (c, dst) in low[row20.clone()].iter_mut().enumerate() {
        *dst = bf16::from_f32(if c % 2 == 0 { 2.5 } else { -2.5 });
    }
    low[20 * 5120 + 731] = bf16::from_f32(162.0);
    low[20 * 5120 + 1016] = bf16::from_f32(5.65625);
    low[20 * 5120 + 2994] = bf16::from_f32(4.15625);
    low[20 * 5120 + 811] = bf16::from_f32(-7.6875);
    let low_score = evaluate_conditioner_reading(&low, &rule, &erratum)?;
    assert_eq!(low_score.branch, "low_sink");
    assert!(low_score.pass);
    assert!(
        !(low_score.all_max_abs <= rule.max_abs
            && low_score.all_rmse <= rule.rmse
            && low_score.coordinate_delta <= rule.coordinate_abs),
        "old rule must reject auto-BF16 low-sink row"
    );

    // 3. Discriminating control: non-sink col 0 += 2500 fails on both high_sink and low_sink.
    let mut high_bad_col = high;
    high_bad_col[20 * 5120] = bf16::from_f32(high_bad_col[20 * 5120].to_f32() + 2500.0);
    assert!(!evaluate_conditioner_reading(&high_bad_col, &rule, &erratum)?.pass);

    let mut low_bad_col = low.clone();
    low_bad_col[20 * 5120] = bf16::from_f32(low_bad_col[20 * 5120].to_f32() + 2500.0);
    assert!(!evaluate_conditioner_reading(&low_bad_col, &rule, &erratum)?.pass);

    // 4. In-branch low_sink bulk-RMSE failure (row_norm <= 5x median, outliers <= 422, bulk_rmse > rule.rmse).
    let mut low_bad_bulk = low.clone();
    for (c, dst) in low_bad_bulk[row20.clone()].iter_mut().enumerate() {
        if erratum.sink_channels.binary_search(&c).is_err() {
            *dst = bf16::from_f32(-cpu_row[c]);
        }
    }
    low_bad_bulk[20 * 5120 + 811] = bf16::from_f32(0.0);
    let bad_bulk_score = evaluate_conditioner_reading(&low_bad_bulk, &rule, &erratum)?;
    assert_eq!(bad_bulk_score.branch, "low_sink");
    assert!(!bad_bulk_score.pass);

    // 5. Invalid outlier values fail (mid-range col 731 = 5000, and in-branch col 2994 = 1000 > 422).
    let mut mid_731 = low.clone();
    mid_731[20 * 5120 + 731] = bf16::from_f32(5000.0);
    assert!(!evaluate_conditioner_reading(&mid_731, &rule, &erratum)?.pass);

    let mut bad_2994 = low;
    bad_2994[20 * 5120 + 2994] = bf16::from_f32(1000.0);
    let bad_2994_score = evaluate_conditioner_reading(&bad_2994, &rule, &erratum)?;
    assert_eq!(bad_2994_score.branch, "low_sink");
    assert!(!bad_2994_score.pass);

    // 6. Collapsed zero row fails inside low_sink via min_row_norm_factor.
    for dst in &mut base[row20] {
        *dst = bf16::from_f32(0.0);
    }
    let zero_score = evaluate_conditioner_reading(&base, &rule, &erratum)?;
    assert_eq!(zero_score.branch, "low_sink");
    assert!(!zero_score.pass);

    // 7. Missing conditioner_sink_erratum in FROZEN_FLOORS.json is a hard deserialize error (no fallback).
    let missing_erratum = serde_json::json!({
        "freeze_revision": "r6-conv",
        "formula": "max(2 * worst_valid_reference_pair, 1e-6)",
        "native_candidate_run": false,
        "native_candidate_used_in_floor": false,
        "r6_qualified": true,
        "r6_control_checks": 41,
        "conditioner_partition": {"outlier_channels": [731, 1016, 2994], "threshold": 422.0},
        "cells": {},
        "conditioner_reading": {"cpu_row": [], "max_abs": 1.0, "rmse": 1.0, "coordinate_abs": 1.0},
        "stage_controls": {}
    });
    assert!(serde_json::from_value::<CompositionFloors>(missing_erratum).is_err());
    Ok(())
}

#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
#[test]
fn video_placement_sizes_decoder_groups_from_remaining_memory() -> Result<()> {
    let spec = H3Spec::parse(&serde_json::from_str(include_str!(
        "../../../../../../tests/data/minimax-h3-transformer-config.json"
    ))?)?;
    let vae = VaeSpec::parse(&serde_json::from_str(include_str!(
        "../../../../../../tests/data/minimax-h3-vae-config.json"
    ))?)?;
    let geometry = Geometry::resolve(&spec, 768, 1344, 124)?;
    let decoder = VideoDecodeGeometry::new(&vae, &geometry)?;
    let slots = decoder.tiles.count();
    assert_eq!(slots, 28);
    assert_eq!(decoder.chunks, 7);
    assert_eq!(decoder.rgb_bytes, 383_975_424);
    let bytes = TileWork::batch_bytes(&vae, decoder.tile, slots, slots)?;
    assert_eq!(bytes, 4_442_630_708);
    let work = stored_allocation_bytes(bytes, 2 << 20)?;
    let select = |budget| VideoDecoder::work_batch(&vae, decoder.tile, slots, slots, budget);
    assert_eq!(select(work)?, (slots, bytes));
    let remaining = work - (11_013_382_144 - 10_806_362_112);
    let (batch, chosen) = select(remaining - remaining % (2 << 20))?;
    assert_eq!(batch, 26);
    assert!(stored_allocation_bytes(chosen, 2 << 20)? <= remaining);
    assert!(TileWork::batch_bytes(&vae, decoder.tile, batch + 1, slots)? > remaining);
    let one = TileWork::batch_bytes(&vae, decoder.tile, 1, slots)?;
    assert_eq!(select(one)?, (1, one));
    assert!(select(one - 1).is_err());
    let page = 2 << 20;
    let none = super::super::vae::TilePad::NONE;
    let full = TileWork::charged_bytes(
        &vae,
        decoder.tile,
        slots,
        slots,
        page,
        decoder.rgb_bytes,
        none,
    )?;
    assert_eq!(
        full,
        TileWork::charged_bytes(&vae, decoder.tile, slots, slots, page, 0, none)?
    );
    let ffn_bytes =
        4 * (decoder.tile.0 * decoder.tile.1 * decoder.tile.2 + vae.registers + 1) * vae.ffn;
    let odd_rgb = decoder.rgb_bytes + 1;
    assert_eq!(
        TileWork::charged_bytes(&vae, decoder.tile, 1, slots, 1, odd_rgb, none)? - one,
        2 * odd_rgb.div_ceil(2) - ffn_bytes
    );
    let tokens = decoder.tile.0 * decoder.tile.1 * decoder.tile.2 + vae.registers + 1;
    let pad_both = super::super::vae::TilePad {
        ffn_down: true,
        norm_2d: true,
    };
    let pad_norm = super::super::vae::TilePad {
        ffn_down: false,
        norm_2d: true,
    };
    let base_exact =
        TileWork::charged_bytes(&vae, decoder.tile, slots, slots, 1, decoder.rgb_bytes, none)?;
    let norm_exact = TileWork::charged_bytes(
        &vae,
        decoder.tile,
        slots,
        slots,
        1,
        decoder.rgb_bytes,
        pad_norm,
    )?;
    let both_exact = TileWork::charged_bytes(
        &vae,
        decoder.tile,
        slots,
        slots,
        1,
        decoder.rgb_bytes,
        pad_both,
    )?;
    assert_eq!(norm_exact, base_exact);
    assert_eq!(both_exact - base_exact, slots * tokens * 256);
    let both_paged = TileWork::charged_bytes(
        &vae,
        decoder.tile,
        slots,
        slots,
        page,
        decoder.rgb_bytes,
        pad_both,
    )?;
    assert_eq!(
        super::super::vae::TilePad::derive(
            &vae,
            decoder.tile,
            (slots, slots, page, decoder.rgb_bytes),
            both_paged,
            (true, true),
        )?,
        (pad_both, "padded")
    );
    assert_eq!(
        super::super::vae::TilePad::derive(
            &vae,
            decoder.tile,
            (slots, slots, page, decoder.rgb_bytes),
            both_paged - 1,
            (true, true),
        )?,
        (pad_norm, "budget_insufficient")
    );
    assert_eq!(
        super::super::vae::TilePad::derive(
            &vae,
            decoder.tile,
            (slots, slots, page, decoder.rgb_bytes),
            both_paged,
            (true, false),
        )?,
        (pad_norm, "padded")
    );
    assert_eq!(
        super::super::vae::TilePad::derive(
            &vae,
            decoder.tile,
            (slots, slots, page, decoder.rgb_bytes),
            both_paged,
            (false, false),
        )?,
        (super::super::vae::TilePad::NONE, "ineligible")
    );
    let visit = DecoderVisitCost {
        weight_bytes: 1 << 30,
        weight_seconds: 0.001,
        launches: 6 + 11 * vae.layers,
        launch_seconds: 0.000002,
        handoff_seconds: 0.000001,
    };
    let small = crate::generate::prefill::DenseStage {
        device: &[16 << 20],
        source: &[16 << 20],
        visits: 1,
        load_scratch: 0,
        device_staging: 0,
        fill_largest: &[],
        fill_workers: 0,
        resident_preload_bytes: 0,
        compute_floor: 0.0,
        read_cost: &[],
        in_place: false,
    };
    let stages = [
        small,
        crate::generate::prefill::DenseStage {
            device: &[64 << 20; 6],
            source: &[64 << 20; 6],
            visits: 6,
            ..small
        },
        small,
    ];
    let select_priced = |available| {
        visit.price_groups(
            (&vae, &decoder, slots),
            stages,
            (available, full, 1 << 30, page),
            (10e9, 1e9),
            [2, 2],
            (0, false),
        )
    };
    let (batch, _, _, _, _, alternatives) = select_priced(full + (180 << 20))?;
    let price = |tiles| {
        alternatives
            .iter()
            .find(|p| p["batch"].as_u64() == Some(tiles))
            .and_then(|p| p["seconds"].as_f64())
            .context("missing decoder comparison")
    };
    assert!(price(27)? < price(28)?);
    assert!(price(batch as u64)? <= price(27)?);
    assert_eq!(select_priced(full + (1 << 30))?.0, 28);
    // Unified-pool work_room must deduct supply staging, pinned overhead, and decoder preload ring.
    let preload_ring = 32 << 20;
    let pooled_stages = [
        crate::generate::prefill::DenseStage {
            device: &[64 << 20; 8],
            source: &[64 << 20; 8],
            visits: 1,
            load_scratch: 16 << 20,
            ..small
        },
        crate::generate::prefill::DenseStage {
            device: &[64 << 20; 4],
            source: &[64 << 20; 4],
            visits: 4,
            load_scratch: 16 << 20,
            ..small
        },
        crate::generate::prefill::DenseStage {
            device: &[64 << 20; 2],
            source: &[64 << 20; 2],
            visits: 2,
            load_scratch: 16 << 20,
            resident_preload_bytes: preload_ring,
            ..small
        },
    ];
    let pooled_limit = 768 << 20;
    let mut pooled_priced = crate::generate::prefill::try_price_dense_stages(
        false,
        pooled_stages,
        (pooled_limit, pooled_limit, page),
        (10e9, 1e9),
        0.0001,
        [2, 2, 2],
        true,
    )?
    .context("unified-pool resident placement")?;
    let pooled_dev: usize = pooled_priced.device_bytes.iter().sum();
    let (pooled_host, pooled_pinned, _) = super::priced_host_bytes(&pooled_stages, &pooled_priced)?;
    let pooled_meta = crate::generate::prefill::pinned_host_overhead(pooled_pinned);
    assert!(
        pooled_host > 0
            && pooled_priced.keeps_preload_ring
            && pooled_priced.plans[2].resident_bytes > 0,
        "pooled_host={pooled_host} ring={} dec_res={}",
        pooled_priced.keeps_preload_ring,
        pooled_priced.plans[2].resident_bytes
    );
    let supply_map = 8 << 20;
    let stage_and_work = supply_map + pooled_dev + pooled_host + pooled_meta + preload_ring + full;
    let (unified_room, _, _, _) = resident_work_room(
        (both_paged, stage_and_work, supply_map),
        &pooled_stages,
        &pooled_priced,
        true,
    )?;
    assert_eq!(unified_room, full);
    assert_eq!(
        super::super::vae::TilePad::derive(
            &vae,
            decoder.tile,
            (slots, slots, page, decoder.rgb_bytes),
            unified_room,
            (true, true),
        )?,
        (pad_norm, "budget_insufficient")
    );
    let (discrete_room, _, _, _) = resident_work_room(
        (both_paged, stage_and_work, supply_map),
        &pooled_stages,
        &pooled_priced,
        false,
    )?;
    assert_eq!(discrete_room, both_paged);
    assert_eq!(
        super::super::vae::TilePad::derive(
            &vae,
            decoder.tile,
            (slots, slots, page, decoder.rgb_bytes),
            discrete_room,
            (true, true),
        )?,
        (pad_both, "padded")
    );
    // Supply alone (keeps_preload_ring=false) and preload alone (no disk supply) each bound work_room.
    pooled_priced.keeps_preload_ring = false;
    let (supply_only_room, _, _, _) = resident_work_room(
        (
            both_paged,
            supply_map + pooled_dev + pooled_host + pooled_meta + full,
            supply_map,
        ),
        &pooled_stages,
        &pooled_priced,
        true,
    )?;
    assert_eq!(supply_only_room, full);
    let all_resident_stages = [
        small,
        small,
        crate::generate::prefill::DenseStage {
            resident_preload_bytes: preload_ring,
            ..small
        },
    ];
    let all_res_priced = crate::generate::prefill::try_price_dense_stages(
        false,
        all_resident_stages,
        (256 << 20, 256 << 20, page),
        (10e9, 1e9),
        0.0001,
        [2, 2, 2],
        true,
    )?
    .context("all-resident unified placement")?;
    let all_res_dev: usize = all_res_priced.device_bytes.iter().sum();
    let (all_res_host, _, _) = super::priced_host_bytes(&all_resident_stages, &all_res_priced)?;
    assert_eq!(all_res_host, 0);
    assert!(all_res_priced.keeps_preload_ring && all_res_priced.plans[2].resident_bytes > 0);
    let (preload_only_room, _, _, _) = resident_work_room(
        (
            both_paged,
            supply_map + all_res_dev + preload_ring + full,
            supply_map,
        ),
        &all_resident_stages,
        &all_res_priced,
        true,
    )?;
    assert_eq!(preload_only_room, full);
    let total = 25_252_724_736;
    let budget = crate::generate::prefill::DensePlacement::device_budget;
    let minimum = total / 16 + work + decoder.transient;
    assert_eq!(budget(minimum, total, 0, work, decoder.transient)?, 0);
    assert!(budget(minimum - 1, total, 0, work, decoder.transient).is_err());
    Ok(())
}

#[cfg(test)]
#[test]
fn packed_decoder_handoffs_preserve_video_patches_and_stereo_channels() -> Result<()> {
    use crate::models::minimax_h3::KeyframeAnchor;
    use crate::models::minimax_h3::TEXT_TAG;
    let spec = H3Spec::parse(&serde_json::from_str(include_str!(
        "../../../../../../tests/data/minimax-h3-transformer-config.json"
    ))?)?;
    let mut vae = VaeSpec::parse(&serde_json::from_str(include_str!(
        "../../../../../../tests/data/minimax-h3-vae-config.json"
    ))?)?;
    vae.latents_mean = (0..24).map(|c| c as f32 / 16.0).collect();
    vae.latents_std = (0..24).map(|c| 1.0 + c as f32 / 32.0).collect();
    let audio_spec = AudioVaeSpec {
        encoder_dim: 64,
        encoder_rates: vec![2, 4, 5, 5, 4],
        latent_dim: 64,
        latent_channels: 32,
        heads: 1,
        decoder_dim: 64,
        decoder_rates: vec![2, 4, 5, 5, 4],
        decoder_kernels: vec![4, 8, 10, 10, 8],
        resblock_kernels: vec![3],
        resblock_dilations: vec![vec![1]],
        sampling_rate: 32000,
        latents_mean: (0..32).map(|c| c as f32 / 8.0).collect(),
        latents_std: (0..32).map(|c| 1.0 + c as f32 / 16.0).collect(),
    };
    for (height, width, anchors) in [
        (32, 64, vec![]),
        (32, 64, vec![KeyframeAnchor::First]),
        (32, 64, vec![KeyframeAnchor::Last]),
        (768, 1344, vec![KeyframeAnchor::First, KeyframeAnchor::Last]),
    ] {
        let geometry = Geometry::resolve(&spec, height, width, 124)?;
        let layout = PackedLayout::build(&spec, &geometry, &[TEXT_TAG; 7], &anchors)?;
        let (h, w, frames) = (
            geometry.latent_height,
            geometry.latent_width,
            geometry.latent_frames,
        );
        let signal = |i: usize| ((i * 73 + 17) % 251) as f32 / 32.0 - 4.0;
        let count = spec.in_channels * frames * h * w;
        let input: Vec<f32> = (0..count).map(signal).collect();
        let prefix = layout.condition_video_rows * spec.video_row_width();
        let mut packed = vec![12345.0; prefix];
        patchify_latents_into(
            &input,
            (spec.in_channels, frames, h, w),
            spec.patch,
            &mut packed,
        );
        for (row, patch) in packed[prefix..].as_chunks::<96>().0.iter().enumerate() {
            let (f, spatial) = (row / (h / 2 * (w / 2)), row % (h / 2 * (w / 2)));
            let (y, x) = (spatial / (w / 2) * 2, spatial % (w / 2) * 2);
            for (column, &value) in patch.iter().enumerate() {
                let (c, p) = (column / 4, column % 4);
                assert_eq!(
                    value,
                    signal(((c * frames + f) * h + y + p / 2) * w + x + p % 2)
                );
            }
        }
        let audio: Vec<f32> = (0..2 * geometry.audio_latents * 32).map(signal).collect();
        let (video, pcm) = decoder_latents(
            (&spec, &vae, &audio_spec),
            (&geometry, &layout),
            (&packed, &audio),
        )?;
        assert_eq!(video.len(), input.len());
        let plane = frames * h * w;
        let mut channel_control = 0;
        for (i, &value) in video.iter().enumerate() {
            let c = i / plane;
            assert_eq!(value, signal(i) * vae.latents_std[c] + vae.latents_mean[c]);
            let wrong = (c + 1) % 24;
            channel_control +=
                usize::from(value != signal(i) * vae.latents_std[wrong] + vae.latents_mean[wrong]);
        }
        let mut stereo_control = 0;
        for (i, &value) in pcm.iter().enumerate() {
            let (channel, t) = (i / geometry.audio_latents, i % geometry.audio_latents);
            let (stereo, c) = (channel / 32, channel % 32);
            let index = (stereo * geometry.audio_latents + t) * 32 + c;
            assert_eq!(
                value,
                signal(index) * audio_spec.latents_std[c] + audio_spec.latents_mean[c]
            );
            let wrong = (t * 2 + stereo) * 32 + c;
            stereo_control += usize::from(
                value != signal(wrong) * audio_spec.latents_std[c] + audio_spec.latents_mean[c],
            );
        }
        assert!(channel_control > 0 && stereo_control > 0);
        assert!(
            decoder_latents(
                (&spec, &vae, &audio_spec),
                (&geometry, &layout),
                (&packed[..packed.len() - 1], &audio),
            )
            .is_err()
        );
    }
    Ok(())
}

#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
#[test]
#[ignore = "requires a GPU"]
fn rgb_pinned_chunked_readback_matches_clone_dtoh() -> Result<()> {
    for len in [0usize, 1, 4095, 4096, 4097, 200_003] {
        let zeros = pre_fault_bytes(len)?;
        assert_eq!(zeros.len(), len);
        assert!(zeros.iter().all(|&b| b == 0));
    }
    let device = Device::new(0)?;
    let untimed = Some(crate::backend::gpu::EVENT_DISABLE_TIMING);
    let ready = device.ctx.new_event(untimed)?;
    let done = [
        device.ctx.new_event(untimed)?,
        device.ctx.new_event(untimed)?,
    ];
    let mut staging = crate::backend::gpu::copy::pinned_zeros::<u8>(&device.ctx, 65_536)?;
    for &len in &[0usize, 17_389, 131_072, 200_003] {
        let host: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) % 251) as u8).collect();
        let gpu = if len == 0 {
            device.stream.alloc_zeros::<u8>(1)?
        } else {
            device.stream.clone_htod(&host)?
        };
        ready.record(&device.stream)?;
        let mut out = pre_fault_bytes(len)?;
        with_readback_pointer((&device, &gpu), |ptr| -> Result<()> {
            device.upload.wait(&ready)?;
            readback_pinned_chunks(
                &device.upload,
                ptr,
                &mut out,
                staging.as_mut_slice()?,
                &done,
            )
        })?;
        let reference = if len == 0 {
            Vec::new()
        } else {
            device.stream.clone_dtoh(&gpu)?
        };
        assert_eq!(out, reference, "pinned readback mismatch for len={len}");
        if len == 200_003 {
            let mut shifted = pre_fault_bytes(len - 1)?;
            with_readback_pointer((&device, &gpu), |ptr_shift| -> Result<()> {
                readback_pinned_chunks(
                    &device.upload,
                    ptr_shift + 1,
                    &mut shifted,
                    staging.as_mut_slice()?,
                    &done,
                )
            })?;
            assert_ne!(shifted, reference[..len - 1], "offset mutant must fail");
        }
    }
    let mut tiny_staging = crate::backend::gpu::copy::pinned_zeros::<u8>(&device.ctx, 1)?;
    let pair = device.stream.clone_htod(&[1u8, 2u8])?;
    let mut two = [0u8; 2];
    let refused = with_readback_pointer((&device, &pair), |ptr| -> Result<bool> {
        Ok(readback_pinned_chunks(
            &device.upload,
            ptr,
            &mut two,
            tiny_staging.as_mut_slice()?,
            &done,
        )
        .is_err())
    })?;
    assert!(refused);
    Ok(())
}

/// Every stage is priced at the rate measured at its own directory's reader count: with the three
/// directories calibrated at eight, four and two readers, the three probes run at those counts.
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
#[test]
fn every_stage_is_probed_at_its_own_directorys_reader_count() -> Result<()> {
    use crate::backend::gpu::weights::disk_read::forget_reader_calibration;
    use crate::backend::gpu::weights::disk_read::plant_reader_calibration;
    use crate::backend::gpu::weights::disk_read::probed_counts;
    use anyhow::ensure;
    let root = std::env::temp_dir().join(format!("ff-stage-rates-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let result = (|| -> Result<()> {
        let runtime = root.join("runtime");
        std::fs::create_dir_all(&runtime)?;
        let kib = 1usize << 10;
        let directories = ["text", "transformer", "decoder"].map(|name| root.join(name));
        for (i, dir) in directories.iter().enumerate() {
            std::fs::create_dir_all(dir)?;
            // A direct read of a range held dirty waits for its write.
            let shard = dir.join("shard.bin");
            std::fs::write(&shard, vec![0u8; (128 + i) * kib])?;
            forget_reader_calibration(dir)?;
            std::fs::OpenOptions::new()
                .write(true)
                .open(&shard)?
                .sync_all()?;
        }
        let entry = |offset: u64| crate::format::checkpoint::TensorEntry {
            dtype: safetensors::Dtype::BF16,
            shape: vec![32 * kib],
            shard: "shard.bin".to_owned(),
            bytes: 64 * kib,
            load: true,
            data_start: 0,
            data_offsets: [offset, offset + (64 * kib) as u64],
            scope: crate::format::checkpoint::TensorScope::Text,
            layer: None,
            role: String::new(),
            scale_name: None,
            quant: None,
            swap_halves: false,
        };
        let manifest = TensorManifest {
            entries: [
                ("t0".to_owned(), entry(0)),
                ("t1".to_owned(), entry((64 * kib) as u64)),
            ]
            .into_iter()
            .collect(),
            resident_bytes: 0,
        };
        // The rule's pick over each directory's planted record: eight, four and two readers.
        let eight = plant_reader_calibration(&runtime, &directories[0], [1.0, 1.0, 1.0, 100.0])?;
        let four = plant_reader_calibration(&runtime, &directories[1], [1.0, 1.0, 100.0, 100.0])?;
        let two = plant_reader_calibration(&runtime, &directories[2], [1.0, 100.0, 100.0, 100.0])?;
        ensure!(
            [eight, four, two] == [8, 4, 2],
            "the planted records pick {eight}, {four} and {two} readers"
        );
        let stages = [
            (directories[0].as_path(), &manifest),
            (directories[1].as_path(), &manifest),
            (directories[2].as_path(), &manifest),
        ];
        let stage_rates = stage_read_rates((&runtime, eight), stages)?;
        let (disk, readers, calibrations) = (
            stage_rates.disk,
            stage_rates.readers,
            stage_rates.calibrations,
        );
        ensure!(
            calibrations.map(|calibration| calibration.workers) == [8, 4, 2],
            "the three directories are calibrated at {:?} readers",
            calibrations.map(|calibration| calibration.workers)
        );
        for (dir, (stage, count)) in directories.iter().zip(
            ["conditioner", "transformer", "decoder"]
                .into_iter()
                .zip([8usize, 4, 2]),
        ) {
            let probed = probed_counts(dir)?;
            ensure!(
                probed == [count],
                "the {stage}'s probe ran at {probed:?} readers, not {count}"
            );
        }
        ensure!(
            readers
                .iter()
                .chain(&disk)
                .all(|rate| rate.is_finite() && *rate > 0.0),
            "the probes price the stages at {disk:?} and the first at {readers:?}"
        );
        Ok(())
    })();
    std::fs::remove_dir_all(&root).ok();
    result
}

#[test]
fn edit_admission_prices_unified_supplies_before_binding() -> Result<()> {
    use crate::generate::prefill::DenseStage;
    let page = 2 << 20;
    let stage = DenseStage {
        device: &[975_175_680; 50],
        source: &[975_175_680; 50],
        visits: 1,
        load_scratch: 262_144_000,
        device_staging: 0,
        fill_largest: &[],
        fill_workers: 0,
        resident_preload_bytes: 0,
        compute_floor: 0.0,
        read_cost: &[],
        in_place: false,
    };
    let stages = [
        stage,
        DenseStage {
            device: &[770_703_360; 50],
            source: &[770_703_360; 50],
            visits: 6,
            load_scratch: 308_281_344,
            ..stage
        },
        DenseStage {
            device: &[33_593_344; 24],
            source: &[67_174_400; 24],
            device_staging: 67_174_400,
            load_scratch: 33_554_432,
            resident_preload_bytes: 25_182_208,
            ..stage
        },
    ];
    let mut budget = H3Budget::from_pool(19_287_261_184, 129_452_814_336, page)?;
    assert_eq!(budget.device_reserve, 8_090_800_896);
    budget.charge_device("vision_tower", 1_191_182_336)?;
    budget.charge_host("image_request_host", 94_193_664)?;
    budget.charge_device("vae_encoder_weights", 243_269_632)?;
    budget.charge_device("adaln_dit_initial_ffn", 2_743_074_816)?;
    assert_eq!(budget.device_remaining, 6_924_739_840);
    let work = 136_314_880 + 169_869_312;
    let floor = |unified| {
        crate::backend::gpu::models::minimax_h3::pipeline::image::image_stage_floor(
            stages,
            [2, 2],
            page,
            341_835_776 + 314_572_800,
            unified,
        )
    };
    let (mapping, pending) = floor(true)?;
    assert_eq!(mapping, 25_165_824);
    assert_eq!(pending + work, 8_252_163_072);
    let deficit = pending + work - budget.device_remaining;
    assert_eq!(deficit, 1_327_423_232);
    assert_eq!(budget.device_initial_free + deficit, 20_614_684_416);
    let rejected = budget
        .device_available_after("image_ffn", pending + work)
        .unwrap_err();
    assert!(rejected.to_string().contains("deficit=1327423232"));
    let (_, omitted) = floor(false)?;
    let separate = crate::generate::prefill::stage_floors(
        false,
        stages,
        (341_835_776 + 314_572_800, mapping, page),
    )?;
    assert_eq!(pending - separate, 3_617_457_152);
    assert_eq!(separate - omitted, 1_543_503_872);
    let room = omitted - mapping - 341_835_776 - 314_572_800;
    let price = |room| {
        crate::generate::prefill::try_price_dense_stages(
            true,
            stages,
            (room, 64 << 30, page),
            (1.0, 1.0),
            0.0,
            [1, 2, 2],
            false,
        )
    };
    let exact = price(room)?.context("shared tier floor rejected")?;
    assert_eq!(exact.device_bytes.iter().sum::<usize>(), room);
    assert_eq!(exact.device_bytes[1], 2 * page);
    assert!(price(room - page)?.is_none());
    let resident = DenseStage {
        device: &[32],
        source: &[32],
        ..stage
    };
    let mixed = [resident, stages[1], stages[2]];
    use crate::generate::prefill::stage_floors;
    assert_eq!(
        stage_floors(true, mixed, (0, 0, page))?,
        stage_floors(false, mixed, (0, 0, page))?
    );
    assert!(
        budget
            .device_available_after("image_ffn", omitted + work)
            .is_ok()
    );
    Ok(())
}

#[test]
fn edit_admission_requires_a_complete_tier_at_the_last_byte() -> Result<()> {
    use crate::generate::prefill::DenseStage;
    let first = DenseStage {
        device: &[8; 50],
        source: &[8; 50],
        visits: 1,
        load_scratch: 6,
        device_staging: 0,
        fill_largest: &[],
        fill_workers: 0,
        resident_preload_bytes: 0,
        compute_floor: 0.0,
        read_cost: &[],
        in_place: false,
    };
    let stages = [
        first,
        DenseStage {
            load_scratch: 0,
            device_staging: 12,
            ..first
        },
        DenseStage {
            load_scratch: 4,
            ..first
        },
    ];
    // Tiers take 84 bytes. Rings and scratch take 62 host bytes and pinned-page metadata takes 32.
    let price = |device, host| {
        crate::backend::gpu::models::minimax_h3::pipeline::image::price_image_stages(
            stages,
            (device, host, 4),
            (100.0, 1.0).into(),
            [3, 1],
            (true, false),
        )
    };
    use crate::backend::gpu::models::minimax_h3::FfnPlan;
    use crate::backend::gpu::models::minimax_h3::FfnStorage;
    let admit_ffn = |available| -> Result<_> {
        let total = 4096;
        let mut budget = H3Budget::from_pool(
            crate::generate::prefill::device_reserve(total) + available,
            total,
            4,
        )?;
        let initial = budget.charge_device("image_dit_initial_ffn", 12)?;
        let alias = FfnPlan {
            chunk: 1,
            storage: FfnStorage::FullAlias,
            allocation: 0,
            workspace: 16,
            tensor_cost: 1.0,
            launches: 2,
        };
        FfnPlan::price_image(vec![alias], &mut budget, 178, (2, initial, 4))?;
        Ok(budget.device_remaining)
    };
    // The full 16-byte replacement coexists with the original 12-byte FFN and the 178-byte stage reserve.
    let available = 12 + 16 + 178;
    let room = admit_ffn(available)?;
    assert_eq!(room, available - 12);
    price(room, 94)?;
    let rejected = admit_ffn(available - 1).unwrap_err();
    assert!(
        rejected.to_string().contains(
            "phase=image_ffn_workspace pool=unified required=194 available=193 deficit=1"
        )
    );
    let (placed, _) = price(178, 94)?;
    let total = 4096;
    let reserve = crate::generate::prefill::device_reserve(total);
    let mut groups = [image::GroupDemand::default(); 16];
    for index in 0..1001 {
        for (i, group) in groups.iter_mut().enumerate() {
            group.record(index % (i + 1), usize::MAX);
        }
    }
    assert_eq!((groups[15].visits, groups[15].peak), (63, 16));
    let mut repeats = image::GroupDemand::default();
    for (i, distance) in [usize::MAX, usize::MAX, 2, 1, 1, 1, usize::MAX]
        .into_iter()
        .enumerate()
    {
        repeats.record(i % 3, distance);
    }
    assert_eq!((repeats.visits, repeats.peak), (2, 2));
    for (available, expected) in [(178, 1), (197, 1), (198, 2), (218, 3)] {
        let mut pool = H3Budget::from_pool(reserve + available, total, 4)?;
        let (width, charged, _) =
            image::fit_image_group(&mut pool, 0, &groups, (4, 8, 7), |_, device, host| {
                crate::generate::prefill::try_price_reader_counts(
                    false,
                    stages,
                    (device, host, 4),
                    (100.0, 1.0).into(),
                    0.0,
                    [3, 1],
                    true,
                )
            })?;
        assert_eq!((width, charged), (expected, 12 * (expected - 1)));
        assert_eq!(pool.device_remaining, available - 20 * (width - 1));
    }
    let slot = image::edit_slot_bytes(11, 5, 3, 4)?;
    for (room, width) in [(36, 2), (35, 1)] {
        let mut pool = H3Budget::from_pool(reserve + room, total, 4)?;
        let result =
            image::fit_image_group(&mut pool, 0, &groups[..2], (0, 0, slot), |_, _, _| {
                Ok(Some(()))
            })?;
        assert_eq!(result.0, width);
    }
    let tap = 4096 * 5120 * size_of::<bf16>();
    let entry = condition::Conditioned::host_bytes(4096, 5120, 0, 0)?;
    for (host, width) in [(entry - 1, 1), (entry, 2), (entry * 15, 16)] {
        let mut separate = H3Budget::from_measured(1 << 30, 1 << 30, 2 << 20, 16 << 30)?;
        separate.charge_host("prior", separate.host_remaining - host)?;
        let (actual, charged, ()) =
            image::fit_image_group(&mut separate, 0, &groups, (0, entry, tap), |_, _, _| {
                Ok(Some(()))
            })?;
        assert_eq!((actual, charged), (width, entry * (width - 1)));
        assert_eq!(
            separate.device_limit() - separate.device_remaining,
            (width - 1) * tap
        );
    }
    let mut pool = H3Budget::from_pool(total, total, 4)?;
    assert!(
        image::fit_image_group(&mut pool, 0, &groups, (0, 1, usize::MAX), |_, _, _| Ok(
            Some(())
        ))
        .is_err()
    );
    assert_eq!(placed.device_bytes, [24, 36, 24]);
    let short = price(177, 94)
        .err()
        .context("accepted one byte below the legal tier")?;
    assert!(
        short
            .to_string()
            .contains("pool=unified required=178 available=177 deficit=1")
    );
    let short = price(256, 93)
        .err()
        .context("spent device credit on host supply")?;
    assert!(
        short
            .to_string()
            .contains("pool=host required=94 available=93 deficit=1")
    );
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn decoder_visit_cost_cache_hits_and_invalidates_on_schema_or_key_mismatch() -> Result<()> {
    let dir = crate::test_support::TempDir::new("decoder-visit-cost-cache")?;
    let key = crate::backend::setup::CacheKey {
        device_uuid: "GPU-00000000-0000-0000-0000-000000000001".into(),
        driver_version: "580.82.07".into(),
        binary_version: "hash64-0000000000000001".into(),
        cublaslt_version: 130200,
    };
    let mut calls = 0usize;
    let first = video::load_or_measure_visit_cost(dir.path(), &key, || {
        calls += 1;
        Ok((5.15e-6, 9.5e-7))
    })?;
    assert_eq!((first, calls), ((5.15e-6, 9.5e-7), 1));
    let second = video::load_or_measure_visit_cost(dir.path(), &key, || {
        calls += 1;
        Ok((1.25e-6, 1.9e-7))
    })?;
    assert_eq!((second, calls), ((5.15e-6, 9.5e-7), 1));
    // Old schema at the cache path is not read with defaults: re-measures and overwrites anew.
    let path = dir.path().join(format!(
        "decoder-visit-cost-v1-{}.json",
        crate::backend::gpu::calibrate::cache_key_tag(&key)
    ));
    let mut stale: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    stale["schema"] = serde_json::json!(99);
    std::fs::write(&path, serde_json::to_vec(&stale)?)?;
    let refreshed = video::load_or_measure_visit_cost(dir.path(), &key, || {
        calls += 1;
        Ok((5.20e-6, 9.7e-7))
    })?;
    assert_eq!((refreshed, calls), ((5.20e-6, 9.7e-7), 2));
    // Different binary identity misses and writes its own keyed record.
    let mut other_bin = key.clone();
    other_bin.binary_version = "hash64-0000000000000002".into();
    let other = video::load_or_measure_visit_cost(dir.path(), &other_bin, || {
        calls += 1;
        Ok((4.80e-6, 8.9e-7))
    })?;
    assert_eq!((other, calls), ((4.80e-6, 8.9e-7), 3));
    // ROCm-shaped key whose raw tag exceeds 255 bytes stays within 255 bytes and round-trips.
    let rocm_key = crate::backend::setup::CacheKey {
        device_uuid: "GPU-744b0000-0000-0000-0000-000000000001".into(),
        driver_version: format!("rocm-7.2.3-gfx1100-identity-{}", "a".repeat(220)),
        binary_version: "hash64-1f0de7b52a67c508".into(),
        cublaslt_version: 70203,
    };
    assert!(rocm_key.tag().len() > 255);
    let rocm_file = format!(
        "decoder-visit-cost-v1-{}.json",
        crate::backend::gpu::calibrate::cache_key_tag(&rocm_key)
    );
    assert!(rocm_file.len() <= 255);
    let rocm_first = video::load_or_measure_visit_cost(dir.path(), &rocm_key, || {
        calls += 1;
        Ok((3.10e-6, 6.2e-7))
    })?;
    let rocm_second = video::load_or_measure_visit_cost(dir.path(), &rocm_key, || {
        calls += 1;
        Ok((9.99e-6, 9.9e-7))
    })?;
    assert_eq!(
        (rocm_first, rocm_second, calls),
        ((3.10e-6, 6.2e-7), (3.10e-6, 6.2e-7), 4)
    );
    let stored: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.path().join(rocm_file))?)?;
    assert_eq!(stored["key"], serde_json::to_value(&rocm_key)?);
    Ok(())
}

#[test]
fn fused_updates_require_dense_lora_and_in_head_rotary() -> Result<()> {
    use crate::backend::setup::DeviceArchitecture::Cuda;
    let mut spec = H3Spec::parse(&serde_json::from_str(include_str!(
        "../../../../../../tests/data/minimax-h3-transformer-config.json"
    ))?)?;
    let route = |sm, spec: &H3Spec, rank, dense, gguf, lowp| {
        plan::fused_update_route(&Cuda(sm), spec, rank, dense, gguf, lowp)
    };
    for (sm, reason) in [(80, "sm80_bf16"), (86, "sm86_bf16"), (89, "sm89_bf16")] {
        assert_eq!(
            route(sm, &spec, 128, true, false, false),
            (true, true, reason)
        );
    }
    for sm in [80, 86] {
        assert_eq!(
            route(sm, &spec, 128, true, false, true),
            (false, false, "low_precision_attention")
        );
    }
    assert_eq!(
        route(89, &spec, 128, true, false, true),
        (false, true, "sm89_bf16_lowp")
    );
    assert_eq!(
        route(90, &spec, 128, true, false, false),
        (false, false, "unqualified_arch")
    );
    assert_eq!(
        route(89, &spec, 0, true, false, false),
        (false, false, "no_lora")
    );
    assert_eq!(
        route(89, &spec, 128, true, true, false),
        (false, false, "gguf")
    );
    assert_eq!(
        route(89, &spec, 128, false, false, false),
        (false, false, "int8")
    );
    spec.int8_convrot = Some((128, Default::default()));
    assert_eq!(
        route(89, &spec, 128, true, false, false),
        (false, false, "int8")
    );
    spec.int8_convrot = None;
    spec.rope_freq_dim = 24;
    for sm in [80, 86, 89] {
        assert_eq!(
            route(sm, &spec, 128, true, false, false),
            (false, false, "unsupported_shape")
        );
    }
    assert_eq!(
        route(89, &spec, 128, true, false, true),
        (false, true, "sm89_bf16_lowp")
    );
    Ok(())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[test]
fn reference_cache_bytes_charges_multi_request_edit_only() -> Result<()> {
    assert_eq!(image::reference_cache_bytes(None, 24)?, 0);
    assert_eq!(
        image::reference_cache_bytes(Some([1024, 1024]), 24)?,
        3_932_160
    );
    assert_eq!(
        image::reference_cache_bytes(Some([2048, 2048]), 24)?,
        15_728_640
    );
    let spec = ImageSpec::parse(&serde_json::from_str(include_str!(
        "../../../../../../tests/data/minimax-h3-image-transformer-config.json"
    ))?)?;
    let mut pixels = vec![0u8; 1024 * 1024 * 3];
    for (i, b) in pixels.iter_mut().enumerate() {
        *b = ((i * 31 + 7) % 256) as u8;
    }
    let img = crate::media::image::RgbImage {
        width: 1024,
        height: 1024,
        pixels: pixels.clone(),
    };
    let pref = crate::models::minimax_h3::image_reference_vae_input(&spec, &img)?;
    assert_eq!(pref.extent, [1024, 1024]);
    assert_eq!(pref.rgb8, pixels);
    assert_eq!(pref.rgb8.len(), pref.rgb_f32.len());
    let h3 = spec.to_h3_spec();
    let base_shape = image::ImageShape {
        canvas: [1024, 1024],
        latent: [64, 64],
        output: [1024, 1024],
        reference: None,
        grids: Vec::new(),
        tags: vec![crate::models::minimax_h3::TEXT_TAG; 8],
        pixels: 0,
    };
    let layout = crate::models::minimax_h3::image_layout(&spec, &base_shape.tags, &[], 64, 64)?;
    let no_ref = image::image_request_host_bytes(&spec, &h3, &base_shape, &layout)?;
    let edit_shape = image::ImageShape {
        reference: Some([1024, 1024]),
        ..base_shape
    };
    let with_ref = image::image_request_host_bytes(&spec, &h3, &edit_shape, &layout)?;
    assert_eq!(with_ref - no_ref, 1024 * 1024 * 15);
    Ok(())
}
