use super::*;
use crate::backend::setup::DeviceArchitecture;

#[derive(Debug, PartialEq)]
struct Bounds {
    layers: std::collections::BTreeMap<usize, [f64; 4]>,
    norm: [f64; 4],
    logits: [f64; 4],
    decode: [f64; 4],
    media: [f64; 2],
    cross_media: [f64; 2],
}

fn ceil_bf16(value: f64) -> Result<f64> {
    ensure!(
        value.is_finite() && value >= 0.0,
        "invalid noise value={value}"
    );
    let rounded = bf16::from_f32(value as f32);
    let bits = rounded.to_bits() + u16::from(f64::from(rounded.to_f32()) < value);
    let result = f64::from(bf16::from_bits(bits).to_f32());
    ensure!(result.is_finite(), "noise exceeds BF16 range value={value}");
    Ok(result)
}

fn measured_bounds(cells: &[&serde_json::Value]) -> Result<[f64; 4]> {
    ensure!(!cells.is_empty(), "reference noise has no cells");
    let mut bound = [0.0f64; 4];
    for cell in cells {
        for (index, key) in ["max_abs", "p99_abs", "mean_abs", "cosine_sim"]
            .iter()
            .enumerate()
        {
            let value = cell[key]
                .as_f64()
                .with_context(|| format!("missing noise {key}"))?;
            ensure!(
                value.is_finite() && (index == 3 || value >= 0.0),
                "invalid noise {key}={value}"
            );
            let error = if index == 3 {
                value.clamp(-1.0, 1.0).acos()
            } else {
                value
            };
            bound[index] = bound[index].max(error);
        }
    }
    for value in &mut bound[..3] {
        // Two-arm error budget: ceil_bf16(delta_ref + delta_ref).
        *value = ceil_bf16(*value + *value)?;
    }
    // Angular triangle bound: cos(min(2 * max(acos(reference cosine)), pi)).
    bound[3] = (2.0 * bound[3]).min(std::f64::consts::PI).cos();
    Ok(bound)
}

fn media_boundary(measured: &serde_json::Value) -> Result<[f64; 2]> {
    let separation = measured["max_abs"]
        .as_f64()
        .context("media max_abs missing")?;
    let cosine = measured["cosine_sim"]
        .as_f64()
        .context("media cosine missing")?;
    ensure!(
        separation.is_finite() && separation > 0.0 && cosine.is_finite() && cosine < 1.0,
        "invalid measured media separation={separation} cosine={cosine}"
    );
    // Midpoint between identical media and the measured reference contrast.
    Ok([separation / 2.0, 1.0 - (1.0 - cosine) / 2.0])
}

impl Bounds {
    fn read(
        fixtures: &Path,
        format: crate::model_spec::ExpertFormat,
        arch: &DeviceArchitecture,
    ) -> Result<Vec<(&'static str, Self)>> {
        use crate::model_spec::ExpertFormat;
        let directory = fixtures.parent().context("reference parent missing")?;
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(directory.join("fixtures_manifest.json"))?)?;
        let noise: serde_json::Value =
            serde_json::from_slice(&std::fs::read(directory.join("reference_floor.json"))?)?;
        let published = match format {
            ExpertFormat::Bf16 => "bf16",
            ExpertFormat::Fp8W8a16 => "fp8",
            _ => anyhow::bail!("unsupported MiniCPM reference format {format:?}"),
        };
        let anchor = noise["anchor"].as_str().context("missing comparison GPU")?;
        ensure!(
            noise["schema"] == 2
                && noise["format"] == published
                && noise["state"] == "frozen_before_candidate_measurement"
                && noise["candidate_results_seen"] == false
                && noise["frozen_utc"]
                    .as_str()
                    .is_some_and(|s| s.ends_with('Z')),
            "invalid frozen MiniCPM {published} reference"
        );
        let (target, teacher) = match arch {
            DeviceArchitecture::Cuda(sm) => (format!("sm{sm}"), anchor),
            DeviceArchitecture::Hip(gfx) => (gfx.clone(), gfx.as_str()),
            DeviceArchitecture::Tpu(_) => {
                anyhow::bail!("MiniCPM checkpoint reference requires a GPU")
            }
        };
        ensure!(
            noise["target"] == target
                && !anchor.is_empty()
                && anchor != target
                && noise["teacher"] == teacher
                && manifest["teacher"] == format!("{teacher} greedy")
                && manifest["prefill"] == format!("{target} primary"),
            "MiniCPM reference requires target {target}, a distinct comparison GPU and matching teacher {teacher}"
        );
        let cases = native_cases(format)?;
        ensure!(
            noise["cases"]
                .as_object()
                .is_some_and(|all| all.len() == cases.len()),
            "incomplete MiniCPM {published} reference cases"
        );
        let mut bounds = Vec::with_capacity(cases.len());
        for &case in cases {
            let video = case.starts_with("video_");
            let controls = &manifest[if video { "video" } else { "image" }]["media_reach_controls"];
            let media = media_boundary(&controls["same_grid"])?;
            let cross_media = if video || format == ExpertFormat::Bf16 {
                media_boundary(&controls["cross_media"])?
            } else {
                media
            };
            let cell = &noise["cases"][case];
            let entry = Self::from_case(cell, case, format, [&target, anchor], media, cross_media)?;
            bounds.push((case, entry));
        }
        Ok(bounds)
    }

    fn from_case(
        cell: &serde_json::Value,
        case: &str,
        format: crate::model_spec::ExpertFormat,
        devices: [&str; 2],
        media: [f64; 2],
        cross_media: [f64; 2],
    ) -> Result<Self> {
        use crate::model_spec::ExpertFormat;
        let visual = case.starts_with("video_") || case.starts_with("image_");
        let steps = if format == ExpertFormat::Bf16 && !visual {
            64
        } else {
            32
        };
        ensure!(
            cell["media"] == visual
                && cell["steps"] == steps
                && cell["devices"]
                    .as_object()
                    .is_some_and(|devices| devices.len() == 2),
            "invalid publisher pair or scope for {case}"
        );
        let mut arms = vec![&cell["same_input_cross_gpu"]];
        let mut raw = Vec::new();
        for device in devices {
            let local = &cell["devices"][device];
            ensure!(
                local["primary_repeat_bitwise"] == true,
                "missing primary repeat {case}/{device}"
            );
            if format == ExpertFormat::Bf16 {
                for key in [
                    "primary_vs_eager",
                    "primary_vs_choice_order",
                    "eager_vs_choice_order",
                    "eager_vs_eager_repeat",
                    "batch_vs_row",
                ] {
                    arms.push(&local[key]);
                }
                raw.push(&local["fp32_layer0"]);
            } else {
                arms.push(&local["expert_implementation_order"]);
                let mixed = &local["layer0_mixed_precision"];
                arms.push(mixed);
                raw.push(&mixed["layer0_fp32_raw_last8"]);
                let teacher = &local["teacher_forced_per_step"];
                for arm in ["eager", "mixed"] {
                    Self::check_steps(&teacher[arm], case, arm)?;
                }
                if visual {
                    Self::check_steps(&teacher["vision"], case, "vision")?;
                }
            }
            let vision = &local["official_vision_implementation_propagation"];
            ensure!(
                vision.is_object() == visual,
                "invalid vision applicability {case}/{device}"
            );
            if visual {
                arms.push(vision);
            }
        }
        if format == ExpertFormat::Fp8W8a16 {
            Self::check_steps(&cell["cross_gpu_teacher_steps"], case, "cross GPU")?;
            let quant = &cell["official_fp8_fake_quant_cross_gpu"];
            ensure!(
                quant["form"] == "P2_official_loader_token_fake_quant",
                "missing FP8 quantization form {case}"
            );
            for layer in [3, 39] {
                for role in ["attn", "o"] {
                    for kind in ["scale", "codes", "fake"] {
                        let key = format!("fixed_layer_{layer:02}_{role}_{kind}");
                        measured_bounds(&[&quant["cells"][&key]])
                            .with_context(|| format!("{case}/{key}"))?;
                    }
                }
            }
        }
        let bound = |key: &str| {
            let mut values = arms.iter().map(|arm| &arm[key]).collect::<Vec<_>>();
            if key == "layer_00_hidden_last8" {
                values.extend(&raw);
            }
            measured_bounds(&values).with_context(|| format!("MiniCPM reference {case}/{key}"))
        };
        let mut layers = std::collections::BTreeMap::new();
        for layer in [0, 3, 6, 19, 39] {
            layers.insert(layer, bound(&format!("layer_{layer:02}_hidden_last8"))?);
        }
        Ok(Self {
            layers,
            norm: bound("final_norm_last")?,
            logits: bound("prefill_last_logits_bf16")?,
            decode: bound("teacher_top2")?,
            media,
            cross_media,
        })
    }

    fn check_steps(values: &serde_json::Value, case: &str, arm: &str) -> Result<()> {
        let steps = values
            .as_array()
            .with_context(|| format!("missing teacher steps {case}/{arm}"))?;
        ensure!(steps.len() == 32, "FP8 teacher extent {case}/{arm}");
        for step in steps {
            for key in ["top2", "logits"] {
                measured_bounds(&[&step[key]])?;
            }
        }
        Ok(())
    }
}

fn metrics(cell: &str, a: &[f32], b: &[f32]) -> Result<[f64; 4]> {
    let m = crate::numerics::verify::metrics(cell, a, b)?;
    let mut errors: Vec<f64> = a
        .iter()
        .zip(b)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
        .collect();
    errors.sort_unstable_by(f64::total_cmp);
    let p99 = errors[(errors.len() * 99).div_ceil(100).saturating_sub(1)];
    Ok([m.max_abs, p99, m.mean_abs, m.cosine])
}

pub(in crate::backend::gpu::engine::moe) fn score(
    name: &str,
    a: &[f32],
    b: &[f32],
    bound: [f64; 4],
) -> Result<usize> {
    let m = metrics(name, a, b)?;
    ensure!(m.iter().all(|v| v.is_finite()), "nonfinite metrics {name}");
    let pass = m[0] <= bound[0]
        && m[1] <= bound[1]
        && m[2] <= bound[2]
        && m[3] >= bound[3]
        && (bound[0] != 0.0 || a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()));
    println!(
        "{} minicpm_e2e {name} max={} p99={} mean={} cosine={} bound={bound:?}",
        if pass { "PASS" } else { "DEFECT" },
        m[0],
        m[1],
        m[2],
        m[3]
    );
    Ok(usize::from(!pass))
}

pub(in crate::backend::gpu::engine::moe) fn tail(
    trace: &Trace,
    name: &str,
    words: usize,
) -> Result<Vec<f32>> {
    let mut values = Vec::new();
    for part in 0..trace.prefill_parts()? {
        values.extend(trace.values(&format!("prefill.{part}.{name}"))?);
    }
    ensure!(
        values.len() >= words,
        "trace {name} has {}/{} tail words",
        values.len(),
        words
    );
    Ok(values.split_off(values.len() - words))
}

fn score_chain(
    name: &str,
    got: &[f32],
    expected: &[f32],
    rounds: u32,
    reductions: &[usize],
) -> Result<usize> {
    let values = metrics(name, got, expected)?;
    let magnitude = got
        .iter()
        .chain(expected)
        .map(|v| f64::from(v.abs()))
        .fold(0.0, f64::max);
    let relative = crate::backend::gpu::bf16_chain_bound(rounds, reductions);
    let pass = values[0] <= relative * magnitude;
    println!(
        "{} minicpm_fp8_layer0 {name} max={} magnitude={magnitude} relative_bound={relative}",
        if pass { "PASS" } else { "DEFECT" },
        values[0]
    );
    Ok(usize::from(!pass))
}

fn native_layer0(engine: &mut Engine, source: &SafeTensors<'_>) -> Result<usize> {
    let h = engine.model_spec.hidden as usize;
    let moe = engine
        .model_spec
        .moe
        .context("FP8 layer0 MoE configuration missing")?;
    let (k, experts, intermediate) = (
        moe.experts_per_tok as usize,
        moe.experts as usize,
        moe.expert_intermediate as usize,
    );
    let normalized = source.tensor("layer_00_moe_in_norm")?;
    ensure!(
        normalized.shape().len() == 2,
        "FP8 layer0 normalized input is not a matrix"
    );
    let rows = normalized.shape()[0];
    for (name, shape) in [
        ("layer_00_moe_in_norm", vec![rows, h]),
        ("layer_00_router_logits", vec![rows, experts]),
        ("layer_00_router_topk_ids", vec![rows, k]),
        ("layer_00_router_topk_weights", vec![rows, k]),
        ("layer_00_routed_per_choice_out", vec![rows, k, h]),
    ] {
        ensure!(
            source.tensor(name)?.shape() == shape,
            "FP8 layer0 reference shape: {name}"
        );
    }
    let input = floats(source, "layer_00_moe_in_norm")?
        .into_iter()
        .map(bf16::from_f32)
        .collect::<Vec<_>>();
    let reference_ids = integers(source, "layer_00_router_topk_ids")?;
    let reference_weights = floats(source, "layer_00_router_topk_weights")?;
    let reference_logits = floats(source, "layer_00_router_logits")?;
    let expected = floats(source, "layer_00_routed_per_choice_out")?;
    ensure!(
        reference_ids.iter().all(|&id| (id as usize) < experts),
        "FP8 layer0 reference expert outside model"
    );
    engine.reset()?;
    let ffn = engine.moe_ffn_binding(0)?;
    let BoundFfn::Moe {
        router,
        score,
        shared_gate,
        ..
    } = ffn
    else {
        anyhow::bail!("FP8 layer0 FFN is dense");
    };
    let mut decode = engine.moe.take().context("FP8 layer0 decoder missing")?;
    let mut slots = engine
        .moe_slots
        .take()
        .context("FP8 layer0 residency missing")?;
    let result = (|| -> Result<usize> {
        let stream = &engine.device.stream;
        let batch = decode.max_rows.min(8);
        ensure!(batch > 0 && rows > 0, "FP8 layer0 input is empty");
        let logits = stream.alloc_zeros::<bf16>(batch * experts)?;
        slots.begin_request(&vec![vec![1.0; experts]; engine.model_spec.layers.len()])?;
        let mut defects = 0;
        for base in (0..rows).step_by(batch) {
            let count = batch.min(rows - base);
            let choices = base * k..(base + count) * k;
            stream.memcpy_htod(
                &input[base * h..(base + count) * h],
                &mut engine.work.n.slice_mut(..count * h),
            )?;
            let x = crate::backend::gpu::engine::models::qwen::matrix(
                &engine.work.n,
                stream,
                0,
                count,
                h,
            )?;
            decode.route.route_prefill(
                x,
                router,
                &mut TensorMut(view(
                    &decode.ids,
                    stream,
                    0,
                    [count as u32, k as u32],
                    [k as u64, 1],
                )?),
                &mut TensorMut(view(
                    &decode.weights,
                    stream,
                    0,
                    [count as u32, k as u32],
                    [k as u64, 1],
                )?),
                &mut TensorMut(crate::backend::gpu::engine::models::qwen::matrix(
                    &logits, stream, 0, count, experts,
                )?),
                score,
            )?;
            defects += score_chain(
                "router_logits",
                &stream
                    .clone_dtoh(&logits.slice(..count * experts))?
                    .into_iter()
                    .map(bf16::to_f32)
                    .collect::<Vec<_>>(),
                &reference_logits[base * experts..(base + count) * experts],
                1,
                &[h],
            )?;
            decode.route(&engine.device, 0, &ffn, x)?;
            let (actual_ids, actual_weights) = decode.routed()?;
            let mut routed = Vec::new();
            let mut reference = Vec::new();
            let mut selection_errors = 0;
            for row in 0..count {
                let ids = &reference_ids[(base + row) * k..(base + row + 1) * k];
                let row_logits =
                    &reference_logits[(base + row) * experts..(base + row + 1) * experts];
                let cutoff = ids
                    .iter()
                    .map(|&id| row_logits[id as usize])
                    .fold(f32::INFINITY, f32::min);
                let magnitude = row_logits
                    .iter()
                    .map(|v| f64::from(v.abs()))
                    .fold(0.0, f64::max);
                let limit = crate::backend::gpu::bf16_chain_bound(1, &[h]) * magnitude;
                for choice in 0..k {
                    let id = actual_ids[row * k + choice];
                    ensure!(
                        id >= 0 && (id as usize) < experts,
                        "FP8 layer0 route expert outside model"
                    );
                    selection_errors +=
                        usize::from(f64::from(row_logits[id as usize]) + limit < f64::from(cutoff));
                    if let Some(index) = ids.iter().position(|&expected| expected == id as u32) {
                        routed.push(actual_weights[row * k + choice].to_f32());
                        reference.push(reference_weights[(base + row) * k + index]);
                    }
                }
            }
            defects += usize::from(selection_errors != 0);
            println!(
                "{} minicpm_fp8_layer0 router_selection base={base} rows={count} outside_margin={selection_errors} matched_weights={}",
                if selection_errors == 0 {
                    "PASS"
                } else {
                    "DEFECT"
                },
                routed.len()
            );
            if routed.is_empty() {
                defects += 1;
                println!("DEFECT minicpm_fp8_layer0 router_weights overlap=0");
            } else {
                defects += score_chain("router_weights", &routed, &reference, 2, &[h, experts])?;
            }
            let ids = reference_ids[choices.clone()]
                .iter()
                .map(|&id| id as i32)
                .collect::<Vec<_>>();
            let weights = reference_weights[choices.clone()]
                .iter()
                .map(|&v| bf16::from_f32(v))
                .collect::<Vec<_>>();
            stream.memcpy_htod(&ids, &mut decode.ids.slice_mut(..count * k))?;
            stream.memcpy_htod(&weights, &mut decode.weights.slice_mut(..count * k))?;
            decode.host_ids.as_mut_slice()?[..count * k].copy_from_slice(&ids);
            decode.host_weights.as_mut_slice()?[..count * k].copy_from_slice(&weights);
            slots.begin_token()?;
            stream.memset_zeros(&mut engine.work.x.slice_mut(..count * h))?;
            slots.finish_routed(
                &engine.device,
                &mut decode,
                0,
                ffn.clone(),
                (
                    x,
                    &mut TensorMut(crate::backend::gpu::engine::models::qwen::matrix(
                        &engine.work.x,
                        stream,
                        0,
                        count,
                        h,
                    )?),
                ),
            )?;
            let contributions = stream.clone_dtoh(&decode.contributions.slice(..count * k * h))?;
            // Gate/up, SiLU, product, down and routing apply six BF16 roundings.
            defects += score_chain(
                "native_contributions",
                &contributions
                    .iter()
                    .copied()
                    .map(bf16::to_f32)
                    .collect::<Vec<_>>(),
                &expected[base * k * h..(base + count) * k * h],
                6,
                &[h, h, intermediate],
            )?;
            let shared = stream.clone_dtoh(&decode.shared.slice(..count * h))?;
            let scale_buffer = stream.alloc_zeros::<bf16>(count)?;
            let scale = {
                let mut written =
                    TensorMut(view(&scale_buffer, stream, 0, [count as u32, 1], [1, 1])?);
                decode.combine.shared_scale(
                    stream,
                    x,
                    shared_gate.context("FP8 layer0 shared gate missing")?,
                    &mut written,
                )?;
                stream.clone_dtoh(&scale_buffer)?
            };
            let got = stream.clone_dtoh(&engine.work.x.slice(..count * h))?;
            let mut mismatches = 0;
            for row in 0..count {
                for column in 0..h {
                    let routed = bf16::from_f32(
                        (0..k)
                            .map(|choice| contributions[(row * k + choice) * h + column].to_f32())
                            .sum(),
                    );
                    let shared =
                        bf16::from_f32(shared[row * h + column].to_f32() * scale[row].to_f32());
                    let value = bf16::from_f32(routed.to_f32() + shared.to_f32());
                    mismatches += usize::from(value.to_bits() != got[row * h + column].to_bits());
                }
            }
            defects += usize::from(mismatches != 0);
            println!(
                "{} minicpm_fp8_layer0 combine_boundaries base={base} rows={count} bit_mismatches={mismatches}",
                if mismatches == 0 { "PASS" } else { "DEFECT" }
            );
            slots.finish_token()?;
        }
        slots.end_request()?;
        Ok(defects)
    })();
    engine.moe = Some(decode);
    engine.moe_slots = Some(slots);
    result
}

fn teacher_steps(
    source: &SafeTensors<'_>,
    case: &str,
    format: crate::model_spec::ExpertFormat,
) -> Result<usize> {
    let steps = if format == crate::model_spec::ExpertFormat::Bf16 && case.starts_with("text_") {
        64
    } else {
        32
    };
    let rows = [steps];
    let pairs = [steps, 2];
    for (key, expected) in [
        ("greedy_token_ids", rows.as_slice()),
        ("step_top2_ids", pairs.as_slice()),
        ("step_top2_logits", pairs.as_slice()),
        ("step_top2_margin", rows.as_slice()),
    ] {
        let actual = source.tensor(key)?;
        ensure!(
            actual.shape() == expected,
            "teacher fixture {case}/{key} shape={:?}, expected={expected:?}",
            actual.shape()
        );
    }
    Ok(steps)
}

fn native_cases(format: crate::model_spec::ExpertFormat) -> Result<&'static [&'static str]> {
    Ok(match format {
        crate::model_spec::ExpertFormat::Bf16 => &[
            "text_32",
            "text_1k",
            "text_4k",
            "image_hockey_16x",
            "image_boat_16x",
            "video_football_16x",
            "video_control_clip2_16x",
            "video_control_same_grid_16x",
        ],
        crate::model_spec::ExpertFormat::Fp8W8a16Block { .. } => &[],
        crate::model_spec::ExpertFormat::Fp8W8a16 => &[
            "text_32",
            "text_1k",
            "text_4k",
            "image_hockey_16x",
            "video_football_16x",
            "video_control_clip2_16x",
            "video_control_same_grid_16x",
        ],
        crate::model_spec::ExpertFormat::Bf16Separate => {
            anyhow::bail!("Flint has no MiniCPM native fixtures")
        }
        crate::model_spec::ExpertFormat::Fp4E2m1Block { .. } => {
            anyhow::bail!("DeepSeek-V4.1 has no MiniCPM native fixtures")
        }
    })
}

fn check_fixtures(fixtures: &Path, model_dir: &Path, cases: &[&str]) -> Result<()> {
    let model = crate::model_spec::ModelSpec::read(model_dir)?;
    let format = model
        .expert_format
        .context("native fixture expert_format missing")?;
    for &case in cases {
        let bytes = std::fs::read(fixtures.join(format!("{case}.safetensors")))?;
        let source = SafeTensors::deserialize(&bytes)?;
        teacher_steps(&source, case, format)?;
        let input = if case.starts_with("video_") {
            Input::video(&source, model_dir, case)?
        } else {
            Input::read(&source, case)?
        };
        ensure!(
            input.ids.len() >= 8
                && input.ids.len() <= 4096
                && input.ids.iter().all(|&id| id < model.vocab),
            "fixture prompt extent/vocabulary {case}"
        );
        if !input.grids.is_empty() {
            input.packed().validate(&model, 4352)?;
        }
        if case == "image_hockey_16x" {
            let bytes =
                std::fs::read(fixtures.join("control_boat_at_hockey_size_16x.safetensors"))?;
            let tensors = SafeTensors::deserialize(&bytes)?;
            let control = Input::read(&tensors, "image_control")?;
            control.packed().validate(&model, 4352)?;
            ensure!(
                control.ids == input.ids
                    && control.grids == input.grids
                    && control.modalities == input.modalities,
                "reference media control differs outside pixels"
            );
        }
        for (name, tensor) in source.tensors() {
            if matches!(tensor.dtype(), Dtype::BF16 | Dtype::F32) {
                floats(&source, &name)?;
            }
        }
        for key in ["greedy_token_ids", "step_top2_ids"] {
            ensure!(
                integers(&source, key)?.iter().all(|&id| id < model.vocab),
                "fixture decode vocabulary {case}/{key}"
            );
        }
        ensure!(
            source.tensor("prefill_last_logits_bf16")?.shape() == [1, model.vocab as usize]
                && source.tensor("final_norm_last")?.shape() == [1, model.hidden as usize],
            "fixture logits/norm layout {case}"
        );
    }
    Ok(())
}

fn prefill_scores(
    case: &str,
    source: &SafeTensors<'_>,
    trace: &Trace,
    logits: &[f32],
    bounds: &Bounds,
) -> Result<usize> {
    let media = case.starts_with("image_") || case.starts_with("video_");
    let mut defects = 0;
    if !media {
        defects += score(
            &format!("{case}/embed"),
            &tail(trace, "embed", 8 * 2048)?,
            &floats(source, "embed_last8")?,
            [0.0, 0.0, 0.0, 1.0],
        )?;
    }
    for (&layer, &bound) in &bounds.layers {
        let key = format!("layer_{layer:02}_hidden_last8");
        ensure!(
            source.tensor(&key)?.shape() == [8, 2048],
            "reference {key} layout"
        );
        defects += score(
            &format!("{case}/{key}"),
            &tail(trace, &format!("layer.{layer}"), 8 * 2048)?,
            &floats(source, &key)?,
            bound,
        )?;
    }
    let part = trace.prefill_parts()? - 1;
    let norm = trace.values(&format!("prefill.{part}.norm"))?;
    defects += score(
        &format!("{case}/norm"),
        &norm[norm.len() - 2048..],
        &floats(source, "final_norm_last")?,
        bounds.norm,
    )?;
    defects += score(
        &format!("{case}/logits"),
        logits,
        &floats(source, "prefill_last_logits_bf16")?,
        bounds.logits,
    )?;
    Ok(defects)
}

fn teacher_force(
    engine: &mut Engine,
    source: &SafeTensors<'_>,
    case: &str,
    model: &Path,
    bounds: &Bounds,
) -> Result<(usize, Vec<Vec<f32>>)> {
    let ids = integers(source, "greedy_token_ids")?;
    let top = integers(source, "step_top2_ids")?;
    let expected = floats(source, "step_top2_logits")?;
    let margins = floats(source, "step_top2_margin")?;
    let steps = teacher_steps(
        source,
        case,
        engine
            .model_spec
            .expert_format
            .context("native teacher expert_format missing")?,
    )?;
    let mut outputs = Vec::with_capacity(steps);
    let mut errors = Vec::with_capacity(steps * 2);
    let (mut defects, mut scored) = (0, 0);
    let mut predictions = Vec::new();
    for step in 0..steps {
        let values = engine.decode_logits()?;
        ensure!(
            values.iter().all(|v| v.is_finite()),
            "nonfinite decode {case}/{step}"
        );
        let prediction = values
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .context("empty logits")?
            .0 as u32;
        if prediction != ids[step] && predictions == ids[..step] {
            let (_, margin) = crate::numerics::verify::top_two(case, &values)?;
            println!(
                "minicpm_first_difference {case} step={step} predicted={prediction} native_margin={margin} reference={} reference_margin={}",
                ids[step], margins[step]
            );
        }
        predictions.push(prediction);
        let mut error = 0.0f64;
        for j in 0..2 {
            let (one, _) = crate::numerics::verify::max_abs_rmse(
                &format!("minicpm.teacher.{case}.s{step}.j{j}"),
                &[values[top[2 * step + j] as usize]],
                &[expected[2 * step + j]],
            )?;
            errors.push(one);
            error = error.max(one);
        }
        // Either of the two logits may move by the measured absolute-error bound.
        let id_margin = bounds.decode[0] + bounds.decode[0];
        let above_margin = f64::from(margins[step]) > id_margin;
        let id_ok = !above_margin || prediction == ids[step];
        scored += usize::from(above_margin);
        let pass = error <= bounds.decode[0] && id_ok;
        defects += usize::from(!pass);
        println!(
            "{} minicpm_teacher {case} step={step} top2_max={error} reference_margin={} id_scored={} predicted={prediction} reference={}",
            if pass { "PASS" } else { "DEFECT" },
            margins[step],
            above_margin,
            ids[step]
        );
        outputs.push(values);
        if step + 1 < steps {
            engine.set_token(ids[step])?;
            let range = crate::backend::gpu::profile::Range::new(
                cfg!(feature = "cuda"),
                c"minicpm_e2e_eager",
            );
            engine.decode(false, None)?;
            drop(range);
        }
    }
    errors.sort_unstable_by(f64::total_cmp);
    let median = errors[errors.len() / 2];
    defects += usize::from(median > bounds.decode[1]);
    println!(
        "{} minicpm_teacher_summary {case} steps={steps} ids_scored={scored} median_top2_error={median}",
        if median <= bounds.decode[1] {
            "PASS"
        } else {
            "DEFECT"
        }
    );
    if case.starts_with("image_") || case.starts_with("video_") {
        println!(
            "minicpm_decoded {case} {:?}",
            crate::format::tokenizer::decode(model, &predictions)?
        );
    }
    Ok((defects, outputs))
}

fn replay(
    engine: &mut Engine,
    source: &SafeTensors<'_>,
    saved: &crate::backend::gpu::engine::mixer_state::StateCheckpoint,
    logits: &[Vec<f32>],
    start: usize,
    pending: u32,
) -> Result<usize> {
    engine
        .moe_prefill
        .as_ref()
        .context("prefill missing")?
        .reseed_request(engine.moe_slots.as_mut().context("slots missing")?)?;
    engine.refresh_verify_schedule()?;
    saved.restore(
        &mut engine.state,
        &mut engine.work.token,
        &engine.device.stream,
    )?;
    engine.position = start;
    engine.committed_prefix_ids.truncate(start);
    engine.pending_token = Some(pending);
    engine
        .device
        .stream
        .memcpy_htod(&[start as i32], &mut engine.work.position)?;
    engine
        .device
        .stream
        .memcpy_htod(&[start as i32 + 1], &mut engine.work.length)?;
    let ids = integers(source, "greedy_token_ids")?;
    let mut defects = 0;
    for step in 1..logits.len() {
        engine.set_token(ids[step - 1])?;
        let range =
            crate::backend::gpu::profile::Range::new(cfg!(feature = "cuda"), c"minicpm_e2e_graph");
        engine.decode(true, None)?;
        drop(range);
        let got = engine.decode_logits()?;
        ensure!(
            got.iter().all(|v| v.is_finite()),
            "nonfinite graph replay step={step}"
        );
        let mismatches = got
            .iter()
            .zip(&logits[step])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        defects += usize::from(mismatches != 0);
        println!(
            "{} minicpm_graph step={step} logits_bit_mismatches={mismatches}",
            if mismatches == 0 { "PASS" } else { "DEFECT" }
        );
    }
    Ok(defects)
}

fn media_control(
    engine: &mut Engine,
    input: &mut Input,
    fixtures: &Path,
    baseline: &[f32],
    bound: [f64; 2],
) -> Result<usize> {
    let bytes = std::fs::read(fixtures.join("control_boat_at_hockey_size_16x.safetensors"))?;
    let source = SafeTensors::deserialize(&bytes)?;
    let control = Input::read(&source, "image_control")?;
    ensure!(
        control.ids == input.ids
            && control.modalities == input.modalities
            && control.grids == input.grids,
        "media control ids/modalities/grid differ"
    );
    input.pixels = control.pixels;
    engine.reset()?;
    engine.prefill_multimodal(&input.packed(), None)?;
    let changed = engine.decode_logits()?;
    let m = metrics("minicpm.media_control", &changed, baseline)?;
    let calls = engine
        .qwen
        .as_ref()
        .context("runtime missing")?
        .vision_encode_calls;
    let pass = calls == 1 && m[0] >= bound[0] && m[3] <= bound[1];
    println!(
        "{} minicpm_media_control same_ids=true same_grid=true changed_pixels=boat_reference encoder_calls={calls} max={} cosine={} bound={bound:?}",
        if pass { "PASS" } else { "DEFECT" },
        m[0],
        m[3]
    );
    Ok(usize::from(!pass))
}

fn video_caption(
    engine: &mut Engine,
    input: &Input,
    case: &str,
    model: &Path,
    steps: usize,
) -> Result<Vec<u32>> {
    engine.reset()?;
    let range =
        crate::backend::gpu::profile::Range::new(cfg!(feature = "cuda"), c"minicpm_video_prefill");
    let mut token = engine.prefill_multimodal(&input.packed(), None)?;
    drop(range);
    let mut ids = Vec::with_capacity(steps);
    for step in 0..steps {
        ids.push(token);
        if engine.model_spec.eos.contains(&token) || step + 1 == steps {
            break;
        }
        token = engine.decode(false, None)?;
    }
    println!(
        "minicpm_video_caption {case} ids={ids:?} text={:?}",
        crate::format::tokenizer::decode(model, &ids)?
    );
    Ok(ids)
}

fn video_splice_control(
    engine: &mut Engine,
    input: &Input,
    source: &SafeTensors<'_>,
    bounds: &Bounds,
) -> Result<()> {
    engine.reset()?;
    engine.prepare_multimodal(&input.packed(), None)?;
    engine.images = None;
    engine.prefill(&input.ids, None)?;
    let metrics = metrics(
        "minicpm.video_splice",
        &engine.decode_logits()?,
        &floats(source, "prefill_last_logits_bf16")?,
    )?;
    let detected = metrics[..3]
        .iter()
        .zip(&bounds.logits[..3])
        .any(|(value, bound)| value > bound)
        || metrics[3] < bounds.logits[3];
    ensure!(
        detected,
        "omitted video splice was not detected: {metrics:?}"
    );
    println!(
        "PASS minicpm_video_splice_control omitted=true detected=true metrics={metrics:?} bound={:?}",
        bounds.logits
    );
    Ok(())
}

#[test]
fn cosine_budget_covers_two_opposite_reference_errors() -> Result<()> {
    let reference = [1.0, 0.0];
    let a = [3.0, 4.0];
    let b = [3.0, -4.0];
    let floor = metrics("minicpm.cosine.floor", &reference, &a)?;
    let cell = serde_json::json!({"max_abs":floor[0], "p99_abs":floor[1],
        "mean_abs":floor[2], "cosine_sim":floor[3]});
    let bound = measured_bounds(&[&cell])?;
    let actual = metrics("minicpm.cosine.pair", &a, &b)?[3];
    let linear = 1.0 - 2.0 * (1.0 - floor[3]);
    ensure!(
        actual < linear,
        "counterexample did not reject linear cosine scaling"
    );
    ensure!(
        actual >= bound[3],
        "two-arm angular triangle bound rejected a valid pair: {actual} < {}",
        bound[3]
    );
    Ok(())
}

#[test]
fn reference_floors_are_selected_per_input() -> Result<()> {
    let directory = std::env::temp_dir().join(format!(
        "flyingfish-layer0-floor-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    std::fs::create_dir(&directory)?;
    let result = (|| -> Result<()> {
        use crate::model_spec::ExpertFormat;
        use serde_json::json;
        let fixtures = directory.join("fixtures");
        let path = directory.join("reference_floor.json");
        let cuda = DeviceArchitecture::Cuda(121);
        let hip = DeviceArchitecture::Hip("gfx1151".into());
        let image = json!({"max_abs":1.0, "cosine_sim":0.0});
        let video = json!({"max_abs":2.0, "cosine_sim":0.5});
        let cross = json!({"max_abs":4.0, "cosine_sim":-0.5});
        let error = |value: f64| {
            json!({"max_abs":value, "p99_abs":value / 2.0,
                "mean_abs":value / 4.0, "cosine_sim":1.0})
        };
        let arm = |value: f64| {
            let metric = error(value);
            let mut arm = json!({"final_norm_last": metric, "prefill_last_logits_bf16": metric,
                "teacher_top2": metric});
            for layer in [0, 3, 6, 19, 39] {
                arm[format!("layer_{layer:02}_hidden_last8")] = metric.clone();
            }
            arm
        };
        let zero = error(0.0);
        let steps = vec![json!({"top2":zero, "logits":zero}); 32];
        let mut quant = json!({"form":"P2_official_loader_token_fake_quant","cells":{}});
        for layer in [3, 39] {
            for role in ["attn", "o"] {
                for kind in ["scale", "codes", "fake"] {
                    quant["cells"][format!("fixed_layer_{layer:02}_{role}_{kind}")] = zero.clone();
                }
            }
        }
        for format in [ExpertFormat::Bf16, ExpertFormat::Fp8W8a16] {
            let bf16 = format == ExpertFormat::Bf16;
            let mut manifest = json!({"teacher":"gfx1151 greedy","prefill":"sm121 primary",
                "image":{"media_reach_controls":{"same_grid":image}},
                "video":{"media_reach_controls":{"same_grid":video,"cross_media":cross}}});
            if bf16 {
                manifest["image"]["media_reach_controls"]["cross_media"] = cross.clone();
            }
            std::fs::write(
                directory.join("fixtures_manifest.json"),
                serde_json::to_vec(&manifest)?,
            )?;
            let mut noise = json!({
                "schema":2, "format":if bf16 {"bf16"} else {"fp8"}, "target":"sm121",
                "anchor":"gfx1151","teacher":"gfx1151","candidate_results_seen":false,
                "state":"frozen_before_candidate_measurement","frozen_utc":"2026-01-01T00:00:00Z",
                "cases":{}
            });
            for (index, &case) in native_cases(format)?.iter().enumerate() {
                let value = (index + 1) as f64 / 8.0;
                let visual = !case.starts_with("text_");
                let mut cell = json!({"steps":if bf16 && !visual {64} else {32},
                    "media":visual,"devices":{},"same_input_cross_gpu":arm(0.03125)});
                if !bf16 {
                    cell["official_fp8_fake_quant_cross_gpu"] = quant.clone();
                    cell["cross_gpu_teacher_steps"] = json!(steps);
                }
                for arch in ["sm121", "gfx1151"] {
                    let mut local = json!({"primary_repeat_bitwise":true});
                    if bf16 {
                        for name in [
                            "primary_vs_eager",
                            "primary_vs_choice_order",
                            "eager_vs_choice_order",
                            "eager_vs_eager_repeat",
                            "batch_vs_row",
                        ] {
                            local[name] = arm(0.0);
                        }
                        local["fp32_layer0"] = error(value);
                        if arch == "gfx1151" {
                            local["batch_vs_row"]["prefill_last_logits_bf16"] = error(value);
                        }
                    } else {
                        local["expert_implementation_order"] = arm(0.0);
                        local["layer0_mixed_precision"] = arm(0.0);
                        local["layer0_mixed_precision"]["layer0_fp32_raw_last8"] = error(value);
                        local["teacher_forced_per_step"] = json!({"eager":steps,"mixed":steps});
                        if arch == "sm121" {
                            local["expert_implementation_order"]["teacher_top2"] = error(value);
                        }
                    }
                    if visual {
                        local["official_vision_implementation_propagation"] = arm(0.0625);
                        if !bf16 {
                            local["teacher_forced_per_step"]["vision"] = json!(steps);
                        }
                    }
                    cell["devices"][arch] = local;
                }
                noise["cases"][case] = cell;
            }
            std::fs::write(&path, serde_json::to_vec(&noise)?)?;
            let bounds = Bounds::read(&fixtures, format, &cuda)?;
            assert_eq!(bounds.len(), native_cases(format)?.len());
            for (index, (case, bound)) in bounds.iter().enumerate() {
                let expected = (index + 1) as f64 / 4.0;
                let selected = [expected, expected / 2.0, expected / 4.0, 1.0];
                assert_eq!(bound.layers[&0], selected);
                let other = if case.starts_with("text_") {
                    [0.0625, 0.03125, 0.015625, 1.0]
                } else {
                    [0.125, 0.0625, 0.03125, 1.0]
                };
                for layer in [3, 6, 19, 39] {
                    assert_eq!(bound.layers[&layer], other);
                }
                assert_eq!(bound.norm, other);
                assert_eq!(bound.logits, if bf16 { selected } else { other });
                assert_eq!(bound.decode, if bf16 { other } else { selected });
                if case.starts_with("video_") {
                    assert_eq!(bound.media, [1.0, 0.75]);
                    assert_eq!(bound.cross_media, [2.0, 0.25]);
                } else {
                    assert_eq!(bound.media, [0.5, 0.5]);
                    assert_eq!(
                        bound.cross_media,
                        if bf16 { [2.0, 0.25] } else { bound.media }
                    );
                }
            }
            assert!(Bounds::read(&fixtures, format, &DeviceArchitecture::Cuda(89)).is_err());
            if !bf16 {
                let mut short = noise.clone();
                short["cases"]["text_32"]["cross_gpu_teacher_steps"] = json!([]);
                std::fs::write(&path, serde_json::to_vec(&short)?)?;
                assert!(Bounds::read(&fixtures, format, &cuda).is_err());
            }
            let mut missing = noise.clone();
            missing["cases"]["text_32"]["devices"]["gfx1151"] = serde_json::Value::Null;
            std::fs::write(&path, serde_json::to_vec(&missing)?)?;
            assert!(Bounds::read(&fixtures, format, &cuda).is_err());
            let mut no_pair = noise.clone();
            no_pair["cases"]["text_32"]["same_input_cross_gpu"] = serde_json::Value::Null;
            std::fs::write(&path, serde_json::to_vec(&no_pair)?)?;
            assert!(Bounds::read(&fixtures, format, &cuda).is_err());
            noise["target"] = json!("gfx1151");
            noise["anchor"] = json!("sm121");
            std::fs::write(&path, serde_json::to_vec(&noise)?)?;
            assert!(Bounds::read(&fixtures, format, &hip).is_err());
            manifest["prefill"] = json!("gfx1151 primary");
            std::fs::write(
                directory.join("fixtures_manifest.json"),
                serde_json::to_vec(&manifest)?,
            )?;
            assert_eq!(Bounds::read(&fixtures, format, &hip)?, bounds);
            for (field, wrong) in [("teacher", "sm121"), ("anchor", "gfx1151")] {
                let mut invalid = noise.clone();
                invalid[field] = json!(wrong);
                std::fs::write(&path, serde_json::to_vec(&invalid)?)?;
                assert!(Bounds::read(&fixtures, format, &hip).is_err());
            }
        }
        Ok(())
    })();
    std::fs::remove_dir_all(&directory)?;
    result
}

#[test]
#[ignore = "requires CUDA or HIP, FF_MODEL, FF_MINICPM_REFERENCE_DIR, FF_VIDEO_REF_DIR and FLYINGFISH_RUNTIME_DIR"]
fn minicpm_native_checkpoint_e2e_gpu() -> Result<()> {
    let model = PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let fixtures = PathBuf::from(
        std::env::var_os("FF_MINICPM_REFERENCE_DIR").context("reference directory missing")?,
    );
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("runtime directory missing")?,
    );
    let settings = Settings {
        runtime_dir: Some(runtime),
        prefix_cache: false,
        device_budget_gib: None,
        draft_model: None,
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: true,
        kv_format: crate::generate::kv::KvFormat::Bf16,
    };
    let spec = crate::model_spec::ModelSpec::read(&model)?;
    let format = spec
        .expert_format
        .context("native checkpoint expert_format missing")?;
    let names = native_cases(format)?;
    let device = crate::backend::gpu::device_info(&crate::backend::gpu::cubin::test_context(0)?)?;
    let cases = Bounds::read(&fixtures, format, &device.arch)?;
    let cross_media = cases
        .first()
        .context("reference cases missing")?
        .1
        .cross_media;
    println!("minicpm_reference_bounds {cases:?}");
    check_fixtures(&fixtures, &model, names)?;
    Engine::calibrate(&model, 0, 4352, None, settings.clone())?;
    let mut engine = Engine::load(&model, 0, 4352, None, settings.clone())?;
    ensure!(
        engine.model_spec.hidden == 2048
            && engine.model_spec.vocab == 248144
            && engine.model_spec.layers.len() == 40,
        "published MiniCPM geometry required"
    );
    let mut defects = 0;
    if format == crate::model_spec::ExpertFormat::Fp8W8a16 {
        let bytes = std::fs::read(fixtures.join("text_32_layer00_moe.safetensors"))?;
        defects += native_layer0(&mut engine, &SafeTensors::deserialize(&bytes)?)?;
    }
    let mut media_logits = Vec::new();
    let mut videos = Vec::new();
    let mut splice_controls = 0;
    let mut image_controls = 0;
    for (case, bounds) in &cases {
        let case = *case;
        let bytes = std::fs::read(fixtures.join(format!("{case}.safetensors")))?;
        let source = SafeTensors::deserialize(&bytes)?;
        let video = case.starts_with("video_");
        let media = case.starts_with("image_") || video;
        let mut input = if video {
            Input::video(&source, &model, case)?
        } else {
            Input::read(&source, case)?
        };
        engine.reset()?;
        let mut trace = Trace::default();
        if media {
            engine.prepare_multimodal(&input.packed(), Some(&mut trace))?;
        }
        engine.prefill_tail(&input.ids, &mut trace, 8)?;
        let first_logits = engine.decode_logits()?;
        defects += prefill_scores(case, &source, &trace, &first_logits, bounds)?;
        let calls = engine
            .qwen
            .as_ref()
            .context("runtime missing")?
            .vision_encode_calls;
        ensure!(
            calls == usize::from(media),
            "encoder call count {case}={calls}"
        );
        println!("PASS minicpm_media_calls {case} encoder_calls={calls}");
        let mut checkpoint = crate::backend::gpu::engine::mixer_state::StateCheckpoint::new(
            &engine.state,
            &engine.model_spec,
            64,
            &engine.device.stream,
        )?;
        checkpoint.save(
            &engine.state,
            &engine.work.token,
            engine.position,
            &engine.device.stream,
            None,
        )?;
        let pending = engine.token()?;
        let (errors, logits) = teacher_force(&mut engine, &source, case, &model, bounds)?;
        defects += errors;
        defects += replay(
            &mut engine,
            &source,
            &checkpoint,
            &logits,
            input.ids.len(),
            pending,
        )?;
        drop(checkpoint);
        let mut stats = Trace::default();
        engine.record_test_stats(&mut stats)?;
        println!(
            "minicpm_modes {case} resident_hits={} cpu_misses={} disk_experts={} graph_segments={}",
            stats.values("stats.gpu_resident_hits")?[0],
            stats.values("stats.cpu_worker_misses")?[0],
            stats
                .values("residency.tier")?
                .iter()
                .filter(|&&tier| tier == 2.0)
                .count(),
            engine.graphs.len()
        );
        if case.starts_with("image_") {
            media_logits.push(first_logits.clone());
        }
        if video {
            let ids = video_caption(
                &mut engine,
                &input,
                case,
                &model,
                integers(&source, "greedy_token_ids")?.len(),
            )?;
            videos.push((case, first_logits.clone(), ids));
            if case == "video_football_16x" {
                video_splice_control(&mut engine, &input, &source, bounds)?;
                splice_controls += 1;
            }
        }
        if case == "image_hockey_16x" {
            defects += media_control(
                &mut engine,
                &mut input,
                &fixtures,
                &first_logits,
                bounds.media,
            )?;
            image_controls += 1;
        }
    }
    if format == crate::model_spec::ExpertFormat::Bf16 {
        let media = metrics("minicpm.two_media", &media_logits[0], &media_logits[1])?;
        defects += usize::from(media[0] < cross_media[0] || media[3] > cross_media[1]);
        println!(
            "minicpm_two_media max={} cosine={} defects={defects}",
            media[0], media[3]
        );
    }
    let video_count = videos.len();
    ensure!(video_count == 3, "native gate requires three video cases");
    let video_bounds = &cases
        .iter()
        .find(|(case, _)| *case == "video_football_16x")
        .context("video bounds missing")?
        .1;
    for (index, bound) in [(1, video_bounds.cross_media), (2, video_bounds.media)] {
        let metrics = metrics(
            &format!("minicpm.two_videos.{}", videos[index].0),
            &videos[0].1,
            &videos[index].1,
        )?;
        let pass =
            metrics[0] >= bound[0] && metrics[3] <= bound[1] && videos[0].2 != videos[index].2;
        defects += usize::from(!pass);
        println!(
            "{} minicpm_two_videos pair={} max={} cosine={} distinct_ids={} bound={bound:?}",
            if pass { "PASS" } else { "DEFECT" },
            videos[index].0,
            metrics[0],
            metrics[3],
            videos[0].2 != videos[index].2
        );
    }
    for (case, _, expected) in videos.iter().rev() {
        let bytes = std::fs::read(fixtures.join(format!("{case}.safetensors")))?;
        let source = SafeTensors::deserialize(&bytes)?;
        let input = Input::video(&source, &model, case)?;
        let ids = video_caption(&mut engine, &input, case, &model, expected.len())?;
        defects += usize::from(ids != *expected);
        println!(
            "{} minicpm_video_request_order {case} reverse_order=true same_ids={}",
            if ids == *expected { "PASS" } else { "DEFECT" },
            ids == *expected
        );
    }
    println!("minicpm_native_end defects={defects}");
    ensure!(defects == 0, "MiniCPM end-to-end DEFECT count={defects}");
    println!(
        "PASS minicpm_native_checkpoint format={format:?} cases={} bitwise_graphs=true media_controls={image_controls} video_cases={video_count} video_splice_controls={splice_controls}",
        names.len(),
    );
    Ok(())
}
