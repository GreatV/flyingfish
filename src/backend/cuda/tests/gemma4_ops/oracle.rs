#[cfg(feature = "cuda")]
use super::*;

fn row_nll(values: impl Iterator<Item = f32> + Clone, target: f32) -> f64 {
    let peak = values.clone().fold(f32::NEG_INFINITY, f32::max);
    let sum = values.map(|value| (value - peak).exp() as f64).sum::<f64>();
    -(target - peak) as f64 + sum.ln()
}

pub(in crate::backend::cuda) fn model_metrics(
    actual: &[bf16],
    expected: &[f32],
    ids: &[u32],
    bounds: &serde_json::Value,
) -> Result<(bool, String, f64)> {
    ensure!(
        actual.len() == expected.len(),
        "model logit extent mismatch"
    );
    ensure!(!ids.is_empty(), "model metric requires rows");
    let vocab = expected.len() / ids.len();
    ensure!(
        expected.len() == ids.len() * vocab,
        "model logit rows mismatch"
    );
    let (maximum, rmse) = crate::numerics::verify::max_abs_rmse("gemma4.model", actual, expected)?;
    let mut losses = [0.0f64; 2];
    let mut qualified = 0usize;
    let mut id_defects = 0usize;
    let margin_cut = bounds["margin_cut"].as_f64().context("margin cut")?;
    for row in 0..ids.len() {
        let a = &actual[row * vocab..(row + 1) * vocab];
        let b = &expected[row * vocab..(row + 1) * vocab];
        let mut reference_best = 0usize;
        let mut best = [f32::NEG_INFINITY; 2];
        let mut candidate = 0usize;
        let mut candidate_best = f32::NEG_INFINITY;
        for (i, (av, bv)) in a.iter().zip(b).enumerate() {
            let score = *bv;
            if score > best[0] {
                best[1] = best[0];
                best[0] = score;
                reference_best = i;
            } else if score > best[1] {
                best[1] = score;
            }
            if av.to_f32() > candidate_best {
                candidate_best = av.to_f32();
                candidate = i;
            }
        }
        if f64::from(best[0] - best[1]) > margin_cut {
            qualified += 1;
            id_defects += usize::from(candidate != reference_best);
        }
        if row + 1 < ids.len() {
            let target = ids[row + 1] as usize;
            losses[0] += row_nll(a.iter().map(|value| value.to_f32()), a[target].to_f32());
            losses[1] += row_nll(b.iter().copied(), b[target]);
        }
    }
    let count = ids.len().saturating_sub(1).max(1) as f64;
    let nll_delta = (losses[0] / count - losses[1] / count).abs();
    let pass = maximum <= bounds["output_max"].as_f64().context("output max")?
        && rmse <= bounds["output_rmse"].as_f64().context("output rmse")?
        && nll_delta <= bounds["nll_max"].as_f64().context("NLL max")?
        && id_defects == 0;
    Ok((
        pass,
        format!(
            "output_max={maximum} output_rmse={rmse} nll_delta={nll_delta} qualified_ids={qualified} id_defects={id_defects}"
        ),
        nll_delta,
    ))
}

pub(in crate::backend::cuda) fn native_path(
    engine: &mut crate::backend::cuda::engine::Engine,
    ids: &[u32],
    prefill: usize,
) -> Result<Vec<bf16>> {
    let mut out = Vec::new();
    if prefill > 0 {
        engine.gemma_prefill_all(&ids[..prefill])?;
        for row in 0..prefill {
            out.extend(engine.gemma_all_logits(row)?);
        }
    }
    for token in &ids[prefill..] {
        engine.set_token(*token)?;
        engine.decode(false, None)?;
        out.extend(engine.decode_logits()?.into_iter().map(bf16::from_f32));
    }
    Ok(out)
}

pub(in crate::backend::cuda) fn vision_distance(
    actual: &[f32],
    expected: &[f32],
    bounds: &serde_json::Value,
) -> Result<bool> {
    let (maximum, rmse) = crate::numerics::verify::max_abs_rmse("gemma4.vision", actual, expected)?;
    let pass = maximum <= bounds["output_max"].as_f64().context("vision max")?
        && rmse <= bounds["output_rmse"].as_f64().context("vision RMSE")?;
    println!("vision_distance max={maximum} rmse={rmse} pass={pass}");
    Ok(pass)
}

#[cfg(feature = "cuda")]
pub(in crate::backend::cuda) struct LargeMediaInput {
    pub(in crate::backend::cuda) ids: Vec<u32>,
    pub(in crate::backend::cuda) modalities: Vec<u8>,
    pub(in crate::backend::cuda) pixels: Vec<f32>,
    pub(in crate::backend::cuda) grids: Vec<crate::media::vision_input::ImageGrid>,
    pub(in crate::backend::cuda) audio: Vec<(Vec<f32>, Vec<bool>)>,
}

#[cfg(feature = "cuda")]
impl LargeMediaInput {
    pub(in crate::backend::cuda) fn read(
        path: &std::path::Path,
        cell: &serde_json::Value,
        samples_per_frame: usize,
    ) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let data = SafeTensors::deserialize(&bytes)?;
        let floats = |name: &str| -> Result<Vec<f32>> {
            let view = data.tensor(name)?;
            ensure!(view.dtype() == safetensors::Dtype::F32, "media float dtype");
            Ok(view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect())
        };
        let ids = data.tensor("ids")?;
        let modalities = data.tensor("modalities")?;
        ensure!(
            ids.dtype() == safetensors::Dtype::I32 && modalities.dtype() == safetensors::Dtype::U8,
            "media identity dtypes"
        );
        let mut grids = Vec::new();
        for grid in cell["grids"].as_array().context("media grids")? {
            grids.push(crate::media::vision_input::ImageGrid {
                t: u32::try_from(grid[0].as_u64().context("grid t")?)?,
                h: u32::try_from(grid[1].as_u64().context("grid h")?)?,
                w: u32::try_from(grid[2].as_u64().context("grid w")?)?,
            });
        }
        let mut audio = Vec::new();
        let clips = usize::try_from(cell["audio_clips"].as_u64().context("audio clips")?)?;
        if clips != 0 {
            let values = floats("audio")?;
            let mask = data.tensor("audio_mask")?;
            ensure!(
                mask.dtype() == safetensors::Dtype::BOOL && mask.shape()[0] == clips,
                "raw audio mask extent"
            );
            let frames = mask.shape()[1];
            ensure!(
                values.len() == clips * frames * samples_per_frame,
                "raw audio samples extent"
            );
            for clip in 0..clips {
                audio.push((
                    values[clip * frames * samples_per_frame
                        ..(clip + 1) * frames * samples_per_frame]
                        .to_vec(),
                    mask.data()[clip * frames..(clip + 1) * frames]
                        .iter()
                        .map(|v| *v != 0)
                        .collect(),
                ));
            }
        }
        Ok(Self {
            ids: ids
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| u32::from_le_bytes(*v))
                .collect(),
            modalities: modalities.data().to_vec(),
            pixels: if grids.is_empty() {
                Vec::new()
            } else {
                floats("pixels")?
            },
            grids,
            audio,
        })
    }

    pub(in crate::backend::cuda) fn clips(&self) -> Vec<crate::media::vision_input::AudioClip<'_>> {
        self.audio
            .iter()
            .map(|(features, mask)| crate::media::vision_input::AudioClip { features, mask })
            .collect()
    }

    pub(in crate::backend::cuda) fn input<'a>(
        &'a self,
        end: usize,
        audio: &'a [crate::media::vision_input::AudioClip<'a>],
    ) -> crate::media::vision_input::MultimodalInput<'a> {
        crate::media::vision_input::MultimodalInput {
            input_ids: &self.ids[..end],
            modality_ids: &self.modalities[..end],
            pixel_values: &self.pixels,
            grids: &self.grids,
            audio,
        }
    }
}

#[cfg(feature = "cuda")]
fn media_component_distance(
    fixtures: &std::path::Path,
    frozen: &serde_json::Value,
    name: &str,
    form: &str,
    quantity: &str,
    actual: &[f32],
) -> Result<usize> {
    let oracle = load_reference(&fixtures.join(format!(
        "components/oracle/{name}-{form}-{quantity}.safetensors"
    )))?;
    let pass = vision_distance(
        actual,
        &reference(&oracle, "value")?.as_f32(),
        &frozen["components"][name][form][quantity],
    )?;
    println!(
        "{} media_component {name}/{form}/{quantity}",
        if pass { "PASS" } else { "DEFECT" }
    );
    Ok(usize::from(!pass))
}

#[cfg(feature = "cuda")]
fn large_media_components(
    engine: &mut crate::backend::cuda::engine::Engine,
    fixtures: &std::path::Path,
    metadata: &serde_json::Value,
    frozen: &serde_json::Value,
    inputs: &BTreeMap<String, LargeMediaInput>,
) -> Result<usize> {
    let width = 5376;
    let window = 1024;
    let pair = inputs
        .get("pair")
        .context("prefix pair reservation missing")?;
    let clips = pair.clips();
    engine.gemma_media_prefix_scope(&pair.input(pair.ids.len(), &clips))?;
    let mut defects = 0;
    let mut features = BTreeMap::new();
    for (name, input) in inputs {
        let cell = &metadata[name];
        let clips = input.clips();
        for form in ["bucketed", "decode"] {
            let fixed = load_reference(&fixtures.join(format!(
                "components/fixed/prefix/{name}-{form}-input.safetensors"
            )))?;
            let fixed = reference_bf16(&fixed, "hidden")?;
            let prefix = if form == "decode" {
                input.ids.len() - 16
            } else {
                input.ids.len()
            };
            let mut eager_layers = Vec::<Vec<f32>>::new();
            let mut eager_state = None;
            for graph in [false, true] {
                if graph && form == "bucketed" {
                    continue;
                }
                engine.reset()?;
                let mut trace = crate::format::trace::Trace::all_layers();
                engine.gemma_media_prefix_probe(
                    &input.input(prefix, &clips),
                    &fixed[..prefix * width],
                    &mut trace,
                )?;
                let media = trace.values("media_features")?;
                defects +=
                    media_component_distance(fixtures, frozen, name, form, "features", &media)?;
                if form == "bucketed" {
                    features.insert(name.clone(), media);
                }
                let mut inserted = trace.values(".embed")?;
                let mut layers = (0..6)
                    .map(|layer| trace.values(&format!(".{layer}")))
                    .collect::<Result<Vec<_>>>()?;
                drop(trace);
                let before = (
                    engine.gemma_kv_rows(0, prefix.min(window))?,
                    engine.gemma_kv_rows(5, prefix)?,
                    engine.gemma_position()?,
                );
                if graph {
                    engine.capture()?;
                    let restored = before
                        == (
                            engine.gemma_kv_rows(0, prefix.min(window))?,
                            engine.gemma_kv_rows(5, prefix)?,
                            engine.gemma_position()?,
                        );
                    defects += usize::from(!restored);
                    println!("media_prefix_capture_restored {name} equal={restored}");
                }
                if form == "decode" {
                    for position in prefix..input.ids.len() {
                        let mut trace = crate::format::trace::Trace::all_layers();
                        let token = input.ids[position];
                        let hidden = &fixed[position * width..(position + 1) * width];
                        if graph {
                            engine.gemma_graph_layers_probe(token, hidden, &mut trace)?;
                        } else {
                            engine.gemma_layers_probe(&[token], hidden, 6, &mut trace)?;
                            inserted.extend(trace.values(".embed")?);
                        }
                        for (layer, values) in layers.iter_mut().enumerate() {
                            values.extend(trace.values(&format!(".{layer}"))?);
                        }
                        let expected = position + 1;
                        let actual = engine.gemma_position()?;
                        let pass = actual == (expected, expected as i32);
                        defects += usize::from(!pass);
                        println!(
                            "{} media_prefix_position {name} graph={graph} expected={expected} actual={actual:?}",
                            if pass { "PASS" } else { "DEFECT" }
                        );
                    }
                }
                if !graph {
                    defects += media_component_distance(
                        fixtures,
                        frozen,
                        name,
                        form,
                        "insertion",
                        &inserted,
                    )?;
                }
                for (layer, values) in layers.iter().enumerate() {
                    defects += media_component_distance(
                        fixtures,
                        frozen,
                        name,
                        form,
                        &format!("layer{layer}"),
                        values,
                    )?;
                }
                let state = (
                    engine.gemma_kv_rows(0, input.ids.len().min(window))?,
                    engine.gemma_kv_rows(5, input.ids.len())?,
                    engine.gemma_position()?,
                );
                if graph {
                    ensure!(eager_layers.len() == 6, "prefix eager control missing");
                    let bits = layers
                        .iter()
                        .flatten()
                        .zip(eager_layers.iter().flatten())
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    let equal = eager_state.as_ref() == Some(&state);
                    defects += usize::from(bits != 0 || !equal);
                    println!(
                        "media_prefix_graph {name} layers=6 bit_mismatches={bits} state_equal={equal}"
                    );
                } else {
                    eager_layers = layers;
                    eager_state = Some(state);
                }
            }
            let fixed = load_reference(
                &fixtures.join(format!("components/fixed/hidden/{name}-{form}.safetensors")),
            )?;
            let fixed = reference_bf16(&fixed, "hidden")?;
            let rows = fixed.len() / width;
            let calls: Vec<_> = if form == "decode" {
                (input.ids.len() - 17..input.ids.len())
                    .map(|row| row..row + 1)
                    .collect()
            } else {
                std::iter::once(0..rows).collect()
            };
            let mut norms = Vec::new();
            let mut logits = Vec::new();
            for range in calls {
                engine.reset()?;
                let mut trace = crate::format::trace::Trace::default();
                let actual = engine.gemma_final_probe(
                    &fixed[range.start * width..range.end * width],
                    Some(&mut trace),
                )?;
                norms.extend(trace.values(".norm")?);
                if form == "bucketed" {
                    let first = cell["score_first"]
                        .as_u64()
                        .context("component first score")? as usize;
                    let vocab = actual.len() / rows;
                    logits.extend_from_slice(&actual[first * vocab..input.ids.len() * vocab]);
                } else {
                    logits.extend(actual);
                }
            }
            defects += media_component_distance(fixtures, frozen, name, form, "head_norm", &norms)?;
            if name == "street" && form == "bucketed" {
                let oracle = load_reference(
                    &fixtures.join("components/oracle/street-bucketed-head_norm.safetensors"),
                )?;
                let expected = reference(&oracle, "value")?.as_f32();
                let detected = !vision_distance(
                    &vec![0.0; expected.len()],
                    &expected,
                    &frozen["components"][name][form]["head_norm"],
                )?;
                ensure!(
                    detected,
                    "Runner FAIL fresh-head norm omission control undetected"
                );
                println!(
                    "PASS fresh_head_norm_control omitted_norm_detected=true zero_sink_initialized=true"
                );
            }
            let oracle = load_reference(&fixtures.join(format!(
                "components/oracle/{name}-{form}-head_logits.safetensors"
            )))?;
            let first = if form == "decode" {
                input.ids.len() - 17
            } else {
                cell["score_first"]
                    .as_u64()
                    .context("component first score")? as usize
            };
            let (pass, line, _) = model_metrics(
                &logits,
                &reference(&oracle, "value")?.as_f32(),
                &input.ids[first..],
                &frozen["components"][name][form]["head_logits"],
            )?;
            defects += usize::from(!pass);
            println!(
                "{} media_component {name}/{form}/head_logits {line}",
                if pass { "PASS" } else { "DEFECT" }
            );
        }
    }
    let street = features.get("street").context("component street missing")?;
    let winter = features.get("winter").context("component winter missing")?;
    ensure!(
        street.len() == winter.len(),
        "component image control layout differs"
    );
    let different = street
        .iter()
        .zip(winter)
        .any(|(a, b)| a.to_bits() != b.to_bits());
    defects += usize::from(!different);
    let separate: Vec<_> = street.iter().chain(winter).copied().collect();
    let isolated = vision_distance(
        features.get("pair").context("component pair missing")?,
        &separate,
        &frozen["components"]["pair"]["bucketed"]["features"],
    )?;
    defects += usize::from(!isolated);
    println!("media_prefix_images distinct={different} pair_isolation={isolated}");
    println!(
        "{} media_components cells=5 forms=2 layers=6 defects={defects}",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    Ok(defects)
}

#[cfg(feature = "cuda")]
pub(in crate::backend::cuda) fn large_media_model_definition(
    dir: &std::path::Path,
    fixtures: &std::path::Path,
    settings: crate::backend::Settings,
    spec: &crate::model_spec::ModelSpec,
    metadata: &serde_json::Value,
    frozen: &serde_json::Value,
) -> Result<()> {
    let cells = metadata.as_object().context("large media metadata")?;
    let scoped = frozen["scope"]["prefix_layers"] == 6;
    ensure!(
        spec.hidden != 5376 || scoped,
        "31B media gate requires a six-layer plus long-cell freeze"
    );
    if scoped {
        ensure!(
            spec.hidden == 5376
                && spec.layers.len() == 60
                && frozen["scope"]["full_cells"] == serde_json::json!(["long"])
                && frozen["scope"]["head_input"] == "strict_layer59"
                && frozen["component_arms"]
                    .as_array()
                    .is_some_and(|arms| arms.len() == 6)
                && frozen["candidate_observations"] == 0,
            "invalid 31B media component scope"
        );
    }
    let capacity = 1536;
    let window = spec
        .layers
        .iter()
        .find_map(|layer| layer.sliding_window)
        .context("media window")? as usize;
    let global = spec
        .layers
        .iter()
        .position(|layer| layer.sliding_window.is_none())
        .context("media global layer")?;
    let mut inputs = BTreeMap::new();
    for (name, cell) in cells {
        inputs.insert(
            name.clone(),
            LargeMediaInput::read(
                &fixtures.join(format!("inputs/{name}-input.safetensors")),
                cell,
                640,
            )?,
        );
    }
    let mut reservation = LargeMediaInput {
        ids: Vec::new(),
        modalities: Vec::new(),
        pixels: Vec::new(),
        grids: Vec::new(),
        audio: Vec::new(),
    };
    for name in ["pair", "wide", "audio_pair"] {
        if let Some(input) = inputs.get(name) {
            reservation.ids.extend_from_slice(&input.ids);
            reservation.modalities.extend_from_slice(&input.modalities);
            reservation.pixels.extend_from_slice(&input.pixels);
            reservation.grids.extend_from_slice(&input.grids);
            reservation.audio.extend(input.audio.iter().cloned());
        }
    }
    let clips = reservation.clips();
    let mut engine = crate::backend::cuda::engine::Engine::load_multimodal(
        dir,
        0,
        capacity,
        Some(capacity),
        settings.clone(),
        &reservation.input(reservation.ids.len(), &clips),
    )?;
    println!(
        "GEMMA4_MEDIA_PLACEMENT {}",
        serde_json::to_string(
            engine
                .dense_placement()
                .context("media dense placement missing")?
        )?
    );
    let mut defects = if scoped {
        let defects = large_media_components(&mut engine, fixtures, metadata, frozen, &inputs)?;
        drop(engine);
        engine = crate::backend::cuda::engine::Engine::load_multimodal(
            dir,
            0,
            capacity,
            Some(capacity),
            settings.clone(),
            &reservation.input(reservation.ids.len(), &clips),
        )?;
        defects
    } else {
        0
    };
    let mut features = BTreeMap::new();
    for (name, input) in &inputs {
        if scoped && name != "long" {
            continue;
        }
        let audio = input.clips();
        let cell = &metadata[name];
        let bounds = &frozen["cells"][name];
        let oracle = load_reference(&fixtures.join(format!("oracle/{name}-packed.safetensors")))?;
        let first = usize::try_from(cell["score_first"].as_u64().context("media score first")?)?;
        let identities: Vec<_> = input
            .ids
            .iter()
            .zip(&input.modalities)
            .map(|(id, modality)| if matches!(modality, 1 | 3) { 0 } else { *id })
            .collect();
        engine.reset()?;
        let mut trace = crate::format::trace::Trace::default();
        engine.gemma_vision_trace(
            &input.input(input.ids.len(), &audio),
            &identities,
            &mut trace,
            scoped,
        )?;
        for (key, (_, expected)) in &oracle {
            if key != "logits" {
                let actual = trace.values(if key == "features" {
                    "media_features"
                } else {
                    key
                })?;
                let pass = vision_distance(&actual, &expected.as_f32(), &bounds[key])?;
                defects += usize::from(!pass);
                println!(
                    "{} media_stage {name} {key}",
                    if pass { "PASS" } else { "DEFECT" }
                );
                if key == "features" {
                    features.insert(name.clone(), actual);
                }
            }
        }
        let mut actual = Vec::new();
        for row in first..input.ids.len() {
            actual.extend(engine.gemma_all_logits(row)?);
        }
        let expected = oracle["logits"].1.as_f32();
        let (pass, line, _) =
            model_metrics(&actual, &expected, &input.ids[first..], &bounds["logits"])?;
        defects += usize::from(!pass);
        println!(
            "{} media_model {name} {line}",
            if pass { "PASS" } else { "DEFECT" }
        );
        let prompt = input.ids.len() - 16;
        let score = expected.len() - 17 * spec.vocab as usize;
        let mut eager = Vec::new();
        let mut eager_state = None;
        for graph in [false, true] {
            engine.reset()?;
            engine.prefill_multimodal(&input.input(prompt, &audio), None)?;
            let before = (
                engine.gemma_hidden_state()?,
                engine.gemma_kv_rows(0, prompt.min(window))?,
                engine.gemma_kv_rows(global, prompt)?,
                engine.gemma_position()?,
            );
            if graph {
                engine.capture()?;
                let restored = (
                    engine.gemma_hidden_state()?,
                    engine.gemma_kv_rows(0, prompt.min(window))?,
                    engine.gemma_kv_rows(global, prompt)?,
                    engine.gemma_position()?,
                ) == before;
                defects += usize::from(!restored);
                println!("media_capture_restored {name} equal={restored}");
            }
            let mut output: Vec<_> = engine
                .decode_logits()?
                .into_iter()
                .map(bf16::from_f32)
                .collect();
            for &token in &input.ids[prompt..] {
                engine.set_token(token)?;
                engine.decode(graph, None)?;
                output.extend(engine.decode_logits()?.into_iter().map(bf16::from_f32));
            }
            let (pass, line, _) = model_metrics(
                &output,
                &expected[score..],
                &input.ids[prompt - 1..],
                &bounds["logits"],
            )?;
            defects += usize::from(!pass);
            println!(
                "{} media_decode {name} graph={graph} {line}",
                if pass { "PASS" } else { "DEFECT" }
            );
            let state = (
                engine.gemma_hidden_state()?,
                engine.gemma_kv_rows(0, input.ids.len().min(window))?,
                engine.gemma_kv_rows(global, input.ids.len())?,
                engine.gemma_position()?,
            );
            if graph {
                let bits = output.iter().zip(&eager).filter(|(a, b)| a != b).count();
                let equal = eager_state.as_ref() == Some(&state);
                defects += usize::from(bits != 0 || !equal);
                println!("media_graph {name} bits={bits} state_equal={equal}");
            } else {
                eager = output;
                eager_state = Some(state);
            }
        }
    }
    for (a, b) in [("street", "winter"), ("stew", "wizard")] {
        if let (Some(first), Some(second)) = (features.get(a), features.get(b)) {
            let oracle = load_reference(&fixtures.join(format!("oracle/{b}-packed.safetensors")))?;
            let expected = oracle["features"].1.as_f32();
            let common = first.len().min(second.len());
            let detected = !vision_distance(
                &first[..common],
                &expected[..common],
                &frozen["cells"][b]["features"],
            )?;
            defects += usize::from(!detected);
            println!("media_negative_control {a}/{b} detected={detected}");
        }
    }
    if !scoped {
        let mut separate = features.get("street").context("street features")?.clone();
        separate.extend_from_slice(features.get("winter").context("winter features")?);
        let isolated = vision_distance(
            features.get("pair").context("pair features")?,
            &separate,
            &frozen["cells"]["pair"]["features"],
        )?;
        defects += usize::from(!isolated);
        println!("media_pair_isolation pass={isolated}");
    }
    drop(engine);
    let mut engine = crate::backend::cuda::engine::Engine::load_multimodal(
        dir,
        0,
        capacity,
        Some(512),
        settings,
        &reservation.input(reservation.ids.len(), &clips),
    )?;
    for name in ["long", "pair"] {
        if scoped && name != "long" {
            continue;
        }
        let input = inputs.get(name).context("chunked media input missing")?;
        let audio = input.clips();
        engine.reset()?;
        engine.prefill_multimodal(&input.input(input.ids.len(), &audio), None)?;
        let actual = engine.decode_logits()?;
        let oracle = load_reference(&fixtures.join(format!("oracle/{name}-packed.safetensors")))?;
        let expected = oracle["logits"].1.as_f32();
        let pass = vision_distance(
            &actual,
            &expected[expected.len() - spec.vocab as usize..],
            &frozen["cells"][name]["logits"],
        )?;
        defects += usize::from(!pass);
        println!("media_chunk_control {name} chunk=512 final_logits_pass={pass}");
    }
    println!(
        "{} large_media_model_definition cells={} defects={defects}",
        if defects == 0 { "PASS" } else { "DEFECT" },
        if scoped { 1 } else { cells.len() }
    );
    ensure!(defects == 0, "large media candidate defects={defects}");
    Ok(())
}
