#[test]
#[ignore = "requires Gemma image references, frozen limits, published weights and a GPU window"]
fn image_model_definition_and_graph_gpu() -> Result<()> {
    use crate::vision_input::{ImageGrid, MultimodalInput};
    let dir = std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let fixtures = std::path::PathBuf::from(
        std::env::var_os("FF_GEMMA4_FIXTURES").context("FF_GEMMA4_FIXTURES missing")?,
    );
    let frozen: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures.join("FROZEN.json"))?)?;
    ensure!(frozen["status"] == "FROZEN", "vision limits are not frozen");
    let review: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures.join("MEDIA_REVIEW.json"))?)?;
    ensure!(review["accepted"] == true, "media review missing");
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures.join("inputs/INPUT.json"))?)?;
    let settings = crate::backend::Settings {
        tree_builder: crate::backend::TreeBuilder::Waves,
        spec_budget: crate::backend::SpecBudget::Chain,
        spec_graph: true,
        draft_model: None,
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::kv::KvFormat::Bf16,
        runtime_dir: Some(std::path::PathBuf::from(
            std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("runtime directory missing")?,
        )),
    };
    let spec = crate::model_spec::ModelSpec::read(&dir)?;
    if spec.per_layer_input.is_none() {
        #[cfg(feature = "cuda")]
        return large_media_model_definition(&dir, &fixtures, settings, &spec, &metadata, &frozen);
        #[cfg(feature = "rocm")]
        anyhow::bail!("large Gemma media gate requires CUDA");
    }
    let image_token = spec
        .vision
        .as_ref()
        .context("vision config missing")?
        .image_token;
    let mut defects = 0usize;
    let mut street_features = None;
    let mut street_input = None;
    for name in ["street", "winter", "wide", "long"] {
        let cell = &metadata[name];
        let bounds = &frozen["cells"][name];
        let bytes = std::fs::read(fixtures.join(format!("inputs/{name}-input.safetensors")))?;
        let data = SafeTensors::deserialize(&bytes)?;
        let ids_view = data.tensor("ids")?;
        let ids: Vec<_> = ids_view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| u32::from_le_bytes(*v))
            .collect();
        let modality_view = data.tensor("modalities")?;
        let pixels_view = data.tensor("pixels")?;
        ensure!(
            ids_view.dtype() == safetensors::Dtype::I32
                && modality_view.dtype() == safetensors::Dtype::U8
                && pixels_view.dtype() == safetensors::Dtype::F32,
            "image input dtype mismatch"
        );
        let pixels: Vec<_> = pixels_view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect();
        let grids = [ImageGrid {
            t: 1,
            h: u32::try_from(cell["grid_xy"][1].as_u64().context("grid h")?)?,
            w: u32::try_from(cell["grid_xy"][0].as_u64().context("grid w")?)?,
        }];
        let input = MultimodalInput {
            audio: &[],
            input_ids: &ids,
            modality_ids: modality_view.data(),
            pixel_values: &pixels,
            grids: &grids,
        };
        let mut engine = super::engine::Engine::load_multimodal(
            &dir,
            0,
            896,
            Some(896),
            settings.clone(),
            &input,
        )?;
        let identities: Vec<_> = ids
            .iter()
            .map(|&id| if id == image_token { 0 } else { id })
            .collect();
        let oracle = load_reference(&fixtures.join(format!("oracle/{name}-packed.safetensors")))?;
        let first = usize::try_from(cell["score_first"].as_u64().context("score first")?)?;
        engine.reset()?;
        let mut trace = crate::trace::Trace::default();
        engine.gemma_vision_trace(&input, &identities, &mut trace, false)?;
        let features = trace.values("image_features")?;
        let feature_pass = vision_distance(
            &features,
            &oracle["features"].1.as_f32(),
            &bounds["features"],
        )?;
        defects += usize::from(!feature_pass);
        let combined = trace.values(".debug.ple_identity")?;
        let ple = combined
            .get(..ids.len() * 256)
            .context("layer-major PLE trace is shorter than layer zero")?;
        let ple_pass = vision_distance(ple, &oracle["ple"].1.as_f32(), &bounds["ple"])?;
        defects += usize::from(!ple_pass);
        let mut actual = Vec::new();
        for row in first..ids.len() {
            actual.extend(engine.gemma_all_logits(row)?);
        }
        let (pass, metrics, _) = model_metrics(
            &actual,
            &oracle["logits"].1.as_f32(),
            &ids[first..],
            &bounds["logits"],
        )?;
        defects += usize::from(!pass);
        println!(
            "{} image_model {name} features={feature_pass} ple={ple_pass} {metrics}",
            if pass && feature_pass && ple_pass {
                "PASS"
            } else {
                "DEFECT"
            }
        );
        if name == "street" {
            street_features = Some(features.clone());
            street_input = Some((
                ids.clone(),
                modality_view.data().to_vec(),
                pixels.clone(),
                grids[0],
            ));
            engine.reset()?;
            let mut wrong = crate::trace::Trace::default();
            engine.gemma_vision_trace(&input, &ids, &mut wrong, false)?;
            let wrong_combined = wrong.values(".debug.ple_identity")?;
            let wrong_ple = wrong_combined
                .get(..ids.len() * 256)
                .context("control PLE trace is shorter than layer zero")?;
            let detected = !vision_distance(wrong_ple, &oracle["ple"].1.as_f32(), &bounds["ple"])?;
            defects += usize::from(!detected);
            let text_differences = ids
                .iter()
                .enumerate()
                .filter(|(_, id)| **id != image_token)
                .filter(|(row, _)| ple[row * 256..][..256] != wrong_ple[row * 256..][..256])
                .count();
            defects += usize::from(text_differences != 0);
            println!(
                "image_identity_control detected={detected} text_row_differences={text_differences}"
            );
        }
        if name == "winter" {
            let detected = !vision_distance(
                street_features
                    .as_ref()
                    .context("street features missing")?,
                &oracle["features"].1.as_f32(),
                &bounds["features"],
            )?;
            defects += usize::from(!detected);
            println!("two_media_control detected={detected}");
        }
        if name == "wide" {
            let previous = street_input.as_ref().context("street input missing")?;
            let mut mixed_ids = previous.0.clone();
            mixed_ids.extend_from_slice(&ids);
            let mut mixed_modalities = previous.1.clone();
            mixed_modalities.extend_from_slice(modality_view.data());
            let mut mixed_pixels = previous.2.clone();
            mixed_pixels.extend_from_slice(&pixels);
            let mixed_grids = [previous.3, grids[0]];
            let mixed_input = MultimodalInput {
                audio: &[],
                input_ids: &mixed_ids,
                modality_ids: &mixed_modalities,
                pixel_values: &mixed_pixels,
                grids: &mixed_grids,
            };
            let mixed_identities: Vec<_> = mixed_ids
                .iter()
                .map(|&id| if id == image_token { 0 } else { id })
                .collect();
            engine.reset()?;
            let calls = engine.gemma_encoder_calls()?;
            let rejected = engine.prefill_multimodal(&mixed_input, None).is_err();
            ensure!(
                rejected && engine.gemma_encoder_calls()? == calls,
                "larger media request was not rejected before encoding"
            );
            println!(
                "media_reservation_control larger_request_rejected=true encoder_calls_unchanged=true"
            );
            drop(engine);
            engine = super::engine::Engine::load_multimodal(
                &dir,
                0,
                896,
                Some(896),
                settings.clone(),
                &mixed_input,
            )?;
            let mut mixed_trace = crate::trace::Trace::default();
            engine.gemma_vision_trace(&mixed_input, &mixed_identities, &mut mixed_trace, false)?;
            let actual = mixed_trace.values("image_features")?;
            let mut expected = street_features
                .as_ref()
                .context("street features missing")?
                .clone();
            expected.extend_from_slice(&features);
            ensure!(
                actual.len() == expected.len() && actual.iter().all(|v| v.is_finite()),
                "Runner FAIL mixed-image feature extent or finiteness"
            );
            let differences = actual
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            defects += usize::from(differences != 0);
            println!(
                "mixed_image_batch_invariance images=2 grids=48x48,42x60 bit_mismatches={differences}"
            );
        }
        if name == "long" {
            continue;
        }
        let prompt = first + 1;
        let prompt_input = MultimodalInput {
            audio: &[],
            input_ids: &ids[..prompt],
            modality_ids: &modality_view.data()[..prompt],
            pixel_values: &pixels,
            grids: &grids,
        };
        let mut eager = Vec::new();
        for graph in [false, true] {
            engine.reset()?;
            engine.prefill_multimodal(&prompt_input, None)?;
            let mut output: Vec<_> = engine
                .decode_logits()?
                .into_iter()
                .map(bf16::from_f32)
                .collect();
            if graph {
                engine.capture()?;
            }
            for &token in &ids[prompt..] {
                engine.set_token(token)?;
                engine.decode(graph, None)?;
                output.extend(engine.decode_logits()?.into_iter().map(bf16::from_f32));
            }
            let (pass, metrics, _) = model_metrics(
                &output,
                &oracle["logits"].1.as_f32(),
                &ids[first..],
                &bounds["logits"],
            )?;
            defects += usize::from(!pass);
            println!(
                "{} image_decode {name} graph={graph} {metrics}",
                if pass { "PASS" } else { "DEFECT" }
            );
            if graph {
                let differences = output.iter().zip(&eager).filter(|(a, b)| a != b).count();
                defects += usize::from(differences != 0);
                println!("image_graph {name} bit_mismatches={differences}");
            } else {
                eager = output;
            }
        }
    }
    println!(
        "{} image_model_definition_and_graph_gpu cells=4 defects={defects}",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "Gemma image candidate defects={defects}");
    Ok(())
}

#[test]
#[ignore = "requires accepted audio media review, frozen model references, published weights and a GPU window"]
fn audio_model_definition_and_graph_gpu() -> Result<()> {
    use crate::vision_input::{AudioClip, MultimodalInput};
    let dir = std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("model missing")?);
    let fixtures = std::path::PathBuf::from(
        std::env::var_os("FF_GEMMA4_FIXTURES").context("fixtures missing")?,
    );
    let frozen: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures.join("FROZEN.json"))?)?;
    let review: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures.join("MEDIA_REVIEW.json"))?)?;
    ensure!(
        frozen["status"] == "FROZEN"
            && frozen["candidate_observations"] == 0
            && review["accepted"] == true,
        "audio freeze or human review missing"
    );
    let metadata: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures.join("inputs/INPUT.json"))?)?;
    let settings = crate::backend::Settings {
        tree_builder: crate::backend::TreeBuilder::Waves,
        spec_budget: crate::backend::SpecBudget::Chain,
        spec_graph: true,
        draft_model: None,
        prefix_cache: false,
        kv_format: crate::kv::KvFormat::Bf16,
        device_budget_gib: None,
        runtime_dir: Some(std::path::PathBuf::from(
            std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("runtime missing")?,
        )),
    };
    let spec = crate::model_spec::ModelSpec::read(&dir)?;
    let audio_token = spec
        .audio
        .as_ref()
        .context("audio config missing")?
        .tokens()[0];
    let mut defects = 0;
    let mut singles = Vec::new();
    let mut stew = None;
    for name in ["stew", "wizard", "pair", "long"] {
        let cell = &metadata[name];
        let bounds = &frozen["cells"][name];
        let bytes = std::fs::read(fixtures.join(format!("inputs/{name}-input.safetensors")))?;
        let data = SafeTensors::deserialize(&bytes)?;
        let ids_view = data.tensor("ids")?;
        let modalities = data.tensor("modalities")?;
        let features = data.tensor("audio_features")?;
        let mask = data.tensor("audio_mask")?;
        ensure!(
            ids_view.dtype() == safetensors::Dtype::I32
                && modalities.dtype() == safetensors::Dtype::U8
                && features.dtype() == safetensors::Dtype::F32
                && mask.dtype() == safetensors::Dtype::BOOL,
            "audio fixture dtype mismatch"
        );
        let ids = ids_view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| u32::from_le_bytes(*v))
            .collect::<Vec<_>>();
        let values = features
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect::<Vec<_>>();
        let valid = mask.data().iter().map(|v| *v != 0).collect::<Vec<_>>();
        let frames = features.shape()[1];
        let clips = values
            .chunks_exact(frames * 128)
            .zip(valid.chunks_exact(frames))
            .map(|(features, mask)| AudioClip { features, mask })
            .collect::<Vec<_>>();
        let input = MultimodalInput {
            input_ids: &ids,
            modality_ids: modalities.data(),
            pixel_values: &[],
            grids: &[],
            audio: &clips,
        };
        let mut engine = super::engine::Engine::load_multimodal(
            &dir,
            0,
            1536,
            Some(1536),
            settings.clone(),
            &input,
        )?;
        let identities = ids
            .iter()
            .map(|&id| if id == audio_token { 0 } else { id })
            .collect::<Vec<_>>();
        let oracle = load_reference(&fixtures.join(format!("oracle/{name}-packed.safetensors")))?;
        let first = cell["score_first"].as_u64().context("score first")? as usize;
        engine.reset()?;
        let mut trace = crate::trace::Trace::default();
        engine.gemma_vision_trace(&input, &identities, &mut trace, false)?;
        for (stage, width, frequency, stride) in [
            ("subsample0", 128usize, 64, 2),
            ("subsample1", 32, 32, 4),
            ("layer0", 1024, 1, 4),
            ("tower", 1536, 1, 4),
            ("features", spec.hidden as usize, 1, 4),
        ] {
            let mut actual = Vec::new();
            for (index, clip) in clips.iter().enumerate() {
                let raw = trace.values(&format!("audio.{index}.{stage}"))?;
                let row_width = width * frequency;
                ensure!(
                    raw.len().is_multiple_of(row_width)
                        && raw.len() <= clip.mask.len().div_ceil(stride) * row_width,
                    "audio stage extent mismatch"
                );
                for (row, &keep) in clip.mask.iter().step_by(stride).enumerate() {
                    if keep {
                        actual.extend_from_slice(
                            raw.get(row * row_width..(row + 1) * row_width)
                                .context("audio stage omitted a valid row")?,
                        );
                    }
                }
            }
            let pass = vision_distance(&actual, &oracle[stage].1.as_f32(), &bounds[stage])?;
            defects += usize::from(!pass);
            println!(
                "{} audio_stage {name} {stage}",
                if pass { "PASS" } else { "DEFECT" }
            );
            if stage == "features" {
                if name == "stew" || name == "wizard" {
                    singles.push(actual.clone());
                }
                if name == "pair" {
                    let expected = singles.iter().flatten().copied().collect::<Vec<_>>();
                    let mismatch = actual
                        .iter()
                        .zip(&expected)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    defects += usize::from(actual.len() != expected.len() || mismatch != 0);
                    println!("audio_clip_isolation bit_mismatches={mismatch}");
                }
            }
        }
        let combined = trace.values(".debug.ple_identity")?;
        let ple = combined.get(..ids.len() * 256).context("PLE extent")?;
        let ple_pass = vision_distance(ple, &oracle["ple"].1.as_f32(), &bounds["ple"])?;
        defects += usize::from(!ple_pass);
        let mut actual = Vec::new();
        for row in first..ids.len() {
            actual.extend(engine.gemma_all_logits(row)?);
        }
        trace.add(
            "scored_logits".into(),
            vec![ids.len() - first, actual.len() / (ids.len() - first)],
            actual.iter().map(|value| value.to_f32()).collect(),
        )?;
        if name == "stew" {
            let h = spec.hidden as usize;
            let full_rows =
                super::engine::bucketed_prefill_rows(u32::try_from(ids.len())?, 1536)? as usize;
            let normalized = trace.values(".debug.norm1")?;
            let mut x = normalized[..ids.len() * h]
                .iter()
                .copied()
                .map(bf16::from_f32)
                .collect::<Vec<_>>();
            x.resize(full_rows * h, bf16::ZERO);
            let full = engine.gemma_linear_probe("self_attn.q_proj.weight", &x)?;
            for (key, rows) in [("q_chunk128", 128), ("q_chunk10", 10)] {
                let chunk = engine.gemma_linear_probe("self_attn.q_proj.weight", &x[..rows * h])?;
                let mismatch = full.iter().zip(&chunk).filter(|(a, b)| a != b).count();
                println!(
                    "audio_text_linear_shapes full_rows={full_rows} chunk_rows={rows} bit_mismatches={mismatch}"
                );
                trace.add(
                    key.into(),
                    vec![rows, chunk.len() / rows],
                    chunk.into_iter().map(bf16::to_f32).collect(),
                )?;
            }
            trace.add(
                "q_full".into(),
                vec![full_rows, full.len() / full_rows],
                full.into_iter().map(bf16::to_f32).collect(),
            )?;
            #[cfg(feature = "cuda")]
            {
                let receipt = engine.gemma_linear_plan_receipt()?;
                let plans = receipt["lt"]
                    .as_array()
                    .context("linear plans missing")?
                    .iter()
                    .filter(|plan| {
                        plan["input"].as_u64() == Some(h as u64)
                            && plan["output"].as_u64() == Some(u64::from(spec.q_width))
                            && [full_rows as u64, 128, 10]
                                .contains(&plan["rows"].as_u64().unwrap_or(0))
                    })
                    .collect::<Vec<_>>();
                println!("audio_text_linear_plans {}", serde_json::to_string(&plans)?);
            }
        }
        let diagnostics = settings.runtime_dir.as_ref().context("runtime missing")?;
        std::fs::create_dir_all(diagnostics)?;
        trace.save(&diagnostics.join(format!("{name}-native.safetensors")))?;
        let (pass, metrics, _) = model_metrics(
            &actual,
            &oracle["logits"].1.as_f32(),
            &ids[first..],
            &bounds["logits"],
        )?;
        defects += usize::from(!pass);
        println!(
            "{} audio_model {name} ple={ple_pass} {metrics}",
            if pass && ple_pass { "PASS" } else { "DEFECT" }
        );
        if name == "stew" {
            engine.reset()?;
            let mut wrong = crate::trace::Trace::default();
            engine.gemma_vision_trace(&input, &ids, &mut wrong, false)?;
            let wrong = wrong.values(".debug.ple_identity")?;
            let wrong = &wrong[..ids.len() * 256];
            let detected = !vision_distance(wrong, &oracle["ple"].1.as_f32(), &bounds["ple"])?;
            let text_changed = ids
                .iter()
                .enumerate()
                .filter(|(_, id)| **id != audio_token)
                .filter(|(row, _)| ple[row * 256..][..256] != wrong[row * 256..][..256])
                .count();
            defects += usize::from(!detected || text_changed != 0);
            println!("audio_identity_control detected={detected} text_rows_changed={text_changed}");
            stew = Some((
                ids.clone(),
                modalities.data().to_vec(),
                values.clone(),
                valid.clone(),
            ));
            let image_bytes = std::fs::read(fixtures.join("inputs/image-input.safetensors"))?;
            let image = SafeTensors::deserialize(&image_bytes)?;
            let vision = spec.vision.as_ref().context("vision config")?;
            let image_ids = image
                .tensor("ids")?
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| u32::from_le_bytes(*v))
                .collect::<Vec<_>>();
            let image_end = image_ids
                .iter()
                .position(|&id| id == vision.end_token)
                .context("image marker")?
                + 1;
            let image_modalities = image.tensor("modalities")?;
            let pixels = image
                .tensor("pixels")?
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| f32::from_le_bytes(*v))
                .collect::<Vec<_>>();
            let positions = image.tensor("positions")?;
            let xy = positions
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|v| i32::from_le_bytes(*v))
                .collect::<Vec<_>>();
            let grids = [crate::vision_input::ImageGrid {
                t: 1,
                h: (xy.iter().skip(1).step_by(2).max().context("image height")? + 1) as u32,
                w: (xy.iter().step_by(2).max().context("image width")? + 1) as u32,
            }];
            let image_input = MultimodalInput {
                input_ids: &image_ids[..image_end],
                modality_ids: &image_modalities.data()[..image_end],
                pixel_values: &pixels,
                grids: &grids,
                audio: &[],
            };
            let image_identities = image_input
                .input_ids
                .iter()
                .map(|&id| if id == vision.image_token { 0 } else { id })
                .collect::<Vec<_>>();
            drop(engine);
            engine = super::engine::Engine::load_multimodal(
                &dir,
                0,
                1536,
                Some(1536),
                settings.clone(),
                &image_input,
            )?;
            let mut image_trace = crate::trace::Trace::default();
            engine.gemma_vision_trace(&image_input, &image_identities, &mut image_trace, false)?;
            let mut mixed_ids = ids[..first + 1].to_vec();
            mixed_ids.extend_from_slice(image_input.input_ids);
            let mut mixed_modalities = modalities.data()[..first + 1].to_vec();
            mixed_modalities.extend_from_slice(image_input.modality_ids);
            let mixed = MultimodalInput {
                input_ids: &mixed_ids,
                modality_ids: &mixed_modalities,
                pixel_values: &pixels,
                grids: &grids,
                audio: &clips,
            };
            let mixed_identities = mixed_ids
                .iter()
                .map(|&id| {
                    if id == vision.image_token || id == audio_token {
                        0
                    } else {
                        id
                    }
                })
                .collect::<Vec<_>>();
            drop(engine);
            engine = super::engine::Engine::load_multimodal(
                &dir,
                0,
                1536,
                Some(1536),
                settings.clone(),
                &mixed,
            )?;
            let mut mixed_trace = crate::trace::Trace::default();
            engine.gemma_vision_trace(&mixed, &mixed_identities, &mut mixed_trace, false)?;
            let mut expected = singles[0].clone();
            expected.extend(image_trace.values("media_features")?);
            let actual = mixed_trace.values("media_features")?;
            let mismatches = actual
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            defects += usize::from(actual.len() != expected.len() || mismatches != 0);
            println!(
                "mixed_image_audio_splice bit_mismatches={mismatches} encoder_calls={:?}",
                engine.gemma_encoder_calls()?
            );
        }
        if name == "long" {
            continue;
        }
        let prompt = first + 1;
        let prompt_input = MultimodalInput {
            input_ids: &ids[..prompt],
            modality_ids: &modalities.data()[..prompt],
            pixel_values: &[],
            grids: &[],
            audio: &clips,
        };
        let mut eager = Vec::new();
        let mut eager_kv = None;
        for graph in [false, true] {
            engine.reset()?;
            engine.prefill_multimodal(&prompt_input, None)?;
            let mut output = engine
                .decode_logits()?
                .into_iter()
                .map(bf16::from_f32)
                .collect::<Vec<_>>();
            if graph {
                engine.capture()?;
            }
            for &token in &ids[prompt..] {
                engine.set_token(token)?;
                engine.decode(graph, None)?;
                output.extend(engine.decode_logits()?.into_iter().map(bf16::from_f32));
            }
            let calls = engine.gemma_encoder_calls()?;
            let kv = (
                engine.gemma_kv_rows(0, ids.len())?,
                engine.gemma_kv_rows(4, ids.len())?,
            );
            defects += usize::from(calls != (0, clips.len()));
            let (pass, metrics, _) = model_metrics(
                &output,
                &oracle["logits"].1.as_f32(),
                &ids[first..],
                &bounds["logits"],
            )?;
            defects += usize::from(!pass);
            println!(
                "{} audio_decode {name} graph={graph} encoder_calls={calls:?} {metrics}",
                if pass { "PASS" } else { "DEFECT" }
            );
            if graph {
                let differences = output.iter().zip(&eager).filter(|(a, b)| a != b).count();
                defects += usize::from(differences != 0);
                println!("audio_graph {name} bit_mismatches={differences}");
                let state_equal = eager_kv.as_ref() == Some(&kv);
                defects += usize::from(!state_equal);
                println!("audio_graph_state {name} kv_equal={state_equal}");
            } else {
                eager = output;
                eager_kv = Some(kv);
            }
        }
    }
    ensure!(singles.len() == 2, "two audio controls missing");
    let changed = singles[0]
        .iter()
        .zip(&singles[1])
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    defects += usize::from(changed == 0);
    println!("audio_two_media changed_prefix_elements={changed}");
    let (ids, modalities, values, valid) = stew.context("stew chunk fixture")?;
    let clips = [AudioClip {
        features: &values,
        mask: &valid,
    }];
    let first = metadata["stew"]["score_first"]
        .as_u64()
        .context("score first")? as usize;
    let input = MultimodalInput {
        input_ids: &ids[..first + 1],
        modality_ids: &modalities[..first + 1],
        pixel_values: &[],
        grids: &[],
        audio: &clips,
    };
    let mut engine =
        super::engine::Engine::load_multimodal(&dir, 0, 1536, Some(128), settings, &input)?;
    engine.prefill_multimodal(&input, None)?;
    let mut output = engine
        .decode_logits()?
        .into_iter()
        .map(bf16::from_f32)
        .collect::<Vec<_>>();
    for &token in &ids[first + 1..] {
        engine.set_token(token)?;
        engine.decode(false, None)?;
        output.extend(engine.decode_logits()?.into_iter().map(bf16::from_f32));
    }
    let oracle = load_reference(&fixtures.join("oracle/stew-packed.safetensors"))?;
    let (pass, metrics, _) = model_metrics(
        &output,
        &oracle["logits"].1.as_f32(),
        &ids[first..],
        &frozen["cells"]["stew"]["logits"],
    )?;
    let calls = engine.gemma_encoder_calls()?;
    defects += usize::from(!pass || calls != (0, 1));
    println!(
        "{} audio_chunk_splice chunk=128 encoder_calls={calls:?} {metrics}",
        if pass { "PASS" } else { "DEFECT" }
    );
    println!(
        "{} audio_model_definition_and_graph_gpu cells=4 defects={defects}",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "audio candidate defects={defects}");
    Ok(())
}

fn checkpoint_tensor(dir: &std::path::Path, name: &str) -> Result<Vec<bf16>> {
    let mapped = crate::checkpoint::MappedCheckpoint::open(dir)?;
    let shard = mapped
        .index
        .weight_map
        .get(name)
        .context("checkpoint tensor is absent")?;
    mapped.typed_headers()?;
    let view = mapped.tensor_in_shard(shard, name)?;
    let mut bytes = vec![0u8; view.data().len()];
    mapped.read_mapped_range(shard, view.data(), &mut bytes)?;
    ensure!(
        view.dtype() == safetensors::Dtype::BF16,
        "{name} is not BF16"
    );
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16::from_le_bytes(*b))
        .collect())
}

#[cfg(feature = "cuda")]
fn no_ple_exit_control(
    engine: &mut super::engine::Engine,
    dir: &std::path::Path,
    hidden: usize,
) -> Result<usize> {
    let mut defects = 0;
    let post = checkpoint_tensor(
        dir,
        "model.language_model.layers.0.post_feedforward_layernorm.weight",
    )?;
    let next = checkpoint_tensor(dir, "model.language_model.layers.1.input_layernorm.weight")?;
    let scale = checkpoint_tensor(dir, "model.language_model.layers.0.layer_scalar")?[0].to_f32();
    ensure!(
        scale != 1.0,
        "layer-exit scalar control is not discriminating"
    );
    for rows in [1, 17] {
        engine.reset()?;
        let x: Vec<_> = (0..rows * hidden)
            .map(|i| bf16::from_f32(((i * 37 % 1009) as f32 - 504.0) / 256.0))
            .collect();
        let branch: Vec<_> = (0..rows * hidden)
            .map(|i| bf16::from_f32(((i * 71 % 997) as f32 - 498.0) / 128.0))
            .collect();
        let normalized: Vec<_> = branch
            .chunks(hidden)
            .flat_map(|row| rms_f32(&row.iter().map(|v| v.to_f32()).collect::<Vec<_>>(), &post))
            .collect();
        let unscaled: Vec<_> = x
            .iter()
            .zip(&normalized)
            .map(|(x, b)| bf16::from_f32(x.to_f32() + b.to_f32()))
            .collect();
        let expected_x: Vec<_> = unscaled
            .iter()
            .map(|v| bf16::from_f32(v.to_f32() * scale))
            .collect();
        let expected_n: Vec<_> = expected_x
            .chunks(hidden)
            .flat_map(|row| rms_f32(&row.iter().map(|v| v.to_f32()).collect::<Vec<_>>(), &next))
            .collect();
        let floor_x: Vec<_> = x
            .iter()
            .map(|v| 2.0 * scale.abs() * bf16_ulp(v.to_f32()))
            .collect();
        let floor_n: Vec<_> = expected_x
            .chunks(hidden)
            .zip(floor_x.chunks(hidden))
            .zip(expected_n.chunks(hidden))
            .flat_map(|((row, floor), norm)| {
                let mean = row.iter().map(|v| v.to_f32() * v.to_f32()).sum::<f32>() / hidden as f32;
                let inv = 1.0 / (mean + 1e-6).sqrt();
                floor
                    .iter()
                    .zip(&next)
                    .zip(norm)
                    .map(|((error, weight), value)| {
                        inv * weight.to_f32().abs() * error + bf16_ulp(value.to_f32())
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let (actual_x, actual_n) = engine.gemma_exit_probe(&x, &branch)?;
        for (tag, actual, expected, floor) in [
            ("x", &actual_x, &expected_x, &floor_x),
            ("n", &actual_n, &expected_n, &floor_n),
        ] {
            let stats = Stats::with_floor(actual, expected, Some(floor))?;
            println!(
                "GEMMA4_NO_PLE_EXIT rows={rows} hidden={hidden} scalar={scale} {}",
                stats.line(tag)
            );
            defects += usize::from(!stats.passes());
        }
        let control = Stats::new(&expected_x, &unscaled)?;
        ensure!(
            control.is_detected_mutant(),
            "omitted scalar control is not discriminating"
        );
        println!("PASS no_ple_scalar_control rows={rows} hidden={hidden} omitted_scalar=detected");
    }
    engine.reset()?;
    Ok(defects)
}

#[cfg(feature = "cuda")]
fn large_model_definition(
    dir: &std::path::Path,
    settings: crate::backend::Settings,
    spec: &crate::model_spec::ModelSpec,
    data: &ReferenceFixture,
    ids: &serde_json::Value,
    frozen: &serde_json::Value,
) -> Result<()> {
    let window = spec
        .layers
        .iter()
        .find_map(|layer| layer.sliding_window)
        .context("large Gemma window missing")? as usize;
    let capacity = window + 128;
    let mut engine = super::engine::Engine::load(dir, 0, capacity, Some(window + 8), settings)?;
    let plan = engine
        .dense_placement()
        .context("large-model gate did not execute dense streaming")?;
    let disk_layers = plan
        .slots
        .iter()
        .zip(&plan.host)
        .filter(|(slot, host)| slot.is_some() && !**host)
        .count() as u64;
    println!("GEMMA4_DENSE_PLACEMENT {}", serde_json::to_string(plan)?);
    ensure!(
        plan.host_bytes > 0,
        "large-model host tier was not executed"
    );
    if spec.hidden == 5376 {
        ensure!(plan.disk_bytes > 0, "31B gate must force the disk tier");
    }
    let mut defects = no_ple_exit_control(&mut engine, dir, spec.hidden as usize)?;
    let mut wrap_eager = Vec::new();
    let mut wrap_state = None;
    let global = spec
        .layers
        .iter()
        .position(|layer| layer.sliding_window.is_none())
        .context("global layer missing")?;
    for tag in ["a", "b", "wrap", "long"] {
        let sequence: Vec<u32> = serde_json::from_value(if matches!(tag, "a" | "b") {
            ids["short"][usize::from(tag == "b")].clone()
        } else {
            ids[tag].clone()
        })?;
        for mode in ["prefill", "decode"] {
            engine.reset()?;
            let name = format!("{tag}.{mode}");
            let rows = data[&name].0[0];
            let actual = if tag == "long" && mode == "decode" {
                let mut values = Vec::new();
                for (piece, chunk) in sequence.chunks(window / 2).enumerate() {
                    engine.gemma_prefill_all(chunk)?;
                    let start = piece * (window / 2);
                    for row in 0..chunk.len() {
                        if start + row >= sequence.len() - rows {
                            values.extend(engine.gemma_all_logits(row)?);
                        }
                    }
                }
                values
            } else {
                let prefill = if mode == "prefill" {
                    sequence.len()
                } else if tag == "wrap" {
                    window
                } else {
                    0
                };
                let mut values = native_path(&mut engine, &sequence, prefill)?;
                drop(values.drain(..values.len() - rows * spec.vocab as usize));
                values
            };
            let (pass, line, _) = model_metrics(
                &actual,
                &reference(data, &name)?.as_f32(),
                &sequence[sequence.len() - rows..],
                &frozen["families"][tag],
            )?;
            println!(
                "GEMMA4_MODEL {tag} {mode} {} {line}",
                if pass { "PASS" } else { "DEFECT" }
            );
            defects += usize::from(!pass);
            if tag == "wrap" && mode == "decode" {
                wrap_eager = actual;
                wrap_state = Some((
                    engine.gemma_kv_rows(0, window)?,
                    engine.gemma_kv_rows(global, sequence.len())?,
                    engine.gemma_hidden_state()?,
                ));
            }
        }
    }
    let sequence: Vec<u32> = serde_json::from_value(ids["wrap"].clone())?;
    engine.reset()?;
    engine.gemma_prefill_all(&sequence[..window])?;
    let before = (
        engine.gemma_kv_rows(0, window)?,
        engine.gemma_kv_rows(global, window)?,
    );
    engine.capture()?;
    let restored = before
        == (
            engine.gemma_kv_rows(0, window)?,
            engine.gemma_kv_rows(global, window)?,
        );
    defects += usize::from(!restored);
    let before_ring = engine.dense_ring_counts()?;
    let mut graph = Vec::new();
    for &token in &sequence[window..] {
        engine.set_token(token)?;
        engine.decode(true, None)?;
        graph.extend(engine.decode_logits()?.into_iter().map(bf16::from_f32));
    }
    let after_ring = engine.dense_ring_counts()?;
    let decode_tokens = (sequence.len() - window) as u64;
    let claims = after_ring.0 - before_ring.0;
    let reclaims = after_ring.1 - before_ring.1;
    let ring_ok = claims == decode_tokens * disk_layers && reclaims == decode_tokens * disk_layers;
    defects += usize::from(!ring_ok);
    println!(
        "GEMMA4_DENSE_RING tokens={decode_tokens} disk_layers={disk_layers} claims={claims} reclaims={reclaims} claims_per_token={} reclaims_per_token={} exact={ring_ok}",
        claims / decode_tokens,
        reclaims / decode_tokens
    );
    let differing = graph
        .iter()
        .zip(&wrap_eager)
        .filter(|(a, b)| a != b)
        .count();
    let final_state = (
        engine.gemma_kv_rows(0, window)?,
        engine.gemma_kv_rows(global, sequence.len())?,
        engine.gemma_hidden_state()?,
    );
    let state_equal = wrap_state.as_ref() == Some(&final_state);
    defects += usize::from(differing != 0 || !state_equal);
    let (pass, line, _) = model_metrics(
        &graph,
        &reference(data, "wrap.decode")?.as_f32(),
        &sequence[window..],
        &frozen["families"]["wrap"],
    )?;
    defects += usize::from(!pass);
    println!(
        "GEMMA4_MODEL wrap graph {} {line}",
        if pass { "PASS" } else { "DEFECT" }
    );
    println!("GEMMA4_GRAPH_EAGER bits={differing} restored={restored} state_equal={state_equal}");
    println!(
        "GEMMA4_MODEL {} cells=9 defects={defects} window={window} long_targets=512 streamed_graph=true",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "large Gemma candidate defects={defects}");
    Ok(())
}

#[cfg(feature = "cuda")]
fn embedding_vector_distance(
    actual: &[f32],
    expected: &[f32],
    bounds: &serde_json::Value,
) -> Result<bool> {
    ensure!(
        actual.len() == expected.len(),
        "embedding vector shape differs"
    );
    let measured = crate::verify::metrics("gemma4.embedding_vector", actual, expected)?;
    let maximum = measured.max_abs;
    let rmse = measured.rmse;
    let cosine = 1.0 - measured.cosine;
    let pass = maximum <= bounds["output_max"].as_f64().context("vector max")?
        && rmse <= bounds["output_rmse"].as_f64().context("vector RMSE")?
        && cosine
            <= bounds["cosine_distance"]
                .as_f64()
                .context("vector cosine")?;
    println!("embedding_vector max={maximum} rmse={rmse} cosine_distance={cosine} pass={pass}");
    Ok(pass)
}

#[test]
#[ignore = "requires EmbeddingGemma-2 media fixtures, frozen thresholds and a GPU window"]
fn embedding_gemma2_media_matches_frozen_reference() -> Result<()> {
    #[cfg(not(feature = "cuda"))]
    anyhow::bail!("EmbeddingGemma-2 media gate requires CUDA");
    #[cfg(feature = "cuda")]
    {
        let dir = std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL")?);
        let fixtures = std::path::PathBuf::from(
            std::env::var_os("FF_EMBEDDING_FIXTURES").context("FF_EMBEDDING_FIXTURES")?,
        );
        let frozen: serde_json::Value =
            serde_json::from_slice(&std::fs::read(fixtures.join("FROZEN.json"))?)?;
        ensure!(frozen["status"] == "FROZEN" && frozen["candidate_observations"] == 0);
        let metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(fixtures.join("inputs/INPUT.json"))?)?;
        let settings = crate::backend::Settings {
            tree_builder: crate::backend::TreeBuilder::Waves,
            spec_budget: crate::backend::SpecBudget::Chain,
            spec_graph: false,
            draft_model: None,
            prefix_cache: false,
            kv_format: crate::kv::KvFormat::Bf16,
            device_budget_gib: None,
            runtime_dir: Some(std::path::PathBuf::from(
                std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR")?,
            )),
        };
        let images = LargeMediaInput::read(
            &fixtures.join("inputs/image_pair.safetensors"),
            &metadata["image_pair"],
            128,
        )?;
        let audio = LargeMediaInput::read(
            &fixtures.join("inputs/audio_pair.safetensors"),
            &metadata["audio_pair"],
            128,
        )?;
        let reservation = LargeMediaInput {
            ids: [images.ids.clone(), audio.ids.clone()].concat(),
            modalities: [images.modalities.clone(), audio.modalities.clone()].concat(),
            pixels: images.pixels.clone(),
            grids: images.grids.clone(),
            audio: audio.audio.clone(),
        };
        let clips = reservation.clips();
        let mut engine = super::engine::Engine::load_multimodal(
            &dir,
            0,
            1024,
            Some(1024),
            settings,
            &reservation.input(reservation.ids.len(), &clips),
        )?;
        let mut defects = 0usize;
        let mut vectors = BTreeMap::new();
        for name in [
            "street",
            "winter",
            "image_pair",
            "stew",
            "wizard",
            "audio_pair",
            "mixed",
        ] {
            let input = LargeMediaInput::read(
                &fixtures.join("inputs").join(format!("{name}.safetensors")),
                &metadata[name],
                128,
            )?;
            let oracle =
                load_reference(&fixtures.join("oracle").join(format!("{name}.safetensors")))?;
            let clips = input.clips();
            let packed = input.input(input.ids.len(), &clips);
            let mask = vec![true; input.ids.len()];
            let before = engine.gemma_encoder_calls()?;
            let mut trace = crate::trace::Trace::all_layers();
            let vector = engine.embed(&packed, &mask, Some(&mut trace))?;
            let after = engine.gemma_encoder_calls()?;
            ensure!(
                after.0 == before.0 + usize::from(!input.grids.is_empty())
                    && after.1 == before.1 + input.audio.len(),
                "media encoder call count"
            );
            let bounds = &frozen["cells"][name];
            let expected_vector = oracle["vector"].1.as_f32();
            defects += usize::from(!embedding_vector_distance(
                &vector,
                &expected_vector,
                &bounds["vector"],
            )?);
            let norm = vector
                .iter()
                .map(|&value| f64::from(value).powi(2))
                .sum::<f64>()
                .sqrt();
            ensure!((norm - 1.0).abs() <= frozen["unit_norm_limit"].as_f64().unwrap());
            for (stage, trace_name) in [
                ("spliced", "layer.embed".to_owned()),
                ("layer0", "layer.0.debug.layer_out".to_owned()),
                ("layer5", "layer.5.debug.layer_out".to_owned()),
                ("layer17", "layer.17.debug.layer_out".to_owned()),
                ("layer23", "layer.23.debug.layer_out".to_owned()),
                ("norm", "layer.norm".to_owned()),
                ("projected", "layer.projected".to_owned()),
            ] {
                let actual = trace.values(&trace_name)?;
                let pass = vision_distance(&actual, &oracle[stage].1.as_f32(), &bounds[stage])?;
                defects += usize::from(!pass);
                println!(
                    "{} embedding_media {name} {stage}",
                    if pass { "PASS" } else { "DEFECT" }
                );
            }
            let (ple_shape, ple) = &oracle["ple"];
            ensure!(ple_shape[2..] == [24, 512]);
            let rows = input.ids.len();
            let source = ple.as_f32();
            let mut expected_ple = vec![0.0; rows * 24 * 512];
            for token in 0..rows {
                for layer in 0..24 {
                    let from = (token * 24 + layer) * 512;
                    let to = (layer * rows + token) * 512;
                    expected_ple[to..to + 512].copy_from_slice(&source[from..from + 512]);
                }
            }
            let bound_ple = trace.values("layer.0.debug.ple_identity")?;
            let bound = bound_ple.len() / (24 * 512);
            let mut actual_ple = vec![0.0; rows * 24 * 512];
            for layer in 0..24 {
                for token in 0..rows {
                    let from = (layer * bound + token) * 512;
                    let to = (layer * rows + token) * 512;
                    actual_ple[to..to + 512].copy_from_slice(&bound_ple[from..from + 512]);
                }
            }
            let pass = vision_distance(&actual_ple, &expected_ple, &bounds["ple"])?;
            defects += usize::from(!pass);
            let projected = trace.values("layer.projected")?;
            let mut pooled = vec![0.0f32; 768];
            for token in 0..rows {
                for (column, value) in pooled.iter_mut().enumerate() {
                    *value += projected[token * 768 + column] / rows as f32;
                }
            }
            defects += usize::from(!embedding_vector_distance(
                &pooled,
                &oracle["pooled"].1.as_f32(),
                &bounds["pooled"],
            )?);
            if !input.grids.is_empty() {
                let mut tower = Vec::new();
                for image in 0..input.grids.len() {
                    tower.extend(trace.values(&format!("image.{image}.pool"))?);
                }
                let pass = vision_distance(&tower, &oracle["tower"].1.as_f32(), &bounds["tower"])?;
                defects += usize::from(!pass);
                if input.audio.is_empty() {
                    let pass = vision_distance(
                        &trace.values("media_features")?,
                        &oracle["features"].1.as_f32(),
                        &bounds["features"],
                    )?;
                    defects += usize::from(!pass);
                }
            }
            if !input.audio.is_empty() {
                let (mut tower, mut features) = (Vec::new(), Vec::new());
                for clip in 0..input.audio.len() {
                    tower.extend(trace.values(&format!("audio.{clip}.tower"))?);
                    features.extend(trace.values(&format!("audio.{clip}.features"))?);
                }
                for (stage, actual) in [("audio_tower", tower), ("audio_features", features)] {
                    let pass = vision_distance(&actual, &oracle[stage].1.as_f32(), &bounds[stage])?;
                    defects += usize::from(!pass);
                    println!(
                        "{} embedding_media {name} {stage}",
                        if pass { "PASS" } else { "DEFECT" }
                    );
                }
                if input.grids.is_empty() {
                    let pass = vision_distance(
                        &trace.values("media_features")?,
                        &oracle["audio_features"].1.as_f32(),
                        &bounds["audio_features"],
                    )?;
                    defects += usize::from(!pass);
                }
            }
            if name == "image_pair" {
                let halfway = input.pixels.len() / 2;
                let mut pixels = input.pixels.clone();
                let (first, second) = pixels.split_at_mut(halfway);
                second.copy_from_slice(first);
                let negative = LargeMediaInput {
                    ids: input.ids.clone(),
                    modalities: input.modalities.clone(),
                    pixels,
                    grids: input.grids.clone(),
                    audio: Vec::new(),
                };
                let clips = negative.clips();
                let negative =
                    engine.embed(&negative.input(negative.ids.len(), &clips), &mask, None)?;
                ensure!(
                    negative != vector,
                    "two-image native control did not change output"
                );
            }
            if name == "audio_pair" {
                let mut negative_audio = input.audio.clone();
                let first_clip = negative_audio[0].0.clone();
                negative_audio[1].0 = first_clip;
                let negative = LargeMediaInput {
                    ids: input.ids.clone(),
                    modalities: input.modalities.clone(),
                    pixels: Vec::new(),
                    grids: Vec::new(),
                    audio: negative_audio,
                };
                let clips = negative.clips();
                let negative =
                    engine.embed(&negative.input(negative.ids.len(), &clips), &mask, None)?;
                ensure!(
                    negative != vector,
                    "two-audio native control did not change output"
                );
            }
            vectors.insert(name, vector);
        }
        ensure!(
            vectors["street"] != vectors["winter"] && vectors["street"] != vectors["image_pair"]
        );
        ensure!(vectors["stew"] != vectors["wizard"] && vectors["wizard"] != vectors["audio_pair"]);
        ensure!(defects == 0, "EmbeddingGemma-2 media defects={defects}");
        println!("EMBEDDING_GEMMA2_MEDIA PASS cells=7 defects=0");
        Ok(())
    }
}

#[test]
#[ignore = "requires Gemma 4 model-definition fixtures, FROZEN.json, model weights and a GPU window"]
fn model_definition_prefill_decode_wrap_and_graph_gpu() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let fixtures = std::path::PathBuf::from(
        std::env::var_os("FF_GEMMA4_FIXTURES").context("FF_GEMMA4_FIXTURES missing")?,
    );
    let frozen: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures.join("FROZEN.json"))?)?;
    ensure!(
        frozen["status"] == "FROZEN",
        "model thresholds are not frozen"
    );
    let ids: serde_json::Value =
        serde_json::from_slice(&std::fs::read(fixtures.join("ids.json"))?)?;
    let data = reference_fixture("reference.safetensors")?;
    let settings = crate::backend::Settings {
        tree_builder: crate::backend::TreeBuilder::Waves,
        spec_budget: crate::backend::SpecBudget::Chain,
        spec_graph: true,
        draft_model: None,
        prefix_cache: false,
        kv_format: crate::kv::KvFormat::Bf16,
        device_budget_gib: None,
        runtime_dir: Some(std::path::PathBuf::from(
            std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("FLYINGFISH_RUNTIME_DIR missing")?,
        )),
    };
    let runtime = settings
        .runtime_dir
        .clone()
        .context("runtime directory missing")?;
    let spec = crate::model_spec::ModelSpec::read(&dir)?;
    if spec.per_layer_input.is_none() {
        #[cfg(feature = "cuda")]
        return large_model_definition(&dir, settings, &spec, &data, &ids, &frozen);
        #[cfg(feature = "rocm")]
        anyhow::bail!("large Gemma streamed text gate requires CUDA");
    }
    let device = Device::new(0)?;
    let catalog = super::weights::WeightCatalog::load(&dir, &spec, &device)?;
    for full in [
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model.language_model.layers.0.self_attn.k_proj.weight",
        "model.language_model.layers.0.self_attn.v_proj.weight",
        "model.language_model.layers.0.self_attn.q_norm.weight",
        "model.language_model.layers.0.self_attn.k_norm.weight",
        "model.language_model.layers.4.self_attn.k_norm.weight",
    ] {
        let actual = match catalog.tensors.get(full) {
            Some(super::weights::StoredTensor::Bf16(values)) => device.stream.clone_dtoh(values)?,
            Some(super::weights::StoredTensor::Bf16Pair {
                buffer,
                offset,
                len,
            }) => device
                .stream
                .clone_dtoh(&buffer.slice(*offset..*offset + *len))?,
            _ => anyhow::bail!("missing/non-BF16 tensor {full}"),
        };
        let expected = checkpoint_tensor(&dir, full)?;
        ensure!(actual == expected, "published tensor mismatch: {full}");
    }
    drop(catalog);
    let admission_stream = device.stream.clone();
    let mut engine = super::engine::Engine::load(&dir, 0, 640, Some(640), settings.clone())?;
    let (admission_rows, admission_capacity) = (65_504usize, 131_072usize);
    let per_layer_inputs = admission_rows * spec.layers.len() * 256 * 2;
    let rope_tables = admission_capacity * (256 + 512) * 2;
    let flash = spec.layers.iter().try_fold(0usize, |total, layer| {
        let geometry = layer.geometry.context("Gemma geometry missing")?;
        super::flash::Flash::workspace(
            &admission_stream,
            admission_rows,
            spec.q_heads as usize,
            geometry.head_dim as usize,
            admission_capacity,
        )
        .map(|bytes| total + bytes)
    })?;
    let staging = (512 + admission_rows) * spec.kv_heads as usize * spec.head_dim as usize * 4;
    let ring = spec
        .layers
        .iter()
        .filter_map(|l| l.sliding_window)
        .max()
        .context("Gemma sliding window missing")? as usize;
    let ring_decode = spec.q_heads as usize * ring.div_ceil(32) * (spec.head_dim as usize + 2) * 4;
    let decode = ring_decode.max(super::decode::CausalDecodeD512::workspace(
        spec.q_heads as usize,
        admission_capacity,
    )?);
    let intermediate = spec
        .layers
        .iter()
        .filter_map(|layer| layer.geometry.map(|g| g.intermediate as usize))
        .max()
        .context("Gemma diagnostic intermediate missing")?;
    let diagnostics = admission_rows * (spec.vocab as usize + 2 * intermediate) * 2;
    let expected = per_layer_inputs + rope_tables + flash + staging + decode + diagnostics;
    let admitted = engine.gemma_workspace(admission_rows, admission_capacity)?;
    println!(
        "GEMMA4_WORKSPACE admitted={admitted} expected={expected} per_layer_inputs={per_layer_inputs} rope_tables={rope_tables} flash={flash} staging={staging} decode={decode} diagnostics={diagnostics}"
    );
    ensure!(admitted == expected, "Gemma workspace admission mismatch");
    let scratch = engine.gemma_scratch_len();
    let expected_scratch = ring_decode.max(super::decode::CausalDecodeD512::workspace(
        spec.q_heads as usize,
        640,
    )?);
    println!("GEMMA4_SCRATCH bytes={scratch}");
    ensure!(
        scratch == expected_scratch,
        "Gemma shared decode scratch extent differs"
    );
    let global_layer = spec
        .layers
        .iter()
        .position(|layer| layer.geometry.is_some_and(|g| g.head_dim == 512))
        .context("no D512 layer in Gemma model")?;
    let full_table = spec.layers[global_layer]
        .geometry
        .context("D512 layer geometry missing")?
        .rope
        .table(512, 14)?;
    let expected_table: Vec<bf16> = [0usize, 1, 13]
        .into_iter()
        .flat_map(|position| full_table[position * 512..(position + 1) * 512].to_vec())
        .collect();
    let actual_table = engine.gemma_rope_table(true, &[0, 1, 13])?;
    let mismatches = actual_table
        .iter()
        .zip(&expected_table)
        .filter(|(a, b)| a != b)
        .count();
    println!(
        "GEMMA4_D512_TABLE mismatches={mismatches} actual={:?} expected={:?} first={:?}",
        &actual_table[..16],
        &expected_table[..16],
        actual_table
            .iter()
            .zip(&expected_table)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .take(8)
            .map(|(i, (a, b))| (i, *a, *b))
            .collect::<Vec<_>>()
    );
    ensure!(mismatches == 0, "D512 RoPE table content mismatch");
    if reference(&data, "stage.a.input_layernorm")?
        .as_bf16()
        .is_none()
    {
        println!("GEMMA4_PROBES skipped=f32_reference");
    } else {
        let probe_input = reference_bf16(&data, "stage.a.input_layernorm")?;
        let projected = engine.gemma_linear_probe("self_attn.q_proj.weight", probe_input)?;
        let expected = reference_bf16(&data, "stage.a.q_proj")?;
        let (maximum, rmse) =
            crate::verify::max_abs_rmse("gemma4.linear_probe.q_proj", &projected, expected)?;
        println!("GEMMA4_LINEAR_PROBE output_max={maximum} output_rmse={rmse}");
        let first_ids: Vec<u32> = serde_json::from_value(ids["short"][0].clone())?;
        let mut trace = crate::trace::Trace::all_layers();
        engine.gemma_prefill_trace(&first_ids, &mut trace)?;
        let native_input: Vec<bf16> = trace
            .values(".0.debug.norm1")?
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let native_projected =
            engine.gemma_linear_probe("self_attn.q_proj.weight", &native_input)?;
        let raw = trace.values(".0.debug.qkv_projected")?;
        let rows = first_ids.len();
        let q_width = native_projected.len() / rows;
        let v_shape = &data["stage.a.v_norm"].0;
        let (hkv, d) = (v_shape[1], v_shape[2]);
        let kv_width = hkv * d;
        let qv_stride = q_width + kv_width;
        let q_raw: Vec<f32> = raw[..rows * qv_stride]
            .chunks_exact(qv_stride)
            .flat_map(|row| &row[..q_width])
            .copied()
            .collect();
        let v_raw: Vec<f32> = raw[..rows * qv_stride]
            .chunks_exact(qv_stride)
            .flat_map(|row| &row[q_width..])
            .copied()
            .collect();
        let k_raw = &raw[rows * qv_stride..rows * (qv_stride + kv_width)];
        let (maximum, rmse) =
            crate::verify::max_abs_rmse("gemma4.linear_native.q", &native_projected, &q_raw)?;
        println!("GEMMA4_LINEAR_NATIVE_PROBE output_max={maximum} output_rmse={rmse}");
        for (role, slice) in [
            ("self_attn.k_proj.weight", k_raw),
            ("self_attn.v_proj.weight", v_raw.as_slice()),
        ] {
            let projected = engine.gemma_linear_probe(role, &native_input)?;
            let (maximum, rmse) = crate::verify::max_abs_rmse(
                &format!("gemma4.linear_native.{role}"),
                &projected,
                slice,
            )?;
            println!("GEMMA4_LINEAR_NATIVE_PROBE {role} output_max={maximum} output_rmse={rmse}");
        }
        let (native_k, native_v) = engine.gemma_kv_rows(0, first_ids.len())?;
        let reference_v = reference_bf16(&data, "stage.a.v_norm")?;
        trace.add(
            "debug.native_k".into(),
            v_shape.clone(),
            native_k.iter().map(|v| v.to_f32()).collect(),
        )?;
        trace.add(
            "debug.native_v".into(),
            v_shape.clone(),
            native_v.iter().map(|v| v.to_f32()).collect(),
        )?;
        let (native_k4, native_v4) = engine.gemma_kv_rows(global_layer, first_ids.len())?;
        trace.add(
            "debug.native_k4".into(),
            vec![first_ids.len(), spec.kv_heads as usize, 512],
            native_k4.iter().map(|v| v.to_f32()).collect(),
        )?;
        trace.add(
            "debug.native_v4".into(),
            vec![first_ids.len(), spec.kv_heads as usize, 512],
            native_v4.iter().map(|v| v.to_f32()).collect(),
        )?;
        trace.set_device(&engine.device_info().name)?;
        trace.save(&runtime.join("native-trace.safetensors"))?;
        let mut raw_v = Vec::with_capacity(reference_v.len());
        for row in 0..rows {
            for head in 0..hkv {
                let base = row * qv_stride + q_width + head * d;
                raw_v.extend(raw[base..base + d].iter().map(|v| bf16::from_f32(*v)));
            }
        }
        let unit_weight = vec![bf16::ONE; d];
        let expected_v: Vec<bf16> = raw_v
            .chunks(d)
            .flat_map(|row| {
                rms_f32(
                    &row.iter().map(|v| v.to_f32()).collect::<Vec<_>>(),
                    &unit_weight,
                )
            })
            .collect();
        let raw_stats = Stats::new(&raw_v, &expected_v)?;
        println!("GEMMA4_KV_SCATTER_CONTROL raw_v {}", raw_stats.line("v"));
        ensure!(
            raw_stats.is_detected_mutant(),
            "GEMMA4_KV_SCATTER raw-V control is not discriminating"
        );
        let stats = Stats::new(&native_v, &expected_v)?;
        println!("GEMMA4_KV_SCATTER {}", stats.line("v"));
        ensure!(stats.passes(), "GEMMA4_KV_SCATTER v DEFECT");
        for (name, actual, expected) in [
            ("v", &native_v, reference_v),
            ("k", &native_k, reference_bf16(&data, "stage.a.k_rope")?),
        ] {
            let stats = Stats::new(actual, expected)?;
            println!("GEMMA4_KV_REFERENCE {}", stats.line(name));
        }
    }
    let mut defects = 0usize;
    let mut graph_defects = 0usize;
    let mut graph_state_defects = 0usize;
    {
        engine.reset()?;
        let mut decode_trace = crate::trace::Trace::default();
        let probe_token = ids["short"][0][0].as_u64().context("short id")? as u32;
        engine.gemma_decode_trace(probe_token, &mut decode_trace)?;
        let (raw_work, expected_softcapped) = engine.gemma_raw_and_softcapped_work_logits()?;
        let decode_read1: Vec<bf16> = engine
            .decode_logits()?
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let decode_read2: Vec<bf16> = engine
            .decode_logits()?
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let traced_logits: Vec<bf16> = decode_trace
            .values(".logits")?
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        let raw_diffs = raw_work
            .iter()
            .zip(&expected_softcapped)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!(
            "GEMMA4_DECODE_LOGITS_SOFTCAP vocab={} read1_eq_main={} read2_eq_main={} trace_eq_main={} work_logits_raw_diffs={raw_diffs}",
            expected_softcapped.len(),
            decode_read1 == expected_softcapped,
            decode_read2 == expected_softcapped,
            traced_logits == expected_softcapped,
        );
        ensure!(
            decode_read1 == expected_softcapped
                && decode_read2 == expected_softcapped
                && traced_logits == expected_softcapped
                && raw_diffs > 0,
            "Gemma decode_logits/trace softcap contract failed: read1_eq={} read2_eq={} trace_eq={} raw_diffs={raw_diffs}",
            decode_read1 == expected_softcapped,
            decode_read2 == expected_softcapped,
            traced_logits == expected_softcapped,
        );
    }
    let mut first = false;
    for (tag, prefill) in [("a", 0usize), ("b", 0), ("wrap", 512), ("long", 0)] {
        let sequence: Vec<u32> = if matches!(tag, "wrap" | "long") {
            serde_json::from_value(ids[tag].clone())?
        } else {
            serde_json::from_value(ids["short"][if tag == "a" { 0 } else { 1 }].clone())?
        };
        let bounds = &frozen["families"][tag];
        for (mode, cached) in [("prefill", false), ("decode", true)] {
            if !first {
                engine.reset()?;
            }
            first = false;
            let actual = if cached {
                native_path(&mut engine, &sequence, prefill)?
            } else {
                native_path(&mut engine, &sequence, sequence.len())?
            };
            let tensor_name = format!("{tag}.{mode}");
            let expected_rows = data[tensor_name.as_str()].0[0];
            let expected = reference(&data, &tensor_name)?.as_f32();
            let target_ids = &sequence[sequence.len() - expected_rows..];
            let actual = actual[actual.len() - expected.len()..].to_vec();
            let (pass, line, _) = model_metrics(&actual, &expected, target_ids, bounds)?;
            println!("GEMMA4_MODEL {tag} {mode} {line}");
            defects += usize::from(!pass);
        }
        if tag == "wrap" {
            engine.reset()?;
            engine.gemma_prefill_all(&sequence[..512])?;
            let eager_prefill_kv = engine.gemma_kv_rows(0, 512)?;
            let mut eager = Vec::new();
            let mut eager_decode0_kv = None;
            let mut eager_decode0_hidden = None;
            for (row, &token) in sequence[512..].iter().enumerate() {
                if row == 0 {
                    println!("GEMMA4_POSITION eager {:?}", engine.gemma_position()?);
                }
                engine.set_token(token)?;
                engine.decode(false, None)?;
                eager.extend(engine.decode_logits()?.into_iter().map(bf16::from_f32));
                if row == 0 {
                    eager_decode0_kv = Some(engine.gemma_kv_rows(0, 512)?);
                    eager_decode0_hidden = Some(engine.gemma_hidden_state()?);
                }
            }
            engine.reset()?;
            engine.gemma_prefill_all(&sequence[..512])?;
            let prefill_equal = engine.gemma_kv_rows(0, 512)? == eager_prefill_kv;
            graph_state_defects += usize::from(!prefill_equal);
            println!("GEMMA4_GRAPH_KV prefill equal={prefill_equal}");
            engine.capture()?;
            let restore_equal = engine.gemma_kv_rows(0, 512)? == eager_prefill_kv;
            graph_state_defects += usize::from(!restore_equal);
            println!("GEMMA4_GRAPH_KV capture_restore equal={restore_equal}");
            let mut graph_logits = Vec::new();
            for (row, &token) in sequence[512..].iter().enumerate() {
                if row == 0 {
                    println!("GEMMA4_POSITION graph {:?}", engine.gemma_position()?);
                }
                engine.set_token(token)?;
                engine.decode(true, None)?;
                if row == 0 {
                    let actual_kv = engine.gemma_kv_rows(0, 512)?;
                    let decode_equal =
                        &actual_kv == eager_decode0_kv.as_ref().context("eager KV row missing")?;
                    graph_state_defects += usize::from(!decode_equal);
                    println!("GEMMA4_GRAPH_KV decode0 equal={decode_equal}");
                    let (actual_x, actual_n) = engine.gemma_hidden_state()?;
                    let (expected_x, expected_n) = eager_decode0_hidden
                        .as_ref()
                        .context("eager hidden row missing")?;
                    let x_equal = &actual_x == expected_x;
                    let n_equal = &actual_n == expected_n;
                    graph_state_defects += usize::from(!x_equal || !n_equal);
                    println!("GEMMA4_GRAPH_HIDDEN decode0 x={x_equal} n={n_equal}");
                }
                let actual = engine.decode_logits()?;
                let eager = &eager[row * actual.len()..(row + 1) * actual.len()];
                let graph_equal = actual
                    .iter()
                    .map(|v| bf16::from_f32(*v))
                    .collect::<Vec<_>>()
                    == eager;
                graph_defects += usize::from(!graph_equal);
                println!(
                    "GEMMA4_GRAPH_EAGER wrap row={row} {}",
                    if graph_equal { "PASS" } else { "DEFECT" }
                );
                graph_logits.extend(actual.iter().map(|v| bf16::from_f32(*v)));
            }
            let (pass, line, _) = model_metrics(
                &graph_logits,
                &reference(&data, "wrap.decode")?.as_f32(),
                &sequence[512..],
                bounds,
            )?;
            println!("GEMMA4_MODEL wrap graph {line}");
            defects += usize::from(!pass);
        }
    }
    if let Some(cell) = std::env::var_os("FF_ORACLE_CELL") {
        let cell = cell.to_string_lossy().into_owned();
        let family = cell.split_once('.').map(|(family, _)| family).unwrap_or("");
        let reference_dir = std::env::var_os("FF_GEMMA4_REFERENCE_FIXTURES")
            .context("FF_GEMMA4_REFERENCE_FIXTURES missing for oracle localization")?;
        let reference =
            load_reference(&std::path::Path::new(&reference_dir).join("reference.safetensors"))?;
        engine.reset()?;
        localize_oracle_cell(
            &mut engine,
            &data,
            &reference,
            &ids,
            &cell,
            &frozen["families"][family],
        )?;
    }
    let wrap: Vec<u32> = serde_json::from_value(ids["wrap"].clone())?;
    drop(engine);
    let mut chunked = super::engine::Engine::load(&dir, 0, 640, Some(8), settings)?;
    let mut actual = Vec::new();
    for chunk in wrap.chunks(8) {
        chunked.gemma_prefill_all(chunk)?;
        for row in 0..chunk.len() {
            actual.extend(chunked.gemma_all_logits(row)?);
        }
    }
    let expected = reference(&data, "wrap.prefill")?.as_f32();
    let actual = actual[actual.len() - expected.len()..].to_vec();
    let (pass, line, _) = model_metrics(
        &actual,
        &expected,
        &wrap[wrap.len() - 8..],
        &frozen["families"]["wrap"],
    )?;
    println!("GEMMA4_CHUNKED_WRAP chunk=8 {line}");
    defects += usize::from(!pass);
    ensure!(defects == 0, "GEMMA4_MODEL defects={defects}");
    ensure!(
        graph_defects == 0 && graph_state_defects == 0,
        "GEMMA4_GRAPH_EAGER defects={graph_defects} state_defects={graph_state_defects}"
    );
    println!("GEMMA4_MODEL PASS prefill decode wrap graph");
    Ok(())
}
