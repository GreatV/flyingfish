use super::*;
use anyhow::Context;
use std::collections::BTreeMap;

fn read(root: &Path, file: &str, key: &str) -> Result<Vec<f32>> {
    let data = std::fs::read(root.join(file))?;
    let tensors = safetensors::SafeTensors::deserialize(&data)?;
    let tensor = tensors.tensor(key)?;
    ensure!(
        tensor.dtype() == safetensors::Dtype::F32,
        "Runner FAIL reference dtype {key}"
    );
    Ok(tensor
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes(*v))
        .collect())
}

#[derive(Default)]
struct Distance {
    max: f64,
    squared: f64,
    count: usize,
}
fn compare(stats: &mut BTreeMap<String, Distance>, key: &str, a: &[f32], b: &[f32]) -> Result<()> {
    ensure!(
        a.len() == b.len() && a.iter().chain(b).all(|x| x.is_finite()),
        "Runner FAIL shape/nonfinite {key}"
    );
    let cell = stats.entry(key.into()).or_default();
    for (&a, &b) in a.iter().zip(b) {
        let delta = f64::from(a) - f64::from(b);
        cell.max = cell.max.max(delta.abs());
        cell.squared += delta * delta;
        cell.count += 1;
    }
    Ok(())
}

#[test]
fn synthesis_capacity_uses_bf16_loading_peak() -> Result<()> {
    let tensors = vec![
        ("transformer", "a".to_owned(), 400),
        ("transformer", "b".to_owned(), 400),
        ("condition_encoder", "c".to_owned(), 40),
        ("vocoder", "x.weight_v".to_owned(), 80),
        ("vocoder", "bias".to_owned(), 4),
    ];
    let required = synthesis_bytes(&tensors)?;
    assert_eq!(required, 902);
    let f32_file_bytes = 924;
    let free = required + (1 << 30) + 1;
    assert!(synthesis_fits(free, required));
    assert!(!synthesis_fits(free, f32_file_bytes));
    assert!(!synthesis_fits(free - 1, required));
    Ok(())
}

fn branch_control(ar: &mut Runtime, feedback: &[bf16]) -> Result<()> {
    let position = ar.position;
    let initial = ar.device.stream.clone_dtoh(&ar.work.last)?;
    ar.feedback(feedback)?;
    let baseline = ar.hidden()?;
    ar.position = position;
    let saved = ar.device.stream.clone_dtoh(&ar.layers[0].cache[0].1)?;
    let mut poison = saved.clone();
    for head in 0..8 {
        for token in 0..position {
            for d in 0..128 {
                let i = (head * ar.capacity + token) * 128 + d;
                poison[i] = bf16::from_f32(f32::from(poison[i]) + 64.0);
            }
        }
    }
    ar.device
        .stream
        .memcpy_htod(&poison, &mut ar.layers[0].cache[0].1)?;
    ar.feedback(feedback)?;
    let changed = ar.hidden()?;
    let isolated = baseline[4096..]
        .iter()
        .zip(&changed[4096..])
        .all(|(a, b)| a.to_bits() == b.to_bits());
    let detected = baseline[..4096]
        .iter()
        .zip(&changed[..4096])
        .any(|(a, b)| a.to_bits() != b.to_bits());
    ar.device
        .stream
        .memcpy_htod(&saved, &mut ar.layers[0].cache[0].1)?;
    ar.device.stream.memcpy_htod(&initial, &mut ar.work.last)?;
    ar.position = position;
    ensure!(
        isolated && detected,
        "DEFECT paired CFG alias control isolated={isolated} detected={detected}"
    );
    println!("PASS music3_cfg_cache_control branch1_bits=0 branch0_perturbation_detected=true");
    Ok(())
}

#[test]
#[ignore = "requires a GPU lease and the published Music3 checkpoint"]
fn music3_native_sampling_gpu() -> Result<()> {
    let model = std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let scratch = std::env::temp_dir().join(format!("ff-music3-draws-{}", std::process::id()));
    std::fs::create_dir(&scratch)?;
    let mut ar = Runtime::load(&model, &scratch, 1, 25, 22000000000, 0)?;
    let mut records = Vec::new();
    for codebook in 0..2 {
        ar.device
            .stream
            .memset_zeros(&mut ar.policy.probabilities)?;
        let (base, probabilities) = if codebook == 0 {
            (151675, [0.2, 0.3, 0.25, 0.25])
        } else {
            (17, [0.1, 0.2, 0.3, 0.4])
        };
        for (offset, probability) in probabilities.into_iter().enumerate() {
            ar.device.stream.memcpy_htod(
                &[probability],
                &mut ar
                    .policy
                    .probabilities
                    .slice_mut(base + offset..base + offset + 1),
            )?;
        }
        for seed in [42, 7] {
            for draw in [0, 1, 17, 38471471] {
                ar.draw(codebook, seed, draw, None)?;
                let code = ar
                    .device
                    .stream
                    .clone_dtoh(&ar.policy.codes.slice(codebook..codebook + 1))?[0];
                records.push((codebook, seed, draw, code));
            }
        }
    }
    ensure!(records.len() == 16, "draw count");
    println!("MUSIC3_NATIVE_DRAWS {records:?}");
    drop(ar);
    std::fs::remove_dir_all(scratch)?;
    Ok(())
}

#[test]
#[ignore = "requires a GPU lease, FF_MODEL and FF_MUSIC3_REFERENCE oracle directory"]
fn music3_ar_reference() -> Result<()> {
    let model = std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let root = std::path::PathBuf::from(
        std::env::var_os("FF_MUSIC3_REFERENCE").context("FF_MUSIC3_REFERENCE missing")?,
    );
    let freeze_name = std::env::var("FF_MUSIC3_FREEZE").context("FF_MUSIC3_FREEZE missing")?;
    let frozen: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join(freeze_name).join("FROZEN.json"))?)?;
    let frames = usize::try_from(
        frozen["frames"]
            .as_u64()
            .context("Runner FAIL frozen frame extent")?,
    )?;
    ensure!(
        frozen["status"] == "FROZEN" && [25, 50, 1500].contains(&frames),
        "Runner FAIL supplementary freeze scope"
    );
    let oracle = root.join(frozen["oracle"].as_str().context("oracle path")?);
    let bf16 = root.join(
        frozen["references"][0]
            .as_str()
            .context("Runner FAIL first BF16 reference")?,
    );
    let data = std::fs::read(oracle.join("prompt.safetensors"))?;
    let tensors = safetensors::SafeTensors::deserialize(&data)?;
    let ids = tensors.tensor("ar_prompt_ids")?;
    ensure!(
        ids.dtype() == safetensors::Dtype::I64 && ids.shape().len() == 2 && ids.shape()[0] == 2,
        "Runner FAIL prompt layout"
    );
    let ids = ids
        .data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|x| u32::try_from(i64::from_le_bytes(*x)))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let scratch = std::env::temp_dir().join(format!("ff-music3-{}", std::process::id()));
    std::fs::create_dir(&scratch)?;
    let device_limit = std::env::var("FF_MUSIC3_DEVICE_BYTES")
        .context("FF_MUSIC3_DEVICE_BYTES missing")?
        .parse()?;
    let mut ar = Runtime::load(&model, &scratch, ids.len() / 2, frames, device_limit, 0)?;
    let placement = std::env::var("FF_MUSIC3_PLACEMENT").context("FF_MUSIC3_PLACEMENT missing")?;
    ensure!(
        match placement.as_str() {
            "resident" => ar.weights.dense.is_none(),
            "streamed" => ar.weights.dense.is_some(),
            _ => false,
        },
        "Runner FAIL forced placement {placement}"
    );
    let mut defects = if frames == 25 {
        isolated_reference(&mut ar, &ids, &bf16, &oracle, &frozen)?
    } else {
        0
    };
    defects += contract_reference(&mut ar, &ids, &bf16, &oracle, &frozen)?;
    drop(ar);
    std::fs::remove_dir_all(scratch)?;
    ensure!(defects == 0, "DEFECT Music3 global cells={defects}");
    println!("PASS music3_ar_reference frames={frames} paired_cfg=2 contract_heads=8");
    Ok(())
}

fn rotary_position_control(ar: &Runtime) -> Result<usize> {
    let d = &ar.device;
    let capacity = 14000usize;
    let pattern = |count: usize, stride: usize| {
        (0..count)
            .map(|i| bf16::from_f32(((i * stride % 251) as f32 - 125.0) / 128.0))
            .collect::<Vec<_>>()
    };
    let input = pattern(4096, 17);
    let keys = pattern(1024, 19);
    let values = pattern(1024, 23);
    let table = pattern(capacity * 128, 13);
    let rotate = |input: &[bf16], position: usize| {
        input
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let half = i % 128 >= 64;
                let b = input[if half { i - 64 } else { i + 64 }];
                let c = table[position * 128 + i % 64];
                let s = table[position * 128 + i % 64 + 64];
                let ac = bf16::from_f32(f32::from(*a) * f32::from(c));
                let bs = bf16::from_f32(f32::from(b) * f32::from(s));
                bf16::from_f32(if half {
                    f32::from(ac) + f32::from(bs)
                } else {
                    f32::from(ac) - f32::from(bs)
                })
            })
            .collect::<Vec<_>>()
    };
    let mut q = d.stream.clone_htod(&input)?;
    let key = d.stream.clone_htod(&keys)?;
    let value = d.stream.clone_htod(&values)?;
    let table_device = d.stream.clone_htod(&table)?;
    let k = d.stream.alloc_zeros::<bf16>(8 * capacity * 128)?;
    let v = d.stream.alloc_zeros::<bf16>(8 * capacity * 128)?;
    let mut cursor = d.stream.alloc_zeros::<i32>(1)?;
    let mut expected_k = vec![bf16::ZERO; 8 * capacity * 128];
    let mut expected_v = expected_k.clone();
    let mut changed = 0;
    let mut detected = false;
    for (position, clamp) in [
        (10239usize, false),
        (10240, false),
        (10241, false),
        (13999, false),
        (10240, true),
    ] {
        let start = if clamp { 10239 } else { position as i32 };
        d.stream.memcpy_htod(&input, &mut q)?;
        d.stream.memcpy_htod(&[start], &mut cursor)?;
        unsafe {
            d.stream
                .launch_builder(&ar.kernels.rotary_device)
                .arg(&ptr(&q, d))
                .arg(&ptr(&key, d))
                .arg(&ptr(&value, d))
                .arg(&ptr(&k, d))
                .arg(&ptr(&v, d))
                .arg(&ptr(&table_device, d))
                .arg(&ptr(&cursor, d))
                .arg(&1i32)
                .arg(&32i32)
                .arg(&8i32)
                .arg(&128i32)
                .arg(&128i32)
                .arg(&(capacity as i32))
                .launch(LaunchConfig::for_num_elems(40 * 128))?;
        }
        let delta = d
            .stream
            .clone_dtoh(&q)?
            .iter()
            .zip(rotate(&input, position))
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        if clamp {
            detected = delta > 0;
        } else {
            changed += delta;
            for (i, rotated) in rotate(&keys, position).into_iter().enumerate() {
                let offset = (i / 128 * capacity + position) * 128 + i % 128;
                expected_k[offset] = rotated;
                expected_v[offset] = values[i];
            }
        }
    }
    for (actual, expected) in [(&k, expected_k), (&v, expected_v)] {
        changed += d
            .stream
            .clone_dtoh(actual)?
            .iter()
            .zip(expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
    }
    let pass = changed == 0 && detected;
    println!(
        "{} music3_position_control positions=10239,10240,10241,13999 capacity=14000 changed_values={changed} clamped_cursor_detected={detected}",
        if pass { "PASS" } else { "DEFECT" }
    );
    Ok(usize::from(!pass))
}

fn isolated_reference(
    ar: &mut Runtime,
    ids: &[u32],
    bf16: &Path,
    oracle: &Path,
    frozen: &serde_json::Value,
) -> Result<usize> {
    let position_defects = rotary_position_control(ar)?;
    ar.prefill(ids)?;
    let feedback = read(bf16, "frame-00000.safetensors", "ar_feedback")?
        .into_iter()
        .map(bf16::from_f32)
        .collect::<Vec<_>>();
    branch_control(ar, &feedback)?;
    let mut stats = BTreeMap::new();
    for step in -1..=25 {
        let file = format!("frame-{step:05}.safetensors");
        if step >= 0 {
            compare(
                &mut stats,
                "ar_lm_head_logits",
                &ar.logits()?,
                &read(oracle, &file, "ar_lm_head_logits")?,
            )?;
            compare(
                &mut stats,
                "ar_global_last_hidden",
                &ar.hidden()?,
                &read(oracle, &file, "ar_global_last_hidden")?,
            )?;
        }
        if step < 25 {
            if step >= 0 {
                let feedback = read(bf16, &file, "ar_feedback")?
                    .into_iter()
                    .map(bf16::from_f32)
                    .collect::<Vec<_>>();
                ar.feedback(&feedback)?;
            }
            for layer in [0, 35] {
                for keys in [true, false] {
                    let key = format!(
                        "ar_next_kv_{layer}_{}",
                        if keys { "keys" } else { "values" }
                    );
                    compare(
                        &mut stats,
                        &key,
                        &ar.kv_tail(layer, keys)?,
                        &read(oracle, &file, &key)?,
                    )?;
                }
            }
        }
    }
    let mut defects = position_defects;
    for (key, cell) in stats {
        let bound = &frozen["cells"][&key]["bound"];
        let mut max = bound["max"].as_f64().context("Runner FAIL max bound")?;
        let mut rmse = bound["rmse"].as_f64().context("Runner FAIL RMSE bound")?;
        if key == "ar_lm_head_logits" {
            max = max.min(
                frozen["legacy_gates_unchanged"]["lm_head_logits"]["bound"]["max"]
                    .as_f64()
                    .context("legacy max")?,
            );
            rmse = rmse.min(
                frozen["legacy_gates_unchanged"]["lm_head_logits"]["bound"]["rmse"]
                    .as_f64()
                    .context("legacy RMSE")?,
            );
        }
        let distance = (cell.squared / cell.count as f64).sqrt();
        let pass = cell.max <= max && distance <= rmse;
        defects += usize::from(!pass);
        println!(
            "{} music3_global_cell key={key} max={} rmse={distance} bound_max={max} bound_rmse={rmse} count={}",
            if pass { "PASS" } else { "DEFECT" },
            cell.max,
            cell.count
        );
    }
    defects += depth_reference(ar, bf16, oracle, frozen)?;
    Ok(defects)
}

fn read_device(
    ar: &Runtime,
    value: &CudaSlice<bf16>,
    offset: usize,
    count: usize,
) -> Result<Vec<f32>> {
    Ok(ar
        .device
        .stream
        .clone_dtoh(&value.slice(offset..offset + count))?
        .into_iter()
        .map(f32::from)
        .collect())
}

fn policy_snapshot(ar: &Runtime, output: &Path, frame: usize, book: usize) -> Result<()> {
    use safetensors::{Dtype, tensor::TensorView};
    let (logits, vocab) = if book == 0 {
        (&ar.work.logits, 200000)
    } else {
        (&ar.depth.logits, 1024)
    };
    let tensors = [
        (
            "logits",
            vec![2, vocab],
            read_device(ar, logits, 0, 2 * vocab)?,
        ),
        (
            "probabilities",
            vec![vocab],
            ar.device
                .stream
                .clone_dtoh(&ar.policy.probabilities.slice(..vocab))?,
        ),
        (
            "thresholds",
            vec![2],
            ar.device.stream.clone_dtoh(&ar.policy.thresholds)?,
        ),
    ];
    let data = tensors
        .iter()
        .map(|(_, _, values)| {
            values
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let keep = ar
        .device
        .stream
        .clone_dtoh(&ar.policy.keep.slice(..vocab))?;
    let mut views = tensors
        .iter()
        .zip(&data)
        .map(|((name, shape, _), bytes)| {
            Ok((*name, TensorView::new(Dtype::F32, shape.clone(), bytes)?))
        })
        .collect::<Result<Vec<_>>>()?;
    views.push(("keep", TensorView::new(Dtype::U8, vec![vocab], &keep)?));
    safetensors::serialize_to_file(
        views,
        None,
        &output.join(format!("frame-{frame:05}-head-{book}.safetensors")),
    )?;
    Ok(())
}

fn contract_reference(
    ar: &mut Runtime,
    ids: &[u32],
    bf16_root: &Path,
    oracle: &Path,
    frozen: &serde_json::Value,
) -> Result<usize> {
    let policy_output = std::path::PathBuf::from(
        std::env::var_os("FF_MUSIC3_POLICY_OUTPUT").context("FF_MUSIC3_POLICY_OUTPUT missing")?,
    );
    let root = bf16_root
        .parent()
        .and_then(Path::parent)
        .context("oracle root")?;
    let policy: serde_json::Value = serde_json::from_slice(&std::fs::read(
        root.join("frozen-r2-ar-policy/FROZEN.json"),
    )?)?;
    ensure!(
        policy["status"] == "FROZEN",
        "Runner FAIL policy bounds not frozen before candidate"
    );
    std::fs::create_dir(&policy_output)?;
    let range = super::super::profile::Range::new(ar.frames == 25, c"music3_ar_eager");
    let legacy = if ar.frames == 25 {
        [
            "lm_head_logits",
            "rvq_depth_decoder_heads",
            "condition_input",
        ]
        .into_iter()
        .map(|key| {
            Ok((
                key,
                read(
                    &root.join("captures/forced-f32A"),
                    "capture.safetensors",
                    key,
                )?,
            ))
        })
        .collect::<Result<BTreeMap<_, _>>>()?
    } else {
        BTreeMap::new()
    };
    let mut legacy_hidden_offset = 0;
    if ar.frames == 25 {
        policy_controls(ar, &policy_output)?;
    } else {
        ar.prepare_graphs()?;
    }
    let codes: Vec<u32> = serde_json::from_slice(&std::fs::read(bf16_root.join("CODES.json"))?)?;
    ar.position = 0;
    let mut stats = BTreeMap::new();
    ensure!(
        codes.len() == (ar.frames + 1) * 8,
        "Runner FAIL recorded frame census"
    );
    for (frame, codes) in codes.as_chunks::<8>().0.iter().take(ar.frames).enumerate() {
        ar.device.stream.memcpy_htod(codes, &mut ar.policy.codes)?;
        ar.embed_feedback()?;
        compare(
            &mut stats,
            "ar_feedback",
            &read_device(ar, &ar.work.hidden, 0, 8192)?,
            &read(
                oracle,
                &format!("frame-{frame:05}.safetensors"),
                "ar_feedback",
            )?,
        )?;
    }
    let features = ar.run(
        ids,
        Some(&codes),
        0,
        ar.frames != 25,
        |ar, frame, book| {
            let file = format!("frame-{frame:05}.safetensors");
            let key = if book == 0 {
                "ar_lm_head_logits".to_owned()
            } else {
                format!("ar_depth_head_{}", book - 1)
            };
            let value = if book == 0 {
                read_device(ar, &ar.work.logits, 0, 400000)?
            } else {
                read_device(ar, &ar.depth.logits, 0, 2048)?
            };
            compare(&mut stats, &key, &value, &read(oracle, &file, &key)?)?;
            if ar.frames == 25 {
                if book == 0 {
                    compare(
                        &mut stats,
                        "legacy_lm_head_logits",
                        &value,
                        &legacy["lm_head_logits"][frame * 400000..(frame + 1) * 400000],
                    )?;
                } else if frame * 7 + book <= 27 {
                    let mut hidden = Vec::new();
                    for branch in 0..2 {
                        hidden.extend(read_device(
                            ar,
                            &ar.depth.outputs,
                            branch * 8 * 4096,
                            (book + 1) * 4096,
                        )?);
                    }
                    compare(
                        &mut stats,
                        "legacy_rvq_depth_decoder_heads",
                        &hidden,
                        &legacy["rvq_depth_decoder_heads"]
                            [legacy_hidden_offset..legacy_hidden_offset + hidden.len()],
                    )?;
                    legacy_hidden_offset += hidden.len();
                }
                policy_snapshot(ar, &policy_output, frame, book)?;
            }
            Ok(())
        },
        None,
    )?;
    drop(range);
    ensure!(
        features.len() == ar.frames * 32768 && ar.position == ids.len() / 2 + ar.frames,
        "DEFECT AR warmup/final feedback census"
    );
    compare(
        &mut stats,
        "condition_input",
        &features,
        &read(
            oracle,
            &format!("frame-{:05}.safetensors", ar.frames),
            "condition_input",
        )?,
    )?;
    if ar.frames == 25 {
        ensure!(
            legacy_hidden_offset == legacy["rvq_depth_decoder_heads"].len(),
            "Runner FAIL legacy depth call/layout mapping"
        );
        compare(
            &mut stats,
            "legacy_condition_input",
            &features,
            &legacy["condition_input"],
        )?;
    }
    let mut defects = 0;
    for (key, cell) in stats {
        let bound = if let Some(key) = key.strip_prefix("legacy_") {
            &frozen["legacy_gates_unchanged"][key]["bound"]
        } else {
            &frozen["cells"][&key]["bound"]
        };
        let max = bound["max"].as_f64().context("contract max bound")?;
        let rmse = bound["rmse"].as_f64().context("contract RMSE bound")?;
        let distance = (cell.squared / cell.count as f64).sqrt();
        let pass = cell.max <= max && distance <= rmse;
        defects += usize::from(!pass);
        println!(
            "{} music3_contract_cell key={key} max={} rmse={distance} bound_max={max} bound_rmse={rmse}",
            if pass { "PASS" } else { "DEFECT" },
            cell.max
        );
    }
    if ar.frames == 25 {
        let eager_kv = cache_bits(ar)?;
        ar.prepare_graphs()?;
        ar.position = 0;
        let mut changed = 0;
        let graph_features = ar.run(
            ids,
            Some(&codes),
            0,
            true,
            |ar, frame, book| {
                let file = format!("frame-{frame:05}-head-{book}.safetensors");
                let logits = if book == 0 {
                    read_device(ar, &ar.work.logits, 0, 400000)?
                } else {
                    read_device(ar, &ar.depth.logits, 0, 2048)?
                };
                let expected = read(&policy_output, &file, "logits")?;
                changed += logits
                    .iter()
                    .zip(&expected)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let vocab = logits.len() / 2;
                let probabilities = ar
                    .device
                    .stream
                    .clone_dtoh(&ar.policy.probabilities.slice(..vocab))?;
                ensure!(
                    logits.iter().chain(&probabilities).all(|x| x.is_finite()),
                    "Runner FAIL graph nonfinite frame={frame} book={book}"
                );
                let expected = read(&policy_output, &file, "probabilities")?;
                changed += probabilities
                    .iter()
                    .zip(&expected)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let thresholds = ar.device.stream.clone_dtoh(&ar.policy.thresholds)?;
                let expected = read(&policy_output, &file, "thresholds")?;
                changed += thresholds
                    .iter()
                    .zip(&expected)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let keep = ar
                    .device
                    .stream
                    .clone_dtoh(&ar.policy.keep.slice(..vocab))?;
                let bytes = std::fs::read(policy_output.join(&file))?;
                let tensors = safetensors::SafeTensors::deserialize(&bytes)?;
                let expected = tensors.tensor("keep")?;
                ensure!(
                    expected.shape() == [vocab],
                    "Runner FAIL policy keep layout"
                );
                changed += keep
                    .iter()
                    .zip(expected.data())
                    .filter(|(a, b)| a != b)
                    .count();
                Ok(())
            },
            None,
        )?;
        ensure!(
            features.len() == graph_features.len(),
            "Runner FAIL graph/eager frame extent"
        );
        changed += features
            .iter()
            .zip(&graph_features)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        changed += eager_kv
            .iter()
            .zip(cache_bits(ar)?)
            .filter(|(a, b)| **a != *b)
            .count();
        changed += usize::from(ar.device.stream.clone_dtoh(&ar.cursor)?[0] as usize != ar.capacity);
        defects += usize::from(changed != 0);
        println!(
            "{} music3_ar_graph_identity changed_values={changed} quantities=features_logits_probabilities_thresholds_masks_KV_cursor streamed={}",
            if changed == 0 { "PASS" } else { "DEFECT" },
            ar.weights.dense.is_some()
        );
        ar.position = 0;
        let stopped = ar.generate(ids, Some(&[151670]), 0);
        let end = matches!(stopped, Err(ref error) if error.to_string() == "AR generated zero audio frames")
            && ar.position == ids.len() / 2
            && ar.depth.position == 8;
        defects += usize::from(!end);
        println!(
            "{} music3_ar_contract draws=208 semantic_calls=26 residual_calls=182 emitted_frames=25 feedback_calls=25 END_before_offset={end}",
            if end { "PASS" } else { "DEFECT" }
        );
    } else {
        println!(
            "PASS music3_ar_production frames={} draws={} graph=true feedback_calls={}",
            ar.frames,
            codes.len(),
            ar.frames
        );
    }
    Ok(defects)
}

fn cache_bits(ar: &Runtime) -> Result<Vec<u16>> {
    let mut bits = Vec::new();
    for layer in ar.layers.iter().chain(&ar.depth.layers) {
        for (k, v) in &layer.cache {
            for buffer in [k, v] {
                bits.extend(
                    ar.device
                        .stream
                        .clone_dtoh(buffer)?
                        .into_iter()
                        .map(bf16::to_bits),
                );
            }
        }
    }
    Ok(bits)
}

fn policy_controls(ar: &mut Runtime, output: &Path) -> Result<()> {
    let mut tie = vec![bf16::ZERO; 2048];
    tie[..61].fill(bf16::from_f32(2.0));
    tie[1024..1085].fill(bf16::from_f32(2.0));
    ar.device.stream.memcpy_htod(&tie, &mut ar.depth.logits)?;
    ar.distribution(false)?;
    let keep = ar.device.stream.clone_dtoh(&ar.policy.keep.slice(..1024))?;
    ensure!(
        keep.iter().filter(|&&x| x != 0).count() == 61,
        "DEFECT top-k cutoff ties"
    );
    policy_snapshot(ar, output, 26, 1)?;
    let mut semantic = vec![bf16::ZERO; 400000];
    semantic[151675..151736].fill(bf16::from_f32(2.0));
    semantic[351675..351736].fill(bf16::from_f32(2.0));
    semantic[151670] = bf16::from_f32(10.0);
    semantic[351776] = bf16::from_f32(-100.0);
    ar.device
        .stream
        .memcpy_htod(&semantic, &mut ar.work.logits)?;
    ar.distribution(true)?;
    let keep = ar.device.stream.clone_dtoh(&ar.policy.keep)?;
    ensure!(
        keep[151670] == 1 && keep[151776] == 0 && keep.iter().filter(|&&x| x != 0).count() == 62,
        "DEFECT conditional threshold/EOS mask"
    );
    policy_snapshot(ar, output, 26, 0)?;
    ar.device
        .stream
        .memset_zeros(&mut ar.policy.probabilities)?;
    ar.device
        .stream
        .memcpy_htod(&[1.0f32], &mut ar.policy.probabilities.slice_mut(17..18))?;
    ar.draw(1, 0, 38471471, None)?;
    let id = ar.device.stream.clone_dtoh(&ar.policy.codes.slice(1..2))?[0];
    let uniform = 4294967276.0f64 / 4294967296.0;
    ensure!(
        uniform as f32 == 1.0 && id == 17,
        "DEFECT categorical upper-tail control token={id}"
    );
    println!(
        "PASS music3_policy_controls ties=61 semantic_ties=62 conditional_wrong_guided_margin=48 categorical_token={id} upper_cdf_margin={}",
        1.0 - uniform
    );
    Ok(())
}

fn depth_snapshot(ar: &Runtime, codebook: usize) -> Result<BTreeMap<String, Vec<f32>>> {
    let mut values = BTreeMap::new();
    values.insert(
        format!("ar_depth_head_{}", codebook - 1),
        read_device(ar, &ar.depth.logits, 0, 2048)?,
    );
    let mut hidden = Vec::new();
    for branch in 0..2 {
        hidden.extend(read_device(
            ar,
            &ar.depth.outputs,
            branch * 8 * 4096,
            (codebook + 1) * 4096,
        )?);
    }
    values.insert(format!("ar_depth_hidden_{codebook}"), hidden);
    for (index, layer) in ar.depth.layers.iter().enumerate() {
        for keys in [true, false] {
            let mut flat = Vec::new();
            for (k, v) in &layer.cache {
                let buffer = if keys { k } else { v };
                for head in 0..16 {
                    flat.extend(read_device(ar, buffer, (head * 16 + codebook) * 256, 256)?);
                }
            }
            values.insert(
                format!(
                    "ar_depth_kv_{index}_{codebook}_{}",
                    if keys { "keys" } else { "values" }
                ),
                flat,
            );
        }
    }
    Ok(values)
}

fn depth_reference(
    ar: &mut Runtime,
    bf16_root: &Path,
    oracle: &Path,
    frozen: &serde_json::Value,
) -> Result<usize> {
    let schedule: Vec<u32> = serde_json::from_slice(&std::fs::read(bf16_root.join("CODES.json"))?)?;
    ensure!(schedule.len() == 208, "Runner FAIL depth schedule extent");
    let mut defects = 0;
    ar.depth_begin(schedule[0] - 151675)?;
    ar.depth_append(1, schedule[1])?;
    let correct = read_device(ar, &ar.depth.sequence, 2 * 4096, 4096)?;
    ar.depth_append(2, schedule[1])?;
    let wrong = read_device(ar, &ar.depth.sequence, 3 * 4096, 4096)?;
    let offset_error = correct
        .iter()
        .zip(&wrong)
        .map(|(&a, &b)| f64::from((a - b).abs()))
        .fold(0.0f64, f64::max);
    let offset_bound = frozen["cells"]["ar_projection_2"]["bound"]["max"]
        .as_f64()
        .context("Runner FAIL projection bound")?;
    let detected = offset_error > offset_bound;
    defects += usize::from(!detected);
    println!(
        "{} music3_depth_offset_control max={offset_error} bound={offset_bound}",
        if detected { "PASS" } else { "DEFECT" }
    );
    for cached in [false, true] {
        let mut stats = BTreeMap::new();
        for frame in 0..=25 {
            let file = format!("frame-{frame:05}.safetensors");
            let hidden = read(bf16_root, &file, "ar_global_last_hidden")?
                .into_iter()
                .map(bf16::from_f32)
                .collect::<Vec<_>>();
            ar.device.stream.memcpy_htod(&hidden, &mut ar.work.last)?;
            ar.depth_begin(schedule[frame * 8] - 151675)?;
            for codebook in 1..8 {
                ar.depth_step(codebook, cached)?;
                for (key, value) in depth_snapshot(ar, codebook)? {
                    compare(&mut stats, &key, &value, &read(oracle, &file, &key)?)?;
                }
                if codebook < 7 {
                    ar.depth_append(codebook, schedule[frame * 8 + codebook])?;
                }
            }
            for position in 0..8 {
                let key = format!("ar_projection_{position}");
                let mut values = Vec::new();
                for branch in 0..2 {
                    values.extend(read_device(
                        ar,
                        &ar.depth.sequence,
                        (branch * 8 + position) * 4096,
                        4096,
                    )?);
                }
                compare(&mut stats, &key, &values, &read(oracle, &file, &key)?)?;
            }
        }
        for (key, cell) in stats {
            let max = frozen["cells"][&key]["bound"]["max"]
                .as_f64()
                .context("Runner FAIL depth max bound")?;
            let rmse = frozen["cells"][&key]["bound"]["rmse"]
                .as_f64()
                .context("Runner FAIL depth RMSE bound")?;
            let distance = (cell.squared / cell.count as f64).sqrt();
            let pass = cell.max <= max && distance <= rmse;
            defects += usize::from(!pass);
            println!(
                "{} music3_depth_cell cached={cached} key={key} max={} rmse={distance} bound_max={max} bound_rmse={rmse}",
                if pass { "PASS" } else { "DEFECT" },
                cell.max
            );
        }
    }
    Ok(defects)
}
