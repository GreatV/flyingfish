use super::*;
use anyhow::Context;
use safetensors::{Dtype, SafeTensors};

/// Per modality (all, video, audio, text): `rel_l2` and `max_abs` limits, 2 × the BF16-vs-F32
/// floor of the publisher layer measured before this gate.
type Limits = [(f64, f64); 4];
/// 1 latent frame at 512x896 (1792 video), 25 audio, 151 text tokens, seed 7.
const PRODUCTION: Limits = [
    (9.0038e-3, 0.51120),
    (8.4898e-3, 0.106152),
    (8.1708e-3, 0.106832),
    (9.1924e-3, 0.51120),
];
/// Latent (1, 4, 6) = 24 video, 7 audio, 11 text tokens, seed 7.
const SMALL: Limits = [
    (1.00402e-2, 0.37044),
    (1.17686e-2, 0.068968),
    (8.2120e-3, 0.091992),
    (1.00164e-2, 0.37044),
];
/// Attention with sinks at 16 and 37 keys: `rel_l2` and `max_abs` limits, 2 × the op floor.
const SINK16: (f64, f64) = (5.8640e-3, 0.099412);
const SINK37: (f64, f64) = (5.9992e-3, 0.087836);

use crate::test_support::env;

fn values(tensors: &SafeTensors<'_>, name: &str) -> Result<Vec<f64>> {
    let t = tensors.tensor(name)?;
    let data = t.data();
    Ok(match t.dtype() {
        Dtype::F32 => f32s(data).into_iter().map(f64::from).collect(),
        Dtype::BF16 => bf16s(data).into_iter().map(f64::from).collect(),
        Dtype::I64 => data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b) as f64)
            .collect(),
        other => anyhow::bail!("fixture tensor {name} has dtype {other:?}"),
    })
}

/// `(rel_l2, max_abs)` of `candidate` against `reference`.
fn distance(candidate: &[f64], reference: &[f64]) -> (f64, f64) {
    let (mut diff, mut norm, mut max) = (0.0f64, 0.0f64, 0.0f64);
    for (&c, &r) in candidate.iter().zip(reference) {
        let d = c - r;
        diff += d * d;
        norm += r * r;
        max = max.max(d.abs());
    }
    ((diff / norm).sqrt(), max)
}

/// Contiguous `(start, rows, modality)` ranges of a video | audio | text mapping.
fn modality_ranges(mapping: &[f64]) -> Result<Vec<(usize, usize, usize)>> {
    let mut ranges: Vec<(usize, usize, usize)> = Vec::new();
    for (row, &m) in mapping.iter().enumerate() {
        let m = m as usize;
        match ranges.last_mut() {
            Some((_, len, last)) if *last == m => *len += 1,
            _ => {
                ensure!(
                    ranges.last().is_none_or(|&(_, _, last)| last < m) && m < 3,
                    "fixture mapping is not grouped video | audio | text"
                );
                ranges.push((row, 1, m));
            }
        }
    }
    Ok(ranges)
}

/// Per-modality distances (all, video, audio, text) of one layer output.
fn layer_distances(
    candidate: &[f32],
    reference: &[f64],
    ranges: &[(usize, usize, usize)],
    wide: usize,
) -> [(f64, f64); 4] {
    let candidate: Vec<f64> = candidate.iter().map(|&v| f64::from(v)).collect();
    let mut out = [distance(&candidate, reference); 4];
    for &(start, len, m) in ranges {
        let span = start * wide..(start + len) * wide;
        out[m + 1] = distance(&candidate[span.clone()], &reference[span]);
    }
    out
}

fn layer_gate(layer: &Layer, fixture: &Path, limits: &Limits, label: &str) -> Result<bool> {
    let bytes = std::fs::read(fixture).with_context(|| format!("read {}", fixture.display()))?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    let mapping = values(&tensors, "mapping")?;
    let hidden: Vec<bf16> = bf16s(tensors.tensor("hidden")?.data());
    let rope: Vec<f32> = f32s(tensors.tensor("rope")?.data());
    let reference = values(&tensors, "output")?;
    let ranges = modality_ranges(&mapping)?;
    ensure!(
        ranges.len() == 3,
        "{label}: fixture lacks one of video, audio, text"
    );
    let wide = hidden.len() / mapping.len();
    let names = ["all", "video", "audio", "text"];
    let out = layer.forward(&hidden, &rope, (&ranges, &[(0, mapping.len())]), None)?;
    let mut pass = true;
    for (i, &(rel, max)) in layer_distances(&out, &reference, &ranges, wide)
        .iter()
        .enumerate()
    {
        let ok = rel <= limits[i].0 && max <= limits[i].1;
        pass &= ok;
        println!(
            "MAGI2_LAYER0 shape={label} modality={} rel_l2={rel:.4e} max_abs={max:.4e} limit=({:.4e}, {:.4e}) {}",
            names[i],
            limits[i].0,
            limits[i].1,
            if ok { "PASS" } else { "FAIL" }
        );
    }
    let swapped: Vec<(usize, usize, usize)> = ranges
        .iter()
        .map(|&(start, len, m)| (start, len, [2, 1, 0][m]))
        .collect();
    let control = layer.forward(&hidden, &rope, (&swapped, &[(0, mapping.len())]), None)?;
    let mut discriminates = true;
    for (i, &(rel, _)) in layer_distances(&control, &reference, &ranges, wide)
        .iter()
        .enumerate()
    {
        discriminates &= rel > limits[i].0;
        println!(
            "MAGI2_LAYER0_CONTROL shape={label} swap=video_text modality={} rel_l2={rel:.4e} limit={:.4e}",
            names[i], limits[i].0
        );
    }
    ensure!(
        discriminates,
        "{label}: the video/text swap control stays within a limit"
    );
    Ok(pass)
}

#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_PREVIEW, FF_MAGI2_CONFIG, FF_MAGI2_LAYER0_PRODUCTION, FF_MAGI2_LAYER0_SMALL"]
fn magi2_layer0_matches_the_publisher_layer() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let runtime = std::env::temp_dir().join(format!("ff-magi2-layer0-{}", std::process::id()));
    std::fs::create_dir(&runtime)?;
    let result = (|| -> Result<bool> {
        let layer = Layer::open(
            &env("FF_MAGI2_PREVIEW")?,
            &env("FF_MAGI2_CONFIG")?,
            0,
            0,
            &runtime,
        )?;
        ensure!(
            layer.sets() == 3,
            "layer 0 holds {} weight sets",
            layer.sets()
        );
        ensure!(
            !layer.runtime_half(),
            "FP16-storage limits are frozen from the CPU FP16 floor before an sm75 run"
        );
        let production = layer_gate(
            &layer,
            &env("FF_MAGI2_LAYER0_PRODUCTION")?,
            &PRODUCTION,
            "production",
        )?;
        let small = layer_gate(&layer, &env("FF_MAGI2_LAYER0_SMALL")?, &SMALL, "small")?;
        Ok(production && small)
    })();
    std::fs::remove_dir_all(&runtime)?;
    let pass = result?;
    println!("MAGI2_LAYER0 {}", if pass { "PASS" } else { "FAIL" });
    ensure!(pass, "MAGI-2 layer 0 exceeds a frozen limit");
    Ok(())
}

/// Teacher-forced per-layer gate on the small two-sequence publisher run (latent 1x4x6, 7 audio,
/// 11 cond and 5 uncond text tokens, t 0.7, seed 7): each of the 40 layers runs on the BF16
/// publisher's input to that layer. Per modality, `rel_l2` stays within 2 x the F32 publisher floor
/// on that layer; `max_abs` stays within 2 x the layer floor on dense layers and 2 x the maximum
/// MoE-layer floor on MoE layers. Controls: one-sequence attention on layer 0 and zeroed router
/// gate on the first MoE layer each exceed their layer's limit.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_PREVIEW, FF_MAGI2_CONFIG, FF_MAGI2_MODEL_LAYERS"]
fn magi2_layers_match_the_publisher_layers_teacher_forced() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let dir = env("FF_MAGI2_MODEL_LAYERS")?;
    let read = |name: &str| -> Result<Vec<u8>> {
        let path = dir.join(name);
        std::fs::read(&path).with_context(|| format!("read {}", path.display()))
    };
    let (chain, layers_bf16, layers_f32, layers_one) = (
        read("bf16-chain.safetensors")?,
        read("bf16-layers.safetensors")?,
        read("f32-teacher.safetensors.layers.safetensors")?,
        read("one-sequence-teacher.safetensors.layers.safetensors")?,
    );
    let (chain, layers_bf16, layers_f32, layers_one) = (
        SafeTensors::deserialize(&chain)?,
        SafeTensors::deserialize(&layers_bf16)?,
        SafeTensors::deserialize(&layers_f32)?,
        SafeTensors::deserialize(&layers_one)?,
    );
    let mapping = values(&chain, "token_mapping")?;
    let lengths: Vec<usize> = values(&chain, "lengths")?
        .iter()
        .map(|&n| n as usize)
        .collect();
    let rope: Vec<f32> = f32s(chain.tensor("rope")?.data());
    let mut sequences = Vec::new();
    let mut ranges = Vec::new();
    for &len in &lengths {
        let start = sequences.last().map_or(0, |&(s, l)| s + l);
        sequences.push((start, len));
        for (first, rows, m) in modality_ranges(&mapping[start..start + len])? {
            ranges.push((start + first, rows, m));
        }
    }
    ensure!(
        sequences.len() == 2 && ranges.len() == 6,
        "RUNNER_FAIL the fixture is not two video | audio | text sequences"
    );
    let rows = mapping.len();
    // Per-modality distances over both sequences: all, video, audio, text.
    let distances = |candidate: &[f64], reference: &[f64]| -> [(f64, f64); 4] {
        let wide = reference.len() / rows;
        let mut out = [distance(candidate, reference); 4];
        for m in 0..3 {
            let (mut c, mut r) = (Vec::new(), Vec::new());
            for &(start, len, modality) in &ranges {
                if modality == m {
                    c.extend_from_slice(&candidate[start * wide..(start + len) * wide]);
                    r.extend_from_slice(&reference[start * wide..(start + len) * wide]);
                }
            }
            out[m + 1] = distance(&c, &r);
        }
        out
    };
    let preview = env("FF_MAGI2_PREVIEW")?;
    let config = env("FF_MAGI2_CONFIG")?;
    let spec = crate::models::magi2::Magi2Spec::read(&config)?;
    let runtime = std::env::temp_dir().join(format!("ff-magi2-layers-{}", std::process::id()));
    std::fs::create_dir(&runtime)?;
    let names = ["all", "video", "audio", "text"];
    let mut moe_floor_max = [0.0f64; 4];
    for &i in &spec.moe.layers {
        let floor = distances(
            &values(&layers_f32, &format!("out.{i}"))?,
            &values(&layers_bf16, &format!("out.{i}"))?,
        );
        for (acc, (_, max)) in moe_floor_max.iter_mut().zip(floor) {
            *acc = acc.max(max);
        }
    }
    let result = (|| -> Result<bool> {
        let mut pass = true;
        for i in 0..spec.layers {
            let mut layer = Layer::open(&preview, &config, i, 0, &runtime)?;
            ensure!(
                !layer.runtime_half(),
                "FP16-storage limits are frozen from the CPU FP16 floor before an sm75 run"
            );
            let input: Vec<bf16> = bf16s(layers_bf16.tensor(&format!("in.{i}"))?.data());
            let reference = values(&layers_bf16, &format!("out.{i}"))?;
            let floor = distances(&values(&layers_f32, &format!("out.{i}"))?, &reference);
            let is_moe = spec.moe.layers.contains(&i);
            let mut pool = if is_moe {
                Some(ExpertPool::fit(&layer, rows)?)
            } else {
                None
            };
            let out = layer.forward(&input, &rope, (&ranges, &sequences), pool.as_mut())?;
            let out: Vec<f64> = out.iter().map(|&v| f64::from(v)).collect();
            for (m, ((rel, max), (floor_rel, floor_max))) in distances(&out, &reference)
                .into_iter()
                .zip(floor)
                .enumerate()
            {
                // 2026-12-04: MoE router ties below 1 BF16 ULP flip top-k; the publisher's CUDA BF16 run fails the per-layer max_abs floor.
                let max_limit = 2.0 * if is_moe { moe_floor_max[m] } else { floor_max };
                let ok = rel <= 2.0 * floor_rel && max <= max_limit;
                pass &= ok;
                println!(
                    "MAGI2_LAYER_TF layer={i} modality={} rel_l2={rel:.4e} max_abs={max:.4e} limit=({:.4e}, {max_limit:.4e}) {}",
                    names[m],
                    2.0 * floor_rel,
                    if ok { "PASS" } else { "FAIL" }
                );
            }
            if i == 0 {
                let control = distances(&values(&layers_one, "out.0")?, &reference);
                let detected = control[0].0 > 2.0 * floor[0].0;
                println!(
                    "MAGI2_LAYER_TF_CONTROL layer=0 one_sequence rel_l2={:.4e} limit={:.4e} detected={detected}",
                    control[0].0,
                    2.0 * floor[0].0
                );
                ensure!(
                    detected,
                    "the one_sequence control stays within layer 0's limit"
                );
            }
            if spec.moe.layers.first() == Some(&i) {
                let Home::Device(w) = &mut layer.home else {
                    anyhow::bail!("MoE control layer {i} is not device-resident");
                };
                let Mlp::Moe(moe) = &mut w.mlp else {
                    anyhow::bail!("MoE control layer {i} has no MoE weights");
                };
                layer.rt.device.stream.memset_zeros(&mut moe.gate)?;
                let perturbed =
                    layer.forward(&input, &rope, (&ranges, &sequences), pool.as_mut())?;
                let perturbed: Vec<f64> = perturbed.iter().map(|&v| f64::from(v)).collect();
                let control = distances(&perturbed, &reference)[0];
                let detected = control.0 > 2.0 * floor[0].0 || control.1 > 2.0 * moe_floor_max[0];
                println!(
                    "MAGI2_LAYER_TF_CONTROL layer={i} zero_router_gate rel_l2={:.4e} max_abs={:.4e} limit=({:.4e}, {:.4e}) detected={detected}",
                    control.0,
                    control.1,
                    2.0 * floor[0].0,
                    2.0 * moe_floor_max[0]
                );
                ensure!(
                    detected,
                    "the zero_router_gate control stays within layer {i}'s limit"
                );
            }
        }
        Ok(pass)
    })();
    std::fs::remove_dir_all(&runtime)?;
    let pass = result?;
    println!("MAGI2_LAYERS_TF {}", if pass { "PASS" } else { "FAIL" });
    ensure!(pass, "a MAGI-2 layer exceeds its teacher-forced limit");
    Ok(())
}

/// F64 attention whose softmax denominator also carries `exp(sink[h])`, bidirectional.
fn sink_attention_reference(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    sinks: &[f64],
    (keys, heads, dim): (usize, usize, usize),
) -> Vec<f64> {
    let scale = (dim as f64).powf(-0.5);
    let mut out = vec![0.0; keys * heads * dim];
    assert_eq!(sinks.len(), heads);
    for (h, &sink) in sinks.iter().enumerate() {
        for i in 0..keys {
            let at = |t: usize| (t * heads + h) * dim;
            let scores: Vec<f64> = (0..keys)
                .map(|j| (0..dim).map(|d| q[at(i) + d] * k[at(j) + d]).sum::<f64>() * scale)
                .collect();
            let max = scores.iter().copied().fold(sink, f64::max);
            let weights: Vec<f64> = scores.iter().map(|&s| (s - max).exp()).collect();
            let denominator = weights.iter().sum::<f64>() + (sink - max).exp();
            for d in 0..dim {
                out[at(i) + d] =
                    (0..keys).map(|j| weights[j] * v[at(j) + d]).sum::<f64>() / denominator;
            }
        }
    }
    out
}

/// Runs the bidirectional D128 prefill with F32 sinks on BF16-rounded q, k, v `[keys, heads, dim]`.
fn sink_attention_candidate(
    device: &Device,
    (q, k, v): (&[f64], &[f64], &[f64]),
    sinks: &[f32],
    (keys, heads, dim): (usize, usize, usize),
) -> Result<Vec<f64>> {
    let s = &device.stream;
    let token_major: Vec<bf16> = q.iter().map(|&x| bf16::from_f64(x)).collect();
    let head_major = |x: &[f64]| -> Vec<bf16> {
        let mut out = vec![bf16::ZERO; keys * heads * dim];
        for t in 0..keys {
            for h in 0..heads {
                for d in 0..dim {
                    out[(h * keys + t) * dim + d] = bf16::from_f64(x[(t * heads + h) * dim + d]);
                }
            }
        }
        out
    };
    let q_dev = s.clone_htod(&token_major)?;
    let k_dev = s.clone_htod(&head_major(k))?;
    let v_dev = s.clone_htod(&head_major(v))?;
    let sinks_dev = s.clone_htod(sinks)?;
    let mut out = s.alloc_zeros::<bf16>(keys * heads * dim)?;
    let mut flash = Flash::new(s.clone(), keys, heads, heads, dim)?;
    flash.run_masked(Query {
        q: &q_dev,
        q_row_stride: heads * dim,
        k: &k_dev,
        v: &v_dev,
        out: &mut out,
        shape: Shape {
            rows: keys,
            start: 0,
            q_heads: heads,
            kv_heads: heads,
            capacity: keys,
            head_dim: dim,
            causal: false,
            window_left: None,
        },
        keys,
        prefix: None,
        image_blocks: None,
    })?;
    flash.apply_sinks_f32(&sinks_dev, (&mut out, 0), keys, heads)?;
    Ok(s.clone_dtoh(&out)?.into_iter().map(f64::from).collect())
}

#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_SINK16, FF_MAGI2_SINK37"]
fn magi2_attention_sink_matches_the_definition() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let mut pass = true;
    for (key, limit) in [("FF_MAGI2_SINK16", SINK16), ("FF_MAGI2_SINK37", SINK37)] {
        let bytes = std::fs::read(env(key)?)?;
        let tensors = SafeTensors::deserialize(&bytes)?;
        let shape = tensors.tensor("attn_q")?.shape().to_vec();
        ensure!(shape.len() == 3, "{key}: attn_q is not [keys, heads, dim]");
        let (keys, heads, dim) = (shape[0], shape[1], shape[2]);
        let (q, k, v) = (
            values(&tensors, "attn_q")?,
            values(&tensors, "attn_k")?,
            values(&tensors, "attn_v")?,
        );
        let sinks = values(&tensors, "attn_sinks")?;
        ensure!(
            sinks.len() == heads,
            "{key}: {} sink logits for {heads} heads",
            sinks.len()
        );
        let reference = sink_attention_reference(&q, &k, &v, &sinks, (keys, heads, dim));
        let sinks32: Vec<f32> = sinks.iter().map(|&x| x as f32).collect();
        let candidate =
            sink_attention_candidate(&device, (&q, &k, &v), &sinks32, (keys, heads, dim))?;
        let (rel, max) = distance(&candidate, &reference);
        let ok = rel <= limit.0 && max <= limit.1;
        pass &= ok;
        println!(
            "MAGI2_SINK_OP keys={keys} rel_l2={rel:.4e} max_abs={max:.4e} limit=({:.4e}, {:.4e}) {}",
            limit.0,
            limit.1,
            if ok { "PASS" } else { "FAIL" }
        );
        let control = sink_attention_candidate(
            &device,
            (&q, &k, &v),
            &vec![f32::NEG_INFINITY; heads],
            (keys, heads, dim),
        )?;
        let (control_rel, _) = distance(&control, &reference);
        println!(
            "MAGI2_SINK_OP_CONTROL keys={keys} sinks=-inf rel_l2={control_rel:.4e} limit={:.4e}",
            limit.0
        );
        ensure!(
            control_rel > limit.0,
            "{key}: the no-sinks control stays within the limit"
        );
    }
    println!("MAGI2_SINK_OP {}", if pass { "PASS" } else { "FAIL" });
    ensure!(pass, "MAGI-2 attention with sinks exceeds a frozen limit");
    Ok(())
}

#[test]
fn expert_entries_keep_held_slots_and_evict_in_cursor_order() -> Result<()> {
    let mut entries = Entries::new(4, 0)?;
    let (first, misses) = entries.assign(2, &[1, 5, 9])?;
    ensure!(first == [0, 1, 2] && misses == [(1, 0), (5, 1), (9, 2)]);
    let (second, misses) = entries.assign(2, &[5, 9, 11, 12])?;
    ensure!(
        second == [1, 2, 3, 0] && misses == [(11, 3), (12, 0)],
        "held slots moved or a pass entry was reused: {second:?} {misses:?}"
    );
    let (third, misses) = entries.assign(3, &[5])?;
    ensure!(
        third == [1] && misses == [(5, 1)],
        "layer 3 slot 5 {third:?}"
    );
    let (fourth, misses) = entries.assign(2, &[1, 5])?;
    ensure!(
        fourth == [2, 3] && misses == [(1, 2), (5, 3)],
        "evicted holdings answered: {fourth:?} {misses:?}"
    );
    ensure!(entries.assign(2, &[1, 2, 3, 4, 6]).is_err());
    ensure!(entries.assign(2, &[6, 2]).is_err());
    entries.clear();
    let (_, misses) = entries.assign(2, &[1])?;
    ensure!(misses.len() == 1, "a cleared pool answered a holding");
    Ok(())
}

/// Entries per pass of the split pool, below the layer-2 routed union of the production shape.
const SPLIT_ENTRIES: usize = 512;

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_PREVIEW, FF_MAGI2_CONFIG, FF_MAGI2_MOE_PRODUCTION"]
fn magi2_moe_layer_streams_experts_through_a_pool() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let runtime = std::env::temp_dir().join(format!("ff-magi2-pool-{}", std::process::id()));
    std::fs::create_dir(&runtime)?;
    let result = (|| -> Result<bool> {
        let layer = Layer::open(
            &env("FF_MAGI2_PREVIEW")?,
            &env("FF_MAGI2_CONFIG")?,
            2,
            0,
            &runtime,
        )?;
        let fixture = env("FF_MAGI2_MOE_PRODUCTION")?;
        let bytes = std::fs::read(&fixture)?;
        let tensors = SafeTensors::deserialize(&bytes)?;
        let mapping = values(&tensors, "mapping")?;
        let hidden: Vec<bf16> = bf16s(tensors.tensor("hidden")?.data());
        let rope: Vec<f32> = f32s(tensors.tensor("rope")?.data());
        let ranges = modality_ranges(&mapping)?;
        let mut full = ExpertPool::fit(&layer, mapping.len())?;
        let first = bits(&layer.forward(
            &hidden,
            &rope,
            (&ranges, &[(0, mapping.len())]),
            Some(&mut full),
        )?);
        let union = full.loaded();
        ensure!(
            full.capacity() as u64 >= union,
            "the fitted pool of {} entries holds less than the routed union {union}",
            full.capacity()
        );
        let second = bits(&layer.forward(
            &hidden,
            &rope,
            (&ranges, &[(0, mapping.len())]),
            Some(&mut full),
        )?);
        let reloaded = full.loaded() - union;
        let capacity = full.capacity();
        let held: Vec<usize> = (0..capacity)
            .filter(|&e| full.tags.tags[e].is_some())
            .take(2)
            .collect();
        ensure!(
            held.len() == 2,
            "the fitted pool holds fewer than two slots"
        );
        let (a, b) = (held[0], held[1]);
        let (tag_a, tag_b) = (full.tags.tags[a], full.tags.tags[b]);
        full.tags.tags[a] = tag_b;
        full.tags.tags[b] = tag_a;
        full.tags.held.insert(tag_a.context("tag a")?, b);
        full.tags.held.insert(tag_b.context("tag b")?, a);
        let before = full.loaded();
        let control = bits(&layer.forward(
            &hidden,
            &rope,
            (&ranges, &[(0, mapping.len())]),
            Some(&mut full),
        )?);
        let control_reloaded = full.loaded() - before;
        drop(full);
        println!(
            "MAGI2_EXPERT_POOL_CONTROL swapped_entries=({a}, {b}) reloaded={control_reloaded} differs={}",
            control != first
        );
        ensure!(
            control != first && control_reloaded == 0,
            "swapped holdings leave the output unchanged or were reread"
        );
        let mut split = ExpertPool::new(&layer, SPLIT_ENTRIES, SPLIT_ENTRIES)?;
        let parted = bits(&layer.forward(
            &hidden,
            &rope,
            (&ranges, &[(0, mapping.len())]),
            Some(&mut split),
        )?);
        let passes = union.div_ceil(SPLIT_ENTRIES as u64);
        let pass = first == second && first == parted && reloaded == 0 && passes >= 3;
        println!(
            "MAGI2_EXPERT_POOL capacity={capacity} union={union} reloaded={reloaded} split={SPLIT_ENTRIES} passes={passes} split_loaded={} second_identical={} split_identical={}",
            split.loaded(),
            first == second,
            first == parted
        );
        Ok(pass)
    })();
    std::fs::remove_dir_all(&runtime)?;
    let pass = result?;
    println!("MAGI2_EXPERT_POOL {}", if pass { "PASS" } else { "FAIL" });
    ensure!(
        pass,
        "MAGI-2 expert pool changes the layer output or rereads held slots"
    );
    Ok(())
}

#[test]
fn union_overlap_and_kept_entries() -> Result<()> {
    ensure!(overlap(&[1, 3, 5, 9], &[0, 3, 4, 5, 10]) == 2);
    ensure!(overlap(&[], &[1, 2]) == 0 && overlap(&[2, 4], &[2, 4]) == 2);
    let mut entries = Entries::new(4, 0)?;
    entries.assign(2, &[1, 2, 3, 4])?;
    let (got, misses) = entries.assign_avoiding(3, &[7], &[0, 1])?;
    ensure!(
        got == [2] && misses == [(7, 2)],
        "kept entries reassigned: {got:?} {misses:?}"
    );
    ensure!(
        entries.held.contains_key(&(2, 1)) && entries.held.contains_key(&(2, 2)),
        "layer 2 holdings evicted from kept entries"
    );
    ensure!(entries.assign_avoiding(3, &[9, 10, 11], &[0, 1]).is_err());
    Ok(())
}

#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_PREVIEW, FF_MAGI2_CONFIG, FF_MAGI2_MOE_PRODUCTION"]
fn magi2_expert_host_cache_keeps_bits_and_serves_repeats() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let runtime = std::env::temp_dir().join(format!("ff-magi2-host-{}", std::process::id()));
    std::fs::create_dir(&runtime)?;
    let result = (|| -> Result<bool> {
        let layer = Layer::open(
            &env("FF_MAGI2_PREVIEW")?,
            &env("FF_MAGI2_CONFIG")?,
            2,
            0,
            &runtime,
        )?;
        let bytes = std::fs::read(env("FF_MAGI2_MOE_PRODUCTION")?)?;
        let tensors = SafeTensors::deserialize(&bytes)?;
        let mapping = values(&tensors, "mapping")?;
        let hidden: Vec<bf16> = bf16s(tensors.tensor("hidden")?.data());
        let rope: Vec<f32> = f32s(tensors.tensor("rope")?.data());
        let ranges = modality_ranges(&mapping)?;
        let fitted = {
            let mut pool = ExpertPool::fit(&layer, mapping.len())?;
            bits(&layer.forward(
                &hidden,
                &rope,
                (&ranges, &[(0, mapping.len())]),
                Some(&mut pool),
            )?)
        };
        let slots = 12 * 256;
        let mut pool = ExpertPool::new(&layer, SPLIT_ENTRIES, slots)?;
        let first = bits(&layer.forward(
            &hidden,
            &rope,
            (&ranges, &[(0, mapping.len())]),
            Some(&mut pool),
        )?);
        let after_first = pool.counters()[&2];
        let second = bits(&layer.forward(
            &hidden,
            &rope,
            (&ranges, &[(0, mapping.len())]),
            Some(&mut pool),
        )?);
        let c = pool.counters()[&2];
        let union = after_first.union;
        let second_disk = c.disk_reads - after_first.disk_reads;
        let second_host = c.host_hits - after_first.host_hits;
        println!(
            "MAGI2_HOST_CACHE union={union} first_disk={} second_disk={second_disk} second_host={second_host} second_device={} overlap={} identical_repeat={} identical_fitted={}",
            after_first.disk_reads,
            c.device_hits - after_first.device_hits,
            c.overlap,
            first == second,
            first == fitted
        );
        Ok(first == second
            && first == fitted
            && after_first.disk_reads == union
            && second_disk == 0
            && second_host + (c.device_hits - after_first.device_hits) == union
            && c.overlap == union)
    })();
    std::fs::remove_dir_all(&runtime)?;
    let pass = result?;
    println!("MAGI2_HOST_CACHE {}", if pass { "PASS" } else { "FAIL" });
    ensure!(
        pass,
        "MAGI-2 host expert cache changes bits or rereads cached slots"
    );
    Ok(())
}

#[test]
fn fixed_homes_hit_a_cyclic_stream_larger_than_the_pool() -> Result<()> {
    let step = |entries: &mut Entries| -> Result<usize> {
        let mut misses = 0;
        for pass in (0..16).collect::<Vec<usize>>().chunks(entries.rotating()) {
            misses += entries.assign(2, pass)?.1.len();
        }
        Ok(misses)
    };
    let mut fixed = Entries::new(8, 4)?;
    assert_eq!((step(&mut fixed)?, step(&mut fixed)?), (16, 12));
    // Planted mutant: no fixed homes, the round-robin pool, which misses every slot again.
    let mut cyclic = Entries::new(8, 0)?;
    assert_eq!((step(&mut cyclic)?, step(&mut cyclic)?), (16, 16));
    assert!(Entries::new(4, 4).is_err());
    Ok(())
}

#[test]
fn coalesced_copies_cover_runs_of_consecutive_slots() {
    let pairs = [(4, 10), (5, 11), (6, 12), (9, 13), (10, 14), (0, 3)];
    assert_eq!(contiguous_runs(&pairs), [(4, 10, 3), (9, 13, 2), (0, 3, 1)]);
    // Three tensors a run: 9 copies instead of the 18 a copy per slot and tensor issues.
    assert_eq!(3 * contiguous_runs(&pairs).len(), 9);
    assert_eq!(plane_at(&[10, 20, 30], 8, 2, 3), 8 * (10 + 20) + 3 * 30);
}

#[test]
fn assignment_passes_bound_slots_and_assignments() -> Result<()> {
    // Counts 3, 2, 4, 1, 0, 2 for slots 0..6; slot 4 is not routed.
    let offset = [0, 3, 5, 9, 10, 10, 12];
    let union = [0, 1, 2, 3, 5];
    let passes = assignment_passes(&union, &offset, 3, 5)?;
    assert_eq!(passes, [(0, 2), (2, 4), (4, 5)]);
    for &(a, b) in &passes {
        assert!(offset[union[b - 1] + 1] - offset[union[a]] <= 5);
    }
    let single = assignment_passes(&union, &offset, 1, 5)?;
    assert_eq!(single, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]);
    // A slot of 4 assignments cannot fit a budget of 3.
    assert!(assignment_passes(&union, &offset, 3, 3).is_err());
    Ok(())
}

#[test]
fn forward_bytes_choose_packed_or_split_branches() -> Result<()> {
    let shape = WorkShape {
        hidden: 3072,
        streams: 4,
        heads: 24,
        head_dim: 128,
        dense_ffn: 12_288,
        ffn: 1280,
        route_heads: 12,
        top_k: 6,
        experts: 256,
    };
    // 50,000 B a row of full-row buffers at 116,400 rows, 1,119,879,168 B of 8,192-row pass
    // buffers, and the 3,072-slot count and fill tables and the flag.
    assert_eq!(
        Work::shared_bytes(116_400, shape, 1),
        50_000 * 116_400 + 1_119_879_168 + 2 * 3072 * 4 + 4
    );
    let slot = 1_966_080;
    let (whole, half) = (20_600_000_000, 10_300_000_000);
    // 80 GB, 24 GB after 10.7 GB of weights, and 16 GB after them.
    assert!(!branch_split(70_000_000_000, (whole, half), slot)?);
    assert!(branch_split(13_000_000_000, (whole, half), slot)?);
    assert!(branch_split(4_300_000_000, (whole, half), slot).is_err());
    Ok(())
}

/// Streamed non-expert layer placement reserves the largest current+next layer pair in addition to
/// activation buffers, Flash LSE and step temporaries, for both branch selection and pool sizing.
#[test]
fn streamed_reservation_includes_peak_layer_pair_flash_and_temps() -> Result<()> {
    let spec = Magi2Spec {
        layers: 40,
        hidden: 3072,
        head_dim: 128,
        heads: 24,
        kv_heads: 24,
        video_in: 48,
        audio_in: 64,
        text_in: 5120,
        dense_ffn: 12_288,
        mm_layers: vec![0, 1, 2, 3],
        streams: 4,
        sink_tokens: 1,
        moe: Magi2Moe {
            layers: (2..40).collect(),
            experts: 256,
            top_k: 6,
            heads: 12,
            route_scale: 1.0,
            expert_ffn: 1280,
            shared_ffn: 1280,
            modality_ffn: 1280,
        },
    };
    let page = 2 << 20;
    let dense_mm = streamed_layer_bytes(&spec, 0, page);
    let moe_mm = streamed_layer_bytes(&spec, 2, page);
    let moe_shared = streamed_layer_bytes(&spec, 4, page);
    ensure!(
        dense_mm > moe_mm && moe_mm > moe_shared,
        "layer byte ordering: dense_mm={dense_mm} moe_mm={moe_mm} moe_shared={moe_shared}"
    );
    let resident_pair = streamed_pair_bytes(&spec, &vec![false; spec.layers]);
    ensure!(
        resident_pair == 0,
        "resident placement streamed pair {resident_pair}"
    );
    let all_streamed_pair = streamed_pair_bytes(&spec, &vec![true; spec.layers]);
    ensure!(
        all_streamed_pair == dense_mm + streamed_layer_bytes(&spec, 1, page),
        "all-streamed pair {all_streamed_pair} does not equal dense multimodal pair"
    );
    // Only the trailing MoE pair streamed: scans the full layer order rather than assuming (0, 1).
    let mut tail_only = vec![false; spec.layers];
    tail_only[38] = true;
    tail_only[39] = true;
    ensure!(
        streamed_pair_bytes(&spec, &tail_only) == 2 * moe_shared,
        "trailing streamed pair mismatch"
    );
    let (packed, split, time_channels, slot) = (16_000, 8_000, 64, 1_966_080);
    let act_whole = forward_bytes(&spec, time_channels, packed);
    let act_half = forward_bytes(&spec, time_channels, split);
    let res_whole = forward_reservation_bytes(&spec, time_channels, packed, 0);
    let whole = forward_reservation_bytes(&spec, time_channels, packed, all_streamed_pair);
    let half = forward_reservation_bytes(&spec, time_channels, split, all_streamed_pair);
    ensure!(
        res_whole > act_whole && whole - res_whole == all_streamed_pair,
        "reservation must add streamed pair ({all_streamed_pair}) + Flash LSE + step temps"
    );
    // Free memory that only fits split+streamed+2*slot (above act_whole+2*slot, so accepted as
    // packed without streamed-layer reservation) must switch to split branches under streamed
    // placement; free memory that fits whole+2*slot runs packed.
    let free_fits_split_only = half + 2 * slot;
    ensure!(
        free_fits_split_only >= act_whole + 2 * slot && free_fits_split_only < whole + 2 * slot,
        "test setup requires half+2*slot between act_whole+2*slot and whole+2*slot"
    );
    ensure!(
        !branch_split(free_fits_split_only, (act_whole, act_half), slot)?
            && branch_split(free_fits_split_only, (whole, half), slot)?,
        "streamed reservation must force split when free memory leaves no room for packed + pair"
    );
    ensure!(
        !branch_split(whole + 2 * slot, (whole, half), slot)?,
        "streamed reservation must allow packed when free memory fits whole + 2 slots"
    );
    // Free memory that only fits packed activations + 2 slots must reject rather than OOM on upload.
    let free_barely_packed = act_whole + 2 * slot;
    ensure!(
        !branch_split(free_barely_packed, (act_whole, act_half), slot)?
            && branch_split(free_barely_packed, (whole, half), slot).is_err(),
        "streamed reservation must reject when free memory cannot hold split + streamed pair"
    );
    Ok(())
}

/// `moe_head_expert_ffn_t64` (64-assignment tiles) against `moe_head_expert_ffn` (16) on 70
/// assignments of one slot: every contribution bit-identical.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn expert_ffn_t64_matches_the_16_row_kernel() -> Result<()> {
    use crate::backend::gpu::{LaunchConfig, PushKernelArg};
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let (width, inter, count) = (256usize, 1280usize, 70usize);
    let device = crate::backend::cuda::Device::new(0)?;
    let fp16 = device.info.arch.fp16_stored_half();
    let s = &device.stream;
    let mut state = 0x1234_5678u32;
    let mut next = |scale: f32| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 24) as f32 - 128.0) / 128.0 * scale
    };
    let mut values = |n: usize, scale: f32| -> Vec<u16> {
        (0..n)
            .map(|_| {
                let v = next(scale);
                if fp16 {
                    half::f16::from_f32(v).to_bits()
                } else {
                    bf16::from_f32(v).to_bits()
                }
            })
            .collect()
    };
    let x = s.clone_htod(&values(count * width, 1.0))?;
    let gate = s.clone_htod(&values(width * inter, 0.06))?;
    let up = s.clone_htod(&values(width * inter, 0.06))?;
    let down = s.clone_htod(&values(inter * width, 0.03))?;
    let token = s.clone_htod(&(0..count as i32).collect::<Vec<_>>())?;
    let row = s.clone_htod(&(0..count as i32).collect::<Vec<_>>())?;
    let prob = s.clone_htod(
        &(0..count)
            .map(|i| 0.5 + i as f32 / 256.0)
            .collect::<Vec<_>>(),
    )?;
    let module = crate::backend::cuda::engine::cubin::module(&device.ctx, "moe_ffn")?;
    let run = |name: &str, tile: usize| -> Result<Vec<u16>> {
        let function = module.load_function(name)?;
        crate::backend::cuda::set_max_dynamic_shared_bytes(&function, 65_536)?;
        let starts: Vec<i32> = (0..count).step_by(tile).map(|a| a as i32).collect();
        let counts: Vec<i32> = starts
            .iter()
            .map(|&a| (count - a as usize).min(tile) as i32)
            .collect();
        let n = starts.len();
        let (slots, entries) = (s.clone_htod(&vec![0i32; n])?, s.clone_htod(&vec![0i32; n])?);
        let (starts, counts) = (s.clone_htod(&starts)?, s.clone_htod(&counts)?);
        let mut contrib = s.alloc_zeros::<u16>(count * width)?;
        unsafe {
            s.launch_builder(&function)
                .arg(&x)
                .arg(&gate)
                .arg(&up)
                .arg(&down)
                .arg(&slots)
                .arg(&entries)
                .arg(&starts)
                .arg(&counts)
                .arg(&token)
                .arg(&prob)
                .arg(&row)
                .arg(&mut contrib)
                .arg(&0i64)
                .arg(&1i32)
                .arg(&1i32)
                .arg(&(width as i32))
                .arg(&(inter as i32))
                .launch(LaunchConfig {
                    grid_dim: (n as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 65_536,
                })?;
        }
        Ok(s.clone_dtoh(&contrib)?)
    };
    let (narrow, wide) = (
        run("moe_head_expert_ffn", 16)?,
        run("moe_head_expert_ffn_t64", 64)?,
    );
    let differing = narrow.iter().zip(&wide).filter(|(a, b)| a != b).count();
    let nonzero = wide.iter().filter(|&&b| b != 0).count();
    println!(
        "EXPERT_FFN_T64 fp16={fp16} values={} differing={differing} nonzero={nonzero} {}",
        wide.len(),
        if differing == 0 && nonzero > 0 {
            "PASS"
        } else {
            "FAIL"
        }
    );
    ensure!(
        differing == 0 && nonzero > 0,
        "{differing} contributions differ ({nonzero} nonzero)"
    );
    Ok(())
}

/// Sink attention written at output row 5 of a sentinel-filled buffer against the same attention
/// at row 0: rows `[5, 5 + keys)` bit-identical, rows `[0, 5)` still the sentinel.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn sink_attention_at_a_row_offset_matches_row_zero() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let (keys, heads, dim, row0) = (37usize, 3usize, 128usize, 5usize);
    let device = Device::new(0)?;
    let s = &device.stream;
    let mut state = 0x9e37_79b9u32;
    let mut values = |n: usize| -> Vec<bf16> {
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                bf16::from_f32(((state >> 24) as f32 - 128.0) / 64.0)
            })
            .collect()
    };
    let (q, k, v) = (
        s.clone_htod(&values(keys * heads * dim))?,
        s.clone_htod(&values(heads * keys * dim))?,
        s.clone_htod(&values(heads * keys * dim))?,
    );
    let sinks = s.clone_htod(&[0.75f32, -1.5, 2.25])?;
    let sentinel = bf16::from_f32(-3.0);
    let run = |row0: usize| -> Result<Vec<bf16>> {
        let mut out = s.clone_htod(&vec![sentinel; (row0 + keys) * heads * dim])?;
        let mut flash = Flash::new(s.clone(), keys, heads, heads, dim)?;
        flash.run_masked_with_offsets(
            Query {
                q: &q,
                q_row_stride: heads * dim,
                k: &k,
                v: &v,
                out: &mut out,
                shape: Shape {
                    rows: keys,
                    start: 0,
                    q_heads: heads,
                    kv_heads: heads,
                    capacity: keys,
                    head_dim: dim,
                    causal: false,
                    window_left: None,
                },
                keys,
                prefix: None,
                image_blocks: None,
            },
            [0, 0, 0, row0 * heads * dim],
        )?;
        flash.apply_sinks_f32(&sinks, (&mut out, row0), keys, heads)?;
        Ok(s.clone_dtoh(&out)?)
    };
    let (zero, offset) = (run(0)?, run(row0)?);
    let width = heads * dim;
    let differing = zero
        .iter()
        .zip(&offset[row0 * width..])
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let touched = offset[..row0 * width]
        .iter()
        .filter(|&&x| x != sentinel)
        .count();
    let ok = differing == 0 && touched == 0;
    println!(
        "SINK_ROW_OFFSET values={} differing={differing} prefix_touched={touched} {}",
        zero.len(),
        if ok { "PASS" } else { "FAIL" }
    );
    ensure!(
        ok,
        "{differing} rows differ, {touched} prefix values written"
    );
    Ok(())
}

/// `mhc_mixes_rows_column_first` (4 rows a block) against `mhc_mixes_column_first` (one row a
/// block) on 37 rows of 4 x 3,072 streams: pre, post and comb bit-identical.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn mhc_mixes_rows_match_the_row_kernel() -> Result<()> {
    use crate::backend::gpu::{LaunchConfig, PushKernelArg};
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let (rows, mult, hidden) = (37usize, 4usize, 3072usize);
    let (n, mixes) = (mult * hidden, (2 + mult) * mult);
    let device = crate::backend::cuda::Device::new(0)?;
    let fp16 = device.info.arch.fp16_stored_half();
    let s = &device.stream;
    let mut state = 0x2545_f491u32;
    let mut next = |scale: f32| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 24) as f32 - 128.0) / 128.0 * scale
    };
    let x: Vec<u16> = (0..rows * n)
        .map(|_| {
            let v = next(2.0);
            if fp16 {
                half::f16::from_f32(v).to_bits()
            } else {
                bf16::from_f32(v).to_bits()
            }
        })
        .collect();
    let fns: Vec<f32> = (0..mixes * n).map(|_| next(0.02)).collect();
    let base: Vec<f32> = (0..mixes).map(|_| next(1.0)).collect();
    let (x, fns, base) = (s.clone_htod(&x)?, s.clone_htod(&fns)?, s.clone_htod(&base)?);
    let scale = s.clone_htod(&[0.9f32, 1.1, 0.7])?;
    let run = |module: &str, name: &str, per_block: usize, shared: u32| -> Result<Vec<f32>> {
        let function = crate::backend::cuda::engine::cubin::module(&device.ctx, module)?
            .load_function(name)?;
        let mut pre = s.alloc_zeros::<f32>(rows * mult)?;
        let mut post = s.alloc_zeros::<f32>(rows * mult)?;
        let mut comb = s.alloc_zeros::<f32>(rows * mult * mult)?;
        unsafe {
            s.launch_builder(&function)
                .arg(&x)
                .arg(&fns)
                .arg(&base)
                .arg(&scale)
                .arg(&(mult as i32))
                .arg(&(hidden as i32))
                .arg(&20i32)
                .arg(&1e-12f32)
                .arg(&1e-6f32)
                .arg(&mut pre)
                .arg(&mut post)
                .arg(&mut comb)
                .arg(&(rows as i32))
                .launch(LaunchConfig {
                    grid_dim: (rows.div_ceil(per_block) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: shared,
                })?;
        }
        let mut out = s.clone_dtoh(&pre)?;
        out.extend(s.clone_dtoh(&post)?);
        out.extend(s.clone_dtoh(&comb)?);
        Ok(out)
    };
    let row_shared = (n * 2 + (mixes + mult * mult) * 4) as u32;
    let one = run("mhc", "mhc_mixes_column_first", 1, row_shared)?;
    let four = run("mhc_mixes_rows", "mhc_mixes_rows_column_first", 4, 0)?;
    let differing = one
        .iter()
        .zip(&four)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let finite = four.iter().all(|v| v.is_finite());
    let ok = differing == 0 && finite;
    println!(
        "MHC_MIXES_ROWS fp16={fp16} values={} differing={differing} finite={finite} {}",
        four.len(),
        if ok { "PASS" } else { "FAIL" }
    );
    ensure!(ok, "{differing} coefficients differ (finite={finite})");
    Ok(())
}

/// Every device tensor of `w` in field order, as bytes.
fn weight_bytes(w: &Weights, s: &Arc<CudaStream>) -> Result<Vec<Vec<u8>>> {
    let f = |t: &CudaSlice<f32>| -> Result<Vec<u8>> {
        Ok(s.clone_dtoh(t)?
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect())
    };
    let b = |t: &CudaSlice<bf16>| -> Result<Vec<u8>> {
        Ok(s.clone_dtoh(t)?
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect())
    };
    let mut out = vec![
        f(&w.attention_norm)?,
        b(&w.linear_g)?,
        b(&w.linear_qkv)?,
        b(&w.linear_proj)?,
        f(&w.q_norm)?,
        f(&w.k_norm)?,
        f(&w.sinks)?,
        f(&w.mlp_norm)?,
    ];
    match &w.mlp {
        Mlp::Dense { up_gate, down } => out.extend([b(up_gate)?, b(down)?]),
        Mlp::Moe(m) => out.extend([
            b(&m.split)?,
            b(&m.merge)?,
            b(&m.shared_fc1)?,
            b(&m.shared_fc2)?,
            b(&m.modality_fc1)?,
            b(&m.modality_fc2)?,
            f(&m.gate)?,
            f(&m.bias)?,
        ]),
    }
    for site in &w.sites {
        for t in &site.fns {
            out.push(f(t)?);
        }
        out.extend([f(&site.base)?, f(&site.scale)?]);
    }
    Ok(out)
}

/// Layer 0 (dense) and the first MoE layer uploaded from pinned host memory and from the
/// checkpoint against the resident upload: every tensor byte-identical. Control: layer 1's
/// resident tensors differ from layer 0's.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_PREVIEW, FF_MAGI2_CONFIG"]
fn streamed_weights_match_the_resident_weights() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let runtime = std::env::temp_dir().join(format!("ff-magi2-streamed-{}", std::process::id()));
    std::fs::create_dir(&runtime)?;
    let result = (|| -> Result<()> {
        let preview = env("FF_MAGI2_PREVIEW")?;
        let spec = Magi2Spec::read(&env("FF_MAGI2_CONFIG")?)?;
        let checkpoint = MappedCheckpoint::open(&preview)?;
        let manifest = checkpoint.magi2_preview_manifest(&spec)?;
        let rt = Runtime::new(0, &runtime)?;
        let s = rt.device.upload.clone();
        let source = (&spec, &checkpoint, &manifest);
        let resident = |layer: usize| -> Result<Vec<Vec<u8>>> {
            let l = Layer::load(rt.clone(), source, &preview, (layer, Placement::Device))?;
            weight_bytes(l.resident().context("resident weights")?, &rt.device.stream)
        };
        let moe = *spec.moe.layers.first().context("no MoE layer")?;
        let mut pass = true;
        for layer in [0, moe] {
            let reference = resident(layer)?;
            for placement in [Placement::Pinned, Placement::Mapped] {
                let l = Layer::load(rt.clone(), source, &preview, (layer, placement))?;
                let w = l
                    .streamed((&spec, &checkpoint), &s)?
                    .context("streamed weights")?;
                s.synchronize()?;
                let got = weight_bytes(&w, &s)?;
                let differing = reference.iter().zip(&got).filter(|(a, b)| a != b).count();
                let ok = got.len() == reference.len() && differing == 0;
                pass &= ok;
                println!(
                    "MAGI2_STREAMED layer={layer} placement={placement:?} tensors={} differing={differing} {}",
                    got.len(),
                    if ok { "PASS" } else { "FAIL" }
                );
            }
        }
        let control = resident(0)? != resident(1)?;
        println!("MAGI2_STREAMED control layer0!=layer1 {control}");
        ensure!(control, "layers 0 and 1 upload identical tensors");
        ensure!(pass, "a streamed upload differs from the resident upload");
        Ok(())
    })();
    std::fs::remove_dir_all(&runtime)?;
    result
}

#[test]
#[ignore = "requires GPU window; exercises MAGI-2 Runtime fault_modules and mhc_update"]
fn magi2_mhc_fp16_store_fault_detected_gpu() -> Result<()> {
    use crate::backend::cuda::engine::contracts::TensorMut;
    use crate::backend::cuda::engine::cubin;
    use crate::backend::cuda::ops::mhc::{HcCombOrientation, HcRounding, HcUpdate};
    crate::test_support::gpu_window("GPU window not granted")?;
    let runtime = crate::test_support::TempDir::new("magi2-mhc-fault")?;
    let rt = Runtime::new(0, runtime.path())?;
    let fault_mod = |target: &str| -> Result<&Arc<CudaModule>> {
        rt.fault_modules
            .iter()
            .find(|(name, _)| *name == target)
            .map(|(_, module)| module)
            .with_context(|| format!("missing fault module {target}"))
    };
    ensure!(
        Arc::ptr_eq(fault_mod("mhc")?, rt.mhc.module()),
        "fault_modules[\"mhc\"] is not the CudaModule bound by MhcOps"
    );
    ensure!(
        Arc::ptr_eq(fault_mod("moe_route")?, &rt.route_module),
        "fault_modules[\"moe_route\"] is not the CudaModule bound by routing kernels"
    );
    if rt.half {
        let separate = cubin::module(&rt.device.ctx, "mhc")?;
        ensure!(
            !Arc::ptr_eq(&separate, rt.mhc.module()),
            "below sm80 cubin::module must load a distinct instance per call"
        );
    }
    let s = rt.device.stream.clone();
    let encode = |v: f32| -> bf16 {
        if rt.half {
            bf16::from_bits(half::f16::from_f32(v).to_bits())
        } else {
            bf16::from_f32(v)
        }
    };
    let (rows, mult, hidden) = (1u32, 2u32, 8u32);
    let post_dev = s.clone_htod(&[1.0f32, 0.0])?;
    let comb_dev = s.clone_htod(&[1.0f32, 0.0, 0.0, 1.0])?;
    let run_case = |value: f32| -> Result<(Result<()>, Vec<f32>)> {
        let sub_dev = s.clone_htod(&vec![encode(value); hidden as usize])?;
        let res_dev = s.clone_htod(&vec![encode(value); (mult * hidden) as usize])?;
        let out_dev = s.alloc_zeros::<bf16>((mult * hidden) as usize)?;
        rt.prepare_faults(&s)?;
        let mut out_view = TensorMut(view(
            &out_dev,
            &s,
            0,
            [rows, mult, hidden],
            [u64::from(mult * hidden), u64::from(hidden), 1],
        )?);
        rt.mhc.update(
            &s,
            view(&sub_dev, &s, 0, [rows, hidden], [u64::from(hidden), 1])?,
            view(
                &res_dev,
                &s,
                0,
                [rows, mult, hidden],
                [u64::from(mult * hidden), u64::from(hidden), 1],
            )?,
            HcUpdate {
                post: view(&post_dev, &s, 0, [rows, mult], [u64::from(mult), 1])?,
                comb: view(
                    &comb_dev,
                    &s,
                    0,
                    [rows, mult, mult],
                    [u64::from(mult * mult), u64::from(mult), 1],
                )?,
                rounding: HcRounding::Fp32,
                orientation: HcCombOrientation::Plain,
            },
            &mut out_view,
        )?;
        let verdict = rt.finish_faults(&s, "MAGI-2 mhc fault gate");
        s.synchronize()?;
        let out = rt.widen(&s.clone_dtoh(&out_dev)?);
        Ok((verdict, out))
    };
    let (ok_verdict, ok_out) = run_case(1.0)?;
    ok_verdict?;
    ensure!(
        ok_out[..hidden as usize].iter().all(|&v| v == 2.0),
        "in-range mhc_update mismatch: {:?}",
        &ok_out[..hidden as usize]
    );
    let (over_verdict, over_out) = run_case(40_000.0)?;
    if rt.half {
        let err = over_verdict.expect_err("sm75 mhc_update FP16 store overflow went undetected");
        ensure!(
            format!("{err:#}").contains("mhc"),
            "sm75 overflow error did not name mhc module: {err:#}"
        );
    } else {
        over_verdict?;
        let want = bf16::from_f32(80_000.0).to_f32();
        ensure!(
            over_out[..hidden as usize].iter().all(|&v| v == want),
            "BF16 mhc_update mismatch: {:?}",
            &over_out[..hidden as usize]
        );
    }
    let (recover_verdict, recover_out) = run_case(1.0)?;
    recover_verdict?;
    ensure!(
        recover_out[..hidden as usize].iter().all(|&v| v == 2.0),
        "post-overflow recovery mismatch: {:?}",
        &recover_out[..hidden as usize]
    );
    println!(
        "PASS MAGI2_MHC_FP16_FAULT arch={} half={} ptr_eq=mhc,moe_route overflow_checked={} recovery=ok",
        rt.device.info.arch, rt.half, rt.half
    );
    Ok(())
}
