use super::*;
use anyhow::Context;
use safetensors::{Dtype, SafeTensors};

/// Attention with sinks at 16 and 37 keys: `rel_l2` and `max_abs` limits, 2 x the op floor.
const SINK16: (f64, f64) = (5.8640e-3, 0.099412);
const SINK37: (f64, f64) = (5.9992e-3, 0.087836);
/// Frozen limits for the random-weight official mini-model gate against the CPU publisher reference.
const MINI_ROPE_LIMIT: (f64, f64) = (1.0e-5, 1.0e-5);
const MINI_ADAPTER_REL_L2: f64 = 2.0e-3;
const MINI_LAYER_REL_L2: f64 = 1.0e-2;
const MINI_E2E_REL_L2: f64 = 1.5e-2;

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

fn f32_distance(candidate: &[f32], reference: &[f64]) -> (f64, f64) {
    let c: Vec<f64> = candidate.iter().map(|&v| f64::from(v)).collect();
    distance(&c, reference)
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// F64 reference for the Sinkhorn branch of `mhc_finish_column_first`: row-wise `softmax + eps`
/// (or global-max `exp` when `row_softmax` is false), then `iters` rounds of column-then-row
/// normalization, finally rounded to 16-bit BF16.
fn sinkhorn_reference(
    raw: &[f32],
    mult: usize,
    iters: usize,
    eps: f32,
    row_softmax: bool,
) -> Vec<f32> {
    let mut m = vec![0.0f64; mult * mult];
    if row_softmax {
        for r in 0..mult {
            let mx = (0..mult)
                .map(|c| f64::from(raw[r * mult + c]))
                .fold(f64::NEG_INFINITY, f64::max);
            let mut sum = 0.0;
            for c in 0..mult {
                let v = (f64::from(raw[r * mult + c]) - mx).exp();
                m[r * mult + c] = v;
                sum += v;
            }
            for c in 0..mult {
                m[r * mult + c] = m[r * mult + c] / sum + f64::from(eps);
            }
        }
    } else {
        let mx = raw
            .iter()
            .copied()
            .map(f64::from)
            .fold(f64::NEG_INFINITY, f64::max);
        for (dst, &v) in m.iter_mut().zip(raw) {
            *dst = f64::from((v - mx as f32).exp());
        }
    }
    for _ in 0..iters {
        for c in 0..mult {
            let s: f64 = (0..mult).map(|r| m[r * mult + c]).sum();
            for r in 0..mult {
                m[r * mult + c] /= s + f64::from(eps);
            }
        }
        for r in 0..mult {
            let s: f64 = (0..mult).map(|c| m[r * mult + c]).sum();
            for c in 0..mult {
                m[r * mult + c] /= s + f64::from(eps);
            }
        }
    }
    m.into_iter()
        .map(|v| bf16::from_f32(v as f32).to_f32())
        .collect()
}

/// F64 attention whose softmax denominator also carries `exp(sink[h])`, bidirectional, with GQA.
fn sink_attention_reference(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    sinks: &[f64],
    (keys, heads, kv_heads, dim): (usize, usize, usize, usize),
) -> Vec<f64> {
    let scale = (dim as f64).powf(-0.5);
    let rep = heads / kv_heads;
    let mut out = vec![0.0; keys * heads * dim];
    assert_eq!(sinks.len(), heads);
    for (h, &sink) in sinks.iter().enumerate() {
        let kvh = h / rep;
        for i in 0..keys {
            let at_q = (i * heads + h) * dim;
            let scores: Vec<f64> = (0..keys)
                .map(|j| {
                    let at_k = (j * kv_heads + kvh) * dim;
                    (0..dim).map(|d| q[at_q + d] * k[at_k + d]).sum::<f64>() * scale
                })
                .collect();
            let max = scores.iter().copied().fold(sink, f64::max);
            let weights: Vec<f64> = scores.iter().map(|&s| (s - max).exp()).collect();
            let denominator = weights.iter().sum::<f64>() + (sink - max).exp();
            for d in 0..dim {
                out[at_q + d] = (0..keys)
                    .map(|j| weights[j] * v[(j * kv_heads + kvh) * dim + d])
                    .sum::<f64>()
                    / denominator;
            }
        }
    }
    out
}

fn sink_input(value: bf16, fp16: bool) -> bf16 {
    if !fp16 {
        return value;
    }
    let stored = half::f16::from_f32(value.to_f32());
    assert_eq!(stored.to_f32(), value.to_f32(), "inexact FP16 sink input");
    bf16::from_bits(stored.to_bits())
}

/// Runs the bidirectional D128 prefill with F32 sinks on BF16-rounded q, k, v.
fn sink_attention_candidate(
    device: &Device,
    (q, k, v): (&[f64], &[f64], &[f64]),
    sinks: &[f32],
    (keys, heads, kv_heads, dim): (usize, usize, usize, usize),
) -> Result<Vec<f64>> {
    let s = &device.stream;
    let fp16 = device.info.arch.fp16_stored_half();
    let pack = |x| sink_input(bf16::from_f64(x), fp16);
    let token_major: Vec<bf16> = q.iter().copied().map(pack).collect();
    let head_major = |x: &[f64]| -> Vec<bf16> {
        let mut out = vec![bf16::ZERO; keys * kv_heads * dim];
        for t in 0..keys {
            for h in 0..kv_heads {
                for d in 0..dim {
                    out[(h * keys + t) * dim + d] = pack(x[(t * kv_heads + h) * dim + d]);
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
    let mut flash =
        Flash::new(s.clone(), keys, heads, kv_heads, dim)?.with_full_single_probability()?;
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
            kv_heads,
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
    let unpack = |v: bf16| {
        if fp16 {
            f64::from(half::f16::from_bits(v.to_bits()))
        } else {
            f64::from(v)
        }
    };
    Ok(s.clone_dtoh(&out)?.into_iter().map(unpack).collect())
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
        let kv_heads = tensors.tensor("attn_k")?.shape()[1];
        let (mut q, mut k, mut v) = (
            values(&tensors, "attn_q")?,
            values(&tensors, "attn_k")?,
            values(&tensors, "attn_v")?,
        );
        if device.info.arch.fp16_stored_half() {
            let mut changed = 0;
            let mut max_delta = 0.0_f32;
            for x in q.iter_mut().chain(&mut k).chain(&mut v) {
                let rounded = bf16::from_f64(*x).to_f32();
                let stored = half::f16::from_f32(rounded).to_f32();
                if stored != rounded {
                    let normal = half::f16::MIN_POSITIVE.to_f32();
                    assert!(x.abs() < f64::from(normal) && rounded.abs() < normal);
                    max_delta = max_delta.max((stored - rounded).abs());
                    changed += 1;
                    *x = f64::from(stored);
                }
            }
            println!("SINK_FP16 keys={keys} changed={changed} max_delta={max_delta:e}");
        }
        let sinks = values(&tensors, "attn_sinks")?;
        ensure!(
            sinks.len() == heads,
            "{key}: {} sink logits for {heads} heads",
            sinks.len()
        );
        let reference = sink_attention_reference(&q, &k, &v, &sinks, (keys, heads, kv_heads, dim));
        let sinks32: Vec<f32> = sinks.iter().map(|&x| x as f32).collect();
        let candidate = sink_attention_candidate(
            &device,
            (&q, &k, &v),
            &sinks32,
            (keys, heads, kv_heads, dim),
        )?;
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
            (keys, heads, kv_heads, dim),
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
fn ordered_batches_bound_contribution_rows() -> Result<()> {
    use crate::experts::span::contribution_ranges;
    let offset = [0, 0, 3, 7, 7, 10, 10, 10, 10];
    assert_eq!(contribution_ranges(&offset, 0..4, 4)?, [0..2, 2..4]);
    assert!(contribution_ranges(&offset, 0..4, 3).is_err());
    assert!(contribution_ranges(&offset, 5..8, 4)?.is_empty());
    assert!(contribution_ranges(&offset, 5..9, 4).is_err());
    assert_eq!(contribution_rows(57_818, 8, 256, 64), 115_648);
    Ok(())
}

fn rolling_grid(spec: &Magi2Spec, tables: &[usize], stream: usize) -> Result<()> {
    use crate::generate::prefill::{device_reserve, host_reserve};
    let rows = [115_200, 218, 35];
    let mut rolled = 0;
    for vram in 12..=24 {
        for host in 16..=64 {
            let (gpu, ram) = (vram << 30, host << 30);
            let budget = SupplyBudget {
                segment: 32 << 20,
                page: 2 << 20,
                device_reserve: device_reserve(gpu),
                host_reserve: host_reserve(ram),
                alignment: 4096,
                unified: false,
                expert_sub: Some(8192),
            };
            let Ok((width, gpu)) = budget.select(spec, rows, (gpu - (512 << 20), ram)) else {
                continue;
            };
            let batch = width * 6 * EXPERT_WIDTH * spec.moe.expert_ffn;
            let (keep, _) = forward_plan(
                spec,
                budget.page,
                rows,
                stream,
                width,
                Some(gpu - budget.staging(spec, batch)),
                budget.expert_sub,
            )?;
            let n = spec.moe.heads * spec.moe.experts / width;
            let mut ram = ram - budget.host_reserve - SupplyBudget::forward_host_bytes(spec, rows);
            let space = gpu - keep;
            let (d, r) = budget.rolling(
                spec,
                tables,
                (space, ram),
                (batch, n, 2, n - 3),
                (4.9e9, 19.2e9, 0.56),
            );
            if d == 2 {
                continue;
            }
            rolled += 1;
            let len = batch + 2 * budget.alignment;
            let mut leaves = 0;
            let available =
                space - (d * batch.next_multiple_of(budget.page)).next_multiple_of(budget.segment);
            let mut pin = |n, b| budget.pin(n, b, available, &mut ram, &mut leaves);
            assert_eq!(pin(4, len), 4);
            for (i, &bytes) in tables.iter().enumerate() {
                if !spec.moe.layers.contains(&i) {
                    assert_eq!(pin(1, budget.pinned_layer(bytes)), 1);
                }
            }
            assert_eq!(pin(2, budget.buffer(spec, 2)), 2);
            assert_eq!(pin(r - 4, len), r - 4);
            assert!(leaves.next_multiple_of(budget.page) <= available && r >= d + 2);
        }
    }
    assert!(rolled > 0 && rolled < 13 * 49);
    println!("MAGI2_ROLL_GRID points={} rolling={rolled}", 13 * 49);
    Ok(())
}

/// Official release `Magi2Spec` activation sizing and streamed-pair reservation.
#[test]
fn forward_bytes_and_streamed_reservation_match_official_spec() -> Result<()> {
    let spec = Magi2Spec {
        layers: 40,
        hidden: 6144,
        head_dim: 128,
        heads: 64,
        kv_heads: 8,
        video_in: 48,
        audio_in: 64,
        text_in: 5120,
        dense_ffn: 16_384,
        mm_layers: vec![0, 1, 38, 39],
        multimodal_rope: true,
        streams: 4,
        moe: Magi2Moe {
            layers: (2..38).collect(),
            experts: 256,
            top_k: 8,
            heads: 16,
            route_scale: 5.16,
            expert_ffn: 2048,
            shared_ffn: 2048,
            modality_ffn: 2048,
            split_merge: Some(8192),
        },
    };
    let shape = WorkShape::of(&spec, None);
    let page = 2 << 20;
    let dense = streamed_layer_bytes(&spec, 0, page);
    let moe = streamed_layer_bytes(&spec, 2, page);
    assert_eq!((dense, moe), (2_533_359_616, 769_654_784));
    let dense = streamed_layer_bytes(&spec, 0, ALIGN);
    let moe = streamed_layer_bytes(&spec, 2, ALIGN);
    assert_eq!((dense, moe), (2_510_442_752, 744_605_952));
    for (indices, peak) in [
        (&[][..], 0),
        (&[0, 1], dense),
        (&[1, 2], dense),
        (&[37, 38, 39], dense),
        (&[20, 21], 2 * moe),
        (&[20, 22], moe),
    ] {
        let mask: Vec<_> = (0..spec.layers).map(|i| indices.contains(&i)).collect();
        assert_eq!(streamed_pair_bytes(&spec, &mask), peak);
    }
    let stream = streamed_pair_bytes(&spec, &[true; 40]);
    assert_eq!(stream, dense);
    let rows = [57_344, 218, 256];
    for unified in [false, true] {
        let map = |n, b| crate::generate::prefill::pinned_mapping_bytes(n, b, page, unified);
        assert_eq!(
            map(105, (384 << 20) + 8192),
            if unified { 0 } else { 40 * page }
        );
        assert_eq!(map(1, 1 << 30), if unified { 0 } else { 2 * page });
        let budget = SupplyBudget {
            segment: 32 << 20,
            page,
            device_reserve: 0,
            host_reserve: 0,
            alignment: 4096,
            unified,
            expert_sub: None,
        };
        if !unified {
            let batch = 384 << 20;
            let dma = 19.2e9;
            let tables: Vec<_> = (0..spec.layers)
                .map(|i| layer_bytes(&spec, i, |n| n) - 24)
                .collect();
            let dense = budget.pinned_layer(tables[0]);
            let moe = budget.buffer(&spec, 2);
            let charge = |n: usize| n + n.div_ceil(4096) * 32;
            let ram = 4 * charge(dense) + 2 * charge(moe) + 64 * charge(batch + 8192);
            let run = |gpu, ram, dma| {
                budget.rolling(
                    &spec,
                    &tables,
                    (gpu, ram),
                    (batch, 64, 2, 61),
                    (4.9e9, dma, 0.56),
                )
            };
            let gpu = 10 << 30;
            let (slots, ring) = run(gpu, ram, dma);
            assert!(slots > 2 && slots < ring);
            assert_eq!(ring, 64);
            assert_eq!(run(gpu, ram - 1, dma), (2, 61));
            assert_eq!(run(2 * batch, ram, dma), (2, 61));
            assert_eq!(run(gpu, ram, 64.0 * batch as f64 / 0.56), (2, 61));
            rolling_grid(&spec, &tables, stream)?;
        }
        let min = budget.minimum(&spec, rows, 1)?;
        assert_eq!(budget.select(&spec, rows, min)?.0, 1);
        assert!(budget.select(&spec, rows, (min.0 - 1, min.1)).is_err());
        assert!(budget.select(&spec, rows, (min.0, min.1 - 1)).is_err());
        let full = budget.minimum(&spec, rows, 64)?;
        let keep = forward_reservation_bytes(&spec, page, rows, stream, 64, None)?;
        assert_eq!(
            full.0 - keep,
            (768 << 20) + if unified { 0 } else { 2 * page } + map(2, budget.largest(&spec))
        );
        assert_eq!(budget.select(&spec, rows, full)?.0, 64);
        let limit = budget.select(&spec, rows, (full.0 + 101, full.1 + 17))?.1;
        let spare = if unified { 17 } else { 101 };
        assert_eq!(limit, full.0 - budget.device_reserve + spare);
        assert_eq!(budget.select(&spec, rows, (full.0 - 1, full.1))?.0, 32);
    }
    for (counts, work, peak) in [
        ([57_344, 218, 35], 2_489_859_328, 7_868_514_304),
        ([57_344, 218, 256], 2_498_266_112, 7_889_485_824),
        ([30_464, 224, 256], 1_594_840_064, 5_647_630_336),
        ([115_200, 218, 256], 4_695_925_760, 12_966_690_816),
        ([61_200, 224, 256], 2_644_939_520, 8_227_127_296),
    ] {
        let rows = counts.iter().sum();
        assert_eq!(
            layer_work_bytes(rows, shape, 64, ALIGN, Blocks::whole(rows)),
            work
        );
        assert_eq!(
            forward_plan(&spec, page, counts, stream, 64, Some(usize::MAX), None)?.0,
            peak
        );
        let add = |cap: usize, extra: usize| {
            let expected = if counts[0] == 30_464 {
                work
            } else {
                work + extra
            };
            assert_eq!(
                layer_work_bytes(
                    rows,
                    WorkShape::of(&spec, Some(cap)),
                    64,
                    ALIGN,
                    Blocks::whole(rows)
                ),
                expected
            );
        };
        add(expert_sub_rows(72 << 20, 128, 2048), 32 << 20);
        add(expert_sub_rows(4 << 20, 48, 2048), 12 << 20);
    }
    assert_eq!(
        layer_work_bytes(57_818, shape, 256, ALIGN, Blocks::whole(57_818)),
        3_208_918_016
    );
    for (video, audio, need, free) in [
        (226_800, 431, 20_086_521_856, 22_319_144_960),
        (115_200, 431, 11_662_262_272, 15_456_477_184),
        (112_896, 431, 11_488_198_656, 15_456_477_184),
        (115_200, 218, 11_645_485_056, 22_319_144_960),
        (61_200, 224, 7_570_718_720, 15_456_477_184),
        (57_344, 218, 7_295_991_808, 15_456_477_184),
        (30_464, 224, 5_383_389_184, 15_456_477_184),
    ] {
        let counts = [video, audio, 256];
        let n = video + audio + 256;
        let fit = |available| forward_plan(&spec, page, counts, stream, 64, Some(available), None);
        assert_eq!(
            forward_reservation_bytes(&spec, page, counts, stream, 64, None)?,
            need
        );
        assert_eq!(fit(need)?.0, need);
        assert!(fit(need - 1).is_err());
        let (bytes, blocks) = fit(free - 1_340_080_128)?;
        assert!(bytes + 1_340_080_128 <= free);
        assert_eq!(blocks.query == n, video != 226_800);
        assert_eq!(blocks.cache_norm, video != 226_800);
        if video == 226_800 {
            assert_eq!(blocks.query % Flash::tile(128)?, 0);
            assert!(video * spec.hidden * spec.streams * 2 > u32::MAX as usize);
            assert_eq!(n % blocks.query, 6303);
        }
    }
    assert!(forward_reservation_bytes(&spec, page, [usize::MAX, 1, 0], stream, 64, None).is_err());
    assert!(
        forward_reservation_bytes(&spec, page, [i32::MAX as usize, 0, 0], stream, 64, None)
            .is_err()
    );
    Ok(())
}

#[test]
fn expert_sub_rows_scales_with_device_l2_and_sms() {
    use crate::backend::setup::DeviceArchitecture::{Cuda, Hip};

    for sm in [80, 86, 89, 90, 120] {
        assert!(split_experts_arch(&Cuda(sm)));
    }
    for sm in [75, 121] {
        assert!(!split_experts_arch(&Cuda(sm)));
    }
    assert!(!split_experts_arch(&Hip("gfx1151".into())));
    assert_eq!(expert_sub_rows(50 << 20, 132, 2048), 8448);
    assert_eq!(expert_sub_rows(128 << 20, 188, 2048).min(230_912), 16384);
    assert_eq!(expert_sub_rows(72 << 20, 128, 2048).min(230_912), 8192);
    assert_eq!(expert_sub_rows(4 << 20, 48, 2048).min(230_912), 3072);
    assert_eq!(expert_sub_rows(40 << 20, 108, 2048).min(230_912), 6912);
    assert_eq!(expert_sub_rows(72 << 20, 128, 128).min(32), 32);
    assert_eq!(expert_sub_rows(72 << 20, 128, 2048).min(128), 128);
}

fn run_two_kernel_sm80(
    s: &Arc<CudaStream>,
    module: &Arc<CudaModule>,
    (x, gate_up, down): (&CudaSlice<u16>, &CudaSlice<u16>, &CudaSlice<u16>),
    (token, prob, row): (&CudaSlice<i32>, &CudaSlice<f32>, &CudaSlice<i32>),
    slot_counts: &[(usize, usize)],
    (heads, experts, inter, sub_rows, gate_shift): (usize, usize, usize, usize, usize),
) -> Result<Vec<f32>> {
    let f_gu = module.load_function("moe_head_expert_ffn_gate_up_act_sm80")?;
    let f_dn = module.load_function("moe_head_expert_ffn_down_prob_sm80")?;
    let smem = u32::try_from(EXPERT_SM80_SHARED)?;
    crate::backend::gpu::set_max_dynamic_shared_bytes(&f_gu, smem)?;
    crate::backend::gpu::set_max_dynamic_shared_bytes(&f_dn, smem)?;
    let total: usize = slot_counts.iter().map(|&(_, c)| c).sum();
    let mut h_buf = s.alloc_zeros::<u16>(sub_rows * inter)?;
    let mut contrib = s.alloc_zeros::<f32>(total * EXPERT_WIDTH)?;
    let mut sub_tiles = Vec::new();
    let (mut t_slot, mut t_entry, mut t_start, mut t_count) = (vec![], vec![], vec![], vec![]);
    let (mut pos, mut sub_base, mut sub_mark) = (0usize, 0usize, 0usize);
    for (entry, &(slot, c)) in slot_counts.iter().enumerate() {
        let mut a = pos;
        while a < pos + c {
            let n = (pos + c - a).min(EXPERT_TILE_SM80);
            if a + n - sub_base > sub_rows {
                sub_tiles.push((sub_mark, t_slot.len() - sub_mark, sub_base));
                sub_mark = t_slot.len();
                sub_base = a;
            }
            t_slot.push(i32::try_from(slot)?);
            t_entry.push(i32::try_from(entry)?);
            t_start.push(i32::try_from(a)?);
            t_count.push(i32::try_from(n)?);
            a += n;
        }
        pos += c;
    }
    if t_slot.len() > sub_mark {
        sub_tiles.push((sub_mark, t_slot.len() - sub_mark, sub_base));
    }
    let (ds, de) = (s.clone_htod(&t_slot)?, s.clone_htod(&t_entry)?);
    let (dst, dc) = (s.clone_htod(&t_start)?, s.clone_htod(&t_count)?);
    let gate_ptr = ptr(gate_up, s) + (gate_shift * 2) as u64;
    for (mark, tiles, sb) in sub_tiles {
        let off = (mark * 4) as u64;
        unsafe {
            s.launch_builder(&f_gu)
                .arg(&ptr(x, s))
                .arg(&gate_ptr)
                .arg(&(ptr(&ds, s) + off))
                .arg(&(ptr(&de, s) + off))
                .arg(&(ptr(&dst, s) + off))
                .arg(&(ptr(&dc, s) + off))
                .arg(&ptr(token, s))
                .arg(&ptr_mut(&mut h_buf, s))
                .arg(&i64::try_from(sb)?)
                .arg(&i32::try_from(heads)?)
                .arg(&i32::try_from(experts)?)
                .arg(&(EXPERT_WIDTH as i32))
                .arg(&i32::try_from(inter)?)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(tiles)?, u32::try_from(inter / 64)?, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: smem,
                })?;
            s.launch_builder(&f_dn)
                .arg(&ptr(&h_buf, s))
                .arg(&ptr(down, s))
                .arg(&(ptr(&de, s) + off))
                .arg(&(ptr(&dst, s) + off))
                .arg(&(ptr(&dc, s) + off))
                .arg(&ptr(prob, s))
                .arg(&ptr(row, s))
                .arg(&ptr_mut(&mut contrib, s))
                .arg(&i64::try_from(sb)?)
                .arg(&0i64)
                .arg(&(EXPERT_WIDTH as i32))
                .arg(&i32::try_from(inter)?)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(tiles)?, 4, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: smem,
                })?;
        }
    }
    Ok(s.clone_dtoh(&contrib)?)
}

/// `moe_head_expert_ffn_t32` against the CPU reference on 70 assignments of one slot (`width = 512`,
/// 2-tensor `[out, in]` weights, F32 contributions) on `inter = 512` (all architectures) and
/// `inter = 2048` (sm80+ official width).
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn expert_ffn_t32_matches_cpu_reference() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    const REF_LIMIT: f64 = 5.0e-4;
    let (width, count) = (EXPERT_WIDTH, 70usize);
    let device = crate::backend::gpu::Device::new(0)?;
    let fp16 = device.info.arch.fp16_stored_half();
    let s = &device.stream;
    let total_smem = EXPERT_SM80_SHARED + EXPERT_SM80_STATIC_SHARED;
    ensure!(
        total_smem <= device.info.optin_shared_bytes,
        "sm80 expert FFN needs {total_smem} shared bytes, device allows {}",
        device.info.optin_shared_bytes
    );
    let module = crate::backend::gpu::cubin::module(&device.ctx, "moe_ffn")?;
    let round16 = |v: f32| -> f32 {
        if fp16 {
            half::f16::from_f32(v).to_f32()
        } else {
            bf16::from_f32(v).to_f32()
        }
    };
    let inters: &[usize] = if fp16 { &[512] } else { &[512, 2048] };
    for &inter in inters {
        let mut state = 0x1234_5678u32 ^ (inter as u32);
        let mut next = |scale: f32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 24) as f32 - 128.0) / 128.0 * scale
        };
        let mut values = |n: usize, scale: f32| -> (Vec<u16>, Vec<f32>) {
            let mut bits = Vec::with_capacity(n);
            let mut vals = Vec::with_capacity(n);
            for _ in 0..n {
                let v = next(scale);
                if fp16 {
                    let h = half::f16::from_f32(v);
                    bits.push(h.to_bits());
                    vals.push(h.to_f32());
                } else {
                    let h = bf16::from_f32(v);
                    bits.push(h.to_bits());
                    vals.push(h.to_f32());
                }
            }
            (bits, vals)
        };
        let (x_bits, x_f32) = values(count * width, 1.0);
        let (gu_bits, gu_f32) = values(2 * inter * width, 0.04);
        let (dn_bits, dn_f32) = values(width * inter, 0.03);
        let prob_host: Vec<f32> = (0..count).map(|i| 0.5 + i as f32 / 256.0).collect();
        let (wg, wu) = gu_f32.split_at(inter * width);
        let mut ref_out = vec![0.0f64; count * width];
        let mut h_row = vec![0.0f32; inter];
        for a in 0..count {
            let xr = &x_f32[a * width..(a + 1) * width];
            for j in 0..inter {
                let (mut g, mut u) = (0.0f32, 0.0f32);
                let (wgr, wur) = (
                    &wg[j * width..(j + 1) * width],
                    &wu[j * width..(j + 1) * width],
                );
                for k in 0..width {
                    g += xr[k] * wgr[k];
                    u += xr[k] * wur[k];
                }
                let gq = round16(g).min(SWIGLU_LIMIT);
                let uq = round16(u).clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT);
                h_row[j] =
                    round16(gq * (1.0 / (1.0 + (-SWIGLU_ALPHA * gq).exp())) * (uq + SWIGLU_OFFSET));
            }
            for o in 0..width {
                let wdr = &dn_f32[o * inter..(o + 1) * inter];
                let mut acc = 0.0f32;
                for j in 0..inter {
                    acc += h_row[j] * wdr[j];
                }
                ref_out[a * width + o] = f64::from(round16(acc) * prob_host[a]);
            }
        }
        let x = s.clone_htod(&x_bits)?;
        let gate_up = s.clone_htod(&gu_bits)?;
        let down = s.clone_htod(&dn_bits)?;
        let token = s.clone_htod(&(0..count as i32).collect::<Vec<_>>())?;
        let row = s.clone_htod(&(0..count as i32).collect::<Vec<_>>())?;
        let prob = s.clone_htod(&prob_host)?;
        let function = module.load_function("moe_head_expert_ffn_t32")?;
        let smem = u32::try_from(expert_shared_bytes())?;
        crate::backend::gpu::set_max_dynamic_shared_bytes(&function, smem)?;
        let starts: Vec<i32> = (0..count).step_by(EXPERT_TILE).map(|a| a as i32).collect();
        let counts: Vec<i32> = starts
            .iter()
            .map(|&a| (count - a as usize).min(EXPERT_TILE) as i32)
            .collect();
        let n = starts.len();
        let (slots, entries) = (s.clone_htod(&vec![0i32; n])?, s.clone_htod(&vec![0i32; n])?);
        let (starts, counts) = (s.clone_htod(&starts)?, s.clone_htod(&counts)?);
        let mut contrib = s.alloc_zeros::<f32>(count * width)?;
        unsafe {
            s.launch_builder(&function)
                .arg(&x)
                .arg(&gate_up)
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
                    shared_mem_bytes: smem,
                })?;
        }
        let wide = s.clone_dtoh(&contrib)?;
        let (rel, max) = f32_distance(&wide, &ref_out);
        let nonzero = wide.iter().filter(|&&v| v != 0.0).count();
        let finite = wide.iter().all(|v| v.is_finite());
        let ok = rel <= REF_LIMIT && nonzero > 0 && finite;
        println!(
            "EXPERT_FFN_T32 fp16={fp16} inter={inter} values={} rel_l2={rel:.4e} max_abs={max:.4e} nonzero={nonzero} finite={finite} {}",
            wide.len(),
            if ok { "PASS" } else { "FAIL" }
        );
        ensure!(
            ok,
            "inter={inter}: rel_l2={rel:.4e} exceeds {REF_LIMIT:.4e} ({nonzero} nonzero, finite={finite})"
        );
    }
    Ok(())
}

/// Two-kernel sm_80+ BF16 expert FFN against `moe_head_expert_ffn_t32`: bitwise identical
/// (`differing == 0`), 0 B local spill, empty-slot / 1 / 127 / 128 / 129 / sub_rows±1 / 8191-8193
/// boundaries, and shifted-weight negative control.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn expert_ffn_sm80_two_kernel_matches_t32() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = crate::backend::gpu::Device::new(0)?;
    if device.info.arch.fp16_stored_half() {
        println!("EXPERT_FFN_SM80 skipped fp16=true PASS");
        return Ok(());
    }
    let s = &device.stream;
    let total_smem = EXPERT_SM80_SHARED + EXPERT_SM80_STATIC_SHARED;
    ensure!(
        total_smem <= device.info.optin_shared_bytes,
        "sm80 expert FFN needs {total_smem} shared bytes, device allows {}",
        device.info.optin_shared_bytes
    );
    let module = crate::backend::gpu::cubin::module(&device.ctx, "moe_ffn")?;
    for name in [
        "moe_head_expert_ffn_gate_up_act_sm80",
        "moe_head_expert_ffn_down_prob_sm80",
    ] {
        let f = module.load_function(name)?;
        let mut local = 0i32;
        let mut regs = 0i32;
        unsafe {
            cudarc::driver::sys::cuFuncGetAttribute(
                &mut local,
                cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
                f.cu_function(),
            )
            .result()?;
            cudarc::driver::sys::cuFuncGetAttribute(
                &mut regs,
                cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_NUM_REGS,
                f.cu_function(),
            )
            .result()?;
        }
        println!("EXPERT_FFN_SM80_ATTR kernel={name} regs={regs} local_bytes={local}");
        ensure!(local == 0, "{name} spilled {local} local bytes");
    }
    let f_t32 = module.load_function("moe_head_expert_ffn_t32")?;
    let t32_smem = u32::try_from(expert_shared_bytes())?;
    crate::backend::gpu::set_max_dynamic_shared_bytes(&f_t32, t32_smem)?;

    let (heads, experts, n_tokens) = (2usize, 8usize, 256usize);
    let mut state = 0x51a7_beefu32;
    let mut next_bf16 = |n: usize, scale: f32| -> Vec<u16> {
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let v = ((state >> 24) as f32 - 128.0) / 128.0 * scale;
                bf16::from_f32(v).to_bits()
            })
            .collect()
    };
    let x = s.clone_htod(&next_bf16(n_tokens * heads * EXPERT_WIDTH, 1.0))?;
    let dev_sub = expert_sub_rows(device.info.l2_bytes, device.info.sms, 2048).min(230_912);
    let mut cases = vec![
        (
            512,
            256,
            vec![(0, 1), (1, 0), (2, 127), (3, 128), (4, 129), (5, 0), (9, 3)],
        ),
        (2048, dev_sub, vec![(0, dev_sub - 1)]),
        (2048, dev_sub, vec![(0, dev_sub)]),
        (2048, dev_sub, vec![(0, dev_sub + 1)]),
    ];
    if dev_sub != 8192 {
        cases.extend([
            (2048, 8192, vec![(0, 8191)]),
            (2048, 8192, vec![(0, 8192)]),
            (2048, 8192, vec![(0, 8193)]),
        ]);
    }
    for (idx, (inter, sub_rows, slots)) in cases.iter().enumerate() {
        let total: usize = slots.iter().map(|&(_, c)| c).sum();
        let entries = slots.len();
        let gate_up = s.clone_htod(&next_bf16(entries * 2 * inter * EXPERT_WIDTH + 16, 0.04))?;
        let down = s.clone_htod(&next_bf16(entries * EXPERT_WIDTH * inter, 0.03))?;
        let token = s.clone_htod(
            &(0..total)
                .map(|i| ((i * 73 + 7) % n_tokens) as i32)
                .collect::<Vec<_>>(),
        )?;
        let row = s.clone_htod(&(0..total as i32).collect::<Vec<_>>())?;
        let prob = s.clone_htod(
            &(0..total)
                .map(|i| 0.5 + (i % 64) as f32 / 128.0)
                .collect::<Vec<_>>(),
        )?;
        let (mut s32, mut e32, mut st32, mut c32) = (vec![], vec![], vec![], vec![]);
        let mut pos = 0usize;
        for (entry, &(slot, c)) in slots.iter().enumerate() {
            let mut a = pos;
            while a < pos + c {
                let n = (pos + c - a).min(EXPERT_TILE);
                s32.push(i32::try_from(slot)?);
                e32.push(i32::try_from(entry)?);
                st32.push(i32::try_from(a)?);
                c32.push(i32::try_from(n)?);
                a += n;
            }
            pos += c;
        }
        let (ds, de) = (s.clone_htod(&s32)?, s.clone_htod(&e32)?);
        let (dst, dc) = (s.clone_htod(&st32)?, s.clone_htod(&c32)?);
        let mut ref_dev = s.alloc_zeros::<f32>(total * EXPERT_WIDTH)?;
        unsafe {
            s.launch_builder(&f_t32)
                .arg(&x)
                .arg(&gate_up)
                .arg(&down)
                .arg(&ds)
                .arg(&de)
                .arg(&dst)
                .arg(&dc)
                .arg(&token)
                .arg(&prob)
                .arg(&row)
                .arg(&mut ref_dev)
                .arg(&0i64)
                .arg(&i32::try_from(heads)?)
                .arg(&i32::try_from(experts)?)
                .arg(&(EXPERT_WIDTH as i32))
                .arg(&i32::try_from(*inter)?)
                .launch(LaunchConfig {
                    grid_dim: (u32::try_from(s32.len())?, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: t32_smem,
                })?;
        }
        let reference = s.clone_dtoh(&ref_dev)?;
        let got = run_two_kernel_sm80(
            s,
            &module,
            (&x, &gate_up, &down),
            (&token, &prob, &row),
            slots,
            (heads, experts, *inter, *sub_rows, 0),
        )?;
        let diff = reference
            .iter()
            .zip(&got)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let nonzero = got.iter().filter(|&&v| v != 0.0).count();
        let finite = got.iter().all(|v| v.is_finite());
        println!(
            "EXPERT_FFN_SM80 case={idx} inter={inter} sub_rows={sub_rows} total={total} differing={diff} nonzero={nonzero} finite={finite} {}",
            if diff == 0 && nonzero > 0 && finite {
                "PASS"
            } else {
                "FAIL"
            }
        );
        ensure!(
            diff == 0 && nonzero > 0 && finite,
            "case={idx} inter={inter} total={total}: {diff} differing"
        );
        if idx == 0 {
            let bad = run_two_kernel_sm80(
                s,
                &module,
                (&x, &gate_up, &down),
                (&token, &prob, &row),
                slots,
                (heads, experts, *inter, *sub_rows, 16),
            )?;
            let bad_diff = reference
                .iter()
                .zip(&bad)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            println!(
                "EXPERT_FFN_SM80_NEG_CTRL differing={bad_diff} {}",
                if bad_diff > 0 { "PASS" } else { "FAIL" }
            );
            ensure!(
                bad_diff > 0,
                "shifted-weight negative control matched reference"
            );
        }
    }
    Ok(())
}

/// `moe_route_heads_sigmoid_rows_f32` at the S720 router shape: the ids then the probabilities of
/// rows 1, 15, 16, 17 and 115453 equal the SHA-256 digest the one-row-per-block kernel produced
/// on the same inputs. Experts e and e + 128 share a gate row and a bias, so their keys tie
/// exactly on every row; gate rows read one row up (`shift`) must change the outputs. On sm89 one
/// S720 launch takes at most 80 ms (median of 21 launches).
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn route_heads_rows_match_the_frozen_outputs() -> Result<()> {
    use crate::backend::setup::DeviceArchitecture;
    use sha2::{Digest, Sha256};
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    const S720: usize = 115_453;
    const MS_BAR: f32 = 80.0;
    const FROZEN: &str = "eaf330527f4287205062157a01afb0af79dd12ca35c84fe85ae9f7ed78d245d5";
    let (heads, experts, width, top_k) = (16usize, 256usize, EXPERT_WIDTH, 8usize);
    let device = crate::backend::gpu::Device::new(0)?;
    let s = &device.stream;
    let module = crate::backend::gpu::cubin::module(&device.ctx, "moe_route")?;
    let function = module.load_function("moe_route_heads_sigmoid_rows_f32")?;
    let mark = || s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT));
    let launch = |input: &(CudaSlice<u16>, CudaSlice<f32>, CudaSlice<f32>),
                  rows: usize,
                  shift: usize|
     -> Result<(CudaSlice<i32>, CudaSlice<f32>)> {
        let mut ids = s.alloc_zeros::<i32>(rows * heads * top_k)?;
        let mut probs = s.alloc_zeros::<f32>(rows * heads * top_k)?;
        let config = LaunchConfig {
            grid_dim: (rows.div_ceil(ROUTE_ROWS) as u32, heads as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: route_shared_bytes(width, experts) as u32,
        };
        unsafe {
            s.launch_builder(&function)
                .arg(&ptr(&input.0, s))
                .arg(&(ptr(&input.1, s) + (shift * width * 4) as u64))
                .arg(&ptr(&input.2, s))
                .arg(&ptr_mut(&mut ids, s))
                .arg(&ptr_mut(&mut probs, s))
                .arg(&(rows as i32))
                .arg(&(heads as i32))
                .arg(&(experts as i32))
                .arg(&(width as i32))
                .arg(&(top_k as i32))
                .arg(&5.16f32)
                .launch(config)?;
        }
        Ok((ids, probs))
    };
    let read = |o: (CudaSlice<i32>, CudaSlice<f32>)| -> Result<_> {
        Ok((s.clone_dtoh(&o.0)?, s.clone_dtoh(&o.1)?))
    };
    let noise = |i: usize, scale: f32| {
        ((i.wrapping_mul(2_654_435_761) >> 7 & 65535) as f32 / 32768.0 - 1.0) * scale
    };
    let bits = |i: usize| bf16::from_f32(noise(i, 2.0)).to_bits();
    let (mut bytes, mut ms) = (Vec::new(), Vec::new());
    for rows in [1, ROUTE_ROWS - 1, ROUTE_ROWS, ROUTE_ROWS + 1, S720] {
        let x: Vec<u16> = (0..rows * heads * width).map(bits).collect();
        let hg: Vec<f32> = (0..128 * width).map(|i| noise(i, 0.04)).collect();
        let hb: Vec<f32> = (0..128).map(|i| noise(i, 0.05)).collect();
        let mut g = hg.repeat(heads * 2);
        g.extend(std::iter::repeat_n(0.0, width));
        let b = hb.repeat(heads * 2);
        let input = (s.clone_htod(&x)?, s.clone_htod(&g)?, s.clone_htod(&b)?);
        let output = read(launch(&input, rows, 0)?)?;
        let shifted = read(launch(&input, rows, 1)?)?;
        ensure!(shifted != output, "rows={rows}: shifted gate rows match");
        bytes.extend(output.0.iter().flat_map(|v| v.to_ne_bytes()));
        bytes.extend(output.1.iter().flat_map(|p| p.to_bits().to_ne_bytes()));
        if rows == S720 {
            for _ in 0..21 {
                let begin = mark()?;
                launch(&input, rows, 0)?;
                let end = mark()?;
                end.synchronize()?;
                ms.push(begin.elapsed_ms(&end)?);
            }
            ms.sort_by(f32::total_cmp);
        }
    }
    let (digest, median) = (format!("{:x}", Sha256::digest(&bytes)), ms[10]);
    let sm89 = matches!(device.info.arch, DeviceArchitecture::Cuda(89));
    let passed = digest == FROZEN && (!sm89 || median <= MS_BAR);
    let status = if passed { "PASS" } else { "FAIL" };
    println!("ROUTE_HEADS_ROWS digest={digest} frozen={FROZEN} median_ms={median} {status}");
    ensure!(
        passed,
        "digest {digest} against {FROZEN}, median {median} ms"
    );
    Ok(())
}

/// Exact publisher-order CPU reference for one expert FFN slot (`x @ w_gate^T` and `x @ w_up^T`
/// each rounded to 16-bit storage before clamped SwiGLU7, `h` rounded to 16-bit, `h @ w_down^T`
/// rounded to 16-bit, then multiplied by F32 `prob`), tested against `moe_head_expert_ffn_t32`
/// and (on sm80+) the two-kernel sm80 path on exact dyadic inputs whose `gate`/`up` sums sit just
/// below a 16-bit rounding midpoint (omitting gate/up rounding shifts output by ~6e-3, > `5e-4`).
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn expert_ffn_t32_matches_publisher_rounding_reference() -> Result<()> {
    use crate::backend::gpu::{LaunchConfig, PushKernelArg};
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    const REF_LIMIT: f64 = 5.0e-4;
    let (width, inter, count) = (EXPERT_WIDTH, 128usize, 35usize);
    let device = crate::backend::gpu::Device::new(0)?;
    let fp16 = device.info.arch.fp16_stored_half();
    let s = &device.stream;
    let round16 = |v: f32| -> f32 {
        if fp16 {
            half::f16::from_f32(v).to_f32()
        } else {
            bf16::from_f32(v).to_f32()
        }
    };
    let encode16 = |v: f32| -> u16 {
        if fp16 {
            half::f16::from_f32(v).to_bits()
        } else {
            bf16::from_f32(v).to_bits()
        }
    };
    let mut x_f32 = vec![0.0f32; count * width];
    let mut wg_f32 = vec![0.0f32; inter * width];
    let mut wu_f32 = vec![0.0f32; inter * width];
    let mut wd_f32 = vec![0.0f32; width * inter];
    for a in 0..count {
        let scale = if a % 3 == 0 { 1.0f32 } else { 0.5f32 };
        x_f32[a * width] = scale;
        x_f32[a * width + 1] = scale / 128.0;
        x_f32[a * width + 2] = scale / 1024.0;
    }
    for j in 0..inter {
        let base = if j % 2 == 0 { 4.0f32 } else { 2.0f32 };
        let d1 = if j % 2 == 0 { 1.875f32 } else { 0.875f32 };
        wg_f32[j * width] = base;
        wg_f32[j * width + 1] = d1;
        wg_f32[j * width + 2] = if fp16 { 1.75 } else { 0.0 };
        wu_f32[j * width] = base;
        wu_f32[j * width + 1] = d1;
        wu_f32[j * width + 2] = if fp16 { 1.75 } else { 0.0 };
    }
    for o in 0..width {
        for j in 0..inter {
            let sgn = if (o + j) % 5 == 0 { -1.0f32 } else { 1.0f32 };
            wd_f32[o * inter + j] = sgn / 128.0;
        }
    }
    let prob_host: Vec<f32> = (0..count).map(|a| 0.5 + a as f32 / 64.0).collect();

    let mut ref_out = vec![0.0f64; count * width];
    for a in 0..count {
        let mut h_row = vec![0.0f32; inter];
        for j in 0..inter {
            let mut g = 0.0f32;
            let mut u = 0.0f32;
            for k in 0..3 {
                let xv = x_f32[a * width + k];
                g += xv * wg_f32[j * width + k];
                u += xv * wu_f32[j * width + k];
            }
            let gq = round16(g).min(SWIGLU_LIMIT);
            let uq = round16(u).clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT);
            let sig = 1.0f32 / (1.0f32 + (-SWIGLU_ALPHA * gq).exp());
            h_row[j] = round16(gq * sig * (uq + SWIGLU_OFFSET));
        }
        for o in 0..width {
            let mut acc = 0.0f32;
            for j in 0..inter {
                acc += h_row[j] * wd_f32[o * inter + j];
            }
            ref_out[a * width + o] = f64::from(round16(acc) * prob_host[a]);
        }
    }

    let mut gate_up_u16 = Vec::with_capacity(2 * inter * width);
    gate_up_u16.extend(wg_f32.iter().map(|&v| encode16(v)));
    gate_up_u16.extend(wu_f32.iter().map(|&v| encode16(v)));
    let x_dev = s.clone_htod(&x_f32.iter().map(|&v| encode16(v)).collect::<Vec<_>>())?;
    let gate_up_dev = s.clone_htod(&gate_up_u16)?;
    let down_dev = s.clone_htod(&wd_f32.iter().map(|&v| encode16(v)).collect::<Vec<_>>())?;
    let token = s.clone_htod(&(0..count as i32).collect::<Vec<_>>())?;
    let row = s.clone_htod(&(0..count as i32).collect::<Vec<_>>())?;
    let prob = s.clone_htod(&prob_host)?;
    let module = crate::backend::gpu::cubin::module(&device.ctx, "moe_ffn")?;

    let wide_smem = u32::try_from(expert_shared_bytes())?;
    {
        let name = "moe_head_expert_ffn_t32";
        let function = module.load_function(name)?;
        crate::backend::gpu::set_max_dynamic_shared_bytes(&function, wide_smem)?;
        let starts: Vec<i32> = (0..count).step_by(EXPERT_TILE).map(|a| a as i32).collect();
        let counts: Vec<i32> = starts
            .iter()
            .map(|&a| (count - a as usize).min(EXPERT_TILE) as i32)
            .collect();
        let n = starts.len();
        let (slots, entries) = (s.clone_htod(&vec![0i32; n])?, s.clone_htod(&vec![0i32; n])?);
        let (starts, counts) = (s.clone_htod(&starts)?, s.clone_htod(&counts)?);
        let mut contrib = s.alloc_zeros::<f32>(count * width)?;
        unsafe {
            s.launch_builder(&function)
                .arg(&x_dev)
                .arg(&gate_up_dev)
                .arg(&down_dev)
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
                    shared_mem_bytes: wide_smem,
                })?;
        }
        let got = s.clone_dtoh(&contrib)?;
        let (rel, max) = f32_distance(&got, &ref_out);
        let ok = rel <= REF_LIMIT;
        println!(
            "EXPERT_FFN_ROUNDING_REF kernel={name} fp16={fp16} rel_l2={rel:.4e} max_abs={max:.4e} limit={REF_LIMIT:.4e} {}",
            if ok { "PASS" } else { "FAIL" }
        );
        ensure!(
            ok,
            "{name} rel_l2={rel:.4e} exceeds frozen limit {REF_LIMIT:.4e}"
        );
    }
    if !fp16 {
        let got = run_two_kernel_sm80(
            s,
            &module,
            (&x_dev, &gate_up_dev, &down_dev),
            (&token, &prob, &row),
            &[(0, count)],
            (1, 1, inter, count, 0),
        )?;
        let (rel, max) = f32_distance(&got, &ref_out);
        let ok = rel <= REF_LIMIT;
        println!(
            "EXPERT_FFN_ROUNDING_REF kernel=moe_head_expert_ffn_sm80 fp16={fp16} rel_l2={rel:.4e} max_abs={max:.4e} limit={REF_LIMIT:.4e} {}",
            if ok { "PASS" } else { "FAIL" }
        );
        ensure!(
            ok,
            "moe_head_expert_ffn_sm80 rel_l2={rel:.4e} exceeds frozen limit {REF_LIMIT:.4e}"
        );
    }
    Ok(())
}

/// Sink attention with official 64/8 GQA written at output row 5 of a sentinel-filled buffer
/// against the same attention at row 0: rows `[5, 5 + keys)` bit-identical, rows `[0, 5)` still
/// the sentinel.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn sink_attention_at_a_row_offset_matches_row_zero() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let (keys, heads, kv_heads, dim, row0) = (37usize, 64usize, 8usize, 128usize, 5usize);
    let device = Device::new(0)?;
    let fp16 = device.info.arch.fp16_stored_half();
    let s = &device.stream;
    let mut state = 0x9e37_79b9u32;
    let mut values = |n: usize| -> Vec<bf16> {
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                sink_input(bf16::from_f32(((state >> 24) as f32 - 128.0) / 64.0), fp16)
            })
            .collect()
    };
    let (q, k, v) = (
        s.clone_htod(&values(keys * heads * dim))?,
        s.clone_htod(&values(kv_heads * keys * dim))?,
        s.clone_htod(&values(kv_heads * keys * dim))?,
    );
    let sinks_host: Vec<f32> = (0..heads).map(|h| (h as f32 - 32.0) * 0.08).collect();
    let sinks = s.clone_htod(&sinks_host)?;
    let sentinel = sink_input(bf16::from_f32(-3.0), fp16);
    let run = |row0: usize| -> Result<Vec<bf16>> {
        let mut out = s.clone_htod(&vec![sentinel; (row0 + keys) * heads * dim])?;
        let mut flash =
            Flash::new(s.clone(), keys, heads, kv_heads, dim)?.with_full_single_probability()?;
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
                    kv_heads,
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
        "SINK_ROW_OFFSET_GQA heads={heads} kv_heads={kv_heads} values={} differing={differing} prefix_touched={touched} {}",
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
/// block) on 37 rows of 4 x 6,144 streams with a ±55 row-offset bias spread (110 > 104 so
/// `expf(-110) == 0` under global-max `exp`): bit-identical, matches CPU row-wise
/// `softmax + eps` Sinkhorn, and rejects the global-max `exp` mutant.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn mhc_mixes_rows_match_the_row_kernel() -> Result<()> {
    use crate::backend::gpu::{LaunchConfig, PushKernelArg};
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let (rows, mult, hidden) = (37usize, 4usize, 6144usize);
    let (n, mixes) = (mult * hidden, (2 + mult) * mult);
    let device = crate::backend::gpu::Device::new(0)?;
    let fp16 = device.info.arch.fp16_stored_half();
    let s = &device.stream;
    let mut state = 0x2545_f491u32;
    let mut next = |scale: f32| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 24) as f32 - 128.0) / 128.0 * scale
    };
    let x_host: Vec<u16> = (0..rows * n)
        .map(|_| {
            let v = next(2.0);
            if fp16 {
                half::f16::from_f32(v).to_bits()
            } else {
                bf16::from_f32(v).to_bits()
            }
        })
        .collect();
    let fns_host: Vec<f32> = (0..mixes * n).map(|_| next(0.01)).collect();
    let mut base_host: Vec<f32> = (0..mixes).map(|_| next(1.0)).collect();
    for v in &mut base_host[8..12] {
        *v += 55.0;
    }
    for v in &mut base_host[20..24] {
        *v -= 55.0;
    }
    let (x, fns, base) = (
        s.clone_htod(&x_host)?,
        s.clone_htod(&fns_host)?,
        s.clone_htod(&base_host)?,
    );
    let scale_host = [0.9f32, 1.1, 0.7];
    let scale = s.clone_htod(&scale_host)?;
    let run = |module: &str, name: &str, per_block: usize, shared: u32| -> Result<Vec<f32>> {
        let function =
            crate::backend::gpu::cubin::module(&device.ctx, module)?.load_function(name)?;
        if shared > 48 * 1024 {
            crate::backend::gpu::set_max_dynamic_shared_bytes(&function, shared)?;
        }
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
    // Check row 0 comb against CPU row-softmax Sinkhorn and against global-max exp mutant.
    let row0_x: Vec<f64> = x_host[..n]
        .iter()
        .map(|&b| {
            f64::from(if fp16 {
                half::f16::from_bits(b).to_f32()
            } else {
                bf16::from_bits(b).to_f32()
            })
        })
        .collect();
    let rms = (row0_x.iter().map(|v| v * v).sum::<f64>() / n as f64 + 1e-6).sqrt();
    let raw_res: Vec<f32> = (0..mult * mult)
        .map(|k| {
            let dot: f64 = row0_x
                .iter()
                .zip(&fns_host[(2 * mult + k) * n..(2 * mult + k + 1) * n])
                .map(|(&xv, &wv)| xv * f64::from(wv))
                .sum();
            (dot / rms) as f32 * scale_host[2] + base_host[2 * mult + k]
        })
        .collect();
    let gpu_comb0 = &four[2 * rows * mult..2 * rows * mult + mult * mult];
    let ref_row: Vec<f64> = sinkhorn_reference(&raw_res, mult, 20, 1e-12, true)
        .into_iter()
        .map(f64::from)
        .collect();
    let ref_global: Vec<f64> = sinkhorn_reference(&raw_res, mult, 20, 1e-12, false)
        .into_iter()
        .map(f64::from)
        .collect();
    let (row_rel, _) = f32_distance(gpu_comb0, &ref_row);
    let (global_rel, _) = f32_distance(gpu_comb0, &ref_global);
    let ok = differing == 0 && finite && row_rel <= 1e-2 && global_rel > 1e-1;
    println!(
        "MHC_MIXES_ROWS fp16={fp16} values={} differing={differing} finite={finite} row_softmax_rel={row_rel:.4e} global_exp_mutant_rel={global_rel:.4e} {}",
        four.len(),
        if ok { "PASS" } else { "FAIL" }
    );
    ensure!(
        ok,
        "differing={differing} finite={finite} row_rel={row_rel:.4e} global_rel={global_rel:.4e}"
    );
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
        f(&w.linear_g)?,
        b(&w.linear_qkv)?,
        b(&w.linear_proj)?,
        f(&w.q_norm)?,
        f(&w.k_norm)?,
        f(&w.sinks)?,
        f(&w.mlp_norm)?,
    ];
    match &w.mlp {
        Mlp::Dense { gate_up, down } => out.extend([b(gate_up)?, b(down)?]),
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
        out.extend([f(&site.proj)?, f(&site.bias)?, f(&site.scale)?]);
    }
    Ok(out)
}

/// Layer 0 (dense) and the first MoE layer uploaded from pinned host memory and from the
/// checkpoint against the resident upload: every tensor byte-identical. Control: layer 0's
/// resident tensors differ from the first MoE layer's.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_DIR (base/ dir with config.json)"]
fn streamed_weights_match_the_resident_weights() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let runtime = crate::test_support::TempDir::new("magi2-streamed")?;
    let dir = env("FF_MAGI2_DIR")?;
    let spec = Magi2Spec::read(&dir)?;
    let checkpoint = MappedCheckpoint::open(&dir)?;
    let manifest = checkpoint.magi2_manifest(&spec)?;
    let rt = Runtime::new(0, runtime.path())?;
    let s = rt.device.upload.clone();
    let source = (&spec, &checkpoint, &manifest);
    let resident = |layer: usize| -> Result<Vec<Vec<u8>>> {
        let l = Layer::load(rt.clone(), source, &dir, (layer, Placement::Device))?;
        weight_bytes(l.resident().context("resident weights")?, &rt.device.stream)
    };
    let moe = *spec.moe.layers.first().context("no MoE layer")?;
    let mut pass = true;
    for layer in [0, moe] {
        let reference = resident(layer)?;
        for placement in [Placement::Pinned, Placement::Disk] {
            let l = Layer::load(rt.clone(), source, &dir, (layer, placement))?;
            let data = if let Home::Disk(files) = &l.home {
                let (budget, _) = SupplyBudget::detect(&rt.device, &dir, spec.moe.expert_ffn)?;
                Some(Layer::read_tables(
                    files,
                    pinned_zeros(&rt.device.ctx, budget.buffer(&spec, layer))?,
                    rt.half,
                )?)
            } else {
                None
            };
            let w = l
                .streamed(
                    &spec,
                    &s,
                    Arena::new(
                        &s,
                        WorkShape::of(&spec, l.expert_sub),
                        1,
                        align(spec.heads * 4) + streamed_layer_bytes(&spec, layer, ALIGN),
                    )?,
                    data.as_ref(),
                )?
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
    let control = resident(0)? != resident(moe)?;
    println!("MAGI2_STREAMED control layer0!=layer{moe} {control}");
    ensure!(control, "layers 0 and {moe} upload identical tensors");
    ensure!(pass, "a streamed upload differs from the resident upload");
    Ok(())
}

/// Official-spec mini-model gate without official weights: verifies 4-axis RoPE, teacher-forced
/// outputs for every dense and MoE layer, full E2E `Model::forward` on `small51` (51 rows) and
/// `tile71` (71 rows, multi-tile `t32` MoE), multi-pass `ExpertPool` + host cache bit-identity,
/// and 6 discriminating negative controls (`rmsnorm_plus1`, `swiglu_interleaved`,
/// `sinkhorn_global_exp`, `rope_16_bands`, `w_gate_up_swap`, `no_sinks`, plus `linear_g_bf16`).
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_MINI_DIR"]
fn magi2_mini_model_matches_publisher_layers_and_e2e() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let mini_dir = env("FF_MAGI2_MINI_DIR")?;
    let ckpt_dir = mini_dir.join("ckpt");
    let staged = crate::test_support::TempDir::new("magi2-mini-ckpt")?;
    for entry in std::fs::read_dir(&ckpt_dir)? {
        let entry = entry?;
        std::fs::copy(entry.path(), staged.path().join(entry.file_name()))?;
    }
    let raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(mini_dir.join("config.json"))?)?;
    let arch = raw
        .get("arch_config")
        .context("mini_gate config.json missing arch_config")?;
    std::fs::write(staged.path().join("config.json"), serde_json::to_vec(arch)?)?;
    let model_dir = staged.path();
    let spec = Magi2Spec::read(model_dir)?;
    let runtime = crate::test_support::TempDir::new("magi2-mini")?;
    let model = Model::open(model_dir, 0, runtime.path())?;
    let layers = (0..spec.layers)
        .map(|i| model.load(i, Placement::Device))
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        !layers[0].runtime_half(),
        "FP16-storage limits must be frozen separately before an sm75 run"
    );
    let bands = crate::models::magi2::freq_bands(spec.rope_bands());
    let mut pass = true;

    for tag in ["small51", "tile71"] {
        let path = mini_dir.join(format!("ref_{tag}.safetensors"));
        let bytes = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        let tensors = SafeTensors::deserialize(&bytes)?;
        let video = f32s(tensors.tensor("video")?.data());
        let audio = f32s(tensors.tensor("audio")?.data());
        let text = f32s(tensors.tensor("text")?.data());
        let coords = f32s(tensors.tensor("coords")?.data());
        let time = f32s(tensors.tensor("time")?.data());
        let v_rows = video.len() / spec.video_in;
        let a_rows = audio.len() / spec.audio_in;
        let t_rows = text.len() / spec.text_in;
        let rows = v_rows + a_rows + t_rows;
        let ranges = [
            (0, v_rows, 0),
            (v_rows, a_rows, 1),
            (v_rows + a_rows, t_rows, 2),
        ];
        let sequences = [(0, rows)];

        // 1. 4-axis RoPE check
        let rope = crate::models::magi2::rope_table(&coords, &bands)?;
        let rope_ref = values(&tensors, "rope")?;
        let (rope_rel, rope_max) = f32_distance(&rope, &rope_ref);
        let rope_ok = rope_rel <= MINI_ROPE_LIMIT.0 && rope_max <= MINI_ROPE_LIMIT.1;
        pass &= rope_ok;
        println!(
            "MAGI2_MINI_ROPE shape={tag} rel_l2={rope_rel:.4e} max_abs={rope_max:.4e} limit=({:.4e}, {:.4e}) {}",
            MINI_ROPE_LIMIT.0,
            MINI_ROPE_LIMIT.1,
            if rope_ok { "PASS" } else { "FAIL" }
        );

        // 1b. Isolated PreAdapter and PostAdapter checks (zero MoE routing)
        let owners = [(0, 0), (0, 1), (0, 2)];
        let tokens = [Tokens {
            video: &video,
            audio: &audio,
            text: &text,
            ref_audios: &[],
            ref_visuals: &[],
            coords: &coords,
            time: &time,
        }];
        let s_adp = model.rt.device.stream.clone();
        let pre_dev = model.pre_adapter(
            &mut adapter_space(&model, rows)?,
            &tokens,
            &ranges,
            &owners,
            &time,
            rows,
        )?;
        let pre_got = model.rt.widen(&s_adp.clone_dtoh(&*pre_dev)?);
        if tag == "small51" {
            let video = video.repeat(275);
            let time = time[..v_rows].repeat(275);
            let n = time.len();
            assert_eq!(n, MLP_ROWS + 58);
            let long = [Tokens {
                video: &video,
                audio: &[],
                text: &[],
                ref_audios: &[],
                ref_visuals: &[],
                coords: &[],
                time: &time,
            }];
            let pre = |chunk| -> Result<_> {
                let x = model.pre_adapter(
                    &mut adapter_space(&model, n)?,
                    &long,
                    &[(0, n, 0)],
                    &[(0, 0)],
                    &time,
                    chunk,
                )?;
                Ok(s_adp.clone_dtoh(&*x)?)
            };
            let full = pre(n)?;
            let split = pre(MLP_ROWS)?;
            assert!(
                full.iter()
                    .zip(&split)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
            println!("MAGI2_PRE_BLOCKS rows={n} bit_eq=true");
        }
        let pre_ref = values(&tensors, "pre_hidden")?;
        let (pre_rel, pre_max) = f32_distance(&pre_got, &pre_ref);
        let pre_ok = pre_rel <= MINI_ADAPTER_REL_L2;
        pass &= pre_ok;
        println!(
            "MAGI2_MINI_PREADAPTER shape={tag} rel_l2={pre_rel:.4e} max_abs={pre_max:.4e} limit={MINI_ADAPTER_REL_L2:.4e} {}",
            if pre_ok { "PASS" } else { "FAIL" }
        );
        let last_ref_bf16: Vec<bf16> = values(&tensors, &format!("layer{}_out", spec.layers - 1))?
            .iter()
            .map(|&v| bf16::from_f64(v))
            .collect();
        let last_dev = s_adp.clone_htod(&last_ref_bf16)?;
        let post_got = model.post_adapter(
            adapter_space(&model, rows)?,
            &last_dev,
            &ranges,
            &owners,
            1,
            rows,
        )?;
        let vel_v_ref = values(&tensors, "vel_video")?;
        let vel_a_ref = values(&tensors, "vel_audio")?;
        let post_parts = model.post_adapter(
            adapter_space(&model, rows)?,
            &last_dev,
            &ranges,
            &owners,
            1,
            13,
        )?;
        assert!(bits(&post_parts[0].video) == bits(&post_got[0].video));
        assert!(bits(&post_parts[0].audio) == bits(&post_got[0].audio));
        let (pv_rel, pv_max) = f32_distance(&post_got[0].video, &vel_v_ref);
        let (pa_rel, pa_max) = f32_distance(&post_got[0].audio, &vel_a_ref);
        let post_ok = pv_rel <= MINI_ADAPTER_REL_L2 && pa_rel <= MINI_ADAPTER_REL_L2;
        pass &= post_ok;
        println!(
            "MAGI2_MINI_POSTADAPTER shape={tag} video_rel_l2={pv_rel:.4e} video_max={pv_max:.4e} audio_rel_l2={pa_rel:.4e} audio_max={pa_max:.4e} limit={MINI_ADAPTER_REL_L2:.4e} {}",
            if post_ok { "PASS" } else { "FAIL" }
        );

        // 2. Teacher-forced per-layer check (dense mm_layers + MoE layers)
        let mut prev_input: Vec<bf16> = f32s(tensors.tensor("pre_hidden")?.data())
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        for (li, layer) in layers.iter().enumerate() {
            let is_moe = spec.moe.layers.contains(&li);
            let mut pool = if is_moe {
                Some(ExpertPool::fit(layer, rows)?)
            } else {
                None
            };
            let out = layer.forward(&prev_input, &rope, (&ranges, &sequences), pool.as_mut())?;
            let layer_ref = values(&tensors, &format!("layer{li}_out"))?;
            let (rel, max) = f32_distance(&out, &layer_ref);
            let ok = rel <= MINI_LAYER_REL_L2;
            pass &= ok;
            println!(
                "MAGI2_MINI_LAYER shape={tag} layer={li} moe={is_moe} sets={} rel_l2={rel:.4e} max_abs={max:.4e} limit={MINI_LAYER_REL_L2:.4e} {}",
                layer.sets(),
                if ok { "PASS" } else { "FAIL" }
            );
            prev_input = layer_ref.iter().map(|&v| bf16::from_f64(v)).collect();
        }

        // 3. Full E2E Model::forward + split ExpertPool & host cache bit-identity
        let mut pool = model.expert_pool([v_rows, a_rows, t_rows])?;
        pool.admitted[0] += 1;
        assert!(model.forward(&tokens, &mut pool).is_err());
        pool.admitted[0] -= 1;
        let vel = model.forward(&tokens, &mut pool)?;
        let (v_rel, v_max) = f32_distance(&vel[0].video, &vel_v_ref);
        let (a_rel, a_max) = f32_distance(&vel[0].audio, &vel_a_ref);
        let e2e_ok = v_rel <= MINI_E2E_REL_L2 && a_rel <= MINI_E2E_REL_L2;
        pass &= e2e_ok;
        println!(
            "MAGI2_MINI_E2E shape={tag} rows={rows} video_rel_l2={v_rel:.4e} video_max={v_max:.4e} audio_rel_l2={a_rel:.4e} audio_max={a_max:.4e} limit={MINI_E2E_REL_L2:.4e} {}",
            if e2e_ok { "PASS" } else { "FAIL" }
        );

        let mut pair_pool = model.expert_pool([2 * v_rows, 2 * a_rows, 2 * t_rows])?;
        let pair = [&tokens[0], &tokens[0]].map(|t| Tokens {
            video: t.video,
            audio: t.audio,
            text: t.text,
            ref_audios: t.ref_audios,
            ref_visuals: t.ref_visuals,
            coords: t.coords,
            time: t.time,
        });
        let page = model.rt.device.allocation_granularity()?;
        let replan = |pool: &mut ExpertPool| {
            let mask: Vec<_> = pool.layers.iter().map(|l| l.resident().is_none()).collect();
            let streamed = streamed_pair_bytes(&spec, &mask);
            pool.workspace = (
                forward_bytes(
                    &spec,
                    page,
                    pool.admitted,
                    streamed,
                    pool.width,
                    pool.blocks,
                    model.expert_sub,
                ),
                streamed,
            );
        };
        pair_pool.blocks = Blocks::whole(2 * rows);
        replan(&mut pair_pool);
        let whole = model.forward(&pair, &mut pair_pool)?;
        pair_pool.blocks.query = 64;
        pair_pool.blocks.cache_norm = false;
        replan(&mut pair_pool);
        let split = model.forward(&pair, &mut pair_pool)?;
        for (v, h) in split.iter().zip(&whole) {
            assert!(bits(&v.video) == bits(&h.video) && bits(&v.audio) == bits(&h.audio));
        }
        println!("MAGI2_BLOCKS shape={tag} sequences=2 query=64 bit_eq=true");
        drop(pair_pool);

        let stream = streamed_pair_bytes(&spec, &vec![true; spec.layers]);
        let keep = forward_reservation_bytes(
            &spec,
            page,
            [v_rows, a_rows, t_rows],
            stream,
            pool.width,
            model.expert_sub,
        )?;
        pool.layers = Rc::new(
            (0..spec.layers)
                .map(|i| model.load(i, Placement::Disk))
                .collect::<Result<_>>()?,
        );
        let (budget, _) = SupplyBudget::detect(&model.rt.device, &model.dir, spec.moe.expert_ffn)?;
        pool.buffers = (0..2)
            .map(|_| pinned_zeros(&model.rt.device.ctx, budget.largest(&spec)))
            .collect::<Result<_>>()?;
        replan(&mut pool);
        let device = &model.rt.device;
        device.stream.synchronize()?;
        device.upload.synchronize()?;
        let streamed = crate::backend::with_verbose(true, || model.forward(&tokens, &mut pool))?;
        device.stream.synchronize()?;
        device.upload.synchronize()?;
        let (start, low, used, reserved, high) = MEMORY.get();
        let peak = start.checked_sub(low).context("free bytes increased")?;
        println!(
            "MAGI2_MEMORY free={start} min={low} used={used} reserved={reserved} high={high} old={}",
            high - used
        );
        assert_eq!(
            crate::backend::gpu::default_mem_pool_used(&device.ctx)?,
            used
        );
        assert_eq!(high, reserved);
        assert!(
            peak > 0 && peak <= keep,
            "forward peak {peak} exceeds {keep}"
        );
        assert!(bits(&vel[0].video) == bits(&streamed[0].video));
        assert!(bits(&vel[0].audio) == bits(&streamed[0].audio));
        DIRTY.set(true);
        let probe = model.pause(pool.admitted, pool.blocks, pool.width);
        DIRTY.set(false);
        probe?;
        DIRTY.set(true);
        let dirty = model.forward(&tokens, &mut pool);
        DIRTY.set(false);
        let dirty = dirty?;
        assert_eq!(bits(&streamed[0].video), bits(&dirty[0].video));
        assert_eq!(bits(&streamed[0].audio), bits(&dirty[0].audio));
        println!("MAGI2_DIRTY shape={tag} pattern=0xff bit_eq=true");
        println!("MAGI2_STREAMED shape={tag} peak={peak} reservation={keep} bit_eq=true");
        let slots = spec.moe.layers.len() * spec.moe.heads * spec.moe.experts;
        for (device, host, staging) in [(0, slots / 2, 2), (0, 0, 2), (2, 2, 2), (0, 0, 3)] {
            let mut split = model.supply(SupplyPlan {
                staging,
                width: 2,
                device,
                host,
                depth: 2,
                ring: 4,
            })?;
            split.admitted = pool.admitted;
            split.layers = Rc::new(
                (0..spec.layers)
                    .map(|i| model.load(i, Placement::Pinned))
                    .collect::<Result<Vec<_>>>()?,
            );
            replan(&mut split);
            for step in 0..2 {
                let before = split.loaded();
                let out = model.forward(&tokens, &mut split)?;
                assert_eq!(
                    split.loaded() - before,
                    (slots - 2 * (device + host)) as u64
                );
                assert!(bits(&vel[0].video) == bits(&out[0].video));
                assert!(bits(&vel[0].audio) == bits(&out[0].audio));
                println!(
                    "MAGI2_BATCH shape={tag} device={device} host={host} step={step} disk={} bit_eq=true",
                    split.loaded() - before
                );
            }
            split.start()?;
            assert!(split.start().is_err());
            if staging > 2 {
                split.prefetch()?;
                let slot = &mut split.ready.front_mut().unwrap().1;
                *slot = (*slot + 1) % staging;
                let first = spec.moe.layers[0];
                assert!(split.acquire(&model.rt.device.stream, first, 0).is_err());
                println!("MAGI2_ROLL staging={staging} wrong_slot_rejected=true");
            }
        }
    }

    // 4. Discriminating negative controls on small51 (all 6 required controls + linear_g_bf16)
    let small_bytes = std::fs::read(mini_dir.join("ref_small51.safetensors"))?;
    let small = SafeTensors::deserialize(&small_bytes)?;
    let coords = f32s(small.tensor("coords")?.data());
    let rows = coords.len() / 10;
    let v_rows = small.tensor("video")?.shape()[0];
    let a_rows = small.tensor("audio")?.shape()[0];
    let t_rows = small.tensor("text")?.shape()[0];
    let ranges = [
        (0, v_rows, 0),
        (v_rows, a_rows, 1),
        (v_rows + a_rows, t_rows, 2),
    ];
    let sequences = [(0, rows)];
    let rope = crate::models::magi2::rope_table(&coords, &bands)?;
    let pre_hidden: Vec<bf16> = f32s(small.tensor("pre_hidden")?.data())
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let layer0_ref = values(&small, "layer0_out")?;
    let layer1_in: Vec<bf16> = layer0_ref.iter().map(|&v| bf16::from_f64(v)).collect();
    let layer1_ref = values(&small, "layer1_out")?;

    // Control 1: rope_16_bands (wrong band count from head_dim/8=16 instead of hidden/heads/8=12)
    let wrong_bands = crate::models::magi2::freq_bands(spec.head_dim / 8);
    let wrong_rope_full = crate::models::magi2::rope_table(&coords, &wrong_bands)?;
    let wrong_stride = 8 * wrong_bands.len();
    let mut wrong_rope = Vec::with_capacity(rows * spec.rotary_dim());
    for r in 0..rows {
        let row = &wrong_rope_full[r * wrong_stride..(r + 1) * wrong_stride];
        wrong_rope.extend_from_slice(&row[..spec.rotary_dim() / 2]);
        wrong_rope
            .extend_from_slice(&row[wrong_stride / 2..wrong_stride / 2 + spec.rotary_dim() / 2]);
    }
    let out_c1 = layers[0].forward(&pre_hidden, &wrong_rope, (&ranges, &sequences), None)?;
    let (c1_rel, _) = f32_distance(&out_c1, &layer0_ref);
    println!(
        "MAGI2_MINI_CONTROL name=rope_16_bands rel_l2={c1_rel:.4e} limit={MINI_LAYER_REL_L2:.4e}"
    );
    ensure!(
        c1_rel > MINI_LAYER_REL_L2,
        "rope_16_bands control stayed within limit"
    );

    let checkpoint = MappedCheckpoint::open(&ckpt_dir)?;
    let manifest = checkpoint.magi2_manifest(&spec)?;
    let rt = layers[0].rt.clone();
    let s = rt.device.stream.clone();

    // Control 2: rmsnorm_plus1 (add +1.0 to layer 0 attention_norm)
    {
        let mut l0 = Layer::load(
            rt.clone(),
            (&spec, &checkpoint, &manifest),
            &ckpt_dir,
            (0, Placement::Device),
        )?;
        let Home::Device(w) = &mut l0.home else {
            anyhow::bail!("expected resident");
        };
        let mut norm_host = s.clone_dtoh(&*w.attention_norm)?;
        for v in &mut norm_host {
            *v += 1.0;
        }
        s.memcpy_htod(&norm_host, &mut *w.attention_norm)?;
        let out = l0.forward(&pre_hidden, &rope, (&ranges, &sequences), None)?;
        let (rel, _) = f32_distance(&out, &layer0_ref);
        println!(
            "MAGI2_MINI_CONTROL name=rmsnorm_plus1 rel_l2={rel:.4e} limit={MINI_LAYER_REL_L2:.4e}"
        );
        ensure!(
            rel > MINI_LAYER_REL_L2,
            "rmsnorm_plus1 control stayed within limit"
        );
    }

    // Control 3: swiglu_interleaved (interleave gate and up rows of layer 0 dense MLP)
    {
        let mut l0 = Layer::load(
            rt.clone(),
            (&spec, &checkpoint, &manifest),
            &ckpt_dir,
            (0, Placement::Device),
        )?;
        let Home::Device(w) = &mut l0.home else {
            anyhow::bail!("expected resident");
        };
        let Mlp::Dense { gate_up, .. } = &mut w.mlp else {
            anyhow::bail!("expected dense");
        };
        let orig = s.clone_dtoh(&**gate_up)?;
        let ffn = spec.dense_ffn;
        let h = spec.hidden;
        let mut interleaved = vec![bf16::ZERO; orig.len()];
        for set in 0..l0.sets {
            let base = set * 2 * ffn * h;
            for i in 0..ffn {
                interleaved[base + (2 * i) * h..base + (2 * i + 1) * h]
                    .copy_from_slice(&orig[base + i * h..base + (i + 1) * h]);
                interleaved[base + (2 * i + 1) * h..base + (2 * i + 2) * h]
                    .copy_from_slice(&orig[base + (ffn + i) * h..base + (ffn + i + 1) * h]);
            }
        }
        s.memcpy_htod(&interleaved, &mut **gate_up)?;
        let out = l0.forward(&pre_hidden, &rope, (&ranges, &sequences), None)?;
        let (rel, _) = f32_distance(&out, &layer0_ref);
        println!(
            "MAGI2_MINI_CONTROL name=swiglu_interleaved rel_l2={rel:.4e} limit={MINI_LAYER_REL_L2:.4e}"
        );
        ensure!(
            rel > MINI_LAYER_REL_L2,
            "swiglu_interleaved control stayed within limit"
        );
    }

    // Control 4a: sinkhorn_global_exp (verify layer 0 mhc_attn bias ±55 spread diverges under global-max exp)
    {
        let Home::Device(w) = &layers[0].home else {
            anyhow::bail!("expected resident");
        };
        let bias = s.clone_dtoh(&*w.sites[0].bias)?;
        let row_ref: Vec<f64> = sinkhorn_reference(&bias[8..24], spec.streams, 20, 1e-12, true)
            .into_iter()
            .map(f64::from)
            .collect();
        let global_mut = sinkhorn_reference(&bias[8..24], spec.streams, 20, 1e-12, false);
        let (rel, _) = f32_distance(&global_mut, &row_ref);
        println!(
            "MAGI2_MINI_CONTROL name=sinkhorn_global_exp rel_l2={rel:.4e} limit={MINI_LAYER_REL_L2:.4e}"
        );
        ensure!(
            rel > MINI_LAYER_REL_L2,
            "sinkhorn_global_exp control stayed within limit"
        );
    }

    // Control 4b: mhc_res_transpose (transpose res[4x4] in mhc_attn proj and bias on GPU layer 0)
    {
        let mut l0 = Layer::load(
            rt.clone(),
            (&spec, &checkpoint, &manifest),
            &ckpt_dir,
            (0, Placement::Device),
        )?;
        let Home::Device(w) = &mut l0.home else {
            anyhow::bail!("expected resident");
        };
        let wide = spec.streams * spec.hidden;
        let mixes = (2 + spec.streams) * spec.streams;
        let n = spec.streams;
        let orig_proj = s.clone_dtoh(&*w.sites[0].proj)?;
        let mut proj_t = orig_proj.clone();
        for set in 0..l0.sets {
            for r in 0..n {
                for c in 0..n {
                    let src = (set * mixes + 2 * n + c * n + r) * wide;
                    let dst = (set * mixes + 2 * n + r * n + c) * wide;
                    proj_t[dst..dst + wide].copy_from_slice(&orig_proj[src..src + wide]);
                }
            }
        }
        let orig_bias = s.clone_dtoh(&*w.sites[0].bias)?;
        let mut bias_t = orig_bias.clone();
        for r in 0..n {
            for c in 0..n {
                bias_t[2 * n + r * n + c] = orig_bias[2 * n + c * n + r];
            }
        }
        s.memcpy_htod(&proj_t, &mut *w.sites[0].proj)?;
        s.memcpy_htod(&bias_t, &mut *w.sites[0].bias)?;
        let out = l0.forward(&pre_hidden, &rope, (&ranges, &sequences), None)?;
        let (rel, _) = f32_distance(&out, &layer0_ref);
        println!(
            "MAGI2_MINI_CONTROL name=mhc_res_transpose rel_l2={rel:.4e} limit={MINI_LAYER_REL_L2:.4e}"
        );
        ensure!(
            rel > MINI_LAYER_REL_L2,
            "mhc_res_transpose control stayed within limit"
        );
    }

    // Control 5: w_gate_up_swap (swap gate and up halves of every MoE expert slot in layer 1)
    {
        let l1 = &layers[1];
        let mut pool = ExpertPool::fit(l1, rows)?;
        let stride = pool.gate_bytes / pool.width;
        for entry in &mut pool.entries {
            let mut raw = s.clone_dtoh(entry)?;
            for item in raw[..pool.gate_bytes].chunks_exact_mut(stride) {
                let (first, second) = item.split_at_mut(stride / 2);
                first.swap_with_slice(second);
            }
            *entry = s.clone_htod(&raw)?;
        }
        let before = pool.loaded();
        let out = l1.forward(&layer1_in, &rope, (&ranges, &sequences), Some(&mut pool))?;
        ensure!(
            pool.loaded() == before,
            "w_gate_up_swap control reloaded from disk"
        );
        let (rel, _) = f32_distance(&out, &layer1_ref);
        println!(
            "MAGI2_MINI_CONTROL name=w_gate_up_swap rel_l2={rel:.4e} limit={MINI_LAYER_REL_L2:.4e}"
        );
        ensure!(
            rel > MINI_LAYER_REL_L2,
            "w_gate_up_swap control stayed within limit"
        );
    }

    // Control 6: no_sinks (sinks = -inf on layer 0)
    {
        let mut l0 = Layer::load(
            rt.clone(),
            (&spec, &checkpoint, &manifest),
            &ckpt_dir,
            (0, Placement::Device),
        )?;
        let Home::Device(w) = &mut l0.home else {
            anyhow::bail!("expected resident");
        };
        s.memcpy_htod(&vec![f32::NEG_INFINITY; w.sinks.len()], &mut *w.sinks)?;
        let out = l0.forward(&pre_hidden, &rope, (&ranges, &sequences), None)?;
        let (rel, _) = f32_distance(&out, &layer0_ref);
        println!("MAGI2_MINI_CONTROL name=no_sinks rel_l2={rel:.4e} limit={MINI_LAYER_REL_L2:.4e}");
        ensure!(
            rel > MINI_LAYER_REL_L2,
            "no_sinks control stayed within limit"
        );
    }

    // Control 7: zero_linear_g (disables F32 output gate on layer 0)
    {
        let mut l0 = Layer::load(
            rt.clone(),
            (&spec, &checkpoint, &manifest),
            &ckpt_dir,
            (0, Placement::Device),
        )?;
        let Home::Device(w) = &mut l0.home else {
            anyhow::bail!("expected resident");
        };
        s.memset_zeros(&mut *w.linear_g)?;
        let out = l0.forward(&pre_hidden, &rope, (&ranges, &sequences), None)?;
        let (rel, _) = f32_distance(&out, &layer0_ref);
        println!(
            "MAGI2_MINI_CONTROL name=zero_linear_g rel_l2={rel:.4e} limit={MINI_LAYER_REL_L2:.4e}"
        );
        ensure!(
            rel > MINI_LAYER_REL_L2,
            "zero_linear_g control stayed within limit"
        );
    }

    println!("MAGI2_MINI_MODEL {}", if pass { "PASS" } else { "FAIL" });
    ensure!(pass, "MAGI-2 mini-model gate exceeded a frozen limit");
    Ok(())
}

#[test]
#[ignore = "requires GPU window; exercises MAGI-2 Runtime fault_modules and mhc_update"]
fn magi2_mhc_fp16_store_fault_detected_gpu() -> Result<()> {
    use crate::backend::gpu::contracts::TensorMut;
    use crate::backend::gpu::cubin;
    use crate::backend::gpu::ops::mhc::{HcCombOrientation, HcRounding, HcUpdate};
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
    // Stream one depends on the old stream zero even after the first store.
    let (n, h) = (4u32, 6144u32);
    let stride = [u64::from(n * h), u64::from(h), 1];
    let sub = s.clone_htod(&vec![encode(1.0); h as usize])?;
    let post = s.clone_htod(&[1.0f32, 0.0, 0.25, 0.5])?;
    let comb = s.clone_htod(&[
        1.0f32, 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.,
    ])?;
    let run = |in_place: bool, early: bool| -> Result<Vec<u16>> {
        let mut values: Vec<_> = (0..n * h)
            .map(|i| encode((i % 251) as f32 / 64.0))
            .collect();
        if early {
            for (i, x) in values[..h as usize].iter_mut().enumerate() {
                *x = encode((i % 251) as f32 / 64.0 + 1.0);
            }
        }
        let input = s.clone_htod(&values)?;
        let output = s.alloc_zeros::<bf16>(values.len())?;
        let dst = if in_place { &input } else { &output };
        rt.prepare_faults(&s)?;
        rt.mhc.update(
            &s,
            view(&sub, &s, 0, [1, h], [u64::from(h), 1])?,
            view(&input, &s, 0, [1, n, h], stride)?,
            HcUpdate {
                post: view(&post, &s, 0, [1, n], [4, 1])?,
                comb: view(&comb, &s, 0, [1, n, n], [16, 4, 1])?,
                rounding: HcRounding::Fp32,
                orientation: HcCombOrientation::Plain,
            },
            &mut TensorMut(view(dst, &s, 0, [1, n, h], stride)?),
        )?;
        rt.finish_faults(&s, "mHC four streams")?;
        Ok(s.clone_dtoh(dst)?.into_iter().map(bf16::to_bits).collect())
    };
    let reference = run(false, false)?;
    assert!(reference == run(true, false)?);
    let second = h as usize..2 * h as usize;
    assert_ne!(&reference[second.clone()], &run(false, true)?[second]);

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
        let verdict = rt
            .mhc
            .update(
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
            )
            .and_then(|()| rt.finish_faults(&s, "MAGI-2 mhc fault gate"));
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
            format!("{err:#}").to_ascii_lowercase().contains("mhc"),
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

/// Official-spec mini-model R2V forward gate (`65` rows: `12` video, `9` audio, `11` text,
/// `15` ref_audios [7 standalone + 8 paired], `18` ref_visuals [6 image + 12 video]): verifies
/// bit-exact R2V coords, 4-axis RoPE, isolated `PreAdapter`/`PostAdapter`, teacher-forced
/// per-layer `0..3` (with per-segment `rel_l2`), `Model::forward` against publisher
/// `Sequence.forward`, and a discriminating zero-reference negative control.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_MINI_DIR, FF_MAGI2_R2V_REFS"]
fn magi2_mini_r2v_forward_matches_publisher_sequence() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let mini_dir = env("FF_MAGI2_MINI_DIR")?;
    let refs_dir = env("FF_MAGI2_R2V_REFS")?;
    let ckpt_dir = mini_dir.join("ckpt");
    let staged = crate::test_support::TempDir::new("magi2-mini-r2v-ckpt")?;
    for entry in std::fs::read_dir(&ckpt_dir)? {
        let entry = entry?;
        std::fs::copy(entry.path(), staged.path().join(entry.file_name()))?;
    }
    let raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(mini_dir.join("config.json"))?)?;
    let arch = raw
        .get("arch_config")
        .context("mini_gate config.json missing arch_config")?;
    std::fs::write(staged.path().join("config.json"), serde_json::to_vec(arch)?)?;
    let runtime = crate::test_support::TempDir::new("magi2-mini-r2v")?;
    let model = Model::open(staged.path(), 0, runtime.path())?;
    let spec = &model.spec;
    let layers = (0..spec.layers)
        .map(|i| model.load(i, Placement::Device))
        .collect::<Result<Vec<_>>>()?;

    let bytes = std::fs::read(refs_dir.join("mini_r2v_ref.safetensors"))?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    let video = f32s(tensors.tensor("video")?.data());
    let audio = f32s(tensors.tensor("audio")?.data());
    let text = f32s(tensors.tensor("text")?.data());
    let ref_audios = f32s(tensors.tensor("ref_audios")?.data());
    let ref_visuals = f32s(tensors.tensor("ref_visuals")?.data());
    let coords_ref = f32s(tensors.tensor("coords")?.data());
    let time = f32s(tensors.tensor("time")?.data());
    let rope_ref = values(&tensors, "rope")?;
    let pre_ref = values(&tensors, "pre_hidden")?;
    let vel_v_ref = values(&tensors, "vel_video")?;
    let vel_a_ref = values(&tensors, "vel_audio")?;

    let ref_shapes = crate::models::magi2::ReferenceShapes {
        audio_lens: vec![7, 8],
        audio_parents: vec![None, Some(0)],
        image_grids: vec![[2, 3]],
        video_grids: vec![[2, 2, 3]],
    };
    let coords = crate::models::magi2::SamplerConfig::OFFICIAL.sequence_coords_with_refs(
        [2, 2, 3],
        25.0,
        9,
        11,
        &ref_shapes,
    )?;
    let coord_diffs = coords
        .iter()
        .zip(&coords_ref)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    ensure!(
        coords.len() == coords_ref.len() && coord_diffs == 0,
        "mini R2V coords bit_diffs={coord_diffs}"
    );

    let v_rows = video.len() / spec.video_in;
    let a_rows = audio.len() / spec.audio_in;
    let t_rows = text.len() / spec.text_in;
    let ra_rows = ref_audios.len() / spec.audio_in;
    let rv_rows = ref_visuals.len() / spec.video_in;
    let rows = v_rows + a_rows + t_rows + ra_rows + rv_rows;
    let ranges = [
        (0, v_rows, 0),
        (v_rows, a_rows, 1),
        (v_rows + a_rows, t_rows, 2),
        (v_rows + a_rows + t_rows, ra_rows, 1),
        (v_rows + a_rows + t_rows + ra_rows, rv_rows, 0),
    ];
    let owners = [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)];
    let sequences = [(0, rows)];
    let wide = spec.streams * spec.hidden;
    let seg_rels = |got: &[f32], reference: &[f64]| -> [f64; 5] {
        ranges.map(|(start, len, _)| {
            f32_distance(
                &got[start * wide..(start + len) * wide],
                &reference[start * wide..(start + len) * wide],
            )
            .0
        })
    };

    let mut pass = true;
    let bands = crate::models::magi2::freq_bands(spec.rope_bands());
    let rope = crate::models::magi2::rope_table(&coords, &bands)?;
    let (rope_rel, rope_max) = f32_distance(&rope, &rope_ref);
    let rope_ok = rope_rel <= MINI_ROPE_LIMIT.0 && rope_max <= MINI_ROPE_LIMIT.1;
    pass &= rope_ok;
    println!(
        "MAGI2_MINI_R2V_ROPE rel_l2={rope_rel:.4e} max_abs={rope_max:.4e} limit=({:.4e}, {:.4e}) {}",
        MINI_ROPE_LIMIT.0,
        MINI_ROPE_LIMIT.1,
        if rope_ok { "PASS" } else { "FAIL" }
    );

    let tokens = [Tokens {
        video: &video,
        audio: &audio,
        text: &text,
        ref_audios: &ref_audios,
        ref_visuals: &ref_visuals,
        coords: &coords,
        time: &time,
    }];
    let s_adp = model.rt.device.stream.clone();
    let pre_dev = model.pre_adapter(
        &mut adapter_space(&model, rows)?,
        &tokens,
        &ranges,
        &owners,
        &time,
        rows,
    )?;
    let pre_got = model.rt.widen(&s_adp.clone_dtoh(&*pre_dev)?);
    let (pre_rel, pre_max) = f32_distance(&pre_got, &pre_ref);
    let pre_seg = seg_rels(&pre_got, &pre_ref);
    let pre_ok = pre_rel <= MINI_ADAPTER_REL_L2;
    pass &= pre_ok;
    println!(
        "MAGI2_MINI_R2V_PREADAPTER rel_l2={pre_rel:.4e} max_abs={pre_max:.4e} segs=(v={:.3e},a={:.3e},t={:.3e},ra={:.3e},rv={:.3e}) limit={MINI_ADAPTER_REL_L2:.4e} {}",
        pre_seg[0],
        pre_seg[1],
        pre_seg[2],
        pre_seg[3],
        pre_seg[4],
        if pre_ok { "PASS" } else { "FAIL" }
    );

    let last_ref_bf16: Vec<bf16> = values(&tensors, &format!("layer{}_out", spec.layers - 1))?
        .iter()
        .map(|&v| bf16::from_f64(v))
        .collect();
    let last_dev = s_adp.clone_htod(&last_ref_bf16)?;
    let post_got = model.post_adapter(
        adapter_space(&model, rows)?,
        &last_dev,
        &ranges,
        &owners,
        1,
        rows,
    )?;
    let (pv_rel, pv_max) = f32_distance(&post_got[0].video, &vel_v_ref);
    let (pa_rel, pa_max) = f32_distance(&post_got[0].audio, &vel_a_ref);
    let post_ok = pv_rel <= MINI_ADAPTER_REL_L2 && pa_rel <= MINI_ADAPTER_REL_L2;
    pass &= post_ok;
    println!(
        "MAGI2_MINI_R2V_POSTADAPTER video_rel_l2={pv_rel:.4e} video_max={pv_max:.4e} audio_rel_l2={pa_rel:.4e} audio_max={pa_max:.4e} limit={MINI_ADAPTER_REL_L2:.4e} {}",
        if post_ok { "PASS" } else { "FAIL" }
    );

    let mut prev_input: Vec<bf16> = pre_ref.iter().map(|&v| bf16::from_f64(v)).collect();
    for (li, layer) in layers.iter().enumerate() {
        let is_moe = spec.moe.layers.contains(&li);
        let mut lpool = if is_moe {
            Some(ExpertPool::fit(layer, rows)?)
        } else {
            None
        };
        let out = layer.forward(&prev_input, &rope, (&ranges, &sequences), lpool.as_mut())?;
        let layer_ref = values(&tensors, &format!("layer{li}_out"))?;
        let (rel, max) = f32_distance(&out, &layer_ref);
        let seg = seg_rels(&out, &layer_ref);
        let ok = rel <= MINI_LAYER_REL_L2;
        pass &= ok;
        println!(
            "MAGI2_MINI_R2V_LAYER layer={li} moe={is_moe} sets={} rel_l2={rel:.4e} max_abs={max:.4e} segs=(v={:.3e},a={:.3e},t={:.3e},ra={:.3e},rv={:.3e}) limit={MINI_LAYER_REL_L2:.4e} {}",
            layer.sets(),
            seg[0],
            seg[1],
            seg[2],
            seg[3],
            seg[4],
            if ok { "PASS" } else { "FAIL" }
        );
        prev_input = layer_ref.iter().map(|&v| bf16::from_f64(v)).collect();
    }

    let mut pool = model.expert_pool([v_rows + rv_rows, a_rows + ra_rows, t_rows])?;
    let vel = model.forward(&tokens, &mut pool)?;
    let (v_rel, v_max) = f32_distance(&vel[0].video, &vel_v_ref);
    let (a_rel, a_max) = f32_distance(&vel[0].audio, &vel_a_ref);
    let e2e_ok = v_rel <= MINI_E2E_REL_L2 && a_rel <= MINI_E2E_REL_L2;
    pass &= e2e_ok;
    println!(
        "MAGI2_MINI_R2V rows={rows} coord_bit_diffs={coord_diffs} video_rel_l2={v_rel:.4e} video_max={v_max:.4e} audio_rel_l2={a_rel:.4e} audio_max={a_max:.4e} limit={MINI_E2E_REL_L2:.4e} {}",
        if e2e_ok { "PASS" } else { "FAIL" }
    );

    // Discriminating control 1: zeroing reference latents diverges loudly from the main reference.
    let zero_a = vec![0.0f32; ref_audios.len()];
    let zero_v = vec![0.0f32; ref_visuals.len()];
    let ctrl_tokens = [Tokens {
        video: &video,
        audio: &audio,
        text: &text,
        ref_audios: &zero_a,
        ref_visuals: &zero_v,
        coords: &coords,
        time: &time,
    }];
    let vel_zero = model.forward(&ctrl_tokens, &mut pool)?;
    let (cv_vs_main, _) = f32_distance(&vel_zero[0].video, &vel_v_ref);
    let (ca_vs_main, _) = f32_distance(&vel_zero[0].audio, &vel_a_ref);
    println!(
        "MAGI2_MINI_R2V_CONTROL name=zero_refs vs_main=({cv_vs_main:.4e}, {ca_vs_main:.4e}) limit={MINI_E2E_REL_L2:.4e}"
    );
    ensure!(
        cv_vs_main > MINI_E2E_REL_L2 && ca_vs_main > MINI_E2E_REL_L2,
        "mini R2V zero_refs control stayed within limit"
    );

    // Discriminating control 2: wrong modality ids on ref segments fail Layer 0.
    let wrong_ranges = [
        ranges[0],
        ranges[1],
        ranges[2],
        (ranges[3].0, ranges[3].1, 2),
        (ranges[4].0, ranges[4].1, 1),
    ];
    let pre_bf16: Vec<bf16> = pre_ref.iter().map(|&v| bf16::from_f64(v)).collect();
    let layer0_ref = values(&tensors, "layer0_out")?;
    let wrong_l0 = layers[0].forward(&pre_bf16, &rope, (&wrong_ranges, &sequences), None)?;
    let (wrong_mod_rel, _) = f32_distance(&wrong_l0, &layer0_ref);
    println!(
        "MAGI2_MINI_R2V_CONTROL name=wrong_ref_modality layer0_rel_l2={wrong_mod_rel:.4e} limit={MINI_LAYER_REL_L2:.4e}"
    );
    ensure!(
        wrong_mod_rel > MINI_LAYER_REL_L2,
        "mini R2V wrong_ref_modality control stayed within limit"
    );
    ensure!(pass, "MAGI-2 mini R2V forward exceeded limit");
    Ok(())
}

fn adapter_space(model: &Model, rows: usize) -> Result<Arena> {
    let spec = &model.spec;
    let bytes = align(rows * spec.heads * 4)
        + align(rows * spec.streams * spec.hidden * 2)
        + align(rows * spec.streams * spec.hidden * 4)
        + align(rows * model.time_channels * 4)
        + align(rows * spec.text_in * 4);
    Arena::new(
        &model.rt.device.stream,
        WorkShape::of(spec, model.expert_sub),
        rows,
        bytes,
    )
}

thread_local! {
    static DIRTY: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    static MEMORY:std::cell::Cell<(usize,usize,u64,u64,u64)>=const {std::cell::Cell::new((0,0,0,0,0))};
}
pub(super) fn measure(phase: &str, free: usize, used: u64, reserved: u64, high: u64) {
    let (a, b, u, r, _) = MEMORY.get();
    MEMORY.set(if phase == "pre_adapter" {
        (free, free, used, reserved, high)
    } else {
        (a, b.min(free), u, r, high)
    });
}

pub(super) fn check_probe_table(
    s: &Arc<CudaStream>,
    table: &CudaSlice<f32>,
    dim: usize,
) -> Result<()> {
    if DIRTY.get() {
        let values = s.clone_dtoh(table)?;
        for (i, &v) in values.iter().enumerate() {
            assert_eq!(
                v,
                if i % dim >= dim / 2 { 1.0 } else { 0.0 },
                "probe RoPE element {i}"
            );
        }
        println!(
            "MAGI2_PROBE_DIRTY pattern=0xff values={} identity=true",
            values.len()
        );
    }
    Ok(())
}

pub(super) fn dirty(s: &CudaStream, base: u64, bytes: usize) -> Result<()> {
    if DIRTY.get() {
        // SAFETY: the tail follows the zeroed LSE and state in the same live allocation.
        unsafe {
            cudarc::driver::result::memset_d8_async(base, 0xff, bytes, s.cu_stream())?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn detect_reclaims_another_streams_encoder_pool() -> Result<()> {
    use crate::backend::gpu::default_pool_held;
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let encoder = Device::new(0)?;
    let _hold = device.hold_default_pool(2 << 30)?;
    device.ctx.synchronize()?;
    model::trim(&device)?;
    let before = device.ctx.mem_get_info()?.0;
    let initial = default_pool_held(&device.ctx)?.0;
    drop(encoder.stream.alloc_zeros::<u8>(1 << 30)?);
    let reserved = default_pool_held(&device.ctx)?.0;
    assert!(reserved >= initial + (1 << 30));
    let (budget, (free, _)) = SupplyBudget::detect(&device, Path::new("."), 2048)?;
    let segment = budget.segment;
    eprintln!(
        "MAGI2_DETECT initial={initial} reserved={reserved} before={before} free={free} segment={segment}"
    );
    assert!(free.abs_diff(before) <= segment);
    Ok(())
}
