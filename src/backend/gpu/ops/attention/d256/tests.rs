//! GPU probe of `workspace` -> `prepare` -> `run` through the real launch path, including the common `NormOps`.
use super::*;
use crate::backend::gpu::testing::view;
use crate::backend::gpu::{CudaSlice, DevicePtr};
use crate::backend::gpu::{Device, bf16_chain_bound};
use crate::plan::op_contract::SequenceMeta;

#[test]
fn attention_d256_layout_and_limit_guards() -> Result<()> {
    let spec = FullAttentionSpec {
        hq: 16,
        hkv: 2,
        ..FullAttentionSpec::q38()
    };
    let limits = AttentionLimits {
        max_rows: 37,
        capacity: 8192,
        key_chunk: 256,
        causal: 1,
    };
    let mut next = 1u64 << 40;
    let mut mk = |shape, stride| {
        let ptr = next;
        next += 1u64 << 32;
        unsafe { Tensor::<bf16, 3>::new(ptr, shape, stride, 1 << 30) }
    };
    let mut bindings = AttentionBindings {
        compact: None,
        q_gate: mk([37, 16, 512], [8192, 512, 1])?,
        k: mk([37, 2, 256], [512, 256, 1])?,
        v: mk([37, 2, 256], [512, 256, 1])?,
        q: TensorMut(mk([37, 16, 256], [4096, 256, 1])?),
        gate: Some(TensorMut(mk([37, 16, 256], [4096, 256, 1])?)),
        norm_mode: RmsMode::ZeroCentered,
        core_out: TensorMut(mk([37, 16, 256], [4096, 256, 1])?),
        k_cache: TensorMut(mk([2, 8192, 256], [8192 * 256, 256, 1])?),
        v_cache: TensorMut(mk([2, 8192, 256], [8192 * 256, 256, 1])?),
        q_norm: unsafe { Tensor::new((1u64 << 39) + 0x1000, [256], [1], 512)? },
        k_norm: unsafe { Tensor::new((1u64 << 39) + 0x2000, [256], [1], 512)? },
        causal_mask: unsafe { Tensor::new((1u64 << 39) + 0x3000, [64], [1], 512)? },
        positions: PositionBindings::Linear,
    };
    check_bindings(&bindings, limits, &spec)?;
    bindings.k.stride[0] = 4 * 256;
    assert!(check_bindings(&bindings, limits, &spec).is_err());
    bindings.k.stride[0] = 512;
    bindings.k_cache.0.shape[0] = 4;
    assert!(check_bindings(&bindings, limits, &spec).is_err());
    bindings.k_cache.0.shape[0] = 2;
    bindings.q_gate.stride[0] = 24 * 512;
    assert!(check_bindings(&bindings, limits, &spec).is_err());

    let q38 = FullAttentionSpec::q38();
    let max_ok = AttentionLimits {
        capacity: 349_536,
        max_rows: 349_525,
        key_chunk: 128,
        causal: 1,
    };
    FullAttentionOps::workspace(&q38, max_ok)?;
    FullAttentionOps::preprocess_workspace(&q38, max_ok)?;
    let overflow = AttentionLimits {
        max_rows: 349_526,
        ..max_ok
    };
    assert!(FullAttentionOps::workspace(&q38, overflow).is_err());
    assert!(FullAttentionOps::preprocess_workspace(&q38, overflow).is_err());

    let bidir_ok = AttentionLimits {
        max_rows: 64,
        capacity: 256,
        key_chunk: 32,
        causal: 0,
    };
    FullAttentionOps::workspace(&q38, bidir_ok)?;
    let bidir_bad = AttentionLimits {
        max_rows: 65,
        ..bidir_ok
    };
    assert!(FullAttentionOps::workspace(&q38, bidir_bad).is_err());
    assert!(FullAttentionOps::preprocess_workspace(&q38, bidir_bad).is_err());
    FullAttentionOps::workspace(
        &q38,
        AttentionLimits {
            causal: 1,
            ..bidir_bad
        },
    )?;

    assert_eq!(rotary_query_extent(&q38, 16)?, 16 * 768);
    assert!(rotary_query_extent(&spec, u32::MAX).is_err());
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn haru_hd256_phase_storage_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let fp16 = device.info.arch.fp16_stored_half();
    let word = |x: f32| {
        if fp16 {
            bf16::from_bits(half::f16::from_f32(x).to_bits())
        } else {
            bf16::from_f32(x)
        }
    };
    let widen = |x: bf16| {
        if fp16 {
            half::f16::from_bits(x.to_bits()).to_f32()
        } else {
            x.to_f32()
        }
    };
    let (threads, smem) = phase1_shape(&device.ctx)?;
    assert_eq!(
        (threads, smem),
        if fp16 { (64, 51200) } else { (128, 68096) }
    );
    let (rows, capacity, prefix, hq, hkv, d) =
        (33usize, 2240usize, 2176usize, 16usize, 4usize, 256usize);
    let mut queries = vec![word(0.0); rows * hq * d];
    let mut keys = vec![word(0.0); hkv * capacity * d];
    let mut values = vec![word(0.0); hkv * capacity * d];
    for (i, row) in queries.chunks_mut(d).enumerate() {
        row[0] = word(if i % 2 == 1 { 16.0 } else { 0.0 });
    }
    for group in 0..hkv {
        keys[group * capacity * d] = word(16.0);
        for pos in 0..capacity {
            values[(group * capacity + pos) * d..(group * capacity + pos + 1) * d]
                .fill(word(group as f32 + if pos == 0 { 8.0 } else { 0.0 }));
        }
    }
    let q = s.clone_htod(&queries)?;
    let k = s.clone_htod(&keys)?;
    let v = s.clone_htod(&values)?;
    let mask = s.clone_htod(&(0..64).map(|i| u64::MAX >> (63 - i)).collect::<Vec<_>>())?;
    let (metadata, _) = meta_device(s, prefix as i32, rows as i32, capacity as i32, 1)?;
    let cursor = s.clone_htod(&[prefix as i32, 128])?;
    let parts = capacity.div_ceil(32);
    let k_code = s.alloc_zeros::<u8>(hkv * capacity * d)?;
    let mut codes = vec![0u8; hkv * capacity * d];
    let mut value_stats = Vec::with_capacity(2 * hkv * capacity);
    for group in 0..hkv {
        codes[(group * capacity + 64) * d..(group * capacity + 128) * d].fill(4);
        for _ in 0..capacity {
            value_stats.extend_from_slice(&[group as f32, 1.0]);
        }
    }
    let v_code = s.clone_htod(&codes)?;
    let key_stats = s.clone_htod(&[0.0f32, 1.0].repeat(hkv * capacity.div_ceil(128) * d))?;
    let value_stats = s.clone_htod(&value_stats)?;
    let mut max = s.alloc_zeros::<f32>(hq * rows * parts)?;
    let mut sum = s.alloc_zeros::<f32>(hq * rows * parts)?;
    let mut partial = s.alloc_zeros::<f32>(hq * rows * parts * d)?;
    let module = cubin::module(&device.ctx, "tcmqa_d256_q16_kv4")?;
    let cache = crate::backend::gpu::engine::mixer_state::CacheView {
        k_code: k_code.device_ptr(s).0,
        v_code: v_code.device_ptr(s).0,
        k_stats: key_stats.device_ptr(s).0,
        v_stats: value_stats.device_ptr(s).0,
        k_ring: k.device_ptr(s).0,
        v_ring: v.device_ptr(s).0,
        cursor: cursor.device_ptr(s).0,
        capacity: capacity as i32,
        ring: capacity as i32,
    };
    for compact in [false, true] {
        let phase = module.load_function(if compact {
            "tcmqa_d256_phase1_compact"
        } else {
            "tcmqa_d256_phase1"
        })?;
        crate::backend::gpu::set_max_dynamic_shared_bytes(&phase, smem)?;
        ensure!(
            phase.occupancy_max_active_blocks_per_multiprocessor(threads, smem as usize, None)? > 0,
            "empty HD256 occupancy"
        );
        let mut out = s.alloc_zeros::<bf16>(rows * hq * d)?;
        let first = LaunchConfig {
            grid_dim: (
                parts as u32,
                hkv as u32,
                ((hq / hkv * rows) as u32).div_ceil(threads / 2),
            ),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: smem,
        };
        let second = LaunchConfig {
            grid_dim: ((hq * rows) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: ((2 * parts + d) * 4) as u32,
        };
        let stride = (hq * d) as i32;
        let head = (capacity * d) as i32;
        let dim = d as i32;
        let ps = parts as i32;
        let extent = rows as i32;
        unsafe {
            let mut call = s.launch_builder(&phase);
            call.arg(&q)
                .arg(&k)
                .arg(&v)
                .arg(&mut max)
                .arg(&mut sum)
                .arg(&mut partial)
                .arg(&mask)
                .arg(&metadata)
                .arg(&stride)
                .arg(&head)
                .arg(&dim)
                .arg(&head)
                .arg(&dim)
                .arg(&32i32)
                .arg(&ps)
                .arg(&extent)
                .arg(&0i32);
            if compact {
                call.arg(&cache);
            }
            call.launch(first)?;
            s.launch_builder(&module.load_function("tcmqa_d256_phase2")?)
                .arg(&max)
                .arg(&sum)
                .arg(&partial)
                .arg(&mut out)
                .arg(&metadata)
                .arg(&stride)
                .arg(&32i32)
                .arg(&ps)
                .arg(&extent)
                .arg(&0i32)
                .launch(second)?;
        }
        for (i, row) in s.clone_dtoh(&out)?.chunks(d).enumerate() {
            let head = i % hq;
            let count = (prefix + i / hq + 1) as f32;
            let boost = if head % 2 == 1 { 16.0f32.exp() } else { 1.0 };
            let sealed = if compact { 64.0 * 4.0 } else { 0.0 };
            let expected =
                (head / (hq / hkv)) as f32 + (8.0 * boost + sealed) / (boost + count - 1.0);
            ensure!(
                row.iter().all(|&x| (widen(x) - expected).abs() <= 0.033),
                "HD256 mismatch row/head {i} compact={compact}"
            );
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn haru_hd256_rotary_cache_gpu() -> Result<()> {
    let device = Device::new(0)?;
    rotary_cache(&device, "tcmqa_d256_q16_kv4", 4, false)?;
    let model = crate::model_spec::ModelSpec::minicpm(
        &serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/minicpm-config.json"
        )))?,
        &serde_json::json!({"eos_token_id": [248044, 248046]}),
    )?;
    let spec = FullAttentionSpec::from_model(&model)?;
    rotary_cache(&device, spec.kernel_module()?, spec.hkv as usize, true)
}

#[cfg(feature = "cuda")]
fn rotary_cache(device: &Device, name: &str, hkv: usize, rounded: bool) -> Result<()> {
    let s = &device.stream;
    let module = cubin::module(&device.ctx, name)?;
    let fp16 = device.info.arch.fp16_stored_half();
    let word = |x: f32| {
        if fp16 {
            bf16::from_bits(half::f16::from_f32(x).to_bits())
        } else {
            bf16::from_f32(x)
        }
    };
    let (rows, prefix, cap, hq, d) = (2usize, 3usize, 8usize, 16usize, 256usize);
    let round = |x: f32| {
        if fp16 {
            half::f16::from_f32(x).to_f32()
        } else {
            bf16::from_f32(x).to_f32()
        }
    };
    let (meta, _) = meta_device(s, prefix as i32, rows as i32, cap as i32, 1)?;
    let axes = [4i32, 7, 11, 5, 9, 13];
    let positions = s.clone_htod(&axes)?;
    let row = |head: usize, lane: usize| {
        if lane < 32 {
            1.0 + head as f32 * 0.125
        } else if lane < 64 {
            -0.5
        } else {
            2.0
        }
    };
    for axis in [false, true] {
        let mut discriminating = 0;
        let suffix = if axis { "_axes" } else { "" };
        let qr = module.load_function(&format!("tcmqa_d256_rope_q{suffix}"))?;
        let kr = module.load_function(&format!("tcmqa_d256_rope_k_scatter{suffix}"))?;
        let vr = module.load_function("tcmqa_d256_v_scatter")?;
        let data = |heads: usize| {
            (0..rows * heads * d)
                .map(|i| word(row(i / d % heads, i % d)))
                .collect::<Vec<_>>()
        };
        let mut q = s.clone_htod(&data(hq))?;
        let k = s.clone_htod(&data(hkv))?;
        let v = s.clone_htod(
            &(0..rows * hkv * d)
                .map(|i| word(6.0 + (i / d) as f32))
                .collect::<Vec<_>>(),
        )?;
        let mut kc = s.clone_htod(&vec![word(-9.0); hkv * cap * d])?;
        let mut vc = s.clone_htod(&vec![word(-9.0); hkv * cap * d])?;
        let qs = (hq * d) as i32;
        let ks = (hkv * d) as i32;
        let hs = (cap * d) as i32;
        let ds = d as i32;
        unsafe {
            let mut call = s.launch_builder(&qr);
            call.arg(&mut q).arg(&meta);
            if axis {
                call.arg(&positions);
            }
            call.arg(&qs)
                .launch(crate::backend::gpu::ops::common::flat(rows * hq * 32))?;
            let mut call = s.launch_builder(&kr);
            call.arg(&k).arg(&mut kc).arg(&meta);
            if axis {
                call.arg(&positions);
            }
            call.arg(&ks)
                .arg(&hs)
                .arg(&ds)
                .launch(crate::backend::gpu::ops::common::flat(rows * hkv * d))?;
            s.launch_builder(&vr)
                .arg(&v)
                .arg(&mut vc)
                .arg(&meta)
                .arg(&ks)
                .arg(&hs)
                .arg(&ds)
                .launch(crate::backend::gpu::ops::common::flat(rows * hkv * d))?;
        }
        let q = s.clone_dtoh(&q)?;
        let kc = s.clone_dtoh(&kc)?;
        let vc = s.clone_dtoh(&vc)?;
        for r in 0..rows {
            for h in 0..hq {
                let base = (r * hq + h) * d;
                for j in 0..3 {
                    let pos = if axis {
                        axes[3 * r + j] as f32
                    } else {
                        (prefix + r) as f32
                    };
                    let (sn, cs) = (pos / 1.0e7f32.powf(2.0 * j as f32 / 64.0)).sin_cos();
                    let a = row(h, j);
                    let b = row(h, j + 32);
                    let single = [a * cs - b * sn, b * cs + a * sn];
                    let (sn, cs) = (round(sn), round(cs));
                    let separate = [round(a * cs) - round(b * sn), round(b * cs) + round(a * sn)];
                    if h < hkv && single.map(word) != separate.map(word) {
                        discriminating += 1;
                    }
                    let [x, y] = if rounded { separate } else { single };
                    for (lane, expected) in [(j, x), (32 + j, y), (68, 2.0)] {
                        assert_eq!(q[base + lane], word(expected));
                        if h < hkv {
                            let slot = (h * cap + prefix + r) * d + lane;
                            assert_eq!(kc[slot], word(expected));
                            assert_eq!(vc[slot], word(6.0 + (r * hkv + h) as f32));
                        }
                    }
                }
            }
        }
        assert_eq!(kc[0], word(-9.0));
        assert!(
            discriminating > 0,
            "RoPE rounding control {name} axis={axis}"
        );
    }
    Ok(())
}

/// Deterministic xorshift.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 / 9007199254740992.0 * 2.0 - 1.0) as f32
    }
    fn bf(&mut self) -> bf16 {
        bf16::from_f32(self.next() * 1.5)
    }
}

fn meta_device(
    stream: &Arc<CudaStream>,
    prefix: i32,
    valid_rows: i32,
    capacity: i32,
    causal: i32,
) -> Result<(CudaSlice<i32>, SeqRef)> {
    let m = SequenceMeta {
        prefix,
        valid_rows,
        key_count: prefix + valid_rows,
        capacity,
        causal,
        reserved: [0; 3],
    };
    m.validate(capacity as u32, valid_rows as u32)?;
    let buffer = stream.clone_htod(&[
        m.prefix,
        m.valid_rows,
        m.key_count,
        m.capacity,
        m.causal,
        0,
        0,
        0,
    ])?;
    let ptr = {
        let (ptr, _hold) = buffer.device_ptr(stream);
        ptr
    };
    Ok((buffer, SeqRef { ptr }))
}

struct Inputs<'a> {
    spec: FullAttentionSpec,
    prefix: u32,
    valid_rows: u32,
    capacity: u32,
    q_gate: &'a [bf16],
    k_proj: &'a [bf16],
    v_proj: &'a [bf16],
    q_norm_w: &'a [bf16],
    k_norm_w: &'a [bf16],
    prefix_k: &'a [bf16],
    prefix_v: &'a [bf16],
}

/// FP32 reference of the `run` order with bf16 casts after the norm, after RoPE and on P before PV.
struct Reference {
    spec: FullAttentionSpec,
    prefix: usize,
    valid_rows: usize,
    capacity: usize,
    cache_k: Vec<f32>,
    cache_v: Vec<f32>,
    q: Vec<f32>,
}

fn norm(x: &[bf16], w: &[bf16], spec: FullAttentionSpec) -> Vec<f32> {
    let values: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
    let mean = values.iter().map(|v| v * v).sum::<f32>() / values.len() as f32;
    let inv = 1.0 / (mean + spec.rms_eps).sqrt();
    values
        .iter()
        .zip(w)
        .map(|(v, w)| {
            let scaled = if spec.rotary_dim == spec.d {
                bf16::from_f32(v * inv).to_f32() * w.to_f32()
            } else {
                v * inv * (1.0 + w.to_f32())
            };
            bf16::from_f32(scaled).to_f32()
        })
        .collect()
}

fn rope(x: &mut [f32], pos: u32, spec: FullAttentionSpec) {
    let rotary = spec.rotary_dim as usize;
    let half = rotary / 2;
    let (a, b): (Vec<f32>, Vec<f32>) = (x[..half].to_vec(), x[half..rotary].to_vec());
    for j in 0..half {
        let inv = 1.0 / spec.rope_theta.powf(2.0 * j as f32 / rotary as f32);
        let angle = pos as f32 * inv;
        let (sin, cos) = angle.sin_cos();
        if rotary == spec.d as usize || spec.round_partial_rope {
            let sin = bf16::from_f32(sin).to_f32();
            let cos = bf16::from_f32(cos).to_f32();
            let mul = |a: f32, b: f32| bf16::from_f32(a * b).to_f32();
            x[j] = bf16::from_f32(mul(a[j], cos) - mul(b[j], sin)).to_f32();
            x[j + half] = bf16::from_f32(mul(b[j], cos) + mul(a[j], sin)).to_f32();
        } else {
            x[j] = bf16::from_f32(a[j] * cos - b[j] * sin).to_f32();
            x[j + half] = bf16::from_f32(b[j] * cos + a[j] * sin).to_f32();
        }
    }
}

impl Reference {
    fn new(i: &Inputs<'_>) -> Self {
        let spec = i.spec;
        let full = spec.rotary_dim == spec.d;
        let (d, hq, hkv) = (D as usize, spec.hq as usize, spec.hkv as usize);
        let q_width = if full { d } else { 2 * d };
        let mut q = vec![0f32; i.valid_rows as usize * hq * d];
        for row in 0..i.valid_rows as usize {
            for head in 0..hq {
                let base = (row * hq + head) * q_width;
                let mut values = norm(&i.q_gate[base..base + d], i.q_norm_w, spec);
                rope(&mut values, i.prefix + row as u32, spec);
                let out = (row * hq + head) * d;
                q[out..out + d].copy_from_slice(&values);
            }
        }
        let span = i.capacity as usize * d;
        let mut cache_k = vec![0f32; hkv * span];
        let mut cache_v = vec![0f32; hkv * span];
        for kv in 0..hkv {
            for pos in 0..i.prefix as usize {
                let src = (kv * i.prefix as usize + pos) * d;
                let dst = kv * span + pos * d;
                for j in 0..d {
                    cache_k[dst + j] = i.prefix_k[src + j].to_f32();
                    cache_v[dst + j] = i.prefix_v[src + j].to_f32();
                }
            }
            for row in 0..i.valid_rows as usize {
                let src = (row * hkv + kv) * d;
                let mut values = norm(&i.k_proj[src..src + d], i.k_norm_w, spec);
                rope(&mut values, i.prefix + row as u32, spec);
                let dst = kv * span + (i.prefix as usize + row) * d;
                cache_k[dst..dst + d].copy_from_slice(&values);
                for j in 0..d {
                    cache_v[dst + j] = i.v_proj[src + j].to_f32();
                }
            }
        }
        Self {
            spec,
            prefix: i.prefix as usize,
            valid_rows: i.valid_rows as usize,
            capacity: i.capacity as usize,
            cache_k,
            cache_v,
            q,
        }
    }

    fn core_out(&self) -> Vec<f32> {
        let spec = self.spec;
        let full = spec.rotary_dim == spec.d;
        let (d, hq) = (D as usize, spec.hq as usize);
        let span = self.capacity * d;
        let mut out = vec![0f32; self.valid_rows * hq * d];
        for row in 0..self.valid_rows {
            let limit = self.prefix + if full { self.valid_rows } else { row + 1 };
            for head in 0..hq {
                let kv = head / (spec.hq / spec.hkv) as usize;
                let q = &self.q[(row * hq + head) * d..][..d];
                let mut scores = vec![0f32; limit];
                for (pos, score) in scores.iter_mut().enumerate() {
                    let k = &self.cache_k[kv * span + pos * d..][..d];
                    *score = k.iter().zip(q).map(|(a, b)| a * b).sum::<f32>() * spec.scale;
                }
                let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let p: Vec<f32> = scores.iter().map(|v| (v - max).exp()).collect();
                let den: f32 = p.iter().sum();
                let mut num = vec![0f32; d];
                for (pos, pv) in p.iter().enumerate() {
                    let pb = bf16::from_f32(if full { *pv / den } else { *pv }).to_f32();
                    let v = &self.cache_v[kv * span + pos * d..][..d];
                    for (dst, src) in num.iter_mut().zip(v) {
                        *dst = pb.mul_add(*src, *dst);
                    }
                }
                let base = (row * hq + head) * d;
                for j in 0..d {
                    out[base + j] =
                        bf16::from_f32(if full { num[j] } else { num[j] / den }).to_f32();
                }
            }
        }
        out
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mutant {
    GlobalSplit,
    #[cfg(feature = "rocm")]
    SwapCachedKHeads,
}

/// One `run_shape` case; `axes: None` is the linear path; `oracle` marks the fp32 reference valid.
#[derive(Clone, Copy)]
struct Case<'a> {
    spec: FullAttentionSpec,
    remap: bool,
    graph: bool,
    mutant: Option<Mutant>,
    flash: bool,
    prefix: u32,
    valid_rows: u32,
    max_rows: u32,
    capacity: u32,
    key_chunk: u32,
    axes: Option<&'a CudaSlice<i32>>,
    oracle: bool,
    boundary_probe: Option<bool>,
}

/// Everything one run leaves behind for bitwise cross-run comparison.
struct RunDump {
    gate: Vec<bf16>,
    q: Vec<bf16>,
    core_out: Vec<bf16>,
    k_cache: Vec<bf16>,
    v_cache: Vec<bf16>,
    oracle_mismatches: usize,
    probe: Option<serde_json::Value>,
}

/// One `workspace` -> `prepare` -> `run` cycle, checked against the reference at `bf16_chain_bound`.
fn run_shape(device: &Device, case: Case<'_>) -> Result<RunDump> {
    let Case {
        spec,
        remap,
        graph,
        mutant,
        flash,
        prefix,
        valid_rows,
        max_rows,
        capacity,
        key_chunk,
        axes,
        oracle,
        boundary_probe,
    } = case;
    let full = spec.rotary_dim == spec.d;
    let stream = &device.stream;
    let limits = AttentionLimits {
        max_rows,
        capacity,
        key_chunk,
        causal: u32::from(!full),
    };
    let request = FullAttentionOps::workspace(&spec, limits)?;
    ensure!(request.alignment == 256, "workspace alignment changed");
    let scratch_bytes = usize::try_from(request.bytes)?;

    // Both halves of Q, K and V carry nonzero signal.
    let fp16 = device.info.arch.fp16_stored_half();
    let encode = |x: f32| {
        if fp16 {
            bf16::from_bits(half::f16::from_f32(x).to_bits())
        } else {
            bf16::from_f32(x)
        }
    };
    let mut rng = Rng(0x243F_6A88_5A30_8D3D ^ (u64::from(prefix) << 8) ^ u64::from(valid_rows));
    let (d, hq, hkv) = (spec.d as usize, spec.hq as usize, spec.hkv as usize);
    let q_width = if full { d } else { 2 * d };
    let mut q_gate: Vec<bf16> = (0..max_rows as usize * hq * q_width)
        .map(|_| encode(rng.bf().to_f32()))
        .collect();
    let mut k_proj: Vec<bf16> = (0..max_rows as usize * hkv * d)
        .map(|_| encode(rng.bf().to_f32()))
        .collect();
    let mut v_proj: Vec<bf16> = (0..max_rows as usize * hkv * d)
        .map(|_| encode(rng.bf().to_f32()))
        .collect();
    let mut q_norm_w: Vec<bf16> = (0..d).map(|_| encode(rng.next() * 0.25)).collect();
    let mut k_norm_w: Vec<bf16> = (0..d).map(|_| encode(rng.next() * 0.25)).collect();
    let mut prefix_k: Vec<bf16> = (0..hkv * prefix as usize * d)
        .map(|_| encode(rng.bf().to_f32()))
        .collect();
    let mut prefix_v: Vec<bf16> = (0..hkv * prefix as usize * d)
        .map(|_| encode(rng.bf().to_f32()))
        .collect();

    if remap {
        let pattern = |i: usize| encode(((i % 53) as f32 - 26.0) / 64.0);
        let qhead = |h: usize| {
            if hq == 24 {
                (h / 6 / 2) * 8 + ((h / 6) % 2) * 4 + (h % 6).min(3)
            } else {
                h
            }
        };
        let kvhead = |h: usize| if hkv == 4 { h / 2 } else { h };
        for (i, v) in q_gate.iter_mut().enumerate() {
            *v = pattern(i / (hq * q_width) * 19 + qhead(i / q_width % hq) * 37 + i % q_width * 13);
        }
        for (i, v) in k_proj.iter_mut().enumerate() {
            *v = pattern(i / (hkv * d) * 17 + kvhead(i / d % hkv) * 23 + i % d * 7);
        }
        for (i, v) in v_proj.iter_mut().enumerate() {
            *v = pattern(i / (hkv * d) * 29 + kvhead(i / d % hkv) * 31 + i % d * 11);
        }
        for (i, v) in q_norm_w.iter_mut().enumerate() {
            *v = pattern(i * 3);
        }
        for (i, v) in k_norm_w.iter_mut().enumerate() {
            *v = pattern(i * 5);
        }
        for (i, v) in prefix_k.iter_mut().enumerate() {
            *v = pattern(
                (i / d % prefix as usize) * 17 + kvhead(i / (prefix as usize * d)) * 23 + i % d * 7,
            );
        }
        for (i, v) in prefix_v.iter_mut().enumerate() {
            *v = pattern(
                (i / d % prefix as usize) * 29
                    + kvhead(i / (prefix as usize * d)) * 31
                    + i % d * 11,
            );
        }
    }

    if flash {
        k_proj.fill(bf16::ZERO);
        prefix_k.fill(bf16::ZERO);
        let value = |head: usize, dim: usize| {
            let h = if hkv == 4 { head / 2 } else { head };
            encode(
                if (h + dim).is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                } * 2.0f32.powi(((dim * 3 + h * 5) % 7) as i32 - 3),
            )
        };
        for (i, v) in v_proj.iter_mut().enumerate() {
            *v = value(i / d % hkv, i % d);
        }
        for (i, v) in prefix_v.iter_mut().enumerate() {
            *v = value(i / (prefix as usize * d), i % d);
        }
    }

    #[cfg(feature = "rocm")]
    if mutant == Some(Mutant::SwapCachedKHeads) {
        prefix_k.rotate_left(prefix as usize * d);
    }
    if boundary_probe == Some(true) {
        ensure!(prefix > 0, "boundary control requires a cached key");
        let slot = 128.min(prefix as usize - 1);
        let mut query = norm(&q_gate[..d], &q_norm_w, spec);
        rope(&mut query, prefix, spec);
        for dim in 0..d {
            prefix_k[slot * d + dim] = encode(query[dim] * 8.0);
            prefix_v[slot * d + dim] = encode(4.0 + (dim % 53) as f32 / 53.0);
        }
    }

    // Caches and output are NaN past the visible extent.
    let nan = bf16::from_bits(0x7fc0);
    let mut k_cache = vec![nan; hkv * capacity as usize * d];
    let mut v_cache = vec![nan; hkv * capacity as usize * d];
    for kv in 0..hkv {
        for pos in 0..prefix as usize {
            let src = (kv * prefix as usize + pos) * d;
            let dst = kv * capacity as usize * d + pos * d;
            k_cache[dst..dst + d].copy_from_slice(&prefix_k[src..src + d]);
            v_cache[dst..dst + d].copy_from_slice(&prefix_v[src..src + d]);
        }
    }
    let mask: Vec<u64> = (0..MASK_LEN)
        .map(|r| {
            if full {
                if r >= valid_rows {
                    0
                } else if valid_rows == 64 {
                    u64::MAX
                } else {
                    (1u64 << valid_rows) - 1
                }
            } else if r < MASK_LEN - 1 {
                (1u64 << (r + 1)) - 1
            } else {
                u64::MAX
            }
        })
        .collect();

    let dev_q_gate = stream.clone_htod(&q_gate)?;
    let dev_k = stream.clone_htod(&k_proj)?;
    let dev_v = stream.clone_htod(&v_proj)?;
    let dev_q = stream.alloc_zeros::<bf16>(max_rows as usize * hq * d)?;
    let dev_gate = stream.alloc_zeros::<bf16>(max_rows as usize * hq * d)?;
    let mut dev_out = stream.clone_htod(&vec![nan; max_rows as usize * hq * d])?;
    let dev_k_cache = stream.clone_htod(&k_cache)?;
    let dev_v_cache = stream.clone_htod(&v_cache)?;
    let dev_q_norm = stream.clone_htod(&q_norm_w)?;
    let dev_k_norm = stream.clone_htod(&k_norm_w)?;
    let dev_mask = stream.clone_htod(&mask)?;
    let packed_width = (hq + 2 * hkv) * d;
    let mut packed = vec![bf16::ZERO; max_rows as usize * packed_width];
    if full {
        for row in 0..max_rows as usize {
            let out = &mut packed[row * packed_width..(row + 1) * packed_width];
            out[..hq * d].copy_from_slice(&q_gate[row * hq * d..(row + 1) * hq * d]);
            out[hq * d..(hq + hkv) * d]
                .copy_from_slice(&k_proj[row * hkv * d..(row + 1) * hkv * d]);
            out[(hq + hkv) * d..].copy_from_slice(&v_proj[row * hkv * d..(row + 1) * hkv * d]);
        }
    }
    let dev_packed = stream.clone_htod(&packed)?;
    let (_metadata, meta_ref) = meta_device(
        stream,
        prefix as i32,
        valid_rows as i32,
        capacity as i32,
        limits.causal as i32,
    )?;
    let scratch = stream.alloc_zeros::<u8>(scratch_bytes)?;
    let (scratch_ptr, _hold) = scratch.device_ptr(stream);

    let bindings = AttentionBindings {
        compact: None,
        q_gate: if full {
            crate::backend::gpu::contracts::view(
                &dev_packed,
                stream,
                0,
                [max_rows, spec.hq, D],
                [packed_width as u64, D as u64, 1],
            )?
        } else {
            view(
                &dev_q_gate,
                stream,
                [max_rows, spec.hq, 2 * D],
                [(spec.hq * 2 * D) as u64, (2 * D) as u64, 1],
            )?
        },
        k: if full {
            crate::backend::gpu::contracts::view(
                &dev_packed,
                stream,
                hq * d,
                [max_rows, spec.hkv, D],
                [packed_width as u64, D as u64, 1],
            )?
        } else {
            view(
                &dev_k,
                stream,
                [max_rows, spec.hkv, D],
                [(spec.hkv * D) as u64, D as u64, 1],
            )?
        },
        v: if full {
            crate::backend::gpu::contracts::view(
                &dev_packed,
                stream,
                (hq + hkv) * d,
                [max_rows, spec.hkv, D],
                [packed_width as u64, D as u64, 1],
            )?
        } else {
            view(
                &dev_v,
                stream,
                [max_rows, spec.hkv, D],
                [(spec.hkv * D) as u64, D as u64, 1],
            )?
        },
        q: TensorMut(view(
            &dev_q,
            stream,
            [max_rows, spec.hq, D],
            [(spec.hq * D) as u64, D as u64, 1],
        )?),
        gate: if full {
            None
        } else {
            Some(TensorMut(view(
                &dev_gate,
                stream,
                [max_rows, spec.hq, D],
                [(spec.hq * D) as u64, D as u64, 1],
            )?))
        },
        norm_mode: if full {
            RmsMode::Standard
        } else {
            RmsMode::ZeroCentered
        },
        k_cache: TensorMut(view(
            &dev_k_cache,
            stream,
            [spec.hkv, capacity, D],
            [(capacity * D) as u64, D as u64, 1],
        )?),
        v_cache: TensorMut(view(
            &dev_v_cache,
            stream,
            [spec.hkv, capacity, D],
            [(capacity * D) as u64, D as u64, 1],
        )?),
        core_out: TensorMut(view(
            &dev_out,
            stream,
            [max_rows, spec.hq, D],
            [(spec.hq * D) as u64, D as u64, 1],
        )?),
        q_norm: view(&dev_q_norm, stream, [D], [1])?,
        k_norm: view(&dev_k_norm, stream, [D], [1])?,
        causal_mask: view(&dev_mask, stream, [MASK_LEN], [1])?,
        positions: match axes {
            None => PositionBindings::Linear,
            Some(table) => PositionBindings::Axes(view(table, stream, [max_rows, 3], [3, 1])?),
        },
    };
    let common = CommonOpsRef::new(&device.ctx)?;
    let mut plan = FullAttentionOps::prepare(&device.ctx, &spec, limits, bindings, common)?;
    if mutant == Some(Mutant::GlobalSplit) {
        let root = std::path::PathBuf::from(
            std::env::var_os("FF_Q38_PROBE_DIR").context("FF_Q38_PROBE_DIR is required")?,
        );
        #[cfg(feature = "cuda")]
        let module = device
            .ctx
            .load_module(cudarc::nvrtc::Ptx::from_binary(std::fs::read(root.join(
                format!("tcmqa_d256_global_split_sm{}.cubin", device.info.arch),
            ))?))?;
        #[cfg(feature = "rocm")]
        let module = device.ctx.load_binary(&std::fs::read(root.join(format!(
            "tcmqa_d256_global_split_{}.hsaco",
            device.info.arch
        )))?)?;
        Arc::get_mut(&mut plan.kernels)
            .context("geometry fixture unexpectedly shares kernels")?
            .qg_split = module.load_function("tcmqa_d256_qg_split")?;
    }
    let mut flash_op = if flash {
        Some(crate::backend::gpu::ops::attention::flash::Flash::new(
            stream.clone(),
            max_rows as usize,
            hq,
            hkv,
            256,
        )?)
    } else {
        None
    };
    device.finish_upload()?;
    let mut execute = || -> Result<()> {
        if let Some(op) = flash_op.as_mut() {
            FullAttentionOps::preprocess(
                &plan,
                stream,
                meta_ref,
                Scratch {
                    ptr: scratch_ptr,
                    bytes: request.bytes,
                },
            )?;
            return op.run(
                &dev_q,
                hq * d,
                &dev_k_cache,
                &dev_v_cache,
                &mut dev_out,
                crate::backend::gpu::ops::attention::flash::Shape {
                    rows: valid_rows as usize,
                    start: prefix as usize,
                    q_heads: hq,
                    kv_heads: hkv,
                    capacity: capacity as usize,
                    head_dim: d,
                    causal: true,
                    window_left: None,
                },
            );
        }
        FullAttentionOps::run(
            &plan,
            stream,
            meta_ref,
            Scratch {
                ptr: scratch_ptr,
                bytes: request.bytes,
            },
        )
    };
    if graph {
        crate::backend::gpu::testing::capture(stream, execute)?.launch()?;
    } else {
        execute()?;
    }
    stream.synchronize()?;

    // The gate split is checked bitwise; the Q path and core_out under `bf16_chain_bound`.
    let gate = stream.clone_dtoh(&dev_gate)?;
    let q_roped = stream.clone_dtoh(&dev_q)?;
    let mut oracle_mismatches = 0;
    for row in 0..if mutant.is_some() || full {
        0
    } else {
        valid_rows as usize
    } {
        for head in 0..hq {
            let src = (row * hq + head) * 2 * d + d;
            let dst = (row * hq + head) * d;
            oracle_mismatches += gate[dst..dst + d]
                .iter()
                .zip(&q_gate[src..src + d])
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
        }
    }
    let got = stream.clone_dtoh(&dev_out)?;
    if flash {
        for row in 0..valid_rows as usize {
            for head in 0..hq {
                for dim in 0..d {
                    let expected = v_proj[(head / (hq / hkv)) * d + dim];
                    oracle_mismatches += usize::from(
                        got[(row * hq + head) * d + dim].to_bits() != expected.to_bits(),
                    );
                }
            }
        }
    }
    ensure!(
        remap || oracle_mismatches == 0,
        "attention gate split oracle mismatch count={oracle_mismatches}"
    );
    let live = valid_rows as usize * hq * d;
    ensure!(
        got[live..].iter().all(|v| v.is_nan()),
        "rows at or past valid_rows were written (prefix={prefix} valid_rows={valid_rows})"
    );
    if oracle {
        let reference = Reference::new(&Inputs {
            spec,
            prefix,
            valid_rows,
            capacity,
            q_gate: &q_gate,
            k_proj: &k_proj,
            v_proj: &v_proj,
            q_norm_w: &q_norm_w,
            k_norm_w: &k_norm_w,
            prefix_k: &prefix_k,
            prefix_v: &prefix_v,
        });
        let want = reference.core_out();
        let (q_abs, _) = crate::numerics::verify::max_abs_rmse(
            "attention_d256.q",
            &q_roped[..reference.q.len()],
            &reference.q,
        )?;
        let q_scale = reference
            .q
            .iter()
            .map(|v| v.abs())
            .fold(0f32, f32::max)
            .max(1e-12);
        let q_rel = q_abs as f32 / q_scale;
        // Full rotary: two RMS rounds, cos/sin, two products and the sum; partial rotary: RMS and RoPE.
        let q_bound = bf16_chain_bound(if full { 6 } else { 2 }, &[d]) as f32;
        eprintln!("P1D_BINDER_Q rel={q_rel:e} bound={q_bound:e}");
        if full || boundary_probe.is_some() || cfg!(feature = "rocm") {
            oracle_mismatches += usize::from(q_rel > q_bound);
        } else {
            ensure!(
                q_rel <= q_bound,
                "Q norm + partial RoPE differs: rel={q_rel:e} bound={q_bound:e}"
            );
        }
        let scale = want.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-12);
        let keys = (prefix + valid_rows) as usize;
        // Full rotary: six rounds on each of Q/K, P and O; partial rotary: two on Q/K, P and O.
        // FP32 reductions: Q/K RMS and QK over D; softmax and PV over visible keys.
        let bound = bf16_chain_bound(if full { 14 } else { 6 }, &[d, d, d, keys, keys]) as f32;
        let (worst, _) = crate::numerics::verify::max_abs_rmse(
            "attention_d256.core",
            &got[..want.len()],
            &want,
        )?;
        let rel = worst as f32 / scale;
        eprintln!(
            "P1D_BINDER prefix={prefix} valid_rows={valid_rows} max_rows={max_rows} \
                 capacity={capacity} key_chunk={key_chunk} segments={} max_parts={} \
                 phase2_smem={} rel={rel:e} bound={bound:e}",
            plan.segments(),
            plan.max_parts(),
            plan.phase2_smem_bytes()
        );
        if full || boundary_probe.is_some() || cfg!(feature = "rocm") {
            ensure!(
                q_roped[..live]
                    .iter()
                    .chain(&got[..live])
                    .all(|v| v.is_finite()),
                "nonfinite full rotary attention output"
            );
            oracle_mismatches += usize::from(rel > bound);
        } else {
            ensure!(
                rel <= bound,
                "binder output differs from the fp32 reference: rel={rel:e} bound={bound:e} (prefix={prefix} valid_rows={valid_rows})"
            );
        }
    }
    ensure!(
        plan.phase2_smem_bytes() == (2 * plan.max_parts() + PHASE2_THREADS) * 4,
        "phase-2 shared memory sizing changed"
    );
    let actual_k = stream.clone_dtoh(&dev_k_cache)?;
    let actual_v = stream.clone_dtoh(&dev_v_cache)?;
    if full || boundary_probe.is_some() {
        for (actual, initial) in [(&actual_k, &k_cache), (&actual_v, &v_cache)] {
            for head in 0..hkv {
                let base = head * capacity as usize * d;
                let prefix_end = base + prefix as usize * d;
                let live_end = prefix_end + valid_rows as usize * d;
                oracle_mismatches += actual[base..prefix_end]
                    .iter()
                    .zip(&initial[base..prefix_end])
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                ensure!(
                    actual[base..live_end].iter().all(|v| v.is_finite()),
                    "nonfinite visible full rotary KV"
                );
                oracle_mismatches += actual[live_end..base + capacity as usize * d]
                    .iter()
                    .filter(|v| !v.is_nan())
                    .count();
            }
        }
    }
    let probe = if boundary_probe.is_some() {
        ensure!(valid_rows == 1, "split probe requires one live query");
        Some(split_probe(
            case,
            &q_roped,
            &got,
            (&actual_k, &actual_v),
            (plan.ws, &stream.clone_dtoh(&scratch)?),
        )?)
    } else {
        None
    };
    Ok(RunDump {
        gate,
        q: q_roped,
        core_out: got,
        k_cache: actual_k,
        v_cache: actual_v,
        oracle_mismatches,
        probe,
    })
}

fn split_probe(
    case: Case<'_>,
    query: &[bf16],
    output: &[bf16],
    caches: (&[bf16], &[bf16]),
    partials: (AttentionWorkspace, &[u8]),
) -> Result<serde_json::Value> {
    let (ws, bytes) = partials;
    let (hq, hkv, d) = (case.spec.hq as usize, case.spec.hkv as usize, D as usize);
    let keys = case.prefix as usize + 1;
    let active = keys.div_ceil(case.key_chunk as usize);
    let read = |offset: u64, index: usize| -> Result<f64> {
        let start = offset as usize + index * 4;
        let value = f32::from_le_bytes(bytes[start..start + 4].try_into()?);
        ensure!(value.is_finite(), "nonfinite attention partial");
        Ok(f64::from(value))
    };
    let mut oracle = Vec::with_capacity(hq * d);
    let mut oracle_lse = Vec::with_capacity(hq);
    let mut lse = Vec::with_capacity(hq);
    for head in 0..hq {
        let kv = head / (hq / hkv);
        let q = &query[head * d..][..d];
        let scores: Vec<f64> = (0..keys)
            .map(|pos| {
                let base = (kv * case.capacity as usize + pos) * d;
                caches.0[base..base + d]
                    .iter()
                    .zip(q)
                    .map(|(k, q)| f64::from(k.to_f32()) * f64::from(q.to_f32()))
                    .sum::<f64>()
                    * f64::from(case.spec.scale)
            })
            .collect();
        let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let probabilities: Vec<f64> = scores.iter().map(|s| (s - maximum).exp()).collect();
        let denominator = probabilities.iter().sum::<f64>();
        oracle_lse.push(maximum + denominator.ln());
        let mut value = vec![0.0; d];
        for (pos, probability) in probabilities.iter().enumerate() {
            let base = (kv * case.capacity as usize + pos) * d;
            for (value, v) in value.iter_mut().zip(&caches.1[base..base + d]) {
                *value += probability * f64::from(v.to_f32()) / denominator;
            }
        }
        oracle.extend(value);
        let indices = (0..active).map(|part| {
            ((kv * ws.max_parts as usize + part) * (hq / hkv) + head % (hq / hkv))
                * ws.segment_rows as usize
        });
        let statistics = indices
            .map(|index| Ok((read(ws.p_max, index)?, read(ws.p_sum, index)?)))
            .collect::<Result<Vec<_>>>()?;
        let maximum = statistics
            .iter()
            .map(|v| v.0)
            .fold(f64::NEG_INFINITY, f64::max);
        lse.push(
            maximum
                + statistics
                    .iter()
                    .map(|(m, s)| s * (m - maximum).exp())
                    .sum::<f64>()
                    .ln(),
        );
    }
    let output: Vec<f64> = output[..hq * d]
        .iter()
        .map(|v| f64::from(v.to_f32()))
        .collect();
    let q_bits: Vec<u16> = query[..hq * d].iter().map(|v| v.to_bits()).collect();
    let mut kv_bits = Vec::with_capacity(hkv * d * 2);
    for cache in [caches.0, caches.1] {
        for head in 0..hkv {
            let start = (head * case.capacity as usize + case.prefix as usize) * d;
            kv_bits.extend(cache[start..start + d].iter().map(|v| v.to_bits()));
        }
    }
    let (output_error, _) =
        crate::numerics::verify::max_abs_rmse("attention_d256.split.output", &output, &oracle)?;
    let (lse_error, _) =
        crate::numerics::verify::max_abs_rmse("attention_d256.split.lse", &lse, &oracle_lse)?;
    Ok(serde_json::json!({
        "hq":hq,"hkv":hkv,"keys":keys,"capacity":case.capacity,
        "max_rows":case.max_rows,"graph":case.graph,"control":case.boundary_probe,
        "key_chunk":case.key_chunk,"pmax":ws.max_parts,"active_ctas":active*hkv,
        "workspace_bytes":ws.bytes,"output":output,"lse":lse,"q_bits":q_bits,"kv_bits":kv_bits,
        "output_error":output_error,"lse_error":lse_error,
        "oracle_output":oracle,"oracle_lse":oracle_lse
    }))
}

#[test]
#[ignore = "requires GPU window and FF_Q38_OPREF_DUMP"]
fn decode_key_split_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let directory = std::path::PathBuf::from(std::env::var("FF_Q38_OPREF_DUMP")?);
    std::fs::create_dir_all(&directory)?;
    let device = Device::new(0)?;
    let mut records = Vec::new();
    let mut defects = 0;
    for (hq, hkv) in [(24u32, 4u32), (8, 2)] {
        let spec = FullAttentionSpec {
            hq,
            hkv,
            rotary_dim: if hq == 8 { 256 } else { 64 },
            ..FullAttentionSpec::q38()
        };
        for keys in [257u32, 1025, 16320] {
            let capacity = (keys + 32).next_multiple_of(32);
            let base = Case {
                spec,
                remap: true,
                graph: false,
                mutant: None,
                flash: false,
                prefix: keys - 1,
                valid_rows: 1,
                max_rows: 1,
                capacity,
                key_chunk: FullAttentionOps::decode_key_chunk(&device.ctx, &spec, capacity, false)?,
                axes: None,
                oracle: true,
                boundary_probe: Some(false),
            };
            let expected = run_shape(&device, base)?;
            defects += expected.oracle_mismatches;
            records.push(
                expected
                    .probe
                    .as_ref()
                    .context("split probe absent")?
                    .clone(),
            );
            for (max_rows, graph) in [(8, false), (1, true), (1, false)] {
                let actual = run_shape(
                    &device,
                    Case {
                        max_rows,
                        graph,
                        ..base
                    },
                )?;
                defects += actual.oracle_mismatches;
                for (a, b) in [
                    (&actual.q, &expected.q),
                    (&actual.k_cache, &expected.k_cache),
                    (&actual.v_cache, &expected.v_cache),
                ] {
                    defects += a
                        .iter()
                        .zip(b)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                }
                if max_rows == 1 {
                    defects += actual
                        .core_out
                        .iter()
                        .zip(&expected.core_out)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                }
                records.push(actual.probe.context("split probe absent")?);
            }
            if [129, 257, 1025].contains(&keys) {
                let control = run_shape(
                    &device,
                    Case {
                        boundary_probe: Some(true),
                        ..base
                    },
                )?;
                defects += control.oracle_mismatches;
                defects += usize::from(
                    control
                        .core_out
                        .iter()
                        .zip(&expected.core_out)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                );
                records.push(control.probe.context("control probe absent")?);
            }
        }
    }
    std::fs::write(
        directory.join("decode-key-split.json"),
        serde_json::to_vec(&records)?,
    )?;
    println!(
        "{} decode_key_split cells={} arch={} repeats=3 defects={defects}",
        if defects == 0 { "PASS" } else { "DEFECT" },
        records.len(),
        device.info.arch
    );
    ensure!(
        defects == 0,
        "DEFECT split attention identity/oracle/control"
    );
    Ok(())
}

fn geometry_mismatches(a: &RunDump, b: &RunDump, valid: u32, capacity: u32) -> Result<usize> {
    let mut mismatches = 0;
    for (a, b) in [(&a.q, &b.q), (&a.gate, &b.gate), (&a.core_out, &b.core_out)] {
        for row in 0..valid as usize {
            for head in 0..16 {
                let reference = head / 8 * 12 + head % 8 / 4 * 6 + head % 4;
                for dim in 0..256 {
                    let x = a[(row * 16 + head) * 256 + dim];
                    let y = b[(row * 24 + reference) * 256 + dim];
                    ensure!(
                        x.is_finite() && y.is_finite(),
                        "nonfinite attention geometry fixture"
                    );
                    mismatches += usize::from(x.to_bits() != y.to_bits());
                }
            }
        }
    }
    for (a, b) in [(&a.k_cache, &b.k_cache), (&a.v_cache, &b.v_cache)] {
        for head in 0..2 {
            for position in 0..23 + valid as usize {
                for dim in 0..256 {
                    let x = a[(head * capacity as usize + position) * 256 + dim];
                    let y = b[(head * 2 * capacity as usize + position) * 256 + dim];
                    ensure!(
                        x.is_finite() && y.is_finite(),
                        "nonfinite attention cache fixture"
                    );
                    mismatches += usize::from(x.to_bits() != y.to_bits());
                }
            }
        }
    }
    Ok(mismatches)
}

#[test]
#[ignore = "requires a GPU window acknowledged by FF_Q38_GPU_WINDOW"]
fn full_rotary_plain_attention_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let spec = FullAttentionSpec {
        hq: 8,
        hkv: 2,
        d: 256,
        rotary_dim: 256,
        scale: 1.0 / 16.0,
        round_partial_rope: false,
        rms_eps: 1e-6,
        rope_theta: 1e7,
    };
    let device = Device::new(0)?;
    let mut defects = 0;
    let mut cases = 0;
    for (max_rows, valid_rows) in [(64, 15), (64, 64)] {
        let axes: Vec<i32> = (0..max_rows as i32).flat_map(|r| [257 + r; 3]).collect();
        let axes = device.stream.clone_htod(&axes)?;
        let base = Case {
            spec,
            remap: true,
            graph: false,
            mutant: None,
            flash: false,
            boundary_probe: None,
            prefix: 257,
            valid_rows,
            max_rows,
            capacity: 512,
            key_chunk: 32,
            axes: None,
            oracle: true,
        };
        let eager = run_shape(&device, base)?;
        defects += eager.oracle_mismatches;
        for graph in [false, true] {
            let actual = run_shape(
                &device,
                Case {
                    graph,
                    axes: Some(&axes),
                    ..base
                },
            )?;
            let mut mismatches = actual.oracle_mismatches;
            for (a, b) in [
                (&actual.q, &eager.q),
                (&actual.core_out, &eager.core_out),
                (&actual.k_cache, &eager.k_cache),
                (&actual.v_cache, &eager.v_cache),
            ] {
                mismatches += a
                    .iter()
                    .zip(b)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
            }
            println!(
                "FULL_ROTARY_ATTENTION qkv_layout=[{max_rows},3072] q=[{max_rows},8,256] kv=[2,512,256] valid={valid_rows} prefix=257 graph={graph} mismatches={mismatches} {}",
                if mismatches == 0 { "PASS" } else { "DEFECT" }
            );
            cases += 1;
            defects += mismatches;
        }
    }
    println!(
        "FULL_ROTARY_ATTENTION_SUMMARY cases={cases} defects={defects} {}",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(defects == 0, "full rotary attention defects={defects}");
    Ok(())
}

#[cfg(feature = "rocm")]
#[test]
#[ignore = "requires HIP GPU lease and FF_Q38_GPU_WINDOW=granted"]
fn hip_hd256_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let model = crate::model_spec::ModelSpec::minicpm(
        &serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/minicpm-config.json"
        )))?,
        &serde_json::json!({"eos_token_id": [248044, 248046]}),
    )?;
    let qwen = crate::model_spec::ModelSpec::qwen(
        &serde_json::from_str(include_str!("../../../../../../tests/data/q38-config.json"))?,
        &serde_json::json!({}),
    )?;
    for model in [model, qwen] {
        let spec = FullAttentionSpec::from_model(&model)?;
        ensure!(
            matches!((spec.hq, spec.hkv), (16, 2) | (24, 4)) && spec.d == 256,
            "fixture geometry"
        );
        let mut cases = 0;
        let mut defects = 0;
        for (rows, valid, prefix) in [(37, 33, 263), (129, 127, 257)] {
            for chunk in [128, 256] {
                let base = Case {
                    spec,
                    remap: true,
                    graph: false,
                    mutant: None,
                    flash: false,
                    prefix,
                    valid_rows: valid,
                    max_rows: rows,
                    capacity: 4096,
                    key_chunk: chunk,
                    axes: None,
                    oracle: true,
                    boundary_probe: None,
                };
                let reference = run_shape(&device, base)?;
                let graph = run_shape(
                    &device,
                    Case {
                        graph: true,
                        ..base
                    },
                )?;
                let mismatches = reference
                    .core_out
                    .iter()
                    .zip(&graph.core_out)
                    .chain(reference.q.iter().zip(&graph.q))
                    .chain(reference.k_cache.iter().zip(&graph.k_cache))
                    .chain(reference.v_cache.iter().zip(&graph.v_cache))
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let bad = reference.oracle_mismatches + graph.oracle_mismatches + mismatches;
                println!(
                    "HIP_HD256 rows={rows} valid={valid} prefix={prefix} key_chunk={chunk} mismatches={bad}"
                );
                cases += 2;
                defects += usize::from(bad != 0);
                let positions: Vec<i32> = (0..rows)
                    .flat_map(|row| [prefix as i32 + row as i32; 3])
                    .collect();
                let positions = device.stream.clone_htod(&positions)?;
                for captured in [false, true] {
                    let axes = run_shape(
                        &device,
                        Case {
                            axes: Some(&positions),
                            graph: captured,
                            ..base
                        },
                    )?;
                    let mismatch = reference
                        .core_out
                        .iter()
                        .zip(&axes.core_out)
                        .chain(reference.q.iter().zip(&axes.q))
                        .chain(reference.k_cache.iter().zip(&axes.k_cache))
                        .chain(reference.v_cache.iter().zip(&axes.v_cache))
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    println!(
                        "HIP_HD256_AXES rows={rows} valid={valid} prefix={prefix} key_chunk={chunk} graph={captured} mismatches={mismatch}"
                    );
                    cases += 1;
                    defects += usize::from(mismatch != 0 || axes.oracle_mismatches != 0);
                }
                if rows == 37 && chunk == 128 {
                    let mutant = run_shape(
                        &device,
                        Case {
                            mutant: Some(Mutant::SwapCachedKHeads),
                            oracle: false,
                            ..base
                        },
                    )?;
                    let differences = reference
                        .core_out
                        .iter()
                        .zip(&mutant.core_out)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    ensure!(differences > 0, "HD256 cached K-head swap control escaped");
                    println!(
                        "PASS HIP_HD256_CONTROL swapped_cached_k_heads differences={differences}"
                    );
                }
            }
        }
        println!(
            "HIP_HD256_SUMMARY hq={} hkv={} cases={cases} defects={defects}",
            spec.hq, spec.hkv
        );
        ensure!(defects == 0, "HD256 defects={defects}");
    }
    Ok(())
}

#[test]
#[ignore = "GPU window and FF_Q38_PROBE_DIR/tcmqa_d256_global_split_sm{arch}.cubin or _{arch}.hsaco required"]
fn mixer_geometry_attention_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let model = crate::model_spec::ModelSpec::minicpm(
        &serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/minicpm-config.json"
        )))?,
        &serde_json::json!({"eos_token_id": [248044, 248046]}),
    )?;
    let rounded = FullAttentionSpec::from_model(&model)?;
    // Cross-geometry identity requires the same rotary rounding on both sides.
    let spec = FullAttentionSpec {
        round_partial_rope: false,
        ..rounded
    };
    let mut defects = 0;
    let mut cases = 0;
    for (rows, valid) in [(64, 37), (512, 509)] {
        let axes: Vec<i32> = (0..rows as i32)
            .flat_map(|r| [23 + r, 23 + 2 * r, 30 + 3 * r])
            .collect();
        let axes = device.stream.clone_htod(&axes)?;
        for positions in [None, Some(&axes)] {
            for graph in [false, true] {
                for flash in [false, true] {
                    let base = Case {
                        spec,
                        remap: true,
                        graph,
                        flash,
                        boundary_probe: None,
                        mutant: None,
                        prefix: 23,
                        valid_rows: valid,
                        max_rows: rows,
                        capacity: 8192,
                        key_chunk: 256,
                        axes: positions,
                        oracle: false,
                    };
                    let reference = run_shape(
                        &device,
                        Case {
                            spec: FullAttentionSpec::q38(),
                            ..base
                        },
                    )?;
                    ensure!(
                        reference.oracle_mismatches == 0,
                        "attention reference oracle mismatches={}",
                        reference.oracle_mismatches
                    );
                    if positions.is_none() && !flash {
                        let actual = run_shape(
                            &device,
                            Case {
                                spec: rounded,
                                oracle: true,
                                ..base
                            },
                        )?;
                        defects += usize::from(actual.oracle_mismatches != 0);
                        cases += 1;
                    }
                    let candidate = run_shape(&device, base)?;
                    let mismatches = geometry_mismatches(&candidate, &reference, valid, 8192)?
                        + candidate.oracle_mismatches;
                    println!(
                        "ATTENTION_GEOMETRY rows={rows} valid={valid} prefix=23 axes={} graph={graph} flash={flash} mismatches={mismatches} {}",
                        positions.is_some(),
                        if mismatches == 0 { "PASS" } else { "DEFECT" }
                    );
                    defects += usize::from(mismatches != 0);
                    cases += 1;
                }
            }
        }
    }
    let base = Case {
        spec,
        remap: true,
        graph: false,
        flash: false,
        boundary_probe: None,
        mutant: None,
        prefix: 23,
        valid_rows: 8,
        max_rows: 8,
        capacity: 8192,
        key_chunk: 256,
        axes: None,
        oracle: false,
    };
    let reference = run_shape(
        &device,
        Case {
            spec: FullAttentionSpec::q38(),
            ..base
        },
    )?;
    let mutant = run_shape(
        &device,
        Case {
            mutant: Some(Mutant::GlobalSplit),
            ..base
        },
    )?;
    let mismatches = geometry_mismatches(&mutant, &reference, 8, 8192)?;
    ensure!(
        mismatches > 0,
        "global Q/gate split mutant was not detected"
    );
    println!("ATTENTION_GLOBAL_SPLIT_MUTANT PASS mismatches={mismatches}");
    println!("ATTENTION_GEOMETRY_SUMMARY cases={cases} defects={defects}");
    ensure!(defects == 0, "ATTENTION_GEOMETRY DEFECT cases={defects}");
    Ok(())
}

#[test]
#[ignore = "requires coordinator-granted GPU window; FF_Q38_GPU_WINDOW=granted"]
fn binder_matches_the_fp32_reference() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let ordinal: usize = std::env::var("FF_Q38_GPU_ORDINAL")
        .unwrap_or_else(|_| "0".into())
        .parse()?;
    let device = Device::new(ordinal)?;
    // Two segments: partials and merge.
    run_shape(&device, case(None, true))?;
    // 17 live rows of max_rows 64: the graph-replay shape.
    run_shape(
        &device,
        Case {
            prefix: 0,
            valid_rows: 17,
            max_rows: 64,
            capacity: 1024,
            key_chunk: 64,
            ..case(None, true)
        },
    )?;

    // T = H = W = physical Axes must be bit-identical to Linear; a shifted table must change the output.
    fn case<'a>(axes: Option<&'a CudaSlice<i32>>, oracle: bool) -> Case<'a> {
        Case {
            spec: FullAttentionSpec::q38(),
            remap: false,
            graph: false,
            mutant: None,
            flash: false,
            boundary_probe: None,
            prefix: 33,
            valid_rows: 65,
            max_rows: 65,
            capacity: 256,
            key_chunk: 32,
            axes,
            oracle,
        }
    }
    let linear = run_shape(&device, case(None, true))?;
    let degenerate: Vec<i32> = (0..65).flat_map(|r| [33 + r, 33 + r, 33 + r]).collect();
    let degenerate = device.stream.clone_htod(&degenerate)?;
    let axes = run_shape(&device, case(Some(&degenerate), true))?;
    for (name, a, b) in [
        ("q", &linear.q, &axes.q),
        ("core_out", &linear.core_out, &axes.core_out),
        ("k_cache", &linear.k_cache, &axes.k_cache),
        ("v_cache", &linear.v_cache, &axes.v_cache),
        ("gate", &linear.gate, &axes.gate),
    ] {
        ensure!(
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "degenerate axes changed {name}: the pure-text path must be bit-identical"
        );
    }
    eprintln!("P1D_BINDER_AXES degenerate=bitwise_identical over q/core_out/k_cache/v_cache/gate");

    // W = physical + 7 has no fp32 oracle.
    let shifted: Vec<i32> = (0..65).flat_map(|r| [33 + r, 33 + r, 40 + r]).collect();
    let shifted = device.stream.clone_htod(&shifted)?;
    let moved = run_shape(&device, case(Some(&shifted), false))?;
    ensure!(
        moved
            .core_out
            .iter()
            .zip(&linear.core_out)
            .any(|(x, y)| x.to_bits() != y.to_bits()),
        "a non-degenerate axes table changed nothing: the table is not read"
    );
    eprintln!("P1D_BINDER_AXES non-degenerate=differs (control)");
    eprintln!(
        "P1D_BINDER_PROBE ok=true shapes=2 axes=degenerate+control norm=common_rms ordinal={ordinal}"
    );
    Ok(())
}

#[test]
fn select_decode_key_chunk_respects_phase2_smem_across_architectures() -> Result<()> {
    for (optin, sms, resident, hkv) in [
        (65_536u64, 96u64, 1u64, 4u64),
        (101_376, 48, 1, 4),
        (101_376, 128, 1, 4),
        (101_376, 170, 1, 4),
        (166_912, 108, 2, 4),
        (232_448, 132, 3, 4),
    ] {
        let wave = (sms * resident / hkv).max(1);
        for cap in [4_096u32, 32_768, 131_072, 2_097_152, 4_194_304, 8_388_607] {
            let chunk = select_decode_key_chunk(cap, wave, optin)?;
            assert!(chunk >= KT && chunk.is_multiple_of(KT) && chunk <= cap);
            let max_parts = u64::from(cap.div_ceil(chunk));
            let phase2_smem = (2 * max_parts + u64::from(PHASE2_THREADS)) * 4;
            assert!(
                phase2_smem <= optin,
                "cap={cap} optin={optin} chunk={chunk} phase2_smem={phase2_smem}"
            );
            let spec = FullAttentionSpec::q38();
            let ws_chunk = FullAttentionOps::workspace(
                &spec,
                AttentionLimits {
                    max_rows: 1,
                    capacity: cap,
                    key_chunk: chunk,
                    causal: 1,
                },
            )?;
            let ws_decode = FullAttentionOps::decode_workspace(&spec, 1, cap)?;
            assert!(ws_chunk.bytes <= ws_decode.bytes);
        }
    }
    assert!(select_decode_key_chunk(31, 32, 101_376).is_err());
    assert!(select_decode_key_chunk(8_388_608, 32, 101_376).is_err());
    Ok(())
}

#[test]
fn aliasing_guards_reject_overlaps_and_allow_packed_qkv_and_exact_q_out() -> Result<()> {
    let spec = FullAttentionSpec {
        hq: 8,
        hkv: 2,
        rotary_dim: 256,
        ..FullAttentionSpec::q38()
    };
    let limits = AttentionLimits {
        max_rows: 16,
        capacity: 256,
        key_chunk: 64,
        causal: 1,
    };
    let packed_base = 0x1_0000_0000u64;
    let q_ptr = 0x2_0000_0000u64;
    let mk = |ptr: u64, shape: [u32; 3], stride: [u64; 3], span: u64| unsafe {
        Tensor::<bf16, 3>::new(ptr, shape, stride, span)
    };
    let base_bindings = || -> Result<AttentionBindings> {
        let q_view = mk(q_ptr, [16, 8, 256], [2048, 256, 1], 1 << 20)?;
        Ok(AttentionBindings {
            compact: None,
            q_gate: mk(packed_base, [16, 8, 256], [3072, 256, 1], 1 << 20)?,
            k: mk(
                packed_base + 2048 * 2,
                [16, 2, 256],
                [3072, 256, 1],
                1 << 20,
            )?,
            v: mk(
                packed_base + 2560 * 2,
                [16, 2, 256],
                [3072, 256, 1],
                1 << 20,
            )?,
            q: TensorMut(q_view),
            gate: None,
            norm_mode: RmsMode::Standard,
            core_out: TensorMut(q_view),
            k_cache: TensorMut(mk(
                0x3_0000_0000,
                [2, 256, 256],
                [256 * 256, 256, 1],
                1 << 20,
            )?),
            v_cache: TensorMut(mk(
                0x4_0000_0000,
                [2, 256, 256],
                [256 * 256, 256, 1],
                1 << 20,
            )?),
            q_norm: unsafe { Tensor::new(0x5_0000_0000, [256], [1], 512)? },
            k_norm: unsafe { Tensor::new(0x5_0000_1000, [256], [1], 512)? },
            causal_mask: unsafe { Tensor::new(0x5_0000_2000, [64], [1], 512)? },
            positions: PositionBindings::Axes(unsafe {
                Tensor::new(0x5_0000_3000, [16, 3], [3, 1], 512)?
            }),
        })
    };
    let valid = base_bindings()?;
    check_bindings(&valid, limits, &spec)?;
    assert!(can_bypass_qg_split(&valid));
    check_runtime_aliasing(&valid, limits, &spec, 0x6_0000_0000, 0x7_0000_0000, 1 << 20)?;

    // Partial overlap between q and core_out must be rejected.
    let mut partial = base_bindings()?;
    partial.core_out = TensorMut(mk(q_ptr + 256, [16, 8, 256], [2048, 256, 1], 1 << 20)?);
    assert!(check_bindings(&partial, limits, &spec).is_err());

    // k_cache overlapping v_cache must be rejected.
    let mut kv_alias = base_bindings()?;
    kv_alias.v_cache = TensorMut(kv_alias.k_cache.read());
    assert!(check_bindings(&kv_alias, limits, &spec).is_err());

    // q overlapping positions table must be rejected.
    let mut pos_overlap = base_bindings()?;
    pos_overlap.positions =
        PositionBindings::Axes(unsafe { Tensor::new(q_ptr, [16, 3], [3, 1], 512)? });
    assert!(check_bindings(&pos_overlap, limits, &spec).is_err());

    // Runtime meta/scratch overlap mutants must be rejected.
    assert!(
        check_runtime_aliasing(&valid, limits, &spec, 0x7_0000_0000, 0x7_0000_0000, 1 << 20)
            .is_err()
    );
    assert!(check_runtime_aliasing(&valid, limits, &spec, q_ptr, 0x7_0000_0000, 1 << 20).is_err());
    assert!(
        check_runtime_aliasing(&valid, limits, &spec, 0x6_0000_0000, 0x3_0000_0000, 1 << 20)
            .is_err()
    );
    Ok(())
}

#[test]
fn single_row_workspace_compaction_matches_one_row_partials() -> Result<()> {
    let spec = FullAttentionSpec::q38();
    let limits = AttentionLimits {
        max_rows: 16,
        capacity: 32_768,
        key_chunk: 128,
        causal: 1,
    };
    let multi = AttentionWorkspace::new(&spec, 16, limits.capacity, limits.key_chunk)?;
    let compact = single_row_workspace(&spec, limits, multi)?;
    let prep = FullAttentionOps::preprocess_workspace(&spec, limits)?;
    assert_eq!(compact.segment_rows, 1);
    assert_eq!(multi.bytes, 101_482_496);
    assert_eq!(compact.bytes, 6_373_376);
    assert_eq!(compact.bytes - compact.k_norm, prep.bytes);
    assert_eq!(compact.p_sum % 256, 0);
    assert_eq!(compact.p_out % 256, 0);
    assert_eq!(compact.k_norm % 256, 0);
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires GPU window, FF_Q38_GPU_WINDOW=granted"]
fn d256_fp16_fault_controls_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    if !device.info.arch.fp16_stored_half() {
        return Ok(());
    }
    let s = &device.stream;
    let pack = |v: f32| bf16::from_bits(half::f16::from_f32(v).to_bits());
    let spec = FullAttentionSpec::q38();
    let (max_rows, capacity) = (1u32, 64u32);
    let limits = AttentionLimits {
        max_rows,
        capacity,
        key_chunk: 64,
        causal: 1,
    };
    let (hq, hkv, d) = (spec.hq as usize, spec.hkv as usize, spec.d as usize);
    let req = FullAttentionOps::workspace(&spec, limits)?;
    let scratch_buf = s.alloc_zeros::<u8>(req.bytes as usize)?;
    let meta_dev = s.clone_htod(&[0i32, 1, 1, capacity as i32, 1, 0, 0, 0])?;
    let meta = SeqRef {
        ptr: meta_dev.device_ptr(s).0,
    };
    let dev_qg = s.clone_htod(&vec![pack(1.0); hq * 2 * d])?;
    let dev_k = s.clone_htod(&vec![pack(0.0); hkv * d])?;
    let dev_q = s.alloc_zeros::<bf16>(hq * d)?;
    let dev_gate = s.alloc_zeros::<bf16>(hq * d)?;
    let dev_out = s.alloc_zeros::<bf16>(hq * d)?;
    let dev_kc = s.alloc_zeros::<bf16>(hkv * capacity as usize * d)?;
    let dev_qn = s.clone_htod(&vec![pack(1.0); d])?;
    let dev_kn = s.clone_htod(&vec![pack(1.0); d])?;
    let dev_mask = s.clone_htod(&[u64::MAX; 64])?;
    let run_v = |v_val: bf16, graph: bool| -> Result<()> {
        let scratch = Scratch {
            ptr: scratch_buf.device_ptr(s).0,
            bytes: req.bytes,
        };
        let dev_v = s.clone_htod(&vec![v_val; hkv * d])?;
        let dev_vc = s.alloc_zeros::<bf16>(hkv * capacity as usize * d)?;
        let bindings = AttentionBindings {
            compact: None,
            q_gate: view(
                &dev_qg,
                s,
                [max_rows, spec.hq, (2 * D)],
                [(spec.hq * 2 * D) as u64, (2 * D) as u64, 1],
            )?,
            k: view(
                &dev_k,
                s,
                [max_rows, spec.hkv, D],
                [(spec.hkv * D) as u64, D as u64, 1],
            )?,
            v: view(
                &dev_v,
                s,
                [max_rows, spec.hkv, D],
                [(spec.hkv * D) as u64, D as u64, 1],
            )?,
            q: TensorMut(view(
                &dev_q,
                s,
                [max_rows, spec.hq, D],
                [(spec.hq * D) as u64, D as u64, 1],
            )?),
            gate: Some(TensorMut(view(
                &dev_gate,
                s,
                [max_rows, spec.hq, D],
                [(spec.hq * D) as u64, D as u64, 1],
            )?)),
            norm_mode: RmsMode::ZeroCentered,
            core_out: TensorMut(view(
                &dev_out,
                s,
                [max_rows, spec.hq, D],
                [(spec.hq * D) as u64, D as u64, 1],
            )?),
            k_cache: TensorMut(view(
                &dev_kc,
                s,
                [spec.hkv, capacity, D],
                [(capacity * D) as u64, D as u64, 1],
            )?),
            v_cache: TensorMut(view(
                &dev_vc,
                s,
                [spec.hkv, capacity, D],
                [(capacity * D) as u64, D as u64, 1],
            )?),
            q_norm: view(&dev_qn, s, [D], [1])?,
            k_norm: view(&dev_kn, s, [D], [1])?,
            causal_mask: view(&dev_mask, s, [64], [1])?,
            positions: PositionBindings::Linear,
        };
        let common = CommonOpsRef::new(&device.ctx)?;
        let plan = FullAttentionOps::prepare(&device.ctx, &spec, limits, bindings, common)?;
        device.finish_upload()?;
        if graph {
            crate::backend::gpu::testing::capture(s, || {
                FullAttentionOps::run(&plan, s, meta, scratch)
            })?
            .launch()?;
        } else {
            FullAttentionOps::run(&plan, s, meta, scratch)?;
        }
        Ok(())
    };
    run_v(pack(65504.0), false)?;
    run_v(pack(65504.0), true)?;
    for (label, word) in [
        ("nan", 0x7e00u16),
        ("pos_inf", 0x7c00u16),
        ("neg_inf", 0xfc00u16),
    ] {
        for graph in [false, true] {
            let err =
                run_v(bf16::from_bits(word), graph).expect_err("D256 nonfinite store escaped");
            ensure!(
                format!("{err:#}")
                    .contains("D256 attention FP16 output is non-finite or above 65504"),
                "unexpected D256 fault {label} graph={graph}: {err:#}"
            );
            run_v(pack(65504.0), graph)?;
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn d256_c5_guard_child(mode: &str) -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let outcome = (|| -> Result<()> {
        let meta = s.clone_htod(&[0i32, 1, 1, 4, 1, 0, 0, 0])?;
        let meta_p = meta.device_ptr(s).0;
        let axes = s.clone_htod(&[0i32, 0, 0])?;
        let axes_p = axes.device_ptr(s).0;
        match mode {
            "q-null" | "q-align" | "q-grid" => {
                let q_gate = s.alloc_zeros::<bf16>(24 * 512)?;
                let q = s.alloc_zeros::<bf16>(24 * 256)?;
                let gate = s.alloc_zeros::<bf16>(24 * 256)?;
                let q_norm = s.alloc_zeros::<bf16>(256)?;
                let q_gate_p = q_gate.device_ptr(s).0;
                let q_p = q.device_ptr(s).0;
                let gate_p = if mode == "q-null" {
                    0u64
                } else {
                    gate.device_ptr(s).0
                };
                let q_norm_p = if mode == "q-align" {
                    q_norm.device_ptr(s).0 + 2
                } else {
                    q_norm.device_ptr(s).0
                };
                let grid = if mode == "q-grid" { 2u32 } else { 3u32 };
                let eps = 1e-6f32;
                let kernel = cubin::module(&device.ctx, "tcmqa_d256")?
                    .load_function("tcmqa_d256_prep_q_axes")?;
                unsafe {
                    s.launch_builder(&kernel)
                        .arg(&q_gate_p)
                        .arg(&q_p)
                        .arg(&gate_p)
                        .arg(&q_norm_p)
                        .arg(&meta_p)
                        .arg(&axes_p)
                        .arg(&eps)
                        .launch(LaunchConfig {
                            grid_dim: (grid, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
                s.synchronize().context("synchronize D256 q guard")
            }
            "kv-null" | "kv-align" | "kv-grid" => {
                let k = s.alloc_zeros::<bf16>(4 * 256)?;
                let v = s.alloc_zeros::<bf16>(4 * 256)?;
                let k_cache = s.alloc_zeros::<bf16>(4 * 64 * 256)?;
                let v_cache = s.alloc_zeros::<bf16>(4 * 64 * 256)?;
                let k_norm = s.alloc_zeros::<bf16>(256)?;
                let mut k_p = k.device_ptr(s).0;
                if mode == "kv-align" {
                    k_p += 2;
                }
                let v_p = v.device_ptr(s).0;
                let kc_p = k_cache.device_ptr(s).0;
                let vc_p = v_cache.device_ptr(s).0;
                let kn_p = if mode == "kv-null" {
                    0u64
                } else {
                    k_norm.device_ptr(s).0
                };
                let grid = if mode == "kv-grid" { 3u32 } else { 4u32 };
                let head_stride = 64i32 * 256;
                let pos_stride = 256i32;
                let eps = 1e-6f32;
                let kernel = cubin::module(&device.ctx, "tcmqa_d256")?
                    .load_function("tcmqa_d256_prep_kv_axes")?;
                unsafe {
                    s.launch_builder(&kernel)
                        .arg(&k_p)
                        .arg(&v_p)
                        .arg(&kc_p)
                        .arg(&vc_p)
                        .arg(&kn_p)
                        .arg(&meta_p)
                        .arg(&axes_p)
                        .arg(&head_stride)
                        .arg(&pos_stride)
                        .arg(&head_stride)
                        .arg(&pos_stride)
                        .arg(&eps)
                        .launch(LaunchConfig {
                            grid_dim: (grid, 1, 1),
                            block_dim: (64, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
                s.synchronize().context("synchronize D256 kv guard")
            }
            "p2-null" | "p2-stride" | "p2-grid" => {
                let pmax = s.alloc_zeros::<f32>(24)?;
                let psum = s.alloc_zeros::<f32>(24)?;
                let pout = s.alloc_zeros::<f32>(24 * 256)?;
                let out = s.alloc_zeros::<bf16>(24 * 256)?;
                let gate = s.alloc_zeros::<bf16>(24 * 256)?;
                let pmax_p = pmax.device_ptr(s).0;
                let psum_p = psum.device_ptr(s).0;
                let pout_p = pout.device_ptr(s).0;
                let out_p = out.device_ptr(s).0;
                let gate_p = if mode == "p2-null" {
                    0u64
                } else {
                    gate.device_ptr(s).0
                };
                let grid = if mode == "p2-grid" { 23u32 } else { 24u32 };
                let stride = if mode == "p2-stride" { 128i32 } else { 6144i32 };
                let key_chunk = 32i32;
                let pmax_count = 1i32;
                let seg_rows = 1i32;
                let row_base = 0i32;
                let o_tok_stride = 6144i32;
                let kernel = cubin::module(&device.ctx, "tcmqa_d256")?
                    .load_function("tcmqa_d256_phase2_gate")?;
                unsafe {
                    s.launch_builder(&kernel)
                        .arg(&pmax_p)
                        .arg(&psum_p)
                        .arg(&pout_p)
                        .arg(&out_p)
                        .arg(&meta_p)
                        .arg(&o_tok_stride)
                        .arg(&key_chunk)
                        .arg(&pmax_count)
                        .arg(&seg_rows)
                        .arg(&row_base)
                        .arg(&gate_p)
                        .arg(&stride)
                        .launch(LaunchConfig {
                            grid_dim: (grid, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 1040,
                        })?;
                }
                s.synchronize().context("synchronize D256 phase2 guard")
            }
            _ => anyhow::bail!("unknown D256 C5 guard mode {mode}"),
        }
    })();
    match outcome {
        Ok(()) => anyhow::bail!("D256 C5 guard {mode} did not trap"),
        Err(err) if crate::backend::gpu::testing::is_device_trap(&err) => std::process::exit(3),
        Err(err) => Err(err),
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an exclusive CUDA GPU window"]
fn d256_c5_decode_prep_and_gate_fusions_gpu() -> Result<()> {
    use crate::backend::gpu::ops::common::CommonOpsRef;
    use crate::backend::gpu::ops::common::RmsMode;
    use crate::backend::gpu::ops::common::RmsOptions;
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let spec = FullAttentionSpec::q38();
    let hq = spec.hq as usize;
    let hkv = spec.hkv as usize;
    let d = spec.d as usize;
    let capacity = 64usize;
    let prefix = 35i32;
    let eps = spec.rms_eps;
    let meta = s.clone_htod(&[prefix, 1, prefix + 1, capacity as i32, 1, 0, 0, 0])?;
    let meta_p = meta.device_ptr(s).0;
    let axes_vals = [13i32, 17, 19];
    let axes = s.clone_htod(&axes_vals)?;
    let axes_p = axes.device_ptr(s).0;
    let domain = RowDomain {
        meta: SeqRef { ptr: meta_p },
        row_base: 0,
        row_capacity: 1,
    };
    let module = cubin::module(&device.ctx, "tcmqa_d256")?;
    let qg_split = module.load_function("tcmqa_d256_qg_split")?;
    let rope_q = module.load_function("tcmqa_d256_rope_q_axes")?;
    let rope_k = module.load_function("tcmqa_d256_rope_k_scatter_axes")?;
    let v_scatter = module.load_function("tcmqa_d256_v_scatter")?;
    let phase2 = module.load_function("tcmqa_d256_phase2")?;
    let prep_q = module.load_function("tcmqa_d256_prep_q_axes")?;
    let prep_kv = module.load_function("tcmqa_d256_prep_kv_axes")?;
    let phase2_gate = module.load_function("tcmqa_d256_phase2_gate")?;
    let common = CommonOpsRef::new(&device.ctx)?;

    let q_gate_vals: Vec<bf16> = (0..hq * 512)
        .map(|i| bf16::from_f32(((i * 37 % 251) as f32 - 125.0) / 64.0))
        .collect();
    let q_norm_vals: Vec<bf16> = (0..d)
        .map(|i| bf16::from_f32(((i * 23 % 47) as f32 - 23.0) / 16.0))
        .collect();
    let q_gate = s.clone_htod(&q_gate_vals)?;
    let q_norm = s.clone_htod(&q_norm_vals)?;
    let q_ref = s.alloc_zeros::<bf16>(hq * d)?;
    let gate_ref = s.alloc_zeros::<bf16>(hq * d)?;
    let qg_tok_stride = (hq * 512) as i32;
    let q_tok_stride = (hq * d) as i32;
    let qg_split_cfg = LaunchConfig {
        grid_dim: ((hq * d / 256) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let q_gate_p = q_gate.device_ptr(s).0;
    let q_ref_p = q_ref.device_ptr(s).0;
    let gate_ref_p = gate_ref.device_ptr(s).0;
    unsafe {
        s.launch_builder(&qg_split)
            .arg(&q_gate_p)
            .arg(&q_ref_p)
            .arg(&gate_ref_p)
            .arg(&meta_p)
            .arg(&qg_tok_stride)
            .arg(&q_tok_stride)
            .arg(&q_tok_stride)
            .launch(qg_split_cfg)?;
    }
    let q_norm_view = view(&q_norm, s, [d as u32], [1])?;
    let q_view_ref = view(
        &q_ref,
        s,
        [1, hq as u32, d as u32],
        [(hq * d) as u64, d as u64, 1],
    )?;
    let mut q_mut_ref = TensorMut(q_view_ref);
    common.norm.rms_with(
        s,
        domain,
        q_view_ref,
        q_norm_view,
        &mut q_mut_ref,
        RmsOptions {
            mode: RmsMode::ZeroCentered,
            eps,
        },
    )?;
    let rope_q_cfg = LaunchConfig {
        grid_dim: (((hq * 32) / 256) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        s.launch_builder(&rope_q)
            .arg(&q_ref_p)
            .arg(&meta_p)
            .arg(&axes_p)
            .arg(&q_tok_stride)
            .launch(rope_q_cfg)?;
    }
    let q_fused = s.alloc_zeros::<bf16>(hq * d)?;
    let gate_fused = s.alloc_zeros::<bf16>(hq * d)?;
    let q_fused_p = q_fused.device_ptr(s).0;
    let gate_fused_p = gate_fused.device_ptr(s).0;
    let prep_q_cfg = LaunchConfig {
        grid_dim: (hq.div_ceil(8) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let q_norm_p = q_norm.device_ptr(s).0;
    let run_prep_q =
        |q_gate_ptr: u64, q_ptr: u64, gate_ptr: u64, norm_ptr: u64, axes_ptr: u64| -> Result<()> {
            unsafe {
                s.launch_builder(&prep_q)
                    .arg(&q_gate_ptr)
                    .arg(&q_ptr)
                    .arg(&gate_ptr)
                    .arg(&norm_ptr)
                    .arg(&meta_p)
                    .arg(&axes_ptr)
                    .arg(&eps)
                    .launch(prep_q_cfg)?;
            }
            Ok(())
        };
    run_prep_q(q_gate_p, q_fused_p, gate_fused_p, q_norm_p, axes_p)?;
    let q_ref_h = s.clone_dtoh(&q_ref)?;
    let gate_ref_h = s.clone_dtoh(&gate_ref)?;
    let q_fused_h = s.clone_dtoh(&q_fused)?;
    let gate_fused_h = s.clone_dtoh(&gate_fused)?;
    let bf_diffs = |a: &[bf16], b: &[bf16]| -> usize {
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count()
    };
    let q_diffs = bf_diffs(&q_fused_h, &q_ref_h);
    let gate_diffs = bf_diffs(&gate_fused_h, &gate_ref_h);
    ensure!(
        q_diffs == 0 && gate_diffs == 0,
        "D256 q prep fusion q={q_diffs} gate={gate_diffs}"
    );
    let axes_alt = s.clone_htod(&[15i32, 17, 19])?;
    let q_alt = s.alloc_zeros::<bf16>(hq * d)?;
    let gate_alt = s.alloc_zeros::<bf16>(hq * d)?;
    run_prep_q(
        q_gate_p,
        q_alt.device_ptr(s).0,
        gate_alt.device_ptr(s).0,
        q_norm_p,
        axes_alt.device_ptr(s).0,
    )?;
    let q_alt_h = s.clone_dtoh(&q_alt)?;
    ensure!(
        bf_diffs(&q_alt_h, &q_fused_h) > 0,
        "D256 q prep axes control did not change q"
    );
    let q_norm_alt_vals: Vec<bf16> = (0..d)
        .map(|i| bf16::from_f32(((i * 31 % 59) as f32 - 29.0) / 16.0))
        .collect();
    let q_norm_alt = s.clone_htod(&q_norm_alt_vals)?;
    let q_norm_ctrl = s.alloc_zeros::<bf16>(hq * d)?;
    let gate_norm_ctrl = s.alloc_zeros::<bf16>(hq * d)?;
    run_prep_q(
        q_gate_p,
        q_norm_ctrl.device_ptr(s).0,
        gate_norm_ctrl.device_ptr(s).0,
        q_norm_alt.device_ptr(s).0,
        axes_p,
    )?;
    let q_norm_ctrl_h = s.clone_dtoh(&q_norm_ctrl)?;
    ensure!(
        bf_diffs(&q_norm_ctrl_h, &q_fused_h) > 0,
        "D256 q prep norm weight control did not change q"
    );
    let mut q_gate_ctrl_vals = q_gate_vals.clone();
    for (index, (value, original)) in q_gate_ctrl_vals
        .iter_mut()
        .zip(q_gate_vals.iter())
        .enumerate()
    {
        if index % (2 * d) >= d {
            *value = bf16::from_f32(-original.to_f32());
        }
    }
    let q_gate_ctrl = s.clone_htod(&q_gate_ctrl_vals)?;
    let q_gate_ctrl_out = s.alloc_zeros::<bf16>(hq * d)?;
    let gate_ctrl_out = s.alloc_zeros::<bf16>(hq * d)?;
    run_prep_q(
        q_gate_ctrl.device_ptr(s).0,
        q_gate_ctrl_out.device_ptr(s).0,
        gate_ctrl_out.device_ptr(s).0,
        q_norm_p,
        axes_p,
    )?;
    let q_gate_ctrl_h = s.clone_dtoh(&q_gate_ctrl_out)?;
    let gate_ctrl_h = s.clone_dtoh(&gate_ctrl_out)?;
    let gate_copy_control = bf_diffs(&gate_ctrl_h, &gate_fused_h);
    ensure!(
        gate_copy_control > 0 && bf_diffs(&q_gate_ctrl_h, &q_fused_h) == 0,
        "D256 q prep gate copy control gate={gate_copy_control}"
    );

    let k_vals: Vec<bf16> = (0..hkv * d)
        .map(|i| bf16::from_f32(((i * 41 % 251) as f32 - 125.0) / 64.0))
        .collect();
    let v_vals: Vec<bf16> = (0..hkv * d)
        .map(|i| bf16::from_f32(((i * 43 % 241) as f32 - 120.0) / 64.0))
        .collect();
    let k_norm_vals: Vec<bf16> = (0..d)
        .map(|i| bf16::from_f32(((i * 29 % 53) as f32 - 26.0) / 16.0))
        .collect();
    let k_buf = s.clone_htod(&k_vals)?;
    let v_buf = s.clone_htod(&v_vals)?;
    let k_norm = s.clone_htod(&k_norm_vals)?;
    let sentinel = bf16::from_bits(0x3c00);
    let cache_len = hkv * capacity * d;
    let k_cache_ref = s.clone_htod(&vec![sentinel; cache_len])?;
    let v_cache_ref = s.clone_htod(&vec![sentinel; cache_len])?;
    let k_cache_fused = s.clone_htod(&vec![sentinel; cache_len])?;
    let v_cache_fused = s.clone_htod(&vec![sentinel; cache_len])?;
    let k_tmp = s.alloc_zeros::<bf16>(hkv * d)?;
    let k_view = view(
        &k_buf,
        s,
        [1, hkv as u32, d as u32],
        [(hkv * d) as u64, d as u64, 1],
    )?;
    let k_tmp_view = view(
        &k_tmp,
        s,
        [1, hkv as u32, d as u32],
        [(hkv * d) as u64, d as u64, 1],
    )?;
    let mut k_tmp_mut = TensorMut(k_tmp_view);
    common.norm.rms_with(
        s,
        domain,
        k_view,
        view(&k_norm, s, [d as u32], [1])?,
        &mut k_tmp_mut,
        RmsOptions {
            mode: RmsMode::ZeroCentered,
            eps,
        },
    )?;
    let token_stride = (hkv * d) as i32;
    let head_stride = (capacity * d) as i32;
    let pos_stride = d as i32;
    let scatter_cfg = LaunchConfig {
        grid_dim: ((hkv * d / 256) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    let k_tmp_p = k_tmp.device_ptr(s).0;
    let k_cache_ref_p = k_cache_ref.device_ptr(s).0;
    let v_cache_ref_p = v_cache_ref.device_ptr(s).0;
    let v_buf_p = v_buf.device_ptr(s).0;
    unsafe {
        s.launch_builder(&rope_k)
            .arg(&k_tmp_p)
            .arg(&k_cache_ref_p)
            .arg(&meta_p)
            .arg(&axes_p)
            .arg(&token_stride)
            .arg(&head_stride)
            .arg(&pos_stride)
            .launch(scatter_cfg)?;
        s.launch_builder(&v_scatter)
            .arg(&v_buf_p)
            .arg(&v_cache_ref_p)
            .arg(&meta_p)
            .arg(&token_stride)
            .arg(&head_stride)
            .arg(&pos_stride)
            .launch(scatter_cfg)?;
    }
    let prep_kv_cfg = LaunchConfig {
        grid_dim: (hkv as u32, 1, 1),
        block_dim: (64, 1, 1),
        shared_mem_bytes: 0,
    };
    let k_buf_p = k_buf.device_ptr(s).0;
    let k_norm_p = k_norm.device_ptr(s).0;
    let run_prep_kv = |k_ptr: u64,
                       v_ptr: u64,
                       k_cache_ptr: u64,
                       v_cache_ptr: u64,
                       norm_ptr: u64,
                       axes_ptr: u64|
     -> Result<()> {
        unsafe {
            s.launch_builder(&prep_kv)
                .arg(&k_ptr)
                .arg(&v_ptr)
                .arg(&k_cache_ptr)
                .arg(&v_cache_ptr)
                .arg(&norm_ptr)
                .arg(&meta_p)
                .arg(&axes_ptr)
                .arg(&head_stride)
                .arg(&pos_stride)
                .arg(&head_stride)
                .arg(&pos_stride)
                .arg(&eps)
                .launch(prep_kv_cfg)?;
        }
        Ok(())
    };
    run_prep_kv(
        k_buf_p,
        v_buf_p,
        k_cache_fused.device_ptr(s).0,
        v_cache_fused.device_ptr(s).0,
        k_norm_p,
        axes_p,
    )?;
    let k_cache_ref_h = s.clone_dtoh(&k_cache_ref)?;
    let v_cache_ref_h = s.clone_dtoh(&v_cache_ref)?;
    let k_cache_fused_h = s.clone_dtoh(&k_cache_fused)?;
    let v_cache_fused_h = s.clone_dtoh(&v_cache_fused)?;
    let k_cache_diffs = bf_diffs(&k_cache_fused_h, &k_cache_ref_h);
    let v_cache_diffs = bf_diffs(&v_cache_fused_h, &v_cache_ref_h);
    ensure!(
        k_cache_diffs == 0 && v_cache_diffs == 0,
        "D256 kv prep fusion k_cache={k_cache_diffs} v_cache={v_cache_diffs}"
    );
    let k_cache_alt = s.clone_htod(&vec![sentinel; cache_len])?;
    let v_cache_alt = s.clone_htod(&vec![sentinel; cache_len])?;
    run_prep_kv(
        k_buf_p,
        v_buf_p,
        k_cache_alt.device_ptr(s).0,
        v_cache_alt.device_ptr(s).0,
        k_norm_p,
        axes_alt.device_ptr(s).0,
    )?;
    let k_cache_alt_h = s.clone_dtoh(&k_cache_alt)?;
    ensure!(
        bf_diffs(&k_cache_alt_h, &k_cache_fused_h) > 0,
        "D256 kv prep axes control did not change k_cache"
    );
    let k_norm_alt_vals: Vec<bf16> = (0..d)
        .map(|i| bf16::from_f32(((i * 31 % 59) as f32 - 29.0) / 16.0))
        .collect();
    let k_norm_alt = s.clone_htod(&k_norm_alt_vals)?;
    let k_cache_norm_ctrl = s.clone_htod(&vec![sentinel; cache_len])?;
    let v_cache_norm_ctrl = s.clone_htod(&vec![sentinel; cache_len])?;
    run_prep_kv(
        k_buf_p,
        v_buf_p,
        k_cache_norm_ctrl.device_ptr(s).0,
        v_cache_norm_ctrl.device_ptr(s).0,
        k_norm_alt.device_ptr(s).0,
        axes_p,
    )?;
    let k_cache_norm_ctrl_h = s.clone_dtoh(&k_cache_norm_ctrl)?;
    ensure!(
        bf_diffs(&k_cache_norm_ctrl_h, &k_cache_fused_h) > 0,
        "D256 kv prep norm weight control did not change k_cache"
    );
    let mut k_swap_vals = vec![bf16::from_bits(0); hkv * d];
    let mut v_swap_vals = vec![bf16::from_bits(0); hkv * d];
    for head in 0..hkv {
        let src = ((head + 1) % hkv) * d;
        k_swap_vals[head * d..(head + 1) * d].copy_from_slice(&k_vals[src..src + d]);
        v_swap_vals[head * d..(head + 1) * d].copy_from_slice(&v_vals[src..src + d]);
    }
    let k_swap = s.clone_htod(&k_swap_vals)?;
    let v_swap = s.clone_htod(&v_swap_vals)?;
    let k_cache_swap = s.clone_htod(&vec![sentinel; cache_len])?;
    let v_cache_swap = s.clone_htod(&vec![sentinel; cache_len])?;
    run_prep_kv(
        k_swap.device_ptr(s).0,
        v_swap.device_ptr(s).0,
        k_cache_swap.device_ptr(s).0,
        v_cache_swap.device_ptr(s).0,
        k_norm_p,
        axes_p,
    )?;
    let k_cache_swap_h = s.clone_dtoh(&k_cache_swap)?;
    let v_cache_swap_h = s.clone_dtoh(&v_cache_swap)?;
    let head_control =
        bf_diffs(&k_cache_swap_h, &k_cache_fused_h) + bf_diffs(&v_cache_swap_h, &v_cache_fused_h);
    ensure!(
        head_control > 0,
        "D256 kv prep head swap control escaped control={head_control}"
    );

    let pmax = 2usize;
    let chunk = 32i32;
    let entries = hq * pmax;
    let p_max_vals: Vec<f32> = (0..entries)
        .map(|i| ((i * 13 % 17) as f32) / 8.0 - 1.0)
        .collect();
    let p_sum_vals: Vec<f32> = (0..entries)
        .map(|i| 0.5 + ((i * 7 % 19) as f32) / 16.0)
        .collect();
    let p_out_vals: Vec<f32> = (0..entries * d)
        .map(|i| ((i * 29 % 251) as f32 - 125.0) / 100.0)
        .collect();
    let gate_vals: Vec<bf16> = (0..hq * d)
        .map(|i| bf16::from_f32(((i * 31 % 127) as f32 - 63.0) / 16.0))
        .collect();
    let p_max_buf = s.clone_htod(&p_max_vals)?;
    let p_sum_buf = s.clone_htod(&p_sum_vals)?;
    let p_out_buf = s.clone_htod(&p_out_vals)?;
    let gate_buf = s.clone_htod(&gate_vals)?;
    let out_ref = s.alloc_zeros::<bf16>(hq * d)?;
    let out_fused = s.alloc_zeros::<bf16>(hq * d)?;
    let p_max_p = p_max_buf.device_ptr(s).0;
    let p_sum_p = p_sum_buf.device_ptr(s).0;
    let p_out_p = p_out_buf.device_ptr(s).0;
    let out_ref_p = out_ref.device_ptr(s).0;
    let out_fused_p = out_fused.device_ptr(s).0;
    let gate_buf_p = gate_buf.device_ptr(s).0;
    let o_tok_stride = (hq * d) as i32;
    let pmax_i = pmax as i32;
    let seg_rows_i = 1i32;
    let row_base_i = 0i32;
    let p2_smem = (2 * pmax + 256) as u32 * 4;
    let phase2_cfg = LaunchConfig {
        grid_dim: (hq as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: p2_smem,
    };
    unsafe {
        s.launch_builder(&phase2)
            .arg(&p_max_p)
            .arg(&p_sum_p)
            .arg(&p_out_p)
            .arg(&out_ref_p)
            .arg(&meta_p)
            .arg(&o_tok_stride)
            .arg(&chunk)
            .arg(&pmax_i)
            .arg(&seg_rows_i)
            .arg(&row_base_i)
            .launch(phase2_cfg)?;
    }
    let out_raw_h = s.clone_dtoh(&out_ref)?;
    let out_ref_view = view(
        &out_ref,
        s,
        [1, hq as u32, d as u32],
        [(hq * d) as u64, d as u64, 1],
    )?;
    let gate_view = view(
        &gate_buf,
        s,
        [1, hq as u32, d as u32],
        [(hq * d) as u64, d as u64, 1],
    )?;
    common.gate.sigmoid_mul(
        s,
        domain,
        out_ref_view,
        gate_view,
        &mut TensorMut(out_ref_view),
    )?;
    let out_ref_h = s.clone_dtoh(&out_ref)?;
    let gate_stride = o_tok_stride;
    unsafe {
        s.launch_builder(&phase2_gate)
            .arg(&p_max_p)
            .arg(&p_sum_p)
            .arg(&p_out_p)
            .arg(&out_fused_p)
            .arg(&meta_p)
            .arg(&o_tok_stride)
            .arg(&chunk)
            .arg(&pmax_i)
            .arg(&seg_rows_i)
            .arg(&row_base_i)
            .arg(&gate_buf_p)
            .arg(&gate_stride)
            .launch(phase2_cfg)?;
    }
    let out_fused_h = s.clone_dtoh(&out_fused)?;
    let p2_diffs = bf_diffs(&out_fused_h, &out_ref_h);
    let gate_control = bf_diffs(&out_fused_h, &out_raw_h);
    ensure!(
        p2_diffs == 0 && gate_control > 0,
        "D256 phase2 gate fusion diffs={p2_diffs} gate_control={gate_control}"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an exclusive CUDA GPU window"]
fn d256_c5_fusion_guard_traps_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window required")?;
    if let Ok(mode) = std::env::var("FF_D256_C5_GUARD") {
        return d256_c5_guard_child(&mode);
    }
    for mode in [
        "q-null",
        "q-align",
        "q-grid",
        "kv-null",
        "kv-align",
        "kv-grid",
        "p2-null",
        "p2-stride",
        "p2-grid",
    ] {
        let status = std::process::Command::new(std::env::current_exe()?)
            .args([
                "d256_c5_fusion_guard_traps_gpu",
                "--ignored",
                "--test-threads=1",
                "--nocapture",
            ])
            .env(crate::test_support::GPU_WINDOW, "granted")
            .env("FF_D256_C5_GUARD", mode)
            .status()?;
        ensure!(
            status.code() == Some(3),
            "D256 C5 guard {mode} child exit {:?} != 3",
            status.code()
        );
        println!("PASS D256_C5_GUARD mode={mode} child_exit=3");
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an exclusive CUDA GPU window"]
fn d256_fused_phase2_gate_large_smem_gpu() -> Result<()> {
    use crate::backend::gpu::ops::common::CommonOpsRef;
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    if crate::backend::gpu::cubin::capability(&device.ctx)? < 80 {
        return Ok(());
    }
    let s = &device.stream;
    let spec = FullAttentionSpec::q38();
    let hq = spec.hq as usize;
    let hkv = spec.hkv as usize;
    let d = D as usize;
    let gqa = hq / hkv;
    let capacity = 196_608u32;
    let key_chunk = 32u32;
    let limits = AttentionLimits {
        max_rows: 1,
        capacity,
        key_chunk,
        causal: 1,
    };
    let expected_parts = capacity.div_ceil(key_chunk) as usize;
    let expected_smem = u32::try_from((2 * expected_parts + PHASE2_THREADS as usize) * 4)?;
    ensure!(
        expected_smem > 48 * 1024,
        "test requires phase2 shared memory above 48 KiB, got {expected_smem}"
    );
    let q_gate_buf = s.alloc_zeros::<bf16>(hq * 2 * d)?;
    let k_buf = s.alloc_zeros::<bf16>(hkv * d)?;
    let v_buf = s.alloc_zeros::<bf16>(hkv * d)?;
    let q_buf = s.alloc_zeros::<bf16>(hq * d)?;
    let gate_vals: Vec<bf16> = (0..hq * d)
        .map(|i| bf16::from_f32(((i * 31 % 127) as f32 - 63.0) / 16.0))
        .collect();
    let gate_buf = s.clone_htod(&gate_vals)?;
    let out_ref = s.alloc_zeros::<bf16>(hq * d)?;
    let out_fused = s.alloc_zeros::<bf16>(hq * d)?;
    let q_norm_buf = s.alloc_zeros::<bf16>(d)?;
    let k_norm_buf = s.alloc_zeros::<bf16>(d)?;
    let mask_buf = s.alloc_zeros::<u64>(64)?;
    let axes = s.clone_htod(&[0i32, 0, 0])?;
    let meta = s.clone_htod(&[0i32, 1, 1, capacity as i32, 1, 0, 0, 0])?;
    let kv_head_stride = capacity as usize * d;
    let kv_len = hkv * kv_head_stride;
    let k_cache_buf = s.alloc_zeros::<bf16>(kv_len)?;
    let v_cache_buf = s.alloc_zeros::<bf16>(kv_len)?;
    let bindings = AttentionBindings {
        compact: None,
        q_gate: view(
            &q_gate_buf,
            s,
            [1, hq as u32, (2 * d) as u32],
            [(hq * 2 * d) as u64, (2 * d) as u64, 1],
        )?,
        k: view(
            &k_buf,
            s,
            [1, hkv as u32, d as u32],
            [(hkv * d) as u64, d as u64, 1],
        )?,
        v: view(
            &v_buf,
            s,
            [1, hkv as u32, d as u32],
            [(hkv * d) as u64, d as u64, 1],
        )?,
        q: TensorMut(view(
            &q_buf,
            s,
            [1, hq as u32, d as u32],
            [(hq * d) as u64, d as u64, 1],
        )?),
        gate: Some(TensorMut(view(
            &gate_buf,
            s,
            [1, hq as u32, d as u32],
            [(hq * d) as u64, d as u64, 1],
        )?)),
        norm_mode: RmsMode::ZeroCentered,
        core_out: TensorMut(view(
            &out_fused,
            s,
            [1, hq as u32, d as u32],
            [(hq * d) as u64, d as u64, 1],
        )?),
        k_cache: TensorMut(view(
            &k_cache_buf,
            s,
            [hkv as u32, capacity, d as u32],
            [kv_head_stride as u64, d as u64, 1],
        )?),
        v_cache: TensorMut(view(
            &v_cache_buf,
            s,
            [hkv as u32, capacity, d as u32],
            [kv_head_stride as u64, d as u64, 1],
        )?),
        q_norm: view(&q_norm_buf, s, [d as u32], [1])?,
        k_norm: view(&k_norm_buf, s, [d as u32], [1])?,
        causal_mask: view(&mask_buf, s, [64], [1])?,
        positions: PositionBindings::Axes(view(&axes, s, [1, 3], [3, 1])?),
    };
    let common = CommonOpsRef::new(&device.ctx)?;
    let plan = FullAttentionOps::prepare(&device.ctx, &spec, limits, bindings, common.clone())?;
    device.finish_upload()?;
    ensure!(
        plan.fused_decode_gated(),
        "large-smem test plan did not select the fused decode gate"
    );
    ensure!(
        plan.max_parts() as usize == expected_parts,
        "large-smem test max_parts={} expected={expected_parts}",
        plan.max_parts()
    );
    ensure!(
        plan.phase2_smem_bytes() == expected_smem && expected_smem > 48 * 1024,
        "large-smem test phase2_smem={} expected={expected_smem}",
        plan.phase2_smem_bytes()
    );
    let e = hq * expected_parts;
    let mut p_max_vals = vec![0.0f32; e];
    let mut p_sum_vals = vec![0.0f32; e];
    let mut p_out = s.alloc_zeros::<f32>(e * d)?;
    let mut row_vals = vec![0.0f32; d];
    for qh in 0..hq {
        let base = (qh / gqa) * expected_parts * gqa + (qh % gqa);
        p_max_vals[base] = 0.5 + qh as f32 * 0.0625;
        p_sum_vals[base] = 2.0 + qh as f32 * 0.125;
        for (i, value) in row_vals.iter_mut().enumerate() {
            *value = (((qh * d + i) * 29 % 251) as f32 - 125.0) / 64.0;
        }
        s.memcpy_htod(&row_vals, &mut p_out.slice_mut(base * d..base * d + d))?;
    }
    let p_max_buf = s.clone_htod(&p_max_vals)?;
    let p_sum_buf = s.clone_htod(&p_sum_vals)?;
    let p_max_p = p_max_buf.device_ptr(s).0;
    let p_sum_p = p_sum_buf.device_ptr(s).0;
    let p_out_p = p_out.device_ptr(s).0;
    let out_ref_p = out_ref.device_ptr(s).0;
    let out_fused_p = out_fused.device_ptr(s).0;
    let meta_p = meta.device_ptr(s).0;
    let gate_p = gate_buf.device_ptr(s).0;
    let o_tok_stride = (hq * d) as i32;
    let key_chunk_i = key_chunk as i32;
    let pmax_i = plan.max_parts() as i32;
    let seg_rows_i = 1i32;
    let row_base_i = 0i32;
    let phase2_cfg = LaunchConfig {
        grid_dim: (hq as u32, 1, 1),
        block_dim: (PHASE2_THREADS, 1, 1),
        shared_mem_bytes: plan.phase2_smem_bytes(),
    };
    unsafe {
        s.launch_builder(&plan.kernels.phase2)
            .arg(&p_max_p)
            .arg(&p_sum_p)
            .arg(&p_out_p)
            .arg(&out_ref_p)
            .arg(&meta_p)
            .arg(&o_tok_stride)
            .arg(&key_chunk_i)
            .arg(&pmax_i)
            .arg(&seg_rows_i)
            .arg(&row_base_i)
            .launch(phase2_cfg)?;
    }
    s.synchronize()?;
    let out_raw = s.clone_dtoh(&out_ref)?;
    let out_ref_view = view(
        &out_ref,
        s,
        [1, hq as u32, d as u32],
        [(hq * d) as u64, d as u64, 1],
    )?;
    let gate_view = view(
        &gate_buf,
        s,
        [1, hq as u32, d as u32],
        [(hq * d) as u64, d as u64, 1],
    )?;
    let domain = RowDomain {
        meta: crate::backend::gpu::contracts::SeqRef { ptr: meta_p },
        row_base: 0,
        row_capacity: 1,
    };
    common.gate.sigmoid_mul(
        s,
        domain,
        out_ref_view,
        gate_view,
        &mut TensorMut(out_ref_view),
    )?;
    s.synchronize()?;
    let out_ref_h = s.clone_dtoh(&out_ref)?;
    let gate_stride = o_tok_stride;
    unsafe {
        s.launch_builder(&plan.kernels.phase2_gate)
            .arg(&p_max_p)
            .arg(&p_sum_p)
            .arg(&p_out_p)
            .arg(&out_fused_p)
            .arg(&meta_p)
            .arg(&o_tok_stride)
            .arg(&key_chunk_i)
            .arg(&pmax_i)
            .arg(&seg_rows_i)
            .arg(&row_base_i)
            .arg(&gate_p)
            .arg(&gate_stride)
            .launch(phase2_cfg)
            .with_context(|| {
                format!(
                    "large-smem fused phase2_gate launch smem={} B",
                    plan.phase2_smem_bytes()
                )
            })?;
    }
    s.synchronize()?;
    let out_fused_h = s.clone_dtoh(&out_fused)?;
    let bit_diffs = |a: &[bf16], b: &[bf16]| -> usize {
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count()
    };
    let diffs = bit_diffs(&out_fused_h, &out_ref_h);
    let control = bit_diffs(&out_fused_h, &out_raw);
    ensure!(
        diffs == 0 && control > 0,
        "large-smem phase2 gate fusion diffs={diffs} ungated_control={control}"
    );
    println!(
        "PASS D256_PHASE2_GATE_LARGE_SMEM phase2_smem={} max_parts={} bit_diffs=0 ungated_control={control}",
        plan.phase2_smem_bytes(),
        plan.max_parts()
    );
    Ok(())
}
