//! DiffusionGemma per-operation GPU gates against definition fixtures
//! (FF_DIFFUSION_FIXTURES): canvas sampler ops from kernels/sampling/sample.cu.
use crate::backend::gpu::Device;
use crate::backend::gpu::{DevicePtr, PushKernelArg};
use anyhow::{Context, Result, ensure};
use half::bf16;
use safetensors::SafeTensors;
use std::collections::BTreeMap;

enum Value {
    F32(Vec<f32>),
    I64(Vec<i64>),
}

// Fixture tap names carry their layer (layer_05_hidden_bf16,
// step48_layer05_router_ids); every tap index is derived from the name.
fn fixture_layer(name: &str) -> Result<usize> {
    let core = name
        .strip_prefix("layer_")
        .or_else(|| name.strip_prefix("step48_layer"))
        .with_context(|| format!("{name}: no layer_ prefix"))?;
    let digits = core
        .strip_suffix("_hidden_bf16")
        .or_else(|| core.strip_suffix("_router_ids"))
        .unwrap_or(core);
    digits
        .parse::<usize>()
        .with_context(|| format!("{name}: layer field is not a number"))
}

fn bf16_cosine_max(g: &[bf16], w: &[bf16]) -> (f64, f64) {
    let (mut dot, mut a, mut b, mut worst) = (0f64, 0f64, 0f64, 0f64);
    for (g, w) in g.iter().zip(w) {
        let (g, w) = (f64::from(g.to_f32()), f64::from(w.to_f32()));
        dot += g * w;
        a += g * g;
        b += w * w;
        worst = worst.max((g - w).abs());
    }
    (dot / (a.sqrt() * b.sqrt()), worst)
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
type MoeLayer0 = (
    BTreeMap<String, Vec<bf16>>,
    BTreeMap<String, Vec<i64>>,
    BTreeMap<String, Vec<f32>>,
);

#[cfg(any(feature = "cuda", feature = "rocm"))]
fn load_moe_layer0() -> Result<MoeLayer0> {
    let dir = std::path::PathBuf::from(
        std::env::var_os("FF_DIFFUSION_FIXTURES").context("FF_DIFFUSION_FIXTURES missing")?,
    );
    let bytes = std::fs::read(dir.join("moe_block_layer0.safetensors"))?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    let (mut bf, mut i64map, mut f32map) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
    for (name, v) in tensors.iter() {
        match v.dtype() {
            safetensors::Dtype::BF16 => {
                bf.insert(
                    name.to_owned(),
                    v.data()
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|b| bf16::from_le_bytes(*b))
                        .collect(),
                );
            }
            safetensors::Dtype::I64 => {
                i64map.insert(
                    name.to_owned(),
                    crate::test_support::read_i64(&tensors, name)?,
                );
            }
            safetensors::Dtype::F32 => {
                f32map.insert(
                    name.to_owned(),
                    crate::test_support::read_f32(&tensors, name)?,
                );
            }
            other => anyhow::bail!("{name}: unsupported dtype {other:?}"),
        }
    }
    Ok((bf, i64map, f32map))
}

fn load(path: &std::path::Path) -> Result<BTreeMap<String, Value>> {
    let bytes = std::fs::read(path)?;
    let tensors = SafeTensors::deserialize(&bytes)?;
    tensors
        .iter()
        .map(|(name, view)| {
            let value = match view.dtype() {
                safetensors::Dtype::F32 => Value::F32(
                    view.data()
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c))
                        .collect(),
                ),
                safetensors::Dtype::I64 => Value::I64(
                    view.data()
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|c| i64::from_le_bytes(*c))
                        .collect(),
                ),
                other => anyhow::bail!("{name} has unsupported dtype {other:?}"),
            };
            Ok((name.to_owned(), value))
        })
        .collect()
}

fn f32s<'a>(map: &'a BTreeMap<String, Value>, name: &str) -> Result<&'a [f32]> {
    match map.get(name) {
        Some(Value::F32(v)) => Ok(v),
        _ => anyhow::bail!("fixture tensor {name} missing or not F32"),
    }
}

fn i64s<'a>(map: &'a BTreeMap<String, Value>, name: &str) -> Result<&'a [i64]> {
    match map.get(name) {
        Some(Value::I64(v)) => Ok(v),
        _ => anyhow::bail!("fixture tensor {name} missing or not I64"),
    }
}

#[test]
#[ignore = "requires coordinator-granted GPU window; FF_Q38_GPU_WINDOW=granted"]
fn diffusion_sampler_ops_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let dir = std::path::PathBuf::from(
        std::env::var_os("FF_DIFFUSION_FIXTURES").context("FF_DIFFUSION_FIXTURES missing")?,
    );
    let fx = load(&dir.join("sampler_ops.safetensors"))?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let sample = crate::backend::gpu::cubin::module(&device.ctx, "sample")?;
    let temperature = sample.load_function("temperature_scale_f32")?;
    let entropy = sample.load_function("row_entropy_f32")?;
    let accept = sample.load_function("entropy_bound_accept")?;
    let philox = sample.load_function("philox_uniform_ids")?;
    let normal_f32 = sample.load_function("philox_normal_f32")?;
    let normal_bf16 = sample.load_function("philox_normal_bf16")?;
    let categorical = sample.load_function("categorical_sample_rows")?;
    let stop = sample.load_function("canvas_stability_stop")?;
    let argmax = sample.load_function("argmax_rows_f32")?;

    let rows = 256usize;
    let raw = f32s(&fx, "raw_logits")?;
    let processed48 = f32s(&fx, "processed_step48")?;
    let t48 = f32s(&fx, "t_step48")?[0];

    // Temperature: FP32 division is IEEE-exact; require bit equality.
    let d_raw = s.clone_htod(raw)?;
    let d_out = s.clone_htod(&vec![f32::NAN; raw.len()])?;
    unsafe {
        s.launch_builder(&temperature)
            .arg(&d_raw)
            .arg(&d_out)
            .arg(&(raw.len() as i64))
            .arg(&t48)
            .launch(crate::backend::gpu::ops::common::flat(raw.len()))?;
    }
    let got = s.clone_dtoh(&d_out)?;
    let differing = got
        .iter()
        .zip(processed48)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    ensure!(
        differing == 0,
        "temperature scale differs on {differing} elements (FP32 division must be exact)"
    );

    // Entropy at the production 262144 vocab.
    let prows = 8usize;
    let pvocab = 262_144usize;
    let prod = f32s(&fx, "prod_logits")?;
    let d_prod = s.clone_htod(prod)?;
    let d_pent = s.clone_htod(&vec![f32::NAN; prows])?;
    unsafe {
        s.launch_builder(&entropy)
            .arg(&d_prod)
            .arg(&d_pent)
            .arg(&(prows as i32))
            .arg(&(pvocab as i64))
            .arg(&1024i32)
            .launch(crate::backend::gpu::ops::common::grid(prows, 1024u32))?;
    }
    let got = s.clone_dtoh(&d_pent)?;
    ensure!(
        got.iter().all(|v| v.is_finite()),
        "entropy produced non-finite values"
    );
    let want = f32s(&fx, "entropy_prod_f32")?;
    let worst_prod = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs() / b.abs().max(1e-6))
        .fold(0f32, f32::max);
    ensure!(
        worst_prod <= 1e-5,
        "production entropy drift: worst relative {worst_prod}"
    );

    // Entropy-bound acceptance on both stages: exact mask equality.
    for (source, want_name) in [
        ("entropy_step48_f32", "accept_mask"),
        ("entropy_confident_stage_f32", "accept_mask_confident_stage"),
    ] {
        let ent = f32s(&fx, source)?;
        let want = f32s(&fx, want_name)?;
        let d_ent = s.clone_htod(ent)?;
        let d_mask = s.clone_htod(&vec![0u8; rows])?;
        unsafe {
            s.launch_builder(&accept)
                .arg(&d_ent)
                .arg(&d_mask)
                .arg(&(rows as i32))
                .arg(&0.1f32)
                .launch(crate::backend::gpu::ops::common::grid(1, rows as u32))?;
        }
        let got: Vec<u8> = s.clone_dtoh(&d_mask)?;
        let want_bits: Vec<u8> = want.iter().map(|v| (*v != 0.0) as u8).collect();
        let differing = got.iter().zip(&want_bits).filter(|(a, b)| a != b).count();
        ensure!(
            differing == 0,
            "acceptance mask differs on {differing} positions ({want_name})"
        );
    }

    // Argmax canvas at production vocab: exact ids.
    {
        let want = i64s(&fx, "argmax_prod")?;
        let d_ids = s.clone_htod(&vec![-1i32; prows])?;
        unsafe {
            s.launch_builder(&argmax)
                .arg(&d_prod)
                .arg(&d_ids)
                .arg(&(prows as i32))
                .arg(&(pvocab as i64))
                .arg(&1024i32)
                .launch(crate::backend::gpu::ops::common::grid(prows, 1024u32))?;
        }
        let got = s.clone_dtoh(&d_ids)?;
        let differing = got
            .iter()
            .zip(want)
            .filter(|(a, b)| **a as i64 != **b)
            .count();
        ensure!(
            differing == 0,
            "argmax differs on {differing} rows (argmax_prod)"
        );
    }

    // Stopping: three boolean cases.
    let conf_ent = f32s(&fx, "confident_entropy_f32")?;
    let diff_ent = f32s(&fx, "diffident_entropy_f32")?;
    let cur48: Vec<i32> = i64s(&fx, "argmax_step48")?
        .iter()
        .map(|v| *v as i32)
        .collect();
    let d_prev = s.clone_htod(&cur48)?;
    let d_cur = s.clone_htod(&cur48)?;
    let d_stop = s.clone_htod(&[0u8; 1])?;
    let run_stop = |cur: &crate::backend::gpu::CudaSlice<i32>,
                    ent: &crate::backend::gpu::CudaSlice<f32>| {
        unsafe {
            s.launch_builder(&stop)
                .arg(&d_prev)
                .arg(cur)
                .arg(ent)
                .arg(&d_stop)
                .arg(&(rows as i32))
                .arg(&0.005f32)
                .launch(crate::backend::gpu::ops::common::grid(1, 256u32))?;
        }
        Ok::<(), anyhow::Error>(())
    };
    let d_conf = s.clone_htod(conf_ent)?;
    let d_diff = s.clone_htod(diff_ent)?;
    run_stop(&d_cur, &d_conf)?;
    ensure!(s.clone_dtoh(&d_stop)?[0] == 1, "stable+confident must stop");
    run_stop(&d_cur, &d_diff)?;
    ensure!(
        s.clone_dtoh(&d_stop)?[0] == 0,
        "stable+diffident must not stop"
    );
    s.synchronize()?;
    // Temperature scaling preserves argmax, so genuine instability is
    // synthesized: one position of the current canvas differs.
    let mut cur_flip = cur48.clone();
    cur_flip[0] = cur_flip[0].wrapping_add(1);
    let d_flip = s.clone_htod(&cur_flip)?;
    run_stop(&d_flip, &d_conf)?;
    ensure!(
        s.clone_dtoh(&d_stop)?[0] == 0,
        "unstable+confident must not stop"
    );

    // Philox: self-determinism and uniformity over a 1024-bucket vocab.
    let draws = 1_048_576i64;
    let buckets = 1024i32;
    let d_draws = s.clone_htod(&vec![-1i32; draws as usize])?;
    unsafe {
        s.launch_builder(&philox)
            .arg(&7u64)
            .arg(&3u64)
            .arg(&d_draws)
            .arg(&draws)
            .arg(&buckets)
            .launch(crate::backend::gpu::ops::common::flat((draws / 4) as usize))?;
    }
    let first = s.clone_dtoh(&d_draws)?;
    unsafe {
        s.launch_builder(&philox)
            .arg(&7u64)
            .arg(&3u64)
            .arg(&d_draws)
            .arg(&draws)
            .arg(&buckets)
            .launch(crate::backend::gpu::ops::common::flat((draws / 4) as usize))?;
    }
    let second = s.clone_dtoh(&d_draws)?;
    ensure!(
        first.iter().zip(&second).filter(|(a, b)| a != b).count() == 0,
        "philox must repeat identically under the same seed"
    );
    let mut counts = vec![0i64; buckets as usize];
    for v in &first {
        counts[*v as usize] += 1;
    }
    let expected = draws as f64 / buckets as f64;
    let sigma = (expected * (1.0 - 1.0 / buckets as f64)).sqrt();
    let worst_bucket = counts
        .iter()
        .map(|c| ((c - expected as i64) as f64).abs())
        .fold(0f64, f64::max);
    ensure!(
        worst_bucket <= 4.0 * sigma,
        "philox uniformity: worst bucket deviation {worst_bucket} exceeds 4 sigma ({})",
        4.0 * sigma
    );
    // Boundary control: a word within 2^7 of 2^32 maps below vocab under the
    // integer multiply-high form (the float form rounds to 1.0 -> id vocab).
    let boundary_word = 4294967210u64;
    let mapped = ((boundary_word * 1024) >> 32) as i32;
    ensure!(
        (0..buckets).contains(&mapped),
        "philox boundary word maps outside the vocab: {mapped}"
    );

    // Philox normal draws (bounds fixed here before the test first ran). N = 2^20 + 3 draws, so the last launch thread
    // writes a partial group: |mean| <= 5 / sqrt(N), |variance - 1| <= 5 sqrt(2 / N), same seed and stream repeat
    // exactly, a different seed shares at most 0.01% of the values, nothing is written past N, and the BF16 draw is
    // the round-to-nearest of the F32 draw.
    let n = draws as usize + 3;
    let guard = 8usize;
    let sentinel = -777.0f32;
    let launch_normal = |seed: u64| -> Result<Vec<f32>> {
        let out = s.clone_htod(&vec![sentinel; n + guard])?;
        unsafe {
            s.launch_builder(&normal_f32)
                .arg(&seed)
                .arg(&3u64)
                .arg(&out)
                .arg(&(n as i64))
                .launch(crate::backend::gpu::ops::common::flat(n.div_ceil(4)))?;
        }
        let values = s.clone_dtoh(&out)?;
        Ok(values)
    };
    let draw_a = launch_normal(7)?;
    let draw_b = launch_normal(7)?;
    ensure!(
        draw_a == draw_b,
        "philox_normal_f32 must repeat identically under the same seed and stream"
    );
    ensure!(
        draw_a[n..].iter().all(|v| *v == sentinel),
        "philox_normal_f32 wrote past its count"
    );
    ensure!(
        draw_a[..n].iter().all(|v| v.is_finite()),
        "philox_normal_f32 produced a non-finite value"
    );
    let mean = draw_a[..n].iter().map(|v| f64::from(*v)).sum::<f64>() / n as f64;
    let variance = draw_a[..n]
        .iter()
        .map(|v| (f64::from(*v) - mean).powi(2))
        .sum::<f64>()
        / n as f64;
    let mean_bound = 5.0 / (n as f64).sqrt();
    let variance_bound = 5.0 * (2.0 / n as f64).sqrt();
    ensure!(
        mean.abs() <= mean_bound && (variance - 1.0).abs() <= variance_bound,
        "philox_normal_f32 moments: mean {mean} (bound {mean_bound}), variance {variance} (bound {variance_bound})"
    );
    let other = launch_normal(8)?;
    let shared = draw_a[..n]
        .iter()
        .zip(&other[..n])
        .filter(|(a, b)| a == b)
        .count();
    ensure!(
        (shared as f64) <= 1e-4 * n as f64,
        "philox_normal_f32 seeds 7 and 8 share {shared} of {n} values"
    );
    let out_bf16 = s.clone_htod(&vec![bf16::from_f32(sentinel); n + guard])?;
    unsafe {
        s.launch_builder(&normal_bf16)
            .arg(&7u64)
            .arg(&3u64)
            .arg(&out_bf16)
            .arg(&(n as i64))
            .launch(crate::backend::gpu::ops::common::flat(n.div_ceil(4)))?;
    }
    let draw_bf16 = s.clone_dtoh(&out_bf16)?;
    ensure!(
        draw_bf16[..n]
            .iter()
            .zip(&draw_a[..n])
            .all(|(b, f)| b.to_bits() == bf16::from_f32(*f).to_bits()),
        "philox_normal_bf16 differs from the round-to-nearest of philox_normal_f32"
    );
    ensure!(
        draw_bf16[n..]
            .iter()
            .all(|v| *v == bf16::from_f32(sentinel)),
        "philox_normal_bf16 wrote past its count"
    );
    println!(
        "PHILOX_NORMAL PASS n={n} mean={mean:.6} (bound {mean_bound:.6}) variance={variance:.6} (bound {variance_bound:.6}) shared_with_other_seed={shared} bf16_equals_rn_f32=true no_overrun=true"
    );

    // Categorical: peaked rows (0.999 mass on one id) must sample the argmax
    // for at least 99.5% of rows, and repeat identically.
    let srows = 512usize;
    let svocab = 1024usize;
    let mut probs = vec![0.001f32 / (svocab - 1) as f32; srows * svocab];
    let mut peak = vec![];
    for r in 0..srows {
        let at = (r * 37 + 11) % svocab;
        probs[r * svocab + at] = 0.999f32;
        peak.push(at as i32);
    }
    let d_probs = s.clone_htod(&probs)?;
    let d_pick = s.clone_htod(&vec![-1i32; srows])?;
    let mut d_categorical_history = s.alloc_zeros::<i32>(svocab)?;
    let d_counter_zero = s.clone_htod(&[0u64])?;
    unsafe {
        s.launch_builder(&categorical)
            .arg(&d_probs)
            .arg(&d_pick)
            .arg(&(srows as i32))
            .arg(&(svocab as i64))
            .arg(&1234u64)
            .arg(&9u64)
            .arg(&d_counter_zero)
            .arg(&256i32)
            .arg(&mut d_categorical_history)
            .arg(&0i32)
            .launch(crate::backend::gpu::ops::common::grid(srows, 256u32))?;
    }
    let picks = s.clone_dtoh(&d_pick)?;
    let hits = picks.iter().zip(&peak).filter(|(a, b)| a == b).count();
    ensure!(
        hits * 200 >= srows * 199,
        "categorical peaked rows: {hits}/{srows} sampled the 0.999-mass id"
    );
    let d_pick2 = s.clone_htod(&vec![-1i32; srows])?;
    unsafe {
        s.launch_builder(&categorical)
            .arg(&d_probs)
            .arg(&d_pick2)
            .arg(&(srows as i32))
            .arg(&(svocab as i64))
            .arg(&1234u64)
            .arg(&9u64)
            .arg(&d_counter_zero)
            .arg(&256i32)
            .arg(&mut d_categorical_history)
            .arg(&0i32)
            .launch(crate::backend::gpu::ops::common::grid(srows, 256u32))?;
    }
    let repeat = s.clone_dtoh(&d_pick2)?;
    ensure!(
        picks.iter().zip(&repeat).filter(|(a, b)| a != b).count() == 0,
        "categorical must repeat identically under the same seed"
    );
    let mut gap_row = vec![f32::from_bits(0x3a7f_4090); svocab];
    gap_row[svocab - 1] = f32::from_bits(0x3b7f_4024);
    let d_gap = s.clone_htod(&gap_row)?;
    let d_gap_pick = s.clone_htod(&[-1i32])?;
    unsafe {
        s.launch_builder(&categorical)
            .arg(&d_gap)
            .arg(&d_gap_pick)
            .arg(&1i32)
            .arg(&(svocab as i64))
            .arg(&0u64)
            .arg(&38471471u64)
            .arg(&d_counter_zero)
            .arg(&256i32)
            .arg(&mut d_categorical_history)
            .arg(&0i32)
            .launch(crate::backend::gpu::ops::common::grid(1, 256u32))?;
    }
    let gap_pick = s.clone_dtoh(&d_gap_pick)?[0];
    ensure!(gap_pick == 1023, "categorical CDF gap token={gap_pick}");
    unsafe {
        s.launch_builder(&categorical)
            .arg(&d_gap)
            .arg(&d_gap_pick)
            .arg(&1i32)
            .arg(&(svocab as i64))
            .arg(&0u64)
            .arg(&38471471u64)
            .arg(&d_counter_zero)
            .arg(&1024i32)
            .arg(&mut d_categorical_history)
            .arg(&0i32)
            .launch(crate::backend::gpu::ops::common::grid(1, 1024u32))?;
    }
    let gap_pick_1024 = s.clone_dtoh(&d_gap_pick)?[0];
    ensure!(
        gap_pick_1024 == 1023,
        "categorical CDF gap (vt=1024) token={gap_pick_1024}"
    );
    let odd_vocab = 263usize;
    let odd_rows = 8usize;
    let mut odd_host = vec![0.0f32; 1 + odd_rows * odd_vocab];
    for r in 0..odd_rows {
        for c in 0..odd_vocab {
            if c % 5 != 0 && c < 200 {
                odd_host[1 + r * odd_vocab + c] = 0.05f32 + 0.01f32 * ((r + c) % 7) as f32;
            }
        }
    }
    let d_odd = s.clone_htod(&odd_host)?;
    for vt in [32u32, 1024u32] {
        let d_odd_out = s.clone_htod(&vec![-1i32; odd_rows])?;
        let d_odd_rep = s.clone_htod(&vec![-1i32; odd_rows])?;
        for out in [&d_odd_out, &d_odd_rep] {
            unsafe {
                s.launch_builder(&categorical)
                    .arg(&d_odd.slice(1..))
                    .arg(out)
                    .arg(&(odd_rows as i32))
                    .arg(&(odd_vocab as i64))
                    .arg(&99u64)
                    .arg(&3u64)
                    .arg(&d_counter_zero)
                    .arg(&(vt as i32))
                    .arg(&mut d_categorical_history)
                    .arg(&0i32)
                    .launch(crate::backend::gpu::ops::common::grid(odd_rows, vt))?;
            }
        }
        let picks_a = s.clone_dtoh(&d_odd_out)?;
        let picks_b = s.clone_dtoh(&d_odd_rep)?;
        ensure!(picks_a == picks_b, "categorical unaligned odd replay");
        for &pick in &picks_a {
            ensure!(
                (0..odd_vocab as i32).contains(&pick) && pick % 5 != 0 && pick < 200,
                "categorical unaligned odd/trailing-zero invalid pick={pick}"
            );
        }
    }
    println!("DIFFUSION_CDF_GAP PASS vocab=1024 seed=0 stream=38471471 token={gap_pick}");
    let _ = bf16::ZERO;
    println!(
        "DIFFUSION_SAMPLER temperature=bitexact entropy_rel={worst_prod} accept=exact argmax=exact philox_4sigma_ok categorical_hits={hits}/{srows}"
    );
    Ok(())
}

#[test]
#[ignore = "requires coordinator-granted GPU window; FF_Q38_GPU_WINDOW=granted"]
fn breeze_sampling_ops_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let sample = crate::backend::gpu::cubin::module(&device.ctx, "sample")?;
    let distribution = sample.load_function("distribution_rows_bf16")?;
    let categorical = sample.load_function("categorical_sample_rows")?;
    let sampling = crate::generate::sampling::Sampling::new(2.0, 3, 0.8, 1.0)?;
    let logits = [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let rows = 64usize;
    let vocab = logits.len();
    let host: Vec<bf16> = logits
        .iter()
        .cycle()
        .take(rows * vocab)
        .map(|value| bf16::from_f32(*value))
        .collect();
    let d_logits = s.clone_htod(&host)?;
    let d_probs = s.alloc_zeros::<f32>(rows * vocab)?;
    let mut d_history = s.alloc_zeros::<i32>(vocab)?;
    let d_counter_three = s.clone_htod(&[3u64])?;
    let run_distribution =
        |history: &crate::backend::gpu::CudaSlice<i32>, allow: i32, penalty: f32| -> Result<()> {
            unsafe {
                s.launch_builder(&distribution)
                    .arg(&d_logits)
                    .arg(&d_probs)
                    .arg(&(rows as i32))
                    .arg(&(vocab as i64))
                    .arg(&2.0f32)
                    .arg(&3i32)
                    .arg(&0.8f32)
                    .arg(history)
                    .arg(&penalty)
                    .arg(&6i32)
                    .arg(&6i32)
                    .arg(&allow)
                    .launch(crate::backend::gpu::ops::common::grid(rows, 256u32))?;
            }
            Ok(())
        };
    run_distribution(&d_history, -1, 1.0)?;
    let expected = sampling.probabilities(&logits, &[], (6, 6), None)?;
    let got = s.clone_dtoh(&d_probs)?;
    for row in got.chunks_exact(vocab) {
        for (actual, expected) in row.iter().zip(&expected) {
            ensure!(
                (actual - expected).abs() <= 1e-5,
                "distribution mismatch actual={actual} expected={expected}"
            );
        }
        ensure!(row[6] == 0.0 && row[4] == 0.0, "top-k/reserved mask");
    }
    run_distribution(&d_history, 6, 1.0)?;
    let allowed = s.clone_dtoh(&d_probs)?;
    ensure!(allowed[6] > 0.0, "reserved allow token");
    run_distribution(&d_history, -1, 1.0)?;
    let sample_with = |seed: u64| -> Result<Vec<i32>> {
        let out = s.alloc_zeros::<i32>(rows)?;
        let mut untracked = s.alloc_zeros::<i32>(vocab)?;
        unsafe {
            s.launch_builder(&categorical)
                .arg(&d_probs)
                .arg(&out)
                .arg(&(rows as i32))
                .arg(&(vocab as i64))
                .arg(&seed)
                .arg(&1u64)
                .arg(&d_counter_three)
                .arg(&256i32)
                .arg(&mut untracked)
                .arg(&0i32)
                .launch(crate::backend::gpu::ops::common::grid(rows, 256u32))?;
        }
        let values = s.clone_dtoh(&out)?;
        Ok(values)
    };
    let first = sample_with(7)?;
    let repeat = sample_with(7)?;
    ensure!(first == repeat, "same-seed categorical replay");
    let changed = sample_with(8)?;
    ensure!(
        first.iter().zip(&changed).filter(|(a, b)| a != b).count() > 0,
        "seed+1 control"
    );
    ensure!(
        first
            .iter()
            .all(|id| (0..vocab as i32).contains(id) && *id != 6 && *id != 4),
        "sampled masked token"
    );
    let tracked = s.alloc_zeros::<i32>(1)?;
    unsafe {
        s.launch_builder(&categorical)
            .arg(&d_probs)
            .arg(&tracked)
            .arg(&1i32)
            .arg(&(vocab as i64))
            .arg(&7u64)
            .arg(&1u64)
            .arg(&d_counter_three)
            .arg(&256i32)
            .arg(&mut d_history)
            .arg(&1i32)
            .launch(crate::backend::gpu::ops::common::grid(1, 256u32))?;
    }
    let tracked = s.clone_dtoh(&tracked)?[0];
    let history = s.clone_dtoh(&d_history)?;
    ensure!(
        history.iter().sum::<i32>() == 1 && history[tracked as usize] == 1,
        "tracked history pick={tracked} state={history:?}"
    );
    let penalized = crate::generate::sampling::Sampling::new(2.0, 3, 0.8, 1.1)?.probabilities(
        &logits,
        &[tracked as u32],
        (6, 6),
        None,
    )?;
    run_distribution(&d_history, -1, 1.1)?;
    let actual = s.clone_dtoh(&d_probs)?;
    let maximum = actual
        .iter()
        .zip(penalized.iter().cycle())
        .map(|(got, want)| (got - want).abs())
        .fold(0.0f32, f32::max);
    ensure!(maximum <= 1e-5, "repetition distribution max={maximum}");
    let detected = actual
        .iter()
        .zip(expected.iter().cycle())
        .map(|(got, want)| (got - want).abs())
        .fold(0.0f32, f32::max);
    ensure!(detected > 0.001, "omit-penalty GPU control max={detected}");
    let tie_logits = [
        4.0f32, 4.0, 4.0, 4.0, 3.0, 2.0, 1.0, 0.0, 6.0, -1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0,
    ];
    let d_tie_logits = s.clone_htod(
        &tie_logits
            .iter()
            .map(|value| bf16::from_f32(*value))
            .collect::<Vec<_>>(),
    )?;
    let d_tie_probs = s.alloc_zeros::<f32>(tie_logits.len())?;
    unsafe {
        s.launch_builder(&distribution)
            .arg(&d_tie_logits)
            .arg(&d_tie_probs)
            .arg(&1i32)
            .arg(&(tie_logits.len() as i64))
            .arg(&1.0f32)
            .arg(&2i32)
            .arg(&1.0f32)
            .arg(&d_history)
            .arg(&1.0f32)
            .arg(&14i32)
            .arg(&14i32)
            .arg(&15i32)
            .launch(crate::backend::gpu::ops::common::grid(1, 256u32))?;
    }
    let expected_tie = crate::generate::sampling::Sampling::new(1.0, 2, 1.0, 1.0)?.probabilities(
        &tie_logits,
        &[],
        (14, 14),
        Some(15),
    )?;
    let actual_tie = s.clone_dtoh(&d_tie_probs)?;
    let tie_maximum = actual_tie
        .iter()
        .zip(&expected_tie)
        .map(|(got, want)| (got - want).abs())
        .fold(0.0f32, f32::max);
    ensure!(tie_maximum <= 1e-5, "top-k tie max={tie_maximum}");
    ensure!(actual_tie[2] > 0.001, "exact-k GPU control");
    println!(
        "BREEZE_SAMPLER PASS rows=64 top_k=3 top_p=0.8 reserved=6 allow=6 same_seed=exact seed_plus_one=different repetition_max={maximum} omit_penalty={detected} tie_max={tie_maximum} exact_k_tie_probability={}",
        actual_tie[2]
    );
    Ok(())
}

fn ordered_bf16_bits(v: bf16) -> i32 {
    let mut b = v.to_bits();
    if b == 0x8000 {
        b = 0;
    }
    if (b & 0x8000) != 0 {
        -(b as i32 & 0x7fff)
    } else {
        b as i32
    }
}

fn bf16_ulp_diff(a: bf16, b: bf16) -> i32 {
    (ordered_bf16_bits(a) - ordered_bf16_bits(b)).abs()
}

#[test]
#[ignore = "requires coordinator-granted GPU window; FF_Q38_GPU_WINDOW=granted"]
fn fused_head_soft_sample_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let act = crate::backend::gpu::cubin::module(&device.ctx, "act")?;
    let sample = crate::backend::gpu::cubin::module(&device.ctx, "sample")?;
    let softcap_fn = act.load_function("softcap_cast_f32")?;
    let temp_fn = sample.load_function("temperature_scale_f32")?;
    let softmax_fn = sample.load_function("softmax_rows_dual")?;
    let entropy_fn = sample.load_function("row_entropy_f32")?;
    let argmax_fn = sample.load_function("argmax_rows_f32")?;
    let cat_fn = sample.load_function("categorical_sample_rows")?;
    let fused_p1 = sample.load_function("fused_head_stats_entropy_argmax")?;
    let fused_p2 = sample.load_function("fused_head_soft_sample_bf16")?;

    let cap = 30.0f32;
    let seed = 0x9e37_79b9_7f4a_7c15u64;
    let d_counter_zero = s.clone_htod(&[0u64])?;
    let mut min_cdf_margin = f64::INFINITY;
    let mut draw_count = 0usize;
    let mut worst_ent = 0.0f32;
    let mut worst_ulp = 0i32;

    for (tag, rows, vocab, offset, temps, streams) in [
        (
            "prod",
            4usize,
            262_144usize,
            0usize,
            &[0.15f32, 0.7f32, 1.3f32][..],
            &[0u64, 4u64, 96u64][..],
        ),
        (
            "unaligned_odd",
            3usize,
            263usize,
            1usize,
            &[0.5f32, 1.0f32][..],
            &[2u64, 18u64][..],
        ),
    ] {
        let mut head = vec![bf16::ZERO; offset + rows * vocab];
        for r in 0..rows {
            for c in 0..vocab {
                let phase = ((r * 997 + c * 37) % 251) as f32 / 251.0 - 0.5;
                let v = if r == 2 && tag == "prod" {
                    // Sparse-peaked row to exercise large dynamic range and zero tails.
                    if c == 12_345 {
                        42.0
                    } else if c == 200_003 {
                        41.5
                    } else {
                        -28.0 + phase
                    }
                } else if r == 1 && (c == 77 || c == vocab - 19) {
                    // Exact tie: lower index must win argmax.
                    45.0
                } else {
                    phase * 22.0 + ((c % 13) as f32 - 6.0) * 1.1
                };
                head[offset + r * vocab + c] = bf16::from_f32(v);
            }
        }
        let d_head = s.clone_htod(&head)?;
        let d_logits = s.alloc_zeros::<f32>(rows * vocab)?;
        let d_proc = s.alloc_zeros::<f32>(rows * vocab)?;
        let d_probs = s.alloc_zeros::<f32>(rows * vocab)?;
        let d_soft_ref = s.alloc_zeros::<bf16>(rows * vocab)?;
        let mut d_soft_got = s.alloc_zeros::<bf16>(offset + rows * vocab)?;
        let d_ent_ref = s.alloc_zeros::<f32>(rows)?;
        let d_ent_got = s.alloc_zeros::<f32>(rows)?;
        let d_am_ref = s.alloc_zeros::<i32>(rows)?;
        let d_am_got = s.alloc_zeros::<i32>(rows)?;
        let d_rmax = s.alloc_zeros::<f32>(rows)?;
        let d_rz = s.alloc_zeros::<f32>(rows)?;
        let d_pick_ref = s.alloc_zeros::<i32>(rows)?;
        let d_pick_got = s.alloc_zeros::<i32>(rows)?;
        let d_hist = s.alloc_zeros::<i32>(vocab)?;

        unsafe {
            s.launch_builder(&softcap_fn)
                .arg(&d_head.slice(offset..))
                .arg(&d_logits)
                .arg(&((rows * vocab) as i64))
                .arg(&cap)
                .launch(crate::backend::gpu::ops::common::flat(rows * vocab))?;
        }
        for (&t, &stream) in temps.iter().zip(streams.iter()) {
            unsafe {
                s.launch_builder(&temp_fn)
                    .arg(&d_logits)
                    .arg(&d_proc)
                    .arg(&((rows * vocab) as i64))
                    .arg(&t)
                    .launch(crate::backend::gpu::ops::common::flat(rows * vocab))?;
                s.launch_builder(&softmax_fn)
                    .arg(&d_proc)
                    .arg(&d_probs)
                    .arg(&d_soft_ref)
                    .arg(&(rows as i32))
                    .arg(&(vocab as i64))
                    .launch(crate::backend::gpu::ops::common::grid(rows, 1024u32))?;
                if vocab % 16 == 0 {
                    s.launch_builder(&entropy_fn)
                        .arg(&d_proc)
                        .arg(&d_ent_ref)
                        .arg(&(rows as i32))
                        .arg(&(vocab as i64))
                        .arg(&1024i32)
                        .launch(crate::backend::gpu::ops::common::grid(rows, 1024u32))?;
                }
                s.launch_builder(&argmax_fn)
                    .arg(&d_proc)
                    .arg(&d_am_ref)
                    .arg(&(rows as i32))
                    .arg(&(vocab as i64))
                    .arg(&1024i32)
                    .launch(crate::backend::gpu::ops::common::grid(rows, 1024u32))?;
                s.launch_builder(&cat_fn)
                    .arg(&d_probs)
                    .arg(&d_pick_ref)
                    .arg(&(rows as i32))
                    .arg(&(vocab as i64))
                    .arg(&seed)
                    .arg(&stream)
                    .arg(&d_counter_zero)
                    .arg(&1024i32)
                    .arg(&d_hist)
                    .arg(&0i32)
                    .launch(crate::backend::gpu::ops::common::grid(rows, 1024u32))?;
                s.launch_builder(&fused_p1)
                    .arg(&d_head.slice(offset..))
                    .arg(&d_rmax)
                    .arg(&d_rz)
                    .arg(&d_ent_got)
                    .arg(&d_am_got)
                    .arg(&(rows as i32))
                    .arg(&(vocab as i64))
                    .arg(&cap)
                    .arg(&t)
                    .launch(crate::backend::gpu::ops::common::grid(rows, 1024u32))?;
                s.launch_builder(&fused_p2)
                    .arg(&d_head.slice(offset..))
                    .arg(&d_rmax)
                    .arg(&d_rz)
                    .arg(&mut d_soft_got.slice_mut(offset..))
                    .arg(&d_pick_got)
                    .arg(&(rows as i32))
                    .arg(&(vocab as i64))
                    .arg(&cap)
                    .arg(&t)
                    .arg(&seed)
                    .arg(&stream)
                    .arg(&d_counter_zero)
                    .launch(crate::backend::gpu::ops::common::grid(rows, 1024u32))?;
            }
            let ent_got = s.clone_dtoh(&d_ent_got)?;
            let am_ref = s.clone_dtoh(&d_am_ref)?;
            let am_got = s.clone_dtoh(&d_am_got)?;
            let soft_ref = s.clone_dtoh(&d_soft_ref)?;
            let soft_got = s.clone_dtoh(&d_soft_got.slice(offset..))?;
            let pick_ref = s.clone_dtoh(&d_pick_ref)?;
            let pick_got = s.clone_dtoh(&d_pick_got)?;
            let probs_ref = s.clone_dtoh(&d_probs)?;

            ensure!(
                am_ref == am_got,
                "{tag} t={t} argmax mismatch ref={am_ref:?} got={am_got:?}"
            );
            if vocab % 16 == 0 {
                let ent_ref = s.clone_dtoh(&d_ent_ref)?;
                for r in 0..rows {
                    let err = (ent_got[r] - ent_ref[r]).abs();
                    worst_ent = worst_ent.max(err);
                    ensure!(
                        err <= 1e-4,
                        "{tag} t={t} row={r} entropy err={err} ref={} got={}",
                        ent_ref[r],
                        ent_got[r]
                    );
                }
            } else {
                for r in 0..rows {
                    let row_p = &probs_ref[r * vocab..(r + 1) * vocab];
                    let sum_p: f64 = row_p.iter().map(|&v| v as f64).sum();
                    let ent_cpu = -row_p
                        .iter()
                        .filter(|&&v| v > 0.0)
                        .map(|&v| {
                            let p = v as f64 / sum_p;
                            p * p.ln()
                        })
                        .sum::<f64>() as f32;
                    let err = (ent_got[r] - ent_cpu).abs();
                    worst_ent = worst_ent.max(err);
                    ensure!(
                        err <= 1e-4,
                        "{tag} t={t} row={r} odd entropy err={err} cpu={ent_cpu} got={}",
                        ent_got[r]
                    );
                }
            }
            for i in 0..soft_ref.len() {
                let ulp = bf16_ulp_diff(soft_got[i], soft_ref[i]);
                worst_ulp = worst_ulp.max(ulp);
                ensure!(
                    ulp <= 1,
                    "{tag} t={t} idx={i} soft bf16 ulp={ulp} ref={} got={}",
                    soft_ref[i].to_f32(),
                    soft_got[i].to_f32()
                );
            }
            for r in 0..rows {
                let w = crate::generate::sampling::philox_words(seed, stream, r as u64)[0];
                let u = ((w as f64) * (1.0 / 4_294_967_296.0))
                    .min(f64::from(f32::from_bits(0x3f7fffff)));
                let row_p = &probs_ref[r * vocab..(r + 1) * vocab];
                let total: f64 = row_p.iter().map(|&v| v as f64).sum();
                let target = u * total;
                let pick = pick_got[r] as usize;
                let cdf_lo: f64 = row_p[..pick].iter().map(|&v| v as f64).sum();
                let cdf_hi = cdf_lo + row_p[pick] as f64;
                let margin = (target - cdf_lo).min(cdf_hi - target);
                min_cdf_margin = min_cdf_margin.min(margin);
                draw_count += 1;
                ensure!(
                    pick_ref[r] == pick_got[r],
                    "{tag} t={t} stream={stream} row={r} pick mismatch ref={} got={} target={target:.9e} cdf_lo={cdf_lo:.9e} cdf_hi={cdf_hi:.9e} margin={margin:.9e}",
                    pick_ref[r],
                    pick_got[r]
                );
            }
        }
    }

    // Zero-mass trailing-warp / Hillis-Steele boundary case: only token 13 is live.
    {
        let vocab = 262_144usize;
        let mut head = vec![bf16::from_f32(-60.0); vocab];
        head[13] = bf16::from_f32(60.0);
        let d_head = s.clone_htod(&head)?;
        let d_rmax = s.alloc_zeros::<f32>(1)?;
        let d_rz = s.alloc_zeros::<f32>(1)?;
        let d_ent = s.alloc_zeros::<f32>(1)?;
        let d_am = s.alloc_zeros::<i32>(1)?;
        let d_soft = s.alloc_zeros::<bf16>(vocab)?;
        let d_pick = s.alloc_zeros::<i32>(1)?;
        unsafe {
            s.launch_builder(&fused_p1)
                .arg(&d_head)
                .arg(&d_rmax)
                .arg(&d_rz)
                .arg(&d_ent)
                .arg(&d_am)
                .arg(&1i32)
                .arg(&(vocab as i64))
                .arg(&cap)
                .arg(&0.15f32)
                .launch(crate::backend::gpu::ops::common::grid(1, 1024u32))?;
            s.launch_builder(&fused_p2)
                .arg(&d_head)
                .arg(&d_rmax)
                .arg(&d_rz)
                .arg(&d_soft)
                .arg(&d_pick)
                .arg(&1i32)
                .arg(&(vocab as i64))
                .arg(&cap)
                .arg(&0.15f32)
                .arg(&0u64)
                .arg(&38_471_471u64)
                .arg(&d_counter_zero)
                .launch(crate::backend::gpu::ops::common::grid(1, 1024u32))?;
        }
        let pick = s.clone_dtoh(&d_pick)?[0];
        let am = s.clone_dtoh(&d_am)?[0];
        let ent = s.clone_dtoh(&d_ent)?[0];
        ensure!(
            pick == 13 && am == 13 && ent.abs() <= 1e-5,
            "zero-mass boundary failed pick={pick} am={am} ent={ent}"
        );
    }

    // Discriminating controls: wrong temperature, shifted row_max, corrupted head_bf16.
    {
        let vocab = 1024usize;
        let head: Vec<bf16> = (0..vocab)
            .map(|c| bf16::from_f32(((c * 19) % 101) as f32 * 0.25 - 12.0))
            .collect();
        let d_head = s.clone_htod(&head)?;
        let d_rmax = s.alloc_zeros::<f32>(1)?;
        let d_rz = s.alloc_zeros::<f32>(1)?;
        let d_ent = s.alloc_zeros::<f32>(1)?;
        let d_am = s.alloc_zeros::<i32>(1)?;
        let d_soft = s.alloc_zeros::<bf16>(vocab)?;
        let d_soft_bad = s.alloc_zeros::<bf16>(vocab)?;
        let d_pick = s.alloc_zeros::<i32>(1)?;
        unsafe {
            s.launch_builder(&fused_p1)
                .arg(&d_head)
                .arg(&d_rmax)
                .arg(&d_rz)
                .arg(&d_ent)
                .arg(&d_am)
                .arg(&1i32)
                .arg(&(vocab as i64))
                .arg(&cap)
                .arg(&0.8f32)
                .launch(crate::backend::gpu::ops::common::grid(1, 1024u32))?;
            s.launch_builder(&fused_p2)
                .arg(&d_head)
                .arg(&d_rmax)
                .arg(&d_rz)
                .arg(&d_soft)
                .arg(&d_pick)
                .arg(&1i32)
                .arg(&(vocab as i64))
                .arg(&cap)
                .arg(&0.8f32)
                .arg(&seed)
                .arg(&0u64)
                .arg(&d_counter_zero)
                .launch(crate::backend::gpu::ops::common::grid(1, 1024u32))?;
        }
        let base_ent = s.clone_dtoh(&d_ent)?[0];
        let base_am = s.clone_dtoh(&d_am)?[0];
        let base_soft = s.clone_dtoh(&d_soft)?;
        // Control 1: wrong temperature.
        unsafe {
            s.launch_builder(&fused_p1)
                .arg(&d_head)
                .arg(&d_rmax)
                .arg(&d_rz)
                .arg(&d_ent)
                .arg(&d_am)
                .arg(&1i32)
                .arg(&(vocab as i64))
                .arg(&cap)
                .arg(&1.0f32)
                .launch(crate::backend::gpu::ops::common::grid(1, 1024u32))?;
        }
        let bad_t_err = (s.clone_dtoh(&d_ent)?[0] - base_ent).abs();
        ensure!(
            bad_t_err > 1e-3,
            "wrong temperature control undetected: {bad_t_err}"
        );
        // Control 2: shifted row_max.
        let rmax_base = s.clone_dtoh(&d_rmax)?[0];
        let d_rmax_bad = s.clone_htod(&[rmax_base + 2.0])?;
        unsafe {
            s.launch_builder(&fused_p2)
                .arg(&d_head)
                .arg(&d_rmax_bad)
                .arg(&d_rz)
                .arg(&d_soft_bad)
                .arg(&d_pick)
                .arg(&1i32)
                .arg(&(vocab as i64))
                .arg(&cap)
                .arg(&0.8f32)
                .arg(&seed)
                .arg(&0u64)
                .arg(&d_counter_zero)
                .launch(crate::backend::gpu::ops::common::grid(1, 1024u32))?;
        }
        let bad_soft = s.clone_dtoh(&d_soft_bad)?;
        let bad_ulp = base_soft
            .iter()
            .zip(&bad_soft)
            .map(|(&a, &b)| bf16_ulp_diff(a, b))
            .max()
            .unwrap_or(0);
        ensure!(
            bad_ulp > 8,
            "shifted row_max control undetected: ulp={bad_ulp}"
        );
        // Control 3: corrupted head_bf16.
        let mut head_bad = head;
        head_bad[333] = bf16::from_f32(60.0);
        let d_head_bad = s.clone_htod(&head_bad)?;
        unsafe {
            s.launch_builder(&fused_p1)
                .arg(&d_head_bad)
                .arg(&d_rmax)
                .arg(&d_rz)
                .arg(&d_ent)
                .arg(&d_am)
                .arg(&1i32)
                .arg(&(vocab as i64))
                .arg(&cap)
                .arg(&0.8f32)
                .launch(crate::backend::gpu::ops::common::grid(1, 1024u32))?;
        }
        let bad_am = s.clone_dtoh(&d_am)?[0];
        ensure!(
            bad_am == 333 && bad_am != base_am,
            "corrupted head control undetected: {bad_am}"
        );
        println!(
            "FUSED_HEAD_SAMPLE PASS draws={draw_count} worst_ent_err={worst_ent:.3e} worst_soft_ulp={worst_ulp} min_cdf_margin={min_cdf_margin:.6e} ctrl_temp_err={bad_t_err:.4} ctrl_rmax_ulp={bad_ulp} ctrl_head_am={bad_am}"
        );
    }
    Ok(())
}

mod moe;

mod trajectory;
