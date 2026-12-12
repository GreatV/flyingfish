use super::super::*;
use crate::backend::gpu::CudaModule;
use half::f16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    Full,
    Window,
    Sink,
    Ring256,
    Causal512,
    Packed,
}

#[derive(Clone, Copy)]
enum Words {
    Half,
    Bfloat,
}
impl Words {
    fn encode(self, x: f32) -> u16 {
        match self {
            Self::Half => f16::from_f32(x).to_bits(),
            Self::Bfloat => bf16::from_f32(x).to_bits(),
        }
    }
    fn read(self, x: u16) -> f32 {
        match self {
            Self::Half => f16::from_bits(x).to_f32(),
            Self::Bfloat => bf16::from_bits(x).to_f32(),
        }
    }
}

fn check_decode_words(
    stream: &Arc<CudaStream>,
    module: &Arc<CudaModule>,
    shape: Shape,
    words: Words,
    weighted: bool,
    pack: i32,
) -> Result<()> {
    let width = match shape {
        Shape::Ring256 => 256,
        Shape::Causal512 => 512,
        _ => 128,
    };
    let (slots, logical): (usize, &[usize]) = match shape {
        Shape::Window => (3, &[2, 0]),
        Shape::Ring256 => (2, &[1, 0]),
        Shape::Packed => (3, &[0, 1, 2]),
        _ => (3, &[0, 1]),
    };
    let rows = if shape == Shape::Packed { 2 } else { 1 };
    let heads = 2;
    let stride = (heads + usize::from(shape == Shape::Packed)) * width;
    let scale = 1.0 / (width as f32).sqrt();
    let value = |p: usize, d: usize| [1., 3., -2.][p] + (d % 7) as f32 * 0.125;
    let query = |r: usize, h: usize| {
        if weighted {
            if (r + h).is_multiple_of(2) { 4. } else { -4. }
        } else {
            0.
        }
    };
    let mut q = vec![0u16; rows * stride];
    let mut k = vec![words.encode(-4.); slots * width];
    let mut v = vec![words.encode(-31.); slots * width];
    for r in 0..rows {
        for h in 0..heads {
            q[r * stride + h * width + 17] = words.encode(query(r, h));
        }
    }
    for (p, &slot) in logical.iter().enumerate() {
        k[slot * width..(slot + 1) * width].fill(0);
        k[slot * width + 17] = words.encode(p as f32);
        for d in 0..width {
            v[slot * width + d] = words.encode(value(p, d));
        }
    }
    let q = stream.clone_htod(&q)?;
    let k = stream.clone_htod(&k)?;
    let v = stream.clone_htod(&v)?;
    let position = stream.clone_htod(&[match shape {
        Shape::Window => 3,
        Shape::Ring256 => 2,
        _ => 1i32,
    }])?;
    let len = stream.clone_htod(&[if shape == Shape::Packed { 1i32 } else { 2 }])?;
    let sinks = stream.clone_htod(&[bf16::ONE, bf16::from_f32(-0.5)])?;
    let mut lse = stream.alloc_zeros::<f32>(heads * rows)?;
    let parts = logical.len();
    let mut scratch = stream.alloc_zeros::<f32>(rows * heads * parts * (width + 2))?;
    let mut out = stream.clone_htod(&vec![0x5555u16; rows * stride])?;
    let hi = heads as i32;
    let dh = width as i32;
    let kv_stride = (slots * width) as i32;
    let token_stride = stride as i32;
    let count = rows as i32;
    let cap = slots as i32;
    let config = |grid, block, shared| LaunchConfig {
        grid_dim: grid,
        block_dim: (block, 1, 1),
        shared_mem_bytes: shared,
    };
    let suffix = match shape {
        Shape::Window => "window_phase1",
        Shape::Ring256 => "ring_d256",
        Shape::Causal512 => "d512",
        Shape::Packed => "mq_phase1",
        _ => "phase1",
    };
    let first = module.load_function(&format!("flash_decode_{suffix}_q{pack}"))?;
    let second = module.load_function(match shape {
        Shape::Ring256 => "flash_decode_ring_d256_merge",
        Shape::Causal512 => "flash_decode_d512_merge",
        Shape::Sink => "flash_decode_sink_phase2",
        Shape::Packed => "flash_decode_mq_phase2",
        _ => "flash_decode_phase2",
    })?;
    let phase1_bytes = pack as u32
        * match width {
            256 => 4640,
            512 => 9248,
            _ => 4 * 130 * 4,
        };
    let first_cfg = config(
        (parts as u32, hi as u32 / pack as u32, rows as u32),
        128,
        phase1_bytes,
    );
    let merge_cfg = config(
        ((rows * heads) as u32, 1, 1),
        width as u32,
        ((2 * parts + width) * 4) as u32,
    );
    unsafe {
        let mut args = stream.launch_builder(&first);
        args.arg(&q).arg(&k).arg(&v).arg(&mut scratch);
        match shape {
            Shape::Ring256 | Shape::Causal512 => {
                args.arg(&position)
                    .arg(&hi)
                    .arg(&1i32)
                    .arg(&cap)
                    .arg(&1i32)
                    .arg(&scale);
            }
            Shape::Packed => {
                args.arg(&len)
                    .arg(&count)
                    .arg(&hi)
                    .arg(&1i32)
                    .arg(&hi)
                    .arg(&dh)
                    .arg(&token_stride)
                    .arg(&dh)
                    .arg(&kv_stride)
                    .arg(&dh)
                    .arg(&kv_stride)
                    .arg(&dh)
                    .arg(&1i32);
            }
            _ => {
                args.arg(&len)
                    .arg(&hi)
                    .arg(&1i32)
                    .arg(&hi)
                    .arg(&dh)
                    .arg(&kv_stride)
                    .arg(&dh)
                    .arg(&kv_stride)
                    .arg(&dh)
                    .arg(&1i32);
                if shape == Shape::Window {
                    args.arg(&position).arg(&cap);
                }
            }
        }
        args.launch(first_cfg)?;
        let mut args = stream.launch_builder(&second);
        args.arg(&scratch).arg(&mut out);
        match shape {
            Shape::Ring256 | Shape::Causal512 => {
                args.arg(&mut lse)
                    .arg(&position)
                    .arg(&hi)
                    .arg(&cap)
                    .arg(&1i32);
            }
            Shape::Packed => {
                args.arg(&len)
                    .arg(&count)
                    .arg(&hi)
                    .arg(&1i32)
                    .arg(&hi)
                    .arg(&dh)
                    .arg(&token_stride)
                    .arg(&dh)
                    .arg(&1i32);
            }
            _ => {
                if shape == Shape::Sink {
                    args.arg(&sinks);
                }
                args.arg(&len)
                    .arg(&hi)
                    .arg(&1i32)
                    .arg(&hi)
                    .arg(&dh)
                    .arg(&1i32);
            }
        }
        args.launch(merge_cfg)?;
    }
    let got = stream.clone_dtoh(&out)?;
    let partial = stream.clone_dtoh(&scratch)?;
    let lse_host = stream.clone_dtoh(&lse)?;
    for r in 0..rows {
        let live = if shape == Shape::Packed { 2 + r } else { 2 };
        for (h, &reported_lse) in lse_host.iter().take(heads).enumerate() {
            let weight = |p: usize| (query(r, h) * p as f32 * scale).exp();
            let mass: f32 = (0..live).map(weight).sum();
            let sink = if h == 0 { 1.0f32 } else { -0.5 };
            let denom = mass + if shape == Shape::Sink { sink.exp() } else { 0. };
            if matches!(shape, Shape::Ring256 | Shape::Causal512) {
                ensure!(
                    (reported_lse - mass.ln()).abs() < 2e-6,
                    "incorrect decode logsumexp"
                );
            }
            for d in 0..width {
                let x = (0..live).map(|p| weight(p) * value(p, d)).sum::<f32>() / denom;
                let actual = got[r * stride + h * width + d];
                let expected = words.encode(x);
                if shape == Shape::Full && !weighted && h == 0 && d == 0 {
                    ensure!(
                        actual == 0x4000,
                        "equal-score decode expected 0x4000, got {actual:#06x}"
                    );
                }
                ensure!(
                    expected.abs_diff(actual) <= 1,
                    "{shape:?} row={r} head={h} dim={d} expected={expected:#06x} actual={actual:#06x}"
                );
            }
            for p in 0..live {
                let idx = (r * heads + h) * parts + p;
                let base = 2 * rows * heads * parts;
                ensure!(
                    (partial[idx] - query(r, h) * p as f32 * scale).abs() < 2e-6
                        && partial[base + idx * width] == value(p, 0),
                    "wrong logical KV slot or Q/K word at {r}/{h}/{p}"
                );
            }
        }
        ensure!(
            got[r * stride + heads * width..(r + 1) * stride]
                .iter()
                .all(|&x| x == 0x5555)
        );
    }
    if shape == Shape::Full && !weighted {
        let kernel = module.load_function("attention_sink_rescale")?;
        let logsum = stream.clone_htod(&[2f32.ln(); 2])?;
        unsafe {
            stream
                .launch_builder(&kernel)
                .arg(&logsum)
                .arg(&sinks)
                .arg(&mut out)
                .arg(&1i32)
                .arg(&hi)
                .launch(config((1, 1, 1), 128, 0))?;
        }
        let rescaled = stream.clone_dtoh(&out)?;
        for (i, &x) in got.iter().enumerate() {
            let sink = if i < width { 1.0f32 } else { -0.5 };
            let expected = words.encode(words.read(x) / (1. + sink.exp() / 2.));
            ensure!(
                rescaled[i].abs_diff(expected) <= 1,
                "wrong physical sink rescale"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an exclusive CUDA device and compute_75 attention PTX on newer hardware"]
fn decode_physical_words_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not granted")?;
    let device = crate::backend::cuda::Device::new(0)?;
    let native = cubin::module(&device.ctx, "attention")?;
    let sm = cubin::capability(&device.ctx)?;
    let mut arms = Vec::new();
    if sm >= 80 {
        let image = std::env::var_os("FF_DECODE_COMPUTE75_PTX")
            .context("missing compute_75 attention fixture")?;
        arms.push((
            Words::Half,
            device
                .ctx
                .load_module(cudarc::nvrtc::Ptx::from_file(std::path::PathBuf::from(
                    image,
                )))?,
        ));
        arms.push((Words::Bfloat, native));
    } else {
        arms.push((Words::Half, native));
    }
    ensure!(
        bf16::from_f32((bf16::from_bits(0x3c00).to_f32() + bf16::from_bits(0x4200).to_f32()) / 2.)
            .to_bits()
            == 0x4180
    );
    for (words, module) in arms {
        for shape in [
            Shape::Full,
            Shape::Window,
            Shape::Sink,
            Shape::Ring256,
            Shape::Causal512,
            Shape::Packed,
        ] {
            for weighted in [false, true] {
                for pack in [1, 2] {
                    check_decode_words(&device.stream, &module, shape, words, weighted, pack)?;
                }
            }
            println!(
                "PASS {shape:?} packed heads 1/2, equal and nonuniform scores, physical output and KV order"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA sm75 hardware"]
fn decode_attention_fp16_fault_controls_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not granted")?;
    let device = crate::backend::cuda::Device::new(0)?;
    if !device.info.arch.fp16_stored_half() {
        return Ok(());
    }
    device.finish_upload()?;
    let s = &device.stream;
    let capacity = 32usize;
    let config = crate::model_spec::config::Config {
        model_type: "flint".into(),
        hidden_size: 256,
        intermediate_size: 512,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 128,
        vocab_size: 128,
        max_position_embeddings: capacity,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        rope_scaling: None,
        hidden_act: "silu".into(),
        tie_word_embeddings: false,
        torch_dtype: "bfloat16".into(),
        eos_token_id: vec![0],
        attention_bias: false,
        mlp_bias: false,
    };
    let plan = crate::backend::setup::AttentionPlan {
        chunk: 32,
        qpack: 1,
        threads: 128,
        merge_threads: 128,
    };
    let mut attention = Attention::new(&device.ctx, s, &config, capacity, plan)?;
    let q = s.alloc_zeros::<bf16>(2 * 128)?;
    let k = s.alloc_zeros::<bf16>(capacity * 128)?;
    let mut v = s.alloc_zeros::<bf16>(capacity * 128)?;
    let sinks = s.clone_htod(&[bf16::ZERO, bf16::ZERO])?;
    let mut out = s.alloc_zeros::<bf16>(2 * 128)?;
    let len = s.clone_htod(&[1i32])?;
    let mut run_case = |v0: u16, use_sink: bool, graph: bool| -> Result<()> {
        s.memset_zeros(&mut v)?;
        s.memcpy_htod(&[bf16::from_bits(v0)], &mut v.slice_mut(0..1))?;
        let mut launch = || {
            attention.run_with(
                s,
                GqaDecodeInput {
                    q: &q,
                    q_offset: 0,
                    k: &k,
                    v: &v,
                    output: &mut out,
                    output_offset: 0,
                    length: &len,
                    sinks: use_sink.then_some(&sinks),
                    window: None,
                },
            )
        };
        if graph {
            s.synchronize()?;
            crate::backend::cuda::testing::capture(s, launch)?.launch()?;
        } else {
            launch()?;
        }
        Ok(())
    };
    let one = f16::from_f32(1.0).to_bits();
    for use_sink in [false, true] {
        for graph in [false, true] {
            run_case(one, use_sink, graph)?;
            for (label, bits) in [("nan", 0x7e00u16), ("pos_inf", 0x7c00u16)] {
                let err = run_case(bits, use_sink, graph)
                    .expect_err("decode attention nonfinite FP16 output escaped");
                let msg = format!("{err:#}");
                ensure!(
                    msg.contains("decode attention FP16 output is non-finite or above 65504"),
                    "unexpected decode attention fault {label} sink={use_sink} graph={graph}: {msg}"
                );
                run_case(one, use_sink, graph)?;
            }
        }
    }
    Ok(())
}
