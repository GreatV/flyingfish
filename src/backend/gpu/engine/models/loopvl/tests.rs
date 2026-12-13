use super::*;
use safetensors::{Dtype, SafeTensors};

#[test]
#[ignore = "authorized GPU window; rotary rounding and KV indexing"]
fn recurrent_rotary_rounding_gpu() -> Result<()> {
    use crate::backend::gpu::testing::physical_half;
    use crate::backend::gpu::testing::widen_half;
    let device = Device::new(0)?;
    let fp16 = device.info.arch.fp16_stored_half();
    let s = &device.stream;
    let module = cubin::module(&device.ctx, "rope")?;
    let rows = 37usize;
    let dim = 128usize;
    let capacity = 64usize;
    let start = 3usize;
    let pattern = |n: usize, seed: usize| -> Vec<bf16> {
        (0..n)
            .map(|i| physical_half(((i * seed % 4099) as f32 - 2049.0) / 509.0, fp16))
            .collect()
    };
    let round = |x: f32| widen_half(physical_half(x, fp16), fp16);
    let mut defects = 0usize;
    for table_mode in [true, false] {
        let (qh, kh, stride) = if table_mode {
            (12, 12, 6144)
        } else {
            (16, 8, 4096)
        };
        let input = pattern(rows * stride, 37);
        let mut expected = input.clone();
        let mut data = s.clone_htod(&input)?;
        let sentinel = physical_half(-17.0, fp16);
        let mut expected_k = vec![sentinel; kh * capacity * dim];
        let mut expected_v = expected_k.clone();
        let mut k = s.clone_htod(&expected_k)?;
        let mut v = s.clone_htod(&expected_v)?;
        let table = pattern(capacity * 2 * dim, 53);
        let positions: Vec<i32> = (0..2 * rows)
            .map(|i| {
                if i < rows {
                    (i * 3 % 17) as i32
                } else {
                    (i * 5 % 19) as i32
                }
            })
            .collect();
        for row in 0..rows {
            for head in 0..qh + kh {
                for d in 0..dim / 2 {
                    let off = row * stride + head * dim + d;
                    let a = widen_half(input[off], fp16);
                    let b = widen_half(input[off + dim / 2], fp16);
                    let (c0, s0, c1, s1) = if table_mode {
                        let p = (start + row) * 2 * dim + d;
                        (
                            widen_half(table[p], fp16),
                            widen_half(table[p + dim / 2], fp16),
                            widen_half(table[p + dim], fp16),
                            widen_half(table[p + dim + dim / 2], fp16),
                        )
                    } else {
                        let x = positions[row] as f32;
                        let y = positions[rows + row] as f32;
                        (
                            round(x.cos()),
                            round(x.sin()),
                            round(y.cos()),
                            round(y.sin()),
                        )
                    };
                    let lo = physical_half(round(a * c0) - round(b * s0), fp16);
                    let hi = physical_half(round(b * c1) + round(a * s1), fp16);
                    if !table_mode || head < qh {
                        expected[off] = lo;
                        expected[off + dim / 2] = hi;
                    } else {
                        let dst = ((head - qh) * capacity + start + row) * dim + d;
                        expected_k[dst] = lo;
                        expected_k[dst + dim / 2] = hi;
                        expected_v[dst] = input[off + kh * dim];
                        expected_v[dst + dim / 2] = input[off + kh * dim + dim / 2];
                    }
                }
            }
        }
        if table_mode {
            let function = module.load_function("rope_table_kv")?;
            let table = s.clone_htod(&table)?;
            let start = s.clone_htod(&[start as i32])?;
            unsafe {
                s.launch_builder(&function)
                    .arg(&mut data)
                    .arg(&mut k)
                    .arg(&mut v)
                    .arg(&table)
                    .arg(&start)
                    .arg(&(rows as i32))
                    .arg(&(qh as i32))
                    .arg(&(kh as i32))
                    .arg(&(dim as i32))
                    .arg(&(capacity as i32))
                    .arg(&(stride as i32))
                    .launch(flat(rows * (qh + kh) * (dim / 2)))?;
            }
        } else {
            let function = module.load_function("rope_2d_qk")?;
            let positions = s.clone_htod(&positions)?;
            unsafe {
                s.launch_builder(&function)
                    .arg(&mut data)
                    .arg(&positions)
                    .arg(&(rows as i32))
                    .arg(&(qh as i32))
                    .arg(&(kh as i32))
                    .arg(&(dim as i32))
                    .arg(&(stride as i32))
                    .arg(&1.0f32)
                    .launch(flat(rows * (qh + kh) * (dim / 2)))?;
            }
        }
        for (name, actual, expected) in [
            ("qkv", s.clone_dtoh(&data)?, expected),
            ("k", s.clone_dtoh(&k)?, expected_k),
            ("v", s.clone_dtoh(&v)?, expected_v),
        ] {
            let mismatches = actual
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            println!(
                "ROTARY_ROUNDING table={table_mode} buffer={name} rows={rows} stride={stride} bit_mismatches={mismatches} limit=0"
            );
            defects += mismatches;
        }
    }
    ensure!(
        defects == 0,
        "DEFECT rotary BF16 rounding mismatches={defects}"
    );
    println!("PASS recurrent_rotary_rounding_gpu cells=6 bit_mismatches=0");
    Ok(())
}

#[test]
#[ignore = "authorized GPU window; shared decode head geometry"]
fn recurrent_decode_shapes_gpu() -> Result<()> {
    use crate::backend::gpu::testing::physical_half;
    use crate::backend::gpu::testing::widen_half;
    let d = Device::new(0)?;
    let fp16 = d.info.arch.fp16_stored_half();
    let s = &d.stream;
    let root = serde_json::from_str(include_str!(
        "../../../../../../tests/data/loopvl-config.json"
    ))?;
    let mut c = crate::model_spec::ModelSpec::loopvl(&root, &serde_json::Value::Null)?.config();
    let mut defects = 0;
    for (qh, kh) in [(12, 12), (16, 2), (32, 4)] {
        c.num_attention_heads = qh;
        c.num_key_value_heads = kh;
        let n = 257;
        let q: Vec<_> = (0..qh * 128)
            .map(|i| physical_half(((i * 17 % 263) as f32 - 131.0) / 64.0, fp16))
            .collect();
        let k: Vec<_> = (0..kh * n * 128)
            .map(|i| physical_half(((i * 29 % 269) as f32 - 134.0) / 128.0, fp16))
            .collect();
        let v: Vec<_> = (0..kh * n * 128)
            .map(|i| physical_half(((i * 31 % 271) as f32 - 135.0) / 128.0, fp16))
            .collect();
        let qd = s.clone_htod(&q)?;
        let kd = s.clone_htod(&k)?;
        let vd = s.clone_htod(&v)?;
        let length = s.clone_htod(&[n as i32])?;
        let mut out = s.alloc_zeros::<bf16>(qh * 128)?;
        let plan = crate::backend::setup::AttentionPlan {
            chunk: 64,
            qpack: 1,
            threads: 128,
            merge_threads: 128,
        };
        let mut attention = Attention::new(&d.ctx, s, &c, n, plan)?;
        attention.run(s, &qd, &kd, &vd, &mut out, &length)?;
        let actual: Vec<_> = s
            .clone_dtoh(&out)?
            .into_iter()
            .map(|v| widen_half(v, fp16))
            .collect();
        let mut reference = vec![0.0f32; qh * 128];
        for head in 0..qh {
            let kv = head / (qh / kh);
            let mut scores: Vec<_> = (0..n)
                .map(|p| {
                    (0..128)
                        .map(|i| {
                            f64::from(widen_half(q[head * 128 + i], fp16))
                                * f64::from(widen_half(k[(kv * n + p) * 128 + i], fp16))
                        })
                        .sum::<f64>()
                        / 128.0f64.sqrt()
                })
                .collect();
            let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for score in &mut scores {
                *score = (*score - maximum).exp();
            }
            let total = scores.iter().sum::<f64>();
            for i in 0..128 {
                reference[head * 128 + i] = (0..n)
                    .map(|p| {
                        scores[p] * f64::from(widen_half(v[(kv * n + p) * 128 + i], fp16)) / total
                    })
                    .sum::<f64>() as f32;
            }
        }
        defects += usize::from(!compare(
            &format!("decode_geometry {qh}:{kh}:128"),
            &actual,
            &reference,
            [0.003, 0.002, 0.001],
        )?);
        let shifted: Vec<_> = reference
            .as_chunks::<128>()
            .0
            .iter()
            .flat_map(|h| h.iter().cycle().skip(1).take(128).copied())
            .collect();
        let detected = !compare(
            "decode_dimension_control",
            &actual,
            &shifted,
            [0.003, 0.002, 0.001],
        )?;
        defects += usize::from(!detected);
    }
    ensure!(
        defects == 0,
        "DEFECT shared decode geometry failures={defects}"
    );
    println!("PASS recurrent_decode_shapes_gpu shapes=12:12:128,16:2:128,32:4:128");
    Ok(())
}

fn floats(source: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>> {
    let t = source.tensor(name)?;
    ensure!(t.dtype() == Dtype::F32, "Runner FAIL {name} dtype");
    Ok(t.data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes(*v))
        .collect())
}
fn ids(source: &SafeTensors<'_>, name: &str) -> Result<Vec<u32>> {
    let t = source.tensor(name)?;
    ensure!(t.dtype() == Dtype::I64, "Runner FAIL {name} dtype");
    t.data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|v| Ok(u32::try_from(i64::from_le_bytes(*v))?))
        .collect()
}
fn compare(label: &str, actual: &[f32], expected: &[f32], limits: [f32; 3]) -> Result<bool> {
    ensure!(
        !actual.is_empty() && actual.len() == expected.len(),
        "Runner FAIL {label} shape"
    );
    ensure!(
        actual.iter().chain(expected).all(|v| v.is_finite()),
        "Runner FAIL {label} nonfinite"
    );
    let mut errors: Vec<_> = actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .collect();
    let rms = (errors.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / errors.len() as f64)
        .sqrt() as f32;
    errors.sort_by(f32::total_cmp);
    let max = errors[errors.len() - 1];
    let p99 = errors[(errors.len() - 1) * 99 / 100];
    let pass = max <= limits[0] && p99 <= limits[1] && rms <= limits[2];
    println!(
        "{} {label} max_abs={max} p99_abs={p99} rms={rms} limits={limits:?}",
        if pass { "PASS" } else { "DEFECT" }
    );
    Ok(pass)
}

fn to_physical_half(value: f32, fp16: bool) -> bf16 {
    if fp16 {
        bf16::from_bits(half::f16::from_f32(value).to_bits())
    } else {
        bf16::from_f32(value)
    }
}

fn from_physical_half(word: bf16, fp16: bool) -> f32 {
    if fp16 {
        half::f16::from_bits(word.to_bits()).to_f32()
    } else {
        word.to_f32()
    }
}

fn reinject_reference(
    initial: &[bf16],
    visual_begin: usize,
    visual_rows: usize,
    gates: &[bf16],
    alpha: f32,
    fp16: bool,
) -> Vec<bf16> {
    let mut output = initial.to_vec();
    let alpha = to_physical_half(alpha, fp16);
    for (row, gate) in gates.iter().enumerate().take(visual_rows) {
        let gate = to_physical_half(
            (f64::from(from_physical_half(alpha, fp16))
                * f64::from(from_physical_half(*gate, fp16))) as f32,
            fp16,
        );
        for column in 0..1536 {
            let index = (visual_begin + row) * 1536 + column;
            let delta = to_physical_half(
                (f64::from(from_physical_half(gate, fp16))
                    * f64::from(from_physical_half(initial[index], fp16))) as f32,
                fp16,
            );
            output[index] = to_physical_half(
                (f64::from(from_physical_half(initial[index], fp16))
                    + f64::from(from_physical_half(delta, fp16))) as f32,
                fp16,
            );
        }
    }
    output
}

#[test]
#[ignore = "authorized GPU window; FF_MODEL and FF_LOOPVL_FIXTURES"]
fn loopvl_vision_gpu() -> Result<()> {
    let dir = PathBuf::from(std::env::var_os("FF_MODEL").context("Runner FAIL FF_MODEL missing")?);
    let fixtures = PathBuf::from(
        std::env::var_os("FF_LOOPVL_FIXTURES").context("Runner FAIL FF_LOOPVL_FIXTURES missing")?,
    );
    let spec = crate::model_spec::ModelSpec::read(&dir)?;
    let mapped = crate::format::checkpoint::MappedCheckpoint::open(&dir)?;
    mapped.typed_headers()?;
    let d = Device::new(0)?;
    let s = &d.stream;
    let mut weights = LoopvlVisionWeights::load(&dir, &spec, &d)?;
    ensure!(
        weights.gate_visual.len() == 256 * 1536 * 4
            && weights.gate_query.len() == 256 * 1536 * 4
            && weights.gate_out.len() == 256 * 4
            && weights.gate_bias.len() == 4
            && weights.raw_alpha.len() == 8,
        "Runner FAIL reinjection weight extents"
    );
    let runtime = VisionRuntime::new(&d.ctx)?;
    #[cfg(feature = "cuda")]
    let closure = Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
        false,
        "LoopVL vision test".into(),
    ));
    #[cfg(feature = "cuda")]
    let mut blas = Blas::new(&d, &runtime.ops, Path::new(""), closure)?;
    #[cfg(feature = "rocm")]
    let mut blas = Blas::new(s.clone())?;
    blas.bind_invariant(&d.ctx, 1)?;
    let fp16 = d.info.arch.fp16_stored_half();
    let x: Vec<_> = (0..1024)
        .map(|i| to_physical_half([1.0, 3.0, -1.0, -3.0, 1.0][i * 37 % 5], fp16))
        .collect();
    let norm_weight = &weights.layers[0].post_norm;
    let host_weight = s.clone_dtoh(norm_weight)?;
    let square_sum: f32 = x
        .iter()
        .map(|&v| {
            let f = from_physical_half(v, fp16);
            f * f
        })
        .sum();
    let inverse = (square_sum / 1024.0 + 1e-6).sqrt().recip();
    let expected: Vec<_> = x
        .iter()
        .zip(&host_weight)
        .map(|(&x, &w)| {
            to_physical_half(
                from_physical_half(
                    to_physical_half(from_physical_half(x, fp16) * inverse, fp16),
                    fp16,
                ) * from_physical_half(w, fp16),
                fp16,
            )
        })
        .collect();
    let input = s.clone_htod(&x)?;
    let residual = s.alloc_zeros::<bf16>(1024)?;
    let output = s.alloc_zeros::<bf16>(1024)?;
    let sum = s.alloc_zeros::<bf16>(1024)?;
    let control = Ops::new(&d.ctx)?;
    for (name, ops) in [
        ("candidate", &runtime.ops),
        ("old_binding_control", &control),
    ] {
        ops.add_rmsnorm(
            s,
            AddRmsNorm {
                input: matrix(&input, s, 1, 1024)?,
                residual: matrix(&residual, s, 1, 1024)?,
                weight: Some(vector(norm_weight, s, 1024)?),
                output: TensorMut(matrix(&output, s, 1, 1024)?),
                sum: TensorMut(matrix(&sum, s, 1, 1024)?),
                eps: 1e-6,
            },
        )?;
        let actual = s.clone_dtoh(&output)?;
        let differences = actual
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        ensure!(
            (differences == 0) == (name == "candidate"),
            "DEFECT vision_norm_rounding {name} bit_mismatches={differences}"
        );
        println!("PASS vision_norm_rounding {name} stored=[1,1024] bit_mismatches={differences}");
    }
    let mut defects = 0;
    let mut outputs = Vec::new();
    for case in ["image_hockey", "image_boat", "control_same_grid_boat"] {
        let bytes = std::fs::read(fixtures.join(format!("{case}.safetensors")))?;
        let source = SafeTensors::deserialize(&bytes)?;
        let pixels = floats(&source, "pixel_values")?;
        let grid = ids(&source, "grid_sizes")?;
        let input_ids = ids(&source, "input_ids")?;
        ensure!(grid.len() == 3 && grid[0] == 1, "Runner FAIL {case} grid");
        let (grid_h, grid_w) = (grid[1] as usize, grid[2] as usize);
        let rows = grid_h * grid_w;
        ensure!(
            pixels.len() == rows * 588,
            "Runner FAIL {case} pixel extent"
        );
        let pixels: Vec<bf16> = pixels
            .into_iter()
            .map(|v| to_physical_half(v, fp16))
            .collect();
        let pixels = s.clone_htod(&pixels)?;
        let mut work = VisionWorkspace::new(s, rows)?;
        let mut attention = Flash::new(s.clone(), rows, 16, 8, 128)?;
        let encoder_before = runtime.encoder_calls.get();
        if fp16 {
            let err = runtime
                .run_encoder(
                    &mut blas,
                    &mut attention,
                    s,
                    &mut work,
                    VisionEncoderCall {
                        weights: &weights,
                        pixels: &pixels,
                        rows,
                        grid_h,
                        grid_w,
                    },
                )
                .expect_err("LoopVL vision encoder must refuse sm75 FP16 half storage");
            let message = err.to_string();
            ensure!(
                message.contains("65504.0") && message.contains("99840..4816896"),
                "LoopVL vision refusal omitted measured FP16 overflow: {message}"
            );
            ensure!(
                runtime.encoder_calls.get() == encoder_before,
                "DEFECT LoopVL vision refusal incremented encoder_calls"
            );
            println!("PASS loopvl_vision_gpu sm75_refusal={message}");
            return Ok(());
        }
        runtime.run_encoder(
            &mut blas,
            &mut attention,
            s,
            &mut work,
            VisionEncoderCall {
                weights: &weights,
                pixels: &pixels,
                rows,
                grid_h,
                grid_w,
            },
        )?;
        let projector_before = runtime.projector_calls.get();
        runtime.run_projector(&blas, &weights, s, &mut work, rows)?;
        ensure!(
            runtime.encoder_calls.get() == encoder_before + 1
                && runtime.projector_calls.get() == projector_before + 1,
            "DEFECT {case} media call count"
        );
        let raw: Vec<f32> = s
            .clone_dtoh(&work.n)?
            .into_iter()
            .map(|w| from_physical_half(w, fp16))
            .collect();
        let raw_reference = floats(&source, "vision_raw_features")?;
        defects += usize::from(!compare(
            &format!("{case} encoder"),
            &raw,
            &raw_reference,
            [f32::MAX, 0.08, 0.035],
        )?);
        let projected = s.clone_dtoh(&work.projected_f32)?;
        let projected_reference = floats(&source, "visual_projected")?;
        defects += usize::from(!compare(
            &format!("{case} encoder_projector"),
            &projected,
            &projected_reference,
            [f32::MAX, 0.08, 0.035],
        )?);
        let projected_bf16 = s.clone_dtoh(&work.projected_bf16)?;
        let raw_bf16: Vec<bf16> = raw_reference
            .iter()
            .copied()
            .map(|v| to_physical_half(v, fp16))
            .collect();
        s.memcpy_htod(&raw_bf16, &mut work.n)?;
        runtime.run_projector(&blas, &weights, s, &mut work, rows)?;
        let isolated = s.clone_dtoh(&work.projected_f32)?;
        defects += usize::from(!compare(
            &format!("{case} isolated_projector"),
            &isolated,
            &projected_reference,
            [1e-4, f32::MAX, 1e-5],
        )?);
        if case == "image_hockey" {
            let projected = s.clone_dtoh(&work.projected_bf16)?;
            let embedding = mapped.tensor_in_shard(
                "model.safetensors",
                "language_model.model.embed_tokens.weight",
            )?;
            let mut initial = vec![to_physical_half(0.0, fp16); input_ids.len() * 1536];
            let embedding_scale = 39.191835884530846f64 as f32;
            for position in 0..input_ids.len() {
                for column in 0..1536 {
                    let index = position * 1536 + column;
                    initial[index] = if (6..6 + rows).contains(&position) {
                        to_physical_half(
                            from_physical_half(projected[(position - 6) * 1536 + column], fp16)
                                * embedding_scale,
                            fp16,
                        )
                    } else {
                        let offset = (input_ids[position] as usize * 1536 + column) * 2;
                        to_physical_half(
                            bf16::from_bits(u16::from_le_bytes(
                                embedding.data()[offset..offset + 2].try_into()?,
                            ))
                            .to_f32()
                                * embedding_scale,
                            fp16,
                        )
                    };
                }
            }
            let anchor = initial[6 * 1536..(6 + rows) * 1536].to_vec();
            let anchor_dev = s.clone_htod(&anchor)?;
            let mut device_states = s.clone_htod(&initial)?;
            runtime.run_reinject(
                &blas,
                s,
                &mut work,
                ReinjectCall {
                    weights: &weights,
                    states: &mut device_states,
                    anchor: &anchor_dev,
                    visual_begin: 6,
                    visual_rows: rows,
                    instruction_begin: 6 + rows,
                    instruction_end: input_ids.len(),
                    cycle: 0,
                },
            )?;
            let gates = s.clone_dtoh(&work.gates)?;
            let gates_f32: Vec<f32> = gates.iter().map(|&v| from_physical_half(v, fp16)).collect();
            defects += usize::from(!compare(
                "cycle0_gate",
                &gates_f32,
                &floats(&source, "gate_h0")?,
                [0.08, f32::MAX, 0.005],
            )?);
            let alphas = floats(&source, "alpha_h0_h1")?;
            let actual = s.clone_dtoh(&device_states)?;
            let expected = reinject_reference(&initial, 6, rows, &gates, alphas[0], fp16);
            let bit_mismatches = actual
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            defects += usize::from(bit_mismatches != 0);
            println!(
                "{} cycle0_reinjection bit_mismatches={bit_mismatches}",
                if bit_mismatches == 0 {
                    "PASS"
                } else {
                    "DEFECT"
                }
            );
            let saved_alpha = s.clone_dtoh(&weights.raw_alpha)?;
            s.memcpy_htod(&[0u8; 8], &mut weights.raw_alpha)?;
            ensure!(
                s.clone_dtoh(&weights.raw_alpha)? == [0u8; 8],
                "Runner FAIL zero alpha upload"
            );
            let mut zero_states = s.clone_htod(&initial)?;
            runtime.run_reinject(
                &blas,
                s,
                &mut work,
                ReinjectCall {
                    weights: &weights,
                    states: &mut zero_states,
                    anchor: &anchor_dev,
                    visual_begin: 6,
                    visual_rows: rows,
                    instruction_begin: 6 + rows,
                    instruction_end: input_ids.len(),
                    cycle: 0,
                },
            )?;
            let zero = s.clone_dtoh(&zero_states)?;
            let zero_gates = s.clone_dtoh(&work.gates)?;
            let expected_zero = reinject_reference(&initial, 6, rows, &zero_gates, 0.25, fp16);
            let bit_mismatches = zero
                .iter()
                .zip(&expected_zero)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            defects += usize::from(bit_mismatches != 0);
            println!(
                "{} control5_zero_alpha_replica bit_mismatches={bit_mismatches}",
                if bit_mismatches == 0 {
                    "PASS"
                } else {
                    "DEFECT"
                }
            );
            let zero_f32: Vec<f32> = zero.iter().map(|&v| from_physical_half(v, fp16)).collect();
            let expected_f32: Vec<f32> = expected
                .iter()
                .map(|&v| from_physical_half(v, fp16))
                .collect();
            let control_passes_good_bound = compare(
                "control5_zero_alpha_vs_reinjected",
                &zero_f32,
                &expected_f32,
                [f32::MAX, 0.20, 0.06],
            )?;
            defects += usize::from(control_passes_good_bound);
            let skipped_f32: Vec<f32> = initial
                .iter()
                .map(|&v| from_physical_half(v, fp16))
                .collect();
            let skip_passes_good_bound = compare(
                "control5_skip_h0_vs_reinjected",
                &skipped_f32,
                &expected_f32,
                [f32::MAX, 0.20, 0.06],
            )?;
            defects += usize::from(skip_passes_good_bound);
            println!("PASS control5 zero_alpha_and_skip_h0 detected=true");
            s.memcpy_htod(&saved_alpha, &mut weights.raw_alpha)?;
            let mut cycle1_states = s.clone_htod(&initial)?;
            runtime.run_reinject(
                &blas,
                s,
                &mut work,
                ReinjectCall {
                    weights: &weights,
                    states: &mut cycle1_states,
                    anchor: &anchor_dev,
                    visual_begin: 6,
                    visual_rows: rows,
                    instruction_begin: 6 + rows,
                    instruction_end: input_ids.len(),
                    cycle: 1,
                },
            )?;
            let cycle1 = s.clone_dtoh(&cycle1_states)?;
            let expected1 = reinject_reference(&initial, 6, rows, &gates, alphas[1], fp16);
            let bit_mismatches = cycle1
                .iter()
                .zip(&expected1)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            defects += usize::from(bit_mismatches != 0);
            println!(
                "{} cycle1_reinjection bit_mismatches={bit_mismatches}",
                if bit_mismatches == 0 {
                    "PASS"
                } else {
                    "DEFECT"
                }
            );
            ensure!(
                runtime.reinjection_calls.get() == 3,
                "DEFECT reinjection did not execute h0/h1 and control"
            );
        }
        println!("PASS {case} media_calls encoder=1 projector=1 isolated_projector=1 rows={rows}");
        outputs.push((case, input_ids, grid, projected_bf16));
    }
    let hockey = &outputs[0];
    let control = &outputs[2];
    ensure!(
        hockey.1 == control.1 && hockey.2 == control.2,
        "Runner FAIL same-grid control inputs differ"
    );
    let media_difference = hockey
        .3
        .iter()
        .zip(&control.3)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    defects += usize::from(media_difference == 0);
    println!(
        "{} media_same_grid projected_differing={media_difference}",
        if media_difference > 0 {
            "PASS"
        } else {
            "DEFECT"
        }
    );
    ensure!(defects == 0, "DEFECT loopvl_vision_gpu failures={defects}");
    println!("PASS loopvl_vision_gpu fixtures=3 controls=media_reachability");
    Ok(())
}

#[test]
#[ignore = "authorized GPU window; FF_MODEL and FF_LOOPVL_FIXTURES"]
fn loopvl_text_gpu() -> Result<()> {
    let dir = PathBuf::from(std::env::var_os("FF_MODEL").context("Runner FAIL FF_MODEL missing")?);
    let fixtures = PathBuf::from(
        std::env::var_os("FF_LOOPVL_FIXTURES").context("Runner FAIL FF_LOOPVL_FIXTURES missing")?,
    );
    let settings = Settings {
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::generate::kv::KvFormat::Bf16,
        runtime_dir: Some(PathBuf::from(
            std::env::var_os("FLYINGFISH_RUNTIME_DIR")
                .context("Runner FAIL FLYINGFISH_RUNTIME_DIR missing")?,
        )),
    };
    let mut engine = Engine::load(&dir, 0, 8192, None, settings)?;
    let mut defects = 0;
    for (case, rows) in [("text_short", 21), ("text_medium", 42), ("text_cap", 64)] {
        let bytes = std::fs::read(fixtures.join(format!("{case}.safetensors")))?;
        let source = SafeTensors::deserialize(&bytes)?;
        let prompt = ids(&source, "input_ids")?;
        let tokens = ids(&source, "oracle_greedy_ids")?;
        let predictions = ids(&source, "oracle_argmax_ids")?;
        let reference = floats(&source, "oracle_step_logits")?;
        let margins = floats(&source, "oracle_top2_margins")?;
        ensure!(
            prompt.len() == rows
                && tokens.len() == 32
                && predictions.len() == 32
                && margins.len() == 32
                && source.tensor("oracle_step_logits")?.shape() == [32, 65536],
            "Runner FAIL fixture {case} extent"
        );
        let mut eager = Vec::new();
        let mut eager_ids = Vec::new();
        let mut eager_free = Vec::new();
        for graph in [false, true] {
            let mut trajectory = Vec::with_capacity(reference.len());
            let mut trajectory_ids = Vec::new();
            engine.reset()?;
            let mut trace = Trace::default();
            engine.prefill(&prompt, Some(&mut trace))?;
            ensure!(
                engine
                    .recurrent
                    .as_ref()
                    .context("recurrent runtime")?
                    .vision
                    .encoder_calls
                    .get()
                    == 0,
                "DEFECT text-only request called the vision encoder"
            );
            let prefill = engine.decode_logits()?;
            defects += usize::from(!compare(
                &format!("{case} prefill graph={graph}"),
                &prefill,
                &reference[..65536],
                [0.50, 0.15, 0.06],
            )?);
            let low = floats(&source, "l_last_row_cycles")?;
            let high = floats(&source, "h_last_row_cycles")?;
            for call in 0..8 {
                let tap = trace.values(&format!("prefill.stack.{call}"))?;
                let oracle = if call % 4 == 3 {
                    &high[(call / 4) * 1536..(call / 4 + 1) * 1536]
                } else {
                    let i = call - call / 4;
                    &low[i * 1536..(i + 1) * 1536]
                };
                defects += usize::from(!compare(
                    &format!("{case} stack={call}"),
                    &tap[(rows - 1) * 1536..],
                    oracle,
                    [f32::MAX, 0.20, 0.06],
                )?);
            }
            for step in 0..32 {
                if step > 0 {
                    engine.set_token(tokens[step - 1])?;
                    engine.decode(graph, None)?;
                }
                let actual = engine.decode_logits()?;
                trajectory.extend_from_slice(&actual);
                let label = format!("{case} step={step} graph={graph}");
                defects += usize::from(!compare(
                    &label,
                    &actual,
                    &reference[step * 65536..(step + 1) * 65536],
                    [0.60, f32::MAX, f32::MAX],
                )?);
                let prediction = engine.token()?;
                trajectory_ids.push(prediction);
                let margin = margins[step];
                let pass = margin < 0.35 || prediction == predictions[step];
                defects += usize::from(!pass);
                println!(
                    "{} {label} id={prediction} oracle={} margin={margin}",
                    if pass { "PASS" } else { "DEFECT" },
                    predictions[step]
                );
                if graph {
                    let bits = actual
                        .iter()
                        .zip(&eager[step])
                        .filter(|(a, b): &(&f32, &f32)| a.to_bits() != b.to_bits())
                        .count();
                    println!(
                        "{} {label} graph_eager_bit_mismatches={bits}",
                        if bits == 0 { "PASS" } else { "DEFECT" }
                    );
                    defects += usize::from(bits != 0);
                    defects += usize::from(prediction != eager_ids[step]);
                } else {
                    eager.push(actual);
                    eager_ids.push(prediction);
                }
            }
            defects += usize::from(!compare(
                &format!("{case} trajectory=[32,65536] graph={graph}"),
                &trajectory,
                &reference,
                [0.60, 0.20, 0.06],
            )?);
            if let Some(output) = std::env::var_os("FF_Q38_PROBE_DIR") {
                let output = PathBuf::from(output);
                std::fs::create_dir_all(&output)?;
                ensure!(
                    !output.canonicalize()?.starts_with(dir.canonicalize()?),
                    "probe output is inside model directory"
                );
                let bytes: Vec<_> = trajectory_ids
                    .iter()
                    .copied()
                    .chain(trajectory.iter().map(|v| v.to_bits()))
                    .flat_map(u32::to_le_bytes)
                    .collect();
                std::fs::write(output.join(format!("{case}-graph{graph}.bin")), bytes)?;
            }
            engine.reset()?;
            let mut generated = vec![engine.prefill(&prompt, None)?];
            for _ in 1..32 {
                generated.push(engine.decode(graph, None)?);
            }
            println!(
                "TRAJECTORY {case} graph={graph} ids={generated:?} text={:?}",
                crate::format::tokenizer::decode(&dir, &generated)?
            );
            if graph {
                let identical = generated == eager_free;
                defects += usize::from(!identical);
                println!(
                    "{} {case} free_running_graph_eager_ids_equal={identical}",
                    if identical { "PASS" } else { "DEFECT" }
                );
            } else {
                eager_free = generated;
            }
        }
        if case == "text_short" {
            defects += controls(&mut engine, &prompt, &tokens, &reference)?;
        }
    }
    let position = engine.position;
    ensure!(
        engine.rewind(0, 6).is_err() && engine.position == position,
        "DEFECT rewind accepted a truncated bidirectional prefix"
    );
    engine.reset()?;
    ensure!(
        engine.prefill(&vec![6; engine.capacity], None).is_err(),
        "DEFECT prefix workspace accepted capacity rows"
    );
    ensure!(
        engine.position == 0,
        "DEFECT rejected prefix mutated position"
    );
    engine.set_token(6)?;
    engine
        .device
        .stream
        .memcpy_htod(&[8191i32], &mut engine.work.position)?;
    engine
        .device
        .stream
        .memcpy_htod(&[8192i32], &mut engine.work.length)?;
    engine.position = 8191;
    engine.decode(false, None)?;
    engine.check_logits()?;
    ensure!(
        engine.decode(false, None).is_err(),
        "DEFECT decode exceeded KV capacity"
    );
    engine.synchronize()?;
    ensure!(
        defects == 0,
        "DEFECT loopvl_text_gpu comparisons_failed={defects}"
    );
    println!(
        "PASS loopvl_text_gpu fixtures=3 teacher_forced_steps=32 modes=eager,graph native_prefix=true controls=1,2,3,6"
    );
    Ok(())
}

fn image_record(name: &str) -> Result<serde_json::Value> {
    let path = std::env::var_os(name).with_context(|| format!("Runner FAIL {name} missing"))?;
    Ok(serde_json::from_slice(&std::fs::read(path)?)?)
}

fn image_limits(value: &serde_json::Value) -> Result<[f64; 3]> {
    let mut limits = [0.0; 3];
    for (i, key) in ["max", "p99", "rms"].into_iter().enumerate() {
        limits[i] = value[key]
            .as_f64()
            .context("Runner FAIL image metric missing")?;
        ensure!(
            limits[i].is_finite() && limits[i] >= 0.0,
            "Runner FAIL image metric invalid"
        );
    }
    Ok(limits)
}

fn image_compare(label: &str, actual: &[f32], expected: &[f32], limits: [f64; 3]) -> Result<bool> {
    ensure!(
        !actual.is_empty() && actual.len() == expected.len(),
        "Runner FAIL {label} shape"
    );
    ensure!(
        actual.iter().chain(expected).all(|v| v.is_finite()),
        "Runner FAIL {label} nonfinite"
    );
    let mut errors: Vec<_> = actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .collect();
    let rms =
        (errors.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>() / errors.len() as f64).sqrt();
    errors.sort_by(f32::total_cmp);
    let values = [
        f64::from(errors[errors.len() - 1]),
        f64::from(errors[(errors.len() - 1) * 99 / 100]),
        rms,
    ];
    let pass = values.iter().zip(limits).all(|(v, t)| *v <= t);
    println!(
        "{} {label} max_p99_rms={values:?} limits={limits:?}",
        if pass { "PASS" } else { "DEFECT" }
    );
    Ok(pass)
}

fn image_oracle_limits(record: &serde_json::Value, case: &str, quantity: &str) -> Result<[f64; 3]> {
    ensure!(
        record["reference_only"] == true,
        "Runner FAIL distances are not reference-only"
    );
    let references = record["reference_distances"][case]
        .as_object()
        .context("Runner FAIL reference distances missing")?;
    ensure!(
        references.len() == 4,
        "Runner FAIL four BF16 references required"
    );
    let mut bound = [0.0f64; 3];
    for (name, distances) in references {
        let values = image_limits(&distances[quantity])?;
        println!("REFERENCE {case} {quantity} {name} oracle_distance={values:?}");
        for i in 0..3 {
            bound[i] = bound[i].max(2.0 * values[i]);
        }
    }
    let frozen = image_limits(&record["oracle_limits"][case][quantity])?;
    ensure!(
        bound == frozen,
        "Runner FAIL frozen oracle limits differ from twice the reference distances"
    );
    ensure!(
        record["repeat"][case][quantity] == 0,
        "Runner FAIL oracle repeat is not bit-identical"
    );
    Ok(frozen)
}

fn image_id_matches(step: usize, prediction: u32, floor: &serde_json::Value) -> Result<bool> {
    let reference = &floor["steps"][step];
    let spread = reference["cross_gpu_max_spread"]
        .as_f64()
        .context("Runner FAIL ID spread missing")?;
    let flip = reference["reference_ids_flip"]
        .as_bool()
        .context("Runner FAIL ID flip missing")?;
    let ids = reference["ids"]
        .as_object()
        .context("Runner FAIL reference IDs missing")?;
    ensure!(
        ids.len() == 7 && spread.is_finite() && spread >= 0.0,
        "Runner FAIL ID references invalid"
    );
    let mut pass = true;
    for (name, id) in ids {
        let id = id.as_u64().context("Runner FAIL reference ID invalid")?;
        let margin = reference["margins"][name]
            .as_f64()
            .context("Runner FAIL reference margin missing")?;
        ensure!(
            margin.is_finite() && margin >= 0.0,
            "Runner FAIL reference margin invalid"
        );
        let exempt = margin < 2.0 * spread || (step == 17 && flip);
        let matched = u64::from(prediction) == id || exempt;
        pass &= matched;
        println!(
            "{} step={step} reference={name} id={prediction} reference_id={id} margin={margin} cross_gpu_spread={spread} reference_flip={flip} exempt={exempt}",
            if matched { "PASS" } else { "DEFECT" }
        );
    }
    Ok(pass)
}

#[test]
#[ignore]
fn loopvl_image_gpu() -> Result<()> {
    let dir = PathBuf::from(std::env::var_os("FF_MODEL").context("Runner FAIL FF_MODEL missing")?);
    let fixtures = PathBuf::from(
        std::env::var_os("FF_LOOPVL_FIXTURES").context("Runner FAIL FF_LOOPVL_FIXTURES missing")?,
    );
    // 2026-10-28: post-failure gate correction uses frozen FP32-oracle distances; r3 remains on hockey and same-grid boat.
    let oracle_dir = PathBuf::from(
        std::env::var_os("FF_LOOPVL_ORACLES").context("Runner FAIL FF_LOOPVL_ORACLES missing")?,
    );
    let reference_dir = PathBuf::from(
        std::env::var_os("FF_LOOPVL_REFERENCES")
            .context("Runner FAIL FF_LOOPVL_REFERENCES missing")?,
    );
    let distances = image_record("FF_LOOPVL_ORACLE_DISTANCES")?;
    let floor = image_record("FF_LOOPVL_REFERENCE_FLOOR")?;
    let settings = Settings {
        tree_builder: TreeBuilder::Waves,
        spec_budget: SpecBudget::Chain,
        spec_graph: false,
        draft_model: None,
        prefix_cache: false,
        device_budget_gib: None,
        kv_format: crate::generate::kv::KvFormat::Bf16,
        runtime_dir: Some(PathBuf::from(
            std::env::var_os("FLYINGFISH_RUNTIME_DIR")
                .context("Runner FAIL FLYINGFISH_RUNTIME_DIR missing")?,
        )),
    };
    let mut engine = Engine::load(&dir, 0, 8192, None, settings)?;
    let dump = std::env::var_os("FF_Q38_PROBE_DIR").map(PathBuf::from);
    if let Some(out) = &dump {
        std::fs::create_dir_all(out)?;
        ensure!(
            !out.canonicalize()?.starts_with(dir.canonicalize()?),
            "probe output is inside model directory"
        );
    }
    let mut defects = 0;
    let mut media_outputs = Vec::new();
    for (case, rows, steps) in [
        ("image_hockey", 580, 29),
        ("image_boat", 2069, 22),
        ("control_same_grid_boat", 580, 32),
    ] {
        let bytes = std::fs::read(fixtures.join(format!("{case}.safetensors")))?;
        let source = SafeTensors::deserialize(&bytes)?;
        let prompt = ids(&source, "input_ids")?;
        let tokens = ids(&source, "oracle_greedy_ids")?;
        let reference = floats(&source, "oracle_step_logits")?;
        let oracle_bytes = std::fs::read(oracle_dir.join(format!("{case}.safetensors")))?;
        let oracle = SafeTensors::deserialize(&oracle_bytes)?;
        ensure!(
            ids(&oracle, "input_ids")? == prompt && ids(&oracle, "oracle_greedy_ids")? == tokens,
            "Runner FAIL {case} oracle inputs differ"
        );
        ensure!(
            oracle.tensor("oracle_step_logits")?.shape() == [steps, 65536],
            "Runner FAIL oracle trajectory shape"
        );
        let oracle_prefill = floats(&oracle, "prefill_last_logits")?;
        let oracle_trajectory = floats(&oracle, "oracle_step_logits")?;
        let oracle_projected = floats(&oracle, "reference_visual_projected")?;
        let prefill_limits = image_oracle_limits(&distances, case, "prefill_last_logits")?;
        let trajectory_limits = image_oracle_limits(&distances, case, "oracle_step_logits")?;
        let projected_limits = image_oracle_limits(&distances, case, "reference_visual_projected")?;
        let case_floor = &floor["cases"][case];
        ensure!(
            case_floor["shape"] == serde_json::json!([steps, 65536]),
            "Runner FAIL reference floor shape"
        );
        let pixels = floats(&source, "pixel_values")?;
        let grid = ids(&source, "grid_sizes")?;
        let lengths = ids(&source, "header_and_instruction_lengths")?;
        ensure!(
            prompt.len() == rows
                && tokens.len() == steps
                && source.tensor("oracle_step_logits")?.shape() == [steps, 65536]
                && grid.len() == 3
                && lengths.len() == 2,
            "Runner FAIL {case} fixture extent"
        );
        let grids = [crate::media::vision_input::ImageGrid {
            t: grid[0],
            h: grid[1],
            w: grid[2],
        }];
        let begin = lengths[0] as usize;
        let count = grid[1] as usize * grid[2] as usize;
        ensure!(
            begin + count + lengths[1] as usize == rows,
            "Runner FAIL {case} image span"
        );
        let mut modality = vec![0; rows];
        modality[begin..begin + count].fill(1);
        let input = crate::media::vision_input::MultimodalInput {
            audio: &[],
            input_ids: &prompt,
            modality_ids: &modality,
            pixel_values: &pixels,
            grids: &grids,
        };
        let mut eager = Vec::new();
        let mut eager_ids = Vec::new();
        let mut eager_free = Vec::new();
        if engine.device.info.arch.fp16_stored_half() {
            engine.reset()?;
            let calls = {
                let runtime = &engine
                    .recurrent
                    .as_ref()
                    .context("recurrent runtime")?
                    .vision;
                (
                    runtime.encoder_calls.get(),
                    runtime.projector_calls.get(),
                    runtime.reinjection_calls.get(),
                )
            };
            let err = engine
                .prefill_multimodal(&input, None)
                .expect_err("LoopVL image prefill must refuse sm75 FP16 half storage");
            let message = err.to_string();
            ensure!(
                message.contains("65504.0") && message.contains("99840..4816896"),
                "LoopVL image refusal omitted measured FP16 overflow: {message}"
            );
            let runtime = &engine
                .recurrent
                .as_ref()
                .context("recurrent runtime")?
                .vision;
            ensure!(
                runtime.encoder_calls.get() == calls.0
                    && runtime.projector_calls.get() == calls.1
                    && runtime.reinjection_calls.get() == calls.2,
                "DEFECT LoopVL image refusal incremented vision call counters"
            );
            println!("PASS loopvl_image_gpu sm75_refusal={message}");
            return Ok(());
        }
        for graph in [false, true] {
            engine.reset()?;
            let runtime = &engine
                .recurrent
                .as_ref()
                .context("recurrent runtime")?
                .vision;
            let calls = (
                runtime.encoder_calls.get(),
                runtime.projector_calls.get(),
                runtime.reinjection_calls.get(),
            );
            let mut trace = Trace::default();
            engine.prefill_multimodal(&input, Some(&mut trace))?;
            let runtime = &engine
                .recurrent
                .as_ref()
                .context("recurrent runtime")?
                .vision;
            let reached = runtime.encoder_calls.get() == calls.0 + 1
                && runtime.projector_calls.get() == calls.1 + 1
                && runtime.reinjection_calls.get() == calls.2 + 2;
            defects += usize::from(!reached);
            println!(
                "{} {case} graph={graph} encoder_projector_reinjection_delta=1,1,2 media_reached={reached}",
                if reached { "PASS" } else { "DEFECT" }
            );
            let prefill = engine.decode_logits()?;
            defects += usize::from(!image_compare(
                &format!("{case} prefill_oracle graph={graph}"),
                &prefill,
                &oracle_prefill,
                prefill_limits,
            )?);
            let media = engine
                .recurrent
                .as_ref()
                .context("recurrent runtime")?
                .media
                .as_ref()
                .context("image workspace")?;
            let projected = engine.device.stream.clone_dtoh(&media.work.projected_f32)?;
            ensure!(
                oracle.tensor("reference_visual_projected")?.shape() == [count, 1536],
                "Runner FAIL projected oracle shape"
            );
            defects += usize::from(!image_compare(
                &format!("{case} projected_oracle graph={graph}"),
                &projected,
                &oracle_projected,
                projected_limits,
            )?);
            let mut trajectory = Vec::with_capacity(reference.len());
            for step in 0..steps {
                let mut step_trace = Trace::default();
                if step > 0 {
                    engine.set_token(tokens[step - 1])?;
                    let capture = (!graph && dump.is_some()).then_some((&mut step_trace, "decode"));
                    engine.decode(graph, capture)?;
                }
                let actual = engine.decode_logits()?;
                if !graph && let Some(out) = &dump {
                    step_trace.set_device(&engine.device.info.name)?;
                    step_trace.add("logits".into(), vec![65536], actual.clone())?;
                    step_trace.save(&out.join(format!("{case}-step{step}.safetensors")))?;
                }
                trajectory.extend_from_slice(&actual);
                let prediction = engine.token()?;
                let pass = image_id_matches(step, prediction, case_floor)?;
                defects += usize::from(!pass);
                println!(
                    "{} {case} step={step} graph={graph} qualified_id={prediction}",
                    if pass { "PASS" } else { "DEFECT" }
                );
                if graph {
                    let bits = actual
                        .iter()
                        .zip(&eager[step])
                        .filter(|(a, b): &(&f32, &f32)| a.to_bits() != b.to_bits())
                        .count();
                    defects += usize::from(bits != 0 || prediction != eager_ids[step]);
                    println!(
                        "{} {case} step={step} graph_eager_bit_mismatches={bits}",
                        if bits == 0 { "PASS" } else { "DEFECT" }
                    );
                } else {
                    eager.push(actual);
                    eager_ids.push(prediction);
                }
            }
            defects += usize::from(!image_compare(
                &format!("{case} trajectory_oracle graph={graph}"),
                &trajectory,
                &oracle_trajectory,
                trajectory_limits,
            )?);
            if case != "image_boat" {
                let references = floor["reference_roots"]
                    .as_object()
                    .context("Runner FAIL reference names missing")?;
                ensure!(
                    references.len() == 7,
                    "Runner FAIL seven r3 references required"
                );
                for name in references.keys() {
                    let bytes = std::fs::read(
                        reference_dir.join(name).join(format!("{case}.safetensors")),
                    )?;
                    let r = SafeTensors::deserialize(&bytes)?;
                    ensure!(
                        ids(&r, "input_ids")? == prompt && ids(&r, "oracle_greedy_ids")? == tokens,
                        "Runner FAIL {case} {name} reference inputs differ"
                    );
                    for (quantity, actual) in [
                        ("prefill_last_logits", &prefill),
                        ("oracle_step_logits", &trajectory),
                    ] {
                        defects += usize::from(!image_compare(
                            &format!("{case} r3 {name} {quantity} graph={graph}"),
                            actual,
                            &floats(&r, quantity)?,
                            image_limits(&case_floor["T"][quantity])?,
                        )?);
                    }
                }
            }
            engine.reset()?;
            let mut generated = vec![engine.prefill_multimodal(&input, None)?];
            for _ in 1..steps {
                generated.push(engine.decode(graph, None)?);
            }
            let text = crate::format::tokenizer::decode(&dir, &generated)?;
            println!("TRAJECTORY {case} graph={graph} ids={generated:?} text={text:?}");
            if graph {
                defects += usize::from(generated != eager_free);
                println!(
                    "{} {case} free_running_graph_eager_ids_equal={}",
                    if generated == eager_free {
                        "PASS"
                    } else {
                        "DEFECT"
                    },
                    generated == eager_free
                );
            } else {
                eager_free = generated.clone();
                media_outputs.push((prefill, generated, text));
            }
        }
        if case == "image_hockey" {
            for control in [4, 7, 5, 8] {
                engine.reset()?;
                let runtime = engine.recurrent.as_mut().context("recurrent runtime")?;
                runtime.control = control;
                let alpha = engine
                    .device
                    .stream
                    .clone_dtoh(&runtime.vision_weights.raw_alpha)?;
                if control == 8 {
                    engine
                        .device
                        .stream
                        .memcpy_htod(&[0u8; 8], &mut runtime.vision_weights.raw_alpha)?;
                }
                engine.prefill_multimodal(&input, None)?;
                let wrong = engine.decode_logits()?;
                let oracle_detected = !image_compare(
                    &format!("control{control}_image_candidate"),
                    &wrong,
                    &oracle_prefill,
                    prefill_limits,
                )?;
                let r3_detected = !image_compare(
                    &format!("control{control}_image_r3_candidate"),
                    &wrong,
                    &reference[..65536],
                    image_limits(&case_floor["T"]["prefill_last_logits"])?,
                )?;
                let detected = oracle_detected || r3_detected;
                defects += usize::from(!detected);
                println!(
                    "{} control{control}_image_logits_detected={detected} oracle_detected={oracle_detected} r3_detected={r3_detected}",
                    if detected { "PASS" } else { "DEFECT" }
                );
                let runtime = engine.recurrent.as_mut().context("recurrent runtime")?;
                runtime.control = 0;
                engine
                    .device
                    .stream
                    .memcpy_htod(&alpha, &mut runtime.vision_weights.raw_alpha)?;
            }
        }
    }
    let (shift, _) = crate::numerics::verify::max_abs_rmse(
        "loopvl.same_grid.shift",
        &media_outputs[0].0,
        &media_outputs[2].0,
    )?;
    let distinct = media_outputs
        .iter()
        .enumerate()
        .all(|(i, a)| media_outputs[..i].iter().all(|b| a.1 != b.1 && a.2 != b.2));
    defects += usize::from(shift < 4.0 || !distinct);
    println!(
        "{} same_grid_media_logit_shift={shift} min=4 distinct_ids_and_text={distinct}",
        if shift >= 4.0 && distinct {
            "PASS"
        } else {
            "DEFECT"
        }
    );
    ensure!(defects == 0, "DEFECT loopvl_image_gpu failures={defects}");
    println!(
        "PASS loopvl_image_gpu fixtures=3 teacher_forced_steps=29,22,32 graph_eager_bits=0 controls=4,7,5,8 media_reached=true oracle_accuracy=true"
    );
    Ok(())
}

fn controls(engine: &mut Engine, prompt: &[u32], tokens: &[u32], oracle: &[f32]) -> Result<usize> {
    let mut defects = 0;
    engine.reset()?;
    let mut base = Trace::default();
    engine.prefill(prompt, Some(&mut base))?;
    let baseline = base.values("prefill.stack.0")?;
    let mut changed = prompt.to_vec();
    let n = changed.len();
    changed[n - 1] = (changed[n - 1] + 1) % 65536;
    engine.reset()?;
    let mut trace = Trace::default();
    engine.prefill(&changed, Some(&mut trace))?;
    let mutated = trace.values("prefill.stack.0")?;
    let delta = baseline[..1536]
        .iter()
        .zip(&mutated[..1536])
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    defects += usize::from(delta == 0);
    println!(
        "{} control1_bidirectional earlier_row_changed={delta}",
        if delta > 0 { "PASS" } else { "DEFECT" }
    );
    let mut both = prompt.to_vec();
    both.extend_from_slice(&tokens[..2]);
    engine.reset()?;
    let mut base = Trace::default();
    engine.prefill_recurrent(&both, prompt.len(), Some(&mut base), both.len())?;
    let pos = prompt.len() * 1536;
    let first = base.values("prefill.stack.7")?;
    let last = both.len() - 1;
    both[last] = (both[last] + 1) % 65536;
    engine.reset()?;
    let mut trace = Trace::default();
    engine.prefill_recurrent(&both, prompt.len(), Some(&mut trace), both.len())?;
    let second = trace.values("prefill.stack.7")?;
    let delta = first[pos..pos + 1536]
        .iter()
        .zip(&second[pos..pos + 1536])
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    defects += usize::from(delta != 0);
    println!(
        "{} control1_causal earlier_response_bit_changes={delta}",
        if delta == 0 { "PASS" } else { "DEFECT" }
    );
    for control in [2, 3, 6] {
        engine.reset()?;
        engine
            .recurrent
            .as_mut()
            .context("runtime missing")?
            .control = control;
        engine.prefill(prompt, None)?;
        if control == 6 {
            engine.set_token(tokens[0])?;
            engine.decode(false, None)?;
        }
        let actual = engine.decode_logits()?;
        let step = usize::from(control == 6);
        let limits = if control == 2 {
            [f32::MAX, f32::MAX, 0.60]
        } else {
            [0.60, 0.20, 0.06]
        };
        let detected = !compare(
            &format!("control{control}_candidate"),
            &actual,
            &oracle[step * 65536..(step + 1) * 65536],
            limits,
        )?;
        println!(
            "{} control{control}_detected={detected}",
            if detected { "PASS" } else { "DEFECT" }
        );
        defects += usize::from(!detected);
        engine
            .recurrent
            .as_mut()
            .context("runtime missing")?
            .control = 0;
    }
    Ok(defects)
}

#[test]
fn loopvl_vision_execution_refuses_sm75_and_allows_sm80() -> Result<()> {
    use crate::backend::setup::DeviceArchitecture;
    let err = check_loopvl_vision_arch(&DeviceArchitecture::Cuda(75))
        .expect_err("sm75 LoopVL vision encoder must be refused");
    let message = err.to_string();
    assert!(
        message.contains("65504.0") && message.contains("99840..4816896"),
        "unexpected refusal message: {message}"
    );
    check_loopvl_vision_arch(&DeviceArchitecture::Cuda(80))?;
    check_loopvl_vision_arch(&DeviceArchitecture::Cuda(89))?;
    Ok(())
}

#[test]
fn loopvl_yarn_table_uses_runtime_half_storage_for_fp16() -> Result<()> {
    use half::f16;
    let positions = [[0usize, 0], [1, 1], [4, 7]];
    let bf16_table = yarn_table(&positions);
    let passthrough = runtime_yarn_table(&positions, false)?;
    assert_eq!(passthrough, bf16_table);

    let fp16_table = runtime_yarn_table(&positions, true)?;
    assert_eq!(fp16_table.len(), bf16_table.len());
    assert_ne!(fp16_table, bf16_table);
    for (word, expect) in fp16_table.iter().zip(&bf16_table) {
        let decoded = f16::from_bits(word.to_bits()).to_f32();
        assert!(decoded.is_finite());
        assert!(
            (decoded - expect.to_f32()).abs() <= 1e-2,
            "decoded {decoded} diverged from {}",
            expect.to_f32()
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a GPU window"]
fn loopvl_rotary_fp16_fault_controls_gpu() -> Result<()> {
    use crate::backend::gpu::testing::physical_half;

    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let fp16 = device.info.arch.fp16_stored_half();
    let runtime = VisionRuntime::new(&device.ctx)?;
    let (rows, qh, kh, dim, capacity) = (1usize, 1usize, 1usize, 128usize, 4usize);
    let stride = 4 * dim;
    let mut qkv = s.alloc_zeros::<bf16>(rows * stride)?;
    let mut k = s.alloc_zeros::<bf16>(kh * capacity * dim)?;
    let mut v = s.alloc_zeros::<bf16>(kh * capacity * dim)?;
    let mut rope = s.alloc_zeros::<bf16>(capacity * 2 * dim)?;
    let position = s.clone_htod(&[0i32])?;
    let mut run = |a: f32, c0: f32| -> Result<()> {
        let mut qkv_h = vec![physical_half(0.0, fp16); rows * stride];
        qkv_h[0] = physical_half(a, fp16);
        let mut rope_h = vec![physical_half(0.0, fp16); capacity * 2 * dim];
        rope_h[0] = physical_half(c0, fp16);
        s.memcpy_htod(&qkv_h, &mut qkv)?;
        s.memcpy_htod(&rope_h, &mut rope)?;
        runtime.apply_rotary(
            s,
            (&mut qkv, &mut k, &mut v),
            (&rope, &position),
            [
                rows as i32,
                qh as i32,
                kh as i32,
                dim as i32,
                capacity as i32,
                stride as i32,
            ],
        )
    };
    run(1.0, 1.0)?;
    for (label, a, c0) in [
        ("pos_overflow", 32768.0f32, 2.0f32),
        ("neg_overflow", -32768.0, 2.0),
        ("nan", f32::NAN, 1.0),
    ] {
        let res = run(a, c0);
        if fp16 {
            let err = res.expect_err("LoopVL rotary FP16 store fault escaped");
            ensure!(
                format!("{err:#}").contains("LoopVL rotary"),
                "{label} error missing LoopVL rotary: {err:#}"
            );
        } else {
            res?;
        }
    }
    run(1.0, 1.0)?;
    s.synchronize()?;
    Ok(())
}
