use super::*;

/// AdaLN projections read once from disk, eager. Candidate rows of every block and step against the FP32 replay
/// on the addressed rows, within the frozen `A.adaln.*` thresholds; control: the same rows scored against the
/// replay's video/audio-swapped rows must leave a threshold.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MODEL, FF_H3_CAPTURE (BF16 run, --capture-adaln), FF_H3_REPLAY (its FP32 replay with the adaln stage), FF_H3_THRESHOLDS (frozen JSON)"]
fn adaln_table_matches_the_fp32_replay() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let path = |key: &str| {
        std::env::var_os(key)
            .map(PathBuf::from)
            .with_context(|| format!("{key} missing"))
    };
    let model = path("FF_MODEL")?;
    let capture = path("FF_H3_CAPTURE")?;
    let thresholds: serde_json::Value =
        serde_json::from_slice(&fs::read(path("FF_H3_THRESHOLDS")?)?)?;
    let thresholds = &thresholds["thresholds"];
    let spec = H3Spec::read(&model)?;
    let transformer = model.join("transformer");
    let checkpoint = MappedCheckpoint::open_component(&transformer, "diffusion_pytorch_model")?;
    let manifest = checkpoint.minimax_h3_manifest(&spec)?;

    let layout = capture_layout(&spec, &capture)?;
    let plan: Vec<RowTimesteps> =
        row_timestep_plan(&layout, &Schedule::new(9, 6.0)?, &Schedule::new(9, 3.0)?)?;
    let adaln = AdalnPlan::build(&layout, &plan)?;
    let replay_map = mapped(&path("FF_H3_REPLAY")?.join("replay.safetensors"))?;
    let replay = SafeTensors::deserialize(&replay_map)?;
    let width = 6 * spec.hidden;
    let norm = 2 * spec.hidden;
    for (k, step) in plan.iter().enumerate() {
        for layer in 0..spec.layers {
            let name = format!("adaln.block{layer}.step{k}");
            let view = replay
                .tensor(&name)
                .with_context(|| format!("lacks {name}"))?;
            ensure!(
                matches!(view.dtype(), Dtype::BF16 | Dtype::F32 | Dtype::I64)
                    && view.shape() == [step.timesteps.len() * 3, width],
                "{name} shape {:?} {:?}",
                view.dtype(),
                view.shape()
            );
        }
        let name = format!("adaln.norm_out.step{k}");
        let view = replay
            .tensor(&name)
            .with_context(|| format!("lacks {name}"))?;
        ensure!(
            matches!(view.dtype(), Dtype::BF16 | Dtype::F32 | Dtype::I64),
            "{name}: unsupported dtype {:?}",
            view.dtype()
        );
    }

    let device = Device::new(0)?;
    let ops = Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let runtime = std::env::temp_dir().join(format!("ff-h3-adaln-{}", std::process::id()));
    fs::create_dir(&runtime)?;
    let mut blas = open_blas(
        &device,
        &ops,
        &runtime,
        Rc::new(Closure::new(true, "MiniMax-H3 AdaLN gate".into())),
    )?;
    let table = AdalnTable::build(&device, &mut blas, &transformer, &manifest, &spec, &adaln)?;
    let blocks: Vec<f64> = device
        .stream
        .clone_dtoh(&table.blocks)?
        .into_iter()
        .map(|v| f64::from(v.to_f32()))
        .collect();
    let norm_out: Vec<f64> = device
        .stream
        .clone_dtoh(&table.norm_out)?
        .into_iter()
        .map(|v| f64::from(v.to_f32()))
        .collect();
    fs::remove_dir(&runtime)?;

    let global = |t: f32| adaln.timesteps.partition_point(|&v| v < t);
    let (mut checked, mut worst, mut control_failed) = (0usize, [0f64, 0f64, 1f64], false);
    for (k, step) in plan.iter().enumerate() {
        let mut rows: Vec<u32> = step
            .indices
            .iter()
            .zip(&layout.token_tags)
            .map(|(&t, &tag)| t * MODALITIES + u32::from(tag))
            .collect();
        rows.sort_unstable();
        rows.dedup();
        let pair = |row: u32| {
            let t = global(step.timesteps[(row / MODALITIES) as usize]) as u32;
            let key = (t, (row % MODALITIES) as u8);
            adaln.pairs.binary_search(&key).ok()
        };
        for layer in 0..spec.layers {
            let name = format!("adaln.block{layer}.step{k}");
            let (reference, _) = decoded(&replay, &name)?;
            let (mut candidate, mut expected, mut swapped) = (vec![], vec![], vec![]);
            for &row in &rows {
                let p = pair(row).with_context(|| format!("{name} row {row} has no pair"))?;
                let c = &blocks[(layer * adaln.pairs.len() + p) * width..][..width];
                candidate.extend_from_slice(c);
                expected.extend_from_slice(&reference[row as usize * width..][..width]);
                let tag = row % MODALITIES;
                if tag != 1 {
                    let other = row - tag + (2 - tag);
                    swapped.push((
                        c.to_vec(),
                        reference[other as usize * width..][..width].to_vec(),
                    ));
                }
            }
            let threshold = &thresholds[format!("A.{name}")];
            let d = distance(&candidate, &expected)?;
            ensure!(within(d, threshold)?, "{name} {d:?} outside {threshold}");
            let (c, r): (Vec<f64>, Vec<f64>) = swapped
                .iter()
                .flat_map(|(c, r)| c.iter().copied().zip(r.iter().copied()))
                .unzip();
            control_failed |= !within(distance(&c, &r)?, threshold)?;
            worst = [worst[0].max(d[0]), worst[1].max(d[1]), worst[2].min(d[2])];
            checked += 1;
        }
        let name = format!("adaln.norm_out.step{k}");
        let (reference, _) = decoded(&replay, &name)?;
        let mut used: Vec<u32> = step.indices.clone();
        used.sort_unstable();
        used.dedup();
        let (mut candidate, mut expected) = (vec![], vec![]);
        for &t in &used {
            let g = global(step.timesteps[t as usize]);
            candidate.extend_from_slice(&norm_out[g * norm..][..norm]);
            expected.extend_from_slice(&reference[t as usize * norm..][..norm]);
        }
        let d = distance(&candidate, &expected)?;
        let threshold = &thresholds[format!("A.{name}")];
        ensure!(within(d, threshold)?, "{name} {d:?} outside {threshold}");
        checked += 1;
    }
    ensure!(
        control_failed,
        "video/audio tag-swap control stayed within thresholds"
    );
    println!(
        "H3_ADALN_GATE PASS tables={checked} worst_max_abs={:.6e} worst_rel_rms={:.6e} worst_cosine={:.9} control=FAIL_AS_REQUIRED",
        worst[0], worst[1], worst[2]
    );
    Ok(())
}

#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn lora_update_matches_eager_rounds() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let kernels = BlockKernels::new(&device)?;
    let stream = &device.stream;
    let encode = |v: f32| {
        if kernels.fp16_store {
            bf16::from_bits(half::f16::from_f32(v).to_bits())
        } else {
            bf16::from_f32(v)
        }
    };
    let round = |v: f32| {
        if kernels.fp16_store {
            half::f16::from_f32(v).to_f32()
        } else {
            bf16::from_f32(v).to_f32()
        }
    };
    let ulp = if kernels.fp16_store {
        1.0 / 64.0
    } else {
        1.0 / 8.0
    };
    for (rows, output, slice, scale_probe) in [
        (40045, 7168, Some(0), false),
        (40045, 7168, Some(1), false),
        (40045, 7168, Some(2), false),
        (40045, 5376, None, false),
        (40045, 28672, None, false),
        (1327, 7168, Some(2), false),
        (1327, 5376, None, false),
        (664, 28672, None, false),
        (663, 5376, None, true),
    ] {
        let rank = 128;
        let pitch = if slice.is_some() { 3 * rank } else { rank };
        let offset = slice.unwrap_or(0) * rank;
        let scale = if scale_probe { 3.0 / 32.0 } else { 1.0 / 16.0 };
        let first = if scale_probe { 16.0 + ulp } else { 16.0 };
        let second = if scale_probe { 0.0 } else { ulp / 4.0 };
        let base = -round(first * scale);
        let sign = |i: usize| if (i * 37) % 251 < 125 { 1.0 } else { -1.0 };
        let mut a = vec![encode(-3.0); rows * pitch];
        for (row, values) in a.chunks_exact_mut(pitch).enumerate() {
            let x = &mut values[offset..offset + rank];
            x.fill(encode(0.0));
            let k = row * 31 % 64;
            x[k] = encode(sign(row));
            x[k + 64] = encode(sign(row));
        }
        let weight = |i: usize| {
            let magnitude = if i % rank < 64 {
                first
            } else if sign(i) == sign(i - 64) {
                second
            } else {
                2.0 * second
            };
            sign(i) * magnitude
        };
        let weights = (0..output * rank)
            .map(|i| encode(weight(i)))
            .collect::<Vec<_>>();
        let w = stream.clone_htod(&weights)?;
        let x = stream.clone_htod(&a)?;
        let y = stream.clone_htod(&vec![encode(base); rows * output])?;
        kernels.lora_update(
            stream,
            matrix(&w, stream, output, rank)?,
            rows_view(&x, stream, offset, rows, rank, pitch)?,
            &mut TensorMut(matrix(&y, stream, rows, output)?),
            scale,
        )?;
        let actual = stream.clone_dtoh(&y)?;
        let mut control = 0usize;
        for (row, values) in actual.chunks_exact(output).enumerate() {
            let k = row * 31 % 64;
            for (col, value) in values.iter().enumerate() {
                let idx = col * rank + k;
                let dot = sign(row) * (weight(idx) + weight(idx + 64));
                let expected = encode(base + round(round(dot) * scale));
                control += usize::from(expected.to_bits() != encode(base + dot * scale).to_bits());
                ensure!(
                    value.to_bits() == expected.to_bits(),
                    "LoRA [{row},{col}] pitch={pitch} scale={scale} got {value:?}, expected {expected:?}"
                );
            }
        }
        ensure!(control > 0, "combined update control missed scale={scale}");
        println!(
            "H3_LORA_ROUNDS PASS rows={rows} output={output} pitch={pitch} offset={offset} scale={scale} words={} control={control}",
            actual.len()
        );
    }
    if BlockKernels::uses_rounded_update_64x128(&device.info.arch) {
        verify_lora_update_64x128_parity_and_guards(&device, &kernels)?;
    }
    #[cfg(feature = "cuda")]
    if matches!(
        device.info.arch,
        crate::backend::setup::DeviceArchitecture::Cuda(80 | 86 | 89)
    ) {
        verify_fused_lora(&device, &kernels)?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn verify_fused_lora(device: &Device, kernels: &BlockKernels) -> Result<()> {
    let s = &device.stream;
    let module = cubin::module(&device.ctx, "gemm_skinny")?;
    let qkv = module.load_function("rounded_update_rms_rotary_qkv")?;
    let gate = module.load_function("rounded_update_silu_mul")?;
    let data = |count: usize, seed: usize| -> Result<CudaSlice<bf16>> {
        let pattern: Vec<_> = (0..count.min(524287))
            .map(|i| {
                let x = (i + seed).wrapping_mul(2654435761);
                bf16::from_f32(((x ^ (x >> 13)) % 1009) as f32 / 512.0 - 1.0)
            })
            .collect();
        let mut a = s.alloc_zeros(count)?;
        for off in (0..count).step_by(pattern.len()) {
            let n = pattern.len().min(count - off);
            s.memcpy_htod(&pattern[..n], &mut a.slice_mut(off..off + n))?;
        }
        Ok(a)
    };
    let compare =
        |name: &str, a: &CudaSlice<bf16>, b: &CudaSlice<bf16>, negative: bool| -> Result<()> {
            ensure!(a.len() == b.len(), "extent");
            let mut differences = 0;
            for start in (0..a.len()).step_by(1 << 20) {
                let span = start..a.len().min(start + (1 << 20));
                let x = s.clone_dtoh(&a.slice(span.clone()))?;
                let y = s.clone_dtoh(&b.slice(span))?;
                ensure!(
                    x.iter().chain(&y).all(|v| v.is_finite()),
                    "nonfinite {name}"
                );
                differences += x
                    .iter()
                    .zip(y)
                    .filter(|(l, r)| l.to_bits() != r.to_bits())
                    .count();
            }
            println!(
                "H3_FUSED_UPDATE {name} words={} control={negative} differences={differences}",
                a.len()
            );
            ensure!(
                (differences != 0) == negative,
                "{name} mismatches={differences} control={negative}"
            );
            Ok(())
        };
    for (rows, heads, rank, rotary, f) in [
        (67_usize, 3_usize, 72_usize, 64_usize, 192_usize),
        (39740, 56, 128, 96, 14336),
    ] {
        let d = 128;
        let width = heads * d;
        let scale = 0.09375_f32;
        let n = rows as i32;
        let grid = |x: usize, y: usize, z: u32| LaunchConfig {
            grid_dim: (x as u32, y as u32, z),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let norm = grid((rows * heads).div_ceil(32), 1, 1);
        {
            let a = data(rows * rank * 3, 11)?;
            let w = [
                data(width * rank, 17)?,
                data(width * rank, 23)?,
                data(width * rank, 29)?,
            ];
            let base = [
                data(rows * width, 31)?,
                data(rows * width, 37)?,
                data(rows * width, 41)?,
            ];
            let (g, h, t) = (data(d, 43)?, data(d, 47)?, data(rows * rotary, 53)?);
            let mut qr = s.alloc_zeros::<bf16>(rows * width)?;
            let mut kr = s.alloc_zeros::<bf16>(rows * width)?;
            let mut vr = s.alloc_zeros::<bf16>(rows * width)?;
            let mut q = s.clone_dtod(&base[0])?;
            let mut k = s.alloc_zeros::<bf16>(rows * width)?;
            let mut v = s.alloc_zeros::<bf16>(rows * width)?;
            let mut run = |q: &mut CudaSlice<bf16>, weight: &CudaSlice<bf16>| -> Result<()> {
                unsafe {
                    s.launch_builder(&qkv)
                        .arg(weight)
                        .arg(&w[1])
                        .arg(&w[2])
                        .arg(&a)
                        .arg(q)
                        .arg(&base[1])
                        .arg(&base[2])
                        .arg(&mut k)
                        .arg(&mut v)
                        .arg(&g)
                        .arg(&h)
                        .arg(&t)
                        .arg(&n)
                        .arg(&(width as i32))
                        .arg(&(rank as i32))
                        .arg(&scale)
                        .arg(&(rotary as i32))
                        .arg(&1e-5_f32)
                        .launch(grid(heads, rows.div_ceil(64), 3))?;
                }
                Ok(())
            };
            let negative = if heads == 3 {
                let mut other = s.clone_dtod(&base[0])?;
                let mut wrong = s.clone_dtoh(&w[0])?;
                wrong.rotate_left(d * rank);
                run(&mut other, &s.clone_htod(&wrong)?)?;
                Some(other)
            } else {
                None
            };
            run(&mut q, &w[0])?;
            for i in 0..3 {
                kernels.lora_update(
                    s,
                    matrix(&w[i], s, width, rank)?,
                    rows_view(&a, s, i * rank, rows, rank, 3 * rank)?,
                    &mut TensorMut(matrix(&base[i], s, rows, width)?),
                    scale,
                )?;
            }
            unsafe {
                s.launch_builder(&kernels.rotary_q)
                    .arg(&base[0])
                    .arg(&g)
                    .arg(&mut qr)
                    .arg(&t)
                    .arg(&0_i32)
                    .arg(&n)
                    .arg(&(heads as i32))
                    .arg(&(d as i32))
                    .arg(&(rotary as i32))
                    .arg(&n)
                    .arg(&1e-5_f32)
                    .launch(norm)?;
                s.launch_builder(&kernels.rotary_kv)
                    .arg(&base[1])
                    .arg(&h)
                    .arg(&base[2])
                    .arg(&mut kr)
                    .arg(&mut vr)
                    .arg(&t)
                    .arg(&0_i32)
                    .arg(&n)
                    .arg(&(heads as i32))
                    .arg(&(d as i32))
                    .arg(&(rotary as i32))
                    .arg(&n)
                    .arg(&1e-5_f32)
                    .launch(norm)?;
            }
            compare("K", &kr, &k, false)?;
            compare("V", &vr, &v, false)?;
            compare("Q", &qr, &q, false)?;
            if let Some(other) = negative {
                compare("Q shifted one head", &qr, &other, true)?;
            }
        }
        let a = data(rows * rank, 59)?;
        let w = data(2 * f * rank, 61)?;
        let y = data(rows * 2 * f, 67)?;
        let mut out = s.alloc_zeros::<bf16>(rows * f)?;
        let mut reference = s.alloc_zeros::<bf16>(rows * f)?;
        let run = |weights: &CudaSlice<bf16>, out: &mut CudaSlice<bf16>| -> Result<()> {
            unsafe {
                s.launch_builder(&gate)
                    .arg(weights)
                    .arg(&a)
                    .arg(&y)
                    .arg(&n)
                    .arg(&((2 * f) as i32))
                    .arg(&(rank as i32))
                    .arg(&scale)
                    .arg(out)
                    .launch(grid(f / 64, rows.div_ceil(64), 1))?;
            }
            Ok(())
        };
        run(&w, &mut out)?;
        let negative = if heads == 3 {
            let mut other = s.alloc_zeros(rows * f)?;
            let mut wrong = s.clone_dtoh(&w)?;
            wrong.rotate_left(64 * rank);
            run(&s.clone_htod(&wrong)?, &mut other)?;
            Some(other)
        } else {
            None
        };
        kernels.lora_update(
            s,
            matrix(&w, s, 2 * f, rank)?,
            matrix(&a, s, rows, rank)?,
            &mut TensorMut(matrix(&y, s, rows, 2 * f)?),
            scale,
        )?;
        unsafe {
            s.launch_builder(&kernels.swiglu)
                .arg(&y)
                .arg(&mut reference)
                .arg(&n)
                .arg(&(f as i32))
                .arg(&3_i32)
                .launch(flat(rows * f / 8))?;
        }
        compare("FFN", &reference, &out, false)?;
        if let Some(other) = negative {
            compare("FFN shifted tile", &reference, &other, true)?;
        }
    }
    Ok(())
}

fn verify_lora_update_64x128_parity_and_guards(
    device: &Device,
    kernels: &BlockKernels,
) -> Result<()> {
    let stream = &device.stream;
    let base_fn =
        cubin::module(&device.ctx, "gemm_skinny")?.load_function("gemm_rounded_update")?;
    let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next_bf16 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let v = f32::from(i16::try_from(rng % 2001).unwrap_or(0) - 1000) / 1024.0;
        bf16::from_f32(v)
    };
    for (rows, output, rank, pitch, offset) in [
        (1029usize, 7168usize, 128usize, 384usize, 128usize),
        (131, 130, 128, 128, 0),
        (131, 256, 72, 72, 0),
    ] {
        let w_host: Vec<bf16> = (0..output * rank).map(|_| next_bf16()).collect();
        let x_host: Vec<bf16> = (0..rows * pitch).map(|_| next_bf16()).collect();
        let y_init: Vec<bf16> = (0..rows * output).map(|_| next_bf16()).collect();
        let w = stream.clone_htod(&w_host)?;
        let x = stream.clone_htod(&x_host)?;
        let y_base = stream.clone_htod(&y_init)?;
        let y_cand = stream.clone_htod(&y_init)?;
        let scale = 0.0625f32;
        let w_t = matrix(&w, stream, output, rank)?;
        let x_t = rows_view(&x, stream, offset, rows, rank, pitch)?;
        let y_base_t = matrix(&y_base, stream, rows, output)?;
        let cfg = LaunchConfig {
            grid_dim: (
                u32::try_from(output)?.div_ceil(64),
                u32::try_from(rows)?.div_ceil(64),
                1,
            ),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let rows_i = i32::try_from(rows)?;
        let output_i = i32::try_from(output)?;
        let rank_i = i32::try_from(rank)?;
        let pitch_i = i32::try_from(pitch)?;
        unsafe {
            stream
                .launch_builder(&base_fn)
                .arg(&w_t.ptr)
                .arg(&x_t.ptr)
                .arg(&y_base_t.ptr)
                .arg(&rows_i)
                .arg(&output_i)
                .arg(&rank_i)
                .arg(&pitch_i)
                .arg(&scale)
                .launch(cfg)?;
        }
        kernels.lora_update(
            stream,
            w_t,
            x_t,
            &mut TensorMut(matrix(&y_cand, stream, rows, output)?),
            scale,
        )?;
        let base_out = stream.clone_dtoh(&y_base)?;
        let cand_out = stream.clone_dtoh(&y_cand)?;
        let diffs = base_out
            .iter()
            .zip(&cand_out)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        ensure!(
            diffs == 0,
            "gemm_rounded_update_64x128 parity mismatch rows={rows} output={output} rank={rank} pitch={pitch} offset={offset} diffs={diffs}"
        );
        if pitch > rank {
            let y_scale = stream.clone_htod(&y_init)?;
            kernels.lora_update(
                stream,
                matrix(&w, stream, output, rank)?,
                rows_view(&x, stream, offset, rows, rank, pitch)?,
                &mut TensorMut(matrix(&y_scale, stream, rows, output)?),
                scale * 1.125,
            )?;
            let scale_out = stream.clone_dtoh(&y_scale)?;
            let scale_diffs = base_out
                .iter()
                .zip(&scale_out)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            ensure!(scale_diffs > 0, "perturbed scale control produced 0 diffs");

            let y_shift = stream.clone_htod(&y_init)?;
            kernels.lora_update(
                stream,
                matrix(&w, stream, output, rank)?,
                rows_view(&x, stream, 0, rows, rank, pitch)?,
                &mut TensorMut(matrix(&y_shift, stream, rows, output)?),
                scale,
            )?;
            let shift_out = stream.clone_dtoh(&y_shift)?;
            let shift_diffs = base_out
                .iter()
                .zip(&shift_out)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            ensure!(shift_diffs > 0, "shifted X offset control produced 0 diffs");
        }
    }

    // Unqualified rank and pitch must error explicitly without fallback.
    let bad_w = stream.alloc_zeros::<bf16>(128 * 4)?;
    let bad_x = stream.alloc_zeros::<bf16>(64 * 4)?;
    let bad_y = stream.alloc_zeros::<bf16>(64 * 128)?;
    ensure!(
        kernels
            .lora_update(
                stream,
                matrix(&bad_w, stream, 128, 4)?,
                rows_view(&bad_x, stream, 0, 64, 4, 4)?,
                &mut TensorMut(matrix(&bad_y, stream, 64, 128)?),
                0.0625,
            )
            .is_err(),
        "rank=4 must fail explicitly on gemm_rounded_update_64x128"
    );
    let bad_wp = stream.alloc_zeros::<bf16>(128 * 8)?;
    let bad_xp = stream.alloc_zeros::<bf16>(64 * 10)?;
    ensure!(
        kernels
            .lora_update(
                stream,
                matrix(&bad_wp, stream, 128, 8)?,
                rows_view(&bad_xp, stream, 0, 64, 8, 10)?,
                &mut TensorMut(matrix(&bad_y, stream, 64, 128)?),
                0.0625,
            )
            .is_err(),
        "pitch=10 must fail explicitly on gemm_rounded_update_64x128"
    );
    Ok(())
}

#[test]
fn rounded_update_64x128_selects_qualified_cuda_archs_only() {
    use crate::backend::setup::DeviceArchitecture as Arch;
    assert!(BlockKernels::uses_rounded_update_64x128(&Arch::Cuda(89)));
    assert!(BlockKernels::uses_rounded_update_64x128(&Arch::Cuda(121)));
    for sm in [75, 80, 86, 90, 120] {
        assert!(
            !BlockKernels::uses_rounded_update_64x128(&Arch::Cuda(sm)),
            "unqualified sm_{sm} must keep legacy gemm_rounded_update"
        );
    }
    assert!(!BlockKernels::uses_rounded_update_64x128(&Arch::Hip(
        "gfx1100".into()
    )));
    assert!(!BlockKernels::uses_rounded_update_64x128(&Arch::Hip(
        "gfx1151".into()
    )));
    assert!(!BlockKernels::uses_rounded_update_64x128(&Arch::Tpu(
        "v6e".into()
    )));
}

#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MODEL, FF_H3_LORA, FF_H3_CAPTURE"]
fn ffn_lora_is_row_count_invariant() -> Result<()> {
    use crate::backend::setup::LinearShape;
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let path = |key| {
        std::env::var_os(key)
            .map(PathBuf::from)
            .with_context(|| format!("{key} missing"))
    };
    let spec = H3Spec::read(&path("FF_MODEL")?)?;
    let file = path("FF_H3_LORA")?;
    let dir = file.parent().context("LoRA directory")?;
    let stem = file
        .file_stem()
        .and_then(|s| s.to_str())
        .context("LoRA stem")?;
    let (manifest, adapter) =
        MappedCheckpoint::open_component(dir, stem)?.minimax_h3_lora_manifest(&spec)?;
    let captured = fs::read(path("FF_H3_CAPTURE")?.join("lora_a_up_input.bf16"))?;
    ensure!(
        captured.len() == 1511 * spec.hidden * 2,
        "captured input must be [1511,hidden] BF16"
    );
    let device = Device::new(0)?;
    let ops = Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let stream = &device.stream;
    let runtime = std::env::temp_dir().join(format!("ff-h3-row-gate-{}", std::process::id()));
    fs::create_dir(&runtime)?;
    let partitions: Vec<usize> = serde_json::from_slice(&fs::read(
        path("FF_H3_CAPTURE")?.join("row_partitions.json"),
    )?)?;
    ensure!(
        partitions.contains(&1008)
            && partitions.contains(&1511)
            && partitions.iter().all(|&n| n > 0 && n <= 60_431),
        "row partitions must cover the discriminator within production extents"
    );
    let total = *partitions.iter().max().context("row partitions empty")?;
    let mut source = Source::new(dir, &manifest, device.info.arch.fp16_stored_half());
    {
        let rows = 664;
        let weights = source.tensor::<bf16>(
            stream,
            "token_refiner.refiner_blocks.0.ff.net.0.proj.lora_A.default.weight",
            adapter.rank * spec.hidden,
        )?;
        let bytes = fs::read(path("FF_H3_CAPTURE")?.join("refiner_a_up_input.bf16"))?;
        ensure!(
            bytes.len() == rows * spec.hidden * 2,
            "refiner common input must be [664,hidden] BF16"
        );
        let host: Vec<bf16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16::from_le_bytes(*b))
            .collect();
        ensure!(
            host.iter().all(|v| v.is_finite()),
            "RUNNER_FAIL nonfinite refiner input"
        );
        let input = upload_runtime_half(
            stream,
            device.info.arch.fp16_stored_half(),
            "block_hidden",
            &host,
        )?;
        let output = stream.alloc_zeros::<bf16>(rows * adapter.rank)?;
        let preservation = open_blas(
            &device,
            &ops,
            &runtime,
            Rc::new(Closure::new(true, "ordinary row preservation".into())),
        )?;
        preservation.prepare_fixed(rows as u32, adapter.rank as u32, spec.hidden as u32)?;
        let shape = LinearShape {
            rows,
            output: adapter.rank,
            input: spec.hidden,
        };
        let ordinary = || -> Result<Vec<bf16>> {
            preservation.linear_typed(
                crate::plan::op_contract::ExecutionPhase::Prefill,
                crate::backend::gpu::ops::linear::LinearWeightRef::Bf16(matrix(
                    &weights,
                    stream,
                    adapter.rank,
                    spec.hidden,
                )?),
                matrix(&input, stream, rows, spec.hidden)?,
                &mut TensorMut(matrix(&output, stream, rows, adapter.rank)?),
            )?;
            stream
                .clone_dtoh(&output)
                .context("copy ordinary low-rank output to host")
        };
        let expected = ordinary()?;
        let before = preservation.bound_plan_receipt()?;
        preservation.bind_row_family(LinearShape {
            rows: FFN_CHUNK_ROWS,
            ..shape
        })?;
        preservation.bind_workspace(preservation.fixed_workspace(shape, true)?)?;
        for executed_family in [false, true] {
            if executed_family {
                preservation.linear_row_family(
                    matrix(&weights, stream, adapter.rank, spec.hidden)?,
                    matrix(&input, stream, rows, spec.hidden)?,
                    &mut TensorMut(matrix(&output, stream, rows, adapter.rank)?),
                    1.0,
                    0.0,
                )?;
            }
            let actual = ordinary()?;
            ensure!(
                actual.iter().all(|v| v.is_finite()),
                "RUNNER_FAIL nonfinite ordinary output"
            );
            let differences = expected
                .iter()
                .zip(&actual)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            println!(
                "H3_ORDINARY_PRESERVATION rows={rows} elements={} family_executed={executed_family} bit_differences={differences}",
                expected.len()
            );
            ensure!(
                differences == 0,
                "DEFECT ordinary route changed after row-family binding"
            );
        }
        let after = preservation.bound_plan_receipt()?;
        let ordinary_after: Vec<_> = after["lt"]
            .as_array()
            .context("plan list missing")?
            .iter()
            .filter(|p| p["row_family"] == false)
            .cloned()
            .collect();
        ensure!(
            before["lt"] == serde_json::to_value(ordinary_after)?,
            "DEFECT ordinary plan identity changed"
        );
        println!(
            "H3_ORDINARY_PRESERVATION_GATE PASS before_after_binding=true after_family_execution=true bit_difference_limit=0"
        );
    }
    let kernels = BlockKernels::new(&device)?;
    let mut cells = 0;
    for (name, output, input, accumulate) in [
        ("ff.net.0.proj.lora_A", adapter.rank, spec.hidden, false),
        ("ff.net.2.lora_A", adapter.rank, spec.ffn, false),
        ("ff.net.0.proj.lora_B", 2 * spec.ffn, adapter.rank, true),
        ("ff.net.2.lora_B", spec.hidden, adapter.rank, true),
    ] {
        let weight = source.tensor::<bf16>(
            stream,
            &format!("transformer_blocks.0.{name}.default.weight"),
            output * input,
        )?;
        let host: Vec<bf16> = if name == "ff.net.0.proj.lora_A" {
            captured
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16::from_le_bytes(*b))
                .cycle()
                .take(total * input)
                .collect()
        } else {
            (0..total * input)
                .map(|i| bf16::from_f32((((i * 37 + i / input * 11) % 251) as f32 - 125.0) / 127.0))
                .collect()
        };
        let x = upload_runtime_half(
            stream,
            device.info.arch.fp16_stored_half(),
            "block_hidden",
            &host,
        )?;
        let initial: Vec<bf16> = (0..total * output)
            .map(|i| bf16::from_f32(((i * 19 % 257) as f32 - 128.0) / 131.0))
            .collect();
        let make_blas = || {
            open_blas(
                &device,
                &ops,
                &runtime,
                Rc::new(Closure::new(true, "FFN row invariance".into())),
            )
        };
        let fixed = make_blas()?;
        if !accumulate {
            fixed.bind_row_family(LinearShape {
                rows: FFN_CHUNK_ROWS,
                output,
                input,
            })?;
        }
        let heuristic = make_blas()?;
        let shape = |rows| LinearShape {
            rows,
            output,
            input,
        };
        let mut workspace = 0;
        let mut fixed_ids = std::collections::BTreeSet::new();
        if !accumulate {
            for &chunk in &partitions {
                for rows in [chunk, total % chunk].into_iter().filter(|&r| r > 0) {
                    workspace = workspace.max(fixed.fixed_workspace(shape(rows), true)?);
                    fixed_ids.insert(fixed.row_family_identity(shape(rows))?);
                    heuristic.prepare_fixed(
                        u32::try_from(rows)?,
                        u32::try_from(output)?,
                        u32::try_from(input)?,
                    )?;
                }
            }
            ensure!(
                fixed_ids.len() == 1,
                "DEFECT LoRA row-family identity count={} for {name}",
                fixed_ids.len()
            );
        }
        let composition = if accumulate {
            let width = if output == 2 * spec.ffn {
                spec.hidden
            } else {
                spec.ffn
            };
            let key = name.replace("lora_B", "lora_A");
            let a = source.tensor::<bf16>(
                stream,
                &format!("transformer_blocks.0.{key}.default.weight"),
                input * width,
            )?;
            let values: Vec<bf16> = (0..total * width)
                .map(|i| bf16::from_f32((((i * 37 + i / width * 11) % 251) as f32 - 125.0) / 127.0))
                .collect();
            let raw = upload_runtime_half(
                stream,
                device.info.arch.fp16_stored_half(),
                "block_hidden",
                &values,
            )?;
            fixed.bind_row_family(LinearShape {
                rows: FFN_CHUNK_ROWS,
                output: input,
                input: width,
            })?;
            let mut composed_ids = std::collections::BTreeSet::new();
            for &chunk in &partitions {
                for rows in [chunk, total % chunk].into_iter().filter(|&r| r > 0) {
                    let lora_a = LinearShape {
                        rows,
                        output: input,
                        input: width,
                    };
                    workspace = workspace.max(fixed.fixed_workspace(lora_a, true)?);
                    composed_ids.insert(fixed.row_family_identity(lora_a)?);
                }
            }
            ensure!(
                composed_ids.len() == 1,
                "DEFECT composed LoRA-A row-family identity count={} for {name}",
                composed_ids.len()
            );
            Some((a, raw, width))
        } else {
            None
        };
        fixed.bind_workspace(workspace)?;
        let run = |blas: &Blas,
                   chunk: usize,
                   graph: bool,
                   fixed_b: bool,
                   composed: bool|
         -> Result<Vec<bf16>> {
            let y = upload_runtime_half(
                stream,
                device.info.arch.fp16_stored_half(),
                "block_hidden",
                &initial,
            )?;
            let intermediate = stream.alloc_zeros::<bf16>(total * input)?;
            let launch = || -> Result<()> {
                for start in (0..total).step_by(chunk) {
                    let rows = chunk.min(total - start);
                    let w = matrix(&weight, stream, output, input)?;
                    let x = if composed {
                        let (a, raw, width) =
                            composition.as_ref().context("composed LoRA-A missing")?;
                        blas.linear_row_family(
                            matrix(a, stream, input, *width)?,
                            rows_view(raw, stream, start * width, rows, *width, *width)?,
                            &mut TensorMut(rows_view(
                                &intermediate,
                                stream,
                                start * input,
                                rows,
                                input,
                                input,
                            )?),
                            1.0,
                            0.0,
                        )?;
                        rows_view(&intermediate, stream, start * input, rows, input, input)?
                    } else {
                        rows_view(&x, stream, start * input, rows, input, input)?
                    };
                    let mut y =
                        TensorMut(rows_view(&y, stream, start * output, rows, output, output)?);
                    if accumulate {
                        kernels.lora_update(stream, w, x, &mut y, adapter.scale)?;
                    } else if fixed_b {
                        blas.linear_row_family(w, x, &mut y, 1.0, 0.0)?;
                    } else {
                        blas.linear_typed(
                            crate::plan::op_contract::ExecutionPhase::Prefill,
                            crate::backend::gpu::ops::linear::LinearWeightRef::Bf16(w),
                            x,
                            &mut y,
                        )?;
                    }
                }
                Ok(())
            };
            if graph {
                capture_graph(stream, false, launch)?.launch()?;
            } else {
                launch()?;
            }
            let actual = stream.clone_dtoh(&y)?;
            ensure!(
                actual.iter().all(|v| v.is_finite()),
                "RUNNER_FAIL nonfinite LoRA row output"
            );
            Ok(actual)
        };
        if name == "ff.net.0.proj.lora_A" {
            let a = run(&heuristic, 1008, false, false, false)?;
            let b = run(&heuristic, 1511, false, false, false)?;
            let differences = a
                .iter()
                .zip(&b)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            println!("H3_ROW_CONTROL heuristic_1008_vs_1511 bit_differences={differences}");
            if differences == 0 {
                #[cfg(not(feature = "cuda"))]
                anyhow::bail!("row-count discriminator did not detect old heuristic");
                #[cfg(feature = "cuda")]
                {
                    let mut heuristic_ids = std::collections::BTreeSet::new();
                    for rows in [1008, total % 1008, 1511, total % 1511]
                        .into_iter()
                        .filter(|&r| r > 0)
                    {
                        heuristic_ids.insert(heuristic.fixed_plan_identity(shape(rows))?);
                    }
                    println!("H3_ROW_CONTROL heuristic_ids={heuristic_ids:?}");
                    let families: Vec<_> = heuristic_ids
                        .iter()
                        .map(|a| (a.id, a.split_k, a.reduction))
                        .collect::<std::collections::BTreeSet<_>>()
                        .into_iter()
                        .collect();
                    let family = match families.as_slice() {
                        &[(id, 1, 0)] => (id, 1, 0),
                        _ => anyhow::bail!(
                            "row-count discriminator did not detect differing heuristic plans {heuristic_ids:?}"
                        ),
                    };
                    let base_id = heuristic.fixed_plan_identity(shape(1511))?;
                    let mut planted_differences = 0usize;
                    let mut saw_different_family = false;
                    let mut tried = 0usize;
                    loop {
                        let Some(alt_id) = heuristic.bind_distinct_fixed_candidate(
                            shape(1511),
                            base_id,
                            tried,
                            32,
                        )?
                        else {
                            break;
                        };
                        saw_different_family |=
                            (alt_id.id, alt_id.split_k, alt_id.reduction) != family;
                        let planted_b = run(&heuristic, 1511, false, false, false)?;
                        planted_differences = a
                            .iter()
                            .zip(&planted_b)
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                        println!(
                            "H3_ROW_CONTROL planted_1008_vs_1511 candidate={tried} alt_id={alt_id:?} bit_differences={planted_differences}"
                        );
                        tried += 1;
                        if planted_differences > 0 {
                            break;
                        }
                    }
                    ensure!(
                        planted_differences > 0 || saw_different_family,
                        "BLOCKED: cuBLASLt returned no candidate with a different (id, split_k, reduction) than {family:?} for {:?} (tried {tried} same-family candidates); row-count control unavailable on this device",
                        shape(1511)
                    );
                    ensure!(
                        planted_differences > 0,
                        "row-count discriminator did not detect planted mixed-algorithm control after {tried} candidates"
                    );
                }
            }
        }
        for composed in [false, true].into_iter().filter(|&c| !c || accumulate) {
            let expected = run(&fixed, total, false, true, composed)?;
            for &chunk in &partitions {
                for graph in [false, true] {
                    let actual = run(&fixed, chunk, graph, true, composed)?;
                    let differences = actual
                        .iter()
                        .zip(&expected)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    println!(
                        "H3_ROW_CELL operation={name} composed={composed} chunk={chunk} graph={graph} bit_differences={differences} elements={}",
                        actual.len()
                    );
                    ensure!(
                        differences == 0,
                        "DEFECT row-count invariance {name} chunk={chunk} graph={graph}"
                    );
                    cells += 1;
                }
            }
        }
    }
    fs::remove_dir_all(runtime)?;
    println!("H3_ROW_GATE PASS cells={cells} bit_difference_limit=0 control=FAIL_AS_REQUIRED");
    Ok(())
}

#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MODEL, FF_H3_CAPTURE"]
fn base_ffn_is_row_count_invariant() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let model = std::env::var_os("FF_MODEL")
        .map(PathBuf::from)
        .context("FF_MODEL missing")?;
    let capture = std::env::var_os("FF_H3_CAPTURE")
        .map(PathBuf::from)
        .context("FF_H3_CAPTURE missing")?;
    let partitions: Vec<usize> =
        serde_json::from_slice(&fs::read(capture.join("row_partitions.json"))?)?;
    ensure!(
        partitions.contains(&1008)
            && partitions.contains(&1511)
            && partitions.iter().all(|&n| n > 0 && n <= 60_431),
        "base row partitions outside production extents"
    );
    let spec = H3Spec::read(&model)?;
    let dir = model.join("transformer");
    let manifest = MappedCheckpoint::open_component(&dir, "diffusion_pytorch_model")?
        .minimax_h3_manifest(&spec)?;
    let device = Device::new(0)?;
    let ops = Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let stream = &device.stream;
    let runtime = std::env::temp_dir().join(format!("ff-h3-base-row-gate-{}", std::process::id()));
    fs::create_dir(&runtime)?;
    let blas = open_blas(
        &device,
        &ops,
        &runtime,
        Rc::new(Closure::new(true, "base row invariance".into())),
    )?;
    let mut source = Source::new(&dir, &manifest, device.info.arch.fp16_stored_half());
    let mut defects = 0;
    let mut cells = 0;
    ensure!(
        blas.bf16_row_family(),
        "base FFN row family requires BF16 row-invariant BLAS"
    );
    let mut required = std::collections::BTreeSet::new();
    for &rows in &[40_045usize, 60_431] {
        for &other in &partitions {
            for chunk in [1008usize, other] {
                for n in [chunk, rows % chunk] {
                    if n > 0 {
                        required.insert(n);
                    }
                }
            }
        }
    }
    let mut identity_defects = 0usize;
    for (output, input, lower_wave) in [
        (2 * spec.ffn, spec.hidden, false),
        (spec.hidden, spec.ffn, true),
    ] {
        blas.bind_base_ffn_family(
            crate::backend::setup::LinearShape {
                rows: FFN_CHUNK_ROWS,
                output,
                input,
            },
            lower_wave,
        )?;
        let mut ids = std::collections::BTreeSet::new();
        for &n in &required {
            let shape = crate::backend::setup::LinearShape {
                rows: n,
                output,
                input,
            };
            blas.prepare_row_family(shape)?;
            blas.bind_workspace(blas.fixed_workspace(shape, true)?)?;
            ids.insert(blas.row_family_identity(shape)?);
        }
        println!(
            "H3_BASE_ROW_IDENTITY output={output} input={input} rows={} identities={}",
            required.len(),
            ids.len()
        );
        identity_defects += usize::from(ids.len() != 1);
    }
    ensure!(
        identity_defects == 0,
        "DEFECT base FFN row-family identity count={identity_defects}"
    );
    for layer in [0, spec.layers / 2] {
        for (name, output, input) in [
            ("ff.net.0.proj", 2 * spec.ffn, spec.hidden),
            ("ff.net.2", spec.hidden, spec.ffn),
        ] {
            let weight = source.tensor::<bf16>(
                stream,
                &format!("transformer_blocks.{layer}.{name}.weight"),
                output * input,
            )?;
            for rows in [40_045usize, 60_431] {
                for &other in &partitions {
                    let run = |start: usize, n: usize| -> Result<Vec<bf16>> {
                        let host: Vec<bf16> = (start * input..(start + n) * input)
                            .map(|i| {
                                bf16::from_f32(
                                    (((i * 37 + i / input * 11) % 251) as f32 - 125.0) / 127.0,
                                )
                            })
                            .collect();
                        let x = upload_runtime_half(
                            stream,
                            device.info.arch.fp16_stored_half(),
                            "block_hidden",
                            &host,
                        )?;
                        let y = stream.alloc_zeros::<bf16>(n * output)?;
                        let weight = matrix(&weight, stream, output, input)?;
                        let x = matrix(&x, stream, n, input)?;
                        let mut y_view = TensorMut(matrix(&y, stream, n, output)?);
                        blas.linear_row_family(weight, x, &mut y_view, 1.0, 0.0)?;
                        let actual = stream.clone_dtoh(&y)?;
                        ensure!(
                            actual.iter().all(|v| v.is_finite()),
                            "RUNNER_FAIL nonfinite base row output"
                        );
                        Ok(actual)
                    };
                    let mut buffers = [Vec::new(), Vec::new()];
                    let mut begin = [0usize; 2];
                    let mut end = [0usize; 2];
                    let mut offset = 0;
                    let mut differences = 0;
                    while offset < rows {
                        for (arm, chunk) in [1008, other].into_iter().enumerate() {
                            if offset == end[arm] {
                                begin[arm] = offset;
                                end[arm] = (offset + chunk).min(rows);
                                buffers[arm] = run(offset + 17, end[arm] - offset)?;
                            }
                        }
                        let stop = end[0].min(end[1]);
                        let a =
                            &buffers[0][(offset - begin[0]) * output..(stop - begin[0]) * output];
                        let b =
                            &buffers[1][(offset - begin[1]) * output..(stop - begin[1]) * output];
                        differences += a
                            .iter()
                            .zip(b)
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                        offset = stop;
                    }
                    println!(
                        "H3_BASE_ROW_CELL layer={layer} operation={name} rows={rows} partition=1008_vs_{other} global_row_offset=17 bit_differences={differences} elements={}",
                        rows * output
                    );
                    defects += usize::from(differences > 0);
                    cells += 1;
                }
            }
        }
    }
    fs::remove_dir_all(runtime)?;
    println!("H3_BASE_ROW_GATE cells={cells} defects={defects} bit_difference_limit=0");
    ensure!(
        defects == 0,
        "DEFECT base FFN row invariance cells={defects}"
    );
    Ok(())
}

/// Owned and borrowed FFN storage use identical plans, including poisoned scratch and subsequent blocks.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MODEL, FF_H3_LORA, FF_H3_CAPTURE, FF_H3_REPLAY, FF_H3_THRESHOLDS"]
fn ffn_alias_matches_owned_gpu() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let path = |key: &str| {
        std::env::var_os(key)
            .map(PathBuf::from)
            .with_context(|| format!("{key} missing"))
    };
    let model = path("FF_MODEL")?;
    let capture = path("FF_H3_CAPTURE")?;
    let replay = path("FF_H3_REPLAY")?;
    let frozen: serde_json::Value = serde_json::from_slice(&fs::read(path("FF_H3_THRESHOLDS")?)?)?;
    ensure!(frozen["bit_difference_limit"] == 0, "alias gate bound");
    let spec = H3Spec::read(&model)?;
    let transformer = model.join("transformer");
    let manifest = MappedCheckpoint::open_component(&transformer, "diffusion_pytorch_model")?
        .minimax_h3_manifest(&spec)?;
    let lora_path = path("FF_H3_LORA")?;
    let lora_dir = lora_path.parent().context("LoRA directory")?;
    let stem = lora_path
        .file_stem()
        .and_then(|v| v.to_str())
        .context("LoRA stem")?;
    let (lora_manifest, adapter) =
        MappedCheckpoint::open_component(lora_dir, stem)?.minimax_h3_lora_manifest(&spec)?;
    let bytes = fs::read(capture.join("lora_a_up_input.bf16"))?;
    ensure!(
        bytes.len() == 1511 * spec.hidden * 2,
        "common input [1511,hidden] BF16"
    );
    let common: Vec<bf16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16::from_le_bytes(*b))
        .collect();
    ensure!(
        common.iter().all(|v| v.is_finite()),
        "RUNNER_FAIL nonfinite common input"
    );
    let adaln_map = mapped(&replay.join("A-bf16/adaln.safetensors"))?;
    let adaln = SafeTensors::deserialize(&adaln_map)?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let ops = Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let kernels = BlockKernels::new(&device)?;
    let weights: Vec<BlockWeights> = (0..2)
        .map(|layer| {
            BlockWeights::resident::<true>(
                s,
                &spec,
                adapter.rank,
                &format!("transformer_blocks.{layer}"),
                &mut Source::new(&transformer, &manifest, device.info.arch.fp16_stored_half()),
                Some(&mut Source::new(
                    lora_dir,
                    &lora_manifest,
                    device.info.arch.fp16_stored_half(),
                )),
            )
        })
        .collect::<Result<_>>()?;
    let mut cells = 0;
    let mut defects = 0;
    let mut control_bits = 0;
    for case in ["A", "P"] {
        let layout = capture_layout(&spec, &replay.join(format!("{case}-bf16")))?;
        let rows = layout.rows();
        let chunk = frozen["runs"][format!("{case}-derived")]["plan"]["main"]["chunk"]
            .as_u64()
            .context("frozen main chunk")? as usize;
        let mut input: Vec<bf16> = (0..rows * spec.hidden)
            .map(|i| common[((i / spec.hidden + 17) % 1511) * spec.hidden + i % spec.hidden])
            .collect();
        if device.info.arch.fp16_stored_half() {
            crate::format::tensors::bf16_table_to_runtime_half("block_hidden", &mut input)?;
        }
        let runtime =
            std::env::temp_dir().join(format!("ff-h3-alias-{}-{case}", std::process::id()));
        fs::create_dir(&runtime)?;
        let blas = open_blas(
            &device,
            &ops,
            &runtime,
            Rc::new(Closure::new(true, "H3 alias identity".into())),
        )?;
        let mut owned = BlockWork::new(s, &spec, adapter.rank, rows)?;
        let mut borrowed = BlockWork::new(s, &spec, adapter.rank, rows)?;
        owned.prepare::<true>(&blas, &spec)?;
        borrowed.prepare::<true>(&blas, &spec)?;
        for (output, input) in [(adapter.rank, spec.hidden), (adapter.rank, spec.ffn)] {
            blas.bind_row_family(crate::backend::setup::LinearShape {
                rows: FFN_CHUNK_ROWS,
                output,
                input,
            })?;
        }
        let profile = FfnBlockProfile::dense_default(&spec, adapter.rank, &device.info)?;
        let plan = owned.ffn_cost::<true>(
            &blas,
            &spec,
            &profile,
            (
                chunk,
                FfnStorage::Owned,
                FfnPlan::allocation(chunk, spec.ffn)?,
            ),
            false,
        )?;
        blas.bind_workspace(plan.workspace)?;
        let mut x = s.clone_htod(&input)?;
        let span = (
            pointer(&x, s),
            x.len().checked_mul(2).context("residual bytes")?,
        );
        owned.bind_ffn::<true>((s, &blas), (&spec, &profile), plan, span)?;
        borrowed.bind_ffn::<true>(
            (s, &blas),
            (&spec, &profile),
            FfnPlan {
                storage: FfnStorage::FullAlias,
                allocation: 0,
                ..plan
            },
            span,
        )?;
        let attn_base = pointer(&borrowed.attention_kv, s);
        ensure!(
            borrowed.hidden.ptr == attn_base
                && borrowed.gated.ptr >= borrowed.hidden.ptr + borrowed.hidden.span_bytes + 256
                && borrowed.gated.ptr + borrowed.gated.span_bytes
                    <= attn_base + (borrowed.attention_kv.len() * 2) as u64,
            "borrowed address/control capacity"
        );
        let receipt = blas.bound_plan_receipt()?;
        let rotary = upload_runtime_half(
            s,
            device.info.arch.fp16_stored_half(),
            "rotary",
            &crate::models::minimax_h3::rotary_table(&spec, &layout),
        )?;
        let tables: Vec<_> = (0..2)
            .map(|layer| -> Result<_> {
                let view = adaln.tensor(&format!("block{layer}.step0"))?;
                ensure!(
                    view.dtype() == Dtype::BF16 && view.shape()[1] == 6 * spec.hidden,
                    "modulation layout"
                );
                let values: Vec<bf16> = view
                    .data()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| bf16::from_le_bytes(*b))
                    .collect();
                Ok((
                    upload_runtime_half(s, device.info.arch.fp16_stored_half(), "adaln", &values)?,
                    u32::try_from(view.shape()[0])?,
                ))
            })
            .collect::<Result<_>>()?;
        ensure!(
            tables[0].1 == tables[1].1 && tables[0].1 > 0,
            "modulation entries"
        );
        let index = s.clone_htod(
            &(0..rows)
                .map(|r| (r % tables[0].1 as usize) as u32)
                .collect::<Vec<_>>(),
        )?;
        let mut flash = Flash::new(s.clone(), rows, spec.heads, spec.heads, spec.head_dim)?
            .with_full_single_probability()?;
        let context = BlockContext {
            s,
            blas: &blas,
            kernels: &kernels,
            spec: &spec,
            lora_scale: adapter.scale,
        };
        let mut run =
            |work: &mut BlockWork, graph: bool, full: bool, shifted: bool| -> Result<Vec<bf16>> {
                s.memcpy_htod(&input, &mut x)?;
                s.memcpy_htod(&input, &mut work.normed)?;
                let poison = if work.ffn_hidden.is_some() || work.ffn_gated.is_some() {
                    0x3f
                } else {
                    0xbf
                };
                unsafe {
                    crate::backend::gpu::copy::memset_bytes(
                        work.hidden.ptr,
                        poison,
                        usize::try_from(work.hidden.span_bytes)?,
                        s,
                    )?;
                    crate::backend::gpu::copy::memset_bytes(
                        work.gated.ptr,
                        poison,
                        usize::try_from(work.gated.span_bytes)?,
                        s,
                    )?;
                }
                s.synchronize()?;
                let mut launch = || -> Result<()> {
                    if full {
                        for (layer, weight) in weights.iter().enumerate() {
                            let modulation = Modulation {
                                table: &tables[layer].0,
                                offset: 0,
                                entries: tables[layer].1,
                                index: &index,
                            };
                            block_forward::<true>(
                                &context,
                                &mut flash,
                                weight,
                                &Conditioning::Modulated {
                                    rotary: &rotary,
                                    modulation: &modulation,
                                },
                                &mut x,
                                work,
                            )?;
                        }
                    } else if shifted {
                        ffn_forward::<true, true>(&context, &weights[0], work, None)?;
                    } else {
                        ffn_forward::<false, true>(&context, &weights[0], work, None)?;
                    }
                    Ok(())
                };
                if graph {
                    let captured = capture_graph(s, false, launch)?;
                    captured.launch()?;
                    captured.launch()?;
                } else {
                    launch()?;
                    launch()?;
                }
                let output = s.clone_dtoh(if full { &x } else { &work.normed })?;
                ensure!(
                    output.iter().all(|v| v.is_finite()),
                    "RUNNER_FAIL nonfinite alias output"
                );
                Ok(output)
            };
        for full in [false, true] {
            let reference = run(&mut owned, false, full, false)?;
            for (borrow, graph) in [(false, true), (true, false), (true, true)] {
                let actual = run(
                    if borrow { &mut borrowed } else { &mut owned },
                    graph,
                    full,
                    false,
                )?;
                let bits = reference
                    .iter()
                    .zip(&actual)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                cells += 1;
                defects += usize::from(bits > 0);
                println!(
                    "H3_ALIAS_CELL case={case} rows={rows} chunk={chunk} tail={} borrowed={borrow} graph={graph} next_block={full} replays=2 bit_differences={bits} limit=0",
                    rows % chunk
                );
            }
            if !full && case == "A" {
                let control = run(&mut borrowed, false, false, true)?;
                control_bits = reference
                    .iter()
                    .zip(&control)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                println!(
                    "H3_ALIAS_CONTROL consumer_offset_bytes=256 bit_differences={control_bits}"
                );
            }
        }
        ensure!(
            receipt == blas.bound_plan_receipt()?,
            "alias test changed bound algorithms"
        );
        s.synchronize()?;
        drop(blas);
        fs::remove_dir_all(runtime)?;
    }
    println!(
        "H3_ALIAS_GATE cells={cells} defects={defects} bit_difference_limit=0 control_bit_differences={control_bits}"
    );
    ensure!(
        control_bits > 0,
        "RUNNER_FAIL alias-address control undetected"
    );
    ensure!(defects == 0, "DEFECT FFN storage alias cells={defects}");
    Ok(())
}

/// Resident block 0, eager. The native block on the captured block-0 input with the captured BF16 modulation
/// rows, against the FP32 replay of block 0 within the frozen `A.block0.output` threshold; control: LoRA scale 0
/// must leave it.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MODEL, FF_H3_LORA, FF_H3_CAPTURE (BF16 run, --capture-block-io --capture-adaln), FF_H3_REPLAY (FP32 replay with the block0 stage), FF_H3_THRESHOLDS"]
fn block0_matches_the_fp32_replay() -> Result<()> {
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let path = |key: &str| {
        std::env::var_os(key)
            .map(PathBuf::from)
            .with_context(|| format!("{key} missing"))
    };
    let model = path("FF_MODEL")?;
    let capture = path("FF_H3_CAPTURE")?;
    let lora_path = path("FF_H3_LORA")?;
    let thresholds: serde_json::Value =
        serde_json::from_slice(&fs::read(path("FF_H3_THRESHOLDS")?)?)?;
    let threshold = &thresholds["thresholds"]["A.block0.output"];
    let spec = H3Spec::read(&model)?;
    let transformer = model.join("transformer");
    let manifest = MappedCheckpoint::open_component(&transformer, "diffusion_pytorch_model")?
        .minimax_h3_manifest(&spec)?;
    let lora_dir = lora_path.parent().context("LoRA directory")?.to_owned();
    let stem = lora_path
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(|n| n.strip_suffix(".safetensors"))
        .context("LoRA file stem")?;
    let (lora_manifest, adapter) =
        MappedCheckpoint::open_component(&lora_dir, stem)?.minimax_h3_lora_manifest(&spec)?;
    let layout = capture_layout(&spec, &capture)?;
    let rows = layout.rows();
    let rotary_host = crate::models::minimax_h3::rotary_table(&spec, &layout);

    let io_map = mapped(&capture.join("block_io.safetensors"))?;
    let io = SafeTensors::deserialize(&io_map)?;
    let hidden = io.tensor("block0.hidden_states")?;
    ensure!(
        hidden.dtype() == Dtype::BF16 && hidden.shape() == [1, rows, spec.hidden],
        "block0.hidden_states {:?} {:?}",
        hidden.dtype(),
        hidden.shape()
    );
    let mut input: Vec<bf16> = hidden
        .data()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16::from_le_bytes(*b))
        .collect();
    let (indices, _) = decoded(&io, "block0.adaln_indices")?;
    let index: Vec<u32> = indices.iter().map(|&i| i as u32).collect();
    let (cos, _) = decoded(&io, "block0.rotary_cos")?;
    let (sin, _) = decoded(&io, "block0.rotary_sin")?;
    let half = 3 * spec.rope_freq_dim;
    let rotary_width = 2 * half;
    let mut rotary_differs = 0usize;
    for row in 0..rows {
        for j in 0..half {
            let table = &rotary_host[row * rotary_width..][..rotary_width];
            let reference_cos = bf16::from_f64(cos[row * rotary_width + j]);
            let reference_sin = bf16::from_f64(sin[row * rotary_width + j]);
            rotary_differs += usize::from(table[j] != reference_cos)
                + usize::from(table[half + j] != reference_sin);
        }
    }
    let adaln_map = mapped(&capture.join("adaln.safetensors"))?;
    let adaln = SafeTensors::deserialize(&adaln_map)?;
    let rows_table = adaln.tensor("block0.step0")?;
    ensure!(rows_table.dtype() == Dtype::BF16, "block0.step0 dtype");
    let entries = u32::try_from(rows_table.shape()[0])?;
    let mut table_host: Vec<bf16> = rows_table
        .data()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16::from_le_bytes(*b))
        .collect();
    let (
        final_index_host,
        mut final_hidden_host,
        final_entries,
        mut final_table_host,
        reference,
        captured,
    ) = {
        let step_map = mapped(&capture.join("step0.safetensors"))?;
        let step = SafeTensors::deserialize(&step_map)?;
        let timestep_indices = step.tensor("timestep_indices")?;
        ensure!(
            timestep_indices.dtype() == Dtype::I64 && timestep_indices.shape() == [rows],
            "captured final norm index extent"
        );
        let final_index_host: Vec<u32> = timestep_indices
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|v| u32::try_from(i64::from_le_bytes(*v)))
            .collect::<std::result::Result<_, _>>()?;
        let block49 = io.tensor("block49.output")?;
        ensure!(
            block49.dtype() == Dtype::BF16 && block49.shape() == [1, rows, spec.hidden],
            "captured final norm input extent"
        );
        let final_hidden_host = bf16_of(&io, "block49.output")?;
        let norm_out = adaln.tensor("norm_out.step0")?;
        ensure!(
            norm_out.dtype() == Dtype::BF16
                && norm_out.shape().len() == 2
                && norm_out.shape()[1] == 2 * spec.hidden,
            "captured final modulation extent"
        );
        let final_entries = u32::try_from(norm_out.shape()[0])?;
        let final_table_host = bf16_of(&adaln, "norm_out.step0")?;
        ensure!(
            final_index_host.iter().all(|&v| v < final_entries),
            "captured final norm index bound"
        );
        let replay_map = mapped(&path("FF_H3_REPLAY")?.join("replay.safetensors"))?;
        let replay = SafeTensors::deserialize(&replay_map)?;
        let (reference, _) = decoded(&replay, "block0.output")?;
        let (captured, _) = decoded(&io, "block0.output")?;
        (
            final_index_host,
            final_hidden_host,
            final_entries,
            final_table_host,
            reference,
            captured,
        )
    };

    let device = Device::new(0)?;
    let ops = Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let s = &device.stream;
    let runtime = std::env::temp_dir().join(format!("ff-h3-block0-{}", std::process::id()));
    fs::create_dir(&runtime)?;
    let blas = open_blas(
        &device,
        &ops,
        &runtime,
        Rc::new(Closure::new(true, "MiniMax-H3 block gate".into())),
    )?;
    let r = adapter.rank;
    let mut flash = Flash::new(s.clone(), rows, spec.heads, spec.heads, spec.head_dim)?
        .with_full_single_probability()?;
    let kernels = BlockKernels::new(&device)?;
    let weights = BlockWeights::resident::<true>(
        s,
        &spec,
        r,
        "transformer_blocks.0",
        &mut Source::new(&transformer, &manifest, device.info.arch.fp16_stored_half()),
        Some(&mut Source::new(
            &lora_dir,
            &lora_manifest,
            device.info.arch.fp16_stored_half(),
        )),
    )?;
    let mut work = BlockWork::new(s, &spec, r, rows)?;
    work.prepare::<true>(&blas, &spec)?;
    let rotary = upload_runtime_half(
        s,
        device.info.arch.fp16_stored_half(),
        "rotary",
        &rotary_host,
    )?;
    if device.info.arch.fp16_stored_half() {
        crate::format::tensors::bf16_table_to_runtime_half("block_hidden", &mut input)?;
        crate::format::tensors::bf16_table_to_runtime_half("adaln", &mut table_host)?;
        crate::format::tensors::bf16_table_to_runtime_half("block_hidden", &mut final_hidden_host)?;
        crate::format::tensors::bf16_table_to_runtime_half("adaln", &mut final_table_host)?;
    }
    let table = s.clone_htod(&table_host)?;
    let index = s.clone_htod(&index)?;
    let mut captured_norm_defects = 0;
    {
        let hidden = s.clone_htod(&input)?;
        let final_hidden = s.clone_htod(&final_hidden_host)?;
        let final_weight =
            Source::new(&transformer, &manifest, device.info.arch.fp16_stored_half())
                .tensor::<bf16>(s, "norm_out.norm.weight", spec.hidden)?;
        let final_table = s.clone_htod(&final_table_host)?;
        let final_index = s.clone_htod(&final_index_host)?;
        let reference = s.alloc_zeros::<bf16>(rows * spec.hidden)?;
        for (name, x, weight, params, indices, stride, shift, scale, entries, eps) in [
            (
                "norm1",
                &hidden,
                weights.norm1.tensor,
                &table,
                &index,
                6 * spec.hidden,
                0,
                spec.hidden,
                entries,
                spec.norm_eps,
            ),
            (
                "norm2",
                &hidden,
                weights.norm2.tensor,
                &table,
                &index,
                6 * spec.hidden,
                3 * spec.hidden,
                4 * spec.hidden,
                entries,
                spec.norm_eps,
            ),
            (
                "norm_out",
                &final_hidden,
                vector(&final_weight, s)?,
                &final_table,
                &final_index,
                2 * spec.hidden,
                0,
                spec.hidden,
                final_entries,
                spec.final_norm_eps,
            ),
        ] {
            let n = NormRows {
                input: pointer(x, s),
                weight: weight.ptr,
                output: pointer(&work.normed, s),
                rows,
                dim: spec.hidden,
                threads: HIDDEN_NORM_THREADS,
                eps,
            };
            let m = ModulateRows {
                data: n.output,
                shift: pointer(params, s) + 2 * shift as u64,
                scale: pointer(params, s) + 2 * scale as u64,
                index: pointer(indices, s),
                rows,
                dim: spec.hidden,
                stride,
                entries,
            };
            let serial_n = NormRows {
                output: pointer(&reference, s),
                ..n
            };
            let serial_m = ModulateRows {
                data: serial_n.output,
                ..m
            };
            kernels.rms_norm_modulate_f32(s, n, m)?;
            kernels.rms_norm_f32(s, serial_n)?;
            kernels.row_modulate(s, serial_m)?;
            let expected = s.clone_dtoh(&reference)?;
            let actual = s.clone_dtoh(&work.normed)?;
            ensure!(
                expected.iter().chain(&actual).all(|v| v.is_finite()),
                "RUNNER_FAIL captured norm output nonfinite"
            );
            let bits = expected
                .iter()
                .zip(&actual)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            captured_norm_defects += usize::from(bits > 0);
            println!(
                "H3_CAPTURED_NORM_MODULATION_CELL name={name} rows={rows} stride={stride} entries={entries} bit_differences={bits} limit=0"
            );
        }
    }
    let modulation = Modulation {
        table: &table,
        offset: 0,
        entries,
        index: &index,
    };
    let mut run = |lora_scale: f32| -> Result<Vec<f64>> {
        let mut x = s.clone_htod(&input)?;
        let context = BlockContext {
            s,
            blas: &blas,
            kernels: &kernels,
            spec: &spec,
            lora_scale,
        };
        block_forward::<true>(
            &context,
            &mut flash,
            &weights,
            &Conditioning::Modulated {
                rotary: &rotary,
                modulation: &modulation,
            },
            &mut x,
            &mut work,
        )?;
        Ok(s.clone_dtoh(&x)?
            .into_iter()
            .map(|v| f64::from(v.to_f32()))
            .collect())
    };
    let candidate = run(adapter.scale)?;
    kernels.serial_norm_modulate.set(true);
    let serial = run(adapter.scale)?;
    kernels.serial_norm_modulate.set(false);
    let bits = candidate
        .iter()
        .zip(&serial)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    drop(serial);
    println!("H3_BLOCK0_MODULATION_IDENTITY bit_differences={bits} limit=0");
    let control = run(0.0)?;
    fs::remove_dir(&runtime)?;

    ensure!(
        candidate.iter().all(|v| v.is_finite()),
        "non-finite block output"
    );
    let d = distance(&candidate, &reference)?;
    let d_capture = distance(&candidate, &captured)?;
    let d_control = distance(&control, &reference)?;
    println!(
        "H3_BLOCK0 candidate_vs_fp32={d:?} candidate_vs_bf16_capture={d_capture:?} lora0_vs_fp32={d_control:?} rotary_bf16_differs={rotary_differs}/{} threshold={threshold}",
        rows * rotary_width
    );
    ensure!(within(d, threshold)?, "block0 {d:?} outside {threshold}");
    ensure!(
        bits == 0 && captured_norm_defects == 0,
        "DEFECT block0 or captured norm/modulation identity"
    );
    ensure!(
        !within(d_control, threshold)?,
        "LoRA-scale-0 control stayed within {threshold}"
    );
    println!("H3_BLOCK0_GATE PASS control=FAIL_AS_REQUIRED");
    Ok(())
}

/// The GGUF layer gate: one H3 transformer block with the gguf-py-dequantized weights, run by the engine on the
/// definition reference's dumped input and conditioning, compared with the definition's own output. The floor is
/// the max over the reference's pairwise arm spreads and the engine's official-weight spread; the control
/// re-runs with the fused gate+up halves unswapped.
/// 2026-11-04: the `official` arm keeps the GGUF AdaLN and the GGUF fixed projections, and the floor adds the
/// `bf16_strict` arm. The earlier floor was the FP32-vs-BF16 spread alone, and the `official` dump it scored
/// against predated the harness revision that put the GGUF modulation in that arm. The thresholds below were
/// re-derived from the regenerated arms before the candidate was rerun. The `bf16_strict` spread against
/// `bf16` is exactly 0 because `allow_bf16_reduced_precision_reduction=False` is a no-op on the CPU
/// reference, so the floor is the FP32-vs-BF16 spread in practice.
#[test]
#[ignore = "FF_MODEL, FF_H3_GGUF, FF_H3_GGUF_BLOCK_OUT, FF_H3_LORA"]
fn gguf_block_matches_the_definition_reference() -> Result<()> {
    let var = |key: &str| {
        std::env::var_os(key)
            .map(PathBuf::from)
            .with_context(|| format!("{key} missing"))
    };
    let model = var("FF_MODEL")?;
    let gguf_path = var("FF_H3_GGUF")?;
    let out = var("FF_H3_GGUF_BLOCK_OUT")?;
    let lora_path = var("FF_H3_LORA")?;
    let spec = H3Spec::read(&model)?;
    let gguf = crate::format::gguf::GgufFile::open(&gguf_path)?;
    let manifest = MappedCheckpoint::minimax_h3_gguf_manifest(&spec, &gguf)?;
    let transformer = model.join("transformer");
    let official = MappedCheckpoint::open_component(&transformer, "diffusion_pytorch_model")?
        .minimax_h3_manifest(&spec)?;
    let lora_dir = lora_path.parent().context("LoRA directory")?.to_owned();
    let stem = lora_path
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(|n| n.strip_suffix(".safetensors"))
        .context("LoRA file stem")?;
    let (lora_manifest, adapter) =
        MappedCheckpoint::open_component(&lora_dir, stem)?.minimax_h3_lora_manifest(&spec)?;

    let input_map = mapped(&out.join("input.safetensors"))?;
    let input = SafeTensors::deserialize(&input_map)?;
    let hidden = input.tensor("hidden_states")?;
    ensure!(
        hidden.dtype() == Dtype::BF16 && hidden.shape().len() == 3,
        "hidden_states {:?} {:?}",
        hidden.dtype(),
        hidden.shape()
    );
    let rows = hidden.shape()[1];
    let input_host: Vec<bf16> = hidden
        .data()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16::from_le_bytes(*b))
        .collect();
    let table = input.tensor("modulation")?;
    ensure!(
        table.dtype() == Dtype::BF16 && table.shape().len() == 2,
        "modulation {:?} {:?}",
        table.dtype(),
        table.shape()
    );
    let entries = u32::try_from(table.shape()[0])?;
    let table_host: Vec<bf16> = table
        .data()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16::from_le_bytes(*b))
        .collect();
    let rotary = input.tensor("rotary_table")?;
    ensure!(
        rotary.dtype() == Dtype::BF16 && rotary.shape() == [rows, 6 * spec.rope_freq_dim],
        "rotary_table {:?} {:?}",
        rotary.dtype(),
        rotary.shape()
    );
    let rotary_host: Vec<bf16> = rotary
        .data()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16::from_le_bytes(*b))
        .collect();
    let (indices, _) = decoded(&input, "adaln_indices")?;
    let index_host: Vec<u32> = indices.iter().map(|&i| i as u32).collect();
    let output = |arm: &str| -> Result<Vec<f64>> {
        let map = mapped(&out.join(format!("output_{arm}.safetensors")))?;
        let file = SafeTensors::deserialize(&map)?;
        let tensor = file.tensor("output")?;
        ensure!(
            tensor.shape() == [1, rows, spec.hidden],
            "{arm} output {:?} {:?}",
            tensor.dtype(),
            tensor.shape()
        );
        Ok(match tensor.dtype() {
            Dtype::BF16 => tensor
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| f64::from(bf16::from_le_bytes(*b).to_f32()))
                .collect(),
            Dtype::F32 => tensor
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f64::from(f32::from_le_bytes(*b)))
                .collect(),
            other => bail!("{arm} output dtype {other:?}"),
        })
    };
    let reference_bf16 = output("bf16")?;
    let reference_fp32 = output("fp32")?;
    let reference_bf16_strict = output("bf16_strict")?;
    let reference_official = output("official")?;

    let device = Device::new(0)?;
    let ops = Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let s = &device.stream;
    let runtime = std::env::temp_dir().join(format!("ff-h3-gguf-block-{}", std::process::id()));
    fs::create_dir(&runtime)?;
    let blas = open_blas(
        &device,
        &ops,
        &runtime,
        Rc::new(Closure::new(true, "MiniMax-H3 GGUF block gate".into())),
    )?;
    let r = adapter.rank;
    let gguf_dir = gguf_path.parent().context("GGUF directory")?;
    let mut flash = Flash::new(s.clone(), rows, spec.heads, spec.heads, spec.head_dim)?
        .with_full_single_probability()?;
    let kernels = BlockKernels::new(&device)?;
    let weights = BlockWeights::resident::<true>(
        s,
        &spec,
        r,
        "transformer_blocks.0",
        &mut Source::new(gguf_dir, &manifest, device.info.arch.fp16_stored_half()),
        Some(&mut Source::new(
            &lora_dir,
            &lora_manifest,
            device.info.arch.fp16_stored_half(),
        )),
    )?;
    let mut wrong = manifest.clone();
    wrong
        .entries
        .get_mut("transformer_blocks.0.ff.net.0.proj.weight")
        .context("fc1 entry")?
        .swap_halves = false;
    let wrong_weights = BlockWeights::resident::<true>(
        s,
        &spec,
        r,
        "transformer_blocks.0",
        &mut Source::new(gguf_dir, &wrong, device.info.arch.fp16_stored_half()),
        Some(&mut Source::new(
            &lora_dir,
            &lora_manifest,
            device.info.arch.fp16_stored_half(),
        )),
    )?;
    let official_weights = BlockWeights::resident::<true>(
        s,
        &spec,
        r,
        "transformer_blocks.0",
        &mut Source::new(&transformer, &official, device.info.arch.fp16_stored_half()),
        Some(&mut Source::new(
            &lora_dir,
            &lora_manifest,
            device.info.arch.fp16_stored_half(),
        )),
    )?;
    let mut work = BlockWork::new(s, &spec, r, rows)?;
    work.prepare::<true>(&blas, &spec)?;
    let rotary_device = upload_runtime_half(
        s,
        device.info.arch.fp16_stored_half(),
        "rotary",
        &rotary_host,
    )?;
    let table_device =
        upload_runtime_half(s, device.info.arch.fp16_stored_half(), "adaln", &table_host)?;
    let index_device = s.clone_htod(&index_host)?;
    let modulation = Modulation {
        table: &table_device,
        offset: 0,
        entries,
        index: &index_device,
    };
    let conditioning = Conditioning::Modulated {
        rotary: &rotary_device,
        modulation: &modulation,
    };
    let context = BlockContext {
        s,
        blas: &blas,
        kernels: &kernels,
        spec: &spec,
        lora_scale: 0.0,
    };
    let mut run = |weights: &BlockWeights| -> Result<Vec<f64>> {
        let mut x = upload_runtime_half(
            s,
            device.info.arch.fp16_stored_half(),
            "block_hidden",
            &input_host,
        )?;
        block_forward::<true>(
            &context,
            &mut flash,
            weights,
            &conditioning,
            &mut x,
            &mut work,
        )?;
        Ok(s.clone_dtoh(&x)?
            .into_iter()
            .map(|v| f64::from(v.to_f32()))
            .collect())
    };
    let candidate = run(&weights)?;
    kernels.serial_norm_modulate.set(true);
    let serial = run(&weights)?;
    kernels.serial_norm_modulate.set(false);
    let bits = candidate
        .iter()
        .zip(&serial)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    drop(serial);
    println!("H3_GGUF_MODULATION_IDENTITY bit_differences={bits} limit=0");
    let control = run(&wrong_weights)?;
    let engine_official = run(&official_weights)?;

    // The floor on this gate's own input: the reference's max pairwise arm spread, and the engine's
    // block-vs-definition arithmetic spread measured here with the official BF16 weights on the same
    // conditioning (the `official` arm shares the GGUF temb/rotary and the GGUF AdaLN table).
    let arm_pairs = [
        ("bf16_vs_fp32", distance(&reference_bf16, &reference_fp32)?),
        (
            "bf16_vs_bf16_strict",
            distance(&reference_bf16, &reference_bf16_strict)?,
        ),
        (
            "fp32_vs_bf16_strict",
            distance(&reference_fp32, &reference_bf16_strict)?,
        ),
    ];
    let arm_floor = arm_pairs.iter().fold([0.0f64, 0.0, 2.0], |floor, (_, d)| {
        [floor[0].max(d[0]), floor[1].max(d[1]), floor[2].min(d[2])]
    });
    let engine_floor = distance(&engine_official, &reference_official)?;
    let floor = [
        arm_floor[0].max(engine_floor[0]),
        arm_floor[1].max(engine_floor[1]),
        arm_floor[2].min(engine_floor[2]),
    ];
    let d = distance(&candidate, &reference_bf16)?;
    let d_control = distance(&control, &reference_bf16)?;
    let abs_tau = (2.0 * floor[0]).max(1e-5);
    let rel_tau = (2.0 * floor[1]).max(1e-6);
    let cos_tau = 1.0 - 2.0 * (1.0 - floor[2]);
    let ok = d[0] <= abs_tau && d[1] <= rel_tau && d[2] >= cos_tau;
    let control_abs_ratio = d_control[0] / abs_tau;
    let control_rel_ratio = d_control[1] / rel_tau;
    let caught = control_abs_ratio > 10.0 || control_rel_ratio > 10.0;
    println!(
        "H3_GGUF_BLOCK candidate={d:?} arm_pairs={arm_pairs:?} arm_floor={arm_floor:?} engine_floor={engine_floor:?} floor={floor:?} control={d_control:?} control_abs_ratio={control_abs_ratio:.3} control_rel_ratio={control_rel_ratio:.3} abs_tau={abs_tau} rel_tau={rel_tau} within={ok}"
    );
    ensure!(
        candidate.iter().all(|v| v.is_finite()),
        "non-finite block output"
    );
    ensure!(ok, "GGUF block output {d:?} outside the floor {floor:?}");
    ensure!(
        caught,
        "unswapped-fc1 control stayed within 10x tau (abs {:.3}x, rel {:.3}x)",
        control_abs_ratio,
        control_rel_ratio
    );
    fs::remove_dir(&runtime)?;
    ensure!(bits == 0, "DEFECT GGUF norm/modulation identity");
    println!("H3_GGUF_BLOCK_GATE PASS control=FAIL_AS_REQUIRED");
    Ok(())
}

/// The streamed quantized path gate: the real target's GGUF manifest placed `Streamed` (host tier) and
/// `StreamedDisk` (disk tier), every layer's device slot compared bit-exact against `BlockWeights::resident`
/// for the same layer. The control shifts one entry's source offset by one Q4_0 block (18 B) and must fail.
#[test]
#[ignore = "FF_MODEL, FF_H3_GGUF, FF_H3_LORA"]
fn gguf_streamed_slots_match_resident_weights() -> Result<()> {
    let var = |key: &str| -> Result<PathBuf> {
        Ok(PathBuf::from(
            std::env::var_os(key).with_context(|| format!("{key} missing"))?,
        ))
    };
    let model = var("FF_MODEL")?;
    let gguf_path = var("FF_H3_GGUF")?;
    let lora_path = var("FF_H3_LORA")?;
    let spec = H3Spec::read(&model)?;
    let gguf = crate::format::gguf::GgufFile::open(&gguf_path)?;
    let manifest = MappedCheckpoint::minimax_h3_gguf_manifest(&spec, &gguf)?;
    let lora_dir = lora_path.parent().context("LoRA directory")?.to_owned();
    let stem = lora_path
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(|n| n.strip_suffix(".safetensors"))
        .context("LoRA file stem")?;
    let (lora_manifest, adapter) =
        MappedCheckpoint::open_component(&lora_dir, stem)?.minimax_h3_lora_manifest(&spec)?;
    let gguf_dir = gguf_path.parent().context("GGUF directory")?.to_owned();

    let device = Device::new(0)?;
    let sizing = dense_sizing(
        &gguf_dir,
        &manifest,
        spec.layers,
        device.info.arch.fp16_stored_half(),
    )?;
    let owned = lora_manifest
        .entries
        .iter()
        .filter(|(name, _)| name.starts_with("transformer_blocks."))
        .map(|(_, entry)| entry.bytes)
        .sum::<usize>()
        + spec.layers * 2 * (2 * spec.hidden + 2 * spec.head_dim)
        + sizing.staging
        + sizing.transient;
    let stream = &device.stream;
    let mismatches =
        |placement: Placement, perturb: Option<(usize, &str, isize)>| -> Result<Vec<usize>> {
            let mut base = Source::new(&gguf_dir, &manifest, device.info.arch.fp16_stored_half());
            let mut budget = H3Budget::sample(&device)?;
            let placed = place_layers(
                "dit",
                (&device, &mut budget),
                &mut base,
                (
                    &sizing.layers,
                    &sizing.source_layers,
                    sizing.largest,
                    owned,
                    0,
                ),
                (
                    placement,
                    crate::generate::prefill::placement_visits(2, 1)?,
                    (
                        ReadKind::Bounce
                            .calibrate(&gguf_dir, &manifest, None)?
                            .workers,
                        false,
                    ),
                    false,
                ),
                |layer| format!("transformer_blocks.{layer}"),
                &LINEAR_ROLES,
            )?;
            let mut tier = placed.context("streamed placement")?;
            tier.ready()?;
            if let Some((layer, name, delta)) = perturb {
                tier.dense.shift_source_offset(layer, name, delta)?;
            }
            let mut mismatches = Vec::new();
            for (layer, &layer_bytes) in sizing.layers.iter().enumerate() {
                let name = format!("transformer_blocks.{layer}");
                let resident = BlockWeights::resident::<true>(
                    stream,
                    &spec,
                    adapter.rank,
                    &name,
                    &mut Source::new(&gguf_dir, &manifest, device.info.arch.fp16_stored_half()),
                    Some(&mut Source::new(
                        &lora_dir,
                        &lora_manifest,
                        device.info.arch.fp16_stored_half(),
                    )),
                )?;
                let expected =
                    stream.clone_dtoh(resident.storage.as_ref().context("resident storage")?)?;
                tier.dense.begin(layer, stream)?;
                let pointer = tier.dense.pointer(layer, 0, layer_bytes)?;
                let actual = stream.alloc_zeros::<bf16>(expected.len())?;
                unsafe {
                    crate::backend::gpu::copy::dtod_raw(
                        actual.device_ptr(stream).0,
                        pointer,
                        layer_bytes,
                        stream,
                    )?;
                }
                tier.dense.end(layer, stream)?;
                let actual = stream.clone_dtoh(&actual)?;
                if perturb.is_none() {
                    let (layout, _) = matrix_layout(&manifest, &name, &LINEAR_ROLES)?;
                    gguf_ffn_slot_matches_blocks(
                        &gguf,
                        &spec,
                        layer,
                        &layout,
                        &actual,
                        device.info.arch.fp16_stored_half(),
                    )?;
                }
                if actual
                    .iter()
                    .map(|v| v.to_bits())
                    .ne(expected.iter().map(|v| v.to_bits()))
                {
                    mismatches.push(layer);
                }
            }
            Ok(mismatches)
        };
    for placement in [Placement::Streamed, Placement::StreamedDisk] {
        let clean = mismatches(placement, None)?;
        ensure!(
            clean.is_empty(),
            "{placement:?}: streamed slots differ from resident in layers {clean:?}"
        );
        let control = mismatches(
            placement,
            Some((0, "transformer_blocks.0.attn.to_q.weight", 18)),
        )?;
        ensure!(
            control == vec![0],
            "{placement:?}: the shifted source offset control did not fail exactly layer 0: {control:?}"
        );
        println!(
            "H3_GGUF_STREAMED {placement:?} layers={} bit_exact_mismatches=0 control=FAIL_AS_REQUIRED ffn_source_widths={},{}",
            spec.layers, spec.hidden, spec.ffn
        );
    }
    println!("H3_GGUF_STREAMED_GATE PASS");
    Ok(())
}
