#[test]
fn silu_mul_launch_guards_reject_unaligned_and_odd_extents() -> Result<()> {
    let ok_split = super::ops::silu_mul_split_grid(17 * 6144, 0x1000, 0x2000, 0x3000)?;
    ensure!(ok_split.grid_dim.0 == ((17 * 6144 / 8) as u32).div_ceil(256));
    ensure!(super::ops::silu_mul_split_grid(17 * 6144 + 4, 0x1000, 0x2000, 0x3000).is_err());
    ensure!(super::ops::silu_mul_split_grid(17 * 6144, 0x1002, 0x2000, 0x3000).is_err());
    ensure!(super::ops::silu_mul_split_grid(17 * 6144, 0x1000, 0x2004, 0x3000).is_err());
    ensure!(super::ops::silu_mul_split_grid(17 * 6144, 0x1000, 0x2000, 0x3008).is_err());
    let ok_packed = super::ops::silu_mul_grid(17, 6144, 0x1000, 0x2000)?;
    ensure!(ok_packed.grid_dim.0 == ((17 * 6144 / 8) as u32).div_ceil(256));
    ensure!(super::ops::silu_mul_grid(0, 6144, 0x1000, 0x2000).is_err());
    ensure!(super::ops::silu_mul_grid(17, 0, 0x1000, 0x2000).is_err());
    ensure!(super::ops::silu_mul_grid(17, 6148, 0x1000, 0x2000).is_err());
    ensure!(super::ops::silu_mul_grid(17, 6144, 0x1002, 0x2000).is_err());
    ensure!(super::ops::silu_mul_grid(17, 6144, 0x1000, 0x2008).is_err());
    Ok(())
}

#[test]
#[ignore = "requires a GPU and FF_GEMMA4_FIXTURES"]
fn gelu_tanh_gated_activation_matches_the_definition_gpu() -> Result<()> {
    use super::contracts::{TensorMut, view};
    use super::ops::{CommonOpsRef, GeluMode};
    use crate::backend::gpu::DevicePtr;
    if let Ok(case) = std::env::var("FF_ACT_TRAP_CHILD") {
        let device = Device::new(0)?;
        let s = &device.stream;
        let module = cubin::module(&device.ctx, "act")?;
        let fused = module.load_function("silu_mul")?;
        let buf = s.alloc_zeros::<bf16>(64)?;
        let ptr = buf.device_ptr(s).0;
        let (gu, y, rows, dim, mode) = match case.as_str() {
            "odd_dim" => (ptr, ptr + 64, 1i32, 12i32, 0i32),
            "unaligned" => (ptr + 2, ptr + 64, 1i32, 8i32, 0i32),
            "zero_rows" => (ptr, ptr + 64, 0i32, 8i32, 0i32),
            "bad_mode" => (ptr, ptr + 64, 1i32, 8i32, 4i32),
            other => anyhow::bail!("unknown FF_ACT_TRAP_CHILD={other}"),
        };
        unsafe {
            s.launch_builder(&fused)
                .arg(&gu)
                .arg(&y)
                .arg(&rows)
                .arg(&dim)
                .arg(&mode)
                .launch(flat(1))?;
        }
        if s.synchronize().is_err() {
            std::process::exit(3);
        }
        anyhow::bail!("silu_mul trap child {case} did not trap");
    }
    let device = Device::new(0)?;
    let s = &device.stream;
    let module = cubin::module(&device.ctx, "act")?;
    let fused = module.load_function("silu_mul")?;
    let split = module.load_function("silu_mul_split")?;
    let data = fixture("act.safetensors")?;
    let (mut cases, mut defects, mut undetected) = (0, 0, 0);
    for rows in [1usize, 17, 64] {
        for dim in [256usize, 6144, 10240, 12288] {
            let key = format!("r{rows}.d{dim}");
            let gate = tensor(&data, &format!("{key}.gate"))?;
            let up = tensor(&data, &format!("{key}.up"))?;
            let (gate_host, up_host) = (gate, up);
            let reference = tensor(&data, &format!("{key}.out"))?;
            let packed: Vec<bf16> = (0..rows)
                .flat_map(|r| {
                    gate[r * dim..(r + 1) * dim]
                        .iter()
                        .chain(&up[r * dim..(r + 1) * dim])
                        .copied()
                })
                .collect();
            let packed = s.clone_htod(&packed)?;
            let (gate, up) = (s.clone_htod(gate)?, s.clone_htod(up)?);
            let run = |mode: i32| -> Result<(Vec<bf16>, Vec<bf16>)> {
                let mut y = s.alloc_zeros::<bf16>(rows * dim)?;
                let mut z = s.alloc_zeros::<bf16>(rows * dim)?;
                let fused_cfg = super::ops::silu_mul_grid(
                    rows,
                    dim,
                    packed.device_ptr(s).0,
                    y.device_ptr(s).0,
                )?;
                let (split_gate, split_up, split_mode) = if mode == 3 {
                    (&up, &gate, 0i32)
                } else {
                    (&gate, &up, mode)
                };
                let split_cfg = super::ops::silu_mul_split_grid(
                    rows * dim,
                    split_gate.device_ptr(s).0,
                    split_up.device_ptr(s).0,
                    z.device_ptr(s).0,
                )?;
                unsafe {
                    s.launch_builder(&fused)
                        .arg(&packed)
                        .arg(&mut y)
                        .arg(&(rows as i32))
                        .arg(&(dim as i32))
                        .arg(&mode)
                        .launch(fused_cfg)?;
                    s.launch_builder(&split)
                        .arg(split_gate)
                        .arg(split_up)
                        .arg(&mut z)
                        .arg(&((rows * dim) as i32))
                        .arg(&split_mode)
                        .launch(split_cfg)?;
                }
                Ok((s.clone_dtoh(&y)?, s.clone_dtoh(&z)?))
            };
            let floor: Vec<f32> = gate_host
                .iter()
                .zip(up_host)
                .map(|(g, u)| g.to_f32().abs() * u.to_f32().abs() * 2f32.powi(-23))
                .collect();
            let ref_mode0: Vec<bf16> = gate_host
                .iter()
                .zip(up_host)
                .map(|(g, u)| {
                    let gf = g.to_f32();
                    bf16::from_f32(bf16::from_f32(gf / (1.0 + (-gf).exp())).to_f32() * u.to_f32())
                })
                .collect();
            let ref_mode1: Vec<bf16> = gate_host
                .iter()
                .zip(up_host)
                .map(|(g, u)| {
                    let gf = g.to_f32();
                    bf16::from_f32((gf / (1.0 + (-gf).exp())) * u.to_f32())
                })
                .collect();
            let ref_mode3: Vec<bf16> = gate_host
                .iter()
                .zip(up_host)
                .map(|(g, u)| {
                    let uf = u.to_f32();
                    bf16::from_f32(bf16::from_f32(uf / (1.0 + (-uf).exp())).to_f32() * g.to_f32())
                })
                .collect();
            let (fused_out, split_out) = run(2)?;
            for (kernel, out) in [("silu_mul", &fused_out), ("silu_mul_split", &split_out)] {
                let stats = Stats::with_floor(out, reference, Some(&floor))?;
                println!(
                    "GEMMA4_GELU_TANH {}",
                    stats.line(&format!("{kernel}.{key}"))
                );
                if !(stats.passes() && stats.max_ulp == 0) {
                    println!("GEMMA4_GELU_TANH DEFECT {kernel}.{key}");
                    defects += 1;
                }
            }
            let (silu_fused, silu_split) = run(0)?;
            for (kernel, out) in [("silu_mul", &silu_fused), ("silu_mul_split", &silu_split)] {
                let stats0 = Stats::with_floor(out, &ref_mode0, Some(&floor))?;
                println!("SILU_MUL_MODE0 {}", stats0.line(&format!("{kernel}.{key}")));
                if !(stats0.passes() && stats0.max_ulp == 0) {
                    println!("SILU_MUL_MODE0 DEFECT {kernel}.{key}");
                    defects += 1;
                }
                let stats = Stats::with_floor(out, reference, Some(&floor))?;
                println!(
                    "GEMMA4_GELU_TANH_MUTANT silu {}",
                    stats.line(&format!("{kernel}.{key}"))
                );
                if !(stats.is_detected_mutant() && !stats.passes()) {
                    println!("GEMMA4_GELU_TANH_MUTANT NOT_DETECTED {kernel}.{key}");
                    undetected += 1;
                }
            }
            let (mode1_fused, mode1_split) = run(1)?;
            for (kernel, out) in [("silu_mul", &mode1_fused), ("silu_mul_split", &mode1_split)] {
                let stats1 = Stats::with_floor(out, &ref_mode1, Some(&floor))?;
                println!("SILU_MUL_MODE1 {}", stats1.line(&format!("{kernel}.{key}")));
                if !(stats1.passes() && stats1.max_ulp == 0) {
                    println!("SILU_MUL_MODE1 DEFECT {kernel}.{key}");
                    defects += 1;
                }
            }
            let (mode3_fused, mode3_split) = run(3)?;
            let stats3 = Stats::with_floor(&mode3_fused, &ref_mode3, Some(&floor))?;
            println!("SILU_MUL_MODE3 {}", stats3.line(&format!("silu_mul.{key}")));
            if !(stats3.passes() && stats3.max_ulp == 0) {
                println!("SILU_MUL_MODE3 DEFECT silu_mul.{key}");
                defects += 1;
            }
            let stats3_ctrl = Stats::with_floor(&mode3_fused, &ref_mode0, Some(&floor))?;
            if stats3_ctrl.passes() {
                println!("SILU_MUL_MODE3_CONTROL NOT_DETECTED silu_mul.{key}");
                undetected += 1;
            }
            for (m, f_out, s_out) in [
                (0, &silu_fused, &silu_split),
                (1, &mode1_fused, &mode1_split),
                (2, &fused_out, &split_out),
                (3, &mode3_fused, &mode3_split),
            ] {
                let pair = Stats::new(f_out, s_out)?;
                if pair.max_ulp != 0 {
                    println!(
                        "SILU_MUL_PAIR DEFECT mode={m}.{key} max_ulp={}",
                        pair.max_ulp
                    );
                    defects += 1;
                }
            }
            cases += 1;
        }
    }
    silu_mul_launch_guards_reject_unaligned_and_odd_extents()?;
    println!("GEMMA4_GELU_TANH cases={cases} defects={defects} undetected_mutants={undetected}");
    ensure!(defects == 0 && undetected == 0, "GEMMA4_GELU_TANH FAIL");
    let common = CommonOpsRef::new(&device.ctx)?;
    device.finish_upload()?;
    let (mut product_cases, mut product_defects, mut controls) = (0, 0, 0);
    for rows in [1u32, 17, 64, 1024] {
        for heads in [1u32, 2] {
            let pitch = if heads == 1 { 256 } else { 263 };
            let stride = [u64::from(heads) * pitch, pitch, 1];
            let count = rows as usize * stride[0] as usize + 32;
            let xh: Vec<_> = (0..count)
                .map(|i| bf16::from_f32(((i * 37 % 1009) as f32 - 504.0) / 128.0))
                .collect();
            let uh: Vec<_> = (0..count)
                .map(|i| bf16::from_f32(((i * 41 % 1013) as f32 - 506.0) / 256.0))
                .collect();
            let x = s.clone_htod(&xh)?;
            let up = s.clone_htod(&uh)?;
            let sentinel = vec![bf16::from_f32(-32.0); count];
            let raw = s.clone_htod(&sentinel)?;
            let xv = view(&x, s, 16, [rows, heads, 256], stride)?;
            let uv = view(&up, s, 16, [rows, heads, 256], stride)?;
            common.gate.gelu(
                s,
                xv,
                &mut TensorMut(view(&raw, s, 16, [rows, heads, 256], stride)?),
                GeluMode::Tanh,
            )?;
            let raw = s.clone_dtoh(&raw)?;
            let mut expected = sentinel.clone();
            let mut single_round_mismatches = 0;
            for row in 0..rows as usize {
                for head in 0..heads as usize {
                    for d in 0..256 {
                        let i = 16 + row * stride[0] as usize + head * pitch as usize + d;
                        expected[i] = bf16::from_f32(raw[i].to_f32() * uh[i].to_f32());
                        let v = xh[i].to_f32();
                        let cubic = (v * v) * v;
                        let inner = 0.797_884_6_f32 * (v + 0.044_715_f32 * cubic);
                        let gelu = (0.5 * v) * (1.0 + inner.tanh());
                        let wrong = bf16::from_f32(gelu * uh[i].to_f32());
                        single_round_mismatches += usize::from(wrong != expected[i]);
                    }
                }
            }
            controls += usize::from(single_round_mismatches > 0);
            for graph in [false, true] {
                let out = s.clone_htod(&sentinel)?;
                let ov = view(&out, s, 16, [rows, heads, 256], stride)?;
                if graph {
                    s.synchronize()?;
                    #[cfg(feature = "cuda")]
                    s.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
                    #[cfg(feature = "rocm")]
                    let capture = s.begin_capture()?;
                    let result = common.gate.gelu_tanh_mul(s, xv, uv, &mut TensorMut(ov));
                    #[cfg(feature = "cuda")]
                    let captured = s
                        .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))
                        .map_err(anyhow::Error::from)
                        .and_then(|g| g.context("gated GELU graph is empty"));
                    #[cfg(feature = "rocm")]
                    let captured = capture.finish();
                    result?;
                    let captured = captured?;
                    captured.launch()?;
                    captured.launch()?;
                } else {
                    common.gate.gelu_tanh_mul(s, xv, uv, &mut TensorMut(ov))?;
                }
                let out = s.clone_dtoh(&out)?;
                let mismatches = out
                    .iter()
                    .zip(&expected)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                println!(
                    "GELU_TANH_MUL rows={rows} heads={heads} graph={graph} bit_mismatches={mismatches} single_round_mismatches={single_round_mismatches}"
                );
                product_cases += 1;
                product_defects += usize::from(mismatches != 0);
            }
        }
    }
    println!(
        "GELU_TANH_MUL_RESULT cases={product_cases} defects={product_defects} single_round_controls={controls}"
    );
    ensure!(
        product_cases == 16 && product_defects == 0 && controls == 8,
        "GELU_TANH_MUL FAIL"
    );
    drop((common, fused, split, module, device));
    let exe = std::env::current_exe()?;
    for case in ["odd_dim", "unaligned", "zero_rows", "bad_mode"] {
        let status = std::process::Command::new(&exe)
            .arg("--exact")
            .arg("backend::cuda::gemma4_ops_tests::gelu_tanh_gated_activation_matches_the_definition_gpu")
            .arg("--include-ignored")
            .arg("--nocapture")
            .env("FF_ACT_TRAP_CHILD", case)
            .status()?;
        ensure!(
            status.code() == Some(3),
            "silu_mul trap child {case} unexpected status {status:?}"
        );
        println!("SILU_MUL_TRAP case={case} trapped=true");
    }
    Ok(())
}

fn model_tag(spec: &crate::model_spec::ModelSpec) -> Result<&'static str> {
    match spec.hidden {
        1536 => Ok("e2b"),
        2560 => Ok("e4b"),
        hidden => anyhow::bail!("unexpected Gemma 4 hidden size {hidden}"),
    }
}

fn embedding_table(dir: &std::path::Path) -> Result<Vec<bf16>> {
    let checkpoint = crate::checkpoint::MappedCheckpoint::open(dir)?;
    let name = "model.language_model.embed_tokens.weight";
    checkpoint.typed_headers()?;
    let view = checkpoint.tensor(name)?;
    Ok(view
        .data()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16::from_le_bytes(*b))
        .collect())
}

#[test]
#[ignore = "requires a GPU, FF_GEMMA4_FIXTURES and a Gemma 4 E2B/E4B directory in FF_MODEL"]
fn softcap_tied_head_and_embedding_scale_match_the_definition_gpu() -> Result<()> {
    #[cfg(feature = "cuda")]
    use cudarc::cublas::{CudaBlas, Gemm, GemmConfig, sys as bs};
    let dir = std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let spec = crate::model_spec::ModelSpec::read(&dir)?;
    let tag = model_tag(&spec)?;
    let (hidden, vocab) = (spec.hidden as usize, spec.vocab as usize);
    let cap = spec
        .logit_softcap
        .context("softcap missing from the spec")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let data = fixture("head.safetensors")?;
    let table = embedding_table(&dir)?;
    ensure!(table.len() == vocab * hidden, "embedding table extent");
    let table = s.clone_htod(&table)?;
    let (mut defects, mut undetected) = (0, 0);

    let ids: Vec<u32> = [0u32, 1, 2, 262143]
        .into_iter()
        .chain((0..60u32).map(|i| (i * 4099 + 7) % 262144))
        .collect();
    let ids_device = s.clone_htod(&ids)?;
    let embed = cubin::module(&device.ctx, "embed")?.load_function("embed_scale_broadcast")?;
    let reference = tensor(&data, &format!("embed.{tag}.out"))?;
    let initial = s.alloc_zeros::<bf16>(hidden)?;
    let scale_for = |scale: f32| -> Result<Vec<bf16>> {
        let mut embedded = s.alloc_zeros::<bf16>(ids.len() * hidden)?;
        let mut broadcast = s.alloc_zeros::<bf16>(ids.len() * hidden)?;
        unsafe {
            s.launch_builder(&embed)
                .arg(&table)
                .arg(&ids_device)
                .arg(&initial)
                .arg(&mut embedded)
                .arg(&mut broadcast)
                .arg(&(ids.len() as i32))
                .arg(&(hidden as i32))
                .arg(&scale)
                .arg(&0u64)
                .arg(&0i32)
                .arg(&0i32)
                .launch(flat(ids.len() * hidden))?;
        }
        s.clone_dtoh(&embedded)
            .context("Gemma device readback failed")
    };
    let scale = bf16::from_f32((hidden as f32).sqrt()).to_f32();
    let stats = Stats::new(&scale_for(scale)?, reference)?;
    println!("GEMMA4_EMBED_SCALE {}", stats.line(tag));
    defects += usize::from(!stats.passes());
    let stats = Stats::new(&scale_for(1.0)?, reference)?;
    println!("GEMMA4_EMBED_SCALE_MUTANT unscaled {}", stats.line(tag));
    undetected += usize::from(!(stats.is_detected_mutant() && !stats.passes()));

    let h_host = tensor(&data, &format!("head.{tag}.h"))?;
    let raw = tensor(&data, &format!("head.{tag}.raw"))?;
    let capped = tensor(&data, &format!("head.{tag}.capped"))?;
    let rows = h_host.len() / hidden;
    let h = s.clone_htod(h_host)?;
    #[cfg(feature = "cuda")]
    let blas = CudaBlas::new(s.clone())?;
    #[cfg(feature = "cuda")]
    let product = |alpha: bf16| -> Result<Vec<bf16>> {
        let mut y = s.alloc_zeros::<bf16>(rows * vocab)?;
        let config = GemmConfig {
            transa: bs::cublasOperation_t::CUBLAS_OP_T,
            transb: bs::cublasOperation_t::CUBLAS_OP_N,
            m: vocab as i32,
            n: rows as i32,
            k: hidden as i32,
            alpha,
            lda: hidden as i32,
            ldb: hidden as i32,
            beta: bf16::ZERO,
            ldc: vocab as i32,
        };
        unsafe {
            blas.gemm(config, &table, &h, &mut y)?;
        }
        s.clone_dtoh(&y).context("Gemma device readback failed")
    };
    #[cfg(feature = "rocm")]
    let blas = crate::backend::gpu::blas::Blas::new(s.clone())?;
    #[cfg(feature = "rocm")]
    blas.prepare_choice(
        crate::backend::setup::LinearShape {
            rows,
            output: vocab,
            input: hidden,
        },
        None,
        None,
    )?;
    #[cfg(feature = "rocm")]
    let product = |alpha: bf16| -> Result<Vec<bf16>> {
        let mut y = s.alloc_zeros::<bf16>(rows * vocab)?;
        blas.linear(&table, &h, &mut y, rows, vocab, hidden)?;
        let mut values = s.clone_dtoh(&y)?;
        if alpha != bf16::ONE {
            for value in &mut values {
                *value = bf16::from_f32(value.to_f32() * alpha.to_f32());
            }
        }
        Ok(values)
    };
    let reduction = |out: &[bf16], reference: &[bf16]| -> (f64, f64) {
        let (mut dot, mut a, mut b, mut worst, mut peak) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for (x, y) in out.iter().zip(reference) {
            let (x, y) = (f64::from(x.to_f32()), f64::from(y.to_f32()));
            dot += x * y;
            a += x * x;
            b += y * y;
            worst = worst.max((x - y).abs());
            peak = peak.max(y.abs());
        }
        (dot / (a.sqrt() * b.sqrt()), worst / peak)
    };
    let tied = product(bf16::ONE)?;
    let (cosine, relative) = reduction(&tied, raw);
    println!(
        "GEMMA4_TIED_HEAD {tag} rows={rows} cosine={cosine:.7} max_abs_over_peak={relative:.6}"
    );
    defects += usize::from(!(cosine >= 0.9999 && relative <= 1.0 / 64.0));
    let scaled = product(bf16::from_f32(scale))?;
    let (cosine, relative) = reduction(&scaled, raw);
    println!(
        "GEMMA4_TIED_HEAD_MUTANT embed_scaled {tag} cosine={cosine:.7} max_abs_over_peak={relative:.6}"
    );
    undetected += usize::from(cosine >= 0.9999 && relative <= 1.0 / 64.0);

    let softcap = cubin::module(&device.ctx, "act")?.load_function("softcap")?;
    let run_cap = |input: &[bf16], cap: f32| -> Result<Vec<bf16>> {
        let mut x = s.clone_htod(input)?;
        unsafe {
            s.launch_builder(&softcap)
                .arg(&mut x)
                .arg(&(input.len() as i64))
                .arg(&cap)
                .launch(flat(input.len()))?;
        }
        s.clone_dtoh(&x).context("Gemma device readback failed")
    };
    let stats = Stats::new(&run_cap(raw, cap)?, capped)?;
    println!("GEMMA4_SOFTCAP {}", stats.line(tag));
    defects += usize::from(!stats.passes());
    let stats = Stats::new(raw, capped)?;
    println!("GEMMA4_SOFTCAP_MUTANT tanh_absent {}", stats.line(tag));
    undetected += usize::from(!(stats.is_detected_mutant() && !stats.passes()));
    let softcap_argmax = cubin::module(&device.ctx, "sample")?.load_function("softcap_argmax")?;
    let argmax = cubin::module(&device.ctx, "sample")?.load_function("argmax")?;
    let last_start = (rows - 1) * vocab;
    let fused_logits = s.clone_htod(&raw[last_start..last_start + vocab])?;
    let mut fused_token = s.alloc_zeros::<u32>(1)?;
    let mut unfused_token = s.alloc_zeros::<u32>(1)?;
    let unfused_capped = s.clone_htod(&capped[last_start..last_start + vocab])?;
    unsafe {
        s.launch_builder(&softcap_argmax)
            .arg(&fused_logits)
            .arg(&mut fused_token)
            .arg(&(vocab as i32))
            .arg(&cap)
            .launch(super::ops::grid(1, 1024))?;
        s.launch_builder(&argmax)
            .arg(&unfused_capped)
            .arg(&mut unfused_token)
            .arg(&(vocab as i32))
            .launch(super::ops::grid(1, 1024))?;
    }
    let fused_host = s.clone_dtoh(&fused_logits)?;
    let input_bits: usize = fused_host
        .iter()
        .zip(&raw[last_start..last_start + vocab])
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let fused_tok = s.clone_dtoh(&fused_token)?[0];
    let unfused_tok = s.clone_dtoh(&unfused_token)?[0];
    println!(
        "GEMMA4_SOFTCAP_ARGMAX {tag} input_bit_diffs={input_bits} token={fused_tok} expected={unfused_tok}"
    );
    defects += usize::from(input_bits != 0 || fused_tok != unfused_tok);
    println!("GEMMA4_HEAD {tag} defects={defects} undetected_mutants={undetected}");
    ensure!(defects == 0 && undetected == 0, "GEMMA4_HEAD FAIL");
    Ok(())
}

fn rms_f32(x: &[f32], weight: &[bf16]) -> Vec<bf16> {
    let mean = x.iter().map(|v| f64::from(v * v)).sum::<f64>() as f32 / x.len() as f32;
    let inv = 1.0 / (mean + 1e-6).sqrt();
    x.iter()
        .zip(weight)
        .map(|(v, w)| bf16::from_f32(v * inv * w.to_f32()))
        .collect()
}

#[test]
#[ignore = "requires a GPU and FF_GEMMA4_FIXTURES"]
fn unrounded_norm_and_branch_boundary_match_the_definition_gpu() -> Result<()> {
    use super::contracts::{RowDomain, SeqRef, Tensor, TensorMut};
    use super::ops::{CommonOpsRef, RmsMode, RmsOptions};
    use crate::backend::gpu::DevicePtr;
    use crate::backend::gpu::{CudaSlice, CudaStream};
    use std::sync::Arc;
    fn heads(
        b: &CudaSlice<bf16>,
        s: &Arc<CudaStream>,
        rows: usize,
        h: u32,
        d: u32,
    ) -> Result<Tensor<bf16, 3>> {
        let bytes = (b.len() * 2) as u64;
        // SAFETY: the allocation outlives every launch in this test and the extent is the whole buffer.
        unsafe {
            Tensor::new(
                b.device_ptr(s).0,
                [u32::try_from(rows)?, h, d],
                [u64::from(h) * u64::from(d), u64::from(d), 1],
                bytes,
            )
        }
    }
    fn vector(b: &CudaSlice<bf16>, s: &Arc<CudaStream>) -> Result<Tensor<bf16, 1>> {
        // SAFETY: as above.
        unsafe {
            Tensor::new(
                b.device_ptr(s).0,
                [u32::try_from(b.len())?],
                [1],
                (b.len() * 2) as u64,
            )
        }
    }
    let device = Device::new(0)?;
    let s = &device.stream;
    let common = CommonOpsRef::new(&device.ctx)?;
    let data = fixture("norm.safetensors")?;
    let (mut cases, mut defects, mut undetected) = (0, 0, 0);
    let options = RmsOptions {
        mode: RmsMode::Unrounded,
        eps: 1e-6,
    };

    for rows in [1usize, 17, 64] {
        let meta = s.clone_htod(&[0i32, rows as i32, rows as i32, rows as i32, 1, 0, 0, 0])?;
        let domain = RowDomain {
            meta: SeqRef {
                ptr: meta.device_ptr(s).0,
            },
            row_base: 0,
            row_capacity: rows as u32,
        };
        for (h, d) in [(1usize, 256usize), (1, 512), (2, 256), (2, 512)] {
            let key = format!("ns.r{rows}.h{h}.d{d}");
            let x = s.clone_htod(tensor(&data, &format!("{key}.x"))?)?;
            let reference = tensor(&data, &format!("{key}.out"))?;
            let run = |weight: &[bf16]| -> Result<Vec<bf16>> {
                let weight = s.clone_htod(weight)?;
                let y = s.alloc_zeros::<bf16>(rows * h * d)?;
                common.norm.rms_with(
                    s,
                    domain,
                    heads(&x, s, rows, h as u32, d as u32)?,
                    vector(&weight, s)?,
                    &mut TensorMut(heads(&y, s, rows, h as u32, d as u32)?),
                    options,
                )?;
                s.clone_dtoh(&y).context("Gemma device readback failed")
            };
            let stats = Stats::new(&run(&vec![bf16::ONE; d])?, reference)?;
            println!("GEMMA4_V_NORM {}", stats.line(&key));
            defects += usize::from(!stats.passes());
            let scaled = tensor(&data, &format!("kw{d}"))?;
            let stats = Stats::new(&run(scaled)?, reference)?;
            println!("GEMMA4_V_NORM_MUTANT scaled {}", stats.line(&key));
            undetected += usize::from(!(stats.is_detected_mutant() && !stats.passes()));
            cases += 1;
        }
    }

    let module = cubin::module(&device.ctx, "q38_common")?;
    let branch = module.load_function("rms_branch_add")?;
    for tag in ["e2b", "e4b"] {
        let weight = |name: &str| tensor(&data, &format!("br.{tag}.{name}"));
        let hidden = weight("w_post_attn")?.len();
        let scalar = s.clone_htod(weight("scalar")?)?;
        for rows in [1usize, 17, 64] {
            let key = format!("br.{tag}.r{rows}");
            let (xh, bh) = (
                tensor(&data, &format!("{key}.x"))?,
                tensor(&data, &format!("{key}.b"))?,
            );
            let b = s.clone_htod(bh)?;
            for (label, w_branch, w_norm, with_scalar, out_key, n_key) in [
                (
                    "post_attention",
                    "w_post_attn",
                    "w_pre_ff",
                    false,
                    "out_a",
                    "n_a",
                ),
                ("layer_end", "w_post_ff", "w_next", true, "out_b", "n_b"),
            ] {
                let w_norm_host = weight(w_norm)?;
                let (w_branch, w_norm) = (
                    s.clone_htod(weight(w_branch)?)?,
                    s.clone_htod(weight(w_norm)?)?,
                );
                let expected_x = tensor(&data, &format!("{key}.{out_key}"))?;
                let expected_n = tensor(&data, &format!("{key}.{n_key}"))?;
                let run = |use_scalar: bool| -> Result<(Vec<bf16>, Vec<bf16>)> {
                    let mut x = s.clone_htod(xh)?;
                    let mut n = s.alloc_zeros::<bf16>(rows * hidden)?;
                    let null = 0u64;
                    unsafe {
                        let mut launch = s.launch_builder(&branch);
                        launch.arg(&mut x).arg(&b).arg(&w_branch);
                        if use_scalar {
                            launch.arg(&scalar);
                        } else {
                            launch.arg(&null);
                        }
                        launch
                            .arg(&w_norm)
                            .arg(&mut n)
                            .arg(&(hidden as u32))
                            .arg(&1e-6f32)
                            .launch(super::ops::grid(rows, 256))?;
                    }
                    Ok((s.clone_dtoh(&x)?, s.clone_dtoh(&n)?))
                };
                let (got_x, got_n) = run(with_scalar)?;
                let scale = if with_scalar {
                    weight("scalar")?[0].to_f32().abs()
                } else {
                    1.0
                };
                let floor_x: Vec<f32> = xh
                    .iter()
                    .map(|v| 2.0 * scale * bf16_ulp(v.to_f32()))
                    .collect();
                let floor_n: Vec<f32> = expected_x
                    .chunks(hidden)
                    .zip(floor_x.chunks(hidden))
                    .zip(expected_n.chunks(hidden))
                    .flat_map(|((row, fx), n_ref)| {
                        let mean = row.iter().map(|v| v.to_f32() * v.to_f32()).sum::<f32>()
                            / hidden as f32;
                        let inv = 1.0 / (mean + 1e-6).sqrt();
                        row.iter()
                            .enumerate()
                            .map(|(i, _)| {
                                inv * w_norm_host[i].to_f32().abs() * fx[i]
                                    + bf16_ulp(n_ref[i].to_f32())
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect();
                for (name, got, reference, floor) in [
                    ("x", &got_x, expected_x, &floor_x),
                    ("n", &got_n, expected_n, &floor_n),
                ] {
                    let stats = Stats::with_floor(got, reference, Some(floor))?;
                    println!(
                        "GEMMA4_BRANCH_NORM {}",
                        stats.line(&format!("{key}.{label}.{name}"))
                    );
                    defects += usize::from(!stats.passes());
                }
                if with_scalar {
                    let (got_x, _) = run(false)?;
                    let stats = Stats::new(&got_x, expected_x)?;
                    println!(
                        "GEMMA4_BRANCH_NORM_MUTANT scalar_omitted {}",
                        stats.line(&format!("{key}.{label}.x"))
                    );
                    undetected += usize::from(!(stats.is_detected_mutant() && !stats.passes()));
                }
                let summed: Vec<bf16> = xh
                    .iter()
                    .zip(bh)
                    .map(|(a, b)| bf16::from_f32(a.to_f32() + b.to_f32()))
                    .collect();
                let w = weight(if with_scalar {
                    "w_post_ff"
                } else {
                    "w_post_attn"
                })?;
                let llama: Vec<bf16> = summed
                    .chunks(hidden)
                    .flat_map(|row| rms_f32(&row.iter().map(|v| v.to_f32()).collect::<Vec<_>>(), w))
                    .collect();
                let stats = Stats::new(&llama, expected_x)?;
                println!(
                    "GEMMA4_BRANCH_NORM_MUTANT norm_after_add {}",
                    stats.line(&format!("{key}.{label}.x"))
                );
                undetected += usize::from(!(stats.is_detected_mutant() && !stats.passes()));
            }
            cases += 1;
        }
    }
    for hidden in [1536usize, 2560] {
        for rows in [1usize, 17, 64, 1024] {
            let values = |period: usize, count: usize| {
                (0..count)
                    .map(|i| bf16::from_f32(((i * 37 + 11) % period) as f32 / 256.0 - 1.0))
                    .collect::<Vec<_>>()
            };
            let mut x = s.clone_htod(&values(1009, rows * hidden))?;
            let b = s.clone_htod(&values(1013, rows * hidden))?;
            let wb = s.clone_htod(&values(509, hidden))?;
            let wn = s.clone_htod(&values(503, hidden))?;
            let scalar = s.clone_htod(&[bf16::from_f32(0.875)])?;
            let mut reused = s.alloc_zeros::<bf16>(rows * hidden)?;
            unsafe {
                s.launch_builder(&branch)
                    .arg(&mut x)
                    .arg(&b)
                    .arg(&wb)
                    .arg(&scalar)
                    .arg(&wn)
                    .arg(&mut reused)
                    .arg(&(hidden as u32))
                    .arg(&1e-6f32)
                    .launch(super::ops::grid(rows, 256))?;
            }
            let meta = s.clone_htod(&[0i32, rows as i32, rows as i32, rows as i32, 1, 0, 0, 0])?;
            let domain = RowDomain {
                meta: SeqRef {
                    ptr: meta.device_ptr(s).0,
                },
                row_base: 0,
                row_capacity: rows as u32,
            };
            let normalize = |weight: &CudaSlice<bf16>| -> Result<Vec<bf16>> {
                let output = s.alloc_zeros::<bf16>(rows * hidden)?;
                common.norm.rms_with(
                    s,
                    domain,
                    heads(&x, s, rows, 1, hidden as u32)?,
                    vector(weight, s)?,
                    &mut TensorMut(heads(&output, s, rows, 1, hidden as u32)?),
                    options,
                )?;
                s.clone_dtoh(&output).context("norm reuse readback failed")
            };
            let actual = s.clone_dtoh(&reused)?;
            let expected = normalize(&wn)?;
            let wrong = normalize(&wb)?;
            let mismatches = actual
                .iter()
                .zip(&expected)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let control = actual
                .iter()
                .zip(&wrong)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            ensure!(mismatches == 0 && control > 0, "norm reuse/control differs");
            println!(
                "NORM_REUSE PASS rows={rows} hidden={hidden} bit_mismatches={mismatches} wrong_weight_mismatches={control}"
            );
        }
    }
    println!("GEMMA4_NORM cases={cases} defects={defects} undetected_mutants={undetected}");
    ensure!(defects == 0 && undetected == 0, "GEMMA4_NORM FAIL");
    Ok(())
}

fn rope_positions() -> Vec<u32> {
    [0u32, 1, 511, 512, 513, 1023, 1024, 131071]
        .into_iter()
        .chain((0..56u32).map(|i| (i * 997 + 13) % 131072))
        .collect()
}

#[test]
#[ignore = "requires a GPU and FF_GEMMA4_FIXTURES"]
fn proportional_and_default_rope_tables_match_the_definition_gpu() -> Result<()> {
    use crate::model_spec::RopeSpec;
    const CAPACITY: usize = 131072;
    let device = Device::new(0)?;
    let s = &device.stream;
    let rope = cubin::module(&device.ctx, "rope")?.load_function("rope_table_kv")?;
    let data = fixture("rope.safetensors")?;
    let positions = rope_positions();
    let positions_device =
        s.clone_htod(&positions.iter().map(|&p| p as i32).collect::<Vec<_>>())?;
    let dummy = s.alloc_zeros::<bf16>(16)?;
    let sliding = RopeSpec {
        theta: 10000.0,
        pairs: 128,
        pair_stride: 128,
        denominator: 256,
    };
    let full = RopeSpec {
        theta: 1000000.0,
        pairs: 64,
        pair_stride: 256,
        denominator: 512,
    };
    let (mut cases, mut defects, mut undetected) = (0, 0, 0);
    for (tag, d, spec) in [("sliding", 256usize, sliding), ("full", 512usize, full)] {
        let half = d / 2;
        let table = spec.table(d as u32, CAPACITY)?;
        // |angle error| <= p * inv_i * 2^-24 (inverse frequency) + p * inv_i * 2^-24 (product), both F32 roundings.
        let cs_floor: Vec<f32> = positions
            .iter()
            .flat_map(|&p| {
                (0..half).map(move |i| {
                    if (i as u32) < spec.pairs {
                        let inv = 1.0 / spec.theta.powf((2 * i) as f32 / spec.denominator as f32);
                        p as f32 * inv * 2f32.powi(-23)
                    } else {
                        0.0
                    }
                })
            })
            .collect();
        for (name, reference) in [("cos", 0usize), ("sin", half)] {
            let want = tensor(&data, &format!("rope.{tag}.{name}"))?;
            let got: Vec<bf16> = positions
                .iter()
                .flat_map(|&p| {
                    table[p as usize * d + reference..p as usize * d + reference + half]
                        .iter()
                        .copied()
                })
                .collect();
            let want_half: Vec<bf16> = want
                .chunks(d)
                .flat_map(|row| row[..half].iter().copied())
                .collect();
            let stats = Stats::with_floor(&got, &want_half, Some(&cs_floor))?;
            println!("GEMMA4_ROPE_TABLE {}", stats.line(&format!("{tag}.{name}")));
            defects += usize::from(!stats.passes());
        }
        let upload = |table: &[bf16]| {
            let paired: Vec<_> = table
                .chunks_exact(d)
                .flat_map(|row| row.iter().chain(row).copied())
                .collect();
            s.clone_htod(&paired)
        };
        let table_device = upload(&table)?;
        let run = |table: &crate::backend::gpu::CudaSlice<bf16>,
                   x: &[bf16],
                   heads: usize|
         -> Result<Vec<bf16>> {
            let mut x = s.clone_htod(x)?;
            for row in 0..positions.len() {
                let mut view = x.slice_mut(row * heads * d..(row + 1) * heads * d);
                let start = positions_device.slice(row..row + 1);
                unsafe {
                    s.launch_builder(&rope)
                        .arg(&mut view)
                        .arg(&dummy)
                        .arg(&dummy)
                        .arg(table)
                        .arg(&start)
                        .arg(&1i32)
                        .arg(&(heads as i32))
                        .arg(&0i32)
                        .arg(&(d as i32))
                        .arg(&(CAPACITY as i32))
                        .arg(&((heads * d) as i32))
                        .launch(flat(heads * half))?;
                }
            }
            s.clone_dtoh(&x).context("Gemma device readback failed")
        };
        let mutants: Vec<(&str, crate::backend::gpu::CudaSlice<bf16>)> = if tag == "full" {
            [
                ("rotate_all_256", RopeSpec { pairs: 256, ..spec }),
                (
                    "denominator_256",
                    RopeSpec {
                        denominator: 256,
                        ..spec
                    },
                ),
                (
                    "denominator_128",
                    RopeSpec {
                        denominator: 128,
                        ..spec
                    },
                ),
            ]
            .into_iter()
            .map(|(name, mutant)| Ok((name, upload(&mutant.table(d as u32, CAPACITY)?)?)))
            .collect::<Result<_>>()?
        } else {
            Vec::new()
        };
        for heads in [1usize, 2, 8] {
            let key = format!("rope.{tag}.h{heads}");
            let x = tensor(&data, &format!("{key}.x"))?;
            let reference = tensor(&data, &format!("{key}.out"))?;
            let cos_ref = tensor(&data, &format!("rope.{tag}.cos"))?;
            let sin_ref = tensor(&data, &format!("rope.{tag}.sin"))?;
            // F_out = a*(F_cs+U(c)) + b*(F_cs+U(s)) + U(a|c|) + U(b|s|) + U(|out_ref|).
            let out_floor: Vec<f32> = (0..positions.len() * heads * d)
                .map(|e| {
                    let (row, lane) = (e / (heads * d), e % d);
                    let i = lane % half;
                    let base = e - lane;
                    let (a, b) = (
                        x[base + i].to_f32().abs(),
                        x[base + half + i].to_f32().abs(),
                    );
                    let (c, sn) = (cos_ref[row * d + i].to_f32(), sin_ref[row * d + i].to_f32());
                    let (fc, fs) = (
                        cs_floor[row * half + i] + bf16_ulp(c),
                        cs_floor[row * half + i] + bf16_ulp(sn),
                    );
                    let (cos_operand, sin_operand) = if lane < half { (a, b) } else { (b, a) };
                    cos_operand * fc
                        + sin_operand * fs
                        + bf16_ulp(cos_operand * c.abs())
                        + bf16_ulp(sin_operand * sn.abs())
                        + bf16_ulp(reference[e].to_f32())
                })
                .collect();
            let stats =
                Stats::with_floor(&run(&table_device, x, heads)?, reference, Some(&out_floor))?;
            println!("GEMMA4_ROPE {}", stats.line(&key));
            defects += usize::from(!stats.passes());
            for (name, mutant) in &mutants {
                let stats = Stats::new(&run(mutant, x, heads)?, reference)?;
                println!("GEMMA4_ROPE_MUTANT {name} {}", stats.line(&key));
                undetected += usize::from(!(stats.is_detected_mutant() && !stats.passes()));
            }
            if tag == "full" {
                let mut stride = x.to_vec();
                for (r, &p) in positions.iter().enumerate() {
                    for h in 0..heads {
                        let base = (r * heads + h) * d;
                        for i in 0..64usize {
                            let row = p as usize * d;
                            let (c, sn) = (table[row + i].to_f32(), table[row + half + i].to_f32());
                            let (a, b) = (x[base + i].to_f32(), x[base + 64 + i].to_f32());
                            stride[base + i] = bf16::from_f32(a * c - b * sn);
                            stride[base + 64 + i] = bf16::from_f32(b * c + a * sn);
                        }
                    }
                }
                let stats = Stats::new(&stride, reference)?;
                println!("GEMMA4_ROPE_MUTANT pair_stride_64 {}", stats.line(&key));
                undetected += usize::from(!(stats.is_detected_mutant() && !stats.passes()));
            }
            cases += 1;
        }
    }
    println!("GEMMA4_ROPE cases={cases} defects={defects} undetected_mutants={undetected}");
    ensure!(defects == 0 && undetected == 0, "GEMMA4_ROPE FAIL");
    Ok(())
}

#[test]
#[ignore = "requires CUDA, D512 model-definition fixtures and the published model"]
fn d512_table_kv_preparation_matches_definition_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let data = fixture("reference.safetensors")?;
    let dir = std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL missing")?);
    let spec = crate::model_spec::ModelSpec::read(&dir)?;
    let geometry = spec.layers[4]
        .geometry
        .context("D512 layer geometry missing")?;
    let (rows, d, capacity) = (14usize, 512usize, 640usize);
    let q = tensor(&data, "stage.a.q_proj")?;
    let k = tensor(&data, "stage.a.k_proj")?;
    let v = tensor(&data, "stage.a.v_proj")?;
    let q_rope = tensor(&data, "stage.a.q_rope")?;
    let q_width = spec.q_heads as usize * d;
    ensure!(
        q.len() == rows * q_width
            && q_rope.len() == rows * q_width
            && k.len() == rows * d
            && v.len() == rows * d,
        "D512 preparation fixture extents differ"
    );
    let first_head = |values: &[bf16]| -> Vec<bf16> {
        values
            .chunks_exact(q_width)
            .flat_map(|row| row[..d].iter().copied())
            .collect()
    };
    let mut qkv = Vec::with_capacity(rows * 3 * d);
    qkv.extend_from_slice(&first_head(q));
    qkv.extend_from_slice(k);
    qkv.extend_from_slice(v);
    let mut qkv = s.clone_htod(&qkv)?;
    let mut cache_k = s.alloc_zeros::<bf16>(capacity * d)?;
    let mut cache_v = s.alloc_zeros::<bf16>(capacity * d)?;
    let q_norm = s.clone_htod(&checkpoint_tensor(
        &dir,
        "model.language_model.layers.4.self_attn.q_norm.weight",
    )?)?;
    let k_norm = s.clone_htod(&checkpoint_tensor(
        &dir,
        "model.language_model.layers.4.self_attn.k_norm.weight",
    )?)?;
    let table = s.clone_htod(&geometry.rope.table(d as u32, capacity)?)?;
    let start = s.clone_htod(&[0i32])?;
    let function = cubin::module(&device.ctx, "rope")?.load_function("qknorm_rope_table_kv")?;
    unsafe {
        s.launch_builder(&function)
            .arg(&mut qkv)
            .arg(&mut cache_k)
            .arg(&mut cache_v)
            .arg(&q_norm)
            .arg(&k_norm)
            .arg(&table)
            .arg(&start)
            .arg(&-1i32)
            .arg(&(rows as i32))
            .arg(&1i32)
            .arg(&1i32)
            .arg(&(d as i32))
            .arg(&(capacity as i32))
            .arg(&0i32)
            .arg(&1e-6f32)
            .arg(&(d as u64))
            .arg(&((rows * d) as u64))
            .arg(&(d as u64))
            .arg(&((rows * 2 * d) as u64))
            .arg(&(d as u64))
            .launch(LaunchConfig {
                grid_dim: (3 * rows as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    let got_q = s.clone_dtoh(&qkv.slice(..rows * d))?;
    let got_k_staging = s.clone_dtoh(&qkv.slice(rows * d..rows * 2 * d))?;
    ensure!(
        got_k_staging == k,
        "GEMMA4_D512_PREP overwrote K staging rows in qkv"
    );
    let got_k = s.clone_dtoh(&cache_k.slice(..rows * d))?;
    let got_v = s.clone_dtoh(&cache_v.slice(..rows * d))?;
    let q_rope = first_head(q_rope);
    let expected = [
        ("q", got_q, &q_rope[..rows * d]),
        ("k", got_k, tensor(&data, "stage.a.k_rope")?),
        ("v", got_v, tensor(&data, "stage.a.v_norm")?),
    ];
    let mut defects = 0;
    for (name, actual, expected) in expected {
        let stats = Stats::new(&actual, expected)?;
        println!("GEMMA4_D512_PREP {name} {}", stats.line(name));
        defects += usize::from(!stats.passes());
    }
    ensure!(defects == 0, "GEMMA4_D512_PREP defects={defects}");
    Ok(())
}
