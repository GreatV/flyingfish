#[cfg(test)]
#[test]
fn route_plane_padding() {
    let words = [
        u32::MAX,
        0,
        7,
        0xdeadc0de,
        0x80000000,
        0x3f800000,
        0x7fc00017,
    ];
    let (ids, weights) = RouteReadback::unpack(&words, 3);
    assert_eq!(ids, [-1, 0, 7]);
    assert_eq!(
        weights.iter().map(|w| w.to_bits()).collect::<Vec<_>>(),
        words[4..]
    );
    for n in 1usize..=512 {
        let split = n.next_multiple_of(4);
        assert!(split >= n && split - n <= 3 && (split * 4).is_multiple_of(16));
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires a GPU window"]
fn packed_route_readback_gpu() -> Result<()> {
    use crate::backend::cuda::{Device, moe::testing};
    ensure!(std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"));
    let device = Device::new(0)?;
    let s = &device.stream;
    for (r, k) in [(1, 8), (16, 8), (1, 3), (16, 3)] {
        let n = (r * k) as usize;
        let mut buf = RouteReadback::new(s, r, k)?;
        let mut seeded = vec![0xdeadc0de; buf.words.len()];
        for a in 0..n {
            seeded[a] = (-(a as i32) - 1) as u32;
            seeded[n.next_multiple_of(4) + a] = 0x80000000 + a as u32;
        }
        s.memcpy_htod(&seeded, &mut buf.words)?;
        let (signed, bits) = buf.read(s)?;
        ensure!(
            signed
                .iter()
                .enumerate()
                .all(|(a, &v)| v == -(a as i32) - 1)
                && bits
                    .iter()
                    .enumerate()
                    .all(|(a, v)| v.to_bits() == 0x80000000 + a as u32)
        );
        let (ids, weights) = buf.planes(s)?;
        let zeros = s.alloc_zeros::<f32>(r as usize * 32)?;
        let bias_buf = s.alloc_zeros::<f32>(r as usize * 32)?;
        let logits = testing::dense(&zeros, s, r, 32)?;
        let bias = testing::dense(&bias_buf, s, r, 32)?;
        let ops = route::RouteOps::new(&device.ctx, s, 32, r as usize)?;
        let run = || {
            ops.topk_noaux_f32::<_, false>(
                logits,
                Some(bias),
                &mut TensorMut(ids),
                &mut TensorMut(weights),
                crate::model_spec::RouterScore::Sigmoid,
                1.0,
            )
        };
        run()?;
        let graph = testing::capture(s, run)?;
        let layers = if (r, k) == (1, 8) { 42 } else { 1 };
        for captured in [false, true] {
            for _ in 0..layers {
                if captured {
                    graph.launch()?;
                } else {
                    run()?;
                }
                let (got, values) = buf.read(s)?;
                ensure!(
                    got.iter()
                        .enumerate()
                        .all(|(a, &id)| id == (a % k as usize) as i32)
                        && values
                            .iter()
                            .all(|v| v.to_bits() == (1.0 / k as f32).to_bits())
                );
            }
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use crate::backend::cuda::{
        Device,
        contracts::view,
        linear::{Fp8ScaleRef, LinearWeightRef},
        moe::testing,
    };
    use crate::backend::gpu::{CudaSlice, DevicePtr};
    use crate::fp8::{Fp8BlockScale, Fp8ScaleLayout};
    use half::f16;

    const H: usize = 4096;
    const I: usize = 2048;
    const E: usize = 288;
    const K: usize = 8;

    fn word(value: f32, half: bool) -> bf16 {
        if half {
            bf16::from_bits(f16::from_f32(value).to_bits())
        } else {
            bf16::from_f32(value)
        }
    }

    fn widen(value: bf16, half: bool) -> f32 {
        if half {
            f16::from_bits(value.to_bits()).to_f32()
        } else {
            value.to_f32()
        }
    }

    fn coefficient(group: usize, seed: usize) -> f32 {
        let magnitude = if seed == 2 {
            [0.61, 1.13, 1.79][group % 3]
        } else {
            [0.5, 1.0, 2.0][(group + seed) % 3]
        };
        if (group + seed).is_multiple_of(2) {
            magnitude
        } else {
            -magnitude
        }
    }

    struct Matrix {
        codes: CudaSlice<u8>,
        scales: CudaSlice<f32>,
        weight: LinearWeightRef,
    }

    impl Matrix {
        fn new(
            s: &Arc<CudaStream>,
            n: usize,
            k: usize,
            seed: usize,
            extreme: Option<f32>,
        ) -> Result<Self> {
            let mut codes = vec![0; n * k];
            let mut scales = vec![1.0f32; (n / 128) * (k / 128)];
            for r in 0..n {
                let v = extreme.unwrap_or_else(|| coefficient(r / 128, seed));
                codes[r * k + r % k] = if v.is_sign_negative() { 0xb8 } else { 0x38 };
                scales[(r / 128) * (k / 128) + (r % k) / 128] = v.abs();
            }
            let codes = s.clone_htod(&codes)?;
            let scales = s.clone_htod(&scales)?;
            let weight = LinearWeightRef::Fp8 {
                codes: view(&codes, s, 0, [n as u32, k as u32], [k as u64, 1])?,
                scale: Fp8ScaleRef::F32(view(
                    &scales,
                    s,
                    0,
                    [(n / 128) as u32, (k / 128) as u32],
                    [(k / 128) as u64, 1],
                )?),
                layout: Fp8ScaleLayout::Block(Fp8BlockScale::new(
                    [128, 128],
                    safetensors::Dtype::F32,
                )?),
            };
            Ok(Self {
                codes,
                scales,
                weight,
            })
        }
        fn pointers(&self, s: &Arc<CudaStream>) -> [u64; 2] {
            [self.codes.device_ptr(s).0, self.scales.device_ptr(s).0]
        }
    }

    fn projected(v: f32, w: f32) -> f32 {
        (448.0 * v.signum() * w.signum()) * ((v.abs() * (1.0 / 448.0)) * w.abs())
    }

    fn hidden(x: f32, coeff: [f32; 2], half: bool) -> [f32; 3] {
        let round = |v| widen(word(v, half), half);
        let g = round(projected(x, coeff[0]));
        let u = round(projected(x, coeff[1]));
        let bounded = g.min(7.0);
        let sigmoid = if bounded >= 0.0 {
            1.0 / (1.0 + (-bounded).exp())
        } else {
            let e = bounded.exp();
            e / (1.0 + e)
        };
        let act = round(round(bounded * sigmoid) * u.clamp(-7.0, 7.0));
        [g, u, act]
    }

    #[test]
    fn routed_block128_physical_word_control() {
        assert_eq!(widen(word(1.0, true), false), 1.0 / 128.0);
        assert_eq!(widen(word(1.0, false), true), 1.875);
        assert_eq!(word(65_504.0, true).to_bits(), 0x7bff);
        assert!(!widen(word(65_536.0, true), true).is_finite());
    }

    #[test]
    #[ignore = "requires a GPU window"]
    fn routed_block128_storage_gpu() -> Result<()> {
        crate::test_support::gpu_window("GPU window not acknowledged")?;
        let device = Device::new(0)?;
        let s = &device.stream;
        let half = device.info.arch.fp16_stored_half();
        let child = std::env::var("FF_MOE_CHILD").ok();
        let mode = child.as_deref().map(|m| m.trim_end_matches("-graph"));
        let extreme = match mode {
            None | Some("nan") => None,
            Some("positive") => Some(65536.0),
            Some("negative") => Some(-65536.0),
            Some("max") => Some(65504.0),
            Some("min") => Some(-65504.0),
            Some(mode) => anyhow::bail!("unexpected quantization case {mode}"),
        };
        let w = [
            Matrix::new(s, I, H, 0, extreme)?,
            Matrix::new(s, I, H, 1, None)?,
            Matrix::new(s, H, I, 2, None)?,
        ];
        let sh = [
            Matrix::new(s, I, H, 3, None)?,
            Matrix::new(s, I, H, 4, None)?,
            Matrix::new(s, H, I, 5, None)?,
        ];
        let shared = sh.each_ref().map(|m| m.weight);
        let mut table = vec![0u64; E * 6];
        for (e, entry) in table.as_chunks_mut::<6>().0.iter_mut().enumerate() {
            for (pair, m) in
                entry
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip([&w[e % 2], &w[1 - e % 2], &w[2]])
            {
                pair.copy_from_slice(&m.pointers(s));
            }
        }
        let slots = s.clone_htod(&table)?;
        let valid = s.clone_htod(&[1u32; E])?;
        let router = s.alloc_zeros::<bf16>(E * H)?;
        let residual = cubin::module(&device.ctx, "norm")?.load_function("residual")?;
        for m in [1usize, 8, 9, 16] {
            let shape = [m as u32, H as u32];
            let mut host_x = (0..m * H)
                .map(|j| {
                    let v = if extreme.is_some() {
                        1.0
                    } else {
                        coefficient(j / H + j % H / 128, 0)
                    };
                    word(v, half)
                })
                .collect::<Vec<_>>();
            let route_x = s.clone_htod(&host_x)?;
            if mode == Some("nan") {
                host_x[17] = bf16::from_bits(0x7e00);
            }
            let x = s.clone_htod(&host_x)?;
            let output = s.alloc_zeros::<bf16>(m * H)?;
            let delta = s.clone_htod(&vec![word(0.25, half); m * H])?;
            let input = view(&x, s, 0, shape, [H as u64, 1])?;
            let route_input = view(&route_x, s, 0, shape, [H as u64, 1])?;
            let out = TensorMut(view(&output, s, 0, shape, [H as u64, 1])?);
            let bias = s.clone_htod(
                &(0..m * E)
                    .map(|j| (j % E) as f32 / 16.0)
                    .collect::<Vec<_>>(),
            )?;
            let plan = NativeMoe::new(
                &device.ctx,
                s,
                NativeMoeGeometry {
                    hidden: H as u32,
                    intermediate: I as u32,
                    experts: E as u32,
                    top_k: K as u32,
                    scaling: 3.0,
                    limit: 7.0,
                },
                NativeMoeWeights {
                    router: view(&router, s, 0, [E as u32, H as u32], [H as u64, 1])?,
                    bias: view(&bias, s, 0, [m as u32, E as u32], [E as u64, 1])?,
                    slots: view(&slots, s, 0, [E as u32, 6], [6, 1])?,
                    valid: view(&valid, s, 0, [E as u32], [1])?,
                    shared,
                },
                m as u32,
            )?;
            device.finish_upload()?;
            let execute = || -> Result<()> {
                plan.enqueue_route(s, route_input)?;
                plan.run(s, input, &out)?;
                unsafe {
                    s.launch_builder(&residual)
                        .arg(&out.0.ptr)
                        .arg(&delta)
                        .arg(&((m * H) as i32))
                        .launch(LaunchConfig {
                            grid_dim: (m as u32, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
                Ok(())
            };
            for graph in [false, true] {
                if !graph && child.as_deref().is_some_and(|m| m.ends_with("-graph")) {
                    continue;
                }
                let result = (|| -> Result<()> {
                    if graph {
                        testing::capture(s, execute)?.launch()?;
                    } else {
                        execute()?;
                    }
                    s.synchronize()?;
                    Ok(())
                })();
                if matches!(mode, Some("positive" | "negative" | "nan")) {
                    use cudarc::driver::{DriverError, sys::CUresult};
                    let err = result.expect_err("invalid activation accepted");
                    ensure!(
                        err.downcast_ref::<DriverError>().is_some_and(|e| matches!(
                            e.0,
                            CUresult::CUDA_ERROR_ASSERT
                                | CUresult::CUDA_ERROR_ILLEGAL_INSTRUCTION
                                | CUresult::CUDA_ERROR_LAUNCH_FAILED
                        )),
                        "unexpected numerical error {err:?}"
                    );
                    std::process::exit(3);
                }
                result?;
                let b = &plan._buffers;
                let gates = s.clone_dtoh(&b._gate)?;
                if let Some(v) = extreme {
                    let ups = s.clone_dtoh(&b._up)?;
                    ensure!(
                        gates.iter().chain(&ups).any(|a| *a == word(v, half)),
                        "endpoint missing"
                    );
                    continue;
                }
                let ups = s.clone_dtoh(&b._up)?;
                let acts = s.clone_dtoh(&b._activation)?;
                let input_q = s.clone_dtoh(&b._codes)?;
                let input_s = s.clone_dtoh(&b._scales)?;
                let down_q = s.clone_dtoh(&b._down_codes)?;
                let down_s = s.clone_dtoh(&b._down_scales)?;
                let parts = s.clone_dtoh(&b._contributions)?;
                let shared_out = s.clone_dtoh(&b._shared_out)?;
                let actual = s.clone_dtoh(&output)?;
                let (ids, weights) = plan.read_route(s)?;
                assert!(s.clone_dtoh(&b._done)?.iter().all(|&d| d == 1));
                let mut rounded_witnesses = 0usize;
                for r in 0..m {
                    for h in 0..H {
                        let j = r * H + h;
                        let x = widen(host_x[j], half);
                        assert_eq!(input_q[j], if x < 0.0 { 0xfe } else { 0x7e });
                        assert_eq!(
                            input_s[j / 128].to_bits(),
                            (x.abs() * (1.0f32 / 448.0)).to_bits()
                        );
                        let i = h % I;
                        let g = i / 128;
                        let source = widen(host_x[r * H + i], half);
                        let mut sum = 0.0f32;
                        for slot in (0..K).rev() {
                            let a = r * K + slot;
                            assert_eq!(ids[a], (E - 1 - slot) as i32);
                            assert_eq!(weights[a], 0.375);
                            let seed = ids[a] as usize % 2;
                            let [gate, up, act] = hidden(
                                source,
                                [coefficient(g, seed), coefficient(g, 1 - seed)],
                                half,
                            );
                            let t = a * I + i;
                            assert_eq!(
                                [gates[t], ups[t], acts[t]],
                                [word(gate, half), word(up, half), word(act, half)]
                            );
                            assert_eq!(
                                down_s[t / 128].to_bits(),
                                (act.abs() * (1.0f32 / 448.0)).to_bits()
                            );
                            assert_eq!(down_q[t], if act < 0.0 { 0xfe } else { 0x7e });
                            let unrounded = projected(act, coefficient(h / 128, 2));
                            let down = word(unrounded, half);
                            let part = word(widen(down, half) * weights[a], half);
                            rounded_witnesses +=
                                usize::from(part != word(unrounded * weights[a], half));
                            assert_eq!(parts[a * H + h], part);
                            sum = widen(word(sum + widen(part, half), half), half);
                        }
                        let act =
                            hidden(source, [coefficient(g, 3), coefficient(g, 4)], half)[2];
                        let want_shared = word(projected(act, coefficient(h / 128, 5)), half);
                        assert_eq!(shared_out[j], want_shared);
                        let joined = widen(word(sum + widen(want_shared, half), half), half);
                        assert_eq!(actual[j], word(joined + 0.25, half));
                    }
                }
                assert!(
                    rounded_witnesses > 0,
                    "unrounded route multiplication control"
                );
            }
            if child.is_some() {
                break;
            }
        }
        if half && child.is_none() {
            for (mode, want) in [
                ("max", 0),
                ("min", 0),
                ("positive", 3),
                ("negative", 3),
                ("nan", 3),
                ("positive-graph", 3),
                ("negative-graph", 3),
                ("nan-graph", 3),
            ] {
                let status = std::process::Command::new(std::env::current_exe()?)
                    .args([
                        "routed_block128_storage_gpu",
                        "--ignored",
                        "--test-threads=1",
                    ])
                    .env("FF_MOE_CHILD", mode)
                    .status()?;
                ensure!(
                    status.code() == Some(want),
                    "activation gate {mode}: {status}"
                );
            }
        }
        Ok(())
    }
}
