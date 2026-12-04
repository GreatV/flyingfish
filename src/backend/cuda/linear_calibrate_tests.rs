use super::*;

#[test]
fn calibration_decodes_the_stored_half() -> Result<()> {
    for bits in [0x7c00, 0xfc00] {
        let pair = [bf16::from_bits(bits)];
        assert_eq!(relative_error(&pair, &pair, false)?, 0.0);
        assert!(relative_error(&pair, &pair, true).is_err());
    }
    for bits in [0x7bff, 0xfbff] {
        let value = [bf16::from_bits(bits)];
        assert_eq!(relative_error(&value, &value, true)?, 0.0);
    }
    let one = [bf16::from_bits(0x3c00)];
    let twice = [bf16::from_bits(0x4000)];
    assert_eq!(relative_error(&one, &twice, true)?, 1.0);
    assert_eq!(relative_error(&one, &twice, false)?, 255.0);
    let raw = super::super::random_values(257, 1);
    let fp16 = stimulus(257, 1, true);
    let bf16 = stimulus(257, 1, false);
    assert!(raw.zip(fp16).zip(bf16).all(|((x, a), b)| {
        a.to_bits() == half::f16::from_f32(x).to_bits() && b == half::bf16::from_f32(x)
    }));
    Ok(())
}

#[test]
#[ignore = "CUDA correctness window and an empty runtime directory"]
fn native_and_skinny_stored_half_gpu() -> Result<()> {
    use super::super::blas::Blas;
    use std::collections::BTreeSet;
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "GPU window required"
    );
    let device = Device::new(0)?;
    let ops = Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let stream = &device.stream;
    let fp16 = device.info.arch.fp16_stored_half();
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("runtime directory required")?,
    );
    ensure!(
        runtime.read_dir()?.next().is_none(),
        "empty runtime required"
    );
    let (output, input) = (1024, 2048);
    let select = |o: usize| (29 * o + 7) % input;
    let mut weights = vec![bf16::ZERO; output * input];
    for o in 0..output {
        weights[o * input + select(o)] = if fp16 {
            bf16::from_bits(0x3c00)
        } else {
            bf16::ONE
        };
    }
    let w = stream.clone_htod(&weights)?;
    for rows in [1, 2, 16] {
        let shape = LinearShape {
            rows,
            output,
            input,
        };
        let mut blas = Blas::new(
            &device,
            &ops,
            &runtime,
            Rc::new(Closure::new(false, "stored half gate".into())),
        )?;
        let native = if rows == 1 {
            LinearImpl::Cublas
        } else {
            blas.bind_row_family(shape)?;
            blas.prepare_row_family(shape)?;
            LinearImpl::CublasLt(blas.row_family_identity(shape)?)
        };
        let values = stimulus(rows * input, 1, fp16);
        let expected: Vec<_> = values
            .chunks_exact(input)
            .flat_map(|row| (0..output).map(move |o| row[select(o)]))
            .collect();
        let x = stream.clone_htod(&values)?;
        let mut y = stream.alloc_zeros(rows * output)?;
        for winner in [native.clone(), LinearImpl::Skinny] {
            let trials = [native.clone(), LinearImpl::Skinny]
                .into_iter()
                .map(|implementation| {
                    let median = if implementation == winner { 1.0 } else { 2.0 };
                    Trial {
                        implementation,
                        samples: 12,
                        median_us: median,
                        p10_us: median,
                        p90_us: median,
                    }
                })
                .collect();
            let cache = Cache {
                schema: cache_schema(fp16),
                choice: LinearChoice {
                    shape,
                    key: device.key.clone(),
                    implementation: winner.clone(),
                    median_us: 1.0,
                },
                trials,
                rel_rmse: 0.0,
                wall_ms: 1.0,
            };
            super::super::closure::write_cache(&blas.choice_path(shape), &cache)?;
            blas.load_choices(&BTreeSet::from([shape]))?;
            blas.linear(&w, &x.slice(..), &mut y.slice_mut(..), rows, output, input)?;
            let actual = stream.clone_dtoh(&y)?;
            ensure!(
                relative_error(&expected, &actual, fp16)? == 0.0,
                "stored-half calibration {shape:?} {winner:?}"
            );
        }
    }
    println!(
        "PASS linear_calibration_stored_half fp16={fp16} rows=1,2,16 weight=1024x2048 arms=6 error=0"
    );
    Ok(())
}

#[test]
#[ignore = "requires a GPU window"]
fn partial_linear_writers_fail_before_timing_gpu() -> Result<()> {
    ensure!(std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"));
    let d = Device::new(0)?;
    let ops = Ops::new(&d.ctx)?;
    let env = Environment::new(
        &d,
        &ops,
        Path::new("."),
        Rc::new(Closure::new(true, "output coverage".into())),
    )?;
    let shape = LinearShape {
        rows: 8,
        output: 2048,
        input: 256,
    };
    let s = &d.stream;
    let source = s.clone_htod(&vec![bf16::ONE; shape.rows * shape.output])?;
    d.finish_upload()?;
    let mut scratch = None;
    for graph_only in [false, true] {
        let trial = (&[LinearImpl::Cublas][..], &mut scratch);
        let result = env.measure(shape, trial, |implementation, out| {
            let captured =
                s.capture_status()? != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
            let omit = if graph_only {
                captured
            } else {
                *implementation == LinearImpl::Skinny
            };
            let n = if omit {
                out.len() - shape.output
            } else {
                out.len()
            };
            s.memcpy_dtod(&source.slice(..n), &mut out.slice_mut(..n))?;
            Ok(())
        });
        let cause = result.err().context("partial linear writer passed")?;
        ensure!(
            cause
                .root_cause()
                .to_string()
                .contains("nonfinite linear calibration output"),
            "{cause:#}"
        );
    }
    Ok(())
}

#[test]
fn cache_rejects_stale_identity_and_wrong_winner() {
    let valid = LinearShape {
        rows: 1,
        output: 2048,
        input: 10240,
    };
    check_extent(valid, 2048 * 10240, 10240).unwrap();
    assert!(
        check_extent(
            LinearShape {
                input: 86016,
                ..valid
            },
            2048 * 10240,
            86016
        )
        .is_err()
    );
    assert!(check_extent(valid, 2048 * 10240 - 1, 10240).is_err());
    assert!(check_extent(valid, 2048 * 10240, 10239).is_err());
    let key = CacheKey {
        device_uuid: "device".into(),
        driver_version: "driver".into(),
        binary_version: "binary".into(),
        cublaslt_version: 130201,
    };
    let shape = LinearShape {
        rows: 8,
        output: 2048,
        input: 2048,
    };
    let identities = [0, 1].map(|id| {
        LinearImpl::CublasLt(crate::backend::setup::LtAlgorithm {
            id,
            tile: 20,
            split_k: 1,
            reduction: 0,
            swizzle: 0,
            custom: 0,
            stages: 16,
            inner: 0,
            cluster: 0,
        })
    });
    let mut cache = Cache {
        schema: cache_schema(false),
        choice: LinearChoice {
            shape,
            key: key.clone(),
            implementation: LinearImpl::Skinny,
            median_us: 10.0,
        },
        trials: vec![
            Trial {
                implementation: identities[0].clone(),
                samples: 12,
                median_us: 20.0,
                p10_us: 18.0,
                p90_us: 22.0,
            },
            Trial {
                implementation: identities[1].clone(),
                samples: 12,
                median_us: 21.0,
                p10_us: 19.0,
                p90_us: 23.0,
            },
            Trial {
                implementation: LinearImpl::Skinny,
                samples: 12,
                median_us: 10.0,
                p10_us: 9.0,
                p90_us: 11.0,
            },
        ],
        rel_rmse: 0.003,
        wall_ms: 50.0,
    };
    check(&cache, &key, shape, false).unwrap();
    assert!(check(&cache, &key, shape, true).is_err());
    cache.schema = cache_schema(true);
    assert!(check(&cache, &key, shape, true).is_err());
    cache.rel_rmse = 0.0;
    check(&cache, &key, shape, true).unwrap();
    cache.schema = cache_schema(false);
    let elapsed = cache.wall_ms;
    for invalid in [-1.0, 0.0, f64::NAN, f64::INFINITY] {
        cache.wall_ms = invalid;
        assert!(check(&cache, &key, shape, false).is_err());
    }
    cache.wall_ms = elapsed;
    let old = cache.trials[0].p10_us;
    cache.trials[0].p10_us = cache.trials[0].median_us + 1.0;
    assert!(check(&cache, &key, shape, false).is_err());
    cache.trials[0].p10_us = cache.trials[0].median_us;
    check(&cache, &key, shape, false).unwrap();
    cache.trials[0].p10_us = old;
    let mut stale = key.clone();
    stale.cublaslt_version += 1;
    assert!(check(&cache, &stale, shape, false).is_err());
    stale = key.clone();
    stale.driver_version = "new driver".into();
    assert!(
        check(&cache, &stale, shape, false)
            .unwrap_err()
            .to_string()
            .contains("identity")
    );
    cache.choice.implementation = identities[0].clone();
    assert!(
        check(&cache, &key, shape, false)
            .unwrap_err()
            .to_string()
            .contains("winner")
    );
    cache.choice.implementation = LinearImpl::Skinny;
    cache.trials[1].median_us = f64::NAN;
    assert!(
        check(&cache, &key, shape, false)
            .unwrap_err()
            .to_string()
            .contains("measurements")
    );
}

#[test]
#[ignore = "GPU required for cold L2 scratch"]
fn calibration_scratch_gpu() -> Result<()> {
    use cudarc::driver::DevicePtr;
    let device = Device::new(0)?;
    let ops = Ops::new(&device.ctx)?;
    let stream = &device.stream;
    let count = device.info.l2_bytes.max(1024 * 1024);
    let mut group = None;
    let mut previous = None;
    for (label, samples) in [(c"linear.l2.first", 2), (c"linear.l2.reuse", 3)] {
        let _range = super::super::profile::Range::new(true, label);
        let buffers = ColdL2::prepare(&mut group, stream, device.info.l2_bytes)?;
        let pointers = (
            buffers.flush.device_ptr(stream).0,
            buffers.zeros.device_ptr(stream).0,
        );
        ensure!(
            pointers.0 != pointers.1
                && buffers.flush.len() == count
                && buffers.zeros.len() == count,
            "invalid L2 scratch"
        );
        if let Some(old) = previous {
            ensure!(
                old == pointers,
                "cold shapes did not reuse both allocations"
            );
        }
        previous = Some(pointers);
        for _ in 0..samples {
            buffers.evict(stream, &ops.residual)?;
        }
        stream.synchronize()?;
        for i in [0, 512 * 1024 - 1, 512 * 1024, count - 1] {
            ensure!(
                stream.clone_dtoh(&buffers.flush.slice(i..i + 1))?[0].to_bits()
                    == bf16::ONE.to_bits(),
                "eviction changed seeded value"
            );
            ensure!(
                stream.clone_dtoh(&buffers.zeros.slice(i..i + 1))?[0].to_bits() == 0,
                "eviction changed zero operand"
            );
        }
    }
    {
        let _range = super::super::profile::Range::new(true, c"linear.l2.release");
        drop(group);
        stream.synchronize()?;
    }
    println!(
        "PASS calibration_scratch elements={count} seed_bytes={} device_bytes={} evictions=5",
        count * 2,
        count * 4
    );
    Ok(())
}
