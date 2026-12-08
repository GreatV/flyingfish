use super::*;

/// The per-element host fold `bf16_agreement_partials` replaces, over `len` BF16 pairs read back from `a`, `b`.
fn host_agreement(
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
    a: u64,
    b: u64,
    len: usize,
) -> Result<Agreement> {
    stream.synchronize()?;
    let mut lhs = vec![bf16::ZERO; len.min(1 << 20)];
    let mut rhs = lhs.clone();
    let mut agreement = Agreement::default();
    for at in (0..len).step_by(lhs.len()) {
        let count = lhs.len().min(len - at);
        let offset = u64::try_from(at * 2)?;
        unsafe {
            cudarc::driver::result::memcpy_dtoh_sync(&mut lhs[..count], a + offset)?;
            cudarc::driver::result::memcpy_dtoh_sync(&mut rhs[..count], b + offset)?;
        }
        for (&reference, &trial) in lhs[..count].iter().zip(&rhs[..count]) {
            let (x, y) = (reference.to_f32(), trial.to_f32());
            ensure!(
                x.is_finite() && y.is_finite(),
                "nonfinite dense Lt setup output"
            );
            agreement.different |= reference.to_bits() != trial.to_bits();
            let d = (x - y).abs();
            agreement.largest = agreement.largest.max(d);
            agreement.peak = agreement.peak.max(x.abs());
            agreement.residual += f64::from(d).powi(2);
            agreement.energy += f64::from(x).powi(2);
        }
    }
    Ok(agreement)
}

#[test]
#[ignore = "CUDA window for production dense Lt repeat extents"]
fn dense_repeat_matches_host_words() -> Result<()> {
    use crate::backend::cuda::Device;
    use cudarc::driver::DevicePtr;
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let stream = &device.stream;
    let scan = crate::backend::cuda::cubin::module(&device.ctx, "q38_common")?
        .load_function("bf16_repeat_flags")?;
    let mut flags = stream.alloc_zeros::<u32>(1)?;
    for (len, stripe) in [
        (39_741 * 7_168, 39_741 * 7_168),
        (3_057 * 28_672, 3_057 * 28_672),
        (19_871 * 28_672, 9_935 * 28_672),
    ] {
        let mut a = stream.alloc_zeros::<bf16>(len)?;
        let mut b = stream.alloc_zeros::<bf16>(len)?;
        for (first, lhs, rhs, expected) in [
            (0, 0, 0, Err("dense Lt setup output has no signal")),
            (0, 0x8000, 1, Err("dense Lt setup output has no signal")),
            (0, 1, 1, Ok(true)),
            (0, 0x3f80, 0x3f81, Ok(false)),
            (1, 0, 0x8000, Ok(false)),
            (0, 0x7f80, 0x3f80, Err("nonfinite dense Lt setup output")),
            (0, 0, 0x7fc1, Err("nonfinite dense Lt setup output")),
        ] {
            stream.memcpy_htod(&[bf16::from_bits(first)], &mut a.slice_mut(..1))?;
            stream.memcpy_htod(&[bf16::from_bits(first)], &mut b.slice_mut(..1))?;
            stream.memcpy_htod(&[bf16::from_bits(lhs)], &mut a.slice_mut(len - 1..))?;
            stream.memcpy_htod(&[bf16::from_bits(rhs)], &mut b.slice_mut(len - 1..))?;
            let (ap, _a) = a.device_ptr(stream);
            let (bp, _b) = b.device_ptr(stream);
            let mut bits = 0;
            for part in comparison_stripes(len, stripe) {
                if stripe < len && part.end == len && first == 1 {
                    assert!(flags_match(bits)?, "earlier stripes differ");
                }
                let offset = (part.start * 2) as u64;
                bits |= repeat_flags(
                    stream,
                    &scan,
                    &mut flags,
                    [ap + offset, bp + offset],
                    part.len(),
                    device.info.sms,
                )?;
            }
            let actual = flags_match(bits);
            let host = host_agreement(stream, ap, bp, len).and_then(|oracle| oracle.accepts(true));
            assert_eq!(
                host.map_err(|e| e.to_string()),
                expected.map_err(String::from)
            );
            assert_eq!(
                actual.map_err(|e| e.to_string()),
                expected.map_err(String::from),
                "{len} words, tail {lhs:04x}/{rhs:04x}"
            );
            if stripe < len && first == 1 {
                println!(
                    "DENSE_LT_STRIPE_CONTROL words={len} stripes={} last_word={:04x}/{:04x} prefix_equal=true complete_equal=false",
                    len.div_ceil(stripe),
                    lhs,
                    rhs
                );
            }
        }
    }
    Ok(())
}

/// `|device - host| <= terms * f64::EPSILON * |host|`: twice the rounding bound of the host's sequential
/// F64 sum of `terms` positive values; exact when `host` is zero. 2026-12-03: corrected from `1e-12 * |host|`,
/// which was below the host fold's own rounding (4.5e-11 measured over 284,863,488 words).
fn within(device: f64, host: f64, terms: usize) -> bool {
    if host == 0.0 {
        device == 0.0
    } else {
        (device - host).abs() <= terms as f64 * f64::EPSILON * host.abs()
    }
}

#[test]
#[ignore = "CUDA window for production dense Lt agreement extents"]
fn agreement_partials_match_the_host_fold_gpu() -> Result<()> {
    use crate::backend::cuda::Device;
    use cudarc::driver::DevicePtr;
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let stream = &device.stream;
    let kernel = crate::backend::cuda::cubin::module(&device.ctx, "q38_common")?
        .load_function("bf16_agreement_partials")?;
    let sms = device.info.sms;
    let mut partials = stream.alloc_zeros::<f64>(5 * 8 * sms)?;
    let len = 39_741 * 7_168;
    let reference: Vec<bf16> = (0..len)
        .map(|i| {
            bf16::from_f32(((i % 9_973) as f32 - 4_986.0) / 1_024.0 + (i % 101) as f32 / 4_096.0)
        })
        .collect();
    let peak = reference
        .iter()
        .map(|v| v.to_f32().abs())
        .fold(0f32, f32::max);
    let bound = 2f32.powi(peak.log2().floor() as i32 - 7);
    let planted = reference
        .iter()
        .position(|v| v.to_bits() == 0)
        .context("pattern has no zero word")?;
    let a = stream.clone_htod(&reference)?;
    let mut b = stream.alloc_zeros::<bf16>(len)?;
    let mut mismatches = 0;
    for (name, expected) in [
        ("identical", true),
        ("ulp", true),
        ("half_bound", true),
        ("twice_bound", false),
    ] {
        let mut trial = reference.clone();
        match name {
            "ulp" => {
                for (i, value) in trial.iter_mut().enumerate() {
                    if i % 9_973 == 17 {
                        *value = bf16::from_bits(value.to_bits() ^ 1);
                    }
                }
            }
            "half_bound" => trial[planted] = bf16::from_f32(0.5 * bound),
            "twice_bound" => trial[planted] = bf16::from_f32(2.0 * bound),
            _ => {}
        }
        stream.memcpy_htod(&trial, &mut b)?;
        let (ap, _a) = a.device_ptr(stream);
        let (bp, _b) = b.device_ptr(stream);
        let host = host_agreement(stream, ap, bp, len)?;
        let split = len / 2 + 1_009;
        let whole: Vec<_> = std::iter::once(0..len).collect();
        for (stripes, parts) in [(1, whole), (2, vec![0..split, split..len])] {
            let mut gpu = Agreement::default();
            for part in parts {
                let offset = (part.start * 2) as u64;
                gpu.fold(&agreement_partials(
                    stream,
                    &kernel,
                    &mut partials,
                    [ap + offset, bp + offset],
                    (part.len(), sms),
                )?)?;
            }
            let (gpu_accepts, host_accepts) = (gpu.accepts(false)?, host.accepts(false)?);
            let equal = gpu.different == host.different
                && gpu.largest.to_bits() == host.largest.to_bits()
                && gpu.peak.to_bits() == host.peak.to_bits()
                && within(gpu.residual, host.residual, len)
                && within(gpu.energy, host.energy, len)
                && gpu_accepts == host_accepts
                && host_accepts == expected;
            println!(
                "DENSE_LT_AGREEMENT case={name} words={len} stripes={stripes} different={} largest={:?} peak={:?} bound={bound:?} residual_host={:?} residual_gpu={:?} energy_host={:?} energy_gpu={:?} accepts_host={host_accepts} accepts_gpu={gpu_accepts} expected={expected} status={}",
                gpu.different,
                gpu.largest,
                gpu.peak,
                host.residual,
                gpu.residual,
                host.energy,
                gpu.energy,
                if equal { "PASS" } else { "FAIL" }
            );
            mismatches += usize::from(!equal);
        }
    }
    ensure!(mismatches == 0, "{mismatches} agreement cases differ");
    Ok(())
}

#[test]
fn swap_restores_the_pre_qualification_family_plan() -> Result<()> {
    let shape = LinearShape {
        rows: 1024,
        output: 28_672,
        input: 5_376,
    };
    let key = |family| (shape.rows, shape.output, shape.input, 0, family);
    let qualified = 21u8;
    let previous = 6u8;
    let mut plans =
        std::collections::BTreeMap::from([(key(false), qualified), (key(true), qualified)]);
    let mut parents =
        std::collections::BTreeMap::from([((shape, false), previous), ((shape, true), previous)]);
    let bound = Blas::exchange_dense_parents(&mut parents, &mut plans)?;
    assert_eq!(bound, 2);
    assert_eq!(plans[&key(true)], previous);
    assert_eq!(plans[&key(false)], previous);
    Blas::exchange_dense_parents(&mut parents, &mut plans)?;
    assert_eq!(plans[&key(true)], qualified);
    Ok(())
}

#[test]
fn unchunked_ffn_family_adopts_without_overwriting_chunk_tail() {
    assert!(adopts_qualified_family(true, 4_103, Some(0)));
    assert!(adopts_qualified_family(true, 4_103, None));
    assert!(adopts_qualified_family(true, 1_024, Some(853)));
    assert!(!adopts_qualified_family(true, 853, Some(853)));
    assert!(!adopts_qualified_family(false, 4_103, None));
    assert!(!adopts_qualified_family(false, 1_024, Some(853)));
}

#[test]
fn dense_cache_rejects_an_unmeasured_or_noise_level_switch() -> Result<()> {
    let parent = LtAlgorithm {
        id: 1,
        tile: 0,
        split_k: 1,
        reduction: 0,
        swizzle: 0,
        custom: 0,
        stages: 0,
        inner: 0,
        cluster: 0,
    };
    let alt = LtAlgorithm { id: 2, ..parent };
    let descriptor = Descriptor {
        key: CacheKey {
            device_uuid: "gpu".into(),
            driver_version: "driver".into(),
            binary_version: "binary".into(),
            cublaslt_version: 1,
        },
        sm: 89,
        shape: LinearShape {
            rows: 67,
            input: 128,
            output: 256,
        },
        alignment: [256; 4],
        workspace: 0,
        ffn_tail: None,
        incumbent: parent,
        family: false,
    };
    let mut cached = Selection {
        descriptor: descriptor.clone(),
        incumbent: parent,
        algorithm: alt,
        required_workspace: 0,
        medians_ms: vec![(parent, 100.0), (alt, 97.0)],
        challenger_margin: Some(0.03),
        fill_seconds: 1.0,
    };
    cached.validate(&descriptor)?;
    cached.algorithm = LtAlgorithm { id: 7, ..alt };
    assert!(cached.validate(&descriptor).is_err());
    cached.medians_ms[1].1 = 98.0;
    cached.challenger_margin = Some(0.02);
    cached.algorithm = alt;
    assert!(cached.validate(&descriptor).is_err());
    cached.algorithm = parent;
    cached.validate(&descriptor)?;
    cached.challenger_margin = Some(0.04);
    assert!(cached.validate(&descriptor).is_err());
    cached.challenger_margin = Some(0.02);
    let dir = std::env::temp_dir().join(format!("ff-dense-lt-reorder-{}", std::process::id()));
    std::fs::create_dir(&dir)?;
    let (first, filled) = descriptor.selection(&dir, || Ok(cached))?;
    assert!(filled);
    let reordered = [alt, parent];
    let (warm, filled) = descriptor.selection(&dir, || {
        anyhow::bail!(
            "reordered rank zero {:?} triggered a new fill",
            reordered[0]
        )
    })?;
    assert!(!filled);
    assert_eq!(warm.incumbent, first.incumbent);
    assert_eq!(warm.algorithm, first.algorithm);
    assert_ne!(warm.algorithm, reordered[0]);
    let mut expanded = warm;
    for id in 3..=12 {
        expanded
            .medians_ms
            .push((LtAlgorithm { id, ..parent }, 100.0));
    }
    assert!(expanded.validate(&descriptor).is_err());
    expanded.descriptor.ffn_tail = Some(0);
    expanded.validate(&expanded.descriptor)?;
    expanded
        .medians_ms
        .push((LtAlgorithm { id: 13, ..parent }, 100.0));
    assert!(expanded.validate(&expanded.descriptor).is_err());
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn dense_cache_entries_differ_by_incumbent() -> Result<()> {
    let parent = LtAlgorithm {
        id: 21,
        tile: 15,
        split_k: 1,
        reduction: 0,
        swizzle: 0,
        custom: 0,
        stages: 12,
        inner: 0,
        cluster: 0,
    };
    let alt = LtAlgorithm { id: 5, ..parent };
    let describe = |incumbent: LtAlgorithm, family: bool| Descriptor {
        key: CacheKey {
            device_uuid: "gpu".into(),
            driver_version: "driver".into(),
            binary_version: "binary".into(),
            cublaslt_version: 1,
        },
        sm: 89,
        shape: LinearShape {
            rows: 2278,
            input: 5376,
            output: 28672,
        },
        alignment: [256; 4],
        workspace: 0,
        ffn_tail: Some(2274),
        incumbent,
        family,
    };
    let entry = |descriptor: Descriptor| {
        let incumbent = descriptor.incumbent;
        Selection {
            descriptor,
            incumbent,
            algorithm: alt,
            required_workspace: 0,
            medians_ms: vec![(incumbent, 100.0), (alt, 97.0)],
            challenger_margin: Some(0.03),
            fill_seconds: 1.0,
        }
    };
    let family = describe(parent, true);
    let other = describe(LtAlgorithm { id: 6, ..parent }, true);
    let ordinary = describe(parent, false);
    let dir = std::env::temp_dir().join(format!("ff-dense-lt-incumbent-{}", std::process::id()));
    std::fs::create_dir(&dir)?;
    let result = (|| -> Result<()> {
        let (_first, filled) = family.selection(&dir, || Ok(entry(family.clone())))?;
        assert!(filled);
        let (_second, filled) = other.selection(&dir, || Ok(entry(other.clone())))?;
        assert!(filled);
        let (_third, filled) = ordinary.selection(&dir, || Ok(entry(ordinary.clone())))?;
        assert!(filled);
        let files = std::fs::read_dir(&dir)?
            .filter(|entry| {
                entry
                    .as_ref()
                    .is_ok_and(|found| found.path().extension().is_some_and(|ext| ext == "json"))
            })
            .count();
        assert_eq!(files, 3);
        Ok(())
    })();
    std::fs::remove_dir_all(&dir)?;
    result
}
