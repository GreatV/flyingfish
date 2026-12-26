use super::*;

#[test]
fn parse_cpu_list_handles_ranges_singles_and_rejects_reversed() -> Result<()> {
    let mut allowed = parse_cpu_list("0-3,8,10-12")?;
    let online = parse_cpu_list("0-1,8,11-15")?;
    allowed.retain(|cpu| online.contains(cpu));
    assert_eq!(
        allowed.into_iter().collect::<Vec<_>>(),
        vec![0, 1, 8, 11, 12]
    );
    assert!(parse_cpu_list("4-2").is_err());
    assert!(parse_cpu_list("x").is_err());
    Ok(())
}

#[test]
fn cpu_identity_names_every_distinct_processor_block() -> Result<()> {
    let x86_block = |n: usize| {
        format!(
            "processor\t: {n}\nvendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 183\nmodel name\t: fixture\nstepping\t: 1\nflags\t\t: fpu vme\n"
        )
    };
    let x86 = format!("{}\n{}", x86_block(0), x86_block(1));
    assert_eq!(
        cpu_identity(&x86)?,
        "vendor_id\t: GenuineIntel\ncpu family\t: 6\nmodel\t\t: 183\nmodel name\t: fixture\nstepping\t: 1\nflags\t\t: fpu vme"
    );
    let arm64_block = |n: usize, part: &str| {
        format!(
            "processor\t: {n}\nBogoMIPS\t: 2000.00\nFeatures\t: fp asimd sve2\nCPU implementer\t: 0x41\nCPU architecture: 8\nCPU variant\t: 0x0\nCPU part\t: {part}\nCPU revision\t: 1\n"
        )
    };
    let little = "0xd87";
    let big = "0xd85";
    let mut arm64 = String::new();
    for n in 0..20 {
        let part = match n {
            5..=9 | 15..=19 => big,
            _ => little,
        };
        arm64.push_str(&arm64_block(n, part));
        arm64.push('\n');
    }
    let little_lines = "Features\t: fp asimd sve2\nCPU implementer\t: 0x41\nCPU architecture: 8\nCPU variant\t: 0x0\nCPU part\t: 0xd87\nCPU revision\t: 1";
    let big_lines = "Features\t: fp asimd sve2\nCPU implementer\t: 0x41\nCPU architecture: 8\nCPU variant\t: 0x0\nCPU part\t: 0xd85\nCPU revision\t: 1";
    let identity = cpu_identity(&arm64)?;
    assert_eq!(identity, format!("{little_lines}\n{big_lines}"));
    let other = arm64.replace("CPU part\t: 0xd85", "CPU part\t: 0xd86");
    assert_eq!(other.matches("0xd86").count(), 10);
    assert_ne!(cpu_identity(&other)?, identity);
    let error = cpu_identity("processor\t: 0\nBogoMIPS\t: 50.00\n").unwrap_err();
    assert!(format!("{error:#}").contains("host CPU identity has no hardware fields"));
    Ok(())
}

#[test]
fn pinned_h2d_cache_hits_and_invalidates_on_schema_or_key_mismatch() -> Result<()> {
    let dir = crate::test_support::TempDir::new("pinned-h2d-cache")?;
    let key = CacheKey {
        device_uuid: "GPU-00000000-0000-0000-0000-000000000001".into(),
        driver_version: "580.82.07".into(),
        binary_version: "hash64-0000000000000001".into(),
        cublaslt_version: 130200,
    };
    let mut calls = 0usize;
    let first = load_or_measure_pinned_h2d(dir.path(), &key, || {
        calls += 1;
        Ok(19.4e9)
    })?;
    assert_eq!((first, calls), (19.4e9, 1));
    let second = load_or_measure_pinned_h2d(dir.path(), &key, || {
        calls += 1;
        Ok(12.0e9)
    })?;
    assert_eq!((second, calls), (19.4e9, 1));
    // Old schema at the cache path is not read with defaults: re-measures and overwrites anew.
    let path = dir.path().join(format!(
        "pcie-h2d-v{PINNED_H2D_SCHEMA}-{}.json",
        cache_key_tag(&key)
    ));
    let mut stale: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    stale["schema"] = serde_json::json!(PINNED_H2D_SCHEMA + 99);
    std::fs::write(&path, serde_json::to_vec(&stale)?)?;
    let refreshed = load_or_measure_pinned_h2d(dir.path(), &key, || {
        calls += 1;
        Ok(19.5e9)
    })?;
    assert_eq!((refreshed, calls), (19.5e9, 2));
    // Different binary identity misses and writes its own keyed record.
    let mut other_bin = key.clone();
    other_bin.binary_version = "hash64-0000000000000002".into();
    let other = load_or_measure_pinned_h2d(dir.path(), &other_bin, || {
        calls += 1;
        Ok(20.1e9)
    })?;
    assert_eq!((other, calls), (20.1e9, 3));
    // ROCm-shaped key whose raw tag exceeds 255 bytes stays within 255 bytes and round-trips.
    let rocm_key = CacheKey {
        device_uuid: "GPU-744b0000-0000-0000-0000-000000000001".into(),
        driver_version: format!("rocm-7.2.3-gfx1100-identity-{}", "a".repeat(220)),
        binary_version: "hash64-1f0de7b52a67c508".into(),
        cublaslt_version: 70203,
    };
    assert!(rocm_key.tag().len() > 255);
    let rocm_file = format!(
        "pcie-h2d-v{PINNED_H2D_SCHEMA}-{}.json",
        cache_key_tag(&rocm_key)
    );
    assert!(rocm_file.len() <= 255);
    let rocm_first = load_or_measure_pinned_h2d(dir.path(), &rocm_key, || {
        calls += 1;
        Ok(24.2e9)
    })?;
    let rocm_second = load_or_measure_pinned_h2d(dir.path(), &rocm_key, || {
        calls += 1;
        Ok(11.0e9)
    })?;
    assert_eq!((rocm_first, rocm_second, calls), (24.2e9, 24.2e9, 4));
    let stored: PinnedH2dRecord =
        serde_json::from_slice(&std::fs::read(dir.path().join(rocm_file))?)?;
    assert_eq!(stored.key, rocm_key);
    // Corrupt JSON or an unreadable cache path errors naming the path without re-measuring.
    std::fs::write(&path, b"{truncated")?;
    let corrupt_err = load_or_measure_pinned_h2d(dir.path(), &key, || {
        calls += 1;
        Ok(1.0e9)
    })
    .unwrap_err()
    .to_string();
    assert!(
        corrupt_err.contains(&path.display().to_string()),
        "corrupt cache error missing path: {corrupt_err}"
    );
    assert_eq!(calls, 4);
    std::fs::remove_file(&path)?;
    std::fs::create_dir(&path)?;
    let read_err = load_or_measure_pinned_h2d(dir.path(), &key, || {
        calls += 1;
        Ok(1.0e9)
    })
    .unwrap_err()
    .to_string();
    assert!(
        read_err.contains(&path.display().to_string()),
        "unreadable cache error missing path: {read_err}"
    );
    assert_eq!(calls, 4);
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn calibrate_half_fixture_words_round_trip_and_detect_f16_inf() -> Result<()> {
    use half::{bf16, f16};
    let inputs = vec![bf16::from_f32(1.5), bf16::from_f32(-3.25)];
    let fp16_words = multi::fixture_words(inputs.clone(), true)?;
    assert_eq!(
        fp16_words.iter().map(|w| w.to_bits()).collect::<Vec<_>>(),
        vec![f16::from_f32(1.5).to_bits(), f16::from_f32(-3.25).to_bits()]
    );
    assert_eq!(multi::fixture_value(fp16_words[0], true), 1.5);
    assert_eq!(multi::fixture_value(fp16_words[1], true), -3.25);
    assert_eq!(multi::fixture_words(inputs.clone(), false)?, inputs);

    let overflow = vec![bf16::from_f32(70_000.0)];
    assert!(multi::fixture_words(overflow.clone(), false).is_ok());
    assert!(multi::fixture_words(overflow, true).is_err());

    let f16_inf_as_bf16 = bf16::from_bits(f16::INFINITY.to_bits());
    assert!(f16_inf_as_bf16.to_f32().is_finite());
    assert!(!multi::fixture_value(f16_inf_as_bf16, true).is_finite());
    Ok(())
}

mod long;
