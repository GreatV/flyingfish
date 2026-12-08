use super::*;

#[test]
#[ignore = "requires a CUDA device"]
fn dynamic_shared_limit_is_never_lowered() -> Result<()> {
    use cudarc::driver::sys::CUfunction_attribute_enum as Attribute;
    let ctx = crate::backend::cuda::cubin::test_context(0)?;
    let function =
        cubin::module(&ctx, "gdn/gdn_chunked_h32")?.load_function("gdn_chunked_core_v1")?;
    let limit = || -> Result<i64> {
        Ok(i64::from(function.get_attribute(
            Attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        )?))
    };
    let base = limit()?;
    set_max_dynamic_shared_bytes(&function, 49_152)?;
    assert_eq!(limit()?, base.max(49_152));
    set_max_dynamic_shared_bytes(&function, 61_440)?;
    assert_eq!(limit()?, base.max(61_440));
    set_max_dynamic_shared_bytes(&function, 49_152)?;
    assert_eq!(
        limit()?,
        base.max(61_440),
        "a smaller request keeps the limit"
    );
    Ok(())
}

#[test]
#[ignore = "requires fixture binding manifest and reference paths; CPU only"]
fn fixture_env_bindings_cpu() -> Result<()> {
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(env_path("FF_FIXTURE_BINDINGS")?)?)?;
    let bindings: Vec<(String, std::path::PathBuf, Vec<std::path::PathBuf>)> =
        serde_json::from_value(manifest["paths"].clone())?;
    let paths = bindings
        .iter()
        .map(|(name, _, _)| env_path(name))
        .collect::<Result<Vec<_>>>()?;
    let mut files = 0;
    for (path, (name, expected, probes)) in paths.iter().zip(&bindings) {
        ensure!(path == expected, "fixture binding differs: {name}");
        for probe in probes {
            let probe = if probe.as_os_str().is_empty() {
                path.clone()
            } else {
                path.join(probe)
            };
            let file = std::fs::File::open(&probe)
                .with_context(|| format!("{name}: open {}", probe.display()))?;
            let map = unsafe { memmap2::MmapOptions::new().map(&file)? };
            if probe.extension().is_some_and(|ext| ext == "safetensors") {
                let tensors = safetensors::SafeTensors::deserialize(&map)?;
                ensure!(!tensors.is_empty(), "empty fixture: {name}");
            } else {
                let _: serde_json::Value = serde_json::from_slice(&map)?;
            }
            files += 1;
        }
    }
    println!(
        "PASS FIXTURE_ENV_BINDINGS bindings={} files={files} GPU_allocations=0",
        bindings.len()
    );
    Ok(())
}

#[test]
#[ignore = "requires fixture binding manifest and reference paths; CPU only"]
fn fixture_family_bindings_cpu() -> Result<()> {
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(env_path("FF_FIXTURE_BINDINGS")?)?)?;
    let bindings: Vec<(String, String, String, std::path::PathBuf)> =
        serde_json::from_value(manifest["families"].clone())?;
    let paths = bindings
        .iter()
        .map(|(prefix, case, suffix, _)| fixture_reference(prefix, case, suffix))
        .collect::<Result<Vec<_>>>()?;
    for (path, (prefix, case, suffix, expected)) in paths.iter().zip(&bindings) {
        ensure!(
            path == expected,
            "fixture family differs: {prefix}/{case}/{suffix}"
        );
    }
    println!(
        "PASS FIXTURE_FAMILY_BINDINGS cases={} GPU_allocations=0",
        bindings.len()
    );
    Ok(())
}

#[test]
fn peer_copy_verifier_detects_single_byte_corruption_cpu() -> Result<()> {
    let pattern = peer_verify_pattern(PEER_VERIFY_MEMCPY_BYTES);
    assert_ne!(&pattern[..4096], &pattern[4096..8192]);
    check_peer_roundtrip_bytes(
        "driver_staged_peer_memcpy",
        &pattern,
        &pattern,
        [true, true],
    )?;
    let mut corrupted = pattern.clone();
    corrupted[2_345_679] ^= 0x5a;
    let err = check_peer_roundtrip_bytes(
        "driver_staged_peer_memcpy",
        &pattern,
        &corrupted,
        [true, true],
    )
    .expect_err("single-byte corruption must fail verifier");
    let msg = format!("{err:#}");
    ensure!(
        msg.contains("first_offset=2345679") && msg.contains("mismatch_bytes=1/4194304"),
        "unexpected verifier error: {msg}"
    );
    Ok(())
}

#[test]
fn peer_capability_predicate_skips_unsupported_sm_and_propagates_errors_cpu() -> Result<()> {
    let supported_sm = cubin::arches()
        .iter()
        .copied()
        .find(|&sm| cubin::check(sm).is_ok())
        .context("built binary must include at least one native cubin architecture")?;
    let supported = (
        i32::try_from(supported_sm / 10)?,
        i32::try_from(supported_sm % 10)?,
    );
    assert_eq!(check_peer_capability(Ok(supported))?, Ok(supported_sm));

    let unsupported_sm = [75u32, 86, 89, 90, 61, 52, 10]
        .into_iter()
        .find(|&sm| cubin::check(sm).is_err())
        .context("must find an architecture absent from CUDA_ARCH_LIST")?;
    let unsupported = (
        i32::try_from(unsupported_sm / 10)?,
        i32::try_from(unsupported_sm % 10)?,
    );
    assert_eq!(check_peer_capability(Ok(unsupported))?, Err(unsupported_sm));

    let driver_err = check_peer_capability(Err(anyhow::anyhow!("CUDA_ERROR_INVALID_DEVICE")))
        .expect_err("driver failure must propagate");
    ensure!(
        format!("{driver_err:#}").contains("CUDA_ERROR_INVALID_DEVICE"),
        "unexpected driver error: {driver_err:#}"
    );
    for invalid in [(0, 0), (-1, 5), (8, -1), (8, 10), (100, 0)] {
        assert!(
            check_peer_capability(Ok(invalid)).is_err(),
            "invalid capability {invalid:?} must error"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires 2 GPUs"]
fn peer_transport_rejects_peer_access_and_detects_corrupt_p2p_gpu() -> Result<()> {
    const MODE_ENV: &str = "FF_PEER_TRANSPORT_GATE_MODE";
    const TEST_NAME: &str =
        "backend::cuda::tests::peer_transport_rejects_peer_access_and_detects_corrupt_p2p_gpu";

    if let Ok(mode) = std::env::var(MODE_ENV) {
        ensure!(
            CudaContext::device_count()? >= 2,
            "Runner FAIL peer transport gate requires >= 2 CUDA devices"
        );
        match mode.as_str() {
            "production_default" => {
                let dev0 = Device::new(0)?;
                let peer = dev0
                    .peer()?
                    .context("Runner FAIL Device::peer returned None on 2-GPU host")?;
                assert_peer_access_disabled(&dev0, &peer, [true, true])?;
                return Ok(());
            }
            "peer_access_enabled_rejected" => {
                let dev0 = Device::new(0)?;
                let dev1 = Device::new(1)?;
                let mut can_0_to_1 = 0i32;
                let mut can_1_to_0 = 0i32;
                unsafe {
                    cudarc::driver::sys::cuDeviceCanAccessPeer(
                        &mut can_0_to_1,
                        dev0.ctx.cu_device(),
                        dev1.ctx.cu_device(),
                    )
                    .result()?;
                    cudarc::driver::sys::cuDeviceCanAccessPeer(
                        &mut can_1_to_0,
                        dev1.ctx.cu_device(),
                        dev0.ctx.cu_device(),
                    )
                    .result()?;
                }
                ensure!(
                    can_0_to_1 != 0 || can_1_to_0 != 0,
                    "Runner FAIL neither direction reports cuDeviceCanAccessPeer != 0"
                );
                if can_0_to_1 != 0 {
                    dev0.ctx.bind_to_thread()?;
                    unsafe {
                        cudarc::driver::sys::cuCtxEnablePeerAccess(dev1.ctx.cu_ctx(), 0)
                            .result()
                            .context("cuCtxEnablePeerAccess 0->1")?;
                    }
                } else {
                    dev1.ctx.bind_to_thread()?;
                    unsafe {
                        cudarc::driver::sys::cuCtxEnablePeerAccess(dev0.ctx.cu_ctx(), 0)
                            .result()
                            .context("cuCtxEnablePeerAccess 1->0")?;
                    }
                }
                let rejected =
                    verify_peer_transport(&dev0, &dev1, [can_0_to_1 != 0, can_1_to_0 != 0], None);
                assert_peer_access_disabled(&dev0, &dev1, [can_0_to_1 != 0, can_1_to_0 != 0])?;
                let err = rejected.expect_err("enabled peer access must be rejected");
                let msg = format!("{err:#}");
                ensure!(
                    msg.contains("direct peer access was enabled on context"),
                    "Runner FAIL unexpected guard error: {msg}"
                );
                std::process::exit(3);
            }
            "planted_byte_flip_detected" => {
                let dev0 = Device::new(0)?;
                let dev1 = Device::new(1)?;
                let rejected = verify_peer_transport(&dev0, &dev1, [true, true], Some(3_141_593));
                assert_peer_access_disabled(&dev0, &dev1, [true, true])?;
                let err = rejected.expect_err("planted 1-byte device corruption must fail");
                let msg = format!("{err:#}");
                ensure!(
                    msg.contains("driver_staged_peer_memcpy")
                        && msg.contains("first_offset=3141593")
                        && msg.contains("mismatch_bytes=1/4194304"),
                    "Runner FAIL unexpected corruption error: {msg}"
                );
                std::process::exit(3);
            }
            other => anyhow::bail!("unknown {MODE_ENV}={other}"),
        }
    }

    let exe = std::env::current_exe()?;
    for (mode, expected_rc) in [
        ("production_default", 0),
        ("peer_access_enabled_rejected", 3),
        ("planted_byte_flip_detected", 3),
    ] {
        let output = std::process::Command::new(&exe)
            .env(MODE_ENV, mode)
            .args(["--exact", TEST_NAME, "--include-ignored", "--nocapture"])
            .output()
            .with_context(|| format!("spawn child mode={mode}"))?;
        let rc = output.status.code().unwrap_or(-1);
        ensure!(
            rc == expected_rc,
            "Runner FAIL peer_transport_gate child={mode} rc={rc} expected={expected_rc} stdout={} stderr={}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        println!("PASS peer_transport_child mode={mode} rc={rc}");
    }
    println!(
        "PASS peer_transport_gate production_default=ok peer_access_enabled_rejected=true planted_byte_flip_detected=true"
    );
    Ok(())
}
