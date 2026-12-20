use super::super::*;

#[test]
#[ignore = "requires a CUDA device"]
fn dynamic_shared_limit_is_never_lowered() -> Result<()> {
    use cudarc::driver::sys::CUfunction_attribute_enum as Attribute;
    let ctx = crate::backend::gpu::cubin::test_context(0)?;
    let function = crate::backend::gpu::cubin::module(&ctx, "gdn/gdn_chunked_h32")?
        .load_function("gdn_chunked_core_v1")?;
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
    let supported_sm = crate::backend::gpu::cubin::arches()
        .iter()
        .copied()
        .find(|&sm| crate::backend::gpu::cubin::check(sm).is_ok())
        .context("built binary must include at least one native cubin architecture")?;
    let supported = (
        i32::try_from(supported_sm / 10)?,
        i32::try_from(supported_sm % 10)?,
    );
    assert_eq!(check_peer_capability(Ok(supported))?, Ok(supported_sm));

    let unsupported_sm = [75u32, 86, 89, 90, 61, 52, 10]
        .into_iter()
        .find(|&sm| crate::backend::gpu::cubin::check(sm).is_err())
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
    let test_name = concat!(
        module_path!(),
        "::peer_transport_rejects_peer_access_and_detects_corrupt_p2p_gpu"
    )
    .split_once("::")
    .expect("test crate module")
    .1;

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
            .args(["--exact", test_name, "--include-ignored", "--nocapture"])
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

#[test]
fn held_pool_segments_count_free_cpu() {
    const GIB: usize = 1 << 30;
    let (initial_free, free) = (20 * GIB, 15 * GIB);
    // Without the pool the difference of the two readings is 5 GiB.
    assert_eq!(initial_free - free, 5 * GIB);
    // A pool that reserves 5 GiB and uses 2 of them holds 3 GiB free: 2 GiB stand as allocated.
    let counted = initial_free - free_with_pool(free, 5 * GIB as u64, 2 * GIB as u64);
    assert_eq!(counted, 2 * GIB);
    // A pool that holds nothing adds nothing.
    assert_eq!(free_with_pool(free, 0, 0), free);
    assert_eq!(free_with_pool(free, 2 * GIB as u64, 2 * GIB as u64), free);
}

#[test]
#[ignore = "requires a CUDA device"]
fn default_pool_hold_keeps_freed_blocks_counted_free_gpu() -> Result<()> {
    const BYTES: usize = 256 << 20;
    const TOLERANCE: usize = 32 << 20;
    let device = Device::new(0)?;
    let (free, total) = device.free_bytes()?;
    let near = |name: &str, now: usize| -> Result<()> {
        ensure!(
            now.abs_diff(free) <= TOLERANCE,
            "Runner FAIL {name}: {free} free bytes at the start, {now} now"
        );
        Ok(())
    };
    // Without a hold the freed block has returned at the synchronize.
    drop(device.stream.alloc_zeros::<u8>(BYTES)?);
    device.stream.synchronize()?;
    near(
        "without a hold, after the free",
        device.ctx.mem_get_info()?.0,
    )?;
    let _hold = device.hold_default_pool(total - total / 8)?;
    drop(device.stream.alloc_zeros::<u8>(BYTES)?);
    device.stream.synchronize()?;
    let (held_free, _) = device.ctx.mem_get_info()?;
    ensure!(
        free.saturating_sub(held_free) >= BYTES,
        "Runner FAIL the hold did not keep the freed block: {free} free bytes at the start, {held_free} with the hold"
    );
    let counted = device.free_bytes()?.0;
    ensure!(
        counted >= held_free + BYTES,
        "Runner FAIL the budget does not count the freed block as free: {counted} free bytes read"
    );
    drop(_hold);
    near(
        "after the release, by mem_get_info",
        device.ctx.mem_get_info()?.0,
    )?;
    near("after the release, by the budget", device.free_bytes()?.0)
}
