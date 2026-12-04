use super::*;

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn disk_copy_failure_retains_ring_gpu() -> Result<()> {
    use crate::experts::catalogue::NativeRange;
    let device = Device::new(0)?;
    let sender = device.ctx.new_stream()?;
    let root = std::env::temp_dir().join(format!("ff-disk-dma-{}", std::process::id()));
    std::fs::create_dir(&root)?;
    let bytes: Vec<_> = (0..8192)
        .map(|i| if i < 4096 { 31u8 } else { 79 })
        .collect();
    let ranges = vec![(
        0,
        NativeRange {
            shard: Arc::from("data"),
            offset: 0,
            len: 8192,
        },
    )];
    std::fs::write(root.join("data"), &bytes)?;
    let disk = DiskReader::open_ranges(std::slice::from_ref(&ranges), 8192, &root, 1)?;
    std::fs::remove_file(root.join("data"))?;
    std::fs::remove_dir(root)?;
    let mut reader = Reader {
        disk,
        context: device.ctx.clone(),
        registrations: Vec::new(),
        copied: vec![None],
        unfenced: vec![None],
        catalogue: None,
        ranges: vec![],
        chunk_bytes: 8192,
    };
    reader.register_ring(false)?;
    let mut events = Events::new(&device.ctx, 2)?;
    for slices in [1usize, 2] {
        let dest = sender.clone_htod(&[0x55u8; 8192])?;
        let (address, _owned) = dest.device_ptr(&sender);
        let marker = device.ctx.new_event(None)?;
        let ring = reader.disk.read_ranges(&ranges, 8192)?;
        let result = reader.guarded_copy(ring, &sender, events.claim()?, |guard, _| {
            delay_stream(&sender)?;
            for index in 0..slices {
                let offset = index * 4096;
                unsafe {
                    copy::htod_raw(
                        address + offset as u64,
                        guard.bytes_ptr().add(offset).cast(),
                        4096,
                        &sender,
                    )?;
                }
            }
            marker.record(&sender)?;
            anyhow::bail!("injected disk copy or terminal event failure")
        });
        ensure!(
            result.is_err() && marker.try_is_complete()? && reader.disk.slot_is_free(0),
            "disk ring reused before the submitting stream drained"
        );
        let observed = sender.clone_dtoh(&dest)?;
        assert_eq!(&observed[..4096], &bytes[..4096]);
        assert!(
            observed[4096..]
                .iter()
                .all(|&byte| byte == if slices == 1 { 0x55 } else { 79 })
        );
        let again = reader.disk.read_ranges(&ranges, 8192)?;
        reader.guarded_copy(again, &sender, events.claim()?, |_, ticket| {
            Ok(ticket.event.record(&sender)?)
        })?;
        assert!(!reader.disk.slot_is_free(0));
        sender.synchronize()?;
        reader.reclaim_completed()?;
        assert!(reader.disk.slot_is_free(0));
    }
    Ok(())
}

#[test]
fn event_ids_reject_reused_handle_generations() -> Result<()> {
    let mut ids = vec![5, 6, 7, 8];
    assert_eq!(event_index(6, &ids)?, 1);
    ids[1] = 10;
    assert!(event_index(6, &ids).is_err());
    assert_eq!(event_index(10, &ids)?, 1);
    assert!(event_index(0, &ids).is_err());
    assert!(event_index(1, &[]).is_err());
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn native_pool_replacement_failure_gpu() -> Result<()> {
    use super::super::tests::{hybrid_spec, native_fixture, tier_capacity, tier_fixture};
    let device = Device::new(0)?;
    let directory = std::env::temp_dir().join(format!("ff-native-pool-{}", std::process::id()));
    std::fs::create_dir(&directory)?;
    let geometry = ExpertGeometry::from_model(&hybrid_spec()?)?;
    let format = crate::model_spec::ExpertFormat::Fp8W8a16;
    let fixture = tier_fixture(1, 2);
    let make_slots = |name: &str, pool_slots: u32| -> Result<Slots> {
        let directory = directory.join(name);
        let catalogue = native_fixture(&fixture, &directory, format)?;
        let mut cap = tier_capacity(geometry, false, format)?;
        let resident = u32::from(pool_slots != 0);
        cap.slots_per_layer = vec![resident, 0];
        cap.prefill_staging_slots = pool_slots;
        cap.spare_blocks = 1;
        cap.host_expert_bytes = u64::from(cap.host_blocks + cap.spare_blocks) * cap.slot_bytes();
        cap.device_expert_bytes = u64::from(pool_slots + resident) * cap.slot_bytes();
        cap.disk_bytes =
            (u64::from(geometry.layers * geometry.experts - cap.host_blocks - resident))
                * cap.slot_bytes();
        let slots = Slots::load(
            &device,
            None,
            geometry,
            Load {
                capacity: &cap,
                catalogue,
                initial: &[(0..resident).collect(), vec![]],
                directory: &directory,
                admission: crate::experts::plan::Admission {
                    budget_bytes_per_token: 0,
                },
                engines: 1,
                disk_depth: 2,
                max_rows: 1,
                swiglu_rounding: crate::model_spec::SwigluRounding::Twice,
                swiglu_limit: 0.0,
                routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
            },
        )?;
        std::fs::remove_file(directory.join("expert-fixture.bin"))?;
        std::fs::remove_dir(directory)?;
        Ok(slots)
    };
    let mut owner = make_slots("owner", 2)?;
    let mut borrower = make_slots("borrower", 0)?;
    std::fs::remove_dir(directory)?;
    borrower.prepare_shared_pool(&owner)?;
    owner.begin_staging_request()?;
    borrower.begin_staging_request()?;
    let resolve = |slots: &mut Slots, ids: &[i32]| -> Result<usize> {
        slots.begin_token()?;
        slots.resolve_native(1, ids, &[0.5, 0.5])
    };
    let read = |slots: &Slots| -> Result<Vec<Vec<u8>>> {
        slots.wait_refill(&device.stream)?;
        let (ptrs, valid) = slots.native_dispatch(1)?;
        let mut out = vec![vec![0u8; 257]; 2];
        for (id, bytes) in out.iter_mut().enumerate() {
            ensure!(valid[id] == 1, "expert {id} absent after refill");
            unsafe {
                copy::dtoh_raw(
                    bytes.as_mut_ptr().cast(),
                    ptrs[6 * id],
                    bytes.len(),
                    &device.stream,
                )?;
            }
        }
        device.stream.synchronize()?;
        Ok(out)
    };
    assert_eq!(resolve(&mut owner, &[0, 1])?, 2);
    let before = read(&owner)?;
    assert_ne!(before[0], before[1]);
    owner.finish_token()?;
    for (ids, tier) in [([2, 3], Tier::Host), ([4, 5], Tier::Disk)] {
        for id in ids {
            assert_eq!(borrower.tier(1, id as u32)?, tier);
        }
        borrower.pool_control = PoolControl::FailSecondUpload;
        let failure = borrower
            .with_shared_pool(&mut owner, |slots| resolve(slots, &ids))
            .expect_err("injected partial replacement must fail");
        ensure!(
            failure
                .chain()
                .any(|cause| cause.to_string() == "injected second native pool upload failure"),
            "unexpected replacement failure: {failure:#}"
        );
        assert!(owner.native_dispatch(1).is_err());
        borrower.finish_token()?;
        borrower.pool_control = PoolControl::None;
        for id in ids {
            assert_eq!(borrower.tier(1, id as u32)?, tier);
        }
        let retried = borrower.with_shared_pool(&mut owner, |slots| resolve(slots, &ids))?;
        assert_eq!(retried, 2);
        borrower.finish_token()?;
        assert_eq!(resolve(&mut owner, &[0, 1])?, 2);
        assert_eq!(read(&owner)?, before);
        owner.finish_token()?;
        println!(
            "PASS native pool tier={tier:?} failed_upload=2 retried={retried} owner_bytes=exact"
        );
    }
    Ok(())
}

#[test]
fn route_stamps_group_chunk_rows_into_tokens() -> Result<()> {
    let stamps = [
        RouteStamp {
            layer: 0,
            rows: 2,
            experts: vec![10, 11, 12, 13],
        },
        RouteStamp {
            layer: 1,
            rows: 2,
            experts: vec![20, 21, 22, 23],
        },
    ];
    let tokens = group_route_stamps(&stamps, 2, 24, 2)?;
    assert_eq!(
        tokens,
        vec![
            vec![(0, 10), (0, 11), (1, 20), (1, 21)],
            vec![(0, 12), (0, 13), (1, 22), (1, 23)],
        ]
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a CUDA device"]
fn host_staging_failed_event_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let host = HostBlocks::new(2, 128)?;
    for (i, word) in [0x3141, 0x5979].into_iter().enumerate() {
        host.claim(i as u32)?.slice()?.fill(bf16::from_bits(word));
    }
    let mut dma = Transfers {
        host: Some(host.clone()),
        backing: None,
        pinned: false,
        host_use: (0..2).map(|_| RefCell::default()).collect(),
        stages: (0..2)
            .map(|_| {
                Ok(RefCell::new(Stage {
                    values: pinned_zeros(&device.ctx, 128)?,
                    pending: None,
                    event: None,
                    destination: None,
                }))
            })
            .collect::<Result<_>>()?,
        h2d: device.upload.clone(),
        d2h: device.ctx.new_stream()?,
        per_direction: 1,
        h2d_cursor: 0,
        d2h_cursor: 1,
        fail_write_record: false,
    };
    let target = device.stream.alloc_zeros::<u16>(128)?;
    device.stream.synchronize()?;
    let address = target.device_ptr(&device.stream).0;
    let (source, stage) = dma.source_host(0)?;
    dma.arm(0, stage, &dma.h2d)?;
    delay_stream(&dma.h2d)?;
    unsafe {
        copy::htod_raw(address, source as *const std::ffi::c_void, 256, &dma.h2d)?;
    }
    let done = dma.h2d.record_event(None)?;
    let _ = dma.source_host(1)?;
    ensure!(
        done.try_is_complete()?,
        "H2D source stage replaced before completion"
    );
    assert_eq!(device.stream.clone_dtoh(&target)?, [0x3141; 128]);
    let mut events = Events::new(&device.ctx, 4)?;
    delay_stream(&dma.d2h)?;
    dma.fail_write_record = true;
    assert!(dma.write_back(address, 1, 256, &mut events).is_err());
    assert!(dma.ready_host(1).is_err());
    let source2 = device.stream.clone_htod(&[0x2468u16; 128])?;
    device.stream.synchronize()?;
    dma.write_back(source2.device_ptr(&device.stream).0, 1, 256, &mut events)?;
    dma.ready_host(1)?;
    let guard = host.lease(&[1])?;
    assert!(guard.read(1)?.iter().all(|v| v.to_bits() == 0x2468));
    Ok(())
}

#[test]
fn slot_publications_and_lifetimes_reject_stale_state() -> Result<()> {
    check_publish(16, 3, Some(1), 0x1000, 0x2000, 7, 0)?;
    check_publish(16, 3, None, 0x1000, 0x2000, 8, 7)?;
    assert!(check_publish(16, 3, None, 0x1000, 0x2000, 7, 7).is_err());
    assert!(check_publish(16, 3, None, 0x1000, 0x2000, 6, 7).is_err());
    assert!(check_publish(16, 16, Some(1), 0x1000, 0x2000, 7, 0).is_err());
    assert!(check_publish(16, 3, Some(3), 0x1000, 0x2000, 7, 0).is_err());
    assert!(check_publish(16, 3, Some(1), 0x1002, 0x2000, 7, 0).is_err());
    assert!(check_publish(16, 3, Some(1), 0x1000, 0x2000, 0, 0).is_err());
    check_lifetime([Some(3), Some(7)], [Some(3), Some(7)])?;
    assert!(check_lifetime([Some(3), Some(7)], [Some(3), None]).is_err());
    assert!(check_lifetime([Some(3), Some(7)], [Some(3), Some(6)]).is_err());
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "authorized GPU window; device traps run in separate processes"]
fn slot_publication_epochs_gpu() -> Result<()> {
    use cudarc::driver::sys::CUresult;
    use std::{io::Write, process::Command};

    let Ok(case) = std::env::var("FF_MOE_CHILD") else {
        for case in [
            "publication_valid",
            "publication_equal",
            "publication_older",
            "publication_victim",
        ] {
            let output = Command::new(std::env::current_exe()?)
                .args([
                    "backend::cuda::engine::moe::residency::tests::slot_publication_epochs_gpu",
                    "--exact",
                    "--include-ignored",
                    "--test-threads=1",
                    "--nocapture",
                ])
                .env("FF_MOE_CHILD", case)
                .output()?;
            let log = String::from_utf8_lossy(&output.stdout);
            let expected = if case == "publication_valid" { 0 } else { 3 };
            ensure!(
                output.status.code() == Some(expected)
                    && log.contains("running 1 test")
                    && log.contains(&format!("PASS slot_publication_epoch case={case}")),
                "publication child case={case} exit={:?} stdout={log} stderr={}",
                output.status.code(),
                String::from_utf8_lossy(&output.stderr)
            );
            print!("{log}");
        }
        return Ok(());
    };
    let device = Device::new(0)?;
    let stream = &device.stream;
    let module = super::super::super::super::cubin::module(&device.ctx, "moe_route")?;
    let function = module.load_function("moe_slot_publish")?;
    let cases = match case.as_str() {
        "publication_valid" => vec![(1, 7, 8, -1), (0, 99, 1, -1), (1, 7, u64::MAX, 1)],
        "publication_equal" => vec![(1, 7, 7, -1)],
        "publication_older" => vec![(1, 7, 6, -1)],
        "publication_victim" => vec![(1, 7, 8, 0)],
        _ => anyhow::bail!("unknown publication child case={case}"),
    };
    for (incoming_valid, previous, epoch, victim) in cases {
        let mut gate_up = stream.clone_htod(&[0x1000u64, 0x5000])?;
        let mut down = stream.clone_htod(&[0x2000u64, 0x6000])?;
        let mut valid = stream.clone_htod(&[incoming_valid, 1u32])?;
        let mut generation = stream.clone_htod(&[previous, 13u64])?;
        // SAFETY: the four tables each own two entries; the kernel stores metadata only.
        let launch = unsafe {
            stream
                .launch_builder(&function)
                .arg(&mut gate_up)
                .arg(&mut down)
                .arg(&mut valid)
                .arg(&mut generation)
                .arg(&2i32)
                .arg(&0i32)
                .arg(&victim)
                .arg(&0x3000u64)
                .arg(&0x4000u64)
                .arg(&epoch)
                .launch(super::super::super::super::ops::grid(1, 1))
        };
        let outcome = launch.and_then(|_| stream.synchronize());
        if case != "publication_valid" {
            let error = outcome
                .context("DEFECT stale publication did not trap")
                .expect_err("DEFECT stale publication did not trap");
            let driver = error
                .downcast_ref::<cudarc::driver::DriverError>()
                .context("publication child did not return a driver error")?;
            ensure!(
                matches!(
                    driver.0,
                    CUresult::CUDA_ERROR_ILLEGAL_INSTRUCTION | CUresult::CUDA_ERROR_LAUNCH_FAILED
                ),
                "publication child case={case} unrelated driver error={driver:?}"
            );
            println!("PASS slot_publication_epoch case={case} error={driver:?}");
            std::io::stdout().flush()?;
            std::process::exit(3);
        }
        outcome?;
        let removed = victim == 1;
        ensure!(
            stream.clone_dtoh(&gate_up)? == [0x3000, if removed { 0 } else { 0x5000 }]
                && stream.clone_dtoh(&down)? == [0x4000, if removed { 0 } else { 0x6000 }]
                && stream.clone_dtoh(&valid)? == [1, u32::from(!removed)]
                && stream.clone_dtoh(&generation)? == [epoch, if removed { 0 } else { 13 }],
            "DEFECT publication metadata differs previous={previous} epoch={epoch} victim={victim}"
        );
    }
    println!(
        "PASS slot_publication_epoch case={case} newer=true inactive=true victim_cleared=true"
    );
    Ok(())
}
