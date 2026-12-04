use super::*;

#[test]
#[ignore = "requires a GPU window"]
fn prime_polls_each_delayed_copy_once_gpu() -> Result<()> {
    use crate::backend::cuda::engine::moe::tests::{hybrid_spec, tier_capacity, tier_fixture};
    ensure!(std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"));
    let geometry = ExpertGeometry::from_model(&hybrid_spec()?)?;
    let cap = tier_capacity(geometry, false, crate::model_spec::ExpertFormat::Bf16)?;
    let root =
        std::env::temp_dir().join(format!("flyingfish-prefetch-prime-{}", std::process::id()));
    std::fs::create_dir(&root)?;
    let result = Engine::load_moe_placed(
        &tier_fixture(0, 8),
        &root,
        &cap,
        &[vec![0, 1, 2, 3], vec![0, 1, 2, 3]],
        crate::experts::plan::Admission {
            budget_bytes_per_token: u64::from(cap.spare_blocks) * cap.slot_bytes(),
        },
        2,
        8,
    );
    std::fs::remove_dir_all(root)?;
    let mut engine = result?;
    let slots = engine.moe_slots.as_mut().context("missing fixture slots")?;
    let mut ahead = ReadAhead::new(2, 2, 16)?;
    let plan = SpanPlan::new(&geometry, cap.slot_bytes(), 2, 2)?;
    let stream = slots.transfers.h2d.clone();
    let words = usize::try_from(cap.slot_bytes() / 2)?;
    let target = stream.alloc_zeros::<bf16>(2 * words)?;
    let base = target.device_ptr(&stream).0;
    let mut expected = vec![bf16::ZERO; 2 * words];
    let mut events = Events::new(&engine.device.ctx, 2)?;
    let rings = [ahead.demand(slots, 0, 14)?, ahead.demand(slots, 0, 15)?];
    ensure!(rings[0] != rings[1] && ahead.claims == 2);
    let reader = slots.disk.as_mut().context("missing disk reader")?;
    let mut guards = Vec::with_capacity(2);
    for (i, &r) in rings.iter().enumerate() {
        let guard = reader.disk.values(r)?;
        guard.copy_logical(&mut expected[i * words..(i + 1) * words])?;
        submit_disk_copies(&guard, base + (i as u64) * cap.slot_bytes(), &stream)?;
        guards.push(guard);
    }
    unsafe extern "C" fn delayed(data: *mut std::ffi::c_void) {
        let receiver = unsafe { Box::from_raw(data.cast::<Receiver<()>>()) };
        let _ = receiver.recv();
    }
    let (release, wait) = sync_channel::<()>(1);
    let wait = Box::into_raw(Box::new(wait));
    if let Err(error) =
        unsafe { crate::backend::cuda::launch_host_func(&stream, delayed, wait.cast()) }
    {
        unsafe {
            drop(Box::from_raw(wait));
        }
        return Err(error);
    }
    let check = (|| -> Result<()> {
        for (guard, r) in guards.into_iter().zip(rings) {
            let ticket = events.record(&stream)?;
            guard.copied(ticket.id)?;
            reader.copied[r as usize] = Some(ticket);
        }
        Ok(())
    })();
    let observed = check.and_then(|()| {
        let before = ahead.copy_polls;
        ahead.prime(slots, 0, &plan)?;
        ensure!(ahead.copy_polls - before == 2 && ahead.reclaims == 0 && ahead.stats[2] == 0);
        Ok(())
    });
    drop(release);
    stream.synchronize()?;
    observed?;
    ahead.prime(slots, 0, &plan)?;
    ahead.finish(slots)?;
    ensure!(ahead.claims == 2 && ahead.reclaims == 2 && ahead.stats[2] == 0);
    ensure!(stream.clone_dtoh(&target)? == expected);
    Ok(())
}

#[test]
fn disconnected_prefetch_completion_is_terminal() -> Result<()> {
    for wait in [false, true] {
        let mut ahead = ReadAhead::new(1, 0, 1)?;
        let (sender, receiver) = sync_channel(1);
        drop(sender);
        ahead.output = Some(receiver);
        ahead.pending = true;
        assert!(ahead.receive_reader(&mut None, wait).is_err());
        assert!(ahead.failed && !ahead.pending);
    }
    Ok(())
}

fn registered_reader(device: &Device, rings: u32) -> Result<Reader> {
    use crate::backend::cuda::engine::moe::tests::{native_fixture, tier_fixture};
    let root =
        std::env::temp_dir().join(format!("flyingfish-prefetch-reader-{}", std::process::id()));
    std::fs::create_dir(&root)?;
    let result = (|| {
        let catalogue = native_fixture(
            &tier_fixture(0, 2),
            &root,
            crate::model_spec::ExpertFormat::Bf16,
        )?;
        Reader::new(
            device,
            false,
            DiskReader::open(&catalogue, &root, rings)?,
            &catalogue,
        )
    })();
    std::fs::remove_dir_all(root)?;
    result
}

#[test]
#[ignore = "requires a GPU window"]
fn prefetch_failure_preserves_registration_gpu() -> Result<()> {
    ensure!(std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"));
    let device = Device::new(0)?;
    let mut disk = Some(registered_reader(&device, 2)?);
    let spans = disk.as_ref().unwrap().disk.ring_spans();
    for bad_layer in [true, false] {
        let mut ahead = ReadAhead::new(2, 2, 16)?;
        let layer = if bad_layer { u32::MAX } else { 0 };
        if !bad_layer {
            let (sender, receiver) = sync_channel(1);
            drop(receiver);
            ahead.input = Some(sender);
        }
        ahead
            .queue
            .as_mut()
            .unwrap()
            .request(layer, 0, false, false)?;
        let recycled = ahead.recycled.as_ptr();
        ensure!(ahead.drive_reader(&mut disk, &device.ctx).is_err());
        ensure!(ahead.failed && !ahead.pending && ahead.recycled.as_ptr() == recycled);
        ensure!(disk.as_ref().unwrap().disk.ring_spans() == spans);
        ensure!(ahead.drive_reader(&mut disk, &device.ctx).is_err());
    }
    let reader = disk.as_mut().unwrap();
    let ring = reader.read(0, 0)?;
    let mut events = Events::new(&device.ctx, 2)?;
    let ticket = events.record(&device.stream)?;
    reader.disk.values(ring)?.copied(ticket.id + 1)?;
    let id = ticket.id;
    reader.copied[ring as usize] = Some(ticket);
    let mut ahead = ReadAhead::new(2, 2, 16)?;
    ensure!(ahead.reclaim_copy(reader, ring as usize, true).is_err());
    ensure!(
        ahead.failed
            && reader.copied[ring as usize].as_ref().unwrap().id == id
            && !reader.disk.slot_is_free(ring as usize)
    );
    Ok(())
}

#[test]
fn forecast_cancellations_ignore_read_completion() -> Result<()> {
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 2,
        experts: 16,
        hidden: 128,
        intermediate: 64,
        top_k: 4,
    };
    let service = crate::experts::plan::ServiceTable::new(
        "fixture",
        [1, 64]
            .into_iter()
            .map(|rows| crate::experts::plan::ServiceCell {
                workers: 2,
                rows,
                experts: 1,
                seconds: f64::from(rows) * 0.00002,
            })
            .collect(),
    )?;
    let mut plan = SpanPlan::new(
        &geometry,
        crate::experts::catalogue::ExpertLayout::new(
            crate::model_spec::ExpertFormat::Bf16,
            &geometry,
        )?
        .slot_bytes(),
        2,
        2,
    )?;
    let mut counts = [0; 16];
    for expert in [0, 2, 5] {
        counts[expert] = 65;
    }
    counts[1] = 1;
    counts[7] = 1;
    let mut resident = [false; 16];
    resident[1] = true;
    plan.update(
        &counts,
        &resident,
        263,
        4,
        &SpanRates {
            service: &service,
            h2d_bytes_per_second: 1_000_000_000.0,
            cpu_row_limit: LANE16_ROWS,
        },
    )?;
    assert_eq!(plan.staged(), [0, 2, 5]);
    assert_eq!(plan.cpu(), [7]);
    for completed in [false, true] {
        let mut ahead = ReadAhead::new(2, 0, 16)?;
        assert!(ahead.worker.is_none() && ahead.queue.is_none() && ahead.depth == 0);
        ahead.forecast.extend([(1, 0), (1, 2), (1, 5), (1, 7)]);
        let mut queue = Prefetch::new(2, 2)?;
        queue.request(1, 7, false, false)?;
        if completed {
            assert_eq!(queue.begin_read(), Some((1, 7)));
            queue.complete(1, 7, 0)?;
            ahead.stats[2] = 49152;
        }
        ahead.queue = Some(queue);
        ahead.retire_forecast(1, &plan)?;
        assert_eq!(ahead.stats[4], 1);
        assert!(ahead.forecast.is_empty());
        ahead.retire_forecast(1, &plan)?;
        assert_eq!(ahead.stats[4], 1);
    }
    println!(
        "PASS prefill_forecast_cancellations queued=1 completed=1 duplicate_decisions=0 zero_ring_worker=false GPU_executed=false"
    );
    Ok(())
}
