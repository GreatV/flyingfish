use super::expert::{
    EXPERT_SERVICE_ROWS, ExpertCache, ExpertHost, ExpertTransfer, host_registration_supported,
};
use super::*;

const fn expert_transfer_tile() -> [u8; 251] {
    let mut tile = [0u8; 251];
    let mut index = 0;
    while index < tile.len() {
        tile[index] = index as u8;
        index += 1;
    }
    tile
}

const EXPERT_TRANSFER_TILE: [u8; 251] = expert_transfer_tile();

pub(super) fn fill_expert_transfer_pattern(bytes: &mut [u8]) {
    for chunk in bytes.chunks_mut(EXPERT_TRANSFER_TILE.len()) {
        chunk.copy_from_slice(&EXPERT_TRANSFER_TILE[..chunk.len()]);
    }
}

pub(super) fn check_expert_transfer(bytes: &[u8]) -> Result<()> {
    for (chunk_idx, chunk) in bytes.chunks(EXPERT_TRANSFER_TILE.len()).enumerate() {
        let expected = &EXPERT_TRANSFER_TILE[..chunk.len()];
        if chunk != expected {
            let offset = chunk
                .iter()
                .zip(expected)
                .position(|(actual, expected)| actual != expected)
                .unwrap_or(0);
            let index = chunk_idx * EXPERT_TRANSFER_TILE.len() + offset;
            anyhow::bail!(
                "expert transfer byte {index}: actual={} expected={} bytes={}",
                chunk[offset],
                expected[offset],
                bytes.len()
            );
        }
    }
    Ok(())
}

struct UploadSyncGuard<'a>(&'a crate::backend::gpu::CudaStream);

impl Drop for UploadSyncGuard<'_> {
    fn drop(&mut self) {
        let _ = self.0.synchronize();
    }
}

fn copy_expert_transfer(
    device: &Device,
    host: &mut crate::backend::gpu::PinnedHostSlice<u8>,
    allocation: &mut crate::backend::gpu::CudaSlice<u8>,
    download: bool,
) -> Result<()> {
    ensure!(
        host.len() == allocation.len(),
        "expert transfer extent mismatch"
    );
    #[cfg(feature = "cuda")]
    {
        use cudarc::driver::DevicePtrMut;
        device.ctx.bind_to_thread()?;
        if download {
            let (gpu, _guard) = allocation.device_ptr(&device.upload);
            let cpu = host.as_mut_ptr()?.cast::<std::ffi::c_void>();
            // Both owners outlive UploadSyncGuard synchronization.
            unsafe {
                sys::cuMemcpyDtoHAsync_v2(cpu, gpu, host.len(), device.upload.cu_stream())
                    .result()?;
            }
        } else {
            let (gpu, _guard) = allocation.device_ptr_mut(&device.upload);
            let cpu = host.as_ptr()?.cast::<std::ffi::c_void>();
            // Both owners outlive UploadSyncGuard synchronization.
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(gpu, cpu, host.len(), device.upload.cu_stream())
                    .result()?;
            }
        }
        Ok(())
    }
    #[cfg(feature = "rocm")]
    {
        let (gpu, _guard) = allocation.device_ptr(&device.upload);
        let cpu = host.as_mut_ptr()? as u64;
        let (dst, src, kind) = if download {
            (cpu, gpu, 2)
        } else {
            (gpu, cpu, 1)
        };
        // Both owners outlive UploadSyncGuard synchronization.
        unsafe { device.upload.copy_raw(dst, src, host.len(), kind) }
    }
}

#[cfg(feature = "rocm")]
fn measure_peer_transfer(
    _device: &Device,
    _peer: &Device,
    _bytes: usize,
) -> Result<ExpertTransfer> {
    anyhow::bail!("HIP expert peer transfer calibration is not implemented")
}

pub(super) const PINNED_H2D_SCHEMA: u32 = 1;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct PinnedH2dRecord {
    schema: u32,
    pub(super) key: CacheKey,
    rate_bytes_per_second: f64,
}

/// Filename-safe cache tag derived from `key`: hashed on ROCm or whenever `key.tag()` exceeds
/// 180 bytes so cache filenames stay within the 255-byte component limit.
pub(in crate::backend::gpu) fn cache_key_tag(key: &CacheKey) -> String {
    let tag = key.tag();
    if cfg!(feature = "rocm") || tag.len() > 180 {
        crate::backend::gpu::calibrate::closure::hash(tag.as_bytes())
    } else {
        tag
    }
}

pub(super) fn load_or_measure_pinned_h2d(
    runtime: &Path,
    key: &CacheKey,
    measure: impl FnOnce() -> Result<f64>,
) -> Result<f64> {
    std::fs::create_dir_all(runtime)
        .with_context(|| format!("create runtime directory {}", runtime.display()))?;
    let path = runtime.join(format!(
        "pcie-h2d-v{PINNED_H2D_SCHEMA}-{}.json",
        cache_key_tag(key)
    ));
    if let Some(record) = crate::backend::gpu::calibrate::closure::read_optional_cache_schema::<
        PinnedH2dRecord,
    >(&path, PINNED_H2D_SCHEMA)?
        && record.key == *key
    {
        ensure!(
            record.rate_bytes_per_second.is_finite() && record.rate_bytes_per_second > 0.0,
            "invalid cached pinned H2D rate in {}: {}",
            path.display(),
            record.rate_bytes_per_second
        );
        return Ok(record.rate_bytes_per_second);
    }
    let rate = measure()?;
    ensure!(
        rate.is_finite() && rate > 0.0,
        "measured pinned H2D rate must be finite and positive, got {rate}"
    );
    let record = PinnedH2dRecord {
        schema: PINNED_H2D_SCHEMA,
        key: key.clone(),
        rate_bytes_per_second: rate,
    };
    crate::backend::gpu::calibrate::closure::write_cache(&path, &record)?;
    Ok(rate)
}

pub(in crate::backend::gpu) fn pinned_h2d_rate(
    device: &Device,
    runtime: Option<&Path>,
) -> Result<f64> {
    let measure = || -> Result<f64> {
        let transfer =
            measure_expert_transfer_mode(device, usize::try_from(PEER_TRANSFER_BYTES[2])?, false)?;
        let mut seconds = transfer.h2d_seconds;
        seconds.sort_by(f64::total_cmp);
        Ok(transfer.bytes as f64 / seconds[seconds.len() / 2])
    };
    match runtime {
        Some(dir) => load_or_measure_pinned_h2d(dir, &expert_key(device)?, measure),
        None => measure(),
    }
}

pub(super) fn measure_expert_transfer(d: &Device, bytes: usize) -> Result<ExpertTransfer> {
    measure_expert_transfer_mode(d, bytes, true)
}

fn measure_expert_transfer_mode(
    d: &Device,
    bytes: usize,
    measure_d2h: bool,
) -> Result<ExpertTransfer> {
    let mut host = unsafe { d.ctx.alloc_pinned_with_flags::<u8>(bytes, 0) }
        .with_context(|| format!("allocate expert transfer pinned bytes={bytes}"))?;
    fill_expert_transfer_pattern(host.as_mut_slice()?);
    let mut device = d
        .upload
        .alloc_zeros::<u8>(bytes)
        .with_context(|| format!("allocate expert transfer device bytes={bytes}"))?;
    let _sync = UploadSyncGuard(&d.upload);
    copy_expert_transfer(d, &mut host, &mut device, false)
        .with_context(|| format!("expert transfer roundtrip H2D bytes={bytes}"))?;
    d.upload
        .synchronize()
        .with_context(|| format!("synchronize expert transfer roundtrip H2D bytes={bytes}"))?;
    host.as_mut_slice()?.fill(0);
    copy_expert_transfer(d, &mut host, &mut device, true)
        .with_context(|| format!("expert transfer roundtrip D2H bytes={bytes}"))?;
    d.upload
        .synchronize()
        .with_context(|| format!("synchronize expert transfer roundtrip bytes={bytes}"))?;
    check_expert_transfer(host.as_slice()?)?;
    #[cfg(feature = "cuda")]
    let event_flags = sys::CUevent_flags::CU_EVENT_DEFAULT;
    #[cfg(feature = "rocm")]
    let event_flags = 0;
    let mut cell = ExpertTransfer {
        bytes: bytes as u64,
        h2d_seconds: [0.0; 5],
        d2h_seconds: [0.0; 5],
    };
    let directions: &[bool] = if measure_d2h {
        &[false, true]
    } else {
        &[false]
    };
    for &download in directions {
        for trial in 0..6 {
            let begin = d.upload.record_event(Some(event_flags)).with_context(|| {
                format!("record expert transfer begin bytes={bytes} d2h={download} trial={trial}")
            })?;
            for _ in 0..16 {
                if download {
                    copy_expert_transfer(d, &mut host, &mut device, true).with_context(|| {
                        format!("expert transfer timed D2H bytes={bytes} trial={trial}")
                    })?;
                } else {
                    copy_expert_transfer(d, &mut host, &mut device, false).with_context(|| {
                        format!("expert transfer timed H2D bytes={bytes} trial={trial}")
                    })?;
                }
            }
            let end = d.upload.record_event(Some(event_flags)).with_context(|| {
                format!("record expert transfer end bytes={bytes} d2h={download} trial={trial}")
            })?;
            end.synchronize().with_context(|| {
                format!(
                    "synchronize expert transfer end bytes={bytes} d2h={download} trial={trial}"
                )
            })?;
            let seconds = f64::from(begin.elapsed_ms(&end).with_context(|| {
                format!("time expert transfer events bytes={bytes} d2h={download} trial={trial}")
            })?) / 16000.0;
            ensure!(
                seconds.is_finite() && seconds > 0.0,
                "invalid expert transfer sample seconds={seconds} bytes={bytes} d2h={download}"
            );
            if trial > 0 {
                if download {
                    cell.d2h_seconds[trial - 1] = seconds;
                } else {
                    cell.h2d_seconds[trial - 1] = seconds;
                }
            }
        }
    }
    Ok(cell)
}

#[cfg(feature = "cuda")]
fn measure_peer_transfer(d: &Device, peer: &Device, bytes: usize) -> Result<ExpertTransfer> {
    struct PortableBuf {
        ctx: std::sync::Arc<cudarc::driver::CudaContext>,
        ptr: *mut std::ffi::c_void,
    }
    impl Drop for PortableBuf {
        fn drop(&mut self) {
            let _ = self.ctx.bind_to_thread();
            unsafe {
                let _ = sys::cuMemFreeHost(self.ptr);
            }
        }
    }
    let mut host = unsafe { d.ctx.alloc_pinned_with_flags::<u8>(bytes, 0) }
        .with_context(|| format!("allocate peer transfer pinned bytes={bytes}"))?;
    fill_expert_transfer_pattern(host.as_mut_slice()?);
    let mut dev0 = d
        .upload
        .alloc_zeros::<u8>(bytes)
        .with_context(|| format!("allocate peer transfer device 0 bytes={bytes}"))?;
    let dev1 = peer
        .upload
        .alloc_zeros::<u8>(bytes)
        .with_context(|| format!("allocate peer transfer device 1 bytes={bytes}"))?;
    let portable_bounce = if bytes == 4_096 {
        d.ctx.bind_to_thread()?;
        let mut raw = std::ptr::null_mut();
        unsafe {
            sys::cuMemHostAlloc(&mut raw, bytes, sys::CU_MEMHOSTALLOC_PORTABLE)
                .result()
                .with_context(|| format!("allocate portable bounce bytes={bytes}"))?;
            std::ptr::write_bytes(raw.cast::<u8>(), 0, bytes);
        }
        Some(PortableBuf {
            ctx: d.ctx.clone(),
            ptr: raw,
        })
    } else {
        None
    };
    let mut bounce_graphs: Option<(cudarc::driver::CudaGraph, cudarc::driver::CudaGraph)> = None;
    let _sync_d = UploadSyncGuard(&d.upload);
    let _sync_peer = UploadSyncGuard(&peer.upload);
    peer.upload.synchronize()?;
    d.ctx.bind_to_thread()?;
    d.upload
        .memcpy_htod(&host, &mut dev0)
        .with_context(|| format!("peer transfer roundtrip H2D bytes={bytes}"))?;
    d.upload.synchronize()?;
    let (ptr0, _g0) = dev0.device_ptr(&d.upload);
    let (ptr1, _g1) = dev1.device_ptr(&peer.upload);
    if let Some(buf) = &portable_bounce {
        let buf_ptr = buf.ptr;
        let ev0 = d
            .ctx
            .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))?;
        let ev1 = peer
            .ctx
            .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))?;
        d.upload
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .context("begin peer bounce 0->1 capture")?;
        let launched = (|| -> Result<()> {
            unsafe {
                sys::cuMemcpyDtoHAsync_v2(buf_ptr, ptr0, bytes, d.upload.cu_stream())
                    .result()
                    .context("peer bounce capture D2H 0")?;
            }
            ev0.record(&d.upload)?;
            peer.ctx.bind_to_thread()?;
            peer.upload.wait(&ev0)?;
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(ptr1, buf_ptr, bytes, peer.upload.cu_stream())
                    .result()
                    .context("peer bounce capture H2D 1")?;
            }
            ev1.record(&peer.upload)?;
            d.ctx.bind_to_thread()?;
            d.upload.wait(&ev1)?;
            Ok(())
        })();
        let _ = d.ctx.bind_to_thread();
        let captured = d
            .upload
            .end_capture(sys::CUgraphInstantiate_flags(0))
            .context("end peer bounce 0->1 capture");
        let _ = peer.ctx.bind_to_thread();
        if peer
            .upload
            .capture_status()
            .is_ok_and(|status| status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
        {
            let _ = peer.upload.end_capture(sys::CUgraphInstantiate_flags(0));
        }
        let _ = d.ctx.bind_to_thread();
        launched?;
        let graph_0_to_1 = captured?.context("empty peer bounce 0->1 graph")?;
        graph_0_to_1
            .upload()
            .context("upload peer bounce 0->1 graph")?;
        d.upload
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .context("begin peer bounce 1->0 capture")?;
        let launched = (|| -> Result<()> {
            ev0.record(&d.upload)?;
            peer.ctx.bind_to_thread()?;
            peer.upload.wait(&ev0)?;
            unsafe {
                sys::cuMemcpyDtoHAsync_v2(buf_ptr, ptr1, bytes, peer.upload.cu_stream())
                    .result()
                    .context("peer bounce capture D2H 1")?;
            }
            ev1.record(&peer.upload)?;
            d.ctx.bind_to_thread()?;
            d.upload.wait(&ev1)?;
            unsafe {
                sys::cuMemcpyHtoDAsync_v2(ptr0, buf_ptr, bytes, d.upload.cu_stream())
                    .result()
                    .context("peer bounce capture H2D 0")?;
            }
            Ok(())
        })();
        let _ = d.ctx.bind_to_thread();
        let captured = d
            .upload
            .end_capture(sys::CUgraphInstantiate_flags(0))
            .context("end peer bounce 1->0 capture");
        let _ = peer.ctx.bind_to_thread();
        if peer
            .upload
            .capture_status()
            .is_ok_and(|status| status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE)
        {
            let _ = peer.upload.end_capture(sys::CUgraphInstantiate_flags(0));
        }
        let _ = d.ctx.bind_to_thread();
        launched?;
        let graph_1_to_0 = captured?.context("empty peer bounce 1->0 graph")?;
        graph_1_to_0
            .upload()
            .context("upload peer bounce 1->0 graph")?;
        d.upload.synchronize()?;
        graph_0_to_1
            .launch()
            .context("peer bounce roundtrip launch 0->1")?;
        d.upload.synchronize()?;
        host.as_mut_slice()?.fill(0);
        unsafe {
            std::ptr::write_bytes(buf_ptr.cast::<u8>(), 0, bytes);
            sys::cuMemsetD8Async(ptr0, 0, bytes, d.upload.cu_stream())
                .result()
                .context("peer bounce zero dev0")?;
        }
        d.upload.synchronize()?;
        graph_1_to_0
            .launch()
            .context("peer bounce roundtrip launch 1->0")?;
        bounce_graphs = Some((graph_0_to_1, graph_1_to_0));
    } else {
        unsafe {
            sys::cuMemcpyPeerAsync(
                ptr1,
                peer.ctx.cu_ctx(),
                ptr0,
                d.ctx.cu_ctx(),
                bytes,
                d.upload.cu_stream(),
            )
            .result()
            .with_context(|| format!("peer transfer roundtrip 0->1 bytes={bytes}"))?;
            d.upload.synchronize()?;
            host.as_mut_slice()?.fill(0);
            sys::cuMemsetD8Async(ptr0, 0, bytes, d.upload.cu_stream())
                .result()
                .with_context(|| format!("peer transfer roundtrip zero device 0 bytes={bytes}"))?;
            sys::cuMemcpyPeerAsync(
                ptr0,
                d.ctx.cu_ctx(),
                ptr1,
                peer.ctx.cu_ctx(),
                bytes,
                d.upload.cu_stream(),
            )
            .result()
            .with_context(|| format!("peer transfer roundtrip 1->0 bytes={bytes}"))?;
        }
    }
    drop((_g0, _g1));
    d.upload
        .memcpy_dtoh(&dev0, &mut host)
        .with_context(|| format!("peer transfer roundtrip D2H bytes={bytes}"))?;
    d.upload
        .synchronize()
        .with_context(|| format!("synchronize peer transfer roundtrip bytes={bytes}"))?;
    check_expert_transfer(host.as_slice()?)?;
    let (ptr0, _g0) = dev0.device_ptr(&d.upload);
    let (ptr1, _g1) = dev1.device_ptr(&peer.upload);
    let mut cell = ExpertTransfer {
        bytes: bytes as u64,
        h2d_seconds: [0.0; 5],
        d2h_seconds: [0.0; 5],
    };
    for reverse in [false, true] {
        for trial in 0..6 {
            let begin = d
                .upload
                .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
                .with_context(|| {
                    format!(
                        "record peer transfer begin bytes={bytes} reverse={reverse} trial={trial}"
                    )
                })?;
            if let Some((graph_0_to_1, graph_1_to_0)) = &bounce_graphs {
                let graph = if reverse { graph_1_to_0 } else { graph_0_to_1 };
                for _ in 0..16 {
                    graph.launch().with_context(|| {
                        format!("peer bounce timed graph launch reverse={reverse} trial={trial}")
                    })?;
                }
            } else {
                for _ in 0..16 {
                    let (dst, dst_ctx, src, src_ctx) = if reverse {
                        (ptr0, d.ctx.cu_ctx(), ptr1, peer.ctx.cu_ctx())
                    } else {
                        (ptr1, peer.ctx.cu_ctx(), ptr0, d.ctx.cu_ctx())
                    };
                    unsafe {
                        sys::cuMemcpyPeerAsync(dst, dst_ctx, src, src_ctx, bytes, d.upload.cu_stream())
                            .result()
                            .with_context(|| {
                                format!(
                                    "peer transfer timed copy bytes={bytes} reverse={reverse} trial={trial}"
                                )
                            })?;
                    }
                }
            }
            let end = d
                .upload
                .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
                .with_context(|| {
                    format!(
                        "record peer transfer end bytes={bytes} reverse={reverse} trial={trial}"
                    )
                })?;
            end.synchronize().with_context(|| {
                format!(
                    "synchronize peer transfer end bytes={bytes} reverse={reverse} trial={trial}"
                )
            })?;
            let seconds = f64::from(begin.elapsed_ms(&end).with_context(|| {
                format!("time peer transfer events bytes={bytes} reverse={reverse} trial={trial}")
            })?) / 16000.0;
            ensure!(
                seconds.is_finite() && seconds > 0.0,
                "invalid peer transfer sample seconds={seconds} bytes={bytes} reverse={reverse}"
            );
            if trial > 0 {
                if reverse {
                    cell.d2h_seconds[trial - 1] = seconds;
                } else {
                    cell.h2d_seconds[trial - 1] = seconds;
                }
            }
        }
    }
    Ok(cell)
}

pub(super) fn registration_extent<T>(
    maximum: u64,
    mut register: impl FnMut(u64) -> Result<Option<T>>,
) -> Result<Option<(u64, T)>> {
    let (mut accepted, mut end, mut probe) = (0, maximum, maximum);
    let mut measured = None;
    while accepted < end {
        match register(probe)? {
            Some(value) => {
                accepted = probe;
                measured = Some(value);
            }
            None => end = probe - 1,
        }
        probe = accepted + (end - accepted).div_ceil(2);
    }
    Ok(measured.map(|value| (accepted, value)))
}

fn measure_host_registration(d: &Device, bytes: u64, slot_bytes: u64) -> Result<(u64, [f64; 3])> {
    let (status_field, success_status, oom_status) = if cfg!(feature = "cuda") {
        ("cuda_result", "CUDA_SUCCESS", "CUDA_ERROR_OUT_OF_MEMORY")
    } else {
        ("hip_result", "hipSuccess", "hipErrorOutOfMemory")
    };
    if !host_registration_supported(d)? {
        return Ok((0, [0.0; 3]));
    }
    ensure!(
        bytes > 0 && slot_bytes > 0 && bytes.is_multiple_of(slot_bytes),
        "invalid host registration measurement bytes={bytes} slot_bytes={slot_bytes}"
    );
    let start = Instant::now();
    let mut allocation = memmap2::MmapMut::map_anon(usize::try_from(bytes)?)
        .with_context(|| format!("allocate host registration measurement: bytes={bytes}"))?;
    allocation.fill(0);
    let allocated = start.elapsed().as_secs_f64();
    d.ctx.bind_to_thread()?;
    let pointer = allocation.as_mut_ptr().cast::<std::ffi::c_void>();
    let measured = registration_extent(bytes / slot_bytes, |slots| {
        let extent = usize::try_from(slots * slot_bytes)?;
        let start = Instant::now();
        // SAFETY: every prefix stays within the owned mapping and has no DMA users.
        #[cfg(feature = "cuda")]
        let result = unsafe { sys::cuMemHostRegister_v2(pointer, extent, 0).result() };
        #[cfg(feature = "rocm")]
        let result = unsafe { d.ctx.register_host(pointer as u64, extent, false) };
        let registered = start.elapsed().as_secs_f64();
        if let Err(error) = result {
            #[cfg(feature = "cuda")]
            let out_of_memory = error.0 == sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY;
            #[cfg(feature = "rocm")]
            let out_of_memory = error
                .downcast_ref::<crate::backend::gpu::hip::RuntimeError>()
                .is_some_and(|error| error.status == 2);
            if out_of_memory {
                eprintln!(
                    "{}",
                    serde_json::json!({"host_registration_capacity_probe": {
                        "bytes":extent,(status_field):oom_status,
                        "register_seconds":registered
                    }})
                );
                return Ok(None);
            }
            return Err(error)
                .with_context(|| format!("measure host registration: bytes={extent}"));
        }
        let start = Instant::now();
        // SAFETY: pointer is the successfully registered prefix and has no DMA users.
        #[cfg(feature = "cuda")]
        let result = unsafe { sys::cuMemHostUnregister(pointer).result() };
        #[cfg(feature = "rocm")]
        let result = unsafe { d.ctx.unregister_host(pointer as u64) };
        result
            .with_context(|| format!("unregister host registration measurement: bytes={extent}"))?;
        Ok(Some([registered, start.elapsed().as_secs_f64()]))
    })?;
    let (extent, [registered, unregistered]) = measured
        .map(|(slots, seconds)| (slots * slot_bytes, seconds))
        .unwrap_or((0, [0.0; 2]));
    eprintln!(
        "{}",
        serde_json::json!({"host_registration_measurement": {
            "bytes":extent,"allocation_bytes":bytes,"allocation_seconds":allocated,
            (status_field):if extent > 0 {success_status} else {oom_status},
            "register_seconds":registered,"unregister_seconds":unregistered
        }})
    );
    Ok((extent, [allocated, registered, unregistered]))
}

pub(super) fn expert_cache_path(dir: &Path, key: &CacheKey, identity: &str) -> PathBuf {
    let tag = cache_key_tag(key);
    dir.join(format!("experts-v4-{tag}-{identity}.json"))
}

pub(in crate::backend::gpu) fn load_experts(
    d: &Device,
    dir: &Path,
    geometry: crate::experts::catalogue::ExpertGeometry,
    expert_format: crate::model_spec::ExpertFormat,
    form: Form,
    closure: &crate::backend::gpu::calibrate::closure::Closure,
) -> Result<ExpertCalibration> {
    let slot_bytes =
        crate::experts::catalogue::ExpertLayout::new(expert_format, &geometry)?.slot_bytes();
    let key = expert_key(d)?;
    let peer = d.peer()?;
    let peer_key = peer.as_ref().map(expert_key).transpose()?;
    let host = ExpertHost::read()?;
    let identity = if let Some(peer_key) = &peer_key {
        crate::backend::gpu::calibrate::closure::hash(&serde_json::to_vec(&(
            &host,
            geometry,
            expert_format,
            form,
            peer_key,
        ))?)
    } else {
        crate::backend::gpu::calibrate::closure::hash(&serde_json::to_vec(&(
            &host,
            geometry,
            expert_format,
            form,
        ))?)
    };
    let path = expert_cache_path(dir, &key, &identity);
    let (cache, hit, measured) = if closure.access(&path)? {
        (
            serde_json::from_slice::<ExpertCache>(&std::fs::read(&path)?)
                .with_context(|| format!("read expert calibration {}", path.display()))?,
            true,
            None,
        )
    } else {
        closure.measurement()?;
        let ring_experts = host.ring_experts(&geometry, slot_bytes)?;
        let ring_bytes = u64::from(ring_experts)
            .checked_mul(slot_bytes)
            .context("expert ring bytes overflow")?;
        let available = crate::backend::setup::host_memory(Path::new("/"))?;
        ensure!(
            ring_bytes <= available / 2,
            "expert service ring {ring_bytes} B exceeds half of effective available host memory {available} B"
        );
        let copy_engines = copy_engines(d)?;
        let registration_slots = ((available - available / 16) / slot_bytes)
            .min(u64::from(geometry.layers) * u64::from(geometry.experts));
        let (host_registration_bytes, host_registration_seconds) =
            measure_host_registration(d, registration_slots * slot_bytes, slot_bytes)?;
        let transfers = [1, geometry.top_k]
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .map(|n| {
                measure_expert_transfer(
                    d,
                    usize::try_from(
                        u64::from(n)
                            .checked_mul(slot_bytes)
                            .context("expert transfer extent overflow")?,
                    )?,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let peer_transfers = if let Some(peer) = &peer {
            PEER_TRANSFER_BYTES
                .into_iter()
                .map(|bytes| measure_peer_transfer(d, peer, usize::try_from(bytes)?))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let missed: Vec<_> = [1, 2, 4, geometry.top_k]
            .into_iter()
            .filter(|&n| n <= geometry.top_k)
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let service = crate::backend::cpu::expert_ffn::measure_service_table(
            crate::backend::cpu::expert_ffn::Shape::new(
                geometry.hidden as usize,
                geometry.intermediate as usize,
            )?,
            ring_experts,
            &host.workers(),
            &EXPERT_SERVICE_ROWS,
            &missed,
            expert_format,
            form,
        )?;
        let cache = ExpertCache {
            schema: 4,
            form,
            expert_format,
            slot_bytes,
            key: key.clone(),
            peer_key: peer_key.clone(),
            host: host.clone(),
            geometry,
            copy_engines,
            ring_experts,
            host_registration_bytes,
            host_registration_seconds,
            transfers,
            peer_transfers,
            service,
        };
        let measured = cache.check(
            &key,
            peer_key.as_ref(),
            &host,
            &geometry,
            expert_format,
            form,
        )?;
        crate::backend::gpu::calibrate::closure::write_cache(&path, &cache)?;
        (cache, false, Some(measured))
    };
    let measured_engines = copy_engines(d)?;
    ensure!(
        cache.copy_engines == measured_engines,
        "expert cache engine count {} differs from driver {measured_engines}",
        cache.copy_engines
    );
    let registration_supported = host_registration_supported(d)?;
    ensure!(
        registration_supported || cache.host_registration_bytes == 0,
        "expert host registration profile differs from driver support={registration_supported} bytes={}",
        cache.host_registration_bytes
    );
    let measured = match measured {
        Some(measured) => measured,
        None => cache.check(
            &key,
            peer_key.as_ref(),
            &host,
            &geometry,
            expert_format,
            form,
        )?,
    };
    eprintln!(
        "{}",
        serde_json::json!({"expert_calibration":{"path":path,"cached":hit,"cells":cache,"h2d_bytes_per_second":measured.h2d_bytes_per_second,"d2h_bytes_per_second":measured.d2h_bytes_per_second,"peer_transfers":measured.peer_transfers}})
    );
    Ok(measured)
}
