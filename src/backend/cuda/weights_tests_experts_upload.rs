#[cfg(feature = "cuda")]
fn expert_storage_case(geometry: crate::experts::catalogue::ExpertGeometry) -> Result<()> {
    use crate::experts::plan::Capacity;
    use cudarc::driver::result;
    let expert_layout = crate::experts::catalogue::ExpertLayout::new(
        crate::model_spec::ExpertFormat::Bf16,
        &geometry,
    )?;
    let slot_bytes = expert_layout.slot_bytes();
    let mut counts = vec![1; geometry.layers as usize];
    counts[0] += 1;
    let capacity = Capacity {
        layout: expert_layout,
        span_rows: 8,
        wave_rows: 2,
        device_expert_bytes: u64::from(geometry.layers + 1) * slot_bytes,
        peer_expert_bytes: 0,
        gpu0_layers: geometry.layers,
        host_expert_bytes: 3 * slot_bytes,
        slots_per_layer: counts.clone(),
        host_blocks: 2,
        spare_blocks: 1,
        disk_bytes: 0,
        worker_count: 1,
        disk_workers: 0,
        prefill_staging_slots: 2,
        pinned: true,
    };
    let device = crate::backend::cuda::Device::new(0)?;
    let mut storage =
        ExpertStorage::new(&device.stream, &device.upload, None, geometry, &capacity)?;
    let host = storage.host().context("host expert arena missing")?.clone();
    let elements = slot_bytes as usize / size_of::<bf16>();
    let pattern = |i: usize, block: u32| {
        bf16::from_bits(0x3c00 | ((i * 17 + block as usize * 59) % 251) as u16)
    };
    for block in 0..host.blocks() {
        let mut claim = host.claim(block)?;
        for (index, value) in claim.slice()?.iter_mut().enumerate() {
            *value = pattern(index, block);
        }
    }
    storage.register_host()?;
    let (registered, registered_bytes) = host.host_span();
    assert_eq!(registered_bytes, 3 * slot_bytes as usize);
    let mut flags = u32::MAX;
    unsafe { sys::cuMemHostGetFlags(&mut flags, registered as *mut std::ffi::c_void).result() }
        .context("read expert host registration flags")?;
    let unified_addressing = device
        .ctx
        .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING)?
        != 0;
    let host_page_tables = device.ctx.attribute(
        sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES,
    )? != 0;
    // A registration's flags word on a device with CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES
    // set carries CU_MEMHOSTREGISTER_READ_ONLY beside the requested flags (GB10: 10 for flags 0).
    let allowed_host_flags = match (unified_addressing, host_page_tables) {
        (true, true) => sys::CU_MEMHOSTALLOC_DEVICEMAP | sys::CU_MEMHOSTREGISTER_READ_ONLY,
        (true, false) => sys::CU_MEMHOSTALLOC_DEVICEMAP,
        (false, _) => 0,
    };
    ensure!(
        flags & !allowed_host_flags == 0,
        "expert host registration flags={flags} allowed={allowed_host_flags} unified_addressing={unified_addressing} host_page_tables={host_page_tables} portable_bit={} writecombined_bit={}",
        flags & sys::CU_MEMHOSTALLOC_PORTABLE,
        flags & sys::CU_MEMHOSTALLOC_WRITECOMBINED
    );
    // The flags word tells a registered range from one that was never registered; no production path reads it.
    let unregistered = vec![0u8; 1 << 20];
    let mut unregistered_flags = 0;
    let unregistered_read = unsafe {
        sys::cuMemHostGetFlags(
            &mut unregistered_flags,
            unregistered.as_ptr() as *mut std::ffi::c_void,
        )
    };
    ensure!(
        unregistered_read == sys::CUresult::CUDA_ERROR_INVALID_VALUE,
        "expert host registration control: the flags of a range that was never registered read as {unregistered_read:?}, expected CUDA_ERROR_INVALID_VALUE"
    );
    println!(
        "PASS expert_storage_registration flags={flags} allowed={allowed_host_flags} unified_addressing={unified_addressing} host_page_tables={host_page_tables} unregistered=CUDA_ERROR_INVALID_VALUE portable=false writecombined=false"
    );
    let upload = &device.upload;
    let stream = &device.stream;
    let (first, first_down) = storage.slot(0, 0)?;
    assert_eq!(first_down - first, capacity.layout.down_offset());
    let lease = host.lease(&[0])?;
    // SAFETY: the registered block is leased through completion and the destination owns a full slot.
    unsafe { result::memcpy_htod_async(first, lease.read(0)?, upload.cu_stream())? };
    let ready = upload.record_event(None)?;
    assert!(host.claim(0).is_err());
    stream.wait(&ready)?;
    let first_range = storage.layout().resident_slot(0, 0)?;
    let observed = stream.clone_dtoh(
        &storage
            .device
            .slice(first_range.start / 2..first_range.end / 2),
    )?;
    assert!(
        observed
            .iter()
            .enumerate()
            .all(|(i, &value)| value == pattern(i, 0))
    );
    ready.synchronize()?;
    drop(lease);
    let claim = host.claim(2)?;
    // SAFETY: this exact registered destination block is writer-claimed through the copy event.
    unsafe {
        sys::cuMemcpyDtoHAsync_v2(
            claim.pointer()? as *mut std::ffi::c_void,
            first,
            slot_bytes as usize,
            upload.cu_stream(),
        )
        .result()?
    };
    let written = upload.record_event(None)?;
    assert!(host.lease(&[2]).is_err());
    written.synchronize()?;
    drop(claim);
    let lease = host.lease(&[2])?;
    assert!(
        lease
            .read(2)?
            .iter()
            .enumerate()
            .all(|(i, &value)| value == pattern(i, 0))
    );
    drop(lease);
    let staged = storage.staging(1)?;
    let lease = host.lease(&[1])?;
    // SAFETY: the source lease and both full-slot destination ranges remain live through completion.
    unsafe {
        result::memcpy_htod_async(staged.0, lease.read(1)?, upload.cu_stream())?;
        result::memcpy_htod_async(storage.slot(0, 1)?.0, lease.read(1)?, upload.cu_stream())?;
    }
    let ready = upload.record_event(None)?;
    stream.wait(&ready)?;
    let mut ledger = crate::experts::plan::TierLedger::new(
        SlotLayout::new(geometry, &capacity)?,
        0,
        &(0..geometry.layers)
            .map(|layer| if layer == 0 { vec![0, 1] } else { vec![0] })
            .collect::<Vec<_>>(),
    )?;
    assert_eq!(ledger.borrow_tail(1, 0)?.experts, vec![(0, 1)]);
    let (borrowed, borrowed_bytes) = storage.borrowed_tail(1)?;
    assert_eq!(borrowed, storage.slot(0, 1)?.0);
    assert_eq!(borrowed_bytes, slot_bytes as usize);
    // SAFETY: the ledger evicted the tail, the stream waits for its last writer, and the storage is live.
    unsafe { result::memset_d8_async(borrowed, 0x5a, borrowed_bytes, stream.cu_stream())? };
    let staged_range = storage.layout().staging_slot(1)?;
    let staged_values = stream.clone_dtoh(
        &storage
            .device
            .slice(staged_range.start / 2..staged_range.end / 2),
    )?;
    assert!(
        staged_values
            .iter()
            .enumerate()
            .all(|(i, &value)| value == pattern(i, 1))
    );
    let first_values = stream.clone_dtoh(
        &storage
            .device
            .slice(first_range.start / 2..first_range.end / 2),
    )?;
    assert_eq!(first_values, observed);
    let tail = storage.layout().borrowed_tail(1)?;
    let tail_values = stream.clone_dtoh(&storage.device.slice(tail.start / 2..tail.end / 2))?;
    assert!(tail_values.iter().all(|value| value.to_bits() == 0x5a5a));
    ready.synchronize()?;
    drop(lease);
    storage.finish()?;
    storage.register_host()?;
    storage.finish()?;
    let lease = host.lease(&[0])?;
    let mut ring = unsafe { device.ctx.alloc_pinned::<bf16>(elements)? };
    ring.as_mut_slice()?.copy_from_slice(lease.read(0)?);
    drop(lease);
    let mut destination = storage
        .device
        .slice_mut(first_range.start / 2..first_range.end / 2);
    upload.memcpy_htod(&ring, &mut destination)?;
    stream.wait(&upload.record_event(None)?)?;
    let pageable_values = stream.clone_dtoh(&destination)?;
    assert_eq!(pageable_values, observed);
    storage.finish()?;
    device.ctx.check_err()?;
    println!(
        "PASS expert_storage_case layers={} hidden={} intermediate={} native_slot_bytes={slot_bytes} pinned=true pageable_staging=true tail_staging_disjoint=true leases=true re_register=true",
        geometry.layers, geometry.hidden, geometry.intermediate
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn expert_storage_smoke_gpu() -> Result<()> {
    expert_storage_case(crate::experts::catalogue::ExpertGeometry {
        first_layer: 0,
        layers: 3,
        experts: 8,
        hidden: 128,
        intermediate: 64,
        top_k: 2,
    })
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn expert_storage_native_gpu() -> Result<()> {
    let path =
        std::env::var_os("FF_MODEL").context("FF_MODEL is required for native expert geometry")?;
    let spec = crate::model_spec::ModelSpec::read(std::path::Path::new(&path))?;
    expert_storage_case(crate::experts::catalogue::ExpertGeometry::from_model(
        &spec,
    )?)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn native_f32_upload_gpu() -> Result<()> {
    use std::io::Write;
    let root = std::env::temp_dir().join(format!("ff-f32-upload-{}", std::process::id()));
    let result = (|| {
        std::fs::create_dir_all(&root)?;
        let mut header = serde_json::to_vec(&serde_json::json!({
            "scale": {"dtype":"F32", "shape":[2,2], "data_offsets":[0,16]}
        }))?;
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let data: Vec<u8> = [1.0f32, -2.0, 0.5, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let mut file = std::fs::File::create(root.join("model.safetensors"))?;
        file.write_all(&(header.len() as u64).to_le_bytes())?;
        file.write_all(&header)?;
        file.write_all(&data)?;
        drop(file);
        std::fs::write(
            root.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({
                "metadata":{"total_size":16},
                "weight_map":{"scale":"model.safetensors"}
            }))?,
        )?;
        let data_start = 8 + header.len() as u64;
        let entry = TensorEntry {
            dtype: Dtype::F32,
            shape: vec![2, 2],
            shard: "model.safetensors".into(),
            bytes: 16,
            load: true,
            data_start,
            data_offsets: [0, 16],
            scope: crate::checkpoint::TensorScope::Text,
            layer: None,
            role: "scale".into(),
            scale_name: None,
            quant: None,
            swap_halves: false,
        };
        let manifest = TensorManifest {
            entries: [("scale".to_owned(), entry)].into(),
            resident_bytes: 16,
        };
        let mapped = MappedCheckpoint::open(&root)?;
        let device = crate::backend::cuda::Device::new(0)?;
        let (uploaded, _) =
            checkpoint_mapped(&mapped, &device, Some(&manifest), false, |loader| {
                let StoredTensor::Bytes(uploaded) =
                    StoredTensor::load(loader, "scale", &manifest.entries["scale"], false)?
                else {
                    anyhow::bail!("native F32 upload used typed storage");
                };
                ensure!(loader.bytes == 16, "F32 upload accounting mismatch");
                Ok(uploaded)
            })?;
        let observed = device.upload.clone_dtoh(&uploaded)?;
        ensure!(
            observed.as_slice() == data,
            "F32 native upload changed the published bytes"
        );
        println!("PASS native_f32_upload shape=[2,2] bytes=16");
        for role in [glm5_next::GLM_HC_ATTN_FN, glm5_next::GLM_HC_FFN_FN] {
            let model = crate::model_spec::ModelSpec::glm5_next(
                &serde_json::from_str(include_str!("../../../tests/data/glm53-flash-config.json"))?,
                &serde_json::Value::Null,
            )?;
            let mult = model
                .glm5_next
                .as_ref()
                .context("mHC spec missing")?
                .hc_mult as usize;
            let shape = vec![mult * (mult + 2), mult * model.hidden as usize];
            let data: Vec<u8> = (0..shape.iter().product::<usize>())
                .flat_map(|i| {
                    bf16::from_f32(((i * 37 + 11) % 251) as f32 / 64.0 - 2.0)
                        .to_bits()
                        .to_le_bytes()
                })
                .collect();
            let name = format!("model.language_model.layers.0.{role}");
            let mut header = serde_json::to_vec(&serde_json::json!({
                &name: {"dtype":"BF16", "shape":shape, "data_offsets":[0,data.len()]}
            }))?;
            while !header.len().is_multiple_of(8) {
                header.push(b' ');
            }
            let mut file = std::fs::File::create(root.join("model.safetensors"))?;
            file.write_all(&(header.len() as u64).to_le_bytes())?;
            file.write_all(&header)?;
            file.write_all(&data)?;
            drop(file);
            std::fs::write(
                root.join("model.safetensors.index.json"),
                serde_json::to_vec(&serde_json::json!({
                    "metadata":{"total_size":data.len()}, "weight_map":{&name:"model.safetensors"}
                }))?,
            )?;
            let entry = TensorEntry {
                dtype: Dtype::BF16,
                shape: shape.clone(),
                shard: "model.safetensors".into(),
                bytes: data.len(),
                load: true,
                data_start: 8 + header.len() as u64,
                data_offsets: [0, data.len() as u64],
                scope: crate::checkpoint::TensorScope::Text,
                layer: Some(0),
                role: role.into(),
                scale_name: None,
                quant: None,
                swap_halves: false,
            };
            let manifest = TensorManifest {
                entries: [(name.clone(), entry)].into(),
                resident_bytes: data.len(),
            };
            let mapped = MappedCheckpoint::open(&root)?;
            let (uploaded, _) =
                checkpoint_mapped(&mapped, &device, Some(&manifest), false, |loader| {
                    let value = StoredTensor::load(loader, &name, &manifest.entries[&name], false)?;
                    let StoredTensor::Bytes(uploaded) = value else {
                        anyhow::bail!("mHC BF16 upload used typed storage: {role}");
                    };
                    ensure!(
                        loader.bytes == data.len(),
                        "mHC upload byte accounting mismatch"
                    );
                    Ok(uploaded)
                })?;
            ensure!(
                device.upload.clone_dtoh(&uploaded)? == data,
                "mHC native bytes changed: {role}"
            );
            println!(
                "PASS native_mhc_upload role={role} dtype=BF16 shape={shape:?} bytes={} bit_changes=0",
                data.len()
            );
        }
        Ok(())
    })();
    let cleanup = std::fs::remove_dir_all(&root);
    result?;
    cleanup?;
    Ok(())
}

#[test]
fn expert_upload_partition_preserves_other_three_dimensional_weights() {
    let entries = [
        ("mlp.experts.gate_up_proj", vec![2, 4, 4], true, Dtype::BF16),
        ("mlp.experts.down_proj", vec![2, 4, 2], true, Dtype::BF16),
        (
            "mlp.experts.2.gate_proj.weight",
            vec![4, 4],
            true,
            Dtype::F8_E4M3,
        ),
        (
            "mlp.experts.2.gate_proj.weight_scale",
            vec![4, 1],
            true,
            Dtype::BF16,
        ),
        (
            "linear_attn.conv1d.weight",
            vec![4, 1, 4],
            true,
            Dtype::BF16,
        ),
        (glm5_next::GLM_MLP_GATE, vec![2, 4], true, Dtype::BF16),
        ("vision.projection.weight", vec![4, 4], false, Dtype::BF16),
    ]
    .map(|(role, shape, load, dtype)| TensorEntry {
        dtype,
        bytes: shape.iter().product::<usize>() * dtype.bitsize() / 8,
        shape,
        shard: "native.safetensors".into(),
        load,
        data_start: 0,
        data_offsets: [0, 0],
        scope: crate::checkpoint::TensorScope::Text,
        layer: Some(0),
        role: role.into(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    });
    let uploaded = entries
        .iter()
        .filter(|entry| upload_entry(entry))
        .collect::<Vec<_>>();
    assert_eq!(uploaded.iter().map(|entry| entry.bytes).sum::<usize>(), 48);
    assert_eq!(
        uploaded
            .iter()
            .map(|entry| entry.role.as_str())
            .collect::<Vec<_>>(),
        ["linear_attn.conv1d.weight", glm5_next::GLM_MLP_GATE]
    );
    assert_eq!(
        entries
            .iter()
            .filter(|entry| entry.load && !upload_entry(entry))
            .map(|entry| entry.bytes)
            .sum::<usize>(),
        120
    );
}
#[test]
fn checkpoint_bytes_preserve_bf16_bits() {
    let bits = [0u16, 0x8000, 0x0001, 0x3f80, 0xbf80, 0x7f80, 0xff80, 0x7fc1];
    let mut bytes: Vec<_> = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
    bytes.push(0xab);
    let mut values = vec![bf16::ZERO; bits.len()];
    decode_bf16(&bytes, &mut values);
    assert_eq!(values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), bits);
}

#[test]
fn quantized_device_slot_and_source_finite_checks() {
    let entry = |shape: Vec<usize>, bytes: usize, quant: Option<GgmlType>| TensorEntry {
        dtype: Dtype::BF16,
        bytes,
        shape,
        shard: "model.gguf".into(),
        load: true,
        data_start: 0,
        data_offsets: [0, 0],
        scope: crate::checkpoint::TensorScope::Text,
        layer: Some(0),
        role: glm5_next::GLM_MLP_GATE_PROJ.into(),
        scale_name: None,
        quant,
        swap_halves: false,
    };
    let shape = vec![64usize, 32];
    let elements = 64 * 32;
    for quant in [Some(GgmlType::Q4_0), Some(GgmlType::F16)] {
        let bytes = if quant == Some(GgmlType::F16) {
            2 * elements
        } else {
            18 * elements / 32
        };
        let slot = device_slot_bytes("t", &entry(shape.clone(), bytes, quant)).unwrap();
        assert_eq!(slot, 2 * elements, "{quant:?} slot");
    }
    for quant in [None, Some(GgmlType::F32), Some(GgmlType::Bf16)] {
        let slot = device_slot_bytes("t", &entry(shape.clone(), 4 * elements, quant)).unwrap();
        assert_eq!(slot, 4 * elements, "{quant:?} slot");
    }
    for quant in [
        Some(GgmlType::Other(8)),
        Some(GgmlType::Other(12)),
        Some(GgmlType::Other(9)),
    ] {
        assert!(
            device_slot_bytes("t", &entry(shape.clone(), 18 * elements / 32, quant)).is_err(),
            "{quant:?} has no device path"
        );
    }
    let mut native = entry(vec![2], 8, None);
    native.dtype = safetensors::Dtype::F32;
    let finite: Vec<_> = [0.15625001f32, -1.0000001]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    assert!(quant_source_finite("f32", &native, &finite, false).is_ok());
    let invalid: Vec<_> = [1.0f32, f32::NAN]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    assert!(quant_source_finite("f32", &native, &invalid, false).is_err());
    assert!(quant_source_finite("f32", &native, &finite[..7], false).is_err());
    let nan = 0x7e00u16.to_le_bytes();
    let mut f16 = vec![0u8; 8];
    f16[2..4].copy_from_slice(&nan);
    assert!(
        quant_source_finite("t", &entry(vec![], 8, Some(GgmlType::F16)), &f16, false).is_err(),
        "NaN F16 value accepted"
    );
    let mut q4 = vec![0u8; 18 * 2];
    q4[18..20].copy_from_slice(&nan);
    assert!(
        quant_source_finite(
            "t",
            &entry(vec![], 18 * 2, Some(GgmlType::Q4_0)),
            &q4,
            false
        )
        .is_err(),
        "NaN Q4_0 scale accepted"
    );
    let tensor = entry(vec![2, 32], q4.len(), Some(GgmlType::Q4_0));
    for bits in [0x7c00u16, 0xfc00, 0x7e01, 0xfe01] {
        f16.fill(0);
        f16[..2].copy_from_slice(&bits.to_le_bytes());
        assert!(
            quant_source_finite("half", &entry(vec![4], 8, Some(GgmlType::F16)), &f16, true)
                .is_err()
        );
        q4[18..20].copy_from_slice(&bits.to_le_bytes());
        assert!(
            quant_source_finite("bad.scale", &tensor, &q4, true)
                .unwrap_err()
                .to_string()
                .contains("block 1")
        );
    }
    q4[18..20].copy_from_slice(&half::f16::from_f32(8192.0).to_le_bytes());
    q4[20..].fill(0xf8);
    assert!(quant_source_finite("large.safe", &tensor, &q4, true).is_ok());
    for (byte, lane) in [(0xf0, 0), (0x08, 16)] {
        q4[20] = byte;
        let error = quant_source_finite("large.weight", &tensor, &q4, true)
            .unwrap_err()
            .to_string();
        assert!(error.contains(&format!("large.weight: Q4_0 block 1 lane {lane}")));
        assert!(quant_source_finite("modern", &tensor, &q4, false).is_ok());
        let mut wide = tensor.clone();
        wide.dtype = Dtype::F32;
        assert!(quant_source_finite("wide", &wide, &q4, true).is_ok());
        assert_eq!(device_slot_bytes("wide", &wide).unwrap(), 4 * 64);
    }
    q4[18..20].copy_from_slice(&0x3c00u16.to_le_bytes());
    assert!(
        quant_source_finite(
            "t",
            &entry(vec![], 18 * 2, Some(GgmlType::Q4_0)),
            &q4,
            false
        )
        .is_ok(),
        "finite Q4_0 scale rejected"
    );
    assert!(
        quant_source_finite("t", &entry(vec![], 8, None), &f16, false).is_ok(),
        "unquantized source checked"
    );
}

#[test]
fn upload_hash_worker_hashes_exact_tensor_bytes() {
    let worker = UploadHashWorker::new();
    worker.begin("tensor.a").unwrap();
    worker.bytes(b"abc").unwrap();
    worker.begin("tensor.b").unwrap();
    worker.bytes(b"de").unwrap();
    let (count, digest) = worker.finish().unwrap();
    let mut expected = Sha256::new();
    expected.update(b"tensor.a");
    expected.update([0]);
    expected.update(b"abc");
    expected.update([0]);
    expected.update(b"tensor.b");
    expected.update([0]);
    expected.update(b"de");
    expected.update([0]);
    assert_eq!(count, 5);
    assert_eq!(digest, format!("{:x}", expected.finalize()));
}

#[cfg(feature = "cuda")]
thread_local! {
    pub(super) static DENY_DENSE_DIRECT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and a resident BF16 dense model"]
fn dense_resident_fit_needs_no_direct_shard_gpu() -> Result<()> {
    use crate::prefill::DensePlacement;
    let directory = std::path::PathBuf::from(std::env::var_os("FF_MODEL").context("FF_MODEL")?);
    let runtime = std::env::temp_dir();
    let paths = (directory.as_path(), runtime.as_path());
    let spec = crate::model_spec::ModelSpec::read(&directory)?;
    let device = Device::new(0)?;
    let mapped = MappedCheckpoint::open(&directory)?;
    let manifest = mapped.manifest(&spec, crate::checkpoint::LoadPolicy::TextOnly)?;
    let expected_bytes = manifest.resident_bytes;
    let reference = WeightCatalog::load_for_prefix_cache(&directory, &spec, &device)?;
    let expected_hash = reference
        .upload_content_sha256
        .clone()
        .context("resident reference digest")?;
    assert_eq!(reference.upload_hashed_bytes, Some(expected_bytes));
    drop(reference);
    DENY_DENSE_DIRECT.set(true);
    let result = (|| -> Result<()> {
        let fit = WeightCatalog::load_dense(paths, &spec, &device, 0, 0, true, 0)?;
        assert!(fit.dense.is_none());
        assert_eq!(
            (fit.bytes, fit.upload_hashed_bytes),
            (expected_bytes, Some(expected_bytes))
        );
        assert_eq!(
            fit.upload_content_sha256.as_deref(),
            Some(expected_hash.as_str())
        );
        let norm = device.stream.clone_dtoh(fit.bf16("model.norm.weight")?)?;
        let bytes: Vec<u8> = norm.iter().flat_map(|value| value.to_le_bytes()).collect();
        assert_eq!(bytes, mapped.tensor("model.norm.weight")?.data());
        drop(fit);
        let (free, total) = device.ctx.mem_get_info()?;
        let fixed = WeightCatalog::dense_fixed_bytes(&manifest)?;
        let available = DensePlacement::device_budget(free, total, fixed, 0, 0)?;
        let projection: usize = manifest
            .entries
            .values()
            .filter(|e| e.layer.is_some() && e.is_linear_projection())
            .map(|e| e.bytes)
            .sum();
        let transient = available
            .checked_sub(projection / 2)
            .context("resident gate budget")?;
        let failure = WeightCatalog::load_dense(paths, &spec, &device, transient, 0, false, 0)
            .err()
            .context("forced streaming skipped the direct open")?;
        assert_eq!(
            failure
                .downcast_ref::<std::io::Error>()
                .and_then(std::io::Error::raw_os_error),
            Some(libc::EOPNOTSUPP)
        );
        let reason = failure.to_string();
        assert!(
            manifest.entries.values().any(|e| reason.contains(&e.shard)),
            "{reason}"
        );
        println!(
            "PASS dense_resident_direct resident_bytes={expected_bytes} prefix_digest=exact norm_bytes=exact forced_stream_errno=EOPNOTSUPP"
        );
        Ok(())
    })();
    DENY_DENSE_DIRECT.set(false);
    result
}

#[test]
fn dense_host_fixed_reserves_shard_aligned_staging_extent() -> Result<()> {
    let per_layer = 200_000_000usize;
    let offset = 4096u64;
    let len = 100_000_000u64;
    let staging_4096 = crate::experts::disk::DiskReader::aligned_staging_bytes(offset, len, 4096)?;
    let staging_8192 = crate::experts::disk::DiskReader::aligned_staging_bytes(offset, len, 8192)?;
    assert_eq!(staging_4096, 100_003_840);
    assert_eq!(staging_8192, staging_4096 + 4096);
    let base_reserve = 1usize << 30;
    let layers = [per_layer; 16];
    for (alignment, staging) in [(8192u64, staging_8192), (4096, staging_4096)] {
        let ranges: [(_, u64, u64, u64); 16] =
            std::array::from_fn(|layer| (layer, offset, len, alignment));
        for workers in [1usize, 2, 4, 8] {
            // Every layer on disk: one slot and one bounce per worker the plan spawns.
            let spawned = workers.min(16) * (per_layer + staging);
            let avail_all_disk = base_reserve + spawned;
            assert_eq!(crate::prefill::host_reserve(avail_all_disk), base_reserve);
            let (fixed, plan) = WeightCatalog::dense_host_fixed(
                &layers,
                &ranges,
                2 * per_layer,
                avail_all_disk,
                workers,
                false,
            )?;
            assert_eq!(
                plan.host_bytes, 0,
                "workers {workers} alignment {alignment}"
            );
            assert_eq!(
                fixed,
                base_reserve + spawned,
                "workers {workers} alignment {alignment}"
            );
            // One layer above the charge for fifteen disk layers at the 4096 extent: that
            // layer stays on the host tier only while every bounce holds the 4096 extent.
            let available = base_reserve + workers.min(15) * (per_layer + staging_4096) + per_layer;
            assert_eq!(crate::prefill::host_reserve(available), base_reserve);
            let (fixed, plan) = WeightCatalog::dense_host_fixed(
                &layers,
                &ranges,
                2 * per_layer,
                available,
                workers,
                false,
            )?;
            let (host, disk_layers) = if alignment == 4096 {
                (per_layer, 15)
            } else {
                (0, 16)
            };
            assert_eq!(
                plan.host_bytes, host,
                "workers {workers} alignment {alignment}"
            );
            assert_eq!(
                fixed,
                base_reserve + workers.min(disk_layers) * (per_layer + staging),
                "workers {workers} alignment {alignment}"
            );
        }
    }
    // One pool: no layer is pinned, the staging comes out of the device budget, and a device
    // budget without room for the staging is an error.
    let ranges: [(_, u64, u64, u64); 16] = std::array::from_fn(|layer| (layer, offset, len, 4096));
    let spawned = 4 * (per_layer + staging_4096);
    let available = base_reserve + spawned + per_layer;
    let (fixed, plan) = WeightCatalog::dense_host_fixed(
        &layers,
        &ranges,
        2 * per_layer + spawned,
        available,
        4,
        true,
    )?;
    assert_eq!(
        (fixed, plan.host_bytes, plan.resident_bytes, plan.disk_bytes),
        (base_reserve + spawned, 0, 0, 16 * per_layer)
    );
    let (_, plan) = WeightCatalog::dense_host_fixed(
        &layers,
        &ranges,
        3 * per_layer + spawned,
        available,
        4,
        true,
    )?;
    assert_eq!(
        (plan.host_bytes, plan.resident_bytes, plan.disk_bytes),
        (0, per_layer, 15 * per_layer)
    );
    let error =
        WeightCatalog::dense_host_fixed(&layers, &ranges, 2 * per_layer, available, 4, true)
            .err()
            .context("a device budget without room for the staging placed the layers")?
            .to_string();
    assert!(
        error.contains("exceeds the device budget of one pool"),
        "{error}"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn partial_cohort_wave_retires_the_submitted_source_gpu() -> Result<()> {
    use crate::experts::{plan::cohort_capacity, runtime::tests::staged};
    unsafe extern "C" fn hold(data: *mut std::ffi::c_void) {
        let release = unsafe { Box::from_raw(data.cast::<mpsc::Receiver<()>>()) };
        let _ = release.recv();
    }

    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 2,
        experts: 8,
        hidden: 128,
        intermediate: 32,
        top_k: 2,
    };
    let (directory, catalogue) = staged(geometry)?;
    let slot = catalogue.slot_bytes();
    let (capacity, admission) = cohort_capacity(
        geometry,
        catalogue.layout().clone(),
        2,
        8 * slot,
        11 * slot,
        2,
        2,
    )?;
    let device = Device::new(0)?;
    let mut store =
        CohortStorage::load(&device, directory.path(), catalogue, &capacity, admission)?;
    let path = directory.path().join("shard-0.safetensors");
    let archive = std::fs::read(&path)?;
    let gate = 2 * 32 * 128 * 2usize;
    let down = 128 * 32 * 2usize;
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)?
        .set_len((8 * gate + 6 * down) as u64)?;
    let stale = device.upload.record_event(None)?;
    stale.synchronize()?;
    let (release, wait) = mpsc::channel();
    let wait = Box::into_raw(Box::new(wait));
    // The callback owns the receiver; dropping the sender on any exit releases it.
    if let Err(err) = unsafe { super::super::launch_host_func(&device.upload, hold, wait.cast()) } {
        drop(unsafe { Box::from_raw(wait) });
        return Err(err);
    }
    let failed = store
        .stage(&device.stream, 0, &[4, 7])
        .expect_err("truncated expert was accepted");
    assert!(format!("{failed:#}").contains("expert 7"), "{failed:#}");
    assert_eq!(store.claims.len(), 1);
    assert!(stale.is_complete());
    assert!(
        !store.ready.is_complete(),
        "failed wave still exposes the completed prior event"
    );
    release.send(())?;
    store.ready.synchronize()?;
    std::fs::write(&path, &archive)?;
    let mut observed = vec![0u8; slot as usize];
    for expert in [4usize, 7] {
        if expert == 7 {
            assert_eq!(store.stage(&device.stream, 0, &[7])?, [0, slot]);
        }
        let (address, _) = store.staged(0)?;
        unsafe { super::super::copy::dtoh_async(&mut observed, address, &device.stream)? };
        device.stream.synchronize()?;
        assert_eq!(
            &observed[..gate],
            &archive[expert * gate..(expert + 1) * gate]
        );
        assert_eq!(
            &observed[gate..],
            &archive[8 * gate + expert * down..8 * gate + (expert + 1) * down]
        );
    }
    println!(
        "PASS partial_cohort_wave disk_reads=2 failed_expert=7 stale_event_detected=true generations=2 byte_mismatches=0"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA"]
fn checkpoint_manifestless_upload_waits_for_staging_dma_gpu() -> Result<()> {
    use cudarc::driver::{LaunchConfig, PushKernelArg};
    use safetensors::tensor::{TensorView, serialize_to_file};

    struct ScratchDir(std::path::PathBuf);
    impl Drop for ScratchDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const SPIN_PTX: &str = "\
.version 7.0
.target sm_80
.address_size 64
.visible .entry spin_ns(.param .u64 duration_ns) {
.reg .pred %p;
.reg .u64 %start, %now, %elapsed, %limit;
ld.param.u64 %limit, [duration_ns];
mov.u64 %start, %globaltimer;
LOOP:
mov.u64 %now, %globaltimer;
sub.u64 %elapsed, %now, %start;
setp.lt.u64 %p, %elapsed, %limit;
@%p bra LOOP;
ret;
}
";

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let dir = ScratchDir(std::env::temp_dir().join(format!(
        "ff-manifestless-upload-{}-{nanos}",
        std::process::id()
    )));
    std::fs::create_dir_all(&dir.0)?;
    let shard_path = dir.0.join("model.safetensors");

    let chunk_words = UPLOAD_CHUNK_BYTES / size_of::<bf16>();
    let b_words = 65_537usize;
    let mut a_bytes = vec![0u8; 2 * chunk_words * size_of::<bf16>()];
    for i in 0..chunk_words {
        let w0 = 0x3c00u16 | ((i % 251) as u16);
        a_bytes[2 * i..2 * i + 2].copy_from_slice(&w0.to_le_bytes());
        let j = chunk_words + i;
        let w1 = 0x4000u16 | (((i + 37) % 241) as u16);
        a_bytes[2 * j..2 * j + 2].copy_from_slice(&w1.to_le_bytes());
    }
    let mut b_bytes = vec![0u8; b_words * size_of::<bf16>()];
    for i in 0..b_words {
        let wb = 0x4200u16 | (((i + 97) % 239) as u16);
        b_bytes[2 * i..2 * i + 2].copy_from_slice(&wb.to_le_bytes());
    }
    serialize_to_file(
        [
            (
                "a",
                TensorView::new(Dtype::BF16, vec![2, chunk_words], &a_bytes)?,
            ),
            ("b", TensorView::new(Dtype::BF16, vec![b_words], &b_bytes)?),
        ],
        None,
        &shard_path,
    )?;

    let raw_file = std::fs::read(&shard_path)?;
    let file_tensors = safetensors::SafeTensors::deserialize(&raw_file)?;
    let expected_a = file_tensors.tensor("a")?.data();
    let expected_b = file_tensors.tensor("b")?.data();

    let device = crate::backend::cuda::Device::new(0)?;
    let spin = device
        .ctx
        .load_module(cudarc::nvrtc::Ptx::from_src(SPIN_PTX))?
        .load_function("spin_ns")?;
    let duration_ns = 500_000_000u64;
    let launch_cfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };

    for (pass, expected_tracking) in [(0usize, true), (1usize, false)] {
        ensure!(
            device.ctx.is_event_tracking() == expected_tracking,
            "pass={pass} expected event_tracking={expected_tracking}, observed={}",
            device.ctx.is_event_tracking()
        );
        unsafe {
            device
                .upload
                .launch_builder(&spin)
                .arg(&duration_ns)
                .launch(launch_cfg)?;
        }
        let (a_dev, b_dev) = checkpoint(&dir.0, &device, |l| {
            let a = l.load(&[("a".into(), vec![2, chunk_words])])?;
            let b = l.load(&[("b".into(), vec![b_words])])?;
            Ok((a, b))
        })?;
        let got_a = device.stream.clone_dtoh(&a_dev)?;
        let got_b = device.stream.clone_dtoh(&b_dev)?;
        let mismatch_bytes = |got: &[bf16], expected: &[u8]| -> usize {
            got.iter()
                .zip(expected.as_chunks::<2>().0)
                .map(|(word, bytes)| {
                    let actual = word.to_bits().to_le_bytes();
                    usize::from(actual[0] != bytes[0]) + usize::from(actual[1] != bytes[1])
                })
                .sum()
        };
        let a_mismatches = mismatch_bytes(&got_a, expected_a);
        let b_mismatches = mismatch_bytes(&got_b, expected_b);
        ensure!(
            a_mismatches == 0 && b_mismatches == 0,
            "manifest-less upload byte mismatch pass={pass} event_tracking={expected_tracking} a_byte_mismatches={a_mismatches} b_byte_mismatches={b_mismatches}"
        );
    }
    println!(
        "PASS checkpoint_manifestless_upload passes=2 chunk_bytes={UPLOAD_CHUNK_BYTES} a_bytes={} b_bytes={} byte_mismatches=0",
        expected_a.len(),
        expected_b.len()
    );
    Ok(())
}

#[cfg(feature = "cuda")]
fn smaps_anon_huge_kb(addr: usize) -> Result<usize> {
    let smaps = std::fs::read_to_string("/proc/self/smaps")?;
    let mut in_vma = false;
    let mut anon_huge_kb = 0usize;
    for line in smaps.lines() {
        if let Some((range, _)) = line.split_once(' ')
            && let Some((lo, hi)) = range.split_once('-')
            && let (Ok(lo), Ok(hi)) = (usize::from_str_radix(lo, 16), usize::from_str_radix(hi, 16))
        {
            if in_vma {
                break;
            }
            in_vma = addr >= lo && addr < hi;
            continue;
        }
        if in_vma
            && let Some(rest) = line.strip_prefix("AnonHugePages:")
            && let Some(kb) = rest.split_whitespace().next()
        {
            anon_huge_kb = kb.parse()?;
        }
    }
    Ok(anon_huge_kb)
}

/// On a unified pool, `DenseStreaming` layers needing F32->BF16 cast or Q4_0 dequant read straight
/// from 2 MiB-aligned `MADV_HUGEPAGE` disk supply slots with zero `cuMemHostRegister`, zero
/// device staging allocation and zero staging H2D copies; on discrete devices the staging buffer
/// and registered slots stay unchanged.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn dense_streaming_zero_copy_staging_gpu() -> Result<()> {
    use crate::checkpoint::{TensorEntry, TensorManifest, TensorScope};
    use crate::gguf::GgmlType;
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let unified = device.unified_pool()?;
    let stream = &device.stream;
    let fp16 = device.info.arch.fp16_stored_half();
    let word = |v: f32| {
        if fp16 {
            half::f16::from_f32(v).to_bits()
        } else {
            bf16::from_f32(v).to_bits()
        }
    };
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let root =
        std::env::temp_dir().join(format!("ff-zero-copy-stage-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    let result = (|| -> Result<()> {
        let layers = 3usize;
        let (rows, cols) = (512usize, 1024usize);
        let elems = rows * cols;
        let pass_elems = 64 * 512;
        let pass_bytes = pass_elems * 2;
        let make_entry = |shard: &str,
                          shape: Vec<usize>,
                          offset: u64,
                          bytes: usize,
                          dtype: Dtype,
                          quant: Option<GgmlType>,
                          layer: u32,
                          role: &str| TensorEntry {
            dtype,
            bytes,
            shape,
            shard: shard.into(),
            load: true,
            data_start: 0,
            data_offsets: [offset, offset + bytes as u64],
            scope: TensorScope::Text,
            layer: Some(layer),
            role: role.into(),
            scale_name: None,
            quant,
            swap_halves: false,
        };

        // 1) Pure F32 -> BF16 cast (>= 2 MiB per disk layer for THP + unregistered supply check).
        let f32_bytes = elems * 4;
        let f32_dev_bytes = elems * 2;
        let mix_layer_src = f32_bytes + pass_bytes;
        let mix_layer_dev = f32_dev_bytes + pass_bytes;
        let mut f32_shard = Vec::with_capacity(layers * f32_bytes);
        let mut f32_entries = BTreeMap::new();
        let mut f32_order = Vec::with_capacity(layers);
        let mut mix_shard = Vec::with_capacity(layers * mix_layer_src);
        let mut mix_entries = BTreeMap::new();
        let mut mix_order = Vec::with_capacity(layers);
        let mut f32_exp = Vec::with_capacity(layers);
        let mut pass_exp = Vec::with_capacity(layers);
        for l in 0..layers {
            let mut layer_f32 = Vec::with_capacity(elems);
            let off_pure = f32_shard.len() as u64;
            let off_a = mix_shard.len() as u64;
            for i in 0..elems {
                let v = (((l * 97 + i * 13 + 5) % 251) as f32) * 0.03125 - 4.0;
                let le = v.to_le_bytes();
                f32_shard.extend_from_slice(&le);
                mix_shard.extend_from_slice(&le);
                layer_f32.push(word(v));
            }
            let off_b = mix_shard.len() as u64;
            let mut layer_pass = Vec::with_capacity(pass_elems);
            for i in 0..pass_elems {
                let v = (((l * 53 + i * 7 + 3) % 199) as f32) * 0.0625 - 6.0;
                let w = word(v);
                mix_shard.extend_from_slice(&w.to_le_bytes());
                layer_pass.push(w);
            }
            let na = format!("model.layers.{l}.f32.weight");
            let nb = format!("model.layers.{l}.bf16.weight");
            f32_entries.insert(
                na.clone(),
                make_entry(
                    "f32.bin",
                    vec![rows, cols],
                    off_pure,
                    f32_bytes,
                    Dtype::F32,
                    None,
                    l as u32,
                    "f32.weight",
                ),
            );
            f32_order.push(vec![na.clone()]);
            mix_entries.insert(
                na.clone(),
                make_entry(
                    "mix.bin",
                    vec![rows, cols],
                    off_a,
                    f32_bytes,
                    Dtype::F32,
                    None,
                    l as u32,
                    "f32.weight",
                ),
            );
            mix_entries.insert(
                nb.clone(),
                make_entry(
                    "mix.bin",
                    vec![64, 512],
                    off_b,
                    pass_bytes,
                    if fp16 { Dtype::F16 } else { Dtype::BF16 },
                    None,
                    l as u32,
                    "bf16.weight",
                ),
            );
            mix_order.push(vec![na, nb]);
            f32_exp.push(layer_f32);
            pass_exp.push(layer_pass);
        }
        std::fs::write(root.join("f32.bin"), &f32_shard)?;
        let f32_manifest = TensorManifest {
            entries: f32_entries,
            resident_bytes: 0,
        };
        let f32_plan = crate::prefill::DensePlacement::with_allocations(
            &vec![f32_dev_bytes; layers],
            &vec![f32_dev_bytes; layers],
            Some(&vec![f32_bytes; layers]),
            2 * f32_dev_bytes,
            0,
            0,
            2,
        )?;
        let mut f32_dense = DenseStreaming::with_f32_cast(
            &root,
            &f32_manifest,
            f32_plan,
            &device,
            &f32_order,
            |name| name.ends_with(".f32.weight"),
            (Some(1), 2),
        )?;
        for (l, expected) in f32_exp.iter().enumerate() {
            f32_dense.begin(l, stream)?;
            let mut got_a = vec![0u16; elems];
            unsafe {
                super::super::copy::dtoh_async(
                    &mut got_a,
                    f32_dense.pointer(l, 0, f32_dev_bytes)?,
                    stream,
                )?;
            }
            stream.synchronize()?;
            f32_dense.end(l, stream)?;
            ensure!(
                got_a == *expected,
                "layer {l} pure F32->BF16 cast bits differ"
            );
        }

        // 2) Pure Q4_0 dequant from real disk shard.
        let blocks = elems / 32;
        let q4_bytes = blocks * 18;
        let scales = [0x3c00u16, 0x3800, 0xbc00, 0x4000];
        let mut q4_shard = Vec::with_capacity(layers * q4_bytes);
        let mut q4_entries = BTreeMap::new();
        let mut q4_order = Vec::with_capacity(layers);
        let mut q4_exp = Vec::with_capacity(layers);
        for l in 0..layers {
            let off_a = q4_shard.len() as u64;
            let mut expected = vec![0u16; elems];
            for b in 0..blocks {
                let sb = scales[(b + l) % scales.len()];
                let d = half::f16::from_bits(sb).to_f32();
                q4_shard.extend_from_slice(&sb.to_le_bytes());
                for j in 0..16usize {
                    let lo = ((j * 3 + b + l) % 16) as u8;
                    let hi = ((j * 5 + b * 2 + l) % 16) as u8;
                    q4_shard.push(lo | (hi << 4));
                    expected[b * 32 + j] = word(f32::from(i16::from(lo) - 8) * d);
                    expected[b * 32 + 16 + j] = word(f32::from(i16::from(hi) - 8) * d);
                }
            }
            let na = format!("model.layers.{l}.q4.weight");
            q4_entries.insert(
                na.clone(),
                make_entry(
                    "q4.bin",
                    vec![rows, cols],
                    off_a,
                    q4_bytes,
                    Dtype::BF16,
                    Some(GgmlType::Q4_0),
                    l as u32,
                    "q4.weight",
                ),
            );
            q4_order.push(vec![na]);
            q4_exp.push(expected);
        }
        std::fs::write(root.join("q4.bin"), &q4_shard)?;
        let q4_manifest = TensorManifest {
            entries: q4_entries,
            resident_bytes: 0,
        };
        let q4_plan = crate::prefill::DensePlacement::with_allocations(
            &vec![f32_dev_bytes; layers],
            &vec![f32_dev_bytes; layers],
            Some(&vec![q4_bytes; layers]),
            2 * f32_dev_bytes,
            0,
            0,
            2,
        )?;
        let mut q4_dense = DenseStreaming::new(
            &root,
            &q4_manifest,
            q4_plan,
            &device,
            Some(&q4_order),
            Some(1),
            2,
        )?;
        for (l, expected) in q4_exp.iter().enumerate() {
            q4_dense.begin(l, stream)?;
            let mut got_a = vec![0u16; elems];
            unsafe {
                super::super::copy::dtoh_async(
                    &mut got_a,
                    q4_dense.pointer(l, 0, f32_dev_bytes)?,
                    stream,
                )?;
            }
            stream.synchronize()?;
            q4_dense.end(l, stream)?;
            ensure!(
                got_a == *expected,
                "layer {l} pure Q4_0 dequant bits differ"
            );
        }

        // 3) Mixed F32 -> BF16 + BF16 passthrough: zero device staging, passthrough htod_async stays registered.
        std::fs::write(root.join("mix.bin"), &mix_shard)?;
        let mix_manifest = TensorManifest {
            entries: mix_entries,
            resident_bytes: 0,
        };
        let mix_plan = crate::prefill::DensePlacement::with_allocations(
            &vec![mix_layer_dev; layers],
            &vec![mix_layer_dev; layers],
            Some(&vec![mix_layer_src; layers]),
            2 * mix_layer_dev,
            0,
            0,
            2,
        )?;
        let mut mix_dense = DenseStreaming::with_f32_cast(
            &root,
            &mix_manifest,
            mix_plan,
            &device,
            &mix_order,
            |name| name.ends_with(".f32.weight"),
            (Some(1), 2),
        )?;
        for l in 0..layers {
            mix_dense.begin(l, stream)?;
            let mut got_a = vec![0u16; elems];
            let mut got_b = vec![0u16; pass_elems];
            unsafe {
                super::super::copy::dtoh_async(
                    &mut got_a,
                    mix_dense.pointer(l, 0, f32_dev_bytes)?,
                    stream,
                )?;
                super::super::copy::dtoh_async(
                    &mut got_b,
                    mix_dense.pointer(l, f32_dev_bytes, pass_bytes)?,
                    stream,
                )?;
            }
            stream.synchronize()?;
            mix_dense.end(l, stream)?;
            ensure!(
                got_a == f32_exp[l],
                "layer {l} mixed F32->BF16 cast bits differ"
            );
            ensure!(
                got_b == pass_exp[l],
                "layer {l} mixed BF16 passthrough bits differ"
            );
        }

        let mut thp_kb_total = 0usize;
        if unified {
            ensure!(
                f32_dense.staging_device_bytes == 0
                    && q4_dense.staging_device_bytes == 0
                    && mix_dense.staging_device_bytes == 0,
                "one pool allocated device staging bytes: f32={} q4={} mix={}",
                f32_dense.staging_device_bytes,
                q4_dense.staging_device_bytes,
                mix_dense.staging_device_bytes
            );
            ensure!(
                f32_dense.staging_htod_bytes == 0
                    && q4_dense.staging_htod_bytes == 0
                    && mix_dense.staging_htod_bytes == 0,
                "one pool copied staging bytes over H2D: f32={} q4={} mix={}",
                f32_dense.staging_htod_bytes,
                q4_dense.staging_htod_bytes,
                mix_dense.staging_htod_bytes
            );
            ensure!(
                f32_dense.supply_registered_slots() == 0
                    && q4_dense.supply_registered_slots() == 0
                    && mix_dense.supply_registered_slots() == 2,
                "one pool slot registration mismatch: f32={} q4={} mix={}",
                f32_dense.supply_registered_slots(),
                q4_dense.supply_registered_slots(),
                mix_dense.supply_registered_slots()
            );
            let enabled = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled")
                .unwrap_or_default();
            for (addr, _) in f32_dense
                .supply_slot_pointers()
                .into_iter()
                .chain(q4_dense.supply_slot_pointers())
                .chain(mix_dense.supply_slot_pointers())
            {
                ensure!(
                    addr % (2 << 20) == 0,
                    "supply slot {addr:#x} not 2 MiB-aligned"
                );
            }
            for (addr, _) in f32_dense.supply_slot_pointers() {
                let kb = smaps_anon_huge_kb(addr)?;
                thp_kb_total += kb;
                if !enabled.contains("[never]") {
                    ensure!(kb > 0, "F32 supply slot {addr:#x} has 0 kB AnonHugePages");
                }
            }
        } else {
            ensure!(
                f32_dense.staging_device_bytes == f32_bytes
                    && f32_dense.staging_htod_bytes == layers * f32_bytes,
                "discrete F32 staging mismatch: dev={} htod={}",
                f32_dense.staging_device_bytes,
                f32_dense.staging_htod_bytes
            );
            ensure!(
                q4_dense.staging_device_bytes == q4_bytes
                    && q4_dense.staging_htod_bytes == layers * q4_bytes,
                "discrete Q4 staging mismatch: dev={} htod={}",
                q4_dense.staging_device_bytes,
                q4_dense.staging_htod_bytes
            );
            ensure!(
                mix_dense.staging_device_bytes == mix_layer_src
                    && mix_dense.staging_htod_bytes == layers * mix_layer_src,
                "discrete mixed staging mismatch: dev={} htod={}",
                mix_dense.staging_device_bytes,
                mix_dense.staging_htod_bytes
            );
            ensure!(
                f32_dense.supply_registered_slots() == 2
                    && q4_dense.supply_registered_slots() == 2
                    && mix_dense.supply_registered_slots() == 2,
                "discrete registered slots mismatch: f32={} q4={} mix={}",
                f32_dense.supply_registered_slots(),
                q4_dense.supply_registered_slots(),
                mix_dense.supply_registered_slots()
            );
        }
        println!(
            "DENSE_ZERO_COPY_STAGING unified_pool={unified} f32_staging_dev={} f32_staging_htod={} f32_registered={} q4_staging_dev={} q4_staging_htod={} q4_registered={} mix_staging_dev={} mix_registered={} thp_kb={thp_kb_total} PASS",
            f32_dense.staging_device_bytes,
            f32_dense.staging_htod_bytes,
            f32_dense.supply_registered_slots(),
            q4_dense.staging_device_bytes,
            q4_dense.staging_htod_bytes,
            q4_dense.supply_registered_slots(),
            mix_dense.staging_device_bytes,
            mix_dense.supply_registered_slots()
        );
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&root);
    result
}
