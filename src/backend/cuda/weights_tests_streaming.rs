#[test]
#[ignore = "requires GPU and a dense streaming window"]
fn dense_slots_preserve_native_bytes_across_host_disk_reuse_gpu() -> Result<()> {
    #[cfg(feature = "cuda")]
    use cudarc::cublas::{CudaBlas, Gemm, GemmConfig, sys as bs};
    use std::io::Write;
    let root = std::env::temp_dir().join(format!("ff-dense-slots-{}", std::process::id()));
    std::fs::create_dir(&root)?;
    let result = (|| -> Result<()> {
        let device = Device::new(0)?;
        let shapes = [vec![257, 264], vec![15360, 3840]];
        let per_layer = shapes
            .iter()
            .map(|s| s.iter().product::<usize>() * 2)
            .sum::<usize>();
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut entries = BTreeMap::new();
        for layer in 0..4u32 {
            for (tensor, shape) in shapes.iter().enumerate() {
                let name = format!("model.layers.{layer}.matrix{tensor}.weight");
                let bytes = shape.iter().product::<usize>() * 2;
                header.insert(name.clone(), serde_json::json!({"dtype":"BF16", "shape":shape, "data_offsets":[offset, offset + bytes]}));
                entries.insert(
                    name,
                    TensorEntry {
                        dtype: Dtype::BF16,
                        shape: shape.clone(),
                        shard: "model.safetensors".into(),
                        bytes,
                        load: true,
                        data_start: 0,
                        data_offsets: [offset as u64, (offset + bytes) as u64],
                        scope: crate::checkpoint::TensorScope::Text,
                        layer: Some(layer),
                        role: format!("matrix{tensor}.weight"),
                        scale_name: None,
                        quant: None,
                        swap_halves: false,
                    },
                );
                offset += bytes;
            }
        }
        let mut header = serde_json::to_vec(&header)?;
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        for entry in entries.values_mut() {
            entry.data_start = 8 + header.len() as u64;
        }
        let raw_expected: Vec<Vec<u8>> = (0..4)
            .map(|layer| {
                (0..per_layer / 2)
                    .flat_map(|i| {
                        (0x3c00u16 + ((i * 19 + layer * 173) % 1009) as u16).to_le_bytes()
                    })
                    .collect()
            })
            .collect();
        let mut file = std::fs::File::create(root.join("model.safetensors"))?;
        file.write_all(&(header.len() as u64).to_le_bytes())?;
        file.write_all(&header)?;
        for bytes in &raw_expected {
            file.write_all(bytes)?;
        }
        file.sync_all()?;
        drop(file);
        let weight_map: BTreeMap<String, String> = entries
            .keys()
            .map(|name| (name.clone(), "model.safetensors".to_owned()))
            .collect();
        std::fs::write(
            root.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({
                "metadata": {"total_size": per_layer * 4},
                "weight_map": weight_map
            }))?,
        )?;
        let manifest = TensorManifest {
            entries,
            resident_bytes: per_layer * 4,
        };
        let mapped = MappedCheckpoint::open(&root)?;
        let fp16 = device.info.arch.fp16_stored_half();
        let expected: Vec<Vec<u8>> = raw_expected
            .iter()
            .map(|data| {
                data.as_chunks::<2>()
                    .0
                    .iter()
                    .flat_map(|word| {
                        let raw = u16::from_le_bytes(*word);
                        if fp16 {
                            half::f16::from_f32(bf16::from_bits(raw).to_f32())
                                .to_bits()
                                .to_le_bytes()
                        } else {
                            *word
                        }
                    })
                    .collect()
            })
            .collect();
        let (resident, _) =
            checkpoint_mapped(&mapped, &device, Some(&manifest), false, |loader| {
                if fp16 {
                    loader.select_fp16(&manifest, TensorEntry::is_linear_projection);
                }
                (0..4)
                    .map(|layer| {
                        let specs = manifest
                            .entries
                            .iter()
                            .filter(|(_, e)| e.layer == Some(layer))
                            .map(|(name, e)| (name.clone(), e.shape.clone()))
                            .collect::<Vec<_>>();
                        loader.load(&specs)
                    })
                    .collect::<Result<Vec<_>>>()
            })?;
        let populate = |dense: &mut DenseStreaming| -> Result<()> {
            let mut offsets = [0usize; 4];
            checkpoint_mapped(&mapped, &device, Some(&manifest), false, |loader| {
                for (name, entry) in &manifest.entries {
                    let layer = entry.layer.context("test layer missing")? as usize;
                    let offset = offsets[layer];
                    offsets[layer] += entry.bytes;
                    dense.defer(loader, name, entry, layer, offset)?;
                }
                Ok(())
            })?;
            Ok(())
        };
        let shard_alignment =
            crate::experts::disk::SpanReader::open(&root.join("model.safetensors"), true)?
                .alignment;
        let mut ranges = Vec::new();
        let mut max_staging = 0usize;
        for entry in manifest.entries.values() {
            let layer = entry.layer.context("test layer missing")? as usize;
            let offset = entry
                .data_start
                .checked_add(entry.data_offsets[0])
                .context("test source offset overflow")?;
            let staging = crate::experts::disk::DiskReader::aligned_staging_bytes(
                offset,
                entry.bytes as u64,
                shard_alignment,
            )?;
            max_staging = max_staging.max(staging);
            ranges.push((layer, offset, entry.bytes as u64, shard_alignment));
        }
        ensure!(
            max_staging > UPLOAD_CHUNK_BYTES,
            "test largest tensor staging {max_staging} does not exceed UPLOAD_CHUNK_BYTES"
        );
        let host_only_avail = (1 << 30) + 4 * per_layer;
        let host_only_reserve = crate::prefill::host_reserve(host_only_avail);
        let (host_fixed, host_only_plan) = WeightCatalog::dense_host_fixed(
            &[per_layer; 4],
            &ranges,
            2 * per_layer,
            host_only_avail,
            1,
            false,
        )?;
        ensure!(
            host_fixed == host_only_reserve
                && host_only_plan.host_bytes == 4 * per_layer
                && host_only_plan.disk_bytes == 0,
            "host-only placement reserved disk staging bytes: host_fixed={host_fixed} plan={host_only_plan:?}"
        );
        let disk_avail = (1 << 30) + per_layer + max_staging;
        let disk_reserve = crate::prefill::host_reserve(disk_avail);
        let (disk_fixed, disk_plan) = WeightCatalog::dense_host_fixed(
            &[per_layer; 4],
            &ranges,
            2 * per_layer,
            disk_avail,
            1,
            false,
        )?;
        ensure!(
            disk_fixed == disk_reserve + per_layer + max_staging
                && disk_plan.host_bytes == 0
                && disk_plan.disk_bytes == 4 * per_layer,
            "disk-spill placement did not reserve the spawned supply slot and bounce: disk_fixed={disk_fixed} max_staging={max_staging} plan={disk_plan:?}"
        );
        let stream = &device.stream;
        let mut outputs = (0..4)
            .map(|_| stream.alloc_zeros::<u8>(per_layer))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        #[cfg(feature = "cuda")]
        let blas = CudaBlas::new(stream.clone())?;
        let (n, k) = (shapes[1][0], shapes[1][1]);
        #[cfg(feature = "rocm")]
        let blas = {
            let blas = super::super::blas::Blas::new(stream.clone())?;
            for rows in [1u32, 17] {
                blas.prepare_fixed(rows, n as u32, k as u32)?;
            }
            blas
        };
        let input = stream.clone_htod(
            &(0..18 * k)
                .map(|i| {
                    let x = bf16::from_f32(((i * 37 % 997) as f32 - 498.0) / 512.0);
                    if fp16 {
                        bf16::from_bits(half::f16::from_f32(x.to_f32()).to_bits())
                    } else {
                        x
                    }
                })
                .collect::<Vec<_>>(),
        )?;
        let mut products = (0..4)
            .map(|_| stream.alloc_zeros::<bf16>(18 * n))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        #[cfg(feature = "cuda")]
        fn cuda_product<T: Copy + crate::backend::gpu::DeviceRepr>(
            blas: &CudaBlas,
            weights: &CudaSlice<u8>,
            input: &CudaSlice<bf16>,
            output: &mut CudaSlice<bf16>,
            shape: [usize; 3],
            scalars: [T; 2],
        ) -> Result<()>
        where
            CudaBlas: Gemm<T>,
        {
            let [offset, n, k] = shape;
            let [alpha, beta] = scalars;
            let w = unsafe { weights.transmute::<T>(weights.len() / 2) }
                .context("dense matrix extent")?;
            let x = unsafe { input.transmute::<T>(input.len()) }.context("dense input extent")?;
            let mut y =
                unsafe { output.transmute_mut::<T>(18 * n) }.context("dense product extent")?;
            for (start, rows) in [(0, 1), (1, 17)] {
                let cfg = GemmConfig {
                    transa: bs::cublasOperation_t::CUBLAS_OP_T,
                    transb: bs::cublasOperation_t::CUBLAS_OP_N,
                    m: n as i32,
                    n: rows as i32,
                    k: k as i32,
                    alpha,
                    lda: k as i32,
                    ldb: k as i32,
                    beta,
                    ldc: n as i32,
                };
                unsafe {
                    blas.gemm(
                        cfg,
                        &w.slice(offset..offset + n * k),
                        &x.slice(start * k..(start + rows) * k),
                        &mut y.slice_mut(start * n..(start + rows) * n),
                    )?;
                }
            }
            Ok(())
        }
        #[cfg(feature = "cuda")]
        let product = |w: &CudaSlice<u8>, out: &mut CudaSlice<bf16>| {
            let shape = [shapes[0].iter().product(), n, k];
            if fp16 {
                cuda_product(
                    &blas,
                    w,
                    &input,
                    out,
                    shape,
                    [half::f16::ONE, half::f16::ZERO],
                )
            } else {
                cuda_product(&blas, w, &input, out, shape, [bf16::ONE, bf16::ZERO])
            }
        };
        #[cfg(feature = "rocm")]
        let product = |weight_base: u64, output: &mut CudaSlice<bf16>| -> Result<()> {
            let matrix0_elems = shapes[0].iter().product::<usize>();
            let weight_ptr = weight_base + (matrix0_elems * size_of::<bf16>()) as u64;
            let weight = unsafe {
                super::super::contracts::Tensor::new(
                    weight_ptr,
                    [n as u32, k as u32],
                    [k as u64, 1],
                    (n * k * size_of::<bf16>()) as u64,
                )?
            };
            let input_ptr = input.device_ptr(stream).0;
            let out_ptr = output.device_ptr(stream).0;
            for (start, rows) in [(0usize, 1usize), (1usize, 17usize)] {
                let x = unsafe {
                    super::super::contracts::Tensor::new(
                        input_ptr + (start * k * size_of::<bf16>()) as u64,
                        [rows as u32, k as u32],
                        [k as u64, 1],
                        (rows * k * size_of::<bf16>()) as u64,
                    )?
                };
                let mut y = super::super::contracts::TensorMut(unsafe {
                    super::super::contracts::Tensor::new(
                        out_ptr + (start * n * size_of::<bf16>()) as u64,
                        [rows as u32, n as u32],
                        [n as u64, 1],
                        (rows * n * size_of::<bf16>()) as u64,
                    )?
                });
                blas.linear_bf16(weight, x, &mut y)?;
            }
            Ok(())
        };
        let mut resident_products = Vec::new();
        for (layer, (values, output)) in expected.iter().zip(&mut outputs).enumerate() {
            unsafe {
                super::super::copy::dtod_raw(
                    output.device_ptr(stream).0,
                    resident[layer].device_ptr(stream).0,
                    per_layer,
                    stream,
                )?;
            }
            ensure!(
                stream.clone_dtoh(output)? == *values,
                "resident native byte baseline differs"
            );
            #[cfg(feature = "cuda")]
            product(output, &mut products[layer])?;
            #[cfg(feature = "rocm")]
            product(output.device_ptr(stream).0, &mut products[layer])?;
            let values = stream.clone_dtoh(&products[layer])?;
            ensure!(
                values.iter().all(|v| if fp16 {
                    half::f16::from_bits(v.to_bits()).is_finite()
                } else {
                    v.is_finite()
                }),
                "nonfinite resident product"
            );
            resident_products.push(values);
        }
        println!("PASS dense_resident layers=4 layer_bytes={per_layer} byte_mismatches=0");
        // Control: with the pump admitting a disk layer while its device slot holds it, the
        // disk layer of three host layers is admitted between its upload and its own `begin`,
        // in a stage with a visit left to make, and meets the loaded-layer check there.
        SUPPLY_ADMITS_LOADED.store(true, std::sync::atomic::Ordering::SeqCst);
        let control = DenseStreaming::new(
            &root,
            &manifest,
            crate::prefill::DensePlacement::new(
                &[per_layer; 4],
                None,
                2 * per_layer,
                3 * per_layer,
            )?,
            &device,
            None,
            Some(2),
            crate::backend::cuda::disk_read::dense_supply_workers(&root, &manifest, None)?.workers,
        )
        .and_then(|mut dense| {
            populate(&mut dense)?;
            for slot in &mut dense.slots {
                slot.device = device.upload.clone_htod(&vec![0xcdu8; per_layer + 64])?;
            }
            dense.prime()?;
            let mut refused = String::new();
            for layer in 0..4 {
                match dense.begin(layer, stream) {
                    Ok(()) => dense.end(layer, stream)?,
                    Err(error) => {
                        refused = format!("{error:#}");
                        break;
                    }
                }
            }
            Ok(refused)
        })
        .unwrap_or_else(|error| format!("{error:#}"));
        SUPPLY_ADMITS_LOADED.store(false, std::sync::atomic::Ordering::SeqCst);
        ensure!(
            control.contains("layer 3 holds")
                && control.contains("while its device slot is loaded"),
            "the pump without the skip did not meet the loaded-layer check: {control}"
        );
        println!("PASS dense_slots_loaded_control");
        // Nine visits at a declared count of nine are three requests of three through one
        // supply, the lifetime of a resident session.
        for (host_layers, repeats) in [(0, 3), (2, 3), (3, 3), (4, 3), (0, 9), (3, 9)] {
            let plan = crate::prefill::DensePlacement::new(
                &[per_layer; 4],
                None,
                2 * per_layer,
                host_layers * per_layer,
            )?;
            ensure!(
                plan.slots.iter().all(Option::is_some),
                "streaming gate has a resident layer"
            );
            let mut dense = DenseStreaming::new(
                &root,
                &manifest,
                plan,
                &device,
                None,
                Some(repeats),
                crate::backend::cuda::disk_read::dense_supply_workers(&root, &manifest, None)?
                    .workers,
            )?;
            if host_layers == 4 {
                ensure!(
                    dense.supply.is_none(),
                    "host-only placement allocated disk ring resources"
                );
            }
            populate(&mut dense)?;
            for slot in &mut dense.slots {
                slot.device = device.upload.clone_htod(&vec![0xcdu8; per_layer + 64])?;
            }
            dense.prime()?;
            ensure!(
                dense.pointer(0, per_layer, 2).is_err(),
                "slot overflow control was admitted"
            );
            for repeat in 0..repeats {
                for (layer, output) in outputs.iter_mut().enumerate() {
                    dense.begin(layer, stream)?;
                    let source = dense.pointer(layer, 0, per_layer)?;
                    let target = output.device_ptr(stream).0;
                    unsafe {
                        super::super::copy::dtod_raw(target, source, per_layer, stream)?;
                    }
                    #[cfg(feature = "cuda")]
                    {
                        let slot = dense.plan.slots[layer].context("streamed test slot missing")?;
                        product(&dense.slots[slot].device, &mut products[layer])?;
                    }
                    #[cfg(feature = "rocm")]
                    product(source, &mut products[layer])?;
                    dense.end(layer, stream)?;
                }
                for (layer, output) in outputs.iter().enumerate() {
                    let actual = stream.clone_dtoh(output)?;
                    ensure!(
                        actual == expected[layer],
                        "dense slot bytes differ: host_layers={host_layers} repeat={repeat} layer={layer}"
                    );
                    ensure!(
                        actual != expected[(layer + 2) % 4],
                        "wrong-slot-generation control is not discriminating"
                    );
                    let actual = stream.clone_dtoh(&products[layer])?;
                    ensure!(
                        actual == resident_products[layer],
                        "dense resident/streamed products differ: host_layers={host_layers} repeat={repeat} layer={layer}"
                    );
                    ensure!(
                        actual != resident_products[(layer + 2) % 4],
                        "wrong-generation product control is not discriminating"
                    );
                }
                device.upload.synchronize()?;
                for slot in &dense.slots {
                    let guard = device.upload.clone_dtoh(&slot.device.slice(per_layer..))?;
                    ensure!(
                        guard == [0xcd; 64],
                        "dense upload overwrote unused slot capacity"
                    );
                }
            }
            let (claims, reclaims) = dense.flush_ring_counts()?;
            let released = released_entries(&dense);
            let slot_count = dense
                .supply
                .as_ref()
                .map_or(0, |supply| supply.handles.len() as u64);
            if host_layers == 4 {
                ensure!(
                    claims == 0 && reclaims == 0,
                    "host-only placement claimed disk ring slots: claims={claims} reclaims={reclaims}"
                );
            } else {
                // A layer is read once per visit: every repeat of every disk layer, every
                // published read retired by its upload and none waiting in a slot. The pump
                // queues no read for a layer whose device slot still holds it: the upload of
                // another streamed layer into that slot queues the read it reserved.
                ensure!(
                    claims == (repeats * (4 - host_layers)) as u64
                        && reclaims == claims
                        && released == 0,
                    "disk ring claim/reclaim/release mismatch: host_layers={host_layers} repeats={repeats} claims={claims} reclaims={reclaims} released={released} slots={slot_count}"
                );
            }
            println!(
                "PASS dense_slots host_layers={host_layers} disk_layers={} layers=4 repeats={repeats} slot_bytes={per_layer} claims={claims} reclaims={reclaims} released={released} byte_mismatches=0 product_rows=1,17 product_bits=0 wrong_generation=detected bounds=detected tail_guards=preserved",
                4 - host_layers
            );
        }
        let plan = crate::prefill::DensePlacement::new(
            &[per_layer; 4],
            None,
            2 * per_layer,
            2 * per_layer,
        )?;
        let mut dense = DenseStreaming::new(
            &root,
            &manifest,
            plan,
            &device,
            None,
            None,
            crate::backend::cuda::disk_read::dense_supply_workers(&root, &manifest, None)?.workers,
        )?;
        let layer = dense
            .layers
            .iter()
            .position(|layer| layer.slot.is_some() && layer.host.is_none())
            .context("mixed dense test needs a disk layer")?;
        let supply = dense
            .supply
            .as_ref()
            .context("mixed dense test lost the supply")?;
        for _ in 0..2 {
            let mut cursor = Some(layer);
            supply.pump(&mut cursor, |_| None, |_| false, |_| true);
            let (base, slot) = supply.demand(layer)?;
            let bytes = unsafe { std::slice::from_raw_parts(base, per_layer) };
            ensure!(
                bytes == raw_expected[layer],
                "repeated disk key read different bytes"
            );
            supply.retire(layer, slot, &dense.upload)?;
        }
        ensure!(
            dense.flush_ring_counts()? == (2, 2),
            "repeated disk key did not retire both copies"
        );
        drop(dense);
        println!("PASS dense_repeated_disk_key published=2 retired=2 byte_mismatches=0");

        unsafe extern "C" fn wait_for_gate(user_data: *mut std::ffi::c_void) {
            let gate = unsafe { &*(user_data as *const std::sync::atomic::AtomicU32) };
            while gate.load(std::sync::atomic::Ordering::Acquire) == 0 {
                std::hint::spin_loop();
            }
        }
        {
            let window = (per_layer / 2).min(4 << 20);
            let data_start = manifest
                .entries
                .values()
                .next()
                .context("dense test entries")?
                .data_start;
            let ranges = (0..3usize)
                .map(|layer| {
                    vec![SupplyRange {
                        source_offset: 0,
                        shard: "model.safetensors".into(),
                        offset: data_start + (layer as u64) * (per_layer as u64),
                        len: window as u64,
                    }]
                })
                .collect::<Vec<_>>();
            let source_bytes = vec![window; 3];
            let supply = LayerSupply::spawn(
                1,
                None,
                ranges,
                source_bytes,
                window,
                &root,
                (&device.ctx, device.unified_pool()?, true),
            )?;
            let uploaded = device.upload.clone_htod(&vec![0u8; window])?;
            let gate = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
            unsafe {
                super::super::launch_host_func(
                    &device.upload,
                    wait_for_gate,
                    std::sync::Arc::as_ptr(&gate) as *mut std::ffi::c_void,
                )
                .context("hold dense upload stream")?;
            }
            let chain = |index: usize| (index < 2).then_some(index + 1);
            let mut cursor = Some(0);
            supply.pump(&mut cursor, chain, |_| false, |_| true);
            let (base, slot) = supply.demand(0)?;
            unsafe {
                super::super::copy::htod_async(
                    uploaded.device_ptr(&device.upload).0,
                    std::slice::from_raw_parts(base, window),
                    &device.upload,
                )?;
            }
            supply.retire(0, slot, &device.upload)?;
            supply.pump(&mut cursor, chain, |_| false, |_| true);
            let release = std::sync::Arc::clone(&gate);
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(200));
                release.store(1, std::sync::atomic::Ordering::Release);
            });
            let (next, _) = supply.demand(1)?;
            let overwritten = unsafe { std::slice::from_raw_parts(next, window) };
            ensure!(
                overwritten == &raw_expected[1][..window],
                "reused supply slot did not hold the next layer"
            );
            drop(supply);
            device.upload.synchronize()?;
            let actual = stream.clone_dtoh(&uploaded)?;
            ensure!(
                actual == raw_expected[0][..window].to_vec(),
                "retired supply slot was rewritten before its upload completed"
            );
        }
        println!(
            "PASS dense_reclaim_control held_upload_preserved=true slot_reuse_after_event=true"
        );
        Ok(())
    })();
    std::fs::remove_dir_all(&root)?;
    result
}

#[test]
#[ignore = "requires GPU"]
fn dense_streaming_staging_dequant_cast_and_preloaded_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let stream = &device.stream;
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let root = std::env::temp_dir().join(format!("ff-dense-stage-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    let result = (|| -> Result<()> {
        let entry = |shape: Vec<usize>,
                     bytes: usize,
                     dtype: Dtype,
                     quant: Option<GgmlType>,
                     swap_halves: bool,
                     layer: u32,
                     role: &str| TensorEntry {
            dtype,
            bytes,
            shape,
            shard: "model.safetensors".into(),
            load: true,
            data_start: 0,
            data_offsets: [0, bytes as u64],
            scope: crate::checkpoint::TensorScope::Text,
            layer: Some(layer),
            role: role.into(),
            scale_name: None,
            quant,
            swap_halves,
        };

        // 1) with_f32_cast + passthrough BF16 + shift_source_offset negative control + nonfinite reject
        let elems = 32usize;
        let mut cast_entries = BTreeMap::new();
        let mut order = Vec::new();
        for l in 0..3u32 {
            let cast_name = format!("model.layers.{l}.cast.weight");
            let pass_name = format!("model.layers.{l}.pass.weight");
            cast_entries.insert(
                cast_name.clone(),
                entry(
                    vec![4, 8],
                    elems * 4,
                    Dtype::F32,
                    None,
                    false,
                    l,
                    "cast.weight",
                ),
            );
            cast_entries.insert(
                pass_name.clone(),
                entry(
                    vec![4, 8],
                    elems * 2,
                    Dtype::BF16,
                    None,
                    false,
                    l,
                    "pass.weight",
                ),
            );
            order.push(vec![cast_name, pass_name]);
        }
        let cast_manifest = TensorManifest {
            entries: cast_entries,
            resident_bytes: 0,
        };
        let per_layer_slot = elems * 2 + elems * 2;
        let per_layer_host = elems * 4 + elems * 2;
        let cast_plan = crate::prefill::DensePlacement::with_allocations(
            &[per_layer_slot; 3],
            &[per_layer_slot; 3],
            Some(&[per_layer_host; 3]),
            2 * per_layer_slot,
            3 * per_layer_host,
            0,
            2,
        )?;
        ensure!(
            cast_plan.slots == [Some(0), Some(1), Some(0)] && cast_plan.disk_bytes == 0,
            "expected 3 host layers sharing 2 slots: {cast_plan:?}"
        );
        let mut cast_dense = DenseStreaming::with_f32_cast(
            &root,
            &cast_manifest,
            cast_plan.clone(),
            &device,
            &order,
            |name| name.ends_with(".cast.weight"),
            (None, 1),
        )?;
        let mut f32_inputs = Vec::new();
        let mut bf16_inputs = Vec::new();
        for l in 0..3usize {
            let host = cast_dense
                .host_layer(l)?
                .context("missing cast host layer")?;
            let floats: Vec<f32> = (0..elems)
                .map(|i| {
                    let raw = if i % 7 == 0 && l == 0 {
                        0x3f80_8000u32
                    } else {
                        let v = ((i as f32 - 15.5) * 0.125) + (l as f32) * 1.375;
                        v.to_bits()
                    };
                    f32::from_bits(raw)
                })
                .collect();
            for (i, &val) in floats.iter().enumerate() {
                host[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
            }
            let pass: Vec<u16> = (0..elems)
                .map(|i| 0x3c00u16 + ((i * 11 + l * 43) % 199) as u16)
                .collect();
            let base = elems * 4;
            for (i, &w) in pass.iter().enumerate() {
                host[base + i * 2..base + (i + 1) * 2].copy_from_slice(&w.to_le_bytes());
            }
            f32_inputs.push(floats);
            bf16_inputs.push(pass);
        }
        for l in 0..3usize {
            cast_dense.begin(l, stream)?;
            let cast_ptr = cast_dense.pointer(l, 0, elems * 2)?;
            let pass_ptr = cast_dense.pointer(l, elems * 2, elems * 2)?;
            let mut got_cast = vec![0u16; elems];
            let mut got_pass = vec![0u16; elems];
            unsafe {
                super::super::copy::dtoh_async(&mut got_cast, cast_ptr, stream)?;
                super::super::copy::dtoh_async(&mut got_pass, pass_ptr, stream)?;
            }
            stream.synchronize()?;
            cast_dense.end(l, stream)?;
            let exp_cast: Vec<u16> = f32_inputs[l]
                .iter()
                .map(|&v| bf16::from_f32(v).to_bits())
                .collect();
            ensure!(
                got_cast == exp_cast,
                "F32->BF16 streamed cast bits differ on layer {l}"
            );
            ensure!(
                got_pass == bf16_inputs[l],
                "BF16 passthrough bits differ on layer {l}"
            );
        }
        // Negative control: shift layer 0 cast offset by 4 bytes while slot 0 holds layer 1.
        cast_dense.shift_source_offset(0, "model.layers.0.cast.weight", 4)?;
        cast_dense.begin(0, stream)?;
        let mut shifted_cast = vec![0u16; elems];
        unsafe {
            super::super::copy::dtoh_async(
                &mut shifted_cast,
                cast_dense.pointer(0, 0, elems * 2)?,
                stream,
            )?;
        }
        stream.synchronize()?;
        cast_dense.end(0, stream)?;
        let exp_cast0: Vec<u16> = f32_inputs[0]
            .iter()
            .map(|&v| bf16::from_f32(v).to_bits())
            .collect();
        ensure!(
            shifted_cast != exp_cast0 && shifted_cast[0] == exp_cast0[1],
            "shift_source_offset negative control did not shift layer 0 cast output"
        );
        // Non-finite F32 rejection in unchecked host_layer.
        let mut nan_dense = DenseStreaming::with_f32_cast(
            &root,
            &cast_manifest,
            cast_plan,
            &device,
            &order,
            |name| name.ends_with(".cast.weight"),
            (None, 1),
        )?;
        nan_dense.host_layer(0)?.context("nan host")?[0..4]
            .copy_from_slice(&f32::NAN.to_le_bytes());
        ensure!(
            nan_dense.begin(0, stream).is_err(),
            "non-finite F32 cast input must be rejected"
        );

        // 2) Q4_0 / Q4_0 swap_halves / F16 dequant via DenseStreaming + Q4_0->F32 via QuantKernels
        let mut q_entries = BTreeMap::new();
        let q4_name = "model.layers.0.q4.weight".to_owned();
        let swap_name = "model.layers.0.swap.weight".to_owned();
        let f16_name = "model.layers.0.f16.weight".to_owned();
        let q4_shape = vec![2usize, 64];
        let swap_shape = vec![4usize, 32];
        let f16_shape = vec![2usize, 16];
        q_entries.insert(
            f16_name.clone(),
            entry(
                f16_shape.clone(),
                64,
                Dtype::BF16,
                Some(GgmlType::F16),
                false,
                0,
                "f16.weight",
            ),
        );
        q_entries.insert(
            q4_name.clone(),
            entry(
                q4_shape.clone(),
                72,
                Dtype::BF16,
                Some(GgmlType::Q4_0),
                false,
                0,
                "q4.weight",
            ),
        );
        q_entries.insert(
            swap_name.clone(),
            entry(
                swap_shape.clone(),
                72,
                Dtype::BF16,
                Some(GgmlType::Q4_0),
                true,
                0,
                "swap.weight",
            ),
        );
        for l in 1..3u32 {
            let extra = format!("model.layers.{l}.q4.weight");
            q_entries.insert(
                extra.clone(),
                entry(
                    q4_shape.clone(),
                    72,
                    Dtype::BF16,
                    Some(GgmlType::Q4_0),
                    false,
                    l,
                    "q4.weight",
                ),
            );
        }
        let q_manifest = TensorManifest {
            entries: q_entries,
            resident_bytes: 0,
        };
        let q_order = [
            vec![q4_name.clone(), swap_name.clone(), f16_name.clone()],
            vec!["model.layers.1.q4.weight".to_owned()],
            vec!["model.layers.2.q4.weight".to_owned()],
        ];
        let q_slot_bytes = 2 * (128 + 128 + 32);
        let q_host_bytes = 72 + 72 + 64;
        let q_plan = crate::prefill::DensePlacement::with_allocations(
            &[q_slot_bytes; 3],
            &[q_slot_bytes; 3],
            Some(&[q_host_bytes, 72, 72]),
            2 * q_slot_bytes,
            q_host_bytes + 144,
            0,
            2,
        )?;
        ensure!(
            q_plan.slots == [Some(0), Some(1), Some(0)] && q_plan.disk_bytes == 0,
            "expected quant test 3 host layers across 2 streaming slots: {q_plan:?}"
        );
        let mut q_dense =
            DenseStreaming::new(&root, &q_manifest, q_plan, &device, Some(&q_order), None, 1)?;
        let make_q4_blocks = |blocks: usize, seed: usize| -> (Vec<u8>, Vec<f32>) {
            let scales = [0x3c00u16, 0x3800, 0xbc00, 0x4000];
            let mut raw = vec![0u8; blocks * 18];
            let mut f32_ref = vec![0.0f32; blocks * 32];
            for b in 0..blocks {
                let sb = scales[(b + seed) % scales.len()];
                let d = half::f16::from_bits(sb).to_f32();
                raw[b * 18..b * 18 + 2].copy_from_slice(&sb.to_le_bytes());
                for j in 0..16 {
                    let lo = ((j * 3 + b + seed) % 16) as u8;
                    let hi = ((j * 5 + b * 2 + seed) % 16) as u8;
                    raw[b * 18 + 2 + j] = lo | (hi << 4);
                    f32_ref[b * 32 + j] = f32::from(i16::from(lo) - 8) * d;
                    f32_ref[b * 32 + 16 + j] = f32::from(i16::from(hi) - 8) * d;
                }
            }
            (raw, f32_ref)
        };
        let (q4_raw, q4_f32) = make_q4_blocks(4, 1);
        let (swap_raw, swap_f32) = make_q4_blocks(4, 3);
        let f16_bits: Vec<u16> = (0..32)
            .map(|i| half::f16::from_f32(((i as f32) - 12.0) * 0.25).to_bits())
            .collect();
        {
            let host = q_dense.host_layer(0)?.context("missing quant host layer")?;
            host[..72].copy_from_slice(&q4_raw);
            host[72..144].copy_from_slice(&swap_raw);
            for (i, &bits) in f16_bits.iter().enumerate() {
                host[144 + i * 2..144 + (i + 1) * 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        q_dense.begin(0, stream)?;
        let mut got_q4 = vec![0u16; 128];
        let mut got_swap = vec![0u16; 128];
        let mut got_f16 = vec![0u16; 32];
        unsafe {
            super::super::copy::dtoh_async(&mut got_q4, q_dense.pointer(0, 0, 256)?, stream)?;
            super::super::copy::dtoh_async(&mut got_swap, q_dense.pointer(0, 256, 256)?, stream)?;
            super::super::copy::dtoh_async(&mut got_f16, q_dense.pointer(0, 512, 64)?, stream)?;
        }
        stream.synchronize()?;
        q_dense.end(0, stream)?;
        let word = |v| {
            if device.info.arch.fp16_stored_half() {
                half::f16::from_f32(v).to_bits()
            } else {
                bf16::from_f32(v).to_bits()
            }
        };
        let exp_q4: Vec<u16> = q4_f32.iter().copied().map(word).collect();
        ensure!(got_q4 == exp_q4, "Q4_0 -> BF16 dequant bits differ");
        let mut exp_swap = vec![0u16; 128];
        for row in 0..4usize {
            let dst_row = if row < 2 { row + 2 } else { row - 2 };
            for c in 0..32usize {
                exp_swap[dst_row * 32 + c] = word(swap_f32[row * 32 + c]);
            }
        }
        ensure!(got_swap == exp_swap, "Q4_0 swap_halves dequant bits differ");
        let exp_f16: Vec<u16> = f16_bits
            .iter()
            .map(|&b| word(half::f16::from_bits(b).to_f32()))
            .collect();
        ensure!(got_f16 == exp_f16, "F16 -> BF16 dequant bits differ");

        // Also verify QuantKernels F32 dequant path.
        let quant = QuantKernels::new(&device.ctx)?;
        let dev_src = stream.clone_htod(&q4_raw)?;
        let dev_dst = stream.alloc_zeros::<f32>(128)?;
        quant.dequant(
            stream,
            "q4_f32",
            &entry(
                q4_shape,
                72,
                Dtype::F32,
                Some(GgmlType::Q4_0),
                false,
                0,
                "q4.weight",
            ),
            DequantCopy {
                source: dev_src.device_ptr(stream).0,
                destination: dev_dst.device_ptr(stream).0,
                elements: 128,
                dtype: Dtype::F32,
            },
        )?;
        let got_f32 = stream.clone_dtoh(&dev_dst)?;
        ensure!(
            got_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                == q4_f32.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "Q4_0 -> F32 dequant bits differ"
        );

        // 3) DenseStreaming::new_preloaded
        let pre_bytes = 64usize;
        let pre_plan = crate::prefill::DensePlacement::with_allocations(
            &[pre_bytes; 3],
            &[pre_bytes; 3],
            None,
            2 * pre_bytes,
            3 * pre_bytes,
            0,
            2,
        )?;
        let mut pre = DenseStreaming::new_preloaded(&root, pre_plan, &device, &[pre_bytes; 3])?;
        let p0: Vec<u8> = (0..pre_bytes)
            .map(|i| (i as u8).wrapping_mul(3).wrapping_add(1))
            .collect();
        let p1: Vec<u8> = (0..pre_bytes)
            .map(|i| (i as u8).wrapping_mul(7).wrapping_add(5))
            .collect();
        let p2: Vec<u8> = (0..pre_bytes)
            .map(|i| (i as u8).wrapping_mul(11).wrapping_add(9))
            .collect();
        pre.host_layer(0)?
            .context("pre host 0")?
            .copy_from_slice(&p0);
        pre.host_layer(1)?
            .context("pre host 1")?
            .copy_from_slice(&p1);
        pre.host_layer(2)?
            .context("pre host 2")?
            .copy_from_slice(&p2);
        for (layer, expected) in [(0usize, &p0), (1, &p1), (2, &p2), (0, &p0)] {
            pre.begin(layer, stream)?;
            let mut got = vec![0u8; pre_bytes];
            unsafe {
                super::super::copy::dtoh_async(
                    &mut got,
                    pre.pointer(layer, 0, pre_bytes)?,
                    stream,
                )?;
            }
            stream.synchronize()?;
            pre.end(layer, stream)?;
            ensure!(got == *expected, "new_preloaded layer {layer} bytes differ");
        }
        println!(
            "PASS dense_streaming_staging_dequant_cast_and_preloaded f32_cast=exact q4_bf16=exact q4_swap=exact q4_f32=exact f16_bf16=exact preloaded=exact shift_control=detected nan_control=rejected"
        );
        Ok(())
    })();
    std::fs::remove_dir_all(&root)?;
    result
}

