use super::*;

#[test]
#[ignore = "requires GPU and a dense streaming window"]
fn dense_slots_preserve_native_bytes_across_host_disk_reuse_gpu() -> Result<()> {
    #[cfg(feature = "cuda")]
    use cudarc::cublas::{CudaBlas, Gemm, GemmConfig, sys as bs};
    use std::io::Write;
    let root_dir = TempDir::new("ff-dense-slots")?;
    let root = root_dir.path();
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
            let mut e = test_entry(
                "model.safetensors",
                Dtype::BF16,
                shape.clone(),
                bytes,
                Some(layer),
                &format!("matrix{tensor}.weight"),
            );
            e.data_offsets = [offset as u64, (offset + bytes) as u64];
            entries.insert(name, e);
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
                .flat_map(|i| (0x3c00u16 + ((i * 19 + layer * 173) % 1009) as u16).to_le_bytes())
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
    let mapped = MappedCheckpoint::open(root)?;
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
    let (resident, _) = checkpoint_mapped(&mapped, &device, Some(&manifest), false, |loader| {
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
    let stream = &device.stream;
    let mut outputs = (0..4)
        .map(|_| stream.alloc_zeros::<u8>(per_layer))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    #[cfg(feature = "cuda")]
    let blas = CudaBlas::new(stream.clone())?;
    let (n, k) = (shapes[1][0], shapes[1][1]);
    #[cfg(feature = "rocm")]
    let blas = {
        let blas = crate::backend::gpu::ops::blas::Blas::new(stream.clone())?;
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
        let w =
            unsafe { weights.transmute::<T>(weights.len() / 2) }.context("dense matrix extent")?;
        let x = unsafe { input.transmute::<T>(input.len()) }.context("dense input extent")?;
        let mut y = unsafe { output.transmute_mut::<T>(18 * n) }.context("dense product extent")?;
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
            crate::backend::gpu::contracts::Tensor::new(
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
                crate::backend::gpu::contracts::Tensor::new(
                    input_ptr + (start * k * size_of::<bf16>()) as u64,
                    [rows as u32, k as u32],
                    [k as u64, 1],
                    (rows * k * size_of::<bf16>()) as u64,
                )?
            };
            let mut y = crate::backend::gpu::contracts::TensorMut(unsafe {
                crate::backend::gpu::contracts::Tensor::new(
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
            crate::backend::gpu::copy::dtod_raw(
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
        root,
        &manifest,
        crate::generate::prefill::DensePlacement::new(
            &[per_layer; 4],
            None,
            2 * per_layer,
            3 * per_layer,
        )?,
        &device,
        None,
        Some(2),
        crate::backend::gpu::weights::disk_read::dense_supply_workers(root, &manifest, None)?
            .workers,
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
        control.contains("layer 3 holds") && control.contains("while its device slot is loaded"),
        "the pump without the skip did not meet the loaded-layer check: {control}"
    );
    println!("PASS dense_slots_loaded_control");
    // Nine visits at a declared count of nine are three requests of three through one
    // supply, the lifetime of a resident session.
    for (host_layers, repeats) in [(0, 3), (3, 9), (4, 3)] {
        let plan = crate::generate::prefill::DensePlacement::new(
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
            root,
            &manifest,
            plan,
            &device,
            None,
            Some(repeats),
            crate::backend::gpu::weights::disk_read::dense_supply_workers(root, &manifest, None)?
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
                    crate::backend::gpu::copy::dtod_raw(target, source, per_layer, stream)?;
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
    let plan = crate::generate::prefill::DensePlacement::new(
        &[per_layer; 4],
        None,
        2 * per_layer,
        2 * per_layer,
    )?;
    let mut dense = DenseStreaming::new(
        root,
        &manifest,
        plan,
        &device,
        None,
        None,
        crate::backend::gpu::weights::disk_read::dense_supply_workers(root, &manifest, None)?
            .workers,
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
            (1, false),
            None,
            ranges,
            source_bytes,
            window,
            root,
            (&device, device.unified_pool()?, true),
        )?;
        let uploaded = device.upload.clone_htod(&vec![0u8; window])?;
        let gate = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        unsafe {
            crate::backend::gpu::launch_host_func(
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
            crate::backend::gpu::copy::htod_async(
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
        let actual = device.upload.clone_dtoh(&uploaded)?;
        ensure!(
            actual == raw_expected[0][..window].to_vec(),
            "retired supply slot was rewritten before its upload completed"
        );
    }
    println!("PASS dense_reclaim_control held_upload_preserved=true slot_reuse_after_event=true");
    Ok(())
}

#[test]
#[ignore = "requires GPU"]
fn dense_streaming_staging_dequant_cast_and_preloaded_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let stream = &device.stream;
    let root_dir = TempDir::new("ff-dense-stage")?;
    let root = root_dir.path();
    let entry = |shape: Vec<usize>,
                 bytes: usize,
                 dtype: Dtype,
                 quant: Option<GgmlType>,
                 swap_halves: bool,
                 layer: u32,
                 role: &str| {
        let mut e = test_entry("model.safetensors", dtype, shape, bytes, Some(layer), role);
        e.quant = quant;
        e.swap_halves = swap_halves;
        e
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
    let cast_plan = crate::generate::prefill::DensePlacement::with_allocations(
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
        root,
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
            crate::backend::gpu::copy::dtoh_async(&mut got_cast, cast_ptr, stream)?;
            crate::backend::gpu::copy::dtoh_async(&mut got_pass, pass_ptr, stream)?;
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
        crate::backend::gpu::copy::dtoh_async(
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
        root,
        &cast_manifest,
        cast_plan,
        &device,
        &order,
        |name| name.ends_with(".cast.weight"),
        (None, 1),
    )?;
    nan_dense.host_layer(0)?.context("nan host")?[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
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
    let q_plan = crate::generate::prefill::DensePlacement::with_allocations(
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
        DenseStreaming::new(root, &q_manifest, q_plan, &device, Some(&q_order), None, 1)?;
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
        crate::backend::gpu::copy::dtoh_async(&mut got_q4, q_dense.pointer(0, 0, 256)?, stream)?;
        crate::backend::gpu::copy::dtoh_async(
            &mut got_swap,
            q_dense.pointer(0, 256, 256)?,
            stream,
        )?;
        crate::backend::gpu::copy::dtoh_async(&mut got_f16, q_dense.pointer(0, 512, 64)?, stream)?;
    }
    stream.synchronize()?;
    q_dense.end(0, stream)?;
    let fp16 = device.info.arch.fp16_stored_half();
    let word = |v| physical_half_word(fp16, v);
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
    let pre_plan = crate::generate::prefill::DensePlacement::with_allocations(
        &[pre_bytes; 3],
        &[pre_bytes; 3],
        None,
        2 * pre_bytes,
        3 * pre_bytes,
        0,
        2,
    )?;
    let mut pre = DenseStreaming::new_preloaded(root, pre_plan, &device, &[pre_bytes; 3])?;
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
            crate::backend::gpu::copy::dtoh_async(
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
}

/// Pass of [`dense_streaming_in_place_slot_lifetime_gpu`]: layer 0 holds its supply slot while
/// every other layer begins and ends once.
#[cfg(feature = "cuda")]
fn hold_in_place_slot_while_others_begin(
    dense: &mut DenseStreaming,
    shard: &[u8],
    (layers, bytes): (usize, usize),
    stream: &Arc<CudaStream>,
) -> Result<()> {
    // SAFETY: a slot holds `bytes` initialized bytes from its layer's `begin_in_place` to its `end_in_place`.
    let slot = |at: u64| unsafe { std::slice::from_raw_parts(at as *const u8, bytes) };
    let held = dense.begin_in_place(0)?;
    ensure!(
        slot(held) == &shard[..bytes],
        "in-place hold: the slot of layer 0 differs from its bytes on disk"
    );
    ensure!(dense.begin_in_place(0).is_err(), "layer 0 began twice");
    for layer in 1..layers {
        let other = dense.begin_in_place(layer)?;
        ensure!(
            other != held,
            "in-place hold: layer {layer} begins at {other:#x}, the supply slot layer 0 holds"
        );
        ensure!(
            slot(other) == &shard[layer * bytes..(layer + 1) * bytes],
            "in-place bytes: the slot of layer {layer} differs from its bytes on disk"
        );
        ensure!(
            slot(held) == &shard[..bytes],
            "in-place hold: the slot of layer 0 changed while layer {layer} began"
        );
        dense.end_in_place(layer, stream)?;
        ensure!(
            dense.end_in_place(layer, stream).is_err(),
            "layer {layer} ended twice"
        );
    }
    dense.end_in_place(0, stream)?;
    ensure!(
        dense.end_in_place(0, stream).is_err(),
        "layer 0 ended twice"
    );
    Ok(())
}

/// `DenseStreaming::new_in_place` on native BF16 disk layers. On a unified pool each layer holds
/// its supply slot from `begin_in_place` to `end_in_place`: the address holds the layer's bytes
/// and no other layer begins on that slot; the tier allocates no device slot, staging copy or
/// registration. Control: with the slot freed at `begin`, the same pass fails at one of its slot
/// checks. On discrete devices no layer reads in place and the tier streams through two registered
/// device slots.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn dense_streaming_in_place_slot_lifetime_gpu() -> Result<()> {
    use crate::format::checkpoint::TensorEntry;
    use crate::format::checkpoint::TensorManifest;
    use crate::format::checkpoint::TensorScope;
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let unified = device.unified_pool()?;
    let stream = &device.stream;
    let fp16 = device.info.arch.fp16_stored_half();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let root =
        std::env::temp_dir().join(format!("ff-in-place-slot-{}-{nanos}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    let result = (|| -> Result<()> {
        let layers = 6usize;
        // `[1024, 1024]` BF16: 2 MiB a layer, one huge page.
        let (rows, cols) = (1024usize, 1024usize);
        let bytes = rows * cols * 2;
        let mut shard = Vec::with_capacity(layers * bytes);
        let mut expected = Vec::with_capacity(layers);
        let mut entries = BTreeMap::new();
        for layer in 0..layers {
            let mut words = Vec::with_capacity(rows * cols);
            for index in 0..rows * cols {
                // Periods 13 and 509 share no factor with the 1024-element row.
                let value =
                    bf16::from_f32((((index * 13 + layer * 7919) % 509) as f32 - 254.0) / 512.0);
                let word = if fp16 {
                    half::f16::from_f32(value.to_f32()).to_bits()
                } else {
                    value.to_bits()
                };
                shard.extend_from_slice(&value.to_bits().to_le_bytes());
                words.push(word);
            }
            let name = format!("model.layers.{layer}.self_attn.q_proj.weight");
            entries.insert(
                name,
                TensorEntry {
                    dtype: Dtype::BF16,
                    shape: vec![rows, cols],
                    shard: "layers.bin".into(),
                    bytes,
                    load: true,
                    data_start: 0,
                    data_offsets: [(layer * bytes) as u64, ((layer + 1) * bytes) as u64],
                    scope: TensorScope::Text,
                    layer: Some(layer as u32),
                    role: "self_attn.q_proj.weight".into(),
                    scale_name: None,
                    quant: None,
                    swap_halves: false,
                },
            );
            expected.push(words);
        }
        std::fs::write(root.join("layers.bin"), &shard)?;
        let manifest = TensorManifest {
            entries,
            resident_bytes: 0,
        };
        // A device budget of two layer slots streams every layer.
        let plan = crate::generate::prefill::DensePlacement::with_allocations(
            &vec![bytes; layers],
            &vec![bytes; layers],
            None,
            2 * bytes,
            0,
            0,
            2,
        )?;
        // One visit: the hold pass reads each layer once.
        let mut dense =
            DenseStreaming::new_in_place(&root, &manifest, plan.clone(), &device, Some(1), 2)?;
        let in_place = dense.in_place_layers().len();
        ensure!(
            in_place == if unified { layers } else { 0 },
            "unified_pool={unified}: {in_place} of {layers} layers read in place"
        );
        let mut control = "not_run";
        if unified {
            ensure!(
                dense.slots.is_empty(),
                "an in-place tier allocated {} device slots",
                dense.slots.len()
            );
            ensure!(
                dense.staging_device_bytes == 0 && dense.staging_htod_bytes == 0,
                "an in-place tier staged {} device bytes with {} H2D bytes",
                dense.staging_device_bytes,
                dense.staging_htod_bytes
            );
            ensure!(
                dense.supply_registered_slots() == 0,
                "an in-place tier registered {} supply slots",
                dense.supply_registered_slots()
            );
            ensure!(
                dense.pointer(0, 0, bytes).is_err()
                    && dense.begin(0, stream).is_err()
                    && dense.end(0, stream).is_err(),
                "a layer that reads in place took a device slot call"
            );
            hold_in_place_slot_while_others_begin(&mut dense, &shard, (layers, bytes), stream)?;
            let (published, retired) = dense.flush_ring_counts()?;
            ensure!(
                (published, retired) == (layers as u64, layers as u64),
                "one visit published {published} and retired {retired} slots over {layers} layers"
            );
            let mut control_tier =
                DenseStreaming::new_in_place(&root, &manifest, plan.clone(), &device, Some(1), 2)?;
            IN_PLACE_SLOT_FREES_AT_BEGIN.store(true, std::sync::atomic::Ordering::SeqCst);
            let outcome = hold_in_place_slot_while_others_begin(
                &mut control_tier,
                &shard,
                (layers, bytes),
                stream,
            );
            IN_PLACE_SLOT_FREES_AT_BEGIN.store(false, std::sync::atomic::Ordering::SeqCst);
            // Every check of the pass names its finding; which one meets the freed slot depends on
            // when the next read lands.
            let error =
                outcome.expect_err("control: the pass held with the supply slot freed at begin");
            let found = format!("{error:#}");
            ensure!(
                found.starts_with("in-place "),
                "control failed outside the slot checks: {found}"
            );
            println!("DENSE_IN_PLACE_SLOT_LIFETIME_CONTROL slot_freed_at_begin error={found:?}");
            drop(control_tier);
            // Planted nonfinite BF16 weight (0x7fc0 NaN) in layer 0 must be rejected at first visit.
            let mut poisoned = shard.clone();
            poisoned[0] = 0xc0;
            poisoned[1] = 0x7f;
            std::fs::write(root.join("layers.bin"), &poisoned)?;
            let mut nan_tier =
                DenseStreaming::new_in_place(&root, &manifest, plan.clone(), &device, Some(1), 2)?;
            let nan_err = nan_tier
                .begin_in_place(0)
                .expect_err("planted NaN weight was not rejected on the in-place path");
            println!(
                "DENSE_IN_PLACE_NAN_CONTROL error={:?}",
                format!("{nan_err:#}")
            );
            drop(nan_tier);
            // Planted nonfinite F32 scale (NaN) in layer 0 must also be rejected at first visit.
            let mut f32_entries = manifest.entries.clone();
            let first_entry = f32_entries
                .get_mut("model.layers.0.self_attn.q_proj.weight")
                .context("layer 0 entry missing")?;
            first_entry.dtype = Dtype::F32;
            first_entry.shape = vec![rows, cols / 2];
            let f32_manifest = TensorManifest {
                entries: f32_entries,
                resident_bytes: 0,
            };
            let mut f32_poisoned = shard.clone();
            f32_poisoned[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
            std::fs::write(root.join("layers.bin"), &f32_poisoned)?;
            let mut f32_nan_tier = DenseStreaming::new_in_place(
                &root,
                &f32_manifest,
                plan.clone(),
                &device,
                Some(1),
                2,
            )?;
            let f32_err = f32_nan_tier
                .begin_in_place(0)
                .expect_err("planted F32 scale NaN was not rejected on the in-place path");
            println!(
                "DENSE_IN_PLACE_F32_SCALE_NAN_CONTROL error={:?}",
                format!("{f32_err:#}")
            );
            drop(f32_nan_tier);
            control = "failed_as_required";
        } else {
            ensure!(
                dense.slots.len() == 2 && dense.supply_registered_slots() == 2,
                "a discrete in-place tier holds {} device slots and {} registered slots",
                dense.slots.len(),
                dense.supply_registered_slots()
            );
            ensure!(
                dense.begin_in_place(0).is_err(),
                "a discrete device read a layer in place"
            );
            for (layer, expected) in expected.iter().enumerate() {
                dense.begin(layer, stream)?;
                let mut got = vec![0u16; rows * cols];
                let at = dense.pointer(layer, 0, bytes)?;
                // SAFETY: the device slot holds the layer's bytes until the `end` below.
                unsafe {
                    crate::backend::gpu::copy::dtoh_async(&mut got, at, stream)?;
                }
                stream.synchronize()?;
                dense.end(layer, stream)?;
                ensure!(
                    got == *expected,
                    "device slot: layer {layer} differs from its bytes on disk"
                );
            }
        }
        println!(
            "DENSE_IN_PLACE_SLOT_LIFETIME unified_pool={unified} in_place_layers={in_place} device_slots={} registered={} control={control} PASS",
            dense.slots.len(),
            dense.supply_registered_slots()
        );
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&root);
    result
}

/// The conditioner's five BF16 linear projections, each at two row counts, with the same weight
/// bytes at a device address and at a dense streaming slot: a zero-copy supply slot on a unified
/// pool, a device slot on a discrete device. Both addresses run one bound plan, a one-hot input
/// returns the weight column bits at both, and a dense input returns bitwise equal outputs.
/// Control: one negated weight element at the device address changes its output and leaves the
/// slot's output unchanged; on a unified pool the element written into the held slot reproduces
/// the changed output bit for bit.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn dense_streaming_linear_two_addresses_gpu() -> Result<()> {
    use crate::backend::gpu::contracts::Tensor;
    use crate::backend::gpu::contracts::TensorMut;
    use crate::backend::gpu::ops::linear::LinearWeightRef;
    use crate::format::checkpoint::TensorEntry;
    use crate::format::checkpoint::TensorManifest;
    use crate::format::checkpoint::TensorScope;
    use crate::plan::op_contract::ExecutionPhase;
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let unified = device.unified_pool()?;
    let stream = &device.stream;
    let fp16 = device.info.arch.fp16_stored_half();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let root = std::env::temp_dir().join(format!(
        "ff-linear-two-addresses-{}-{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(root.join("runtime"))?;
    let result = (|| -> Result<()> {
        // The text encoder's projections `[output, input]`: hidden 5120, q 64 x 128, kv 8 x 128,
        // ffn 25600, from its config.
        let projections = [
            (8192usize, 5120usize),
            (1024, 5120),
            (5120, 8192),
            (51200, 5120),
            (5120, 25600),
        ];
        // A bandwidth-bound and a frame-scale row count; a plan is bound per row count.
        let row_counts = [16usize, 4103];
        let stored = |value: bf16| {
            if fp16 {
                half::f16::from_f32(value.to_f32()).to_bits()
            } else {
                value.to_bits()
            }
        };
        let roles = [
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.down_proj.weight",
        ];
        let mut shard = Vec::new();
        let mut values = Vec::new();
        let mut entries = BTreeMap::new();
        let mut offset = 0usize;
        for (layer, (&(n, k), role)) in projections.iter().zip(roles).enumerate() {
            // Periods 13 and 509 share no factor with a 5120-, 8192- or 25600-element row.
            let words: Vec<bf16> = (0..n * k)
                .map(|i| {
                    bf16::from_f32(
                        (((i / k * 7919 + i % k * 13 + layer * 104729) % 509) as f32 - 254.0)
                            / 512.0,
                    )
                })
                .collect();
            for word in &words {
                shard.extend_from_slice(&word.to_bits().to_le_bytes());
            }
            entries.insert(
                format!("model.layers.{layer}.{role}"),
                TensorEntry {
                    dtype: Dtype::BF16,
                    shape: vec![n, k],
                    shard: "layers.bin".into(),
                    bytes: n * k * 2,
                    load: true,
                    data_start: 0,
                    data_offsets: [offset as u64, (offset + n * k * 2) as u64],
                    scope: TensorScope::Text,
                    layer: Some(layer as u32),
                    role: role.into(),
                    scale_name: None,
                    quant: None,
                    swap_halves: false,
                },
            );
            offset += n * k * 2;
            values.push(words);
        }
        std::fs::write(root.join("layers.bin"), &shard)?;
        drop(shard);
        let manifest = TensorManifest {
            entries,
            resident_bytes: 0,
        };
        let sizes: Vec<_> = projections.iter().map(|&(n, k)| n * k * 2).collect();
        // Every layer streams through one of two slots of the largest layer's size.
        let plan = crate::generate::prefill::DensePlacement {
            slots: (0..sizes.len()).map(|layer| Some(layer % 2)).collect(),
            host: vec![false; sizes.len()],
            slot_bytes: *sizes.iter().max().context("no projection")?,
            resident_bytes: 0,
            host_bytes: 0,
            disk_bytes: sizes.iter().sum(),
        };
        // One visit of every layer for each row count, in layer order.
        let mut dense = DenseStreaming::new_in_place(
            &root,
            &manifest,
            plan,
            &device,
            Some(row_counts.len()),
            2,
        )?;
        let in_place = dense.in_place_layers().len();
        ensure!(
            in_place == if unified { sizes.len() } else { 0 },
            "unified_pool={unified}: {in_place} of {} layers read in place",
            sizes.len()
        );
        let ops = crate::backend::gpu::ops::common::Ops::new(&device.ctx)?;
        let blas = crate::backend::gpu::ops::blas::Blas::new(
            &device,
            &ops,
            &root.join("runtime"),
            std::rc::Rc::new(crate::backend::gpu::calibrate::closure::Closure::new(
                false,
                "linear two-address gate".into(),
            )),
        )?;
        // The address of layer `layer`'s streamed bytes for one visit, and its release.
        let begin = |dense: &mut DenseStreaming, layer: usize| -> Result<u64> {
            if unified {
                dense.begin_in_place(layer)
            } else {
                dense.begin(layer, stream)?;
                dense.pointer(layer, 0, sizes[layer])
            }
        };
        let end = |dense: &mut DenseStreaming, layer: usize| -> Result<()> {
            if unified {
                dense.end_in_place(layer, stream)
            } else {
                dense.end(layer, stream)
            }
        };
        // The BF16 linear `x [rows, k] x weight[n, k]^T` at address `at`, as output bits.
        let run = |at: u64,
                   (rows, n, k): (usize, usize, usize),
                   x: &CudaSlice<bf16>|
         -> Result<Vec<u16>> {
            let y = stream.alloc_zeros::<bf16>(rows * n)?;
            // SAFETY: `at` holds `[n, k]` weights row-major; `x` and `y` hold `[rows, k]` and
            // `[rows, n]`, each contiguous.
            let (weight, input, mut output) = unsafe {
                (
                    Tensor::new(at, [n as u32, k as u32], [k as u64, 1], (n * k * 2) as u64)?,
                    Tensor::new(
                        x.device_ptr(stream).0,
                        [rows as u32, k as u32],
                        [k as u64, 1],
                        (rows * k * 2) as u64,
                    )?,
                    TensorMut::new(
                        y.device_ptr(stream).0,
                        [rows as u32, n as u32],
                        [n as u64, 1],
                        (rows * n * 2) as u64,
                    )?,
                )
            };
            blas.linear_typed(
                ExecutionPhase::Prefill,
                LinearWeightRef::Bf16(weight),
                input,
                &mut output,
            )?;
            Ok(stream
                .clone_dtoh(&y)?
                .iter()
                .map(|value| value.to_bits())
                .collect())
        };
        let mut cases = 0usize;
        for &rows in &row_counts {
            for (layer, &(n, k)) in projections.iter().enumerate() {
                let shape = (rows, n, k);
                blas.prepare_fixed(rows as u32, n as u32, k as u32)?;
                let receipt = blas.bound_plan_receipt()?;
                // Row `r` carries its one input at `(r * 17 + 13) % k`.
                let columns: Vec<usize> = (0..rows).map(|r| (r * 17 + 13) % k).collect();
                let one: Vec<bf16> = (0..rows * k)
                    .map(|i| {
                        bf16::from_bits(stored(if i % k == columns[i / k] {
                            bf16::ONE
                        } else {
                            bf16::ZERO
                        }))
                    })
                    .collect();
                // Periods 37 and 13 over 251 share no factor with a projection row.
                let dense_input: Vec<bf16> = (0..rows * k)
                    .map(|i| {
                        bf16::from_bits(stored(bf16::from_f32(
                            (((i / k * 37 + i % k * 13) % 251) as f32 - 125.0) / 512.0,
                        )))
                    })
                    .collect();
                let one = stream.clone_htod(&one)?;
                let dense_input = stream.clone_htod(&dense_input)?;
                let copy_words: Vec<bf16> = values[layer]
                    .iter()
                    .map(|&v| bf16::from_bits(stored(v)))
                    .collect();
                let mut device_copy = stream.clone_htod(&copy_words)?;
                let at_device = device_copy.device_ptr(stream).0;
                let at_slot = begin(&mut dense, layer)?;
                let column: Vec<u16> = (0..rows * n)
                    .map(|i| stored(values[layer][(i % n) * k + columns[i / n]]))
                    .collect();
                ensure!(
                    run(at_device, shape, &one)? == column,
                    "rows={rows} [{n},{k}]: the one-hot output at the device address is not the weight column"
                );
                ensure!(
                    run(at_slot, shape, &one)? == column,
                    "rows={rows} [{n},{k}]: the one-hot output at the streaming slot is not the weight column"
                );
                let from_device = run(at_device, shape, &dense_input)?;
                let from_slot = run(at_slot, shape, &dense_input)?;
                ensure!(
                    blas.bound_plan_receipt()? == receipt,
                    "rows={rows} [{n},{k}]: the bound plans changed between the two addresses"
                );
                let differences = from_device
                    .iter()
                    .zip(&from_slot)
                    .filter(|(a, b)| a != b)
                    .count();
                ensure!(
                    differences == 0,
                    "DEFECT rows={rows} [{n},{k}]: {differences} of {} output elements differ between the device address and the streaming slot",
                    from_device.len()
                );
                // Control: one negated weight element at the device address changes its output and
                // leaves the slot's output unchanged; written into the held slot it reproduces the change.
                let element = columns[0];
                let negated = stored(-values[layer][element]);
                stream.memcpy_htod(
                    &[bf16::from_bits(negated)],
                    &mut device_copy.slice_mut(element..element + 1),
                )?;
                let changed_device = run(at_device, shape, &dense_input)?;
                ensure!(
                    changed_device != from_device,
                    "rows={rows} [{n},{k}]: control, a negated weight at the device address left its output unchanged"
                );
                ensure!(
                    run(at_slot, shape, &dense_input)? == from_slot,
                    "rows={rows} [{n},{k}]: control, the slot's output followed the device copy's change"
                );
                if unified {
                    // SAFETY: the slot holds this layer's bytes until the `end` below.
                    unsafe {
                        ((at_slot as *mut u8).add(2 * element) as *mut u16).write_unaligned(negated)
                    };
                    ensure!(
                        run(at_slot, shape, &dense_input)? == changed_device,
                        "rows={rows} [{n},{k}]: the element written into the held slot did not reproduce the device output"
                    );
                }
                end(&mut dense, layer)?;
                let plan = receipt["lt"]
                    .as_array()
                    .and_then(|plans| {
                        plans
                            .iter()
                            .find(|p| p["rows"] == rows && p["output"] == n && p["input"] == k)
                    })
                    .context("no bound plan")?;
                println!(
                    "DENSE_LINEAR_TWO_ADDRESSES rows={rows} weight=[{n},{k}] slot={} algo_id={} tile={} split_k={} one_hot={} bit_differences=0 control=PASS",
                    if unified { "zero_copy" } else { "device" },
                    plan["id"],
                    plan["tile"],
                    plan["split_k"],
                    column.len()
                );
                cases += 1;
            }
        }
        println!(
            "DENSE_LINEAR_TWO_ADDRESSES_SUMMARY unified_pool={unified} in_place_layers={in_place} cases={cases} PASS"
        );
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&root);
    result
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn dense_one_visit_disk_nan_rejected_at_prefetch_gpu() -> Result<()> {
    use std::io::Write;
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let device = Device::new(0)?;
    let run_case = |plant_nan: bool| -> Result<()> {
        let root_dir = TempDir::new("ff-dense-one-visit-nan")?;
        let root = root_dir.path();
        let shape = vec![64usize, 64usize];
        let bytes = shape.iter().product::<usize>() * 2;
        let mut header = serde_json::Map::new();
        let mut entries = BTreeMap::new();
        let mut offset = 0usize;
        for layer in 0..3u32 {
            let name = format!("model.layers.{layer}.q_proj.weight");
            header.insert(
                name.clone(),
                serde_json::json!({"dtype":"BF16", "shape":shape, "data_offsets":[offset, offset + bytes]}),
            );
            let mut e = test_entry(
                "model.safetensors",
                Dtype::BF16,
                shape.clone(),
                bytes,
                Some(layer),
                "q_proj.weight",
            );
            e.data_offsets = [offset as u64, (offset + bytes) as u64];
            entries.insert(name, e);
            offset += bytes;
        }
        let mut header = serde_json::to_vec(&header)?;
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        for entry in entries.values_mut() {
            entry.data_start = 8 + header.len() as u64;
        }
        let mut file = std::fs::File::create(root.join("model.safetensors"))?;
        file.write_all(&(header.len() as u64).to_le_bytes())?;
        file.write_all(&header)?;
        for layer in 0..3u32 {
            let raw: Vec<u8> = (0..bytes / 2)
                .flat_map(|i| {
                    let bits = if plant_nan && layer == 2 && i == 17 {
                        0x7fc0u16
                    } else {
                        0x3f80u16
                    };
                    bits.to_le_bytes()
                })
                .collect();
            file.write_all(&raw)?;
        }
        file.sync_all()?;
        drop(file);
        let weight_map: BTreeMap<String, String> = entries
            .keys()
            .map(|name| (name.clone(), "model.safetensors".to_owned()))
            .collect();
        std::fs::write(
            root.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({"weight_map": weight_map}))?,
        )?;
        let manifest = TensorManifest {
            entries,
            resident_bytes: 0,
        };
        let mapped = MappedCheckpoint::open(root)?;
        let plan = crate::generate::prefill::DensePlacement {
            slots: vec![Some(0), Some(1), Some(0)],
            host: vec![false; 3],
            resident_bytes: 0,
            host_bytes: 0,
            slot_bytes: bytes,
            disk_bytes: 3 * bytes,
        };
        let mut dense = DenseStreaming::new(root, &manifest, plan, &device, None, Some(1), 2)?;
        checkpoint_mapped(&mapped, &device, Some(&manifest), false, |loader| {
            for (name, entry) in &manifest.entries {
                let layer = entry.layer.context("test layer missing")? as usize;
                dense.defer(loader, name, entry, layer, 0)?;
            }
            Ok(())
        })?;
        dense.prime()?;
        dense.begin(0, &device.stream)?;
        dense.end(0, &device.stream)?;
        dense.begin(1, &device.stream)?;
        if !plant_nan {
            dense.end(1, &device.stream)?;
            dense.begin(2, &device.stream)?;
            dense.end(2, &device.stream)?;
            return Ok(());
        }
        let err = dense
            .end(1, &device.stream)
            .expect_err("expected planted BF16 NaN in layer 2 to fail at prefetch");
        let msg = format!("{err:#}");
        println!("DENSE_ONE_VISIT_NAN_CONTROL clean=ok msg={msg}");
        ensure!(
            msg.contains("model.layers.2.q_proj.weight") && msg.contains("nonfinite"),
            "unexpected error message: {msg}"
        );
        Ok(())
    };
    run_case(false)?;
    run_case(true)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted, FF_MAGI2_TEXT_ENCODER, FF_MAGI2_TEXT_REF_BITS"]
fn magi2_text_one_shot_forced_workers_1_and_2_cold_gpu() -> Result<()> {
    use crate::backend::gpu::weights::disk_read::{
        dense_supply_workers, forget_reader_calibration, plant_reader_calibration,
    };
    crate::test_support::gpu_window("GPU window not acknowledged")?;
    let encoder = std::path::PathBuf::from(
        std::env::var("FF_MAGI2_TEXT_ENCODER").context("FF_MAGI2_TEXT_ENCODER not set")?,
    );
    let ref_path = std::path::PathBuf::from(
        std::env::var("FF_MAGI2_TEXT_REF_BITS").context("FF_MAGI2_TEXT_REF_BITS not set")?,
    );
    let prompt = std::env::var("FF_MAGI2_TEXT_PROMPT").unwrap_or_else(|_| {
        "固定镜头，白桌上一颗红色木球从左向右滚动，撞上蓝色木块，木块倒下，听到一次清脆的碰撞声。背景安静。"
            .to_string()
    });
    let expected = std::fs::read(&ref_path)?;
    let spec = crate::model_spec::ModelSpec::read(&encoder)?;
    let manifest = crate::format::checkpoint::MappedCheckpoint::open(&encoder)?
        .manifest(&spec, crate::format::checkpoint::LoadPolicy::TextOnly)?;
    for (forced, rates) in [
        (1usize, [4.0e9, 1.0e9, 1.0e9, 1.0e9]),
        (2usize, [1.0e9, 4.0e9, 1.0e9, 1.0e9]),
    ] {
        let rt = crate::test_support::TempDir::new(&format!("magi2-text-w{forced}"))?;
        forget_reader_calibration(&encoder)?;
        let t0 = std::time::Instant::now();
        // Run the real uncached probe inside the cold timer, then pin only the selected worker count.
        let _ = dense_supply_workers(&encoder, &manifest, Some(rt.path()))?;
        forget_reader_calibration(&encoder)?;
        let planted = plant_reader_calibration(rt.path(), &encoder, rates)?;
        ensure!(
            planted == forced,
            "planted workers {planted} != forced {forced}"
        );
        let (_, _, suffix) = crate::models::magi2::encode_text_with_refs(
            &encoder,
            &prompt,
            &[],
            crate::RunOptions {
                device: 0,
                runtime_dir: rt.path().to_path_buf(),
                verbose: true,
            },
        )?;
        let cold_s = t0.elapsed().as_secs_f64();
        let raw_bytes: Vec<u8> = suffix
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect();
        ensure!(
            expected.len() == raw_bytes.len(),
            "ref length {} != candidate {}",
            expected.len(),
            raw_bytes.len()
        );
        let bit_diffs = expected
            .as_chunks::<2>()
            .0
            .iter()
            .zip(raw_bytes.as_chunks::<2>().0.iter())
            .filter(|(e, c)| e != c)
            .count();
        println!(
            "MAGI2_TEXT_FORCED_WORKERS workers={forced} cold_s={cold_s:.3} bit_diffs={bit_diffs}"
        );
        ensure!(
            bit_diffs == 0,
            "forced workers={forced} had {bit_diffs} BF16 diffs"
        );
        ensure!(
            cold_s <= 15.0,
            "forced workers={forced} cold encode {cold_s:.3}s > 15.0s"
        );
    }
    Ok(())
}
