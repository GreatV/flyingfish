use super::*;

/// The video VAE weights read and narrowed beside the DiT compute: a pageable arena of
/// runtime-form windows plus the fill thread that produces it. No H2D happens before the
/// DiT drops; `video_weight_load` joins the thread before its first byte leaves the arena.
pub(in crate::backend::gpu::models::minimax_h3) struct VaeHoist {
    pub(super) arena: Vec<u8>,
    pub(super) windows: std::collections::BTreeMap<String, (usize, usize)>,
    fill: Option<super::super::PendingFill>,
}

impl VaeHoist {
    pub(in crate::backend::gpu::models::minimax_h3) fn arena_bytes(&self) -> usize {
        self.arena.len()
    }

    /// Joins the fill; a failed read propagates the reader's error text.
    fn join(&mut self) -> Result<()> {
        if let Some(fill) = self.fill.as_mut() {
            fill.join_fill()?;
            self.fill = None;
        }
        Ok(())
    }
}

impl Drop for VaeHoist {
    fn drop(&mut self) {
        self.join().ok();
    }
}

/// Validates one hoisted pinned window (the loader's finite checks) and copies it into the
/// dense pinned tier.
fn hoisted_pinned_window(
    arch: &crate::backend::setup::DeviceArchitecture,
    name: &str,
    entry: &TensorEntry,
    hoisted: &[u8],
    pinned: &mut [u8],
) -> Result<()> {
    super::super::resident_raw_finite(name, entry, decoder_cast(arch, name), hoisted)?;
    ensure!(
        pinned.len() == hoisted.len(),
        "video hoist pinned window for {name}"
    );
    pinned.copy_from_slice(hoisted);
    Ok(())
}

/// Hoist admission against remaining spendable host budget (`host_reserve` already deducted):
/// the arena stays live while decode sizes its pinned tier, so both must fit in `host_remaining`.
pub(in crate::backend::gpu::models::minimax_h3) fn hoist_fits(
    host_remaining: usize,
    total: usize,
) -> Result<bool> {
    Ok(host_remaining
        >= total
            .checked_mul(2)
            .context("video hoist admission overflow")?)
}

/// Reads and narrows every video VAE decoder tensor into a pageable arena on a background
/// fill thread when the DiT has no disk tier (`!disk_tier`) and `budget.host_remaining` holds
/// both the arena and the decoder's pinned tier. Charges `arena_bytes` to `budget`.
pub(in crate::backend::gpu::models::minimax_h3) fn hoist_video_vae(
    model: &Path,
    disk_tier: bool,
    arch: &crate::backend::setup::DeviceArchitecture,
    budget: &mut super::super::H3Budget,
) -> Result<Option<VaeHoist>> {
    let dir = model.join("vae");
    let spec = VaeSpec::read(model)?;
    let manifest = MappedCheckpoint::open_component(&dir, "diffusion_pytorch_model")?
        .minimax_h3_vae_manifest(&spec)?;
    let names: Vec<&String> = manifest
        .entries
        .keys()
        .filter(|name| name.starts_with("decoder.") || name.starts_with("post_quant_conv."))
        .collect();
    let mut windows = std::collections::BTreeMap::new();
    let mut requests = Vec::new();
    let mut arena = Vec::new();
    let mut total = 0usize;
    for name in &names {
        let entry = &manifest.entries[name.as_str()];
        let bytes = decoder_tensor_bytes(&manifest, name);
        ensure!(total.is_multiple_of(16), "video hoist weight alignment");
        windows.insert((*name).clone(), (total, bytes));
        let cast = decoder_cast(arch, name);
        requests.push(OwnedRead::new(
            name,
            entry,
            std::ptr::null_mut(),
            bytes,
            cast,
        ));
        total += bytes;
    }
    let reason = if disk_tier { "skip:disk-tier" } else { "" };
    let fits = hoist_fits(budget.host_remaining, total)?;
    let decision = if !reason.is_empty() {
        reason
    } else if fits {
        "hoist"
    } else {
        "skip:host-budget"
    };
    if crate::backend::diagnostics_enabled() {
        eprintln!(
            "{}",
            serde_json::json!({"h3_fill_schedule": {
                "component": "video-vae-hoist", "decision": decision,
                "arena_bytes": total, "requests": requests.len(),
                "host_remaining_bytes": budget.host_remaining, "host_reserve_bytes": budget.host_reserve}})
        );
    }
    if decision != "hoist" {
        return Ok(None);
    }
    budget.charge_host("video_vae_hoist", total)?;
    arena.resize(total, 0);
    let mut filled: Vec<OwnedRead> = Vec::with_capacity(requests.len());
    for mut request in requests {
        let (at, bytes) = windows[request.name()];
        request = OwnedRead::new(
            request.name(),
            request.entry(),
            unsafe { arena.as_mut_ptr().add(at) },
            bytes,
            request.cast(),
        );
        filled.push(request);
    }
    let (_, _, bounce) = super::super::fill_bounce_bound(&filled)?;
    let fill =
        super::super::PendingFill::spawn(&dir, filled, super::super::FillBounce::reserve(bounce))?;
    Ok(Some(VaeHoist {
        arena,
        windows,
        fill: Some(fill),
    }))
}

/// The weight plan of the video decoder over blocks of `sizes` device bytes, published as
/// `source` bytes a block with `largest_source` the largest published tensor, beside
/// `device_budget` free bytes. A derived placement keeps the blocks that fit and streams the rest;
/// a forced stream keeps two block slots. Two pools pin the streamed blocks in host memory, and no
/// block stays on disk. One pool holds no host tier: a derived placement still refuses disk
/// bytes, a forced stream takes its blocks from the disk tier, holds the staging of its readers
/// (`supply_workers` at most, one a streamed block: a slot of the largest published block and a
/// bounce buffer of the largest published tensor each) out of the device budget beside the two
/// slots, and returns that staging as the host charge. Returns the plan and the host bytes it
/// charges.
pub(super) fn video_weight_plan(
    (sizes, source, largest_source, mode, device_budget, supply_workers): (
        &[usize],
        &[usize],
        usize,
        super::super::Placement,
        usize,
        usize,
    ),
    budget: &super::super::H3Budget,
) -> Result<(crate::generate::prefill::DensePlacement, usize)> {
    use crate::generate::prefill::DensePlacement;
    ensure!(
        source.len() == sizes.len(),
        "video VAE source and device block counts differ"
    );
    let largest = *sizes.iter().max().context("video VAE has no blocks")?;
    let free = device_budget;
    let mut device_budget = device_budget;
    if mode != super::super::Placement::Derived {
        let slots = 2 * largest;
        ensure!(
            slots <= device_budget,
            "video BF16 stream slots exceed device budget"
        );
        device_budget = slots;
    }
    let host = if budget.unified_pool || sizes.iter().sum::<usize>() <= device_budget {
        0
    } else {
        budget.host_remaining
    };
    let plan = DensePlacement::new(sizes, Some(sizes), device_budget, host)?;
    let disk = mode != super::super::Placement::Derived && budget.unified_pool;
    ensure!(
        disk || plan.disk_bytes == 0,
        "video BF16 pinned layer plan exceeds host budget"
    );
    ensure!(
        mode == super::super::Placement::Derived || plan.resident_bytes == 0,
        "forced streamed video decoder retained blocks"
    );
    let host_bytes = if disk {
        let slot = plan
            .slots
            .iter()
            .zip(&plan.host)
            .zip(source)
            .filter(|((slot, host), _)| slot.is_some() && !**host)
            .map(|(_, &bytes)| bytes)
            .max()
            .context("video VAE stream holds no disk block")?;
        let staging = super::super::placement::dense_host_charge(
            &plan,
            (largest_source, supply_workers, slot),
        )?;
        let held = plan
            .resident_bytes
            .checked_add(2 * plan.slot_bytes)
            .and_then(|bytes| bytes.checked_add(staging))
            .context("video VAE device weight charge overflow")?;
        ensure!(
            held <= free,
            "video BF16 stream slots and supply staging exceed device budget"
        );
        staging
    } else {
        plan.host_bytes
    };
    Ok((plan, host_bytes))
}

pub(super) fn video_weight_load<'a>(
    d: &Device,
    spec: &VaeSpec,
    dir: &Path,
    manifest: &'a TensorManifest,
    (future, mode): (usize, super::super::Placement),
    hoist: &mut Option<&mut VaeHoist>,
    budget: &mut super::super::H3Budget,
) -> Result<DecoderWeightLoad<'a>> {
    if let Some(hoist) = hoist.as_deref_mut() {
        hoist.join()?;
    }
    let mut order = vec![Vec::new(); spec.layers];
    let mut sizes = vec![0; spec.layers];
    let mut fixed_norm1 = 0usize;
    for (name, entry) in manifest
        .entries
        .iter()
        .filter(|(name, _)| name.starts_with("decoder.") || name.starts_with("post_quant_conv."))
    {
        ensure!(
            entry.dtype == safetensors::Dtype::F32
                && entry.quant.is_none()
                && entry.bytes.is_multiple_of(4),
            "video decoder weight {name} is not published F32"
        );
        if let Some(rest) = name.strip_prefix("decoder.transformer_blocks.") {
            let (layer, field) = rest.split_once('.').context("video block role")?;
            let layer = layer.parse::<usize>()?;
            let dst = order.get_mut(layer).context("video block index")?;
            if field == DECODER_RESIDENT_BLOCK_WEIGHT {
                fixed_norm1 += 1;
                continue;
            }
            dst.push(name);
            sizes[layer] += decoder_tensor_bytes(manifest, name);
        }
    }
    ensure!(
        fixed_norm1 == spec.layers && order.iter().all(|names| names.len() == 15),
        "video block weight inventory"
    );
    let weights = decoder_weight_bytes(manifest);
    let fixed = weights - sizes.iter().sum::<usize>();
    let pending = fixed
        .checked_add(future)
        .context("video VAE weight pending overflow")?;
    let device_budget = budget.device_available_after("video_vae_weights", pending)?;
    let supply_workers = if mode != super::super::Placement::Derived && budget.unified_pool {
        crate::backend::gpu::weights::disk_read::dense_supply_workers(dir, manifest, None)?.workers
    } else {
        0
    };
    let ([_, source], _, largest_source) = decoder_layer_sizes(manifest, spec.layers);
    let (plan, host_bytes) = video_weight_plan(
        (
            &sizes,
            &source,
            largest_source,
            mode,
            device_budget,
            supply_workers,
        ),
        budget,
    )?;
    let device_used = fixed
        .checked_add(plan.resident_bytes)
        .and_then(|n| n.checked_add(2 * plan.slot_bytes))
        .context("video VAE device weight charge overflow")?;
    budget.charge_device("video_vae_weights", device_used)?;
    if host_bytes > 0 {
        if budget.unified_pool {
            budget.require_device("video_vae_weights", host_bytes)?;
        }
        budget.charge_host(
            if plan.disk_bytes > 0 {
                "video_vae_supply"
            } else {
                "video_vae_pinned"
            },
            host_bytes,
        )?;
    }
    if crate::backend::diagnostics_enabled() {
        eprintln!(
            "{}",
            serde_json::json!({"video_vae_precision_placement": {
                "weight_bytes":weights,"fixed_bytes":fixed,"resident_block_bytes":plan.resident_bytes,
                "slot_bytes":2*plan.slot_bytes,"pinned_bytes":plan.host_bytes,"future_bytes":future,
                "disk_bytes":plan.disk_bytes,"supply_bytes":host_bytes - plan.host_bytes,
                "device_remaining_bytes":budget.device_remaining,"total_bytes":budget.device_total,
                "reserve_bytes":budget.device_reserve,"dtype":"BF16/F32"
            }})
        );
    }
    if plan.disk_bytes > 0 {
        return DecoderWeightLoad::with_plan(
            "video-vae",
            d,
            spec,
            dir,
            manifest,
            (plan, budget, None),
            hoist,
        );
    }
    let mut loader = DecoderWeightLoad::new(dir, manifest, d.info.arch.clone());
    if plan.slot_bytes > 0 {
        let slot_count = plan
            .slots
            .iter()
            .flatten()
            .copied()
            .max()
            .map_or(0, |index| index + 1);
        let mut dense = DenseStreaming::new_preloaded(dir, plan, d, &sizes)?;
        let mut requests = Vec::new();
        let mut checks = Vec::new();
        let mut largest = 0usize;
        for (layer, names) in order.iter().enumerate() {
            if let Some(pinned) = dense.host_layer(layer)? {
                let mut offset = 0;
                for name in names {
                    let bytes = decoder_tensor_bytes(manifest, name);
                    let entry = &manifest.entries[name.as_str()];
                    ensure!(offset % 16 == 0, "video pinned weight alignment");
                    loader.offsets.insert((*name).clone(), (layer, offset));
                    let cast = decoder_cast(&loader.arch, name);
                    requests.push(OwnedRead::new(
                        name,
                        entry,
                        unsafe { pinned.as_mut_ptr().add(offset) },
                        bytes,
                        cast,
                    ));
                    checks.push(FillCheck::finite(
                        layer,
                        name,
                        super::super::fill_element_dtype(cast, entry.dtype),
                        offset,
                        bytes,
                    ));
                    largest = largest.max(bytes);
                    offset += bytes;
                }
                ensure!(offset == pinned.len(), "video pinned layer byte count");
            }
        }
        if hoist.is_some() {
            let source = hoist.as_deref_mut().expect("checked");
            for (layer, names) in order.iter().enumerate() {
                if let Some(pinned) = dense.host_layer(layer)? {
                    let mut offset = 0;
                    for name in names {
                        let bytes = decoder_tensor_bytes(manifest, name);
                        ensure!(offset % 16 == 0, "video pinned weight alignment");
                        loader.offsets.insert((*name).clone(), (layer, offset));
                        let (at, hoisted) = source.windows[name.as_str()];
                        ensure!(
                            hoisted == bytes && at + bytes <= source.arena.len(),
                            "video hoist window for {name}"
                        );
                        hoisted_pinned_window(
                            &loader.arch,
                            name,
                            &manifest.entries[name.as_str()],
                            &source.arena[at..at + bytes],
                            &mut pinned[offset..offset + bytes],
                        )?;
                        offset += bytes;
                    }
                    ensure!(offset == pinned.len(), "video pinned layer byte count");
                }
            }
            loader.dense = Some(DenseTier { fill: None, dense });
            loader.preload_resident_from(d, "video-vae", hoist, budget)?;
            return Ok(loader);
        }
        let slot_bytes = dense.plan.slot_bytes;
        loader.dense = Some(DenseTier::schedule(
            "video-vae",
            dense,
            dir,
            requests,
            checks,
            (slot_count, slot_bytes, largest),
            budget,
        )?);
    }
    loader.preload_resident_from(d, "video-vae", hoist, budget)?;
    Ok(loader)
}
