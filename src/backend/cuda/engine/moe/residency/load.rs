//! Native expert slot loading, binding, publishing, and move application.
use super::*;

impl Slots {
    #[cfg(feature = "cuda")]
    pub(in crate::backend::cuda::engine) fn load_joint(
        device: &Device,
        model: &crate::model_spec::ModelSpec,
        manifest: &crate::format::checkpoint::TensorManifest,
        draft: &crate::models::dspark::DraftConfig,
        directory: &Path,
        rows: u32,
    ) -> Result<[Self; 2]> {
        let target_geometry = ExpertGeometry::from_model(model)?;
        let target = Arc::new(ExpertCatalogue::from_manifest(
            manifest,
            target_geometry,
            model.expert_format.context("joint expert format missing")?,
        )?);
        let suffix = draft
            .staged
            .as_ref()
            .context("joint staged catalogue missing")?
            .catalogue
            .clone();
        ensure!(
            target.layout() == suffix.layout(),
            "joint native catalogue layouts differ"
        );
        let (free, total) = device.ctx.mem_get_info()?;
        let device_bytes = free
            .checked_sub(total / 16)
            .context("joint device reserve exceeds free memory")?;
        let host = host_memory(Path::new("/"))?;
        let host_bytes = host - host / 16;
        let copies = super::super::super::super::engine::calibrate::copy_engines(device)?;
        let geometry = [target.geometry(), suffix.geometry()];
        let live_rows = [rows, u32::try_from(draft.block_size)?];
        let alignment = crate::experts::disk::directory_alignment(directory)?;
        let ring_slot = crate::experts::disk::ring_slot_bytes(target.layout(), alignment)?;
        let depths = [
            crate::experts::disk::disk_read_depth(directory, geometry[0].top_k)?,
            crate::experts::disk::disk_read_depth(directory, geometry[1].top_k)?,
        ];
        let plans = crate::experts::plan::joint_staging_capacity(
            geometry,
            target.layout().clone(),
            live_rows,
            device_bytes as u64,
            host_bytes,
            copies,
            depths.map(|depth| (depth, ring_slot)),
        )?;
        let mut slots = Vec::with_capacity(2);
        for (i, ((capacity, admission), catalogue)) in
            plans.into_iter().zip([target, suffix]).enumerate()
        {
            let frequency =
                vec![vec![0.0; geometry[i].experts as usize]; geometry[i].layers as usize];
            let initial = crate::experts::plan::initial_residency(
                &frequency,
                &capacity.slots_per_layer,
                &geometry[i],
            )?;
            eprintln!(
                "{}",
                serde_json::json!({"joint_native_capacity": {
                    "catalogue": i, "layers": geometry[i].layers, "experts": geometry[i].experts,
                    "rows": live_rows[i], "gpu_slots": capacity.slots_total(),
                    "pool_slots": capacity.prefill_staging_slots, "host_blocks": capacity.host_blocks,
                    "spare_blocks": capacity.spare_blocks, "disk_bytes": capacity.disk_bytes,
                    "slot_bytes": catalogue.slot_bytes(), "joint_device_budget_bytes": device_bytes,
                    "joint_host_budget_bytes": host_bytes, "free_after_graphs": free,
                    "disk_depth": depths[i], "ring_slot_bytes": ring_slot,
                    "ring_bytes": u64::from(depths[i]) * ring_slot
                }})
            );
            slots.push(Self::load(
                device,
                None,
                geometry[i],
                Load {
                    capacity: &capacity,
                    admission,
                    initial: &initial,
                    catalogue,
                    directory,
                    engines: copies,
                    disk_depth: depths[i],
                    max_rows: live_rows[i],
                    swiglu_rounding: model.swiglu_rounding(),
                    swiglu_limit: model.swiglu_limit(),
                    routed_weight: model.routed_weight_boundary(),
                },
            )?);
        }
        let [target, mut suffix]: [Self; 2] = slots
            .try_into()
            .map_err(|_| anyhow::anyhow!("joint catalogue count"))?;
        suffix.prepare_shared_pool(&target)?;
        Ok([target, suffix])
    }

    #[cfg(feature = "cuda")]
    pub(in crate::backend::cuda::engine) fn prepare_shared_pool(
        &mut self,
        owner: &Self,
    ) -> Result<()> {
        ensure!(
            self.pool.is_empty() && self.leased.is_empty() && self.leased_namespace.is_none(),
            "borrower already owns a native pool lease"
        );
        ensure!(
            self.catalogue.slot_bytes() == owner.catalogue.slot_bytes()
                && self.catalogue.layout() == owner.catalogue.layout()
                && self.peer.is_none()
                && owner.peer.is_none(),
            "shared native pool layout differs"
        );
        let events = 2usize
            .checked_mul(owner.pool.len())
            .and_then(|n| n.checked_add(self.events.pool.len()))
            .context("shared native event capacity overflow")?;
        self.events = Events::new(self.transfers.h2d.context(), events)?;
        Ok(())
    }

    #[cfg(feature = "cuda")]
    pub(in crate::backend::cuda::engine) fn with_shared_pool<T>(
        &mut self,
        owner: &mut Self,
        operation: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        ensure!(
            self.pool.is_empty() && self.leased.is_empty() && self.leased_namespace.is_none(),
            "nested native pool loan"
        );
        ensure!(
            !owner.pool.is_empty() && self.events.pool.len() >= 2 * owner.pool.len() + 4,
            "shared native pool was not prepared"
        );
        std::mem::swap(&mut self.pool, &mut owner.pool);
        std::mem::swap(&mut self.leased, &mut owner.leased);
        std::mem::swap(&mut self.leased_namespace, &mut owner.leased_namespace);
        let result = operation(self);
        std::mem::swap(&mut self.pool, &mut owner.pool);
        std::mem::swap(&mut self.leased, &mut owner.leased);
        std::mem::swap(&mut self.leased_namespace, &mut owner.leased_namespace);
        result
    }

    pub(in crate::backend::cuda::engine) fn begin_staging_request(&mut self) -> Result<()> {
        let geometry = self.catalogue.geometry();
        self.begin_request(&vec![
            vec![1.0; geometry.experts as usize];
            geometry.layers as usize
        ])
    }

    /// The least the native expert staging of `model` under `directory` takes on `device` for
    /// `rows` live rows: its device bytes and its host bytes.
    pub(in crate::backend::cuda::engine) fn staging_floor(
        device: &Device,
        model: &crate::model_spec::ModelSpec,
        directory: &Path,
        rows: u32,
    ) -> Result<(u64, u64)> {
        let geometry = ExpertGeometry::from_model(model)?;
        let layout = crate::experts::catalogue::ExpertLayout::new(
            model
                .expert_format
                .context("native expert format missing")?,
            &geometry,
        )?;
        let copies = super::super::super::super::engine::calibrate::copy_engines(device)?;
        let depth = crate::experts::disk::disk_read_depth(directory, geometry.top_k)?;
        let ring_slot = crate::experts::disk::ring_slot_bytes(
            &layout,
            crate::experts::disk::directory_alignment(directory)?,
        )?;
        crate::experts::plan::native_staging_floor(
            geometry,
            layout.slot_bytes(),
            rows,
            (copies, depth, ring_slot),
        )
    }

    /// `pool_budget` is what the engine's budget of one memory pool holds after its earlier
    /// charges, on a device whose host and device memory are one pool; without it the staging is
    /// bounded by the device side alone. Two pools keep a reading each.
    pub(in crate::backend::cuda::engine) fn load_staging(
        device: &Device,
        model: &crate::model_spec::ModelSpec,
        manifest: &crate::format::checkpoint::TensorManifest,
        directory: &Path,
        rows: u32,
        reserve_extra: usize,
        pool_budget: Option<u64>,
    ) -> Result<(Self, u32)> {
        let geometry = ExpertGeometry::from_model(model)?;
        let catalogue = Arc::new(ExpertCatalogue::from_manifest(
            manifest,
            geometry,
            model
                .expert_format
                .context("native expert format missing")?,
        )?);
        let (free, total) = device.ctx.mem_get_info()?;
        #[cfg(feature = "cuda")]
        let reserve = total / 16;
        #[cfg(feature = "rocm")]
        let reserve = total.div_ceil(12);
        let device_room = free
            .checked_sub(reserve)
            .and_then(|bytes| bytes.checked_sub(reserve_extra))
            .context("native staging device reserve exceeds free memory")?;
        #[cfg(feature = "rocm")]
        let rows = crate::experts::plan::staging_rows(
            geometry,
            rows,
            catalogue.slot_bytes(),
            device_room as u64,
        )?;
        let host = host_memory(Path::new("/"))?;
        let copies = super::super::super::super::engine::calibrate::copy_engines(device)?;
        let depth = crate::experts::disk::disk_read_depth(directory, geometry.top_k)?;
        let alignment = crate::experts::disk::directory_alignment(directory)?;
        let ring_slot = crate::experts::disk::ring_slot_bytes(catalogue.layout(), alignment)?;
        let copy = (copies, depth, ring_slot);
        let unified = device.unified_pool()?;
        let (device_bytes, host_budget) = if unified {
            crate::experts::plan::one_pool_staging_bytes(
                geometry,
                catalogue.slot_bytes(),
                rows,
                pool_budget,
                device_room as u64,
                copy,
            )?
        } else {
            (device_room as u64, host - host / 16)
        };
        let ring_bytes = u64::from(depth)
            .checked_mul(ring_slot)
            .context("disk ring bytes overflow")?;
        let (capacity, admission) = crate::experts::plan::staging_capacity_ring(
            geometry,
            catalogue.layout().clone(),
            rows,
            device_bytes,
            host_budget,
            copies,
            (depth, ring_slot),
        )?;
        let (plain, _) = crate::experts::plan::staging_capacity(
            geometry,
            catalogue.layout().clone(),
            rows,
            device_bytes,
            host_budget,
            copies,
        )?;
        let host_blocks_delta = i64::from(plain.host_blocks) - i64::from(capacity.host_blocks);
        let resident_layers = capacity
            .slots_per_layer
            .iter()
            .filter(|&&count| count > 0)
            .count();
        let waves = if capacity.prefill_staging_slots > 0 {
            resident_layers + 1
        } else {
            geometry.layers as usize
        };
        let frequency = vec![vec![0.0; geometry.experts as usize]; geometry.layers as usize];
        let initial = crate::experts::plan::initial_residency(
            &frequency,
            &capacity.slots_per_layer,
            &geometry,
        )?;
        let payload_bytes =
            crate::experts::plan::native_copy_stage_bytes(capacity.slot_bytes(), copy)?
                .checked_add(
                    u64::from(
                        capacity.slots_total()
                            + capacity.prefill_staging_slots
                            + capacity.host_blocks
                            + capacity.spare_blocks,
                    )
                    .checked_mul(capacity.slot_bytes())
                    .context("native staging payload overflow")?,
                )
                .context("native staging payload overflow")?;
        eprintln!(
            "{}",
            serde_json::json!({"native_staging_capacity": {
                "slot_bytes": capacity.slot_bytes(), "device_free_bytes": free,
                "device_total_bytes": total, "device_reserve_bytes": reserve,
                "device_fixed_or_external_bytes": total - free, "gpu_slots": capacity.slots_total(),
                "host_blocks": capacity.host_blocks, "spare_blocks": capacity.spare_blocks,
                "disk_bytes": capacity.disk_bytes, "live_rows": rows, "copy_engines": copies,
                "disk_depth": depth, "ring_slot_bytes": ring_slot, "ring_bytes": ring_bytes,
                "host_blocks_without_added_ring": plain.host_blocks, "host_blocks_delta": host_blocks_delta,
                "waves_staged": waves, "resident_layers": resident_layers, "pool_slots": capacity.prefill_staging_slots,
                "host_available_bytes": host, "source": "capacity; GPU compute; native host staging",
                "unified_pool": unified, "pool_budget_bytes": pool_budget,
                "device_room_bytes": device_room,
                "staging_budget_bytes": unified.then_some(device_bytes + host_budget),
                "payload_bytes": payload_bytes
            }})
        );
        #[cfg(test)]
        let capacity = {
            let mut capacity = capacity;
            Self::pin_host_width(&mut capacity, &geometry)?;
            capacity
        };
        let loaded = Self::load(
            device,
            None,
            geometry,
            Load {
                capacity: &capacity,
                admission,
                initial: &initial,
                directory,
                catalogue,
                engines: copies,
                disk_depth: depth,
                max_rows: rows,
                swiglu_rounding: model.swiglu_rounding(),
                swiglu_limit: model.swiglu_limit(),
                routed_weight: model.routed_weight_boundary(),
            },
        );
        #[cfg(test)]
        let loaded = loaded.map_err(|error| Self::pinned_arena_error(&capacity, error));
        let slots = loaded?;
        Ok((slots, rows))
    }

    #[cfg(test)]
    fn pin_host_width(
        capacity: &mut crate::experts::plan::Capacity,
        geometry: &ExpertGeometry,
    ) -> Result<()> {
        let Some(pinned) = crate::experts::plan::pinned_host_blocks() else {
            return Ok(());
        };
        let slot = capacity.slot_bytes();
        let experts = u64::from(geometry.layers)
            .checked_mul(u64::from(geometry.experts))
            .context("pinned host width expert count overflow")?;
        let non_gpu = experts
            .checked_sub(u64::from(capacity.slots_total()))
            .context("pinned host width exceeds gpu slots")?;
        ensure!(
            u64::from(pinned) <= non_gpu,
            "pinned host width {pinned} exceeds non-gpu experts {non_gpu}"
        );
        let derived = capacity.host_blocks;
        capacity.host_blocks = pinned;
        capacity.disk_bytes = non_gpu
            .checked_sub(u64::from(pinned))
            .and_then(|blocks| blocks.checked_mul(slot))
            .context("pinned disk extent overflow")?;
        let arena_bytes = u64::from(pinned)
            .checked_add(u64::from(capacity.spare_blocks))
            .and_then(|blocks| blocks.checked_mul(slot))
            .context("pinned host arena bytes overflow")?;
        if arena_bytes > capacity.host_expert_bytes {
            capacity.host_expert_bytes = arena_bytes;
        }
        eprintln!(
            "{}",
            serde_json::json!({
                "pinned_host_blocks": pinned,
                "derived_host_blocks": derived,
            })
        );
        Ok(())
    }

    #[cfg(test)]
    fn pinned_arena_error(
        capacity: &crate::experts::plan::Capacity,
        error: anyhow::Error,
    ) -> anyhow::Error {
        let text = format!("{error:#}");
        if crate::experts::plan::pinned_host_blocks().is_some()
            && text.contains("allocate host expert arena")
        {
            anyhow::anyhow!(
                "pinned host arena: host_blocks {} spare {} slot_bytes {}: {error:#}",
                capacity.host_blocks,
                capacity.spare_blocks,
                capacity.slot_bytes()
            )
        } else {
            error
        }
    }

    pub(in super::super) fn load(
        device: &Device,
        peer_device: Option<&Device>,
        geometry: ExpertGeometry,
        input: Load<'_>,
    ) -> Result<Self> {
        let total_started = std::time::Instant::now();
        ensure!(
            input.catalogue.geometry() == geometry,
            "expert slot/catalogue geometry differs"
        );
        ensure!(
            input.capacity.layout == *input.catalogue.layout(),
            "expert slot/catalogue layout differs: planned={:?} catalogue={:?}",
            input.capacity.layout,
            input.catalogue.layout()
        );
        ensure!(
            input.engines > 0,
            "expert setup has no measured copy engines"
        );
        ensure!(input.disk_depth > 0, "disk ring depth is zero");
        let phase_started = std::time::Instant::now();
        let split = input.capacity.gpu0_layers;
        ensure!(
            split <= geometry.layers,
            "primary expert layer split {split} exceeds {}",
            geometry.layers
        );
        let has_peer = split < geometry.layers;
        let peer = if has_peer {
            Some(peer_device.context("multi-GPU expert capacity requires peer device")?)
        } else {
            None
        };
        let peer_streams = peer.map(|device| (&device.stream, &device.upload));
        let mut storage = super::super::super::super::weights::ExpertStorage::new(
            &device.stream,
            &device.upload,
            peer_streams,
            geometry,
            input.capacity,
        )?;
        let storage_new_ms = phase_started.elapsed().as_secs_f64() * 1000.0;
        let phase_started = std::time::Instant::now();
        if input.capacity.pinned {
            storage.register_host()?;
        }
        let host_register_ms = phase_started.elapsed().as_secs_f64() * 1000.0;
        let phase_started = std::time::Instant::now();
        let disk = Reader::new(
            device,
            has_peer,
            DiskReader::open(&input.catalogue, input.directory, input.disk_depth)?,
            &input.catalogue,
        )?;
        let reader_open_ms = phase_started.elapsed().as_secs_f64() * 1000.0;
        #[cfg(feature = "cuda")]
        if let crate::experts::catalogue::ExpertLayout::Fp8W8a16(layout) = input.catalogue.layout()
        {
            let first = if device.info.arch.fp16_stored_half() {
                0
            } else {
                split
            };
            let end = if peer.is_some_and(|d| d.info.arch.fp16_stored_half()) {
                geometry.layers
            } else {
                split
            };
            validate_fp16_expert_weights(&disk.disk, &input.catalogue, first..end, layout)?;
        }
        let (policy, host_load) = Residency::load(crate::experts::runtime::LoadInputs {
            geometry,
            capacity: input.capacity.clone(),
            admission: input.admission,
            max_rows: input.max_rows,
            initial: input.initial,
            host: storage.host(),
            catalogue: &input.catalogue,
            reader: &disk.disk,
        })?;
        let host_fill_ms = host_load.seconds * 1000.0;
        let phase_started = std::time::Instant::now();
        let physical_count = input.capacity.slots_total() as usize;
        let mut physical = (0..physical_count)
            .map(|_| Physical::default())
            .collect::<Vec<_>>();
        let bytes = storage.layout().slot_bytes();
        for layer in 0..geometry.layers {
            for rank in 0..storage.layout().slot_count(layer)? {
                let index = storage.layout().resident_slot(layer, rank)?.start / bytes;
                ensure!(
                    index < physical.len(),
                    "physical expert slot {index} outside allocation"
                );
                physical[index].pointer = storage.slot(layer, rank)?.0;
            }
        }
        ensure!(
            physical.iter().all(|slot| slot.pointer != 0),
            "physical expert slot map has a hole"
        );
        let physical_map_ms = phase_started.elapsed().as_secs_f64() * 1000.0;
        let streamed: Vec<bool> = input
            .capacity
            .slots_per_layer
            .iter()
            .map(|&count| count == 0)
            .collect();
        let pool = if input.capacity.prefill_staging_slots > 0 {
            (0..input.capacity.prefill_staging_slots)
                .map(|slot| {
                    Ok(Physical {
                        pointer: storage.staging(slot)?.0,
                        ..Physical::default()
                    })
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let phase_started = std::time::Instant::now();
        let transfers = Transfers::new(
            device,
            &storage,
            input.capacity.pinned,
            input.engines,
            if policy.ledger().has_full_host_backing() {
                input.capacity.host_blocks
            } else {
                0
            },
        )?;
        let transfers_new_ms = phase_started.elapsed().as_secs_f64() * 1000.0;
        let phase_started = std::time::Instant::now();
        let events = Events::new(
            &device.ctx,
            2 * physical_count
                + transfers.host_use.len()
                + transfers.stages.len()
                + disk.copied.len()
                + 2 * input.capacity.prefill_staging_slots as usize
                + 4,
        )?;
        let events_new_ms = phase_started.elapsed().as_secs_f64() * 1000.0;
        let phase_started = std::time::Instant::now();
        let logical = geometry.layers as usize * geometry.experts as usize;
        let peer = if has_peer {
            let peer = peer_device.context("multi-GPU expert capacity requires peer device")?;
            let gate_up = peer.stream.alloc_zeros(logical)?;
            let down = peer.stream.alloc_zeros(logical)?;
            let valid = peer.stream.alloc_zeros(logical)?;
            let generation = peer.stream.alloc_zeros(logical)?;
            peer.upload.wait(&peer.stream.record_event(None)?)?;
            Some(PeerSlots {
                gpu0_layers: input.capacity.gpu0_layers,
                upload: peer.upload.clone(),
                gate_up,
                down,
                valid,
                generation,
                synced: peer.ctx.new_event(None)?,
                publish: super::super::super::super::engine::cubin::bind(
                    &super::super::super::super::engine::cubin::module(&peer.ctx, "moe_route")?,
                    "moe_route",
                    "moe_slot_publish",
                )?,
            })
        } else {
            None
        };
        let mut slots = Self {
            storage,
            gate_up: device.stream.alloc_zeros(logical)?,
            down: device.stream.alloc_zeros(logical)?,
            valid: device.stream.alloc_zeros(logical)?,
            generation: device.stream.alloc_zeros(logical)?,
            peer,
            published: vec![0; logical],
            policy,
            catalogue: input.catalogue.clone(),
            disk: Some(disk),
            transfers,
            events,
            refill: device.ctx.new_event(None)?,
            physical,
            streamed,
            pool,
            leased: Vec::new(),
            leased_namespace: None,
            publish: super::super::super::super::engine::cubin::bind(
                &super::super::super::super::engine::cubin::module(&device.ctx, "moe_route")?,
                "moe_route",
                "moe_slot_publish",
            )?,
            routes: Vec::with_capacity(input.max_rows as usize * geometry.top_k as usize),
            host_weights: Vec::with_capacity(geometry.experts as usize),
            moves: Vec::with_capacity(physical_count),
            readers: Vec::with_capacity(
                physical_count.max(input.max_rows as usize * geometry.top_k as usize),
            ),
            pending_admits: Vec::new(),
            reserved_blocks: Vec::new(),
            disk_cpu: if input.capacity.disk_workers > 0 {
                Some(DiskExperts::new_with_swiglu_rounding(
                    input.catalogue.clone(),
                    input.directory,
                    input.capacity.disk_workers,
                    input.max_rows,
                    input.swiglu_rounding,
                    input.routed_weight,
                    input.swiglu_limit,
                )?)
            } else {
                None
            },
            request_open: false,
            #[cfg(test)]
            route_tape: None,
            #[cfg(test)]
            pending_reads: 0,
            #[cfg(test)]
            delay_request: false,
            #[cfg(test)]
            pool_control: PoolControl::None,
        };
        let slots_new_ms = phase_started.elapsed().as_secs_f64() * 1000.0;
        let phase_started = std::time::Instant::now();
        device.upload.wait(&device.stream.record_event(None)?)?;
        for layer in 0..geometry.layers {
            for expert in 0..geometry.experts {
                if slots.policy.ledger().tier(layer, expert)? == crate::experts::plan::Tier::Gpu {
                    let slot = slots.policy.ledger().slot(layer, expert)?;
                    let generation = slots.policy.generation(layer, expert)?;
                    let block = slots.policy.host_block(layer, expert)?;
                    let source = if slots.policy.ledger().has_full_host_backing()
                        && block != crate::experts::runtime::NO_BLOCK
                    {
                        MoveSource::Host(block)
                    } else {
                        MoveSource::Disk
                    };
                    slots.install(layer, expert, None, slot, generation, source)?;
                }
            }
        }
        slots.refill.record(&slots.transfers.h2d)?;
        let resident_upload_ms = phase_started.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "{}",
            serde_json::json!({"expert_slots_phase": {
                "storage_new_ms": storage_new_ms,
                "host_register_ms": host_register_ms,
                "reader_open_ms": reader_open_ms,
                "host_fill_ms": host_fill_ms,
                "host_fill_bytes": host_load.host_bytes,
                "physical_map_ms": physical_map_ms,
                "transfers_new_ms": transfers_new_ms,
                "events_new_ms": events_new_ms,
                "slots_new_ms": slots_new_ms,
                "resident_upload_ms": resident_upload_ms,
                "total_ms": total_started.elapsed().as_secs_f64() * 1000.0
            }})
        );
        Ok(slots)
    }

    pub(in crate::backend::cuda::engine) fn bindings(
        &self,
        layer: usize,
        stream: &Arc<CudaStream>,
    ) -> Result<SlotBindings> {
        let geometry = self.storage.layout().geometry();
        ensure!(
            layer < geometry.layers as usize,
            "expert layer={layer} outside layers={}",
            geometry.layers
        );
        let offset = layer * geometry.experts as usize;
        if let Some(peer) = &self.peer
            && layer >= peer.gpu0_layers as usize
        {
            return Ok(SlotBindings {
                gate_up: view(&peer.gate_up, stream, offset, [geometry.experts], [1])?,
                down: view(&peer.down, stream, offset, [geometry.experts], [1])?,
                valid: view(&peer.valid, stream, offset, [geometry.experts], [1])?,
                generation: view(&peer.generation, stream, offset, [geometry.experts], [1])?,
            });
        }
        Ok(SlotBindings {
            gate_up: view(&self.gate_up, stream, offset, [geometry.experts], [1])?,
            down: view(&self.down, stream, offset, [geometry.experts], [1])?,
            valid: view(&self.valid, stream, offset, [geometry.experts], [1])?,
            generation: view(&self.generation, stream, offset, [geometry.experts], [1])?,
        })
    }

    fn publish(
        &mut self,
        layer: u32,
        expert: u32,
        victim: Option<u32>,
        slot: u32,
        generation: u64,
    ) -> Result<Ticket> {
        let geometry = self.storage.layout().geometry();
        let pointer = self
            .physical
            .get(slot as usize)
            .context("publish physical slot outside allocation")?
            .pointer;
        let down = pointer
            .checked_add(self.catalogue.layout().down_offset())
            .context("expert down pointer overflow")?;
        let offset = layer as usize * geometry.experts as usize;
        let previous = *self
            .published
            .get(offset + expert as usize)
            .context("expert publication layer/expert outside generation table")?;
        check_publish(
            geometry.experts,
            expert,
            victim,
            pointer,
            down,
            generation,
            previous,
        )?;
        let on_peer = self
            .peer
            .as_ref()
            .is_some_and(|peer| layer >= peer.gpu0_layers);
        if on_peer {
            let peer = self.peer.as_ref().context("peer slots missing")?;
            let stream = peer.upload.clone();
            let function = peer.publish.clone();
            let tables = self.bindings(layer as usize, &stream)?;
            stream.context().bind_to_thread()?;
            // SAFETY: checked layer/expert extents and owned peer tables cover both scalar updates.
            unsafe {
                stream
                    .launch_builder(&function)
                    .arg(&tables.gate_up.ptr)
                    .arg(&tables.down.ptr)
                    .arg(&tables.valid.ptr)
                    .arg(&tables.generation.ptr)
                    .arg(&(geometry.experts as i32))
                    .arg(&(expert as i32))
                    .arg(&victim.map_or(-1, |value| value as i32))
                    .arg(&pointer)
                    .arg(&down)
                    .arg(&generation)
                    .launch(super::super::super::super::ops::common::grid(1, 1))?;
            }
            let peer = self.peer.as_ref().context("peer slots missing")?;
            peer.synced.record(&peer.upload)?;
            self.transfers.h2d.wait(&peer.synced)?;
            self.transfers.h2d.context().bind_to_thread()?;
        } else {
            #[cfg(feature = "cuda")]
            let tables = self.bindings(layer as usize, &self.transfers.h2d)?;
            #[cfg(feature = "rocm")]
            let tables = self.bindings(layer as usize, self.gate_up.stream())?;
            let stream = &self.transfers.h2d;
            // SAFETY: apply_move waits slot copy/reader tickets on h2d; checked table updates precede the publication ticket waited by prepare_routes.
            unsafe {
                stream
                    .launch_builder(&self.publish)
                    .arg(&tables.gate_up.ptr)
                    .arg(&tables.down.ptr)
                    .arg(&tables.valid.ptr)
                    .arg(&tables.generation.ptr)
                    .arg(&(geometry.experts as i32))
                    .arg(&(expert as i32))
                    .arg(&victim.map_or(-1, |value| value as i32))
                    .arg(&pointer)
                    .arg(&down)
                    .arg(&generation)
                    .launch(super::super::super::super::ops::common::grid(1, 1))?;
            }
        }
        let event = self.events.record(&self.transfers.h2d)?;
        self.physical[slot as usize].copy = Some(event.clone());
        self.physical[slot as usize].reader = None;
        self.physical[slot as usize].waited = false;
        if let Some(victim) = victim {
            self.published[offset + victim as usize] = 0;
        }
        self.published[offset + expert as usize] = generation;
        self.policy.record_copy(&[slot], event.id)?;
        Ok(event)
    }

    fn install(
        &mut self,
        layer: u32,
        expert: u32,
        victim: Option<u32>,
        slot: u32,
        generation: u64,
        source: MoveSource,
    ) -> Result<()> {
        let destination = self.physical[slot as usize].pointer;
        let staging = self.upload(layer, expert, destination, source)?;
        let event = self.publish(layer, expert, victim, slot, generation)?;
        if let MoveSource::Host(block) = source {
            self.transfers.copied_host(block, staging, &event);
        }
        Ok(())
    }

    pub(super) fn copy_filled_disk(
        &mut self,
        layer: u32,
        expert: u32,
        destination: u64,
        ring: u32,
    ) -> Result<()> {
        let on_peer = self
            .peer
            .as_ref()
            .is_some_and(|peer| layer >= peer.gpu0_layers);
        self.transfers.h2d.context().bind_to_thread()?;
        let ticket = self.events.claim()?;
        let sender = if on_peer {
            self.peer
                .as_ref()
                .context("peer slots missing")?
                .upload
                .clone()
        } else {
            self.transfers.h2d.clone()
        };
        let disk = self
            .disk
            .as_mut()
            .context("decode disk reader is owned by prefill IO")?;
        disk.guarded_copy(ring, &sender, ticket, |guard, ticket| {
            if on_peer {
                let peer = self.peer.as_ref().context("peer slots missing")?;
                peer.upload.context().bind_to_thread()?;
                submit_disk_copies(guard, destination, peer.upload.as_ref())
                    .context("copy native disk expert into its peer physical slot")?;
                peer.synced.record(&peer.upload)?;
                self.transfers.h2d.wait(&peer.synced)?;
                self.transfers.h2d.context().bind_to_thread()?;
            } else {
                submit_disk_copies(guard, destination, self.transfers.h2d.as_ref())
                    .context("copy native disk expert into its physical slot")?;
            }
            if let Some(index) = self
                .pending_admits
                .iter()
                .position(|admit| admit.layer == layer && admit.expert == expert)
            {
                let admit = self.pending_admits[index];
                if self.reserved_blocks.contains(&admit.block) {
                    anyhow::bail!(
                        "reserved host source: layer {layer} expert {} block {}",
                        admit.victim,
                        admit.block
                    );
                }
                self.transfers
                    .copy_host_block(admit.block, |dst| guard.copy_logical(dst))?;
                self.policy.commit_host_admit(admit)?;
                #[cfg(test)]
                super::super::super::models::deepseek::census_record(serde_json::json!({
                    "kind": "host_admit", "experts": self.catalogue.geometry().experts,
                    "layer": layer, "expert": expert, "bytes": self.catalogue.slot_bytes(),
                }));
                self.pending_admits.swap_remove(index);
            }
            ticket.event.record(&self.transfers.h2d)?;
            Ok(())
        })
    }

    pub(super) fn upload(
        &mut self,
        layer: u32,
        expert: u32,
        destination: u64,
        source: MoveSource,
    ) -> Result<Option<usize>> {
        let on_peer = self
            .peer
            .as_ref()
            .is_some_and(|peer| layer >= peer.gpu0_layers);
        self.transfers.h2d.context().bind_to_thread()?;
        let (pointer, staging) = match source {
            MoveSource::Host(block) => {
                let (pointer, staging) = self.transfers.source_host(block)?;
                (pointer, staging)
            }
            MoveSource::Disk => {
                let ring = {
                    let disk = self
                        .disk
                        .as_mut()
                        .context("decode disk reader is owned by prefill IO")?;
                    disk.read(layer, expert)?
                };
                self.copy_filled_disk(layer, expert, destination, ring)?;
                (0, None)
            }
        };
        if let MoveSource::Host(block) = source {
            let sender = if on_peer {
                &self.peer.as_ref().context("peer slots missing")?.upload
            } else {
                &self.transfers.h2d
            };
            self.transfers.wait_host(block, sender)?;
            self.transfers.arm(block, staging, sender)?;
            if on_peer {
                let peer = self.peer.as_ref().context("peer slots missing")?;
                peer.upload.context().bind_to_thread()?;
                // SAFETY: the source remains claimed or staged through the recorded copy.
                unsafe {
                    copy::htod_raw(
                        destination,
                        pointer as *const std::ffi::c_void,
                        usize::try_from(self.catalogue.slot_bytes())?,
                        peer.upload.as_ref(),
                    )
                }
                .context("copy native host expert into its peer physical slot")?;
                peer.synced.record(&peer.upload)?;
                self.transfers.h2d.wait(&peer.synced)?;
                self.transfers.h2d.context().bind_to_thread()?;
            } else {
                self.transfers.h2d.context().bind_to_thread()?;
                // SAFETY: the pinned source remains claimed or staged through the recorded copy.
                unsafe {
                    copy::htod_raw(
                        destination,
                        pointer as *const std::ffi::c_void,
                        usize::try_from(self.catalogue.slot_bytes())?,
                        self.transfers.h2d.as_ref(),
                    )
                }
                .context("copy native host expert into its physical slot")?;
            }
        }
        #[cfg(test)]
        super::super::super::models::deepseek::census_record(serde_json::json!({
            "kind": "htod", "experts": self.catalogue.geometry().experts,
            "layer": layer, "expert": expert, "disk": matches!(source, MoveSource::Disk),
            "bytes": self.catalogue.slot_bytes(),
        }));
        Ok(staging)
    }

    pub(super) fn apply_move(&mut self, movement: PromptMove) -> Result<()> {
        let physical = self
            .physical
            .get(movement.slot as usize)
            .context("move slot outside allocation")?;
        let lifetime = self.policy.reclaim(movement.slot)?;
        check_lifetime(
            lifetime,
            [
                physical.copy.as_ref().map(|t| t.id),
                physical.reader.as_ref().map(|t| t.id),
            ],
        )?;
        for id in lifetime.into_iter().flatten() {
            self.events.wait(&self.transfers.h2d, id)?;
            self.events.wait(&self.transfers.d2h, id)?;
        }
        if let Some(id) = movement.dest_wait {
            self.events.wait(&self.transfers.d2h, id)?;
        }
        if let Some(slot) = movement.chain_slot {
            let ticket = self
                .physical
                .get(slot as usize)
                .and_then(|slot| slot.copy.as_ref())
                .context("chained swap has no preceding copy")?;
            self.events.wait(&self.transfers.d2h, ticket.id)?;
        }
        let slot = self
            .physical
            .get_mut(movement.slot as usize)
            .context("expert move targets an unallocated physical slot")?;
        slot.copy = None;
        slot.reader = None;
        if let Some(block) = movement.dest_block {
            ensure!(
                movement.victim.is_some(),
                "expert move writes back without a victim"
            );
            let event = self.transfers.write_back(
                slot.pointer,
                block,
                usize::try_from(self.catalogue.slot_bytes())?,
                &mut self.events,
            )?;
            #[cfg(test)]
            super::super::super::models::deepseek::census_record(serde_json::json!({
                "kind": "dtoh", "experts": self.catalogue.geometry().experts,
                "layer": movement.layer, "expert": movement.victim,
                "host_block": block, "bytes": self.catalogue.slot_bytes(),
            }));
            self.transfers.h2d.wait(&event.event)?;
        }
        self.install(
            movement.layer,
            movement.expert,
            movement.victim,
            movement.slot,
            movement.generation,
            movement.source,
        )
    }
}
