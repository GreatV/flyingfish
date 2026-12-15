#[cfg(any(feature = "cuda", feature = "rocm"))]
use crate::backend::gpu::Device;
use crate::{
    backend::gpu::{CudaContext, CudaSlice, CudaStream, DevicePtr},
    experts::{
        arena::{HostBlocks, SlotLayout},
        catalogue::ExpertGeometry,
        plan::Capacity,
    },
};
use anyhow::{Context, Result, ensure};
#[cfg(feature = "cuda")]
use cudarc::driver::sys;
use half::bf16;
#[cfg(any(feature = "cuda", feature = "rocm"))]
use std::path::Path;
use std::sync::Arc;

/// Stable native expert slots, persistent staging and host data plus spare blocks.
pub struct ExpertStorage {
    layout: SlotLayout,
    down_offset: u64,
    pub(super) device: CudaSlice<bf16>,
    peer_device: Option<CudaSlice<bf16>>,
    host: Option<Arc<HostBlocks>>,
    context: Arc<CudaContext>,
    peer_context: Option<Arc<CudaContext>>,
    registered: bool,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) struct CohortStorage {
    storage: ExpertStorage,
    policy: crate::experts::runtime::Residency,
    catalogue: crate::experts::catalogue::ExpertCatalogue,
    disk: crate::experts::disk::DiskReader,
    backing: Option<crate::experts::arena::BlockLease>,
    pub(super) claims: Vec<crate::experts::arena::WriteClaim>,
    upload_unretired: bool,
    pub(super) ready: crate::backend::gpu::CudaEvent,
    readers: crate::backend::gpu::CudaEvent,
    upload: Arc<CudaStream>,
    host_blocks: u32,
    staging: u32,
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl CohortStorage {
    pub(crate) fn upload_residents<'a>(
        device: &Device,
        storage: &ExpertStorage,
        initial: &[Vec<u32>],
        slot_bytes: u64,
        mut read: impl FnMut(u32, u32) -> Result<crate::experts::disk::SlotLease<'a>>,
    ) -> Result<()> {
        let mut staging = crate::backend::gpu::copy::pinned_zeros::<bf16>(
            &device.ctx,
            usize::try_from(slot_bytes / 2)?,
        )?;
        let mut pending = false;
        let result = (|| -> Result<()> {
            for (layer, experts) in initial.iter().enumerate() {
                for &expert in experts {
                    let guard = read(layer as u32, expert)?;
                    if pending {
                        device.upload.synchronize()?;
                        pending = false;
                    }
                    guard.copy_logical(staging.as_mut_slice()?)?;
                    drop(guard);
                    let destination = storage.slot(layer as u32, expert)?.0;
                    let source = staging.as_slice()?;
                    pending = true;
                    // The shared pin stays immutable until this transfer retires.
                    unsafe {
                        crate::backend::gpu::copy::htod_async(destination, source, &device.upload)?
                    };
                }
            }
            Ok(())
        })();
        if pending && let Err(error) = device.upload.synchronize() {
            // An unretired DMA still owns this source.
            std::mem::forget(staging);
            let drain = format!("retire resident expert upload: {error}");
            return Err(match result {
                Err(cause) => cause.context(drain),
                Ok(()) => Err::<(), _>(error)
                    .context("retire resident expert upload")
                    .unwrap_err(),
            });
        }
        result
    }

    pub(crate) fn load(
        device: &Device,
        directory: &Path,
        catalogue: crate::experts::catalogue::ExpertCatalogue,
        capacity: &Capacity,
        admission: crate::experts::plan::Admission,
    ) -> Result<Self> {
        use crate::experts::{
            disk::DiskReader,
            runtime::{LoadInputs, Residency},
        };
        let geometry = catalogue.geometry();
        let initial: Vec<Vec<u32>> = capacity
            .slots_per_layer
            .iter()
            .map(|&count| (0..count).collect())
            .collect();
        let mut storage =
            ExpertStorage::new(&device.stream, &device.upload, None, geometry, capacity)?;
        if storage.host().is_some() {
            storage.register_host()?;
        }
        let disk = DiskReader::open(&catalogue, directory, 2)?;
        let (policy, loaded) = Residency::load(LoadInputs {
            geometry,
            capacity: capacity.clone(),
            admission,
            max_rows: capacity.wave_rows,
            initial: &initial,
            host: storage.host(),
            catalogue: &catalogue,
            reader: &disk,
        })?;
        Self::upload_residents(
            device,
            &storage,
            &initial,
            catalogue.slot_bytes(),
            |layer, expert| {
                let slot = disk.read_expert(layer, expert, &catalogue, catalogue.slot_bytes())?;
                disk.values(slot)
            },
        )?;
        let backing = storage
            .host()
            .map(|arena| arena.lease(&(0..capacity.host_blocks).collect::<Vec<_>>()))
            .transpose()?;
        let ready = device.ctx.new_event(None)?;
        ready.record(&device.upload)?;
        device.stream.wait(&ready)?;
        println!(
            "COHORT_STORAGE gpu_slots={} host_blocks={} staging_slots={} slot_bytes={} host_bytes={} disk_bytes={}",
            capacity.slots_total(),
            capacity.host_blocks,
            capacity.prefill_staging_slots,
            catalogue.slot_bytes(),
            loaded.host_bytes,
            capacity.disk_bytes
        );
        Ok(Self {
            storage,
            policy,
            catalogue,
            disk,
            backing,
            claims: Vec::with_capacity(capacity.prefill_staging_slots as usize),
            upload_unretired: false,
            ready,
            readers: device.ctx.new_event(None)?,
            upload: device.upload.clone(),
            host_blocks: capacity.host_blocks,
            staging: capacity.prefill_staging_slots,
        })
    }

    pub(crate) fn tier(&self, layer: u32, expert: u32) -> Result<crate::experts::plan::Tier> {
        self.policy.ledger().tier(layer, expert)
    }

    pub(crate) fn resident(&self, layer: u32, expert: u32) -> Result<(u64, u64)> {
        ensure!(
            self.tier(layer, expert)? == crate::experts::plan::Tier::Gpu,
            "cohort expert is not resident"
        );
        self.storage.slot(layer, expert)
    }

    pub(crate) fn wave_capacity(&self) -> u32 {
        self.staging
    }

    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn verify_tiers(&mut self, stream: &Arc<CudaStream>) -> Result<()> {
        use crate::experts::plan::Tier;
        let geometry = self.catalogue.geometry();
        let mut observed = vec![bf16::ZERO; self.catalogue.slot_bytes() as usize / 2];
        let mut controls = 0;
        for tier in [Tier::Gpu, Tier::Host, Tier::Disk] {
            let mut selected = None;
            for layer in 0..geometry.layers {
                for expert in 0..geometry.experts {
                    if self.tier(layer, expert)? == tier {
                        selected = Some((layer, expert));
                        break;
                    }
                }
                if selected.is_some() {
                    break;
                }
            }
            let (layer, expert) = selected.context("Runner FAIL forced tier unavailable")?;
            let address = if tier == Tier::Gpu {
                self.resident(layer, expert)?.0
            } else {
                self.stage(stream, layer, &[expert])?;
                self.staged(0)?.0
            };
            // The allocation and output span remain live through synchronization.
            unsafe { crate::backend::gpu::copy::dtoh_async(&mut observed, address, stream)? };
            stream.synchronize()?;
            let slot = self.disk.read_expert(
                layer,
                expert,
                &self.catalogue,
                self.catalogue.slot_bytes(),
            )?;
            let expected = self.disk.values(slot)?;
            let exact = observed.as_slice() == expected.values();
            let slot = self.disk.read_expert(
                layer,
                (expert + 1) % geometry.experts,
                &self.catalogue,
                self.catalogue.slot_bytes(),
            )?;
            let wrong = self.disk.values(slot)?;
            let detected = observed.as_slice() != wrong.values();
            controls += usize::from(detected);
            println!(
                "CLOVER_TIER {} tier={tier:?} layer={layer} expert={expert} exact={exact} wrong_expert_control={detected} bytes={}",
                if exact && detected { "PASS" } else { "DEFECT" },
                self.catalogue.slot_bytes()
            );
            ensure!(exact && detected, "Clover tier copy/index defect");
        }
        ensure!(controls == 3, "Clover tier controls incomplete");
        Ok(())
    }

    pub(crate) fn staged(&self, slot: u32) -> Result<(u64, u64)> {
        self.storage.staging(slot)
    }

    pub(crate) fn stage(
        &mut self,
        stream: &Arc<CudaStream>,
        layer: u32,
        experts: &[u32],
    ) -> Result<[u64; 2]> {
        ensure!(!self.upload_unretired, "cohort upload could not be retired");
        ensure!(
            !experts.is_empty() && experts.len() <= self.staging as usize,
            "cohort wave outside staging capacity"
        );
        self.ready.synchronize()?;
        self.claims.clear();
        self.readers.record(stream)?;
        self.upload.wait(&self.readers)?;
        let result = self.submit_wave(layer, experts);
        // The event covers every submitted prefix, including a wave that returned a read error.
        if let Err(record) = self.ready.record(&self.upload) {
            let mut failure = Err::<(), _>(record)
                .context("record cohort upload completion")
                .unwrap_err();
            if let Err(drain) = self.upload.synchronize() {
                self.upload_unretired = true;
                // The registered allocation has no proven completion, including at teardown.
                std::mem::forget(self.storage.host.take());
                failure = failure.context(format!("drain cohort upload: {drain}"));
            }
            return Err(match result {
                Ok(_) => failure,
                Err(error) => error.context(format!("{failure:#}")),
            });
        }
        let bytes = result?;
        stream.wait(&self.ready)?;
        Ok(bytes)
    }

    fn submit_wave(&mut self, layer: u32, experts: &[u32]) -> Result<[u64; 2]> {
        use crate::experts::plan::Tier;
        let mut bytes = [0u64; 2];
        for (slot, &expert) in experts.iter().enumerate() {
            let destination = self.storage.staging(slot as u32)?.0;
            match self.tier(layer, expert)? {
                Tier::Gpu => anyhow::bail!("resident expert requested as a staging miss"),
                Tier::Host => {
                    let block = self.policy.host_block(layer, expert)?;
                    let values = self
                        .backing
                        .as_ref()
                        .context("cohort host backing missing")?
                        .read(block)?;
                    // The immutable host lease spans every upload and GPU reader.
                    unsafe {
                        crate::backend::gpu::copy::htod_async(destination, values, &self.upload)?;
                    }
                    bytes[0] += self.catalogue.slot_bytes();
                }
                Tier::Disk => {
                    let arena = self
                        .storage
                        .host()
                        .context("cohort disk staging has no host arena")?;
                    let mut claim = arena.claim(self.host_blocks + slot as u32)?;
                    let disk_slot = self.disk.read_expert(
                        layer,
                        expert,
                        &self.catalogue,
                        self.catalogue.slot_bytes(),
                    )?;
                    let guard = self.disk.values(disk_slot)?;
                    guard.copy_logical(claim.slice()?)?;
                    drop(guard);
                    // The writer claim remains owned until ready synchronizes the upload.
                    let submitted = unsafe {
                        crate::backend::gpu::copy::htod_async(
                            destination,
                            claim.slice()?,
                            &self.upload,
                        )
                    };
                    self.claims.push(claim);
                    submitted?;
                    bytes[1] += self.catalogue.slot_bytes();
                }
            }
        }
        Ok(bytes)
    }
}

impl ExpertStorage {
    pub fn new(
        stream: &Arc<CudaStream>,
        upload: &Arc<CudaStream>,
        peer: Option<(&Arc<CudaStream>, &Arc<CudaStream>)>,
        geometry: ExpertGeometry,
        capacity: &Capacity,
    ) -> Result<Self> {
        ensure!(
            Arc::ptr_eq(stream.context(), upload.context()),
            "expert allocation streams have different contexts"
        );
        let down_offset = capacity.layout.down_offset();
        let layout = SlotLayout::new(geometry, capacity)?;
        let gpu0_bytes = layout.allocation_bytes()?;
        let peer_bytes = layout.peer_resident_bytes();
        #[cfg(feature = "rocm")]
        ensure!(
            peer.is_none() && peer_bytes == 0,
            "HIP expert peer storage is not implemented"
        );
        let host = (layout.host_blocks() > 0)
            .then(|| {
                HostBlocks::new(
                    layout.host_blocks(),
                    usize::try_from(capacity.slot_bytes() / 2)?,
                )
            })
            .transpose()?;
        let allocation = stream
            .alloc_zeros(gpu0_bytes / size_of::<bf16>())
            .with_context(|| {
                format!("allocate native expert slots and staging on GPU 0: bytes={gpu0_bytes}")
            })?;
        upload.wait(&stream.record_event(None)?)?;
        let (peer_device, peer_context) = if peer_bytes > 0 {
            let (peer_stream, peer_upload) =
                peer.context("peer expert bytes planned without a peer device stream")?;
            ensure!(
                Arc::ptr_eq(peer_stream.context(), peer_upload.context()),
                "peer expert allocation streams have different contexts"
            );
            let peer_alloc = peer_stream
                .alloc_zeros(peer_bytes / size_of::<bf16>())
                .with_context(|| {
                    format!("allocate native expert slots on peer GPU: bytes={peer_bytes}")
                })?;
            peer_upload.wait(&peer_stream.record_event(None)?)?;
            (Some(peer_alloc), Some(peer_stream.context().clone()))
        } else {
            (None, None)
        };
        Ok(Self {
            layout,
            down_offset,
            device: allocation,
            peer_device,
            host,
            context: stream.context().clone(),
            peer_context,
            registered: false,
        })
    }

    pub fn layout(&self) -> &SlotLayout {
        &self.layout
    }

    pub fn host(&self) -> Option<&Arc<HostBlocks>> {
        self.host.as_ref()
    }

    #[cfg(all(test, feature = "cuda"))]
    pub fn has_peer(&self) -> bool {
        self.peer_device.is_some()
    }

    fn native_pointers(&self, range: std::ops::Range<usize>) -> Result<(u64, u64)> {
        let peer_bytes = self.layout.peer_resident_bytes();
        let (base, local_start) = if range.end <= peer_bytes {
            let peer = self
                .peer_device
                .as_ref()
                .context("peer expert slot requested without peer allocation")?;
            ensure!(
                range.end <= peer.len() * size_of::<bf16>(),
                "peer expert range {range:?} exceeds peer allocation bytes={}",
                peer.len() * size_of::<bf16>()
            );
            let (base, _read) = peer.device_ptr(peer.stream());
            (base, range.start)
        } else {
            ensure!(
                range.start >= peer_bytes,
                "expert range {range:?} straddles peer boundary {peer_bytes}"
            );
            let local_start = range.start - peer_bytes;
            let local_end = range.end - peer_bytes;
            ensure!(
                local_end <= self.device.len() * size_of::<bf16>(),
                "native expert range {local_start}..{local_end} exceeds GPU 0 allocation bytes={}",
                self.device.len() * size_of::<bf16>()
            );
            let (base, _read) = self.device.device_ptr(self.device.stream());
            (base, local_start)
        };
        let gate_up = base
            .checked_add(local_start as u64)
            .context("native expert address overflow")?;
        let down = gate_up
            .checked_add(self.down_offset)
            .context("native down address overflow")?;
        Ok((gate_up, down))
    }

    /// Native gate-up/down addresses; both address the full slot for FP8.
    pub fn slot(&self, layer: u32, rank: u32) -> Result<(u64, u64)> {
        self.native_pointers(self.layout.resident_slot(layer, rank)?)
    }

    /// Native gate-up and down device addresses of one persistent staging slot.
    pub fn staging(&self, slot: u32) -> Result<(u64, u64)> {
        self.native_pointers(self.layout.staging_slot(slot)?)
    }

    /// The ledger must evict and claim every slot in this range before writes begin.
    pub fn borrowed_tail(&self, slots: u32) -> Result<(u64, usize)> {
        let range = self.layout.borrowed_tail(slots)?;
        let peer_bytes = self.layout.peer_resident_bytes();
        let local_start = range
            .start
            .checked_sub(peer_bytes)
            .context("borrowed tail lies inside peer expert range")?;
        let (base, _read) = self.device.device_ptr(self.device.stream());
        Ok((
            base.checked_add(local_start as u64)
                .context("borrowed span address overflow")?,
            range.len(),
        ))
    }

    /// Setup calls this only for a resource-profiled pinned host plan.
    pub fn register_host(&mut self) -> Result<()> {
        ensure!(!self.registered, "expert host arena is already registered");
        let host = self
            .host
            .as_ref()
            .context("cannot register an empty host expert arena")?;
        let (address, bytes) = host.host_span();
        self.context
            .bind_to_thread()
            .context("bind expert host registration context")?;
        // SAFETY: the exact owned allocation remains alive until unregister after all device uses.
        unsafe {
            #[cfg(feature = "cuda")]
            sys::cuMemHostRegister_v2(address as *mut std::ffi::c_void, bytes, 0)
                .result()
                .with_context(|| format!("register expert host arena: bytes={bytes}"))?;
            #[cfg(feature = "rocm")]
            self.context
                .register_host(address, bytes, false)
                .with_context(|| format!("register expert host arena: bytes={bytes}"))?;
        }
        self.registered = true;
        Ok(())
    }

    /// Completes all context readers and copies before releasing page-lock registration.
    #[cfg(all(test, feature = "cuda"))]
    pub(super) fn finish(&mut self) -> Result<()> {
        self.context
            .synchronize()
            .context("finish expert storage readers and copies")?;
        if let Some(peer_ctx) = &self.peer_context {
            peer_ctx
                .synchronize()
                .context("finish peer expert storage readers and copies")?;
        }
        if self.registered {
            let (address, bytes) = self
                .host
                .as_ref()
                .context("registered expert host arena missing")?
                .host_span();
            // SAFETY: context synchronization completed every device use of the live allocation.
            unsafe { sys::cuMemHostUnregister(address as *mut std::ffi::c_void).result() }
                .with_context(|| format!("unregister expert host arena: bytes={bytes}"))?;
            self.registered = false;
        }
        self.context
            .check_err()
            .context("expert storage deferred CUDA error")?;
        if let Some(peer_ctx) = &self.peer_context {
            peer_ctx
                .check_err()
                .context("peer expert storage deferred CUDA error")?;
        }
        Ok(())
    }
}

impl Drop for ExpertStorage {
    fn drop(&mut self) {
        let completion = (|| {
            self.context.synchronize()?;
            if let Some(peer) = &self.peer_context {
                peer.synchronize()?;
            }
            if self.registered
                && let Some(host) = &self.host
            {
                self.context.bind_to_thread()?;
                let (address, _) = host.host_span();
                #[cfg(feature = "cuda")]
                unsafe {
                    sys::cuMemHostUnregister(address as *mut std::ffi::c_void).result()?;
                }
                #[cfg(feature = "rocm")]
                unsafe {
                    self.context.unregister_host(address)?;
                }
            }
            Ok(())
        })();
        if completion.is_err() && self.registered {
            std::mem::forget(self.host.take());
        }
        self.context.record_err(completion);
    }
}
