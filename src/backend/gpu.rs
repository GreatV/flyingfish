//! Host objects selected at compile time; operator sources are shared.
#[cfg(feature = "rocm")]
pub(crate) use hip::EVENT_DISABLE_TIMING;
#[cfg(feature = "rocm")]
pub use hip::{
    Context as CudaContext, DevicePtr, DevicePtrMut, DeviceRepr, Event as CudaEvent,
    Function as CudaFunction, Graph as CudaGraph, LaunchConfig, Module as CudaModule,
    PinnedHostSlice, PushKernelArg, Slice as CudaSlice, Stream as CudaStream, ValidAsZeroBits,
    View as CudaView, ViewMut as CudaViewMut,
};
#[cfg(feature = "cuda")]
pub(crate) const EVENT_DISABLE_TIMING: cudarc::driver::sys::CUevent_flags =
    cudarc::driver::sys::CUevent_flags::CU_EVENT_DISABLE_TIMING;
#[cfg(feature = "cuda")]
pub use self::ops::linear::skinny_fault::Graph as CudaGraph;
#[cfg(feature = "cuda")]
pub use cudarc::driver::{
    CudaContext, CudaEvent, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, CudaViewMut,
    DevicePtr, DevicePtrMut, DeviceRepr, LaunchConfig, PinnedHostSlice, PushKernelArg,
    ValidAsZeroBits,
};

pub(crate) fn grow_workspace(
    stream: &std::sync::Arc<CudaStream>,
    workspace: &std::cell::RefCell<CudaSlice<u8>>,
    bytes: usize,
) -> anyhow::Result<()> {
    if bytes > workspace.borrow().len() {
        let replacement = stream.alloc_zeros::<u8>(bytes)?;
        *workspace.borrow_mut() = replacement;
    }
    Ok(())
}

pub(crate) mod calibrate;
pub(crate) mod contracts;
pub(crate) mod copy;
pub(crate) mod cubin;
pub(crate) mod engine;
#[cfg(feature = "rocm")]
pub mod hip;
pub(crate) mod models;
pub(crate) mod ops;
pub(crate) mod profile;
#[cfg(test)]
pub(in crate::backend::gpu) mod testing;
#[cfg(any(feature = "cuda", test))]
pub(crate) mod tma;
pub(crate) mod weights;

#[cfg(feature = "cuda")]
use crate::backend::setup::CacheKey;
use crate::backend::setup::DeviceInfo;
use anyhow::{Context, Result, ensure};
use std::sync::Arc;

pub(crate) use cubin::optin_shared_bytes;

#[cfg(feature = "cuda")]
fn memory_bandwidth(ctx: &CudaContext) -> Result<f64> {
    use cudarc::driver::sys::CUdevice_attribute as A;
    let clock_khz = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE)?;
    let bus_bits = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH)?;
    crate::backend::setup::memory_bytes_per_second((clock_khz, bus_bits), cubin::unified_pool(ctx)?)
}

/// One memory pool of host and device, or two: an integrated device reads the two pageable
/// attributes, then its total memory against the host's `MemTotal`.
#[cfg(feature = "cuda")]
fn sense_unified_pool(ctx: &Arc<CudaContext>) -> Result<bool> {
    use cudarc::driver::sys::CUdevice_attribute as A;
    if ctx.attribute(A::CU_DEVICE_ATTRIBUTE_INTEGRATED)? == 0 {
        return Ok(false);
    }
    let pageable_access = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS)? != 0;
    let host_page_tables =
        ctx.attribute(A::CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES)? != 0;
    let mut device_total = 0usize;
    unsafe { cudarc::driver::sys::cuDeviceTotalMem_v2(&mut device_total, ctx.cu_device()) }
        .result()?;
    let host_total = crate::backend::setup::host_total(std::path::Path::new("/"))?;
    crate::backend::setup::unified_pool_from(
        (true, pageable_access, host_page_tables),
        (device_total as u64, host_total),
    )
}

/// One memory pool of host and device, or two: an integrated HIP device registers the host memory its
/// kernels read, and its pool total stands against the host's `MemTotal`.
#[cfg(feature = "rocm")]
fn sense_unified_pool(ctx: &Arc<CudaContext>) -> Result<bool> {
    let properties = &ctx.properties;
    let host_total = crate::backend::setup::host_total(std::path::Path::new("/"))?;
    crate::backend::setup::apu_pool_from(
        (properties.integrated, properties.host_register_supported),
        (properties.pool_total_bytes, host_total),
    )
}

/// The function's dynamic shared memory limit becomes at least `bytes`; it is never lowered.
/// The holders of one kernel share its function, so a smaller request keeps the larger limit, and
/// the read of the limit and its raise never interleave with another thread's.
pub(crate) fn set_max_dynamic_shared_bytes(function: &CudaFunction, bytes: u32) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        use cudarc::driver::sys::CUfunction_attribute_enum as Attribute;
        static LIMIT_RAISE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _raise = LIMIT_RAISE
            .lock()
            .map_err(|_| anyhow::anyhow!("dynamic shared memory limit mutex poisoned"))?;
        let current =
            function.get_attribute(Attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)?;
        if i64::from(bytes) > i64::from(current) {
            function.set_attribute(
                Attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                i32::try_from(bytes)?,
            )?;
        }
        Ok(())
    }
    #[cfg(feature = "rocm")]
    {
        function.set_max_dynamic_shared_bytes(bytes as usize)
    }
}

#[derive(Clone)]
pub struct Device {
    #[cfg(feature = "cuda")]
    key: CacheKey,
    pub info: DeviceInfo,
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    pub upload: Arc<CudaStream>,
}

/// The granularity the driver recommends for a pinned allocation on the context's device.
#[cfg(feature = "cuda")]
fn allocation_granularity(ctx: &Arc<CudaContext>) -> Result<usize> {
    use cudarc::driver::sys::{self, CUmemAllocationGranularity_flags as G};
    #[repr(C)]
    struct DeviceLocation {
        type_: sys::CUmemLocationType,
        id: std::ffi::c_int,
    }
    const _: () =
        assert!(std::mem::size_of::<DeviceLocation>() == std::mem::size_of::<sys::CUmemLocation>());
    const _: () = assert!(
        std::mem::align_of::<DeviceLocation>() == std::mem::align_of::<sys::CUmemLocation>()
    );
    let mut properties: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
    properties.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
    properties.location = unsafe {
        std::mem::transmute::<DeviceLocation, sys::CUmemLocation>(DeviceLocation {
            type_: sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE,
            id: ctx.cu_device(),
        })
    };
    let mut granularity = 0;
    unsafe {
        sys::cuMemGetAllocationGranularity(
            &mut granularity,
            &properties,
            G::CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
        )
        .result()?;
    }
    Ok(granularity)
}

pub(crate) fn max_grid_dim(ctx: &Arc<CudaContext>) -> Result<[u32; 3]> {
    #[cfg(feature = "cuda")]
    let raw = {
        use cudarc::driver::sys::CUdevice_attribute as A;
        [
            ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X)?,
            ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y)?,
            ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z)?,
        ]
    };
    #[cfg(feature = "rocm")]
    let raw = [
        ctx.properties.max_grid_x,
        ctx.properties.max_grid_y,
        ctx.properties.max_grid_z,
    ];
    let dims = [
        u32::try_from(raw[0])?,
        u32::try_from(raw[1])?,
        u32::try_from(raw[2])?,
    ];
    ensure!(
        dims.iter().all(|&d| d > 0),
        "device grid limits must be positive"
    );
    Ok(dims)
}

pub(crate) fn device_info(ctx: &Arc<CudaContext>) -> Result<DeviceInfo> {
    #[cfg(feature = "cuda")]
    {
        use cudarc::driver::sys::CUdevice_attribute as A;
        let sm = cubin::capability(ctx)?;
        let clock_khz = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_CLOCK_RATE)?;
        ensure!(
            clock_khz > 0,
            "CUDA device {} reported invalid clock={clock_khz} kHz",
            ctx.ordinal()
        );
        let memory_bytes_per_second = memory_bandwidth(ctx)?;
        let info = DeviceInfo {
            name: ctx.name()?,
            arch: crate::backend::setup::DeviceArchitecture::Cuda(sm),
            sms: usize::try_from(ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?)?,
            l2_bytes: usize::try_from(ctx.attribute(A::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)?)?,
            cooperative: ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH)? != 0,
            optin_shared_bytes: optin_shared_bytes(ctx)?,
            warp: usize::try_from(ctx.attribute(A::CU_DEVICE_ATTRIBUTE_WARP_SIZE)?)?,
            max_threads: u32::try_from(
                ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?,
            )?,
            shared_bytes: usize::try_from(
                ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)?,
            )?,
            sm_shared_bytes: usize::try_from(
                ctx.attribute(A::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)?,
            )?,
            clock_khz,
            memory_bytes_per_second,
        };
        ensure!(
            info.sms > 0
                && info.warp > 0
                && info.max_threads > 0
                && info.shared_bytes > 0
                && info.sm_shared_bytes > 0,
            "device resource limits must be positive: sms={} warp={} max_threads={} shared_bytes={} sm_shared_bytes={}",
            info.sms,
            info.warp,
            info.max_threads,
            info.shared_bytes,
            info.sm_shared_bytes
        );
        Ok(info)
    }
    #[cfg(feature = "rocm")]
    {
        ctx.device_info()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KernelResources {
    pub(crate) registers: i32,
    pub(crate) local_bytes: i32,
    pub(crate) static_shared_bytes: i32,
    pub(crate) dynamic_shared_bytes: u32,
    pub(crate) max_threads_per_block: i32,
    pub(crate) resident_blocks: usize,
}

impl KernelResources {
    pub(crate) fn attributes(function: &CudaFunction, dynamic_shared_bytes: u32) -> Result<Self> {
        #[cfg(feature = "cuda")]
        let (registers, local_bytes, static_shared_bytes, max_threads_per_block) = {
            use cudarc::driver::sys::CUfunction_attribute as F;
            (
                function.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?,
                function.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?,
                function.get_attribute(F::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?,
                function.get_attribute(F::CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK)?,
            )
        };
        #[cfg(feature = "rocm")]
        let (registers, local_bytes, static_shared_bytes, max_threads_per_block) = (
            function.registers_per_thread()?,
            function.local_size_bytes()?,
            function.shared_size_bytes()?,
            function.max_threads_per_block()?,
        );
        Ok(Self {
            registers,
            local_bytes,
            static_shared_bytes,
            dynamic_shared_bytes,
            max_threads_per_block,
            resident_blocks: 0,
        })
    }

    pub(crate) fn query(
        function: &CudaFunction,
        info: &DeviceInfo,
        block_threads: u32,
        dynamic_shared_bytes: u32,
    ) -> Result<Self> {
        let mut res = Self::attributes(function, dynamic_shared_bytes)?;
        let can_query_occupancy = block_threads > 0
            && block_threads <= info.max_threads
            && i32::try_from(block_threads).is_ok_and(|t| t <= res.max_threads_per_block)
            && res
                .total_shared_bytes()
                .is_some_and(|total| total <= info.shared_bytes);
        if can_query_occupancy {
            res.resident_blocks = function.occupancy_max_active_blocks_per_multiprocessor(
                block_threads,
                dynamic_shared_bytes as usize,
                None,
            )? as usize;
        }
        Ok(res)
    }

    pub(crate) fn total_shared_bytes(self) -> Option<usize> {
        usize::try_from(self.static_shared_bytes)
            .ok()?
            .checked_add(self.dynamic_shared_bytes as usize)
    }

    pub(crate) fn fits(self, info: &DeviceInfo, block_threads: u32, target_blocks: usize) -> bool {
        let Ok(threads) = i32::try_from(block_threads) else {
            return false;
        };
        let Some(total_shared) = self.total_shared_bytes() else {
            return false;
        };
        let min_blocks = info.derived_min_blocks(target_blocks, total_shared);
        self.registers > 0
            && self.registers <= 255
            && self.local_bytes == 0
            && block_threads > 0
            && block_threads <= info.max_threads
            && self.max_threads_per_block >= threads
            && total_shared <= info.shared_bytes
            && min_blocks > 0
            && self.resident_blocks >= min_blocks
    }
}

/// # Safety
/// `callback` and `data` must be host-safe and stay valid until the queued callback returns.
#[cfg(test)]
pub(crate) unsafe fn launch_host_func(
    stream: &Arc<CudaStream>,
    callback: unsafe extern "C" fn(*mut std::ffi::c_void),
    data: *mut std::ffi::c_void,
) -> Result<()> {
    stream.context().bind_to_thread()?;
    unsafe {
        #[cfg(feature = "cuda")]
        cudarc::driver::sys::cuLaunchHostFunc(stream.cu_stream(), Some(callback), data).result()?;
        #[cfg(feature = "rocm")]
        {
            unsafe extern "C" {
                fn hipLaunchHostFunc(
                    stream: *mut std::ffi::c_void,
                    callback: unsafe extern "C" fn(*mut std::ffi::c_void),
                    data: *mut std::ffi::c_void,
                ) -> i32;
            }
            let status = hipLaunchHostFunc(stream.raw(), callback, data);
            ensure!(status == 0, "HIP host callback status={status}");
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn reset_default_mem_pool_peak(ctx: &CudaContext) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        use cudarc::driver::sys::{self, CUmemPool_attribute};
        let mut pool = std::ptr::null_mut();
        let mut zero = 0u64;
        unsafe {
            sys::cuDeviceGetDefaultMemPool(&mut pool, ctx.cu_device()).result()?;
            sys::cuMemPoolSetAttribute(
                pool,
                CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH,
                (&mut zero as *mut u64).cast(),
            )
            .result()?;
        }
        Ok(())
    }
    #[cfg(feature = "rocm")]
    {
        ctx.reset_default_mem_pool_peak()
    }
}

#[cfg(test)]
pub(crate) fn default_mem_pool_peak(ctx: &CudaContext) -> Result<(u64, u64)> {
    #[cfg(feature = "cuda")]
    {
        use cudarc::driver::sys::{self, CUmemPool_attribute};
        let used = default_mem_pool_used(ctx)?;
        let mut pool = std::ptr::null_mut();
        let mut peak = 0u64;
        unsafe {
            sys::cuDeviceGetDefaultMemPool(&mut pool, ctx.cu_device()).result()?;
            sys::cuMemPoolGetAttribute(
                pool,
                CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH,
                (&mut peak as *mut u64).cast(),
            )
            .result()?;
        }
        Ok((used, peak))
    }
    #[cfg(feature = "rocm")]
    {
        ctx.default_mem_pool_peak()
    }
}

/// Bytes the device's default memory pool holds for this process now.
pub(crate) fn default_mem_pool_used(ctx: &CudaContext) -> Result<u64> {
    #[cfg(feature = "cuda")]
    {
        use cudarc::driver::sys::{self, CUmemPool_attribute};
        let mut pool = std::ptr::null_mut();
        let mut used = 0u64;
        unsafe {
            sys::cuDeviceGetDefaultMemPool(&mut pool, ctx.cu_device()).result()?;
            sys::cuMemPoolGetAttribute(
                pool,
                CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
                (&mut used as *mut u64).cast(),
            )
            .result()?;
        }
        Ok(used)
    }
    #[cfg(feature = "rocm")]
    {
        Ok(ctx.default_mem_pool_peak()?.0)
    }
}

/// Free bytes of a device once the free segments of a default memory pool count as free: its reserved memory
/// less its used memory, both 0 for a pool that holds nothing.
pub(crate) fn free_with_pool(free: usize, reserved: u64, used: u64) -> usize {
    free.saturating_add(usize::try_from(reserved.saturating_sub(used)).unwrap_or(usize::MAX))
}

/// Reserved and used memory of the default memory pool of the context's device under a release threshold
/// above zero, (0, 0) otherwise. No pool is held on HIP.
pub(crate) fn default_pool_held(ctx: &CudaContext) -> Result<(u64, u64)> {
    #[cfg(feature = "cuda")]
    {
        use cudarc::driver::sys::{self, CUmemPool_attribute};
        let mut pool = std::ptr::null_mut();
        let mut threshold = 0u64;
        let mut held = (0u64, 0u64);
        unsafe {
            sys::cuDeviceGetDefaultMemPool(&mut pool, ctx.cu_device()).result()?;
            sys::cuMemPoolGetAttribute(
                pool,
                CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                (&mut threshold as *mut u64).cast(),
            )
            .result()?;
            if threshold > 0 {
                sys::cuMemPoolGetAttribute(
                    pool,
                    CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
                    (&mut held.0 as *mut u64).cast(),
                )
                .result()?;
                sys::cuMemPoolGetAttribute(
                    pool,
                    CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
                    (&mut held.1 as *mut u64).cast(),
                )
                .result()?;
            }
        }
        Ok(held)
    }
    #[cfg(feature = "rocm")]
    {
        let _ = ctx;
        Ok((0, 0))
    }
}

#[cfg(feature = "cuda")]
fn set_default_pool_release_threshold(ctx: &CudaContext, bytes: usize) -> Result<()> {
    use cudarc::driver::sys::{self, CUmemPool_attribute};
    let mut threshold = u64::try_from(bytes)?;
    let mut pool = std::ptr::null_mut();
    unsafe {
        sys::cuDeviceGetDefaultMemPool(&mut pool, ctx.cu_device()).result()?;
        sys::cuMemPoolSetAttribute(
            pool,
            CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
            (&mut threshold as *mut u64).cast(),
        )
        .result()?;
    }
    Ok(())
}

/// The default memory pool of a device under a release threshold: its free blocks return to the device only
/// beyond the threshold. Dropped, the threshold is 0 again and the pool is trimmed.
#[cfg(feature = "cuda")]
pub(crate) struct DefaultPoolHold<'a> {
    ctx: &'a CudaContext,
}

#[cfg(feature = "cuda")]
impl Device {
    /// The default memory pool of the device holds its free blocks up to `threshold` bytes until the hold is dropped.
    pub(crate) fn hold_default_pool(&self, threshold: usize) -> Result<DefaultPoolHold<'_>> {
        set_default_pool_release_threshold(&self.ctx, threshold)?;
        #[cfg(test)]
        {
            let (free, total) = self.ctx.mem_get_info()?;
            eprintln!("DEFAULT_POOL_HOLD threshold={threshold} free={free} total={total}");
        }
        Ok(DefaultPoolHold { ctx: &self.ctx })
    }
}

#[cfg(feature = "cuda")]
impl Drop for DefaultPoolHold<'_> {
    fn drop(&mut self) {
        use cudarc::driver::sys;
        let began = std::time::Instant::now();
        let held = default_pool_held(self.ctx)
            .map(|(reserved, used)| reserved.saturating_sub(used))
            .unwrap_or(0);
        let mut pool = std::ptr::null_mut();
        let outcome = (|| -> Result<()> {
            set_default_pool_release_threshold(self.ctx, 0)?;
            unsafe {
                sys::cuDeviceGetDefaultMemPool(&mut pool, self.ctx.cu_device()).result()?;
                sys::cuMemPoolTrimTo(pool, 0).result()?;
            }
            Ok(())
        })();
        let ms = began.elapsed().as_secs_f64() * 1e3;
        match outcome {
            Ok(()) => {
                #[cfg(test)]
                eprintln!("DEFAULT_POOL_RELEASE ms={ms:.1} held={held}");
            }
            Err(error) => eprintln!("DEFAULT_POOL_RELEASE ms={ms:.1} held={held} error={error:#}"),
        }
    }
}

impl Device {
    /// Bytes the default memory pool holds for this process now.
    pub(crate) fn memory_used(&self) -> Result<usize> {
        Ok(usize::try_from(default_mem_pool_used(&self.ctx)?)?)
    }

    /// Free bytes of the device and its physical total. The free segments of a held default memory pool count
    /// as free.
    pub(crate) fn free_bytes(&self) -> Result<(usize, usize)> {
        let (free, total) = self.ctx.mem_get_info()?;
        let (reserved, used) = default_pool_held(&self.ctx)?;
        Ok((free_with_pool(free, reserved, used), total))
    }

    pub(crate) fn workspace_budget(
        &self,
        initial_free: usize,
        initial_used: usize,
        limit: usize,
        live_bytes: usize,
    ) -> Result<usize> {
        self.stream.synchronize()?;
        let (free, total) = self.free_bytes()?;
        ensure!(limit > 0 && limit <= total, "invalid device memory limit");
        // One pool shared with the host: its free bytes move with every other consumer, so the bytes this
        // process allocated are read from the default memory pool and the cap is the planner's sensed
        // available. The free segments of a held pool count as free.
        let unified = self.unified_pool()?;
        let allocated = if unified {
            self.memory_used()?.saturating_sub(initial_used)
        } else {
            initial_free.saturating_sub(free)
        };
        let cap = if unified { self.pool_memory()?.0 } else { free };
        let available = limit
            .checked_sub(allocated)
            .context("device allocations exceed memory limit")?
            .min(cap);
        available
            .checked_sub(live_bytes)
            .with_context(|| format!("live arrays need {live_bytes} bytes; available {available}"))
    }

    /// Device-available bytes, physical total and the part available only through the driver pool.
    pub(crate) fn pool_memory(&self) -> Result<(usize, usize, usize)> {
        let (device_free, total) = self.ctx.mem_get_info()?;
        #[cfg(feature = "cuda")]
        if cubin::unified_pool(&self.ctx)? {
            let gb10 = self.info.arch == crate::backend::setup::DeviceArchitecture::Cuda(121);
            let (host, credit) =
                crate::backend::setup::memory_available(std::path::Path::new("/"), gb10)?;
            let host = usize::try_from(host)?.min(total);
            let credit = usize::try_from(credit)?.min(total - host);
            return Ok((host + credit, total, credit));
        }
        #[cfg(feature = "rocm")]
        if cubin::unified_pool(&self.ctx)? {
            let host_total = crate::backend::setup::host_total(std::path::Path::new("/"))?;
            let host_available = crate::backend::setup::host_memory(std::path::Path::new("/"))?;
            return crate::backend::setup::apu_pool_memory(
                (device_free, total),
                (host_available, host_total),
            );
        }
        Ok((device_free, total, 0))
    }

    /// One memory pool of host and device on this context's device.
    pub(crate) fn unified_pool(&self) -> Result<bool> {
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        return cubin::unified_pool(&self.ctx);
        #[cfg(not(any(feature = "cuda", feature = "rocm")))]
        Ok(false)
    }

    /// Bytes the driver rounds a pinned device allocation up to on this device.
    pub(crate) fn allocation_granularity(&self) -> Result<usize> {
        #[cfg(feature = "cuda")]
        return allocation_granularity(&self.ctx);
        #[cfg(feature = "rocm")]
        return self.ctx.allocation_granularity();
        #[cfg(not(any(feature = "cuda", feature = "rocm")))]
        Ok(0)
    }

    #[cfg(feature = "cuda")]
    pub fn new(ordinal: usize) -> Result<Self> {
        ensure!(
            std::panic::catch_unwind(|| unsafe { cudarc::driver::sys::culib() }).is_ok(),
            "CUDA backend unavailable: initialize retained CUDA driver library"
        );
        ensure!(
            std::panic::catch_unwind(|| unsafe { cudarc::cublas::sys::culib() }).is_ok(),
            "CUDA backend unavailable: initialize retained cuBLAS library"
        );
        ensure!(
            std::panic::catch_unwind(|| unsafe { cudarc::cublaslt::sys::culib() }).is_ok(),
            "CUDA backend unavailable: initialize retained cuBLASLt library"
        );
        let ctx = CudaContext::new(ordinal)
            .with_context(|| format!("CUDA backend unavailable: initialize device {ordinal}"))?;
        cubin::record_device(&ctx)?;
        let sm = cubin::capability(&ctx)?;
        cubin::check(sm)?;
        eprintln!("cuda_sm={sm} native cubins selected");
        let info = device_info(&ctx)?;
        let stream = ctx.new_stream()?;
        let upload = ctx.new_stream()?;
        let key = calibrate::key(&ctx)?;
        Ok(Self {
            key,
            info,
            ctx,
            stream,
            upload,
        })
    }

    #[cfg(feature = "cuda")]
    pub fn peer(&self) -> Result<Option<Self>> {
        Ok(self.peer_with_unsupported_sm()?.0)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn peer_with_unsupported_sm(&self) -> Result<(Option<Self>, Option<u32>)> {
        #[cfg(test)]
        if DISABLE_PEER.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok((None, None));
        }
        if self.ctx.ordinal() != 0 || CudaContext::device_count()? <= 1 {
            return Ok((None, None));
        }
        use cudarc::driver::sys::CUdevice_attribute as A;
        let dev = cudarc::driver::result::device::get(1)
            .context("CUDA backend unavailable: get device 1")?;
        // SAFETY: `dev` is returned by `cuDeviceGet(1)` on an initialized CUDA driver.
        let capability = unsafe {
            cudarc::driver::result::device::get_attribute(
                dev,
                A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
            )
            .and_then(|major| {
                let minor = cudarc::driver::result::device::get_attribute(
                    dev,
                    A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                )?;
                Ok((major, minor))
            })
            .context("CUDA backend unavailable: query device 1 capability")
        };
        if let Err(sm) = check_peer_capability(capability)? {
            return Ok((None, Some(sm)));
        }
        let peer = Self::new(1)?;
        let mut can_0_to_1 = 0i32;
        let mut can_1_to_0 = 0i32;
        unsafe {
            cudarc::driver::sys::cuDeviceCanAccessPeer(
                &mut can_0_to_1,
                self.ctx.cu_device(),
                peer.ctx.cu_device(),
            )
            .result()?;
            cudarc::driver::sys::cuDeviceCanAccessPeer(
                &mut can_1_to_0,
                peer.ctx.cu_device(),
                self.ctx.cu_device(),
            )
            .result()?;
        }
        let can_access_peer = [can_0_to_1 != 0, can_1_to_0 != 0];
        verify_peer_transport(self, &peer, can_access_peer, None)?;
        eprintln!(
            "{}",
            serde_json::json!({
                "cuda_peer_topology": {
                    "can_access_peer_0_to_1": can_access_peer[0],
                    "can_access_peer_1_to_0": can_access_peer[1],
                    "peer_access_enabled": false,
                    "decode_transport": "captured_portable_bounce",
                    "prefill_transport": "driver_staged_peer_memcpy",
                    "verified_bounce_bytes": PEER_VERIFY_BOUNCE_BYTES,
                    "verified_peer_memcpy_bytes": PEER_VERIFY_MEMCPY_BYTES,
                }
            })
        );
        self.ctx.bind_to_thread()?;
        Ok((Some(peer), None))
    }

    #[cfg(feature = "cuda")]
    pub fn finish_upload(&self) -> Result<()> {
        let event = self
            .upload
            .record_event(Some(crate::backend::gpu::EVENT_DISABLE_TIMING))?;
        self.stream.wait(&event)?;
        self.stream.synchronize()?;
        unsafe {
            self.ctx.disable_event_tracking();
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
const PEER_VERIFY_BOUNCE_BYTES: usize = 65_536;
#[cfg(feature = "cuda")]
const PEER_VERIFY_MEMCPY_BYTES: usize = 4 * 1024 * 1024;

#[cfg(feature = "cuda")]
fn check_peer_capability(capability: Result<(i32, i32)>) -> Result<std::result::Result<u32, u32>> {
    let (major, minor) = capability?;
    ensure!(
        (1..=99).contains(&major) && (0..=9).contains(&minor),
        "invalid CUDA compute capability {major}.{minor}"
    );
    let sm = (major * 10 + minor) as u32;
    if cubin::check(sm).is_ok() {
        Ok(Ok(sm))
    } else {
        Ok(Err(sm))
    }
}

#[cfg(feature = "cuda")]
struct PortableVerifyBounce(*mut u8);

#[cfg(feature = "cuda")]
impl PortableVerifyBounce {
    fn new(bytes: usize) -> Result<Self> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: CU_MEMHOSTALLOC_PORTABLE maps the pinned host region into all CUDA contexts.
        unsafe {
            cudarc::driver::sys::cuMemHostAlloc(
                &mut raw,
                bytes,
                cudarc::driver::sys::CU_MEMHOSTALLOC_PORTABLE,
            )
            .result()
            .context("cuMemHostAlloc peer transport verifier")?;
            std::ptr::write_bytes(raw.cast::<u8>(), 0, bytes);
        }
        Ok(Self(raw.cast::<u8>()))
    }

    fn send_ptr(&self) -> *mut std::ffi::c_void {
        self.0.cast()
    }

    fn recv_ptr(&self, offset: usize) -> *mut std::ffi::c_void {
        // SAFETY: caller allocates 2 * offset bytes.
        unsafe { self.0.add(offset).cast() }
    }
}

#[cfg(feature = "cuda")]
impl Drop for PortableVerifyBounce {
    fn drop(&mut self) {
        // SAFETY: pointer comes from cuMemHostAlloc and streams are synchronized before drop.
        unsafe {
            let _ = cudarc::driver::sys::cuMemFreeHost(self.0.cast());
        }
    }
}

#[cfg(feature = "cuda")]
fn peer_verify_pattern(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| ((i.wrapping_mul(131).wrapping_add(17)) ^ (i >> 7) ^ (i >> 15) ^ (i >> 23)) as u8)
        .collect()
}

#[cfg(feature = "cuda")]
fn check_peer_roundtrip_bytes(
    form: &str,
    expected: &[u8],
    actual: &[u8],
    can_access_peer: [bool; 2],
) -> Result<()> {
    ensure!(
        expected.len() == actual.len(),
        "peer transport verification length mismatch form={form} expected={} actual={}",
        expected.len(),
        actual.len()
    );
    let mut first = None;
    let mut mismatches = 0usize;
    for (idx, (&exp, &got)) in expected.iter().zip(actual).enumerate() {
        if exp != got {
            mismatches += 1;
            if first.is_none() {
                first = Some((idx, exp, got));
            }
        }
    }
    if let Some((offset, exp, got)) = first {
        anyhow::bail!(
            "peer transport verification failed form={form} first_offset={offset} expected={exp:#04x} got={got:#04x} mismatch_bytes={mismatches}/{} can_access_peer={can_access_peer:?} peer_access_enabled=false",
            expected.len()
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn assert_peer_access_disabled(
    dev0: &Device,
    dev1: &Device,
    can_access_peer: [bool; 2],
) -> Result<()> {
    use cudarc::driver::sys::cudaError_enum as E;
    let mut enabled_dir = None;
    for (src_ord, src, dst_ord, dst) in [
        (0usize, &dev0.ctx, 1usize, &dev1.ctx),
        (1usize, &dev1.ctx, 0usize, &dev0.ctx),
    ] {
        src.bind_to_thread()?;
        // SAFETY: both contexts are live and bound on this thread as required by cuCtxDisablePeerAccess.
        let status = unsafe { cudarc::driver::sys::cuCtxDisablePeerAccess(dst.cu_ctx()) };
        match status {
            E::CUDA_ERROR_PEER_ACCESS_NOT_ENABLED => {}
            E::CUDA_SUCCESS => {
                if enabled_dir.is_none() {
                    enabled_dir = Some((src_ord, dst_ord));
                }
            }
            other => {
                let _ = dev0.ctx.bind_to_thread();
                return other.result().with_context(|| {
                    format!("cuCtxDisablePeerAccess guard failed on {src_ord}->{dst_ord}")
                });
            }
        }
    }
    dev0.ctx.bind_to_thread()?;
    if let Some((src_ord, dst_ord)) = enabled_dir {
        anyhow::bail!(
            "direct peer access was enabled on context {src_ord}->{dst_ord} (can_access_peer={can_access_peer:?}); direct peer access is forbidden"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn verify_peer_transport(
    dev0: &Device,
    dev1: &Device,
    can_access_peer: [bool; 2],
    plant_flip: Option<usize>,
) -> Result<()> {
    use cudarc::driver::DevicePtr;
    assert_peer_access_disabled(dev0, dev1, can_access_peer)?;
    let expected = peer_verify_pattern(PEER_VERIFY_MEMCPY_BYTES);

    {
        let bounce = PortableVerifyBounce::new(PEER_VERIFY_BOUNCE_BYTES * 2)?;
        let d0 = dev0
            .stream
            .clone_htod(&expected[..PEER_VERIFY_BOUNCE_BYTES])?;
        let d1 = dev1.stream.alloc_zeros::<u8>(PEER_VERIFY_BOUNCE_BYTES)?;
        let fork = dev0.ctx.new_event(Some(
            cudarc::driver::sys::CUevent_flags::CU_EVENT_DISABLE_TIMING,
        ))?;
        let join = dev1.ctx.new_event(Some(
            cudarc::driver::sys::CUevent_flags::CU_EVENT_DISABLE_TIMING,
        ))?;
        dev0.stream.synchronize()?;
        dev1.stream.synchronize()?;
        dev0.ctx.bind_to_thread()?;
        let d0_ptr = d0.device_ptr(&dev0.stream).0;
        let d1_ptr = d1.device_ptr(&dev1.stream).0;
        dev0.stream
            .begin_capture(
                cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            )
            .context("cuStreamBeginCapture peer bounce verifier")?;
        let captured_launch = (|| -> Result<()> {
            // SAFETY: d0, d1, and portable bounce buffers cover PEER_VERIFY_BOUNCE_BYTES across capture and launch.
            unsafe {
                cudarc::driver::sys::cuMemcpyDtoHAsync_v2(
                    bounce.send_ptr(),
                    d0_ptr,
                    PEER_VERIFY_BOUNCE_BYTES,
                    dev0.stream.cu_stream(),
                )
                .result()
                .context("cuMemcpyDtoHAsync verifier 0->h")?;
                fork.record(&dev0.stream)?;
                dev1.stream.wait(&fork)?;
                cudarc::driver::sys::cuMemcpyHtoDAsync_v2(
                    d1_ptr,
                    bounce.send_ptr(),
                    PEER_VERIFY_BOUNCE_BYTES,
                    dev1.stream.cu_stream(),
                )
                .result()
                .context("cuMemcpyHtoDAsync verifier h->1")?;
                cudarc::driver::sys::cuMemsetD8Async(
                    d0_ptr,
                    0,
                    PEER_VERIFY_BOUNCE_BYTES,
                    dev0.stream.cu_stream(),
                )
                .result()
                .context("cuMemsetD8Async verifier clear d0")?;
                cudarc::driver::sys::cuMemcpyDtoHAsync_v2(
                    bounce.recv_ptr(PEER_VERIFY_BOUNCE_BYTES),
                    d1_ptr,
                    PEER_VERIFY_BOUNCE_BYTES,
                    dev1.stream.cu_stream(),
                )
                .result()
                .context("cuMemcpyDtoHAsync verifier 1->h")?;
                join.record(&dev1.stream)?;
                dev0.stream.wait(&join)?;
                cudarc::driver::sys::cuMemcpyHtoDAsync_v2(
                    d0_ptr,
                    bounce.recv_ptr(PEER_VERIFY_BOUNCE_BYTES),
                    PEER_VERIFY_BOUNCE_BYTES,
                    dev0.stream.cu_stream(),
                )
                .result()
                .context("cuMemcpyHtoDAsync verifier h->0")?;
            }
            Ok(())
        })();
        let graph_res = dev0
            .stream
            .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))
            .context("cuStreamEndCapture peer bounce verifier");
        captured_launch?;
        let graph = graph_res?.context("empty peer bounce verifier graph")?;
        graph
            .upload()
            .context("cuGraphUpload peer bounce verifier")?;
        graph
            .launch()
            .context("cuGraphLaunch peer bounce verifier")?;
        dev0.stream.synchronize()?;
        dev1.stream.synchronize()?;
        let actual_bounce = dev0.stream.clone_dtoh(&d0)?;
        check_peer_roundtrip_bytes(
            "captured_portable_bounce",
            &expected[..PEER_VERIFY_BOUNCE_BYTES],
            &actual_bounce,
            can_access_peer,
        )?;
    }

    {
        let m0 = dev0.stream.clone_htod(&expected)?;
        let m1 = dev1.stream.alloc_zeros::<u8>(PEER_VERIFY_MEMCPY_BYTES)?;
        dev0.stream.synchronize()?;
        dev1.stream.synchronize()?;
        let m0_ptr = m0.device_ptr(&dev0.stream).0;
        let m1_ptr = m1.device_ptr(&dev1.stream).0;
        // SAFETY: m0 on dev0 and m1 on dev1 each hold PEER_VERIFY_MEMCPY_BYTES and contexts stay live.
        unsafe {
            cudarc::driver::sys::cuMemcpyPeerAsync(
                m1_ptr,
                dev1.ctx.cu_ctx(),
                m0_ptr,
                dev0.ctx.cu_ctx(),
                PEER_VERIFY_MEMCPY_BYTES,
                dev1.stream.cu_stream(),
            )
            .result()
            .context("cuMemcpyPeerAsync verifier 0->1")?;
        }
        dev1.stream.synchronize()?;
        if let Some(flip_offset) = plant_flip {
            ensure!(
                flip_offset < PEER_VERIFY_MEMCPY_BYTES,
                "planted flip offset={flip_offset} outside {PEER_VERIFY_MEMCPY_BYTES}"
            );
            let corrupted = expected[flip_offset] ^ 0x5a;
            // SAFETY: flip_offset lies inside owned m1 buffer on dev1.
            unsafe {
                cudarc::driver::sys::cuMemsetD8Async(
                    m1_ptr + flip_offset as u64,
                    corrupted,
                    1,
                    dev1.stream.cu_stream(),
                )
                .result()
                .context("cuMemsetD8Async planted verifier byte flip")?;
            }
            dev1.stream.synchronize()?;
        }
        // SAFETY: m0 on dev0 holds PEER_VERIFY_MEMCPY_BYTES.
        unsafe {
            cudarc::driver::sys::cuMemsetD8Async(
                m0_ptr,
                0,
                PEER_VERIFY_MEMCPY_BYTES,
                dev0.stream.cu_stream(),
            )
            .result()
            .context("cuMemsetD8Async verifier clear m0")?;
        }
        dev0.stream.synchronize()?;
        // SAFETY: m1 on dev1 and m0 on dev0 each hold PEER_VERIFY_MEMCPY_BYTES.
        unsafe {
            cudarc::driver::sys::cuMemcpyPeerAsync(
                m0_ptr,
                dev0.ctx.cu_ctx(),
                m1_ptr,
                dev1.ctx.cu_ctx(),
                PEER_VERIFY_MEMCPY_BYTES,
                dev0.stream.cu_stream(),
            )
            .result()
            .context("cuMemcpyPeerAsync verifier 1->0")?;
        }
        dev0.stream.synchronize()?;
        let actual_memcpy = dev0.stream.clone_dtoh(&m0)?;
        dev0.ctx.bind_to_thread()?;
        check_peer_roundtrip_bytes(
            "driver_staged_peer_memcpy",
            &expected,
            &actual_memcpy,
            can_access_peer,
        )?;
    }

    Ok(())
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn random(n: usize, state: u32) -> Vec<half::bf16> {
    random_values(n, state).map(half::bf16::from_f32).collect()
}

#[cfg(any(feature = "cuda", test))]
fn random_values(n: usize, mut state: u32) -> impl Iterator<Item = f32> {
    (0..n).map(move |_| {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 / 16777216.0 - 0.5
    })
}

/// γ_n = n·u / (1 − n·u).
pub(crate) fn gamma(n: usize, u: f64) -> f64 {
    let nu = n as f64 * u;
    nu / (1.0 - nu)
}

/// Max |a − b| relative to the compared magnitude, for two chains that each apply `roundings`
/// BF16 roundings and FP32 reductions of the given lengths: 2·(roundings·2^-8 + Σ γ_K(2^-24)).
pub(crate) fn bf16_chain_bound(roundings: u32, reductions: &[usize]) -> f64 {
    let accumulation: f64 = reductions.iter().map(|&k| gamma(k, 2f64.powi(-24))).sum();
    2.0 * (f64::from(roundings) * 2f64.powi(-8) + accumulation)
}

#[cfg(test)]
#[cfg(feature = "cuda")]
pub(crate) static DISABLE_PEER: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

#[cfg(feature = "rocm")]
impl Device {
    pub fn new(ordinal: usize) -> Result<Self> {
        let ctx = CudaContext::new(ordinal)
            .with_context(|| format!("HIP initialize device {ordinal}"))?;
        cubin::record_device(&ctx)?;
        let info = device_info(&ctx)?;
        let stream = ctx.new_stream()?;
        let upload = ctx.new_stream()?;
        Ok(Self {
            info,
            ctx,
            stream,
            upload,
        })
    }
    pub fn finish_upload(&self) -> Result<()> {
        self.stream.wait(
            &self
                .upload
                .record_event(Some(crate::backend::gpu::EVENT_DISABLE_TIMING))?,
        )?;
        self.stream.synchronize()
    }
    pub fn peer(&self) -> Result<Option<Self>> {
        anyhow::ensure!(
            CudaContext::device_count()? == 1,
            "HIP expert peer transport is not implemented for multiple devices"
        );
        Ok(None)
    }
}

#[cfg(test)]
pub(super) fn env_path(name: &str) -> anyhow::Result<std::path::PathBuf> {
    use anyhow::Context;
    Ok(std::path::PathBuf::from(
        std::env::var_os(name).with_context(|| format!("{name} required"))?,
    ))
}

#[cfg(all(test, feature = "cuda"))]
pub(super) fn fixture_reference(
    prefix: &str,
    case: &str,
    suffix: &str,
) -> anyhow::Result<std::path::PathBuf> {
    let label = match case {
        "robot" => "ROBOT_CRAB".into(),
        "cottage1024" | "single-1024-cottage" => "COTTAGE_1024".into(),
        "crab1024" | "single-1024-robot_crab" => "ROBOT_CRAB_1024".into(),
        "cottage1536" | "single-1536-cottage" => "COTTAGE_1536".into(),
        "crab1408" | "single-1536-robot_crab" => "ROBOT_CRAB_1408".into(),
        "mv41024" | "mv-1024-mv4" => "MULTIVIEW_1024".into(),
        _ => case.to_ascii_uppercase().replace('-', "_"),
    };
    env_path(&format!("{prefix}_{label}_{suffix}"))
}

#[cfg(test)]
mod tests;
