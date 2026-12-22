//! HIP allocations retain their device and synchronize before releasing storage.
use anyhow::{Context as _, Result, ensure};
use std::{
    any::Any,
    collections::BTreeMap,
    ffi::{CStr, CString, c_char, c_void},
    marker::PhantomData,
    ops::{Bound, RangeBounds},
    sync::{
        Arc, Mutex, OnceLock, Weak,
        atomic::{AtomicBool, Ordering},
    },
};

mod launch;
mod memory;
mod stream;

pub use launch::{Function, Launch, LaunchConfig, Module, PushKernelArg};
use memory::{Allocation, extent};
pub use memory::{
    DevicePtr, DevicePtrMut, DeviceRepr, PinnedHostSlice, PointerGuard, Slice, ValidAsZeroBits,
    View, ViewMut,
};
pub use stream::{Capture, Event, Graph, Stream};

type Handle = *mut c_void;

const HIP_STREAM_NON_BLOCKING: u32 = 1;
const HIP_EVENT_DISABLE_TIMING: u32 = 2;
pub(crate) const EVENT_DISABLE_TIMING: u32 = HIP_EVENT_DISABLE_TIMING;
const HIP_STREAM_CAPTURE_THREAD_LOCAL: i32 = 1;
const HIP_ERROR_NOT_READY: i32 = 600;
const HIP_FUNC_SHARED_SIZE_BYTES: i32 = 1;
const HIP_FUNC_MAX_DYNAMIC_SHARED_SIZE_BYTES: i32 = 8;
pub(crate) const HIP_MEMCPY_HOST_TO_DEVICE: i32 = 1;
pub(crate) const HIP_MEMCPY_DEVICE_TO_HOST: i32 = 2;
pub(crate) const HIP_MEMCPY_DEVICE_TO_DEVICE: i32 = 3;

unsafe extern "C" {
    fn hipInit(flags: u32) -> i32;
    fn hipSetDevice(device: i32) -> i32;
    fn hipGetDeviceCount(count: *mut i32) -> i32;
    fn hipGetErrorString(status: i32) -> *const c_char;
    fn hipDeviceSynchronize() -> i32;
    fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    fn hipStreamCreateWithFlags(stream: *mut Handle, flags: u32) -> i32;
    fn hipStreamDestroy(stream: Handle) -> i32;
    fn hipStreamSynchronize(stream: Handle) -> i32;
    fn hipStreamWaitEvent(stream: Handle, event: Handle, flags: u32) -> i32;
    fn hipStreamBeginCapture(stream: Handle, mode: i32) -> i32;
    fn hipStreamEndCapture(stream: Handle, graph: *mut Handle) -> i32;
    fn hipGraphInstantiate(
        exec: *mut Handle,
        graph: Handle,
        error: *mut Handle,
        log: *mut c_char,
        size: usize,
    ) -> i32;
    fn hipGraphLaunch(exec: Handle, stream: Handle) -> i32;
    fn hipGraphUpload(exec: Handle, stream: Handle) -> i32;
    fn hipGraphExecDestroy(exec: Handle) -> i32;
    fn hipGraphDestroy(graph: Handle) -> i32;
    fn hipEventCreateWithFlags(event: *mut Handle, flags: u32) -> i32;
    fn hipEventDestroy(event: Handle) -> i32;
    fn hipEventRecord(event: Handle, stream: Handle) -> i32;
    fn hipEventSynchronize(event: Handle) -> i32;
    fn hipEventQuery(event: Handle) -> i32;
    fn hipEventElapsedTime(ms: *mut f32, start: Handle, end: Handle) -> i32;
    fn hipMalloc(ptr: *mut Handle, bytes: usize) -> i32;
    fn hipFree(ptr: Handle) -> i32;
    fn hipHostMalloc(ptr: *mut Handle, bytes: usize, flags: u32) -> i32;
    fn hipHostFree(ptr: Handle) -> i32;
    fn hipHostRegister(ptr: Handle, bytes: usize, flags: u32) -> i32;
    fn hipHostUnregister(ptr: Handle) -> i32;
    fn hipMemcpyAsync(
        dst: Handle,
        src: *const c_void,
        bytes: usize,
        kind: i32,
        stream: Handle,
    ) -> i32;
    fn hipMemcpy2DAsync(
        dst: Handle,
        dpitch: usize,
        src: *const c_void,
        spitch: usize,
        width: usize,
        height: usize,
        kind: i32,
        stream: Handle,
    ) -> i32;
    fn hipMemsetAsync(dst: Handle, value: i32, bytes: usize, stream: Handle) -> i32;
    fn hipMemsetD32Async(dst: Handle, value: i32, count: usize, stream: Handle) -> i32;
    fn hipModuleLoadData(module: *mut Handle, bytes: *const c_void) -> i32;
    fn hipModuleUnload(module: Handle) -> i32;
    fn hipModuleGetFunction(function: *mut Handle, module: Handle, name: *const c_char) -> i32;
    fn hipModuleLaunchKernel(
        function: Handle,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        by: u32,
        bz: u32,
        shared: u32,
        stream: Handle,
        args: *mut Handle,
        extra: *mut Handle,
    ) -> i32;
    fn hipFuncGetAttribute(value: *mut i32, attribute: i32, function: Handle) -> i32;
    fn hipFuncSetAttribute(function: Handle, attribute: i32, value: i32) -> i32;
    fn hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
        blocks: *mut i32,
        function: Handle,
        threads: i32,
        shared: usize,
    ) -> i32;
    fn ff_hip_device_properties(device: i32, output: *mut Properties) -> i32;
    fn ff_hip_allocation_granularity(
        device: i32,
        out: *mut usize,
        failure: *mut *const c_char,
    ) -> i32;
    #[cfg(test)]
    fn ff_hip_default_mem_pool_usage(device: i32, reserved: *mut u64, used: *mut u64) -> i32;
    #[cfg(test)]
    fn ff_hip_reset_default_mem_pool_peak(device: i32) -> i32;
    fn ff_hip_default_mem_pool_peak(device: i32, used: *mut u64, peak: *mut u64) -> i32;
}

#[derive(Debug)]
pub(crate) struct RuntimeError {
    pub status: i32,
    operation: String,
    message: String,
}
impl std::fmt::Display for RuntimeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}: HIP status {}: {}",
            self.operation, self.status, self.message
        )
    }
}
impl std::error::Error for RuntimeError {}

pub(super) fn check(status: i32, operation: &str) -> Result<()> {
    if status != 0 {
        let text = unsafe { CStr::from_ptr(hipGetErrorString(status)) }.to_string_lossy();
        return Err(RuntimeError {
            status,
            operation: operation.into(),
            message: text.into_owned(),
        }
        .into());
    }
    Ok(())
}

pub(super) fn drop_result(result: Result<()>) {
    if let Err(error) = result {
        eprintln!("HIP resource teardown failed: {error:#}");
    }
}

#[derive(Clone, Debug)]
#[repr(C)]
pub struct Properties {
    pub name: [u8; 256],
    pub architecture: [u8; 256],
    pub uuid: [u8; 16],
    pub optin_shared_bytes: u64,
    pub warp: i32,
    pub compute_units: i32,
    pub max_threads: i32,
    pub shared_bytes: i32,
    pub unit_shared_bytes: i32,
    pub l2_bytes: i32,
    pub memory_clock_khz: i32,
    pub memory_bus_bits: i32,
    pub cooperative: i32,
    pub driver_version: i32,
    pub runtime_version: i32,
    pub max_grid_y: i32,
    pub async_engines: i32,
    pub host_register_supported: i32,
    pub max_grid_x: i32,
    pub max_grid_z: i32,
    pub clock_khz: i32,
    pub integrated: i32,
    pub pool_total_bytes: u64,
}

static ALLOCATION_GRANULARITIES: OnceLock<Mutex<BTreeMap<usize, usize>>> = OnceLock::new();

pub struct Context {
    ordinal: usize,
    pub properties: Properties,
    architecture: String,
    allocation_granularity: usize,
    deferred_error: Mutex<Option<String>>,
    #[cfg(test)]
    pub(crate) device_synchronizations: std::sync::atomic::AtomicUsize,
}

impl Context {
    pub fn device_info(&self) -> Result<crate::backend::setup::DeviceInfo> {
        let p = &self.properties;
        Ok(crate::backend::setup::DeviceInfo {
            name: self.name()?,
            arch: crate::backend::setup::DeviceArchitecture::Hip(self.architecture.clone()),
            sms: usize::try_from(p.compute_units)?,
            l2_bytes: usize::try_from(p.l2_bytes)?,
            warp: usize::try_from(p.warp)?,
            max_threads: u32::try_from(p.max_threads)?,
            shared_bytes: usize::try_from(p.shared_bytes)?,
            sm_shared_bytes: usize::try_from(p.unit_shared_bytes)?,
            cooperative: p.cooperative != 0,
            optin_shared_bytes: usize::try_from(p.optin_shared_bytes)?,
            clock_khz: p.clock_khz,
            memory_bytes_per_second: 2.0
                * f64::from(p.memory_clock_khz)
                * 1000.0
                * f64::from(p.memory_bus_bits)
                / 8.0,
        })
    }
    pub fn new(ordinal: usize) -> Result<Arc<Self>> {
        unsafe {
            check(hipInit(0), "hipInit")?;
        }
        let device = i32::try_from(ordinal)?;
        unsafe {
            check(hipSetDevice(device), "hipSetDevice")?;
        }
        let mut properties = std::mem::MaybeUninit::<Properties>::uninit();
        unsafe {
            check(
                ff_hip_device_properties(device, properties.as_mut_ptr()),
                "HIP device properties",
            )?;
        }
        let properties = unsafe { properties.assume_init() };
        let architecture = CStr::from_bytes_until_nul(&properties.architecture)?
            .to_str()?
            .split(':')
            .next()
            .context("HIP architecture missing")?
            .to_owned();
        let digits = architecture
            .strip_prefix("gfx")
            .context("HIP architecture lacks gfx prefix")?;
        ensure!(
            digits.len() == 4
                && digits.bytes().all(|v| v.is_ascii_digit())
                && matches!(&digits[..2], "10" | "11" | "12")
                && properties.warp == 32,
            "unsupported HIP architecture {architecture} wave{}: wave32 RDNA required",
            properties.warp
        );
        ensure!(
            properties.optin_shared_bytes > 0
                && properties.compute_units > 0
                && properties.max_threads >= 32
                && properties.shared_bytes > 0
                && properties.unit_shared_bytes > 0
                && properties.l2_bytes >= 0
                && properties.memory_clock_khz > 0
                && properties.clock_khz > 0
                && properties.memory_bus_bits > 0
                && properties.max_grid_y > 0
                && properties.max_grid_x > 0
                && properties.max_grid_z > 0
                && properties.pool_total_bytes > 0,
            "invalid HIP device resource attributes"
        );
        let allocation_granularity = {
            let mut cache = ALLOCATION_GRANULARITIES
                .get_or_init(|| Mutex::new(BTreeMap::new()))
                .lock()
                .expect("HIP granularity mutex poisoned");
            if let Some(&granularity) = cache.get(&ordinal) {
                granularity
            } else {
                let mut granularity = 0usize;
                let mut failure: *const c_char = std::ptr::null();
                let status = unsafe {
                    ff_hip_allocation_granularity(device, &mut granularity, &mut failure)
                };
                if status != 0 {
                    if !failure.is_null() {
                        let reason = unsafe { CStr::from_ptr(failure) }.to_string_lossy();
                        anyhow::bail!(
                            "hipMalloc backing granularity probe on device {ordinal}: {reason} (HIP status {status})"
                        );
                    }
                    check(status, "hipMalloc backing granularity")?;
                }
                ensure!(granularity > 0, "zero HIP allocation granularity");
                cache.insert(ordinal, granularity);
                granularity
            }
        };
        Ok(Arc::new(Self {
            ordinal,
            properties,
            architecture,
            allocation_granularity,
            deferred_error: Mutex::new(None),
            #[cfg(test)]
            device_synchronizations: std::sync::atomic::AtomicUsize::new(0),
        }))
    }
    pub fn architecture(&self) -> &str {
        &self.architecture
    }
    pub fn name(&self) -> Result<String> {
        Ok(CStr::from_bytes_until_nul(&self.properties.name)?
            .to_str()?
            .to_owned())
    }
    pub fn ordinal(&self) -> usize {
        self.ordinal
    }
    pub fn device_count() -> Result<usize> {
        let mut count = 0;
        unsafe {
            check(hipGetDeviceCount(&mut count), "hipGetDeviceCount")?;
        }
        Ok(usize::try_from(count)?)
    }
    pub fn bind_to_thread(&self) -> Result<()> {
        unsafe { check(hipSetDevice(self.ordinal as i32), "hipSetDevice") }
    }
    pub fn synchronize(&self) -> Result<()> {
        #[cfg(test)]
        self.device_synchronizations.fetch_add(1, Ordering::Relaxed);
        self.bind_to_thread()?;
        unsafe { check(hipDeviceSynchronize(), "hipDeviceSynchronize") }
    }
    pub(crate) fn record_err(&self, result: Result<()>) {
        if let Err(error) = result {
            eprintln!("HIP deferred resource error: {error:#}");
            let mut deferred = self
                .deferred_error
                .lock()
                .expect("HIP deferred error mutex poisoned");
            if deferred.is_none() {
                *deferred = Some(format!("{error:#}"));
            }
        }
    }
    pub(crate) fn check_err(&self) -> Result<()> {
        if let Some(error) = self
            .deferred_error
            .lock()
            .expect("HIP deferred error mutex poisoned")
            .take()
        {
            anyhow::bail!("HIP deferred resource error: {error}");
        }
        Ok(())
    }
    pub fn mem_get_info(&self) -> Result<(usize, usize)> {
        self.bind_to_thread()?;
        let (mut free, mut total) = (0, 0);
        unsafe {
            check(hipMemGetInfo(&mut free, &mut total), "hipMemGetInfo")?;
        }
        Ok((free, total))
    }
    pub(crate) fn allocation_granularity(&self) -> Result<usize> {
        Ok(self.allocation_granularity)
    }
    #[cfg(test)]
    pub(crate) fn default_mem_pool_usage(&self) -> Result<(u64, u64)> {
        self.bind_to_thread()?;
        let (mut reserved, mut used) = (0u64, 0u64);
        unsafe {
            check(
                ff_hip_default_mem_pool_usage(
                    i32::try_from(self.ordinal)?,
                    &mut reserved,
                    &mut used,
                ),
                "hipMemPoolGetAttribute",
            )?;
        }
        Ok((reserved, used))
    }
    #[cfg(test)]
    pub(crate) fn reset_default_mem_pool_peak(&self) -> Result<()> {
        self.bind_to_thread()?;
        unsafe {
            check(
                ff_hip_reset_default_mem_pool_peak(i32::try_from(self.ordinal)?),
                "hipMemPoolSetAttribute",
            )
        }
    }
    pub(crate) fn default_mem_pool_peak(&self) -> Result<(u64, u64)> {
        self.bind_to_thread()?;
        let (mut used, mut peak) = (0u64, 0u64);
        unsafe {
            check(
                ff_hip_default_mem_pool_peak(i32::try_from(self.ordinal)?, &mut used, &mut peak),
                "hipMemPoolGetAttribute",
            )?;
        }
        Ok((used, peak))
    }
    /// # Safety
    /// The host span must remain live and exclusively registered until unregister completes.
    pub unsafe fn register_host(&self, address: u64, bytes: usize, portable: bool) -> Result<()> {
        ensure!(
            address != 0 && bytes > 0,
            "HIP host registration requires a nonempty span"
        );
        address
            .checked_add(bytes as u64)
            .context("HIP host registration extent overflow")?;
        self.bind_to_thread()?;
        unsafe {
            check(
                hipHostRegister(address as Handle, bytes, u32::from(portable)),
                "hipHostRegister",
            )
        }
    }
    /// # Safety
    /// Address must name a live registration with all device accesses completed.
    pub unsafe fn unregister_host(&self, address: u64) -> Result<()> {
        self.bind_to_thread()?;
        unsafe { check(hipHostUnregister(address as Handle), "hipHostUnregister") }
    }
    pub fn new_stream(self: &Arc<Self>) -> Result<Arc<Stream>> {
        self.bind_to_thread()?;
        let mut handle = std::ptr::null_mut();
        unsafe {
            check(
                hipStreamCreateWithFlags(&mut handle, HIP_STREAM_NON_BLOCKING),
                "hipStreamCreateWithFlags",
            )?;
        }
        Ok(Arc::new(Stream {
            handle: handle as usize,
            context: self.clone(),
            resources: Mutex::new(Vec::new()),
            captured: Mutex::new(Vec::new()),
            capturing: AtomicBool::new(false),
        }))
    }
    pub fn new_event(self: &Arc<Self>, flags: Option<u32>) -> Result<Event> {
        self.bind_to_thread()?;
        let mut handle = std::ptr::null_mut();
        unsafe {
            check(
                hipEventCreateWithFlags(&mut handle, flags.unwrap_or(0)),
                "hipEventCreateWithFlags",
            )?;
        }
        Ok(Event {
            handle: handle as usize,
            context: self.clone(),
        })
    }
    /// # Safety
    /// The caller must initialize every element before reading it.
    pub unsafe fn alloc_pinned_with_flags<T: DeviceRepr>(
        self: &Arc<Self>,
        len: usize,
        flags: u32,
    ) -> Result<PinnedHostSlice<T>> {
        self.bind_to_thread()?;
        let bytes = extent::<T>(len)?;
        ensure!(bytes > 0, "empty HIP pinned allocation");
        let completed = self.new_event(Some(HIP_EVENT_DISABLE_TIMING))?;
        let mut ptr = std::ptr::null_mut();
        unsafe {
            check(hipHostMalloc(&mut ptr, bytes, flags), "hipHostMalloc")?;
        }
        Ok(PinnedHostSlice {
            completed,
            ptr: ptr as usize,
            len,
            context: self.clone(),
            marker: PhantomData,
        })
    }
    pub fn load_binary(self: &Arc<Self>, bytes: &[u8]) -> Result<Arc<Module>> {
        self.bind_to_thread()?;
        ensure!(!bytes.is_empty(), "empty HIP module");
        let mut handle = std::ptr::null_mut();
        unsafe {
            check(
                hipModuleLoadData(&mut handle, bytes.as_ptr().cast()),
                "hipModuleLoadData",
            )?;
        }
        Ok(Arc::new(Module {
            handle: handle as usize,
            context: self.clone(),
            dynamic_shared_limits: Mutex::new(BTreeMap::new()),
        }))
    }
    pub fn require_simt(&self, operation: &str) -> Result<()> {
        ensure!(self.properties.warp == 32, "{operation} requires wave32");
        Ok(())
    }
    pub fn supports_wmma(&self) -> bool {
        self.properties.warp == 32 && self.architecture.starts_with("gfx11")
    }
    pub fn require_wmma(&self) -> Result<()> {
        ensure!(
            self.supports_wmma(),
            "HIP BF16 WMMA requires gfx11 wave32; detected {} wave{}",
            self.architecture,
            self.properties.warp
        );
        Ok(())
    }
}
