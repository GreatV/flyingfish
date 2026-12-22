use super::*;

pub struct Stream {
    pub(super) handle: usize,
    pub(super) context: Arc<Context>,
    pub(super) resources: Mutex<Vec<Weak<dyn Any + Send + Sync>>>,
    pub(super) captured: Mutex<Vec<Arc<dyn Any + Send + Sync>>>,
    pub(super) capturing: AtomicBool,
}
impl Stream {
    pub(in crate::backend::gpu) fn register<T: Any + Send + Sync>(&self, resource: &Arc<T>) {
        let resource: Arc<dyn Any + Send + Sync> = resource.clone();
        let mut resources = self
            .resources
            .lock()
            .expect("HIP resource registry poisoned");
        resources.retain(|r| r.strong_count() != 0);
        resources.push(Arc::downgrade(&resource));
        if self.capturing.load(Ordering::Acquire) {
            self.captured
                .lock()
                .expect("HIP capture resources poisoned")
                .push(resource);
        }
    }
    pub(in crate::backend::gpu) fn retain<T: Any + Send + Sync>(&self, resource: &Arc<T>) {
        if self.capturing.load(Ordering::Acquire) {
            self.captured
                .lock()
                .expect("HIP capture resources poisoned")
                .push(resource.clone());
        }
    }
    pub(in crate::backend::gpu) fn require_eager(&self, operation: &str) -> Result<()> {
        ensure!(
            !self.capturing.load(Ordering::Acquire),
            "HIP {operation} is forbidden during graph capture"
        );
        Ok(())
    }
    pub fn begin_capture(self: &Arc<Self>) -> Result<Capture> {
        self.synchronize()?;
        ensure!(
            self.capturing
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok(),
            "HIP stream capture already active"
        );
        {
            let resources = self
                .resources
                .lock()
                .expect("HIP resource registry poisoned");
            self.captured
                .lock()
                .expect("HIP capture resources poisoned")
                .extend(resources.iter().filter_map(Weak::upgrade));
        }
        let status = unsafe { hipStreamBeginCapture(self.raw(), HIP_STREAM_CAPTURE_THREAD_LOCAL) };
        if status != 0 {
            self.capturing.store(false, Ordering::Release);
            let resources = std::mem::take(
                &mut *self
                    .captured
                    .lock()
                    .expect("HIP capture resources poisoned"),
            );
            drop(resources);
            check(status, "hipStreamBeginCapture")?;
        }
        Ok(Capture {
            stream: self.clone(),
            active: true,
            thread: PhantomData,
        })
    }
    pub fn context(&self) -> &Arc<Context> {
        &self.context
    }
    pub fn raw(&self) -> Handle {
        self.handle as Handle
    }
    pub fn synchronize(&self) -> Result<()> {
        self.require_eager("stream synchronize")?;
        self.context.bind_to_thread()?;
        unsafe { check(hipStreamSynchronize(self.raw()), "hipStreamSynchronize") }
    }
    pub fn wait(&self, event: &Event) -> Result<()> {
        self.require_eager("event wait")?;
        ensure!(
            Arc::ptr_eq(&self.context, &event.context),
            "HIP event device differs from stream"
        );
        self.context.bind_to_thread()?;
        unsafe {
            check(
                hipStreamWaitEvent(self.raw(), event.handle as Handle, 0),
                "hipStreamWaitEvent",
            )
        }
    }
    pub fn record_event(self: &Arc<Self>, flags: Option<u32>) -> Result<Event> {
        let event = self.context.new_event(flags)?;
        event.record(self)?;
        Ok(event)
    }
    /// # Safety
    /// Contents must be initialized before a device or host read.
    pub unsafe fn alloc<T: DeviceRepr>(self: &Arc<Self>, len: usize) -> Result<Slice<T>> {
        self.require_eager("allocation")?;
        self.context.bind_to_thread()?;
        let bytes = extent::<T>(len)?;
        let mut ptr = std::ptr::null_mut();
        if bytes > 0 {
            unsafe {
                check(hipMalloc(&mut ptr, bytes), "hipMalloc")?;
            }
        }
        let allocation = Arc::new(Allocation {
            ptr: ptr as usize,
            stream: self.clone(),
        });
        self.register(&allocation);
        Ok(Slice {
            allocation,
            len,
            marker: PhantomData,
        })
    }
    pub fn alloc_zeros<T: DeviceRepr + ValidAsZeroBits>(
        self: &Arc<Self>,
        len: usize,
    ) -> Result<Slice<T>> {
        let mut output = unsafe { self.alloc(len)? };
        self.memset_zeros(&mut output)?;
        Ok(output)
    }
    pub fn clone_htod<T: DeviceRepr>(self: &Arc<Self>, input: &[T]) -> Result<Slice<T>> {
        let mut output = unsafe { self.alloc(input.len())? };
        self.memcpy_htod(input, &mut output)?;
        Ok(output)
    }
    pub fn memcpy_htod<T: DeviceRepr>(
        self: &Arc<Self>,
        input: &[T],
        output: &mut impl DevicePtrMut<T>,
    ) -> Result<()> {
        self.require_eager("host-to-device copy")?;
        ensure!(input.len() <= output.len(), "HIP H2D exceeds allocation");
        output.check_stream(self)?;
        let (ptr, _guard) = output.device_ptr_mut(self);
        unsafe {
            self.copy_raw(
                ptr,
                input.as_ptr() as u64,
                extent::<T>(input.len())?,
                HIP_MEMCPY_HOST_TO_DEVICE,
            )?;
        }
        self.synchronize()
    }
    pub fn clone_dtoh<T: DeviceRepr>(
        self: &Arc<Self>,
        input: &impl DevicePtr<T>,
    ) -> Result<Vec<T>> {
        self.require_eager("device-to-host copy")?;
        input.check_stream(self)?;
        let mut output = Vec::<T>::with_capacity(input.len());
        let (ptr, _guard) = input.device_ptr(self);
        unsafe {
            self.copy_raw(
                output.as_mut_ptr() as u64,
                ptr,
                extent::<T>(input.len())?,
                HIP_MEMCPY_DEVICE_TO_HOST,
            )?;
        }
        self.synchronize()?;
        unsafe {
            output.set_len(input.len());
        }
        Ok(output)
    }
    pub fn memcpy_dtoh<T: DeviceRepr>(
        self: &Arc<Self>,
        input: &impl DevicePtr<T>,
        output: &mut [T],
    ) -> Result<()> {
        self.require_eager("device-to-host copy")?;
        ensure!(
            input.len() <= output.len(),
            "HIP D2H exceeds host destination"
        );
        input.check_stream(self)?;
        let (ptr, _guard) = input.device_ptr(self);
        unsafe {
            self.copy_raw(
                output.as_mut_ptr() as u64,
                ptr,
                extent::<T>(input.len())?,
                HIP_MEMCPY_DEVICE_TO_HOST,
            )?;
        }
        self.synchronize()
    }
    pub fn memcpy_dtod<T: DeviceRepr>(
        self: &Arc<Self>,
        input: &impl DevicePtr<T>,
        output: &mut impl DevicePtrMut<T>,
    ) -> Result<()> {
        ensure!(input.len() <= output.len(), "HIP D2D exceeds allocation");
        input.check_stream(self)?;
        output.check_stream(self)?;
        let (src, _read) = input.device_ptr(self);
        let (dst, _write) = output.device_ptr_mut(self);
        unsafe {
            self.copy_raw(
                dst,
                src,
                extent::<T>(input.len())?,
                HIP_MEMCPY_DEVICE_TO_DEVICE,
            )
        }
    }
    pub fn clone_dtod<T: DeviceRepr>(
        self: &Arc<Self>,
        input: &impl DevicePtr<T>,
    ) -> Result<Slice<T>> {
        let mut output = unsafe { self.alloc(input.len())? };
        self.memcpy_dtod(input, &mut output)?;
        Ok(output)
    }
    pub fn memset_zeros<T: DeviceRepr + ValidAsZeroBits>(
        self: &Arc<Self>,
        output: &mut impl DevicePtrMut<T>,
    ) -> Result<()> {
        self.context.bind_to_thread()?;
        let bytes = extent::<T>(output.len())?;
        output.check_stream(self)?;
        let (ptr, _guard) = output.device_ptr_mut(self);
        if bytes > 0 {
            unsafe {
                check(
                    hipMemsetAsync(ptr as Handle, 0, bytes, self.raw()),
                    "hipMemsetAsync",
                )?;
            }
        }
        Ok(())
    }
    /// # Safety
    /// Both spans must be valid for `bytes` and ordered on this stream through completion.
    pub unsafe fn copy_raw(&self, dst: u64, src: u64, bytes: usize, kind: i32) -> Result<()> {
        if kind != 3 {
            self.require_eager("host copy")?;
        }
        self.context.bind_to_thread()?;
        if bytes > 0 {
            unsafe {
                check(
                    hipMemcpyAsync(dst as Handle, src as *const c_void, bytes, kind, self.raw()),
                    "hipMemcpyAsync",
                )?;
            }
        }
        Ok(())
    }
    /// # Safety
    /// The pitched spans must be live, disjoint and ordered on this stream.
    pub unsafe fn copy_2d(
        &self,
        dst: u64,
        src: u64,
        pitch: (usize, usize),
        extent: (usize, usize),
    ) -> Result<()> {
        self.context.bind_to_thread()?;
        ensure!(
            extent.0 <= pitch.0 && extent.0 <= pitch.1,
            "HIP copy width exceeds pitch"
        );
        unsafe {
            check(
                hipMemcpy2DAsync(
                    dst as Handle,
                    pitch.0,
                    src as *const c_void,
                    pitch.1,
                    extent.0,
                    extent.1,
                    3,
                    self.raw(),
                ),
                "hipMemcpy2DAsync",
            )
        }
    }
    /// # Safety
    /// `ptr` must address `count` writable u32 words ordered on this stream.
    pub unsafe fn memset_words(&self, ptr: u64, value: u32, count: usize) -> Result<()> {
        self.context.bind_to_thread()?;
        unsafe {
            check(
                hipMemsetD32Async(ptr as Handle, value as i32, count, self.raw()),
                "hipMemsetD32Async",
            )
        }
    }
    /// # Safety
    /// `ptr` must address `bytes` writable bytes ordered on this stream.
    pub(crate) unsafe fn memset_bytes(&self, ptr: u64, value: u8, bytes: usize) -> Result<()> {
        self.context.bind_to_thread()?;
        unsafe {
            check(
                hipMemsetAsync(ptr as Handle, i32::from(value), bytes, self.raw()),
                "hipMemsetAsync",
            )
        }
    }
    pub fn launch_builder<'a>(self: &'a Arc<Self>, function: &'a Function) -> Launch<'a> {
        Launch {
            stream: self,
            function,
            arguments: [[0; 9]; 32],
            allocations: std::array::from_fn(|_| None),
            count: 0,
        }
    }
}
impl Drop for Stream {
    fn drop(&mut self) {
        drop_result(
            self.synchronize()
                .and_then(|()| unsafe { check(hipStreamDestroy(self.raw()), "hipStreamDestroy") }),
        );
    }
}

pub struct Capture {
    stream: Arc<Stream>,
    active: bool,
    thread: PhantomData<std::rc::Rc<()>>,
}
impl Capture {
    fn end(&mut self) -> Result<Graph> {
        self.stream.context.bind_to_thread()?;
        let mut graph = std::ptr::null_mut();
        let status = unsafe { hipStreamEndCapture(self.stream.raw(), &mut graph) };
        self.active = false;
        self.stream.capturing.store(false, Ordering::Release);
        let resources = std::mem::take(
            &mut *self
                .stream
                .captured
                .lock()
                .expect("HIP capture resources poisoned"),
        );
        let graph = Graph {
            graph: graph as usize,
            exec: 0,
            stream: self.stream.clone(),
            _resources: resources,
            exclusive: PhantomData,
        };
        check(status, "hipStreamEndCapture")?;
        ensure!(graph.graph != 0, "HIP capture returned an empty graph");
        Ok(graph)
    }
    pub fn finish(mut self) -> Result<Graph> {
        let mut graph = self.end()?;
        let mut exec = std::ptr::null_mut();
        let status = unsafe {
            hipGraphInstantiate(
                &mut exec,
                graph.graph as Handle,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            )
        };
        graph.exec = exec as usize;
        check(status, "hipGraphInstantiate")?;
        ensure!(
            graph.exec != 0,
            "HIP instantiate returned an empty executable"
        );
        Ok(graph)
    }
}
impl Drop for Capture {
    fn drop(&mut self) {
        if self.active {
            drop_result(self.end().map(drop));
        }
    }
}

pub struct Graph {
    graph: usize,
    exec: usize,
    stream: Arc<Stream>,
    _resources: Vec<Arc<dyn Any + Send + Sync>>,
    exclusive: PhantomData<std::cell::Cell<()>>,
}
impl Graph {
    pub fn launch(&self) -> Result<()> {
        self.stream.require_eager("graph launch")?;
        self.stream.context.bind_to_thread()?;
        unsafe {
            check(
                hipGraphLaunch(self.exec as Handle, self.stream.raw()),
                "hipGraphLaunch",
            )
        }
    }
    pub fn upload(&self) -> Result<()> {
        self.stream.require_eager("graph upload")?;
        self.stream.context.bind_to_thread()?;
        unsafe {
            check(
                hipGraphUpload(self.exec as Handle, self.stream.raw()),
                "hipGraphUpload",
            )
        }
    }
}
impl Drop for Graph {
    fn drop(&mut self) {
        drop_result(self.stream.synchronize());
        if self.exec != 0 {
            drop_result(unsafe {
                check(
                    hipGraphExecDestroy(self.exec as Handle),
                    "hipGraphExecDestroy",
                )
            });
        }
        if self.graph != 0 {
            drop_result(unsafe { check(hipGraphDestroy(self.graph as Handle), "hipGraphDestroy") });
        }
    }
}

pub struct Event {
    pub(super) handle: usize,
    pub(super) context: Arc<Context>,
}
impl std::fmt::Debug for Event {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Event")
            .field("handle", &self.handle)
            .finish()
    }
}
impl Event {
    pub(crate) fn try_is_complete(&self) -> Result<bool> {
        self.context.bind_to_thread()?;
        let status = unsafe { hipEventQuery(self.handle as Handle) };
        if status == HIP_ERROR_NOT_READY {
            return Ok(false);
        }
        check(status, "hipEventQuery")?;
        Ok(true)
    }
    pub fn record(&self, stream: &Arc<Stream>) -> Result<()> {
        stream.require_eager("event record")?;
        ensure!(
            Arc::ptr_eq(&self.context, &stream.context),
            "HIP event/stream context mismatch"
        );
        self.context.bind_to_thread()?;
        unsafe {
            check(
                hipEventRecord(self.handle as Handle, stream.raw()),
                "hipEventRecord",
            )
        }
    }
    pub fn synchronize(&self) -> Result<()> {
        self.context.bind_to_thread()?;
        unsafe {
            check(
                hipEventSynchronize(self.handle as Handle),
                "hipEventSynchronize",
            )
        }
    }
    pub fn elapsed_ms(&self, end: &Self) -> Result<f32> {
        ensure!(
            Arc::ptr_eq(&self.context, &end.context),
            "HIP elapsed event context mismatch"
        );
        self.context.bind_to_thread()?;
        let mut ms = 0.0;
        unsafe {
            check(
                hipEventElapsedTime(&mut ms, self.handle as Handle, end.handle as Handle),
                "hipEventElapsedTime",
            )?;
        }
        Ok(ms)
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        drop_result(self.context.bind_to_thread().and_then(|()| unsafe {
            check(hipEventDestroy(self.handle as Handle), "hipEventDestroy")
        }));
    }
}
