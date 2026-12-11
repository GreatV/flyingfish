//! FP16 skinny GEMM faults are scoped to the module and checked on its launch stream.
use anyhow::{Context, Result, ensure};
use cudarc::driver::{
    CudaContext, CudaGraph as DriverGraph, CudaModule, CudaStream, DevicePtr, result, sys,
};
use std::{
    cell::RefCell,
    ops::Deref,
    sync::{Arc, Mutex, Weak},
};

pub(crate) struct StoreFault {
    _module: Arc<CudaModule>,
    address: u64,
    operation: &'static str,
    binding_stream: Arc<CudaStream>,
    serial: Mutex<()>,
}

struct CapturedFault {
    stream: usize,
    graph: usize,
    fault: Weak<StoreFault>,
}

static CAPTURES: Mutex<Vec<CapturedFault>> = Mutex::new(Vec::new());

impl StoreFault {
    pub(crate) fn new(module: Arc<CudaModule>, stream: &Arc<CudaStream>) -> Result<Arc<Self>> {
        Self::for_operation(module, stream, "skinny GEMM")
    }

    pub(crate) fn for_context(
        ctx: &Arc<CudaContext>,
        module: &Arc<CudaModule>,
        operation: &'static str,
    ) -> Result<Option<Arc<Self>>> {
        let cap = crate::backend::cuda::engine::cubin::capability(ctx)?;
        if !crate::backend::setup::DeviceArchitecture::Cuda(cap).fp16_stored_half() {
            return Ok(None);
        }
        let stream = ctx.default_stream();
        Ok(Some(Self::for_operation(
            module.clone(),
            &stream,
            operation,
        )?))
    }

    pub(crate) fn for_operation(
        module: Arc<CudaModule>,
        stream: &Arc<CudaStream>,
        operation: &'static str,
    ) -> Result<Arc<Self>> {
        stream.context().bind_to_thread()?;
        let flag = module.get_global("ff_fp16_store_fault", stream)?;
        ensure!(
            flag.len() == 4,
            "{operation} FP16 fault word is {} bytes",
            flag.len()
        );
        let address = flag.device_ptr(stream).0;
        Ok(Arc::new(Self {
            _module: module,
            address,
            operation,
            binding_stream: stream.clone(),
            serial: Mutex::new(()),
        }))
    }

    fn clear(&self, stream: &Arc<CudaStream>) -> Result<()> {
        stream.context().bind_to_thread()?;
        unsafe {
            result::memset_d8_async(self.address, 0, 4, stream.cu_stream())?;
        }
        Ok(())
    }

    fn check(&self, stream: &Arc<CudaStream>) -> Result<()> {
        stream.context().bind_to_thread()?;
        let mut flag = [0u32];
        unsafe {
            result::memcpy_dtoh_async(&mut flag, self.address, stream.cu_stream())?;
        }
        stream.synchronize()?;
        if flag != [0] {
            let _ = self.clear(stream);
            let _ = stream.synchronize();
            anyhow::bail!(
                "{} FP16 output is non-finite or above 65504",
                self.operation
            );
        }
        Ok(())
    }

    pub(crate) fn run_opt<T>(
        fault: Option<&Arc<Self>>,
        stream: &Arc<CudaStream>,
        launch: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        match fault {
            Some(fault) => fault.run(stream, launch),
            None => launch(),
        }
    }

    pub(crate) fn run<T>(
        self: &Arc<Self>,
        stream: &Arc<CudaStream>,
        launch: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        stream.context().bind_to_thread()?;
        let mut status = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        let mut graph = std::ptr::null_mut();
        unsafe {
            sys::cuStreamGetCaptureInfo_v3(
                stream.cu_stream(),
                &mut status,
                std::ptr::null_mut(),
                &mut graph,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
            .result()?;
        }
        match status {
            sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE => {
                ensure!(!graph.is_null(), "{} capture has no graph", self.operation);
                let mut captures = CAPTURES
                    .lock()
                    .map_err(|_| anyhow::anyhow!("skinny capture mutex poisoned"))?;
                let owner = Arc::downgrade(self);
                captures.retain(|item| {
                    item.fault.strong_count() != 0
                        && !(item.stream == stream.cu_stream() as usize
                            && item.fault.ptr_eq(&owner))
                });
                captures.push(CapturedFault {
                    stream: stream.cu_stream() as usize,
                    graph: graph as usize,
                    fault: owner,
                });
                drop(captures);
                launch()
            }
            sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE => {
                if let Some(armed) = batch_armed_state(stream, self.address) {
                    if !armed {
                        let _lock = self
                            .serial
                            .lock()
                            .map_err(|_| anyhow::anyhow!("skinny fault mutex poisoned"))?;
                        self.clear(stream)?;
                        batch_record(stream, self);
                    }
                    return launch();
                }
                let _lock = self
                    .serial
                    .lock()
                    .map_err(|_| anyhow::anyhow!("skinny fault mutex poisoned"))?;
                self.clear(stream)?;
                let result = launch()?;
                self.check(stream)?;
                Ok(result)
            }
            other => anyhow::bail!("{} capture is {other:?}", self.operation),
        }
    }
}

struct StreamBatch {
    stream: usize,
    depth: usize,
    armed: Vec<Arc<StoreFault>>,
}

thread_local! {
    static STORE_BATCH: RefCell<Vec<StreamBatch>> = const { RefCell::new(Vec::new()) };
}

fn batch_armed_state(stream: &Arc<CudaStream>, address: u64) -> Option<bool> {
    let stream_id = stream.cu_stream() as usize;
    STORE_BATCH.with(|cell| {
        let batches = cell.borrow();
        batches
            .iter()
            .find(|entry| entry.stream == stream_id)
            .map(|entry| entry.armed.iter().any(|fault| fault.address == address))
    })
}

fn batch_record(stream: &Arc<CudaStream>, fault: &Arc<StoreFault>) {
    let stream_id = stream.cu_stream() as usize;
    STORE_BATCH.with(|cell| {
        let mut batches = cell.borrow_mut();
        if let Some(entry) = batches.iter_mut().find(|entry| entry.stream == stream_id)
            && !entry
                .armed
                .iter()
                .any(|existing| existing.address == fault.address)
        {
            entry.armed.push(Arc::clone(fault));
        }
    });
}

fn pop_batch(stream: &Arc<CudaStream>) -> Option<Vec<Arc<StoreFault>>> {
    let stream_id = stream.cu_stream() as usize;
    STORE_BATCH.with(|cell| {
        let mut batches = cell.borrow_mut();
        let index = batches.iter().position(|entry| entry.stream == stream_id)?;
        batches[index].depth -= 1;
        if batches[index].depth == 0 {
            Some(batches.swap_remove(index).armed)
        } else {
            None
        }
    })
}

pub(crate) struct EagerBatch {
    stream: Option<Arc<CudaStream>>,
}

impl EagerBatch {
    pub(crate) fn begin(enabled: bool, stream: &Arc<CudaStream>) -> Result<Self> {
        if !enabled {
            return Ok(Self { stream: None });
        }
        let mut status = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        unsafe {
            sys::cuStreamGetCaptureInfo_v3(
                stream.cu_stream(),
                &mut status,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
            .result()?;
        }
        match status {
            sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE => {}
            sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE => {
                return Ok(Self { stream: None });
            }
            other => anyhow::bail!("FP16 store batch stream capture is {other:?}"),
        }
        let stream_id = stream.cu_stream() as usize;
        STORE_BATCH.with(|cell| {
            let mut batches = cell.borrow_mut();
            if let Some(entry) = batches.iter_mut().find(|entry| entry.stream == stream_id) {
                entry.depth += 1;
            } else {
                batches.push(StreamBatch {
                    stream: stream_id,
                    depth: 1,
                    armed: Vec::new(),
                });
            }
        });
        Ok(Self {
            stream: Some(stream.clone()),
        })
    }

    pub(crate) fn finish(mut self) -> Result<()> {
        let Some(stream) = self.stream.take() else {
            return Ok(());
        };
        let Some(mut armed) = pop_batch(&stream) else {
            return Ok(());
        };
        if armed.is_empty() {
            return Ok(());
        }
        armed.sort_unstable_by_key(|f| (f.address, Arc::as_ptr(f) as usize));
        stream.context().bind_to_thread()?;
        let locks = armed
            .iter()
            .map(|f| {
                f.serial
                    .lock()
                    .map_err(|_| anyhow::anyhow!("skinny fault mutex poisoned"))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut flags = vec![0u32; armed.len()];
        for (fault, flag) in armed.iter().zip(flags.iter_mut()) {
            unsafe {
                result::memcpy_dtoh_async(
                    std::slice::from_mut(flag),
                    fault.address,
                    stream.cu_stream(),
                )?;
            }
        }
        stream.synchronize()?;
        let mut faulted = None;
        for (fault, &flag) in armed.iter().zip(&flags) {
            if flag != 0 {
                let _ = fault.clear(&stream);
                faulted.get_or_insert(fault.operation);
            }
        }
        if let Some(operation) = faulted {
            let _ = stream.synchronize();
            drop(locks);
            anyhow::bail!("{operation} FP16 output is non-finite or above 65504");
        }
        drop(locks);
        Ok(())
    }
}

impl Drop for EagerBatch {
    fn drop(&mut self) {
        if let Some(stream) = self.stream.take() {
            let _ = pop_batch(&stream);
        }
    }
}

pub struct Graph {
    driver: DriverGraph,
    checked: Option<(Arc<CudaStream>, Vec<Arc<StoreFault>>)>,
}

impl Deref for Graph {
    type Target = DriverGraph;
    fn deref(&self) -> &DriverGraph {
        &self.driver
    }
}

impl Graph {
    pub fn launch(&self) -> Result<()> {
        let Some((stream, faults)) = &self.checked else {
            self.driver.launch()?;
            return Ok(());
        };
        let locks = faults
            .iter()
            .map(|f| {
                f.serial
                    .lock()
                    .map_err(|_| anyhow::anyhow!("skinny replay mutex poisoned"))
            })
            .collect::<Result<Vec<_>>>()?;
        for f in faults {
            if f.binding_stream.context() == stream.context() {
                f.clear(stream)?;
            } else {
                f.clear(&f.binding_stream)?;
                f.binding_stream.synchronize()?;
            }
        }
        self.driver.launch()?;
        stream.synchronize()?;
        for f in faults {
            let owner = if f.binding_stream.context() == stream.context() {
                stream
            } else {
                &f.binding_stream
            };
            f.check(owner)?;
        }
        drop(locks);
        Ok(())
    }
}

pub(crate) fn end_capture(
    stream: Arc<CudaStream>,
    flags: sys::CUgraphInstantiate_flags,
) -> Result<Option<Graph>> {
    let result = stream.end_capture(flags);
    let mut captures = CAPTURES
        .lock()
        .map_err(|_| anyhow::anyhow!("skinny capture mutex poisoned"))?;
    let driver = match result {
        Ok(Some(driver)) => driver,
        other => {
            captures.retain(|item| {
                item.stream != stream.cu_stream() as usize && item.fault.strong_count() != 0
            });
            return other.map(|_| None).context("end CUDA graph capture");
        }
    };
    let mut faults = Vec::new();
    captures.retain(|item| {
        if item.graph == driver.cu_graph() as usize {
            if let Some(fault) = item.fault.upgrade() {
                faults.push(fault);
            }
            false
        } else {
            item.fault.strong_count() != 0
        }
    });
    faults.sort_unstable_by_key(Arc::as_ptr);
    faults.dedup_by(|a, b| Arc::ptr_eq(a, b));
    Ok(Some(Graph {
        driver,
        checked: (!faults.is_empty()).then_some((stream, faults)),
    }))
}
