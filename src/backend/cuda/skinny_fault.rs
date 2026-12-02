//! FP16 skinny GEMM faults are scoped to the module and checked on its launch stream.
use anyhow::{Context, Result, ensure};
use cudarc::driver::{CudaGraph as DriverGraph, CudaModule, CudaStream, DevicePtr, result, sys};
use std::{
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
        ensure!(
            flag == [0],
            "{} FP16 output is non-finite or above 65504",
            self.operation
        );
        Ok(())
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
