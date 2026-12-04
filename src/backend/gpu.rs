//! Host objects selected at compile time; operator sources are shared.
pub use super::cuda::blas;
#[cfg(feature = "cuda")]
pub use super::cuda::block;
pub(crate) use super::cuda::linear;
pub use super::cuda::{contracts, copy, cubin, decode, flash, ops, sample, state, verification};
#[cfg(feature = "rocm")]
pub(crate) use super::hip::EVENT_DISABLE_TIMING;
#[cfg(feature = "rocm")]
pub use super::hip::{
    Context as CudaContext, DevicePtr, DevicePtrMut, DeviceRepr, Event as CudaEvent,
    Function as CudaFunction, Graph as CudaGraph, LaunchConfig, Module as CudaModule,
    PinnedHostSlice, PushKernelArg, Slice as CudaSlice, Stream as CudaStream, ValidAsZeroBits,
    View as CudaView, ViewMut as CudaViewMut,
};
#[cfg(feature = "cuda")]
pub(crate) const EVENT_DISABLE_TIMING: cudarc::driver::sys::CUevent_flags =
    cudarc::driver::sys::CUevent_flags::CU_EVENT_DISABLE_TIMING;
#[cfg(feature = "cuda")]
pub use crate::backend::cuda::skinny_fault::Graph as CudaGraph;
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

#[cfg(test)]
#[path = "cuda/dense_tests.rs"]
mod tests;
