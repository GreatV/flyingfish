//! Host objects selected at compile time; operator sources are shared.
pub use super::cuda::engine::contracts;
pub use super::cuda::engine::copy;
pub use super::cuda::engine::cubin;
pub use super::cuda::engine::mixer_state as state;
pub use super::cuda::ops::attention::decode;
pub use super::cuda::ops::attention::flash;
pub use super::cuda::ops::blas;
#[cfg(feature = "cuda")]
pub use super::cuda::ops::block;
pub use super::cuda::ops::common as ops;
pub(crate) use super::cuda::ops::linear;
pub use super::cuda::ops::sample;
pub use super::cuda::ops::verification;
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
pub use crate::backend::cuda::ops::linear::skinny_fault::Graph as CudaGraph;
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
mod tests;
