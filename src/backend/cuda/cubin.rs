use crate::backend::gpu::{CudaContext, CudaModule, CudaStream};
use anyhow::{Result, ensure};
#[cfg(feature = "cuda")]
use cudarc::nvrtc::Ptx;
use std::sync::Arc;

mod binaries {
    include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
}

/// The native cubin bytes for one kernel module, or None when this build has no
/// cubin for that architecture.
#[cfg(feature = "cuda")]
pub fn bytes(name: &str, sm: u32) -> Option<&'static [u8]> {
    binaries::cubin(name, sm)
}

#[cfg(feature = "cuda")]
pub fn arches() -> &'static [u32] {
    binaries::ARCHES
}

#[cfg(all(test, feature = "rocm"))]
pub fn rocm_bytes(name: &str, gfx: &str) -> Option<&'static [u8]> {
    binaries::hsaco(name, gfx)
}

#[cfg(all(test, feature = "rocm"))]
pub fn rocm_arches() -> &'static [&'static str] {
    binaries::ARCHES
}

#[cfg(feature = "cuda")]
pub fn check(sm: u32) -> Result<()> {
    ensure!(
        binaries::ARCHES.contains(&sm),
        "missing native cubins for sm_{sm}; built architectures: {:?}",
        binaries::ARCHES
    );
    Ok(())
}

#[cfg(feature = "cuda")]
pub fn capability(ctx: &CudaContext) -> Result<u32> {
    use cudarc::driver::sys::CUdevice_attribute as A;
    let major = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
    let minor = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
    ensure!(
        major > 0 && (0..=9).contains(&minor),
        "invalid CUDA compute capability {major}.{minor}"
    );
    Ok((major * 10 + minor) as u32)
}

#[cfg(feature = "cuda")]
pub fn module(ctx: &Arc<CudaContext>, name: &str) -> Result<Arc<CudaModule>> {
    let sm = capability(ctx)?;
    let bytes = binaries::cubin(name, sm).ok_or_else(|| {
        anyhow::anyhow!(
            "missing native cubin {name} for sm_{sm}; built architectures: {:?}",
            binaries::ARCHES
        )
    })?;
    Ok(ctx.load_module(Ptx::from_binary(bytes.to_vec()))?)
}

#[cfg(feature = "rocm")]
pub fn module(ctx: &Arc<CudaContext>, name: &str) -> Result<Arc<CudaModule>> {
    let architecture = ctx.architecture();
    ensure!(
        binaries::ARCHES.contains(&architecture),
        "missing native HIP code objects for {architecture}"
    );
    let bytes = binaries::hsaco(name, architecture).ok_or_else(|| {
        anyhow::anyhow!(
            "unsupported HIP kernel module {name} for {architecture}: no compiled implementation"
        )
    })?;
    ctx.require_simt(name)?;
    ctx.load_binary(bytes)
}

#[cfg(feature = "cuda")]
fn fp16_store_symbol<'a>(
    s: &'a Arc<CudaStream>,
    module: &'a Arc<CudaModule>,
) -> Result<cudarc::driver::CudaViewMut<'a, u8>> {
    s.context().bind_to_thread()?;
    ensure!(
        s.capture_status()?
            == cudarc::driver::sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE,
        "synchronous FP16 store validation requires an uncaptured stream"
    );
    let symbol = module.get_global("ff_fp16_store_fault", s)?;
    ensure!(
        symbol.len() == 4,
        "ff_fp16_store_fault is {} bytes",
        symbol.len()
    );
    Ok(symbol)
}

// Only FP16-store targets (CUDA below sm80) define ff_fp16_store_fault in kernels.
pub(super) fn prepare_fp16_store_at(
    fp16_store: bool,
    s: &Arc<CudaStream>,
    module: &Arc<CudaModule>,
) -> Result<()> {
    if !fp16_store {
        return Ok(());
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (s, module);
        anyhow::bail!("FP16 store check requires CUDA");
    }
    #[cfg(feature = "cuda")]
    {
        let mut symbol = fp16_store_symbol(s, module)?;
        s.memset_zeros(&mut symbol)?;
        Ok(())
    }
}

#[cfg(feature = "cuda")]
pub(super) fn read_and_reset_fp16_store_fault(
    s: &Arc<CudaStream>,
    module: &Arc<CudaModule>,
) -> Result<[u8; 4]> {
    let mut symbol = fp16_store_symbol(s, module)?;
    let bytes = s.clone_dtoh(&symbol)?;
    s.memset_zeros(&mut symbol)?;
    let mut word = [0u8; 4];
    word.copy_from_slice(&bytes);
    Ok(word)
}

pub(super) fn finish_fp16_store_at(
    fp16_store: bool,
    s: &Arc<CudaStream>,
    module: &Arc<CudaModule>,
    tensor: &str,
) -> Result<()> {
    if !fp16_store {
        return Ok(());
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (s, module, tensor);
        anyhow::bail!("FP16 store check requires CUDA");
    }
    #[cfg(feature = "cuda")]
    {
        let bytes = read_and_reset_fp16_store_fault(s, module)?;
        ensure!(
            bytes == [0u8; 4],
            "FP16 store of {tensor} is non-finite or above 65504"
        );
        Ok(())
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::{binaries, check};

    #[test]
    fn exact_architecture_and_elf_only() {
        for &sm in binaries::ARCHES {
            check(sm).unwrap();
            for name in [
                "embed",
                "norm",
                "rope",
                "act",
                "sample",
                "attention",
                "mhc",
                "latent_window_attention",
            ] {
                let bytes = binaries::cubin(name, sm).unwrap();
                assert_eq!(&bytes[..4], b"\x7fELF");
            }
        }
        assert!(check(0).unwrap_err().to_string().contains("sm_0"));
        assert!(binaries::cubin("norm", 0).is_none());
    }
}
