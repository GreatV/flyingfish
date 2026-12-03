use crate::backend::gpu::{CudaContext, CudaModule, CudaStream};
use anyhow::{Result, ensure};
#[cfg(feature = "cuda")]
use cudarc::nvrtc::Ptx;
use std::sync::{Arc, Mutex, Weak};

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

/// One loaded module of one context. Both handles are weak: the entry keeps neither the
/// context nor the module alive, and a context's address is not reused while its entry exists.
struct Loaded {
    context: Weak<CudaContext>,
    name: String,
    module: Weak<CudaModule>,
}

static LOADED: Mutex<Vec<Loaded>> = Mutex::new(Vec::new());

/// The module `name` of `ctx` that a holder still keeps, else the one `load` returns now. An entry
/// whose context or module is gone stays until a load takes its place: that of the same context
/// and name first, else the first one.
fn shared(
    ctx: &Arc<CudaContext>,
    name: &str,
    load: impl FnOnce() -> Result<Arc<CudaModule>>,
) -> Result<Arc<CudaModule>> {
    let context = Arc::downgrade(ctx);
    let mut loaded = LOADED
        .lock()
        .map_err(|_| anyhow::anyhow!("kernel module table mutex poisoned"))?;
    let mut place_of_name = None;
    let mut place_first = None;
    for (index, held) in loaded.iter().enumerate() {
        let of_this_name = Weak::ptr_eq(&held.context, &context) && held.name == name;
        if of_this_name && let Some(module) = held.module.upgrade() {
            return Ok(module);
        }
        if held.context.strong_count() == 0 || held.module.strong_count() == 0 {
            if of_this_name && place_of_name.is_none() {
                place_of_name = Some(index);
            } else if place_first.is_none() {
                place_first = Some(index);
            }
        }
    }
    let module = load()?;
    let entry = Loaded {
        context,
        name: name.to_owned(),
        module: Arc::downgrade(&module),
    };
    match place_of_name.or(place_first) {
        Some(index) => loaded[index] = entry,
        None => loaded.push(entry),
    }
    Ok(module)
}

/// Strong handles of the live module `name` cached for `ctx`; None when no entry of it is live.
#[cfg(all(test, feature = "cuda"))]
fn holders(ctx: &Arc<CudaContext>, name: &str) -> Option<usize> {
    let loaded = LOADED.lock().ok()?;
    let context = Arc::downgrade(ctx);
    loaded
        .iter()
        .find(|held| {
            Weak::ptr_eq(&held.context, &context)
                && held.name == name
                && held.module.strong_count() > 0
        })
        .map(|held| held.module.strong_count())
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
    let load = || Ok(ctx.load_module(Ptx::from_binary(bytes.to_vec()))?);
    // Below sm_80 a kernel module holds the FP16 store fault word, which its holders clear and
    // read in windows of their own: every call loads a module of its own there.
    if sm < 80 {
        return load();
    }
    shared(ctx, name, load)
}

#[cfg(feature = "rocm")]
pub fn module(ctx: &Arc<CudaContext>, name: &str) -> Result<Arc<CudaModule>> {
    shared(ctx, name, || {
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
    })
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
    use super::{CudaContext, binaries, capability, check, holders, module};
    use anyhow::Result;
    use std::sync::Arc;

    #[test]
    #[ignore = "requires a CUDA device"]
    fn a_module_is_loaded_once_per_context_and_kept_by_its_holders() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let first = module(&ctx, "norm")?;
        let again = module(&ctx, "norm")?;
        if capability(&ctx)? < 80 {
            assert!(
                !Arc::ptr_eq(&first, &again),
                "below sm_80 a module is loaded for each call"
            );
            assert_eq!(holders(&ctx, "norm"), None, "below sm_80 no module is kept");
            return Ok(());
        }
        assert!(
            Arc::ptr_eq(&first, &again),
            "one module per context and name"
        );
        assert_eq!(holders(&ctx, "norm"), Some(2));
        drop(again);
        assert_eq!(holders(&ctx, "norm"), Some(1));
        let other = module(&ctx, "act")?;
        assert!(!Arc::ptr_eq(&first, &other), "one module per name");
        drop((first, other));
        assert_eq!(holders(&ctx, "norm"), None, "released with its last holder");
        let reloaded = module(&ctx, "norm")?;
        assert_eq!(holders(&ctx, "norm"), Some(1));
        let other_context = CudaContext::new(0)?;
        assert!(
            !Arc::ptr_eq(&reloaded, &module(&other_context, "norm")?),
            "one module a context"
        );
        drop((reloaded, ctx));
        Ok(())
    }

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
