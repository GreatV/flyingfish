use crate::backend::gpu::{CudaContext, CudaFunction, CudaModule, CudaStream};
use anyhow::{Context, Result, ensure};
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

#[cfg(all(test, feature = "cuda"))]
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

/// The compute capability of `ctx`'s device, recorded by `record_device` at device setup.
#[cfg(feature = "cuda")]
pub fn capability(ctx: &CudaContext) -> Result<u32> {
    Ok(lookup(ctx)?.sm)
}

/// The opt-in shared memory of `ctx`'s device, recorded by `record_device` at device setup.
pub(crate) fn optin_shared_bytes(ctx: &CudaContext) -> Result<usize> {
    let bytes = lookup(ctx)?.optin;
    ensure!(bytes > 0, "device opt-in shared memory is 0");
    Ok(bytes)
}

/// One memory pool of host and device on `ctx`'s device, recorded by `record_device` at device setup.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn unified_pool(ctx: &CudaContext) -> Result<bool> {
    lookup(ctx).map(|found| found.unified_pool)
}

/// Driver queries of the compute capability since the process started; test builds only.
#[cfg(all(test, feature = "cuda"))]
pub fn capability_queries() -> usize {
    CAPABILITY_QUERIES.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(all(test, feature = "cuda"))]
static CAPABILITY_QUERIES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Driver queries of the opt-in shared memory since the process started; test builds only.
#[cfg(all(test, feature = "cuda"))]
pub(crate) fn optin_shared_queries() -> usize {
    OPTIN_SHARED_QUERIES.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(all(test, feature = "cuda"))]
static OPTIN_SHARED_QUERIES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// One recorded device of one context. The handle is weak: the entry keeps no context alive, and
/// an entry whose context is gone is never read.
struct Recorded {
    context: Weak<CudaContext>,
    #[cfg(feature = "cuda")]
    sm: u32,
    optin: usize,
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    unified_pool: bool,
}

struct Found {
    #[cfg(feature = "cuda")]
    sm: u32,
    optin: usize,
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    unified_pool: bool,
}

static RECORDED: Mutex<Vec<Recorded>> = Mutex::new(Vec::new());

fn lookup(ctx: &CudaContext) -> Result<Found> {
    let context = std::ptr::from_ref(ctx).cast_mut();
    let recorded = RECORDED
        .lock()
        .map_err(|_| anyhow::anyhow!("device record mutex poisoned"))?;
    let held = recorded
        .iter()
        .find(|held| std::ptr::eq(held.context.as_ptr(), context))
        .filter(|held| held.context.strong_count() > 0)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "no recorded device for CUDA context {context:p}; device setup records it"
            )
        })?;
    Ok(Found {
        #[cfg(feature = "cuda")]
        sm: held.sm,
        optin: held.optin,
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        unified_pool: held.unified_pool,
    })
}

/// Records `ctx`'s device once. CUDA stores the compute capability, the opt-in shared memory and
/// whether host and device share one memory pool. ROCm stores the opt-in shared memory and whether
/// host and device share one memory pool.
pub fn record_device(ctx: &Arc<CudaContext>) -> Result<()> {
    #[cfg(feature = "cuda")]
    let sm = {
        use cudarc::driver::sys::CUdevice_attribute as A;
        let major = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let minor = ctx.attribute(A::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
        #[cfg(test)]
        CAPABILITY_QUERIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        ensure!(
            major > 0 && (0..=9).contains(&minor),
            "invalid CUDA compute capability {major}.{minor}"
        );
        (major * 10 + minor) as u32
    };
    #[cfg(feature = "cuda")]
    let optin = {
        let bytes = usize::try_from(ctx.attribute(
            cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
        )?)?;
        #[cfg(test)]
        OPTIN_SHARED_QUERIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        bytes
    };
    #[cfg(feature = "rocm")]
    let optin = usize::try_from(ctx.properties.optin_shared_bytes)?;
    ensure!(optin > 0, "device opt-in shared memory is 0");
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    let unified_pool = crate::backend::cuda::sense_unified_pool(ctx)?;
    let context = Arc::downgrade(ctx);
    let mut recorded = RECORDED
        .lock()
        .map_err(|_| anyhow::anyhow!("device record mutex poisoned"))?;
    // An entry whose context is gone takes the new one's place.
    let entry = Recorded {
        context,
        #[cfg(feature = "cuda")]
        sm,
        optin,
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        unified_pool,
    };
    if let Some(place) = recorded
        .iter_mut()
        .find(|held| held.context.strong_count() == 0)
    {
        *place = entry;
    } else {
        recorded.push(entry);
    }
    Ok(())
}

/// A context of device `ordinal` for a test that builds one without a device setup. Its device
/// record is written, as device setup writes it.
#[cfg(test)]
pub fn test_context(ordinal: usize) -> Result<Arc<CudaContext>> {
    let ctx = CudaContext::new(ordinal)?;
    record_device(&ctx)?;
    Ok(ctx)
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

pub(crate) fn bind(
    module: &Arc<CudaModule>,
    module_name: &str,
    symbol: &str,
) -> Result<CudaFunction> {
    module
        .load_function(symbol)
        .with_context(|| format!("missing kernel {module_name}::{symbol}"))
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
pub(in crate::backend::cuda) fn prepare_fp16_store_at(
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
pub(in crate::backend::cuda) fn read_and_reset_fp16_store_fault(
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

pub(in crate::backend::cuda) fn finish_fp16_store_at(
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
mod tests;
