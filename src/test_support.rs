//! Helpers shared by the test modules.
#[cfg(any(feature = "cuda", feature = "rocm"))]
use anyhow::{Result, ensure};

/// The GPU-window guard: `Ok` when `FF_Q38_GPU_WINDOW` is `granted`, otherwise the error `message`.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub fn gpu_window(message: &str) -> Result<()> {
    ensure!(
        std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
        "{message}"
    );
    Ok(())
}
