//! Helpers shared by the test modules.
use anyhow::{Result, ensure};

pub(crate) mod lowp_capture;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) mod mhc;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) mod sass;
#[cfg(feature = "tpu")]
pub(crate) mod tpu;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) mod w4a8;

/// The environment variable that grants a test a GPU window: `granted`.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub const GPU_WINDOW: &str = "FF_Q38_GPU_WINDOW";

/// The GPU-window guard: `Ok` when `GPU_WINDOW` is `granted`, otherwise the error `message`.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub fn gpu_window(message: &str) -> Result<()> {
    ensure!(
        std::env::var(GPU_WINDOW).as_deref() == Ok("granted"),
        "{message}"
    );
    Ok(())
}

pub(crate) fn env(key: &str) -> anyhow::Result<std::path::PathBuf> {
    use anyhow::Context as _;
    Ok(std::path::PathBuf::from(
        std::env::var_os(key).with_context(|| format!("{key} missing"))?,
    ))
}

pub(crate) fn expert_geometry_8() -> crate::experts::catalogue::ExpertGeometry {
    crate::experts::catalogue::ExpertGeometry {
        first_layer: 0,
        layers: 2,
        experts: 8,
        hidden: 8,
        intermediate: 4,
        top_k: 2,
    }
}

pub(crate) fn expert_geometry_4() -> crate::experts::catalogue::ExpertGeometry {
    crate::experts::catalogue::ExpertGeometry {
        first_layer: 0,
        layers: 2,
        experts: 4,
        hidden: 8,
        intermediate: 4,
        top_k: 2,
    }
}

pub(crate) fn max_abs_bf16(a: &[half::bf16], b: &[half::bf16]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a.to_f32() - b.to_f32()).abs())
        .fold(0.0, f32::max)
}

pub(crate) fn rmse_bf16(a: &[half::bf16], b: &[half::bf16]) -> f32 {
    assert_eq!(a.len(), b.len());
    if a.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = a
        .iter()
        .zip(b)
        .map(|(a, b)| {
            let d = f64::from(a.to_f32()) - f64::from(b.to_f32());
            d * d
        })
        .sum();
    (sum_sq / a.len() as f64).sqrt() as f32
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn bit_diff(got: &[half::bf16], expected: &[half::bf16]) -> usize {
    got.iter()
        .zip(expected)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count()
        + got.len().abs_diff(expected.len())
}

pub(crate) fn fill_bf16(len: usize) -> Vec<half::bf16> {
    (0..len)
        .map(|i| half::bf16::from_f32(((i % 17) as i32 - 8) as f32 / 16.0))
        .collect()
}

pub(crate) fn bf16_tensor(file: &safetensors::SafeTensors<'_>, name: &str) -> Vec<half::bf16> {
    let view = file.tensor(name).unwrap();
    assert_eq!(view.dtype(), safetensors::Dtype::BF16, "{name}");
    view.data()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| half::bf16::from_le_bytes([chunk[0], chunk[1]]))
        .collect()
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn tensor<T: Copy, const R: usize>(
    ptr: u64,
    shape: [u32; R],
) -> Result<crate::backend::cuda::engine::contracts::Tensor<T, R>> {
    let (stride, count) = crate::backend::cuda::engine::contracts::dense_layout(shape)?;
    unsafe {
        crate::backend::cuda::engine::contracts::Tensor::new(
            ptr,
            shape,
            stride,
            count * std::mem::size_of::<T>() as u64,
        )
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn admit_logit_bits(engine: &crate::backend::cuda::engine::Engine) -> Result<Vec<u32>> {
    let row = engine.decode_logits()?;
    ensure!(
        row.iter().all(|value| value.is_finite()),
        "Runner FAIL non-finite logits"
    );
    Ok(row.into_iter().map(f32::to_bits).collect())
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn admit_same_bits(step: usize, left: &[u32], right: &[u32]) -> Result<()> {
    let mismatch = left
        .iter()
        .zip(right)
        .position(|(left, right)| left != right);
    ensure!(
        left.len() == right.len() && mismatch.is_none(),
        "DEFECT admit logits differ at step {step} len {}/{} index {mismatch:?}",
        left.len(),
        right.len()
    );
    Ok(())
}

pub(crate) fn read_f32(st: &safetensors::SafeTensors<'_>, key: &str) -> Result<Vec<f32>> {
    let tensor = st.tensor(key)?;
    ensure!(
        tensor.dtype() == safetensors::Dtype::F32,
        "tensor {key} dtype"
    );
    let bytes = tensor.data();
    ensure!(bytes.len() % 4 == 0, "tensor {key} unaligned F32 bytes");
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect())
}

pub(crate) fn read_i64(st: &safetensors::SafeTensors<'_>, key: &str) -> Result<Vec<i64>> {
    let tensor = st.tensor(key)?;
    ensure!(
        tensor.dtype() == safetensors::Dtype::I64,
        "tensor {key} dtype"
    );
    let bytes = tensor.data();
    Ok(bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| {
            i64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ])
        })
        .collect())
}

#[cfg(feature = "cuda")]
pub(crate) fn eou_metrics(candidate: &[f32], reference: &[f32]) -> Result<(f64, f64)> {
    crate::numerics::verify::max_abs_rmse("eou.metrics", candidate, reference)
}

pub(crate) struct TempDir(std::path::PathBuf);

impl TempDir {
    pub(crate) fn new(prefix: &str) -> std::io::Result<Self> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}-{}-{id}", std::process::id()));
        std::fs::create_dir_all(&path)?;
        Ok(Self(path))
    }

    pub(crate) fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl std::ops::Deref for TempDir {
    type Target = std::path::Path;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<std::path::Path> for TempDir {
    fn as_ref(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub(crate) fn write_nemo_config(tag: &str, yaml: &str) -> Result<std::path::PathBuf> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "ff-{tag}-{}-{}.nemo",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed),
    ));
    std::fs::write(
        &path,
        crate::format::checkpoint::tar_archive(&[("model_config.yaml", yaml.as_bytes())]),
    )?;
    Ok(path)
}
