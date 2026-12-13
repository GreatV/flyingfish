use super::*;

/// Removes the BLAS runtime directory when the block-cell gate returns.
pub(super) struct BlockRuntime(pub(super) PathBuf);

impl Drop for BlockRuntime {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub(super) fn env_dir(key: &str) -> Result<PathBuf> {
    std::env::var_os(key)
        .map(PathBuf::from)
        .with_context(|| format!("{key} missing"))
}

fn read_exact(path: &Path, bytes: usize) -> Result<Vec<u8>> {
    let data = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        data.len() == bytes,
        "{} is {} bytes, expected {bytes}",
        path.display(),
        data.len()
    );
    Ok(data)
}

pub(super) fn read_bf16(path: &Path, elements: usize) -> Result<Vec<bf16>> {
    let data = read_exact(path, elements * 2)?;
    Ok(data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16::from_le_bytes(*b))
        .collect())
}

pub(super) fn read_f32(path: &Path, elements: usize) -> Result<Vec<f32>> {
    let data = read_exact(path, elements * 4)?;
    Ok(data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

/// `(max_abs, rmse)` in f64. Reference pairs are measured in f32.
pub(super) fn max_rmse(candidate: &[f64], reference: &[f64]) -> Result<(f64, f64)> {
    crate::numerics::verify::max_abs_rmse("h3.max_rmse", candidate, reference)
}

pub(super) fn f64_of_bf16(values: &[bf16]) -> Vec<f64> {
    values.iter().map(|v| f64::from(v.to_f32())).collect()
}

pub(super) fn f64_of_f32(values: &[f32]) -> Vec<f64> {
    values.iter().copied().map(f64::from).collect()
}

/// 6-step raw table cast f64 to f32, then `shift * base / ((shift - 1) * base + 1)` in f32.
pub(super) fn step_grid(shift: f32) -> Schedule {
    let raw = [
        1.0f64, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0.0,
    ];
    let sigmas: Vec<f32> = raw
        .iter()
        .map(|&base| {
            let base = base as f32;
            shift * base / ((shift - 1.0) * base + 1.0)
        })
        .collect();
    let timesteps = sigmas[..sigmas.len() - 1]
        .iter()
        .map(|sigma| 1.0 - sigma)
        .collect();
    Schedule { sigmas, timesteps }
}

pub(super) fn assert_step_grids(video: &Schedule, audio: &Schedule) -> Result<()> {
    let flow = hyperflow_steps(6)?;
    ensure!(
        flow.len() == 6 && video.sigmas.len() == 7 && audio.sigmas.len() == 7,
        "step grid extent"
    );
    for (k, step) in flow.iter().enumerate() {
        ensure!(
            video.timesteps[k].to_bits() == step.video_t.to_bits()
                && (1.0 - video.sigmas[k + 1]).to_bits() == step.video_r.to_bits(),
            "video grid step {k} differs from hyperflow_steps"
        );
        ensure!(
            audio.timesteps[k].to_bits() == step.audio_t.to_bits()
                && (1.0 - audio.sigmas[k + 1]).to_bits() == step.audio_r.to_bits(),
            "audio grid step {k} differs from hyperflow_steps"
        );
        ensure!(
            video.sigmas[k] != 0.0 && audio.sigmas[k] != 0.0,
            "evaluation sigma {k} is zero"
        );
    }
    Ok(())
}

#[test]
fn hyperflow_step_grid_matches_hyperflow_steps() -> Result<()> {
    assert_step_grids(&step_grid(12.0), &step_grid(3.0))
}
