#[cfg(any(
    all(feature = "cuda", feature = "rocm"),
    all(feature = "cuda", feature = "tpu"),
    all(feature = "rocm", feature = "tpu"),
))]
compile_error!("features `cuda`, `rocm`, and `tpu` are mutually exclusive");

#[derive(Clone, Debug)]
pub struct RunOptions {
    pub device: usize,
    pub runtime_dir: std::path::PathBuf,
    pub verbose: bool,
}

impl RunOptions {
    pub fn resolve_runtime_dir(
        given: Option<&std::path::Path>,
    ) -> anyhow::Result<std::path::PathBuf> {
        if let Some(path) = given.filter(|path| !path.as_os_str().is_empty()) {
            return Ok(path.to_path_buf());
        }
        let home = std::env::var_os("HOME")
            .filter(|home| !home.is_empty())
            .ok_or_else(|| anyhow::anyhow!("HOME is unset or empty"))?;
        Ok(std::path::PathBuf::from(home).join(".flyingfish"))
    }
}

pub mod backend;
#[cfg(test)]
#[path = "../build/cache"]
mod build_cache {
    include!("../build/cache.rs");
    mod tests;
}
pub mod experts;
pub mod format;
pub mod generate;
pub mod media;
pub mod model_spec;
pub mod models;
pub mod numerics;
pub mod plan;
pub mod serve;
#[cfg(test)]
pub(crate) mod test_support;
