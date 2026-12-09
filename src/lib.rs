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

pub mod audio;
pub mod backend;
pub mod bench;
#[cfg(any(feature = "cuda", test))]
pub mod breeze;
#[cfg(test)]
mod build_cache;
pub mod canary;
pub mod checkpoint;
pub mod config;
pub mod convrot;
pub mod cpu;
pub mod diarization;
pub mod dspark;
pub mod engram;
pub mod eou;
pub mod experts;
pub mod fft;
pub mod flow_unipc;
pub mod fp8;
pub mod gdn_plan;
pub mod gguf;
pub mod haru;
pub mod kv;
pub mod linear_plan;
#[cfg(test)]
mod lowp_capture;
pub mod magi2;
pub mod media;
pub mod minimax_h3;
pub mod model;
pub mod model_spec;
pub mod mtp;
pub mod multitalker;
pub mod music3;
pub mod nemotron;
pub mod op_contract;
pub mod parakeet;
pub mod pixal3d;
pub mod prefill;
pub mod prefix_state;
pub mod sampling;
pub mod serve;
pub mod sophon;
pub mod spec;
mod speech_config;
pub mod tensors;
#[cfg(test)]
pub(crate) mod test_support;
pub mod tokenizer;
pub mod trace;
pub mod tree;
pub mod tree_replay;
pub mod verify;
pub mod vision_input;
pub mod work_layout;

pub mod sparse;
