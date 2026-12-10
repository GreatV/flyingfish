use super::*;
use half::bf16;
use sha2::{Digest, Sha256};

struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Result<Self> {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let path = std::env::temp_dir().join(format!("{prefix}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&path)?;
        Ok(Self(path))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn test_entry(
    shard: &str,
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: usize,
    layer: Option<u32>,
    role: &str,
) -> TensorEntry {
    TensorEntry {
        dtype,
        bytes,
        shape,
        shard: shard.into(),
        load: true,
        data_start: 0,
        data_offsets: [0, bytes as u64],
        scope: crate::checkpoint::TensorScope::Text,
        layer,
        role: role.into(),
        scale_name: None,
        quant: None,
        swap_halves: false,
    }
}

fn physical_half_word(fp16: bool, v: f32) -> u16 {
    if fp16 {
        half::f16::from_f32(v).to_bits()
    } else {
        bf16::from_f32(v).to_bits()
    }
}

fn make_q4_blocks(blocks: usize, seed: usize) -> (Vec<u8>, Vec<f32>) {
    let scales = [0x3c00u16, 0x3800, 0xbc00, 0x4000];
    let mut raw = vec![0u8; blocks * 18];
    let mut f32_ref = vec![0.0f32; blocks * 32];
    for b in 0..blocks {
        let sb = scales[(b + seed) % scales.len()];
        let d = half::f16::from_bits(sb).to_f32();
        raw[b * 18..b * 18 + 2].copy_from_slice(&sb.to_le_bytes());
        for j in 0..16 {
            let lo = ((j * 3 + b + seed) % 16) as u8;
            let hi = ((j * 5 + b * 2 + seed) % 16) as u8;
            raw[b * 18 + 2 + j] = lo | (hi << 4);
            f32_ref[b * 32 + j] = f32::from(i16::from(lo) - 8) * d;
            f32_ref[b * 32 + 16 + j] = f32::from(i16::from(hi) - 8) * d;
        }
    }
    (raw, f32_ref)
}

include!("weights_tests_dense.rs");
include!("weights_tests_streaming.rs");
include!("weights_tests_experts_upload.rs");
