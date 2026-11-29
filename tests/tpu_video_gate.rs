#![cfg(feature = "tpu")]

use anyhow::{Context, Result, ensure};
use flyingfish::{
    backend::tpu::{
        TpuDevice,
        dit_block::active_h3_block_bytes_from_spec,
        hlo::{FlashAttentionHloSpec, VideoNormOutHeadsHloSpec, VideoProjInHloSpec},
        plan::{BlockPlacement, ModelFootprint, TpuPlacementPlan, TpuTopology},
        video_dit::{
            SingleBlockInput, TpuVideoDit, TpuVideoDitOptions, VideoSampleOverrides,
            run_flash_attention_isolated, run_lora_branch_isolated,
            run_single_video_block_isolated, run_single_video_block_zero_scale_pair,
            run_video_norm_out_heads_isolated, run_video_proj_in_pack_isolated,
            run_video_refiner_isolated,
        },
        video_session::{TpuVideoSession, TpuVideoSessionOptions, VideoSessionShape},
    },
    minimax_h3::{Geometry, H3Spec, KeyframeAnchor, PackedLayout, TEXT_TAG},
};
use half::bf16;
use memmap2::MmapOptions;
use safetensors::{Dtype, SafeTensors};
use serde::Serialize;
use std::{
    env,
    fs::{self, File},
    path::{Path, PathBuf},
    time::Instant,
};

// Frozen 2026-11-29 pre-TPU tolerances (3.0x publisher BF16-vs-F32 allow_tf32=False floors on RTX 4090,
// except Stage 6A.4 8-step finals which use disclosed BF16 flash vs BF16 efficient floor):
// - 6A.1 flash_r2500_h8: floor rmse=1.615073e-3, max_abs=3.054810e-2 (ctrl mask_last_k 35.46x)
// - 6A.1 blk0 pre-registered energy partition (E_c / sum(E) >= 0.01): outlier=[3474, 4405] (78.30% r2500, 67.82% r9000)
//   - blk0_r2500 bulk: floor rmse=7.958843e-2, max_abs=5.210144 (ctrl mask_last_k 3.96x, transpose_rope_hw 3.63x)
//   - blk0_r2500 outlier: floor rmse=7.837205, max_abs=92.561523
//   - blk0_r9000 bulk: floor rmse=4.932992e-2, max_abs=5.095276 (ctrl repeat_ffn_input 18.41x)
//   - blk0_r9000 outlier: floor rmse=3.711889, max_abs=93.767090 (ctrl repeat_ffn_input 14.14x)
// - 6A.1 isolated LoRA branch (R=2500, scale=0.0625, ctrl wrong_layer_lora block 1 in block 0):
//   - attn.to_q: floor rmse=5.435194e-7, max_abs=1.709955e-5 (ctrl 273.42x)
//   - ff.net.0.proj: floor rmse=3.920733e-7, max_abs=1.441874e-5 (ctrl 252.03x)
// - 2026-11-29T21:38:24Z gate correction (4d): cross-compile bit equality between two distinct XLA modules
//   (27-arg rank-128 LoRA at scale=0 vs 14-arg rank-0 base) gave 24,785/13,440,000 bit diffs on v5e1 (Session 6Aa).
//   Gated invariant is same-executable y(rank 128, scale 0, block-0 LoRA) == y(rank 128, scale 0, block-1 LoRA)
//   (0 bit diffs); cross-compile diff is reported with rmse/max_abs/max BF16 ULP and gated at frozen 6A.1 tolerances.
// - 6A.2 refiner (R=137, +LoRA): floor rmse=1.578846e-2, max_abs=4.857521e-1 (ctrl skip_blocks 59.92x)
// - 6A.2 pack_i2va (R=435): floor rmse=2.235235e-3, max_abs=6.224823e-2 (ctrl swap_segments 170.19x)
// - 6A.2 pack_t2va (R=371): floor rmse=1.914533e-3, max_abs=6.151390e-2
// - 6A.2 norm_out_heads (R=435): video floor 2.451194e-2 / 1.190192e-1 (shift_ts 4.68x), audio 2.212640e-2 / 7.386136e-2 (9.52x)
// - 6A.3 compact 50-block 8-step (R=3369); dated 2026-11-30T01:34:43Z floor rule (4d):
//   floor = max(BF16 flash vs F32 efficient, BF16 flash vs BF16 efficient) on the same compact inputs, tol = 3x.
//   - step0 video: max(5.955518e-2, 5.079649e-2) / max(8.528624e-1, 7.188125e-1) (unchanged; unpin 4.74x)
//   - step0 audio: max(7.171850e-2, 2.867596e-2) / max(2.800470e-1, 4.054117e-1) (max_abs tol 0.840141 -> 1.216235; unpin 3.16x)
//   - final video: max(2.542087e-2, 1.792825e-2) / max(2.703393e-1, 2.501895e-1) (unchanged; wrong_euler_sign 33.91x, unpin 11.67x)
//   - final audio: max(2.716869e-2, 4.980472e-2) / max(1.363060e-1, 2.038057e-1) (tol 0.081506/0.408918 -> 0.149414/0.611417; gated ctrl wrong_euler_sign 10.78x; unpin reported at 2.44x)
// - 6A.4 production 5.2s 124f 768x1344 I2VA (R=40,045):
//   - step0 video (F32 floor) 3.214171e-2 / 4.357672e-1, step0 audio (F32 floor) 3.861265e-2 / 2.361283e-1
//   - final video (BF16 efficient floor) 1.501386e-2 / 2.132959e-1 (req_b 3.50x)
//   - final audio (BF16 efficient floor) 4.969785e-2 / 4.244974e-1 (discrimination covered by 6A.3)
const FLASH_R2500_RMSE_TOL: f64 = 4.845_219e-3;
const FLASH_R2500_MAX_ABS_TOL: f64 = 9.164_429e-2;

const BLK0_OUTLIER_CHANNELS: [usize; 2] = [3474, 4405];
const BLK0_R2500_BULK_RMSE_TOL: f64 = 2.387_653e-1;
const BLK0_R2500_BULK_MAX_ABS_TOL: f64 = 15.630_432;
const BLK0_R2500_OUTLIER_RMSE_TOL: f64 = 23.511_615;
const BLK0_R2500_OUTLIER_MAX_ABS_TOL: f64 = 277.684_570;

const BLK0_R9000_BULK_RMSE_TOL: f64 = 1.479_898e-1;
const BLK0_R9000_BULK_MAX_ABS_TOL: f64 = 15.285_828;
const BLK0_R9000_OUTLIER_RMSE_TOL: f64 = 11.135_667;
const BLK0_R9000_OUTLIER_MAX_ABS_TOL: f64 = 281.301_270;

const LORA_TO_Q_RMSE_TOL: f64 = 1.630_558e-6;
const LORA_TO_Q_MAX_ABS_TOL: f64 = 5.129_864e-5;
const LORA_FF0_RMSE_TOL: f64 = 1.176_220e-6;
const LORA_FF0_MAX_ABS_TOL: f64 = 4.325_621e-5;

const REFINER_RMSE_TOL: f64 = 4.736_538e-2;
const REFINER_MAX_ABS_TOL: f64 = 1.457_256;
const PACK_I2VA_RMSE_TOL: f64 = 6.705_705e-3;
const PACK_I2VA_MAX_ABS_TOL: f64 = 1.867_447e-1;
const PACK_T2VA_RMSE_TOL: f64 = 5.743_600e-3;
const PACK_T2VA_MAX_ABS_TOL: f64 = 1.845_417e-1;
const HEADS_VIDEO_RMSE_TOL: f64 = 7.353_583e-2;
const HEADS_VIDEO_MAX_ABS_TOL: f64 = 3.570_576e-1;
const HEADS_AUDIO_RMSE_TOL: f64 = 6.637_921e-2;
const HEADS_AUDIO_MAX_ABS_TOL: f64 = 2.215_841e-1;

const COMPACT_STEP0_VIDEO_RMSE_TOL: f64 = 1.786_655e-1;
const COMPACT_STEP0_VIDEO_MAX_ABS_TOL: f64 = 2.558_587;
const COMPACT_STEP0_AUDIO_RMSE_TOL: f64 = 2.151_555e-1;
const COMPACT_STEP0_AUDIO_MAX_ABS_TOL: f64 = 1.216_235;
const COMPACT_FINAL_VIDEO_RMSE_TOL: f64 = 7.626_261e-2;
const COMPACT_FINAL_VIDEO_MAX_ABS_TOL: f64 = 8.110_178e-1;
const COMPACT_FINAL_AUDIO_RMSE_TOL: f64 = 1.494_142e-1;
const COMPACT_FINAL_AUDIO_MAX_ABS_TOL: f64 = 6.114_171e-1;

const PROD_STEP0_VIDEO_RMSE_TOL: f64 = 9.642_512e-2;
const PROD_STEP0_VIDEO_MAX_ABS_TOL: f64 = 1.307_302;
const PROD_STEP0_AUDIO_RMSE_TOL: f64 = 1.158_380e-1;
const PROD_STEP0_AUDIO_MAX_ABS_TOL: f64 = 7.083_850e-1;
const PROD_FINAL_VIDEO_RMSE_TOL: f64 = 4.504_159e-2;
const PROD_FINAL_VIDEO_MAX_ABS_TOL: f64 = 6.398_878e-1;
const PROD_FINAL_AUDIO_RMSE_TOL: f64 = 1.490_936e-1;
const PROD_FINAL_AUDIO_MAX_ABS_TOL: f64 = 1.273_492;

const CTRL_MIN_MULT: f64 = 3.0;
const HBM_RESERVE_5_2_GIB: u64 = 5_583_457_484;
const HBM_RELEASE_SLACK_BYTES: i64 = 32 * 1024 * 1024;
const H3_HIDDEN: usize = 5376;
const H3_VIDEO_PATCH_DIM: usize = 96;
const H3_AUDIO_DIM: usize = 32;
const H3_LORA_RANK: usize = 128;

#[derive(Clone, Copy, Debug, Serialize)]
struct DiffStats {
    rmse: f64,
    max_abs: f64,
    mean_abs: f64,
    cos: f64,
}

impl DiffStats {
    fn from_f32(cand: &[f32], reference: &[f32]) -> Result<Self> {
        ensure!(
            !cand.is_empty() && cand.len() == reference.len(),
            "DiffStats len mismatch: cand={} ref={}",
            cand.len(),
            reference.len()
        );
        let mut sq = 0.0f64;
        let mut abs_sum = 0.0f64;
        let mut max_abs = 0.0f64;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a_f, &b_f) in cand.iter().zip(reference.iter()) {
            ensure!(
                a_f.is_finite() && b_f.is_finite(),
                "non-finite value in DiffStats"
            );
            let a = f64::from(a_f);
            let b = f64::from(b_f);
            let d = (a - b).abs();
            sq += d * d;
            abs_sum += d;
            if d > max_abs {
                max_abs = d;
            }
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        let n = cand.len() as f64;
        let cos = dot / (na.sqrt() * nb.sqrt() + 1e-12);
        Ok(Self {
            rmse: (sq / n).sqrt(),
            max_abs,
            mean_abs: abs_sum / n,
            cos,
        })
    }

    fn from_bf16(cand: &[bf16], reference: &[bf16]) -> Result<Self> {
        let a: Vec<f32> = cand.iter().map(|v| v.to_f32()).collect();
        let b: Vec<f32> = reference.iter().map(|v| v.to_f32()).collect();
        Self::from_f32(&a, &b)
    }

    fn partitioned_bf16(
        cand: &[bf16],
        reference: &[bf16],
        rows: usize,
        cols: usize,
        outliers: &[usize],
    ) -> Result<(Self, Self)> {
        ensure!(
            cand.len() == rows * cols && reference.len() == rows * cols,
            "partitioned len mismatch"
        );
        let mut is_out = vec![false; cols];
        for &c in outliers {
            ensure!(c < cols, "outlier channel {c} >= {cols}");
            is_out[c] = true;
        }
        let mut bulk_a = Vec::with_capacity(rows * (cols - outliers.len()));
        let mut bulk_b = Vec::with_capacity(rows * (cols - outliers.len()));
        let mut out_a = Vec::with_capacity(rows * outliers.len());
        let mut out_b = Vec::with_capacity(rows * outliers.len());
        for r in 0..rows {
            let base = r * cols;
            for c in 0..cols {
                let a = cand[base + c].to_f32();
                let b = reference[base + c].to_f32();
                if is_out[c] {
                    out_a.push(a);
                    out_b.push(b);
                } else {
                    bulk_a.push(a);
                    bulk_b.push(b);
                }
            }
        }
        Ok((
            Self::from_f32(&bulk_a, &bulk_b)?,
            Self::from_f32(&out_a, &out_b)?,
        ))
    }

    fn within(&self, rmse_tol: f64, max_abs_tol: f64) -> bool {
        self.rmse <= rmse_tol && self.max_abs <= max_abs_tol
    }
}

fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Bit-exact reproduction of the capture dyadic pattern (Euclidean `div_euclid(4)` matches Python `// 4`).
fn exact_dyadic_pattern(rows: usize, cols: usize, seed: u64, scale_pow2: i32) -> Vec<bf16> {
    let scale = 2.0f32.powi(scale_pow2);
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let ru = r as u64;
        let wave_r = (((ru % 251) as i32) - 125).div_euclid(4);
        let r_base = ru.wrapping_mul(1_000_003).wrapping_add(seed);
        for c in 0..cols {
            let cu = c as u64;
            let h = splitmix64(r_base.wrapping_add(cu.wrapping_mul(9176)));
            let jitter = ((h >> 57) as i32) - 64;
            let wave_c = (((cu % 257) as i32) - 128).div_euclid(4);
            let k = (jitter + wave_r + wave_c).clamp(-127, 127) as f32;
            out.push(bf16::from_f32(k * scale));
        }
    }
    out
}

fn open_st(path: &Path) -> Result<(memmap2::Mmap, SafeTensors<'static>)> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    // SAFETY: read-only memory map of an immutable test fixture kept alive alongside `SafeTensors`.
    let mmap = unsafe { MmapOptions::new().map(&file) }
        .with_context(|| format!("mmap {}", path.display()))?;
    let bytes: &'static [u8] = unsafe { std::slice::from_raw_parts(mmap.as_ptr(), mmap.len()) };
    let st =
        SafeTensors::deserialize(bytes).with_context(|| format!("parse {}", path.display()))?;
    Ok((mmap, st))
}

fn read_st_bf16(st: &SafeTensors<'_>, name: &str, expected: &[usize]) -> Result<Vec<bf16>> {
    let v = st.tensor(name).with_context(|| format!("missing {name}"))?;
    ensure!(
        v.dtype() == Dtype::BF16 && v.shape() == expected,
        "{name} dtype/shape {:?}/{:?} != BF16/{expected:?}",
        v.dtype(),
        v.shape()
    );
    Ok(v.data()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| bf16::from_le_bytes(b))
        .collect())
}

fn read_st_f32(st: &SafeTensors<'_>, name: &str, expected: &[usize]) -> Result<Vec<f32>> {
    let v = st.tensor(name).with_context(|| format!("missing {name}"))?;
    ensure!(
        v.dtype() == Dtype::F32 && v.shape() == expected,
        "{name} dtype/shape {:?}/{:?} != F32/{expected:?}",
        v.dtype(),
        v.shape()
    );
    Ok(v.data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect())
}

fn read_st_f64_pos(st: &SafeTensors<'_>, name: &str, rows: usize) -> Result<Vec<[f64; 3]>> {
    let v = st.tensor(name).with_context(|| format!("missing {name}"))?;
    ensure!(
        v.dtype() == Dtype::F64 && v.shape() == [rows, 3],
        "{name} dtype/shape {:?}/{:?} != F64/[{rows}, 3]",
        v.dtype(),
        v.shape()
    );
    let flat: Vec<f64> = v
        .data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&b| f64::from_le_bytes(b))
        .collect();
    Ok(flat.as_chunks::<3>().0.to_vec())
}

fn read_st_i32(st: &SafeTensors<'_>, name: &str, expected: &[usize]) -> Result<Vec<i32>> {
    let v = st.tensor(name).with_context(|| format!("missing {name}"))?;
    ensure!(
        v.dtype() == Dtype::I32 && v.shape() == expected,
        "{name} dtype/shape {:?}/{:?} != I32/{expected:?}",
        v.dtype(),
        v.shape()
    );
    Ok(v.data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| i32::from_le_bytes(b))
        .collect())
}

fn count_bf16_bit_diffs(a: &[bf16], b: &[bf16]) -> Result<usize> {
    ensure!(a.len() == b.len(), "bf16 len mismatch");
    Ok(a.iter()
        .zip(b.iter())
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count())
}

fn max_bf16_ulp_diff(a: &[bf16], b: &[bf16]) -> Result<u32> {
    ensure!(a.len() == b.len(), "bf16 len mismatch");
    let ord = |v: bf16| -> i32 {
        let bits = v.to_bits();
        if (bits & 0x7fff) == 0 {
            0
        } else if (bits & 0x8000) != 0 {
            -i32::from(bits & 0x7fff)
        } else {
            i32::from(bits)
        }
    };
    let mut max_ulp = 0u32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        ensure!(
            x.is_finite() && y.is_finite(),
            "non-finite bf16 in ULP diff"
        );
        let diff = ord(x).abs_diff(ord(y));
        if diff > max_ulp {
            max_ulp = diff;
        }
    }
    Ok(max_ulp)
}

#[derive(Clone, Copy, Debug, Serialize)]
struct ZeroScaleCheckReport {
    same_exec_bit_diffs: usize,
    cross_compile_bit_diffs: usize,
    cross_compile_max_bf16_ulp: u32,
    cross_compile_bulk: DiffStats,
    cross_compile_outlier: DiffStats,
}

impl ZeroScaleCheckReport {
    fn passed(&self) -> bool {
        let bulk = self.cross_compile_bulk;
        let out = self.cross_compile_outlier;
        let bulk_ok = bulk.within(BLK0_R2500_BULK_RMSE_TOL, BLK0_R2500_BULK_MAX_ABS_TOL);
        let out_ok = out.within(BLK0_R2500_OUTLIER_RMSE_TOL, BLK0_R2500_OUTLIER_MAX_ABS_TOL);
        self.same_exec_bit_diffs == 0 && bulk_ok && out_ok
    }
}

fn run_blk0_r2500_zero_scale_check(
    dev: &TpuDevice,
    transformer_dir: &Path,
    lora_path: &Path,
    input: &SingleBlockInput<'_>,
) -> Result<ZeroScaleCheckReport> {
    let (y_z_blk0, y_z_blk1) =
        run_single_video_block_zero_scale_pair(dev, transformer_dir, lora_path, (0, 1), input)?;
    let same_exec_bit_diffs = count_bf16_bit_diffs(&y_z_blk0, &y_z_blk1)?;
    let b2500_nolora = run_single_video_block_isolated(dev, transformer_dir, None, 0, input)?;
    let cross_compile_bit_diffs = count_bf16_bit_diffs(&y_z_blk0, &b2500_nolora.output)?;
    let cross_compile_max_bf16_ulp = max_bf16_ulp_diff(&y_z_blk0, &b2500_nolora.output)?;
    let (cross_compile_bulk, cross_compile_outlier) = DiffStats::partitioned_bf16(
        &y_z_blk0,
        &b2500_nolora.output,
        2500,
        H3_HIDDEN,
        &BLK0_OUTLIER_CHANNELS,
    )?;
    Ok(ZeroScaleCheckReport {
        same_exec_bit_diffs,
        cross_compile_bit_diffs,
        cross_compile_max_bf16_ulp,
        cross_compile_bulk,
        cross_compile_outlier,
    })
}

fn count_f32_bit_diffs(a: &[f32], b: &[f32]) -> Result<usize> {
    ensure!(a.len() == b.len(), "f32 len mismatch");
    Ok(a.iter()
        .zip(b.iter())
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count())
}

fn required_env_path(key: &str) -> Result<PathBuf> {
    let val = env::var(key).with_context(|| format!("env var {key} is required"))?;
    Ok(PathBuf::from(val))
}

fn write_json_report<T: Serialize>(name: &str, value: &T) -> Result<()> {
    if let Ok(dir) = env::var("FF_TPU_GATE_OUT") {
        let p = Path::new(&dir).join(name);
        fs::write(&p, serde_json::to_vec_pretty(value)?)
            .with_context(|| format!("write {}", p.display()))?;
    }
    Ok(())
}

#[test]
fn exact_dyadic_pattern_uses_floor_division_and_is_bf16_exact() {
    let pat = exact_dyadic_pattern(4, 4, 60109, -8);
    assert_eq!(pat.len(), 16);
    for &v in &pat {
        assert!(v.is_finite());
        let f = v.to_f32();
        assert_eq!(bf16::from_f32(f).to_bits(), v.to_bits());
    }
    // Negative numerator (-125) / 4 differs between trunc (-31) and floor (-32).
    assert_eq!((-125i32).div_euclid(4), -32);
    assert_eq!((-128i32).div_euclid(4), -32);
    let pz = [bf16::from_bits(0x0000)];
    let nz = [bf16::from_bits(0x8000)];
    let one = [bf16::from_bits(0x3f80)];
    let next = [bf16::from_bits(0x3f81)];
    assert_eq!(max_bf16_ulp_diff(&pz, &nz).unwrap(), 0);
    assert_eq!(max_bf16_ulp_diff(&one, &next).unwrap(), 1);
}

#[test]
fn tpu_video_placement_budget_uses_spec_derived_block_bytes() -> Result<()> {
    let spec = H3Spec::parse(&serde_json::from_str(include_str!(
        "data/minimax-h3-transformer-config.json"
    ))?)?;
    let base_bytes = active_h3_block_bytes_from_spec(&spec, 0);
    let lora_bytes = active_h3_block_bytes_from_spec(&spec, H3_LORA_RANK);
    assert!(lora_bytes > base_bytes);

    let gib = 1024u64 * 1024 * 1024;
    let v6e1 = TpuTopology {
        chip_kind: "TPU v6e".to_string(),
        hbm_limit_bytes: (31.25 * gib as f64) as u64,
        hbm_baseline_used_bytes: 256 * 1024 * 1024,
        host_available_bytes: 160 * gib,
        has_pinned_host: true,
        h2d_bytes_per_s: None,
    };
    let footprint_5s = ModelFootprint {
        persistent_hbm_bytes: HBM_RESERVE_5_2_GIB + gib,
        compiled_block_peak_bytes: lora_bytes + 3 * gib,
        compiled_block_weight_arg_bytes: lora_bytes,
        block_weight_bytes: vec![lora_bytes; spec.layers],
    };
    let plan_5s = TpuPlacementPlan::derive(&v6e1, &footprint_5s)?;
    assert!(plan_5s.count(BlockPlacement::HbmResident) > 0);
    assert_eq!(plan_5s.count(BlockPlacement::DiskStreamed), 0);
    assert_eq!(plan_5s.prefetch_depth, 2);

    // 14.375 s (345 frames, R=106,301) fits v6e1 with 0 disk spill.
    let geom_max = Geometry::resolve(&spec, 768, 1344, 345)?;
    let layout_max = PackedLayout::build(
        &spec,
        &geom_max,
        &vec![TEXT_TAG; 1327],
        &[KeyframeAnchor::First],
    )?;
    assert_eq!(layout_max.rows(), 106_301);
    let footprint_14s = ModelFootprint {
        persistent_hbm_bytes: HBM_RESERVE_5_2_GIB + 3 * gib,
        compiled_block_peak_bytes: lora_bytes + 7 * gib,
        compiled_block_weight_arg_bytes: lora_bytes,
        block_weight_bytes: vec![lora_bytes; spec.layers],
    };
    let plan_14s = TpuPlacementPlan::derive(&v6e1, &footprint_14s)?;
    assert_eq!(plan_14s.count(BlockPlacement::DiskStreamed), 0);
    assert_eq!(plan_14s.prefetch_depth, 2);

    // Discriminating control: capping host RAM below 50 blocks triggers DiskStreamed tail.
    let mut low_ram = v6e1;
    low_ram.host_available_bytes = 8 * gib;
    let plan_spill = TpuPlacementPlan::derive(&low_ram, &footprint_5s)?;
    assert!(plan_spill.count(BlockPlacement::DiskStreamed) > 0);
    Ok(())
}

#[derive(Serialize)]
struct Step6aaReport {
    chip_kind: String,
    active_block_bytes: u64,
    flash_cand: DiffStats,
    flash_ctrl_mask_last_k: DiffStats,
    flash_ctrl_ratio: f64,
    blk0_r2500_bulk: DiffStats,
    blk0_r2500_outlier: DiffStats,
    blk0_r2500_ctrl_mask_bulk: DiffStats,
    blk0_r2500_ctrl_mask_ratio: f64,
    blk0_r2500_ctrl_rope_bulk: DiffStats,
    blk0_r2500_ctrl_rope_ratio: f64,
    blk0_r2500_zero_scale: ZeroScaleCheckReport,
    blk0_r2500_compiled_peak_bytes: u64,
    blk0_r9000_bulk: DiffStats,
    blk0_r9000_outlier: DiffStats,
    blk0_r9000_ctrl_repeat_ffn_bulk: DiffStats,
    blk0_r9000_ctrl_repeat_ffn_ratio: f64,
    blk0_r9000_compiled_peak_bytes: u64,
    lora_to_q: DiffStats,
    lora_to_q_ctrl_wrong_layer: DiffStats,
    lora_to_q_ctrl_ratio: f64,
    lora_ff0: DiffStats,
    lora_ff0_ctrl_wrong_layer: DiffStats,
    lora_ff0_ctrl_ratio: f64,
    refiner_cand: DiffStats,
    refiner_ctrl_skip: DiffStats,
    refiner_ctrl_ratio: f64,
    pack_i2va_cand: DiffStats,
    pack_t2va_cand: DiffStats,
    pack_ctrl_swap: DiffStats,
    pack_ctrl_ratio: f64,
    heads_video_cand: DiffStats,
    heads_audio_cand: DiffStats,
    heads_ctrl_shift_video: DiffStats,
    heads_ctrl_shift_video_ratio: f64,
    heads_ctrl_shift_audio: DiffStats,
    heads_ctrl_shift_audio_ratio: f64,
    hbm_before_bytes: i64,
    hbm_after_bytes: i64,
    overall_pass: bool,
}

#[test]
#[ignore]
fn tpu_step6a_components_gate() -> Result<()> {
    ensure!(
        LORA_TO_Q_RMSE_TOL > 0.0 && LORA_FF0_RMSE_TOL > 0.0,
        "isolated LoRA branch tolerances must be frozen before running TPU gate"
    );
    let model_dir = required_env_path("FF_H3_VIDEO_MODEL")?;
    let lora_path = required_env_path("FF_H3_VIDEO_LORA")?;
    let fix_dir = required_env_path("FF_TPU_STEP6A_FIXTURES")?;
    let transformer_dir = model_dir.join("transformer");
    let spec = H3Spec::parse(&serde_json::from_slice(&fs::read(
        transformer_dir.join("config.json"),
    )?)?)?;
    let expected_block_bytes = active_h3_block_bytes_from_spec(&spec, H3_LORA_RANK);

    let dev = TpuDevice::open_default(0)?;
    let hbm_before = dev.memory_stats()?.bytes_in_use;

    // 6A.1a: Standalone Q+K online-softmax FlashAttention (R=2500, H=8, D=128)
    let (_m2500, st2500) = open_st(&fix_dir.join("stage6a1_r2500.safetensors"))?;
    let fq = read_st_bf16(&st2500, "flash_q", &[2500, 8, 128])?;
    let fk = read_st_bf16(&st2500, "flash_k", &[2500, 8, 128])?;
    let fv = read_st_bf16(&st2500, "flash_v", &[2500, 8, 128])?;
    let fref = read_st_bf16(&st2500, "flash_out_bf16", &[2500, 8, 128])?;
    let flash_spec = FlashAttentionHloSpec {
        rows: 2500,
        heads: 8,
        head_dim: 128,
        head_chunk: 2,
        q_tile: 256,
        k_tile: 1024,
        scale: 1.0f32 / (128.0f32).sqrt(),
        mask_last_key_tile: false,
    };
    let flash_out = run_flash_attention_isolated(&dev, &flash_spec, &fq, &fk, &fv)?;
    let flash_cand = DiffStats::from_bf16(&flash_out, &fref)?;
    let mut flash_ctrl_spec = flash_spec;
    flash_ctrl_spec.mask_last_key_tile = true;
    let flash_ctrl_out = run_flash_attention_isolated(&dev, &flash_ctrl_spec, &fq, &fk, &fv)?;
    let flash_ctrl = DiffStats::from_bf16(&flash_ctrl_out, &fref)?;
    let flash_ctrl_ratio = flash_ctrl.rmse / FLASH_R2500_RMSE_TOL;

    // 6A.1b: Block 0 R=2500 (+LoRA) partitioned bulk/outlier + controls + bit-exact lora_scale=0
    let x_2500 = read_st_bf16(&st2500, "x_2500", &[2500, H3_HIDDEN])?;
    let y2500_ref = read_st_bf16(&st2500, "blk0_2500_bf16", &[2500, H3_HIDDEN])?;
    let pos_2500 = read_st_f64_pos(&st2500, "position_ids_2500", 2500)?;
    let tags_2500: Vec<u8> = read_st_i32(&st2500, "token_tags_2500", &[2500])?
        .into_iter()
        .map(|v| u8::try_from(v).context("tag u8"))
        .collect::<Result<Vec<_>>>()?;
    let ts_idx_2500: Vec<u32> = read_st_i32(&st2500, "timestep_indices_2500", &[2500])?
        .into_iter()
        .map(|v| u32::try_from(v).context("ts_idx u32"))
        .collect::<Result<Vec<_>>>()?;
    let ts_2500 = read_st_f32(&st2500, "timesteps_2500", &[3])?;

    let b2500_in = SingleBlockInput {
        x: &x_2500,
        position_ids: &pos_2500,
        token_tags: &tags_2500,
        timestep_indices: &ts_idx_2500,
        timesteps: &ts_2500,
        opts: TpuVideoDitOptions::default(),
    };
    let b2500_out =
        run_single_video_block_isolated(&dev, &transformer_dir, Some(&lora_path), 0, &b2500_in)?;
    ensure!(
        b2500_out.active_block_bytes == expected_block_bytes,
        "header-derived block bytes {} != spec-derived {}",
        b2500_out.active_block_bytes,
        expected_block_bytes
    );
    let (blk0_r2500_bulk, blk0_r2500_outlier) = DiffStats::partitioned_bf16(
        &b2500_out.output,
        &y2500_ref,
        2500,
        H3_HIDDEN,
        &BLK0_OUTLIER_CHANNELS,
    )?;

    let mask_opts = TpuVideoDitOptions {
        mask_last_key_tile: true,
        ..Default::default()
    };
    let b2500_mask = run_single_video_block_isolated(
        &dev,
        &transformer_dir,
        Some(&lora_path),
        0,
        &SingleBlockInput {
            opts: mask_opts,
            ..b2500_in
        },
    )?;
    let (blk0_r2500_ctrl_mask_bulk, _) = DiffStats::partitioned_bf16(
        &b2500_mask.output,
        &y2500_ref,
        2500,
        H3_HIDDEN,
        &BLK0_OUTLIER_CHANNELS,
    )?;
    let blk0_r2500_ctrl_mask_ratio = blk0_r2500_ctrl_mask_bulk.rmse / BLK0_R2500_BULK_RMSE_TOL;

    let rope_opts = TpuVideoDitOptions {
        transpose_rope_hw: true,
        ..Default::default()
    };
    let b2500_rope = run_single_video_block_isolated(
        &dev,
        &transformer_dir,
        Some(&lora_path),
        0,
        &SingleBlockInput {
            opts: rope_opts,
            ..b2500_in
        },
    )?;
    let (blk0_r2500_ctrl_rope_bulk, _) = DiffStats::partitioned_bf16(
        &b2500_rope.output,
        &y2500_ref,
        2500,
        H3_HIDDEN,
        &BLK0_OUTLIER_CHANNELS,
    )?;
    let blk0_r2500_ctrl_rope_ratio = blk0_r2500_ctrl_rope_bulk.rmse / BLK0_R2500_BULK_RMSE_TOL;

    // Same-executable zero-scale invariance (0 bit diffs) + cross-compile tolerance check.
    let blk0_r2500_zero_scale =
        run_blk0_r2500_zero_scale_check(&dev, &transformer_dir, &lora_path, &b2500_in)?;

    // 6A.1c: Block 0 R=9000 (ffn_chunk=8192) + repeat_ffn_input control
    let (_m9000, st9000) = open_st(&fix_dir.join("stage6a1_r9000.safetensors"))?;
    let x_9000 = exact_dyadic_pattern(9000, H3_HIDDEN, 60109, -8);
    let head16 = read_st_bf16(&st9000, "x_9000_head16", &[16])?;
    let tail16 = read_st_bf16(&st9000, "x_9000_tail16", &[16])?;
    ensure!(
        count_bf16_bit_diffs(&x_9000[..16], &head16)? == 0
            && count_bf16_bit_diffs(&x_9000[x_9000.len() - 16..], &tail16)? == 0,
        "exact_dyadic_pattern x_9000 checksum mismatch"
    );
    let y9000_ref = read_st_bf16(&st9000, "blk0_9000_bf16", &[9000, H3_HIDDEN])?;
    let pos_9000 = read_st_f64_pos(&st9000, "position_ids_9000", 9000)?;
    let tags_9000: Vec<u8> = read_st_i32(&st9000, "token_tags_9000", &[9000])?
        .into_iter()
        .map(|v| u8::try_from(v).context("tag u8"))
        .collect::<Result<Vec<_>>>()?;
    let ts_idx_9000: Vec<u32> = read_st_i32(&st9000, "timestep_indices_9000", &[9000])?
        .into_iter()
        .map(|v| u32::try_from(v).context("ts_idx u32"))
        .collect::<Result<Vec<_>>>()?;
    let ts_9000 = read_st_f32(&st9000, "timesteps_9000", &[3])?;
    let b9000_in = SingleBlockInput {
        x: &x_9000,
        position_ids: &pos_9000,
        token_tags: &tags_9000,
        timestep_indices: &ts_idx_9000,
        timesteps: &ts_9000,
        opts: TpuVideoDitOptions::default(),
    };
    let b9000_out =
        run_single_video_block_isolated(&dev, &transformer_dir, Some(&lora_path), 0, &b9000_in)?;
    ensure!(
        b9000_out.ffn_chunk == 8192,
        "expected ffn_chunk=8192 at R=9000, got {}",
        b9000_out.ffn_chunk
    );
    let (blk0_r9000_bulk, blk0_r9000_outlier) = DiffStats::partitioned_bf16(
        &b9000_out.output,
        &y9000_ref,
        9000,
        H3_HIDDEN,
        &BLK0_OUTLIER_CHANNELS,
    )?;
    let rep_opts = TpuVideoDitOptions {
        repeat_ffn_input: true,
        ..Default::default()
    };
    let b9000_rep = run_single_video_block_isolated(
        &dev,
        &transformer_dir,
        Some(&lora_path),
        0,
        &SingleBlockInput {
            opts: rep_opts,
            ..b9000_in
        },
    )?;
    let (blk0_r9000_ctrl_repeat_ffn_bulk, _) = DiffStats::partitioned_bf16(
        &b9000_rep.output,
        &y9000_ref,
        9000,
        H3_HIDDEN,
        &BLK0_OUTLIER_CHANNELS,
    )?;
    let blk0_r9000_ctrl_repeat_ffn_ratio =
        blk0_r9000_ctrl_repeat_ffn_bulk.rmse / BLK0_R9000_BULK_RMSE_TOL;

    // 6A.1d: Isolated LoRA branch gate (to_q, ff0) with wrong_layer_lora (block 1) control
    let (_mlora, stlora) = open_st(&fix_dir.join("stage6a1_lora_branch.safetensors"))?;
    let to_q_ref = read_st_bf16(&stlora, "lora_to_q_blk0_bf16", &[2500, 7168])?;
    let ff0_ref = read_st_bf16(&stlora, "lora_ff0_blk0_bf16", &[2500, 28672])?;
    let to_q_out = run_lora_branch_isolated(
        &dev,
        &transformer_dir,
        &lora_path,
        "transformer_blocks.0.attn.to_q",
        (&x_2500, 2500, H3_HIDDEN, 7168),
        None,
    )?;
    let lora_to_q = DiffStats::from_bf16(&to_q_out, &to_q_ref)?;
    let to_q_wrong = run_lora_branch_isolated(
        &dev,
        &transformer_dir,
        &lora_path,
        "transformer_blocks.1.attn.to_q",
        (&x_2500, 2500, H3_HIDDEN, 7168),
        None,
    )?;
    let lora_to_q_ctrl_wrong_layer = DiffStats::from_bf16(&to_q_wrong, &to_q_ref)?;
    let lora_to_q_ctrl_ratio = lora_to_q_ctrl_wrong_layer.rmse / LORA_TO_Q_RMSE_TOL;

    let ff0_out = run_lora_branch_isolated(
        &dev,
        &transformer_dir,
        &lora_path,
        "transformer_blocks.0.ff.net.0.proj",
        (&x_2500, 2500, H3_HIDDEN, 28672),
        None,
    )?;
    let lora_ff0 = DiffStats::from_bf16(&ff0_out, &ff0_ref)?;
    let ff0_wrong = run_lora_branch_isolated(
        &dev,
        &transformer_dir,
        &lora_path,
        "transformer_blocks.1.ff.net.0.proj",
        (&x_2500, 2500, H3_HIDDEN, 28672),
        None,
    )?;
    let lora_ff0_ctrl_wrong_layer = DiffStats::from_bf16(&ff0_wrong, &ff0_ref)?;
    let lora_ff0_ctrl_ratio = lora_ff0_ctrl_wrong_layer.rmse / LORA_FF0_RMSE_TOL;

    // 6A.2: Refiner + proj_in/audio_proj_in pack + norm_out_heads
    let (_m6a2, st6a2) = open_st(&fix_dir.join("stage6a2_refiner_pack_heads.safetensors"))?;
    let raw_text_137 = read_st_bf16(&st6a2, "raw_text_137", &[137, spec.text_dim])?;
    let ref_ref = read_st_bf16(&st6a2, "ref_out_bf16", &[137, H3_HIDDEN])?;
    let ref_out = run_video_refiner_isolated(
        &dev,
        &transformer_dir,
        Some(&lora_path),
        &raw_text_137,
        137,
        (None, false),
    )?;
    let refiner_cand = DiffStats::from_bf16(&ref_out, &ref_ref)?;
    let ref_skip = run_video_refiner_isolated(
        &dev,
        &transformer_dir,
        Some(&lora_path),
        &raw_text_137,
        137,
        (None, true),
    )?;
    let refiner_ctrl_skip = DiffStats::from_bf16(&ref_skip, &ref_ref)?;
    let refiner_ctrl_ratio = refiner_ctrl_skip.rmse / REFINER_RMSE_TOL;

    let vid_lat_256 = read_st_f32(&st6a2, "vid_lat_256", &[256, H3_VIDEO_PATCH_DIM])?;
    let aud_lat_42 = read_st_f32(&st6a2, "aud_lat_42", &[42, H3_AUDIO_DIM])?;
    let pack_i2va_ref = read_st_bf16(&st6a2, "pack_i2va_bf16", &[435, H3_HIDDEN])?;
    let pack_t2va_ref = read_st_bf16(&st6a2, "pack_t2va_bf16", &[371, H3_HIDDEN])?;
    let pack_i2va_spec = VideoProjInHloSpec {
        text_rows: 137,
        condition_video_rows: 64,
        audio_rows: 42,
        gen_video_rows: 192,
        video_patch_dim: H3_VIDEO_PATCH_DIM,
        audio_dim: H3_AUDIO_DIM,
        hidden: H3_HIDDEN,
    };
    let pack_i2va_out = run_video_proj_in_pack_isolated(
        &dev,
        &transformer_dir,
        &pack_i2va_spec,
        &ref_ref,
        &vid_lat_256,
        &aud_lat_42,
    )?;
    let pack_i2va_cand = DiffStats::from_bf16(&pack_i2va_out, &pack_i2va_ref)?;
    let pack_t2va_spec = VideoProjInHloSpec {
        condition_video_rows: 0,
        ..pack_i2va_spec
    };
    let pack_t2va_out = run_video_proj_in_pack_isolated(
        &dev,
        &transformer_dir,
        &pack_t2va_spec,
        &ref_ref,
        &vid_lat_256[64 * H3_VIDEO_PATCH_DIM..],
        &aud_lat_42,
    )?;
    let pack_t2va_cand = DiffStats::from_bf16(&pack_t2va_out, &pack_t2va_ref)?;
    // Control swap_segments: swap cond [137..201) and audio [201..243).
    let mut swapped = Vec::with_capacity(pack_i2va_out.len());
    swapped.extend_from_slice(&pack_i2va_out[..137 * H3_HIDDEN]);
    swapped.extend_from_slice(&pack_i2va_out[201 * H3_HIDDEN..243 * H3_HIDDEN]);
    swapped.extend_from_slice(&pack_i2va_out[137 * H3_HIDDEN..201 * H3_HIDDEN]);
    swapped.extend_from_slice(&pack_i2va_out[243 * H3_HIDDEN..]);
    let pack_ctrl_swap = DiffStats::from_bf16(&swapped, &pack_i2va_ref)?;
    let pack_ctrl_ratio = pack_ctrl_swap.rmse / PACK_I2VA_RMSE_TOL;

    let x_norm_435 = read_st_bf16(&st6a2, "x_norm_435", &[435, H3_HIDDEN])?;
    let ts_435 = read_st_f32(&st6a2, "timesteps_435", &[3])?;
    let ts_idx_435: Vec<u32> = read_st_i32(&st6a2, "timestep_indices_435", &[435])?
        .into_iter()
        .map(|v| u32::try_from(v).context("ts_idx u32"))
        .collect::<Result<Vec<_>>>()?;
    let head_v_ref = read_st_f32(&st6a2, "head_v_bf16", &[192, H3_VIDEO_PATCH_DIM])?;
    let head_a_ref = read_st_f32(&st6a2, "head_a_bf16", &[42, H3_AUDIO_DIM])?;
    let heads_spec = VideoNormOutHeadsHloSpec {
        rows: 435,
        audio_start: 201,
        audio_rows: 42,
        gen_video_start: 243,
        gen_video_rows: 192,
        hidden: H3_HIDDEN,
        video_patch_dim: H3_VIDEO_PATCH_DIM,
        audio_dim: H3_AUDIO_DIM,
        timesteps: 3,
        row_chunk: 0,
        final_norm_eps: spec.final_norm_eps,
    };
    let (hv_out, ha_out) = run_video_norm_out_heads_isolated(
        &dev,
        &transformer_dir,
        &heads_spec,
        &x_norm_435,
        &ts_435,
        &ts_idx_435,
    )?;
    let heads_video_cand = DiffStats::from_f32(&hv_out, &head_v_ref)?;
    let heads_audio_cand = DiffStats::from_f32(&ha_out, &head_a_ref)?;
    let ts_idx_shift: Vec<u32> = ts_idx_435.iter().map(|&v| (v + 1) % 3).collect();
    let (hv_shift, ha_shift) = run_video_norm_out_heads_isolated(
        &dev,
        &transformer_dir,
        &heads_spec,
        &x_norm_435,
        &ts_435,
        &ts_idx_shift,
    )?;
    let heads_ctrl_shift_video = DiffStats::from_f32(&hv_shift, &head_v_ref)?;
    let heads_ctrl_shift_audio = DiffStats::from_f32(&ha_shift, &head_a_ref)?;
    let heads_ctrl_shift_video_ratio = heads_ctrl_shift_video.rmse / HEADS_VIDEO_RMSE_TOL;
    let heads_ctrl_shift_audio_ratio = heads_ctrl_shift_audio.rmse / HEADS_AUDIO_RMSE_TOL;

    let hbm_after = dev.memory_stats()?.bytes_in_use;
    let overall_pass = flash_cand.within(FLASH_R2500_RMSE_TOL, FLASH_R2500_MAX_ABS_TOL)
        && flash_ctrl_ratio >= CTRL_MIN_MULT
        && blk0_r2500_bulk.within(BLK0_R2500_BULK_RMSE_TOL, BLK0_R2500_BULK_MAX_ABS_TOL)
        && blk0_r2500_outlier.within(BLK0_R2500_OUTLIER_RMSE_TOL, BLK0_R2500_OUTLIER_MAX_ABS_TOL)
        && blk0_r2500_ctrl_mask_ratio >= CTRL_MIN_MULT
        && blk0_r2500_ctrl_rope_ratio >= CTRL_MIN_MULT
        && blk0_r2500_zero_scale.passed()
        && blk0_r9000_bulk.within(BLK0_R9000_BULK_RMSE_TOL, BLK0_R9000_BULK_MAX_ABS_TOL)
        && blk0_r9000_outlier.within(BLK0_R9000_OUTLIER_RMSE_TOL, BLK0_R9000_OUTLIER_MAX_ABS_TOL)
        && blk0_r9000_ctrl_repeat_ffn_ratio >= CTRL_MIN_MULT
        && lora_to_q.within(LORA_TO_Q_RMSE_TOL, LORA_TO_Q_MAX_ABS_TOL)
        && lora_to_q_ctrl_ratio >= CTRL_MIN_MULT
        && lora_ff0.within(LORA_FF0_RMSE_TOL, LORA_FF0_MAX_ABS_TOL)
        && lora_ff0_ctrl_ratio >= CTRL_MIN_MULT
        && refiner_cand.within(REFINER_RMSE_TOL, REFINER_MAX_ABS_TOL)
        && refiner_ctrl_ratio >= CTRL_MIN_MULT
        && pack_i2va_cand.within(PACK_I2VA_RMSE_TOL, PACK_I2VA_MAX_ABS_TOL)
        && pack_t2va_cand.within(PACK_T2VA_RMSE_TOL, PACK_T2VA_MAX_ABS_TOL)
        && pack_ctrl_ratio >= CTRL_MIN_MULT
        && heads_video_cand.within(HEADS_VIDEO_RMSE_TOL, HEADS_VIDEO_MAX_ABS_TOL)
        && heads_audio_cand.within(HEADS_AUDIO_RMSE_TOL, HEADS_AUDIO_MAX_ABS_TOL)
        && heads_ctrl_shift_video_ratio >= CTRL_MIN_MULT
        && heads_ctrl_shift_audio_ratio >= CTRL_MIN_MULT
        && hbm_after <= hbm_before + HBM_RELEASE_SLACK_BYTES;

    let report = Step6aaReport {
        chip_kind: dev.attributes.chip_kind.clone(),
        active_block_bytes: b2500_out.active_block_bytes,
        flash_cand,
        flash_ctrl_mask_last_k: flash_ctrl,
        flash_ctrl_ratio,
        blk0_r2500_bulk,
        blk0_r2500_outlier,
        blk0_r2500_ctrl_mask_bulk,
        blk0_r2500_ctrl_mask_ratio,
        blk0_r2500_ctrl_rope_bulk,
        blk0_r2500_ctrl_rope_ratio,
        blk0_r2500_zero_scale,
        blk0_r2500_compiled_peak_bytes: b2500_out.compiled_peak_bytes,
        blk0_r9000_bulk,
        blk0_r9000_outlier,
        blk0_r9000_ctrl_repeat_ffn_bulk,
        blk0_r9000_ctrl_repeat_ffn_ratio,
        blk0_r9000_compiled_peak_bytes: b9000_out.compiled_peak_bytes,
        lora_to_q,
        lora_to_q_ctrl_wrong_layer,
        lora_to_q_ctrl_ratio,
        lora_ff0,
        lora_ff0_ctrl_wrong_layer,
        lora_ff0_ctrl_ratio,
        refiner_cand,
        refiner_ctrl_skip,
        refiner_ctrl_ratio,
        pack_i2va_cand,
        pack_t2va_cand,
        pack_ctrl_swap,
        pack_ctrl_ratio,
        heads_video_cand,
        heads_audio_cand,
        heads_ctrl_shift_video,
        heads_ctrl_shift_video_ratio,
        heads_ctrl_shift_audio,
        heads_ctrl_shift_audio_ratio,
        hbm_before_bytes: hbm_before,
        hbm_after_bytes: hbm_after,
        overall_pass,
    };
    write_json_report("step6aa_report.json", &report)?;
    println!(
        "TPU_STEP6AA_RESULT overall_pass={overall_pass} chip={} flash_rmse={:.3e} b2500_bulk={:.3e} b2500_zsame={} b2500_zcross={}/{}ulp b9000_bulk={:.3e} b9000_rep_x={:.2} lora_q={:.3e} lora_f0={:.3e} ref={:.3e} pack={:.3e} hv={:.3e} ha={:.3e} hbm_before={} hbm_after={}",
        report.chip_kind,
        report.flash_cand.rmse,
        report.blk0_r2500_bulk.rmse,
        report.blk0_r2500_zero_scale.same_exec_bit_diffs,
        report.blk0_r2500_zero_scale.cross_compile_bit_diffs,
        report.blk0_r2500_zero_scale.cross_compile_max_bf16_ulp,
        report.blk0_r9000_bulk.rmse,
        report.blk0_r9000_ctrl_repeat_ffn_ratio,
        report.lora_to_q.rmse,
        report.lora_ff0.rmse,
        report.refiner_cand.rmse,
        report.pack_i2va_cand.rmse,
        report.heads_video_cand.rmse,
        report.heads_audio_cand.rmse,
        hbm_before,
        hbm_after
    );
    ensure!(
        overall_pass,
        "Step 6Aa components gate failed; inspect step6aa_report.json"
    );
    Ok(())
}

#[derive(Serialize)]
struct Step6abReport {
    chip_kind: String,
    active_block_bytes: u64,
    blk0_r2500_zero_scale: ZeroScaleCheckReport,
    compact_hbm_blocks: usize,
    compact_pinned_blocks: usize,
    compact_disk_blocks: usize,
    compact_step0_video: DiffStats,
    compact_step0_audio: DiffStats,
    compact_final_video: DiffStats,
    compact_final_audio: DiffStats,
    compact_anchor_bit_diffs: usize,
    compact_ctrl_unpin_step0_v_ratio: f64,
    compact_ctrl_unpin_step0_a_ratio: f64,
    compact_ctrl_unpin_final_v_ratio: f64,
    compact_ctrl_unpin_final_a_ratio: f64,
    compact_ctrl_wrong_euler_v_ratio: f64,
    compact_ctrl_wrong_euler_a_ratio: f64,
    compact_ctrl_mutate_anchor_diffs: usize,
    compact_diag_no_lora_v_ratio: f64,
    compact_diag_no_lora_a_ratio: f64,
    prod_hbm_blocks: usize,
    prod_pinned_blocks: usize,
    prod_disk_blocks: usize,
    prod_compiled_peak_bytes: u64,
    prod_shape_rejection_ok: bool,
    prod_call1_step0_video: DiffStats,
    prod_call1_step0_audio: DiffStats,
    prod_call1_final_video: DiffStats,
    prod_call1_final_audio: DiffStats,
    prod_call1_anchor_bit_diffs: usize,
    prod_call2_video_bit_diffs: usize,
    prod_call2_audio_bit_diffs: usize,
    prod_call2_recompiled: bool,
    prod_call2_weights_reloaded: bool,
    prod_call3_req_b_video: DiffStats,
    prod_call3_req_b_audio: DiffStats,
    prod_call3_req_b_vs_a_video_ratio: f64,
    prod_call3_req_b_vs_a_audio_ratio: f64,
    prod_call3_recompiled: bool,
    prod_call3_weights_reloaded: bool,
    max14s_rows: usize,
    max14s_compiled_peak_bytes: u64,
    max14s_exec_ms: f64,
    max14s_hbm_blocks: usize,
    max14s_disk_blocks: usize,
    hbm_before_bytes: i64,
    hbm_after_bytes: i64,
    overall_pass: bool,
}

#[test]
#[ignore]
fn tpu_step6a_full_dit_and_session_gate() -> Result<()> {
    let model_dir = required_env_path("FF_H3_VIDEO_MODEL")?;
    let lora_path = required_env_path("FF_H3_VIDEO_LORA")?;
    let fix_dir = required_env_path("FF_TPU_STEP6A_FIXTURES")?;
    let transformer_dir = model_dir.join("transformer");
    let spec = H3Spec::parse(&serde_json::from_slice(&fs::read(
        transformer_dir.join("config.json"),
    )?)?)?;
    let expected_block_bytes = active_h3_block_bytes_from_spec(&spec, H3_LORA_RANK);

    let dev = TpuDevice::open_default(0)?;
    let hbm_before = dev.memory_stats()?.bytes_in_use;

    // Leg 0 (2026-11-29T21:38:24Z 4d ruling): same-executable zero-scale LoRA invariance + cross-compile report.
    let blk0_r2500_zero_scale = {
        let (_m2500, st2500) = open_st(&fix_dir.join("stage6a1_r2500.safetensors"))?;
        let x_2500 = read_st_bf16(&st2500, "x_2500", &[2500, H3_HIDDEN])?;
        let pos_2500 = read_st_f64_pos(&st2500, "position_ids_2500", 2500)?;
        let tags_2500: Vec<u8> = read_st_i32(&st2500, "token_tags_2500", &[2500])?
            .into_iter()
            .map(|v| u8::try_from(v).context("tag u8"))
            .collect::<Result<Vec<_>>>()?;
        let ts_idx_2500: Vec<u32> = read_st_i32(&st2500, "timestep_indices_2500", &[2500])?
            .into_iter()
            .map(|v| u32::try_from(v).context("ts_idx u32"))
            .collect::<Result<Vec<_>>>()?;
        let ts_2500 = read_st_f32(&st2500, "timesteps_2500", &[3])?;
        let b2500_in = SingleBlockInput {
            x: &x_2500,
            position_ids: &pos_2500,
            token_tags: &tags_2500,
            timestep_indices: &ts_idx_2500,
            timesteps: &ts_2500,
            opts: TpuVideoDitOptions::default(),
        };
        run_blk0_r2500_zero_scale_check(&dev, &transformer_dir, &lora_path, &b2500_in)?
    };

    // Stage 6A.3: Full 50-block 8-step compact I2VA (R=3369) + zero-reload controls
    let (_m3, st3) = open_st(&fix_dir.join("stage6a3_dit50_compact.safetensors"))?;
    let c_text_tags: Vec<u8> = read_st_i32(&st3, "text_tags", &[137])?
        .into_iter()
        .map(|v| u8::try_from(v).context("tag u8"))
        .collect::<Result<Vec<_>>>()?;
    let c_geom = Geometry {
        height: 768,
        width: 1344,
        frames: 5,
        latent_frames: 2,
        latent_height: 48,
        latent_width: 84,
        audio_latents: 104,
    };
    let c_layout = PackedLayout::build(&spec, &c_geom, &c_text_tags, &[KeyframeAnchor::First])?;
    ensure!(c_layout.rows() == 3369, "compact rows {}", c_layout.rows());
    let c_pos_ref = read_st_f64_pos(&st3, "position_ids", 3369)?;
    for (i, (a, b)) in c_layout
        .position_ids
        .iter()
        .zip(c_pos_ref.iter())
        .enumerate()
    {
        ensure!(
            a[0].to_bits() == b[0].to_bits()
                && a[1].to_bits() == b[1].to_bits()
                && a[2].to_bits() == b[2].to_bits(),
            "compact position_ids mismatch at row {i}: {a:?} != {b:?}"
        );
    }
    let c_raw_text = read_st_bf16(&st3, "raw_text", &[137, spec.text_dim])?;
    let c_init_v = read_st_f32(&st3, "init_video", &[3024, H3_VIDEO_PATCH_DIM])?;
    let c_init_a = read_st_f32(&st3, "init_audio", &[208, H3_AUDIO_DIM])?;
    let c_s0v_ref = read_st_f32(&st3, "step0_video_vel", &[2016, H3_VIDEO_PATCH_DIM])?;
    let c_s0a_ref = read_st_f32(&st3, "step0_audio_vel", &[208, H3_AUDIO_DIM])?;
    let c_fv_ref = read_st_f32(&st3, "final_video", &[3024, H3_VIDEO_PATCH_DIM])?;
    let c_fa_ref = read_st_f32(&st3, "final_audio", &[208, H3_AUDIO_DIM])?;
    let cond_elems = 1008 * H3_VIDEO_PATCH_DIM;

    let c_dit = TpuVideoDit::load(
        &dev,
        &transformer_dir,
        Some(&lora_path),
        &c_layout,
        (8, (6.0, 3.0)),
        TpuVideoDitOptions::default(),
    )?;
    ensure!(
        c_dit.active_block_bytes() == expected_block_bytes,
        "6A.3 active_block_bytes {} != {}",
        c_dit.active_block_bytes(),
        expected_block_bytes
    );
    let compact_hbm_blocks = c_dit.plan().count(BlockPlacement::HbmResident);
    let compact_pinned_blocks = c_dit.plan().count(BlockPlacement::PinnedHostStreamed);
    let compact_disk_blocks = c_dit.plan().count(BlockPlacement::DiskStreamed);

    let c_out = c_dit.sample_latents(&dev, &c_raw_text, &c_init_v, &c_init_a)?;
    let compact_step0_video = DiffStats::from_f32(&c_out.step0_video_velocity, &c_s0v_ref)?;
    let compact_step0_audio = DiffStats::from_f32(&c_out.step0_audio_velocity, &c_s0a_ref)?;
    let compact_final_video = DiffStats::from_f32(
        &c_out.packed_video_rows[cond_elems..],
        &c_fv_ref[cond_elems..],
    )?;
    let compact_final_audio = DiffStats::from_f32(&c_out.packed_audio_rows, &c_fa_ref)?;
    let compact_anchor_bit_diffs = c_out.anchor_bit_diffs;

    let c_unpin = c_dit.sample_latents_with_overrides(
        &dev,
        &c_raw_text,
        &c_init_v,
        &c_init_a,
        VideoSampleOverrides {
            unpin_keyframe_timestep: true,
            ..Default::default()
        },
    )?;
    let compact_ctrl_unpin_step0_v_ratio =
        DiffStats::from_f32(&c_unpin.step0_video_velocity, &c_s0v_ref)?.rmse
            / COMPACT_STEP0_VIDEO_RMSE_TOL;
    let compact_ctrl_unpin_step0_a_ratio =
        DiffStats::from_f32(&c_unpin.step0_audio_velocity, &c_s0a_ref)?.rmse
            / COMPACT_STEP0_AUDIO_RMSE_TOL;
    let compact_ctrl_unpin_final_v_ratio = DiffStats::from_f32(
        &c_unpin.packed_video_rows[cond_elems..],
        &c_fv_ref[cond_elems..],
    )?
    .rmse
        / COMPACT_FINAL_VIDEO_RMSE_TOL;
    let compact_ctrl_unpin_final_a_ratio =
        DiffStats::from_f32(&c_unpin.packed_audio_rows, &c_fa_ref)?.rmse
            / COMPACT_FINAL_AUDIO_RMSE_TOL;

    let c_euler = c_dit.sample_latents_with_overrides(
        &dev,
        &c_raw_text,
        &c_init_v,
        &c_init_a,
        VideoSampleOverrides {
            wrong_euler_sign: true,
            ..Default::default()
        },
    )?;
    let compact_ctrl_wrong_euler_v_ratio = DiffStats::from_f32(
        &c_euler.packed_video_rows[cond_elems..],
        &c_fv_ref[cond_elems..],
    )?
    .rmse
        / COMPACT_FINAL_VIDEO_RMSE_TOL;
    let compact_ctrl_wrong_euler_a_ratio =
        DiffStats::from_f32(&c_euler.packed_audio_rows, &c_fa_ref)?.rmse
            / COMPACT_FINAL_AUDIO_RMSE_TOL;

    let c_mut = c_dit.sample_latents_with_overrides(
        &dev,
        &c_raw_text,
        &c_init_v,
        &c_init_a,
        VideoSampleOverrides {
            mutate_keyframe_rows: true,
            ..Default::default()
        },
    )?;
    let compact_ctrl_mutate_anchor_diffs = c_mut.anchor_bit_diffs;

    let c_nolora = c_dit.sample_latents_with_overrides(
        &dev,
        &c_raw_text,
        &c_init_v,
        &c_init_a,
        VideoSampleOverrides {
            lora_scale_override: Some(0.0),
            ..Default::default()
        },
    )?;
    let compact_diag_no_lora_v_ratio = DiffStats::from_f32(
        &c_nolora.packed_video_rows[cond_elems..],
        &c_fv_ref[cond_elems..],
    )?
    .rmse
        / COMPACT_FINAL_VIDEO_RMSE_TOL;
    let compact_diag_no_lora_a_ratio = DiffStats::from_f32(&c_nolora.packed_audio_rows, &c_fa_ref)?
        .rmse
        / COMPACT_FINAL_AUDIO_RMSE_TOL;
    drop(c_dit);

    // Stage 6A.4: Production 5.2s 124f 768x1344 I2VA (R=40,045) resident TpuVideoSession
    let (_m4, st4) = open_st(&fix_dir.join("stage6a4_prod_5s_r40045.safetensors"))?;
    let p_text_tags: Vec<u8> = read_st_i32(&st4, "text_tags", &[1327])?
        .into_iter()
        .map(|v| u8::try_from(v).context("tag u8"))
        .collect::<Result<Vec<_>>>()?;
    let p_geom = Geometry::resolve(&spec, 768, 1344, 124)?;
    let p_layout = PackedLayout::build(&spec, &p_geom, &p_text_tags, &[KeyframeAnchor::First])?;
    ensure!(p_layout.rows() == 40_045, "prod rows {}", p_layout.rows());
    let p_shape = VideoSessionShape::from_parts(&p_geom, &p_layout, 8, (6.0, 3.0));

    let raw_text_a = read_st_bf16(&st4, "raw_text_a", &[1327, spec.text_dim])?;
    let raw_text_b = read_st_bf16(&st4, "raw_text_b", &[1327, spec.text_dim])?;
    let init_video_a = read_st_f32(&st4, "init_video_a", &[38304, H3_VIDEO_PATCH_DIM])?;
    let init_video_b_cond = read_st_f32(&st4, "init_video_b_cond", &[1008, H3_VIDEO_PATCH_DIM])?;
    let mut init_video_b = init_video_a.clone();
    init_video_b[..cond_elems].copy_from_slice(&init_video_b_cond);
    let init_audio_a = read_st_f32(&st4, "init_audio_a", &[414, H3_AUDIO_DIM])?;
    let p_s0v_ref = read_st_f32(&st4, "step0_video_vel_a", &[37296, H3_VIDEO_PATCH_DIM])?;
    let p_s0a_ref = read_st_f32(&st4, "step0_audio_vel_a", &[414, H3_AUDIO_DIM])?;
    let p_fv_a_ref = read_st_f32(&st4, "final_video_a", &[38304, H3_VIDEO_PATCH_DIM])?;
    let p_fa_a_ref = read_st_f32(&st4, "final_audio_a", &[414, H3_AUDIO_DIM])?;
    let p_fv_b_ref = read_st_f32(&st4, "final_video_b", &[38304, H3_VIDEO_PATCH_DIM])?;
    let p_fa_b_ref = read_st_f32(&st4, "final_audio_b", &[414, H3_AUDIO_DIM])?;

    let mut session = TpuVideoSession::load(
        &dev,
        &model_dir,
        &p_geom,
        &p_layout,
        (8, (6.0, 3.0)),
        TpuVideoSessionOptions {
            lora_path: Some(lora_path.clone()),
            hbm_reserve_bytes: HBM_RESERVE_5_2_GIB,
            host_available_cap_bytes: None,
            require_no_disk_spill: true,
            dit_options: TpuVideoDitOptions::default(),
        },
    )?;
    let prod_hbm_blocks = session.plan().count(BlockPlacement::HbmResident);
    let prod_pinned_blocks = session.plan().count(BlockPlacement::PinnedHostStreamed);
    let prod_disk_blocks = session.plan().count(BlockPlacement::DiskStreamed);

    let mut bad_shape = p_shape.clone();
    bad_shape.frames = 141;
    let prod_shape_rejection_ok = session
        .render_latents(&dev, &bad_shape, &raw_text_a, &init_video_a, &init_audio_a)
        .is_err();

    let (call1, rep1) =
        session.render_latents(&dev, &p_shape, &raw_text_a, &init_video_a, &init_audio_a)?;
    ensure!(
        call1.video_shape == [1, 24, 37, 48, 84]
            && call1.audio_shape == [2, 32, 207]
            && call1.video_latents.iter().all(|v| v.is_finite())
            && call1.audio_latents.iter().all(|v| v.is_finite()),
        "Call 1 decoder handoff invalid"
    );
    let prod_compiled_peak_bytes = rep1.dit_report.compiled_block_peak_bytes;
    let prod_call1_step0_video = DiffStats::from_f32(&call1.step0_video_velocity, &p_s0v_ref)?;
    let prod_call1_step0_audio = DiffStats::from_f32(&call1.step0_audio_velocity, &p_s0a_ref)?;
    let prod_call1_final_video = DiffStats::from_f32(
        &call1.packed_video_rows[cond_elems..],
        &p_fv_a_ref[cond_elems..],
    )?;
    let prod_call1_final_audio = DiffStats::from_f32(&call1.packed_audio_rows, &p_fa_a_ref)?;

    let (call2, rep2) =
        session.render_latents(&dev, &p_shape, &raw_text_a, &init_video_a, &init_audio_a)?;
    let prod_call2_video_bit_diffs =
        count_f32_bit_diffs(&call1.video_latents, &call2.video_latents)?;
    let prod_call2_audio_bit_diffs =
        count_f32_bit_diffs(&call1.audio_latents, &call2.audio_latents)?;

    let (call3, rep3) =
        session.render_latents(&dev, &p_shape, &raw_text_b, &init_video_b, &init_audio_a)?;
    let prod_call3_req_b_video = DiffStats::from_f32(
        &call3.packed_video_rows[cond_elems..],
        &p_fv_b_ref[cond_elems..],
    )?;
    let prod_call3_req_b_audio = DiffStats::from_f32(&call3.packed_audio_rows, &p_fa_b_ref)?;
    let prod_call3_req_b_vs_a_video_ratio = DiffStats::from_f32(
        &call3.packed_video_rows[cond_elems..],
        &call1.packed_video_rows[cond_elems..],
    )?
    .rmse
        / PROD_FINAL_VIDEO_RMSE_TOL;
    let prod_call3_req_b_vs_a_audio_ratio =
        DiffStats::from_f32(&call3.packed_audio_rows, &call1.packed_audio_rows)?.rmse
            / PROD_FINAL_AUDIO_RMSE_TOL;
    drop(session);

    // 14.375 s (345 frames, R=106,301) live single-block compile+execute + placement OOM proof
    let geom_max = Geometry::resolve(&spec, 768, 1344, 345)?;
    let layout_max = PackedLayout::build(&spec, &geom_max, &p_text_tags, &[KeyframeAnchor::First])?;
    let r_max = layout_max.rows();
    ensure!(r_max == 106_301, "14.375s rows {r_max} != 106301");
    let x_max = exact_dyadic_pattern(r_max, H3_HIDDEN, 60499, -8);
    let ts_max = [0.0f32, 0.25, 0.5];
    let ts_idx_max: Vec<u32> = (0..r_max).map(|i| (i % 3) as u32).collect();
    let t_max = Instant::now();
    let max_out = run_single_video_block_isolated(
        &dev,
        &transformer_dir,
        Some(&lora_path),
        0,
        &SingleBlockInput {
            x: &x_max,
            position_ids: &layout_max.position_ids,
            token_tags: &layout_max.token_tags,
            timestep_indices: &ts_idx_max,
            timesteps: &ts_max,
            opts: TpuVideoDitOptions::default(),
        },
    )?;
    let max14s_exec_ms = t_max.elapsed().as_secs_f64() * 1e3;
    ensure!(
        max_out.output.iter().all(|v| v.is_finite()),
        "14.375s single block produced non-finite output"
    );
    let topo_live = TpuTopology::detect(&dev, None)?;
    let residual_pair_14s = (r_max * H3_HIDDEN * 2 * 2) as u64;
    let adaln_14s = (spec.layers * 24 * 6 * H3_HIDDEN * 2) as u64;
    let fp_14s = ModelFootprint {
        persistent_hbm_bytes: HBM_RESERVE_5_2_GIB
            + residual_pair_14s
            + adaln_14s
            + 160 * 1024 * 1024,
        compiled_block_peak_bytes: max_out
            .compiled_peak_bytes
            .max(expected_block_bytes + 4 * 1024 * 1024 * 1024),
        compiled_block_weight_arg_bytes: expected_block_bytes,
        block_weight_bytes: vec![expected_block_bytes; spec.layers],
    };
    let plan_14s = TpuPlacementPlan::derive(&topo_live, &fp_14s)?;
    let max14s_hbm_blocks = plan_14s.count(BlockPlacement::HbmResident);
    let max14s_disk_blocks = plan_14s.count(BlockPlacement::DiskStreamed);

    let hbm_after = dev.memory_stats()?.bytes_in_use;
    let overall_pass = blk0_r2500_zero_scale.passed()
        && compact_disk_blocks == 0
        && compact_anchor_bit_diffs == 0
        && compact_step0_video.within(
            COMPACT_STEP0_VIDEO_RMSE_TOL,
            COMPACT_STEP0_VIDEO_MAX_ABS_TOL,
        )
        && compact_step0_audio.within(
            COMPACT_STEP0_AUDIO_RMSE_TOL,
            COMPACT_STEP0_AUDIO_MAX_ABS_TOL,
        )
        && compact_final_video.within(
            COMPACT_FINAL_VIDEO_RMSE_TOL,
            COMPACT_FINAL_VIDEO_MAX_ABS_TOL,
        )
        && compact_final_audio.within(
            COMPACT_FINAL_AUDIO_RMSE_TOL,
            COMPACT_FINAL_AUDIO_MAX_ABS_TOL,
        )
        && compact_ctrl_unpin_step0_v_ratio >= CTRL_MIN_MULT
        && compact_ctrl_unpin_step0_a_ratio >= CTRL_MIN_MULT
        && compact_ctrl_unpin_final_v_ratio >= CTRL_MIN_MULT
        && compact_ctrl_wrong_euler_v_ratio >= CTRL_MIN_MULT
        && compact_ctrl_wrong_euler_a_ratio >= CTRL_MIN_MULT
        && compact_ctrl_mutate_anchor_diffs > 0
        && prod_disk_blocks == 0
        && prod_hbm_blocks > 0
        && prod_shape_rejection_ok
        && call1.anchor_bit_diffs == 0
        && prod_call1_step0_video.within(PROD_STEP0_VIDEO_RMSE_TOL, PROD_STEP0_VIDEO_MAX_ABS_TOL)
        && prod_call1_step0_audio.within(PROD_STEP0_AUDIO_RMSE_TOL, PROD_STEP0_AUDIO_MAX_ABS_TOL)
        && prod_call1_final_video.within(PROD_FINAL_VIDEO_RMSE_TOL, PROD_FINAL_VIDEO_MAX_ABS_TOL)
        && prod_call1_final_audio.within(PROD_FINAL_AUDIO_RMSE_TOL, PROD_FINAL_AUDIO_MAX_ABS_TOL)
        && !rep1.recompiled
        && !rep1.weights_reloaded
        && prod_call2_video_bit_diffs == 0
        && prod_call2_audio_bit_diffs == 0
        && !rep2.recompiled
        && !rep2.weights_reloaded
        && call3.anchor_bit_diffs == 0
        && prod_call3_req_b_video.within(PROD_FINAL_VIDEO_RMSE_TOL, PROD_FINAL_VIDEO_MAX_ABS_TOL)
        && prod_call3_req_b_audio.within(PROD_FINAL_AUDIO_RMSE_TOL, PROD_FINAL_AUDIO_MAX_ABS_TOL)
        && prod_call3_req_b_vs_a_video_ratio >= CTRL_MIN_MULT
        && !rep3.recompiled
        && !rep3.weights_reloaded
        && max14s_disk_blocks == 0
        && hbm_after <= hbm_before + HBM_RELEASE_SLACK_BYTES;

    let report = Step6abReport {
        chip_kind: dev.attributes.chip_kind.clone(),
        active_block_bytes: expected_block_bytes,
        blk0_r2500_zero_scale,
        compact_hbm_blocks,
        compact_pinned_blocks,
        compact_disk_blocks,
        compact_step0_video,
        compact_step0_audio,
        compact_final_video,
        compact_final_audio,
        compact_anchor_bit_diffs,
        compact_ctrl_unpin_step0_v_ratio,
        compact_ctrl_unpin_step0_a_ratio,
        compact_ctrl_unpin_final_v_ratio,
        compact_ctrl_unpin_final_a_ratio,
        compact_ctrl_wrong_euler_v_ratio,
        compact_ctrl_wrong_euler_a_ratio,
        compact_ctrl_mutate_anchor_diffs,
        compact_diag_no_lora_v_ratio,
        compact_diag_no_lora_a_ratio,
        prod_hbm_blocks,
        prod_pinned_blocks,
        prod_disk_blocks,
        prod_compiled_peak_bytes,
        prod_shape_rejection_ok,
        prod_call1_step0_video,
        prod_call1_step0_audio,
        prod_call1_final_video,
        prod_call1_final_audio,
        prod_call1_anchor_bit_diffs: call1.anchor_bit_diffs,
        prod_call2_video_bit_diffs,
        prod_call2_audio_bit_diffs,
        prod_call2_recompiled: rep2.recompiled,
        prod_call2_weights_reloaded: rep2.weights_reloaded,
        prod_call3_req_b_video,
        prod_call3_req_b_audio,
        prod_call3_req_b_vs_a_video_ratio,
        prod_call3_req_b_vs_a_audio_ratio,
        prod_call3_recompiled: rep3.recompiled,
        prod_call3_weights_reloaded: rep3.weights_reloaded,
        max14s_rows: r_max,
        max14s_compiled_peak_bytes: max_out.compiled_peak_bytes,
        max14s_exec_ms,
        max14s_hbm_blocks,
        max14s_disk_blocks,
        hbm_before_bytes: hbm_before,
        hbm_after_bytes: hbm_after,
        overall_pass,
    };
    write_json_report("step6ab_report.json", &report)?;
    println!(
        "TPU_STEP6AB_RESULT overall_pass={overall_pass} chip={} zsame={} zcross={}/{}ulp zbulk={:.3e} c_fv={:.3e} c_fa={:.3e} p_hbm={}/{} p_disk={} p_fv={:.3e} p_fa={:.3e} p_c2_diff={}/{} p_reqb_vx={:.2} max14s_peak={} max14s_disk={} hbm_before={} hbm_after={}",
        report.chip_kind,
        report.blk0_r2500_zero_scale.same_exec_bit_diffs,
        report.blk0_r2500_zero_scale.cross_compile_bit_diffs,
        report.blk0_r2500_zero_scale.cross_compile_max_bf16_ulp,
        report.blk0_r2500_zero_scale.cross_compile_bulk.rmse,
        report.compact_final_video.rmse,
        report.compact_final_audio.rmse,
        report.prod_hbm_blocks,
        spec.layers,
        report.prod_disk_blocks,
        report.prod_call1_final_video.rmse,
        report.prod_call1_final_audio.rmse,
        report.prod_call2_video_bit_diffs,
        report.prod_call2_audio_bit_diffs,
        report.prod_call3_req_b_vs_a_video_ratio,
        report.max14s_compiled_peak_bytes,
        report.max14s_disk_blocks,
        hbm_before,
        hbm_after
    );
    ensure!(
        overall_pass,
        "Step 6Ab full DiT/session gate failed; inspect step6ab_report.json"
    );
    Ok(())
}
