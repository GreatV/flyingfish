use super::super::*;

#[test]
fn lane16_row_tile_selector_boundaries() {
    // Untiled, single-row, or empty launches stay at R=1.
    assert_eq!(select_lane16_row_tile(16, 64, 32, 128, false), 1);
    assert_eq!(select_lane16_row_tile(1, 64, 32, 128, true), 1);
    assert_eq!(select_lane16_row_tile(8, 64, 0, 128, true), 1);
    // Rows 2..=4 select R=4 when SM-saturated and fall back to R=1 when under-saturated.
    for rows in 2..=4 {
        assert_eq!(select_lane16_row_tile(rows, 64, 2, 128, true), 4);
        assert_eq!(select_lane16_row_tile(rows, 64, 1, 128, true), 1);
    }
    // Rows >= 5 select R=8 when SM-saturated, else R=4 when SM-saturated, else R=1.
    for sms in [40u64, 48, 58, 96, 108, 128, 132, 188] {
        assert_eq!(select_lane16_row_tile(5, 64, 47, sms, true), 8);
        assert_eq!(select_lane16_row_tile(32, 128, 47, sms, true), 8);
    }
    // 1-problem GEMM1 (64 col tiles) on 128 SMs: rows=5..=8 under-saturates R=8 (64 < 128) -> R=4 (128 >= 128).
    assert_eq!(select_lane16_row_tile(5, 64, 1, 128, true), 4);
    assert_eq!(select_lane16_row_tile(8, 64, 1, 128, true), 4);
    // rows=9 gives ceil(9/8)=2 row tiles -> 64*1*2=128 >= 128 -> R=8.
    assert_eq!(select_lane16_row_tile(9, 64, 1, 128, true), 8);
    // 1-problem GEMM1 on 188 SMs: rows=5..=8 gives 64*2=128 < 188 for R=4 too -> R=1.
    assert_eq!(select_lane16_row_tile(8, 64, 1, 188, true), 1);
    // rows=9 on 188 SMs: R=8 gives 128 < 188, R=4 gives 64*3=192 >= 188 -> R=4.
    assert_eq!(select_lane16_row_tile(9, 64, 1, 188, true), 4);
    // rows=17 on 188 SMs: R=8 gives 64*3=192 >= 188 -> R=8.
    assert_eq!(select_lane16_row_tile(17, 64, 1, 188, true), 8);

    // Format/architecture gate: FP8 row-tiling enabled on HIP only, leaving CUDA unchanged.
    for hip_arch in ["gfx1100", "gfx1151"] {
        let hip = DeviceArchitecture::Hip(hip_arch.to_owned());
        assert!(prefill_row_tiled_eligible(&hip, ExpertFormat::Bf16));
        assert!(prefill_row_tiled_eligible(&hip, ExpertFormat::Bf16Separate));
        assert!(prefill_row_tiled_eligible(&hip, ExpertFormat::Fp8W8a16));
        assert!(!prefill_row_tiled_eligible(
            &hip,
            ExpertFormat::Fp4E2m1Block {
                block: [1, 16],
                scale_dtype: safetensors::Dtype::F8_E4M3,
            }
        ));
    }
    for sm in [75, 89] {
        let cuda = DeviceArchitecture::Cuda(sm);
        assert!(prefill_row_tiled_eligible(&cuda, ExpertFormat::Bf16));
        assert!(prefill_row_tiled_eligible(
            &cuda,
            ExpertFormat::Bf16Separate
        ));
        assert!(!prefill_row_tiled_eligible(&cuda, ExpertFormat::Fp8W8a16));
    }
    assert_eq!(rocm_tensor_min_rows(2816, 704, false), 1);
    assert_eq!(rocm_tensor_min_rows(2560, 1024, false), 1);
    assert_eq!(rocm_tensor_min_rows(32, 64, false), i32::MAX);
    assert_eq!(rocm_tensor_min_rows(64, 32, false), i32::MAX);
    assert_eq!(rocm_tensor_min_rows(32, 32, true), 1);
    let counts = [0, 5, 32, 33, 250, 64];
    let cpu = [false, false, false, false, true, false];
    let mut order = Vec::new();
    let tensor_problems = problem_order_min_rows(&counts, &cpu, 1, &mut order);
    assert_eq!(tensor_problems, 4);
    assert_eq!(order, vec![1, 2, 3, 5, 4]);
    let split = order[..tensor_problems].partition_point(|&e| counts[e as usize] <= 32);
    assert_eq!(split, 2);
    assert_eq!(&order[..split], &[1, 2]);
    assert_eq!(&order[split..tensor_problems], &[3, 5]);
    assert_eq!(
        problem_order_min_rows(
            &counts,
            &cpu,
            rocm_tensor_min_rows(32, 64, false),
            &mut order
        ),
        0
    );
}

#[test]
#[ignore = "exclusive GPU; routed lane16 rows4/rows8 bitwise parity and controls"]
fn row_tiled_projection_gpu() -> Result<()> {
    let device = crate::backend::gpu::Device::new(0)?;
    let s = &device.stream;
    let module = cubin::module(&device.ctx, "moe_prefill")?;
    let sms = u64::try_from(device.info.sms)?;
    let tiled = RowTiled::bind(&module, sms, ExpertFormat::Bf16)?;
    let fp8_tiled = (!device.info.arch.fp16_stored_half())
        .then(|| RowTiled::bind(&module, sms, ExpertFormat::Fp8W8a16))
        .transpose()?;
    let single_bf16 = cubin::bind(&module, "moe_prefill", "moe_gemm_lane16")?;
    let single_f32 = cubin::bind(&module, "moe_prefill", "moe_gemm_lane16_f32")?;
    let single_fp8 = (!device.info.arch.fp16_stored_half())
        .then(|| cubin::bind(&module, "moe_prefill", "moe_gemm_lane16_w8a16"))
        .transpose()?;
    let max_rows = 33usize;
    let shapes = [(1024usize, 2048usize), (2048, 512), (29, 37)];
    let row_counts = [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32];
    for (columns, inner) in shapes {
        let matrix: Vec<_> = (0..columns)
            .flat_map(|c| {
                (0..inner).map(move |k| bf16::from_f32((((c * 11 + k) % 19) as f32 - 9.) / 8.))
            })
            .collect();
        let weight = s.clone_htod(&matrix)?;
        let x: Vec<_> = (0..max_rows)
            .flat_map(|r| {
                (0..inner).map(move |k| bf16::from_f32((((r * 13 + k) % 37) as f32 - 18.) / 7.))
            })
            .collect();
        let input = s.clone_htod(&x)?;
        let mut x_swapped = x.clone();
        let (first_row, rest) = x_swapped.split_at_mut(inner);
        first_row.swap_with_slice(&mut rest[..inner]);
        let input_swapped = s.clone_htod(&x_swapped)?;
        for fp32 in [false, true] {
            let single = if fp32 { &single_f32 } else { &single_bf16 };
            let r4 = if fp32 { &tiled.fp32_r4 } else { &tiled.bf16_r4 };
            let r8 = if fp32 { &tiled.fp32_r8 } else { &tiled.bf16_r8 };
            let stride = columns * if fp32 { 4 } else { 2 };
            let mut row_swap_detected = false;
            let mut short_grid_detected = false;
            for count in row_counts {
                // Problem 0 sits before `first=1` and must stay untouched; problem 2 has 0 rows.
                let counts = [count, count, 0, count.saturating_sub(2)];
                let problems = counts.len();
                let first = 1usize;
                let active_problems = problems - first;
                let guard = vec![0xadu8; problems * max_rows * stride];
                let launch = |kernel: &CudaFunction,
                              in_dev: &CudaSlice<bf16>,
                              grid_y: u32|
                 -> Result<Vec<u8>> {
                    let y = s.clone_htod(&guard)?;
                    let mut table = vec![weight.device_ptr(s).0; problems];
                    table.extend(std::iter::repeat_n(in_dev.device_ptr(s).0, problems));
                    table.extend(
                        (0..problems).map(|j| y.device_ptr(s).0 + (j * max_rows * stride) as u64),
                    );
                    table.extend(counts.map(|n| n as u64));
                    let table = s.clone_htod(&table)?;
                    unsafe {
                        s.launch_builder(kernel)
                            .arg(&table)
                            .arg(&(problems as i32))
                            .arg(&(first as i32))
                            .arg(&(columns as i32))
                            .arg(&(inner as i32))
                            .launch(crate::backend::gpu::LaunchConfig {
                                grid_dim: (
                                    columns.div_ceil(16) as u32,
                                    grid_y,
                                    active_problems as u32,
                                ),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                    }
                    s.clone_dtoh(&y).context("read lane16 output")
                };
                let out_single = launch(single, &input, count as u32)?;
                let out_r4 = launch(r4, &input, count.div_ceil(4) as u32)?;
                let out_r8 = launch(r8, &input, count.div_ceil(8) as u32)?;
                ensure!(
                    out_single == out_r4,
                    "lane16 rows4 bit mismatch count={count} cols={columns} inner={inner} fp32={fp32}"
                );
                ensure!(
                    out_single == out_r8,
                    "lane16 rows8 bit mismatch count={count} cols={columns} inner={inner} fp32={fp32}"
                );
                let live_start = max_rows * stride;
                ensure!(
                    out_r8[live_start..live_start + stride]
                        != guard[live_start..live_start + stride],
                    "lane16 wrote no live output"
                );
                // Problem 0 (< first) must retain guard bytes untouched.
                ensure!(
                    out_r8[..live_start] == guard[..live_start],
                    "lane16 overwrote problem before first={first}"
                );
                for (j, n) in counts.into_iter().enumerate().skip(first) {
                    let dead = (j * max_rows + n) * stride..(j + 1) * max_rows * stride;
                    ensure!(
                        out_r8[dead.clone()] == guard[dead],
                        "lane16 overwrote an inactive row problem={j} count={n}"
                    );
                }
                if count == 9 {
                    let swapped = launch(r8, &input_swapped, count.div_ceil(8) as u32)?;
                    ensure!(
                        swapped != out_single,
                        "row-swap control undetected cols={columns} inner={inner} fp32={fp32}"
                    );
                    row_swap_detected = true;
                    let short_grid = launch(r8, &input, 1)?;
                    ensure!(
                        short_grid != out_single,
                        "short-grid control undetected cols={columns} inner={inner} fp32={fp32}"
                    );
                    short_grid_detected = true;
                }
            }
            ensure!(
                row_swap_detected && short_grid_detected,
                "discriminating controls did not execute"
            );
        }
        if let (Some(single_fp8), Some(fp8_tiled)) = (&single_fp8, &fp8_tiled) {
            let scale_offset_bytes = (columns * inner).next_multiple_of(16);
            let scale_offset = scale_offset_bytes as u64;
            let mut packed = vec![0u8; scale_offset_bytes + columns * 2];
            for c in 0..columns {
                for k in 0..inner {
                    // Finite non-trivial E4M3 codes (positive/negative, normal/subnormal) coprime to stride.
                    const CODES: [u8; 8] = [0x38, 0xb8, 0x3c, 0xc0, 0x30, 0xa8, 0x05, 0x86];
                    packed[c * inner + k] = CODES[(c * 13 + k * 7) % CODES.len()];
                }
                let scale = if c % 11 == 0 {
                    bf16::from_f32(f32::exp2(-70.0))
                } else {
                    bf16::from_f32(((c % 9) as f32 - 4.0) * 0.25 + 0.125)
                };
                packed[scale_offset_bytes + 2 * c..][..2].copy_from_slice(&scale.to_le_bytes());
            }
            let fp8_weight = s.clone_htod(&packed)?;
            let stride = columns * 2;
            let mut row_swap_detected = false;
            let mut short_grid_detected = false;
            for count in row_counts {
                let counts = [count, count, 0, count.saturating_sub(2)];
                let problems = counts.len();
                let first = 1usize;
                let active_problems = problems - first;
                let guard = vec![0xadu8; problems * max_rows * stride];
                let launch = |kernel: &CudaFunction,
                              in_dev: &CudaSlice<bf16>,
                              grid_y: u32|
                 -> Result<Vec<u8>> {
                    let y = s.clone_htod(&guard)?;
                    let mut table = vec![fp8_weight.device_ptr(s).0; problems];
                    table.extend(std::iter::repeat_n(in_dev.device_ptr(s).0, problems));
                    table.extend(
                        (0..problems).map(|j| y.device_ptr(s).0 + (j * max_rows * stride) as u64),
                    );
                    table.extend(counts.map(|n| n as u64));
                    let table = s.clone_htod(&table)?;
                    unsafe {
                        s.launch_builder(kernel)
                            .arg(&table)
                            .arg(&(problems as i32))
                            .arg(&(first as i32))
                            .arg(&(columns as i32))
                            .arg(&(inner as i32))
                            .arg(&scale_offset)
                            .launch(crate::backend::gpu::LaunchConfig {
                                grid_dim: (
                                    columns.div_ceil(16) as u32,
                                    grid_y,
                                    active_problems as u32,
                                ),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                    }
                    s.clone_dtoh(&y).context("read w8a16 lane16 output")
                };
                let out_single = launch(single_fp8, &input, count as u32)?;
                let w8a16_r4 = fp8_tiled
                    .w8a16_r4
                    .as_ref()
                    .context("W8A16 lane16 rows4 operator missing")?;
                let w8a16_r8 = fp8_tiled
                    .w8a16_r8
                    .as_ref()
                    .context("W8A16 lane16 rows8 operator missing")?;
                let out_r4 = launch(w8a16_r4, &input, count.div_ceil(4) as u32)?;
                let out_r8 = launch(w8a16_r8, &input, count.div_ceil(8) as u32)?;
                ensure!(
                    out_single == out_r4,
                    "w8a16 lane16 rows4 bit mismatch count={count} cols={columns} inner={inner}"
                );
                ensure!(
                    out_single == out_r8,
                    "w8a16 lane16 rows8 bit mismatch count={count} cols={columns} inner={inner}"
                );
                let live_start = max_rows * stride;
                ensure!(
                    out_r8[..live_start] == guard[..live_start],
                    "w8a16 lane16 overwrote problem before first={first}"
                );
                for (j, n) in counts.into_iter().enumerate().skip(first) {
                    let dead = (j * max_rows + n) * stride..(j + 1) * max_rows * stride;
                    ensure!(
                        out_r8[dead.clone()] == guard[dead],
                        "w8a16 lane16 overwrote an inactive row problem={j} count={n}"
                    );
                }
                if count == 9 {
                    let swapped = launch(w8a16_r8, &input_swapped, count.div_ceil(8) as u32)?;
                    ensure!(
                        swapped != out_single,
                        "w8a16 row-swap control undetected cols={columns} inner={inner}"
                    );
                    row_swap_detected = true;
                    let short_grid = launch(w8a16_r8, &input, 1)?;
                    ensure!(
                        short_grid != out_single,
                        "w8a16 short-grid control undetected cols={columns} inner={inner}"
                    );
                    short_grid_detected = true;
                }
            }
            ensure!(
                row_swap_detected && short_grid_detected,
                "w8a16 discriminating controls did not execute"
            );
        }
    }
    println!(
        "PASS BF16+W8A16 row-tiled lane16 rows4+rows8 bitwise parity shapes=3 counts={} controls=2",
        row_counts.len()
    );
    Ok(())
}

#[cfg(feature = "rocm")]
#[test]
fn hip_moe_gemm_hsaco_is_spill_free() -> Result<()> {
    use crate::test_support::sass::{rocm_kernel_disasm, rocm_llvm_bin};

    struct TempPaths(std::path::PathBuf, std::path::PathBuf);
    impl Drop for TempPaths {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
            let _ = std::fs::remove_file(&self.1);
        }
    }

    let built = cubin::rocm_arches();
    let arches: Vec<&str> = built
        .iter()
        .copied()
        .filter(|arch| arch.starts_with("gfx11"))
        .collect();
    if arches.is_empty() {
        println!("MOE_ROCM_ISA skipped: no gfx11 code object in {built:?}");
        return Ok(());
    }
    let pid = std::process::id();
    for arch in arches {
        let bytes = cubin::rocm_bytes("moe_prefill", arch)
            .with_context(|| format!("moe_prefill hsaco {arch}"))?;
        let files = TempPaths(
            std::env::temp_dir().join(format!("moe-prefill-res-{pid}-{arch}.hsaco")),
            std::env::temp_dir().join(format!("moe-prefill-res-{pid}-{arch}.elf")),
        );
        std::fs::write(&files.0, bytes).context("write moe_prefill hsaco")?;
        let unbundle = std::process::Command::new(rocm_llvm_bin("clang-offload-bundler"))
            .arg("--type=o")
            .arg(format!("--targets=hipv4-amdgcn-amd-amdhsa--{arch}"))
            .arg(format!("--input={}", files.0.display()))
            .arg(format!("--output={}", files.1.display()))
            .arg("--unbundle")
            .output()
            .context("clang-offload-bundler")?;
        anyhow::ensure!(
            unbundle.status.success(),
            "clang-offload-bundler {arch} failed: {}",
            String::from_utf8_lossy(&unbundle.stderr)
        );
        let disasm = std::process::Command::new(rocm_llvm_bin("llvm-objdump"))
            .arg("--disassemble")
            .arg(format!("--mcpu={arch}"))
            .arg(&files.1)
            .output()
            .context("llvm-objdump")?;
        let notes = std::process::Command::new(rocm_llvm_bin("llvm-readelf"))
            .arg("--notes")
            .arg(&files.1)
            .output()
            .context("llvm-readelf")?;
        anyhow::ensure!(
            disasm.status.success() && notes.status.success(),
            "llvm-objdump/llvm-readelf {arch} failed"
        );
        let disasm_text = String::from_utf8_lossy(&disasm.stdout);
        let notes_text = String::from_utf8_lossy(&notes.stdout);
        let note_field = |name: &str, key: &str| -> Result<u32> {
            let block = notes_text
                .split("\n  - .")
                .find(|chunk| {
                    chunk
                        .lines()
                        .any(|line| line.trim().strip_prefix(".name:").map(str::trim) == Some(name))
                })
                .with_context(|| format!("{arch} {name} missing from llvm-readelf --notes"))?;
            block
                .lines()
                .find_map(|line| {
                    line.trim()
                        .strip_prefix(key)
                        .and_then(|rest| rest.trim().parse().ok())
                })
                .with_context(|| format!("{arch} {name} missing {key}"))
        };
        for (name, max_lds, max_vgpr, min_wmma) in [
            ("moe_compact_tiles", 64u32, 64u32, 0usize),
            ("moe_gemm_bf16", 32_768, 256, 4),
            ("moe_gemm_bf16_f32", 32_768, 256, 4),
            ("moe_gemm_bf16_bm32", 32_768, 128, 8),
            ("moe_gemm_bf16_f32_bm32", 32_768, 128, 8),
            ("moe_gemm_w8a16", 32_768, 256, 4),
            ("moe_gemm_w8a16_bk32", 32_768, 192, 4),
            ("moe_gemm_w8a16_bm32", 32_768, 192, 2),
        ] {
            let body = rocm_kernel_disasm(&disasm_text, name)
                .with_context(|| format!("{arch} {name} missing from llvm-objdump"))?;
            let scratch =
                body.matches("scratch_load").count() + body.matches("scratch_store").count();
            let wmma = body.matches("v_wmma_f32_16x16x16_bf16").count();
            let priv_bytes = note_field(name, ".private_segment_fixed_size:")?;
            let lds = note_field(name, ".group_segment_fixed_size:")?;
            let vgprs = note_field(name, ".vgpr_count:")?;
            let vspill = note_field(name, ".vgpr_spill_count:")?;
            let sspill = note_field(name, ".sgpr_spill_count:")?;
            println!(
                "MOE_ROCM_ISA {arch} {name} VGPR={vgprs} LDS={lds} WMMA={wmma} PRIV={priv_bytes} VSPILL={vspill} SSPILL={sspill} SCRATCH={scratch}"
            );
            anyhow::ensure!(
                priv_bytes == 0
                    && vspill == 0
                    && sspill == 0
                    && scratch == 0
                    && lds <= max_lds
                    && vgprs <= max_vgpr
                    && wmma >= min_wmma,
                "{arch} {name} VGPR={vgprs} (<={max_vgpr}) LDS={lds} (<={max_lds}) WMMA={wmma} (>={min_wmma}) PRIV={priv_bytes} VSPILL={vspill} SSPILL={sspill} SCRATCH={scratch}"
            );
        }
    }
    Ok(())
}

#[cfg(feature = "rocm")]
#[test]
#[ignore = "exclusive ROCm GPU; compacted HIP moe_gemm_* parity, multi-tile, and sub-2^-64 controls"]
fn hip_moe_gemm_bk64_parity_and_controls_gpu() -> Result<()> {
    let device = crate::backend::gpu::Device::new(0)?;
    let s = &device.stream;
    let module = cubin::module(&device.ctx, "moe_prefill")?;
    let compact_tiles = cubin::bind(&module, "moe_prefill", "moe_compact_tiles")?;
    let bf16_wmma = cubin::bind(&module, "moe_prefill", "moe_gemm_bf16")?;
    let bf16_wmma_f32 = cubin::bind(&module, "moe_prefill", "moe_gemm_bf16_f32")?;
    let bf16_bm32 = cubin::bind(&module, "moe_prefill", "moe_gemm_bf16_bm32")?;
    let bf16_bm32_f32 = cubin::bind(&module, "moe_prefill", "moe_gemm_bf16_f32_bm32")?;
    let w8a16_wmma = cubin::bind(&module, "moe_prefill", "moe_gemm_w8a16")?;
    let w8a16_bk32 = cubin::bind(&module, "moe_prefill", "moe_gemm_w8a16_bk32")?;
    let w8a16_bm32 = cubin::bind(&module, "moe_prefill", "moe_gemm_w8a16_bm32")?;
    let r4_w8a16 = cubin::bind(&module, "moe_prefill", "moe_lane16_w8a16_rows4")?;
    let r8_w8a16 = cubin::bind(&module, "moe_prefill", "moe_lane16_w8a16_rows8")?;
    for (name, f) in [
        ("moe_compact_tiles", &compact_tiles),
        ("moe_gemm_bf16", &bf16_wmma),
        ("moe_gemm_bf16_f32", &bf16_wmma_f32),
        ("moe_gemm_bf16_bm32", &bf16_bm32),
        ("moe_gemm_bf16_f32_bm32", &bf16_bm32_f32),
        ("moe_gemm_w8a16", &w8a16_wmma),
        ("moe_gemm_w8a16_bk32", &w8a16_bk32),
        ("moe_gemm_w8a16_bm32", &w8a16_bm32),
        ("moe_lane16_w8a16_rows4", &r4_w8a16),
        ("moe_lane16_w8a16_rows8", &r8_w8a16),
    ] {
        check_resident_kernel(name, f)?;
    }

    let build_tiles = |table: &CudaSlice<u64>, problems: usize| -> Result<(CudaSlice<u32>, u32)> {
        let rows_list: Vec<u64> = s.clone_dtoh(table)?[3 * problems..4 * problems].to_vec();
        let tile_count: u32 = rows_list.iter().map(|&r| (r as u32).div_ceil(64)).sum();
        let d_tiles = s.alloc_zeros::<u32>(tile_count.max(1) as usize)?;
        if tile_count > 0 {
            let (tp, _tg) = table.device_ptr(s);
            let (ap, _ag) = d_tiles.device_ptr(s);
            unsafe {
                s.launch_builder(&compact_tiles)
                    .arg(&tp)
                    .arg(&(problems as i32))
                    .arg(&0i32)
                    .arg(&(problems as i32))
                    .arg(&ap)
                    .arg(&64i32)
                    .launch(crate::backend::gpu::LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        Ok((d_tiles, tile_count))
    };

    let guard = bf16::from_bits(0x7fc1);
    for (columns, inner, rows_list) in [
        (256usize, 256usize, [65usize, 17]),
        (129usize, 128usize, [65usize, 33]),
        (29usize, 37usize, [65usize, 17]),
    ] {
        let matrix: Vec<_> = (0..columns)
            .flat_map(|c| {
                (0..inner).map(move |k| bf16::from_f32((((c * 13 + k * 5) % 23) as f32 - 11.) / 8.))
            })
            .collect();
        let w_dev = s.clone_htod(&matrix)?;
        let max_rows = rows_list[0];
        let x: Vec<_> = (0..max_rows)
            .flat_map(|r| {
                (0..inner).map(move |k| bf16::from_f32((((r * 7 + k * 11) % 31) as f32 - 15.) / 8.))
            })
            .collect();
        let x_dev = s.clone_htod(&x)?;
        let mut x_swapped = x.clone();
        let (first_row, rest) = x_swapped.split_at_mut(inner);
        first_row.swap_with_slice(&mut rest[..inner]);
        let x_swap_dev = s.clone_htod(&x_swapped)?;

        let problems = rows_list.len();
        let stride = max_rows * columns;
        let padded = problems * stride + 32;
        let run_bf16 = |in_dev: &CudaSlice<bf16>| -> Result<Vec<bf16>> {
            let y = s.clone_htod(&vec![guard; padded])?;
            let y_base = y.device_ptr(s).0 + 32;
            let mut table = vec![w_dev.device_ptr(s).0; problems];
            table.extend(std::iter::repeat_n(in_dev.device_ptr(s).0, problems));
            table.extend((0..problems).map(|p| y_base + (p * stride * 2) as u64));
            table.extend(rows_list.map(|r| r as u64));
            let table = s.clone_htod(&table)?;
            let (tiles, tile_count) = build_tiles(&table, problems)?;
            unsafe {
                s.launch_builder(&bf16_wmma)
                    .arg(&table)
                    .arg(&tiles)
                    .arg(&(problems as i32))
                    .arg(&(problems as i32))
                    .arg(&(tile_count as i32))
                    .arg(&(columns as i32))
                    .arg(&(inner as i32))
                    .launch(crate::backend::gpu::LaunchConfig {
                        grid_dim: (columns.div_ceil(128) as u32, tile_count, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            s.clone_dtoh(&y).context("read hip moe_gemm_bf16 output")
        };
        let out = run_bf16(&x_dev)?;
        let swapped = run_bf16(&x_swap_dev)?;
        ensure!(out[..16].iter().all(|v| v.to_bits() == guard.to_bits()));
        for (p, &rows) in rows_list.iter().enumerate() {
            let base = 16 + p * stride;
            let mut diffs = 0usize;
            for r in 0..rows {
                for c in 0..columns {
                    let expected = (0..inner)
                        .map(|k| matrix[c * inner + k].to_f64() * x[r * inner + k].to_f64())
                        .sum::<f64>();
                    let got = out[base + r * columns + c].to_f64();
                    let tol = expected.abs() * 1e-2 + 2e-2;
                    ensure!(
                        (got - expected).abs() <= tol,
                        "moe_gemm_bf16 cols={columns} inner={inner} p={p} r={r} c={c} got={got} expected={expected}"
                    );
                    if out[base + r * columns + c].to_bits()
                        != swapped[base + r * columns + c].to_bits()
                    {
                        diffs += 1;
                    }
                }
            }
            ensure!(diffs > 0, "moe_gemm_bf16 row-swap control undetected");
            let dead_start = base + rows * columns;
            let dead_end = base + stride;
            ensure!(
                out[dead_start..dead_end]
                    .iter()
                    .all(|v| v.to_bits() == guard.to_bits()),
                "moe_gemm_bf16 overwrote guard past rows={rows} p={p}"
            );
        }

        let guard_f32 = f32::from_bits(0x7fc0_1234);
        let run_f32 = |in_dev: &CudaSlice<bf16>| -> Result<Vec<f32>> {
            let y = s.clone_htod(&vec![guard_f32; padded])?;
            let y_base = y.device_ptr(s).0 + 64;
            let mut table = vec![w_dev.device_ptr(s).0; problems];
            table.extend(std::iter::repeat_n(in_dev.device_ptr(s).0, problems));
            table.extend((0..problems).map(|p| y_base + (p * stride * 4) as u64));
            table.extend(rows_list.map(|r| r as u64));
            let table = s.clone_htod(&table)?;
            let (tiles, tile_count) = build_tiles(&table, problems)?;
            unsafe {
                s.launch_builder(&bf16_wmma_f32)
                    .arg(&table)
                    .arg(&tiles)
                    .arg(&(problems as i32))
                    .arg(&(problems as i32))
                    .arg(&(tile_count as i32))
                    .arg(&(columns as i32))
                    .arg(&(inner as i32))
                    .launch(crate::backend::gpu::LaunchConfig {
                        grid_dim: (columns.div_ceil(128) as u32, tile_count, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            s.clone_dtoh(&y)
                .context("read hip moe_gemm_bf16_f32 output")
        };
        let out_f32 = run_f32(&x_dev)?;
        let swapped_f32 = run_f32(&x_swap_dev)?;
        ensure!(
            out_f32[..16]
                .iter()
                .all(|v| v.to_bits() == guard_f32.to_bits())
        );
        for (p, &rows) in rows_list.iter().enumerate() {
            let base = 16 + p * stride;
            let mut diffs = 0usize;
            for r in 0..rows {
                for c in 0..columns {
                    let expected = (0..inner)
                        .map(|k| matrix[c * inner + k].to_f64() * x[r * inner + k].to_f64())
                        .sum::<f64>();
                    let got = f64::from(out_f32[base + r * columns + c]);
                    let tol = expected.abs() * 2e-3 + 2e-3;
                    ensure!(
                        (got - expected).abs() <= tol,
                        "moe_gemm_bf16_f32 cols={columns} inner={inner} p={p} r={r} c={c} got={got} expected={expected}"
                    );
                    if out_f32[base + r * columns + c].to_bits()
                        != swapped_f32[base + r * columns + c].to_bits()
                    {
                        diffs += 1;
                    }
                }
            }
            ensure!(diffs > 0, "moe_gemm_bf16_f32 row-swap control undetected");
            let dead_start = base + rows * columns;
            let dead_end = base + stride;
            ensure!(
                out_f32[dead_start..dead_end]
                    .iter()
                    .all(|v| v.to_bits() == guard_f32.to_bits()),
                "moe_gemm_bf16_f32 overwrote guard past rows={rows} p={p}"
            );
        }

        let rows_bm32 = [32usize, 17, 1];
        let bm_problems = rows_bm32.len();
        let bm_stride = rows_bm32[0] * columns;
        let bm_padded = bm_problems * bm_stride + 32;
        let check_bm32_output = |label: &str,
                                 out_f64: &[f64],
                                 out_bits: &[u32],
                                 swp_bits: &[u32],
                                 guard_bits: u32,
                                 rel_tol: f64|
         -> Result<()> {
            ensure!(out_bits[..16].iter().all(|&b| b == guard_bits));
            for (p, &rows) in rows_bm32.iter().enumerate() {
                let base = 16 + p * bm_stride;
                let mut diffs = 0usize;
                for r in 0..rows {
                    for c in 0..columns {
                        let expected = (0..inner)
                            .map(|k| matrix[c * inner + k].to_f64() * x[r * inner + k].to_f64())
                            .sum::<f64>();
                        let got = out_f64[base + r * columns + c];
                        let tol = expected.abs() * rel_tol + 2e-2;
                        ensure!(
                            (got - expected).abs() <= tol,
                            "{label} cols={columns} inner={inner} p={p} r={r} c={c} got={got} expected={expected}"
                        );
                        if out_bits[base + r * columns + c] != swp_bits[base + r * columns + c] {
                            diffs += 1;
                        }
                    }
                }
                ensure!(diffs > 0, "{label} row-swap control undetected on p={p}");
                ensure!(
                    out_bits[base + rows * columns..base + bm_stride]
                        .iter()
                        .all(|&b| b == guard_bits),
                    "{label} overwrote guard past rows={rows} p={p}"
                );
            }
            Ok(())
        };
        let launch_bm32_table =
            |in_dev: &CudaSlice<bf16>, y_base: u64, elem_bytes: usize| -> Result<CudaSlice<u64>> {
                let mut table = vec![w_dev.device_ptr(s).0; bm_problems];
                table.extend(std::iter::repeat_n(in_dev.device_ptr(s).0, bm_problems));
                table
                    .extend((0..bm_problems).map(|p| y_base + (p * bm_stride * elem_bytes) as u64));
                table.extend(rows_bm32.map(|r| r as u64));
                s.clone_htod(&table).context("upload bm32 pointer table")
            };
        let run_bm32 = |kernel: &CudaFunction,
                        in_dev: &CudaSlice<bf16>,
                        y_base: u64,
                        elem_bytes: usize|
         -> Result<()> {
            let table = launch_bm32_table(in_dev, y_base, elem_bytes)?;
            unsafe {
                s.launch_builder(kernel)
                    .arg(&table)
                    .arg(&(bm_problems as i32))
                    .arg(&(bm_problems as i32))
                    .arg(&(columns as i32))
                    .arg(&(inner as i32))
                    .launch(crate::backend::gpu::LaunchConfig {
                        grid_dim: (columns.div_ceil(64) as u32, bm_problems as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
            Ok(())
        };
        let eval_bm32_bf16 = |in_dev: &CudaSlice<bf16>| -> Result<(Vec<f64>, Vec<u32>)> {
            let y = s.clone_htod(&vec![guard; bm_padded])?;
            run_bm32(&bf16_bm32, in_dev, y.device_ptr(s).0 + 32, 2)?;
            let host = s
                .clone_dtoh(&y)
                .context("read hip moe_gemm_bf16_bm32 output")?;
            Ok((
                host.iter().map(|v| v.to_f64()).collect(),
                host.iter().map(|v| u32::from(v.to_bits())).collect(),
            ))
        };
        let (out_bm_f64, out_bm_bits) = eval_bm32_bf16(&x_dev)?;
        let (_, swp_bm_bits) = eval_bm32_bf16(&x_swap_dev)?;
        check_bm32_output(
            "moe_gemm_bf16_bm32",
            &out_bm_f64,
            &out_bm_bits,
            &swp_bm_bits,
            u32::from(guard.to_bits()),
            1e-2,
        )?;

        let eval_bm32_f32 = |in_dev: &CudaSlice<bf16>| -> Result<(Vec<f64>, Vec<u32>)> {
            let y = s.clone_htod(&vec![guard_f32; bm_padded])?;
            run_bm32(&bf16_bm32_f32, in_dev, y.device_ptr(s).0 + 64, 4)?;
            let host = s
                .clone_dtoh(&y)
                .context("read hip moe_gemm_bf16_f32_bm32 output")?;
            Ok((
                host.iter().map(|&v| f64::from(v)).collect(),
                host.iter().map(|v| v.to_bits()).collect(),
            ))
        };
        let (out_bm32_f64, out_bm32_bits) = eval_bm32_f32(&x_dev)?;
        let (_, swp_bm32_bits) = eval_bm32_f32(&x_swap_dev)?;
        check_bm32_output(
            "moe_gemm_bf16_f32_bm32",
            &out_bm32_f64,
            &out_bm32_bits,
            &swp_bm32_bits,
            guard_f32.to_bits(),
            2e-3,
        )?;
    }

    // W8A16 compacted (moe_gemm_w8a16, moe_gemm_w8a16_bk32) + <=32-row (moe_gemm_w8a16_bm32) parity and sub-2^-64 controls.
    let (columns, inner) = (129usize, 128usize);
    let mut codes = vec![0u8; columns * inner];
    let mut weights_bf16 = vec![bf16::ZERO; columns * inner];
    let mut scales = vec![bf16::ZERO; columns];
    const CODES: [u8; 7] = [0x38, 0xb8, 0x3c, 0x40, 0xc2, 0x30, 0x05];
    for c in 0..columns {
        let scale = if c == 128 {
            bf16::from_f32(f32::exp2(-70.0))
        } else {
            bf16::from_f32(((c % 5) as f32 - 2.0) * 0.5 + 0.25)
        };
        scales[c] = scale;
        let sf = scale.to_f32();
        for k in 0..inner {
            let code = CODES[(c * 17 + k * 11) % CODES.len()];
            codes[c * inner + k] = code;
            weights_bf16[c * inner + k] =
                bf16::from_f32(crate::numerics::fp8::decode_e4m3(code) * sf);
        }
    }
    let scale_offset = (columns * inner) as u64;
    let mut raw = codes;
    for s_bf16 in scales {
        raw.extend_from_slice(&s_bf16.to_le_bytes());
    }
    let fp8_dev = s.clone_htod(&raw)?;
    let max_x_rows = 65usize;
    let x: Vec<_> = (0..max_x_rows * inner)
        .map(|i| bf16::from_f32((((i / inner) * 5 + (i % inner) * 3) % 19) as f32 - 9.0))
        .collect();
    let x_dev = s.clone_htod(&x)?;
    let mut x_swapped = x.clone();
    let (r0, rest) = x_swapped.split_at_mut(inner);
    r0.swap_with_slice(&mut rest[..inner]);
    let x_swap_dev = s.clone_htod(&x_swapped)?;

    let verify_w8a16 =
        |label: &str, kernel: &CudaFunction, compact: bool, rows_list: &[usize]| -> Result<()> {
            let problems = rows_list.len();
            let stride = rows_list[0] * columns;
            let padded = problems * stride + 32;
            let run = |in_dev: &CudaSlice<bf16>| -> Result<Vec<bf16>> {
                let y = s.clone_htod(&vec![guard; padded])?;
                let y_base = y.device_ptr(s).0 + 32;
                let mut table = vec![fp8_dev.device_ptr(s).0; problems];
                table.extend(std::iter::repeat_n(in_dev.device_ptr(s).0, problems));
                table.extend((0..problems).map(|p| y_base + (p * stride * 2) as u64));
                table.extend(rows_list.iter().map(|&r| r as u64));
                let table = s.clone_htod(&table)?;
                if compact {
                    let (tiles, tile_count) = build_tiles(&table, problems)?;
                    unsafe {
                        s.launch_builder(kernel)
                            .arg(&table)
                            .arg(&tiles)
                            .arg(&(problems as i32))
                            .arg(&(problems as i32))
                            .arg(&(tile_count as i32))
                            .arg(&(columns as i32))
                            .arg(&(inner as i32))
                            .arg(&scale_offset)
                            .launch(crate::backend::gpu::LaunchConfig {
                                grid_dim: (columns.div_ceil(128) as u32, tile_count, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                    }
                } else {
                    unsafe {
                        s.launch_builder(kernel)
                            .arg(&table)
                            .arg(&(problems as i32))
                            .arg(&(problems as i32))
                            .arg(&(columns as i32))
                            .arg(&(inner as i32))
                            .arg(&scale_offset)
                            .launch(crate::backend::gpu::LaunchConfig {
                                grid_dim: (columns.div_ceil(64) as u32, problems as u32, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                    }
                }
                s.clone_dtoh(&y)
                    .with_context(|| format!("read {label} output"))
            };
            let observed = run(&x_dev)?;
            let swapped = run(&x_swap_dev)?;
            ensure!(
                observed[..16]
                    .iter()
                    .all(|v| v.to_bits() == guard.to_bits()),
                "{label} wrote before output base"
            );
            for (p, &rows) in rows_list.iter().enumerate() {
                let base = 16 + p * stride;
                let mut diffs = 0usize;
                for r in 0..rows {
                    for c in 0..columns {
                        let expected = (0..inner)
                            .map(|k| {
                                weights_bf16[c * inner + k].to_f64() * x[r * inner + k].to_f64()
                            })
                            .sum::<f64>();
                        let got = observed[base + r * columns + c].to_f64();
                        let floor = if c == 128 { 1e-25 } else { 2e-2 };
                        let tol = expected.abs() * 1e-2 + floor;
                        ensure!(
                            (got - expected).abs() <= tol,
                            "{label} p={p} r={r} c={c} got={got} expected={expected}"
                        );
                        if observed[base + r * columns + c].to_bits()
                            != swapped[base + r * columns + c].to_bits()
                        {
                            diffs += 1;
                        }
                    }
                }
                ensure!(diffs > 0, "{label} row-swap control undetected on p={p}");
                ensure!(
                    observed[base + rows * columns..base + stride]
                        .iter()
                        .all(|v| v.to_bits() == guard.to_bits()),
                    "{label} wrote past rows={rows} p={p}"
                );
                ensure!(
                    observed[base + 128].to_bits() != observed[base + columns + 128].to_bits(),
                    "{label} sub-2^-64 channel rows should differ on p={p}"
                );
            }
            Ok(())
        };

    verify_w8a16("moe_gemm_w8a16", &w8a16_wmma, true, &[65, 33, 17])?;
    verify_w8a16("moe_gemm_w8a16_bk32", &w8a16_bk32, true, &[65, 33, 17])?;
    verify_w8a16("moe_gemm_w8a16_bm32", &w8a16_bm32, false, &[32, 17])?;
    println!(
        "PASS hip_moe_gemm_bk64_parity_and_controls_gpu bf16+f32+w8a16(k11b+k3+k10) compact+sub64"
    );
    Ok(())
}
