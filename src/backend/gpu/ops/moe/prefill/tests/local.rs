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
}

#[test]
#[ignore = "exclusive GPU; routed lane16 rows4/rows8 bitwise parity and controls"]
fn row_tiled_projection_gpu() -> Result<()> {
    let device = crate::backend::gpu::Device::new(0)?;
    let s = &device.stream;
    let module = cubin::module(&device.ctx, "moe_prefill")?;
    let tiled = RowTiled::bind(&module, u64::try_from(device.info.sms)?)?;
    let single_bf16 = cubin::bind(&module, "moe_prefill", "moe_gemm_lane16")?;
    let single_f32 = cubin::bind(&module, "moe_prefill", "moe_gemm_lane16_f32")?;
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
    }
    println!(
        "PASS BF16 row-tiled lane16 rows4+rows8 bitwise parity shapes=3 counts={} formats=2 controls=2",
        row_counts.len()
    );
    Ok(())
}
