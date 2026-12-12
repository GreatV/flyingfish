#[cfg(feature = "cuda")]
use super::super::*;

#[cfg(all(test, feature = "cuda"))]
#[test]
#[ignore = "exclusive CUDA; routed lane16 projection words"]
fn four_row_projection_gpu() -> Result<()> {
    let device = crate::backend::cuda::Device::new(0)?;
    let s = &device.stream;
    let module = cubin::module(&device.ctx, "moe_prefill")?;
    let four = FourRows::bind(&device.ctx)?;
    for (columns, inner) in [(1024usize, 2048usize), (2048, 512)] {
        let matrix: Vec<_> = (0..columns * inner)
            .map(|i| bf16::from_f32(((i % 19) as f32 - 9.) / 8.))
            .collect();
        let weight = s.clone_htod(&matrix)?;
        let x: Vec<_> = (0..17 * inner)
            .map(|i| bf16::from_f32(((i % 37) as f32 - 18.) / 7.))
            .collect();
        let input = s.clone_htod(&x)?;
        for fp32 in [false, true] {
            let single = module.load_function(if fp32 {
                "moe_gemm_lane16_f32"
            } else {
                "moe_gemm_lane16"
            })?;
            let packed = if fp32 { &four.fp32 } else { &four.bf16 };
            let stride = columns * if fp32 { 4 } else { 2 };
            for count in [3usize, 4, 17] {
                let counts = [count, 0, count.saturating_sub(2)];
                let guard = vec![0xadu8; counts.len() * 18 * stride];
                let mut outputs = Vec::new();
                for (kernel, group) in [(&single, 1), (packed, 4)] {
                    let y = s.clone_htod(&guard)?;
                    let mut table = vec![weight.device_ptr(s).0; 3];
                    table.extend([input.device_ptr(s).0; 3]);
                    table.extend((0..3).map(|j| y.device_ptr(s).0 + (j * 18 * stride) as u64));
                    table.extend(counts.map(|n| n as u64));
                    let table = s.clone_htod(&table)?;
                    unsafe {
                        s.launch_builder(kernel)
                            .arg(&table)
                            .arg(&3i32)
                            .arg(&0i32)
                            .arg(&(columns as i32))
                            .arg(&(inner as i32))
                            .launch(crate::backend::gpu::LaunchConfig {
                                grid_dim: (
                                    columns.div_ceil(16) as u32,
                                    count.div_ceil(group) as u32,
                                    3,
                                ),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                    }
                    outputs.push(s.clone_dtoh(&y)?);
                }
                ensure!(
                    outputs[0] == outputs[1],
                    "lane16 word mismatch count={count} inner={inner} fp32={fp32}"
                );
                ensure!(
                    outputs[1][..stride] != guard[..stride],
                    "lane16 wrote no live output"
                );
                for (j, n) in counts.into_iter().enumerate() {
                    let dead = (j * 18 + n) * stride..(j + 1) * 18 * stride;
                    ensure!(
                        outputs[1][dead.clone()] == guard[dead],
                        "lane16 overwrote an inactive row"
                    );
                }
            }
        }
    }
    println!(
        "PASS BF16 four-row lane16 gate/up and down, both output formats and ragged row guards"
    );
    Ok(())
}
