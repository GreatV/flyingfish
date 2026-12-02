use super::{
    contracts::{SeqRef, Tensor, dense_layout, spans_disjoint},
    cubin,
};
use crate::backend::gpu::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use anyhow::{Result, ensure};
use half::bf16;
use std::sync::Arc;

#[derive(Clone, Copy)]
pub struct GatedResidualViews {
    pub input: Tensor<bf16, 3>,
    pub projection: Tensor<bf16, 2>,
    pub q_weight: Tensor<bf16, 2>,
    pub k_weight: Tensor<bf16, 2>,
    pub mask: Tensor<u8, 1>,
    pub output: Tensor<bf16, 3>,
    pub gates: Tensor<f32, 2>,
    pub sequence: SeqRef,
}

fn dense<T: Copy, const R: usize>(v: Tensor<T, R>) -> Result<(u64, u64)> {
    v.validate()?;
    ensure!(
        v.stride == dense_layout(v.shape)?.0,
        "gated residual views must be dense"
    );
    Ok((v.ptr, v.span_bytes))
}

fn geometry(v: GatedResidualViews) -> Result<([i32; 3], u32)> {
    v.sequence.validate()?;
    let spans = [
        dense(v.input)?,
        dense(v.projection)?,
        dense(v.q_weight)?,
        dense(v.k_weight)?,
        dense(v.mask)?,
        dense(v.output)?,
        dense(v.gates)?,
        (v.sequence.ptr, 32),
    ];
    let [rows, copies, width] = v.input.shape;
    let projected = (u64::from(copies) + 1) * u64::from(width);
    let blocks = u64::from(rows) * u64::from(copies);
    ensure!(
        projected <= i32::MAX as u64 && blocks <= i32::MAX as u64,
        "gated residual extent overflow"
    );
    ensure!(
        v.projection.shape == [rows, projected as u32]
            && v.q_weight.shape == [copies, width]
            && v.k_weight.shape == [copies, width]
            && v.mask.shape == [rows]
            && v.gates.shape == [rows, copies]
            && v.output.shape == v.input.shape,
        "gated residual projection/stream geometry"
    );
    for (index, &(ptr, bytes)) in spans.iter().enumerate() {
        for &(other, count) in &spans[index + 1..] {
            ensure!(
                spans_disjoint(ptr, bytes, other, count)?,
                "gated residual views overlap"
            );
        }
    }
    Ok(([rows as i32, copies as i32, width as i32], blocks as u32))
}

/// Per-stream normalization with published BF16 norm weights and an F32 gate.
pub struct GatedResidualPlan {
    kernel: CudaFunction,
    views: GatedResidualViews,
    shape: [i32; 3],
    epsilon: f32,
    clamp: f32,
    scale: f32,
    grid: LaunchConfig,
}

impl GatedResidualPlan {
    pub fn new(
        ctx: &Arc<CudaContext>,
        views: GatedResidualViews,
        epsilon: f32,
        clamp: f32,
    ) -> Result<Self> {
        Self::with_activation_dtype(ctx, views, epsilon, clamp, safetensors::Dtype::BF16)
    }

    /// Input, projection and residual share one physical format. Both norm weights carry BF16 words.
    pub fn with_activation_dtype(
        ctx: &Arc<CudaContext>,
        views: GatedResidualViews,
        epsilon: f32,
        clamp: f32,
        dtype: safetensors::Dtype,
    ) -> Result<Self> {
        let symbol = match dtype {
            safetensors::Dtype::BF16 => "normalized_gate_residual",
            #[cfg(feature = "cuda")]
            safetensors::Dtype::F16 if cubin::capability(ctx)? < 80 => {
                "normalized_gate_residual_fp16"
            }
            _ => anyhow::bail!(
                "unsupported gated residual activation storage {dtype:?} on this device"
            ),
        };
        let (shape, blocks) = geometry(views)?;
        ensure!(
            epsilon.is_finite() && epsilon > 0.0 && clamp.is_finite() && clamp > 0.0,
            "gated residual requires positive finite epsilon/clamp"
        );
        Ok(Self {
            kernel: cubin::module(ctx, "gated_residual")?.load_function(symbol)?,
            views,
            shape,
            epsilon,
            clamp,
            scale: f64::from(shape[2]).sqrt().recip() as f32,
            grid: LaunchConfig {
                grid_dim: (blocks, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            },
        })
    }

    pub fn run(&self, stream: &Arc<CudaStream>) -> Result<()> {
        let v = self.views;
        unsafe {
            stream
                .launch_builder(&self.kernel)
                .arg(&v.input.ptr)
                .arg(&v.projection.ptr)
                .arg(&v.q_weight.ptr)
                .arg(&v.k_weight.ptr)
                .arg(&v.mask.ptr)
                .arg(&v.sequence.ptr)
                .arg(&v.output.ptr)
                .arg(&v.gates.ptr)
                .arg(&self.shape[0])
                .arg(&self.shape[1])
                .arg(&self.shape[2])
                .arg(&self.epsilon)
                .arg(&self.clamp)
                .arg(&self.scale)
                .launch(self.grid)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::contracts::view;
    use super::*;
    use crate::backend::gpu::DevicePtr;
    use anyhow::Context;

    // 2026-10-28: three times max(FP64, repeat, shape, sm86/sm89 reference spread).
    const GATE_LIMIT: f64 = 5.408762987491045e-7;
    const OUTPUT_LIMIT: f64 = 0.02343447780376806;

    #[derive(serde::Deserialize)]
    struct Cell {
        rows: usize,
        seed: u32,
        x: Vec<u8>,
        kv: Vec<u8>,
        q_weight: Vec<u8>,
        k_weight: Vec<u8>,
        mask: Vec<u8>,
        output: Vec<u8>,
        gates: Vec<u8>,
    }
    #[derive(serde::Deserialize)]
    struct Fixture {
        reference_only: bool,
        cells: Vec<Cell>,
    }

    fn bf16_values(bytes: &[u8]) -> Result<Vec<bf16>> {
        ensure!(bytes.len().is_multiple_of(2), "BF16 fixture alignment");
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&v| bf16::from_bits(u16::from_le_bytes(v)))
            .collect())
    }
    fn tensor<T: Copy, const R: usize>(ptr: u64, shape: [u32; R]) -> Result<Tensor<T, R>> {
        let (stride, count) = dense_layout(shape)?;
        unsafe { Tensor::new(ptr, shape, stride, count * std::mem::size_of::<T>() as u64) }
    }
    #[test]
    fn gated_residual_stream_bounds() -> Result<()> {
        let v = GatedResidualViews {
            input: tensor(0x100000, [5, 4, 5120])?,
            projection: tensor(0x200000, [5, 25600])?,
            q_weight: tensor(0x300000, [4, 5120])?,
            k_weight: tensor(0x400000, [4, 5120])?,
            mask: tensor(0x500000, [5])?,
            output: tensor(0x600000, [5, 4, 5120])?,
            gates: tensor(0x700000, [5, 4])?,
            sequence: SeqRef { ptr: 0x800000 },
        };
        assert_eq!(geometry(v)?, ([5, 4, 5120], 20));
        assert!(
            geometry(GatedResidualViews {
                projection: tensor(0x200000, [5, 20480])?,
                ..v
            })
            .is_err()
        );
        assert!(
            geometry(GatedResidualViews {
                output: v.input,
                ..v
            })
            .is_err()
        );
        assert!(
            geometry(GatedResidualViews {
                q_weight: tensor(0x300000, [1, 20480])?,
                ..v
            })
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn gated_residual_physical_half_words() {
        let gate = 1.0f32 / (1.0 + (-0.001f32).exp());
        let unit = half::f16::ONE.to_bits();
        let wrong = bf16::from_bits(unit).to_f32();
        assert_eq!(half::f16::from_f32(1.0 + gate).to_bits(), 0x3e00);
        assert_eq!(bf16::from_f32(wrong + gate * wrong).to_bits(), 0x3c40);
        assert!((65504.0 + gate * 65504.0).is_finite());
        assert!((65504.0 + gate * 65504.0) > 65504.0);
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA lease"]
    fn gated_residual_storage_gpu() -> Result<()> {
        use cudarc::driver::sys::CUresult;
        use safetensors::Dtype;
        ensure!(
            std::env::var("FF_Q38_GPU_WINDOW").as_deref() == Ok("granted"),
            "GPU window required"
        );
        let device = crate::backend::cuda::Device::new(0)?;
        let s = &device.stream;
        let fp16 = device.info.arch.fp16_stored_half();
        let overflow = std::env::var_os("FF_GATED_RESIDUAL_OVERFLOW_CHILD").is_some();
        ensure!(!overflow || fp16, "overflow control needs physical FP16");
        let one = bf16::ONE;
        let weight = s.clone_htod(&vec![bf16::from_f32(1.0 / 64.0); 4 * 5120])?;
        let kw = s.clone_htod(&vec![one; 4 * 5120])?;
        let mask = s.clone_htod(&[1u8, 0, 1, 1])?;
        let meta = s.clone_htod(&[0i32, 3, 3, 4, 1, 0, 0, 0])?;
        let stop = bf16::from_bits(0x51a5);
        let mut baseline_gates = None;
        for dtype in [Dtype::BF16, Dtype::F16] {
            if (dtype == Dtype::F16 && !fp16) || (dtype == Dtype::BF16 && overflow) {
                continue;
            }
            let encode = |x: f32| {
                if dtype == Dtype::F16 {
                    bf16::from_bits(half::f16::from_f32(x).to_bits())
                } else {
                    bf16::from_f32(x)
                }
            };
            let unit = encode(if overflow { 65504.0 } else { 1.0 });
            let h = s.clone_htod(&vec![unit; 4 * 20480])?;
            let mut projection = vec![encode(0.0); 4 * 25600];
            for (row, kv) in projection.as_chunks_mut::<25600>().0.iter_mut().enumerate() {
                if row == 2 {
                    kv[..20480].fill(encode(1.0));
                }
                kv[20480..].fill(unit);
            }
            let kv = s.clone_htod(&projection)?;
            let out = s.clone_htod(&vec![stop; 4 * 20480 + 16])?;
            let gates = s.clone_htod(&[12345.0f32; 20])?;
            let plan = GatedResidualPlan::with_activation_dtype(
                &device.ctx,
                GatedResidualViews {
                    input: view(&h, s, 0, [4, 4, 5120], [20480, 5120, 1])?,
                    projection: view(&kv, s, 0, [4, 25600], [25600, 1])?,
                    q_weight: view(&weight, s, 0, [4, 5120], [5120, 1])?,
                    k_weight: view(&kw, s, 0, [4, 5120], [5120, 1])?,
                    mask: view(&mask, s, 0, [4], [1])?,
                    output: view(&out, s, 0, [4, 4, 5120], [20480, 5120, 1])?,
                    gates: view(&gates, s, 0, [4, 4], [4, 1])?,
                    sequence: SeqRef {
                        ptr: meta.device_ptr(s).0,
                    },
                },
                1e-6,
                1e-6,
                dtype,
            )?;
            s.synchronize()?;
            plan.run(s)?;
            if overflow {
                let error = s
                    .synchronize()
                    .expect_err("finite FP16 store overflow escaped");
                ensure!(
                    matches!(
                        error.0,
                        CUresult::CUDA_ERROR_ILLEGAL_INSTRUCTION
                            | CUresult::CUDA_ERROR_LAUNCH_FAILED
                    ),
                    "unexpected CUDA error {error:?}"
                );
                std::process::exit(83);
            }
            let eager = (s.clone_dtoh(&out)?, s.clone_dtoh(&gates)?);
            let graph = crate::backend::cuda::moe::testing::capture(s, || plan.run(s))?;
            graph.launch()?;
            let words = s.clone_dtoh(&out)?;
            let g = s.clone_dtoh(&gates)?;
            assert_eq!(eager, (words.clone(), g.clone()));
            for row in 0..3 {
                for copy in 0..4 {
                    let at = row * 20480 + copy * 5120;
                    let expected = if row == 1 {
                        unit
                    } else {
                        encode(1.0 + g[4 * row + copy])
                    };
                    assert!(
                        words[at..at + 5120]
                            .iter()
                            .all(|x| x.to_bits() == expected.to_bits())
                    );
                }
            }
            assert_eq!(words[0].to_bits(), encode(1.5).to_bits());
            assert!(g[8].is_finite() && g[8] > g[0]);
            assert!(g[4..8].iter().all(|&x| x == 0.0));
            assert!(g[12..].iter().all(|&x| x == 12345.0));
            assert!(words[3 * 20480..].iter().all(|&x| x == stop));
            if let Some(reference) = &baseline_gates {
                assert_eq!(&g, reference);
            } else {
                baseline_gates = Some(g);
            }
        }
        if fp16 {
            let child = std::process::Command::new(std::env::current_exe()?)
                .args([
                    "backend::cuda::gated_residual::tests::gated_residual_storage_gpu",
                    "--exact",
                    "--ignored",
                    "--test-threads=1",
                ])
                .env("FF_GATED_RESIDUAL_OVERFLOW_CHILD", "1")
                .status()?;
            assert_eq!(child.code(), Some(83), "checked FP16 store overflow");
        }
        Ok(())
    }

    fn gate_cell(ctx: &Arc<CudaContext>, cell: &Cell, graph: bool) -> Result<bool> {
        let stream = ctx.new_stream()?;
        let rows = cell.rows;
        let host = bf16_values(&cell.x)?;
        let expected = bf16_values(&cell.output)?;
        ensure!(
            host.len() == rows * 20480
                && expected.len() == host.len()
                && cell.mask.len() == rows
                && cell.gates.len() == rows * 16,
            "gated residual reference extent"
        );
        let reference_gates: Vec<_> = cell
            .gates
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&v| f32::from_le_bytes(v))
            .collect();
        let input = stream.clone_htod(&host)?;
        let projected = stream.clone_htod(&bf16_values(&cell.kv)?)?;
        let mut qw_host = bf16_values(&cell.q_weight)?;
        let mut qw = stream.clone_htod(&qw_host)?;
        let kw = stream.clone_htod(&bf16_values(&cell.k_weight)?)?;
        let mask = stream.clone_htod(&cell.mask)?;
        let sentinel = bf16::from_bits(0x42f7);
        let mut output = stream.clone_htod(&vec![sentinel; host.len() + 16])?;
        let mut gates = stream.clone_htod(&vec![12345.0f32; rows * 4 + 16])?;
        let mut metadata =
            stream.clone_htod(&[0, rows as i32, rows as i32, rows as i32, 1, 0, 0, 0])?;
        let ptr = metadata.device_ptr(&stream).0;
        let views = GatedResidualViews {
            input: view(&input, &stream, 0, [rows as u32, 4, 5120], [20480, 5120, 1])?,
            projection: view(&projected, &stream, 0, [rows as u32, 25600], [25600, 1])?,
            q_weight: view(&qw, &stream, 0, [4, 5120], [5120, 1])?,
            k_weight: view(&kw, &stream, 0, [4, 5120], [5120, 1])?,
            mask: view(&mask, &stream, 0, [rows as u32], [1])?,
            output: view(
                &output,
                &stream,
                0,
                [rows as u32, 4, 5120],
                [20480, 5120, 1],
            )?,
            gates: view(&gates, &stream, 0, [rows as u32, 4], [4, 1])?,
            sequence: SeqRef { ptr },
        };
        let plan = GatedResidualPlan::new(ctx, views, 1e-20, 1e-6)?;
        plan.run(&stream)?;
        let eager = (stream.clone_dtoh(&output)?, stream.clone_dtoh(&gates)?);
        let captured = if graph {
            Some(crate::backend::cuda::moe::testing::capture(
                &stream,
                || {
                    plan.run(&stream)?;
                    Ok(())
                },
            )?)
        } else {
            None
        };
        let execute = || -> Result<()> {
            if let Some(g) = &captured {
                g.launch()?;
            } else {
                plan.run(&stream)?;
            }
            Ok(())
        };
        let mut first: Option<(Vec<bf16>, Vec<f32>)> = None;
        for live in [rows, 1] {
            stream.memcpy_htod(
                &[0, live as i32, live as i32, rows as i32, 1, 0, 0, 0],
                &mut metadata,
            )?;
            stream.memcpy_htod(&vec![sentinel; host.len() + 16], &mut output)?;
            stream.memcpy_htod(&vec![12345.0f32; rows * 4 + 16], &mut gates)?;
            execute()?;
            let actual = stream.clone_dtoh(&output)?;
            let gate = stream.clone_dtoh(&gates)?;
            ensure!(
                actual[..live * 20480] == eager.0[..live * 20480]
                    && gate[..live * 4] == eager.1[..live * 4],
                "gated residual eager/graph bits DEFECT"
            );
            let (gate_error, _) = crate::verify::max_abs_rmse(
                "gated_residual.gate",
                &gate[..live * 4],
                &reference_gates[..live * 4],
            )?;
            let (output_error, _) = crate::verify::max_abs_rmse(
                "gated_residual.output",
                &actual[..live * 20480],
                &expected[..live * 20480],
            )?;
            ensure!(
                gate_error <= GATE_LIMIT && output_error <= OUTPUT_LIMIT,
                "gated residual DEFECT rows={rows} seed={} graph={graph} live={live} gate={gate_error} output={output_error}",
                cell.seed
            );
            for row in 0..live {
                if cell.mask[row] == 0 {
                    ensure!(
                        actual[row * 20480..(row + 1) * 20480]
                            == host[row * 20480..(row + 1) * 20480]
                            && gate[row * 4..(row + 1) * 4].iter().all(|&v| v == 0.0),
                        "masked residual DEFECT"
                    );
                }
            }
            ensure!(
                actual[live * 20480..].iter().all(|&v| v == sentinel)
                    && gate[live * 4..].iter().all(|&v| v == 12345.0),
                "gated residual live guard DEFECT"
            );
            if let Some((a, g)) = &first {
                ensure!(
                    actual[..20480] == a[..] && gate[..4] == g[..],
                    "gated residual live replay bits DEFECT"
                );
            } else {
                first = Some((actual[..20480].to_vec(), gate[..4].to_vec()));
            }
            println!(
                "GATED_RESIDUAL rows={rows} seed={} graph={graph} live={live} gate_max={gate_error} output_max={output_error}",
                cell.seed
            );
        }
        let control = rows == 1 && !graph;
        if control {
            qw_host.rotate_left(5120);
            stream.memcpy_htod(&qw_host, &mut qw)?;
            execute()?;
            ensure!(
                stream.clone_dtoh(&gates)?[..4]
                    .iter()
                    .zip(&reference_gates)
                    .any(|(&a, &b)| f64::from((a - b).abs()) > GATE_LIMIT),
                "wrong-copy weight control escaped"
            );
        }
        Ok(control)
    }

    #[test]
    #[ignore = "requires GPU lease and D1_F1_GATE_REFERENCE model-definition fixture"]
    fn normalized_gate_residual_gpu() -> Result<()> {
        let path =
            std::env::var("D1_F1_GATE_REFERENCE").context("D1_F1_GATE_REFERENCE required")?;
        let fixture: Fixture = serde_json::from_slice(&std::fs::read(path)?)?;
        ensure!(
            fixture.reference_only && fixture.cells.len() == 8,
            "gated residual frozen reference matrix"
        );
        let ctx = CudaContext::new(0)?;
        let mut controls = 0;
        for cell in &fixture.cells {
            for graph in [false, true] {
                controls += usize::from(gate_cell(&ctx, cell, graph)?);
            }
        }
        ensure!(controls == 2, "gated residual control coverage");
        println!(
            "PASS NORMALIZED_GATE_RESIDUAL cases=16 masks_exact=true live_graph_bits=0 guards=true wrong_copy_controls=2 gate_limit={GATE_LIMIT} output_limit={OUTPUT_LIMIT}"
        );
        Ok(())
    }
}
