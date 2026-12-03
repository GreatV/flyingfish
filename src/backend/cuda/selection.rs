use super::{
    contracts::{Tensor, TensorMut, no_overlap},
    cubin,
};
use crate::backend::gpu::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use anyhow::{Result, ensure};
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub struct DsaTopKInput {
    pub(crate) scores: Tensor<f32, 2>,
    pub(crate) ids: Tensor<i32, 2>,
}
#[derive(Debug)]
pub struct DsaTopKOutput {
    pub(crate) scores: TensorMut<f32, 2>,
    pub(crate) ids: TensorMut<i32, 2>,
    pub(crate) margins: TensorMut<f32, 1>,
}
pub struct DsaSelectionPlan {
    rows: u32,
    candidates: u32,
    keep: u32,
    kernel: CudaFunction,
    grid: LaunchConfig,
}

impl DsaSelectionPlan {
    pub fn new(ctx: &Arc<CudaContext>, rows: u32, candidates: u32, keep: u32) -> Result<Self> {
        ensure!(
            rows > 0
                && rows <= i32::MAX as u32
                && candidates > 0
                && candidates <= i32::MAX as u32
                && keep > 0
                && keep <= 2048,
            "bounded selection extents"
        );
        let module = cubin::module(ctx, "topk")?;
        Ok(Self {
            rows,
            candidates,
            keep,
            kernel: module.load_function(if keep <= 512 {
                "dsa_bounded_topk512"
            } else {
                "dsa_bounded_topk2048"
            })?,
            grid: LaunchConfig {
                grid_dim: (rows, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            },
        })
    }
    pub fn select_scores(
        &self,
        input: &DsaTopKInput,
        output: &DsaTopKOutput,
        stream: &Arc<CudaStream>,
    ) -> Result<()> {
        input.scores.validate()?;
        input.ids.validate()?;
        output.scores.read().validate()?;
        output.ids.read().validate()?;
        output.margins.read().validate()?;
        let candidates = self.candidates;
        let keep = self.keep;
        ensure!(
            input.scores.shape == [self.rows, candidates]
                && input.scores.stride == [u64::from(candidates), 1]
                && input.ids.shape == input.scores.shape
                && input.ids.stride == input.scores.stride,
            "DSA candidates must be contiguous [rows,candidates]"
        );
        ensure!(
            output.scores.read().shape == [self.rows, keep]
                && output.scores.read().stride == [u64::from(keep), 1]
                && output.ids.read().shape == output.scores.read().shape
                && output.ids.read().stride == output.scores.read().stride
                && output.margins.read().shape == [self.rows]
                && output.margins.read().stride == [1],
            "DSA selection output geometry"
        );
        no_overlap(
            &input.scores,
            &output.scores.read(),
            "DSA scores",
            "DSA selected scores",
        )?;
        no_overlap(
            &input.ids,
            &output.ids.read(),
            "DSA IDs",
            "DSA selected IDs",
        )?;
        no_overlap(&input.scores, &output.ids.read(), "scores", "selected IDs")?;
        no_overlap(&input.scores, &output.margins.read(), "scores", "margins")?;
        no_overlap(&input.ids, &output.scores.read(), "IDs", "selected scores")?;
        no_overlap(&input.ids, &output.margins.read(), "IDs", "margins")?;
        no_overlap(
            &output.scores.read(),
            &output.ids.read(),
            "selected scores",
            "selected IDs",
        )?;
        no_overlap(
            &output.scores.read(),
            &output.margins.read(),
            "selected scores",
            "margins",
        )?;
        no_overlap(
            &output.ids.read(),
            &output.margins.read(),
            "selected IDs",
            "margins",
        )?;
        let candidates = candidates as i32;
        let keep = keep as i32;
        unsafe {
            stream
                .launch_builder(&self.kernel)
                .arg(&input.scores.ptr)
                .arg(&input.ids.ptr)
                .arg(&candidates)
                .arg(&keep)
                .arg(&output.ids.0.ptr)
                .arg(&output.scores.0.ptr)
                .arg(&output.margins.0.ptr)
                .launch(self.grid)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cuda::moe::testing;

    #[test]
    #[ignore = "admitted GPU selection and scalar heap comparison"]
    fn warp_tiles_match_scalar_heap_gpu() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let scalar = cubin::module(&ctx, "dsa")?;
        for (columns, keep) in [
            (31, 33),
            (32, 7),
            (33, 1),
            (511, 512),
            (513, 512),
            (2051, 2048),
            (16384, 512),
        ] {
            let mut scores = Vec::new();
            let mut ids = Vec::new();
            for row in 0..3 {
                for col in 0..columns {
                    let score = match row {
                        0 if col % 13 == 0 => f32::NEG_INFINITY,
                        0 => ((col * 29 + 7) % 37) as f32,
                        1 if col % 2 == 0 => -0.0,
                        _ => 0.0,
                    };
                    scores.push(score);
                    ids.push(if row == 2 {
                        -1
                    } else {
                        ((columns - 1 - col) % 53) as i32
                    });
                }
            }
            let scores = stream.clone_htod(&scores)?;
            let ids = stream.clone_htod(&ids)?;
            let input = DsaTopKInput {
                scores: testing::dense(&scores, &stream, 3, columns)?,
                ids: testing::dense(&ids, &stream, 3, columns)?,
            };
            let candidate = DsaSelectionPlan::new(&ctx, 3, columns, keep)?;
            let mut reference = DsaSelectionPlan::new(&ctx, 3, columns, keep)?;
            reference.kernel = scalar.load_function(if keep <= 512 {
                "dsa_bounded_topk512"
            } else {
                "dsa_bounded_topk2048"
            })?;
            let size = 3 * keep as usize;
            let run = |plan: &DsaSelectionPlan, graph: bool, guard: i32| -> Result<_> {
                let selected = stream.clone_htod(&vec![guard; size + 4])?;
                let values = stream.clone_htod(&vec![guard as f32; size + 4])?;
                let margins = stream.clone_htod(&[guard as f32; 7])?;
                let output = DsaTopKOutput {
                    scores: testing::dense_mut(&values, &stream, 3, keep)?,
                    ids: testing::dense_mut(&selected, &stream, 3, keep)?,
                    margins: testing::mut_view(&margins, &stream, [3], [1])?,
                };
                if graph {
                    testing::capture(&stream, || plan.select_scores(&input, &output, &stream))?
                        .launch()?;
                } else {
                    plan.select_scores(&input, &output, &stream)?;
                }
                let ids = stream.clone_dtoh(&selected)?;
                let values = stream.clone_dtoh(&values)?;
                let margins = stream.clone_dtoh(&margins)?;
                assert_eq!(ids[size..], [guard; 4]);
                assert_eq!(values[size..], [guard as f32; 4]);
                assert_eq!(margins[3..], [guard as f32; 4]);
                Ok((
                    ids[..size].to_vec(),
                    values[..size]
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    margins[..3].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ))
            };
            let expected = run(&reference, false, -701)?;
            assert_eq!(expected.0[keep as usize], 0);
            assert_eq!(expected.0[2 * keep as usize], -1);
            for graph in [false, true] {
                assert_eq!(
                    run(&candidate, graph, -997)?,
                    expected,
                    "columns={columns} keep={keep} graph={graph}"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "admitted CUDA, isolated invalid selection lanes"]
    fn warp_tiles_reject_invalid_lanes_gpu() -> Result<()> {
        use cudarc::driver::sys::CUresult;
        use std::io::Write;
        let Ok(case) = std::env::var("FF_TOPK_INVALID_LANE") else {
            for case in ["nan", "infinity", "id"] {
                let child = std::process::Command::new(std::env::current_exe()?)
                    .args([
                        "backend::cuda::selection::tests::warp_tiles_reject_invalid_lanes_gpu",
                        "--exact",
                        "--include-ignored",
                        "--nocapture",
                    ])
                    .env("FF_TOPK_INVALID_LANE", case)
                    .output()?;
                ensure!(
                    child.status.success()
                        && String::from_utf8_lossy(&child.stdout).contains("INVALID_LANE_REJECTED"),
                    "invalid selection {case}: {child:?}"
                );
            }
            return Ok(());
        };
        let ctx = CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let mut scores = [1.0; 65];
        let mut ids = [0i32; 65];
        ids[63] = -1;
        match case.as_str() {
            "nan" => scores[63] = f32::NAN,
            "infinity" => scores[63] = f32::INFINITY,
            "id" => ids[63] = -2,
            _ => anyhow::bail!("unknown invalid lane"),
        }
        let scores = stream.clone_htod(&scores)?;
        let ids = stream.clone_htod(&ids)?;
        let values = stream.alloc_zeros::<f32>(1)?;
        let selected = stream.alloc_zeros::<i32>(1)?;
        let margins = stream.alloc_zeros::<f32>(1)?;
        DsaSelectionPlan::new(&ctx, 1, 65, 1)?.select_scores(
            &DsaTopKInput {
                scores: testing::dense(&scores, &stream, 1, 65)?,
                ids: testing::dense(&ids, &stream, 1, 65)?,
            },
            &DsaTopKOutput {
                scores: testing::dense_mut(&values, &stream, 1, 1)?,
                ids: testing::dense_mut(&selected, &stream, 1, 1)?,
                margins: testing::mut_view(&margins, &stream, [1], [1])?,
            },
            &stream,
        )?;
        let err = stream
            .synchronize()
            .expect_err("invalid candidate accepted");
        ensure!(
            matches!(
                err.0,
                CUresult::CUDA_ERROR_ILLEGAL_INSTRUCTION | CUresult::CUDA_ERROR_LAUNCH_FAILED
            ),
            "unrelated selection error {err:?}"
        );
        println!("INVALID_LANE_REJECTED");
        std::io::stdout().flush()?;
        std::process::exit(0)
    }
}
