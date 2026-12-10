use super::super::super::engine::contracts::SeqRef;
use super::super::super::engine::contracts::Tensor;
use super::super::super::engine::contracts::TensorMut;
use super::super::super::engine::contracts::dense_layout;
use super::super::super::engine::contracts::spans_disjoint;
use super::super::super::engine::cubin;
use super::super::super::ops::attention::dsa_selection::DsaSelectionPlan;
use super::super::super::ops::attention::dsa_selection::DsaTopKInput;
use super::super::super::ops::attention::dsa_selection::DsaTopKOutput;
use crate::backend::gpu::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use crate::backend::setup::DeviceArchitecture;
use anyhow::{Result, ensure};
use half::bf16;
use std::sync::Arc;

#[derive(Clone, Copy)]
pub struct IndexScoreViews {
    pub query: Tensor<u8, 3>,
    pub query_scales: Tensor<u8, 3>,
    pub keys: Tensor<u8, 2>,
    pub key_scales: Tensor<u8, 2>,
    pub weights: Tensor<bf16, 2>,
    pub committed: Tensor<u32, 1>,
    pub scores: Tensor<f32, 2>,
    pub positions: Tensor<i32, 2>,
    pub sequence: SeqRef,
    pub candidates: Option<Tensor<i32, 2>>,
}

fn dense<T: Copy, const R: usize>(v: Tensor<T, R>) -> Result<(u64, u64)> {
    v.validate()?;
    ensure!(
        v.stride == dense_layout(v.shape)?.0,
        "index score views must be dense"
    );
    Ok((v.ptr, v.span_bytes))
}

fn geometry(v: IndexScoreViews, ratio: u32) -> Result<([i32; 4], u32)> {
    ensure!(matches!(ratio, 1 | 2), "index score compression ratio");
    v.sequence.validate()?;
    let mut spans = [
        dense(v.query)?,
        dense(v.query_scales)?,
        dense(v.keys)?,
        dense(v.key_scales)?,
        dense(v.weights)?,
        dense(v.committed)?,
        dense(v.scores)?,
        dense(v.positions)?,
        (v.sequence.ptr, 32),
        (0, 0),
    ];
    let mut span_count = 9usize;
    let [rows, heads, packed] = v.query.shape;
    let capacity = v.keys.shape[0];
    ensure!(
        packed == 64
            && v.keys.shape[1] == 64
            && heads <= (i32::MAX - 7) as u32
            && rows <= i32::MAX as u32
            && capacity <= (i32::MAX - 3) as u32
            && u64::from(rows)
                .checked_mul(u64::from(heads))
                .and_then(|n| n.checked_mul(64))
                .is_some_and(|n| n <= i64::MAX as u64),
        "index score requires stored D128 E2M1 geometry"
    );
    ensure!(
        v.query_scales.shape == [rows, heads, 4] && v.key_scales.shape == [capacity, 4],
        "index E8M0 scale geometry"
    );
    ensure!(
        v.weights.shape == [rows, heads] && v.committed.shape == [1],
        "index weight/count geometry"
    );
    let columns = if let Some(candidates) = v.candidates {
        spans[span_count] = dense(candidates)?;
        span_count += 1;
        ensure!(
            candidates.shape == [rows, 2048],
            "index candidate-block geometry"
        );
        16384
    } else {
        capacity
    };
    ensure!(
        v.scores.shape == [rows, columns] && v.positions.shape == [rows, columns],
        "index score/output geometry"
    );
    let active = &spans[..span_count];
    for (index, &(ptr, bytes)) in active.iter().enumerate() {
        for &(other, count) in &active[index + 1..] {
            ensure!(
                spans_disjoint(ptr, bytes, other, count)?,
                "index score views overlap"
            );
        }
    }
    let blocks = u64::from(rows) * u64::from(columns.div_ceil(4));
    ensure!(blocks <= i32::MAX as u64, "index score grid extent");
    Ok((
        [rows as i32, heads as i32, capacity as i32, columns as i32],
        blocks as u32,
    ))
}

fn check_launch_bounds(grid_x: u32, max_grid_x: u32, block_x: u32, max_threads: u32) -> Result<()> {
    ensure!(
        grid_x > 0 && grid_x <= max_grid_x,
        "index score grid_x={grid_x} outside device limit 1..={max_grid_x}"
    );
    ensure!(
        block_x > 0 && block_x <= max_threads,
        "index score block_x={block_x} outside kernel limit 1..={max_threads}"
    );
    Ok(())
}

fn check_launch_config(
    ctx: &Arc<CudaContext>,
    function: &CudaFunction,
    grid_x: u32,
    block_x: u32,
) -> Result<()> {
    let max_grid_x = super::super::super::max_grid_dim(ctx)?[0];
    #[cfg(feature = "cuda")]
    let raw_threads = function.get_attribute(
        cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
    )?;
    #[cfg(feature = "rocm")]
    let raw_threads = function.max_threads_per_block()?;
    let max_threads = u32::try_from(raw_threads)?;
    check_launch_bounds(grid_x, max_grid_x, block_x, max_threads)
}

fn order_geometry(input: Tensor<i32, 2>, output: Tensor<i32, 2>) -> Result<u32> {
    dense(input)?;
    dense(output)?;
    ensure!(
        input.shape == output.shape && input.shape[1] == 512 && input.shape[0] <= i32::MAX as u32,
        "index position order geometry"
    );
    ensure!(
        spans_disjoint(input.ptr, input.span_bytes, output.ptr, output.span_bytes)?,
        "index position order overlap"
    );
    Ok(input.shape[0])
}

#[cfg(feature = "cuda")]
fn tensor_grid(rows: u32, columns: u32, candidates: bool) -> Result<u32> {
    let row_groups = if candidates { rows } else { rows.div_ceil(8) };
    let grid = u64::from(row_groups) * u64::from(columns.div_ceil(64));
    ensure!(
        grid > 0 && grid <= i32::MAX as u64,
        "index tensor grid extent"
    );
    Ok(grid as u32)
}

#[cfg(any(test, feature = "cuda"))]
pub(crate) fn tensor_selected(arch: &DeviceArchitecture, sm_count: u32, grid: u32) -> bool {
    matches!(arch, DeviceArchitecture::Cuda(sm) if *sm == 75 || (80..=90).contains(sm) || *sm == 121)
        && grid >= sm_count.saturating_mul(4)
}

pub(crate) fn score_symbol(
    arch: &DeviceArchitecture,
    tensor: bool,
    candidates: bool,
) -> &'static str {
    if !tensor {
        if candidates {
            "index_score_fp4_128_candidates"
        } else {
            "index_score_fp4_128"
        }
    } else if arch.is_sm75() {
        if candidates {
            "index_score_fp4_128_candidates_tensor_fp16"
        } else {
            "index_score_fp4_128_tensor_fp16"
        }
    } else if candidates {
        "index_score_fp4_128_candidates_tensor_bf16"
    } else {
        "index_score_fp4_128_tensor_bf16"
    }
}

fn score_launch(
    ctx: &Arc<CudaContext>,
    views: IndexScoreViews,
    shape: [i32; 4],
    simt_grid: u32,
) -> Result<(CudaFunction, LaunchConfig)> {
    let candidates = views.candidates.is_some();
    #[cfg(feature = "cuda")]
    let arch = DeviceArchitecture::Cuda(cubin::capability(ctx)?);
    #[cfg(feature = "rocm")]
    let arch = DeviceArchitecture::Hip(ctx.architecture().to_owned());
    #[cfg(feature = "cuda")]
    let (tensor, grid) = {
        let rows = shape[0] as u32;
        let columns = shape[3] as u32;
        let sm_count = u32::try_from(ctx.attribute(
            cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
        )?)?;
        ensure!(sm_count > 0, "index score SM count is zero");
        let tensor_grid = tensor_grid(rows, columns, candidates)?;
        let tensor = tensor_selected(&arch, sm_count, tensor_grid);
        (tensor, if tensor { tensor_grid } else { simt_grid })
    };
    #[cfg(feature = "rocm")]
    let (tensor, grid) = {
        let _ = shape;
        (false, simt_grid)
    };
    let function = score_symbol(&arch, tensor, candidates);
    let kernel = cubin::module(ctx, "index_score")?.load_function(function)?;
    check_launch_config(ctx, &kernel, grid, 128)?;
    Ok((
        kernel,
        LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        },
    ))
}

/// Native E2M1/E8M0 scoring; raw BF16 head weights are scaled at the model boundary.
pub struct IndexScorePlan {
    kernel: CudaFunction,
    views: IndexScoreViews,
    shape: [i32; 4],
    ratio: i32,
    weight_scale: f32,
    grid: LaunchConfig,
}

impl IndexScorePlan {
    pub fn new(ctx: &Arc<CudaContext>, views: IndexScoreViews, ratio: u32) -> Result<Self> {
        let (shape, blocks) = geometry(views, ratio)?;
        let (kernel, grid) = score_launch(ctx, views, shape, blocks)?;
        Ok(Self {
            kernel,
            views,
            shape,
            ratio: ratio as i32,
            weight_scale: (128.0f64 * f64::from(shape[1])).sqrt().recip() as f32,
            grid,
        })
    }

    pub fn run(&self, stream: &Arc<CudaStream>) -> Result<()> {
        let v = self.views;
        let candidates = v.candidates.map_or(0, |v| v.ptr);
        unsafe {
            stream
                .launch_builder(&self.kernel)
                .arg(&v.query.ptr)
                .arg(&v.query_scales.ptr)
                .arg(&v.keys.ptr)
                .arg(&v.key_scales.ptr)
                .arg(&v.weights.ptr)
                .arg(&v.sequence.ptr)
                .arg(&v.committed.ptr)
                .arg(&candidates)
                .arg(&v.scores.ptr)
                .arg(&v.positions.ptr)
                .arg(&self.shape[0])
                .arg(&self.shape[1])
                .arg(&self.shape[2])
                .arg(&self.shape[3])
                .arg(&self.ratio)
                .arg(&self.weight_scale)
                .launch(self.grid)?;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub struct IndexCandidatesViews {
    pub scores: Tensor<f32, 2>,
    pub block_scores: Tensor<f32, 2>,
    pub block_ids: Tensor<i32, 2>,
    pub selected_scores: Tensor<f32, 2>,
    pub selected_ids: Tensor<i32, 2>,
    pub margins: Tensor<f32, 1>,
    pub candidates: Tensor<i32, 2>,
    pub sequence: SeqRef,
}

fn candidate_geometry(v: IndexCandidatesViews, ratio: u32) -> Result<([i32; 2], [u32; 2])> {
    ensure!(matches!(ratio, 1 | 2), "candidate compression ratio");
    v.sequence.validate()?;
    let spans = [
        dense(v.scores)?,
        dense(v.block_scores)?,
        dense(v.block_ids)?,
        dense(v.selected_scores)?,
        dense(v.selected_ids)?,
        dense(v.margins)?,
        dense(v.candidates)?,
        (v.sequence.ptr, 32),
    ];
    let [rows, capacity] = v.scores.shape;
    ensure!(
        rows <= i32::MAX as u32 && capacity <= (i32::MAX - 7) as u32,
        "candidate kernel extent"
    );
    let blocks = capacity.div_ceil(8);
    ensure!(
        v.block_scores.shape == [rows, blocks] && v.block_ids.shape == [rows, blocks],
        "candidate block geometry"
    );
    ensure!(
        v.selected_scores.shape == [rows, 2047]
            && v.selected_ids.shape == [rows, 2047]
            && v.margins.shape == [rows]
            && v.candidates.shape == [rows, 2048],
        "candidate selection geometry"
    );
    for (index, &(ptr, bytes)) in spans.iter().enumerate() {
        for &(other, count) in &spans[index + 1..] {
            ensure!(
                spans_disjoint(ptr, bytes, other, count)?,
                "candidate views overlap"
            );
        }
    }
    let grid = [
        (u64::from(rows) * u64::from(blocks)).div_ceil(256),
        u64::from(rows) * 8,
    ];
    ensure!(
        grid.iter().all(|&v| v <= i32::MAX as u64),
        "candidate launch extent"
    );
    Ok(([rows as i32, capacity as i32], grid.map(|v| v as u32)))
}

/// The shared selector keeps 2047 older blocks; the newest visible block is mandatory.
pub struct IndexCandidatesPlan {
    prepare: CudaFunction,
    publish: CudaFunction,
    selector: DsaSelectionPlan,
    views: IndexCandidatesViews,
    shape: [i32; 2],
    ratio: i32,
    grids: [LaunchConfig; 2],
}

impl IndexCandidatesPlan {
    pub fn new(ctx: &Arc<CudaContext>, views: IndexCandidatesViews, ratio: u32) -> Result<Self> {
        let (shape, grids) = candidate_geometry(views, ratio)?;
        let module = cubin::module(ctx, "index_score")?;
        let prepare = module.load_function("index_block_scores")?;
        let publish = module.load_function("index_block_publish")?;
        check_launch_config(ctx, &prepare, grids[0], 256)?;
        check_launch_config(ctx, &publish, grids[1], 256)?;
        Ok(Self {
            prepare,
            publish,
            selector: DsaSelectionPlan::new(
                ctx,
                shape[0] as u32,
                (shape[1] as u32).div_ceil(8),
                2047,
            )?,
            views,
            shape,
            ratio: ratio as i32,
            grids: grids.map(|x| LaunchConfig {
                grid_dim: (x, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            }),
        })
    }

    pub fn run(&self, stream: &Arc<CudaStream>) -> Result<()> {
        let v = self.views;
        unsafe {
            stream
                .launch_builder(&self.prepare)
                .arg(&v.scores.ptr)
                .arg(&v.block_scores.ptr)
                .arg(&v.block_ids.ptr)
                .arg(&v.sequence.ptr)
                .arg(&self.shape[0])
                .arg(&self.shape[1])
                .arg(&self.ratio)
                .launch(self.grids[0])?;
        }
        self.selector.select_scores(
            &DsaTopKInput {
                scores: v.block_scores,
                ids: v.block_ids,
            },
            &DsaTopKOutput {
                scores: TensorMut(v.selected_scores),
                ids: TensorMut(v.selected_ids),
                margins: TensorMut(v.margins),
            },
            stream,
        )?;
        unsafe {
            stream
                .launch_builder(&self.publish)
                .arg(&v.selected_ids.ptr)
                .arg(&v.candidates.ptr)
                .arg(&v.sequence.ptr)
                .arg(&self.shape[0])
                .arg(&self.ratio)
                .launch(self.grids[1])?;
        }
        Ok(())
    }
}

pub struct IndexPositionOrder {
    kernel: CudaFunction,
    input: Tensor<i32, 2>,
    output: Tensor<i32, 2>,
    grid: LaunchConfig,
}

impl IndexPositionOrder {
    pub fn new(
        ctx: &Arc<CudaContext>,
        input: Tensor<i32, 2>,
        output: Tensor<i32, 2>,
    ) -> Result<Self> {
        let rows = order_geometry(input, output)?;
        let kernel = cubin::module(ctx, "index_score")?.load_function("index_position_order")?;
        check_launch_config(ctx, &kernel, rows, 256)?;
        Ok(Self {
            kernel,
            input,
            output,
            grid: LaunchConfig {
                grid_dim: (rows, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            },
        })
    }

    pub fn run(&self, stream: &Arc<CudaStream>) -> Result<()> {
        unsafe {
            stream
                .launch_builder(&self.kernel)
                .arg(&self.input.ptr)
                .arg(&self.output.ptr)
                .launch(self.grid)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
