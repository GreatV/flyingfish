//! Hopper sm_90a warp-specialized TMA + WGMMA ping-pong vision attention (HQ=16, D=72, BF16).
use crate::backend::cuda::engine::contracts::Tensor;
use crate::backend::cuda::engine::contracts::TensorMut;
use crate::backend::cuda::engine::contracts::dense_layout;
use crate::backend::cuda::engine::contracts::no_overlap;
use crate::backend::cuda::engine::cubin;
use crate::backend::cuda::engine::models::vision::binder::D;
use crate::backend::cuda::engine::models::vision::binder::HQ;
use crate::backend::cuda::tma::TensorMapElement;
use crate::backend::gpu::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use crate::backend::setup::DeviceArchitecture;
use anyhow::{Result, ensure};
use half::bf16;
use std::sync::Arc;

pub const VISION_ATTN_SM90_KERNEL: &str = "vision_attn_sm90_d72_wgmma";
pub const VISION_ATTN_SM90_SMEM_BYTES: u32 = 164_096;
const BQ: u32 = 128;
const THREADS: u32 = 384;

pub fn vision_attn_sm90_eligible(sm: u32, optin_shared_bytes: usize) -> bool {
    DeviceArchitecture::Cuda(sm)
        .hopper(optin_shared_bytes)
        .fits(VISION_ATTN_SM90_SMEM_BYTES as usize + 1024)
}

pub struct VisionAttnSm90Dispatch<'a> {
    pub q: Tensor<bf16, 3>,
    pub k: Tensor<bf16, 3>,
    pub v: Tensor<bf16, 3>,
    pub o: &'a mut TensorMut<bf16, 3>,
    pub cu_seqlens: Tensor<i32, 1>,
    pub k_bases: Tensor<i32, 1>,
    pub max_block_rows: u32,
}

pub struct VisionAttnSm90 {
    ctx: Arc<CudaContext>,
    kernel: CudaFunction,
    max_grid: [u32; 3],
}

impl VisionAttnSm90 {
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        use cudarc::driver::sys::CUfunction_attribute as F;
        let sm = cubin::capability(ctx)?;
        let optin = super::super::super::super::optin_shared_bytes(ctx)?;
        ensure!(
            vision_attn_sm90_eligible(sm, optin),
            "vision_attn_sm90 requires sm_90 and >={} B opt-in SMEM (got sm_{sm}, optin={optin})",
            VISION_ATTN_SM90_SMEM_BYTES as usize + 1024
        );
        let module = cubin::module(ctx, "vision_attn_sm90")?;
        let kernel = module.load_function(VISION_ATTN_SM90_KERNEL)?;
        let regs = kernel.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?;
        let local = kernel.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
        let static_smem =
            usize::try_from(kernel.get_attribute(F::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?)?;
        let aligned_static = static_smem.next_multiple_of(1024);
        ensure!(
            aligned_static + VISION_ATTN_SM90_SMEM_BYTES as usize <= optin,
            "vision_attn_sm90 shared memory {} exceeds optin={optin}",
            aligned_static + VISION_ATTN_SM90_SMEM_BYTES as usize
        );
        super::super::super::super::set_max_dynamic_shared_bytes(
            &kernel,
            VISION_ATTN_SM90_SMEM_BYTES,
        )?;
        let ctas = kernel.occupancy_max_active_blocks_per_multiprocessor(
            THREADS,
            VISION_ATTN_SM90_SMEM_BYTES as usize,
            None,
        )?;
        ensure!(
            kernel.max_threads_per_block()? >= THREADS as i32
                && local == 0
                && regs <= 168
                && ctas >= 1,
            "vision_attn_sm90 failed residency check: regs={regs} local={local} ctas={ctas}"
        );
        let max_grid = super::super::super::super::max_grid_dim(ctx)?;
        Ok(Self {
            ctx: ctx.clone(),
            kernel,
            max_grid,
        })
    }

    pub fn run(&self, stream: &Arc<CudaStream>, input: VisionAttnSm90Dispatch<'_>) -> Result<()> {
        ensure!(
            Arc::ptr_eq(stream.context(), &self.ctx),
            "vision_attn_sm90 stream context mismatch"
        );
        input.q.validate()?;
        input.k.validate()?;
        input.v.validate()?;
        input.cu_seqlens.validate()?;
        input.k_bases.validate()?;
        let o = input.o.read();
        o.validate()?;

        let [q_heads, rows, q_d] = input.q.shape;
        let [k_heads, krows, k_d] = input.k.shape;
        let nblocks_plus_1 = input.cu_seqlens.shape[0];
        ensure!(
            q_heads == HQ
                && k_heads == HQ
                && q_d == D
                && k_d == D
                && rows > 0
                && krows >= rows
                && input.v.shape == [HQ, krows, D]
                && o.shape == [rows, HQ, D]
                && input.q.stride == dense_layout(input.q.shape)?.0
                && input.k.stride == dense_layout(input.k.shape)?.0
                && input.v.stride == dense_layout(input.v.shape)?.0
                && o.stride == dense_layout(o.shape)?.0
                && nblocks_plus_1 >= 2
                && input.k_bases.shape == [nblocks_plus_1]
                && input.cu_seqlens.stride == [1]
                && input.k_bases.stride == [1]
                && input.max_block_rows > 0
                && input.max_block_rows <= rows,
            "vision_attn_sm90 input contract mismatch"
        );
        no_overlap(&input.q, &o, "q", "o")?;
        no_overlap(&input.k, &o, "k", "o")?;
        no_overlap(&input.v, &o, "v", "o")?;
        no_overlap(&input.cu_seqlens, &o, "cu_seqlens", "o")?;
        no_overlap(&input.k_bases, &o, "k_bases", "o")?;

        let nblocks = nblocks_plus_1 - 1;
        let q_tiles = input.max_block_rows.div_ceil(BQ);
        ensure!(
            q_tiles <= self.max_grid[0] && HQ <= self.max_grid[1] && nblocks <= self.max_grid[2],
            "vision_attn_sm90 grid ({q_tiles}, {HQ}, {nblocks}) exceeds device limits"
        );

        let d_usize = D as usize;
        let rows_usize = rows as usize;
        let krows_usize = krows as usize;
        let tmap_q = TensorMapElement::Bf16.encode_3d(
            input.q.ptr,
            [d_usize, rows_usize, HQ as usize],
            [d_usize, rows_usize * d_usize],
            [64, 64, 1],
        )?;
        let tmap_k = TensorMapElement::Bf16.encode_3d(
            input.k.ptr,
            [d_usize, krows_usize, HQ as usize],
            [d_usize, krows_usize * d_usize],
            [64, 128, 1],
        )?;
        let tmap_v = TensorMapElement::Bf16.encode_3d(
            input.v.ptr,
            [d_usize, krows_usize, HQ as usize],
            [d_usize, krows_usize * d_usize],
            [64, 128, 1],
        )?;
        let nblocks_i = i32::try_from(nblocks)?;
        let rows_i = i32::try_from(rows)?;
        let krows_i = i32::try_from(krows)?;
        unsafe {
            stream
                .launch_builder(&self.kernel)
                .arg(&tmap_q)
                .arg(&tmap_k)
                .arg(&tmap_v)
                .arg(&o.ptr)
                .arg(&input.cu_seqlens.ptr)
                .arg(&input.k_bases.ptr)
                .arg(&nblocks_i)
                .arg(&rows_i)
                .arg(&krows_i)
                .launch(LaunchConfig {
                    grid_dim: (q_tiles, HQ, nblocks),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes: VISION_ATTN_SM90_SMEM_BYTES,
                })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
