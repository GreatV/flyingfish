//! Hopper sm_90a warp-specialized TMA + WGMMA MTP batched tree verification attention (D=128 & D=256, BF16).
use crate::backend::cuda::engine::cubin;
use crate::backend::cuda::tma::TensorMapElement;
use crate::backend::gpu::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig,
    PushKernelArg,
};
use crate::backend::setup::DeviceArchitecture;
use anyhow::{Context, Result, ensure};
use half::bf16;
use std::sync::Arc;

pub const TCMQA_SM90_D128_PHASE1: &str = "tcmqa_sm90_d128_phase1";
pub const TCMQA_SM90_D256_PHASE1: &str = "tcmqa_sm90_d256_phase1";
pub const TCMQA_SM90_PHASE2_MERGE: &str = "tcmqa_sm90_phase2_merge";
pub const TCMQA_SM90_D128_SMEM_BYTES: u32 = 82_688;
pub const TCMQA_SM90_D256_SMEM_BYTES: u32 = 164_608;
const MT: u32 = 64;
const PHASE1_THREADS: u32 = 256;
const MQ_MAX: usize = 64;

pub fn tcmqa_sm90_smem_bytes(head_dim: usize) -> Option<u32> {
    match head_dim {
        128 => Some(TCMQA_SM90_D128_SMEM_BYTES),
        256 => Some(TCMQA_SM90_D256_SMEM_BYTES),
        _ => None,
    }
}

pub fn tcmqa_sm90_eligible(sm: u32, head_dim: usize, optin_shared_bytes: usize) -> bool {
    let hopper = DeviceArchitecture::Cuda(sm).hopper(optin_shared_bytes);
    tcmqa_sm90_smem_bytes(head_dim).is_some_and(|smem| hopper.fits(smem as usize + 1024))
}

pub struct TcmqaSm90Dispatch<'a> {
    pub q: &'a CudaSlice<bf16>,
    pub k: &'a CudaSlice<bf16>,
    pub v: &'a CudaSlice<bf16>,
    pub anc: &'a CudaSlice<u64>,
    pub scratch: &'a mut CudaSlice<f32>,
    pub out: &'a mut CudaSlice<bf16>,
    pub prefix_len: usize,
    pub draft_len: usize,
    pub kv_capacity: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub q_tok_stride: usize,
    pub q_head_stride: usize,
    pub o_tok_stride: usize,
    pub o_head_stride: usize,
    pub chunk: usize,
    pub scale: f32,
}

pub struct TcmqaSm90 {
    ctx: Arc<CudaContext>,
    d128_phase1: CudaFunction,
    d256_phase1: CudaFunction,
    phase2_merge: CudaFunction,
    max_grid: [u32; 3],
}

impl TcmqaSm90 {
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        let sm = cubin::capability(ctx)?;
        let optin = super::super::super::optin_shared_bytes(ctx)?;
        ensure!(
            tcmqa_sm90_eligible(sm, 256, optin),
            "tcmqa_sm90 requires sm_90 and >={} B opt-in SMEM (got sm_{sm}, optin={optin})",
            TCMQA_SM90_D256_SMEM_BYTES as usize + 1024
        );
        let module = cubin::module(ctx, "tcmqa_sm90")?;
        let d128_phase1 = load_phase1(
            &module,
            TCMQA_SM90_D128_PHASE1,
            TCMQA_SM90_D128_SMEM_BYTES,
            168,
            optin,
        )?;
        let d256_phase1 = load_phase1(
            &module,
            TCMQA_SM90_D256_PHASE1,
            TCMQA_SM90_D256_SMEM_BYTES,
            232,
            optin,
        )?;
        let phase2_merge = module.load_function(TCMQA_SM90_PHASE2_MERGE)?;
        ensure!(
            phase2_merge.max_threads_per_block()? >= 256,
            "tcmqa_sm90_phase2_merge threads < 256"
        );
        let max_grid = super::super::super::max_grid_dim(ctx)?;
        Ok(Self {
            ctx: ctx.clone(),
            d128_phase1,
            d256_phase1,
            phase2_merge,
            max_grid,
        })
    }

    pub fn scratch_floats(
        kv_heads: usize,
        q_heads: usize,
        draft_len: usize,
        nchunks: usize,
        head_dim: usize,
    ) -> Result<usize> {
        ensure!(
            kv_heads > 0 && q_heads > 0 && q_heads.is_multiple_of(kv_heads),
            "invalid tcmqa_sm90 head geometry"
        );
        let gqa = q_heads / kv_heads;
        let parts = kv_heads
            .checked_mul(nchunks)
            .and_then(|v| v.checked_mul(gqa))
            .and_then(|v| v.checked_mul(draft_len))
            .context("tcmqa_sm90 scratch parts overflow")?;
        head_dim
            .checked_add(2)
            .and_then(|w| parts.checked_mul(w))
            .context("tcmqa_sm90 scratch floats overflow")
    }

    pub fn run(&self, stream: &Arc<CudaStream>, d: TcmqaSm90Dispatch<'_>) -> Result<()> {
        ensure!(
            Arc::ptr_eq(stream.context(), &self.ctx)
                && Arc::ptr_eq(d.q.context(), &self.ctx)
                && Arc::ptr_eq(d.k.context(), &self.ctx)
                && Arc::ptr_eq(d.v.context(), &self.ctx)
                && Arc::ptr_eq(d.anc.context(), &self.ctx)
                && Arc::ptr_eq(d.scratch.context(), &self.ctx)
                && Arc::ptr_eq(d.out.context(), &self.ctx),
            "tcmqa_sm90 stream or buffer context mismatch"
        );
        let total_keys = d
            .prefix_len
            .checked_add(d.draft_len)
            .context("tcmqa_sm90 total_keys overflow")?;
        ensure!(
            matches!(d.head_dim, 128 | 256)
                && d.kv_heads > 0
                && d.q_heads > 0
                && d.q_heads.is_multiple_of(d.kv_heads)
                && d.draft_len >= 1
                && d.draft_len <= MQ_MAX
                && d.chunk >= 64
                && d.chunk.is_multiple_of(64)
                && total_keys <= d.kv_capacity
                && d.q_head_stride >= d.head_dim
                && d.o_head_stride >= d.head_dim
                && (d.draft_len == 1 || d.o_tok_stride >= d.head_dim)
                && (d.draft_len == 1
                    || d.q_heads == 1
                    || d.o_tok_stride >= d.q_heads.saturating_mul(d.o_head_stride)
                    || d.o_head_stride >= d.draft_len.saturating_mul(d.o_tok_stride))
                && d.q_tok_stride.is_multiple_of(8)
                && d.q_head_stride.is_multiple_of(8)
                && d.scale.is_finite()
                && d.scale > 0.0
                && d.anc.len() >= d.draft_len,
            "tcmqa_sm90 dispatch contract mismatch"
        );
        let kv_elems = d
            .kv_heads
            .checked_mul(d.kv_capacity)
            .and_then(|v| v.checked_mul(d.head_dim))
            .context("tcmqa_sm90 kv_elems overflow")?;
        let q_need = (d.draft_len - 1)
            .checked_mul(d.q_tok_stride)
            .and_then(|v| v.checked_add((d.q_heads - 1).checked_mul(d.q_head_stride)?))
            .and_then(|v| v.checked_add(d.head_dim))
            .context("tcmqa_sm90 q span overflow")?;
        let o_need = (d.draft_len - 1)
            .checked_mul(d.o_tok_stride)
            .and_then(|v| v.checked_add((d.q_heads - 1).checked_mul(d.o_head_stride)?))
            .and_then(|v| v.checked_add(d.head_dim))
            .context("tcmqa_sm90 out span overflow")?;
        ensure!(
            d.k.len() >= kv_elems
                && d.v.len() >= kv_elems
                && d.q.len() >= q_need
                && d.out.len() >= o_need,
            "tcmqa_sm90 buffer length mismatch"
        );
        let nchunks = total_keys.div_ceil(d.chunk);
        let gqa = d.q_heads / d.kv_heads;
        let pairs = gqa * d.draft_len;
        let need_scratch =
            Self::scratch_floats(d.kv_heads, d.q_heads, d.draft_len, nchunks, d.head_dim)?;
        ensure!(
            d.scratch.len() >= need_scratch,
            "tcmqa_sm90 scratch len {} < required {need_scratch}",
            d.scratch.len()
        );
        let (phase1, smem_bytes) = if d.head_dim == 128 {
            (&self.d128_phase1, TCMQA_SM90_D128_SMEM_BYTES)
        } else {
            (&self.d256_phase1, TCMQA_SM90_D256_SMEM_BYTES)
        };
        let p_tiles = u32::try_from(pairs.div_ceil(MT as usize))?;
        let nchunks_u = u32::try_from(nchunks)?;
        let hkv_u = u32::try_from(d.kv_heads)?;
        let eh_u = u32::try_from(d.draft_len * d.q_heads)?;
        ensure!(
            nchunks_u <= self.max_grid[0]
                && hkv_u <= self.max_grid[1]
                && p_tiles <= self.max_grid[2]
                && eh_u <= self.max_grid[0],
            "tcmqa_sm90 grid exceeds device limits"
        );

        let (q_ptr, _rq) = d.q.device_ptr(stream);
        let (k_ptr, _rk) = d.k.device_ptr(stream);
        let (v_ptr, _rv) = d.v.device_ptr(stream);
        let (anc_ptr, _ra) = d.anc.device_ptr(stream);
        let (scratch_ptr, _rs) = d.scratch.device_ptr_mut(stream);
        let (out_ptr, _ro) = d.out.device_ptr_mut(stream);
        ensure!(
            q_ptr != 0 && q_ptr.is_multiple_of(16),
            "tcmqa_sm90 Q base 0x{q_ptr:x} must be 16-byte aligned"
        );

        let tmap_k = TensorMapElement::Bf16.encode_3d(
            k_ptr,
            [d.head_dim, total_keys, d.kv_heads],
            [d.head_dim, d.kv_capacity * d.head_dim],
            [64, 64, 1],
        )?;
        let tmap_v = TensorMapElement::Bf16.encode_3d(
            v_ptr,
            [d.head_dim, total_keys, d.kv_heads],
            [d.head_dim, d.kv_capacity * d.head_dim],
            [64, 64, 1],
        )?;

        let nparts = d.kv_heads * nchunks * pairs;
        let p_m = scratch_ptr;
        let p_l = scratch_ptr + (nparts * std::mem::size_of::<f32>()) as u64;
        let p_o = scratch_ptr + (2 * nparts * std::mem::size_of::<f32>()) as u64;

        let _ = i32::try_from(
            total_keys
                .checked_add(d.chunk)
                .context("tcmqa_sm90 chunk extent overflow")?,
        )?;
        let l_i = i32::try_from(d.prefix_len)?;
        let m_i = i32::try_from(d.draft_len)?;
        let gqa_i = i32::try_from(gqa)?;
        let q_tok_i = i32::try_from(d.q_tok_stride)?;
        let q_head_i = i32::try_from(d.q_head_stride)?;
        let chunk_i = i32::try_from(d.chunk)?;
        let nchunks_i = i32::try_from(nchunks)?;
        let hq_i = i32::try_from(d.q_heads)?;
        let hd_i = i32::try_from(d.head_dim)?;
        let o_tok_i = i32::try_from(d.o_tok_stride)?;
        let o_head_i = i32::try_from(d.o_head_stride)?;

        unsafe {
            stream
                .launch_builder(phase1)
                .arg(&q_ptr)
                .arg(&tmap_k)
                .arg(&tmap_v)
                .arg(&p_m)
                .arg(&p_l)
                .arg(&p_o)
                .arg(&anc_ptr)
                .arg(&l_i)
                .arg(&m_i)
                .arg(&gqa_i)
                .arg(&q_tok_i)
                .arg(&q_head_i)
                .arg(&chunk_i)
                .arg(&nchunks_i)
                .arg(&d.scale)
                .launch(LaunchConfig {
                    grid_dim: (nchunks_u, hkv_u, p_tiles),
                    block_dim: (PHASE1_THREADS, 1, 1),
                    shared_mem_bytes: smem_bytes,
                })?;
            stream
                .launch_builder(&self.phase2_merge)
                .arg(&p_m)
                .arg(&p_l)
                .arg(&p_o)
                .arg(&out_ptr)
                .arg(&nchunks_i)
                .arg(&m_i)
                .arg(&hq_i)
                .arg(&gqa_i)
                .arg(&hd_i)
                .arg(&o_tok_i)
                .arg(&o_head_i)
                .launch(LaunchConfig {
                    grid_dim: (eh_u, 1, 1),
                    block_dim: (d.head_dim as u32, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
}

fn load_phase1(
    module: &Arc<crate::backend::gpu::CudaModule>,
    symbol: &str,
    smem_bytes: u32,
    max_regs: i32,
    optin: usize,
) -> Result<CudaFunction> {
    use cudarc::driver::sys::CUfunction_attribute as F;
    let f = module
        .load_function(symbol)
        .with_context(|| format!("load {symbol}"))?;
    let regs = f.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?;
    let local = f.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
    let static_smem = usize::try_from(f.get_attribute(F::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?)?;
    let total_smem = static_smem
        .checked_next_multiple_of(1024)
        .and_then(|aligned| aligned.checked_add(smem_bytes as usize))
        .context("tcmqa_sm90 shared memory extent overflow")?;
    ensure!(
        local == 0 && regs <= max_regs && total_smem <= optin,
        "{symbol} resource limit: regs={regs} local={local} smem={total_smem} optin={optin}"
    );
    super::super::super::set_max_dynamic_shared_bytes(&f, smem_bytes)?;
    let ctas = f.occupancy_max_active_blocks_per_multiprocessor(
        PHASE1_THREADS,
        smem_bytes as usize,
        None,
    )?;
    ensure!(ctas >= 1, "{symbol} active_ctas={ctas}");
    Ok(f)
}

#[cfg(test)]
mod tests;
