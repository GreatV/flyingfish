//! Ada sm_89 grouped W4A8 (exact E2M1->E4M3 bridge, m16n8k32 FP8 MMA, UE8M0 block-32) MoE prefill.
use crate::backend::cuda::engine::contracts::Tensor;
use crate::backend::cuda::engine::contracts::TensorMut;
use crate::backend::cuda::engine::contracts::dense_layout;
use crate::backend::cuda::engine::contracts::no_overlap;
use crate::backend::cuda::engine::cubin;
use crate::backend::gpu::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use std::sync::Arc;

pub const MOE_W4A8_SM89_ACT_QUANT: &str = "moe_w4a8_sm89_act_quant_rows";
pub const MOE_W4A8_SM89_COUNT_SCAN: &str = "moe_w4a8_sm89_count_scan_tiles";
pub const MOE_W4A8_SM89_PERMUTE: &str = "moe_w4a8_sm89_permute_act";
pub const MOE_W4A8_SM89_GATE_UP_M32: &str = "moe_w4a8_sm89_gate_up_m32";
pub const MOE_W4A8_SM89_GATE_UP_M64: &str = "moe_w4a8_sm89_gate_up_m64";
pub const MOE_W4A8_SM89_DOWN_M32: &str = "moe_w4a8_sm89_down_m32";
pub const MOE_W4A8_SM89_DOWN_M64: &str = "moe_w4a8_sm89_down_m64";

const SLOT_POINTERS: u32 = 6;
const MAX_EXPERTS: u32 = 1024;
const SCALE_BLOCK: u32 = 32;

pub fn moe_prefill_w4a8_sm89_eligible(sm: u32) -> bool {
    sm == 89
}

pub fn validate_ue8m0_scales_sm89(tensor_name: &str, scales: &[u8]) -> Result<()> {
    for (idx, &byte) in scales.iter().enumerate() {
        if byte == 0xff {
            bail!("W4A8 sm_89 {tensor_name}: scale[{idx}]=0xff is UE8M0 NaN");
        }
    }
    Ok(())
}

pub fn moe_prefill_w4a8_sm89_max_m_tiles(
    rows: u32,
    top_k: u32,
    experts: u32,
    bm: u32,
) -> Result<u32> {
    ensure!(
        rows > 0 && top_k > 0 && experts > 0 && experts <= MAX_EXPERTS && (bm == 32 || bm == 64),
        "invalid W4A8 sm_89 tile parameters rows={rows} top_k={top_k} experts={experts} bm={bm}"
    );
    let total = u64::from(rows)
        .checked_mul(u64::from(top_k))
        .context("W4A8 sm_89 assignment count overflow")?;
    let bound = total.min(u64::from(experts) + total / u64::from(bm));
    u32::try_from(bound.max(1)).context("W4A8 sm_89 max_m_tiles exceeds u32")
}

fn align256(bytes: u64) -> Result<u64> {
    bytes
        .checked_add(255)
        .map(|v| v & !255u64)
        .context("W4A8 sm_89 scratch alignment overflow")
}

struct ScratchLayout {
    x_codes: u64,
    x_scales: u64,
    x_perm_codes: u64,
    x_perm_scales: u64,
    w_perm: u64,
    h_codes: u64,
    h_scales: u64,
    offsets: u64,
    pos_of: u64,
    assign_of_pos: u64,
    tile_map: u64,
    total_m_tiles: u64,
    total_bytes: u64,
}

fn scratch_layout(
    rows: u32,
    top_k: u32,
    experts: u32,
    hidden: u32,
    intermediate: u32,
) -> Result<ScratchLayout> {
    ensure!(
        rows > 0
            && top_k > 0
            && experts > 0
            && experts <= MAX_EXPERTS
            && hidden >= 64
            && hidden.is_multiple_of(64)
            && intermediate >= 64
            && intermediate.is_multiple_of(64),
        "invalid W4A8 sm_89 dimensions rows={rows} top_k={top_k} experts={experts} hidden={hidden} inter={intermediate}"
    );
    let r = u64::from(rows);
    let a = r
        .checked_mul(u64::from(top_k))
        .context("W4A8 sm_89 total assignments overflow")?;
    let h = u64::from(hidden);
    let inter = u64::from(intermediate);
    let e = u64::from(experts);
    let max_tiles = u64::from(moe_prefill_w4a8_sm89_max_m_tiles(rows, top_k, experts, 32)?);

    let mut cur = 0u64;
    let mut alloc = |bytes: u64| -> Result<u64> {
        let start = cur;
        let step = align256(bytes.max(16))?;
        cur = cur
            .checked_add(step)
            .context("W4A8 sm_89 scratch byte extent overflow")?;
        Ok(start)
    };
    let x_codes = alloc(r.checked_mul(h).context("x_codes overflow")?)?;
    let x_scales = alloc(r.checked_mul(h / 32).context("x_scales overflow")?)?;
    let x_perm_codes = alloc(a.checked_mul(h).context("x_perm_codes overflow")?)?;
    let x_perm_scales = alloc(a.checked_mul(h / 32).context("x_perm_scales overflow")?)?;
    let w_perm = alloc(a.checked_mul(4).context("w_perm overflow")?)?;
    let h_codes = alloc(a.checked_mul(inter).context("h_codes overflow")?)?;
    let h_scales = alloc(a.checked_mul(inter / 32).context("h_scales overflow")?)?;
    let offsets = alloc((e + 1) * 4)?;
    let pos_of = alloc(a.checked_mul(4).context("pos_of overflow")?)?;
    let assign_of_pos = alloc(a.checked_mul(4).context("assign_of_pos overflow")?)?;
    let tile_map = alloc(max_tiles.checked_mul(4).context("tile_map overflow")?)?;
    let total_m_tiles = alloc(16)?;
    Ok(ScratchLayout {
        x_codes,
        x_scales,
        x_perm_codes,
        x_perm_scales,
        w_perm,
        h_codes,
        h_scales,
        offsets,
        pos_of,
        assign_of_pos,
        tile_map,
        total_m_tiles,
        total_bytes: cur,
    })
}

pub fn moe_prefill_w4a8_sm89_scratch_bytes(
    rows: u32,
    top_k: u32,
    experts: u32,
    hidden: u32,
    intermediate: u32,
) -> Result<u64> {
    Ok(scratch_layout(rows, top_k, experts, hidden, intermediate)?.total_bytes)
}

pub struct MoePrefillW4A8MmaDispatch<'a> {
    pub x: Tensor<bf16, 2>,
    pub ids: Tensor<i32, 2>,
    pub route_weights: Tensor<f32, 2>,
    pub slots: Tensor<u64, 2>,
    pub slot_valid: Tensor<u32, 1>,
    pub intermediate: u32,
    pub swiglu_limit: f32,
    pub contributions: &'a mut TensorMut<bf16, 3>,
}

pub struct MoePrefillW4A8Mma {
    ctx: Arc<CudaContext>,
    act_quant: CudaFunction,
    count_scan: CudaFunction,
    permute: CudaFunction,
    gate_up_m32: CudaFunction,
    gate_up_m64: CudaFunction,
    down_m32: CudaFunction,
    down_m64: CudaFunction,
    max_grid: [u32; 3],
}

impl MoePrefillW4A8Mma {
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        use cudarc::driver::sys::CUfunction_attribute as F;
        let sm = cubin::capability(ctx)?;
        ensure!(
            moe_prefill_w4a8_sm89_eligible(sm),
            "W4A8 sm_89 MoE prefill requires sm_89 (got sm_{sm})"
        );
        let module = cubin::module(ctx, "moe_prefill_w4a8_mma")?;
        let act_quant = module.load_function(MOE_W4A8_SM89_ACT_QUANT)?;
        let count_scan = module.load_function(MOE_W4A8_SM89_COUNT_SCAN)?;
        let permute = module.load_function(MOE_W4A8_SM89_PERMUTE)?;
        let gate_up_m32 = module.load_function(MOE_W4A8_SM89_GATE_UP_M32)?;
        let gate_up_m64 = module.load_function(MOE_W4A8_SM89_GATE_UP_M64)?;
        let down_m32 = module.load_function(MOE_W4A8_SM89_DOWN_M32)?;
        let down_m64 = module.load_function(MOE_W4A8_SM89_DOWN_M64)?;
        for (label, function, min_ctas) in [
            (MOE_W4A8_SM89_ACT_QUANT, &act_quant, 2u32),
            (MOE_W4A8_SM89_COUNT_SCAN, &count_scan, 1),
            (MOE_W4A8_SM89_PERMUTE, &permute, 2),
            (MOE_W4A8_SM89_GATE_UP_M32, &gate_up_m32, 2),
            (MOE_W4A8_SM89_GATE_UP_M64, &gate_up_m64, 2),
            (MOE_W4A8_SM89_DOWN_M32, &down_m32, 2),
            (MOE_W4A8_SM89_DOWN_M64, &down_m64, 2),
        ] {
            let regs = function.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?;
            let local = function.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
            let ctas = function.occupancy_max_active_blocks_per_multiprocessor(256, 0, None)?;
            ensure!(
                function.max_threads_per_block()? >= 256
                    && local == 0
                    && regs <= 128
                    && ctas >= min_ctas,
                "{label} failed sm_89 residency check: regs={regs} local={local} ctas={ctas}"
            );
        }
        let max_grid = crate::backend::cuda::max_grid_dim(ctx)?;
        Ok(Self {
            ctx: Arc::clone(ctx),
            act_quant,
            count_scan,
            permute,
            gate_up_m32,
            gate_up_m64,
            down_m32,
            down_m64,
            max_grid,
        })
    }

    pub fn run(
        &self,
        stream: &Arc<CudaStream>,
        input: MoePrefillW4A8MmaDispatch<'_>,
        scratch: &Tensor<u8, 1>,
    ) -> Result<()> {
        let total = u64::from(input.x.shape[0]) * u64::from(input.ids.shape[1]);
        let use_m64 = total > 32 * u64::from(input.slots.shape[0]);
        self.run_with_tile(stream, input, scratch, use_m64)
    }

    pub fn run_with_tile(
        &self,
        stream: &Arc<CudaStream>,
        input: MoePrefillW4A8MmaDispatch<'_>,
        scratch: &Tensor<u8, 1>,
        use_m64: bool,
    ) -> Result<()> {
        ensure!(
            Arc::ptr_eq(stream.context(), &self.ctx),
            "W4A8 sm_89 MoE prefill stream context mismatch"
        );
        input.x.validate()?;
        input.ids.validate()?;
        input.route_weights.validate()?;
        input.slots.validate()?;
        input.slot_valid.validate()?;
        scratch.validate()?;
        let contributions = input.contributions.read();
        contributions.validate()?;

        let [rows, hidden] = input.x.shape;
        let [id_rows, top_k] = input.ids.shape;
        let [experts, slot_cols] = input.slots.shape;
        let inter = input.intermediate;
        ensure!(
            id_rows == rows
                && slot_cols == SLOT_POINTERS
                && experts <= MAX_EXPERTS
                && input.x.stride == dense_layout(input.x.shape)?.0
                && input.ids.stride == dense_layout(input.ids.shape)?.0
                && input.route_weights.shape == [rows, top_k]
                && input.route_weights.stride == input.ids.stride
                && input.slots.stride == [u64::from(SLOT_POINTERS), 1]
                && input.slot_valid.shape == [experts]
                && input.slot_valid.stride == [1]
                && scratch.stride == [1]
                && contributions.shape == [rows, top_k, hidden]
                && contributions.stride == dense_layout(contributions.shape)?.0
                && input.swiglu_limit.is_finite()
                && input.swiglu_limit > 0.0,
            "W4A8 sm_89 MoE prefill input contract mismatch"
        );
        no_overlap(&input.x, &contributions, "x", "contributions")?;
        no_overlap(scratch, &contributions, "scratch", "contributions")?;
        no_overlap(&input.x, scratch, "x", "scratch")?;
        no_overlap(&input.ids, scratch, "ids", "scratch")?;
        no_overlap(&input.ids, &contributions, "ids", "contributions")?;
        no_overlap(&input.route_weights, scratch, "route_weights", "scratch")?;
        no_overlap(
            &input.route_weights,
            &contributions,
            "route_weights",
            "contributions",
        )?;
        no_overlap(&input.slots, scratch, "slots", "scratch")?;
        no_overlap(&input.slots, &contributions, "slots", "contributions")?;
        no_overlap(&input.slot_valid, scratch, "slot_valid", "scratch")?;
        no_overlap(
            &input.slot_valid,
            &contributions,
            "slot_valid",
            "contributions",
        )?;

        let layout = scratch_layout(rows, top_k, experts, hidden, inter)?;
        ensure!(
            scratch.span_bytes >= layout.total_bytes,
            "W4A8 sm_89 scratch holds {} bytes, requires {}",
            scratch.span_bytes,
            layout.total_bytes
        );

        let bm: u32 = if use_m64 { 64 } else { 32 };
        let gu_bn: u32 = if use_m64 { 64 } else { 128 };
        let max_m_tiles = moe_prefill_w4a8_sm89_max_m_tiles(rows, top_k, experts, bm)?;
        let total_assignments = rows
            .checked_mul(top_k)
            .context("W4A8 sm_89 assignment count overflow")?;
        i32::try_from(total_assignments).context("W4A8 sm_89 assignment count exceeds i32")?;
        let quant_groups = u64::from(rows)
            .checked_mul(u64::from(hidden / SCALE_BLOCK))
            .context("W4A8 sm_89 quant group count overflow")?;
        let quant_grid = u32::try_from(quant_groups.div_ceil(8)).context("quant grid overflow")?;
        let gu_n_tiles = inter.div_ceil(gu_bn);
        let dn_n_tiles = hidden.div_ceil(128);
        ensure!(
            quant_grid <= self.max_grid[0]
                && total_assignments <= self.max_grid[0]
                && gu_n_tiles <= self.max_grid[0]
                && dn_n_tiles <= self.max_grid[0]
                && max_m_tiles <= self.max_grid[1],
            "W4A8 sm_89 grid exceeds device limits"
        );

        let base = scratch.ptr;
        let x_codes = base + layout.x_codes;
        let x_scales = base + layout.x_scales;
        let x_perm_codes = base + layout.x_perm_codes;
        let x_perm_scales = base + layout.x_perm_scales;
        let w_perm = base + layout.w_perm;
        let h_codes = base + layout.h_codes;
        let h_scales = base + layout.h_scales;
        let offsets = base + layout.offsets;
        let pos_of = base + layout.pos_of;
        let assign_of_pos = base + layout.assign_of_pos;
        let tile_map = base + layout.tile_map;
        let total_m_tiles = base + layout.total_m_tiles;

        let rows_i = i32::try_from(rows)?;
        let top_k_i = i32::try_from(top_k)?;
        let experts_i = i32::try_from(experts)?;
        let hidden_i = i32::try_from(hidden)?;
        let inter_i = i32::try_from(inter)?;
        let bm_i = bm as i32;
        let max_tiles_i = i32::try_from(max_m_tiles)?;

        let (gu_fn, dn_fn) = if use_m64 {
            (&self.gate_up_m64, &self.down_m64)
        } else {
            (&self.gate_up_m32, &self.down_m32)
        };

        unsafe {
            stream
                .launch_builder(&self.act_quant)
                .arg(&input.x.ptr)
                .arg(&x_codes)
                .arg(&x_scales)
                .arg(&rows_i)
                .arg(&hidden_i)
                .launch(LaunchConfig {
                    grid_dim: (quant_grid, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&self.count_scan)
                .arg(&input.ids.ptr)
                .arg(&input.slot_valid.ptr)
                .arg(&offsets)
                .arg(&pos_of)
                .arg(&assign_of_pos)
                .arg(&tile_map)
                .arg(&total_m_tiles)
                .arg(&rows_i)
                .arg(&top_k_i)
                .arg(&experts_i)
                .arg(&bm_i)
                .arg(&max_tiles_i)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&self.permute)
                .arg(&x_codes)
                .arg(&x_scales)
                .arg(&input.route_weights.ptr)
                .arg(&pos_of)
                .arg(&x_perm_codes)
                .arg(&x_perm_scales)
                .arg(&w_perm)
                .arg(&rows_i)
                .arg(&top_k_i)
                .arg(&hidden_i)
                .launch(LaunchConfig {
                    grid_dim: (total_assignments, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(gu_fn)
                .arg(&x_perm_codes)
                .arg(&x_perm_scales)
                .arg(&w_perm)
                .arg(&input.slots.ptr)
                .arg(&input.slot_valid.ptr)
                .arg(&offsets)
                .arg(&tile_map)
                .arg(&total_m_tiles)
                .arg(&h_codes)
                .arg(&h_scales)
                .arg(&experts_i)
                .arg(&hidden_i)
                .arg(&inter_i)
                .arg(&input.swiglu_limit)
                .launch(LaunchConfig {
                    grid_dim: (gu_n_tiles, max_m_tiles, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(dn_fn)
                .arg(&h_codes)
                .arg(&h_scales)
                .arg(&input.slots.ptr)
                .arg(&input.slot_valid.ptr)
                .arg(&offsets)
                .arg(&assign_of_pos)
                .arg(&tile_map)
                .arg(&total_m_tiles)
                .arg(&contributions.ptr)
                .arg(&experts_i)
                .arg(&hidden_i)
                .arg(&inter_i)
                .launch(LaunchConfig {
                    grid_dim: (dn_n_tiles, max_m_tiles, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "prefill_w4a8_mma_tests.rs"]
mod tests;
