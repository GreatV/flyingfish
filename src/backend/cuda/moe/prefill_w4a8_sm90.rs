//! Hopper sm_90a grouped W4A8 (exact E2M1->E4M3 bridge, WGMMA m64n64k32 FP8, UE8M0 block-32) MoE prefill.
use crate::backend::cuda::contracts::{Tensor, TensorMut, dense_layout, no_overlap};
use crate::backend::cuda::cubin;
use crate::backend::gpu::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use std::sync::Arc;

pub const MOE_W4A8_SM90_ACT_QUANT: &str = "moe_w4a8_sm90_act_quant_rows";
pub const MOE_W4A8_SM90_COUNT_SCAN: &str = "moe_w4a8_sm90_count_scan_tiles";
pub const MOE_W4A8_SM90_PERMUTE: &str = "moe_w4a8_sm90_permute_act";
pub const MOE_W4A8_SM90_GATE_UP_M64: &str = "moe_w4a8_sm90_gate_up_m64";
pub const MOE_W4A8_SM90_DOWN_M64: &str = "moe_w4a8_sm90_down_m64";

const SLOT_POINTERS: u32 = 6;
const MAX_EXPERTS: u32 = 1024;
const SCALE_BLOCK: u32 = 32;
const WGMMA_BM: u32 = 64;

pub fn moe_prefill_w4a8_sm90_eligible(sm: u32) -> bool {
    sm == 90
}

pub fn validate_ue8m0_scales_sm90(tensor_name: &str, scales: &[u8]) -> Result<()> {
    for (idx, &byte) in scales.iter().enumerate() {
        if byte == 0xff {
            bail!("W4A8 sm_90a {tensor_name}: scale[{idx}]=0xff is UE8M0 NaN");
        }
    }
    Ok(())
}

pub fn moe_prefill_w4a8_sm90_max_m_tiles(rows: u32, top_k: u32, experts: u32) -> Result<u32> {
    ensure!(
        rows > 0 && top_k > 0 && experts > 0 && experts <= MAX_EXPERTS,
        "invalid W4A8 sm_90a MoE prefill tile parameters rows={rows} top_k={top_k} experts={experts}"
    );
    let total = u64::from(rows)
        .checked_mul(u64::from(top_k))
        .context("W4A8 sm_90a assignment count overflow")?;
    let bound = total.min(u64::from(experts) + total / u64::from(WGMMA_BM));
    u32::try_from(bound.max(1)).context("W4A8 sm_90a max_m_tiles exceeds u32")
}

fn align256(bytes: u64) -> Result<u64> {
    bytes
        .checked_add(255)
        .map(|v| v & !255u64)
        .context("W4A8 sm_90a scratch alignment overflow")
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
        "invalid W4A8 sm_90a MoE prefill dimensions rows={rows} top_k={top_k} experts={experts} hidden={hidden} inter={intermediate}"
    );
    let r = u64::from(rows);
    let a = r
        .checked_mul(u64::from(top_k))
        .context("W4A8 sm_90a total assignments overflow")?;
    let h = u64::from(hidden);
    let inter = u64::from(intermediate);
    let e = u64::from(experts);
    let max_tiles = u64::from(moe_prefill_w4a8_sm90_max_m_tiles(rows, top_k, experts)?);

    let mut cur = 0u64;
    let mut alloc = |bytes: u64| -> Result<u64> {
        let start = cur;
        let step = align256(bytes.max(16))?;
        cur = cur
            .checked_add(step)
            .context("W4A8 sm_90a scratch byte extent overflow")?;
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

pub fn moe_prefill_w4a8_sm90_scratch_bytes(
    rows: u32,
    top_k: u32,
    experts: u32,
    hidden: u32,
    intermediate: u32,
) -> Result<u64> {
    Ok(scratch_layout(rows, top_k, experts, hidden, intermediate)?.total_bytes)
}

pub struct MoePrefillW4A8Sm90Dispatch<'a> {
    pub x: Tensor<bf16, 2>,
    pub ids: Tensor<i32, 2>,
    pub route_weights: Tensor<f32, 2>,
    pub slots: Tensor<u64, 2>,
    pub slot_valid: Tensor<u32, 1>,
    pub intermediate: u32,
    pub swiglu_limit: f32,
    pub contributions: &'a mut TensorMut<bf16, 3>,
}

pub struct MoePrefillW4A8Sm90 {
    ctx: Arc<CudaContext>,
    act_quant: CudaFunction,
    count_scan: CudaFunction,
    permute: CudaFunction,
    gate_up_m64: CudaFunction,
    down_m64: CudaFunction,
    max_grid: [u32; 3],
}

impl MoePrefillW4A8Sm90 {
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        use cudarc::driver::sys::CUfunction_attribute as F;
        let sm = cubin::capability(ctx)?;
        ensure!(
            moe_prefill_w4a8_sm90_eligible(sm),
            "W4A8 sm_90a MoE prefill requires sm_90 (got sm_{sm})"
        );
        let module = cubin::module(ctx, "moe_prefill_w4a8_sm90")?;
        let act_quant = module.load_function(MOE_W4A8_SM90_ACT_QUANT)?;
        let count_scan = module.load_function(MOE_W4A8_SM90_COUNT_SCAN)?;
        let permute = module.load_function(MOE_W4A8_SM90_PERMUTE)?;
        let gate_up_m64 = module.load_function(MOE_W4A8_SM90_GATE_UP_M64)?;
        let down_m64 = module.load_function(MOE_W4A8_SM90_DOWN_M64)?;
        for (label, function, max_reg, min_ctas) in [
            (MOE_W4A8_SM90_ACT_QUANT, &act_quant, 64i32, 2u32),
            (MOE_W4A8_SM90_COUNT_SCAN, &count_scan, 64, 1),
            (MOE_W4A8_SM90_PERMUTE, &permute, 80, 2),
            (MOE_W4A8_SM90_GATE_UP_M64, &gate_up_m64, 168, 1),
            (MOE_W4A8_SM90_DOWN_M64, &down_m64, 128, 2),
        ] {
            let regs = function.get_attribute(F::CU_FUNC_ATTRIBUTE_NUM_REGS)?;
            let local = function.get_attribute(F::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
            let ctas = function.occupancy_max_active_blocks_per_multiprocessor(256, 0, None)?;
            ensure!(
                function.max_threads_per_block()? >= 256
                    && local == 0
                    && regs <= max_reg
                    && ctas >= min_ctas,
                "{label} failed sm_90a residency check: regs={regs} local={local} ctas={ctas}"
            );
        }
        let max_grid = crate::backend::cuda::max_grid_dim(ctx)?;
        Ok(Self {
            ctx: Arc::clone(ctx),
            act_quant,
            count_scan,
            permute,
            gate_up_m64,
            down_m64,
            max_grid,
        })
    }

    pub fn run(
        &self,
        stream: &Arc<CudaStream>,
        input: MoePrefillW4A8Sm90Dispatch<'_>,
        scratch: &Tensor<u8, 1>,
    ) -> Result<()> {
        ensure!(
            Arc::ptr_eq(stream.context(), &self.ctx),
            "W4A8 sm_90a MoE prefill stream context mismatch"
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
            "W4A8 sm_90a MoE prefill input contract mismatch"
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
            "W4A8 sm_90a scratch holds {} bytes, requires {}",
            scratch.span_bytes,
            layout.total_bytes
        );

        let max_m_tiles = moe_prefill_w4a8_sm90_max_m_tiles(rows, top_k, experts)?;
        let total_assignments = rows
            .checked_mul(top_k)
            .context("W4A8 sm_90a assignment count overflow")?;
        i32::try_from(total_assignments).context("W4A8 sm_90a assignment count exceeds i32")?;
        let quant_groups = u64::from(rows)
            .checked_mul(u64::from(hidden / SCALE_BLOCK))
            .context("W4A8 sm_90a quant group count overflow")?;
        let quant_grid = u32::try_from(quant_groups.div_ceil(8)).context("quant grid overflow")?;
        let gu_n_tiles = inter.div_ceil(128);
        let dn_n_tiles = hidden.div_ceil(128);
        ensure!(
            quant_grid <= self.max_grid[0]
                && total_assignments <= self.max_grid[0]
                && gu_n_tiles <= self.max_grid[0]
                && dn_n_tiles <= self.max_grid[0]
                && max_m_tiles <= self.max_grid[1],
            "W4A8 sm_90a grid exceeds device limits"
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
        let bm_i = WGMMA_BM as i32;
        let max_tiles_i = i32::try_from(max_m_tiles)?;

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
                .launch_builder(&self.gate_up_m64)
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
                .launch_builder(&self.down_m64)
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
mod tests {
    use super::*;
    use crate::backend::cuda::contracts::view;
    use crate::fp8::{decode_e4m3, encode_e4m3};

    const HIDDEN: usize = 5120;
    const INTERMEDIATE: usize = 2304;
    const LIMIT: f32 = 10.0;
    const OUTPUT_ULP_TOL: u32 = 1;
    const OUTPUT_ABS_TOL: f64 = 0.1;

    const E2M1: [f64; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];

    fn pattern(seed: usize, phase: f64) -> f64 {
        (seed as f64 * 0.6180339887498949 + phase).sin()
    }

    fn e8m0_value(code: u8) -> f64 {
        let exp = i64::from(code) - 127;
        f64::from_bits(((exp + 1023) as u64) << 52)
    }

    fn log2_ceil(value: f32) -> i32 {
        let bits = value.to_bits();
        let exponent = ((bits >> 23) & 0xff) as i32 - 127;
        exponent + i32::from((bits & 0x7fffff) != 0)
    }

    fn act_quant_cpu(x: &[f32]) -> (Vec<u8>, Vec<u8>) {
        let groups = x.len() / 32;
        let mut codes = vec![0u8; x.len()];
        let mut scales = vec![0u8; groups];
        for g in 0..groups {
            let slice = &x[g * 32..(g + 1) * 32];
            let amax = slice
                .iter()
                .fold(0.0f32, |a, &v| a.max(v.abs()))
                .max(1e-4f32);
            let exp = log2_ceil(amax * (1.0f32 / 448.0f32));
            let scale = f32::from_bits(((exp + 127) as u32) << 23);
            scales[g] = (exp + 127) as u8;
            for i in 0..32 {
                codes[g * 32 + i] = encode_e4m3((slice[i] / scale).clamp(-448.0, 448.0));
            }
        }
        (codes, scales)
    }

    fn unpack_4nibbles_to_e4m3_cpu(p16: u32) -> u32 {
        let lut: [u8; 8] = [0x00, 0x30, 0x38, 0x3c, 0x40, 0x44, 0x48, 0x4c];
        let mut out = 0u32;
        for i in 0..4u32 {
            let nib = (p16 >> (i * 4)) & 0xf;
            let byte = lut[(nib & 7) as usize] | (((nib & 8) << 4) as u8);
            out |= u32::from(byte) << (i * 8);
        }
        out
    }

    fn nibble_at(row: usize, k: usize) -> u8 {
        let mut hash = (k as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (row as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        hash ^= hash >> 29;
        hash = hash.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        hash ^= hash >> 32;
        (hash % 16) as u8
    }

    fn packed_row(rows: usize, cols: usize, seed: usize) -> Vec<u8> {
        let mut out = vec![0u8; rows * (cols / 2)];
        for r in 0..rows {
            for i in 0..cols / 2 {
                out[r * (cols / 2) + i] =
                    nibble_at(r + seed, 2 * i) | (nibble_at(r + seed, 2 * i + 1) << 4);
            }
        }
        out
    }

    fn scale_rows(rows: usize, blocks: usize, seed: usize) -> Vec<u8> {
        let mut out = vec![0u8; rows * blocks];
        for r in 0..rows {
            for b in 0..blocks {
                out[r * blocks + b] = 124 + (((r + seed) * 3 + b * 5) % 4) as u8;
            }
        }
        out
    }

    struct ExpertHost {
        gate_codes: Vec<u8>,
        gate_scales: Vec<u8>,
        up_codes: Vec<u8>,
        up_scales: Vec<u8>,
        down_codes: Vec<u8>,
        down_scales: Vec<u8>,
    }

    impl ExpertHost {
        fn new(seed: usize, hidden: usize, inter: usize) -> Self {
            Self {
                gate_codes: packed_row(inter, hidden, seed),
                gate_scales: scale_rows(inter, hidden / 32, seed),
                up_codes: packed_row(inter, hidden, seed + 3),
                up_scales: scale_rows(inter, hidden / 32, seed + 3),
                down_codes: packed_row(hidden, inter, seed + 5),
                down_scales: scale_rows(hidden, inter / 32, seed + 5),
            }
        }
    }

    fn w4a8_oracle_row(
        x: &[bf16],
        ex: &ExpertHost,
        route_weight: f32,
        limit: f32,
        clamp: bool,
    ) -> Vec<f64> {
        let hidden = x.len();
        let h_blocks = hidden / 32;
        let inter = ex.gate_scales.len() / h_blocks;
        let xf: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
        let (ac, as_) = act_quant_cpu(&xf);
        let h_half = hidden / 2;
        let mut h_bf16 = vec![0.0f32; inter];
        for (row, h_slot) in h_bf16.iter_mut().enumerate().take(inter) {
            let (mut g_acc, mut u_acc) = (0.0f64, 0.0f64);
            for (b, &a_scale) in as_.iter().enumerate().take(h_blocks) {
                let (mut gs, mut us) = (0.0f64, 0.0f64);
                for k in 0..32 {
                    let idx = b * 32 + k;
                    let a = f64::from(decode_e4m3(ac[idx]));
                    let gb = ex.gate_codes[row * h_half + idx / 2];
                    let ub = ex.up_codes[row * h_half + idx / 2];
                    let gn = if (idx & 1) == 0 { gb & 15 } else { gb >> 4 };
                    let un = if (idx & 1) == 0 { ub & 15 } else { ub >> 4 };
                    gs += E2M1[usize::from(gn)] * a;
                    us += E2M1[usize::from(un)] * a;
                }
                let sa = e8m0_value(a_scale);
                g_acc += gs * sa * e8m0_value(ex.gate_scales[row * h_blocks + b]);
                u_acc += us * sa * e8m0_value(ex.up_scales[row * h_blocks + b]);
            }
            let g0 = f64::from(bf16::from_f32(g_acc as f32).to_f32());
            let u0 = f64::from(bf16::from_f32(u_acc as f32).to_f32());
            let (g, u) = if clamp {
                (
                    g0.min(f64::from(limit)),
                    u0.clamp(-f64::from(limit), f64::from(limit)),
                )
            } else {
                (g0, u0)
            };
            let silu = (g / (1.0 + (-g).exp())) as f32;
            *h_slot = bf16::from_f32((silu * u as f32) * route_weight).to_f32();
        }
        let (hc, hs) = act_quant_cpu(&h_bf16);
        let i_blocks = inter / 32;
        let i_half = inter / 2;
        let mut out = vec![0.0f64; hidden];
        for (d, out_slot) in out.iter_mut().enumerate().take(hidden) {
            let mut acc = 0.0f64;
            for (b, &h_scale) in hs.iter().enumerate().take(i_blocks) {
                let mut sum = 0.0f64;
                for k in 0..32 {
                    let idx = b * 32 + k;
                    let a = f64::from(decode_e4m3(hc[idx]));
                    let db = ex.down_codes[d * i_half + idx / 2];
                    let dn = if (idx & 1) == 0 { db & 15 } else { db >> 4 };
                    sum += E2M1[usize::from(dn)] * a;
                }
                acc += sum * e8m0_value(h_scale) * e8m0_value(ex.down_scales[d * i_blocks + b]);
            }
            *out_slot = f64::from(bf16::from_f32(acc as f32).to_f32());
        }
        out
    }

    fn sm90_cuobjdump_bin() -> std::path::PathBuf {
        if let Some(home) = std::env::var_os("CUDA_HOME") {
            let candidate = std::path::Path::new(&home).join("bin/cuobjdump");
            if candidate.is_file() {
                return candidate;
            }
        }
        std::path::PathBuf::from("cuobjdump")
    }

    fn sm90_function_sass<'a>(dump: &'a str, name: &str) -> Option<&'a str> {
        let marker = format!("Function : {name}\n");
        let start = dump.find(&marker)? + marker.len();
        let rest = &dump[start..];
        let end = rest.find("Function :").unwrap_or(rest.len());
        Some(&rest[..end])
    }

    fn sm90_function_resources(dump: &str, function: &str) -> Result<(u32, u32, u32)> {
        let marker = format!("Function {function}:");
        let rest = dump
            .find(&marker)
            .map(|start| &dump[start + marker.len()..])
            .with_context(|| format!("{function} resources missing"))?;
        let end = rest.find("Function ").unwrap_or(rest.len());
        let block = &rest[..end];
        let field = |name: &str| -> Result<u32> {
            block
                .split_whitespace()
                .find_map(|word| word.strip_prefix(name)?.parse().ok())
                .with_context(|| format!("{function} missing {name}"))
        };
        Ok((field("REG:")?, field("STACK:")?, field("LOCAL:")?))
    }

    #[test]
    fn moe_prefill_w4a8_sm90_bridge_swizzle_and_schedule_contract() -> Result<()> {
        assert!(moe_prefill_w4a8_sm90_eligible(90));
        for sm in [75, 80, 86, 89, 120] {
            assert!(!moe_prefill_w4a8_sm90_eligible(sm));
        }
        // Exhaustive 16-value E2M1 -> FP8 E4M3 exact bridge verification.
        for nib in 0u32..16 {
            let packed = nib | (nib << 4) | (nib << 8) | (nib << 12);
            let e4m3_word = unpack_4nibbles_to_e4m3_cpu(packed);
            for lane in 0..4 {
                let code = ((e4m3_word >> (lane * 8)) & 0xff) as u8;
                let got = f64::from(decode_e4m3(code));
                let want = E2M1[nib as usize];
                ensure!(
                    got.to_bits() == want.to_bits(),
                    "E2M1->E4M3 mismatch nib={nib:#x} code={code:#04x} got={got} want={want}"
                );
            }
        }
        // 64B WGMMA swizzle (phys_c16 = c16 ^ ((r >> 1) & 3)) is conflict-free across 8 rows.
        for c16 in 0usize..4 {
            let mut banks = [false; 32];
            for r in 0usize..8 {
                let phys_c16 = c16 ^ ((r >> 1) & 3);
                let byte_addr = r * 64 + phys_c16 * 16;
                for w in 0..4 {
                    let bank = ((byte_addr + w * 4) / 4) % 32;
                    ensure!(!banks[bank], "64B swizzle bank conflict c16={c16} r={r}");
                    banks[bank] = true;
                }
            }
            assert!(banks.iter().all(|&b| b));
        }
        validate_ue8m0_scales_sm90("expert0.gate_scales", &[0x00, 0x7f, 0xfe])?;
        let err = validate_ue8m0_scales_sm90("expert0.down_scales", &[0x7f, 0xff])
            .unwrap_err()
            .to_string();
        assert!(err.contains("expert0.down_scales") && err.contains("scale[1]"));
        assert_eq!(moe_prefill_w4a8_sm90_max_m_tiles(512, 6, 384)?, 432);
        assert_eq!(moe_prefill_w4a8_sm90_max_m_tiles(4096, 6, 384)?, 768);
        assert_eq!(moe_prefill_w4a8_sm90_max_m_tiles(17, 6, 384)?, 102);
        let bytes = moe_prefill_w4a8_sm90_scratch_bytes(2048, 6, 384, 5120, 2304)?;
        assert!(bytes > 100_000_000 && bytes < 115_000_000);
        assert!(moe_prefill_w4a8_sm90_scratch_bytes(16, 6, 384, 5120, 32).is_err());

        let ex = ExpertHost::new(1, 64, 64);
        let x: Vec<bf16> = (0..64)
            .map(|i| bf16::from_f32((pattern(i, 0.25) * 4.0) as f32))
            .collect();
        let clamped = w4a8_oracle_row(&x, &ex, 0.75, 2.0, true);
        let unclamped = w4a8_oracle_row(&x, &ex, 0.75, 2.0, false);
        let clamp_diff = clamped
            .iter()
            .zip(&unclamped)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        ensure!(
            clamp_diff > 1.0,
            "SwiGLU clamp control escaped: diff={clamp_diff:e}"
        );
        Ok(())
    }

    #[test]
    fn moe_prefill_w4a8_sm90_cubin_is_wgmma_and_spill_free() -> Result<()> {
        if cubin::arches().contains(&89) {
            ensure!(
                cubin::bytes("moe_prefill_w4a8_sm90", 89).is_none(),
                "moe_prefill_w4a8_sm90 unexpectedly present for sm_89"
            );
        }
        if !cubin::arches().contains(&90) {
            return Ok(());
        }
        let bytes = cubin::bytes("moe_prefill_w4a8_sm90", 90)
            .context("moe_prefill_w4a8_sm90 sm_90 cubin missing")?;
        ensure!(&bytes[..4] == b"\x7fELF", "sm_90 cubin is not ELF");
        let path = std::env::temp_dir().join(format!(
            "moe-prefill-w4a8-sm90-gate-{}.cubin",
            std::process::id()
        ));
        std::fs::write(&path, bytes).context("write sm_90 cubin")?;
        let sass_out = std::process::Command::new(sm90_cuobjdump_bin())
            .arg("-sass")
            .arg(&path)
            .output()
            .context("cuobjdump -sass")?;
        let res_out = std::process::Command::new(sm90_cuobjdump_bin())
            .arg("-res-usage")
            .arg(&path)
            .output()
            .context("cuobjdump -res-usage")?;
        let _ = std::fs::remove_file(&path);
        ensure!(sass_out.status.success() && res_out.status.success());
        let sass_text = String::from_utf8_lossy(&sass_out.stdout);
        let res_text = String::from_utf8_lossy(&res_out.stdout);
        for (symbol, want_gmma, min_fence, min_prmt, max_reg) in [
            (MOE_W4A8_SM90_ACT_QUANT, 0usize, 0usize, 0usize, 64u32),
            (MOE_W4A8_SM90_COUNT_SCAN, 0, 0, 0, 64),
            (MOE_W4A8_SM90_PERMUTE, 0, 0, 0, 80),
            (MOE_W4A8_SM90_GATE_UP_M64, 4, 2, 32, 168),
            (MOE_W4A8_SM90_DOWN_M64, 2, 2, 16, 128),
        ] {
            let body = sm90_function_sass(&sass_text, symbol)
                .with_context(|| format!("{symbol} missing from sm_90a SASS"))?;
            let ops: Vec<&str> = body
                .split_whitespace()
                .map(|w| w.trim_end_matches(';'))
                .filter(|w| w.chars().next().is_some_and(|c| c.is_ascii_uppercase()))
                .collect();
            let gmma = ops
                .iter()
                .filter(|o| o.starts_with("QGMMA.64x64x32.F32.E4M3.E4M3"))
                .count();
            let wga = ops.iter().filter(|&&o| o == "WARPGROUP.ARRIVE").count();
            let wgd = ops
                .iter()
                .filter(|o| o.starts_with("WARPGROUP.DEPBAR"))
                .count();
            let fence = ops
                .iter()
                .filter(|o| o.starts_with("FENCE.VIEW.ASYNC"))
                .count();
            let ldsm = ops.iter().filter(|o| o.starts_with("LDSM.")).count();
            let prmt = ops.iter().filter(|&&o| o == "PRMT").count();
            let spills = ops
                .iter()
                .filter(|&&o| {
                    o == "STL" || o.starts_with("STL.") || o == "LDL" || o.starts_with("LDL.")
                })
                .count();
            let (reg, stack, local) = sm90_function_resources(&res_text, symbol)?;
            println!(
                "SM90_MOE_W4A8_SASS {symbol} QGMMA={gmma} WGA={wga} WGD={wgd} FENCE={fence} LDSM={ldsm} PRMT={prmt} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
            );
            ensure!(
                gmma == want_gmma
                    && wga == want_gmma
                    && wgd == want_gmma
                    && fence >= min_fence
                    && ldsm == 0
                    && prmt >= min_prmt
                    && reg <= max_reg
                    && stack == 0
                    && local == 0
                    && spills == 0,
                "sm_90a {symbol} failed SASS/resource gate: QGMMA={gmma}/{want_gmma} WGA={wga} WGD={wgd} FENCE={fence} LDSM={ldsm} PRMT={prmt} REG={reg} STACK={stack} LOCAL={local} SPILLS={spills}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "GPU lease; Hopper sm_90a DeepSeek-V4.1 W4A8 grouped MoE prefill F64 oracle"]
    fn moe_prefill_w4a8_sm90_matches_oracle_and_controls_gpu() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let sm = cubin::capability(&ctx)?;
        ensure!(
            moe_prefill_w4a8_sm90_eligible(sm),
            "RUNNER_FAIL sm_90a W4A8 MoE prefill gate requires sm_90 (got sm_{sm})"
        );
        // SAFETY: all allocations, copies and launches use this one stream.
        unsafe {
            ctx.disable_event_tracking();
        }
        let stream = ctx.new_stream()?;
        let ops = MoePrefillW4A8Sm90::new(&ctx)?;

        for &(hidden, inter, rows_list) in &[
            (192usize, 192usize, &[17usize, 96usize][..]),
            (HIDDEN, INTERMEDIATE, &[17usize, 64usize, 129usize][..]),
        ] {
            let num_experts = 4usize;
            let top_k = 2usize;
            let experts_host: Vec<ExpertHost> = (0..num_experts)
                .map(|e| ExpertHost::new(e * 7 + 1, hidden, inter))
                .collect();
            let mut dev_bufs = Vec::new();
            let mut slot_table = vec![0u64; num_experts * 6];
            for (e, ex) in experts_host.iter().enumerate() {
                validate_ue8m0_scales_sm90("gate", &ex.gate_scales)?;
                validate_ue8m0_scales_sm90("up", &ex.up_scales)?;
                validate_ue8m0_scales_sm90("down", &ex.down_scales)?;
                let bufs = [
                    stream.clone_htod(&ex.gate_codes)?,
                    stream.clone_htod(&ex.gate_scales)?,
                    stream.clone_htod(&ex.up_codes)?,
                    stream.clone_htod(&ex.up_scales)?,
                    stream.clone_htod(&ex.down_codes)?,
                    stream.clone_htod(&ex.down_scales)?,
                ];
                for (j, b) in bufs.iter().enumerate() {
                    slot_table[e * 6 + j] = view(b, &stream, 0, [b.len() as u32], [1])?.ptr;
                }
                dev_bufs.push(bufs);
            }
            let slots_d = stream.clone_htod(&slot_table)?;
            let valid_d = stream.clone_htod(&vec![1u32; num_experts])?;

            for &rows in rows_list {
                let x_host: Vec<bf16> = (0..rows * hidden)
                    .map(|i| bf16::from_f32((pattern(i + rows * 13, 0.11) * 0.2) as f32))
                    .collect();
                let mut ids_host = vec![0i32; rows * top_k];
                let mut rw_host = vec![0.0f32; rows * top_k];
                for r in 0..rows {
                    let e0 = (r * 3) % num_experts;
                    let e1 = (e0 + 1 + (r % (num_experts - 1))) % num_experts;
                    ids_host[r * top_k] = e0 as i32;
                    ids_host[r * top_k + 1] = e1 as i32;
                    rw_host[r * top_k] = 0.55 + 0.03 * (r % 5) as f32;
                    rw_host[r * top_k + 1] = 0.45 - 0.02 * (r % 4) as f32;
                }
                let x_d = stream.clone_htod(&x_host)?;
                let ids_d = stream.clone_htod(&ids_host)?;
                let rw_d = stream.clone_htod(&rw_host)?;
                let scratch_len = moe_prefill_w4a8_sm90_scratch_bytes(
                    rows as u32,
                    top_k as u32,
                    num_experts as u32,
                    hidden as u32,
                    inter as u32,
                )? as usize;
                let scratch_d = stream.alloc_zeros::<u8>(scratch_len)?;
                let contrib_d = stream.alloc_zeros::<bf16>(rows * top_k * hidden)?;

                let launch_once = || -> Result<()> {
                    let mut contrib_v = TensorMut(view(
                        &contrib_d,
                        &stream,
                        0,
                        [rows as u32, top_k as u32, hidden as u32],
                        [(top_k * hidden) as u64, hidden as u64, 1],
                    )?);
                    ops.run(
                        &stream,
                        MoePrefillW4A8Sm90Dispatch {
                            x: view(
                                &x_d,
                                &stream,
                                0,
                                [rows as u32, hidden as u32],
                                [hidden as u64, 1],
                            )?,
                            ids: view(
                                &ids_d,
                                &stream,
                                0,
                                [rows as u32, top_k as u32],
                                [top_k as u64, 1],
                            )?,
                            route_weights: view(
                                &rw_d,
                                &stream,
                                0,
                                [rows as u32, top_k as u32],
                                [top_k as u64, 1],
                            )?,
                            slots: view(
                                &slots_d,
                                &stream,
                                0,
                                [num_experts as u32, SLOT_POINTERS],
                                [u64::from(SLOT_POINTERS), 1],
                            )?,
                            slot_valid: view(&valid_d, &stream, 0, [num_experts as u32], [1])?,
                            intermediate: inter as u32,
                            swiglu_limit: LIMIT,
                            contributions: &mut contrib_v,
                        },
                        &view(&scratch_d, &stream, 0, [scratch_len as u32], [1])?,
                    )
                };

                launch_once()?;
                let eager = stream.clone_dtoh(&contrib_d)?;

                stream.begin_capture(
                    cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )?;
                launch_once()?;
                let graph = stream
                    .end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0))?
                    .context("empty sm_90a W4A8 MoE graph")?;
                graph.launch()?;
                let replay = stream.clone_dtoh(&contrib_d)?;
                ensure!(
                    eager
                        .iter()
                        .zip(&replay)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "DEFECT sm90 H={hidden} I={inter} rows={rows} graph/eager mismatch"
                );

                for &r in &[0usize, rows / 2, rows - 1] {
                    for c in 0..top_k {
                        let e = ids_host[r * top_k + c] as usize;
                        let want_f64 = w4a8_oracle_row(
                            &x_host[r * hidden..(r + 1) * hidden],
                            &experts_host[e],
                            rw_host[r * top_k + c],
                            LIMIT,
                            true,
                        );
                        let got_slice =
                            &eager[(r * top_k + c) * hidden..(r * top_k + c + 1) * hidden];
                        for d in 0..hidden {
                            let got = got_slice[d];
                            let want = bf16::from_f32(want_f64[d] as f32);
                            let (dist, _, _) = crate::verify::bf16_ulp_max(
                                &format!("sm90.r{r}.c{c}.d{d}"),
                                &[got],
                                &[want],
                                None,
                            )?;
                            let abs = (f64::from(got.to_f32()) - want_f64[d]).abs();
                            ensure!(
                                u32::from(dist) <= OUTPUT_ULP_TOL || abs <= OUTPUT_ABS_TOL,
                                "DEFECT sm90 H={hidden} I={inter} rows={rows} r={r} c={c} d={d} ulp={dist} abs={abs:e}"
                            );
                        }
                    }
                }

                if hidden == HIDDEN && rows == 17 {
                    let swapped_gc: Vec<u8> = experts_host[0]
                        .gate_codes
                        .iter()
                        .map(|&b| (b >> 4) | ((b & 0x0f) << 4))
                        .collect();
                    let swapped_d = stream.clone_htod(&swapped_gc)?;
                    let mut bad_table = slot_table.clone();
                    bad_table[0] = view(&swapped_d, &stream, 0, [swapped_d.len() as u32], [1])?.ptr;
                    let bad_slots_d = stream.clone_htod(&bad_table)?;
                    let mut contrib_v = TensorMut(view(
                        &contrib_d,
                        &stream,
                        0,
                        [rows as u32, top_k as u32, hidden as u32],
                        [(top_k * hidden) as u64, hidden as u64, 1],
                    )?);
                    ops.run(
                        &stream,
                        MoePrefillW4A8Sm90Dispatch {
                            x: view(
                                &x_d,
                                &stream,
                                0,
                                [rows as u32, hidden as u32],
                                [hidden as u64, 1],
                            )?,
                            ids: view(
                                &ids_d,
                                &stream,
                                0,
                                [rows as u32, top_k as u32],
                                [top_k as u64, 1],
                            )?,
                            route_weights: view(
                                &rw_d,
                                &stream,
                                0,
                                [rows as u32, top_k as u32],
                                [top_k as u64, 1],
                            )?,
                            slots: view(
                                &bad_slots_d,
                                &stream,
                                0,
                                [num_experts as u32, SLOT_POINTERS],
                                [u64::from(SLOT_POINTERS), 1],
                            )?,
                            slot_valid: view(&valid_d, &stream, 0, [num_experts as u32], [1])?,
                            intermediate: inter as u32,
                            swiglu_limit: LIMIT,
                            contributions: &mut contrib_v,
                        },
                        &view(&scratch_d, &stream, 0, [scratch_len as u32], [1])?,
                    )?;
                    let bad_got = stream.clone_dtoh(&contrib_d)?;
                    let diff = eager[..hidden]
                        .iter()
                        .zip(&bad_got[..hidden])
                        .map(|(a, b)| (f64::from(a.to_f32()) - f64::from(b.to_f32())).abs())
                        .fold(0.0f64, f64::max);
                    ensure!(
                        diff > OUTPUT_ABS_TOL,
                        "RUNNER_FAIL swapped-nibble control escaped: diff={diff:e}"
                    );

                    let mut shifted_gs = experts_host[0].gate_scales.clone();
                    shifted_gs.rotate_left(1);
                    let shifted_d = stream.clone_htod(&shifted_gs)?;
                    let mut bad_scale_table = slot_table.clone();
                    bad_scale_table[1] =
                        view(&shifted_d, &stream, 0, [shifted_d.len() as u32], [1])?.ptr;
                    let bad_scale_slots_d = stream.clone_htod(&bad_scale_table)?;
                    let mut contrib_v = TensorMut(view(
                        &contrib_d,
                        &stream,
                        0,
                        [rows as u32, top_k as u32, hidden as u32],
                        [(top_k * hidden) as u64, hidden as u64, 1],
                    )?);
                    ops.run(
                        &stream,
                        MoePrefillW4A8Sm90Dispatch {
                            x: view(
                                &x_d,
                                &stream,
                                0,
                                [rows as u32, hidden as u32],
                                [hidden as u64, 1],
                            )?,
                            ids: view(
                                &ids_d,
                                &stream,
                                0,
                                [rows as u32, top_k as u32],
                                [top_k as u64, 1],
                            )?,
                            route_weights: view(
                                &rw_d,
                                &stream,
                                0,
                                [rows as u32, top_k as u32],
                                [top_k as u64, 1],
                            )?,
                            slots: view(
                                &bad_scale_slots_d,
                                &stream,
                                0,
                                [num_experts as u32, SLOT_POINTERS],
                                [u64::from(SLOT_POINTERS), 1],
                            )?,
                            slot_valid: view(&valid_d, &stream, 0, [num_experts as u32], [1])?,
                            intermediate: inter as u32,
                            swiglu_limit: LIMIT,
                            contributions: &mut contrib_v,
                        },
                        &view(&scratch_d, &stream, 0, [scratch_len as u32], [1])?,
                    )?;
                    let bad_scale_got = stream.clone_dtoh(&contrib_d)?;
                    let sdiff = eager[..hidden]
                        .iter()
                        .zip(&bad_scale_got[..hidden])
                        .map(|(a, b)| (f64::from(a.to_f32()) - f64::from(b.to_f32())).abs())
                        .fold(0.0f64, f64::max);
                    ensure!(
                        sdiff > OUTPUT_ABS_TOL,
                        "RUNNER_FAIL shifted-scale control escaped: diff={sdiff:e}"
                    );
                }
            }
            drop(dev_bufs);
        }
        Ok(())
    }
}
