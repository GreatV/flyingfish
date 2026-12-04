//! Pure GDN plan geometry, dispatch and shared-scratch admission accounting.
use crate::{
    backend::setup::DeviceInfo,
    op_contract::{GdnSpec, WorkspaceReq},
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;

/// Largest prefill step the MTP-verify small plans cover.
pub const MIN_VERIFY_ROWS: u32 = 4;

/// Chunkwise P1 core shared-memory bytes per split, from `kernels/gdn/gdn_cw_p1_layout.h`.
pub mod cw_p1 {
    include!(concat!(env!("OUT_DIR"), "/gdn_cw_p1_shared.rs"));
}

/// Chunkwise-P2 split arena and workspace-slot bytes, from `kernels/gdn/gdn_cw_p2_layout.h`.
pub mod cw_p2 {
    include!(concat!(env!("OUT_DIR"), "/gdn_cw_p2_shared.rs"));
}

/// Chunk rows C of the chunkwise cores, from `P2_C` in `kernels/gdn/gdn_cw_p2.cu`.
pub const CW_P2_CHUNK: u32 = 64;
/// Value columns per stage-H CTA and per stage-O tile, P1's s4 strip width.
pub const CW_P2_VALUE_BLOCK: u32 = 32;
/// One (chunk, head) chunkwise-P2 slot in kernel byte order: (field, bytes, writing stage); `qk` row stride is `P1_T_LD`.
pub const CW_P2_SLOT: [(&str, u64, char); 6] = [
    ("W", 64 * 128 * 2, 'A'),
    ("U", 64 * 128 * 4, 'A'),
    ("qk", 64 * 72 * 2, 'A'),
    ("Gc", 64 * 4, 'A'),
    ("Be", 64 * 4, 'A'),
    ("Sc", 64 * 4, 'A'),
];

/// Field offsets of the slot, each 256 B aligned, in the kernel's order.
pub const fn cw_p2_slot_layout() -> [(u64, u64, char); 6] {
    let mut layout = [(0u64, 0u64, '?'); 6];
    let mut off = 0u64;
    let mut i = 0;
    while i < CW_P2_SLOT.len() {
        off = (off + 255) & !255;
        let (_, bytes, writer) = CW_P2_SLOT[i];
        layout[i] = (off, bytes, writer);
        off += bytes;
        i += 1;
    }
    layout
}

/// Bytes of one slot: the six fields above.
pub const CW_P2_SLOT_BYTES: u64 = 64 * 128 * 2 + 64 * 128 * 4 + 64 * 72 * 2 + 3 * 64 * 4;
const _: () = assert!(
    CW_P2_SLOT_BYTES == cw_p2::SLOT_BYTES,
    "the chunkwise-P2 slot fields and gdn_cw_p2_layout.h disagree"
);

/// The chunkwise-P2 workspace for `max_rows`, one slot per (chunk, head).
pub const fn cw_p2_bytes(spec: &GdnSpec, max_rows: u32) -> u64 {
    let chunks = if max_rows == 0 {
        0
    } else {
        (max_rows - 1) / CW_P2_CHUNK + 1
    };
    let slot_bytes = match spec.gate_mode {
        crate::op_contract::GdnGateMode::PerHead => CW_P2_SLOT_BYTES,
        crate::op_contract::GdnGateMode::PerChannel { .. } => cw_p2::KEY_SLOT_BYTES,
    };
    (chunks as u64)
        .checked_mul(spec.hv as u64)
        .expect("GDN chunkwise-P2 slot count overflow")
        .checked_mul(slot_bytes)
        .expect("GDN chunkwise-P2 workspace overflow")
}

fn cw_p2_bytes_checked(spec: &GdnSpec, max_rows: u32) -> Result<u64> {
    let chunks = if max_rows == 0 {
        0
    } else {
        u64::from((max_rows - 1) / CW_P2_CHUNK + 1)
    };
    let slot_bytes = match spec.gate_mode {
        crate::op_contract::GdnGateMode::PerHead => CW_P2_SLOT_BYTES,
        crate::op_contract::GdnGateMode::PerChannel { .. } => cw_p2::KEY_SLOT_BYTES,
    };
    mul(mul(chunks, u64::from(spec.hv))?, slot_bytes)
}

/// The chunkwise-P2 stage ABI: field order is the argument order in `kernels/gdn/gdn_cw_p2.cu`.
#[derive(Copy, Clone)]
pub struct P2StageArgs {
    /// Scaled FP32 [M, hv, 128].
    pub q: u64,
    /// FP32 [M, hv, 128].
    pub k: u64,
    /// BF16 [M, hv, 128] rows, `v_row_stride` elements apart.
    pub v: u64,
    /// FP32 [M, hv]: gdn_beta_widen's output.
    pub beta: u64,
    /// FP32 [M, hv] per-head, or cumulative FP32 [M, hv, 128] per-channel.
    pub g: u64,
    /// The workspace slot base, or the state for stage H.
    pub ws: u64,
    /// The sequence metadata (eight i32).
    pub meta: u64,
    /// Physical row bound of the prebound plan.
    pub max_rows: i32,
    /// First row of this 64-row-aligned group.
    pub row_base: i32,
    /// Physical rows in this group, including its partial final chunk.
    pub group_rows: i32,
    /// Stage A only: the element stride between V's rows.
    pub v_row_stride: u32,
}

/// Immutable device qualification; no runtime GPU query or tuning in a forward.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct GdnPolicy {
    cw_p2: bool,
}
impl GdnPolicy {
    pub const P2: Self = Self { cw_p2: true };
    pub const fn for_device(info: &DeviceInfo) -> Self {
        Self {
            cw_p2: matches!(info.arch, crate::backend::setup::DeviceArchitecture::Cuda(sm) if sm >= 75)
                && info.sms > 0
                && info.warp == 32
                && info.max_threads >= 256
                && info.optin_shared_bytes as u64 >= cw_p2::SMEM_BYTES,
        }
    }
    /// Steps above MIN_VERIFY_ROWS use the resource-qualified chunkwise core.
    pub const fn cw_p2_for_step(self, step_rows: u32) -> bool {
        self.cw_p2 && step_rows > MIN_VERIFY_ROWS
    }
    pub const fn identity(self) -> &'static str {
        if self.cw_p2 {
            "gdn-plan-v5-c32-vs1-l2fp32-p2-compact-w32"
        } else {
            GdnSpec::PLAN_ID
        }
    }
    /// All prebound operators reuse the arena sized by the maximum complete plan layout.
    pub fn workspace(self, spec: &GdnSpec, physical_rows: u32) -> Result<WorkspaceReq> {
        let p2 = self.cw_p2_for_step(physical_rows);
        Ok(WorkspaceReq {
            bytes: GdnWorkspace::new(spec, physical_rows, p2)?.bytes,
            alignment: 256,
        })
    }
}

/// One named region of the single Engine slice; the binder allocates no workspace of its own.
#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub offset: u64,
    pub bytes: u64,
}

/// Every GDN binder intermediate with its own offset; the only source of the GDN workspace bytes.
#[derive(Clone, Copy, Debug)]
pub struct GdnWorkspace {
    /// `[R, conv_dim]` BF16 — the conv result, SiLU'd in place; there is no `act` region.
    pub conv_out: Region,
    /// `[R, hv]` BF16 — `beta = BF16(sigmoid(b))`, as emitted by `gdn_gates`.
    pub beta: Region,
    /// `[R, hv]` FP32 — the exact widen of `beta`; both cores read `const float* beta`.
    pub beta_fp32: Region,
    /// `[R, hv]` FP32 per-head decay, or `[R, hv, dv]` cumulative per-channel log-decay.
    pub g: Region,
    /// `[R, qk_heads, 128]` FP32 — Q normalized and scaled by `1/sqrt(DK)`.
    pub q_fp32: Region,
    /// `[R, qk_heads, 128]` FP32 — normalized K.
    pub k_fp32: Region,
    /// `[R, hv, 128]` FP32 — V widened.
    pub v_fp32: Region,
    /// `[R, hk, 128]` BF16 for unscaled P2 A operands; empty for expanded sources.
    pub q_bf16: Region,
    pub k_bf16: Region,
    /// P2 slots alias V after prep, or occupy one additive chunk for short plans.
    pub p2: Region,
    /// Maximum rows per P2 slot group; a multiple of 64, or zero without P2.
    pub p2_group_rows: u32,
    /// Physical head count of normalized Q/K, hk for compact P2 and hv otherwise.
    pub qk_heads: u32,
    pub bytes: u64,
    pub alignment: u64,
}

pub(crate) fn mul(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b)
        .context("GDN workspace multiplication overflow")
}
pub(crate) fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).context("GDN workspace addition overflow")
}
fn align(n: u64) -> Result<u64> {
    Ok(add(n, 255)? & !255)
}

impl GdnWorkspace {
    fn layout_regions(spec: &GdnSpec, max_rows: u32, p2: bool) -> Result<([Region; 9], u64, u32)> {
        let conv_dim = u64::from(spec.conv_dim()?);
        let rows = u64::from(max_rows);
        let hd = u64::from(spec.hv);
        let dv = u64::from(spec.dv);

        let hd_dv = mul(hd, dv)?;
        let gate_elements = if matches!(
            spec.gate_mode,
            crate::op_contract::GdnGateMode::PerChannel { .. }
        ) {
            hd_dv
        } else {
            hd
        };
        let compact = p2 && spec.hv == 48 && max_rows > MIN_VERIFY_ROWS;
        let qk_heads = if compact { spec.hk } else { spec.hv };
        let qk_width = mul(u64::from(qk_heads), u64::from(spec.dk))?;
        let rounded = if compact {
            mul(rows, mul(qk_width, 2)?)?
        } else {
            0
        };
        let sizes = [
            mul(rows, mul(conv_dim, 2)?)?,      // conv_out  BF16 [R, conv_dim]
            mul(rows, mul(hd, 2)?)?,            // beta       BF16 [R, hv]
            mul(rows, mul(hd, 4)?)?,            // beta_fp32  FP32 [R, hv]
            mul(rows, mul(gate_elements, 4)?)?, // g FP32 [R, hv] or [R, hv, dv]
            mul(rows, mul(qk_width, 4)?)?,      // q_fp32
            mul(rows, mul(qk_width, 4)?)?,      // k_fp32
            mul(rows, mul(hd_dv, 4)?)?,         // v_fp32     FP32 [R, hv, 128]
            rounded,
            rounded,
        ];
        let mut off = 0u64;
        let mut r = [Region {
            offset: 0,
            bytes: 0,
        }; 9];
        for (i, s) in sizes.iter().enumerate() {
            let padded = align(*s)?;
            r[i] = Region {
                offset: off,
                bytes: padded,
            };
            off = align(add(off, padded)?)?;
        }
        Ok((r, off, qk_heads))
    }

    /// CPU-only checked sizing; `max_rows` is a workspace capacity, not a device row count.
    pub fn new(spec: &GdnSpec, max_rows: u32, p2: bool) -> Result<Self> {
        spec.validate()?;
        ensure!(max_rows > 0, "GDN max_rows must be positive");
        let (r, off, qk_heads) = Self::layout_regions(spec, max_rows, p2)?;
        let chunk_bytes = if p2 {
            cw_p2_bytes_checked(spec, CW_P2_CHUNK)?
        } else {
            0
        };
        let (p2_region, p2_group_rows) = if p2 {
            let alias_chunks =
                (r[6].bytes / chunk_bytes).min(u64::from(max_rows.div_ceil(CW_P2_CHUNK)));
            let chunks = alias_chunks.max(1);
            (
                Region {
                    offset: if alias_chunks > 0 { r[6].offset } else { off },
                    bytes: mul(chunks, chunk_bytes)?,
                },
                u32::try_from(mul(chunks, u64::from(CW_P2_CHUNK))?)?,
            )
        } else {
            (
                Region {
                    offset: off,
                    bytes: 0,
                },
                0,
            )
        };
        let mut bytes = off.max(add(p2_region.offset, p2_region.bytes)?);
        if p2 && p2_region.offset < off {
            let row_v_bytes = mul(mul(u64::from(spec.hv), u64::from(spec.dv))?, 4)?;
            let first_alias_rows = chunk_bytes.saturating_sub(255).max(1).div_ceil(row_v_bytes);
            if first_alias_rows > 1 {
                let short_rows = u32::try_from(first_alias_rows - 1)?;
                let (_, short_off, _) = Self::layout_regions(spec, short_rows, true)?;
                bytes = bytes.max(add(short_off, chunk_bytes)?);
            }
        }
        Ok(Self {
            conv_out: r[0],
            beta: r[1],
            beta_fp32: r[2],
            g: r[3],
            q_fp32: r[4],
            k_fp32: r[5],
            v_fp32: r[6],
            q_bf16: r[7],
            k_bf16: r[8],
            p2: p2_region,
            p2_group_rows,
            qk_heads,
            bytes,
            alignment: 256,
        })
    }
}

#[cfg(test)]
#[path = "gdn_plan_tests.rs"]
mod tests;
