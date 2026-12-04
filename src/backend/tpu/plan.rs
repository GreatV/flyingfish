//! Hardware-adaptive TPU weight placement planner derived from sensed HBM and host RAM.

use super::TpuDevice;
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use std::path::Path;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

/// Hardware MXU and VMEM geometry sensed from `TpuDevice.attributes.chip_kind` once at setup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct TpuChipProfile {
    pub mxu_dim: usize,
    pub vmem_bytes: u64,
    pub vmem_score_budget_bytes: u64,
}

impl TpuChipProfile {
    /// Derives MXU and VMEM capacity from PJRT `chip_kind`; errors on unrecognized TPU generations.
    pub fn from_chip_kind(chip_kind: &str) -> Result<Self> {
        let lower = chip_kind.trim().to_ascii_lowercase();
        if lower.contains("v6") {
            Ok(Self {
                mxu_dim: 256,
                vmem_bytes: 32 * MIB,
                vmem_score_budget_bytes: 28 * MIB,
            })
        } else if lower.contains("v5 lite") || lower.contains("v5e") {
            Ok(Self {
                mxu_dim: 128,
                vmem_bytes: 16 * MIB,
                vmem_score_budget_bytes: 14 * MIB,
            })
        } else if lower.contains("v5") {
            Ok(Self {
                mxu_dim: 128,
                vmem_bytes: 32 * MIB,
                vmem_score_budget_bytes: 28 * MIB,
            })
        } else if lower.contains("v4") {
            Ok(Self {
                mxu_dim: 128,
                vmem_bytes: 16 * MIB,
                vmem_score_budget_bytes: 14 * MIB,
            })
        } else {
            bail!("unrecognized TPU chip_kind `{chip_kind}` for MXU/VMEM profile")
        }
    }
}

/// Largest divisor of `n` that does not exceed `cap`.
pub fn largest_divisor_le(n: usize, cap: usize) -> Result<usize> {
    ensure!(
        n > 0 && cap > 0,
        "largest_divisor_le requires positive args: n={n} cap={cap}"
    );
    let limit = n.min(cap);
    for d in (1..=limit).rev() {
        if n.is_multiple_of(d) {
            return Ok(d);
        }
    }
    Ok(1)
}

/// VMEM-derived FlashAttention tiling plan for TPU video DiT blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct VideoDitAttentionPlan {
    pub head_chunk: usize,
    pub q_tile: usize,
    pub k_tile: usize,
    pub score_tile_bytes: u64,
}

/// Derives `(head_chunk, q_tile, k_tile)` for video DiT attention within `profile.vmem_bytes / 4` (`4 MiB` on v5e, `8 MiB` on v6e).
pub fn select_video_dit_attention_plan(
    profile: &TpuChipProfile,
    rows: usize,
    heads: usize,
) -> Result<VideoDitAttentionPlan> {
    ensure!(
        rows > 0 && heads > 0,
        "video DiT attention plan requires positive rows ({rows}) and heads ({heads})"
    );
    let score_budget = profile.vmem_bytes / 4;
    let untiled_per_head = (rows as u64)
        .checked_mul(rows as u64)
        .and_then(|v| v.checked_mul(4))
        .unwrap_or(u64::MAX);
    if rows <= 1024
        && let Some(hc) = (1..=heads.min(4)).rev().find(|&hc| {
            heads.is_multiple_of(hc) && (hc as u64).saturating_mul(untiled_per_head) <= score_budget
        })
    {
        return Ok(VideoDitAttentionPlan {
            head_chunk: hc,
            q_tile: 0,
            k_tile: 0,
            score_tile_bytes: (hc as u64) * untiled_per_head,
        });
    }
    if rows <= 1024 {
        let q_tile = if rows > 1 {
            profile.mxu_dim.min(rows - 1)
        } else {
            0
        };
        let per_head = (q_tile as u64) * (rows as u64) * 4;
        let hc = (1..=heads.min(4))
            .rev()
            .find(|&hc| {
                heads.is_multiple_of(hc) && (hc as u64).saturating_mul(per_head) <= score_budget
            })
            .unwrap_or(1);
        return Ok(VideoDitAttentionPlan {
            head_chunk: hc,
            q_tile,
            k_tile: 0,
            score_tile_bytes: (hc as u64) * per_head,
        });
    }
    // Online-softmax Q+K tiling for long video sequences (rows > 1024).
    let max_tile = rows - 1;
    let q_candidates = [1024usize, 512, 256, 128];
    let k_candidates = [2048usize, 1024, 512, 256, 128];
    for &qt in &q_candidates {
        if qt > max_tile {
            continue;
        }
        for &kt in &k_candidates {
            if kt > max_tile {
                continue;
            }
            let per_head = (qt as u64) * (kt as u64) * 4;
            if per_head <= score_budget {
                let max_hc = (score_budget / per_head) as usize;
                let hc = largest_divisor_le(heads, max_hc.clamp(1, 4))?;
                return Ok(VideoDitAttentionPlan {
                    head_chunk: hc,
                    q_tile: qt,
                    k_tile: kt,
                    score_tile_bytes: (hc as u64) * per_head,
                });
            }
        }
    }
    let q_tile = max_tile.min(128);
    let k_tile = max_tile.min(128);
    Ok(VideoDitAttentionPlan {
        head_chunk: 1,
        q_tile,
        k_tile,
        score_tile_bytes: (q_tile as u64) * (k_tile as u64) * 4,
    })
}

/// VMEM-derived Q-tiled attention plan for 3D Video VAE decoder blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct VideoVaeAttentionPlan {
    pub head_chunk: usize,
    pub q_tile: usize,
    pub score_tile_bytes: u64,
    pub vmem_score_budget_bytes: u64,
}

/// Derives `(head_chunk, q_tile)` for Q-tiled 3D Video VAE attention within `profile.vmem_score_budget_bytes` (`14 MiB` on v5e, `28 MiB` on v6e).
pub fn select_video_vae_qtiled_plan(
    profile: &TpuChipProfile,
    batch: usize,
    tokens: usize,
    heads: usize,
) -> Result<VideoVaeAttentionPlan> {
    ensure!(
        batch > 0 && tokens > 1 && heads > 0,
        "video VAE Q-tiled plan requires batch>0, tokens>1, heads>0: b={batch} tok={tokens} h={heads}"
    );
    let budget = profile.vmem_score_budget_bytes;
    let row_bytes = (batch as u64)
        .checked_mul(tokens as u64)
        .and_then(|v| v.checked_mul(4))
        .context("video VAE score row bytes overflow")?;
    let max_valid_q = tokens - 1;
    let q_tile = [256usize, 128, 64, 32]
        .into_iter()
        .find(|&q| q <= max_valid_q && (q as u64).saturating_mul(row_bytes) <= budget)
        .unwrap_or_else(|| {
            let max_fit = (budget / row_bytes.max(1)) as usize;
            max_fit.clamp(1, max_valid_q)
        });
    let per_head = (q_tile as u64).saturating_mul(row_bytes);
    let max_hc = budget.checked_div(per_head).map_or(1, |v| v as usize);
    let head_chunk = if max_hc >= 1 {
        largest_divisor_le(heads, max_hc.min(4))?
    } else {
        1
    };
    Ok(VideoVaeAttentionPlan {
        head_chunk,
        q_tile,
        score_tile_bytes: (head_chunk as u64).saturating_mul(per_head),
        vmem_score_budget_bytes: budget,
    })
}

/// Model geometry inputs for streaming-aware 3D Video VAE tile batch selection.
#[derive(Clone, Copy, Debug)]
pub struct VideoVaeTileBatchSpec {
    pub tile_count: usize,
    pub usable_hbm_bytes: u64,
    pub total_weight_bytes: u64,
    pub single_block_bytes: u64,
    pub fixed_weight_bytes: u64,
    pub tokens: usize,
    pub dim: usize,
    pub heads: usize,
    pub ffn: usize,
    pub qtiled: bool,
}

/// Derives 3D Video VAE tile batch size within sensed HBM (including double-buffered streaming weight slots) and VMEM.
pub fn select_video_vae_tile_batch_streaming(
    profile: &TpuChipProfile,
    spec: &VideoVaeTileBatchSpec,
) -> Result<usize> {
    ensure!(
        spec.tile_count > 0 && spec.tokens > 0 && spec.dim > 0 && spec.heads > 0 && spec.ffn > 0,
        "invalid VideoVaeTileBatchSpec: {spec:?}"
    );
    let min_q_for_batch = if spec.qtiled && spec.tokens > 256 {
        profile.mxu_dim.min(128)
    } else {
        1
    };
    let vmem_cap = if spec.qtiled && spec.tokens > 256 {
        let denom = (spec.tokens as u64)
            .saturating_mul(4)
            .saturating_mul(min_q_for_batch as u64);
        ((profile.vmem_score_budget_bytes / denom.max(1)) as usize).max(1)
    } else {
        spec.tile_count
    };
    let max_b = spec.tile_count.min(vmem_cap);
    let ws_budget = spec.usable_hbm_bytes / 12;
    let min_weight_hbm = spec.total_weight_bytes.min(
        spec.fixed_weight_bytes
            .saturating_add(spec.single_block_bytes.saturating_mul(2)),
    );

    let estimate_ws = |b: usize| -> u64 {
        let b64 = b as u64;
        let t = spec.tokens as u64;
        let d = spec.dim as u64;
        let f = spec.ffn as u64;
        let per_tok = d
            .saturating_mul(4)
            .saturating_add(d.saturating_mul(6))
            .saturating_add(f.saturating_mul(6));
        let base = b64.saturating_mul(t).saturating_mul(per_tok);
        let attn = if spec.qtiled {
            profile.vmem_score_budget_bytes.saturating_mul(2)
        } else {
            b64.saturating_mul(spec.heads as u64)
                .saturating_mul(t)
                .saturating_mul(t)
                .saturating_mul(6)
        };
        base.saturating_add(attn)
            .saturating_add(128u64.saturating_mul(MIB))
    };

    let mut best_b = 1usize;
    let mut best_iters = spec.tile_count;
    for b in (1..=max_b).rev() {
        let iters = spec.tile_count.div_ceil(b);
        let ws = estimate_ws(b);
        let fits = ws <= ws_budget && min_weight_hbm.saturating_add(ws) <= spec.usable_hbm_bytes;
        if fits && (iters < best_iters || (iters == best_iters && b < best_b)) {
            best_b = b;
            best_iters = iters;
        }
    }
    Ok(best_b)
}

/// Sensed TPU device and host memory capabilities at setup.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TpuTopology {
    pub chip_kind: String,
    pub hbm_limit_bytes: u64,
    pub hbm_baseline_used_bytes: u64,
    pub host_available_bytes: u64,
    pub has_pinned_host: bool,
    pub h2d_bytes_per_s: Option<f64>,
}

impl TpuTopology {
    /// Senses HBM stats and addressable memory spaces from `dev` and cgroup-bounded host RAM.
    pub fn detect(dev: &TpuDevice, h2d_bytes_per_s: Option<f64>) -> Result<Self> {
        let stats = dev.memory_stats()?;
        let raw_limit = stats
            .bytes_limit
            .context("TPU device did not report bytes_limit")?;
        ensure!(
            raw_limit > 0,
            "TPU device reported non-positive bytes_limit={raw_limit}"
        );
        let hbm_limit_bytes = u64::try_from(raw_limit).context("bytes_limit overflows u64")?;
        let hbm_baseline_used_bytes =
            u64::try_from(stats.bytes_in_use.max(0)).context("bytes_in_use overflows u64")?;
        let host_available_bytes = crate::backend::setup::host_memory(Path::new("/"))?;
        Ok(Self {
            chip_kind: dev.attributes.chip_kind.clone(),
            hbm_limit_bytes,
            hbm_baseline_used_bytes,
            host_available_bytes,
            has_pinned_host: dev.pinned_host_memory().is_some(),
            h2d_bytes_per_s,
        })
    }

    /// Usable HBM above the baseline occupancy after reserving `max(512 MiB, hbm_limit / 16)` for XLA fragmentation.
    pub fn usable_hbm_bytes(&self) -> u64 {
        let reserve = (self.hbm_limit_bytes / 16).max(512 * MIB);
        self.hbm_limit_bytes
            .saturating_sub(self.hbm_baseline_used_bytes)
            .saturating_sub(reserve)
    }

    /// Usable host RAM for weight staging after reserving `min(host / 4, max(2 GiB, host / 8))` for OS and process.
    pub fn usable_host_bytes(&self) -> u64 {
        let quarter = self.host_available_bytes / 4;
        let eighth = self.host_available_bytes / 8;
        let reserve = eighth.max(2 * GIB).min(quarter);
        self.host_available_bytes.saturating_sub(reserve)
    }

    /// Smallest `host_available_bytes` whose `usable_host_bytes()` is at least `target_usable_bytes`.
    pub fn host_cap_for_usable_bytes(target_usable_bytes: u64) -> u64 {
        let usable = |h: u64| {
            let reserve = (h / 8).max(2 * GIB).min(h / 4);
            h.saturating_sub(reserve)
        };
        let mut h = if target_usable_bytes <= 6 * GIB {
            target_usable_bytes.saturating_mul(4).div_ceil(3)
        } else if target_usable_bytes <= 14 * GIB {
            target_usable_bytes.saturating_add(2 * GIB)
        } else {
            target_usable_bytes.saturating_mul(8).div_ceil(7)
        };
        while usable(h) < target_usable_bytes {
            h = h.saturating_add(1);
        }
        while h > 0 && usable(h - 1) >= target_usable_bytes {
            h -= 1;
        }
        h
    }
}

/// Active weight and execution workspace footprint of a transformer stack.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ModelFootprint {
    /// Persistent non-block HBM tensors (AdaLN tables, rotary tables, residual activations, heads).
    pub persistent_hbm_bytes: u64,
    /// Peak compiled HBM of one block executable (`CompiledMemoryStats.peak_memory_in_bytes`).
    pub compiled_block_peak_bytes: u64,
    /// Argument bytes included inside `compiled_block_peak_bytes` that belong to one block's weights.
    pub compiled_block_weight_arg_bytes: u64,
    /// Active streamed weight bytes per transformer block in layer order.
    pub block_weight_bytes: Vec<u64>,
}

/// Storage tier assigned to one transformer block for the denoising loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum BlockPlacement {
    HbmResident,
    PinnedHostStreamed,
    PageableHostStreamed,
    DiskStreamed,
}

/// Setup-derived per-block placement plan and accounted memory budgets.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct TpuPlacementPlan {
    pub chip_kind: String,
    pub usable_hbm_bytes: u64,
    pub usable_host_bytes: u64,
    pub exec_workspace_bytes: u64,
    pub prefetch_depth: usize,
    pub staging_hbm_bytes: u64,
    pub hbm_weight_budget_bytes: u64,
    pub hbm_resident_bytes: u64,
    pub host_staged_bytes: u64,
    pub disk_streamed_bytes: u64,
    pub blocks: Vec<BlockPlacement>,
    pub estimated_stream_s_per_step: Option<f64>,
}

impl TpuPlacementPlan {
    /// Derives the fastest placement that fits `topology` without exceeding usable HBM or host RAM. Within each group of
    /// `n` blocks of equal weight bytes, its `m` streamed blocks sit end-aligned at group member
    /// `n - 1 - (m - 1 - j) * n / m`, host tier first, so resident blocks run between them, member 0 stays resident while
    /// any member is, and every tier keeps its byte total.
    pub fn derive(topology: &TpuTopology, footprint: &ModelFootprint) -> Result<Self> {
        Self::derive_with_mode(topology, footprint, true)
    }

    /// Derives a host-streamed placement (`0` HBM-resident layers) using double-buffered HBM staging slots.
    pub fn derive_host_streamed(
        topology: &TpuTopology,
        footprint: &ModelFootprint,
    ) -> Result<Self> {
        Self::derive_with_mode(topology, footprint, false)
    }

    fn derive_with_mode(
        topology: &TpuTopology,
        footprint: &ModelFootprint,
        allow_hbm_resident: bool,
    ) -> Result<Self> {
        ensure!(
            !footprint.block_weight_bytes.is_empty(),
            "model footprint has zero transformer blocks"
        );
        let usable_hbm = topology.usable_hbm_bytes();
        let usable_host = topology.usable_host_bytes();
        let max_block = footprint
            .block_weight_bytes
            .iter()
            .copied()
            .max()
            .unwrap_or(0);
        let total_block_bytes: u64 = footprint.block_weight_bytes.iter().copied().sum();

        // Non-weight workspace of the compiled block executable plus persistent tensors.
        let compiled_non_weight = footprint
            .compiled_block_peak_bytes
            .saturating_sub(footprint.compiled_block_weight_arg_bytes);
        let exec_workspace = footprint
            .persistent_hbm_bytes
            .checked_add(compiled_non_weight)
            .context("exec_workspace_bytes overflow")?;

        let min_required_hbm = exec_workspace
            .checked_add(max_block)
            .context("minimum HBM requirement overflow")?;
        ensure!(
            min_required_hbm <= usable_hbm,
            "single block ({max_block} B) plus workspace ({exec_workspace} B) exceeds usable HBM ({usable_hbm} B) on {}",
            topology.chip_kind
        );

        // If every block fits resident in HBM alongside workspace, zero streaming slots are needed.
        let all_resident_hbm = exec_workspace
            .checked_add(total_block_bytes)
            .context("all-resident HBM sum overflow")?;
        let (prefetch_depth, staging_hbm) = if allow_hbm_resident && all_resident_hbm <= usable_hbm
        {
            (0usize, 0u64)
        } else {
            let double_buf = max_block
                .checked_mul(2)
                .context("double-buffer staging overflow")?;
            if exec_workspace.saturating_add(double_buf) <= usable_hbm {
                (2usize, double_buf)
            } else {
                (1usize, max_block)
            }
        };

        let hbm_weight_budget = if allow_hbm_resident {
            usable_hbm
                .saturating_sub(exec_workspace)
                .saturating_sub(staging_hbm)
        } else {
            0
        };
        let host_tier = if topology.has_pinned_host {
            BlockPlacement::PinnedHostStreamed
        } else {
            BlockPlacement::PageableHostStreamed
        };

        let mut blocks = Vec::with_capacity(footprint.block_weight_bytes.len());
        let mut hbm_resident_bytes = 0u64;
        let mut host_staged_bytes = 0u64;
        let mut disk_streamed_bytes = 0u64;

        for &bytes in &footprint.block_weight_bytes {
            if hbm_resident_bytes.saturating_add(bytes) <= hbm_weight_budget {
                hbm_resident_bytes += bytes;
                blocks.push(BlockPlacement::HbmResident);
            } else if host_staged_bytes.saturating_add(bytes) <= usable_host {
                host_staged_bytes += bytes;
                blocks.push(host_tier);
            } else {
                disk_streamed_bytes += bytes;
                blocks.push(BlockPlacement::DiskStreamed);
            }
        }

        let sizes: std::collections::BTreeSet<u64> =
            footprint.block_weight_bytes.iter().copied().collect();
        for size in sizes {
            let members: Vec<usize> = (0..blocks.len())
                .filter(|&i| footprint.block_weight_bytes[i] == size)
                .collect();
            let streamed: Vec<BlockPlacement> = members
                .iter()
                .map(|&i| blocks[i])
                .filter(|&placement| placement != BlockPlacement::HbmResident)
                .collect();
            if streamed.is_empty() || streamed.len() == members.len() {
                continue;
            }
            for &i in &members {
                blocks[i] = BlockPlacement::HbmResident;
            }
            let (n, m) = (members.len(), streamed.len());
            for (j, placement) in streamed.iter().enumerate() {
                blocks[members[n - 1 - (m - 1 - j) * n / m]] = *placement;
            }
        }

        let streamed_bytes = host_staged_bytes.saturating_add(disk_streamed_bytes);
        let estimated_stream_s_per_step = topology
            .h2d_bytes_per_s
            .filter(|bw| bw.is_finite() && *bw > 0.0)
            .map(|bw| streamed_bytes as f64 / bw);

        Ok(Self {
            chip_kind: topology.chip_kind.clone(),
            usable_hbm_bytes: usable_hbm,
            usable_host_bytes: usable_host,
            exec_workspace_bytes: exec_workspace,
            prefetch_depth,
            staging_hbm_bytes: staging_hbm,
            hbm_weight_budget_bytes: hbm_weight_budget,
            hbm_resident_bytes,
            host_staged_bytes,
            disk_streamed_bytes,
            blocks,
            estimated_stream_s_per_step,
        })
    }

    pub fn count(&self, placement: BlockPlacement) -> usize {
        self.blocks.iter().filter(|&&p| p == placement).count()
    }

    pub fn hbm_peak_accounted_bytes(&self) -> u64 {
        self.exec_workspace_bytes + self.staging_hbm_bytes + self.hbm_resident_bytes
    }
}

#[cfg(test)]
#[path = "plan_tests.rs"]
mod tests;
