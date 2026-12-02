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

    /// Derives hardware MXU and VMEM profile from the sensed `chip_kind`.
    pub fn chip_profile(&self) -> Result<TpuChipProfile> {
        TpuChipProfile::from_chip_kind(&self.chip_kind)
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
mod tests {
    use super::*;

    const H3_IMAGE_LAYERS: usize = 50;
    const H3_IMAGE_ACTIVE_BLOCK_BYTES: u64 = 770_725_376;
    const V5E1_RECORDED_HBM_LIMIT: u64 = 16_909_336_064;
    const V5E1_RECORDED_HOST_AVAIL: u64 = 42_181_884 * 1024;
    const V5E1_RECORDED_PINNED_H2D_BPS: f64 = 13.18 * (GIB as f64);
    const V6E1_HBM_LIMIT: u64 = 32 * GIB;
    const V5E1_HYPERFLOW_BLOCK_BYTES: [u64; 47] = [
        385_617_408,
        320_230_912,
        474_851_840,
        385_617_408,
        90_396_160,
        385_617_408,
        93_607_424,
        88_561_152,
        94_983_680,
        131_683_840,
        88_102_400,
        91_772_416,
        131_225_088,
        130_307_584,
        133_518_848,
        207_377_920,
        128_472_576,
        133_977_600,
        385_617_408,
        322_983_424,
        85_349_888,
        385_617_408,
        385_617_408,
        385_617_408,
        385_617_408,
        385_617_408,
        385_617_408,
        385_617_408,
        385_617_408,
        385_617_408,
        385_617_408,
        385_617_408,
        385_617_408,
        385_617_408,
        385_617_408,
        385_617_408,
        385_617_408,
        385_617_408,
        385_617_408,
        385_617_408,
        385_617_408,
        385_617_408,
        385_617_408,
        385_617_408,
        385_617_408,
        385_617_408,
        424_589_824,
    ];

    fn h3_image_footprint() -> ModelFootprint {
        // Persistent non-block HBM (~160 MiB: AdaLN tables, rotary, residual, norm_out/pdd)
        // plus head-chunked block executable peak (~1.4 GiB including 771 MB block weight args).
        ModelFootprint {
            persistent_hbm_bytes: 160 * MIB,
            compiled_block_peak_bytes: H3_IMAGE_ACTIVE_BLOCK_BYTES + 640 * MIB,
            compiled_block_weight_arg_bytes: H3_IMAGE_ACTIVE_BLOCK_BYTES,
            block_weight_bytes: vec![H3_IMAGE_ACTIVE_BLOCK_BYTES; H3_IMAGE_LAYERS],
        }
    }

    #[test]
    fn v5e1_plan_from_recorded_metrics_uses_hbm_and_pinned_host_without_disk_spill() -> Result<()> {
        let topo = TpuTopology {
            chip_kind: "TPU v5 lite".into(),
            hbm_limit_bytes: V5E1_RECORDED_HBM_LIMIT,
            hbm_baseline_used_bytes: 0,
            host_available_bytes: V5E1_RECORDED_HOST_AVAIL,
            has_pinned_host: true,
            h2d_bytes_per_s: Some(V5E1_RECORDED_PINNED_H2D_BPS),
        };
        let plan = TpuPlacementPlan::derive(&topo, &h3_image_footprint())?;
        assert_eq!(plan.blocks.len(), H3_IMAGE_LAYERS);
        assert_eq!(plan.prefetch_depth, 2);
        let resident = plan.count(BlockPlacement::HbmResident);
        let pinned = plan.count(BlockPlacement::PinnedHostStreamed);
        let disk = plan.count(BlockPlacement::DiskStreamed);
        assert!(
            (15..=18).contains(&resident),
            "unexpected v5e1 resident={resident}"
        );
        assert_eq!(resident + pinned, H3_IMAGE_LAYERS);
        assert_eq!(disk, 0);
        assert!(plan.hbm_peak_accounted_bytes() <= plan.usable_hbm_bytes);
        assert!(plan.host_staged_bytes <= plan.usable_host_bytes);
        // Adding one more resident block would cross hbm_weight_budget_bytes.
        assert!(
            plan.hbm_resident_bytes + H3_IMAGE_ACTIVE_BLOCK_BYTES > plan.hbm_weight_budget_bytes
        );
        assert!(plan.estimated_stream_s_per_step.is_some());
        Ok(())
    }

    #[test]
    fn v6e1_plan_keeps_majority_of_h3_image_blocks_resident() -> Result<()> {
        let topo = TpuTopology {
            chip_kind: "TPU v6e".into(),
            hbm_limit_bytes: V6E1_HBM_LIMIT,
            hbm_baseline_used_bytes: 0,
            host_available_bytes: V5E1_RECORDED_HOST_AVAIL,
            has_pinned_host: true,
            h2d_bytes_per_s: Some(V5E1_RECORDED_PINNED_H2D_BPS),
        };
        let plan = TpuPlacementPlan::derive(&topo, &h3_image_footprint())?;
        let resident = plan.count(BlockPlacement::HbmResident);
        let pinned = plan.count(BlockPlacement::PinnedHostStreamed);
        let disk = plan.count(BlockPlacement::DiskStreamed);
        assert!(
            (36..=42).contains(&resident),
            "unexpected v6e1 resident={resident}"
        );
        assert!(pinned > 0 && resident + pinned == H3_IMAGE_LAYERS);
        assert_eq!(disk, 0);
        assert_eq!(plan.prefetch_depth, 2);
        assert!(plan.hbm_peak_accounted_bytes() <= plan.usable_hbm_bytes);
        Ok(())
    }

    #[test]
    fn constrained_host_ram_spills_overflow_blocks_to_disk() -> Result<()> {
        let topo = TpuTopology {
            chip_kind: "TPU v5 lite".into(),
            hbm_limit_bytes: V5E1_RECORDED_HBM_LIMIT,
            hbm_baseline_used_bytes: 0,
            host_available_bytes: 16 * GIB,
            has_pinned_host: true,
            h2d_bytes_per_s: Some(V5E1_RECORDED_PINNED_H2D_BPS),
        };
        let plan = TpuPlacementPlan::derive(&topo, &h3_image_footprint())?;
        let resident = plan.count(BlockPlacement::HbmResident);
        let pinned = plan.count(BlockPlacement::PinnedHostStreamed);
        let disk = plan.count(BlockPlacement::DiskStreamed);
        assert!(resident > 0, "expected resident blocks");
        assert!(pinned > 0, "expected pinned_host blocks");
        assert!(disk > 0, "expected disk-spilled blocks");
        assert_eq!(resident + pinned + disk, H3_IMAGE_LAYERS);
        assert!(plan.host_staged_bytes <= plan.usable_host_bytes);
        assert!(plan.host_staged_bytes + H3_IMAGE_ACTIVE_BLOCK_BYTES > plan.usable_host_bytes);
        let streamed = pinned + disk;
        let position =
            |j: usize| H3_IMAGE_LAYERS - 1 - (streamed - 1 - j) * H3_IMAGE_LAYERS / streamed;
        let expected: Vec<BlockPlacement> = (0..H3_IMAGE_LAYERS)
            .map(
                |block| match (0..streamed).find(|&j| position(j) == block) {
                    Some(j) if j < pinned => BlockPlacement::PinnedHostStreamed,
                    Some(_) => BlockPlacement::DiskStreamed,
                    None => BlockPlacement::HbmResident,
                },
            )
            .collect();
        assert_eq!(plan.blocks, expected);
        assert_eq!(
            plan.blocks[H3_IMAGE_LAYERS - 1],
            BlockPlacement::DiskStreamed
        );
        assert_eq!(plan.blocks[0], BlockPlacement::HbmResident);
        Ok(())
    }

    #[test]
    fn interleaved_streamed_blocks_are_prefetched_three_blocks_ahead() -> Result<()> {
        let mut placements = vec![BlockPlacement::HbmResident; 31];
        placements.extend([BlockPlacement::PinnedHostStreamed; 16]);
        let count = placements.len();
        let streamed = 16;
        let mut spread = vec![BlockPlacement::HbmResident; count];
        for j in 0..streamed {
            spread[count - 1 - (streamed - 1 - j) * count / streamed] =
                BlockPlacement::PinnedHostStreamed;
        }
        let tail = super::super::dit_block::plan_prefetch_schedule(&placements, 2)?;
        let interleaved = super::super::dit_block::plan_prefetch_schedule(&spread, 2)?;
        let lead = |schedule: &[super::super::dit_block::PrefetchStep]| -> Vec<usize> {
            schedule
                .iter()
                .filter_map(|step| step.prefetch_during.map(|target| target - step.block))
                .collect()
        };
        assert_eq!(
            lead(&tail),
            [31].into_iter().chain([1; 15]).collect::<Vec<_>>()
        );
        assert_eq!(
            lead(&interleaved),
            [2].into_iter()
                .chain([3; 14])
                .chain([2])
                .collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn mixed_size_streamed_blocks_interleave_within_equal_size_groups() -> Result<()> {
        let topo = TpuTopology {
            chip_kind: "TPU v5 lite".into(),
            hbm_limit_bytes: V5E1_RECORDED_HBM_LIMIT,
            hbm_baseline_used_bytes: 0,
            host_available_bytes: V5E1_RECORDED_HOST_AVAIL,
            has_pinned_host: true,
            h2d_bytes_per_s: Some(V5E1_RECORDED_PINNED_H2D_BPS),
        };
        // Recorded block bytes and compiled peak; 1200 MiB persistent bytes reproduce the recorded 31/16 split.
        let footprint = ModelFootprint {
            persistent_hbm_bytes: 1200 * MIB,
            compiled_block_peak_bytes: 5_795_990_528,
            compiled_block_weight_arg_bytes: 474_851_840,
            block_weight_bytes: V5E1_HYPERFLOW_BLOCK_BYTES.to_vec(),
        };
        let plan = TpuPlacementPlan::derive(&topo, &footprint)?;
        assert_eq!(plan.prefetch_depth, 2);
        assert_eq!(plan.count(BlockPlacement::HbmResident), 31);
        assert_eq!(plan.count(BlockPlacement::PinnedHostStreamed), 16);
        let tier_bytes = |blocks: &[BlockPlacement], tier: BlockPlacement| -> u64 {
            blocks
                .iter()
                .zip(V5E1_HYPERFLOW_BLOCK_BYTES)
                .filter(|&(&placement, _)| placement == tier)
                .map(|(_, bytes)| bytes)
                .sum()
        };
        let prefix: u64 = V5E1_HYPERFLOW_BLOCK_BYTES[..31].iter().sum();
        assert_eq!(plan.hbm_resident_bytes, prefix);
        assert_eq!(
            tier_bytes(&plan.blocks, BlockPlacement::HbmResident),
            plan.hbm_resident_bytes
        );
        assert_eq!(
            tier_bytes(&plan.blocks, BlockPlacement::PinnedHostStreamed),
            plan.host_staged_bytes
        );
        let streamed: Vec<usize> = (0..plan.blocks.len())
            .filter(|&i| plan.blocks[i] != BlockPlacement::HbmResident)
            .collect();
        assert_eq!(
            streamed,
            [
                3, 18, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 45, 46
            ]
        );
        let schedule = super::super::dit_block::plan_prefetch_schedule(&plan.blocks, 2)?;
        let leads: Vec<usize> = schedule
            .iter()
            .filter_map(|step| step.prefetch_during.map(|target| target - step.block))
            .collect();
        assert_eq!(
            leads,
            [3, 15, 4]
                .into_iter()
                .chain([2; 11])
                .chain([1, 1])
                .collect::<Vec<_>>()
        );
        let mut crossed = plan.blocks.clone();
        crossed.swap(3, 20);
        assert_ne!(
            tier_bytes(&crossed, BlockPlacement::HbmResident),
            plan.hbm_resident_bytes
        );
        Ok(())
    }

    #[test]
    fn all_resident_model_needs_zero_staging_slots_and_impossible_hbm_errors() -> Result<()> {
        let small = ModelFootprint {
            persistent_hbm_bytes: 160 * MIB,
            compiled_block_peak_bytes: H3_IMAGE_ACTIVE_BLOCK_BYTES + 640 * MIB,
            compiled_block_weight_arg_bytes: H3_IMAGE_ACTIVE_BLOCK_BYTES,
            block_weight_bytes: vec![H3_IMAGE_ACTIVE_BLOCK_BYTES; 8],
        };
        let topo = TpuTopology {
            chip_kind: "TPU v5 lite".into(),
            hbm_limit_bytes: V5E1_RECORDED_HBM_LIMIT,
            hbm_baseline_used_bytes: 0,
            host_available_bytes: V5E1_RECORDED_HOST_AVAIL,
            has_pinned_host: true,
            h2d_bytes_per_s: None,
        };
        let plan = TpuPlacementPlan::derive(&topo, &small)?;
        assert_eq!(plan.prefetch_depth, 0);
        assert_eq!(plan.staging_hbm_bytes, 0);
        assert_eq!(plan.count(BlockPlacement::HbmResident), 8);

        let tiny_hbm = TpuTopology {
            hbm_limit_bytes: 1024 * MIB,
            ..topo
        };
        assert!(TpuPlacementPlan::derive(&tiny_hbm, &small).is_err());
        Ok(())
    }

    #[test]
    fn host_cap_for_usable_bytes_forces_exact_disk_spill_on_v5e1_and_v6e1() -> Result<()> {
        let cases = [
            (
                "TPU v5 lite",
                V5E1_RECORDED_HBM_LIMIT,
                V5E1_RECORDED_HOST_AVAIL,
            ),
            ("TPU v6e", V6E1_HBM_LIMIT, 169 * GIB),
        ];
        for (chip_kind, hbm_limit_bytes, host_available_bytes) in cases {
            let topo = TpuTopology {
                chip_kind: chip_kind.into(),
                hbm_limit_bytes,
                hbm_baseline_used_bytes: 0,
                host_available_bytes,
                has_pinned_host: true,
                h2d_bytes_per_s: Some(V5E1_RECORDED_PINNED_H2D_BPS),
            };
            let base = TpuPlacementPlan::derive(&topo, &h3_image_footprint())?;
            let host_blocks = base.count(BlockPlacement::PinnedHostStreamed)
                + base.count(BlockPlacement::PageableHostStreamed);
            assert!(host_blocks >= 3, "{chip_kind}: host_blocks={host_blocks}");
            let target_usable = (host_blocks - 3) as u64 * H3_IMAGE_ACTIVE_BLOCK_BYTES;
            let cap = TpuTopology::host_cap_for_usable_bytes(target_usable);
            let forced_topo = TpuTopology {
                host_available_bytes: topo.host_available_bytes.min(cap),
                ..topo
            };
            let forced = TpuPlacementPlan::derive(&forced_topo, &h3_image_footprint())?;
            assert_eq!(
                forced.count(BlockPlacement::DiskStreamed),
                3,
                "{chip_kind}: expected 3 DiskStreamed blocks, got {}",
                forced.count(BlockPlacement::DiskStreamed)
            );
            assert_eq!(
                forced.count(BlockPlacement::HbmResident),
                base.count(BlockPlacement::HbmResident)
            );
        }
        Ok(())
    }

    #[test]
    fn host_streamed_conditioner_plan_uses_pinned_host_on_v6e1_and_spills_on_v5e1() -> Result<()> {
        let layer_bytes = 975_196_672u64;
        let cond_fp = ModelFootprint {
            persistent_hbm_bytes: 32 * MIB,
            compiled_block_peak_bytes: layer_bytes + 128 * MIB,
            compiled_block_weight_arg_bytes: layer_bytes,
            block_weight_bytes: vec![layer_bytes; 50],
        };
        let v6e1 = TpuTopology {
            chip_kind: "TPU v6 lite".into(),
            hbm_limit_bytes: V6E1_HBM_LIMIT,
            hbm_baseline_used_bytes: 0,
            host_available_bytes: 169 * GIB,
            has_pinned_host: true,
            h2d_bytes_per_s: None,
        };
        let p6 = TpuPlacementPlan::derive_host_streamed(&v6e1, &cond_fp)?;
        assert_eq!(p6.prefetch_depth, 2);
        assert_eq!(p6.count(BlockPlacement::HbmResident), 0);
        assert_eq!(p6.count(BlockPlacement::PinnedHostStreamed), 50);
        assert_eq!(p6.count(BlockPlacement::DiskStreamed), 0);
        assert!(p6.hbm_peak_accounted_bytes() <= p6.usable_hbm_bytes);

        let v5e1 = TpuTopology {
            chip_kind: "TPU v5 lite".into(),
            hbm_limit_bytes: V5E1_RECORDED_HBM_LIMIT,
            hbm_baseline_used_bytes: 0,
            host_available_bytes: V5E1_RECORDED_HOST_AVAIL,
            has_pinned_host: true,
            h2d_bytes_per_s: Some(V5E1_RECORDED_PINNED_H2D_BPS),
        };
        let p5 = TpuPlacementPlan::derive_host_streamed(&v5e1, &cond_fp)?;
        assert_eq!(p5.prefetch_depth, 2);
        assert_eq!(p5.count(BlockPlacement::HbmResident), 0);
        assert_eq!(p5.count(BlockPlacement::PinnedHostStreamed), 38);
        assert_eq!(p5.count(BlockPlacement::DiskStreamed), 12);
        assert!(p5.host_staged_bytes <= p5.usable_host_bytes);
        assert!(p5.host_staged_bytes + layer_bytes > p5.usable_host_bytes);
        Ok(())
    }

    #[test]
    fn tpu_host_memory_respects_cgroup_v2_limit_below_memavailable() -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "ff-tpu-cgroup-host-mem-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
        let proc_self = root.join("proc/self");
        let cgroup_leaf = root.join("sys/fs/cgroup/ff-tpu-scope");
        std::fs::create_dir_all(&proc_self)?;
        std::fs::create_dir_all(&cgroup_leaf)?;

        let result = (|| -> Result<()> {
            // Host MemAvailable = 64 GiB, cgroup v2 memory.max = 10 GiB with 0 charged.
            let mem_avail_kib = 64u64 * 1024 * 1024;
            let cgroup_cap = 10 * GIB;
            std::fs::write(
                root.join("proc/meminfo"),
                format!("MemTotal: {mem_avail_kib} kB\nMemAvailable: {mem_avail_kib} kB\n"),
            )?;
            std::fs::write(proc_self.join("cgroup"), "0::/ff-tpu-scope\n")?;
            std::fs::write(
                proc_self.join("mountinfo"),
                "29 24 0:26 / /sys/fs/cgroup rw,nosuid - cgroup2 cgroup2 rw\n",
            )?;
            std::fs::write(
                proc_self.join("limits"),
                "Limit Soft Limit Hard Limit Units\nMax resident set unlimited unlimited bytes\n",
            )?;
            std::fs::write(cgroup_leaf.join("memory.max"), format!("{cgroup_cap}\n"))?;
            std::fs::write(cgroup_leaf.join("memory.current"), "0\n")?;
            std::fs::write(cgroup_leaf.join("memory.stat"), "file 0\nshmem 0\n")?;

            let bounded = crate::backend::setup::host_memory(&root)?;
            assert_eq!(bounded, cgroup_cap);

            let topo_bounded = TpuTopology {
                chip_kind: "TPU v5 lite".into(),
                hbm_limit_bytes: V5E1_RECORDED_HBM_LIMIT,
                hbm_baseline_used_bytes: 0,
                host_available_bytes: bounded,
                has_pinned_host: true,
                h2d_bytes_per_s: None,
            };
            let topo_unbounded = TpuTopology {
                host_available_bytes: 64 * GIB,
                ..topo_bounded.clone()
            };
            let plan_bounded = TpuPlacementPlan::derive(&topo_bounded, &h3_image_footprint())?;
            let plan_unbounded = TpuPlacementPlan::derive(&topo_unbounded, &h3_image_footprint())?;
            assert!(plan_bounded.host_staged_bytes <= plan_bounded.usable_host_bytes);
            assert!(plan_bounded.count(BlockPlacement::DiskStreamed) > 0);
            assert_eq!(plan_unbounded.count(BlockPlacement::DiskStreamed), 0);
            Ok(())
        })();
        let _ = std::fs::remove_dir_all(&root);
        result
    }

    #[test]
    fn chip_profile_and_video_dit_plan_scale_v5e_vs_v6e_vmem_and_cut_kv_rereads() -> Result<()> {
        let v5e = TpuChipProfile::from_chip_kind("TPU v5 lite")?;
        assert_eq!(v5e.mxu_dim, 128);
        assert_eq!(v5e.vmem_bytes, 16 * MIB);
        assert_eq!(v5e.vmem_score_budget_bytes, 14 * MIB);

        let v6e = TpuChipProfile::from_chip_kind("TPU v6e")?;
        assert_eq!(v6e.mxu_dim, 256);
        assert_eq!(v6e.vmem_bytes, 32 * MIB);
        assert_eq!(v6e.vmem_score_budget_bytes, 28 * MIB);
        assert_eq!(TpuChipProfile::from_chip_kind("TPU v6 lite")?, v6e);
        assert!(TpuChipProfile::from_chip_kind("TPU v99 unknown").is_err());

        // Checked head_chunk divisor avoids crashes on non-power-of-two head counts (e.g. 56, 28, 12, 15).
        assert_eq!(largest_divisor_le(56, 4)?, 4);
        assert_eq!(largest_divisor_le(15, 8)?, 5);
        assert_eq!(largest_divisor_le(13, 8)?, 1);
        assert!(largest_divisor_le(0, 4).is_err());

        // 5s video (R=34000) and 14.375s video (R=106301): q_tile=1024 cuts K/V rereads 4x vs old q_tile=256.
        let p5_5s = select_video_dit_attention_plan(&v5e, 34_000, 56)?;
        assert_eq!(
            (p5_5s.head_chunk, p5_5s.q_tile, p5_5s.k_tile),
            (1, 1024, 1024)
        );
        assert_eq!(p5_5s.score_tile_bytes, 4 * MIB);

        let p6_5s = select_video_dit_attention_plan(&v6e, 34_000, 56)?;
        assert_eq!(
            (p6_5s.head_chunk, p6_5s.q_tile, p6_5s.k_tile),
            (1, 1024, 2048)
        );
        assert_eq!(p6_5s.score_tile_bytes, 8 * MIB);

        let p6_14s = select_video_dit_attention_plan(&v6e, 106_301, 56)?;
        assert_eq!(
            (p6_14s.head_chunk, p6_14s.q_tile, p6_14s.k_tile),
            (1, 1024, 2048)
        );
        let old_q_tiles = 106_301usize.div_ceil(256);
        let new_q_tiles = 106_301usize.div_ceil(p6_14s.q_tile);
        assert_eq!(old_q_tiles, 416);
        assert_eq!(new_q_tiles, 104);
        assert_eq!(old_q_tiles / new_q_tiles, 4);
        Ok(())
    }

    #[test]
    fn video_vae_v6e_unlocks_qtile_256_and_streaming_batch_avoids_batch1_collapse() -> Result<()> {
        let v5e = TpuChipProfile::from_chip_kind("TPU v5 lite")?;
        let v6e = TpuChipProfile::from_chip_kind("TPU v6e")?;

        // v6e 28 MiB VMEM score budget unlocks q_tile=256 at B=14, tok=1797 (24.57 MiB <= 28 MiB).
        let vae_v6 = select_video_vae_qtiled_plan(&v6e, 14, 1797, 32)?;
        assert_eq!((vae_v6.head_chunk, vae_v6.q_tile), (1, 256));
        assert!(vae_v6.score_tile_bytes <= v6e.vmem_score_budget_bytes);

        // High-token batch on v5e steps down to q_tile=64 instead of overflowing 14 MiB VMEM at q_tile=128.
        let vae_v5_big = select_video_vae_qtiled_plan(&v5e, 14, 3500, 32)?;
        assert_eq!(vae_v5_big.q_tile, 64);
        assert!(vae_v5_big.score_tile_bytes <= v5e.vmem_score_budget_bytes);

        // Resident session with reserved HBM: weights (5.8 GiB) exceed 4 GiB remaining HBM -> blocks spill
        // to pinned host, yet streaming-aware tile_batch keeps batching instead of collapsing to 1.
        let single_blk = 160 * MIB;
        let total_w = single_blk * 36 + 64 * MIB;
        let b_stream = select_video_vae_tile_batch_streaming(
            &v6e,
            &VideoVaeTileBatchSpec {
                tile_count: 28,
                usable_hbm_bytes: 5 * GIB,
                total_weight_bytes: total_w,
                single_block_bytes: single_blk,
                fixed_weight_bytes: 64 * MIB,
                tokens: 1797,
                dim: 2048,
                heads: 32,
                ffn: 8192,
                qtiled: true,
            },
        )?;
        assert!(
            b_stream >= 2,
            "expected non-1 streaming tile_batch, got {b_stream}"
        );

        // Huge non-qtiled token counts saturate instead of wrapping u64 workspace estimates.
        let b_huge = select_video_vae_tile_batch_streaming(
            &v6e,
            &VideoVaeTileBatchSpec {
                tile_count: 8,
                usable_hbm_bytes: 5 * GIB,
                total_weight_bytes: 64 * MIB,
                single_block_bytes: 16 * MIB,
                fixed_weight_bytes: 16 * MIB,
                tokens: 1 << 30,
                dim: 2048,
                heads: 32,
                ffn: 8192,
                qtiled: false,
            },
        )?;
        assert_eq!(b_huge, 1);
        Ok(())
    }
}
