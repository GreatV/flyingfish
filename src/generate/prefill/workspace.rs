use super::Plan;
use anyhow::{Context, Result, ensure};
use serde::Serialize;

/// Shared budget input for models with persistent mixer state and per-operator scratch.
/// `free_after_resident` is sampled after weights, KV/state and layer arena allocation;
/// they are recorded in the ledger but are not subtracted a second time.
#[derive(Debug, Serialize)]
pub struct WorkspaceBudget {
    pub plan: Plan,
    pub operator_workspace_bytes: usize,
    pub planned_transient_bytes: usize,
    pub accounting: &'static str,
}
#[derive(Clone, Copy, Debug)]
pub struct WorkspaceRequest {
    pub capacity: usize,
    pub requested: Option<usize>,
    pub free_after_resident: usize,
    pub total: usize,
    pub alignment: usize,
    pub row_bytes: usize,
    pub fixed_transient_bytes: usize,
}
impl WorkspaceBudget {
    /// `workspace(rows)` must be monotone and include every simultaneously live
    /// operator temporary, with alignment. Sequential operators contribute their max.
    /// `select` bounds the DEFAULT chunk only; an explicit `requested` chunk is
    /// admitted as given, up to the same row limit.
    pub fn new(
        request: WorkspaceRequest,
        workspace: impl Fn(usize) -> Result<usize>,
        select: impl FnOnce(usize) -> Result<usize>,
    ) -> Result<Self> {
        Self::with_reserve(request, request.total / 16, 1, workspace, select)
    }

    fn with_reserve(
        request: WorkspaceRequest,
        reserve: usize,
        minimum_rows: usize,
        workspace: impl Fn(usize) -> Result<usize>,
        select: impl FnOnce(usize) -> Result<usize>,
    ) -> Result<Self> {
        let WorkspaceRequest {
            capacity,
            requested,
            free_after_resident,
            total,
            alignment,
            row_bytes,
            fixed_transient_bytes,
        } = request;
        ensure!(
            capacity > 0 && alignment > 0 && row_bytes > 0 && free_after_resident <= total,
            "invalid workspace budget"
        );
        ensure!(
            minimum_rows > 0 && minimum_rows <= capacity,
            "workspace row floor {minimum_rows} outside capacity {capacity}"
        );
        let available = free_after_resident.checked_sub(reserve).with_context(|| {
            format!("VRAM reserve {reserve} exceeds free memory {free_after_resident}")
        })?;
        let bytes = |rows: usize| -> Result<usize> {
            let operator_bytes = workspace(rows)?;
            rows.max(minimum_rows)
                .checked_mul(row_bytes)
                .and_then(|v| v.checked_add(fixed_transient_bytes))
                .and_then(|v| v.checked_add(operator_bytes))
                .context("workspace byte count overflow")
        };
        let one_row = bytes(1)?;
        ensure!(
            one_row <= available,
            "workspace cannot fit one row: required={one_row} available={available} row_bytes={row_bytes} fixed_bytes={fixed_transient_bytes}"
        );
        let (mut low, mut high) = (1usize, capacity);
        while low < high {
            let mid = low + (high - low).div_ceil(2);
            if bytes(mid)? <= available {
                low = mid;
            } else {
                high = mid - 1;
            }
        }
        let row_limit = low;
        let chunk = if let Some(n) = requested {
            ensure!(
                n > 0 && n <= row_limit,
                "requested chunk {n} exceeds exact workspace budget: capacity={capacity} row_limit={row_limit} available_bytes={available} row_bytes={row_bytes} fixed_transient_bytes={fixed_transient_bytes}"
            );
            n
        } else {
            let admitted = if row_limit < alignment {
                row_limit
            } else {
                let tiles = row_limit / alignment;
                alignment * (1usize << (usize::BITS - 1 - tiles.leading_zeros()))
            };
            let selected = select(admitted)?;
            ensure!(
                selected > 0
                    && selected <= admitted
                    && (selected == admitted || selected.is_multiple_of(alignment)),
                "default chunk selection must preserve admission and alignment"
            );
            selected
        };
        let scratch = workspace(chunk)?;
        Ok(Self {
            plan: Plan {
                chunk,
                requested_chunk: requested,
                free_bytes: free_after_resident,
                reserve_bytes: reserve,
                row_bytes,
                row_limit,
                alignment,
            },
            operator_workspace_bytes: scratch,
            planned_transient_bytes: bytes(chunk)?,
            accounting: "free_after_resident",
        })
    }
}

/// Candidate row domains and measured resources before expert-slot allocation.
#[derive(Clone, Copy, Debug)]
pub struct ExpertWorkspaceRequest {
    pub mixer: WorkspaceRequest,
    pub span_rows: u32,
    pub wave_rows: u32,
    pub wave_workspace_bytes: usize,
    pub device_headroom_bytes: usize,
    /// CPU/disk scratch, pinned staging, runtime state and measured host headroom.
    pub host_fixed_bytes: u64,
    pub prefill_staging_slots: u32,
    pub disk_ring_slots: u32,
}

#[derive(Debug)]
pub struct ExpertWorkspaceBudget {
    pub mixer: WorkspaceBudget,
    pub workspace_rows: usize,
    /// Whole tail slots borrowed at the candidate's span bound.
    pub borrowed_slots: u32,
    pub candidate: crate::experts::plan::SpanCandidate,
}

#[derive(Debug)]
#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub(crate) struct ExpertSpanLayout {
    pub rows: u32,
    pub residual: std::ops::Range<usize>,
    pub normalized: std::ops::Range<usize>,
    pub contributions: std::ops::Range<usize>,
    pub done: std::ops::Range<usize>,
    pub ids: std::ops::Range<usize>,
    pub weights: std::ops::Range<usize>,
    pub active: std::ops::Range<usize>,
    pub bytes: usize,
}

#[cfg(any(feature = "cuda", feature = "rocm", test))]
impl ExpertSpanLayout {
    pub fn validate_wave(&self, wave_rows: u32, workspace_rows: usize) -> Result<()> {
        ensure!(
            wave_rows > 0 && wave_rows <= self.rows && wave_rows as usize <= workspace_rows,
            "expert wave_rows={wave_rows} exceed span_rows={} or workspace_rows={workspace_rows}",
            self.rows
        );
        Ok(())
    }

    pub fn new(
        reserves: &crate::experts::plan::Reserves,
        geometry: crate::experts::catalogue::ExpertGeometry,
        slot_bytes: u64,
        rows: u32,
    ) -> Result<Self> {
        ensure!(rows > 0, "zero expert span rows={rows}");
        let hidden = u64::from(geometry.hidden) * 2;
        let choices = u64::from(geometry.top_k);
        ensure!(
            hidden > 0
                && choices > 0
                && reserves.residual_row_bytes == hidden
                && reserves.normalized_row_bytes == hidden
                && reserves.contribution_row_bytes == hidden * choices
                && reserves.done_row_bytes == choices * 4
                && reserves.route_row_bytes == choices * (4 + 2 + 4),
            "expert span reserves disagree with geometry={geometry:?} rows={rows}"
        );
        let mut bytes = 0usize;
        let mut region = |row_bytes: u64| -> Result<std::ops::Range<usize>> {
            let first = bytes
                .checked_add(15)
                .context("expert span alignment overflow")?
                & !15;
            let count = usize::try_from(
                row_bytes
                    .checked_mul(u64::from(rows))
                    .context("expert span region overflow")?,
            )?;
            bytes = first
                .checked_add(count)
                .context("expert span extent overflow")?;
            Ok(first..bytes)
        };
        let residual = region(reserves.residual_row_bytes)?;
        let normalized = region(reserves.normalized_row_bytes)?;
        let contributions = region(reserves.contribution_row_bytes)?;
        let done = region(reserves.done_row_bytes)?;
        let ids = region(choices * 4)?;
        let weights = region(choices * 2)?;
        drop(region);
        if weights.len() % 16 != 0 {
            bytes = bytes
                .checked_add(15)
                .context("expert span weight padding overflow")?
                & !15;
        }
        let mut region = |row_bytes: u64| -> Result<std::ops::Range<usize>> {
            let first = bytes
                .checked_add(15)
                .context("expert span alignment overflow")?
                & !15;
            let count = usize::try_from(
                row_bytes
                    .checked_mul(u64::from(rows))
                    .context("expert span region overflow")?,
            )?;
            bytes = first
                .checked_add(count)
                .context("expert span extent overflow")?;
            Ok(first..bytes)
        };
        let active = region(choices * 4)?;
        let raw = reserves.span_bytes(rows)?;
        let slot = slot_bytes;
        ensure!(
            slot.is_multiple_of(16) && bytes as u64 <= raw.div_ceil(slot) * slot,
            "aligned expert span bytes={bytes} exceed borrowed bytes={} raw={raw}",
            raw.div_ceil(slot) * slot
        );
        Ok(Self {
            rows,
            residual,
            normalized,
            contributions,
            done,
            ids,
            weights,
            active,
            bytes,
        })
    }
}

impl ExpertWorkspaceBudget {
    pub fn new(
        request: ExpertWorkspaceRequest,
        geometry: crate::experts::catalogue::ExpertGeometry,
        slot_bytes: u64,
        mixer_workspace: impl Fn(usize) -> Result<usize>,
        select: impl FnOnce(usize) -> Result<usize>,
    ) -> Result<Self> {
        use crate::experts::plan::{Reserves, SpanCandidate, span_borrow_slots};
        let ExpertWorkspaceRequest {
            mut mixer,
            span_rows,
            wave_rows,
            wave_workspace_bytes,
            device_headroom_bytes,
            host_fixed_bytes,
            prefill_staging_slots,
            disk_ring_slots,
        } = request;
        ensure!(
            mixer.free_after_resident <= mixer.total,
            "expert free-after-resident bytes {} exceed total bytes {}",
            mixer.free_after_resident,
            mixer.total
        );
        ensure!(
            geometry.layers > 0
                && geometry.experts > 0
                && geometry.hidden > 0
                && geometry.intermediate > 0
                && geometry.top_k > 0
                && geometry.top_k <= geometry.experts,
            "invalid expert workspace geometry: {geometry:?}"
        );
        ensure!(
            span_rows > 0 && span_rows as usize <= mixer.capacity,
            "expert span rows {span_rows} outside capacity {}",
            mixer.capacity
        );
        ensure!(
            wave_rows > 0 && wave_rows <= span_rows,
            "expert wave rows {wave_rows} outside span {span_rows}"
        );
        let hidden_bytes = u64::from(geometry.hidden) * 2;
        let choices = u64::from(geometry.top_k);
        let mut reserves = Reserves {
            device_fixed_bytes: 0,
            host_fixed_bytes,
            residual_row_bytes: hidden_bytes,
            normalized_row_bytes: hidden_bytes,
            contribution_row_bytes: hidden_bytes
                .checked_mul(choices)
                .context("expert contribution row overflow")?,
            done_row_bytes: choices * size_of::<u32>() as u64,
            // ids i32, weights BF16 and final-active u32.
            route_row_bytes: choices
                * (size_of::<i32>() + size_of::<half::bf16>() + size_of::<u32>()) as u64,
            prefill_staging_slots,
            disk_ring_slots,
        };
        let staging_bytes = reserves.persistent_bytes(slot_bytes)?;
        let span_bytes = reserves.span_bytes(span_rows)?;
        let borrowed_slots = span_borrow_slots(&reserves, slot_bytes, span_rows, span_rows)?;
        let routed_slots = u64::from(geometry.layers) * u64::from(geometry.experts);
        ensure!(
            u64::from(borrowed_slots) + u64::from(geometry.layers) <= routed_slots,
            "span bytes {span_bytes} borrow {borrowed_slots} slots, leaving fewer than one per layer: routed_slots={routed_slots} layers={}",
            geometry.layers
        );
        let borrowed_bytes = u64::from(borrowed_slots)
            .checked_mul(slot_bytes)
            .context("borrowed expert slot extent overflow")?;
        // Decode retains one contribution/done row and two route snapshots.
        let decode_mailbox_bytes = choices
            .checked_mul(
                2 * (size_of::<i32>()
                    + size_of::<half::bf16>()
                    + size_of::<u32>()
                    + size_of::<u64>()) as u64,
            )
            .and_then(|n| n.checked_add(reserves.contribution_row_bytes))
            .and_then(|n| n.checked_add(reserves.done_row_bytes))
            .context("decode mailbox extent overflow")?;
        let minimum_experts = u64::from(geometry.layers)
            .checked_mul(slot_bytes)
            .context("minimum expert capacity overflow")?;
        let withheld = usize::try_from(
            borrowed_bytes
                .checked_add(staging_bytes)
                .and_then(|n| n.checked_add(minimum_experts))
                .and_then(|n| n.checked_add(decode_mailbox_bytes))
                .context("expert workspace reservation overflow")?,
        )?;
        mixer.free_after_resident = mixer.free_after_resident.checked_sub(withheld).with_context(|| {
            format!(
                "borrowed span slots {borrowed_bytes} plus staging {staging_bytes}, minimum slots {minimum_experts} and decode mailboxes {decode_mailbox_bytes} exceed free bytes {}",
                mixer.free_after_resident
            )
        })?;
        mixer.capacity = span_rows as usize;
        let mixer = WorkspaceBudget::with_reserve(
            mixer,
            device_headroom_bytes,
            wave_rows as usize,
            |rows| Ok(mixer_workspace(rows)?.max(wave_workspace_bytes)),
            select,
        )
        .with_context(|| {
            format!(
                "expert mixer/wave admission failed: span_rows={span_rows} wave_rows={wave_rows} borrowed_slots={borrowed_slots} minimum_expert_bytes={minimum_experts} headroom_bytes={device_headroom_bytes}"
            )
        })?;
        let workspace_rows = mixer.plan.chunk.max(wave_rows as usize);
        reserves.device_fixed_bytes = u64::try_from(
            mixer
                .planned_transient_bytes
                .checked_add(device_headroom_bytes)
                .context("expert fixed reserve overflow")?,
        )?
        .checked_add(decode_mailbox_bytes)
        .context("expert fixed decode reserve overflow")?;
        Ok(Self {
            mixer,
            workspace_rows,
            borrowed_slots,
            candidate: SpanCandidate {
                span_rows,
                wave_rows,
                reserves,
            },
        })
    }

    pub fn select(
        inputs: &crate::experts::plan::PlanInputs<'_>,
        prefill_rows: u32,
        candidates: &[Self],
    ) -> Result<(
        usize,
        crate::experts::plan::Capacity,
        crate::experts::plan::Admission,
    )> {
        Self::select_with_peer(inputs, None, prefill_rows, candidates)
    }

    pub fn select_with_peer(
        inputs: &crate::experts::plan::PlanInputs<'_>,
        peer: Option<crate::experts::plan::PeerInputs<'_>>,
        prefill_rows: u32,
        candidates: &[Self],
    ) -> Result<(
        usize,
        crate::experts::plan::Capacity,
        crate::experts::plan::Admission,
    )> {
        use crate::experts::plan::{Admission, admission_budget, select_span_with_peer};
        let budget_bytes_per_token = admission_budget(
            &inputs.geometry,
            inputs.service,
            inputs.h2d_bytes_per_second,
            inputs.d2h_bytes_per_second,
            inputs.copy_engines,
        )?;
        let mut admission = Admission {
            budget_bytes_per_token,
        };
        let span_candidates = candidates
            .iter()
            .map(|budget| budget.candidate.clone())
            .collect::<Vec<_>>();
        let (index, mut capacity) = select_span_with_peer(
            inputs,
            admission.hard_cap(inputs.layout.slot_bytes())?,
            prefill_rows,
            &span_candidates,
            peer,
        )?;
        if capacity.gpu0_layers < inputs.geometry.layers {
            admission.budget_bytes_per_token = admission_budget(
                &crate::experts::catalogue::ExpertGeometry {
                    layers: capacity.gpu0_layers,
                    ..inputs.geometry
                },
                inputs.service,
                inputs.h2d_bytes_per_second,
                inputs.d2h_bytes_per_second,
                inputs.copy_engines,
            )?;
            let (_, updated) = select_span_with_peer(
                inputs,
                admission.hard_cap(inputs.layout.slot_bytes())?,
                prefill_rows,
                &span_candidates[index..=index],
                peer,
            )?;
            capacity = updated;
        }
        Ok((index, capacity, admission))
    }
}
