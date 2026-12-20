//! Cohorts write caller-owned weighted BF16 contributions and done bits.
//! Grouped GEMMs use opA=T/opB=N over native [2I, H] and [H, I] expert weights.
//! Count/scan/permute stage one host count read and two pointer-table uploads per cohort.
//! Finish runs the shared FFN and one combine after every contribution is complete.
#[cfg(test)]
mod tests;

#[cfg(feature = "cuda")]
pub(crate) mod w4a8_sm120;
#[cfg(feature = "cuda")]
pub(crate) mod w4a8_sm89;
#[cfg(feature = "cuda")]
pub(crate) mod w4a8_sm90;
use crate::backend::gpu::contracts::Scratch;
use crate::backend::gpu::contracts::Tensor;
use crate::backend::gpu::contracts::TensorMut;
use crate::backend::gpu::cubin;
#[cfg(feature = "rocm")]
use crate::backend::gpu::ops::blas::Blas as CudaBlas;
use crate::backend::gpu::ops::common::grid;
use crate::backend::gpu::{
    CudaContext, CudaEvent, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr,
    PinnedHostSlice, PushKernelArg,
};
use crate::backend::setup::DeviceArchitecture;
use crate::experts::catalogue::{ExpertGeometry, ExpertLayout, Fp8Slot};
use crate::model_spec::ExpertFormat;
use anyhow::{Context, Result, ensure};
#[cfg(feature = "cuda")]
use cudarc::{
    cublas::{CudaBlas, sys as bs},
    driver::sys as ds,
};
use half::bf16;
use std::{
    any::TypeId,
    sync::{Arc, Mutex},
};

use crate::backend::gpu::ops::moe::combine::CombineOps;
use crate::backend::gpu::ops::moe::combine::MoeCombine;
use crate::backend::gpu::ops::moe::combine::MoeCombineResidual;
use crate::backend::gpu::ops::moe::combine::MoeCombineRouted;
use crate::backend::gpu::ops::moe::combine::MoeJoinRouted;
use crate::backend::gpu::ops::moe::combine::MoeJoinRoutedResidual;

const BLOCK_THREADS: u32 = 256;
/// One 256-thread tile contains sixteen independent sixteen-lane dots.
pub(crate) const LANE16_ROWS: u32 = BLOCK_THREADS / 16;
/// Native W8A16 grouped GEMM tile extent along packed rows.
pub(crate) const W8A16_TILE_ROWS: u32 = 64;
#[cfg(feature = "rocm")]
const COMPACT_TILE_CAPACITY: usize = 65_536;
pub(crate) const MAX_EXPERTS: usize = 1024;
const MAX_TOP_K: usize = 32;
/// Region alignment inside the scratch buffer.
const REGION: u64 = 256;
/// cuBLAS BF16 pointer rule: (k*2)%16==0 needs 16B, (k*2)%4==0 needs 4B.
const ALIGN_BYTES: u64 = 16;
const ALIGN_MIN_BYTES: u64 = 4;
const D2H_WINDOW_WORDS: usize = d2h_window_words(MAX_EXPERTS);
/// A/B/C pointers and row counts, one problem per active expert plus shared entries.
pub(crate) const GEMM1_PTR_WORDS: usize = 4 * (MAX_EXPERTS + 2);
pub(crate) const GEMM2_PTR_WORDS: usize = 4 * (MAX_EXPERTS + 1);
/// Upper bound of per-GEMM groups: one per same-count run plus the shared
/// group.
const MAX_GROUPS: usize = MAX_EXPERTS + 2;

/// Caller-owned contribution/done buffers survive cohorts; inputs stay immutable until stream completion.
#[derive(Debug)]
pub(crate) struct MoePrefillContribute<'a, W = bf16> {
    pub mask_from_slots: bool,
    pub expert_inter: u32,
    /// Host-packed `(cohort, base, active)` wave expectation checked at the count sync.
    pub wave: Option<(usize, u32, u32)>,
    pub wait_copy: Option<&'a CudaEvent>,
    pub reader_event: Option<&'a CudaEvent>,
    /// Whole-span counts at most LANE16_ROWS use the CPU arithmetic form in every wave.
    pub cpu_arithmetic: &'a [bool],
    /// Native FP8 tables carry the six-slice slot base in both pointer arrays.
    pub fp8_slot: Option<&'a Fp8Slot>,
    pub x: Tensor<bf16, 2>,
    pub ids: Tensor<i32, 2>,
    pub weights: Tensor<W, 2>,
    /// `[rows, top_k]` THIS cohort's assignment mask.
    pub active: Tensor<u32, 2>,
    pub assignment_gen: Option<Tensor<u64, 2>>,
    /// `[experts]` device addresses of each expert's fused gate/up blocks.
    pub slots_gate_up: Tensor<u64, 1>,
    /// `[experts]` device addresses of each expert's down blocks.
    pub slots_down: Tensor<u64, 1>,
    pub slot_valid: Tensor<u32, 1>,
    pub slot_generation: Tensor<u64, 1>,
    /// `[experts]` host snapshot of the slot addresses for the grouped calls.
    pub slots_gate_up_host: &'a [u64],
    pub slots_down_host: &'a [u64],
    pub shared_gate: Tensor<bf16, 2>,
    pub shared_up: Tensor<bf16, 2>,
    pub shared_down: Tensor<bf16, 2>,
    pub shared_expert_gate: Option<Tensor<bf16, 1>>,
    /// CALLER-OWNED `[rows, top_k, hidden]` weighted BF16 contributions.
    pub contributions: Tensor<bf16, 3>,
    /// CALLER-OWNED `[rows, top_k]` done bits (zeroed by the first cohort).
    pub done: TensorMut<u32, 2>,
}

/// The wrapper input: the cohort fields plus the output `y`.
#[derive(Debug)]
#[cfg(test)]
pub(crate) struct MoePrefill<'a> {
    pub expert_inter: u32,
    pub x: Tensor<bf16, 2>,
    pub ids: Tensor<i32, 2>,
    pub active: Tensor<u32, 2>,
    pub weights: Tensor<bf16, 2>,
    pub slots_gate_up: Tensor<u64, 1>,
    pub slots_down: Tensor<u64, 1>,
    pub slot_valid: Tensor<u32, 1>,
    pub slot_generation: Tensor<u64, 1>,
    pub assignment_gen: Tensor<u64, 2>,
    /// `[experts]` device addresses of each expert's fused gate/up blocks.
    /// Immutable until the stream completes.
    pub slots_gate_up_host: &'a [u64],
    /// `[experts]` device addresses of each expert's down blocks.
    /// Immutable until the stream completes.
    pub slots_down_host: &'a [u64],
    pub shared_gate: Tensor<bf16, 2>,
    pub shared_up: Tensor<bf16, 2>,
    pub shared_down: Tensor<bf16, 2>,
    pub shared_expert_gate: Option<Tensor<bf16, 1>>,
    pub contributions: Tensor<bf16, 3>,
    pub done: TensorMut<u32, 2>,
    pub y: TensorMut<bf16, 2>,
}

/// The join input: caller-owned contributions and done bits accumulated by
/// any mix of contribute cohorts (GPU, streamed, CPU) plus the final-active
/// union; `prefill_finish` runs the shared FFN, the sigmoid gate and the
/// single combine. No routed arithmetic runs here and `done` is never
/// written.
#[derive(Debug)]
pub(crate) struct MoePrefillFinish {
    pub expert_inter: u32,
    pub x: Tensor<bf16, 2>,
    pub ids: Tensor<i32, 2>,
    /// `[rows, top_k]` the completed assignment union the combine checks
    /// `done` against.
    pub final_active: Tensor<u32, 2>,
    /// CALLER-OWNED `[rows, top_k, hidden]` weighted BF16 contributions.
    pub contributions: Tensor<bf16, 3>,
    /// CALLER-OWNED `[rows, top_k]` done bits, one per completed choice.
    pub done: Tensor<u32, 2>,
    /// Slot-table length the caller's buffers were built against; sets the
    /// scratch region offsets.
    pub experts: u32,
    pub shared_gate: Tensor<bf16, 2>,
    pub shared_up: Tensor<bf16, 2>,
    pub shared_down: Tensor<bf16, 2>,
    pub shared_expert_gate: Option<Tensor<bf16, 1>>,
    pub y: TensorMut<bf16, 2>,
}

#[derive(Debug)]
pub(crate) struct PrefillPlan {
    rows: u32,
    top_k: u32,
    experts: u32,
    hidden: u32,
    inter: u32,
    shared_inter: u32,
    assignments: u64,
    layout: PrefillLayout,
}

type NamedSpan = (&'static str, u64, u64);

fn extent<T: Copy, const R: usize>(name: &'static str, t: &Tensor<T, R>) -> NamedSpan {
    // Tensor validation bounds the last strided element inside the backing allocation.
    let last: u64 = t
        .shape
        .iter()
        .zip(t.stride)
        .map(|(&n, stride)| u64::from(n - 1) * stride)
        .sum();
    (name, t.ptr, (last + 1) * size_of::<T>() as u64)
}

fn separate(a: NamedSpan, b: NamedSpan) -> Result<()> {
    ensure!(
        crate::backend::gpu::contracts::spans_disjoint(a.1, a.2, b.1, b.2)?,
        "MoE prefill writable spans overlap: {} and {}",
        a.0,
        b.0
    );
    Ok(())
}

impl MoePrefillFinish {
    fn check_readers(&self, writer: NamedSpan) -> Result<()> {
        for reader in [
            extent("x", &self.x),
            extent("ids", &self.ids),
            extent("final_active", &self.final_active),
            extent("done", &self.done),
            extent("contributions", &self.contributions),
            extent("shared_gate", &self.shared_gate),
            extent("shared_up", &self.shared_up),
            extent("shared_down", &self.shared_down),
        ] {
            separate(writer, reader)?;
        }
        if let Some(t) = &self.shared_expert_gate {
            separate(writer, extent("shared_expert_gate", t))?;
        }
        Ok(())
    }

    fn check_scratch(&self, scratch: &Scratch, bytes: u64) -> Result<()> {
        scratch.validate(bytes)?;
        let used = ("scratch", scratch.ptr, bytes);
        self.check_readers(used)?;
        separate(used, extent("y", &self.y.read()))
    }

    pub(crate) fn validate(&self) -> Result<PrefillPlan> {
        self.x.validate()?;
        let (rows, hidden) = (self.x.shape[0], self.x.shape[1]);
        ensure!(
            self.x.stride == [u64::from(hidden), 1],
            "moe prefill finish x must be a dense [rows, hidden] view (shape {:?})",
            self.x.shape
        );
        self.ids.validate()?;
        let top_k = self.ids.shape[1];
        ensure!(
            self.ids.shape == [rows, top_k] && self.ids.stride == [u64::from(top_k), 1],
            "moe prefill finish ids must be dense [rows, top_k] (shape {:?})",
            self.ids.shape
        );
        for (t, name) in [(&self.final_active, "final_active"), (&self.done, "done")] {
            t.validate()?;
            ensure!(
                t.shape == [rows, top_k] && t.stride == [u64::from(top_k), 1],
                "moe prefill finish {name} must be dense [rows, top_k] (shape {:?})",
                t.shape
            );
        }
        self.contributions.validate()?;
        ensure!(
            self.contributions.shape == [rows, top_k, hidden]
                && self.contributions.stride[2] == 1
                && self.contributions.stride[1] == u64::from(hidden)
                && self.contributions.stride[0] == u64::from(top_k) * u64::from(hidden),
            "moe prefill finish contributions must be dense [rows, top_k, hidden] (shape {:?})",
            self.contributions.shape
        );
        let shared_inter = self.shared_gate.shape[0];
        for (t, name) in [
            (&self.shared_gate, "shared_gate"),
            (&self.shared_up, "shared_up"),
        ] {
            t.validate()?;
            ensure!(
                t.shape == [shared_inter, hidden] && t.stride == [u64::from(hidden), 1],
                "moe prefill finish {name} must be dense [shared_inter, hidden] (shape {:?})",
                t.shape
            );
        }
        self.shared_down.validate()?;
        ensure!(
            self.shared_down.shape == [hidden, shared_inter]
                && self.shared_down.stride == [u64::from(shared_inter), 1],
            "moe prefill finish shared_down must be dense [hidden, shared_inter] (shape {:?})",
            self.shared_down.shape
        );
        ensure!(
            hidden.is_multiple_of(2) && shared_inter.is_multiple_of(8),
            "moe prefill finish hidden {hidden} must be even and shared inter {shared_inter} must be a multiple of 8"
        );
        if let Some(gate) = &self.shared_expert_gate {
            gate.validate()?;
            ensure!(
                gate.shape == [hidden] && gate.stride == [1],
                "moe prefill finish shared gate must be dense [hidden]"
            );
        }
        self.y.read().validate()?;
        ensure!(
            self.y.read().shape == [rows, hidden] && self.y.read().stride == [u64::from(hidden), 1],
            "moe prefill finish y must be a dense [rows, hidden] view (shape {:?})",
            self.y.read().shape
        );
        self.check_readers(extent("y", &self.y.read()))?;
        ensure!(
            (1..=MAX_EXPERTS).contains(&(self.experts as usize)),
            "moe prefill finish experts {} outside [1, {}]",
            self.experts,
            MAX_EXPERTS
        );
        let layout = prefill_layout_mixed(
            rows as usize,
            rows as usize,
            top_k as usize,
            self.experts as usize,
            hidden as usize,
            (self.expert_inter as usize, shared_inter as usize),
            (None, crate::model_spec::RoutedWeightBoundary::AfterDownBf16),
        )?;
        Ok(PrefillPlan {
            rows,
            top_k,
            experts: self.experts,
            hidden,
            inter: shared_inter,
            shared_inter,
            assignments: u64::from(rows) * u64::from(top_k),
            layout,
        })
    }
}

impl<W: Copy + 'static> MoePrefillContribute<'_, W> {
    fn check_readers(&self, writer: NamedSpan) -> Result<()> {
        for reader in [
            extent("x", &self.x),
            extent("ids", &self.ids),
            extent("weights", &self.weights),
            extent("active", &self.active),
            extent("slots_gate_up", &self.slots_gate_up),
            extent("slots_down", &self.slots_down),
            extent("slot_valid", &self.slot_valid),
            extent("slot_generation", &self.slot_generation),
            extent("shared_gate", &self.shared_gate),
            extent("shared_up", &self.shared_up),
            extent("shared_down", &self.shared_down),
        ] {
            separate(writer, reader)?;
        }
        if let Some(t) = &self.shared_expert_gate {
            separate(writer, extent("shared_expert_gate", t))?;
        }
        if let Some(t) = &self.assignment_gen {
            separate(writer, extent("assignment_gen", t))?;
        }
        Ok(())
    }

    fn check_scratch(&self, scratch: &Scratch, bytes: u64) -> Result<()> {
        scratch.validate(bytes)?;
        let used = ("scratch", scratch.ptr, bytes);
        self.check_readers(used)?;
        separate(used, extent("contributions", &self.contributions))?;
        separate(used, extent("done", &self.done.read()))
    }

    pub(crate) fn validate(
        &self,
        routed_weight: crate::model_spec::RoutedWeightBoundary,
    ) -> Result<PrefillPlan> {
        ensure!(
            TypeId::of::<W>() == TypeId::of::<bf16>() || TypeId::of::<W>() == TypeId::of::<f32>(),
            "unsupported route weight type"
        );
        ensure!(
            TypeId::of::<W>() != TypeId::of::<f32>()
                || (self.fp8_slot.is_none()
                    && routed_weight
                        == crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16),
            "FP32 route weights require FP32 down output before contribution rounding"
        );
        self.x.validate()?;
        let (rows, hidden) = (self.x.shape[0], self.x.shape[1]);
        ensure!(
            self.x.stride == [u64::from(hidden), 1],
            "moe prefill x must be dense [rows, hidden] (stride {:?}, hidden {hidden})",
            self.x.stride
        );
        self.ids.validate()?;
        self.active.validate()?;
        self.weights.validate()?;
        ensure!(
            self.mask_from_slots == self.assignment_gen.is_none(),
            "moe prefill assignment generation must be present exactly for explicit masks"
        );
        if let Some(generation) = &self.assignment_gen {
            generation.validate()?;
        }
        let top_k = self.ids.shape[1];
        ensure!(
            self.ids.shape == [rows, top_k]
                && self.ids.stride == [u64::from(top_k), 1]
                && self.active.shape == [rows, top_k]
                && self.active.stride == [u64::from(top_k), 1]
                && self.weights.shape == [rows, top_k]
                && self.weights.stride == [u64::from(top_k), 1]
                && self
                    .assignment_gen
                    .as_ref()
                    .is_none_or(|generation| generation.shape == [rows, top_k]
                        && generation.stride == [u64::from(top_k), 1]),
            "moe prefill ids/active/weights/assignment_gen must be dense [rows, top_k] views (top_k {top_k})"
        );
        let experts = self.slot_valid.shape[0];
        ensure!(
            self.cpu_arithmetic.len() == experts as usize,
            "moe prefill CPU arithmetic mask length={} experts={experts}",
            self.cpu_arithmetic.len()
        );
        self.slots_gate_up.validate()?;
        self.slots_down.validate()?;
        self.slot_valid.validate()?;
        self.slot_generation.validate()?;
        ensure!(
            self.slots_gate_up.shape == [experts]
                && self.slots_gate_up.stride == [1]
                && self.slots_down.shape == [experts]
                && self.slots_down.stride == [1]
                && self.slot_valid.shape == [experts]
                && self.slot_valid.stride == [1]
                && self.slot_generation.shape == [experts]
                && self.slot_generation.stride == [1],
            "moe prefill slot tables must be dense [experts] views (experts {experts})"
        );
        ensure!(
            self.slots_gate_up_host.len() == experts as usize
                && self.slots_down_host.len() == experts as usize,
            "moe prefill host slot tables must hold one pointer per expert (gate_up {}, down {}, experts {experts})",
            self.slots_gate_up_host.len(),
            self.slots_down_host.len()
        );
        let shared_inter = self.shared_gate.shape[0];
        let inter = self.expert_inter;
        self.shared_gate.validate()?;
        self.shared_up.validate()?;
        self.shared_down.validate()?;
        if let Some(gate) = &self.shared_expert_gate {
            gate.validate()?;
        }
        ensure!(
            self.shared_gate.shape == [shared_inter, hidden]
                && self.shared_gate.stride == [u64::from(hidden), 1]
                && self.shared_up.shape == [shared_inter, hidden]
                && self.shared_up.stride == [u64::from(hidden), 1]
                && self.shared_down.shape == [hidden, shared_inter]
                && self.shared_down.stride == [u64::from(shared_inter), 1]
                && self
                    .shared_expert_gate
                    .as_ref()
                    .is_none_or(|gate| gate.shape == [hidden] && gate.stride == [1]),
            "moe prefill shared expert layout mismatch (inter {shared_inter}, hidden {hidden})"
        );
        self.contributions.validate()?;
        ensure!(
            self.contributions.shape == [rows, top_k, hidden]
                && self.contributions.stride[2] == 1
                && self.contributions.stride[1] == u64::from(hidden)
                && self.contributions.stride[0] == u64::from(top_k) * u64::from(hidden),
            "moe prefill contributions must be dense [rows, top_k, hidden] (shape {:?}, top_k {top_k}, hidden {hidden})",
            self.contributions.shape
        );
        self.done.read().validate()?;
        ensure!(
            self.done.read().shape == [rows, top_k]
                && self.done.read().stride == [u64::from(top_k), 1],
            "moe prefill done must be a dense [rows, top_k] view (shape {:?}, top_k {top_k})",
            self.done.read().shape
        );
        ensure!(
            experts as usize <= MAX_EXPERTS,
            "moe prefill expert count {experts} above the stage capacity 1024"
        );
        ensure!(
            top_k >= 1 && top_k as usize <= MAX_TOP_K,
            "moe prefill top_k {top_k} outside [1,32]"
        );
        ensure!(
            hidden.is_multiple_of(2) && inter.is_multiple_of(8) && shared_inter.is_multiple_of(8),
            "moe prefill hidden {hidden} must be even and inter {inter} and shared inter {shared_inter} must be multiples of 8 for cuBLAS BF16 and vectorized silu_mul alignment"
        );
        ensure!(
            u64::from(hidden) <= i32::MAX as u64
                && u64::from(inter) <= i32::MAX as u64
                && u64::from(shared_inter) <= i32::MAX as u64,
            "moe prefill hidden {hidden}, inter {inter}, or shared inter {shared_inter} exceeds the cuBLAS grouped i32 leading dims"
        );
        let assignments = u64::from(rows) * u64::from(top_k);
        ensure!(
            assignments <= i32::MAX as u64,
            "moe prefill assignment count {assignments} exceeds i32"
        );
        let silu_routed = assignments * u64::from(inter);
        let silu_shared = u64::from(rows) * u64::from(shared_inter);
        ensure!(
            silu_routed <= i32::MAX as u64 && silu_shared <= i32::MAX as u64,
            "moe prefill activation elements assignments*inter {silu_routed} and rows*inter {silu_shared} exceed the silu_mul flat-grid index"
        );
        let done = extent("done", &self.done.read());
        let contributions = extent("contributions", &self.contributions);
        self.check_readers(done)?;
        self.check_readers(contributions)?;
        separate(done, contributions)?;
        let active_rows = match self.wave {
            Some((cohort, base, expected_active)) => {
                ensure!(
                    u64::from(expected_active) <= assignments,
                    "moe prefill cohort={cohort} base={base} rows={rows} host-packed active={expected_active} exceeds wave assignments={assignments}"
                );
                (expected_active as usize).div_ceil(top_k as usize)
            }
            None => rows as usize,
        };
        let layout = prefill_layout_mixed(
            active_rows,
            rows as usize,
            top_k as usize,
            experts as usize,
            hidden as usize,
            (inter as usize, shared_inter as usize),
            (self.fp8_slot, routed_weight),
        )?;
        Ok(PrefillPlan {
            rows,
            top_k,
            experts,
            hidden,
            inter,
            shared_inter,
            assignments,
            layout,
        })
    }
}

#[cfg(test)]
impl MoePrefill<'_> {
    fn validate_y(&self, plan: &PrefillPlan) -> Result<()> {
        let (rows, hidden) = (plan.rows, plan.hidden);
        self.y.read().validate()?;
        ensure!(
            self.y.read().shape == [rows, hidden] && self.y.read().stride == [u64::from(hidden), 1],
            "moe prefill y must be a dense [rows, hidden] view (shape {:?}, hidden {hidden})",
            self.y.read().shape
        );
        Ok(())
    }
}

/// Scratch regions, byte offsets from the scratch base, each 256-aligned.
/// `pos_of`, `y_perm` and `shared_out` are read back by the gate's scatter
/// and join cells.
#[derive(Debug)]
pub(crate) struct PrefillLayout {
    counts: u64,
    active_total: u64,
    offsets: u64,
    cursor: u64,
    pub(crate) pos_of: u64,
    pub(crate) compact_active: u64,
    compact_capacity: usize,
    pub(super) x_perm: u64,
    pub(crate) h1: u64,
    pub(crate) act: u64,
    pub(crate) y_perm: u64,
    h1s: u64,
    act_s: u64,
    pub(crate) shared_out: u64,
    scale: u64,
    bytes: u64,
}

/// Persistent pinned host bytes reserved by PrefillOps::new: one D2H
/// window plus the two GEMM pointer mirrors.
pub fn stage_host_pinned_bytes() -> u64 {
    (D2H_WINDOW_WORDS * 4 + (GEMM1_PTR_WORDS + GEMM2_PTR_WORDS) * 8) as u64
}

/// Persistent device bytes for GEMM pointer blocks and count/retirement state.
pub fn stage_device_bytes() -> u64 {
    ((GEMM1_PTR_WORDS + GEMM2_PTR_WORDS) * 8 + (MAX_EXPERTS + 2) * 4) as u64
}

#[cfg(test)]
pub(crate) fn prefill_scratch_bytes(
    rows: usize,
    contribute_rows: usize,
    top_k: usize,
    experts: usize,
    hidden: usize,
    inter: usize,
    fp8_slot: Option<&Fp8Slot>,
) -> Result<u64> {
    prefill_scratch_bytes_mixed(
        rows,
        contribute_rows,
        top_k,
        experts,
        hidden,
        (inter, inter),
        fp8_slot,
    )
}

#[cfg(test)]
pub(crate) fn prefill_scratch_bytes_mixed(
    rows: usize,
    contribute_rows: usize,
    top_k: usize,
    experts: usize,
    hidden: usize,
    intermediates: (usize, usize),
    fp8_slot: Option<&Fp8Slot>,
) -> Result<u64> {
    prefill_scratch_bytes_mixed_with_boundary(
        rows,
        contribute_rows,
        top_k,
        experts,
        hidden,
        intermediates,
        (
            fp8_slot,
            crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
        ),
    )
}

pub(crate) fn prefill_scratch_bytes_mixed_with_boundary(
    rows: usize,
    contribute_rows: usize,
    top_k: usize,
    experts: usize,
    hidden: usize,
    intermediates: (usize, usize),
    arithmetic: (Option<&Fp8Slot>, crate::model_spec::RoutedWeightBoundary),
) -> Result<u64> {
    prefill_layout_mixed(
        rows,
        contribute_rows,
        top_k,
        experts,
        hidden,
        intermediates,
        arithmetic,
    )
    .map(|layout| layout.bytes)
}

fn region(at: &mut u64, elements: usize, element_bytes: u64) -> Result<u64> {
    let len = (elements as u64)
        .checked_mul(element_bytes)
        .context("moe prefill scratch size overflow")?;
    let off = *at;
    *at = at
        .checked_add(len)
        .and_then(|v| v.checked_add(REGION - 1))
        .context("moe prefill scratch size overflow")?
        & !(REGION - 1);
    Ok(off)
}

#[cfg(test)]
pub(crate) fn prefill_layout(
    rows: usize,
    contribute_rows: usize,
    top_k: usize,
    experts: usize,
    hidden: usize,
    inter: usize,
    fp8_slot: Option<&Fp8Slot>,
) -> Result<PrefillLayout> {
    prefill_layout_mixed(
        rows,
        contribute_rows,
        top_k,
        experts,
        hidden,
        (inter, inter),
        (
            fp8_slot,
            crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
        ),
    )
}

pub(crate) fn prefill_layout_mixed(
    rows: usize,
    contribute_rows: usize,
    top_k: usize,
    experts: usize,
    hidden: usize,
    intermediates: (usize, usize),
    arithmetic: (Option<&Fp8Slot>, crate::model_spec::RoutedWeightBoundary),
) -> Result<PrefillLayout> {
    let (fp8_slot, routed_weight) = arithmetic;
    let (inter, shared_inter) = intermediates;
    ensure!(
        contribute_rows >= rows,
        "moe prefill contribute_rows={contribute_rows} below wave rows={rows}"
    );
    let assignments = rows
        .checked_mul(top_k)
        .context("moe prefill assignment overflow")?;
    let contribute_assignments = contribute_rows
        .checked_mul(top_k)
        .context("moe prefill contribute assignment overflow")?;
    let routed_hidden = assignments
        .checked_mul(hidden)
        .context("moe prefill hidden extent overflow")?;
    let routed_inter = assignments
        .checked_mul(inter)
        .context("moe prefill intermediate extent overflow")?;
    let routed_gate_up = routed_inter
        .checked_mul(2)
        .context("moe prefill gate-up extent overflow")?;
    let shared_inter_extent = rows
        .checked_mul(shared_inter)
        .context("moe prefill shared intermediate overflow")?;
    let shared_gate_up = shared_inter_extent
        .checked_mul(2)
        .context("moe prefill shared gate-up overflow")?;
    let shared_hidden = rows
        .checked_mul(hidden)
        .context("moe prefill shared hidden overflow")?;
    let mut at = 0u64;
    let offsets = region(
        &mut at,
        experts
            .checked_add(1)
            .context("moe prefill expert extent overflow")?,
        4,
    )?;
    let counts = region(&mut at, experts, 4)?;
    let active_total = region(&mut at, 1, 4)?;
    let cursor = region(&mut at, experts, 4)?;
    let pos_of = region(&mut at, contribute_assignments, 4)?;
    let compact_active = region(&mut at, assignments, 4)?;
    let phase_base = at;
    let x_perm = region(&mut at, routed_hidden.max(routed_inter), 2)?;
    let act = x_perm;
    let mut gate_end = at;
    let h1 = region(&mut gate_end, routed_gate_up, 2)?;
    let y_perm_bytes = if fp8_slot.is_none()
        && routed_weight == crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16
    {
        4
    } else {
        2
    };
    let y_perm = region(&mut at, routed_hidden, y_perm_bytes)?;
    let routed_end = at.max(gate_end);
    at = phase_base;
    let h1s = region(&mut at, shared_gate_up, 2)?;
    let act_s = region(&mut at, shared_inter_extent, 2)?;
    let shared_out = region(&mut at, shared_hidden, 2)?;
    let scale = region(&mut at, rows, 2)?;
    if let Some(slot) = fp8_slot {
        ensure!(
            hidden.is_multiple_of(128) && inter.is_multiple_of(64),
            "unsupported native expert GEMM shape hidden={hidden} intermediate={inter}: output channels must be multiples of 128 and K multiples of 64"
        );
        let geometry = ExpertGeometry {
            first_layer: 0,
            layers: 1,
            experts: u32::try_from(experts)?,
            hidden: u32::try_from(hidden)?,
            intermediate: u32::try_from(inter)?,
            top_k: u32::try_from(top_k)?,
        };
        ensure!(
            ExpertLayout::new(ExpertFormat::Fp8W8a16, &geometry)?
                == ExpertLayout::Fp8W8a16(slot.clone()),
            "FP8 prefill slot layout differs from geometry"
        );
    }
    Ok(PrefillLayout {
        counts,
        active_total,
        offsets,
        cursor,
        pos_of,
        compact_active,
        compact_capacity: assignments,
        x_perm,
        h1,
        act,
        y_perm,
        h1s,
        act_s,
        shared_out,
        scale,
        bytes: at.max(routed_end),
    })
}

/// Word distance from offsets[E] to the aligned counts region.
const fn counts_word(experts: usize) -> usize {
    (experts + 1).next_multiple_of(REGION as usize / 4) - experts
}

pub(super) const fn d2h_window_words(experts: usize) -> usize {
    counts_word(experts) + experts.next_multiple_of(REGION as usize / 4) + 1
}

pub(super) fn read_count_window(words: &[i32], experts: usize) -> Result<(&[i32], u64)> {
    ensure!(
        words.len() == d2h_window_words(experts),
        "invalid MoE count window extent"
    );
    let active_total = words[words.len() - 1];
    ensure!(
        words[0] == active_total && active_total >= 0,
        "moe prefill scan total {} disagrees with active total {active_total}",
        words[0]
    );
    let first = counts_word(experts);
    Ok((&words[first..first + experts], active_total as u64))
}

#[cfg(any(test, not(feature = "cuda")))]
pub(crate) fn rocm_tensor_min_rows(hidden: u32, inter: u32, has_fp8_slot: bool) -> i32 {
    if has_fp8_slot || (hidden.is_multiple_of(64) && inter.is_multiple_of(64)) {
        1
    } else {
        i32::MAX
    }
}

/// Tensor-core problems precede CPU-form or cutoff-small problems, each ordered by count then id.
pub(crate) fn problem_order_min_rows(
    counts: &[i32],
    cpu_arithmetic: &[bool],
    min_tensor_rows: i32,
    order: &mut Vec<u32>,
) -> usize {
    order.clear();
    order.extend((0..counts.len() as u32).filter(|&e| counts[e as usize] > 0));
    let small = |e: u32| cpu_arithmetic[e as usize] || counts[e as usize] < min_tensor_rows;
    order.sort_unstable_by_key(|&e| (small(e), counts[e as usize], e));
    order.partition_point(|&e| !small(e))
}

/// Tensor-core problems precede CPU-form problems, each ordered by count then id.
#[cfg(any(test, feature = "cuda"))]
pub(crate) fn problem_order(counts: &[i32], cpu_arithmetic: &[bool], order: &mut Vec<u32>) {
    let _ = problem_order_min_rows(counts, cpu_arithmetic, 1, order);
}

/// Consecutive same-count runs of the problem order as (count, run length).
pub(crate) fn group_runs(order: &[u32], counts: &[i32], runs: &mut Vec<(u32, u32)>) {
    runs.clear();
    for &e in order {
        let count = counts[e as usize] as u32;
        match runs.last_mut() {
            Some(last) if last.0 == count => last.1 += 1,
            _ => runs.push((count, 1)),
        }
    }
}

/// One grouped-GEMM group's problem shape.
struct GemmShape {
    m: u32,
    n: u32,
    k: u32,
    lda: u32,
    ldb: u32,
    ldc: u32,
    size: u32,
}

/// Per-group host arrays of one grouped-GEMM call.
struct GemmArrays {
    m: Vec<i32>,
    n: Vec<i32>,
    k: Vec<i32>,
    lda: Vec<i32>,
    ldb: Vec<i32>,
    ldc: Vec<i32>,
    size: Vec<i32>,
}

impl GemmArrays {
    fn push(&mut self, g: GemmShape) {
        let GemmShape {
            m,
            n,
            k,
            lda,
            ldb,
            ldc,
            size,
        } = g;
        self.m.push(m as i32);
        self.n.push(n as i32);
        self.k.push(k as i32);
        self.lda.push(lda as i32);
        self.ldb.push(ldb as i32);
        self.ldc.push(ldc as i32);
        self.size.push(size as i32);
    }

    fn clear(&mut self) {
        self.m.clear();
        self.n.clear();
        self.k.clear();
        self.lda.clear();
        self.ldb.clear();
        self.ldc.clear();
        self.size.clear();
    }
}

/// Host staging reused across prefill calls: the pinned D2H window, the
/// pinned [A|B|C] pointer mirrors with their device blocks, and the host
/// vectors the problem sizes and pointers are rebuilt into. Every capacity
/// is bounded by `MAX_EXPERTS`; `MoePrefill::validate` rejects larger expert
/// counts by name and the copy helpers bound-check each transfer.
struct Stage {
    d2h: PinnedHostSlice<i32>,
    gemm1_host: PinnedHostSlice<u64>,
    gemm1_dev: CudaSlice<u64>,
    gemm2_host: PinnedHostSlice<u64>,
    gemm2_dev: CudaSlice<u64>,
    #[cfg(feature = "rocm")]
    compact_tiles: CudaSlice<u32>,
    gemm1_copy_done: CudaEvent,
    gemm2_copy_done: CudaEvent,
    order: Vec<u32>,
    runs: Vec<(u32, u32)>,
    offsets: Vec<i32>,
    arrays: GemmArrays,
    #[cfg(feature = "cuda")]
    transa: Vec<bs::cublasOperation_t>,
    #[cfg(feature = "cuda")]
    transb: Vec<bs::cublasOperation_t>,
    #[cfg(feature = "cuda")]
    alpha: Vec<f32>,
    #[cfg(feature = "cuda")]
    beta: Vec<f32>,
}

impl Stage {
    fn new(ctx: &Arc<CudaContext>, stream: &Arc<CudaStream>) -> Result<Self> {
        #[cfg(feature = "cuda")]
        let event_flags = ds::CUevent_flags::CU_EVENT_DISABLE_TIMING;
        #[cfg(feature = "rocm")]
        let event_flags = 2;
        // SAFETY: the stage owns its pinned mirrors and initializes every transmitted word before upload.
        let stage = unsafe {
            Stage {
                d2h: ctx.alloc_pinned_with_flags::<i32>(D2H_WINDOW_WORDS, 0)?,
                gemm1_host: ctx.alloc_pinned_with_flags::<u64>(GEMM1_PTR_WORDS, 0)?,
                gemm1_dev: stream.alloc_zeros::<u64>(GEMM1_PTR_WORDS)?,
                gemm2_host: ctx.alloc_pinned_with_flags::<u64>(GEMM2_PTR_WORDS, 0)?,
                gemm2_dev: stream.alloc_zeros::<u64>(GEMM2_PTR_WORDS)?,
                #[cfg(feature = "rocm")]
                compact_tiles: stream.alloc_zeros::<u32>(COMPACT_TILE_CAPACITY)?,
                gemm1_copy_done: ctx.new_event(Some(event_flags))?,
                gemm2_copy_done: ctx.new_event(Some(event_flags))?,
                order: Vec::with_capacity(MAX_EXPERTS),
                runs: Vec::with_capacity(MAX_EXPERTS),
                offsets: Vec::with_capacity(MAX_EXPERTS),
                arrays: GemmArrays {
                    m: Vec::with_capacity(MAX_GROUPS),
                    n: Vec::with_capacity(MAX_GROUPS),
                    k: Vec::with_capacity(MAX_GROUPS),
                    lda: Vec::with_capacity(MAX_GROUPS),
                    ldb: Vec::with_capacity(MAX_GROUPS),
                    ldc: Vec::with_capacity(MAX_GROUPS),
                    size: Vec::with_capacity(MAX_GROUPS),
                },
                #[cfg(feature = "cuda")]
                transa: vec![bs::cublasOperation_t::CUBLAS_OP_T; MAX_GROUPS],
                #[cfg(feature = "cuda")]
                transb: vec![bs::cublasOperation_t::CUBLAS_OP_N; MAX_GROUPS],
                #[cfg(feature = "cuda")]
                alpha: vec![1f32; MAX_GROUPS],
                #[cfg(feature = "cuda")]
                beta: vec![0f32; MAX_GROUPS],
            }
        };
        Ok(stage)
    }
}

/// Activation mode 2 selects tanh-GELU with two BF16 roundings.
fn fused_act_mode(rounding: crate::model_spec::SwigluRounding) -> Result<i32> {
    use crate::model_spec::SwigluRounding as R;
    Ok(match rounding {
        R::Twice => 0,
        R::Once => 1,
        R::ClampedTwice => 2,
        R::GeluTwice => 2,
        R::ClampedOnce => anyhow::bail!("ClampedOnce is not bound in the moe prefill path"),
    })
}

struct RowTiled {
    bf16_r4: CudaFunction,
    fp32_r4: CudaFunction,
    bf16_r8: CudaFunction,
    fp32_r8: CudaFunction,
    w8a16_r4: Option<CudaFunction>,
    w8a16_r8: Option<CudaFunction>,
    sms: u64,
}

fn check_resident_kernel(name: &str, f: &CudaFunction) -> Result<()> {
    #[cfg(feature = "cuda")]
    let local_bytes =
        f.get_attribute(ds::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
    #[cfg(feature = "rocm")]
    let local_bytes = f.local_size_bytes()?;
    let blocks = f.occupancy_max_active_blocks_per_multiprocessor(BLOCK_THREADS, 0, None)?;
    ensure!(
        local_bytes == 0 && blocks > 0,
        "MoE prefill {name} requires a spill-free resident block (local_bytes={local_bytes}, blocks={blocks})"
    );
    Ok(())
}

impl RowTiled {
    fn bind(module: &Arc<CudaModule>, sms: u64, format: ExpertFormat) -> Result<Self> {
        let bf16_r4 = cubin::bind(module, "moe_prefill", "moe_lane16_bf16_rows4")?;
        let fp32_r4 = cubin::bind(module, "moe_prefill", "moe_lane16_f32_rows4")?;
        let bf16_r8 = cubin::bind(module, "moe_prefill", "moe_lane16_bf16_rows8")?;
        let fp32_r8 = cubin::bind(module, "moe_prefill", "moe_lane16_f32_rows8")?;
        for (name, f) in [
            ("moe_lane16_bf16_rows4", &bf16_r4),
            ("moe_lane16_f32_rows4", &fp32_r4),
            ("moe_lane16_bf16_rows8", &bf16_r8),
            ("moe_lane16_f32_rows8", &fp32_r8),
        ] {
            check_resident_kernel(name, f)?;
        }
        let (w8a16_r4, w8a16_r8) = if format == ExpertFormat::Fp8W8a16 {
            let r4 = cubin::bind(module, "moe_prefill", "moe_lane16_w8a16_rows4")?;
            let r8 = cubin::bind(module, "moe_prefill", "moe_lane16_w8a16_rows8")?;
            check_resident_kernel("moe_lane16_w8a16_rows4", &r4)?;
            check_resident_kernel("moe_lane16_w8a16_rows8", &r8)?;
            (Some(r4), Some(r8))
        } else {
            (None, None)
        };
        ensure!(sms > 0, "row-tiled prefill requires a positive SM/CU count");
        Ok(Self {
            bf16_r4,
            fp32_r4,
            bf16_r8,
            fp32_r8,
            w8a16_r4,
            w8a16_r8,
            sms,
        })
    }
}

#[cfg(any(test, feature = "cuda"))]
pub(crate) fn prefill_fp16_eligible(arch: &DeviceArchitecture, format: ExpertFormat) -> bool {
    format == ExpertFormat::Fp8W8a16 && arch.is_sm75()
}

#[cfg(any(test, feature = "cuda"))]
pub(crate) fn prefill_silu_symbol(arch: &DeviceArchitecture, format: ExpertFormat) -> &'static str {
    if arch.fp16_stored_half() && !prefill_fp16_eligible(arch, format) {
        "silu_mul_bf16"
    } else {
        "silu_mul"
    }
}

pub(crate) fn prefill_row_tiled_eligible(arch: &DeviceArchitecture, format: ExpertFormat) -> bool {
    match format {
        ExpertFormat::Bf16 | ExpertFormat::Bf16Separate => matches!(
            arch,
            DeviceArchitecture::Cuda(_) | DeviceArchitecture::Hip(_)
        ),
        ExpertFormat::Fp8W8a16 => matches!(arch, DeviceArchitecture::Hip(_)),
        _ => false,
    }
}

/// Returns the lane16 row tile width (8, 4, or 1) from setup-derived SM/CU count.
pub(crate) fn select_lane16_row_tile(
    rows: u32,
    col_tiles: u32,
    problems: usize,
    sms: u64,
    tiled: bool,
) -> u32 {
    if !tiled || rows <= 1 || problems == 0 {
        return 1;
    }
    let base = u64::from(col_tiles).saturating_mul(problems as u64);
    if rows > 4 && base.saturating_mul(u64::from(rows.div_ceil(8))) >= sms {
        8
    } else if base.saturating_mul(u64::from(rows.div_ceil(4))) >= sms {
        4
    } else {
        1
    }
}

struct Fp16Prefill {
    shared_projection: CudaFunction,
    permute: CudaFunction,
    scatter: CudaFunction,
    projections: Arc<CudaModule>,
    activation: Arc<CudaModule>,
}

enum PrefillSilu {
    Adaptive(crate::backend::gpu::ops::common::SiluMul),
    #[cfg(feature = "cuda")]
    Fixed(CudaFunction),
}

impl PrefillSilu {
    fn launch(
        &self,
        stream: &Arc<CudaStream>,
        gu: u64,
        y: u64,
        rows: usize,
        dim: usize,
        mode: i32,
    ) -> Result<()> {
        match self {
            Self::Adaptive(silu) => silu.launch(stream, gu, y, rows, dim, mode),
            #[cfg(feature = "cuda")]
            Self::Fixed(func) => {
                let cfg = crate::backend::gpu::ops::common::silu_mul_grid(rows, dim, gu, y)?;
                unsafe {
                    stream
                        .launch_builder(func)
                        .arg(&gu)
                        .arg(&y)
                        .arg(&(rows as i32))
                        .arg(&(dim as i32))
                        .arg(&mode)
                        .launch(cfg)?;
                }
                Ok(())
            }
        }
    }
}

struct Fp8Operators {
    gemm: CudaFunction,
    #[cfg(feature = "rocm")]
    gemm_bk32: CudaFunction,
    #[cfg(feature = "rocm")]
    gemm_bm32: CudaFunction,
    lane16: CudaFunction,
}

pub(crate) struct PrefillOps {
    early_down_pointers: bool,
    row_tiled: Option<RowTiled>,
    #[cfg(feature = "rocm")]
    compact_tiles: CudaFunction,
    #[cfg(feature = "rocm")]
    bf16_wmma: CudaFunction,
    #[cfg(feature = "rocm")]
    bf16_wmma_f32: CudaFunction,
    #[cfg(feature = "rocm")]
    bf16_bm32: CudaFunction,
    #[cfg(feature = "rocm")]
    bf16_bm32_f32: CudaFunction,
    fp16: Option<Fp16Prefill>,
    fp8: Option<Fp8Operators>,
    count_scan: CudaFunction,
    count_state: CudaSlice<u32>,
    count_blocks: usize,
    permute: CudaFunction,
    scatter: CudaFunction,
    scatter_f32: CudaFunction,
    scatter_route_f32: CudaFunction,
    lane16: CudaFunction,
    lane16_f32: CudaFunction,
    silu: PrefillSilu,
    swiglu_rounding: crate::model_spec::SwigluRounding,
    routed_weight: crate::model_spec::RoutedWeightBoundary,
    combine: CombineOps,
    blas: CudaBlas,
    stream: Arc<CudaStream>,
    stage: Mutex<Stage>,
    #[cfg(test)]
    pub(super) x_perm_snapshot: Option<CudaSlice<u8>>,
    #[cfg(test)]
    pub(crate) gate_up_snapshot: Option<CudaSlice<u8>>,
}

pub(crate) fn arithmetic_mask(counts: &[u32], mask: &mut [bool]) -> Result<()> {
    ensure!(
        counts.len() == mask.len(),
        "prefill arithmetic counts={} mask={}",
        counts.len(),
        mask.len()
    );
    for (&rows, form) in counts.iter().zip(mask) {
        *form = rows <= LANE16_ROWS;
    }
    Ok(())
}

impl PrefillOps {
    #[cfg(test)]
    pub fn new(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        format: ExpertFormat,
    ) -> Result<Self> {
        Self::new_with_boundaries(
            ctx,
            stream,
            format,
            crate::model_spec::SwigluRounding::Twice,
            crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
        )
    }

    pub fn new_with_boundaries(
        ctx: &Arc<CudaContext>,
        stream: &Arc<CudaStream>,
        format: ExpertFormat,
        swiglu_rounding: crate::model_spec::SwigluRounding,
        routed_weight: crate::model_spec::RoutedWeightBoundary,
    ) -> Result<Self> {
        #[cfg(feature = "rocm")]
        ctx.require_wmma()?;
        let module = cubin::module(ctx, "moe_prefill")?;
        let act = cubin::module(ctx, "act")?;
        let blas = CudaBlas::new(stream.clone())?;
        #[cfg(feature = "cuda")]
        unsafe {
            bs::cublasSetMathMode(
                *blas.handle(),
                bs::cublasMath_t::CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION,
            )
            .result()?;
        }
        let count_scan = cubin::bind(&module, "moe_prefill", "moe_count_scan")?;
        #[cfg(feature = "cuda")]
        let sms = usize::try_from(
            ctx.attribute(ds::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
        )?;
        #[cfg(feature = "rocm")]
        let sms = usize::try_from(ctx.properties.compute_units)?;
        let blocks_per_sm =
            count_scan.occupancy_max_active_blocks_per_multiprocessor(BLOCK_THREADS, 0, None)?
                as usize;
        let count_blocks = sms
            .checked_mul(blocks_per_sm)
            .context("moe count CTA capacity overflow")?;
        ensure!(
            count_blocks > 0,
            "moe count kernel has no resident CTA capacity"
        );
        #[cfg(feature = "cuda")]
        let arch = DeviceArchitecture::Cuda(cubin::capability(ctx)?);
        #[cfg(feature = "rocm")]
        let arch = DeviceArchitecture::Hip(ctx.architecture().to_owned());
        #[cfg(feature = "cuda")]
        let fp16 = if prefill_fp16_eligible(&arch, format) {
            Some(Fp16Prefill {
                shared_projection: cubin::bind(
                    &module,
                    "moe_prefill",
                    "moe_shared_projection_fp16",
                )?,
                permute: cubin::bind(&module, "moe_prefill", "moe_permute_w8a16")?,
                scatter: cubin::bind(&module, "moe_prefill", "moe_scatter_w8a16")?,
                projections: module.clone(),
                activation: act.clone(),
            })
        } else {
            None
        };
        #[cfg(feature = "rocm")]
        let fp16 = None;
        let combine = CombineOps::for_decode(ctx, fp16.is_some())?;
        #[cfg(feature = "rocm")]
        let (compact_tiles, bf16_wmma, bf16_wmma_f32, bf16_bm32, bf16_bm32_f32) = {
            let ct = cubin::bind(&module, "moe_prefill", "moe_compact_tiles")?;
            let f = cubin::bind(&module, "moe_prefill", "moe_gemm_bf16")?;
            let f32 = cubin::bind(&module, "moe_prefill", "moe_gemm_bf16_f32")?;
            let bm = cubin::bind(&module, "moe_prefill", "moe_gemm_bf16_bm32")?;
            let bm_f32 = cubin::bind(&module, "moe_prefill", "moe_gemm_bf16_f32_bm32")?;
            check_resident_kernel("moe_compact_tiles", &ct)?;
            check_resident_kernel("moe_gemm_bf16", &f)?;
            check_resident_kernel("moe_gemm_bf16_f32", &f32)?;
            check_resident_kernel("moe_gemm_bf16_bm32", &bm)?;
            check_resident_kernel("moe_gemm_bf16_f32_bm32", &bm_f32)?;
            (ct, f, f32, bm, bm_f32)
        };
        let fp8 = (format == ExpertFormat::Fp8W8a16)
            .then(|| -> Result<Fp8Operators> {
                let gemm = cubin::bind(&module, "moe_prefill", "moe_gemm_w8a16")?;
                #[cfg(feature = "rocm")]
                let (gemm_bk32, gemm_bm32) = {
                    let bk32 = cubin::bind(&module, "moe_prefill", "moe_gemm_w8a16_bk32")?;
                    let bm32 = cubin::bind(&module, "moe_prefill", "moe_gemm_w8a16_bm32")?;
                    check_resident_kernel("moe_gemm_w8a16", &gemm)?;
                    check_resident_kernel("moe_gemm_w8a16_bk32", &bk32)?;
                    check_resident_kernel("moe_gemm_w8a16_bm32", &bm32)?;
                    (bk32, bm32)
                };
                Ok(Fp8Operators {
                    gemm,
                    #[cfg(feature = "rocm")]
                    gemm_bk32,
                    #[cfg(feature = "rocm")]
                    gemm_bm32,
                    lane16: cubin::bind(&module, "moe_prefill", "moe_gemm_lane16_w8a16")?,
                })
            })
            .transpose()?;
        Ok(Self {
            #[cfg(feature = "rocm")]
            compact_tiles,
            #[cfg(feature = "rocm")]
            bf16_wmma,
            #[cfg(feature = "rocm")]
            bf16_wmma_f32,
            #[cfg(feature = "rocm")]
            bf16_bm32,
            #[cfg(feature = "rocm")]
            bf16_bm32_f32,
            early_down_pointers: matches!(arch, DeviceArchitecture::Cuda(89))
                && format == ExpertFormat::Bf16,
            fp16,
            fp8,
            count_scan,
            count_state: stream.alloc_zeros(MAX_EXPERTS + 2)?,
            count_blocks,
            permute: cubin::bind(&module, "moe_prefill", "moe_permute")?,
            scatter: cubin::bind(&module, "moe_prefill", "moe_scatter")?,
            scatter_f32: cubin::bind(&module, "moe_prefill", "moe_scatter_f32")?,
            scatter_route_f32: cubin::bind(&module, "moe_prefill", "moe_scatter_route_f32")?,
            row_tiled: if prefill_row_tiled_eligible(&arch, format) {
                Some(RowTiled::bind(&module, u64::try_from(sms)?, format)?)
            } else {
                None
            },
            lane16: cubin::bind(&module, "moe_prefill", "moe_gemm_lane16")?,
            lane16_f32: cubin::bind(&module, "moe_prefill", "moe_gemm_lane16_f32")?,
            #[cfg(feature = "cuda")]
            silu: match prefill_silu_symbol(&arch, format) {
                "silu_mul" => PrefillSilu::Adaptive(
                    crate::backend::gpu::ops::common::SiluMul::new(ctx, &act)?,
                ),
                sym => PrefillSilu::Fixed(cubin::bind(&act, "act", sym)?),
            },
            #[cfg(feature = "rocm")]
            silu: PrefillSilu::Adaptive(crate::backend::gpu::ops::common::SiluMul::new(ctx, &act)?),
            swiglu_rounding,
            routed_weight,
            combine,
            blas,
            stream: stream.clone(),
            stage: Mutex::new(Stage::new(ctx, stream)?),
            #[cfg(test)]
            x_perm_snapshot: None,
            #[cfg(test)]
            gate_up_snapshot: None,
        })
    }

    /// Count→scan→permute→GEMM1→silu→GEMM2→scatter into caller-owned contribution/done buffers.
    pub fn prefill_contribute<W: Copy + 'static>(
        &self,
        stream: &Arc<CudaStream>,
        input: MoePrefillContribute<'_, W>,
        scratch: &Scratch,
    ) -> Result<()> {
        ensure!(
            Arc::ptr_eq(stream, &self.stream),
            "moe prefill stream is not the PrefillOps construction stream (cuBLAS handle bound at construction)"
        );
        let plan = input.validate(self.routed_weight)?;
        ensure!(
            input.fp8_slot.is_none() || self.fp8.is_some(),
            "FP8 prefill operators not bound at setup"
        );
        input.check_scratch(scratch, plan.layout.bytes)?;
        self.contribute(stream, &input, &plan, scratch)?;
        Ok(())
    }

    fn contribute<W: Copy + 'static>(
        &self,
        stream: &Arc<CudaStream>,
        input: &MoePrefillContribute<'_, W>,
        plan: &PrefillPlan,
        scratch: &Scratch,
    ) -> Result<()> {
        let experts = plan.experts as usize;
        let (rows, top_k, hidden, inter) = (plan.rows, plan.top_k, plan.hidden, plan.inter);
        let output_fp32 = input.fp8_slot.is_none()
            && self.routed_weight
                == crate::model_spec::RoutedWeightBoundary::BeforeContributionBf16;
        let y_elem = if output_fp32 { 4 } else { 2 };
        let layout = &plan.layout;
        let counts_at = scratch.ptr + layout.counts;
        let active_total_at = scratch.ptr + layout.active_total;
        let offsets_at = scratch.ptr + layout.offsets;
        let cursor_at = scratch.ptr + layout.cursor;
        let pos_of_at = scratch.ptr + layout.pos_of;
        let x_perm_at = scratch.ptr + layout.x_perm;
        let h1_at = scratch.ptr + layout.h1;
        let act_at = scratch.ptr + layout.act;
        let y_perm_at = scratch.ptr + layout.y_perm;

        let compact_at = scratch.ptr + layout.compact_active;
        let expected_active = input.wave.map(|(_, _, count)| count as i32).unwrap_or(-1);
        let mask_from_slots = i32::from(input.mask_from_slots);
        let assignment_gen = input
            .assignment_gen
            .as_ref()
            .map_or(0, |generation| generation.ptr);
        let count_blocks = (plan.assignments as usize)
            .div_ceil(2048)
            .max(1)
            .min(self.count_blocks);
        let permute_blocks = input
            .wave
            .map_or(plan.assignments as usize, |(_, _, count)| count as usize)
            .max(1);
        let mut guard = self
            .stage
            .lock()
            .map_err(|_| anyhow::anyhow!("moe prefill stage mutex is poisoned"))?;
        let stage: &mut Stage = &mut guard;
        let half = input.fp8_slot.and(self.fp16.as_ref());
        if let Some(half) = half {
            cubin::prepare_fp16_store_at(true, stream, &half.projections)?;
            cubin::prepare_fp16_store_at(true, stream, &half.activation)?;
        }
        let (count_state, _state) = self.count_state.device_ptr(stream);
        unsafe {
            stream
                .launch_builder(&self.count_scan)
                .arg(&input.ids.ptr)
                .arg(&input.active.ptr)
                .arg(&input.slot_valid.ptr)
                .arg(&input.slot_generation.ptr)
                .arg(&assignment_gen)
                .arg(&input.done.0.ptr)
                .arg(&count_state)
                .arg(&compact_at)
                .arg(&counts_at)
                .arg(&active_total_at)
                .arg(&offsets_at)
                .arg(&cursor_at)
                .arg(&(plan.assignments as i64))
                .arg(&(experts as i32))
                .arg(&(top_k as i32))
                .arg(&(layout.compact_capacity as i32))
                .arg(&expected_active)
                .arg(&mask_from_slots)
                .launch(grid(count_blocks, BLOCK_THREADS))?;
            stream
                .launch_builder(half.map_or(&self.permute, |half| &half.permute))
                .arg(&input.ids.ptr)
                .arg(&input.x.ptr)
                .arg(&offsets_at)
                .arg(&cursor_at)
                .arg(&input.slot_valid.ptr)
                .arg(&input.slot_generation.ptr)
                .arg(&assignment_gen)
                .arg(&compact_at)
                .arg(&active_total_at)
                .arg(&input.done.0.ptr)
                .arg(&pos_of_at)
                .arg(&x_perm_at)
                .arg(&(rows as i32))
                .arg(&(top_k as i32))
                .arg(&(experts as i32))
                .arg(&(hidden as i64))
                .arg(&mask_from_slots)
                .launch(grid(permute_blocks, BLOCK_THREADS))?;
        }

        // Count sync: the grouped-GEMM m/n/k/ld arrays are host-side in
        // cuBLAS, so one pinned D2H moves counts, the active total and the
        // scan total to the host and the stream synchronizes once per call.
        let d2h_words = d2h_window_words(experts);
        let scan_total_at = offsets_at + experts as u64 * 4;
        unsafe { dtoh_window(stream, scan_total_at, &mut stage.d2h, d2h_words)? };
        stream.synchronize()?;
        if let Some(half) = half {
            cubin::finish_fp16_store_at(true, stream, &half.projections, "MoE input permutation")?;
        }
        let window = stage.d2h.as_slice()?;
        let (counts, active_total) = read_count_window(&window[..d2h_words], experts)?;
        if let Some((cohort, base, expected_active)) = input.wave {
            ensure!(
                active_total == u64::from(expected_active),
                "moe prefill wave count mismatch cohort={cohort} base={base} rows={rows}: device active_total={active_total} != host={expected_active}"
            );
        }
        if active_total == 0 {
            if let Some(wait) = input.wait_copy {
                stream.wait(wait)?;
            }
            if let Some(reader) = input.reader_event {
                reader.record(stream)?;
            }
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        let tensor_problems = {
            problem_order(counts, input.cpu_arithmetic, &mut stage.order);
            if output_fp32 {
                // Grouped cuBLAS has no BF16-input/FP32-C form on sm86; FP32 contributions use lane16.
                0
            } else {
                stage
                    .order
                    .partition_point(|&expert| !input.cpu_arithmetic[expert as usize])
            }
        };
        #[cfg(not(feature = "cuda"))]
        let tensor_problems = problem_order_min_rows(
            counts,
            input.cpu_arithmetic,
            rocm_tensor_min_rows(hidden, inter, input.fp8_slot.is_some()),
            &mut stage.order,
        );
        let small_rows = stage.order[tensor_problems..]
            .iter()
            .map(|&expert| counts[expert as usize] as u32)
            .max()
            .unwrap_or(0);
        #[cfg(feature = "rocm")]
        let (compact_tiles_at, small_problems, large_tiles) = {
            let small_p = if output_fp32 {
                stage.order[..tensor_problems].partition_point(|&e| counts[e as usize] <= 32)
            } else if stage.order[..tensor_problems]
                .last()
                .is_some_and(|&e| counts[e as usize] <= 32)
            {
                tensor_problems
            } else {
                0
            };
            let tiles: u32 = stage.order[small_p..tensor_problems]
                .iter()
                .map(|&e| (counts[e as usize] as u32).div_ceil(W8A16_TILE_ROWS))
                .sum();
            ensure!(
                usize::try_from(tiles)? <= COMPACT_TILE_CAPACITY,
                "moe prefill compacted tile count {tiles} exceeds stage capacity {COMPACT_TILE_CAPACITY}"
            );
            let ptr = {
                let (ptr, _ct) = stage.compact_tiles.device_ptr(stream);
                ptr
            };
            (ptr, small_p, tiles)
        };
        group_runs(&stage.order[..tensor_problems], counts, &mut stage.runs);
        ensure!(
            stage.order.len() <= experts.min(plan.assignments as usize),
            "prefill active experts exceed the assignment bound"
        );
        stage.offsets.clear();
        let mut acc = 0i32;
        for &count in counts {
            stage.offsets.push(acc);
            acc += count;
        }
        let (gu_align, dn_align) = if hidden.is_multiple_of(8) && inter.is_multiple_of(8) {
            (ALIGN_BYTES, ALIGN_BYTES)
        } else {
            (ALIGN_MIN_BYTES, ALIGN_MIN_BYTES)
        };

        // GEMM1: one problem per active expert, B/C at the expert's segment
        // offsets.
        let len1 = stage.order.len();
        {
            stage.gemm1_copy_done.synchronize()?;
            let mirror = stage.gemm1_host.as_mut_slice()?;
            for (j, &e) in stage.order.iter().enumerate() {
                let e = e as usize;
                let gu = input.slots_gate_up_host[e];
                let dn = input.slots_down_host[e];
                ensure!(
                    gu != 0,
                    "moe prefill gate_up slot pointer of expert {e} is null"
                );
                ensure!(
                    dn != 0,
                    "moe prefill down slot pointer of expert {e} is null"
                );
                ensure!(
                    gu.is_multiple_of(gu_align),
                    "moe prefill gate_up slot pointer of expert {e} (0x{gu:x}) below cuBLAS alignment {gu_align}"
                );
                ensure!(
                    dn.is_multiple_of(dn_align),
                    "moe prefill down slot pointer of expert {e} (0x{dn:x}) below cuBLAS alignment {dn_align}"
                );
                let off = stage.offsets[e] as u64;
                if input.fp8_slot.is_some() {
                    ensure!(
                        gu == dn,
                        "FP8 prefill expert {e} needs identical native slot bases"
                    );
                }
                mirror[j] = gu;
                mirror[len1 + j] = x_perm_at + elem(off * u64::from(hidden));
                mirror[2 * len1 + j] = h1_at + elem(off * u64::from(2 * inter));
                mirror[3 * len1 + j] = counts[e] as u64;
            }
        }
        stage.arrays.clear();
        for &(count, size) in &stage.runs {
            stage.arrays.push(GemmShape {
                m: 2 * inter,
                n: count,
                k: hidden,
                lda: hidden,
                ldb: hidden,
                ldc: 2 * inter,
                size,
            });
        }
        if let Some(wait) = input.wait_copy {
            stream.wait(wait)?;
        }
        let (gemm1_base, _g1) = stage.gemm1_dev.device_ptr(stream);
        unsafe {
            htod_ptrs(
                stream,
                gemm1_base,
                &stage.gemm1_host,
                4 * len1,
                &mut stage.gemm1_copy_done,
            )?;
            #[cfg(feature = "rocm")]
            if large_tiles > 0 {
                self.stream
                    .launch_builder(&self.compact_tiles)
                    .arg(&gemm1_base)
                    .arg(&(len1 as i32))
                    .arg(&(small_problems as i32))
                    .arg(&(tensor_problems as i32))
                    .arg(&compact_tiles_at)
                    .arg(&(W8A16_TILE_ROWS as i32))
                    .launch(crate::backend::gpu::LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (BLOCK_THREADS, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        // The down pointers depend only on validated slots and offsets.
        let early_down = self.early_down_pointers
            && output_fp32
            && input.mask_from_slots
            && input.wave.is_none()
            && input.shared_expert_gate.is_none()
            && input.wait_copy.is_none();
        let len2 = len1;
        let (gemm2_base, _g2) = stage.gemm2_dev.device_ptr(stream);
        let upload_down = |host: &mut PinnedHostSlice<u64>, done: &mut CudaEvent| -> Result<()> {
            done.synchronize()?;
            let mirror = host.as_mut_slice()?;
            for (j, &e) in stage.order.iter().enumerate() {
                let e = e as usize;
                let off = stage.offsets[e] as u64;
                mirror[j] = if let Some(slot) = input.fp8_slot {
                    input.slots_down_host[e] + slot.down.start
                } else {
                    input.slots_down_host[e]
                };
                mirror[len2 + j] = act_at + elem(off * u64::from(inter));
                mirror[2 * len2 + j] = y_perm_at + off * u64::from(hidden) * y_elem;
                mirror[3 * len2 + j] = counts[e] as u64;
            }
            unsafe { htod_ptrs(stream, gemm2_base, host, 4 * len2, done) }
        };
        if early_down {
            upload_down(&mut stage.gemm2_host, &mut stage.gemm2_copy_done)?;
        }
        if let Some(slot) = input.fp8_slot {
            #[cfg(feature = "cuda")]
            self.native_gemm(
                stage,
                gemm1_base,
                len1,
                (tensor_problems, small_rows, false),
                (2 * inter, hidden),
                slot.gate_scale.start,
            )?;
            #[cfg(feature = "rocm")]
            self.native_gemm(
                (compact_tiles_at, small_problems, large_tiles),
                gemm1_base,
                len1,
                (tensor_problems, small_rows, false),
                (2 * inter, hidden),
                slot.gate_scale.start,
            )?;
        } else {
            #[cfg(feature = "cuda")]
            unsafe {
                self.grouped_gemm(stage, gemm1_base, len1)
                    .context("moe prefill grouped GEMM 1")?;
            }
            #[cfg(feature = "rocm")]
            self.rocm_bf16_gemm(
                (compact_tiles_at, small_problems, large_tiles),
                gemm1_base,
                len1,
                tensor_problems,
                (2 * inter, hidden),
                false,
            )
            .context("moe prefill WMMA GEMM 1")?;
            self.small_gemm(
                gemm1_base,
                len1,
                (tensor_problems, small_rows, false),
                (2 * inter, hidden),
                None,
            )?;
        }

        if let Some(half) = half {
            cubin::finish_fp16_store_at(true, stream, &half.projections, "MoE gate/up")?;
        }
        #[cfg(test)]
        for (snapshot, source, row_bytes) in [
            (&self.x_perm_snapshot, x_perm_at, hidden as usize * 2),
            (&self.gate_up_snapshot, h1_at, inter as usize * 4),
        ] {
            if let Some(buffer) = snapshot {
                let bytes = active_total as usize * row_bytes;
                ensure!(bytes <= buffer.len(), "prefill stage snapshot is too small");
                unsafe {
                    crate::backend::gpu::copy::dtod_raw(
                        buffer.device_ptr(stream).0,
                        source,
                        bytes,
                        stream,
                    )?;
                }
            }
        }
        self.silu.launch(
            stream,
            h1_at,
            act_at,
            active_total as usize,
            inter as usize,
            fused_act_mode(self.swiglu_rounding)?,
        )?;

        if let Some(half) = half {
            cubin::finish_fp16_store_at(true, stream, &half.activation, "MoE SiLU product")?;
        }

        stage.arrays.clear();
        for &(count, size) in &stage.runs {
            stage.arrays.push(GemmShape {
                m: hidden,
                n: count,
                k: inter,
                lda: inter,
                ldb: inter,
                ldc: hidden,
                size,
            });
        }
        if !early_down {
            upload_down(&mut stage.gemm2_host, &mut stage.gemm2_copy_done)?;
        }
        if let Some(slot) = input.fp8_slot {
            #[cfg(feature = "cuda")]
            self.native_gemm(
                stage,
                gemm2_base,
                len2,
                (tensor_problems, small_rows, false),
                (hidden, inter),
                slot.down_scale.start - slot.down.start,
            )?;
            #[cfg(feature = "rocm")]
            self.native_gemm(
                (compact_tiles_at, small_problems, large_tiles),
                gemm2_base,
                len2,
                (tensor_problems, small_rows, false),
                (hidden, inter),
                slot.down_scale.start - slot.down.start,
            )?;
        } else {
            #[cfg(feature = "cuda")]
            if !output_fp32 {
                unsafe {
                    self.grouped_gemm(stage, gemm2_base, len2)
                        .context("moe prefill grouped GEMM 2")?;
                }
            }
            #[cfg(feature = "rocm")]
            self.rocm_bf16_gemm(
                (compact_tiles_at, small_problems, large_tiles),
                gemm2_base,
                len2,
                tensor_problems,
                (hidden, inter),
                output_fp32,
            )
            .context("moe prefill WMMA GEMM 2")?;
            self.small_gemm(
                gemm2_base,
                len2,
                (tensor_problems, small_rows, output_fp32),
                (hidden, inter),
                None,
            )?;
        }
        if let Some(half) = half {
            cubin::finish_fp16_store_at(true, stream, &half.projections, "MoE down")?;
        }
        if let Some(reader) = input.reader_event {
            reader.record(stream)?;
        }
        unsafe {
            if output_fp32 {
                stream
                    .launch_builder(if TypeId::of::<W>() == TypeId::of::<f32>() {
                        &self.scatter_route_f32
                    } else {
                        &self.scatter_f32
                    })
                    .arg(&y_perm_at)
                    .arg(&input.weights.ptr)
                    .arg(&pos_of_at)
                    .arg(&compact_at)
                    .arg(&input.contributions.ptr)
                    .arg(&(plan.assignments as i64))
                    .arg(&(hidden as i64))
                    .arg(&(active_total as i32))
                    .arg(&1i32)
                    .launch(grid(active_total as usize, BLOCK_THREADS))?;
            } else {
                stream
                    .launch_builder(half.map_or(&self.scatter, |half| &half.scatter))
                    .arg(&y_perm_at)
                    .arg(&input.weights.ptr)
                    .arg(&pos_of_at)
                    .arg(&compact_at)
                    .arg(&input.contributions.ptr)
                    .arg(&(plan.assignments as i64))
                    .arg(&(hidden as i64))
                    .arg(&(active_total as i32))
                    .launch(grid(active_total as usize, BLOCK_THREADS))?;
            }
        }
        if let Some(half) = half {
            cubin::finish_fp16_store_at(true, stream, &half.projections, "MoE weighted scatter")?;
        }
        Ok(())
    }

    /// Contribute + combine over the active assignments and the shared
    /// expert: the all-active cohort into scratch-backed buffers, then the
    /// shared FFN, the sigmoid gate and the combine. The host slot tables
    /// and every input tensor are immutable until this stream completes.
    #[cfg(test)]
    pub fn prefill(
        &self,
        stream: &Arc<CudaStream>,
        input: MoePrefill<'_>,
        scratch: &Scratch,
    ) -> Result<()> {
        ensure!(
            Arc::ptr_eq(stream, &self.stream),
            "moe prefill stream is not the PrefillOps construction stream (cuBLAS handle bound at construction)"
        );
        let cohort = MoePrefillContribute {
            mask_from_slots: false,
            expert_inter: input.expert_inter,
            cpu_arithmetic: &[false; MAX_EXPERTS][..input.slot_valid.shape[0] as usize],
            fp8_slot: None,
            wave: None,
            wait_copy: None,
            reader_event: None,
            contributions: input.contributions,
            done: TensorMut(input.done.0),
            x: input.x,
            ids: input.ids,
            weights: input.weights,
            active: input.active,
            assignment_gen: Some(input.assignment_gen),
            slots_gate_up: input.slots_gate_up,
            slots_down: input.slots_down,
            slot_valid: input.slot_valid,
            slot_generation: input.slot_generation,
            slots_gate_up_host: input.slots_gate_up_host,
            slots_down_host: input.slots_down_host,
            shared_gate: input.shared_gate,
            shared_up: input.shared_up,
            shared_down: input.shared_down,
            shared_expert_gate: input.shared_expert_gate,
        };
        let plan = cohort.validate(self.routed_weight)?;
        input.validate_y(&plan)?;
        cohort.check_scratch(scratch, plan.layout.bytes)?;
        let y = extent("y", &input.y.read());
        cohort.check_readers(y)?;
        separate(y, extent("contributions", &cohort.contributions))?;
        separate(y, extent("done", &cohort.done.read()))?;
        separate(y, ("scratch", scratch.ptr, plan.layout.bytes))?;
        unsafe {
            zero_words(stream, cohort.done.0.ptr, plan.assignments as usize)?;
        }
        self.contribute(stream, &cohort, &plan, scratch)?;
        let y = input.y;
        let fin = MoePrefillFinish {
            expert_inter: input.expert_inter,
            x: cohort.x,
            ids: cohort.ids,
            final_active: input.active,
            contributions: cohort.contributions,
            done: cohort.done.read(),
            experts: plan.experts,
            shared_gate: cohort.shared_gate,
            shared_up: cohort.shared_up,
            shared_down: cohort.shared_down,
            shared_expert_gate: cohort.shared_expert_gate,
            y,
        };
        self.finish_body(stream, fin, None, &plan, scratch)?;
        Ok(())
    }

    /// The join over caller-owned contributions: shared FFN, sigmoid gate,
    /// one combine. `done` is read, never written; the combine traps unless
    /// every final-active choice carries exactly one done bit. The caller
    /// orders buffer reuse after this stream completes.
    pub fn prefill_finish(
        &self,
        stream: &Arc<CudaStream>,
        input: MoePrefillFinish,
        scratch: &Scratch,
    ) -> Result<()> {
        ensure!(
            Arc::ptr_eq(stream, &self.stream),
            "moe prefill stream is not the PrefillOps construction stream (cuBLAS handle bound at construction)"
        );
        let plan = input.validate()?;
        input.check_scratch(scratch, plan.layout.bytes)?;
        self.finish_body(stream, input, None, &plan, scratch)?;
        Ok(())
    }

    pub fn prefill_finish_routed(
        &self,
        stream: &Arc<CudaStream>,
        input: MoePrefillFinish,
        routed_peer: Tensor<bf16, 2>,
        scratch: &Scratch,
    ) -> Result<()> {
        ensure!(
            Arc::ptr_eq(stream, &self.stream),
            "moe prefill stream is not the PrefillOps construction stream (cuBLAS handle bound at construction)"
        );
        let plan = input.validate()?;
        routed_peer.validate()?;
        ensure!(
            routed_peer.shape == [plan.rows, plan.hidden]
                && routed_peer.stride == [u64::from(plan.hidden), 1],
            "moe prefill finish routed_peer must be dense [rows, hidden] (shape {:?})",
            routed_peer.shape
        );
        let source = extent("routed_peer", &routed_peer);
        separate(source, extent("y", &input.y.read()))?;
        input.check_scratch(scratch, plan.layout.bytes)?;
        separate(source, ("scratch", scratch.ptr, plan.layout.bytes))?;
        self.finish_body(stream, input, Some(routed_peer), &plan, scratch)?;
        Ok(())
    }

    /// The fused finish over caller-owned contributions: the shared FFN, then
    /// the routed sum, the shared sigmoid gate and the residual add in one
    /// launch. `input.y` is the residual buffer, read and written in place.
    pub fn prefill_finish_residual(
        &self,
        stream: &Arc<CudaStream>,
        input: MoePrefillFinish,
        scratch: &Scratch,
    ) -> Result<()> {
        ensure!(
            Arc::ptr_eq(stream, &self.stream),
            "moe prefill stream is not the PrefillOps construction stream (cuBLAS handle bound at construction)"
        );
        let plan = input.validate()?;
        input.check_scratch(scratch, plan.layout.bytes)?;
        self.finish_body_residual(stream, input, None, &plan, scratch, true)?;
        Ok(())
    }

    /// The fused peer finish: the routed sum comes from the peer GPU, the
    /// shared sigmoid gate and the residual add are local. `input.y` is the
    /// residual buffer, read and written in place.
    pub fn prefill_finish_routed_residual(
        &self,
        stream: &Arc<CudaStream>,
        input: MoePrefillFinish,
        routed_peer: Tensor<bf16, 2>,
        scratch: &Scratch,
    ) -> Result<()> {
        ensure!(
            Arc::ptr_eq(stream, &self.stream),
            "moe prefill stream is not the PrefillOps construction stream (cuBLAS handle bound at construction)"
        );
        let plan = input.validate()?;
        routed_peer.validate()?;
        ensure!(
            routed_peer.shape == [plan.rows, plan.hidden]
                && routed_peer.stride == [u64::from(plan.hidden), 1],
            "moe prefill finish routed_peer must be dense [rows, hidden] (shape {:?})",
            routed_peer.shape
        );
        let source = extent("routed_peer", &routed_peer);
        separate(source, extent("y", &input.y.read()))?;
        input.check_scratch(scratch, plan.layout.bytes)?;
        separate(source, ("scratch", scratch.ptr, plan.layout.bytes))?;
        self.finish_body_residual(stream, input, Some(routed_peer), &plan, scratch, true)?;
        Ok(())
    }

    pub fn combine_routed(&self, stream: &Arc<CudaStream>, input: &MoeCombineRouted) -> Result<()> {
        self.combine.combine_routed_prefill(stream, input)
    }

    fn finish_body(
        &self,
        stream: &Arc<CudaStream>,
        input: MoePrefillFinish,
        routed_peer: Option<Tensor<bf16, 2>>,
        plan: &PrefillPlan,
        scratch: &Scratch,
    ) -> Result<()> {
        if self.fp16.is_some() {
            return self.finish_body_residual(stream, input, routed_peer, plan, scratch, false);
        }
        let shared_out = self.shared_ffn(stream, &input, plan, scratch)?;
        // moe_combine's scale column over the same [rows] words; the nonzero
        // stride keeps Tensor::validate satisfied.
        let rows = plan.rows;
        let scale_at = scratch.ptr + plan.layout.scale;
        let mut gate = None;
        let mut scale = None;
        if let Some(shared_gate) = input.shared_expert_gate {
            let mut written = unsafe {
                TensorMut::<bf16, 2>::new(scale_at, [rows, 1], [1, 1], u64::from(rows) * 2)?
            };
            self.combine
                .shared_scale(stream, input.x, shared_gate, &mut written)?;
            gate = Some(shared_gate);
            scale = Some(written);
        }
        if let Some(routed_in) = routed_peer {
            self.combine.join_routed(
                stream,
                &MoeJoinRouted {
                    routed_in,
                    shared_out,
                    scale: scale.map(|s| s.read()),
                    y: input.y,
                },
            )?;
        } else {
            let combine_input = MoeCombine {
                ids: input.ids,
                final_active: input.final_active,
                done: input.done,
                contributions: input.contributions,
                shared_out,
                x: input.x,
                shared_expert_gate: gate,
                scale,
                y: input.y,
            };
            self.combine.combine(stream, &combine_input)?;
        }
        Ok(())
    }

    /// The shared FFN of one wave: the gate/up group (2 problems) and the down
    /// group (1 problem) share one 9-pointer block [A|B|C] per group, uploaded
    /// with a single H2D. The result is the scratch-backed shared output.
    fn shared_ffn(
        &self,
        stream: &Arc<CudaStream>,
        input: &MoePrefillFinish,
        plan: &PrefillPlan,
        scratch: &Scratch,
    ) -> Result<Tensor<bf16, 2>> {
        let (rows, hidden, inter) = (plan.rows, plan.hidden, plan.shared_inter);
        let h1s_at = scratch.ptr + plan.layout.h1s;
        let act_s_at = scratch.ptr + plan.layout.act_s;
        let shared_out_at = scratch.ptr + plan.layout.shared_out;
        let activate = || -> Result<()> {
            self.silu.launch(
                stream,
                h1s_at,
                act_s_at,
                rows as usize,
                inter as usize,
                fused_act_mode(self.swiglu_rounding)?,
            )
        };
        if let Some(half) = &self.fp16 {
            let project =
                |first: u64, second: u64, x: u64, y: u64, columns: u32, inner: u32| -> Result<()> {
                    cubin::prepare_fp16_store_at(true, stream, &half.projections)?;
                    unsafe {
                        stream
                            .launch_builder(&half.shared_projection)
                            .arg(&first)
                            .arg(&second)
                            .arg(&x)
                            .arg(&y)
                            .arg(&(rows as i32))
                            .arg(&(columns as i32))
                            .arg(&(inner as i32))
                            .launch(crate::backend::gpu::LaunchConfig {
                                grid_dim: (
                                    columns.div_ceil(32),
                                    rows.div_ceil(32),
                                    if second == 0 { 1 } else { 2 },
                                ),
                                block_dim: (128, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                    }
                    cubin::finish_fp16_store_at(
                        true,
                        stream,
                        &half.projections,
                        "MoE shared projection",
                    )
                };
            project(
                input.shared_gate.ptr,
                input.shared_up.ptr,
                input.x.ptr,
                h1s_at,
                inter,
                hidden,
            )?;
            cubin::prepare_fp16_store_at(true, stream, &half.activation)?;
            activate()?;
            cubin::finish_fp16_store_at(true, stream, &half.activation, "MoE shared SiLU product")?;
            project(
                input.shared_down.ptr,
                0,
                act_s_at,
                shared_out_at,
                hidden,
                inter,
            )?;
        } else {
            let mut guard = self
                .stage
                .lock()
                .map_err(|_| anyhow::anyhow!("moe prefill stage mutex is poisoned"))?;
            let stage: &mut Stage = &mut guard;
            {
                stage.gemm1_copy_done.synchronize()?;
                let mirror = stage.gemm1_host.as_mut_slice()?;
                mirror[0] = input.shared_gate.ptr;
                mirror[1] = input.shared_up.ptr;
                mirror[2] = input.x.ptr;
                mirror[3] = input.x.ptr;
                mirror[4] = h1s_at;
                mirror[5] = h1s_at + elem(u64::from(inter));
                mirror[6] = input.shared_down.ptr;
                mirror[7] = act_s_at;
                mirror[8] = shared_out_at;
            }
            stage.arrays.clear();
            stage.arrays.push(GemmShape {
                m: inter,
                n: rows,
                k: hidden,
                lda: hidden,
                ldb: hidden,
                ldc: 2 * inter,
                size: 2,
            });
            let (base, _gs) = stage.gemm1_dev.device_ptr(stream);
            unsafe {
                htod_ptrs(
                    stream,
                    base,
                    &stage.gemm1_host,
                    9,
                    &mut stage.gemm1_copy_done,
                )?;
                self.grouped_gemm(stage, base, 2)
                    .context("moe prefill shared gate/up GEMM")?;
            }
            activate()?;
            stage.arrays.clear();
            stage.arrays.push(GemmShape {
                m: hidden,
                n: rows,
                k: inter,
                lda: inter,
                ldb: inter,
                ldc: hidden,
                size: 1,
            });
            unsafe {
                self.grouped_gemm(stage, base + 6 * 8, 1)
                    .context("moe prefill shared down GEMM")?;
            }
        }
        Ok(unsafe {
            Tensor::<bf16, 2>::new(
                shared_out_at,
                [rows, hidden],
                [u64::from(hidden), 1],
                u64::from(rows) * u64::from(hidden) * 2,
            )?
        })
    }

    /// The fused finish: the shared FFN, then the routed sum, the shared
    /// sigmoid gate and the residual add in one launch. `input.y` is the
    /// residual buffer, read and written in place.
    fn finish_body_residual(
        &self,
        stream: &Arc<CudaStream>,
        input: MoePrefillFinish,
        routed_peer: Option<Tensor<bf16, 2>>,
        plan: &PrefillPlan,
        scratch: &Scratch,
        add_residual: bool,
    ) -> Result<()> {
        let shared_out = self.shared_ffn(stream, &input, plan, scratch)?;
        let (residual, y_out) = if add_residual {
            (Some(input.y), None)
        } else {
            (None, Some(input.y))
        };
        if let Some(routed_in) = routed_peer {
            self.combine.join_routed_residual(
                stream,
                &MoeJoinRoutedResidual {
                    routed_in,
                    shared_out,
                    x: input.x,
                    shared_expert_gate: input.shared_expert_gate,
                    residual,
                    y_out,
                },
                1,
            )?;
        } else {
            self.combine.combine_residual(
                stream,
                &MoeCombineResidual {
                    ids: input.ids,
                    final_active: input.final_active,
                    done: input.done,
                    contributions: input.contributions,
                    shared_out,
                    x: input.x,
                    shared_expert_gate: input.shared_expert_gate,
                    residual,
                    y_out,
                },
                1,
            )?;
        }
        Ok(())
    }

    #[cfg(feature = "rocm")]
    fn rocm_bf16_gemm(
        &self,
        compact: (u64, usize, u32),
        block: u64,
        problems: usize,
        tensor_problems: usize,
        shape: (u32, u32),
        output_fp32: bool,
    ) -> Result<()> {
        let (tiles_ptr, small_problems, large_tiles) = compact;
        if small_problems > 0 {
            let kernel = if output_fp32 {
                &self.bf16_bm32_f32
            } else {
                &self.bf16_bm32
            };
            // SAFETY: small_problems <= tensor_problems all have 1..=32 rows in ascending order.
            unsafe {
                self.stream
                    .launch_builder(kernel)
                    .arg(&block)
                    .arg(&(problems as i32))
                    .arg(&(small_problems as i32))
                    .arg(&(shape.0 as i32))
                    .arg(&(shape.1 as i32))
                    .launch(crate::backend::gpu::LaunchConfig {
                        grid_dim: (shape.0.div_ceil(64), small_problems as u32, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        if large_tiles == 0 {
            return Ok(());
        }
        let kernel = if output_fp32 {
            &self.bf16_wmma_f32
        } else {
            &self.bf16_wmma
        };
        // SAFETY: validated BF16 expert slots and compacted tile indices cover the shape.
        unsafe {
            self.stream
                .launch_builder(kernel)
                .arg(&block)
                .arg(&tiles_ptr)
                .arg(&(problems as i32))
                .arg(&(tensor_problems as i32))
                .arg(&(large_tiles as i32))
                .arg(&(shape.0 as i32))
                .arg(&(shape.1 as i32))
                .launch(crate::backend::gpu::LaunchConfig {
                    grid_dim: (shape.0.div_ceil(128), large_tiles, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    fn native_gemm(
        &self,
        #[cfg(feature = "cuda")] stage: &Stage,
        #[cfg(feature = "rocm")] compact: (u64, usize, u32),
        block: u64,
        problems: usize,
        small: (usize, u32, bool),
        shape: (u32, u32),
        scale_offset: u64,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            let (tensor_problems, _, _) = small;
            if tensor_problems > 0 {
                let kernel = &self
                    .fp8
                    .as_ref()
                    .context("native expert GEMM missing")?
                    .gemm;
                let rows = stage
                    .runs
                    .last()
                    .context("native tensor-core groups missing")?
                    .0;
                // SAFETY: both native matrices and BF16 input/output views cover the validated shape.
                unsafe {
                    self.stream
                        .launch_builder(kernel)
                        .arg(&block)
                        .arg(&(problems as i32))
                        .arg(&(tensor_problems as i32))
                        .arg(&(shape.0 as i32))
                        .arg(&(shape.1 as i32))
                        .arg(&scale_offset)
                        .launch(crate::backend::gpu::LaunchConfig {
                            grid_dim: (
                                shape.0.div_ceil(128),
                                rows.div_ceil(W8A16_TILE_ROWS),
                                tensor_problems as u32,
                            ),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
            }
        }
        #[cfg(feature = "rocm")]
        {
            let (tensor_problems, _, _) = small;
            let (tiles_ptr, small_problems, large_tiles) = compact;
            if small_problems > 0 || large_tiles > 0 {
                let fp8 = self.fp8.as_ref().context("native expert GEMM missing")?;
                if small_problems > 0 {
                    // SAFETY: small_problems <= tensor_problems all have 1..=32 rows in ascending order.
                    unsafe {
                        self.stream
                            .launch_builder(&fp8.gemm_bm32)
                            .arg(&block)
                            .arg(&(problems as i32))
                            .arg(&(small_problems as i32))
                            .arg(&(shape.0 as i32))
                            .arg(&(shape.1 as i32))
                            .arg(&scale_offset)
                            .launch(crate::backend::gpu::LaunchConfig {
                                grid_dim: (shape.0.div_ceil(64), small_problems as u32, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                    }
                }
                if large_tiles > 0 {
                    let kernel = if shape.1 <= 512 {
                        &fp8.gemm_bk32
                    } else {
                        &fp8.gemm
                    };
                    // SAFETY: compacted active tiles and native expert pointers cover all rows > 32 problems.
                    unsafe {
                        self.stream
                            .launch_builder(kernel)
                            .arg(&block)
                            .arg(&tiles_ptr)
                            .arg(&(problems as i32))
                            .arg(&(tensor_problems as i32))
                            .arg(&(large_tiles as i32))
                            .arg(&(shape.0 as i32))
                            .arg(&(shape.1 as i32))
                            .arg(&scale_offset)
                            .launch(crate::backend::gpu::LaunchConfig {
                                grid_dim: (shape.0.div_ceil(128), large_tiles, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            })?;
                    }
                }
            }
        }
        self.small_gemm(block, problems, small, shape, Some(scale_offset))
    }

    fn small_gemm(
        &self,
        block: u64,
        problems: usize,
        small: (usize, u32, bool),
        shape: (u32, u32),
        scale_offset: Option<u64>,
    ) -> Result<()> {
        let (first, rows, output_fp32) = small;
        if first == problems {
            return Ok(());
        }
        let col_tiles = shape.0.div_ceil(LANE16_ROWS);
        let active_problems = problems - first;
        let fp8 = scale_offset.is_some();
        let fallback = if fp8 {
            &self
                .fp8
                .as_ref()
                .context("FP8 lane16 operator missing")?
                .lane16
        } else if output_fp32 {
            &self.lane16_f32
        } else {
            &self.lane16
        };
        let (kernel, grid_rows) = match &self.row_tiled {
            Some(tiled) => {
                if fp8 {
                    ensure!(
                        !output_fp32,
                        "FP8 row-tiled prefill supports BF16 output only"
                    );
                }
                match select_lane16_row_tile(rows, col_tiles, active_problems, tiled.sms, true) {
                    8 => (
                        if fp8 {
                            tiled
                                .w8a16_r8
                                .as_ref()
                                .context("W8A16 lane16 rows8 operator missing")?
                        } else if output_fp32 {
                            &tiled.fp32_r8
                        } else {
                            &tiled.bf16_r8
                        },
                        rows.div_ceil(8),
                    ),
                    4 => (
                        if fp8 {
                            tiled
                                .w8a16_r4
                                .as_ref()
                                .context("W8A16 lane16 rows4 operator missing")?
                        } else if output_fp32 {
                            &tiled.fp32_r4
                        } else {
                            &tiled.bf16_r4
                        },
                        rows.div_ceil(4),
                    ),
                    _ => (fallback, rows),
                }
            }
            None => (fallback, rows),
        };
        let offset = scale_offset.unwrap_or(0);
        let (problem_count, first_problem, columns, inner) = (
            problems as i32,
            first as i32,
            shape.0 as i32,
            shape.1 as i32,
        );
        // SAFETY: the stream-ordered A/B/C/rows mirror covers every selected problem and matrix.
        unsafe {
            let mut launch = self.stream.launch_builder(kernel);
            launch
                .arg(&block)
                .arg(&problem_count)
                .arg(&first_problem)
                .arg(&columns)
                .arg(&inner);
            if scale_offset.is_some() {
                launch.arg(&offset);
            }
            launch.launch(crate::backend::gpu::LaunchConfig {
                grid_dim: (col_tiles, grid_rows, active_problems as u32),
                block_dim: (BLOCK_THREADS, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }

    /// BF16 A/B/C, FP32 accumulation, alpha=1, beta=0, opA=T, opB=N.
    /// # Safety
    /// `block` must address 3*`problems` device pointers whose targets match
    /// the group shapes and are kept alive until the stream completes.
    unsafe fn grouped_gemm(&self, stage: &Stage, block: u64, problems: usize) -> Result<()> {
        let arrays = &stage.arrays;
        let n = arrays.m.len();
        if n == 0 {
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        unsafe {
            bs::cublasGemmGroupedBatchedEx(
                *self.blas.handle(),
                stage.transa.as_ptr(),
                stage.transb.as_ptr(),
                arrays.m.as_ptr(),
                arrays.n.as_ptr(),
                arrays.k.as_ptr(),
                stage.alpha.as_ptr().cast(),
                block as *const *const core::ffi::c_void,
                bs::cudaDataType_t::CUDA_R_16BF,
                arrays.lda.as_ptr(),
                (block + (problems as u64) * 8) as *const *const core::ffi::c_void,
                bs::cudaDataType_t::CUDA_R_16BF,
                arrays.ldb.as_ptr(),
                stage.beta.as_ptr().cast(),
                (block + 2 * (problems as u64) * 8) as *mut *mut core::ffi::c_void,
                bs::cudaDataType_t::CUDA_R_16BF,
                arrays.ldc.as_ptr(),
                n as i32,
                arrays.size.as_ptr(),
                bs::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            )
            .result()?;
        }
        #[cfg(feature = "rocm")]
        {
            let mut offset = 0usize;
            for group in 0..n {
                let size = usize::try_from(arrays.size[group])?;
                let end = offset
                    .checked_add(size)
                    .context("HIP grouped GEMM extent overflow")?;
                ensure!(end <= problems, "HIP grouped GEMM pointer extent exceeded");
                unsafe {
                    self.blas.bf16_gemm(
                        crate::backend::setup::LinearShape {
                            rows: usize::try_from(arrays.n[group])?,
                            output: usize::try_from(arrays.m[group])?,
                            input: usize::try_from(arrays.k[group])?,
                        },
                        [
                            block + offset as u64 * 8,
                            block + (problems + offset) as u64 * 8,
                            block + (2 * problems + offset) as u64 * 8,
                        ],
                        [
                            usize::try_from(arrays.lda[group])?,
                            usize::try_from(arrays.ldb[group])?,
                            usize::try_from(arrays.ldc[group])?,
                        ],
                        Some(size),
                        false,
                    )?;
                }
                offset = end;
            }
        }
        Ok(())
    }
}

fn elem(count: u64) -> u64 {
    count * 2
}

/// # Safety
/// `dst` must address `words` writable device words that no in-flight work
/// on the stream touches.
#[cfg(test)]
unsafe fn zero_words(stream: &Arc<CudaStream>, dst: u64, words: usize) -> Result<()> {
    stream.context().bind_to_thread()?;
    unsafe {
        #[cfg(feature = "cuda")]
        ds::cuMemsetD32Async(dst, 0, words, stream.cu_stream()).result()?;
        #[cfg(feature = "rocm")]
        stream.memset_words(dst, 0, words)?;
    }
    Ok(())
}

/// # Safety
/// `src` must address `words` i32 device words ordered before this call on
/// the stream.
unsafe fn dtoh_window(
    stream: &Arc<CudaStream>,
    src: u64,
    window: &mut PinnedHostSlice<i32>,
    words: usize,
) -> Result<()> {
    ensure!(
        words <= window.len(),
        "moe prefill D2H window {words} words exceeds the stage capacity {}",
        window.len()
    );
    stream.context().bind_to_thread()?;
    #[cfg(feature = "cuda")]
    let dst = window.as_mut_ptr()?;
    #[cfg(feature = "rocm")]
    let (span, _write) = unsafe { window.stream_synced_mut_slice(stream) };
    #[cfg(feature = "rocm")]
    let dst = span.as_mut_ptr();
    unsafe {
        #[cfg(feature = "rocm")]
        stream.copy_raw(dst as u64, src, words * size_of::<i32>(), 2)?;
        #[cfg(feature = "cuda")]
        ds::cuMemcpyDtoHAsync_v2(
            dst.cast(),
            src,
            words * std::mem::size_of::<i32>(),
            stream.cu_stream(),
        )
        .result()?;
    }
    Ok(())
}

/// # Safety
/// `dst` covers `words` u64 words ordered on `stream`. The host mirror stays
/// immutable until the recorded `done` event completes.
unsafe fn htod_ptrs(
    stream: &Arc<CudaStream>,
    dst: u64,
    src: &PinnedHostSlice<u64>,
    words: usize,
    done: &mut CudaEvent,
) -> Result<()> {
    ensure!(
        words <= src.len(),
        "moe prefill pointer mirror {words} words exceeds the stage capacity {}",
        src.len()
    );
    stream.context().bind_to_thread()?;
    #[cfg(feature = "cuda")]
    let host = src.as_ptr()?;
    #[cfg(feature = "rocm")]
    let (span, _read) = unsafe { src.stream_synced_slice(stream) };
    #[cfg(feature = "rocm")]
    let host = span.as_ptr();
    unsafe {
        #[cfg(feature = "rocm")]
        stream.copy_raw(dst, host as u64, words * size_of::<u64>(), 1)?;
        #[cfg(feature = "cuda")]
        ds::cuMemcpyHtoDAsync_v2(
            dst,
            host.cast(),
            words * std::mem::size_of::<u64>(),
            stream.cu_stream(),
        )
        .result()?;
    }
    done.record(stream)?;
    Ok(())
}
