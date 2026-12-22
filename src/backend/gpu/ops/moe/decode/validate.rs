use super::*;

pub(in crate::backend::gpu::ops::moe) struct DecodeDims {
    pub(super) rows: u32,
    pub(super) experts: u32,
    pub(super) top_k: u32,
    pub(super) hidden: u32,
    pub(super) inter: u32,
    pub(super) shared_inter: u32,
}

fn validate_decode_spans(
    input: &MoeDecode<'_>,
    scratch: &Scratch,
    expert_inter: u32,
    mode: LaunchMode,
) -> Result<()> {
    fn live<T: Copy, const N: usize>(t: Tensor<T, N>) -> (u64, u64) {
        (
            t.ptr,
            t.shape.iter().map(|&n| u64::from(n)).product::<u64>() * size_of::<T>() as u64,
        )
    }
    let routed = mode != LaunchMode::Shared;
    let shared = mode != LaunchMode::Routed;
    let rows = u64::from(input.x.shape[0]);
    let rb = rows * u64::from(input.ids.shape[1]) * u64::from(expert_inter) * 2;
    let sb = rows * u64::from(input.shared_gate.shape[0]) * 2;
    let skip = if routed { 0 } else { rb };
    let bytes = if shared {
        rb + sb
            + if input.shared_expert_gate.is_some() {
                rows * 2
            } else {
                0
            }
    } else {
        rb
    };
    let outputs = [
        (true, "scratch", (scratch.ptr + skip, bytes - skip)),
        (routed, "contributions", live(input.contributions)),
        (routed, "done", live(input.done.read())),
        (shared, "shared_out", live(input.shared_out.read())),
    ];
    let inputs = [
        (true, "x", live(input.x)),
        (routed, "ids", live(input.ids)),
        (routed, "active", live(input.active)),
        (routed, "weights", live(input.weights)),
        (routed, "slots_gate_up", live(input.slots_gate_up)),
        (routed, "slots_down", live(input.slots_down)),
        (routed, "slot_valid", live(input.slot_valid)),
        (routed, "slot_generation", live(input.slot_generation)),
        (routed, "assignment_gen", live(input.assignment_gen)),
        (shared, "shared_gate", live(input.shared_gate)),
        (shared, "shared_up", live(input.shared_up)),
        (shared, "shared_down", live(input.shared_down)),
        (
            shared && input.shared_expert_gate.is_some(),
            "shared_expert_gate",
            input.shared_expert_gate.map(live).unwrap_or((0, 0)),
        ),
    ];
    for (index, &(active, name, (ptr, len))) in outputs.iter().enumerate() {
        if active {
            for &(used, other, (p, n)) in outputs[..index].iter().chain(&inputs) {
                ensure!(
                    !used || spans_disjoint(ptr, len, p, n)?,
                    "decode {name} overlaps {other}"
                );
            }
        }
    }
    Ok(())
}

pub(in crate::backend::gpu::ops::moe) fn validate(
    input: &MoeDecode<'_>,
    scratch: &Scratch,
    expert_inter: u32,
    mode: LaunchMode,
) -> Result<DecodeDims> {
    input.x.validate()?;
    let (rows, hidden) = (input.x.shape[0], input.x.shape[1]);
    ensure!(
        (1..=crate::plan::linear::MAX_SKINNY_ROWS as u32).contains(&rows),
        "decode rows {rows} exceeds skinny bound={} (x shape {:?})",
        crate::plan::linear::MAX_SKINNY_ROWS,
        input.x.shape
    );
    ensure!(
        input.x.stride == [u64::from(hidden), 1],
        "decode x must be row-contiguous [rows, hidden] (shape {:?}, stride {:?})",
        input.x.shape,
        input.x.stride
    );
    input.ids.validate()?;
    let top_k = input.ids.shape[1];
    ensure!(
        input.ids.shape == [rows, top_k] && input.ids.stride == [u64::from(top_k), 1],
        "decode ids must be row-contiguous [rows, top_k] (shape {:?}, stride {:?})",
        input.ids.shape,
        input.ids.stride
    );
    input.assignment_gen.validate()?;
    ensure!(
        input.assignment_gen.shape == [rows, top_k]
            && input.assignment_gen.stride == [u64::from(top_k), 1],
        "decode assignment_gen must be row-contiguous [rows, top_k] (shape {:?}, stride {:?})",
        input.assignment_gen.shape,
        input.assignment_gen.stride
    );
    input.active.validate()?;
    ensure!(
        input.active.shape == [rows, top_k] && input.active.stride == [u64::from(top_k), 1],
        "decode active must be row-contiguous [rows, top_k] (shape {:?}, stride {:?})",
        input.active.shape,
        input.active.stride
    );
    input.weights.validate()?;
    ensure!(
        input.weights.shape == [rows, top_k] && input.weights.stride == [u64::from(top_k), 1],
        "decode weights must be row-contiguous [rows, top_k] (shape {:?}, stride {:?})",
        input.weights.shape,
        input.weights.stride
    );
    input.contributions.validate()?;
    ensure!(
        input.contributions.shape == [rows, top_k, hidden]
            && input.contributions.stride
                == [u64::from(top_k) * u64::from(hidden), u64::from(hidden), 1],
        "decode contributions must be dense [rows, top_k, hidden] (shape {:?}, stride {:?}, hidden {hidden})",
        input.contributions.shape,
        input.contributions.stride
    );
    let shared_out = input.shared_out.read();
    shared_out.validate()?;
    ensure!(
        shared_out.shape == [rows, hidden] && shared_out.stride == [u64::from(hidden), 1],
        "decode shared_out must be row-contiguous [rows, hidden] (shape {:?}, stride {:?})",
        shared_out.shape,
        shared_out.stride
    );
    let done = input.done.read();
    done.validate()?;
    ensure!(
        done.shape == [rows, top_k] && done.stride == [u64::from(top_k), 1],
        "decode done must be row-contiguous [rows, top_k] (shape {:?}, stride {:?})",
        done.shape,
        done.stride
    );
    input.slots_gate_up.validate()?;
    let experts = input.slots_gate_up.shape[0];
    input.slots_down.validate()?;
    input.slot_valid.validate()?;
    input.slot_generation.validate()?;
    ensure!(
        input.slots_gate_up.stride == [1]
            && input.slots_down.stride == [1]
            && input.slot_valid.stride == [1]
            && input.slot_generation.stride == [1]
            && input.slots_down.shape == [experts]
            && input.slot_valid.shape == [experts]
            && input.slot_generation.shape == [experts],
        "decode slot tables must be contiguous [experts] (gate_up {}, down {}, valid {}, generation {}, experts {experts})",
        input.slots_gate_up.shape[0],
        input.slots_down.shape[0],
        input.slot_valid.shape[0],
        input.slot_generation.shape[0]
    );
    input.shared_gate.validate().context("decode shared_gate")?;
    input.shared_up.validate().context("decode shared_up")?;
    let shared_inter = input.shared_gate.shape[0];
    for t in [&input.shared_gate, &input.shared_up] {
        ensure!(
            t.shape == [shared_inter, hidden] && t.stride == [u64::from(hidden), 1],
            "decode shared gate/up must be row-contiguous [shared_inter, hidden] (shape {:?}, stride {:?}, shared_inter {shared_inter}, hidden {hidden})",
            t.shape,
            t.stride
        );
    }
    input.shared_down.validate().context("decode shared_down")?;
    ensure!(
        input.shared_down.shape == [hidden, shared_inter]
            && input.shared_down.stride == [u64::from(shared_inter), 1],
        "decode shared_down must be row-contiguous [hidden, shared_inter] (shape {:?}, stride {:?}, hidden {hidden}, shared_inter {shared_inter})",
        input.shared_down.shape,
        input.shared_down.stride
    );
    if let Some(gate) = &input.shared_expert_gate {
        gate.validate().context("decode shared_expert_gate")?;
        ensure!(
            gate.shape == [hidden] && gate.stride == [1],
            "decode shared expert gate must be a contiguous [hidden] vector (shape {:?}, stride {:?}, hidden {hidden})",
            gate.shape,
            gate.stride
        );
    }
    ensure!(
        (1..=32).contains(&top_k),
        "decode top_k {top_k} outside [1,32] (ids shape {:?})",
        input.ids.shape
    );
    ensure!(
        hidden.is_multiple_of(8),
        "decode hidden {hidden} must be a multiple of 8"
    );
    ensure!(
        expert_inter > 0 && expert_inter.is_multiple_of(8),
        "decode expert inter {expert_inter} must be a multiple of 8"
    );
    ensure!(
        shared_inter.is_multiple_of(8),
        "decode shared inter {shared_inter} must be a multiple of 8"
    );
    ensure!(
        u64::from(hidden) * 2 <= 48 * 1024,
        "decode x row of {hidden} exceeds the gate_up kernel shared bytes"
    );
    ensure!(
        i32::try_from(experts).is_ok()
            && i32::try_from(expert_inter).is_ok()
            && i32::try_from(u64::from(rows) * u64::from(shared_inter)).is_ok(),
        "decode dimensions exceed signed kernel arguments: experts={experts} inter={expert_inter} shared_inter={shared_inter} rows={rows}"
    );
    scratch
        .validate(decode_scratch_bytes_mixed(
            rows as usize,
            top_k as usize,
            expert_inter as usize,
            shared_inter as usize,
        ))
        .with_context(|| {
            format!(
                "decode scratch rows={rows} top_k={top_k} expert_inter={expert_inter} shared_inter={shared_inter}"
            )
        })?;
    validate_decode_spans(input, scratch, expert_inter, mode)?;
    Ok(DecodeDims {
        rows,
        experts,
        top_k,
        hidden,
        inter: expert_inter,
        shared_inter,
    })
}

pub(in crate::backend::gpu::ops::moe) fn validate_w8a16(
    input: &MoeDecode<'_>,
    slot: &crate::experts::catalogue::Fp8Slot,
    scratch: &Scratch,
    expert_inter: u32,
    mode: LaunchMode,
) -> Result<DecodeDims> {
    use crate::{
        experts::catalogue::{ExpertGeometry, ExpertLayout},
        model_spec::ExpertFormat,
    };
    let dims = validate(input, scratch, expert_inter, mode)?;
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 1,
        experts: dims.experts,
        hidden: dims.hidden,
        intermediate: dims.inter,
        top_k: dims.top_k,
    };
    ensure!(
        ExpertLayout::new(ExpertFormat::Fp8W8a16, &geometry)?.fp8_slot() == Some(slot),
        "W8A16 decode slot differs from geometry"
    );
    Ok(dims)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::backend::gpu::ops::moe) enum LaunchMode {
    All,
    Routed,
    Shared,
}

pub(crate) fn validate_invariant_widths(
    hidden: u32,
    inter: u32,
    shared: Option<u32>,
) -> Result<()> {
    ensure!(
        hidden > 0 && inter > 0 && hidden.is_multiple_of(256) && inter.is_multiple_of(256),
        "invariant decode requires positive 256-aligned hidden={hidden} expert_inter={inter}"
    );
    if let Some(shared) = shared {
        ensure!(
            shared > 0 && shared.is_multiple_of(256) && shared <= hidden / 2,
            "invariant shared projections require positive 256-aligned shared_inter={shared} and two planes within hidden={hidden}"
        );
    }
    Ok(())
}
