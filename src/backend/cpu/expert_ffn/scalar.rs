use super::*;

pub(super) fn scalar_dot(x: &[f32], weights: &[bf16], form: Form) -> f32 {
    assert_eq!(x.len(), weights.len(), "dot operand width mismatch");
    let mut lanes = [0f32; LANES];
    match form {
        Form::Lane16 => {
            let mut k = 0;
            while k + LANES <= x.len() {
                for lane in 0..LANES {
                    lanes[lane] = x[k + lane].mul_add(f32::from(weights[k + lane]), lanes[lane]);
                }
                k += LANES;
            }
            while k < x.len() {
                let lane = k % LANES;
                lanes[lane] = x[k].mul_add(f32::from(weights[k]), lanes[lane]);
                k += 1;
            }
        }
        Form::Lane8 => {
            // The production kernel: lane L owns the 8-element vector at v = L, L+8, ...; each
            // vector is summed in index order from zero, then added to the lane accumulator.
            let vectors = x.len() / (LANES / 2);
            let mut accs = [0.0f32; LANES / 2];
            for v in 0..vectors {
                let mut inner = 0.0f32;
                for step in 0..LANES / 2 {
                    let index = v * (LANES / 2) + step;
                    inner = x[index].mul_add(f32::from(weights[index]), inner);
                }
                accs[v % (LANES / 2)] += inner;
            }
            for (lane, value) in lanes.iter_mut().zip(accs) {
                *lane = value;
            }
            let mut k = vectors * (LANES / 2);
            while k < x.len() {
                let lane = k % (LANES / 2);
                lanes[lane] = x[k].mul_add(f32::from(weights[k]), lanes[lane]);
                k += 1;
            }
        }
    }
    form.reduce(&mut lanes)
}

pub(super) fn scalar_dot_e4m3(x: &[f32], codes: &[u8], scale: bf16, form: Form) -> f32 {
    assert_eq!(x.len(), codes.len(), "dot operand width mismatch");
    let mut lanes = [0f32; LANES];
    let weight =
        |index: usize| f32::from(crate::numerics::fp8::effective_weight(codes[index], scale));
    match form {
        Form::Lane16 => {
            let mut k = 0;
            while k + LANES <= x.len() {
                for lane in 0..LANES {
                    lanes[lane] = x[k + lane].mul_add(weight(k + lane), lanes[lane]);
                }
                k += LANES;
            }
            while k < x.len() {
                let lane = k % LANES;
                lanes[lane] = x[k].mul_add(weight(k), lanes[lane]);
                k += 1;
            }
        }
        Form::Lane8 => {
            let vectors = x.len() / (LANES / 2);
            let mut accs = [0.0f32; LANES / 2];
            for v in 0..vectors {
                let mut inner = 0.0f32;
                for step in 0..LANES / 2 {
                    let index = v * (LANES / 2) + step;
                    inner = x[index].mul_add(weight(index), inner);
                }
                accs[v % (LANES / 2)] += inner;
            }
            for (lane, value) in lanes.iter_mut().zip(accs) {
                *lane = value;
            }
            let mut k = vectors * (LANES / 2);
            while k < x.len() {
                let lane = k % (LANES / 2);
                lanes[lane] = x[k].mul_add(weight(k), lanes[lane]);
                k += 1;
            }
        }
    }
    form.reduce(&mut lanes)
}

pub(super) fn scalar_gate_up(
    x_buf: &[f32],
    row_offsets: &[usize],
    gate: &[bf16],
    up: &[bf16],
    out: &mut [(f32, f32)],
    form: Form,
) {
    let width = gate.len();
    assert_eq!(width, up.len(), "gate/up width mismatch");
    assert_eq!(row_offsets.len(), out.len(), "gate/up row count mismatch");
    for (&offset, dst) in row_offsets.iter().zip(out.iter_mut()) {
        let x = &x_buf[offset..offset + width];
        *dst = (scalar_dot(x, gate, form), scalar_dot(x, up, form));
    }
}

pub(super) fn scalar_gate_up_e4m3(
    x_buf: &[f32],
    row_offsets: &[usize],
    pair: Fp8Pair<'_>,
    (gate_scale, up_scale): (bf16, bf16),
    out: &mut [(f32, f32)],
    form: Form,
) {
    let Fp8Pair {
        gate,
        up,
        scratch_w,
    } = pair;
    let width = gate.len();
    assert_eq!(width, up.len(), "gate/up width mismatch");
    assert_eq!(row_offsets.len(), out.len(), "gate/up row count mismatch");
    assert!(
        scratch_w.len() >= width,
        "gate_up_e4m3 scratch_w smaller than width"
    );
    for (&offset, dst) in row_offsets.iter().zip(out.iter_mut()) {
        let x = &x_buf[offset..offset + width];
        *dst = (
            scalar_dot_e4m3(x, gate, gate_scale, form),
            scalar_dot_e4m3(x, up, up_scale, form),
        );
    }
}

pub(super) fn scalar_down_rows(
    x_buf: &[f32],
    row_offsets: &[usize],
    down: &[bf16],
    out: &mut [f32],
    form: Form,
) {
    let width = down.len();
    assert_eq!(row_offsets.len(), out.len(), "down row count mismatch");
    for (&offset, dst) in row_offsets.iter().zip(out.iter_mut()) {
        *dst = scalar_dot(&x_buf[offset..offset + width], down, form);
    }
}

pub(super) fn scalar_down_rows_e4m3(
    x_buf: &[f32],
    row_offsets: &[usize],
    down: &[u8],
    down_scale: bf16,
    out: &mut [f32],
    scratch_w: &mut [f32],
    form: Form,
) {
    let width = down.len();
    assert_eq!(row_offsets.len(), out.len(), "down row count mismatch");
    assert!(
        scratch_w.len() >= width,
        "down_rows_e4m3 scratch_w smaller than width"
    );
    for (&offset, dst) in row_offsets.iter().zip(out.iter_mut()) {
        *dst = scalar_dot_e4m3(&x_buf[offset..offset + width], down, down_scale, form);
    }
}

pub(super) fn scalar_round(values: &[f32], out: &mut [bf16], _form: Form) {
    assert_eq!(values.len(), out.len(), "round operand width mismatch");
    for (value, target) in values.iter().zip(out.iter_mut()) {
        *target = bf16::from_f32(*value);
    }
}
