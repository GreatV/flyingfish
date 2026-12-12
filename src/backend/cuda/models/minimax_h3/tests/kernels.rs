use super::*;

fn gated_bit_diffs(name: &str, dim: usize, expected: &[bf16], actual: &[bf16]) -> usize {
    let mut n = 0usize;
    let mut shown = 0usize;
    for (i, (a, b)) in expected.iter().zip(actual).enumerate() {
        if a.to_bits() != b.to_bits() {
            if shown < 8 {
                println!(
                    "H3_GATED_RMS_DIFF name={name} index={i} row={} col={} expected_bits={:#06x} actual_bits={:#06x}",
                    i / dim,
                    i % dim,
                    a.to_bits(),
                    b.to_bits()
                );
                shown += 1;
            }
            n += 1;
        }
    }
    if n > shown {
        println!("H3_GATED_RMS_DIFF name={name} further={n}");
    }
    n
}

pub(super) fn stored_half_words(fp16: bool, name: &str, mut words: Vec<bf16>) -> Result<Vec<bf16>> {
    if fp16 {
        crate::format::tensors::bf16_table_to_runtime_half(name, &mut words)?;
    }
    Ok(words)
}

pub(super) fn is_stored_finite(fp16: bool, value: bf16) -> bool {
    if fp16 {
        half::f16::from_bits(value.to_bits()).is_finite()
    } else {
        value.is_finite()
    }
}

fn parent_gated_rms(s: &Arc<CudaStream>, kernels: &BlockKernels, g: &GatedAddRms) -> Result<()> {
    let rows = i32::try_from(g.rows)?;
    let dim = i32::try_from(g.dim)?;
    unsafe {
        s.launch_builder(&kernels.gated_add)
            .arg(&g.x)
            .arg(&g.y)
            .arg(&g.gate)
            .arg(&g.gate_index)
            .arg(&rows)
            .arg(&dim)
            .arg(&(g.gate_stride as u64))
            .arg(&g.gate_entries)
            .launch(LaunchConfig {
                grid_dim: (
                    u32::try_from(g.rows)?,
                    u32::try_from(g.dim.div_ceil(256))?,
                    1,
                ),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    kernels.rms_norm_modulate_f32(
        s,
        NormRows {
            input: g.x,
            weight: g.weight,
            output: g.output,
            rows: g.rows,
            dim: g.dim,
            threads: HIDDEN_NORM_THREADS,
            eps: g.eps,
        },
        ModulateRows {
            data: g.output,
            shift: g.shift,
            scale: g.scale,
            index: g.norm_index,
            rows: g.rows,
            dim: g.dim,
            stride: g.norm_stride,
            entries: g.norm_entries,
        },
    )
}

pub(super) fn gated_rms_parent_bits(
    s: &Arc<CudaStream>,
    kernels: &BlockKernels,
    dim: usize,
    cell: &GatedRmsCell,
) -> Result<usize> {
    let fp16 = kernels.fp16_store;
    let rows = cell.rows;
    let x_host = stored_half_words(
        fp16,
        "x",
        (0..rows * dim)
            .map(|i| bf16::from_f32(((i * 17 + 3) % 251) as f32 / 64.0 - 1.5))
            .collect(),
    )?;
    let y_host = stored_half_words(
        fp16,
        "y",
        (0..rows * dim)
            .map(|i| bf16::from_f32(((i * 13 + 9) % 239) as f32 / 32.0 - 2.0))
            .collect(),
    )?;
    let gate_index: Vec<u32> = (0..rows)
        .map(|r| ((r * 3 + 1) % cell.gate_entries as usize) as u32)
        .collect();
    let norm_index: Vec<u32> = (0..rows)
        .map(|r| ((r * 5 + r / 7) % cell.norm_entries as usize) as u32)
        .collect();
    let weight = stored_half_words(
        fp16,
        "weight",
        (0..dim)
            .map(|d| bf16::from_f32(0.75 + (d * 31 % 257) as f32 / 512.0))
            .collect(),
    )?;
    let gate_table = stored_half_words(
        fp16,
        "gate_table",
        (0..cell.gate_stride * cell.gate_entries as usize)
            .map(|i| bf16::from_f32(((i * 19 + 5) % 191) as f32 / 96.0 - 0.4))
            .collect(),
    )?;
    let norm_table = stored_half_words(
        fp16,
        "norm_table",
        (0..cell.norm_stride * cell.norm_entries as usize)
            .map(|i| bf16::from_f32(((i * 23 + 11) % 181) as f32 / 80.0 - 0.7))
            .collect(),
    )?;
    let x_parent = s.clone_htod(&x_host)?;
    let x_fused = s.clone_htod(&x_host)?;
    let y_parent = s.clone_htod(&y_host)?;
    let y_fused = s.clone_htod(&y_host)?;
    let out_parent = s.alloc_zeros::<bf16>(rows * dim)?;
    let out_fused = s.alloc_zeros::<bf16>(rows * dim)?;
    let gate = s.clone_htod(&gate_table)?;
    let norm = s.clone_htod(&norm_table)?;
    let gamma = s.clone_htod(&weight)?;
    let gate_ids = s.clone_htod(&gate_index)?;
    let norm_ids = s.clone_htod(&norm_index)?;
    let spec = |x: u64, y: u64, separate: u64| GatedAddRms {
        x,
        y,
        gate: pointer(&gate, s),
        gate_index: pointer(&gate_ids, s),
        gate_stride: cell.gate_stride,
        gate_entries: cell.gate_entries,
        weight: pointer(&gamma, s),
        output: if cell.alias_output { y } else { separate },
        shift: pointer(&norm, s),
        scale: pointer(&norm, s) + 2 * dim as u64,
        norm_index: pointer(&norm_ids, s),
        norm_stride: cell.norm_stride,
        norm_entries: cell.norm_entries,
        rows,
        dim,
        eps: 1e-5,
    };
    let parent = spec(
        pointer(&x_parent, s),
        pointer(&y_parent, s),
        pointer(&out_parent, s),
    );
    let fused = spec(
        pointer(&x_fused, s),
        pointer(&y_fused, s),
        pointer(&out_fused, s),
    );
    parent_gated_rms(s, kernels, &parent)?;
    kernels.gated_add_rms(s, &fused)?;
    let x_bits = gated_bit_diffs(
        "x",
        dim,
        &s.clone_dtoh(&x_parent)?,
        &s.clone_dtoh(&x_fused)?,
    );
    let norm_expected = if cell.alias_output {
        s.clone_dtoh(&y_parent)?
    } else {
        s.clone_dtoh(&out_parent)?
    };
    let norm_actual = if cell.alias_output {
        s.clone_dtoh(&y_fused)?
    } else {
        s.clone_dtoh(&out_fused)?
    };
    ensure!(
        norm_expected
            .iter()
            .chain(&norm_actual)
            .all(|v| is_stored_finite(fp16, *v)),
        "RUNNER_FAIL nonfinite gated RMSNorm"
    );
    Ok(x_bits + gated_bit_diffs("norm", dim, &norm_expected, &norm_actual))
}

pub(super) fn gated_rms_raw_control(
    s: &Arc<CudaStream>,
    kernels: &BlockKernels,
    dim: usize,
) -> Result<usize> {
    let fp16 = kernels.fp16_store;
    let rows = 2usize;
    let special = if fp16 {
        bf16::from_bits(half::f16::from_f32(1.0 + 1.0 / 1024.0).to_bits())
    } else {
        bf16::from_f32(1.01)
    };
    let mut x_host = stored_half_words(fp16, "x", vec![bf16::ONE; rows * dim])?;
    let mut y_host = stored_half_words(fp16, "y", vec![bf16::ONE; rows * dim])?;
    let mut gate_host = stored_half_words(fp16, "gate", vec![bf16::ONE; dim])?;
    x_host[0] = special;
    y_host[0] = special;
    gate_host[0] = special;
    let weight = stored_half_words(fp16, "weight", vec![bf16::ONE; dim])?;
    let shift = stored_half_words(fp16, "shift", vec![bf16::ZERO; dim])?;
    let scale = stored_half_words(fp16, "scale", vec![bf16::ZERO; dim])?;
    let index = vec![0u32; rows];
    let x_rounded = s.clone_htod(&x_host)?;
    let x_raw = s.clone_htod(&x_host)?;
    let y = s.clone_htod(&y_host)?;
    let out_rounded = s.alloc_zeros::<bf16>(rows * dim)?;
    let out_raw = s.alloc_zeros::<bf16>(rows * dim)?;
    let gate = s.clone_htod(&gate_host)?;
    let gamma = s.clone_htod(&weight)?;
    let shift = s.clone_htod(&shift)?;
    let scale = s.clone_htod(&scale)?;
    let ids = s.clone_htod(&index)?;
    let spec = |x: u64, out: u64| GatedAddRms {
        x,
        y: pointer(&y, s),
        gate: pointer(&gate, s),
        gate_index: pointer(&ids, s),
        gate_stride: dim,
        gate_entries: 1,
        weight: pointer(&gamma, s),
        output: out,
        shift: pointer(&shift, s),
        scale: pointer(&scale, s),
        norm_index: pointer(&ids, s),
        norm_stride: dim,
        norm_entries: 1,
        rows,
        dim,
        eps: 1e-5,
    };
    let rounded = spec(pointer(&x_rounded, s), pointer(&out_rounded, s));
    let raw = spec(pointer(&x_raw, s), pointer(&out_raw, s));
    kernels.gated_add_rms(s, &rounded)?;
    kernels.gated_add_rms_raw(s, &raw)?;
    let x_bits = gated_bit_diffs(
        "control_x",
        dim,
        &s.clone_dtoh(&x_rounded)?,
        &s.clone_dtoh(&x_raw)?,
    );
    ensure!(
        x_bits == 0,
        "RUNNER_FAIL raw-variance control changed the stored residual"
    );
    let expected = s.clone_dtoh(&out_rounded)?;
    let actual = s.clone_dtoh(&out_raw)?;
    ensure!(
        expected
            .iter()
            .chain(&actual)
            .all(|v| is_stored_finite(fp16, *v)),
        "RUNNER_FAIL nonfinite raw-variance control"
    );
    let mut rows_differ = 0usize;
    for row in 0..rows {
        let start = row * dim;
        let differ = expected[start..start + dim]
            .iter()
            .zip(&actual[start..start + dim])
            .any(|(a, b)| a.to_bits() != b.to_bits());
        if differ {
            rows_differ += 1;
            let _ = gated_bit_diffs(
                "control_norm",
                dim,
                &expected[start..start + dim],
                &actual[start..start + dim],
            );
        }
    }
    Ok(rows_differ)
}

use crate::backend::cuda::testing::physical_half;
use crate::backend::cuda::testing::widen_half;

fn half_round(value: f32, fp16: bool) -> f32 {
    widen_half(physical_half(value, fp16), fp16)
}

fn norm_sep_min(fp16: bool) -> f32 {
    if fp16 { 0.001953125 } else { 0.015625 }
}

/// Host of `norm_scale`: `pre_weight` rounds `x * rstd` before the weight multiply.
fn host_norm_rows(
    x: &[bf16],
    weight: &[bf16],
    (rows, dim): (usize, usize),
    (eps, pre_weight, fp16): (f32, bool, bool),
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for row in 0..rows {
        let mut ssq = 0.0f32;
        for value in &x[row * dim..(row + 1) * dim] {
            let v = widen_half(*value, fp16);
            ssq += v * v;
        }
        let rstd = 1.0 / (ssq / dim as f32 + eps).sqrt();
        for (d, value) in x[row * dim..(row + 1) * dim].iter().enumerate() {
            let normalized = widen_half(*value, fp16) * rstd;
            let w = widen_half(weight[d], fp16);
            let scaled = if pre_weight {
                half_round(normalized, fp16) * w
            } else {
                normalized * w
            };
            out[row * dim + d] = half_round(scaled, fp16);
        }
    }
    out
}

fn host_modulate(value: f32, shift: f32, scale: f32, fp16: bool) -> f32 {
    let weighted = half_round(value, fp16);
    let factor = half_round(1.0 + scale, fp16);
    let scaled = half_round(weighted * factor, fp16);
    half_round(scaled + shift, fp16)
}

fn f32_abs_diff(actual: &[bf16], expected: &[f32], fp16: bool) -> (usize, f32) {
    let mut n = 0usize;
    let mut max = 0.0f32;
    for (got, want) in actual.iter().zip(expected) {
        let value = widen_half(*got, fp16);
        let delta = (value - want).abs();
        if value.to_bits() != want.to_bits() {
            n += 1;
        }
        max = max.max(delta);
    }
    (n, max)
}

#[test]
#[ignore = "GPU test"]
fn conditioner_qk_matches_serial_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let s = &device.stream;
    let kernels = BlockKernels::new(&device)?;
    let word = |x| {
        if kernels.fp16_store {
            bf16::from_bits(half::f16::from_f32(x).to_bits())
        } else {
            bf16::from_f32(x)
        }
    };
    for (rows, qh, kh, d) in [(7usize, 64usize, 8usize, 128usize), (3, 4, 2, 18)] {
        let dims = [rows, qh, kh, d];
        let eps = 1e-6f32;
        let data = |count: usize, seed: usize| {
            (0..count)
                .map(|i| word(((i * seed + seed) % 251) as f32 / 91.0 - 1.0))
                .collect::<Vec<_>>()
        };
        let q = s.clone_htod(&data(rows * qh * d, 13))?;
        let k = s.clone_htod(&data(rows * kh * d, 19))?;
        let v = s.clone_htod(&data(rows * kh * d, 31))?;
        let qw = s.clone_htod(&data(d, 11))?;
        let kw = s.clone_htod(&data(d, 43))?;
        let table = s.clone_htod(&data(rows * d, 23))?;
        let alloc = |n| s.alloc_zeros::<bf16>(n);
        let qo = alloc(q.len())?;
        let ko = alloc(k.len())?;
        let vo = alloc(v.len())?;
        let expected_q = alloc(q.len())?;
        let norm_k = alloc(k.len())?;
        let expected_k = alloc(k.len())?;
        let expected_v = alloc(v.len())?;
        for (x, w, y, heads) in [(&q, &qw, &expected_q, qh), (&k, &kw, &norm_k, kh)] {
            kernels.rms_norm(
                s,
                NormRows {
                    input: pointer(x, s),
                    weight: pointer(w, s),
                    output: pointer(y, s),
                    rows: rows * heads,
                    dim: d,
                    threads: HEAD_NORM_THREADS,
                    eps,
                },
            )?;
        }
        unsafe {
            s.launch_builder(&kernels.rotary)
                .arg(&pointer(&expected_q, s))
                .arg(&pointer(&norm_k, s))
                .arg(&pointer(&v, s))
                .arg(&pointer(&expected_k, s))
                .arg(&pointer(&expected_v, s))
                .arg(&pointer(&table, s))
                .arg(&0i32)
                .arg(&(rows as i32))
                .arg(&(qh as i32))
                .arg(&(kh as i32))
                .arg(&(d as i32))
                .arg(&(d as i32))
                .arg(&(rows as i32))
                .launch(flat(rows * (qh + kh) * d))?;
        }
        kernels.conditioner_qk(
            s,
            [pointer(&q, s), pointer(&k, s), pointer(&v, s)],
            [pointer(&qw, s), pointer(&kw, s), pointer(&table, s)],
            [pointer(&qo, s), pointer(&ko, s), pointer(&vo, s)],
            dims,
            eps,
        )?;
        for (got, want) in [(&qo, &expected_q), (&ko, &expected_k), (&vo, &expected_v)] {
            ensure!(
                s.clone_dtoh(got)?
                    .iter()
                    .zip(s.clone_dtoh(want)?)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "Q/K/V word mismatch"
            );
        }
        let got = s.clone_dtoh(&ko)?;
        ensure!(
            (0..rows * kh).any(|i| got[i * d..(i + 1) * d]
                != got[(i % kh * rows + i / kh) * d..(i % kh * rows + i / kh + 1) * d]),
            "row-major K control escaped"
        );
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a reserved GPU window"]
fn qk_rope_fusion_matches_parent_gpu() -> Result<()> {
    use cudarc::driver::sys::{CUdevice_attribute as DA, CUfunction_attribute as FA};
    let device = Device::new(0)?;
    let s = &device.stream;
    let kernels = BlockKernels::new(&device)?;
    let max_threads_sm = u32::try_from(
        device
            .ctx
            .attribute(DA::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR)?,
    )?;
    for (label, func) in [
        ("rotary_q", &kernels.rotary_q),
        ("rotary_kv", &kernels.rotary_kv),
    ] {
        let local_bytes = func.get_attribute(FA::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
        let regs = func.get_attribute(FA::CU_FUNC_ATTRIBUTE_NUM_REGS)?;
        let smem = func.get_attribute(FA::CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)?;
        let active_blocks =
            func.occupancy_max_active_blocks_per_multiprocessor(QK_ROPE_THREADS, 0, None)?;
        let active_warps = active_blocks * (QK_ROPE_THREADS / 32);
        println!(
            "H3_QK_ROPE_OCCUPANCY kernel={label} threads={QK_ROPE_THREADS} active_blocks={active_blocks} active_warps={active_warps} regs={regs} smem={smem} local={local_bytes}"
        );
        ensure!(
            local_bytes == 0,
            "{label} spills to local memory ({local_bytes} B)"
        );
        ensure!(
            active_blocks * QK_ROPE_THREADS >= max_threads_sm.min(1536),
            "{label} occupancy {active_warps} warps/SM below target on max_threads={max_threads_sm}"
        );
    }

    let cases = [
        (
            "prod", 1000usize, 56usize, 128usize, 96usize, 0i32, 1000usize,
        ),
        (
            "refiner", 14usize, 56usize, 128usize, 96usize, 0i32, 14usize,
        ),
        (
            "ragged_start",
            13usize,
            57usize,
            128usize,
            96usize,
            5i32,
            29usize,
        ),
        (
            "plain_no_rope",
            9usize,
            7usize,
            128usize,
            0usize,
            2i32,
            15usize,
        ),
    ];
    for (label, rows, heads, dim, rotary, start, capacity) in cases {
        let elements = rows * heads * dim;
        let kv_elements = heads * capacity * dim;
        let head_rows = rows * heads;
        let rows_i = i32::try_from(rows)?;
        let head_rows_i = i32::try_from(head_rows)?;
        let dim_i = i32::try_from(dim)?;
        let heads_i = i32::try_from(heads)?;
        let rotary_i = i32::try_from(rotary)?;
        let capacity_i = i32::try_from(capacity)?;
        let eps = 1.0e-5f32;
        let host = |offset: usize| -> Vec<bf16> {
            (0..elements)
                .map(|i| bf16::from_f32((((i * 37 + offset) % 509) as f32 - 254.0) / 127.0))
                .collect()
        };
        let q = host(0);
        let k = host(71);
        let v = host(143);
        let mut q_init = vec![bf16::ZERO; kv_elements];
        q_init[..elements].copy_from_slice(&q);
        let weight: Vec<bf16> = (0..dim)
            .map(|i| bf16::from_f32(0.5 + (i * 13 % 29) as f32 / 29.0))
            .collect();
        let table: Vec<bf16> = (0..=(capacity * rotary.max(1)))
            .map(|i| bf16::from_f32((i as f32 * 0.017).cos()))
            .collect();
        let weight = s.clone_htod(&weight)?;
        let table = s.clone_htod(&table)?;
        let mut q_parent = s.clone_htod(&q_init)?;
        let mut k_parent = s.alloc_zeros::<bf16>(kv_elements)?;
        let v_parent = s.clone_htod(&v)?;
        let k_fused = s.clone_htod(&k)?;
        let mut q_norm_parent = s.alloc_zeros::<bf16>(elements)?;
        let mut k_norm_parent = s.alloc_zeros::<bf16>(elements)?;
        let norm_grid = LaunchConfig {
            grid_dim: (u32::try_from(head_rows)?, 1, 1),
            block_dim: (HEAD_NORM_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        let qk_rope_cfg = LaunchConfig {
            grid_dim: (u32::try_from(head_rows.div_ceil(QK_ROPE_WARPS))?, 1, 1),
            block_dim: (QK_ROPE_THREADS, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            s.launch_builder(&kernels.norm_f32)
                .arg(&q_parent)
                .arg(&weight)
                .arg(&mut q_norm_parent)
                .arg(&head_rows_i)
                .arg(&dim_i)
                .arg(&eps)
                .launch(norm_grid)?;
            s.launch_builder(&kernels.norm_f32)
                .arg(&k_fused)
                .arg(&weight)
                .arg(&mut k_norm_parent)
                .arg(&head_rows_i)
                .arg(&dim_i)
                .arg(&eps)
                .launch(norm_grid)?;
            s.launch_builder(&kernels.rotary)
                .arg(&mut q_norm_parent)
                .arg(&k_norm_parent)
                .arg(&v_parent)
                .arg(&mut k_parent)
                .arg(&mut q_parent)
                .arg(&table)
                .arg(&start)
                .arg(&rows_i)
                .arg(&heads_i)
                .arg(&heads_i)
                .arg(&dim_i)
                .arg(&rotary_i)
                .arg(&capacity_i)
                .launch(flat(2 * elements))?;
        }
        let q_fused = s.clone_htod(&q_init)?;
        let v_fused = s.clone_htod(&v)?;
        let mut q_norm_fused = s.alloc_zeros::<bf16>(elements)?;
        let k_norm_fused = s.alloc_zeros::<bf16>(kv_elements)?;
        unsafe {
            s.launch_builder(&kernels.rotary_q)
                .arg(&pointer(&q_fused, s))
                .arg(&weight)
                .arg(&mut q_norm_fused)
                .arg(&table)
                .arg(&start)
                .arg(&rows_i)
                .arg(&heads_i)
                .arg(&dim_i)
                .arg(&rotary_i)
                .arg(&capacity_i)
                .arg(&eps)
                .launch(qk_rope_cfg)?;
            s.launch_builder(&kernels.rotary_kv)
                .arg(&pointer(&k_fused, s))
                .arg(&weight)
                .arg(&v_fused)
                .arg(&pointer(&k_norm_fused, s))
                .arg(&pointer(&q_fused, s))
                .arg(&table)
                .arg(&start)
                .arg(&rows_i)
                .arg(&heads_i)
                .arg(&dim_i)
                .arg(&rotary_i)
                .arg(&capacity_i)
                .arg(&eps)
                .launch(qk_rope_cfg)?;
        }
        let v_ref = s.clone_dtoh(&q_parent)?;
        let q_ref = s.clone_dtoh(&q_norm_parent)?;
        let k_ref = s.clone_dtoh(&k_parent)?;
        let v_got = s.clone_dtoh(&q_fused)?;
        let q_got = s.clone_dtoh(&q_norm_fused)?;
        let k_got = s.clone_dtoh(&k_norm_fused)?;
        let q_mismatch = q_ref
            .iter()
            .zip(&q_got)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let k_mismatch = k_ref
            .iter()
            .zip(&k_got)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let v_mismatch = v_ref
            .iter()
            .zip(&v_got)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        ensure!(
            q_mismatch == 0 && k_mismatch == 0 && v_mismatch == 0,
            "Q/K/V fusion mismatches {label} rows={rows}: {q_mismatch}/{k_mismatch}/{v_mismatch}"
        );
        let mut mutant_mismatch = 0usize;
        if rotary > 0 {
            let q_mutant = s.clone_htod(&q)?;
            let mut q_norm_mutant = s.alloc_zeros::<bf16>(elements)?;
            unsafe {
                s.launch_builder(&kernels.rotary_q)
                    .arg(&q_mutant)
                    .arg(&weight)
                    .arg(&mut q_norm_mutant)
                    .arg(&(pointer(&table, s) + 2))
                    .arg(&start)
                    .arg(&rows_i)
                    .arg(&heads_i)
                    .arg(&dim_i)
                    .arg(&rotary_i)
                    .arg(&capacity_i)
                    .arg(&eps)
                    .launch(qk_rope_cfg)?;
            }
            let q_mutant = s.clone_dtoh(&q_norm_mutant)?;
            mutant_mismatch = q_ref
                .iter()
                .zip(&q_mutant)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            ensure!(
                mutant_mismatch > 0,
                "one-position RoPE mutant was not detected on {label}"
            );
        }
        if label == "refiner" {
            // Perturb one input element in [row=0, head=2] (inside CTA 0) and assert 0 bleed to sibling warps.
            let (p_row, p_head, p_col) = (0usize, 2usize, 5usize);
            let idx = (p_row * heads + p_head) * dim + p_col;
            let mut q_p_host = q_init.clone();
            let mut k_p_host = k.clone();
            let mut v_p_host = v.clone();
            q_p_host[idx] = bf16::from_f32(q_p_host[idx].to_f32() + 1.0);
            k_p_host[idx] = bf16::from_f32(k_p_host[idx].to_f32() + 1.0);
            v_p_host[idx] = bf16::from_f32(v_p_host[idx].to_f32() + 1.0);
            let q_p_dev = s.clone_htod(&q_p_host)?;
            let k_p_dev = s.clone_htod(&k_p_host)?;
            let v_p_dev = s.clone_htod(&v_p_host)?;
            let mut q_out_p = s.alloc_zeros::<bf16>(elements)?;
            let k_out_p = s.alloc_zeros::<bf16>(kv_elements)?;
            unsafe {
                s.launch_builder(&kernels.rotary_q)
                    .arg(&pointer(&q_p_dev, s))
                    .arg(&weight)
                    .arg(&mut q_out_p)
                    .arg(&table)
                    .arg(&start)
                    .arg(&rows_i)
                    .arg(&heads_i)
                    .arg(&dim_i)
                    .arg(&rotary_i)
                    .arg(&capacity_i)
                    .arg(&eps)
                    .launch(qk_rope_cfg)?;
                s.launch_builder(&kernels.rotary_kv)
                    .arg(&pointer(&k_p_dev, s))
                    .arg(&weight)
                    .arg(&v_p_dev)
                    .arg(&pointer(&k_out_p, s))
                    .arg(&pointer(&q_p_dev, s))
                    .arg(&table)
                    .arg(&start)
                    .arg(&rows_i)
                    .arg(&heads_i)
                    .arg(&dim_i)
                    .arg(&rotary_i)
                    .arg(&capacity_i)
                    .arg(&eps)
                    .launch(qk_rope_cfg)?;
            }
            let q_p_got = s.clone_dtoh(&q_out_p)?;
            let k_p_got = s.clone_dtoh(&k_out_p)?;
            let v_p_got = s.clone_dtoh(&q_p_dev)?;
            let q_target_start = (p_row * heads + p_head) * dim;
            let kv_target_start = (p_head * capacity + usize::try_from(start)? + p_row) * dim;
            let mut q_hit = 0usize;
            let mut q_bleed = 0usize;
            for (i, (a, b)) in q_ref.iter().zip(&q_p_got).enumerate() {
                if a.to_bits() != b.to_bits() {
                    if (q_target_start..q_target_start + dim).contains(&i) {
                        q_hit += 1;
                    } else {
                        q_bleed += 1;
                    }
                }
            }
            let mut k_hit = 0usize;
            let mut k_bleed = 0usize;
            for (i, (a, b)) in k_ref.iter().zip(&k_p_got).enumerate() {
                if a.to_bits() != b.to_bits() {
                    if (kv_target_start..kv_target_start + dim).contains(&i) {
                        k_hit += 1;
                    } else {
                        k_bleed += 1;
                    }
                }
            }
            let mut v_hit = 0usize;
            let mut v_bleed = 0usize;
            for (i, (a, b)) in v_ref.iter().zip(&v_p_got).enumerate() {
                if a.to_bits() != b.to_bits() {
                    if (kv_target_start..kv_target_start + dim).contains(&i) {
                        v_hit += 1;
                    } else {
                        v_bleed += 1;
                    }
                }
            }
            ensure!(
                q_hit > 0
                    && k_hit > 0
                    && v_hit == 1
                    && q_bleed == 0
                    && k_bleed == 0
                    && v_bleed == 0,
                "CTA warp isolation failed: hit={q_hit}/{k_hit}/{v_hit} bleed={q_bleed}/{k_bleed}/{v_bleed}"
            );
            println!(
                "H3_QK_ROPE_ISOLATION case={label} hit={q_hit}/{k_hit}/{v_hit} bleed={q_bleed}/{k_bleed}/{v_bleed}"
            );
        }
        println!(
            "H3_QK_ROPE_FUSION case={label} rows={rows} heads={heads} start={start} cap={capacity} rotary={rotary} q_mismatch={q_mismatch} k_mismatch={k_mismatch} v_mismatch={v_mismatch} mutant_mismatch={mutant_mismatch}"
        );
    }
    Ok(())
}

/// The f32-weight kernels match the post-weight cast and miss the pre-weight cast, at the
/// head-dim Q/K rows and the plain and modulated hidden-dim rows. The BF16 kernels do the
/// opposite.
#[test]
#[ignore = "GPU"]
fn h3_norms_match_the_post_weight_round_gpu() -> Result<()> {
    let device = Device::new(0)?;
    let fp16 = device.info.arch.fp16_stored_half();
    let sep_min = norm_sep_min(fp16);
    let s = &device.stream;
    device.finish_upload()?;
    let kernels = BlockKernels::new(&device)?;
    let eps = 1.0e-5f32;
    let pattern = |len: usize, stride: usize, bias: usize| -> Vec<bf16> {
        (0..len)
            .map(|i| physical_half(((i * stride + bias) % 251) as f32 / 17.0 - 7.0, fp16))
            .collect()
    };
    let weight_of = |dim: usize| -> Vec<bf16> {
        (0..dim)
            .map(|d| physical_half(0.5 + (d * 13 % 64) as f32 / 32.0, fp16))
            .collect()
    };
    // `closer_to_post`: the output follows the post-weight composition (the f32-weight
    // kernel); otherwise the pre-weight one (the BF16 kernel).
    let score = |label: &str,
                 closer_to_post: bool,
                 actual: &[bf16],
                 pre: &[f32],
                 post: &[f32]|
     -> Result<()> {
        let (pre_n, pre_max) = f32_abs_diff(actual, pre, fp16);
        let (post_n, post_max) = f32_abs_diff(actual, post, fp16);
        let pre_words: Vec<bf16> = pre
            .iter()
            .copied()
            .map(|v| physical_half(v, fp16))
            .collect();
        let (formula_n, formula_max) = f32_abs_diff(&pre_words, post, fp16);
        println!(
            "H3_NORM_CONTROL {label} pre_diff={pre_n} pre_max={pre_max:.8} post_diff={post_n} post_max={post_max:.8} formula_diff={formula_n} formula_max={formula_max:.8}"
        );
        ensure!(
            formula_n > 0 && formula_max >= sep_min,
            "RUNNER_FAIL {label} formulas do not separate"
        );
        if closer_to_post {
            ensure!(
                post_n * 10 < pre_n,
                "DEFECT {label} f32-weight kernel matches the pre-weight round pre_diff={pre_n} post_diff={post_n}"
            );
            ensure!(
                pre_n > 0 && pre_max >= sep_min,
                "DEFECT {label} pre-weight composition not separated"
            );
        } else {
            ensure!(
                pre_n * 10 < post_n,
                "DEFECT {label} bf16 kernel matches the post-weight round pre_diff={pre_n} post_diff={post_n}"
            );
        }
        Ok(())
    };

    // Head-dim Q/K rows without a BF16 kernel form, and plain hidden-dim rows (refiner
    // norm1/norm2 and final_norm).
    for (site, rows, dim, threads) in [
        ("qk", 8usize, 128usize, HEAD_NORM_THREADS),
        ("qk", 3, 64, HEAD_NORM_THREADS),
        ("hidden", 3, 128, HIDDEN_NORM_THREADS),
        ("hidden", 1, 5376, HIDDEN_NORM_THREADS),
    ] {
        let x = pattern(rows * dim, 17, 3);
        let w = weight_of(dim);
        let pre = host_norm_rows(&x, &w, (rows, dim), (eps, true, fp16));
        let post = host_norm_rows(&x, &w, (rows, dim), (eps, false, fp16));
        let input = s.clone_htod(&x)?;
        let gamma = s.clone_htod(&w)?;
        let y = s.alloc_zeros::<bf16>(rows * dim)?;
        kernels.rms_norm_f32(
            s,
            NormRows {
                input: pointer(&input, s),
                weight: pointer(&gamma, s),
                output: pointer(&y, s),
                rows,
                dim,
                threads,
                eps,
            },
        )?;
        score(
            &format!("{site}-f32-{rows}x{dim}"),
            true,
            &s.clone_dtoh(&y)?,
            &pre,
            &post,
        )?;
    }

    // The HyperFlow 3x128 Q/K rows run both kernels.
    let (rows, dim) = (3usize, 128usize);
    let x = pattern(rows * dim, 17, 3);
    let w = weight_of(dim);
    let pre = host_norm_rows(&x, &w, (rows, dim), (eps, true, fp16));
    let post = host_norm_rows(&x, &w, (rows, dim), (eps, false, fp16));
    let input = s.clone_htod(&x)?;
    let gamma = s.clone_htod(&w)?;
    let y_f32 = s.alloc_zeros::<bf16>(rows * dim)?;
    let y_bf16 = s.alloc_zeros::<bf16>(rows * dim)?;
    let norm = |output: &CudaSlice<bf16>| NormRows {
        input: pointer(&input, s),
        weight: pointer(&gamma, s),
        output: pointer(output, s),
        rows,
        dim,
        threads: HEAD_NORM_THREADS,
        eps,
    };
    kernels.rms_norm_f32(s, norm(&y_f32))?;
    kernels.rms_norm(s, norm(&y_bf16))?;
    let got_f32 = s.clone_dtoh(&y_f32)?;
    let got_bf16 = s.clone_dtoh(&y_bf16)?;
    let device_diff = got_f32
        .iter()
        .zip(&got_bf16)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!("H3_NORM_CONTROL qk device_diff={device_diff} rows={rows} dim={dim}");
    ensure!(device_diff > 0, "DEFECT qk kernels are bitwise identical");
    score("qk-f32", true, &got_f32, &pre, &post)?;
    score("qk-bf16", false, &got_bf16, &pre, &post)?;

    // Modulated norm1/norm2 and norm_out run both kernels.
    for (rows, dim) in [(3usize, 128usize), (1usize, 5376usize)] {
        let x = pattern(rows * dim, 17, 3);
        let w = weight_of(dim);
        let shift_h: Vec<bf16> = (0..dim)
            .map(|d| physical_half(((d * 37) % 251) as f32 / 256.0 - 0.5, fp16))
            .collect();
        let scale_h: Vec<bf16> = (0..dim)
            .map(|d| physical_half(((d * 19 + 5) % 251) as f32 / 256.0 - 0.5, fp16))
            .collect();
        let pre = modulate_rows(&x, &w, &shift_h, &scale_h, dim, (eps, true, fp16));
        let post = modulate_rows(&x, &w, &shift_h, &scale_h, dim, (eps, false, fp16));
        let input = s.clone_htod(&x)?;
        let gamma = s.clone_htod(&w)?;
        let shift = s.clone_htod(&shift_h)?;
        let scale = s.clone_htod(&scale_h)?;
        let index = s.clone_htod(&vec![0u32; rows])?;
        let y_f32 = s.alloc_zeros::<bf16>(rows * dim)?;
        let y_bf16 = s.alloc_zeros::<bf16>(rows * dim)?;
        let norm = |output: &CudaSlice<bf16>| NormRows {
            input: pointer(&input, s),
            weight: pointer(&gamma, s),
            output: pointer(output, s),
            rows,
            dim,
            threads: HIDDEN_NORM_THREADS,
            eps,
        };
        let modulation = |output: &CudaSlice<bf16>| ModulateRows {
            data: pointer(output, s),
            shift: pointer(&shift, s),
            scale: pointer(&scale, s),
            index: pointer(&index, s),
            rows,
            dim,
            stride: dim,
            entries: 1,
        };
        kernels.rms_norm_modulate_f32(s, norm(&y_f32), modulation(&y_f32))?;
        kernels.rms_norm_modulate(s, norm(&y_bf16), modulation(&y_bf16))?;
        let got_f32 = s.clone_dtoh(&y_f32)?;
        let got_bf16 = s.clone_dtoh(&y_bf16)?;
        let device_diff = got_f32
            .iter()
            .zip(&got_bf16)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        println!("H3_NORM_CONTROL modulate device_diff={device_diff} rows={rows} dim={dim}");
        ensure!(
            device_diff > 0,
            "DEFECT modulate kernels are bitwise identical rows={rows} dim={dim}"
        );
        score(&format!("modulate-f32-{dim}"), true, &got_f32, &pre, &post)?;
        score(
            &format!("modulate-bf16-{dim}"),
            false,
            &got_bf16,
            &pre,
            &post,
        )?;
    }
    println!(
        "PASS h3_norms post_weight=f32-kernel pre_weight=bf16-kernel sites=qk,hidden,modulate"
    );
    Ok(())
}

/// Engine-level norm control: `block_forward` on the MiniMax-H3
/// (non-hyperflow) path with both modulation gates zero, so the residual
/// passes attention and the FFN unchanged and `work.normed` holds exactly
/// the modulated norm2 of the input rows. The definition rounds once,
/// after the RMS weight; this path launched the pre-weight round before
/// this branch.
#[test]
#[ignore = "GPU; FF_MODEL, FF_H3_LORA"]
fn h3_block_norm_matches_the_post_weight_round_gpu() -> Result<()> {
    let path = |key: &str| {
        std::env::var_os(key)
            .map(PathBuf::from)
            .with_context(|| format!("{key} missing"))
    };
    let model = path("FF_MODEL")?;
    let lora_path = path("FF_H3_LORA")?;
    let spec = H3Spec::read(&model)?;
    ensure!(!spec.is_hyperflow()?, "control needs the MiniMax-H3 path");
    let transformer = model.join("transformer");
    let manifest = MappedCheckpoint::open_component(&transformer, "diffusion_pytorch_model")?
        .minimax_h3_manifest(&spec)?;
    let lora_dir = lora_path.parent().context("LoRA directory")?.to_owned();
    let stem = lora_path
        .file_name()
        .and_then(|n| n.to_str())
        .and_then(|n| n.strip_suffix(".safetensors"))
        .context("LoRA file stem")?;
    let (lora_manifest, adapter) =
        MappedCheckpoint::open_component(&lora_dir, stem)?.minimax_h3_lora_manifest(&spec)?;
    let device = Device::new(0)?;
    let ops = Ops::new(&device.ctx)?;
    device.finish_upload()?;
    let s = &device.stream;
    let runtime = std::env::temp_dir().join(format!("ff-h3-normctl-{}", std::process::id()));
    fs::create_dir(&runtime)?;
    let blas = open_blas(
        &device,
        &ops,
        &runtime,
        Rc::new(Closure::new(true, "MiniMax-H3 block norm control".into())),
    )?;
    let kernels = BlockKernels::new(&device)?;
    let mut base = Source::new(&transformer, &manifest, device.info.arch.fp16_stored_half());
    let mut lora = Source::new(
        &lora_dir,
        &lora_manifest,
        device.info.arch.fp16_stored_half(),
    );
    let weights = BlockWeights::resident::<true>(
        s,
        &spec,
        adapter.rank,
        "transformer_blocks.0",
        &mut base,
        Some(&mut lora),
    )?;
    let rows = 1usize;
    let mut work = BlockWork::new(s, &spec, adapter.rank, rows)?;
    work.prepare::<true>(&blas, &spec)?;
    work.keep_normed = true;
    let mut flash = Flash::new(s.clone(), rows, spec.heads, spec.heads, spec.head_dim)?
        .with_full_single_probability()?;
    let hidden = spec.hidden;
    let fp16 = device.info.arch.fp16_stored_half();
    let sep_min = norm_sep_min(fp16);
    let input: Vec<bf16> = (0..rows * hidden)
        .map(|i| physical_half(((i * 17 + 3) % 251) as f32 / 17.0 - 7.0, fp16))
        .collect();
    let pattern =
        |d: usize, m: usize| physical_half(((d * m + 5) % 251) as f32 / 256.0 - 0.5, fp16);
    let zero = physical_half(0.0, fp16);
    let mut table = vec![zero; 6 * hidden];
    for d in 0..hidden {
        table[d] = pattern(d, 37);
        table[hidden + d] = pattern(d, 19);
        table[2 * hidden + d] = zero;
        table[3 * hidden + d] = pattern(d, 53);
        table[4 * hidden + d] = pattern(d, 29);
        table[5 * hidden + d] = zero;
    }
    let modulation_table = s.clone_htod(&table)?;
    let index = s.clone_htod(&vec![0u32; rows])?;
    let modulation = Modulation {
        table: &modulation_table,
        offset: 0,
        entries: 1,
        index: &index,
    };
    let rotary = s.alloc_zeros::<bf16>(rows * 6 * spec.rope_freq_dim)?;
    let mut x = s.clone_htod(&input)?;
    let context = BlockContext {
        s,
        blas: &blas,
        kernels: &kernels,
        spec: &spec,
        lora_scale: adapter.scale,
    };
    block_forward::<true>(
        &context,
        &mut flash,
        &weights,
        &Conditioning::Modulated {
            rotary: &rotary,
            modulation: &modulation,
        },
        &mut x,
        &mut work,
    )?;
    let output = s.clone_dtoh(&x)?;
    ensure!(
        output
            .iter()
            .zip(&input)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "zero gates must leave the residual untouched"
    );
    let normed = std::mem::take(&mut work.normed_probe);
    let norm2 = s.clone_dtoh(
        weights
            .norm2
            ._owned
            .as_ref()
            .context("resident norm2 allocation")?,
    )?;
    let shift_mlp = &table[3 * hidden..4 * hidden];
    let scale_mlp = &table[4 * hidden..5 * hidden];
    let pre = modulate_rows(
        &input,
        &norm2,
        shift_mlp,
        scale_mlp,
        hidden,
        (spec.norm_eps, true, fp16),
    );
    let post = modulate_rows(
        &input,
        &norm2,
        shift_mlp,
        scale_mlp,
        hidden,
        (spec.norm_eps, false, fp16),
    );
    let (pre_n, pre_max) = f32_abs_diff(&normed, &pre, fp16);
    let (post_n, post_max) = f32_abs_diff(&normed, &post, fp16);
    println!(
        "H3_BLOCK_NORM_CONTROL pre_diff={pre_n} pre_max={pre_max:.8} post_diff={post_n} post_max={post_max:.8}"
    );
    ensure!(
        post_n * 10 < pre_n,
        "block normed output matches the pre-weight round pre_diff={pre_n} post_diff={post_n}"
    );
    ensure!(
        pre_n > 0 && pre_max >= sep_min,
        "pre-weight composition not separated"
    );
    fs::remove_dir_all(&runtime).ok();
    println!("PASS h3_block_norm post_weight=true path=block_forward");
    Ok(())
}

fn modulate_rows(
    x: &[bf16],
    weight: &[bf16],
    shift: &[bf16],
    scale: &[bf16],
    dim: usize,
    (eps, pre_weight, fp16): (f32, bool, bool),
) -> Vec<f32> {
    let rows = x.len() / dim;
    let mut out = vec![0.0f32; rows * dim];
    for row in 0..rows {
        let mut ssq = 0.0f32;
        for value in &x[row * dim..(row + 1) * dim] {
            let v = widen_half(*value, fp16);
            ssq += v * v;
        }
        let rstd = 1.0 / (ssq / dim as f32 + eps).sqrt();
        for d in 0..dim {
            let normalized = widen_half(x[row * dim + d], fp16) * rstd;
            let w = widen_half(weight[d], fp16);
            let scaled = if pre_weight {
                half_round(normalized, fp16) * w
            } else {
                normalized * w
            };
            out[row * dim + d] = host_modulate(
                scaled,
                widen_half(shift[d], fp16),
                widen_half(scale[d], fp16),
                fp16,
            );
        }
    }
    out
}

#[test]
fn h3_norm_physical_half_separates_rounding_and_rejects_raw_bf16_on_fp16() {
    let eps = 1.0e-5f32;
    for fp16 in [false, true] {
        let sep_min = norm_sep_min(fp16);
        for (rows, dim) in [(8usize, 128usize), (3, 64), (3, 128), (1, 5376)] {
            let x: Vec<bf16> = (0..rows * dim)
                .map(|i| physical_half(((i * 17 + 3) % 251) as f32 / 17.0 - 7.0, fp16))
                .collect();
            let w: Vec<bf16> = (0..dim)
                .map(|d| physical_half(0.5 + (d * 13 % 64) as f32 / 32.0, fp16))
                .collect();
            let pre = host_norm_rows(&x, &w, (rows, dim), (eps, true, fp16));
            let post = host_norm_rows(&x, &w, (rows, dim), (eps, false, fp16));
            let pre_words: Vec<bf16> = pre
                .iter()
                .copied()
                .map(|v| physical_half(v, fp16))
                .collect();
            let (formula_n, formula_max) = f32_abs_diff(&pre_words, &post, fp16);
            assert!(
                formula_n > 0 && formula_max >= sep_min,
                "fp16={fp16} {rows}x{dim}: formula_n={formula_n} formula_max={formula_max} < {sep_min}"
            );
        }
        for (rows, dim) in [(3usize, 128usize), (1usize, 5376usize)] {
            let x: Vec<bf16> = (0..rows * dim)
                .map(|i| physical_half(((i * 17 + 3) % 251) as f32 / 17.0 - 7.0, fp16))
                .collect();
            let w: Vec<bf16> = (0..dim)
                .map(|d| physical_half(0.5 + (d * 13 % 64) as f32 / 32.0, fp16))
                .collect();
            let shift: Vec<bf16> = (0..dim)
                .map(|d| physical_half(((d * 37) % 251) as f32 / 256.0 - 0.5, fp16))
                .collect();
            let scale: Vec<bf16> = (0..dim)
                .map(|d| physical_half(((d * 19 + 5) % 251) as f32 / 256.0 - 0.5, fp16))
                .collect();
            let pre = modulate_rows(&x, &w, &shift, &scale, dim, (eps, true, fp16));
            let post = modulate_rows(&x, &w, &shift, &scale, dim, (eps, false, fp16));
            let pre_words: Vec<bf16> = pre
                .iter()
                .copied()
                .map(|v| physical_half(v, fp16))
                .collect();
            let (formula_n, formula_max) = f32_abs_diff(&pre_words, &post, fp16);
            assert!(
                formula_n > 0 && formula_max >= sep_min,
                "modulate fp16={fp16} {rows}x{dim}: formula_n={formula_n} formula_max={formula_max} < {sep_min}"
            );
        }
    }
    // Planted mutant (old upload on sm75): raw host BF16 words fed into FP16 stored-half kernel.
    let (rows, dim) = (8usize, 128usize);
    let raw_x: Vec<bf16> = (0..rows * dim)
        .map(|i| bf16::from_f32(((i * 17 + 3) % 251) as f32 / 17.0 - 7.0))
        .collect();
    let raw_w: Vec<bf16> = (0..dim)
        .map(|d| bf16::from_f32(0.5 + (d * 13 % 64) as f32 / 32.0))
        .collect();
    let bf16_pre = host_norm_rows(&raw_x, &raw_w, (rows, dim), (eps, true, false));
    let bf16_post = host_norm_rows(&raw_x, &raw_w, (rows, dim), (eps, false, false));
    let sm75_kernel_out: Vec<bf16> =
        host_norm_rows(&raw_x, &raw_w, (rows, dim), (eps, false, true))
            .into_iter()
            .map(|v| physical_half(v, true))
            .collect();
    let (mutant_pre_n, _) = f32_abs_diff(&sm75_kernel_out, &bf16_pre, false);
    let (mutant_post_n, _) = f32_abs_diff(&sm75_kernel_out, &bf16_post, false);
    assert!(
        mutant_post_n * 10 >= mutant_pre_n,
        "planted raw-bf16 upload mutant must fail separation: pre={mutant_pre_n} post={mutant_post_n}"
    );
}

/// Rows 4, k 16, n 8. `x` has 8 rows. Element `(r, c)` is `((r * 16 + c) * 3 + 1) % 17`.
/// Weight `(i, j)` is `((i * 8 + j) * 5 + 1) % 13`. Bias `i` is `i + 1`.
#[test]
#[ignore = "GPU test"]
fn projection_offset_matches_a_copied_window() -> Result<()> {
    let rows = 4usize;
    let k = 16usize;
    let n = 8usize;
    let mut x = vec![0.0f32; 8 * k];
    for r in 0..8 {
        for c in 0..k {
            x[r * k + c] = (((r * 16 + c) * 3 + 1) % 17) as f32;
        }
    }
    let mut weight = vec![0.0f32; n * k];
    for i in 0..n {
        for j in 0..k {
            weight[i * k + j] = (((i * 8 + j) * 5 + 1) % 13) as f32;
        }
    }
    let bias_row: Vec<f32> = (0..n).map(|i| (i + 1) as f32).collect();
    let device = Device::new(0)?;
    let s = &device.stream;
    device.finish_upload()?;
    let ops = Ops::new(&device.ctx)?;
    let blas = open_blas(
        &device,
        &ops,
        &std::env::temp_dir(),
        Rc::new(Closure::new(true, "projection offset".into())),
    )?;
    let bias = cubin::module(s.context(), "vision_ops")?.load_function("vision_bias_f32")?;
    let x_d = s.clone_htod(&x)?;
    let stored = [s.clone_htod(&weight)?, s.clone_htod(&bias_row)?];
    let y0 = s.alloc_zeros::<f32>(rows * n)?;
    let y64 = s.alloc_zeros::<f32>(rows * n)?;
    projection(s, &blas, &bias, &stored, (&x_d, 0), (&y0, rows))?;
    projection(s, &blas, &bias, &stored, (&x_d, 64), (&y64, rows))?;
    s.synchronize()?;
    let at_zero = s.clone_dtoh(&y0)?;
    let at_sixty_four = s.clone_dtoh(&y64)?;
    let offset_diff = at_zero
        .iter()
        .zip(&at_sixty_four)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!("PROJECTION_OFFSET differ={offset_diff}");
    ensure!(offset_diff > 0, "projection offset 0 matched offset 64");
    let copied = x[64..64 + rows * k].to_vec();
    let copied_d = s.clone_htod(&copied)?;
    let y_copy = s.alloc_zeros::<f32>(rows * n)?;
    projection(s, &blas, &bias, &stored, (&copied_d, 0), (&y_copy, rows))?;
    s.synchronize()?;
    let at_copy = s.clone_dtoh(&y_copy)?;
    let copy_diff = at_copy
        .iter()
        .zip(&at_sixty_four)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    println!("PROJECTION_OFFSET_COPY differ={copy_diff}");
    ensure!(copy_diff == 0, "copied window differed in {copy_diff} bits");
    Ok(())
}

pub(super) fn decoded(file: &SafeTensors<'_>, name: &str) -> Result<(Vec<f64>, Vec<usize>)> {
    let view = file.tensor(name).with_context(|| format!("lacks {name}"))?;
    let values = match view.dtype() {
        Dtype::BF16 => view
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f64::from(bf16::from_le_bytes(*b).to_f32()))
            .collect(),
        Dtype::F32 => view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f64::from(f32::from_le_bytes(*b)))
            .collect(),
        Dtype::I64 => view
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b) as f64)
            .collect(),
        other => anyhow::bail!("{name}: unsupported dtype {other:?}"),
    };
    Ok((values, view.shape().to_vec()))
}

/// `[max_abs, rel_rms, cosine]` of `candidate` against `reference`.
pub(super) fn distance(candidate: &[f64], reference: &[f64]) -> Result<[f64; 3]> {
    let measured = crate::numerics::verify::metrics("h3.distance", candidate, reference)?;
    Ok([measured.max_abs, measured.rel_rmse, measured.cosine])
}

/// `rmsnorm_rotary_q_rows` against `rmsnorm_rotary_q`, and `rmsnorm_rotary_kv_rows` against
/// `rmsnorm_rotary_kv` writing at cache positions start 7 of capacity rows + 13 over a
/// sentinel-filled cache, on the H3 video shape (39,741 rows, 56 heads, dim 128, rotary 96) and a
/// dim-96 shape (lanes 16 for 12 groups, rotary 48) with row counts that leave partial item
/// groups: q, and the whole K and V caches, bit-identical, and q and K differ from their inputs.
#[test]
#[ignore = "GPU; FF_Q38_GPU_WINDOW=granted"]
fn rotary_kv_rows_match_the_one_warp_kernel() -> Result<()> {
    use crate::backend::gpu::{LaunchConfig, PushKernelArg};
    crate::test_support::gpu_window("GPU window required")?;
    let device = Device::new(0)?;
    let s = &device.stream;
    let module = crate::backend::cuda::cubin::module(&device.ctx, "norm")?;
    let fp16 = device.info.arch.fp16_stored_half();
    let half_bits = |v: f32| {
        if fp16 {
            half::f16::from_f32(v).to_bits()
        } else {
            bf16::from_f32(v).to_bits()
        }
    };
    let mut pass = true;
    for (label, rows, heads, dim, rotary) in [
        ("h3_video", 39_741usize, 56usize, 128usize, 96usize),
        ("dim96", 1_003, 5, 96, 48),
    ] {
        let (start, capacity) = (7usize, rows + 13);
        let mut state = 0x2f6b_1c3du32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 20) as f32 - 2048.0) / 512.0
        };
        let x: Vec<u16> = (0..rows * heads * dim).map(|_| half_bits(next())).collect();
        let w: Vec<u16> = (0..dim).map(|_| half_bits(1.0 + next() / 8.0)).collect();
        let table: Vec<u16> = (0..capacity * rotary)
            .map(|_| half_bits(next() / 4.0))
            .collect();
        let value: Vec<u16> = (0..rows * heads * dim).map(|_| half_bits(next())).collect();
        let (x_d, v_d, w_d, t_d) = (
            s.clone_htod(&x)?,
            s.clone_htod(&value)?,
            s.clone_htod(&w)?,
            s.clone_htod(&table)?,
        );
        let sentinel = vec![0x7fc5u16; heads * capacity * dim];
        let items = 2 * (32 / (dim / 8).next_power_of_two());
        let config = |items: usize| LaunchConfig {
            grid_dim: ((rows * heads).div_ceil(8 * items) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let run_q = |name: &str, items: usize| -> Result<Vec<u16>> {
            let function = module.load_function(name)?;
            let mut q = s.alloc_zeros::<u16>(rows * heads * dim)?;
            unsafe {
                s.launch_builder(&function)
                    .arg(&x_d)
                    .arg(&w_d)
                    .arg(&mut q)
                    .arg(&t_d)
                    .arg(&0i32)
                    .arg(&(rows as i32))
                    .arg(&(heads as i32))
                    .arg(&(dim as i32))
                    .arg(&(rotary as i32))
                    .arg(&(rows as i32))
                    .arg(&1e-6f32)
                    .launch(config(items))?;
            }
            let values = s.clone_dtoh(&q)?;
            Ok(values)
        };
        let run_kv = |name: &str, items: usize| -> Result<(Vec<u16>, Vec<u16>)> {
            let function = module.load_function(name)?;
            let mut k = s.clone_htod(&sentinel)?;
            let mut v = s.clone_htod(&sentinel)?;
            unsafe {
                s.launch_builder(&function)
                    .arg(&x_d)
                    .arg(&w_d)
                    .arg(&v_d)
                    .arg(&mut k)
                    .arg(&mut v)
                    .arg(&t_d)
                    .arg(&(start as i32))
                    .arg(&(rows as i32))
                    .arg(&(heads as i32))
                    .arg(&(dim as i32))
                    .arg(&(rotary as i32))
                    .arg(&(capacity as i32))
                    .arg(&1e-6f32)
                    .launch(config(items))?;
            }
            Ok((s.clone_dtoh(&k)?, s.clone_dtoh(&v)?))
        };
        let old = run_q("rmsnorm_rotary_q", 1)?;
        let new = run_q("rmsnorm_rotary_q_rows", items)?;
        let q_differing = old.iter().zip(&new).filter(|(a, b)| a != b).count();
        let q_changed = new.iter().zip(&x).any(|(a, b)| a != b);
        let q_ok = q_differing == 0 && q_changed;
        pass &= q_ok;
        println!(
            "H3_ROTARY_Q_ROWS shape={label} fp16={fp16} values={} differing={q_differing} changed={q_changed} {}",
            new.len(),
            if q_ok { "PASS" } else { "FAIL" }
        );
        let (old_k, old_v) = run_kv("rmsnorm_rotary_kv", 1)?;
        let (new_k, new_v) = run_kv("rmsnorm_rotary_kv_rows", items)?;
        let differing = |a: &[u16], b: &[u16]| a.iter().zip(b).filter(|(a, b)| a != b).count();
        let (k_diff, v_diff) = (differing(&old_k, &new_k), differing(&old_v, &new_v));
        let first = (start * dim, start * dim + dim);
        let kv_changed = new_k[first.0..first.1] != x[..dim];
        let kv_ok = k_diff == 0 && v_diff == 0 && kv_changed;
        pass &= kv_ok;
        println!(
            "H3_ROTARY_KV_ROWS shape={label} fp16={fp16} start={start} capacity={capacity} values={} k_differing={k_diff} v_differing={v_diff} changed={kv_changed} {}",
            new_k.len(),
            if kv_ok { "PASS" } else { "FAIL" }
        );
    }
    ensure!(pass, "a shape differs from the one-warp kernel");
    Ok(())
}

pub(super) fn within(d: [f64; 3], threshold: &serde_json::Value) -> Result<bool> {
    let get = |key: &str| {
        threshold[key]
            .as_f64()
            .with_context(|| format!("threshold lacks {key}"))
    };
    Ok(d[0] <= get("max_abs")? && d[1] <= get("rel_rms")? && d[2] >= get("cosine_min")?)
}

fn n6_require_finite(number: f64, key: &str) -> Result<()> {
    ensure!(number.is_finite(), "Runner FAIL non-finite {key}");
    Ok(())
}

fn n6_finite(value: &serde_json::Value, key: &str) -> Result<f64> {
    let number = value
        .get(key)
        .with_context(|| format!("Runner FAIL missing {key}"))?
        .as_f64()
        .with_context(|| format!("Runner FAIL {key} not a number"))?;
    n6_require_finite(number, key)?;
    Ok(number)
}

fn n6_measured_arms(cell: &serde_json::Value, name: &str) -> Result<()> {
    let measured = cell
        .get("measured")
        .with_context(|| format!("Runner FAIL missing {name} measured"))?;
    for arm in ["bf16", "bf16strict"] {
        ensure!(
            measured.get(arm).is_some_and(|value| !value.is_null()),
            "Runner FAIL unqualified cell {name} missing {arm}"
        );
    }
    Ok(())
}

pub(super) fn admit_n6_thresholds(frozen: &serde_json::Value) -> Result<()> {
    let thresholds = frozen
        .get("thresholds")
        .context("Runner FAIL missing thresholds")?;
    for cell_name in ["A", "D", "E"] {
        for output in ["merged", "deepstack0", "deepstack1", "deepstack2"] {
            let name = format!("{cell_name}.vision.{output}");
            let cell = thresholds
                .get(&name)
                .with_context(|| format!("Runner FAIL missing {name}"))?;
            for key in ["max_abs", "rel_rms", "cosine_min"] {
                n6_finite(cell, key)?;
            }
            n6_measured_arms(cell, &name)?;
            ensure!(
                cell.get("gating").and_then(|value| value.as_bool()) == Some(true),
                "Runner FAIL unqualified cell {name}"
            );
        }
        for kind in ["text", "composition"] {
            for tap in TEXT_TAPS {
                let name = format!("{cell_name}.{kind}.hidden_states_{tap}");
                let cell = thresholds
                    .get(&name)
                    .with_context(|| format!("Runner FAIL missing {name}"))?;
                n6_finite(cell, "median_norm_fp32")?;
                n6_finite(cell, "sink_factor")?;
                for key in ["I", "U"] {
                    ensure!(
                        cell.get(key).and_then(|value| value.as_array()).is_some(),
                        "Runner FAIL missing {name} {key}"
                    );
                }
                let aggregate = cell
                    .get("aggregate")
                    .with_context(|| format!("Runner FAIL missing {name} aggregate"))?;
                for key in ["max_abs", "rel_rms", "cosine_min"] {
                    n6_finite(aggregate, key)?;
                }
                n6_measured_arms(cell, &name)?;
                ensure!(
                    cell.get("gating").and_then(|value| value.as_bool()) == Some(tap == 50),
                    "Runner FAIL unqualified cell {name}"
                );
            }
        }
    }
    Ok(())
}

fn admit_tensor_names(file: &SafeTensors<'_>, names: &[&str]) -> Result<()> {
    for name in names {
        file.tensor(name)
            .with_context(|| format!("Runner FAIL missing tensor {name}"))?;
    }
    Ok(())
}

fn admit_conditioner_tensors(path: &Path, names: &[&str]) -> Result<()> {
    let map = mapped(path)?;
    admit_tensor_names(&SafeTensors::deserialize(&map)?, names)
}

pub(super) fn conditioner_named_f64(path: &Path, names: &[&str]) -> Result<Vec<Vec<f64>>> {
    admit_conditioner_tensors(path, names)?;
    let map = mapped(path)?;
    let file = SafeTensors::deserialize(&map)?;
    names
        .iter()
        .map(|name| Ok(decoded(&file, name)?.0))
        .collect()
}

pub(super) fn conditioner_text_references(path: &Path) -> Result<Vec<Vec<f64>>> {
    let names: Vec<String> = TEXT_TAPS
        .iter()
        .map(|tap| format!("text.hidden_states_{tap}"))
        .collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    conditioner_named_f64(path, &refs)
}

pub(super) const VISION_TENSORS: [&str; 4] = [
    "vision.merged",
    "vision.deepstack0",
    "vision.deepstack1",
    "vision.deepstack2",
];

pub(super) fn mapped(path: &Path) -> Result<memmap2::Mmap> {
    let file = fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    Ok(unsafe { memmap2::Mmap::map(&file)? })
}

/// The engine's own layout for a Stage 0 run directory: geometry from `meta.json`, text tags from the capture.
pub(super) fn capture_layout(spec: &H3Spec, capture: &Path) -> Result<PackedLayout> {
    let meta: serde_json::Value = serde_json::from_slice(&fs::read(capture.join("meta.json"))?)?;
    let size = |v: &serde_json::Value| v.as_u64().map(|n| n as usize).context("meta size");
    let geometry = Geometry::resolve(
        spec,
        size(&meta["resolved"]["height"])?,
        size(&meta["resolved"]["width"])?,
        size(&meta["cell"]["frames"])?,
    )?;
    let layout_map = mapped(&capture.join("layout.safetensors"))?;
    let layout_file = SafeTensors::deserialize(&layout_map)?;
    let (tags, _) = decoded(&layout_file, "token_tags")?;
    let (text, _) = decoded(&layout_file, "text_indices")?;
    let text_tags: Vec<u8> = text.iter().map(|&row| tags[row as usize] as u8).collect();
    let anchors: &[KeyframeAnchor] = if meta["cell"]["last_image"].is_null() {
        &[KeyframeAnchor::First]
    } else {
        &[KeyframeAnchor::First, KeyframeAnchor::Last]
    };
    PackedLayout::build(spec, &geometry, &text_tags, anchors)
}
