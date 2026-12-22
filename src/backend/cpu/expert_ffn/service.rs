use super::*;

pub fn measure_service_table(
    shape: Shape,
    ring_experts: u32,
    workers: &[u32],
    rows: &[u32],
    missed: &[u32],
    format: crate::model_spec::ExpertFormat,
    form: Form,
) -> Result<Vec<crate::experts::plan::ServiceCell>> {
    Shape::new(shape.hidden, shape.intermediate)?;
    let rows_max = *rows.iter().max().context("empty service row lattice")? as usize;
    let missed_max = *missed.iter().max().context("empty service miss lattice")? as usize;
    ensure!(
        !workers.is_empty()
            && workers.iter().all(|&n| n > 0 && n <= 256)
            && rows.iter().all(|&n| n > 0)
            && missed.iter().all(|&n| n > 0),
        "invalid expert service lattice: workers={workers:?} rows={rows:?} missed={missed:?}"
    );
    ensure!(
        ring_experts as usize >= missed_max,
        "expert service ring {ring_experts} cannot hold {missed_max} misses"
    );
    let geometry = ExpertGeometry {
        first_layer: 0,
        layers: 1,
        experts: ring_experts,
        hidden: u32::try_from(shape.hidden)?,
        intermediate: u32::try_from(shape.intermediate)?,
        top_k: u32::try_from(missed_max)?,
    };
    let layout = ExpertLayout::new(format, &geometry)?;
    let per = usize::try_from(layout.slot_bytes() / 2)?;
    let max_assignments = rows_max
        .checked_mul(missed_max)
        .context("service assignment extent overflow")?;
    ensure!(
        max_assignments <= usize::from(u16::MAX),
        "service assignments {max_assignments} exceed pool capacity {}",
        u16::MAX
    );
    let arena = HostBlocks::new(ring_experts, per)?;
    let mut values = vec![bf16::ZERO; per];
    match &layout {
        ExpertLayout::Bf16Fused { .. } | ExpertLayout::Bf16Separate { .. } => {
            for (index, value) in values.iter_mut().enumerate() {
                *value = bf16::from_f32((((index % 251) as f32) - 125.0) / 128.0);
            }
        }
        ExpertLayout::Fp8W8a16(slot) => {
            for (word, value) in values[..slot.gate_scale.start as usize / 2]
                .iter_mut()
                .enumerate()
            {
                let code =
                    |index| (((index * 37 + 11) % 64) as u8) | ((((index / 7) & 1) as u8) << 7);
                *value = bf16::from_le_bytes([code(2 * word), code(2 * word + 1)]);
            }
            for (row, value) in values[slot.gate_scale.start as usize / 2..]
                .iter_mut()
                .enumerate()
            {
                *value = bf16::from_f32((1.0 + (row % 19) as f32 / 32.0) / 8.0);
            }
        }
        ExpertLayout::Fp8W8a16Block(..) => {
            unreachable!("block-scale fixtures are covered by the real checkpoint gate")
        }
        ExpertLayout::Fp4E2m1Block(..) => {
            anyhow::bail!("E2M1 CPU expert fixtures are not bound yet")
        }
    }
    for expert in 0..ring_experts {
        arena.claim(expert)?.slice()?.copy_from_slice(&values);
    }
    let hidden: Vec<bf16> = (0..rows_max * shape.hidden)
        .map(|k| bf16::from_f32(((k as f64 * 0.6180339887498949 + 0.9).sin() * 0.75) as f32))
        .collect();
    let mut cells = Vec::new();
    let mut cursor = 0usize;
    for &workers in workers {
        let pool = ExpertPool::new(
            workers as usize,
            shape,
            rows_max,
            max_assignments,
            layout.fp8_slot().cloned(),
        )?;
        for &rows in rows {
            let row_started = std::time::Instant::now();
            for &missed in missed {
                let assignments: Vec<Assignment> = (0..rows * missed)
                    .map(|slot| Assignment {
                        row: slot / missed,
                        choice: slot,
                        expert: slot % missed,
                        weight: bf16::from_f32(0.125 * ((slot % missed) as f32 + 1.0)).to_f32(),
                    })
                    .collect();
                let mut out = vec![bf16::ZERO; assignments.len() * shape.hidden];
                let mut samples = [0.0; 5];
                for trial in 0..6 {
                    cursor = (cursor + missed as usize) % ring_experts as usize;
                    let selected: Vec<ExpertWeights> = (0..missed as usize)
                        .map(|choice| {
                            let start = ((cursor + choice) % ring_experts as usize) * per;
                            ExpertWeights::from_slot(shape, start..start + per, &layout)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let started = std::time::Instant::now();
                    pool.run(Job {
                        form,
                        arena: arena.clone(),
                        hidden: &hidden[..rows as usize * shape.hidden],
                        rows: rows as usize,
                        experts: &selected,
                        assignments: &assignments,
                        out: &mut out,
                    })?;
                    let seconds = started.elapsed().as_secs_f64();
                    ensure!(
                        out.iter().all(|x| x.to_f32().is_finite()),
                        "non-finite CPU service output: workers={workers} rows={rows} missed={missed}"
                    );
                    if trial > 0 {
                        samples[trial - 1] = seconds;
                    }
                }
                samples.sort_by(f64::total_cmp);
                cells.push(crate::experts::plan::ServiceCell {
                    workers,
                    rows,
                    experts: missed,
                    seconds: samples[2],
                });
            }
            eprintln!(
                "{}",
                serde_json::json!({"expert_service_setup":{"form":form,"workers":workers,"rows":rows,"cells":missed.len(),"wall_seconds":row_started.elapsed().as_secs_f64()}})
            );
        }
    }
    Ok(cells)
}
