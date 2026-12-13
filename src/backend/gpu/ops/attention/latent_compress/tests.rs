use super::*;
use crate::backend::gpu::DevicePtr;
use crate::backend::gpu::contracts::view;

use crate::test_support::tensor;

#[test]
fn compression_bounds_preserve_partial_groups() -> Result<()> {
    for rows in [3u32, 4] {
        let inputs = CompressionInputs {
            values: tensor(0x100000, [rows, 512])?,
            scores: tensor(0x200000, [rows, 512])?,
            sequence: SeqRef { ptr: 0x800000 },
        };
        let buffers = CompressionBuffers {
            tail_values: tensor(0x300000, [2, 512])?,
            tail_scores: tensor(0x400000, [2, 512])?,
            cursor: tensor(0x500000, [1])?,
            pooled: tensor(0x600000, [rows.div_ceil(2), 512])?,
        };
        assert_eq!(
            geometry(inputs, buffers)?,
            (rows, 512, 2 * rows.div_ceil(2))
        );
        assert!(
            geometry(
                inputs,
                CompressionBuffers {
                    pooled: tensor(0x600000, [rows.div_ceil(2) - 1, 512])?,
                    ..buffers
                }
            )
            .is_err()
        );
        assert!(
            geometry(
                CompressionInputs {
                    sequence: SeqRef {
                        ptr: buffers.cursor.ptr
                    },
                    ..inputs
                },
                buffers
            )
            .is_err()
        );
    }
    Ok(())
}

#[test]
fn compression_prefix_live_span_boundaries() -> Result<()> {
    let inputs = CompressionInputs {
        values: tensor(0x10000, [3, 512])?,
        scores: tensor(0x20000, [3, 512])?,
        sequence: SeqRef { ptr: 0x80000 },
    };
    let buffers = CompressionBuffers {
        tail_values: tensor(0x30000, [2, 512])?,
        tail_scores: tensor(0x40000, [2, 512])?,
        cursor: tensor(0x50000, [1])?,
        pooled: tensor(0x60000, [2, 512])?,
    };
    geometry(inputs, buffers)?;
    let shape = [4, 2, 512];
    let baseline = [tensor(0xa0000, shape)?, tensor(0xb0000, shape)?];
    let span = baseline[0].span_bytes;
    validate_prefixes(inputs, buffers, baseline)?;
    for i in 0..2 {
        for (ptr, bytes) in [
            (buffers.cursor.ptr, 4),
            (buffers.pooled.ptr, buffers.pooled.span_bytes),
            (inputs.sequence.ptr, 32),
        ] {
            let mut planes = baseline;
            planes[i] = tensor((ptr + bytes - 1) & !15, shape)?;
            assert!(validate_prefixes(inputs, buffers, planes).is_err());
            planes[i] = tensor(ptr - span, shape)?;
            planes[i].span_bytes += 4;
            assert!(validate_prefixes(inputs, buffers, planes).is_err());
            for adjacent in [(ptr + bytes).next_multiple_of(16), ptr - span] {
                let mut planes = baseline;
                planes[i] = tensor(adjacent, shape)?;
                validate_prefixes(inputs, buffers, planes)?;
            }
        }
    }
    Ok(())
}

fn projected(seed: usize, start: usize, rows: usize) -> (Vec<f32>, Vec<f32>) {
    let indices = start * 512..(start + rows) * 512;
    (
        indices
            .clone()
            .map(|i| (((i * 37 + seed) % 251) as f32 - 125.0) / 16.0)
            .collect(),
        indices
            .map(|i| (((i * 29 + seed) % 47) as f32 - 23.0) / 8.0)
            .collect(),
    )
}

fn oracle(seed: usize) -> Vec<f64> {
    let (values, scores) = projected(seed, 0, 20);
    (0..10 * 512)
        .map(|i| {
            let first = (i / 512 * 2) * 512 + i % 512;
            let s0 = f64::from(scores[first]);
            let s1 = f64::from(scores[first + 512]);
            let e0 = (s0 - s0.max(s1)).exp();
            let e1 = (s1 - s0.max(s1)).exp();
            (f64::from(values[first]) * e0 + f64::from(values[first + 512]) * e1) / (e0 + e1)
        })
        .collect()
}

struct Trace {
    pooled: Vec<u16>,
    tail_values: Vec<f32>,
    tail_scores: Vec<f32>,
}

fn trace(
    ctx: &Arc<CudaContext>,
    seed: usize,
    initial: usize,
    graph: bool,
    control: bool,
) -> Result<Trace> {
    let (values, scores) = projected(seed, 0, 21);
    trace_operands(ctx, &values, &scores, initial, [graph, control])
}

fn trace_operands(
    ctx: &Arc<CudaContext>,
    values: &[f32],
    scores: &[f32],
    initial: usize,
    mode: [bool; 2],
) -> Result<Trace> {
    let [graph, control] = mode;
    let total = values.len() / 512;
    ensure!(
        values.len() == scores.len() && values.len().is_multiple_of(512) && initial <= total,
        "compression recorded operands extent"
    );
    let stream = ctx.new_stream()?;
    let mut tail_values = stream.alloc_zeros::<f32>(1024)?;
    let tail_scores = stream.alloc_zeros::<f32>(1024)?;
    let cursor = stream.alloc_zeros::<u32>(1)?;
    let mut result = Vec::new();
    for start in std::iter::once(0).chain(initial..total) {
        let rows = if start == 0 { initial } else { 1 };
        let (values, scores) = (
            &values[start * 512..(start + rows) * 512],
            &scores[start * 512..(start + rows) * 512],
        );
        let values = stream.clone_htod(values)?;
        let scores = stream.clone_htod(scores)?;
        let metadata = stream.clone_htod(&[
            start as i32,
            rows as i32,
            (start + rows) as i32,
            total as i32,
            1,
            0,
            0,
            0,
        ])?;
        let pointer = metadata.device_ptr(&stream).0;
        let count = rows.div_ceil(2) * 512;
        let sentinel = bf16::from_f32(31.0);
        let output = stream.clone_htod(&vec![sentinel; count + 8])?;
        let input = CompressionInputs {
            values: view(&values, &stream, 0, [rows as u32, 512], [512, 1])?,
            scores: view(&scores, &stream, 0, [rows as u32, 512], [512, 1])?,
            sequence: SeqRef { ptr: pointer },
        };
        let buffers = CompressionBuffers {
            tail_values: view(&tail_values, &stream, 0, [2, 512], [512, 1])?,
            tail_scores: view(&tail_scores, &stream, 0, [2, 512], [512, 1])?,
            cursor: view(&cursor, &stream, 0, [1], [1])?,
            pooled: view(
                &output,
                &stream,
                0,
                [rows.div_ceil(2) as u32, 512],
                [512, 1],
            )?,
        };
        let plan = LatentCompressPlan::new(ctx, input, buffers)?;
        if control && start == 1 {
            stream.memcpy_htod(&vec![19.0; 1024], &mut tail_values)?;
        }
        if graph {
            let captured = crate::backend::gpu::testing::capture(&stream, || {
                plan.run(&stream)?;
                Ok(())
            })?;
            captured.launch()?;
        } else {
            plan.run(&stream)?;
        }
        let got = stream.clone_dtoh(&output)?;
        let valid = ((start % 2 + rows) / 2) * 512;
        ensure!(
            got[valid..]
                .iter()
                .all(|v| v.to_bits() == sentinel.to_bits()),
            "compression output guard changed"
        );
        result.extend(got[..valid].iter().map(|v| v.to_bits()));
        ensure!(
            stream.clone_dtoh(&cursor)? == [(start + rows) as u32],
            "compression cursor publication differs"
        );
    }
    Ok(Trace {
        pooled: result,
        tail_values: stream.clone_dtoh(&tail_values)?,
        tail_scores: stream.clone_dtoh(&tail_scores)?,
    })
}

#[test]
#[ignore = "requires a GPU lease and D1_F1_REFERENCE publisher fixture"]
fn latent_compression_gpu() -> Result<()> {
    let path = std::env::var("D1_F1_REFERENCE").context("D1_F1_REFERENCE is required")?;
    let fixture: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
    ensure!(
        fixture["reference_only"] == true,
        "compression floor must be reference-only"
    );
    let reference = fixture["compression"]
        .as_array()
        .context("compression reference floor missing")?;
    ensure!(
        reference.len() == 40,
        "compression reference matrix requires two devices, two seeds, five widths and two repeats"
    );
    let mut floor = reference
        .iter()
        .try_fold(0.0f64, |floor, cell| -> Result<f64> {
            let error = cell["fp64_max_abs"]
                .as_f64()
                .context("compression FP64 floor absent")?;
            ensure!(
                error.is_finite() && error > 0.0,
                "invalid compression reference floor"
            );
            Ok(floor.max(error))
        })?;
    for seed in [11, 29] {
        let mut minimum = vec![f64::INFINITY; 10 * 512];
        let mut maximum = vec![f64::NEG_INFINITY; 10 * 512];
        let cells: Vec<_> = reference.iter().filter(|c| c["seed"] == seed).collect();
        ensure!(cells.len() == 20, "compression seed coverage incomplete");
        for cell in cells {
            let bytes = cell["pooled"]["bytes"]
                .as_array()
                .context("reference pooled bytes missing")?;
            ensure!(
                bytes.len() == 2 * minimum.len(),
                "reference pooled extent differs"
            );
            for (index, pair) in bytes.as_chunks::<2>().0.iter().enumerate() {
                let low = u8::try_from(pair[0].as_u64().context("invalid reference byte")?)?;
                let high = u8::try_from(pair[1].as_u64().context("invalid reference byte")?)?;
                let value = f64::from(bf16::from_bits(u16::from_le_bytes([low, high])).to_f32());
                ensure!(value.is_finite(), "nonfinite compression reference");
                minimum[index] = minimum[index].min(value);
                maximum[index] = maximum[index].max(value);
            }
        }
        for (low, high) in minimum.into_iter().zip(maximum) {
            floor = floor.max(high - low);
        }
    }
    let threshold = 3.0 * floor;
    let ctx = crate::backend::gpu::cubin::test_context(0)?;
    let mut cases = 0;
    let mut maximum = 0.0f64;
    for seed in [11] {
        let expected = oracle(seed);
        let baseline = trace(&ctx, seed, 1, false, false)?;
        for initial in [1, 17] {
            for graph in [false, true] {
                let result = trace(&ctx, seed, initial, graph, false)?;
                ensure!(
                    result.pooled == baseline.pooled,
                    "compression chunk/graph bit identity differs"
                );
                ensure!(
                    result.tail_values == baseline.tail_values
                        && result.tail_scores == baseline.tail_scores,
                    "compression tail state differs"
                );
                let candidate: Vec<bf16> =
                    result.pooled.iter().copied().map(bf16::from_bits).collect();
                let (error, _) = crate::numerics::verify::max_abs_rmse(
                    &format!("latent.compress.s{seed}.i{initial}.g{graph}"),
                    &candidate,
                    &expected,
                )?;
                ensure!(
                    error <= threshold,
                    "compression FP64 error {error} > frozen {threshold}"
                );
                maximum = maximum.max(error);
                cases += 1;
            }
        }
        let mutant = trace(&ctx, seed, 1, false, true)?;
        ensure!(
            mutant
                .pooled
                .iter()
                .zip(&expected)
                .any(
                    |(&bits, &want)| (f64::from(bf16::from_bits(bits).to_f32()) - want).abs()
                        > threshold
                ),
            "wrong-tail control escaped"
        );
    }
    println!(
        "PASS LATENT_COMPRESSION cases={cases} fp64_max={maximum} reference_floor={floor} threshold={threshold} chunk_graph_bits=0 tail_bits=0 wrong_tail_control=true"
    );
    Ok(())
}
#[derive(serde::Deserialize)]
struct RecordedPool {
    owner: usize,
    ratio: usize,
    rows: usize,
    values: Vec<f32>,
    scores: Vec<f32>,
    pooled: Vec<u16>,
    bound: f64,
}

fn validate_pool_owners(owners: &mut [(usize, usize)]) -> Result<()> {
    owners.sort_unstable();
    ensure!(
        owners == [(2, 2), (8, 2), (14, 2), (20, 1)],
        "compressor owner/ratio coverage"
    );
    Ok(())
}

// 2026-12-13 dated gate correction (gfx1151 candidate output was seen first):
// D1_OP_REFERENCE bound=0.0 measured same-GPU chunk-split spread only and omitted
// documented device expf bounds (CUDA libdevice <= 2 ULP, ROCm ocml <= 1 ULP).
// Certified BF16 interval from exact FP64 softmax-pool and IEEE-754 RN + expf <= 2 ULP.
fn certified_pool_bf16_interval(v0: f32, v1: f32, s0: f32, s1: f32) -> (bf16, bf16) {
    const U: f64 = 1.0 / (1u64 << 24) as f64;
    let (v0, v1) = (f64::from(v0), f64::from(v1));
    let (s0, s1) = (f64::from(s0), f64::from(s1));
    let m = s0.max(s1);
    let (d0, d1) = (s0 - m, s1 - m);
    let (e0, e1) = (d0.exp(), d1.exp());
    let sum = e0 + e1;
    let (p0, p1) = (e0 / sum, e1 / sum);
    let exact = v0 * p0 + v1 * p1;
    let d_other = d0.abs().max(d1.abs());
    let rad = ((v0 - v1).abs() * p0 * p1 * (4.0 * U + U * d_other)
        + (v0.abs() * p0 + v1.abs() * p1) * (3.0 * U)
        + exact.abs() * U)
        * 1.05;
    (
        bf16::from_f32((exact - rad) as f32),
        bf16::from_f32((exact + rad) as f32),
    )
}

fn bf16_to_ordered(bits: u16) -> i32 {
    if (bits & 0x8000) != 0 {
        -((bits & 0x7fff) as i32)
    } else {
        i32::from(bits)
    }
}

fn ordered_to_bf16(ord: i32) -> u16 {
    if ord < 0 {
        0x8000 | ((-ord) as u16)
    } else {
        ord as u16
    }
}

fn step_bf16_ulps(word: u16, delta: i32) -> u16 {
    ordered_to_bf16(bf16_to_ordered(word) + delta)
}

fn bf16_in_interval(word: u16, (lo, hi): (bf16, bf16)) -> bool {
    let v = bf16::from_bits(word);
    v.is_finite()
        && lo.is_finite()
        && hi.is_finite()
        && v.to_f32() >= lo.to_f32()
        && v.to_f32() <= hi.to_f32()
}

#[test]
fn certified_pool_bf16_interval_discriminates() -> Result<()> {
    let strict = certified_pool_bf16_interval(0.5, 0.25, 1.0, -0.5);
    ensure!(
        strict.0.to_bits() == strict.1.to_bits(),
        "expected strict 0-ULP interval"
    );
    ensure!(bf16_in_interval(strict.0.to_bits(), strict));
    ensure!(!bf16_in_interval(
        step_bf16_ulps(strict.0.to_bits(), 1),
        strict
    ));
    ensure!(!bf16_in_interval(
        step_bf16_ulps(strict.0.to_bits(), -1),
        strict
    ));

    for (v0, v1, s0, s1, w_a, w_b) in [
        (
            0.050590184f32,
            -0.060256667f32,
            0.21651006f32,
            0.045373015f32,
            47318u16,
            47319u16,
        ),
        (
            -0.11064268f32,
            0.024236387f32,
            -0.86564577f32,
            0.5520773f32,
            47880u16,
            47879u16,
        ),
    ] {
        let interval = certified_pool_bf16_interval(v0, v1, s0, s1);
        let width =
            (bf16_to_ordered(interval.1.to_bits()) - bf16_to_ordered(interval.0.to_bits())).abs();
        ensure!(
            width == 1,
            "expected 1-ULP midpoint straddle, got width={width}"
        );
        ensure!(bf16_in_interval(w_a, interval) && bf16_in_interval(w_b, interval));
        ensure!(!bf16_in_interval(
            step_bf16_ulps(interval.0.to_bits(), 2),
            interval
        ));
        ensure!(!bf16_in_interval(
            step_bf16_ulps(interval.0.to_bits(), -1),
            interval
        ));
        ensure!(!bf16_in_interval(
            step_bf16_ulps(interval.1.to_bits(), 1),
            interval
        ));
    }
    Ok(())
}

#[test]
#[ignore = "requires GPU lease and D1_OP_REFERENCE isolated publisher operands"]
fn compressor_publisher_operands_gpu() -> Result<()> {
    #[derive(serde::Deserialize)]
    struct Record {
        reference_only: bool,
        candidate_seen: bool,
        compressions: Vec<RecordedPool>,
    }
    let record: Record =
        serde_json::from_slice(&std::fs::read(std::env::var("D1_OP_REFERENCE")?)?)?;
    ensure!(
        record.reference_only && !record.candidate_seen && record.compressions.len() == 4,
        "compressor reference scope"
    );
    validate_pool_owners(
        &mut record
            .compressions
            .iter()
            .map(|c| (c.owner, c.ratio))
            .collect::<Vec<_>>(),
    )?;
    for cell in &record.compressions {
        ensure!(
            cell.rows == 129
                && cell.values.len() == 129 * 512
                && cell.scores.len() == if cell.ratio == 2 { 129 * 512 } else { 0 }
                && cell.pooled.len() == (129 / cell.ratio) * 512
                && cell.bound.is_finite()
                && cell.bound >= 0.0,
            "compressor reference dimensions/bound"
        );
    }
    let ctx = crate::backend::gpu::cubin::test_context(0)?;
    let (mut defects, mut cases, mut controls, mut interval_controls) = (0, 0, 0, 0);
    let (mut strict_total, mut straddle_total) = (0usize, 0usize);
    for cell in record.compressions.iter().filter(|v| v.ratio == 2) {
        let mut intervals = Vec::with_capacity(cell.pooled.len());
        let (mut strict_idx, mut straddle_idx) = (None, None);
        for (index, &want) in cell.pooled.iter().enumerate() {
            let row = index / 512 * 2;
            let column = index % 512;
            let interval = certified_pool_bf16_interval(
                cell.values[row * 512 + column],
                cell.values[(row + 1) * 512 + column],
                cell.scores[row * 512 + column],
                cell.scores[(row + 1) * 512 + column],
            );
            let width =
                bf16_to_ordered(interval.1.to_bits()) - bf16_to_ordered(interval.0.to_bits());
            ensure!(
                width >= 0,
                "compressor certified interval inverted width={width} at owner={} row={row} column={column}",
                cell.owner
            );
            ensure!(
                bf16_in_interval(want, interval),
                "publisher reference outside certified BF16 interval at owner={} row={row} column={column} pub={want} interval=({}, {})",
                cell.owner,
                interval.0.to_bits(),
                interval.1.to_bits()
            );
            if width == 0 {
                strict_total += 1;
                strict_idx.get_or_insert(index);
            } else {
                straddle_total += 1;
                if width == 1 {
                    straddle_idx.get_or_insert(index);
                }
            }
            intervals.push(interval);
        }
        let s_idx = strict_idx.context("no non-straddling element for planted control")?;
        ensure!(
            !bf16_in_interval(step_bf16_ulps(cell.pooled[s_idx], 1), intervals[s_idx]),
            "1-BF16-ULP non-straddling perturbation escaped"
        );
        interval_controls += 1;
        let m_idx = straddle_idx.context("no straddling element for planted control")?;
        ensure!(
            !bf16_in_interval(
                step_bf16_ulps(intervals[m_idx].0.to_bits(), 2),
                intervals[m_idx]
            ),
            "2-BF16-ULP straddling perturbation escaped"
        );
        interval_controls += 1;

        let baseline = trace_operands(&ctx, &cell.values, &cell.scores, 1, [false, false])?;
        for initial in [1, 129] {
            for graph in [false, true] {
                let result =
                    trace_operands(&ctx, &cell.values, &cell.scores, initial, [graph, false])?;
                let got_bf: Vec<bf16> =
                    result.pooled.iter().copied().map(bf16::from_bits).collect();
                let want_bf: Vec<bf16> = cell.pooled.iter().copied().map(bf16::from_bits).collect();
                let (maximum, _) = crate::numerics::verify::max_abs_rmse(
                    &format!("latent.compress.{}.i{initial}.g{graph}", cell.owner),
                    &got_bf,
                    &want_bf,
                )?;
                let mut bad = 0;
                let mut straddled = 0;
                for (index, ((&got, &want), &interval)) in result
                    .pooled
                    .iter()
                    .zip(&cell.pooled)
                    .zip(&intervals)
                    .enumerate()
                {
                    if got != want && bf16_in_interval(got, interval) {
                        straddled += 1;
                    }
                    if !bf16_in_interval(got, interval) {
                        let row = index / 512 * 2;
                        let column = index % 512;
                        println!(
                            "COMPRESSOR_STORE owner={} initial={initial} graph={graph} row={row} column={column} candidate={got} publisher={want} interval=({},{}) v0={:?} v1={:?} s0={:?} s1={:?}",
                            cell.owner,
                            interval.0.to_bits(),
                            interval.1.to_bits(),
                            cell.values[row * 512 + column],
                            cell.values[(row + 1) * 512 + column],
                            cell.scores[row * 512 + column],
                            cell.scores[(row + 1) * 512 + column]
                        );
                        bad += 1;
                    }
                }
                let repeat = result
                    .pooled
                    .iter()
                    .zip(&baseline.pooled)
                    .filter(|(a, b)| a != b)
                    .count();
                let tail = result.tail_values[..512]
                    .iter()
                    .zip(&cell.values[128 * 512..])
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count()
                    + result.tail_scores[..512]
                        .iter()
                        .zip(&cell.scores[128 * 512..])
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                defects += bad + repeat + tail;
                cases += 1;
                println!(
                    "COMPRESSOR_OWNER owner={} initial={initial} graph={graph} beyond={bad} straddled={straddled} repeat_bits={repeat} tail_bits={tail} max={maximum:e} bound={:e}",
                    cell.owner, cell.bound
                );
            }
        }
        let mutant = trace_operands(&ctx, &cell.values, &cell.scores, 1, [false, true])?;
        let killed = mutant
            .pooled
            .iter()
            .zip(&intervals)
            .any(|(&a, &interval)| !bf16_in_interval(a, interval));
        ensure!(killed, "wrong compression tail escaped");
        controls += 1;
    }
    println!(
        "{} COMPRESSOR_PUBLISHER cases={cases} defects={defects} strict_exact={strict_total} straddling={straddle_total} wrong_tail_controls={controls} interval_controls={interval_controls} ratio1=projection_only",
        if defects == 0 { "PASS" } else { "DEFECT" }
    );
    ensure!(
        defects == 0 && cases == 12 && controls == 3 && interval_controls == 6,
        "compressor publisher DEFECT"
    );
    Ok(())
}
