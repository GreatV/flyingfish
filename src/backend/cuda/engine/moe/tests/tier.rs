use super::*;

pub(in crate::backend::cuda::engine::moe) fn step(rows: usize) -> crate::backend::Step<'static> {
    crate::backend::Step {
        rows,
        input: crate::backend::Input::Ids,
        mask: crate::backend::Mask::Causal,
        head: Head::None,
    }
}

pub(in crate::backend::cuda::engine::moe) fn tier_fixture(variant: u32, rows: usize) -> MoeFixture {
    let mut values = fixture(MoeDims::new(rows, 16, 4, 128, 64), variant);
    values.router_w.fill(bf16::ZERO);
    for row in 0..rows {
        values.x[row * 128..row * 128 + rows].fill(bf16::ZERO);
        values.x[row * 128 + row] = bf16::ONE;
        let experts = routed_experts(row);
        for expert in 0..16 {
            let score = experts
                .iter()
                .position(|&id| id == expert)
                .map_or(-1.0 - expert as f32 / 32.0, |rank| 3.0 - rank as f32 / 2.0);
            values.router_w[expert as usize * 128 + row] = bf16::from_f32(score);
        }
    }
    values
}

fn routed_experts(row: usize) -> [u32; 4] {
    let offset = row as u32;
    [
        offset % 4,
        4 + (offset + 2) % 4,
        8 + (offset + 1) % 4,
        12 + (offset + 3) % 4,
    ]
}

pub(in crate::backend::cuda::engine::moe) fn tier_service(
    workers: u32,
) -> Result<crate::experts::plan::ServiceTable> {
    crate::experts::plan::ServiceTable::new(
        "fixture",
        [1, 2, 5, 8, 16, 32, 64]
            .into_iter()
            .flat_map(|rows| {
                [1, 2, 4, 8]
                    .into_iter()
                    .map(move |experts| crate::experts::plan::ServiceCell {
                        workers,
                        rows,
                        experts,
                        seconds: f64::from(rows * experts) * 0.00002,
                    })
            })
            .collect(),
    )
}

pub(in crate::backend::cuda::engine::moe) fn tier_capacity(
    geometry: ExpertGeometry,
    pinned: bool,
    format: crate::model_spec::ExpertFormat,
) -> Result<Capacity> {
    let layout = crate::experts::catalogue::ExpertLayout::new(format, &geometry)?;
    let slot = layout.slot_bytes();
    Ok(Capacity {
        layout,
        span_rows: 8,
        wave_rows: 8,
        device_expert_bytes: slot * 8,
        peer_expert_bytes: 0,
        gpu0_layers: geometry.layers,
        host_expert_bytes: slot * 10,
        slots_per_layer: vec![4, 4],
        host_blocks: 8,
        spare_blocks: 2,
        disk_bytes: slot * 16,
        worker_count: 2,
        disk_workers: 2,
        prefill_staging_slots: 0,
        pinned,
    })
}

fn tier_schedule() -> [(&'static [u32], &'static [usize]); 3] {
    [
        (&[0], &[1, 1, 1, 1, 1, 1, 2, 5, 8, 2]),
        (&[0], &[8, 2, 1]),
        (&[4, 5, 7, 8], &[8, 1]),
    ]
}

struct TierOracle {
    policy: crate::experts::runtime::Residency,
    reader: crate::experts::disk::DiskReader,
    catalogue: Arc<crate::experts::catalogue::ExpertCatalogue>,
}

impl TierOracle {
    fn new(fixture: &MoeFixture, directory: &Path, capacity: &Capacity) -> Result<Self> {
        use crate::experts::{
            arena::SlotLayout,
            disk::DiskReader,
            runtime::{LoadInputs, Residency},
        };
        let format = match &capacity.layout {
            crate::experts::catalogue::ExpertLayout::Bf16Fused { .. } => {
                crate::model_spec::ExpertFormat::Bf16
            }
            crate::experts::catalogue::ExpertLayout::Bf16Separate { .. } => {
                crate::model_spec::ExpertFormat::Bf16Separate
            }
            crate::experts::catalogue::ExpertLayout::Fp8W8a16(_) => {
                crate::model_spec::ExpertFormat::Fp8W8a16
            }
            crate::experts::catalogue::ExpertLayout::Fp8W8a16Block(_, block_scale) => {
                crate::model_spec::ExpertFormat::Fp8W8a16Block {
                    block: block_scale.block(),
                    scale_dtype: block_scale.dtype(),
                }
            }
            crate::experts::catalogue::ExpertLayout::Fp4E2m1Block(..) => {
                anyhow::bail!("E2M1 hybrid fixtures are not bound yet")
            }
        };
        let catalogue = native_fixture(fixture, directory, format)?;
        let geometry = catalogue.geometry();
        let layout = SlotLayout::new(geometry, capacity)?;
        let host = if layout.host_blocks() > 0 {
            Some(HostBlocks::new(
                layout.host_blocks(),
                usize::try_from(capacity.slot_bytes() / 2)?,
            )?)
        } else {
            None
        };
        let reader = DiskReader::open(&catalogue, directory, 1)?;
        let (policy, _) = Residency::load(LoadInputs {
            geometry,
            capacity: capacity.clone(),
            admission: crate::experts::plan::Admission {
                budget_bytes_per_token: 2 * capacity.slot_bytes(),
            },
            max_rows: fixture.dims.rows as u32,
            initial: &vec![vec![0, 1, 2, 3]; geometry.layers as usize],
            host: host.as_ref(),
            catalogue: &catalogue,
            reader: &reader,
        })?;
        std::fs::remove_file(directory.join("expert-fixture.bin"))?;
        Ok(Self {
            policy,
            reader,
            catalogue,
        })
    }

    fn routes(rows: usize) -> Vec<crate::experts::runtime::Route> {
        (0..rows)
            .flat_map(|row| {
                routed_experts(row)
                    .into_iter()
                    .enumerate()
                    .map(move |(rank, expert)| crate::experts::runtime::Route {
                        row: row as u32,
                        choice: (row * 4 + rank) as u32,
                        expert,
                        weight: bf16::from_f32(0.25).to_f32(),
                    })
            })
            .collect()
    }

    fn cpu_values(
        &self,
        layer: u32,
        input: &[bf16],
        reference: &Trace,
        active: &[u32],
        fp16: bool,
    ) -> Result<Vec<bf16>> {
        use crate::backend::cpu::expert_ffn::{
            Contribution, Fp8Contribution, Isa, Scratch, contribution, fp8_contribution,
            native_bytes,
        };
        use crate::backend::cuda::testing::physical_half;
        use crate::backend::cuda::testing::widen_half;
        let shape = Shape::new(128, 64)?;
        let mut scratch = Scratch::new(&shape);
        let native = ExpertWeights {
            gate_up: 0..16384,
            gate_up_stride: 128,
            down: 16384..24576,
            down_stride: 64,
        };
        let mut output = reference
            .values("layer.moe.contributions")?
            .into_iter()
            .map(|value| physical_half(value, fp16))
            .collect::<Vec<_>>();
        let ids = reference.values("layer.moe.ids")?;
        let weights = reference.values("layer.moe.weights")?;
        let mut decoded_row = [bf16::ZERO; 128];
        for (choice, &active) in active.iter().enumerate() {
            if active == 1 {
                continue;
            }
            let slot = self.reader.read_expert(
                layer,
                ids[choice] as u32,
                &self.catalogue,
                self.catalogue.slot_bytes(),
            )?;
            let values = self.reader.values(slot)?;
            let row = choice / 4;
            let raw_row = &input[row * 128..(row + 1) * 128];
            let hidden: &[bf16] = if fp16 {
                for (dst, &src) in decoded_row.iter_mut().zip(raw_row) {
                    *dst = bf16::from_f32(widen_half(physical_half(src.to_f32(), true), true));
                }
                &decoded_row
            } else {
                raw_row
            };
            let out_row = &mut output[choice * 128..(choice + 1) * 128];
            if let Some(slot_layout) = self.catalogue.layout().fp8_slot() {
                fp8_contribution(
                    Isa::detect(),
                    Fp8Contribution {
                        form: crate::backend::cpu::expert_ffn::Form::Lane8,
                        shape: &shape,
                        slot: native_bytes(&values),
                        slot_layout,
                        hidden,
                        routing: bf16::from_f32(weights[choice]).to_f32(),

                        rounding: crate::model_spec::SwigluRounding::Twice,
                        limit: 0.0,
                        routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
                    },
                    out_row,
                    &mut scratch,
                )?;
            } else {
                contribution(
                    Isa::detect(),
                    Contribution {
                        form: crate::backend::cpu::expert_ffn::Form::Lane8,
                        shape: &shape,
                        arena: &values,
                        weights: &native,
                        hidden,
                        routing: bf16::from_f32(weights[choice]).to_f32(),

                        rounding: crate::model_spec::SwigluRounding::Twice,
                        limit: 0.0,
                        routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
                    },
                    out_row,
                    &mut scratch,
                )?;
            }
            if fp16 {
                for word in out_row.iter_mut() {
                    *word = physical_half(word.to_f32(), true);
                }
            }
        }
        Ok(output)
    }

    fn compare_state(&self, engine: &Engine) -> Result<usize> {
        use crate::experts::plan::Tier;
        let mut actual = Trace::default();
        engine.record_test_stats(&mut actual)?;
        let tiers = actual.values("residency.tier")?;
        let generations = actual.values("residency.generation")?;
        let mut mismatches = 0;
        for layer in 0..2 {
            for expert in 0..16 {
                let tier = self.policy.ledger().tier(layer, expert)?;
                let value = match tier {
                    Tier::Gpu => 0.0,
                    Tier::Host => 1.0,
                    Tier::Disk => 2.0,
                };
                let generation = if tier == Tier::Gpu {
                    self.policy.generation(layer, expert)?
                } else {
                    0
                };
                let index = layer as usize * 16 + expert as usize;
                mismatches +=
                    usize::from(tiers[index] != value || generations[index] != generation as f32);
            }
        }
        Ok(mismatches)
    }
}

#[test]
fn decode_residency_fixture_covers_tiers_requests_and_cap() -> Result<()> {
    use crate::experts::runtime::{MoveSource, Route};
    let directory = std::env::temp_dir().join(format!(
        "flyingfish-decode-residency-{}",
        std::process::id()
    ));
    let fixture = tier_fixture(3, 8);
    let geometry = ExpertGeometry::from_model(&hybrid_spec()?)?;
    let mut oracle = TierOracle::new(
        &fixture,
        &directory,
        &tier_capacity(geometry, false, crate::model_spec::ExpertFormat::Bf16)?,
    )?;
    for layer in 0..2 {
        for expert in 0..16 {
            let slot = oracle.reader.read_expert(
                layer,
                expert,
                &oracle.catalogue,
                oracle.catalogue.slot_bytes(),
            )?;
            let values = oracle.reader.values(slot)?;
            let expert = expert as usize;
            let expected = fixture.gate_up[expert * 16384..(expert + 1) * 16384]
                .iter()
                .chain(&fixture.down[expert * 8192..(expert + 1) * 8192])
                .map(|&value| {
                    if layer == 0 {
                        value
                    } else {
                        bf16::from_f32(value.to_f32() * -0.75)
                    }
                })
                .collect::<Vec<_>>();
            assert_eq!(values.values(), expected);
        }
    }
    let mut event = 1;
    let (
        mut host,
        mut disk,
        mut admissions,
        mut host_moves,
        mut disk_moves,
        mut chains,
        mut compact,
    ) = (0, 0, 0, 0, 0, 0, false);
    let mut writebacks = 0;
    for (target, rows) in tier_schedule() {
        let mut frequency = vec![vec![0.0; 16]; 2];
        for layer in &mut frequency {
            for &expert in target {
                layer[expert as usize] = 1.0;
            }
        }
        let moves = oracle.policy.begin_request(&frequency)?.to_vec();
        for movement in moves {
            writebacks += usize::from(movement.dest_block.is_some());
            host_moves += usize::from(matches!(movement.source, MoveSource::Host(_)));
            disk_moves += usize::from(matches!(movement.source, MoveSource::Disk));
            chains += usize::from(movement.chain_slot.is_some());
            oracle.policy.record_copy(&[movement.slot], event)?;
            event += 1;
        }
        for &rows in rows {
            oracle.policy.begin_token()?;
            let routes: Vec<Route> = TierOracle::routes(rows);
            for layer in 0..2 {
                let dispatch = oracle.policy.dispatch(layer, &routes)?;
                host += dispatch.host.len();
                disk += dispatch.disk.len();
                compact |= dispatch.miss_rows.first().is_some_and(|&row| row > 0);
            }
            let updates = oracle.policy.finish_token()?.to_vec();
            assert!(updates.len() <= 2);
            admissions += updates.len();
            for update in updates {
                writebacks += usize::from(update.dest_block.is_some());
                host_moves += usize::from(update.from_host);
                disk_moves += usize::from(!update.from_host);
                oracle.policy.record_copy(&[update.slot], event)?;
                event += 1;
            }
        }
        oracle.policy.end_request()?;
    }
    assert!(
        host > 0
            && disk > 0
            && admissions > 0
            && host_moves > 0
            && disk_moves > 0
            && chains > 0
            && compact
    );
    drop(oracle);
    std::fs::remove_dir(directory)?;
    println!(
        "PASS decode_residency_cpu_preflight host_choices={host} disk_choices={disk} admissions={admissions} host_moves={host_moves} disk_moves={disk_moves} writebacks={writebacks} chains={chains} compact_nonzero_base={compact} requests=3 cap=2 GPU_executed=false"
    );
    Ok(())
}

fn direct(engine: &Engine, layer: usize, input: &[bf16], rows: usize) -> Result<Trace> {
    use crate::backend::cuda::testing::physical_half;
    use crate::backend::cuda::testing::widen_half;
    let (h, k, i) = (128, 4, 64);
    let stream = &engine.device.stream;
    let ctx = &engine.device.ctx;
    let fp16 = engine
        .moe
        .as_ref()
        .is_some_and(|decode| decode.physical_half);
    let BoundFfn::Moe {
        router,
        ref shared,
        shared_gate,
        ..
    } = engine.moe_test_ffn.clone().context("test FFN absent")?
    else {
        anyhow::bail!("dense test FFN");
    };
    let shared_gate = shared_gate.context("test FFN has no shared gate")?;
    let packed_input: Vec<bf16> = input
        .iter()
        .map(|w| physical_half(w.to_f32(), fp16))
        .collect();
    let x = stream.clone_htod(&packed_input)?;
    let ids = stream.alloc_zeros::<i32>(rows * k)?;
    let weights = stream.alloc_zeros::<bf16>(rows * k)?;
    let active = stream.clone_htod(&vec![1u32; rows * k])?;
    let mut generation = stream.alloc_zeros::<u64>(rows * k)?;
    let contributions = stream.alloc_zeros::<bf16>(rows * k * h)?;
    let shared_out = stream.alloc_zeros::<bf16>(rows * h)?;
    let done = stream.alloc_zeros::<u32>(rows * k)?;
    let y = stream.alloc_zeros::<bf16>(rows * h)?;
    let scratch = stream.alloc_zeros::<u8>(decode_scratch_bytes(rows, k, i) as usize)?;
    let slots = engine
        .moe_slots
        .as_ref()
        .context("test slots absent")?
        .bindings(layer, stream)?;
    let xv = crate::backend::cuda::engine::models::qwen::matrix(&x, stream, 0, rows, h)?;
    let idv = view(&ids, stream, 0, [rows as u32, k as u32], [k as u64, 1])?;
    let weightv = crate::backend::cuda::engine::models::qwen::matrix(&weights, stream, 0, rows, k)?;
    let experts = router.shape[0];
    let logits = stream.alloc_zeros::<bf16>(rows * experts as usize)?;
    RouteOps::for_decode(ctx, stream, experts, rows, fp16)?.route(
        xv,
        router,
        &mut TensorMut(idv),
        &mut TensorMut(weightv),
        &mut TensorMut(view(
            &logits,
            stream,
            0,
            [rows as u32, experts],
            [u64::from(experts), 1],
        )?),
        crate::model_spec::RouterScore::Softmax,
    )?;
    let routed = stream.clone_dtoh(&ids)?;
    let published = &engine
        .moe_slots
        .as_ref()
        .context("direct reference slots absent")?
        .published;
    let generations = routed
        .iter()
        .map(|&id| published[layer * 16 + id as usize])
        .collect::<Vec<_>>();
    stream.memcpy_htod(&generations, &mut generation)?;
    let mut shared_view = TensorMut(crate::backend::cuda::engine::models::qwen::matrix(
        &shared_out,
        stream,
        0,
        rows,
        h,
    )?);
    let mut done_view = TensorMut(view(
        &done,
        stream,
        0,
        [rows as u32, k as u32],
        [k as u64, 1],
    )?);
    let input = MoeDecode {
        x: xv,
        ids: idv,
        active: view(&active, stream, 0, [rows as u32, k as u32], [k as u64, 1])?,
        weights: weightv,
        slots_gate_up: slots.gate_up,
        slots_down: slots.down,
        slot_valid: slots.valid,
        slot_generation: slots.generation,
        assignment_gen: view(
            &generation,
            stream,
            0,
            [rows as u32, k as u32],
            [k as u64, 1],
        )?,
        shared_gate: shared[0],
        shared_up: shared[1],
        shared_down: shared[2],
        shared_expert_gate: Some(shared_gate),
        contributions: view(
            &contributions,
            stream,
            0,
            [rows as u32, k as u32, h as u32],
            [(k * h) as u64, h as u64, 1],
        )?,
        shared_out: &mut shared_view,
        done: &mut done_view,
    };
    let op = DecodeOps::new_for_decode(ctx, fp16)?;
    let mut y_view = TensorMut(crate::backend::cuda::engine::models::qwen::matrix(
        &y, stream, 0, rows, h,
    )?);
    let scratch = crate::backend::cuda::engine::models::qwen::scratch(&scratch, stream);
    let geometry = crate::experts::catalogue::ExpertGeometry {
        first_layer: 0,
        layers: 1,
        experts: slots.valid.shape[0],
        hidden: h as u32,
        intermediate: i as u32,
        top_k: k as u32,
    };
    let layout = crate::experts::catalogue::ExpertLayout::new(
        engine
            .model_spec
            .expert_format
            .context("MoE reference expert format missing")?,
        &geometry,
    )?;
    op.decode(
        stream,
        &input,
        &mut y_view,
        &scratch,
        layout.fp8_slot(),
        i as u32,
    )?;
    stream.synchronize()?;
    let mut trace = Trace::default();
    trace.add(
        "layer.moe.ids".into(),
        vec![rows, k],
        stream
            .clone_dtoh(&ids)?
            .into_iter()
            .map(|v| v as f32)
            .collect(),
    )?;
    trace.add(
        "layer.moe.done".into(),
        vec![rows, k],
        stream
            .clone_dtoh(&done)?
            .into_iter()
            .map(|v| v as f32)
            .collect(),
    )?;
    for (name, data, shape, half) in [
        ("layer.moe.weights", weights, vec![rows, k], false),
        (
            "layer.moe.contributions",
            contributions,
            vec![rows, k, h],
            fp16,
        ),
        ("layer.moe.shared", shared_out, vec![rows, h], fp16),
        ("layer.ffn", y, vec![rows, h], fp16),
    ] {
        trace.add(
            name.into(),
            shape,
            stream
                .clone_dtoh(&data)?
                .into_iter()
                .map(|word| widen_half(word, half))
                .collect(),
        )?;
    }
    Ok(trace)
}

fn compare(a: &Trace, b: &Trace) -> Result<usize> {
    let mut mismatch = 0;
    for name in [
        "layer.moe.ids",
        "layer.moe.weights",
        "layer.moe.contributions",
        "layer.moe.shared",
        "layer.moe.done",
        "layer.ffn",
    ] {
        let (a, b) = (a.values(name)?, b.values(name)?);
        ensure!(
            a.len() == b.len(),
            "reference/candidate trace extent differs for {name}"
        );
        ensure!(
            a.iter().chain(&b).all(|value| value.is_finite()),
            "Runner FAIL reference/candidate trace nonfinite for {name}"
        );
        mismatch += a
            .iter()
            .zip(&b)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
    }
    Ok(mismatch)
}

fn combine_expected(
    engine: &Engine,
    contributions: &[bf16],
    residual: Option<&[bf16]>,
    rows: usize,
) -> Result<Vec<bf16>> {
    use crate::backend::cuda::ops::moe::combine::MoeCombine;
    use crate::backend::cuda::ops::moe::combine::MoeCombineResidual;

    let stream = &engine.device.stream;
    let decode = engine.moe.as_ref().context("reference decode missing")?;
    let fp16 = decode.physical_half;
    let x =
        crate::backend::cuda::engine::models::qwen::matrix(&engine.work.n, stream, 0, rows, 128)?;
    let ffn = engine
        .moe_test_ffn
        .clone()
        .context("reference FFN missing")?;
    let expected_contributions = stream.clone_htod(contributions)?;
    let expected_out = match residual {
        Some(res) if fp16 => stream.clone_htod(res)?,
        _ => stream.alloc_zeros::<bf16>(rows * 128)?,
    };
    let BoundFfn::Moe { shared_gate, .. } = ffn else {
        anyhow::bail!("dense CPU control FFN");
    };
    let shared_gate = shared_gate.context("CPU control FFN has no shared gate")?;
    let combine = CombineOps::for_decode(&engine.device.ctx, fp16)?;
    let contrib_view = view(
        &expected_contributions,
        stream,
        0,
        [rows as u32, 4, 128],
        [512, 128, 1],
    )?;
    if fp16 {
        let out_view = crate::backend::cuda::engine::models::qwen::matrix(
            &expected_out,
            stream,
            0,
            rows,
            128,
        )?;
        combine.combine_residual(
            stream,
            &MoeCombineResidual {
                ids: view(&decode.ids, stream, 0, [rows as u32, 4], [4, 1])?,
                final_active: view(&decode.final_active, stream, 0, [rows as u32, 4], [4, 1])?,
                done: view(&decode.done, stream, 0, [rows as u32, 4], [4, 1])?,
                contributions: contrib_view,
                shared_out: crate::backend::cuda::engine::models::qwen::matrix(
                    &decode.shared,
                    stream,
                    0,
                    rows,
                    128,
                )?,
                x,
                shared_expert_gate: Some(shared_gate),
                residual: residual.map(|_| TensorMut(out_view)),
                y_out: residual.is_none().then_some(TensorMut(out_view)),
            },
            decode.combine_blocks,
        )?;
        stream.synchronize()?;
        let output = stream.clone_dtoh(&expected_out)?;
        return Ok(output);
    }
    let expected_scale = stream.alloc_zeros::<bf16>(rows)?;
    let scale = view(&expected_scale, stream, 0, [rows as u32, 1], [1, 1])?;
    combine.shared_scale(stream, x, shared_gate, &mut TensorMut(scale))?;
    combine.combine(
        stream,
        &MoeCombine {
            ids: view(&decode.ids, stream, 0, [rows as u32, 4], [4, 1])?,
            final_active: view(&decode.final_active, stream, 0, [rows as u32, 4], [4, 1])?,
            done: view(&decode.done, stream, 0, [rows as u32, 4], [4, 1])?,
            contributions: contrib_view,
            shared_out: crate::backend::cuda::engine::models::qwen::matrix(
                &decode.shared,
                stream,
                0,
                rows,
                128,
            )?,
            x,
            shared_expert_gate: Some(shared_gate),
            scale: Some(TensorMut(scale)),
            y: TensorMut(crate::backend::cuda::engine::models::qwen::matrix(
                &expected_out,
                stream,
                0,
                rows,
                128,
            )?),
        },
    )?;
    stream.synchronize()?;
    let output = stream.clone_dtoh(&expected_out)?;
    Ok(match residual {
        Some(res) => output
            .into_iter()
            .zip(res)
            .map(|(ffn, r)| bf16::from_f32(ffn.to_f32() + r.to_f32()))
            .collect(),
        None => output,
    })
}

fn tier_cell(
    engine: &mut Engine,
    oracle: &mut TierOracle,
    reference: &Trace,
    layer: u32,
    input: &[bf16],
    rows: usize,
) -> Result<(usize, usize, usize)> {
    use crate::backend::cuda::testing::physical_half;
    use crate::backend::cuda::testing::widen_half;
    let fp16 = engine
        .moe
        .as_ref()
        .is_some_and(|decode| decode.physical_half);
    let ids = reference.values("layer.moe.ids")?;
    let weights = reference.values("layer.moe.weights")?;
    let routes = ids
        .iter()
        .zip(&weights)
        .enumerate()
        .map(
            |(choice, (&expert, &weight))| crate::experts::runtime::Route {
                row: choice as u32 / 4,
                choice: choice as u32,
                expert: expert as u32,
                weight: bf16::from_f32(weight).to_f32(),
            },
        )
        .collect::<Vec<_>>();
    ensure!(
        routes
            .iter()
            .all(|route| route.expert
                == routed_experts(route.row as usize)[route.choice as usize % 4]),
        "Runner FAIL tier reference ids differ from the frozen 0.5-margin logits"
    );
    let dispatch = oracle.policy.dispatch(layer, &routes)?.clone();
    let expected = oracle.cpu_values(layer, input, reference, &dispatch.active, fp16)?;
    let packed_input: Vec<bf16> = input
        .iter()
        .map(|w| physical_half(w.to_f32(), fp16))
        .collect();
    engine.device.stream.memcpy_htod(
        &packed_input,
        &mut engine.work.n.slice_mut(..packed_input.len()),
    )?;
    let mut trace = Trace::default();
    engine.trace_layer = layer as usize;
    let residual = engine.device.stream.clone_dtoh(
        &engine
            .work
            .x
            .slice(..rows * engine.model_spec.hidden as usize),
    )?;
    engine.run_ffn(
        layer as usize,
        step(rows),
        &mut Some(Target {
            trace: &mut trace,
            prefix: "layer",
            skip: 0,
        }),
    )?;
    for (name, length) in [
        ("layer.moe.ids", rows * 4),
        ("layer.moe.weights", rows * 4),
        ("layer.moe.shared", rows * 128),
        ("layer.moe.contributions", rows * 4 * 128),
        ("layer.moe.done", rows * 4),
        ("layer.ffn", rows * 128),
    ] {
        let values = trace.values(name)?;
        let baseline = reference.values(name)?;
        ensure!(
            values.len() == length
                && baseline.len() == length
                && values
                    .iter()
                    .chain(&baseline)
                    .all(|value| value.is_finite()),
            "Runner FAIL tier trace {name} extent/nonfinite layer={layer} rows={rows} expected={length} actual={} reference={}",
            values.len(),
            baseline.len()
        );
    }
    let mut mismatches = 0;
    for name in ["layer.moe.ids", "layer.moe.weights", "layer.moe.shared"] {
        mismatches += trace
            .values(name)?
            .iter()
            .zip(reference.values(name)?)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
    }
    mismatches += trace
        .values("layer.moe.contributions")?
        .iter()
        .zip(&expected)
        .filter(|(a, b)| a.to_bits() != widen_half(**b, fp16).to_bits())
        .count();
    mismatches += trace
        .values("layer.moe.done")?
        .iter()
        .filter(|&&done| done != 1.0)
        .count();
    let expected_out = combine_expected(engine, &expected, Some(&residual), rows)?;
    mismatches += trace
        .values("layer.ffn")?
        .iter()
        .zip(expected_out)
        .filter(|(a, b)| a.to_bits() != widen_half(*b, fp16).to_bits())
        .count();
    println!(
        "{} decode_residency_cell layer={layer} rows={rows} gpu_choices={} host_choices={} disk_choices={} compacted_rows={:?} bit_mismatches={mismatches}",
        if mismatches == 0 { "PASS" } else { "DEFECT" },
        dispatch.active.iter().sum::<u32>(),
        dispatch.host.len(),
        dispatch.disk.len(),
        dispatch.miss_rows
    );
    Ok((
        usize::from(mismatches != 0),
        dispatch.host.len(),
        dispatch.disk.len(),
    ))
}

fn tier_gate(
    variants: &[u32],
    cases: &[(bool, u32)],
    format: crate::model_spec::ExpertFormat,
) -> Result<()> {
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("tier gate runtime missing")?,
    );
    let geometry = ExpertGeometry::from_model(&hybrid_spec()?)?;
    let mut defects = 0;
    for &variant in variants {
        let fixture = tier_fixture(variant, 8);
        let reference = Engine::load_moe_test(
            &fixture,
            &runtime.join(format!("reference-{variant}")),
            8,
            format,
        )?;
        let mut references = std::collections::BTreeMap::new();
        for layer in 0..2 {
            for rows in [1, 2, 5, 8] {
                let input = &fixture.x[..rows * 128];
                let trace = direct(&reference, layer, input, rows)?;
                ensure!(
                    compare(&trace, &direct(&reference, layer, input, rows)?)? == 0,
                    "Runner FAIL tier same-form reference repeat differs layer={layer} rows={rows}"
                );
                references.insert((layer, rows), trace);
            }
        }
        for (pinned, engines, backed) in cases
            .iter()
            .flat_map(|&(pinned, engines)| [(pinned, engines, false), (pinned, engines, true)])
        {
            let directory = runtime.join(format!("tier-{variant}-{pinned}-{engines}-{backed}"));
            let mut capacity = tier_capacity(geometry, pinned, format)?;
            if backed {
                capacity.host_blocks = geometry.layers * geometry.experts;
                capacity.spare_blocks = 0;
                capacity.host_expert_bytes =
                    u64::from(capacity.host_blocks + capacity.spare_blocks) * capacity.slot_bytes();
                capacity.disk_bytes = 0;
                capacity.disk_workers = 0;
            }
            let mut oracle = TierOracle::new(&fixture, &directory.join("oracle"), &capacity)?;
            let mut engine = Engine::load_moe_placed(
                &fixture,
                &directory,
                &capacity,
                &[vec![0, 1, 2, 3], vec![0, 1, 2, 3]],
                crate::experts::plan::Admission {
                    budget_bytes_per_token: 2 * capacity.slot_bytes(),
                },
                engines,
                8,
            )?;
            ensure!(
                engine.moe.as_ref().context("tier decode absent")?.form
                    == crate::backend::cpu::expert_ffn::Form::Lane8,
                "tier residency fixture requires lane-eight decode"
            );
            engine
                .moe_slots
                .as_mut()
                .context("tier slots missing")?
                .end_request()?;
            let (mut host_choices, mut disk_choices, mut admissions) = (0, 0, 0);
            let mut event = 1;
            let _range = crate::backend::cuda::profile::Range::new(
                cfg!(feature = "cuda"),
                c"engine_moe_residency",
            );
            for (request, (target, rows)) in tier_schedule().into_iter().enumerate() {
                let mut frequency = vec![vec![0.0; 16]; 2];
                for layer in &mut frequency {
                    for &expert in target {
                        layer[expert as usize] = 1.0;
                    }
                }
                let moves = oracle.policy.begin_request(&frequency)?.to_vec();
                for movement in &moves {
                    oracle.policy.record_copy(&[movement.slot], event)?;
                    event += 1;
                }
                {
                    let slots = engine
                        .moe_slots
                        .as_mut()
                        .context("tier request slots missing")?;
                    slots.delay_copies();
                    slots.begin_request(&frequency)?;
                }
                defects += oracle.compare_state(&engine)?;
                for &rows in rows {
                    oracle.policy.begin_token()?;
                    engine
                        .moe_slots
                        .as_mut()
                        .context("tier token slots missing")?
                        .begin_token()?;
                    for layer in 0..2 {
                        let (cell, host, disk) = tier_cell(
                            &mut engine,
                            &mut oracle,
                            &references[&(layer, rows)],
                            layer as u32,
                            &fixture.x[..rows * 128],
                            rows,
                        )?;
                        defects += cell;
                        host_choices += host;
                        disk_choices += disk;
                    }
                    let updates = oracle.policy.finish_token()?.to_vec();
                    ensure!(
                        updates.len() <= 2,
                        "Runner FAIL CPU oracle exceeds frozen admission cap"
                    );
                    ensure!(
                        !backed || updates.iter().all(|update| update.dest_block.is_none()),
                        "DEFECT complete backing requested a victim write-back"
                    );
                    admissions += updates.len();
                    for update in &updates {
                        oracle.policy.record_copy(&[update.slot], event)?;
                        event += 1;
                    }
                    let slots = engine
                        .moe_slots
                        .as_mut()
                        .context("tier admission slots missing")?;
                    slots.delay_copies();
                    slots.finish_token()?;
                    let mismatch = oracle.compare_state(&engine)?;
                    defects += mismatch;
                    println!(
                        "{} decode_residency_admission variant={variant} pinned={pinned} engines={engines} backed={backed} request={request} rows={rows} moves={} cap=2 state_mismatches={mismatch}",
                        if mismatch == 0 { "PASS" } else { "DEFECT" },
                        updates.len()
                    );
                }
                oracle.policy.end_request()?;
                engine
                    .moe_slots
                    .as_mut()
                    .context("tier request end slots missing")?
                    .end_request()?;
            }
            let mut stats = Trace::default();
            engine.record_test_stats(&mut stats)?;
            let pending = stats.values("stats.copy_wait_pending")?[0];
            ensure!(
                pending > 0.0,
                "Runner FAIL delayed copy control did not execute an outstanding first-read wait"
            );
            ensure!(
                host_choices > 0 && admissions > 0 && (disk_choices == 0) == backed,
                "Runner FAIL tier coverage host={host_choices} disk={disk_choices} admissions={admissions} backed={backed}"
            );
            println!(
                "PASS decode_residency_coverage variant={variant} pinned={pinned} engines={engines} backed={backed} host_choices={host_choices} disk_choices={disk_choices} admissions={admissions} pending_first_reads={pending} requests=3 end_request=true"
            );
        }
    }
    ensure!(defects == 0, "DEFECT decode residency cells={defects}");
    println!(
        "PASS decode_residency_gate variants={} cases={} rows=1,2,5,8 format={format:?} host=true disk=true admissions=true writeback=true requests=3 graphs=false backing=partial,complete",
        variants.len(),
        cases.len() * 2
    );
    Ok(())
}

#[test]
#[ignore = "authorized GPU window"]
fn decode_residency_smoke_gpu() -> Result<()> {
    tier_gate(&[3], &[(false, 1)], crate::model_spec::ExpertFormat::Bf16)
}

#[test]
#[ignore = "authorized GPU window"]
fn decode_residency_gpu() -> Result<()> {
    tier_gate(
        &[3, 7],
        &[(false, 1), (false, 2), (true, 1), (true, 2)],
        crate::model_spec::ExpertFormat::Bf16,
    )
}

#[test]
#[ignore = "GPU window and FLYINGFISH_RUNTIME_DIR required"]
fn fp8_decode_residency_gpu() -> Result<()> {
    tier_gate(
        &[3, 7],
        &[(false, 1), (true, 2)],
        crate::model_spec::ExpertFormat::Fp8W8a16,
    )
}

fn cpu_control(
    engine: &mut Engine,
    fixture: &MoeFixture,
    input: &[bf16],
    rows: usize,
    reference: &Trace,
) -> Result<usize> {
    use crate::backend::cpu::expert_ffn::Contribution;
    use crate::backend::cpu::expert_ffn::Isa;
    use crate::backend::cpu::expert_ffn::Scratch;
    use crate::backend::cpu::expert_ffn::contribution;
    let ffn = engine
        .moe_test_ffn
        .clone()
        .context("CPU control FFN missing")?;
    let slots = engine
        .moe_slots
        .as_ref()
        .context("CPU control slots missing")?;
    let host = HostBlocks::new(16, 24576)?;
    for expert in 0..16 {
        let mut claim = host.claim(expert)?;
        let values = claim.slice()?;
        let expert = expert as usize;
        values[..16384].copy_from_slice(&fixture.gate_up[expert * 16384..(expert + 1) * 16384]);
        values[16384..].copy_from_slice(&fixture.down[expert * 8192..(expert + 1) * 8192]);
    }
    let shape = Shape::new(128, 64)?;
    let mut scratch = Scratch::new(&shape);
    let local = ExpertWeights {
        gate_up: 0..16384,
        gate_up_stride: 128,
        down: 16384..24576,
        down_stride: 64,
    };
    let experts = (0..16)
        .map(|expert| {
            let range = host.block_range(expert)?;
            Ok(ExpertWeights {
                gate_up: range.start..range.start + 16384,
                gate_up_stride: 128,
                down: range.start + 16384..range.end,
                down_stride: 64,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let ids = reference.values("layer.moe.ids")?;
    let weights = reference.values("layer.moe.weights")?;
    let generations = ids
        .iter()
        .map(|&expert| slots.published[expert as usize])
        .collect::<Vec<_>>();
    let mut contributions = reference
        .values("layer.moe.contributions")?
        .into_iter()
        .map(bf16::from_f32)
        .collect::<Vec<_>>();
    let mut active = vec![1u32; rows * 4];
    let mut assignments = Vec::new();
    let mut miss_rows = Vec::new();
    for row in (0..rows).step_by(2) {
        let choice = row * 4 + (row * 3 + 1) % 4;
        let expert = ids[choice] as u32;
        let lease = host.lease(&[expert])?;
        contribution(
            Isa::detect(),
            Contribution {
                form: crate::backend::cpu::expert_ffn::Form::Lane16,
                shape: &shape,
                arena: lease.read(expert)?,
                weights: &local,
                hidden: &input[row * 128..(row + 1) * 128],
                routing: bf16::from_f32(weights[choice]).to_f32(),

                rounding: crate::model_spec::SwigluRounding::Twice,
                limit: 0.0,
                routed_weight: crate::model_spec::RoutedWeightBoundary::AfterDownBf16,
            },
            &mut contributions[choice * 128..(choice + 1) * 128],
            &mut scratch,
        )?;
        active[choice] = 0;
        assignments.push(Assignment {
            row: miss_rows.len() as u32,
            choice: choice as u32,
            expert,
            weight: bf16::from_f32(weights[choice]).to_f32(),
        });
        miss_rows.push(row as u32);
    }
    engine
        .device
        .stream
        .memset_zeros(&mut engine.work.out.slice_mut(..rows * 128))?;
    let decode = engine.moe.as_mut().context("CPU control decode missing")?;
    let stream = &engine.device.stream;
    let x =
        crate::backend::cuda::engine::models::qwen::matrix(&engine.work.n, stream, 0, rows, 128)?;
    decode.route(&engine.device, 0, &ffn, x)?;
    let duplicate_route = decode.route(&engine.device, 0, &ffn, x).is_err();
    let alternate = stream.clone_htod(input)?;
    let mut probe_out = TensorMut(crate::backend::cuda::engine::models::qwen::matrix(
        &engine.work.out,
        stream,
        0,
        rows,
        128,
    )?);
    let dispatch = || Dispatch {
        active: &active,
        generation: &generations,
        host: Some(host.clone()),
        experts: &experts,
        assignments: &assignments,
        miss_rows: &miss_rows,
        host_dma: None,
        disk: &[],
        disk_cpu: None,
        layer: 0,
    };
    let different_input = decode
        .finish(
            &engine.device,
            ffn.clone(),
            slots.bindings(0, stream)?,
            dispatch(),
            (
                crate::backend::cuda::engine::models::qwen::matrix(
                    &alternate, stream, 0, rows, 128,
                )?,
                &mut probe_out,
            ),
        )
        .is_err();
    crate::backend::cuda::engine::moe::residency::delay_stream(&decode.mailbox)?;
    decode.finish(
        &engine.device,
        ffn.clone(),
        slots.bindings(0, stream)?,
        Dispatch {
            active: &active,
            generation: &generations,
            host: Some(host.clone()),
            experts: &experts,
            assignments: &assignments,
            miss_rows: &miss_rows,
            host_dma: None,
            disk: &[],
            disk_cpu: None,
            layer: 0,
        },
        (
            x,
            &mut TensorMut(crate::backend::cuda::engine::models::qwen::matrix(
                &engine.work.out,
                stream,
                0,
                rows,
                128,
            )?),
        ),
    )?;
    ensure!(
        !decode.mailbox_ready.try_is_complete()?,
        "DEFECT decode CPU upload blocked the host until completion"
    );
    stream.synchronize()?;
    let duplicate_finish = decode
        .finish(
            &engine.device,
            ffn,
            slots.bindings(0, stream)?,
            dispatch(),
            (x, &mut probe_out),
        )
        .is_err();
    ensure!(
        duplicate_route && different_input && duplicate_finish,
        "DEFECT MoE phase controls duplicate_route={duplicate_route} different_input={different_input} duplicate_finish={duplicate_finish}"
    );
    let mut actual = Trace::default();
    decode.trace(stream, 0, &mut actual, "layer")?;
    let observed = actual.values("layer.moe.contributions")?;
    let mismatches = observed
        .iter()
        .zip(&contributions)
        .filter(|(a, b)| a.to_bits() != b.to_f32().to_bits())
        .count();
    let done_mismatches = actual
        .values("layer.moe.done")?
        .iter()
        .filter(|&&d| d != 1.0)
        .count();
    let expected = combine_expected(engine, &contributions, None, rows)?;
    let observed = stream.clone_dtoh(&engine.work.out.slice(..rows * 128))?;
    let output_mismatches = expected
        .iter()
        .zip(&observed)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    let defects = mismatches + done_mismatches + output_mismatches;
    println!(
        "{} eager_moe_cpu_control rows={rows} cpu_choices={} compacted_rows={} contribution_mismatches={mismatches} done_mismatches={done_mismatches} output_mismatches={output_mismatches} upload_pending=true delay_ms=100",
        if defects == 0 { "PASS" } else { "DEFECT" },
        assignments.len(),
        miss_rows.len()
    );
    Ok(usize::from(defects != 0))
}

fn gate(row_cases: &[usize], variants: &[u32], cpu: bool) -> Result<()> {
    let runtime =
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("MoE gate runtime directory missing")?;
    let runtime = Path::new(&runtime);
    std::fs::create_dir_all(runtime)?;
    let mut defects = 0;
    for &variant in variants {
        let fixture = fixture(MoeDims::new(8, 16, 4, 128, 64), variant);
        let mut engine =
            Engine::load_moe_test(&fixture, runtime, 8, crate::model_spec::ExpertFormat::Bf16)?;
        for &rows in row_cases {
            let input = &fixture.x[..rows * 128];
            let reference = direct(&engine, 0, input, rows)?;
            ensure!(
                compare(&reference, &direct(&engine, 0, input, rows)?)? == 0,
                "Runner FAIL same-form reference repeat differs rows={rows} variant={variant}"
            );
            let mut trace = Trace::default();
            let stream = &engine.device.stream;
            stream.memset_zeros(&mut engine.work.x.slice_mut(..input.len()))?;
            stream.memcpy_htod(input, &mut engine.work.n.slice_mut(..input.len()))?;
            {
                engine
                    .moe_slots
                    .as_mut()
                    .context("gate slots absent")?
                    .begin_token()?;
                let _range = crate::backend::cuda::profile::Range::new(
                    cfg!(feature = "cuda"),
                    c"engine_moe_ffn",
                );
                engine.run_ffn(
                    0,
                    step(rows),
                    &mut Some(Target {
                        trace: &mut trace,
                        prefix: "layer",
                        skip: 0,
                    }),
                )?;
            }
            engine
                .moe_slots
                .as_mut()
                .context("gate slots lost")?
                .finish_token()?;
            let mismatches = compare(&reference, &trace)?;
            defects += usize::from(mismatches != 0);
            println!(
                "{} eager_moe_all_resident rows={rows} variant={variant} bit_mismatches={mismatches}",
                if mismatches == 0 { "PASS" } else { "DEFECT" }
            );
            if cpu {
                defects += cpu_control(&mut engine, &fixture, input, rows, &reference)?;
            }
        }
        let mut stats = Trace::default();
        engine.record_test_stats(&mut stats)?;
        let calls = row_cases.len() * if cpu { 2 } else { 1 };
        let cpu_choices = if cpu {
            row_cases.iter().map(|r| r.div_ceil(2)).sum::<usize>()
        } else {
            0
        };
        let gpu_choices =
            row_cases.iter().sum::<usize>() * 4 * if cpu { 2 } else { 1 } - cpu_choices;
        for (name, expected) in [
            ("route_calls", calls),
            ("combine_calls", calls),
            ("gpu_resident_hits", gpu_choices),
            ("cpu_worker_misses", cpu_choices),
            ("cpu_pool_calls", if cpu { row_cases.len() } else { 0 }),
        ] {
            ensure!(
                stats.values(&format!("stats.{name}"))? == [expected as f32],
                "DEFECT stats.{name} expected={expected}"
            );
        }
        let axes = [0, 1];
        let _range =
            crate::backend::cuda::profile::Range::new(cfg!(feature = "cuda"), c"engine_moe_hybrid");
        for layer in 0..2 {
            let mut trace = Trace::default();
            engine.trace_layer = layer;
            engine.run_layer_from_reference(layer, &fixture.x[..256], [&axes; 3], &mut trace)?;
            ensure!(
                trace.values("layer.ffn")?.len() == 256,
                "hybrid layer injection did not execute FFN layer={layer}"
            );
            ensure!(
                trace
                    .values("layer.debug.mixer_out")?
                    .iter()
                    .all(|value| value.is_finite()),
                "Runner FAIL hybrid layer mixer output nonfinite layer={layer}"
            );
            println!(
                "PASS eager_moe_hybrid_injection layer={layer} mixer={:?} rows=2 q_heads=16 kv_heads=2 head_dim=256 rotary_dim=64 hybrid_bound=true",
                engine.model_spec.layers[layer].mixer
            );
        }
        engine
            .moe_slots
            .as_mut()
            .context("gate slots lost at request end")?
            .end_request()?;
    }
    ensure!(defects == 0, "eager MoE candidate defects={defects}");
    println!(
        "PASS eager_moe_gate all_resident=true cpu_control={cpu} variants={} row_cases={} graphs=false",
        variants.len(),
        row_cases.len()
    );
    Ok(())
}

#[test]
#[ignore = "authorized GPU window"]
fn eager_moe_smoke_gpu() -> Result<()> {
    gate(&[2], &[3], false)
}

#[test]
#[ignore = "authorized GPU window"]
fn eager_moe_decode_gpu() -> Result<()> {
    gate(&[1, 2, 5, 8, 2], &[3, 7], true)
}

#[test]
fn dispatch_covers_original_choices_once_after_row_compaction() -> Result<()> {
    for rows in [1, 8, 16] {
        let choices = rows * 32;
        let mut active = vec![1; choices];
        active[choices - 1] = 0;
        let generations = vec![7; choices];
        let weights = vec![bf16::ONE; choices];
        let host = Some(HostBlocks::new(1, 32)?);
        let dispatch = Dispatch {
            active: &active,
            generation: &generations,
            host,
            experts: &[ExpertWeights {
                gate_up: 0..16,
                gate_up_stride: 4,
                down: 16..32,
                down_stride: 4,
            }],
            assignments: &[Assignment {
                row: 0,
                choice: (choices - 1) as u32,
                expert: 0,
                weight: 1.0,
            }],
            miss_rows: &[(rows - 1) as u32],
            host_dma: None,
            disk: &[],
            disk_cpu: None,
            layer: 0,
        };
        validate_dispatch(rows, 32, &weights, &dispatch)?;
        assert!(validate_dispatch(17, 32, &weights, &dispatch).is_err());
    }
    let mut active = [1u32; 20];
    active[1] = 0;
    active[9] = 0;
    let weights = (0..20)
        .map(|i| bf16::from_f32((i + 1) as f32 / 32.0))
        .collect::<Vec<_>>();
    let generations = [7u64; 20];
    let host = Some(HostBlocks::new(1, 32)?);
    let experts = [ExpertWeights {
        gate_up: 0..16,
        gate_up_stride: 4,
        down: 16..32,
        down_stride: 4,
    }];
    let valid = [
        Assignment {
            row: 0,
            choice: 1,
            expert: 0,
            weight: weights[1].to_f32(),
        },
        Assignment {
            row: 1,
            choice: 9,
            expert: 0,
            weight: weights[9].to_f32(),
        },
    ];
    let check = |active: &[u32], assignments: &[Assignment], rows: &[u32]| {
        validate_dispatch(
            5,
            4,
            &weights,
            &Dispatch {
                active,
                generation: &generations,
                host: host.clone(),
                experts: &experts,
                assignments,
                miss_rows: rows,
                host_dma: None,
                disk: &[],
                disk_cpu: None,
                layer: 0,
            },
        )
    };
    check(&active, &valid, &[0, 2])?;
    assert!(check(&active, &valid[..1], &[0, 2]).is_err());
    assert!(check(&active, &[valid[0], valid[0], valid[1]], &[0, 2]).is_err());
    let mut bad = valid;
    bad[1].row = 0;
    assert!(check(&active, &bad, &[0, 2]).is_err());
    bad = valid;
    bad[1].choice = 8;
    assert!(check(&active, &bad, &[0, 2]).is_err());
    bad = valid;
    bad[1].expert = 1;
    assert!(check(&active, &bad, &[0, 2]).is_err());
    assert!(check(&active, &valid, &[0, 5]).is_err());
    assert!(check(&active, &valid, &[2, 0]).is_err());
    active[1] = 1;
    assert!(check(&active, &valid, &[0, 2]).is_err());
    println!(
        "PASS eager_moe_dispatch_controls exact_cover=true compacted_rows=true original_choice=true bounds=true"
    );
    Ok(())
}

#[test]
fn injected_layers_bind_hybrid_mixer_geometry() -> Result<()> {
    use crate::model_spec::{Architecture, Mixer};
    let spec = hybrid_spec()?;
    let manifest = hybrid_manifest(&spec)?;
    assert_eq!(spec.architecture, Architecture::MiniCpmV47);
    assert_eq!(
        (spec.q_heads, spec.kv_heads, spec.head_dim, spec.rotary_dim),
        (16, 2, 256, 64)
    );
    let g = crate::plan::op_contract::GdnSpec::from_model(&spec)?;
    assert_eq!(
        (g.hk, g.hv, g.dk, g.dv, g.conv_width),
        (16, 32, 128, 128, 4)
    );
    for (layer, mixer) in [Mixer::Gdn, Mixer::FullAttention].into_iter().enumerate() {
        let crate::generate::model::LayerProgram::Standard(stages) =
            crate::generate::model::layer_program(&spec, layer)?
        else {
            anyhow::bail!("hybrid spec must use the standard layer program");
        };
        assert!(matches!(
            stages[1],
            crate::generate::model::LayerStage::Mixer(bound) if bound == mixer
        ));
        let plan = crate::plan::linear::LayerDequantPlan::from_manifest(
            &manifest,
            layer as u32,
            spec.linear_format,
        )?;
        assert_eq!(plan.bytes, 0);
        assert!(plan.slots.is_empty());
    }
    for (name, shape) in [
        ("0.linear_attn.in_proj_qkv.weight", [8192, 128]),
        ("0.linear_attn.out_proj.weight", [128, 4096]),
        ("1.self_attn.q_proj.weight", [8192, 128]),
        ("1.self_attn.k_proj.weight", [512, 128]),
        ("1.self_attn.o_proj.weight", [128, 4096]),
    ] {
        assert_eq!(
            manifest.entries[&format!("model.language_model.layers.{name}")].shape,
            shape
        );
    }
    assert!(
        crate::backend::cuda::engine::models::qwen::Runtime::workspace(
            &spec,
            8,
            32,
            crate::plan::gdn::GdnPolicy::P2,
            8,
            None
        )? > 0
    );
    let mut old = spec.clone();
    old.architecture = Architecture::Llama;
    assert!(hybrid_manifest(&old).is_err());
    old = spec.clone();
    old.head_dim = 128;
    old.q_width = old.q_heads * old.head_dim;
    assert!(hybrid_manifest(&old).is_err());
    println!(
        "PASS eager_moe_hybrid_preflight architecture=MiniCpmV47 layers=Gdn,FullAttention q16_kv2_d256_rotary64=true gdn_hk16_hv32=true legacy_rejected=true d128_rejected=true GPU_executed=false"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and FLYINGFISH_RUNTIME_DIR"]
fn split_combine_matches_single_gpu_and_detects_perturbed_routed_peer_gpu() -> Result<()> {
    let runtime = PathBuf::from(
        std::env::var_os("FLYINGFISH_RUNTIME_DIR").context("split combine runtime missing")?,
    );
    let fixture = tier_fixture(3, 8);
    let geometry = ExpertGeometry::from_model(&hybrid_spec()?)?;
    let mut defects = 0;
    for format in [
        crate::model_spec::ExpertFormat::Bf16,
        crate::model_spec::ExpertFormat::Fp8W8a16,
    ] {
        let layout = crate::experts::catalogue::ExpertLayout::new(format, &geometry)?;
        let slot = layout.slot_bytes();
        let peer_cap = Capacity {
            layout,
            span_rows: 8,
            wave_rows: 8,
            device_expert_bytes: slot * 16,
            peer_expert_bytes: slot * 16,
            gpu0_layers: 1,
            host_expert_bytes: 0,
            slots_per_layer: vec![16, 16],
            host_blocks: 0,
            spare_blocks: 0,
            disk_bytes: 0,
            worker_count: 2,
            disk_workers: 0,
            prefill_staging_slots: 0,
            pinned: false,
        };
        let mut single = Engine::load_moe_test(
            &fixture,
            &runtime.join(format!("split-single-{format:?}")),
            8,
            format,
        )?;
        let all_experts = (0..16).collect::<Vec<_>>();
        let mut two_gpu = Engine::load_moe_placed(
            &fixture,
            &runtime.join(format!("split-peer-{format:?}")),
            &peer_cap,
            &[all_experts.clone(), all_experts],
            crate::experts::plan::Admission {
                budget_bytes_per_token: 0,
            },
            1,
            8,
        )?;
        let perturb_word = if two_gpu.device.info.arch.fp16_stored_half()
            && format == crate::model_spec::ExpertFormat::Fp8W8a16
        {
            // sm75 Fp8W8a16 peer join enforces <= 65504.0f (0x7bff) in FP16 after residual accumulation.
            half::f16::from_f32(-256.0).to_bits()
        } else {
            0x7bff
        };
        let peer_freq = vec![vec![1.0; 16]; 2];
        for engine in [&mut single, &mut two_gpu] {
            engine.reset()?;
            engine
                .moe_slots
                .as_mut()
                .context("split combine slots missing")?
                .begin_request(&peer_freq)?;
            engine.closure.freeze_fixed()?;
            engine.declare_graphs()?;
            engine.capture()?;
            engine.closure.expect_captures(engine.graphs.len())?;
            engine.check_graphs()?;
            engine.closure.ready(Instant::now())?;
        }
        ensure!(
            single
                .moe_slots
                .as_ref()
                .context("single slots missing")?
                .all_resident()
                && single.graph.is_some()
                && !single.has_moe_segments()
                && single
                    .moe
                    .as_ref()
                    .context("single decode missing")?
                    .peer
                    .is_none(),
            "Runner FAIL single-GPU resident fixture invariant"
        );
        ensure!(
            two_gpu
                .moe_slots
                .as_ref()
                .context("two-GPU slots missing")?
                .all_resident()
                && two_gpu.graph.is_some()
                && !two_gpu.has_moe_segments()
                && two_gpu
                    .moe
                    .as_ref()
                    .context("two-GPU decode missing")?
                    .peer
                    .is_some(),
            "Runner FAIL two-GPU full residency graph invariant"
        );
        let run_seq = |engine: &mut Engine,
                       freq: &[Vec<f64>],
                       graph: bool|
         -> Result<(Vec<f32>, Vec<u32>, [u64; 5])> {
            engine.reset()?;
            engine
                .moe_slots
                .as_mut()
                .context("seq slots missing")?
                .begin_request(freq)?;
            let before = engine.moe.as_ref().context("seq decode missing")?.stats;
            for step in 0..4 {
                engine.set_token((step * 5 + 1) % 32)?;
                engine.decode(graph, None)?;
            }
            let after = engine.moe.as_ref().context("seq decode missing")?.stats;
            let mut delta = [0u64; 5];
            for i in 0..5 {
                delta[i] = after[i] - before[i];
            }
            Ok((engine.decode_logits()?, graph_state(engine)?, delta))
        };
        let (ref_logits, ref_state, single_eager_stats) = run_seq(&mut single, &peer_freq, false)?;
        ensure!(
            ref_logits.iter().all(|v| v.is_finite()),
            "Runner FAIL split_combine full reference logits are nonfinite"
        );
        ensure!(
            ref_logits.iter().any(|v| *v != 0.0),
            "Runner FAIL split_combine full reference logits are all zero"
        );
        let (single_graph_logits, single_graph_state, single_graph_stats) =
            run_seq(&mut single, &peer_freq, true)?;
        ensure!(
            single_eager_stats[1] == 32
                && single_eager_stats[2] == 0
                && single_graph_stats[1] == 32
                && single_graph_stats[2] == 0,
            "Runner FAIL single-GPU resident fixture stats eager={single_eager_stats:?} graph={single_graph_stats:?}"
        );
        let (peer_eager_logits, peer_eager_state, peer_eager_stats) =
            run_seq(&mut two_gpu, &peer_freq, false)?;
        let (peer_graph_logits, peer_graph_state, peer_graph_stats) =
            run_seq(&mut two_gpu, &peer_freq, true)?;
        ensure!(
            peer_eager_stats[1] == 32
                && peer_eager_stats[2] == 0
                && peer_graph_stats[1] == 32
                && peer_graph_stats[2] == 0,
            "Runner FAIL two-GPU full residency stats eager={peer_eager_stats:?} graph={peer_graph_stats:?}"
        );
        for (label, logits, state) in [
            ("single_graph", &single_graph_logits, &single_graph_state),
            ("two_gpu_eager", &peer_eager_logits, &peer_eager_state),
            ("two_gpu_graph", &peer_graph_logits, &peer_graph_state),
        ] {
            let logit_diff = ref_logits
                .iter()
                .zip(logits)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let state_diff = ref_state.iter().zip(state).filter(|(a, b)| a != b).count()
                + ref_state.len().abs_diff(state.len());
            defects += usize::from(logit_diff != 0 || state_diff != 0);
            println!(
                "{} split_combine_parity format={format:?} arm={label} logit_bit_mismatches={logit_diff} state_bit_mismatches={state_diff}",
                if logit_diff == 0 && state_diff == 0 {
                    "PASS"
                } else {
                    "DEFECT"
                }
            );
        }
        two_gpu
            .moe
            .as_mut()
            .context("two-GPU decode missing")?
            .peer
            .as_mut()
            .context("two-GPU peer missing")?
            .perturb_word = Some((0, perturb_word));
        two_gpu.clear_moe_graphs();
        two_gpu.closure = Rc::new(crate::backend::cuda::calibrate::closure::Closure::new(
            true,
            "MoE split combine".into(),
        ));
        two_gpu.reset()?;
        two_gpu
            .moe_slots
            .as_mut()
            .context("two-GPU slots missing")?
            .begin_request(&peer_freq)?;
        two_gpu.closure.freeze_fixed()?;
        two_gpu.declare_graphs()?;
        two_gpu.capture()?;
        two_gpu.closure.expect_captures(two_gpu.graphs.len())?;
        two_gpu.check_graphs()?;
        two_gpu.closure.ready(Instant::now())?;
        for (label, graph) in [("perturbed_eager", false), ("perturbed_graph", true)] {
            let (logits, state, _) = run_seq(&mut two_gpu, &peer_freq, graph)?;
            let logit_diff = ref_logits
                .iter()
                .zip(&logits)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let state_diff = ref_state.iter().zip(&state).filter(|(a, b)| a != b).count();
            ensure!(
                logit_diff > 0 && state_diff > 0,
                "Runner FAIL planted routed_peer perturbation was not detected in {label} format={format:?}"
            );
            println!(
                "PASS split_combine_control format={format:?} arm={label} logit_bit_mismatches={logit_diff} state_bit_mismatches={state_diff}"
            );
        }
        for fault in [
            crate::backend::cuda::engine::CaptureFault::Begin,
            crate::backend::cuda::engine::CaptureFault::End,
            crate::backend::cuda::engine::CaptureFault::Instantiate,
        ] {
            two_gpu.poisoned = false;
            two_gpu.clear_moe_graphs();
            two_gpu.closure = Rc::new(crate::backend::cuda::calibrate::closure::Closure::new(
                true,
                "MoE split combine fault".into(),
            ));
            two_gpu.reset()?;
            two_gpu
                .moe_slots
                .as_mut()
                .context("two-GPU slots missing")?
                .begin_request(&peer_freq)?;
            two_gpu.closure.freeze_fixed()?;
            two_gpu.declare_graphs()?;
            two_gpu.capture_fail_stage = Some(fault);
            let err = two_gpu
                .capture()
                .expect_err("injected multi-device capture fault did not error");
            two_gpu.capture_fail_stage = None;
            let chain = format!("{err:#}");
            ensure!(
                chain.contains("MoE capture transaction failed")
                    && chain.contains("injected capture")
                    && two_gpu.graph.is_none()
                    && !two_gpu.has_moe_segments()
                    && !two_gpu.has_moe_peer_tail(),
                "Runner FAIL multi-device capture fault fell back or lost context: {chain}"
            );
            println!(
                "PASS multi_device_capture_no_fallback format={format:?} fault={fault:?} segments=false"
            );
        }

        let single_partial_cap = Capacity {
            layout: crate::experts::catalogue::ExpertLayout::new(format, &geometry)?,
            span_rows: 8,
            wave_rows: 8,
            device_expert_bytes: slot * 24,
            peer_expert_bytes: 0,
            gpu0_layers: 2,
            host_expert_bytes: slot * 32,
            slots_per_layer: vec![8, 16],
            host_blocks: 32,
            spare_blocks: 0,
            disk_bytes: 0,
            worker_count: 2,
            disk_workers: 0,
            prefill_staging_slots: 0,
            pinned: true,
        };
        let peer_partial_cap = Capacity {
            layout: crate::experts::catalogue::ExpertLayout::new(format, &geometry)?,
            span_rows: 8,
            wave_rows: 8,
            device_expert_bytes: slot * 8,
            peer_expert_bytes: slot * 16,
            gpu0_layers: 1,
            host_expert_bytes: slot * 32,
            slots_per_layer: vec![8, 16],
            host_blocks: 32,
            spare_blocks: 0,
            disk_bytes: 0,
            worker_count: 2,
            disk_workers: 0,
            prefill_staging_slots: 0,
            pinned: true,
        };
        let partial_initial = [(0..8).collect::<Vec<_>>(), (0..16).collect::<Vec<_>>()];
        let partial_freq = vec![
            (0..16)
                .map(|id| if id < 8 { 10.0 } else { 1.0 })
                .collect::<Vec<_>>(),
            vec![1.0; 16],
        ];
        let mut single_partial = Engine::load_moe_placed(
            &fixture,
            &runtime.join(format!("split-single-partial-{format:?}")),
            &single_partial_cap,
            &partial_initial,
            crate::experts::plan::Admission {
                budget_bytes_per_token: 0,
            },
            1,
            8,
        )?;
        let mut two_partial = Engine::load_moe_placed(
            &fixture,
            &runtime.join(format!("split-peer-partial-{format:?}")),
            &peer_partial_cap,
            &partial_initial,
            crate::experts::plan::Admission {
                budget_bytes_per_token: 0,
            },
            1,
            8,
        )?;
        for engine in [&mut single_partial, &mut two_partial] {
            engine.reset()?;
            engine
                .moe_slots
                .as_mut()
                .context("partial split combine slots missing")?
                .begin_request(&partial_freq)?;
            engine.closure.freeze_fixed()?;
            engine.declare_graphs()?;
            engine.capture()?;
            engine.closure.expect_captures(engine.graphs.len())?;
            engine.check_graphs()?;
            engine.closure.ready(Instant::now())?;
        }
        ensure!(
            !single_partial
                .moe_slots
                .as_ref()
                .context("single partial slots missing")?
                .all_resident()
                && single_partial.graph.is_none()
                && single_partial.has_moe_segments()
                && !single_partial.has_moe_peer_tail()
                && single_partial.graphs.len() == 6,
            "Runner FAIL single-GPU partial fixture invariant"
        );
        ensure!(
            !two_partial
                .moe_slots
                .as_ref()
                .context("two-GPU partial slots missing")?
                .all_resident()
                && two_partial.graph.is_none()
                && two_partial.has_moe_segments()
                && two_partial.has_moe_peer_tail()
                && two_partial.graphs.len() == 4
                && two_partial
                    .moe
                    .as_ref()
                    .context("two-GPU partial decode missing")?
                    .peer
                    .is_some(),
            "Runner FAIL two-GPU partial peer-tail graph invariant"
        );
        let (part_ref_logits, part_ref_state, part_single_eager_stats) =
            run_seq(&mut single_partial, &partial_freq, false)?;
        ensure!(
            part_ref_logits.iter().all(|v| v.is_finite()),
            "Runner FAIL split_combine partial reference logits are nonfinite"
        );
        ensure!(
            part_ref_logits.iter().any(|v| *v != 0.0),
            "Runner FAIL split_combine partial reference logits are all zero"
        );
        let (part_single_graph_logits, part_single_graph_state, part_single_graph_stats) =
            run_seq(&mut single_partial, &partial_freq, true)?;
        let (part_peer_eager_logits, part_peer_eager_state, part_peer_eager_stats) =
            run_seq(&mut two_partial, &partial_freq, false)?;
        let (part_peer_graph_logits, part_peer_graph_state, part_peer_graph_stats) =
            run_seq(&mut two_partial, &partial_freq, true)?;
        ensure!(
            part_single_eager_stats[1] == 24
                && part_single_eager_stats[2] == 8
                && part_single_graph_stats == part_single_eager_stats
                && part_peer_eager_stats == part_single_eager_stats
                && part_peer_graph_stats == part_single_eager_stats,
            "Runner FAIL partial peer-tail stats single_eager={part_single_eager_stats:?} single_graph={part_single_graph_stats:?} peer_eager={part_peer_eager_stats:?} peer_graph={part_peer_graph_stats:?}"
        );
        for (label, logits, state) in [
            (
                "partial_single_graph",
                &part_single_graph_logits,
                &part_single_graph_state,
            ),
            (
                "partial_two_gpu_eager",
                &part_peer_eager_logits,
                &part_peer_eager_state,
            ),
            (
                "partial_two_gpu_graph",
                &part_peer_graph_logits,
                &part_peer_graph_state,
            ),
        ] {
            let logit_diff = part_ref_logits
                .iter()
                .zip(logits)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let state_diff = part_ref_state
                .iter()
                .zip(state)
                .filter(|(a, b)| a != b)
                .count()
                + part_ref_state.len().abs_diff(state.len());
            defects += usize::from(logit_diff != 0 || state_diff != 0);
            println!(
                "{} split_combine_parity format={format:?} arm={label} logit_bit_mismatches={logit_diff} state_bit_mismatches={state_diff}",
                if logit_diff == 0 && state_diff == 0 {
                    "PASS"
                } else {
                    "DEFECT"
                }
            );
        }
        two_partial
            .moe
            .as_mut()
            .context("two-GPU partial decode missing")?
            .peer
            .as_mut()
            .context("two-GPU partial peer missing")?
            .perturb_word = Some((0, perturb_word));
        two_partial.clear_moe_graphs();
        two_partial.closure = Rc::new(crate::backend::cuda::calibrate::closure::Closure::new(
            true,
            "MoE split combine partial".into(),
        ));
        two_partial.reset()?;
        two_partial
            .moe_slots
            .as_mut()
            .context("two-GPU partial slots missing")?
            .begin_request(&partial_freq)?;
        two_partial.closure.freeze_fixed()?;
        two_partial.declare_graphs()?;
        two_partial.capture()?;
        two_partial
            .closure
            .expect_captures(two_partial.graphs.len())?;
        two_partial.check_graphs()?;
        two_partial.closure.ready(Instant::now())?;
        for (label, graph) in [
            ("partial_perturbed_eager", false),
            ("partial_perturbed_graph", true),
        ] {
            let (logits, state, _) = run_seq(&mut two_partial, &partial_freq, graph)?;
            let logit_diff = part_ref_logits
                .iter()
                .zip(&logits)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            let state_diff = part_ref_state
                .iter()
                .zip(&state)
                .filter(|(a, b)| a != b)
                .count();
            ensure!(
                logit_diff > 0 && state_diff > 0,
                "Runner FAIL planted partial routed_peer perturbation was not detected in {label} format={format:?}"
            );
            println!(
                "PASS split_combine_control format={format:?} arm={label} logit_bit_mismatches={logit_diff} state_bit_mismatches={state_diff}"
            );
        }
        for fault in [
            crate::backend::cuda::engine::CaptureFault::Begin,
            crate::backend::cuda::engine::CaptureFault::End,
            crate::backend::cuda::engine::CaptureFault::Instantiate,
        ] {
            two_partial.poisoned = false;
            two_partial.clear_moe_graphs();
            two_partial.closure = Rc::new(crate::backend::cuda::calibrate::closure::Closure::new(
                true,
                "MoE split combine partial fault".into(),
            ));
            two_partial.reset()?;
            two_partial
                .moe_slots
                .as_mut()
                .context("two-GPU partial slots missing")?
                .begin_request(&partial_freq)?;
            two_partial.closure.freeze_fixed()?;
            two_partial.declare_graphs()?;
            two_partial.capture_fail_stage = Some(fault);
            let err = two_partial
                .capture()
                .expect_err("injected partial peer-tail capture fault did not error");
            two_partial.capture_fail_stage = None;
            let chain = format!("{err:#}");
            ensure!(
                chain.contains("MoE capture transaction failed")
                    && chain.contains("injected capture")
                    && two_partial.graph.is_none()
                    && !two_partial.has_moe_segments()
                    && !two_partial.has_moe_peer_tail(),
                "Runner FAIL partial peer-tail capture fault fell back or lost context: {chain}"
            );
            println!(
                "PASS multi_device_capture_no_fallback format={format:?} fault={fault:?} segments=true"
            );
        }
    }
    ensure!(defects == 0, "DEFECT split combine cells={defects}");
    println!(
        "PASS split_combine_gate formats=Bf16,Fp8W8a16 eager_graph_bitwise=true perturbed_routed_peer_detected=true"
    );
    Ok(())
}
