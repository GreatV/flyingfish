use super::*;

const VERIFY_CAUSAL_MASK_LEN: usize = 64;

struct VerifyAttentionFixture {
    spec: FullAttentionSpec,
    positions: Option<Vec<i32>>,
    prefix: u32,
    capacity: u32,
    q_gate: Vec<bf16>,
    k: Vec<bf16>,
    v: Vec<bf16>,
    q_norm: Vec<bf16>,
    k_norm: Vec<bf16>,
    prefix_k: Vec<bf16>,
    prefix_v: Vec<bf16>,
}

impl VerifyAttentionFixture {
    fn geometry(
        spec: FullAttentionSpec,
        rows: usize,
        prefix: u32,
        capacity: u32,
        state: &mut u64,
    ) -> Self {
        let value = |state: &mut u64| bf16::from_f32(next_f32_unit(state) * 3.0 - 1.5);
        Self {
            spec,
            positions: None,
            prefix,
            capacity,
            q_gate: (0..rows * spec.hq as usize * 2 * D as usize)
                .map(|_| value(state))
                .collect(),
            k: (0..rows * spec.hkv as usize * D as usize)
                .map(|_| value(state))
                .collect(),
            v: (0..rows * spec.hkv as usize * D as usize)
                .map(|_| value(state))
                .collect(),
            q_norm: (0..D as usize)
                .map(|_| bf16::from_f32(next_f32_unit(state) * 0.25))
                .collect(),
            k_norm: (0..D as usize)
                .map(|_| bf16::from_f32(next_f32_unit(state) * 0.25))
                .collect(),
            prefix_k: (0..prefix as usize * spec.hkv as usize * D as usize)
                .map(|_| value(state))
                .collect(),
            prefix_v: (0..prefix as usize * spec.hkv as usize * D as usize)
                .map(|_| value(state))
                .collect(),
        }
    }

    fn caches(&self) -> (Vec<bf16>, Vec<bf16>) {
        let span = self.capacity as usize * D as usize;
        let nan = bf16::from_bits(0x7fc0);
        let mut k = vec![nan; self.spec.hkv as usize * span];
        let mut v = vec![nan; self.spec.hkv as usize * span];
        for head in 0..self.spec.hkv as usize {
            for position in 0..self.prefix as usize {
                let source = (head * self.prefix as usize + position) * D as usize;
                let target = head * span + position * D as usize;
                k[target..target + D as usize]
                    .copy_from_slice(&self.prefix_k[source..source + D as usize]);
                v[target..target + D as usize]
                    .copy_from_slice(&self.prefix_v[source..source + D as usize]);
            }
        }
        (k, v)
    }
}

struct VerifyRunDump {
    spec: FullAttentionSpec,
    gate: Vec<bf16>,
    q: Vec<bf16>,
    core: Vec<bf16>,
    k_cache: Vec<bf16>,
    v_cache: Vec<bf16>,
    scratch: Vec<u8>,
    workspace: AttentionWorkspace,
    max_parts: u32,
}

fn verify_f32_at(bytes: &[u8], offset: u64) -> Result<f32> {
    let start = usize::try_from(offset).context("scratch offset overflow")?;
    ensure!(
        start.checked_add(4).is_some_and(|end| end <= bytes.len()),
        "scratch read outside workspace"
    );
    Ok(f32::from_le_bytes(bytes[start..start + 4].try_into()?))
}

struct VerifyPartials {
    max: Vec<f32>,
    sum: Vec<f32>,
    out: Vec<f32>,
}

struct AttentionBuffers<'a> {
    q_gate: &'a CudaSlice<bf16>,
    k: &'a CudaSlice<bf16>,
    v: &'a CudaSlice<bf16>,
    q: &'a CudaSlice<bf16>,
    gate: &'a CudaSlice<bf16>,
    k_cache: &'a CudaSlice<bf16>,
    v_cache: &'a CudaSlice<bf16>,
    core: &'a CudaSlice<bf16>,
    q_norm: &'a CudaSlice<bf16>,
    k_norm: &'a CudaSlice<bf16>,
    mask: &'a CudaSlice<u64>,
    positions: Option<&'a CudaSlice<i32>>,
}

fn attention_bindings(
    s: &Arc<CudaStream>,
    qwen: FullAttentionSpec,
    rows: u32,
    capacity: u32,
    b: AttentionBuffers<'_>,
) -> Result<AttentionBindings> {
    Ok(AttentionBindings {
        compact: None,
        q_gate: view(
            b.q_gate,
            s,
            [rows, qwen.hq, 2 * D],
            [(qwen.hq * 2 * D).into(), (2 * D).into(), 1],
        )?,
        k: view(
            b.k,
            s,
            [rows, qwen.hkv, D],
            [(qwen.hkv * D).into(), D.into(), 1],
        )?,
        v: view(
            b.v,
            s,
            [rows, qwen.hkv, D],
            [(qwen.hkv * D).into(), D.into(), 1],
        )?,
        q: TensorMut(view(
            b.q,
            s,
            [rows, qwen.hq, D],
            [(qwen.hq * D).into(), D.into(), 1],
        )?),
        gate: Some(TensorMut(view(
            b.gate,
            s,
            [rows, qwen.hq, D],
            [(qwen.hq * D).into(), D.into(), 1],
        )?)),
        norm_mode: super::super::super::ops::common::RmsMode::ZeroCentered,
        k_cache: TensorMut(view(
            b.k_cache,
            s,
            [qwen.hkv, capacity, D],
            [u64::from(capacity) * u64::from(D), D.into(), 1],
        )?),
        v_cache: TensorMut(view(
            b.v_cache,
            s,
            [qwen.hkv, capacity, D],
            [u64::from(capacity) * u64::from(D), D.into(), 1],
        )?),
        core_out: TensorMut(view(
            b.core,
            s,
            [rows, qwen.hq, D],
            [(qwen.hq * D).into(), D.into(), 1],
        )?),
        q_norm: view(b.q_norm, s, [D], [1])?,
        k_norm: view(b.k_norm, s, [D], [1])?,
        causal_mask: view(b.mask, s, [VERIFY_CAUSAL_MASK_LEN as u32], [1])?,
        positions: match b.positions {
            Some(axes) => PositionBindings::Axes(view(axes, s, [rows, 3], [3, 1])?),
            None => PositionBindings::Linear,
        },
    })
}

fn verify_run_batch(
    device: &Device,
    common: &CommonOpsRef,
    fixture: &VerifyAttentionFixture,
    rows: u32,
    graph: bool,
) -> Result<VerifyRunDump> {
    let qwen = fixture.spec;
    let s = &device.stream;
    let limits = AttentionLimits {
        max_rows: rows,
        capacity: fixture.capacity,
        key_chunk: 256,
        causal: 1,
    };
    let request = FullAttentionOps::workspace(&qwen, limits)?;
    let q_gate = s.clone_htod(&fixture.q_gate)?;
    let k = s.clone_htod(&fixture.k)?;
    let v = s.clone_htod(&fixture.v)?;
    let q = s.alloc_zeros::<bf16>(rows as usize * qwen.hq as usize * D as usize)?;
    let gate = s.alloc_zeros::<bf16>(rows as usize * qwen.hq as usize * D as usize)?;
    let core = s.clone_htod(&vec![
        bf16::from_bits(0x7fc0);
        rows as usize * qwen.hq as usize * D as usize
    ])?;
    let (host_k, host_v) = fixture.caches();
    let k_cache = s.clone_htod(&host_k)?;
    let v_cache = s.clone_htod(&host_v)?;
    let q_norm = s.clone_htod(&fixture.q_norm)?;
    let k_norm = s.clone_htod(&fixture.k_norm)?;
    let mask = s.clone_htod(&verify_causal_mask())?;
    let (metadata, meta_ref) = meta(
        s,
        fixture.prefix as i32,
        rows as i32,
        fixture.capacity as i32,
    )?;
    let scratch = s.alloc_zeros::<u8>(usize::try_from(request.bytes)?)?;
    let (scratch_ptr, _scratch_hold) = scratch.device_ptr(s);
    let positions = fixture
        .positions
        .as_ref()
        .map(|values| s.clone_htod(values))
        .transpose()?;
    let bindings = attention_bindings(
        s,
        qwen,
        rows,
        fixture.capacity,
        AttentionBuffers {
            q_gate: &q_gate,
            k: &k,
            v: &v,
            q: &q,
            gate: &gate,
            k_cache: &k_cache,
            v_cache: &v_cache,
            core: &core,
            q_norm: &q_norm,
            k_norm: &k_norm,
            mask: &mask,
            positions: positions.as_ref(),
        },
    )?;
    let plan = FullAttentionOps::prepare(&device.ctx, &qwen, limits, bindings, common.clone())?;
    let max_parts = plan.max_parts();
    device.finish_upload()?;
    let execute = || {
        FullAttentionOps::run(
            &plan,
            s,
            meta_ref,
            Scratch {
                ptr: scratch_ptr,
                bytes: request.bytes,
            },
        )
    };
    if graph {
        super::super::super::moe::testing::capture(s, execute)?.launch()?;
    } else {
        execute()?;
    }
    s.synchronize()?;
    drop(metadata);
    Ok(VerifyRunDump {
        spec: qwen,
        gate: s.clone_dtoh(&gate)?,
        q: s.clone_dtoh(&q)?,
        core: s.clone_dtoh(&core)?,
        k_cache: s.clone_dtoh(&k_cache)?,
        v_cache: s.clone_dtoh(&v_cache)?,
        scratch: s.clone_dtoh(&scratch)?,
        workspace: plan.workspace(),
        max_parts,
    })
}

fn verify_causal_mask() -> Vec<u64> {
    (0..VERIFY_CAUSAL_MASK_LEN)
        .map(|row| {
            if row + 1 == VERIFY_CAUSAL_MASK_LEN {
                u64::MAX
            } else {
                (1u64 << (row + 1)) - 1
            }
        })
        .collect()
}

struct VerifySerialDump {
    gate: Vec<bf16>,
    q: Vec<bf16>,
    core: Vec<bf16>,
    k_cache: Vec<bf16>,
    v_cache: Vec<bf16>,
    partials: Vec<VerifyPartials>,
}

fn verify_run_serial(
    device: &Device,
    common: &CommonOpsRef,
    fixture: &VerifyAttentionFixture,
    rows: u32,
) -> Result<VerifySerialDump> {
    let qwen = fixture.spec;
    let s = &device.stream;
    let limits = AttentionLimits {
        max_rows: 1,
        capacity: fixture.capacity,
        key_chunk: 256,
        causal: 1,
    };
    let request = FullAttentionOps::workspace(&qwen, limits)?;
    let (host_k, host_v) = fixture.caches();
    let k_cache = s.clone_htod(&host_k)?;
    let v_cache = s.clone_htod(&host_v)?;
    let q_norm = s.clone_htod(&fixture.q_norm)?;
    let k_norm = s.clone_htod(&fixture.k_norm)?;
    let mask = s.clone_htod(&verify_causal_mask())?;
    let mut q_gate = s.alloc_zeros::<bf16>(qwen.hq as usize * 2 * D as usize)?;
    let mut k = s.alloc_zeros::<bf16>(qwen.hkv as usize * D as usize)?;
    let mut v = s.alloc_zeros::<bf16>(qwen.hkv as usize * D as usize)?;
    let q = s.alloc_zeros::<bf16>(qwen.hq as usize * D as usize)?;
    let gate = s.alloc_zeros::<bf16>(qwen.hq as usize * D as usize)?;
    let mut core = s.clone_htod(&vec![
        bf16::from_bits(0x7fc0);
        qwen.hq as usize * D as usize
    ])?;
    let scratch = s.alloc_zeros::<u8>(usize::try_from(request.bytes)?)?;
    let (scratch_ptr, _scratch_hold) = scratch.device_ptr(s);
    let (mut gates, mut queries, mut outputs, mut partials) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut positions = fixture
        .positions
        .as_ref()
        .map(|_| s.alloc_zeros::<i32>(3))
        .transpose()?;

    for row in 0..rows as usize {
        s.memcpy_htod(
            &fixture.q_gate[row * qwen.hq as usize * 2 * D as usize
                ..(row + 1) * qwen.hq as usize * 2 * D as usize],
            &mut q_gate.slice_mut(..),
        )?;
        s.memcpy_htod(
            &fixture.k
                [row * qwen.hkv as usize * D as usize..(row + 1) * qwen.hkv as usize * D as usize],
            &mut k.slice_mut(..),
        )?;
        s.memcpy_htod(
            &fixture.v
                [row * qwen.hkv as usize * D as usize..(row + 1) * qwen.hkv as usize * D as usize],
            &mut v.slice_mut(..),
        )?;
        s.memcpy_htod(
            &vec![bf16::from_bits(0x7fc0); qwen.hq as usize * D as usize],
            &mut core.slice_mut(..),
        )?;
        let prefix = fixture.prefix + row as u32;
        let (metadata, meta_ref) = meta(s, prefix as i32, 1, fixture.capacity as i32)?;
        if let Some(axes) = positions.as_mut() {
            s.memcpy_htod(
                &fixture.positions.as_ref().context("axes fixture missing")?[row * 3..row * 3 + 3],
                axes,
            )?;
        }
        let bindings = attention_bindings(
            s,
            qwen,
            1,
            fixture.capacity,
            AttentionBuffers {
                q_gate: &q_gate,
                k: &k,
                v: &v,
                q: &q,
                gate: &gate,
                k_cache: &k_cache,
                v_cache: &v_cache,
                core: &core,
                q_norm: &q_norm,
                k_norm: &k_norm,
                mask: &mask,
                positions: positions.as_ref(),
            },
        )?;
        let plan = FullAttentionOps::prepare(&device.ctx, &qwen, limits, bindings, common.clone())?;
        FullAttentionOps::run(
            &plan,
            s,
            meta_ref,
            Scratch {
                ptr: scratch_ptr,
                bytes: request.bytes,
            },
        )?;
        s.synchronize()?;
        drop(metadata);
        let run = VerifyRunDump {
            spec: qwen,
            gate: s.clone_dtoh(&gate)?,
            q: s.clone_dtoh(&q)?,
            core: s.clone_dtoh(&core)?,
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            scratch: s.clone_dtoh(&scratch)?,
            workspace: plan.workspace(),
            max_parts: plan.max_parts(),
        };
        partials.push(verify_row_partials(&run, 0, prefix + 1, limits.key_chunk)?);
        gates.extend(run.gate);
        queries.extend(run.q);
        outputs.extend(run.core);
    }

    Ok(VerifySerialDump {
        gate: gates,
        q: queries,
        core: outputs,
        k_cache: s.clone_dtoh(&k_cache)?,
        v_cache: s.clone_dtoh(&v_cache)?,
        partials,
    })
}

fn verify_row_partials(
    run: &VerifyRunDump,
    row: usize,
    key_count: u32,
    key_chunk: u32,
) -> Result<VerifyPartials> {
    let qwen = run.spec;
    let active = key_count.div_ceil(key_chunk).max(1);
    let segment_rows = run.workspace.segment_rows as usize;
    let mut max = Vec::with_capacity(active as usize * qwen.hq as usize);
    let mut sum = Vec::with_capacity(active as usize * qwen.hq as usize);
    let mut out = Vec::with_capacity(active as usize * qwen.hq as usize * D as usize);
    for head in 0..qwen.hq as usize {
        let kv = head / (qwen.hq / qwen.hkv) as usize;
        let group = head % (qwen.hq / qwen.hkv) as usize;
        for part in 0..active as usize {
            let index = (kv * run.max_parts as usize + part)
                * ((qwen.hq / qwen.hkv) as usize * segment_rows)
                + group * segment_rows
                + row;
            max.push(verify_f32_at(
                &run.scratch,
                run.workspace.p_max + u64::try_from(index)? * 4,
            )?);
            sum.push(verify_f32_at(
                &run.scratch,
                run.workspace.p_sum + u64::try_from(index)? * 4,
            )?);
            for dimension in 0..D as usize {
                out.push(verify_f32_at(
                    &run.scratch,
                    run.workspace.p_out
                        + u64::try_from(index)? * u64::from(D) * 4
                        + u64::try_from(dimension)? * 4,
                )?);
            }
        }
    }
    ensure!(
        max.iter().chain(&sum).chain(&out).all(|v| v.is_finite()),
        "VERIFY_M4 non-finite partials row={row}"
    );
    Ok(VerifyPartials { max, sum, out })
}

pub(in crate::backend::cuda) fn invariant_attention(device: &Device) -> Result<()> {
    let model = crate::model_spec::ModelSpec::minicpm(
        &serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/minicpm-config.json"
        )))?,
        &serde_json::json!({"eos_token_id":[248044,248046]}),
    )?;
    let spec = FullAttentionSpec::from_model(&model)?;
    let rows = crate::plan::linear::MAX_SKINNY_ROWS;
    let common = CommonOpsRef::new(&device.ctx)?;
    let row_words = (spec.hq * D) as usize;
    let mut seed = 0x7c13_5a09_2bd6_e84fu64;
    let mut defects = 0;
    let mut controls = 0;
    for (prefix, capacity) in [(0u32, 256u32), (251, 1024), (16373, 16832)] {
        for axes in [false, true] {
            let mut fixture =
                VerifyAttentionFixture::geometry(spec, rows, prefix, capacity, &mut seed);
            if axes {
                fixture.positions = Some(
                    (0..rows)
                        .flat_map(|row| {
                            let p = prefix as i32 + row as i32;
                            [p + 17, p + 31, p + 47]
                        })
                        .collect(),
                );
            }
            let serial = verify_run_serial(device, &common, &fixture, rows as u32)?;
            for m in [1u32, 4, rows as u32] {
                let (mut expected_k, mut expected_v) = fixture.caches();
                for head in 0..spec.hkv as usize {
                    for r in 0..m as usize {
                        let at = (head * capacity as usize + prefix as usize + r) * D as usize;
                        expected_k[at..at + D as usize]
                            .copy_from_slice(&serial.k_cache[at..at + D as usize]);
                        expected_v[at..at + D as usize]
                            .copy_from_slice(&serial.v_cache[at..at + D as usize]);
                    }
                }
                for graph in [false, true] {
                    let candidate = verify_run_batch(device, &common, &fixture, m, graph)?;
                    let mut mismatches = 0;
                    for (got, want) in [
                        (&candidate.q[..], &serial.q[..m as usize * row_words]),
                        (&candidate.gate[..], &serial.gate[..m as usize * row_words]),
                        (&candidate.core[..], &serial.core[..m as usize * row_words]),
                    ] {
                        ensure!(
                            got.iter().chain(want).all(|v| v.is_finite()),
                            "nonfinite invariant attention boundary"
                        );
                        mismatches += crate::test_support::bit_diff(got, want);
                    }
                    mismatches += crate::test_support::bit_diff(&candidate.k_cache, &expected_k)
                        + crate::test_support::bit_diff(&candidate.v_cache, &expected_v);
                    let mut partial_mismatches = 0;
                    for r in 0..m as usize {
                        let got = verify_row_partials(&candidate, r, prefix + r as u32 + 1, 256)?;
                        let want = &serial.partials[r];
                        for (a, b) in [
                            (&got.max, &want.max),
                            (&got.sum, &want.sum),
                            (&got.out, &want.out),
                        ] {
                            ensure!(
                                a.len() == b.len() && a.iter().chain(b).all(|v| v.is_finite()),
                                "invariant attention partial shape/finite"
                            );
                            partial_mismatches += a
                                .iter()
                                .zip(b)
                                .filter(|(a, b)| a.to_bits() != b.to_bits())
                                .count();
                        }
                    }
                    defects += usize::from(mismatches != 0 || partial_mismatches != 0);
                    println!(
                        "{} INVARIANT_ATTENTION q_gate=[{m},{},512] kv=[{},{capacity},256] prefix={prefix} axes={axes} graph={graph} boundary_bit_mismatches={mismatches} partial_bit_mismatches={partial_mismatches}",
                        if mismatches == 0 && partial_mismatches == 0 {
                            "PASS"
                        } else {
                            "DEFECT"
                        },
                        spec.hq,
                        spec.hkv
                    );
                }
            }
            if prefix == 251 && axes {
                let width = 2 * row_words;
                let first = fixture.q_gate[..width].to_vec();
                for row in 1..rows {
                    fixture.q_gate[row * width..(row + 1) * width].copy_from_slice(&first);
                }
                let wrong = verify_run_batch(device, &common, &fixture, rows as u32, false)?;
                let mismatches = crate::test_support::bit_diff(&wrong.core, &serial.core);
                ensure!(mismatches > 0, "attention row0-reuse control escaped");
                controls += 1;
                println!(
                    "PASS INVARIANT_ATTENTION_CONTROL row0_reuse=true bit_mismatches={mismatches}"
                );
            }
        }
    }
    println!(
        "INVARIANT_ATTENTION_SUMMARY rows=1,4,16 prefixes=3 axes=2 eager_graph=true controls={controls} defects={defects}"
    );
    ensure!(
        defects == 0 && controls == 1,
        "invariant attention DEFECT cells={defects}"
    );
    Ok(())
}
